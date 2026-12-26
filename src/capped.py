"""Maximize the limiting mean when the relative worst loss is capped.
Standalone reproduction of the additional constrained-placement analysis.
Follows the analytic penalty construction. Cross-checks use direct quadrature
and finite controls in the original (not transformed) coordinate.
"""
from pathlib import Path
import math
from math import sin,cos,sqrt,exp,log,pi,acos
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq,minimize
from envelope import Shape,d
import pandas as pd

class Floor:
    def __init__(self,c,gamma):
        assert 0<c and 1<gamma
        self.chi=c;self.gamma=gamma
        floor=1/gamma
        self.floor=floor
        self.qbound=-math.expm1(-c/(2*floor))
        def moment(q):
            self.fit(q)
            return 2*float(self.integral(self.R,2))-1
        # Brackets are internal to the multiplier interval for the tested parameters.
        lo=self.qbound*.035; hi=min(self.qbound*(1.-1.e-10),1.-1.e-8)
        assert moment(lo)>0. and moment(hi)<0.,(c,gamma,lo,hi)
        q=brentq(moment,lo,hi,xtol=8e-15,rtol=2e-15)
        self.fit(q)
        self.lam=2*q*q/c
        self.a=2*q*(1.-q)*self.M/c
        self.value=self.objective()
    def set_params(self,t):
        self.theta=t
        self.M=(1.+self.q)*self.floor/(self.q+cos(t))
        self.b=self.M/(1.+self.q)
        self.j=t/self.k
        e=sin(self.phi)*sin((self.phi+t)/2)/cos((t-self.phi)/2)
        self.length=-log(e)/self.chi
        self.R=self.j+self.length
    def fit(self,q):
        self.q=q
        self.phi=acos(q)
        self.k=self.chi*sin(self.phi)/q
        def mass(t):
            self.set_params(t)
            return 2.*(self.b*(q*t+sin(t))/self.k+self.length*self.floor)-1.
        t=brentq(mass,0.,pi-self.phi-1e-12,xtol=2.e-15,rtol=1.1e-15)
        self.set_params(t)
    def w(self,x):
        return self.floor if abs(x)>=self.j else self.b*(self.q+cos(self.k*x))
    def integral(self,x,power):
        # Signed moment over [0,x] for x within the support.
        xt=min(abs(x),self.j) if np.isscalar(x) else np.minimum(np.abs(x),self.j)
        t=self.k*xt;q=self.q
        if power==1:z=self.b*(q*t+np.sin(t))/self.k
        else:z=self.b**2*((q*q+.5)*t+2*q*np.sin(t)+np.sin(2*t)/4.)/self.k
        return np.sign(x)*(z+self.floor**power*(np.abs(x)-xt))
    def levels(self,K,tau=0.):
        target=np.linspace(-.5,.5,K+1)
        a=target*0.-self.R;b=-a
        for it in range(54):
            u=(a+b)/2
            left=self.integral(u,2)<target
            a=np.where(left,u,a);b=np.where(left,b,u)
        y=.5+self.integral((a+b)/2,1)
        y[0]=0.;y[-1]=1.
        assert np.all(np.diff(y)>0)
        assert K*max(np.diff(y))<=self.gamma+2.e-8
        return y
    def objective(self):
        # Evaluate E via the convolution at the optimum, U=a+lambda*w on the core.
        c,l,A,f=self.chi,self.lam,self.a,self.floor
        half=self.length
        # U=2d/c+(A+lambda*d/2-d/c)exp(c*t)-d/c exp(-c*t), t=R-x
        I=(2*f/c-A-l*f)*half
        I+=((A+l*f/2.-f/c)*math.expm1(c*half)+(f/c)*math.expm1(-c*half))/c
        return A+l+2*f*I
    def quad(self,fn,other=()):
        return quad(fn,-self.R,self.R,points=[-self.j,self.j]+list(other),
                    epsabs=1.e-12,epsrel=1.e-12,limit=192)[0]
    def check(self):
        c,l,A,f=self.chi,self.lam,self.a,self.floor
        def U(x):
            return self.quad(lambda z:exp(-c*abs(x-z))*self.w(z),[x])
        values={'mass':abs(self.quad(self.w)-1),
                'square':abs(self.quad(lambda x:self.w(x)**2)-1),
                'energy':abs(self.value-self.quad(lambda x:self.w(x)*U(x))),
                'core':max(abs(U(x)-A-l*self.w(x)) for x in np.linspace(0,self.j,17)),
                'shell':max(max(0.,U(x)-A-l*f,A+l*f/2.-U(x)) for x in np.linspace(self.j,self.R,17)),
                'edge':abs(U(self.R)-A-l*f/2.)}
        assert max(values.values())<3e-9,(self.chi,self.gamma,values)
        assert 0.<self.q<self.qbound and self.j>0 and self.R>self.j
        return values

def piecewise(rho,chi):
    # Exact ODE integration in y for piecewise constant density over uniform y cells.
    n=len(rho);h=1/n;integral=0.;v0=0.
    for d0 in rho:
        a=chi/d0
        flat=2./a
        term=-np.expm1(-a*h)
        integral+=flat*h+(v0-flat)*term/a
        v0-=term*(v0-flat)
    return integral

def check_steps(model,rng):
    c,low=model.chi,model.floor
    n=64
    z=np.linspace(-.5,.5,n+1)
    a=z*0.-model.R;b=-a
    for j in range(50):
        t=(a+b)/2
        e=model.integral(t,1)<z
        a=np.where(e,t,a);b=np.where(e,b,t)
    rho=np.diff(model.integral((a+b)/2,2))*n
    assert min(rho)>=low-1e-9 and abs(rho.mean()-1.)<1.e-11
    # Check this coarse approximation and mixtures with random admissible allocations.
    best=piecewise(rho,c)
    approx=best
    for j in range(64):
        u=rng.uniform(0.,1.)
        Q=(1.-u)*rho+u*(low+(1-low)*rng.dirichlet(np.ones(n))*n)
        best=max(best,piecewise(Q,c))
    assert best<model.value+1.e-10
    return approx,best

def direct_opt(model,n):
    # Deterministic constrained optimization over densities in the original coordinate.
    c=model.chi;low=model.floor
    def objective(r):
        return -piecewise(r,c)
    x0=np.ones(n)
    cons={'type':'eq','fun':lambda x:float(x.mean()-1.)}
    v=minimize(objective,x0,method='SLSQP',bounds=[(low,n)]*n,constraints=cons,
          options={'ftol':1.e-13,'maxiter':500})
    assert v.success and v.x.min()>=low-1e-10 and abs(v.x.mean()-1.)<1e-9,(c,low,v.message)
    assert -v.fun<=model.value+1.e-9
    return dict(chi=c,gamma=model.gamma,bins=n,piece=-v.fun,target=model.value,gap=model.value+v.fun)

def main():
    records=[];finite=[];sls=[];densities=[]
    rng=np.random.default_rng(986423)
    for c in [.5,1.,2.,4.,8.,16.,32.,64.]:
        uni=d.mean_uniform(c/2)
        unc=Shape(c)
        last=uni
        for gamma in [1.025,1.05,1.1,1.25,1.5,2.,4.,8.,20.]:
            model=Floor(c,gamma)
            err=model.check()
            p,step=check_steps(model,rng)
            val=model.value
            assert last<val+1.e-10 and val<unc.F+1.e-10
            last=val
            records.append(dict(chi=c,gamma=gamma,d=model.floor,q=model.q,phi=model.phi,
                    k=model.k,theta=model.theta,peak=model.M,core=model.j,shell=model.length,
                    R=model.R,a=model.a,lam=model.lam,optimum=val,unconstrained=unc.F,uniform=uni,
                    gain_pct=100*(val/uni-1),share_pct=100*(val-uni)/(unc.F-uni),
                    grid64=p,best_random=step,**{'err_'+k:v for k,v in err.items()}))
            if gamma==1.25:
                for x in np.unique(np.r_[np.linspace(-model.R,model.R,321),[-model.j,0,model.j]]):
                    densities.append(dict(chi=c,gamma=gamma,u=x,y=.5+model.integral(x,1),
                                      rank=.5+model.integral(x,2),density=model.w(x)))
                print('chi',c,'cap',gamma,'scaled mean %.8f gain %.4f share %.3f'%(val,100*(val/uni-1),100*(val-uni)/(unc.F-uni)),flush=True)
                if c in (1.,2.,4.,8.,16.):
                    for m in (32,64,128):
                        K=int(m**2/c)
                        a,err0=d.exact(K,m,(model,0.))
                        b,_=d.exact(K,m,'x')
                        finite.append(dict(chi=c,gamma=gamma,inv=m,K=K,finite=a/m**2,uniform=b/m**2,
                            opt=val,delta_pct=100*(a/b-1),worst_ratio=max(np.diff(model.levels(K)))*K,
                            residual=err0))
            if gamma in (1.1,1.25,2.) and c in (1.,8.,64.):
                for n in [8,16,32,64]:
                    sls.append(direct_opt(model,n))
    for src,label in [(records,'cap'),(finite,'cap_matrices'),(sls,'cap_independent'),(densities,'cap_density')]:
        df=pd.DataFrame(src)
        df.to_csv('results/'+label+'.csv',index=False,float_format='%.15g')
    print(pd.DataFrame(records).filter(like='err_').max())
    print(pd.DataFrame(finite).to_string(index=False))
    print(pd.DataFrame(sls).groupby('bins').gap.agg(['min','max']))
if __name__=='__main__':main()

