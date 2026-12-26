"""Zero mean imbalance. Functional optimum and an attainable positive-floor approximation.
Supplementary extension beyond the main simulation plan. Imports the same matrix solver."""
import diffusion as d
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad, solve_ivp
from math import sin,cos,tan,pi,sqrt,exp
def kappa(t):
    return 4*(sin(t)-t*cos(t))**2/(t*(1+2*cos(t)**2)-3*sin(t)*cos(t))
class Shape:
    def __init__(self,c):
        t=brentq(lambda t:kappa(t)*cos(t)+c*sin(t),.5*pi,pi,xtol=1e-14)
        k=kappa(t);A=k/(2*(sin(t)-t*cos(t)))
        self.chi=c;self.t=t;self.k=k;self.A=A;self.L=t/k
        self.d=2*c/(k*k+c*c)
        self.S=self.d*A*k*sin(t)/c
        self.F=self.S+self.d
        self.c0=cos(t)
    def w(self,u):return self.A*(np.cos(self.k*u)-self.c0)
    def y(self,u):return .5+self.A*(np.sin(self.k*u)/self.k-u*self.c0)
    def H(self,u):
        return .5+self.A**2*((.5+self.c0**2)*u+np.sin(2*self.k*u)/(4*self.k)-2*self.c0*np.sin(self.k*u)/self.k)
    def inv(self,z,f):
        a=np.full_like(z,-self.L);b=np.full_like(z,self.L)
        for _ in range(55):
            m=(a+b)/2;left=f(m)<z
            a=np.where(left,m,a);b=np.where(left,b,m)
        return (a+b)/2
    def levels(self,K,tau):
        z=np.linspace(0.,1.,K+1)
        u=self.inv(z,lambda u:tau*self.y(u)+(1-tau)*self.H(u))
        y=self.y(u)
        y[0]=0.;y[-1]=1.
        return y
    def verify(self):
        L=self.L;w=self.w;c=self.chi
        error=max(abs(quad(w,-L,L)[0]-1.),abs(quad(lambda z:w(z)**2,-L,L)[0]-1.))
        for q in np.linspace(-L,L,19):
            val=quad(lambda z:exp(-c*abs(z-q))*w(z),-L,L,points=[q],epsabs=1e-13)[0]
            error=max(error,abs(val-self.d*w(q)-self.S))
        v=quad(lambda q:w(q)*quad(lambda z:exp(-c*abs(z-q))*w(z),-L,L,points=[q],epsabs=1e-13)[0],-L,L,epsabs=1e-13)[0]
        error=max(error,abs(v-self.F))
        assert error<1e-10,(error,c)
        return error
    def blend(self,tau):
        # In u coordinates the auxiliary field satisfies m'=2w-chi*w*m/rho.
        def f(z,a):
            w=max(0.,self.w(z))
            return (2*w-self.chi*w*a[0]/(tau+(1-tau)*w),w*a[0])
        ans=solve_ivp(f,(-self.L,self.L),[0.,0.],method='DOP853',rtol=1.e-12,atol=1.e-14,max_step=.01)
        return ans.y[1,-1]
orig=d.nodes
def nodes(K,grid):
    if isinstance(grid,tuple):
        s,tau=grid
        return s.levels(K,tau)
    return orig(K,grid)
d.nodes=nodes
def main():
    out=[];finite=[];plots=[];err=0
    for chi in sorted(set(list(np.geomspace(.0625,128.,97))+[.25,.5,1.,2.,4.,8.,16.,32.,64.])):
        s=Shape(chi)
        X=d.mean_uniform(chi/2)
        reg=d.limit('reg',chi,0.)
        blend=s.blend(.05)
        assert max(X,reg,blend)<s.F+1e-12
        out.append(dict(chi=chi,t=s.t,k=s.k,L=s.L,A=s.A,d=s.d,S=s.S,
            optimum=s.F,uniform=X,reg=reg,floor05=blend,rel_uniform=100*(s.F/X-1)))
        if chi in (.25,.5,1.,2.,4.,8.,16.,32.,64.):
            err=max(err,s.verify())
            print(f'chi={chi:.2f}, F={s.F:.8f}, U={X:.8f}, gain={100*(s.F/X-1):.5f}%, floor05={blend:.8f}',flush=True)
            for tau in [.1,.05,.01,.001,.0001,.00001]:
                assert s.blend(tau)<s.F+1e-11
            for t in np.linspace(-s.L,s.L,201):
                y=s.y(t);w=s.w(t)
                plots.append(dict(chi=chi,u=t,y=y,w=w,p05=.95*w+.05,semi=8/pi*sqrt(max(0,y*(1-y)))))
            if chi in (1.,2.,4.,8.,16.,32.,64.):
                for n in (32,64,128):
                    K=int(n**2/chi)
                    mean,res=d.exact(K,n,(s,.05))
                    unif,_=d.exact(K,n,'x')
                    finite.append(dict(chi=chi,inv=n,K=K,floor05=mean/n**2,
                       uniform=unif/n**2,rel_uniform=100*(mean/unif-1),diff_limit=100*(blend/X-1),residual=res))
    print('Max error, convolution, norm and value',err)
    d.write('envelope',out)
    d.write('extra_grids',finite)
    d.write('optimal_density',plots)
if __name__=='__main__':main()
