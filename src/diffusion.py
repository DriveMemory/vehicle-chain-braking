"""Independent first-passage tests. All variables of the chain in this file are dimensionless."""
from pathlib import Path
import json, csv, math
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp,quad
from scipy.optimize import brentq
from scipy.sparse import csr_matrix,eye
from scipy.sparse.linalg import spsolve
from scipy.linalg import solve_banded
OUT=Path('results')
OUT.mkdir(exist_ok=True)
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def primitive(y):
    z=y-.5
    return .5*(z*np.sqrt(.26-z**2)+.26*np.arcsin(z/np.sqrt(.26)))
Z=2*primitive(1.)
def nodes(K,grid):
    u=np.linspace(0.,1.,K+1)
    if grid in ('x','near'):return u
    if grid=='b':return 7*u/(3+4*u)
    if grid=='s':return u**2
    if grid=='reg':
        l=np.zeros_like(u);r=l+1
        for k in range(54):
            y=(l+r)*.5
            mask=primitive(y)<Z*(u-.5)
            l=np.where(mask,y,l);r=np.where(mask,r,y)
        y=(r+l)/2
        y[0]=0.;y[-1]=1.
        return y
    raise ValueError(grid)
def width(grid,y):
    if grid=='x':return 1.
    if grid in ('near','continuous'):return 0.
    if grid=='b':return (7-4*y)**2/21
    if grid=='s':return 2*math.sqrt(y)
    if grid=='reg':return Z/math.sqrt(y*(1-y)+.01)
    raise ValueError(grid)
def limit(grid,chi,alpha=0.):
    sol=solve_ivp(lambda y,u:(2-(2*alpha+chi*width(grid,y))*u[0],u[0]),(0.,1.),[0.,0.],
                  method='DOP853',rtol=4e-13,atol=1.5e-14,max_step=.01)
    assert sol.success
    return sol.y[1,-1]
def mean_uniform(mu):
    return (2*mu+math.expm1(-2*mu))/(2*mu**2) if mu!=0 else 1.
def survival(t,mu):
    assert mu>=0
    value=0.
    for k in range(64):
        a=(k+.5)*math.pi
        q=a if not mu else brentq(lambda u:u*math.cos(u)+mu*math.sin(u),a,(k+1)*math.pi)
        value+=math.sin(q)*math.exp(mu-(mu**2+q**2)*t/2)*q/(mu**2+q**2)/(.5-math.sin(2*q)/(4*q))
    return value
def cdf(x,law):
    if law=='U':return np.clip(.5+x/math.sqrt(12),0.,1.)
    assert law=='T'
    t=.5*np.clip(1.-abs(x)/math.sqrt(6),0.,1.)**2
    return np.where(x<0,t,1-t)
def exact(K,inv,grid,law='U',alpha=0.,keep=False):
    # Includes the state exactly on y=1. A subsequent transition can kill the path.
    y=nodes(K,grid)
    assert y[0]==0. and y[-1]==1. and min(np.diff(y))>0
    upp=y+.5/K if grid=='near' else y
    b=math.sqrt(3. if law=='U' else 6.)/inv
    mu=alpha/(inv**2)
    assert (b+mu)*2<=.125+1e-14
    lo=np.searchsorted(upp,y+mu-b,side='right')
    hi=np.minimum(K,np.searchsorted(upp,y+mu+b,side='left'))
    ptr=np.r_[0,np.cumsum(hi-lo+1)]
    steps=np.arange(K+1)
    lower=max(steps-lo);upper=max(hi-steps)
    rr=np.repeat(steps.astype('int32'),hi-lo+1)
    cc=(lo[rr]+np.arange(ptr[-1])-ptr[rr]).astype('int32')
    # Exact interval masses: zero cell includes all moves below the reflecting wall.
    x=cdf((upp[cc]-y[rr]-mu)*inv,law)
    p=x-np.where(cc>0,cdf((upp[np.maximum(cc-1,0)]-y[rr]-mu)*inv,law),0.)
    assert p.min()>=-1e-13
    Q=csr_matrix((p,cc,ptr),shape=(K+1,K+1))
    assert max(abs(np.asarray(Q.sum(axis=1)).ravel()-cdf((upp[-1]-y-mu)*inv,law)))<2e-12
    del x,rr,cc
    A=eye(K+1,format="csr")-Q
    if (lower+upper+1)*(K+1)<10000000 and max(lower,upper)<500:
        ij=A.tocoo()
        band=np.zeros((lower+upper+1,K+1))
        band[upper+ij.row-ij.col,ij.col]=ij.data
        v=solve_banded((lower,upper),band,np.ones(K+1),overwrite_ab=True)
    else:
        v=spsolve(A.tocsc(),np.ones(K+1),permc_spec='NATURAL',use_umfpack=False)
    err=max(abs(A@v-1.))
    assert err<2e-8 and min(v)>=1.-1e-10,err
    if keep:return v[0],err,Q
    return v[0],err

@njit(cache=True)
def mc(M,inv,law,alpha,seed,K,kind,levels):
    np.random.seed(seed)
    out=np.zeros(M,np.int64)
    for j in range(M):
        y=0.;k=0
        for step in range(1,10000000):
            z=math.sqrt(3.)*(2*np.random.random()-1.) if law==0 else math.sqrt(6.)*(np.random.random()-np.random.random())
            d=z/inv+alpha/(inv*inv)
            if kind==0:
                k=max(0,k+int(math.floor(K*d))+1)
                if k>K:break
            elif kind==1:
                k=max(0,k+int(math.floor(K*d+.5)))
                if k>K:break
            elif kind==2:
                y=max(0.,y+d)
                if y>=1.:break
            else:
                u=y+d
                if u>=1.:break
                a=0;b=K
                while a<b:
                    it=(a+b)//2
                    if levels[it]>u:b=it
                    else:a=it+1
                y=levels[a]
        else:raise RuntimeError('time cap')
        out[j]=step
    return out
def factorial():
    out=[]
    for invs,law,alphas,grids,chilist in [
        ([32,48,64,96,128],'U',[0.],['x','b','reg','s','near'],[1,2,4,8,16,32,64]),
        ([32,48,64,96,128],'U',[-1.,1.],['x'],[1,2,4,8]),
        ([48,64,96,128],'T',[0.],['x','b','s','reg'],[1,2,4,8]),
        ([32,48,64,96],'U',[0.],['x','b','s','reg'],[.5]),
        ([32,48,64],'U',[0.],['x','b','s','reg'],[.25])]:
        for inv in invs:
            for chi in chilist:
                K=int(inv**2/chi)
                for alpha in alphas:
                    for g in grids:
                        lim=limit(g,chi,alpha)
                        if g=='x':assert abs(lim-mean_uniform(alpha+chi/2))<5e-12
                        m,err=exact(K,inv,g,law,alpha)
                        out.append(dict(law=law,alpha=alpha,inv=inv,chi=chi,K=K,grid=g,mean=m,
                             scaled=m/inv**2,limit=lim,rel_pct=100*(m/inv**2/lim-1),residual=err))
            print(law,invs,inv,'cumulative',len(out),flush=True)
    write('finite',out)
    return out
def curves():
    out=[]
    for g in ['x','b','reg','s']:
        slope=quad(lambda y:2*y*(1-y)*width(g,y),0,1,epsabs=1e-12,epsrel=1e-12)[0]
        print('slope',g,slope)
        for chi in np.geomspace(.0625,128,128):
            lim=limit(g,chi)
            out.append(dict(grid=g,chi=chi,limit=lim,slope=slope,high_chi=2/chi))
    write('asymptotes',out)
    out=[]
    for k in (1,2,4,8,16,32):
        for inv in [32,64,128,256,512,1024,2048]:
            m,e=exact(k,inv,'x')
            if k*math.sqrt(3)<inv:assert abs(m-2*(k+1))<1e-10
            out.append(dict(K=k,inv=inv,mean=m,lattice=2*(k+1)))
    for inv in range(32,1025,32):
        k=4*inv
        m,e=exact(k,inv,'x')
        out.append(dict(K=k,inv=inv,mean=m,lattice=2*(k+1)))
    write('coarse',out)

def simulate(rows):
    out=[];dis=[]
    laws={ (a['law'],a['inv'],a['chi'],a['grid'],a['alpha']):a for a in rows}
    for law,inv,g,alpha,chis,M in [
        ('U',32,'x',0.,[1,2,4,8],100000),('U',64,'x',0.,[1,2,4,8],100000),
        ('U',128,'x',0.,[2,8],30000),('U',48,'near',0.,[1,4],25000),
        ('U',32,'b',0.,[1,8],32000),('U',32,'s',0.,[1,8],32000),
        ('U',32,'reg',0.,[1,8],32000),('U',32,'x',-1.,[1,4],50000),
        ('U',32,'x',1.,[1,4],50000),('T',48,'x',0.,[1,4],50000),
        ('U',32,'continuous',0.,[0],100000),('U',64,'continuous',0.,[0],100000),
        ('U',96,'continuous',0.,[0],50000),('U',128,'continuous',0.,[0],25000)]:
        for chi in chis:
            l=laws.get((law,inv,chi,g,alpha))
            K=l['K'] if l else 0
            mean=l['mean'] if l else None
            seed=20261226+len(out)*1487
            levels=nodes(K,g) if K else np.empty(0)
            kind={'x':0,'near':1,'continuous':2}.get(g,3)
            first=mc(M,inv,0 if law=="U" else 1,alpha,seed,K,kind,levels)
            x=first/inv**2
            se=x.std(ddof=1)/math.sqrt(M)
            dev=(x.mean()-mean/inv**2)/se if K else None
            out.append(dict(law=law,alpha=alpha,inv=inv,grid=g,K=K,chi=chi,M=M,seed=seed,
                       limit=limit(g,chi,alpha),sample=x.mean(),SE=se,exact=mean/inv**2 if K else None,
                       deviation_in_SE=dev,max_steps=first.max()))
            print('MC',g,inv,chi,M,round(x.mean(),6),round(dev,3) if K else None,flush=True)
            if (g=='x' and inv==32 and law=='U' and alpha==0.) or g=='continuous' and inv==32:
                if K:
                    _,_,Q=exact(K,inv,g,keep=True)
                    u=np.ones(K+1)
                ticks=0
                for t in np.arange(1,129)/64:
                    target=round(t*inv**2)
                    if K:
                        while ticks<target:u=Q@u;ticks+=1
                    S=(first>target).mean()
                    dis.append(dict(chi=chi,t=t,lim=survival(t,chi/2),mc=S,exact=u[0] if K else None,SE=math.sqrt(S*(1-S)/M)))
    write('montecarlo',out)
    write('distribution',dis)
    assert max(abs(a['deviation_in_SE']) for a in out if a['K'])<5
if __name__=='__main__':
    rows=factorial()
    curves()
    simulate(rows)
