"""Independent follow-up checks for the most discordant finite simulation and the
last continuous point. No changes to the samples reported by diffusion.py."""
from pathlib import Path
import csv,math,os
import numpy as np
from numba import njit
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.integrate import quad

def write(file,rows):
    with Path("results",file+".csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def collocate(m,q):
    # v(y) = 1 + ((r-y)+ v(0) + int_[max(0,y-r),min(1,y+r)] v(t)dt)/(2r)
    # Use piecewise linear v. Shift by r maps interior knots exactly onto knots.
    radius=math.sqrt(3.)/m
    x=np.arange(math.floor(q/radius)+1)*(radius/q)
    grid=np.sort(np.r_[x,1.-x])
    width=np.diff(grid)
    size=len(grid)
    assert min(width)>1.e-10
    span=2*q+1
    bands=np.zeros((2*span+1,size))
    bands[span]=1.
    for i,z in enumerate(grid):
        lo=max(i-2*q,0)
        hi=min(i+2*q,size-1)
        assert abs(grid[lo]-max(0.,z-radius))<2.e-15
        assert abs(grid[hi]-min(1.,z+radius))<2.e-15
        j=np.arange(lo,hi)
        rad=width[j]/(4*radius)
        bands[span+i-j,j]-=rad
        bands[span+i-j-1,j+1]-=rad
        if z<radius:
            bands[span+i,0]-=(radius-z)/(2*radius)
    v=solve_banded((span,span),bands,np.ones(size),overwrite_ab=True)
    assert min(v)>0 and max(np.diff(v))<0
    # Reconstruct cumulative integrals independently in extended precision.
    grid=grid.astype(np.longdouble)
    v=v.astype(np.longdouble)
    h=np.diff(grid)
    summ=np.r_[0.,np.cumsum(h*(v[1:]+v[:-1])/2)]
    def antideriv(t):
        y=np.clip(t,0.,1.)
        j=np.minimum(np.searchsorted(grid,y,side='right')-1,size-2)
        r=y-grid[j]
        return summ[j]+r*v[j]+r**2*(v[j+1]-v[j])/(2*h[j])+v[0]*np.minimum(t,0.)
    def res(t,z):
        return z-1.-(antideriv(t+radius)-antideriv(t-radius))/(2*radius)
    re=res(grid,v)
    rm=res((grid[1:]+grid[:-1])/2,(v[1:]+v[:-1])/2)
    # Quadratic residual on each interval, parameter in [0,1].
    c=re[:-1]
    a=2*(re[:-1]+re[1:]-2*rm)
    b=re[1:]-c-a
    t=np.clip(-b/np.where(a!=0,2*a,1),0,1)
    e=max(np.abs(re).max(),np.abs(rm).max(),np.abs(a*t*t+b*t+c).max())
    assert max(abs(re))<5e-8
    scaled=v[0]/m**2
    # Large residuals on the coarsest mesh need not give a finite upper estimate.
    return dict(inv=m,subcells=q,points=size,estimate=float(scaled),
                residual=float(e),knot_residual=float(max(abs(re))),
                lower=float(scaled/(1+e)),upper=float(scaled/(1-e)) if e<1 else math.inf)

@njit(cache=True)
def sample(gen,levels,n,m):
    x=np.empty(n,np.int64)
    amp=np.sqrt(3.)/m
    for j in range(n):
        y=0.
        k=0
        while True:
            k+=1
            v=gen.uniform(-amp,amp)+y
            if v>=1.:break
            if v<0.:
                y=0.
            elif levels.size:
                y=levels[np.searchsorted(levels,v,side='right')]
            else:
                y=v
        x[j]=k
    return x/(m*m)

def intervals(K):
    # Numerical inverse via direct quadrature instead of primitive/bisection.
    def F(z):
        return quad(lambda y:math.sqrt(.01+y*(1-y)),0.,z,epsabs=1e-14,epsrel=5e-13)[0]
    norm=F(1.)
    return np.r_[0.,[brentq(lambda u:F(u)-i*norm/K,0.,1.,xtol=1e-14) for i in range(1,K)],1.]

def main():
    rows=[]
    for m in (32,64,96,128):
        for q in (4,8,16,24,48,96):
            v=collocate(m,q)
            rows.append(v)
        print(rows[-1],flush=True)
        assert rows[-1]["residual"]<.01
        assert max(i['lower'] for i in rows[-6:])<min(i['upper'] for i in rows[-6:])
    write("continuous",rows)
    print("Integral curves completed",flush=True)
    with open("results/montecarlo.csv") as f:
        old={(a['grid'],int(a['inv']),int(a['K'])):a for a in csv.DictReader(f)}
    out=[]
    for grid,m,K,seed in [('reg',32,128,508180923),('continuous',128,0,102103570)]:
        previous=old[grid,m,K]
        truth=float(previous['exact']) if K else rows[-1]['estimate']
        z=sample(np.random.Generator(np.random.PCG64(seed)),intervals(K) if K else np.empty(0),200000,m)
        e=z.std(ddof=1)/math.sqrt(len(z))
        out.append(dict(grid=grid,inv=m,K=K,seed=seed,M=len(z),mean=z.mean(),se=e,
            reference=truth,standardized=(z.mean()-truth)/e,
            old_mean=float(previous['sample']),old_se=float(previous['SE']),
            old_standardized=(float(previous['sample'])-truth)/float(previous['SE'])))
        print(out[-1],flush=True)
    write("followup",out)
if __name__=="__main__":main()
