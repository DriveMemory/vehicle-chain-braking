"""Transfer of the density floor to finite, low-resolution grids.
Includes exact moving-contact transition thresholds, stochastic and recorded-gap checks.
See analysis/low_resolution.md. No selection on finite outcomes.
"""
import sys,math,json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from kinematics import critical,build,clearance
from capped import Floor,Shape
from minimax import evalgrid,SOURCES

CHI=8.
GAMMA=1.25
@njit(cache=True)
def physical(y0,y1,switch):
    # Independent of the reserve recursion. v=21, r=1, a=3, b=7, B=2.
    P=np.zeros((9,5));Q=np.zeros((9,5))
    if switch:
        j0=build(P,21.,0.,3.,7.,7.*(1-math.sqrt(y0)),0.)
        j1=build(Q,21.,1.,3.,7.,7.*(1-math.sqrt(y1)),0.)
    else:
        b0=1/((1-y0)/3.+y0/7.)
        b1=1/((1-y1)/3.+y1/7.)
        j0=build(P,21.,0.,b0,b0,0.,0.)
        j1=build(Q,21.,1.,b1,b1,0.,0.)
    return -clearance(P,j0,Q,j1,0.)/21.

@njit(cache=True)
def check_all(nodes,limit,switch):
    worst=0.
    for i,y in enumerate(nodes):
        for j,z in enumerate(nodes):
            worst=max(worst,abs(limit[i,j]-(1-physical(y,z,switch))/2))
    return worst

def matrix(nodes,inv,mode):
    # Compare standardized gap draws to (r-D)/B. D is maximum approach divided by v.
    a=nodes[:,None];b=nodes[None,:]
    delta=b-a
    if mode=='C':
        lim=delta.copy()
        j=delta>.25
        lim[j]=.5-1/(16*delta[j])
    elif mode=='S':
        q=np.sqrt(b)
        lim=np.where(q-np.sqrt(a)>.25,.5*q-.0625,delta)
    else:
        assert mode=='End'
        lim=delta
    err=check_all(nodes,lim,mode=='S') if mode!='End' else float('nan')
    assert mode=='End' or err<1.e-12,err
    cdf=np.clip(.5+lim*inv/(2*math.sqrt(3)),0.,1.)
    Q=np.diff(cdf,axis=1,prepend=0.)
    assert Q.min()>=-1.e-13 and Q.sum(1).max()<=1+1.e-13
    assert np.max(abs(Q.sum(1)-cdf[:,-1]))<1.e-13
    I=np.eye(len(nodes))-Q
    v=np.linalg.solve(I,np.ones(len(nodes)))
    resid=max(abs(I@v-1.))
    assert resid<1.e-10 and min(v)>0
    var=np.linalg.solve(I,2*v-1)-v*v
    assert min(var)>0
    return float(v[0]),float(var[0]),float(resid),err

@njit(cache=True)
def empirical(nodes,inv,switch,seed,rep):
    # Independent evaluation from the required predecessor demand, no pair matrices.
    np.random.seed(seed)
    val=np.empty(rep,dtype=np.int64)
    w=math.sqrt(3)/inv
    xgrid=2*nodes
    for i in range(rep):
        x=0.
        l=0
        while True:
            h=1.-2*w*(2*np.random.random()-1.)
            z=critical(x,2.,h,1.,switch)
            l+=1
            if z>=2:break
            x=xgrid[np.searchsorted(xgrid,z,side='right')]
            assert l<1000000
        val[i]=l
    return val

def grids(K,capped,unlimited):
    X=np.linspace(0.,1.,K+1)
    L=unlimited.levels(K,.05)
    G=capped.levels(K)
    # All three shapes are symmetric about 1/2 on the common coordinate.
    for t in (X,L,G):
        assert np.max(abs(t+t[::-1]-1))<2e-13
    if K==2:L=G=X
    return [('x',X),('bounded',G),('mixture',L)]

def synthetic(f,u):
    result=[]
    for K in (2,4,8,16,32,64,128,256):
        inv=math.sqrt(K*CHI)
        assert 2*math.sqrt(3)<inv
        for c,family in enumerate(('C','S','End')):
            for gi,(label,x) in enumerate(grids(K,f,u)):
                v,var,resid,err=matrix(x,inv,family)
                if label=='x':base=v
                row=dict(K=K,family=family,shape=label,inv=inv,mean=v,variance=var,scaled=v/inv**2,
                        gain_pct=100*(v/base-1),width=K*max(np.diff(x)),max_residual=resid,
                        max_threshold_error=err)
                if K in (2,4,8,32) and family!='End':
                    seed=882910+10*K+3*c+gi
                    sample=empirical(x,inv,c,seed,50000)
                    avg=sample.mean()
                    se=sample.std(ddof=1)/np.sqrt(len(sample))
                    row.update(seed=seed,paths=len(sample),sim_avg=avg,se=se,sum_links=int(sum(sample)),
                               sim_deviation_se=(avg-v)/se)
                result.append(row)
    df=pd.DataFrame(result)
    df.to_csv('results/small_grid.csv',index=False,float_format='%.14g')
    k=df.pivot(index='K',columns=['family','shape'],values='gain_pct')
    print(k.to_string())
    a=df.pivot(index='K',columns=['family','shape'],values='mean')
    for g in ('x','mixture','bounded'):
        assert np.all(a['C',g]<=a['End',g]+1.e-11)
        assert np.all(a['S',g]<=a['End',g]+1.e-11)
        for t in ('S','C'):assert np.max(abs(a[t,g].loc[128:]-a['End',g].loc[128:]))<1.e-10
    print('motion cutoffs',int(6*sum((i+1)**2 for i in df.K.unique())),
          df.max_threshold_error.max(),'matrix residual',df.max_residual.max())
    z=df.loc[df.sim_deviation_se.abs().idxmax()]
    print('largest simulation discrepancy',z[['K','family','shape','sim_deviation_se']].to_dict())

def finite(f):
    out=[]
    control=pd.read_csv('results/minimax.csv')
    for tag in SOURCES:
        raw=np.load('datasets/'+tag+'_8.npz')
        limit=pd.read_csv('results/road/'+tag+'_limits.csv.gz')
        v=np.median(raw['v'],axis=1)
        B=v*(1/3.-1/7.)/2.
        g=raw['g']/v[:,None]
        for i,name in enumerate(('C','S')):
            c=limit[name].to_numpy()
            for K in (2,4,8,16,32):
                X=np.linspace(0.,1.,K+1)
                G=f.levels(K)
                if K==2:G=X
                base=evalgrid(g,B,i,X)
                prop=evalgrid(g,B,i,G)
                ref=control[(control.source==tag)&(control['family']==name)&(control['K']==K)&(control['shape']=='x')].iloc[0]
                r0=base>1.+1.e-12
                r1=prop>1.+1.e-12
                assert r0.sum()==ref.passed and abs(np.mean(c-base)-ref.mean_delay_loss)<1.e-10
                width=max(np.diff(G))
                ceiling=B*width*7./8.
                assert np.all(c-prop>=-1.e-10) and np.all(c-prop<=ceiling+1.e-10)
                assert width*K<=GAMMA+1.e-12
                out.append(dict(source=tag,family=name,K=K,total=len(base),passed=r1.sum(),x_passed=r0.sum(),
                   only_bounded=(r1&~r0).sum(),only_x=(r0&~r1).sum(),mean_width_ratio=width*K,
                   mean_loss=(c-prop).mean(),mean_x_loss=(c-base).mean(),mean_bound=ceiling.mean(),
                   gain_ms=1000*np.mean(prop-base),threshold_higher=(prop>base+1.e-9).sum(),
                   threshold_lower=(prop<base-1.e-9).sum(),max_excess_loss=np.max(c-prop-ceiling)))
    df=pd.DataFrame(out)
    df.to_csv('results/cap_roads.csv',index=False,float_format='%.14g')
    print('threshold gain (ms)')
    print(df.pivot(index=['source','family'],columns='K',values='gain_ms').round(3).to_string())

if __name__=='__main__':
    cap=Floor(CHI,GAMMA)
    if sys.argv[1:]!=['traffic']:synthetic(cap,Shape(CHI))
    if sys.argv[1:]!=['synthetic']:finite(cap)

