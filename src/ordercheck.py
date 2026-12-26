"""Post-derivation checks on exact order counts and threshold witnesses; no Monte Carlo."""
from pathlib import Path
import math,sys,itertools
import pandas as pd
import numpy as np
from extract import SOURCES, OUT
from roads import simulate,formula,clock_res
D=Path('results/road')
def counts(H,R):
    if H>R+1:return 0
    cases=math.factorial(8)
    a,b=divmod(cases*math.comb(R+1,H),math.comb(H+R,H))
    assert b==0
    return a
def check(tag):
    if not (OUT/f'{tag}_8.npz').exists():return None
    a=dict(np.load(OUT/f'{tag}_8.npz',allow_pickle=False))
    p=pd.read_csv(D/f'{tag}_cases.csv.gz')
    assert (a['id'][:,0]==p.lead).all() and (a['tick']==p.tick).all() and (a['run']==p.run).all()
    v=np.median(a['v'],axis=1);B=v*(1/3.-1/7.)/2
    h=a['g']/v[:,None];z=1-h
    inc=z+np.maximum(.5-h,0)**2/h
    w=B[:,None]*np.maximum(z-.25/B[:,None],0.)**2
    # The two continuous tests are maxima of block costs over every contiguous subword.
    peak=np.zeros((len(p),3))
    first=np.zeros((len(p),3),int)+8
    for i in range(8):
        for j in range(i+1,9):
            for k,val in enumerate([inc[:,i:j].sum(1),w[:,i]+z[:,i:j].sum(1),z[:,i:j].sum(1)]):
                peak[:,k]=np.maximum(peak[:,k],val)
                f=val>=B-1.e-12
                first[f,k]=np.minimum(first[f,k],j-1)
    for k,name in enumerate(['C','S','H']):
        assert np.array_equal(first[:,k],p[name]),(tag,name)
    # The all-permutation support uses only the multiset. Every permutation either can
    # or cannot survive according to a sharp analytic upper envelope of the worst prefix.
    worst_c=np.maximum(inc,0.).sum(1)
    worst_s=np.maximum(z,0.).sum(1)+w.max(1)
    for key,u in [('C',worst_c),('S',worst_s)]:
        assert ((p['perm_'+key]==40320)==(u<B-1e-12)).all()
    H=(inc>=-1e-12).sum(1)
    R=(inc<-B[:,None]-1e-12).sum(1)
    fatal=(inc>=B[:,None]-1e-12).any(1)
    assert (fatal==((z+w)>=B[:,None]-1e-12).any(1)).all()
    perm=np.array([counts(int(j),int(k)) for j,k in zip(H,R)])
    perm[fatal]=0
    assert (perm==p.perm_D).all()
    # K=1, actual order, two hits without a reset
    d=np.full(len(p),8)
    for ii,row in enumerate(inc):
        armed=False
        for j,u in enumerate(row):
            if u>=B[ii]-1e-12 or (u>=-1e-12 and armed):d[ii]=j;break
            if u < -B[ii]-1e-12:armed=False
            if u>=-1e-12:armed=True
    assert np.array_equal(d,p.D)
    bound=(H<=R+1)&~fatal
    assert ((p.perm_D>0)==bound).all()
    # Matched endpoint diagnostic and mismatches by transient mechanism.
    T=a['v'].shape
    r=np.ones_like(z)
    wide=formula(a['g'],v,r,True)
    for k in wide:assert np.array_equal(wide[k],p[k])
    m=wide['matchT']==8;t=p['T'].to_numpy()==8
    assert np.all(wide['HT']>=wide['matchT'])
    assert np.all(wide['HT']>=wide['T'])
    # Verify coefficients with the exact prescribed starts for every fixed clock.
    from kinematics import bulk
    speeds=np.broadcast_to(v[:,None],T).copy()
    for step in [.1,.2,.4]:
        x=clock_res(a['g'],v,r,3.,7.,step,2)
        y,_=bulk(a['g'],speeds,r,3.,7.,1,0,0,0.,step)
        assert np.array_equal(x,y),(tag,step)
    return dict(site=tag,N=len(p),fatal=fatal.sum(),no_permutation=((H>R+1)&~fatal).sum(),
            order_failure=((d<8)&bound).sum(),order_dependent=((H>=2)&bound).sum(),
            rescued_order=((d<8)&bound&(p['T']==8)).sum(),
            matchT_counterparts=(m!=t).sum(),terminal_accepts_more=(wide['HT']==8).sum()-t.sum(),
            always_C=count(worst_c<B-1e-12),always_S=count(worst_s<B-1e-12),
            D_check_errors=count(perm!=p.perm_D),first_check_errors=count(first[:,0]!=p.C))
def count(q):return int(np.sum(q))
if __name__=='__main__':
    out=[]
    for key in sys.argv[1:] or list(SOURCES):
        res=check(key)
        if res is not None:
            out.append(res)
            print(res,flush=True)
    if len(sys.argv)==1:pd.DataFrame(out).to_csv('results/ordercheck.csv',index=False)
