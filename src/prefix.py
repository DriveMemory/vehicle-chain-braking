"""Restricted mean feasible prefix and exact without-replacement reference.
No new data selection. Cross-check by two independent integer counts.
"""
from functools import lru_cache
from pathlib import Path
from math import comb,factorial
import numpy as np
import pandas as pd
from roads import formula,simulate,SOURCES
from kinematics import build,clearance
from numba import njit

@lru_cache(None)
def count_dp(u,w,m,horizon,high):
    # Count successful ordered samples, with distinct labels; impossible links kill.
    if horizon==0:return 1
    tot=0
    if u and not high:
        tot+=u*count_dp(u-1,w,m,horizon-1,True)
    if w:
        tot+=w*count_dp(u,w-1,m,horizon-1,False)
    if m:
        tot+=m*count_dp(u,w,m-1,horizon-1,high)
    return tot

@lru_cache(None)
def counts(n,u,w,m):
    assert u+w+m<=n
    out=[]
    for k in range(n+1):
        num=0
        for a in range(min(u,k)+1):
            for b in range(min(w,k-a)+1):
                z=k-a-b
                if z>m:continue
                num+=comb(u,a)*comb(w,b)*comb(m,z)*comb(b+1,a)*(factorial(k)//comb(a+b,a))
        assert num==count_dp(u,w,m,k,False)
        out.append(num*factorial(n-k))
    assert out[0]==factorial(n)
    assert np.all(np.diff(out)<=0)
    return out

@njit(cache=True)
def transitions(v,gap):
    low=np.zeros((9,5))
    high=np.zeros((9,5))
    q1=np.zeros((9,5))
    q2=np.zeros((9,5))
    a=build(low,v,0.,3.,3.,0.,0.)
    b=build(high,v,0.,7.,7.,0.,0.)
    c=build(q1,v,1.,3.,3.,0.,0.)
    d=build(q2,v,1.,7.,7.,0.,0.)
    H=R=M=0
    for g in gap:
        if clearance(low,a,q2,d,g)<=1.e-9:continue
        if clearance(low,a,q1,c,g)<=1.e-9:H+=1
        elif clearance(high,b,q1,c,g)>1.e-9:R+=1
        else:M+=1
    return H,R,M

def main():
    details=[]
    totals=[]
    for s in SOURCES:
        for n in [8,16]:
            f=Path('datasets',s+'_'+str(n)+'.npz')
            if not f.exists():continue
            tab=np.load(f,allow_pickle=False)
            g=tab['g']
            v=np.median(tab['v'],axis=1)
            policy=formula(g,v,np.ones_like(g),wide=True)
            d={k:policy[k].astype(int) for k in ['C','D','S','T','equiX','matchT']}
            segment=simulate(g,np.broadcast_to(v[:,None],tab['v'].shape).copy(),np.ones_like(g))
            for name in ['C','D','S','T']:
                assert np.array_equal(d[name],segment[name]),(s,n,name)
            for key in d:
                assert np.all(d[key]>=d['D'])
                assert np.array_equal(d[key]>=1,d['D']>=1)
            assert np.all(d['C']>=d['equiX']) and np.all(d['S']>=d['T'])
            # Independent physical classification of each link, then integer counting
            perm=np.array([counts(n,*transitions(speed,vec)) for speed,vec in zip(v,g)],dtype=np.int64)
            if n==8:
                z=pd.read_csv('results/road/'+s+'_cases.csv.gz')
                assert np.array_equal(perm[:,-1],z.perm_D.to_numpy())
                for name in d:
                    assert np.array_equal(d[name],z[name].to_numpy())
            steps=perm.sum(axis=0)
            denom=factorial(n)*len(g)
            values={k:a.sum()/len(g) for k,a in d.items()}
            for k in range(n+1):
                t={name:int((x>=k).sum()) for name,x in d.items()}
                details.append(dict(source=s,n=n,N=len(g),k=k,**t,successful_permutations=steps[k],
                                    total_permutations=denom,shuffled=steps[k]/denom))
            for key in d:
                assert sum(j[key] for j in details[-n:])==d[key].sum()
            totals.append(dict(source=s,n=n,N=len(g),**values,shuffled=steps[1:].sum()/denom,
                     t_minus_d=(d['T']-d['D']).mean(),x_minus_d=(d['equiX']-d['D']).mean(),
                     T_extends=(d['T']>d['D']).sum(),X_extends=(d['equiX']>d['D']).sum(),
                     T_longer_X=(d['T']>d['equiX']).sum(),X_longer_T=(d['equiX']>d['T']).sum()))
    a=pd.DataFrame(details)
    b=pd.DataFrame(totals)
    for label,frame in [('restricted',b),('prefix_survival',a)]:
        frame.to_csv('results/'+label+'.csv',index=False,float_format='%.15g')
    print(b.round(4).to_string(index=False))
    print('distinct category conditions',counts.cache_info())
if __name__=='__main__':main()
