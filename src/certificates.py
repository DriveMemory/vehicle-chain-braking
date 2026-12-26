"""Block-by-block audit of finite resolution bounds, including a half-width heuristic.
This is a secondary calculation, after initial runs. Use with the original site tables."""
from pathlib import Path
import json,sys,math
import pandas as pd
import numpy as np
from extract import SOURCES
from quality import screen

def inputs(g,v,lag):
    B=v*(1/3-1/7)/2
    h=g/v[:,None]
    z=lag-h
    run=np.zeros_like(z,dtype=int)
    for i in range(h.shape[1]):
        run[:,i]=np.where(z[:,i]>=0,1+(run[:,i-1] if i else 0),0)
    return B,z,run.max(1),{'C':(z+np.maximum(z-lag/2,0)**2/h,0*z),
                            'S':(z,B[:,None]*np.maximum(z/lag-lag/(4*B[:,None]),0)**2)}

def required(B,d,w):
    n=d.shape[1]
    viable=np.ones_like(B,dtype=bool)
    R=np.zeros_like(B)
    slack=B.copy()
    for j in range(n):
        a=w[:,j].copy()
        for k in range(j,n):
            a+=d[:,k]
            viable &= a<B
            slack=np.minimum(slack,B-a)
            if k>j:R=np.maximum(R,(k-j)*B/np.maximum(B-a,1e-15))
    return viable,R,slack

def exact_blocks(B,d,w,K):
    n=d.shape[1]
    out=np.full(len(B),n)
    dj=np.floor((d+1.e-12)*K/B[:,None]).astype(int)+1
    wj=np.floor((d+w+1.e-12)*K/B[:,None]).astype(int)+1
    for j in range(n):
        val=wj[:,j].copy()
        for k in range(j,n):
            if j<k:val+=dj[:,k]
            bad=(val>K)&(out>k)
            out[bad]=k
    return out

def stress():
    rng=np.random.default_rng(813127)
    m,n=50000,10
    v=rng.uniform(5,30,m)
    r=rng.uniform(.4,1.5,(m,n))
    g=v[:,None]*(r*rng.uniform(.25,1.8,(m,n)))
    B,z,laws,parts=inputs(g,v,r)
    runs=[]
    for key,(d,w) in parts.items():
        C,R,sl=required(B,d,w)
        for K in (1,2,4,8,16,32):
            grid=np.column_stack([np.zeros(m),np.sort(rng.uniform(size=(m,K-1)),axis=1),np.ones(m)])*B[:,None]
            success=np.ones(m,dtype=bool)
            x=np.zeros_like(B)
            for i in range(n):
                c=np.maximum(x,w[:,i])+d[:,i]
                success &= c<B
                x=np.min(np.where(grid>c[:,None],grid,np.inf),axis=1)
            cert=(R*np.diff(grid,axis=1).max(axis=1)<B)&C
            assert not ((cert&~success)|(~C&success)|(success&(laws>K))).any()
            runs.append(dict(profile=key,K=K,n=n,m=m,viable=int(C.sum()),low=int((C&(laws>K)).sum()),
                             certified=int(cert.sum()),success=int(success.sum())))
    pd.DataFrame(runs).to_csv('checks/irregular_grids.csv',index=False)

def study(tag):
    path=Path('datasets',tag+'_8.npz')
    if not path.exists():return []
    tab=dict(np.load(path))
    g=tab['g']
    data=pd.read_csv('results/road/'+tag+'_cases.csv.gz')
    assert (tab['run']==data.run).all() and (tab['tick']==data.tick).all()
    assert (tab['id']==data[['id_'+str(j) for j in range(9)]].values).all()
    df=data[['source','run','tick','lane','lead']].copy()
    df['strict_geometry']=screen(tag,tab)
    B,z,L,families=inputs(g,np.median(tab['v'],axis=1),np.ones_like(g))
    df['longest_run']=L
    out=[]
    for key,(d,w) in families.items():
        C,R,sl=required(B,d,w)
        assert np.array_equal(C,data[key]==8)
        df['lambda_'+key]=np.where(C,R,np.nan)
        df['slack_'+key]=sl
        for K in [1,2,4,8,16,32]:
            count=exact_blocks(B,d,w,K)
            actual=data['D' if K==1 else ('C' if key=='C' else 'Sx')+str(K)].values
            assert (actual==count).all(),(tag,key,K,(actual!=count).sum())
            ok=count==8
            lo=L>K
            hi=K>R
            pred=2*K>R
            assert not (C&hi&(~ok)).any() and not (ok&lo).any()
            for name,filter in [('point',np.ones(len(g),dtype=bool)),('lane',df.strict_geometry.values)]:
                a=filter & C
                def k(x):return int((a&x).sum())
                out.append(dict(source=tag,screen=name,family=key,K=K,total=int(filter.sum()),continuous=int(a.sum()),
                   success=k(ok),failed=k(~ok),forced_fail=k(lo),guaranteed=k(hi),undecided=k(~lo&~hi),
                   half_success=k(pred),false_pass=k(pred&~ok),false_fail=k(~pred&ok),
                   half_contradicts_lower=k(pred&lo)))
    df.to_csv('results/road/'+tag+'_certificates.csv.gz',index=False,float_format='%.15g',
        compression=dict(method='gzip',compresslevel=6,mtime=0))
    return out
if __name__=='__main__':
    stress()
    rows=[]
    for site in (sys.argv[1:] or SOURCES):
        rows.extend(study(site))
    p=pd.DataFrame(rows)
    print(p.query("source in ('I80','US101') and screen=='point' and family=='C'").to_string(index=False))
    if len(sys.argv)==1:p.to_csv('results/certificates.csv',index=False)

