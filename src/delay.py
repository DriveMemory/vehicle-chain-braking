"""Continuous thresholds in the common inter-onset lag.
The dynamic program uses pairwise trajectory intersections in lag rather than x.
"""
import sys
from pathlib import Path
import math
import json
import numpy as np
from numba import njit
import pandas as pd
from extract import SOURCES
from kinematics import reserve,critical
from quality import screen
from roads import clock_res

@njit(cache=True)
def pairlim(h,B,x,y,old,new,switch):
    # x -> y in saved time. old/new denote switch speed fractions.
    # A nonpositive answer means no positive delay fits this pair.
    dif=y-x
    if switch:
        if new>old and h<B*(new-old)*(2-new-old):
            u=1-new
            return 2*h/(math.sqrt(u*u+h/B)+u)
    elif h<dif:
        return 2*math.sqrt(h*dif)
    return h+dif

@njit(cache=True)
def bottleneck(h,B,switch,y,q):
    K=len(y)
    active=np.zeros(K)
    active[0]=math.inf
    for i in range(len(h)):
        nextval=np.zeros(K)
        for j in range(K):
            for k in range(K):
                if active[k]<=nextval[j]:continue
                bound=pairlim(h[i],B,y[k],y[j],q[k],q[j],switch)
                nextval[j]=max(nextval[j],min(active[k],bound))
        active=nextval
    return np.max(active)

@njit(cache=True)
def directD(h,B):
    a=math.inf;b=math.inf
    for i in range(len(h)):
        a=min(a,h[i]+B if h[i]>=B else 2*math.sqrt(B*h[i]))
        u=h[i]
        for j in range(i+1,len(h)):
            b=min(b,max(u,h[j]))
            u=max(u,h[j]-B)
    return min(a,b),a,b

@njit(cache=True)
def roots(g,v,clock):
    h=g/v;B=v*(1/3.-1/7.)/2.
    out=np.zeros(11)
    # C D S T X B M r_single r_pair T_0.1 T_0.4
    K=int(math.ceil((v/3.)/clock))
    q=np.maximum(0.,1.-np.arange(K,-1,-1)*clock/(v/3.))
    z=B*q*q
    y=np.linspace(0.,B,K+1)
    L=np.array([0.,B])
    out[1],out[7],out[8]=directD(h,B)
    assert abs(out[1]-bottleneck(h,B,False,L,L))<1e-10
    out[3]=bottleneck(h,B,True,z,q)
    out[4]=bottleneck(h,B,False,y,y)
    out[5]=bottleneck(h,B,False,7.*y/(3.+4.*y/B),y)
    out[6]=bottleneck(h,B,False,z,q)
    for m in (0,1):
        lo=0.;hi=h.min()+B+1.
        for j in range(56):
            d=(lo+hi)/2.
            x=0.
            for link in h:
                x=max(0.,critical(x,B,link,d,m))
                if x>=B:break
            if x>=B:hi=d
            else:lo=d
        out[2*m]=(lo+hi)/2.
    for k in (0,1):
        c2=clock*(.5 if k==0 else 2.)
        K2=int(math.ceil((v/3.)/c2))
        q2=np.maximum(0.,1.-np.arange(K2,-1,-1)*c2/(v/3.))
        out[9+k]=bottleneck(h,B,True,B*q2*q2,q2)
    return out

@njit(cache=True)
def allvals(g,v):
    a=np.empty((len(v),11))
    worst=np.zeros(2)
    for i in range(len(v)):
        b=roots(g[i],v[i],.2)
        a[i]=b
        for d in [.5,.6,.7,.8,.9,1.,1.1,1.2,1.3,1.4,1.5]:
            lag=np.full(g.shape[1],d)
            for k in (0,1,2):
                n=reserve(g[i],v[i],lag,3.,7.,int(k==2),int(k==1))[0]
                if (n==len(lag))!=(b[k]>d+1e-12):
                    worst[0]=max(worst[0],abs(b[k]-d))
        # Compare at points on either side of each threshold. S/C via the
        # continuous recurrence, other families via the forward feasible grid.
        for k in (0,1,2,3,4,5,6,9,10):
            for eps in (-1e-7,1e-7):
                lag=np.full(g.shape[1],b[k]+eps)
                assert lag[0]>0.
                if k<3:n=reserve(g[i],v[i],lag,3.,7.,int(k==2),int(k==1))[0]
                else:
                    kind=2 if k in (3,9,10) else k-4 if k!=6 else 3
                    step=.1 if k==9 else .4 if k==10 else .2
                    n=clock_res(g[i:i+1],v[i:i+1],lag.reshape(1,len(lag)),3.,7.,step,kind)[0]
                if (n==len(lag))!=(eps<0):worst[1]+=1
    return a,worst

def evaluate(s):
    f=Path('datasets',s+'_8.npz')
    if not f.is_file():return []
    a=dict(np.load(f))
    g=a['g'];v=np.median(a['v'],axis=1)
    M,res=allvals(g,v)
    assert res.max()<1e-9,(s,res)
    w=pd.DataFrame(M,columns=['C','D','S','T','X','B','M','single','pair','fast','slow'])
    matches=pd.read_csv('results/road/'+s+'_cases.csv.gz')
    assert (matches.run==a['run']).all() and (matches.tick==a['tick']).all()
    assert np.array_equal(a['id'],matches[['id_'+str(j) for j in range(9)]].values)
    vg=np.array([v for v in ['C','D','S','T','X','B','M','fast','slow']])
    for c,b in zip(vg,['C','D','S','T','equiX','equiB','matchT','T1','T4']):
        assert ((w[c]>1.+1.e-12)==(matches[b]==8)).all(),(s,c)
    for key in ['C','S']:
        assert np.all((w.pair+1.e-9<w.single)==(w[key]>w.D+1.e-9)),(s,key)
    for c,b in [('D','C'),('D','slow'),('slow','T'),('T','fast'),('fast','S'),
                ('D','X'),('D','B'),('D','M'),('M','C'),('X','C'),('B','C')]:
        assert np.all(w[c]<=w[b]+1e-9)
    frozen=pd.read_csv('results/road/'+s+'_sensitivity.csv')
    for t in range(5,16):
        row=frozen[(frozen.links==8)&(frozen.variant=='lag%.1f'%(t/10))].iloc[0]
        for l in ['C','D','S','T']:
            assert (w[l]>t/10.+1e-12).sum()==row[l],(s,l,t)
    masks={'point':np.ones(len(g),bool),'lane':screen(s,a),'unique':a['unique']}
    out=[]
    for name,mask in masks.items():
        i=w.loc[mask]
        if not len(i):continue
        for scope,lo,hi in [('all',0.,np.inf),('band',.5,1.5)]:
            b=i.clip(lower=lo,upper=hi)
            length=(b.C-b.D).clip(lower=0)
            rebound=(np.minimum(b.C,b['T'])-b.D).clip(lower=0)
            positive=length>1.e-9
            row=dict(source=s,screen=name,scope=scope,N=len(i),pair_first=int((i.pair+1.e-9<i.single).sum()),
                 ties=int((abs(i.pair-i.single)<=1e-9).sum()),positive=int(positive.sum()),
                 L_mean=length.mean(),L_med=length.median(),L_q1=length.quantile(.25),L_q3=length.quantile(.75),
                 L_medpos=length[positive].median(),R_mean=rebound.mean(),
                 coverage=rebound.sum()/length.sum() if length.sum()>1.e-9 else np.nan,
                 frac_X=(b.X-b.D).sum()/length.sum() if length.sum()>1.e-9 else np.nan,
                 frac_B=(b.B-b.D).sum()/length.sum() if length.sum()>1.e-9 else np.nan,
                 frac_M=(b.M-b.D).sum()/length.sum() if length.sum()>1.e-9 else np.nan,
                 XnotT=(b.X-b['T']).clip(lower=0).mean(),TnotX=(b['T']-b.X).clip(lower=0).mean(),
                 TnotC=(b['T']-b.C).clip(lower=0).mean(),CnotT=(b.C-b['T']).clip(lower=0).mean(),
                 **{l:b[l].mean() for l in vg})
            assert abs(row['R_mean']+row['CnotT']-row['L_mean'])<1e-9
            out.append(row)
    outframe=pd.concat([matches[['source','run','tick','lane','lead']],w],axis=1)
    outframe.to_csv('results/road/'+s+'_limits.csv.gz',index=False,float_format='%.15g',
                            compression=dict(method='gzip',compresslevel=6,mtime=0))
    return out
if __name__=='__main__':
    res=[]
    for s in sys.argv[1:] or SOURCES:res+=evaluate(s)
    r=pd.DataFrame(res)
    print(r.query("screen=='point'")[['source','scope','N','pair_first','positive','L_mean','R_mean','coverage','frac_X','CnotT','TnotC']].to_string(index=False))
    if len(sys.argv)==1:r.to_csv('results/delay.csv',index=False,float_format='%.12g')
