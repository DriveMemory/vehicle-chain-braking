"""Additional, non-prespecified tests using individual speeds and fixed absolute starts."""
from pathlib import Path
import sys
import numpy as np
from numba import njit
import pandas as pd
from extract import SOURCES
from kinematics import build,clearance,make_k
from quality import screen

@njit(cache=True)
def diagnostic(g,V):
    n=g.shape[1]
    flags=np.zeros((len(g),3),np.bool_)
    best=np.zeros(len(g),np.int16)
    for j in range(len(g)):
        # Before its own onset the follower coasts, and a going-forward predecessor
        # can do no better than coasting or braking as weakly as allowed.
        for i in range(n):
            P=np.zeros((9,5));Q=np.zeros((9,5))
            np1=build(P,V[j,i],float(i),3.,3.,0.,0.)
            nf1=build(Q,V[j,i+1],float(i+1),7.,7.,0.,0.)
            h=g[j,i]; until=float(i+1)
            flags[j,0]|=h+until*(V[j,i]-V[j,i+1])<=1e-9
            flags[j,1]|=clearance(P,np1,Q,nf1,h,until)<=1e-9
            flags[j,2]|=clearance(P,np1,Q,nf1,h)<=1e-9
        # Separate direct profile calculation. Match the number of choices
        # of the 0.2 s clock at each follower's actual speed.
        P=np.zeros((9,5));Q=np.zeros((9,5))
        np1=build(P,V[j,0],0.,3.,3.,0.,0.)
        for i in range(n):
            vel=V[j,i+1]
            K=int(np.ceil((vel/3.)/.2))
            ok=False
            for k in range(K+1):
                nf1=make_k(Q,vel,float(i+1),3.,7.,0,k,K,0,0.,0.)
                if clearance(P,np1,Q,nf1,g[j,i])>1e-9:
                    ok=True
                    break
            if not ok:break
            best[j]=i+1
            P,Q=Q,P
            np1=nf1
    return flags,best

def check(s):
    path=Path('datasets',s+'_8.npz')
    if not path.is_file():return []
    a=dict(np.load(path))
    b=pd.read_csv('results/road/'+s+'_cases.csv.gz')
    assert np.array_equal(a['id'],b[['id_'+str(j) for j in range(9)]].values)
    f,x=diagnostic(a['g'],a['v'])
    c,d,t,sw,early=[b['obs_'+i].to_numpy()==(8 if i!='earlyC' else 1) for i in ('C','D','T','S','earlyC')]
    X=x==8
    assert np.all(f[:,0]<=f[:,1]) and np.all(f[:,1]<=f[:,2])
    assert not np.any(f[:,2] & (c|d|sw|t|X))
    assert np.all(d<=X) and np.all(X<=c) and np.all(t<=sw)
    assert np.all(early<=~c)
    rows=[]
    lane=screen(s,a)
    for key,idx in [('point',np.ones(len(b),bool)),('lane',lane),('range2',(np.ptp(a['v'],axis=1)<=2)),
                    ('passing_weak_pre',~f[:,1]),('passing_all_links',~f[:,2]),('distinct',a['unique'])]:
        def n(p):return int(np.sum(idx&p))
        rows.append(dict(source=s,group=key,N=int(idx.sum()),coast=n(f[:,0]),weak_pre=n(f[:,1]),
                    intrinsic=n(f[:,2]),extra_C_fail=n(~c & ~f[:,2]),first_pre=n(early),
                    early_and_weak_pre=n(early&f[:,1]),equalC=n(b.C==8),equalD=n(b.D==8),
                    C=n(c),D=n(d),S=n(sw),T=n(t),X=n(X),loss=n(c&~d),rescue=n(c&~d&t),
                    TnotC=n(t&~c),XnotT=n(X&~t),TnotX=n(t&~X)))
    return rows

if __name__=='__main__':
    lines=[]
    for site in sys.argv[1:] or SOURCES:lines.extend(check(site))
    df=pd.DataFrame(lines)
    if len(sys.argv)==1:df.to_csv('results/speed.csv',index=False)
    print(df.loc[df.group=='point'].to_string(index=False))
