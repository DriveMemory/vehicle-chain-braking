"""Kinematic verification, independent identities, ties and global optimality."""
from kinematics import *
from pathlib import Path
import itertools,json
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
def profile(v,start,x,mode,rates=(3.,7.)):
    a,c=rates
    B=v*(1/a-1/c)/2
    if mode==0:
        b=1/(1/a-2*x/v)
        return [(start,b)]
    return [(start,a),(start+v/a*(1-math.sqrt(x/B)),c)]
def simple(v,segs):
    # independent integral using the positive part of elapsed time. Velocity remains zero at rest.
    res=[]
    t0=0.;b=0.;w=v
    for t,u in segs+[(1e6,0.)]:
        if b>0. and w<=b*(t-t0):
            res.append((t0+w/b,-b));break
        w-=b*(t-t0)
        res.append((t,u-b))
        b=u;t0=t
    def f(t):
        return (v*t-.5*sum(d*max(0,t-s)**2 for s,d in res),
          v-sum(d*max(0,t-s) for s,d in res))
    return [0.]+[a for a,b in res],f
def independent(v,r,x,y,mode,rates):
    a,A=simple(v,profile(v,0.,x,mode,rates))
    b,C=simple(v,profile(v,r,y,mode,rates))
    ts=sorted(set(a+b))
    def delta(t,d):return C(t)[d]-A(t)[d]
    c=ts.copy()
    for u,w in zip(ts,ts[1:]):
        a1=delta(u,1)
        a2=delta(w,1)
        if a1*a2<0:c.append(u+(w-u)*a1/(a1-a2))
    return max(delta(t,0) for t in c)
def direct_check(rng):
    errs=np.zeros(4)
    total=10000
    for k in range(total):
        a,c=sorted(rng.uniform([1,4],[5,14],2))
        if c-a<.05:c=a+.05
        v=rng.uniform(2,46)
        r=rng.uniform(.02,3.5)
        B=v*.5*(1/a-1/c)
        x,y=rng.uniform(0,B,2)
        if k%7==0:x=0.
        if k%5==0:y=B
        for m in (0,1):
            b,d=math.sqrt(x/B),math.sqrt(y/B)
            exact=independent(v,r,x,y,m,(a,c))/v
            if not m:pred=r+x-y if y-x<=.5*r else .25*r*r/(y-x)
            else:pred=r+x-y if d-b<=r/(2*B) else r*(1-d+r/(4*B))
            errs[m]=max(errs[m],abs(exact-pred))
            assert abs(exact-pred)<2e-9
            # The signed capacity threshold on both sides of true contact and at exact contact.
            for pert in (-1e-6,0.,1e-6):
                thr=critical(x,B,exact*(1+pert),r,m)
                if pert==0:
                    errs[2+m]=max(errs[2+m],abs(thr-y))
                    assert abs(thr-y)<2e-8
                else:assert (y>thr)==(pert>0)
    return dict(draws=total,modes=2,threshold_tests=total*6,max_abs_error_s=errs.tolist())
def chain_check(rng):
    sums=[]
    for n in [1,4,8,16]:
        N=4000
        speed=rng.uniform(3,43,N)
        v=np.repeat(speed[:,None],n+1,axis=1)
        r=rng.uniform(.2,2,(N,n))
        g=v[:,1:]*r*rng.uniform(.05,2.25,(N,n))
        for mode,K,grid in itertools.product([0,1],[0,1,2,3,4,8,32],[0,1,2]):
            if K<=1 and grid!=0:continue
            p=bulk_res(g,speed,r,3.,7.,mode,K,grid)
            q,pre=bulk(g,v,r,3.,7.,mode,K,grid,0.,0.)
            diff=(p!=q)
            assert diff.sum()==0,(n,mode,K,grid,np.where(diff)[0][:20])
            sums.append([n,mode,K,grid,N,int((p==n).sum()),int(diff.sum())])
    return dict(keys=['links','profile','K','grid','chains','success','discrepant'],rows=sums,
       condition_chains=sum(x[4] for x in sums),discrepant=sum(x[6] for x in sums))
def exhaustive(g,v,r,mode,K,grid,J):
    levels=range(K+1);n=len(g)
    traj=np.zeros((n+1,K+1,9,5))
    t=np.r_[0.,np.cumsum(r)]
    ms=np.zeros((n+1,K+1),int)
    for j in range(n+1):
        for k in levels:ms[j,k]=make_k(traj[j,k],v[j],t[j],3.,7.,mode,k,K,grid,J,0.)
    oks=np.zeros((n,K+1,K+1),bool)
    for j,k,l in itertools.product(range(n),levels,levels):
        oks[j,k,l]=clearance(traj[j,k],ms[j,k],traj[j+1,l],ms[j+1,l],g[j])>1e-9
    best=0
    for acts in itertools.product(levels,repeat=n):
        a=0
        for j,c in enumerate(acts):
            if not oks[j,a,c]: break
            best=max(best,j+1);a=c
    return best
def enumerate_check(rng):
    count=0;total=0;yes=0
    n=4;K=3
    for k in range(64):
        v=rng.uniform(8,30)+rng.normal(0.,1.6,n+1)
        r=rng.uniform(.4,1.7,n)
        g=v[1:]*r*rng.uniform(.25,1.6,n)
        for m,grid,J in itertools.product([0,1],[0,1,2],[0.,25.]):
            a=exhaustive(g,v,r,m,K,grid,J)
            b,_,_=event(g,v,r,3.,7.,m,K,grid,J)
            assert a==b
            count+=1;total+=(K+1)**n;yes+=int(a==n)
    return dict(condition_chains=count,action_vectors=total,success=yes,discrepant=0)
def ode_station(v,t0,lo,hi,sw,J):
    t1=t0+sw
    def rate(t):
        if t<t0:return 0.
        if t<t1:return min(J*(t-t0),lo)
        return min(hi,min(lo,J*sw)+J*(t-t1))
    def f(t,u):return (u[1],-rate(t))
    def stop(t,u):return u[1]
    stop.terminal=True;stop.direction=-1
    ans=solve_ivp(f,(0,t0+v/lo+lo/J+2),[0,v],events=stop,dense_output=True,
                  method='DOP853',rtol=1e-11,atol=1e-12,max_step=.023)
    assert ans.status==1
    return ans.t[-1],lambda t:ans.sol(np.minimum(t,ans.t[-1]))[0]
def ode_check(rng):
    err=np.zeros(3)
    for i in range(120):
        P,Q=np.zeros((2,9,5))
        u,v=rng.uniform(.01,31.,2)
        s,r=rng.uniform(.1,1.8,2)
        z,w=rng.uniform(0.,6.,2)
        J=rng.uniform(3.,35.)
        if i%4==0:z=0.
        if i%5==0:w=1e3
        m=build(P,u,s,3.,7.,z,J);n=build(Q,v,s+r,3.,7.,w,J)
        t,A=ode_station(u,s,3.,7.,z,J)
        T,C=ode_station(v,s+r,3.,7.,w,J)
        ts=np.linspace(0,max(t,T),1001)
        g=15.+A(ts)-C(ts)
        target=min(g[0],g[-1])
        for k in np.where((g[1:-1]<g[:-2])&(g[1:-1]<=g[2:]))[0]+1:
            target=min(target,minimize_scalar(lambda x:15.+A(x)-C(x),bounds=(ts[k-1],ts[k+1]),
                       method='bounded',options=dict(xatol=1e-11)).fun)
        ours=clearance(P,m,Q,n,15.)
        err=np.maximum(err,[abs(ours-target),abs(t-P[m,0]),abs(T-Q[n,0])])
    assert max(err)<3e-6,err
    return dict(pairs=120,max_abs_error_gap_m=err[0],max_abs_error_stop_s=max(err[1:]))

def boundaries():
    def run(h,v=21.,K=0):return [reserve(np.array(h)*v,v,np.ones(len(h)),3.,7.,m,K) for m in range(3)]
    cases=[]
    for h,expected in [([.5,.16],[1,2,2]),([.5,.5,.5,.65],[4,3,4]),
                       ([1.,1.,1.],[3,3,3]),([.5,.5,.5,.5],[3,3,3])]:
        z=run(h)
        assert [x[0] for x in z]==expected,(h,z)
        cases.append(dict(h=h,valid_links=expected,x=[a[:k+1].tolist() for k,a in z]))
    # Thresholds equal zero at h=r. A strict positive action is necessary at every link.
    assert run([1.,1.,1.],21.,2)[0][0]==2
    assert run([.8,.8],5.25,2)[0][0]==2
    assert run([.8,.8],5.25,3)[0][0]==1
    assert run([.8,.8],5.25,4)[0][0]==2
    # An infimum is not an attained safe choice.
    g=np.array([21.]);v=np.array([21.,21.]);r=np.array([1.])
    assert reserve(g,21.,r,3.,7.,0)[1][1]==0.
    assert event(g,v,r,3.,7.,0,1)[2][1]==1
    # Same endpoint, unequal safety. At r=1 and x=0.6 s, C safe, S contacts.
    assert critical(0.,2.,.5,1.,0)<.6<critical(0.,2.,.5,1.,1)
    return cases
if __name__=='__main__':
    report={}
    rng=np.random.default_rng(3549101)
    for test in [boundaries,direct_check,chain_check,enumerate_check,ode_check]:
        a=test() if test is boundaries else test(rng)
        print(test.__name__,str({k:b for k,b in a.items() if k!='rows'} if isinstance(a,dict) else a)[:650],flush=True)
        report[test.__name__]=a
    Path('checks').mkdir(exist_ok=True)
    Path('checks/verification.json').write_text(json.dumps(report,indent=2)+'\n')

