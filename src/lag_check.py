"""Independent witnesses for delay-root and equal-gap claims.
Use both combinatorial ties and full continuous-time profile intersections.
"""
from itertools import product
import numpy as np
import json
from pathlib import Path
from delay import allvals,pairlim,bottleneck
from kinematics import build,clearance,make_profile

def crossing():
    rng=np.random.default_rng(218335)
    count=0
    worst=0.0
    for mode in (0,1):
        P=np.zeros((9,5));Q=np.zeros((9,5))
        for j in range(10000):
            v=rng.uniform(4.,36.)
            a=rng.uniform(1.,4.)
            b=rng.uniform(4.5,12.)
            h=rng.uniform(.01,4.)
            p,q=rng.uniform(size=2)
            B=v*(1/a-1/b)/2
            x,y=(B*np.array([p*p,q*q]) if mode else
                   .5*v*(1/a-1/(a+(b-a)*np.array([p,q]))))
            r=pairlim(h,B,x,y,p,q,mode==1)
            n=make_profile(P,v,0.,a,b,mode,p,0.)
            if r<=0.:
                e=make_profile(Q,v,0.,a,b,mode,q,0.)
                assert clearance(P,n,Q,e,h*v)<=1e-9
            else:
                l=make_profile(Q,v,r,a,b,mode,q,0.)
                err=abs(clearance(P,n,Q,l,h*v))
                worst=max(err,worst)
                assert err<1.e-9
                for sign in (-1,1):
                    ss=r*(1+sign*1.e-5)
                    f=make_profile(Q,v,ss,a,b,mode,q,0.)
                    assert clearance(P,n,Q,f,h*v)*sign<0.
            count+=1
    return dict(cases=count,root_max_abs_m=float(worst))
def tied():
    # ties in individual and pair limits. r in seconds. B is exactly one second.
    h=np.array(list(product([.0625,.25,.5,.75,1.,1.25,1.5,2.,2.5,3.],repeat=4)))
    v=np.full(len(h),10.5)
    vals,err=allvals(h*v[:,None],v)
    assert err.max()<1e-8
    d=vals[:,1]
    pair=vals[:,8];single=vals[:,7]
    p=pair+1.e-9<single
    counts=dict(cases=len(h),pair_first=int(p.sum()),tie=int((abs(single-pair)<1.e-9).sum()))
    for k in (0,2):
        assert (p==(vals[:,k]>d+1.e-9)).all()
    return counts

if __name__=='__main__':
    rec={'pair':crossing(),'structured':tied()}
    print(rec)
    Path('checks/delay.json').write_text(json.dumps(rec,indent=2)+'\n')
