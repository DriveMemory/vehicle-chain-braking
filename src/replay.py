"""Trace the original unquantized sample using an independent draw-up identity.
The random stream is reproduced, not an additional independent sample."""
from pathlib import Path
import csv,json,math
import numpy as np
def numpy_replay(m,n,seed):
    rng=np.random.RandomState(seed)
    out=[]
    width=16384
    z=rng.random_sample(2**20)
    pos=0
    length=0
    last=0.
    while len(out)<n:
        if len(z)-pos<width:
            z=np.r_[z[pos:],rng.random_sample(2**20)]
            pos=0
        sums=np.cumsum((2*z[pos:pos+width]-1)*(math.sqrt(3)/m))+last
        gap=sums-np.minimum.accumulate(np.minimum(sums,0.))
        if gap.max()>=1.:
            dt=1+np.argmax(gap>=1.)
            out.append(length+dt)
            pos+=dt
            last=length=0
        else:
            pos+=width
            length+=width
            last=gap[-1]
    return np.array(out)
def main():
    with open("results/montecarlo.csv") as f:
        old=next(a for a in csv.DictReader(f) if a['grid']=='continuous' and int(a['inv'])==128)
    m,n,seed=[int(old[k]) for k in ('inv','M','seed')]
    x=numpy_replay(m,n,seed)
    scaled=x/m**2
    a=dict(inv=m,n=n,seed=seed,sum_links=int(x.sum()),mean=float(scaled.mean()),
           SE=float(scaled.std(ddof=1)/math.sqrt(n)),largest=int(x.max()))
    assert a['mean']==float(old['sample']) and a['largest']==int(old['max_steps'])
    assert abs(a['SE']-float(old['SE']))<1e-14
    print(a,flush=True)
    Path("checks/replay.json").write_text(json.dumps(a,indent=2)+"\n")
if __name__=='__main__':main()
