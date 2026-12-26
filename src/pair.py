"""Independent follow-up on the two smallest distinct symmetric placements.
No distribution cutoff: each panel is simulated until its last path fails.
"""
import math
import numpy as np
import pandas as pd
from numba import njit
from coarse import physical,Floor,Shape,GAMMA,CHI,grids

@njit(cache=True)
def step(H,crit,live,lengths):
    # crit = - minimum gap / speed, sorted in order of increasing braking effort.
    arms=live.shape[1]
    n=live.shape[0]
    for i in range(n):
        for j in range(arms):
            v=live[i,j]
            if v<0:continue
            cut=crit[j,v]
            dest=np.searchsorted(cut,-H[i],side='right')
            lengths[i,j]+=1
            live[i,j]=-1 if dest>=len(cut) else dest

def main():
    data=pd.read_csv('results/small_grid.csv')
    out=[]
    c=Floor(CHI,GAMMA)
    u=Shape(CHI)
    for K in [4,8]:
        series=[]
        labels=[]
        for mode in (0,1):
            for label,nodes in grids(K,c,u):
                cuts=np.array([[-physical(x,y,mode) for y in nodes] for x in nodes])
                assert np.all(np.diff(cuts,axis=1)>=0.)
                series.append(cuts)
                labels.append(('CS'[mode],label))
        cuts=np.stack(series)
        M=200000
        live=np.zeros((M,len(series)),dtype=np.int32)
        lengths=np.zeros_like(live)
        seed=420766+K
        rng=np.random.default_rng(seed)
        maximum=0
        while (live>=0).any():
            h=1.-math.sqrt(12./(K*CHI))*(2*rng.random(M)-1)
            assert h.min()>0
            step(h,cuts,live,lengths)
            maximum+=1
        assert maximum==lengths.max()
        def target(fam,lbl):
            a=data.loc[(data.K==K)&(data.family==fam)&(data['shape']==lbl),'mean']
            assert len(a)==1
            return a.iloc[0]
        for j,(f,l) in enumerate(labels):
            a=lengths[:,j]
            v=target(f,l)
            se=a.std(ddof=1)/math.sqrt(M)
            delta=a-lengths[:,(j//3)*3]
            diff=v-target(f,'x')
            sd=delta.std(ddof=1)/math.sqrt(M)
            out.append(dict(K=K,family=f,shape=l,paths=M,seed=seed,longest=int(a.max()),
                sum_links=int(a.sum()),measured=a.mean(),finite=v,se=se,err_se=(a.mean()-v)/se,
                diff=delta.mean(),finite_difference=diff,se_difference=sd,
                paired_err_se=(delta.mean()-diff)/sd if sd else np.nan))
    df=pd.DataFrame(out)
    print(df[['K','family','shape','measured','finite','err_se','diff','finite_difference','se_difference','paired_err_se']].to_string(index=False))
    df.to_csv('results/paired_check.csv',index=False,float_format='%.14g')
if __name__=='__main__':main()
