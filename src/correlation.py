"""Secondary tests for dependent disorder and commensurability. Same link-scale law."""
import math
from numba import njit
import numpy as np
from scipy.linalg import solve_banded
from diffusion import mean_uniform,write
@njit(cache=True)
def run(n,K,beta,M,seed,shuffle):
    np.random.seed(seed)
    # A standardized U[-sqrt(3), sqrt(3)] innovation stream.
    L=math.sqrt(3/(1+beta*beta))/n
    out=np.empty(M,np.int64)
    for i in range(M):
        q=0
        prev=2*np.random.random()-1
        for step in range(1,3000000):
            u=2*np.random.random()-1
            if shuffle:prev=2*np.random.random()-1
            q=max(0,q+int(math.floor(K*L*(u+beta*prev)))+1)
            if q>K:break
            prev=u
        else:raise RuntimeError('time cap')
        out[i]=step
    return out
def atoms(n,K):
    # Integer arithmetic handles exact ties, including negative jumps.
    low=K//n+2
    A=np.zeros((2*low+1,K+1))
    A[low]=1.
    i=np.arange(K+1)
    for step in (K//n+1,(-K)//n+1):
        j=np.maximum(0,i+step)
        mask=j<=K
        A[(low+i-j)[mask],j[mask]]-=.5
    m=solve_banded((low,low),A,np.ones(K+1))
    return m[0]
def main():
    out=[]
    for n in [48,96]:
        for chi in [1,4]:
            for beta,shuffle in [(-.5,False),(.5,False),(.5,True)]:
                K=n*n//chi
                sigma2=1 if shuffle else (1+beta)**2/(1+beta**2)
                mu=chi/(2*sigma2)
                f=mean_uniform(mu)/sigma2
                seed=632415+25517*len(out)
                M=50000 if n==48 else 25000
                t=run(n,K,beta,M,seed,shuffle)/n**2
                out.append(dict(inv=n,chi=chi,K=K,beta=beta,independent=int(shuffle),
                                sigma2=sigma2,M=M,seed=seed,sample=t.mean(),SE=t.std(ddof=1)/math.sqrt(M),limit=f))
                print(n,chi,beta,shuffle,'scaled',round(t.mean(),6),'limit',round(f,6),flush=True)
    write('dependent',out)
    out=[]
    for n in [32,48,64,96,128,192]:
        for offset in (0,n//2):
            K=n*n+offset
            mu=1. if not offset else .5
            t=atoms(n,K)
            out.append(dict(inv=n,K=K,atom_tie=int(not offset),scaled=t/n**2,limit=mean_uniform(mu),finite_mu=mu*n**2/K))
    write('atoms',out)
if __name__=='__main__':main()
