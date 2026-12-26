"""Finite-chain worst-case delay loss. Sharpness, independent motion checks and road transfer.
Separate from the original road protocol. See analysis/minimax_delay.md.
"""
from pathlib import Path
import sys,math,json
import pandas as pd
import numpy as np
from numba import njit
from kinematics import build,clearance,event
from delay import bottleneck
from envelope import Shape
from extract import SOURCES

@njit(cache=True)
def block_feasible(h,B,mode,r):
    # No outer recursive threshold. All possible starting positions of a critical block.
    top=0.
    for j in range(len(h)):
        burden=B*max(0.,1.-h[j]/r-r/(4.*B))**2 if mode else 0.
        for k in range(j,len(h)):
            burden+=r-h[k]
            if not mode and 2*h[k]<r:burden+=(.5*r-h[k])**2/h[k]
            if burden>=B:return False
    return True

@njit(cache=True)
def con(h,B,mode):
    lo=0.
    hi=B+min(h)+1
    for j in range(58):
        t=.5*(lo+hi)
        if block_feasible(h,B,mode,t):lo=t
        else:hi=t
    return .5*(lo+hi)

@njit(cache=True)
def motion(h,v,y,r,mode):
    # Feasibility via actual trajectories, enumerating in strength order.
    n=len(h)
    P=np.zeros((9,5))
    Q=np.zeros((9,5))
    m=build(P,v,0.,3.,3.,0.,0.)
    for i in range(n):
        for q in y:
            if mode==0:
                level=1./((1.-q)/3.+q/7.)
                l=build(Q,v,(i+1)*r,level,level,0.,0.)
            else:
                l=build(Q,v,(i+1)*r,3.,7.,v*(1.-math.sqrt(q))/3.,0.)
            if clearance(P,m,Q,l,v*h[i])>1.e-10:break
        else:return False
        P,Q=Q,P
        m=l
    return True

@njit(cache=True)
def test_point(h,v,y,check=True):
    B=v*(1/3.-1/7.)/2
    n=len(h)
    shape=np.sqrt(y)
    bound=(n-1)/n*B*np.max(np.diff(y))
    row=np.zeros((2,3))
    for m in (0,1):
        rstar=con(h,B,m)
        rk=bottleneck(h,B,m==1,y*B,shape)
        row[m,0]=rstar;row[m,1]=rk;row[m,2]=bound
        assert rk<=rstar+1.e-10
        assert rstar-rk<=bound+1.e-10
        if check:
            for sign in (-1.,1.):
                eps=sign*min(rk/2,1.e-7)
                assert motion(h,v,y,rk+eps,m)==(sign<0)
                passed=event(h*v,np.full(n+1,v),np.full(n,rstar+eps),3.,7.,m)[0]==n
                assert passed==(sign<0)
    return row

def stress():
    gen=np.random.default_rng(76261226)
    worst=np.zeros(3)
    tight=random=active=0
    cells=[0,0,0]
    for n in (1,2,3,4,8,16,32):
        for k in (1,2,3,5,8,16,32):
            for j in range(32):
                v=gen.uniform(3.,40.)
                B=v*(1/3.-1/7.)/2
                y=np.linspace(0.,1.,k+1) if j==0 else np.r_[0.,np.sort(gen.uniform(size=k-1)),1.]
                i=np.argmax(np.diff(y))
                cells[0 if i==0 else 1 if i<k-1 else 2]+=1
                left=y[i]*B;right=y[i+1]*B
                delta=right-left
                R=2.*B
                a=(n-1)/n*delta
                if n>1:
                    h=np.full(n,R+delta)
                    h[0]=R-left;h[-1]=R-B+right
                    q=test_point(h,v,y)
                    worst=np.maximum(worst,np.max(abs(q-np.array([R+a,R,a])),axis=0))
                    tight+=2
                for _ in range(3):
                    h=B*gen.uniform(.01,3.,n)
                    q=test_point(h,v,y)
                    random+=2
                    for m in [0,1]:
                        r=q[m,0]
                        active+=int((h<(.5*r if not m else r-r*r/(4*B))).any())
    assert max(worst)<1.e-10
    return dict(sharp_family_cases=tight,arbitrary_family_cases=random,
        largest_error_s=dict(zip(('continuum','grid','bound'),map(float,worst))),
        positive_transient_correction=active,cell_positions=cells,
        motion_checks=4*(tight+random),per_side_tolerance_s=1.e-7)

@njit(cache=True)
def evalgrid(h,B,m,y):
    stamps=np.empty(len(B))
    q=np.sqrt(y)
    for i in range(len(B)):
        stamps[i]=bottleneck(h[i],B[i],m==1,y*B[i],q)
    return stamps

def study(tag,shape):
    raw=np.load('datasets/'+tag+'_8.npz')
    records=pd.read_csv('results/road/'+tag+'_cases.csv.gz')
    lim=pd.read_csv('results/road/'+tag+'_limits.csv.gz')
    assert np.array_equal(lim[['run','tick','lane','lead']].values,
                          records[['run','tick','lane','lead']].values)
    v=np.median(raw['v'],axis=1);n=raw['g'].shape[1]
    B=v*(1/3.-1/7.)/2
    h=raw['g']/v[:,None]
    table=[]
    errors=[]
    def result(key,family,m,k,r,base,width):
        inf=lim[family].to_numpy()
        loss=np.maximum(0,inf-r)
        bound=(n-1)/n*B*width
        assert np.all(inf>=r-1e-10)
        assert np.all(loss<=bound+1.e-10)
        accepted=r>1.+1.e-12;by_x=base>1.+1.e-12
        table.append(dict(source=tag,family=family,K=k,shape=key,
           total=len(inf),passed=int(accepted.sum()),x_passed=int(by_x.sum()),
           only_shape=int((accepted&~by_x).sum()),only_x=int((by_x&~accepted).sum()),
           shape_higher=int((r>base+1.e-9).sum()),x_higher=int((r<base-1.e-9).sum()),
           mean_delay_loss=loss.mean(),mean_bound=bound.mean(),
           mean_x_loss=np.maximum(0.,inf-base).mean(),fraction_of_bound=loss.sum()/bound.sum(),
           median_ratio=np.median(loss/bound),max_ratio=np.max(loss/bound),
           max_excess=max(loss-bound),max_width_ratio=np.max(width)))
    for m,family in enumerate(('C','S')):
        inf2=np.array([con(t,b,m) for t,b in zip(h,B)])
        e=np.max(abs(inf2-lim[family].to_numpy()))
        errors.append(float(e))
        assert e<1.e-9
        for k in [1,2,4,8,16,32]:
            u=np.linspace(0.,1.,k+1)
            X=evalgrid(h,B,m,u)
            for key,y in [('x',u),('rate',7*u/(3.+4.*u)),('time',u**2),('limit',shape.levels(k,.05))]:
                r=evalgrid(h,B,m,y) if key!='x' else X
                known={('C','x'):'C',('C','rate'):'B',('S','time'):'Ss',('S','x'):'Sx'}.get((family,key))
                column='D' if k==1 else known+str(k) if known else None
                if column in records and column is not None:
                    assert np.array_equal(r>1.+1.e-12,records[column].to_numpy()==n)
                result(key,family,m,k,r,X,np.max(np.diff(y)))
        t=.2/(v/3.)
        widths=t*(2-t)
        K=np.ceil(1./t)
        if family=='C':
            result('clock-matched',family,m,0,lim.M.to_numpy(),lim.X.to_numpy(),widths)
            result('cardinality',family,m,0,lim.X.to_numpy(),lim.X.to_numpy(),1./K)
        else:
            Xclock=np.array([bottleneck(g,b,True,b*y,np.sqrt(y)) for g,b,y in
                   ((g,b,np.linspace(0.,1.,int(k)+1)) for g,b,k in zip(h,B,K))])
            result('clock',family,m,0,lim['T'].to_numpy(),Xclock,widths)
            result('cardinality',family,m,0,Xclock,Xclock,1./K)
    print(tag,'largest root error',max(errors),'s',flush=True)
    return table

if __name__=='__main__':
    args=sys.argv[1:]
    if not args or args==['test']:
        a=stress()
        print(a,flush=True)
        Path('checks/minimax.json').write_text(json.dumps(a,indent=2)+'\n')
    if args!=['test']:
        shape=Shape(8.)
        cells=[]
        for tag in args or SOURCES:cells+=study(tag,shape)
        df=pd.DataFrame(cells)
        print(df.loc[(df.family=='C')&df.K.isin((4,8))&df['shape'].isin(['x','limit']),
             ['source','K','shape','passed','only_shape','only_x','mean_delay_loss','mean_bound','max_ratio']].to_string(index=False))
        if not args:df.to_csv('results/minimax.csv',index=False,float_format='%.13g')

