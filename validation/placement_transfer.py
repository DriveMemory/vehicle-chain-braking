"""Exploratory diagnostic of Table S (small grids) and the five-level reversal.

Run from the archive root after the calculations or using the reference CSV:
   PYTHONPATH=src python validation/placement_transfer.py
Uses the analysis environment plus SymPy 1.14.0 for the optional exact proof.
New output goes to checks/. Never modifies the reference. See analysis/placement_transfer.md.
"""
from pathlib import Path
import json, csv, math
import numpy as np
from capped import Floor

def limits(g,dg,f):
    # Return cutoff and directional derivative. At the branch joins the two
    # derivatives agree. Rows have incoming index i, columns candidate j.
    t=g[None,:]-g[:,None]
    dt=dg[None,:]-dg[:,None]
    if f=='C':
        j=t>.25
        dt[j]=dt[j]/(16*t[j]**2)
        t[j]=.5-1/(16*t[j])
    elif f=='S':
        r=np.sqrt(g)
        j=r[None,:]-r[:,None]>.25
        ix=np.nonzero(j)[1]
        t[j]=.5*r[ix]-.0625
        dt[j]=.25*dg[ix]/r[ix]
    else:assert f=='End'
    return t,dt

def law(g,dg,f,L):
    y,dy=limits(g,dg,f)
    raw=.5+y/(2*L)
    a=np.clip(raw,0.,1.)
    # For these dyadic K and sqrt(3/(8K)) no uniform-grid threshold
    # with a nonzero direction lies at a clipping point.
    if np.any(dg):
        assert not np.any((abs(abs(y)-L)<2e-14)&(abs(dy)>2e-14))
    da=np.where(abs(y)<L,dy/(2*L),0.)
    q=np.diff(a,axis=1,prepend=0.)
    dq=np.diff(da,axis=1,prepend=0.)
    assert q.min()>-2e-13 and q.sum(1).max()<1+2e-13
    I=np.eye(len(g))-q
    v=np.linalg.solve(I,np.ones(len(g)))
    w=np.linalg.solve(I.T,np.eye(len(g))[0])
    return q,dq,v,w

def diagnostic():
    parent=Path('results/small_grid.csv')
    if not parent.exists():parent=Path('reference/results/small_grid.csv')
    with parent.open() as inp:
        rows={(int(a['K']),a['family'],a['shape']):float(a['mean']) for a in csv.DictReader(inp)}
    result=[]
    model=Floor(8.,1.25)
    for K in [2,4,8,16,32,64,128,256]:
        g0=np.linspace(0.,1.,K+1)
        g1=model.levels(K) if K>2 else g0.copy()
        dg=g1-g0
        L=math.sqrt(3/(8*K))
        assert abs(g1.max()-1)<1e-14
        for f in ['End','C','S']:
            q,dq,v,w=law(g0,dg,f,L)
            q1,_,u,b=law(g1,np.zeros_like(g1),f,L)
            pred=w@dq@v
            total=b@(q1-q)@v
            assert abs(total-u[0]+v[0])<2.e-9
            assert abs(rows[K,f,'x']-v[0])<1.e-8 and abs(rows[K,f,'bounded']-u[0])<1.e-8
            path=[]
            for t in (0.,.25,.5,.75,1.):
                val=law(g0+t*dg,np.zeros_like(g1),f,L)[2][0]
                path.append(100.*(val/v[0]-1.))
            # Forward differences only serve as a check of the analytic derivative.
            step=1.e-5
            small=law(g0+step*dg,np.zeros_like(g1),f,L)[2]
            assert abs(((small[0]-v[0])/step-pred)/v[0])<3e-6
            result.append(dict(K=K,family=f,gain_per_unit_at_zero_pct=100*pred/v[0],
                               grid=g1.tolist() if K<=8 else None,
                               t_0_quarter_half_threequarters_end_pct=path,
                               gain_links=total,base=v[0],final=u[0]))
    return result

def symbolic(f):
    """Five live states. Exact arithmetic over Q(sqrt(2),sqrt(3)).
    For End/C use p=e in [1/4,3/10], for S use p=sqrt(e) in [1/2,11/20].
    All clipped cells have a fixed clipping status in the indicated intervals."""
    import sympy as s
    x,z=s.symbols('x z')
    q=s.Rational
    sq2=s.sqrt(2)
    sq3=s.sqrt(3)
    sq6=s.sqrt(6)
    def basic(a,b):
        # Exact sign of a + b*sqrt(2) with rational arguments.
        if a==0:return int(s.sign(b))
        if b==0 or a*b>0:return int(s.sign(a))
        return int(s.sign(a)*s.sign(a*a-2*b*b))
    def signature(val):
        # Sign(A+B*sqrt(3)) from sign(A), sign(B), sign(A^2-3B^2),
        # with A,B in Q(sqrt(2)). No floating point comparison.
        v=s.expand(val)
        b,c,d=[v.coeff(h) for h in [sq2,sq3,sq6]]
        a=s.expand(v-b*sq2-c*sq3-d*sq6)
        assert all(t.is_Rational for t in (a,b,c,d)),(a,b,c,d)
        A=basic(a,b);B=basic(c,d)
        if A==0:return B
        if A*B>=0:return A
        return A*basic(a*a+2*b*b-3*(c*c+2*d*d),2*a*b-6*c*d)
    def poly(p):
        return s.Poly(s.expand(p),x,domain='EX')
    def root_info(expr):
        coeff=expr.all_coeffs()
        # Descartes on x=(a+b*z)/(1+z), z>0. Count in order of increasing z.
        n=len(coeff)-1
        transformed=sum(t*(a+b*z)**(n-i)*(1+z)**i for i,t in enumerate(coeff))
        converted=s.Poly(s.expand(transformed),z,domain='EX')
        signs=[signature(converted.nth(k)) for k in range(n+1)]
        nz=[i for i in signs if i]
        changes=sum(i!=j for i,j in zip(nz,nz[1:]))
        assert changes==1 and nz[0]==1 and nz[-1]==-1,(f,signs)
        lo,hi=a,b
        for _ in range(45):
            mid=(lo+hi)/2
            val=signature(expr.eval(mid))
            assert val!=0
            if val==1:lo=mid
            else:hi=mid
        assert signature(expr.eval(lo))>0>signature(expr.eval(hi))
        bracket=[p**2 if f=='S' else p for p in [lo,hi]]
        return dict(degree=n,signs=''.join('+' if r>0 else '-' if r<0 else '0' for r in signs),
                    variations=changes,exact_bracket=[str(h) for h in bracket],
                    estimate=float(sum(bracket)/2))
    a,b=(q(1,2),q(11,20)) if f=='S' else (q(1,4),q(3,10))
    e=x*x if f=='S' else x
    nodes=[0,e,q(1,2),1-e,1]
    H=s.zeros(5)
    for i in range(5):
        for j in range(5):
            if j<i-1:entry=0
            elif j>i+1 and not (f=='S' and (i,j)==(0,2)):entry=1
            else:
                t=nodes[j]-nodes[i]
                if f=='C' and (i,j) in ((0,1),(3,4)):t=q(1,2)-1/(16*e)
                if f=='S' and (i,j)==(0,1):t=x/2-q(1,16)
                if f=='S' and (i,j)==(0,2):t=sq2/4-q(1,16)
                entry=q(1,2)+2*sq6*t/3
            H[i,j]=entry
    Q=s.Matrix(5,5,lambda i,j: H[i,j]-(H[i,j-1] if j>0 else 0))
    B=s.eye(5)-Q
    C=B.copy()
    C[:,0]=s.ones(5,1)
    # Clear the two denominators for C with a positive row multiplier.
    if f=='C':
        for j in (0,3):
            for X in (B,C):
                X[j,:]=X[j,:].applyfunc(lambda t:s.expand(t*x))
    R=poly(C.det(method='berkowitz'))
    D=poly(B.det(method='berkowitz'))
    S=poly(R.as_expr()*D.eval(a)-R.eval(a)*D.as_expr())
    M=poly(R.diff().as_expr()*D.as_expr()-D.diff().as_expr()*R.as_expr())
    assert signature(S.eval(a))==0 and signature(M.eval(a))==1
    for p in (a,(a+b)/2,b):
        y=float(p*p if f=='S' else p)
        g=np.array([0.,y,.5,1.-y,1.])
        val=law(g,np.zeros(5),f,math.sqrt(3/32))
        assert np.max(abs(np.array(Q.subs(x,p),dtype=float)-val[0]))<1.e-14
        assert abs(float((R.eval(p)/D.eval(p)).evalf(40))-val[2][0])<1e-11
    # A common illustration selected after the two turning points were located.
    # e=.26. Its largest cell is 1.04 times that on the uniform grid.
    from coarse import matrix
    g=np.array([0.,.26,.5,.74,1.])
    mu0=matrix(np.linspace(0.,1.,5),math.sqrt(32),f)[0]
    mu1=matrix(g,math.sqrt(32),f)[0]
    assert mu1>mu0
    assert abs((law(g,np.zeros(5),f,math.sqrt(3/32))[2][0]-mu1))<1.e-12
    expected={'End':(.261999,.274228), 'C':(.259398,.269121), 'S':(.262912,.276049)}
    peak,cross=root_info(M),root_info(S)
    for want,res in zip(expected[f],(peak,cross)):
        assert all(abs(float(s.Rational(fract))-want)<.0000005 for fract in res['exact_bracket'])
    return dict(example_e=.26,example_mean=mu1,example_gain_pct=100*(mu1/mu0-1),family=f,coordinate='sqrt(e)' if f=='S' else 'e',variable_range=[str(a),str(b)],
                gain=cross,derivative=peak)

def main():
    if not __debug__: raise RuntimeError('Keep assertions enabled')
    data=dict(diagnostics=diagnostic(),certificate=[symbolic(f) for f in ['End','C','S']])
    out=Path('checks/placement_transfer.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    for row in data['diagnostics']:
        if row['K'] in (4,8):print(row['K'],row['family'],row['gain_per_unit_at_zero_pct'],row['t_0_quarter_half_threequarters_end_pct'])
    for row in data['certificate']:print(row)
if __name__=='__main__':main()
