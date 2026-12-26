"""Independently reconcile numerical entries in the generated TeX tables.

Read the actual table cells and resolve row labels back to source keys. This
module imports neither the table generator nor the simulation. Use Decimal
arithmetic to recalculate derived columns from the saved aggregate counts.
Run after tables.py and audit.py. The --tex option cross-checks the expanded
article and supplement produced from those fragments.
"""
from decimal import Decimal as D, getcontext
from pathlib import Path
import argparse,csv,math,json,re,statistics,collections
from functools import lru_cache
getcontext().prec=40
data=Path('results')
tg=Path('tables')
out=Path('checks')
sites=dict(zip(('I-80','US-101','I-294 L1','I-294 L2','I-90/94 S','I-90/94 M','I-395'),
               ('I80','US101','I294L1','I294L2','I90S','I90M','I395')))
numeric=re.compile(r'[+\-]?\d+(?:\.\d+)?(?:[/:]\d+)?\Z')
@lru_cache(None)
def read(fn):
    with (data/(fn+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))
def dec(x):
    if x is None or x=='':return None
    return D(str(x))
def same(a,b):
    try:return dec(a)==dec(b)
    except ArithmeticError:return str(a)==str(b)
def allrows(fn,**test):
    return [r for r in read(fn) if all(same(r[k],w) for k,w in test.items())]
def select(fn,optional=False,**test):
    a=allrows(fn,**test)
    if optional and not a:return None
    if len(a)!=1:raise ValueError((fn,test,len(a)))
    return a[0]
def cells(d,ks):
    return [dec(d[k]) for k in ks.split()]
def entry(d,ks):return cells(d,ks)[0]
def frac(d,i='loss',j='N',symbol='/'):
    return symbol.join([str(int(t)) for t in cells(d,i+' '+j)]) if d else None
def weighted(w,v):
    return (w-v)*100/v
def expected(name,cols,site,family):
    s=sites.get(site)
    if name in ('base','fixed','matches'):
        x=select('main',source=s)
        # Independently sum the recording partitions rather than reading the main totals.
        p=allrows('runs',source=s)
        assert p
        def totals(ks):return [sum(entry(r,k) for r in p) for k in ks.split()]
        N,C,Dn,S,T=totals('N C D S T')
        if name=='base':
            loss=C-Dn
            a,b=totals('CnotT TnotC')
            assert T-b==C-a and N==entry(x,'N') and Dn==entry(x,'D')
            yield 2,'runs N,C,D,S,T and intersections',[N,C,Dn,S,T,loss,100*loss/N,100*loss/C,T-Dn-b,a,b]
        if name=='matches':
            yield 2,'runs matching controls',totals('T equiX equiXnotT TnotequiX equiB matchT matchTnotT TnotmatchT T1 T4')
        if name=='fixed':
            prefix={'Reciprocal':'C','Rate':'B','Switch':'Ss'}[cols[1]]
            grid=[Dn]+totals(' '.join(prefix+str(2**i) for i in range(1,6)))+[S if prefix=='Ss' else C]
            assert grid==sorted(grid)
            yield 3,'runs nested grids '+prefix,grid
    elif name=='orders':
        v=select('ordercheck',site=s)
        a=select('extra',source=s)
        n,d=cells(select('main',source=s),'N D')
        j,k,m=cells(v,'fatal no_permutation order_failure')
        assert j+k+m==n-d
        yield 2,'ordercheck and extra',[j,k,n-d-j-k,entry(v,'order_dependent')]+cells(a,'kernel endpoint_pass_C_fail endpoint_pass_S_fail')
    elif name=='vel':
        q=select('speed',source=s,group='point')
        n,c,d,t,e,b,w=cells(q,'N C D T TnotC intrinsic weak_pre')
        assert n-b-c==entry(q,'extra_C_fail') and b>=w>=entry(q,'coast')
        yield 2,'speed, individual',[n,entry(q,'coast'),w,b,n-b-c,c,d,t,entry(q,'X'),c-d,t-d-e]
    elif name=='quality':
        k={'Lane':'point_plus_lane','Chord':'same_ids_chord','Chord rebuilt':'chord','Distinct':'lane_unique'}[cols[1]]
        r=select('robust',source=s,variant=k)
        n,c,d,z,t,e=cells(r,'N C D S T TnotC')
        yield 3,'robust '+k,[n,c,d,z,t,c-d,t-d-e]
    elif name=='recording':
        a,num=site.rsplit(' ',1)
        p=sorted(allrows('runs',source=sites[a]),key=lambda r:int(r['run']))[int(num)-1]
        n,c,d,z,t,e=cells(p,'N C D S T TnotC')
        yield 2,'runs '+p['run'],[n,c,d,z,t,c-d,t-d-e]+cells(p,'equiX matchT')
    elif name=='inputs':
        p=allrows('coverage',site=s)
        r=select('sources',series=s)
        yield 2,'sources and coverage',cells(r,'rows exact_duplicates unresolved_rows')+[len(p),
          sum(int(z['n8'])>0 for z in p)]+[sum(int(z[k]) for z in p) for k in ['centers','stable','n8']]
    elif name=='scales':
        g=lambda k:select('geometry',source=s,quantity=k)
        yield 2,'geometry medians and quartiles',[entry(g(a),'median') for a in ('median_speed_ms','headway_s','abs_speed_check_ms','speed_range_ms','B_s')]+cells(g('K_clock'),'q1 median q3')
    elif name=='sampling':
        yield 2,'extraction standard and sensitivities',[frac(select('extraction',optional=True,source=s,screen='point',variant=v)) for v in
              ('standard','early','late','back_first','front','rear','unflagged')]
    elif name=='length':
        yield 2,'sensitivity chain length',[frac(select('sensitivity',optional=True,source=s,variant='base',links=k)) for k in [4,8,12,16]]
    elif name=='ratios':
        t=[select('robust',source=s,variant=k) for k in ('lead_3','lead_5','lead_7','delta-0.5','delta+0.5')]
        assert len(set(x['N'] for x in t))==1
        yield 2,'robust paired counts',[entry(t[0],'N')]+[frac(x,'rescue','loss') for x in t]
    elif name=='motion':
        w={'Individual':'observed_speeds','Slew':'equal_slew25','Both':'observed_slew25',
           'Secant':'secant_observed','Small spread':'near_equal_observed'}[cols[1]]
        n,c,d,t,e=cells(select('sensitivity',source=s,links=8,variant=w),'N C D T TnotC')
        yield 3,'sensitivity '+w,[n,c,d,t,c-d,t-d-e,c-t+e,e]
    elif name=='windows':
        z=[select('delay',source=s,screen='point',scope=v) for v in ['all','band']]
        p=z[0]
        def rr(r):
            length=entry(r,'L_mean')
            if not length:return [None,None]
            return [100*entry(r,'R_mean')/length,100*entry(r,'frac_X')]
        yield 2,'delay paired areas',cells(p,'pair_first L_mean L_med')+rr(p)+[t*1000 for t in cells(p,'CnotT TnotC')]+[entry(z[1],'L_mean')]+rr(z[1])
    elif name=='certificate':
        r=select('certificates',source=s,screen='point',K=cols[1],family='C')
        n,g,f,u=cells(r,'continuous guaranteed forced_fail undecided')
        assert n==g+f+u
        yield 2,'certificates constant',cells(r,'K continuous success')+[f,g,n-f-g]+cells(r,'false_pass false_fail')
    elif name=='shapes':
        k=cols[2]
        x,z=[select('minimax',source=s,family=family,K=k,shape=u) for u in ['x','limit']]
        yield 3,'minimax '+family,[entry(x,'K')]+[entry(p,h)*1000 for h in ['mean_delay_loss','mean_bound'] for p in (x,z)]+[entry(x,'passed')]+cells(z,'passed only_x only_shape')
    elif name in ['coarseroad','compare']:
        p=[select('cap_roads',family=cols[0],K=cols[1],source=k) for k in sites.values()]
        if name=='compare':
            v=[frac(t,'only_bounded','only_x',':') for t in p]
        else:v=[1000*(entry(t,'mean_x_loss')-entry(t,'mean_loss')) for t in p]
        yield 2,'cap_roads all series',[entry(p[0],'K')]+v
    elif name=='restricted':
        r=select('restricted',source=s,n=cols[1])
        vals=cells(r,'n N D shuffled C S T equiX matchT T_extends X_extends')
        yield 2,'restricted prefixes',vals
    elif name=='mesh':
        r=select('continuous',inv=128,subcells=cols[0])
        a,e=cells(r,'estimate residual')
        yield 1,'continuous integral bounds',cells(r,'subcells points')+[a,e,a/(1+e),a/(1-e)]
    elif name=='cap':
        k=cols[0]
        p=select('cap',chi=k,gamma='1.25')
        a,b,c=cells(p,'uniform optimum unconstrained')
        v=[]
        for m in [32,64,128]:
            q=select('cap_matrices',optional=True,chi=k,gamma='1.25',inv=m)
            v.append(weighted(*cells(q,'finite uniform')) if q else None)
        yield 1,'cap and cap_matrices',[entry(p,'chi'),a,b,c,weighted(b,a),100*(b-a)/(c-a)]+v
    elif name=='step':
        z=allrows('cap_independent',bins=cols[0])
        nums=[10**6*(entry(p,'target')-entry(p,'piece')) for p in z]
        yield 1,'cap_independent',[entry(z[0],'bins'),len(z),min(nums),statistics.median(nums),max(nums)]
    elif name=='coarse':
        k=cols[0]
        items=[]
        for f in ['C','S','End']:
            z=[select('small_grid',K=k,family=f,shape=h) for h in ['x','bounded','mixture']]
            n,a,b=[entry(x,'mean') for x in z]
            items.extend([n,weighted(a,n),weighted(b,n)])
        yield 1,'small_grid gains',[entry(z[0],'K')]+items
    elif name=='pair':
        f,k,j=cols[:3]
        a,b=[select('paired_check',family=f,K=k,shape=t) for t in ['x',{'B':'bounded','M':'mixture'}[j]]]
        assert a['seed']==b['seed'] and a['paths']==b['paths']
        dif=(entry(b,'sum_links')-entry(a,'sum_links'))/entry(a,'paths')
        ref=entry(b,'finite')-entry(a,'finite')
        se=entry(b,'se_difference')
        yield 2,'paired_check size',[entry(b,'K')]
        yield 4,'paired_check differences',[ref,dif,se,(dif-ref)/se]
    else:raise ValueError(name)


def main(tex):
    idx={}
    status=collections.Counter()
    cross=collections.Counter()
    texts=[p.read_text(encoding='utf8') for p in tex]
    seen=set()
    for p in sorted(tg.glob('*.tex')):
        name=p.stem
        fragment=p.read_text(encoding='utf8').strip()
        if texts:
            parents=[i for i,t in enumerate(texts) if t.count(fragment)]
            if len(parents)!=1 or texts[parents[0]].count(fragment)!=1:raise ValueError((name,parents))
            cross[tex[parents[0]].name]+=1
        i=0
        for ln in fragment.splitlines():
            if '&' not in ln:continue
            i+=1
            cols=[a.strip() for a in ln.strip().removesuffix('\\\\').split('&')]
            if cols[0]: site=cols[0]
            if cols[1]: family=cols[1]
            vals={}
            for start,reason,tests in expected(name,cols,site,family):
                for j,x in enumerate(tests,start):
                    if j in vals:raise ValueError((name,i,j))
                    vals[j]=(x,reason)
            key=(name,site,*[t for j,t in enumerate(cols[1:],2) if j not in vals])
            for col,s in enumerate(cols,1):
                if not (numeric.fullmatch(s) or s=='---'):continue
                x,reason=vals.pop(col)
                if x is None:ok=s=='---'
                elif isinstance(x,str):ok=(s==x)
                else:
                    a=dec(s)
                    tol=D(10)**a.as_tuple().exponent/2 if '.' in s else D('1e-18')
                    ok=abs(a-x)<=tol
                k=(name,i,col)
                if k in idx:raise ValueError(k)
                if ok:status['blank' if s=='---' else 'checked']+=1
                else:status['bad']+=1;print('mismatch',k,site,s,x,reason)
                idx[k]=dict(table=name,row=i,column=col,printed=s,expected=x,source=reason,passed=int(ok))
            if vals:raise ValueError((name,i,vals))
            seen.add((name,i))
    with (out/'numeric_cells.csv').open(newline='') as f:
        cells_in_ledger={(t['name'],int(t['row']),int(t['col'])):t['entry'] for t in csv.DictReader(f)}
        assert cells_in_ledger=={k:v['printed'] for k,v in idx.items() if v['printed']!='---'}
    with (out/'reconciled.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=next(iter(idx.values())).keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(idx.values())
    report=dict(tables=len(set(t for t,i in seen)),rows=len(seen),**status)
    print(report,'embedded',dict(cross))
    (out/'reconciled.json').write_text(json.dumps(report,indent=2)+'\n')
    assert status['bad']==0
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tex',nargs='+',type=Path,default=[])
    main(a.parse_args().tex)

