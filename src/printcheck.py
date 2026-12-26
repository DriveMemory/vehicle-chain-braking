"""Read the expanded TeX sources and verify the manually set rows in the supplement.

Run locally on the machine used for the analyses, after run.sh, with
    python src/printcheck.py manuscript/main.tex manuscript/supplement.tex
No calculations or changes to either manuscript file are made by the TeX engine.
"""
import sys
from pathlib import Path
import itertools,re,csv,json
from fractions import Fraction as F
import cellcheck as cc

def body(s,label):
    table=s.split(r'\label{tab:'+label+'}')[1].split(r'\end{table}')[0]
    return [[x.strip().replace('$','') for x in ln[:-2].split('&')]
            for ln in table.split(r'\midrule')[-1].splitlines() if '&' in ln and ln.endswith('\\\\')]

def cases(s):
    rows=body(s,'systems')
    sym={'U':'U','V':'T','X':'x','S':'s','B':'b','P':'reg','nearest':'near'}
    expected=[]
    for law,alpha,m,chi,grids,n in rows:
        dims=itertools.product([sym[law]],[0] if alpha=='0' else [-1,1],
                 map(int,m.split(',')),map(F,chi.split(',')),[sym[t.strip()] for t in grids.split(',')])
        subs=list(dims)
        assert len(subs)==int(n)
        expected.extend(subs)
    actual=[]
    for r in cc.read('finite'):
        assert F(r['inv'])**2==F(r['K'])*F(r['chi'])
        actual.append((r['law'],int(float(r['alpha'])),int(r['inv']),F(r['chi']),r['grid']))
    assert len(expected)==len(set(actual))==307 and sorted(expected)==sorted(actual)
    return dict(rows=len(rows),systems=len(expected))

def extra(s):
    seen=0
    for key,mean,b,old,new in body(s,'resample'):
        inv=int(re.search(r'm=(\d+)',key)[1])
        K=int(re.search(r'K=(\d+)',key)[1]) if 'K=' in key else 0
        initial=cc.select('montecarlo',inv=inv,K=K,grid='reg' if K else 'continuous',law='U',alpha=0)
        newrun=cc.select('followup',inv=inv,K=K)
        if K: ref=float(initial['exact'])
        else:ref=float(max(cc.allrows('continuous',inv=inv),key=lambda r:int(r['points']))['estimate'])
        assert int(newrun['M'])==200000 and int(b)==int(initial['M']) and newrun['seed']!=initial['seed']
        assert float(mean)==round(ref,6)
        assert old=='{:.6f} ({:.6f})'.format(float(initial['sample']),float(initial['SE']))
        assert new=='{:.6f} ({:.6f})'.format(float(newrun['mean']),float(newrun['se']))
        seen+=1
    assert seen==2
    return dict(rows=seen)

def structural(s):
    stats=json.loads(Path('checks/verification.json').read_bytes())
    lag=json.loads(Path('checks/delay.json').read_bytes())
    g=stats['direct_check']
    m=g['modes']*g['draws']
    tot=sum(w[4] for w in stats['chain_check']['rows'])
    test=[(g['draws'],max(g['max_abs_error_s'][:2])),(m,max(g['max_abs_error_s'][2:])),
          (g['threshold_tests']-m,0),(tot,stats['chain_check']['discrepant']),
          (stats['enumerate_check']['action_vectors'],stats['enumerate_check']['discrepant']),
          (stats['ode_check']['pairs'],stats['ode_check']['max_abs_error_gap_m']),
          (lag['pair']['cases'],lag['pair']['root_max_abs_m']),(lag['structured']['cases'],0)]
    # The two zero-error cases with no saved error count correspond to assertions in
    # verify.py / lag_check.py. Their JSON files are emitted only if assertions pass.
    a=body(s,'tests')
    assert len(test)==len(a)
    for (n,e),(_,n0,val) in zip(test,a):
        assert n==int(n0.split()[0])
        if val.startswith('<'):
            mant,ex=re.fullmatch(r'<([.0-9]+)\\times10\^\{(-\d+)\}',val.split()[0]).groups()
            assert e<float(mant)*10**int(ex)
        else: assert e==int(val.split()[0])
    return dict(rows=len(test),conditional_assertion_rows=[3,8])

def ids(s,t,bib):
    # Check that each release table ID occurs in both the DOT registry references
    # and the retrieval records, with the same persistent identifiers.
    source=cc.read('sources')
    result={}
    for program,road,tag,doi in body(s,'doi'):
        cid=tag.split('{')[1][:-1]
        persistent=doi.split('{')[1][:-1]
        count=sum(int(a['release']==cid) for a in source)
        assert count==(2 if 'NGSIM' in program else 1)
        match=[b for b in bib.split('@misc') if cid in b and persistent in b]
        assert len(match)==1 and match[0].split('{',1)[1].split(',')[0] in t
        result[cid]=persistent
    assert len(result)==6
    return dict(rows=len(result),identifiers=result)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('The checks require assertions')
    p,q=map(Path,sys.argv[1:])
    cc.main([p,q])
    t=p.read_text(encoding='utf8')
    s=q.read_text(encoding='utf8')
    bib=(p.parent/'refs.bib').read_text(encoding='utf8')
    info=dict(sets=cases(s),followup=extra(s),structural=structural(s),input=ids(s,t,bib))
    n=[x.count(r'\begin{table}') for x in (t,s)]
    assert sum(n)==len(list(Path('tables').glob('*.tex')))+len(info),n
    info['counts']=n
    Path('checks/printed.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)

