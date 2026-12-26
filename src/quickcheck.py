"""Check the synthetic path or the reference table cells. Run from the root."""
import argparse
from pathlib import Path
import cellcheck as cc
def quick(which):
    ref=Path('reference')
    Path('checks').mkdir(exist_ok=True)
    if which=='tables':
        cc.data=ref/'results'
        cc.tg=ref/'tables'
        cc.out=Path('checks/quick')
        cc.out.mkdir(exist_ok=True)
        (cc.out/'numeric_cells.csv').write_bytes((ref/'checks/numeric_cells.csv').read_bytes())
        cc.main([])
        for suffix in ('csv','json'):
            f='reconciled.'+suffix
            assert (cc.out/f).read_bytes()==(ref/'checks'/f).read_bytes()
        print('Reference numerical entries verified.')
        return
    results=('asymptotes atoms cap cap_density cap_independent cap_matrices coarse '
             'continuous dependent distribution envelope extra_grids finite followup '
             'montecarlo optimal_density paired_check small_grid').split()
    tests='delay replay verification'.split()
    jobs=[Path('results')/(k+'.csv') for k in results]+[Path('checks')/(k+'.json') for k in tests]
    bad=[str(k) for k in jobs if not k.is_file() or k.read_bytes()!=(ref/k).read_bytes()]
    print(len(jobs)-len(bad),'of',len(jobs),'synthetic files agree exactly.')
    if bad:raise RuntimeError('Different or missing products: '+', '.join(bad))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('The checks require Python assertions')
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=['synthetic','tables'])
    quick(a.parse_args().mode)

