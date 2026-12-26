"""Compare a reproduced run with a reference or two complete runs.

No tolerance is applied. CSV order is retained. For gzip outputs, compare the
uncompressed files. For NPZ files compare every named array, including dtype.
Presentational ordering of source records is checked by multiset.py. Fields
describing the original byte stream are reported separately, only after the
corresponding canonical source digests have been shown to match.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import gzip
import hashlib
import json
import numpy as np

BASE_CHECKS = ('audit.json','claim_values.csv','numeric_cells.csv','delay.json',
               'i395_duplicates.json','minimax.json','replay.json','verification.json',
               'chain_audit.csv','irregular_grids.csv','reconciled.csv','reconciled.json')

def sha(f):
    h=hashlib.sha256()
    reader=gzip.open if f.suffix=='.gz' else open
    with reader(f,'rb') as r:
        for block in iter(lambda:r.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def rows(f):
    with f.open(newline='',encoding='utf8') as r: return list(csv.DictReader(r))

def arrays(x,y):
    with np.load(x,allow_pickle=False) as a,np.load(y,allow_pickle=False) as b:
        if sorted(a.files)!=sorted(b.files): raise ValueError('named array sets differ')
        for k in a:
            u,v=a[k],b[k]
            if u.dtype!=v.dtype or u.shape!=v.shape or not np.array_equal(u,v,equal_nan=u.dtype.kind in 'fc'):
                raise ValueError(k+' array differs')
        return len(a.files)

def compare(reference,run,full=False,graphics=True):
    report={'matches':{},'reordered_or_recompressed':{},'mismatch':{},'fields_compared':0}
    tally=Counter()
    def check(f,other=None,mode='exact'):
        src=reference/f
        dst=run/(other or f)
        try:
            if not src.is_file() or not dst.is_file():raise FileNotFoundError(f)
            if mode=='array':
                report['fields_compared']+=arrays(src,dst)
            elif mode=='source':
                if 'checks/record_digests.csv' not in report['matches']:
                    raise ValueError('first check sorted source digests')
                a,b=rows(src),rows(dst)
                if len(a)!=7 or len(b)!=7:raise ValueError('expected seven series')
                for x,y in zip(a,b):
                    if x['csv_sha256']!=y['csv_sha256']:
                        report['reordered_or_recompressed'][x['series']+'_csv']=[x['csv_sha256'],y['csv_sha256']]
                    del x['csv_sha256'],y['csv_sha256']
                if a!=b:raise ValueError('non-hash columns differ')
            elif mode=='metadata':
                if 'checks/record_digests.csv' not in report['matches']:
                    raise ValueError('first check sorted source digests')
                a,b=[json.loads(g.read_bytes()) for g in [src,dst]]
                if a['sha256']!=b['sha256']:
                    report['reordered_or_recompressed'][src.stem+'_gzip']=[a['sha256'],b['sha256']]
                del a['sha256'],b['sha256']
                if a!=b:raise ValueError('extraction metadata differ')
            elif sha(src)!=sha(dst): raise ValueError('different digest')
            report['matches'][other or f]=mode
            key=(other or f).split('/')[0]+'/'+mode
            tally[key]+=1
        except Exception as e:
            report['mismatch'][other or f]=repr(e)
    rec='checks/record_digests.csv'
    check(rec if (reference/rec).is_file() else 'checks/initial_record_digests.csv',rec)
    for name in BASE_CHECKS: check('checks/'+name)
    for d in ['results','tables']+(['datasets'] if full else []):
        files=sorted(p for p in (reference/d).rglob('*') if p.is_file())
        if not files: report['mismatch'][d]='missing reference directory'
        for p in files:
            f=p.relative_to(reference).as_posix()
            mode='exact'
            if f=='results/sources.csv':mode='source'
            # Only these seven dictionaries record SHA-256 values of raw exports.
            # Chord geometry is a list. Verify it byte for byte like the maps.
            elif d=='datasets' and p.name in {
                'I80.json','US101.json','I294L1.json','I294L2.json',
                'I90M.json','I90S.json','I395.json'}:mode='metadata'
            elif p.suffix=='.gz':mode='uncompressed'
            elif p.suffix=='.npz':mode='array'
            check(f,mode=mode)
        if full:
            extras=sorted({p.relative_to(run).as_posix() for p in (run/d).rglob('*') if p.is_file()}-
                          {p.relative_to(reference).as_posix() for p in files})
            if extras:report['mismatch'][d+'/extra']=extras
    if graphics:
        gd='layout_v3/figs' if (reference/'layout_v3/figs').is_dir() else 'figs'
        plots=sorted((reference/gd).glob('*.pdf'))
        pins=reference/gd/'sha256.csv'
        if pins.is_file():
            mapping=rows(pins)
            if len(mapping)!=7:report['mismatch'][gd]='expected seven reference hashes'
            for item in mapping:
                f='figs/'+item['file']
                if (run/f).is_file() and sha(run/f)==item['sha256']:
                    report['matches'][f]='exact'
                    tally['figs/exact']+=1
                else:report['mismatch'][f]='different or absent PDF'
        else:
            if len(plots)!=7:report['mismatch'][gd]='expected seven PDFs'
            for p in plots:check(gd+'/'+p.name,'figs/'+p.name)
    report['tally']=dict(tally)
    report['pass']=not report['mismatch']
    return report
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path('reference'))
    p.add_argument('--run',type=Path,default=Path('.'))
    p.add_argument('--full',action='store_true',help='Include extracted arrays and maps from a full run')
    p.add_argument('--no-graphics',action='store_true',help='Skip PDF equality test on a different font stack')
    p.add_argument('--out',type=Path,default=Path('checks/comparison.json'))
    args=p.parse_args()
    result=compare(args.reference,args.run,args.full,not args.no_graphics)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(result['tally'],result['fields_compared'],'arrays compared')
    print('Reordered input CSVs or recompressed files',list(result['reordered_or_recompressed']))
    print('Mismatch',result['mismatch'])
    if not result['pass']:raise SystemExit(1)

