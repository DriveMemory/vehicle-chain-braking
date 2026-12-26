"""Record the data used for the study and check duplicated positions.
Only direct retrieval links and file fingerprints are exported. No vehicle IDs.
"""
import sys, json, gzip, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from extract import D, NG, SOURCES, OUT, digest, baselines

def raw_hash(f):
    h=hashlib.sha256()
    with gzip.open(f,'rb') as r:
        for b in iter(lambda:r.read(2**20),b''):h.update(b)
    return h.hexdigest()

def provenance(tag):
    ng=tag in ['I80','US101']
    src=SOURCES[tag]
    code='8ect-6jqj' if ng else src
    release=json.loads((D/(code+'.json')).read_bytes())
    stats=json.loads((OUT/(tag+'.json')).read_bytes())
    f=(NG if ng else D)/(src+'.csv.gz')
    sha=raw_hash(f)
    if not ng:
        receipt=json.loads((D/(src+'.receipt.json')).read_bytes())
        assert sha==receipt['csv_sha256']
    report=dict(series=tag,release=code,rows=stats['raw'],csv_sha256=sha,metadata_updated=release.get('rowsUpdatedAt'),
                exact_duplicates=stats['duplicates'],unresolved_rows=stats['conflicting_rows'],
                conflicted_ids=stats['disputed_ids'],deduplicated_keys=stats['unique'],
                runs=stats['runs'],n8=stats['counts']['8'])
    if tag=='I395':
        df=pd.read_csv(f,low_memory=False,float_precision='round_trip')
        key=['time','id']
        d=df.drop_duplicates()
        grp=d.loc[d.duplicated(key,keep=False)].groupby(key)
        assert (grp.size()==2).all()
        dup={'conflicting_keys':int(grp.ngroups),
             'field_differences':{field:int((grp[field].nunique(dropna=False)>1).sum()) for field in df if field not in key}}
        print(dup)
        assert sum(dup['field_differences'][x] for x in ['xloc_kf','yloc_kf','lane_kf'])==0
        Path('checks/i395_duplicates.json').write_text(json.dumps(dup,indent=2)+'\n')
    maps=[]
    if not ng:
        for run in stats['coverage']:
            rn=run['run']
            paths=sorted(D.glob(src+('*boundaries*.csv' if tag=='I395' else '*Run_'+str(rn)+'-geometry-with-ramps.csv')))
            lanes=sorted(baselines(tag,rn))
            for fn in paths or [None]:
                maps.append(dict(source=tag,run=rn,filename=fn.name if fn else '',sha256=digest(fn) if fn else '',
                        lanes=' '.join(map(str,lanes)),n=run['chains']['8']))
    print(tag,sha[:12],report['n8'],flush=True)
    return report,maps
if __name__=='__main__':
    rec=[];files=[]
    for tag in sys.argv[1:] or SOURCES:
        r,m=provenance(tag)
        rec.append(r);files+=m
    if len(sys.argv)==1:
        pd.DataFrame(rec).to_csv('results/sources.csv',index=False)
        pd.DataFrame(files).to_csv('results/maps.csv',index=False)
