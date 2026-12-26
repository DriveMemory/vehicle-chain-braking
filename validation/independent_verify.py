"""Independent physical validation of 8-link chains from the analysis root, with no project import."""
import subprocess,io,json,sys,csv
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
sites='I80 US101 I294L1 I294L2 I90S I90M I395'.split()
families=['C','D','S','T','equiX','matchT','equiB','obs_C','obs_D','obs_S','obs_T','obs_X']
def audit(site):
    f=Path('datasets')/(site+'_8.npz')
    s=np.load(f,allow_pickle=False)
    ss=io.StringIO()
    np.savetxt(ss,np.hstack([s['v'],s['g']]),fmt='%.17g')
    out=subprocess.run([root/'crosscheck'],input=ss.getvalue().encode(),stdout=subprocess.PIPE,check=True)
    paths=pd.read_csv(io.BytesIO(out.stdout),names=families,header=None)
    truth=pd.read_csv('results/road/'+site+'_cases.csv.gz')
    assert len(s['id'])==len(paths)==len(truth)
    for field in ['run','tick','lane']:
        assert np.array_equal(truth[field],s[field])
    assert np.array_equal(truth[['id_'+str(i) for i in range(9)]].values,s['id'])
    report={'rows':len(paths),'prefix':{},'success':{},'differences':0}
    for q in families[:-1]:
        dif=np.flatnonzero(truth[q]!=paths[q])
        if len(dif):print('discrepancy',site,q,len(dif),[(int(k),int(truth[q][k]),int(paths[q][k])) for k in dif[:5]])
        report['prefix'][q]=dict(compared=len(paths),mismatch=int(len(dif)),success=int((paths[q]==8).sum()))
        report['differences']+=int(len(dif))
    loss=(paths.C==8)&(paths.D<8)
    T=(paths['T']==8)
    X=(paths.equiX==8)
    M=(paths.matchT==8)
    overlap={}
    for name,other in [('reciprocal_X',X),('same_endpoint_M',M)]:
        elements=dict(both=loss&T&other,only_clock=loss&T&~other,only_sustained=loss&~T&other,neither=loss&~T&~other)
        overlap[name]={k:int(z.sum()) for k,z in elements.items()}
        assert sum(overlap[name].values())==int(loss.sum())
        assert np.all(~other|(paths.C==8)) and np.all(other|(paths.D<8))
    report['on_lost_stops']=overlap
    print(site,'on C minus D',int(loss.sum()),overlap,flush=True)
    v=pd.read_csv('results/speed.csv')
    ref=v[(v.source==site)&(v.group=='point')].iloc[0]
    # The matched individual-speed control X is published as aggregate counts.
    x=paths.obs_X==8
    t=paths.obs_T==8
    c=paths.obs_C==8
    d=paths.obs_D==8
    obs={'X':sum(x),'XnotT':sum(x&~t),'TnotX':sum(t&~x),'C':sum(c),'D':sum(d),'T':sum(t),'loss':sum(c&~d),'rescue':sum(c&~d&t)}
    for name,num in obs.items():
        target=int(ref[name])
        report['success'][name]=dict(reference=target,independent=int(num))
        if target!=num:
            print('aggregate',site,name,target,num)
            report['differences']+=1
    print(site,'mismatch',report['differences'],'matched success',obs,flush=True)
    return report
if __name__=='__main__':
    summary={site:audit(site) for site in sites}
    cases=sum(a['rows'] for a in summary.values())
    mismatches=sum(a['differences'] for a in summary.values())
    info=dict(prefix_comparisons=cases*(len(families)-1),totals_compared=sum(len(a['success']) for a in summary.values()),mismatches=mismatches,series=summary)
    (root/'independent_physics.json').write_text(json.dumps(info,indent=2)+'\n')
    print({q:v for q,v in info.items() if q!='series'})
    assert not mismatches
