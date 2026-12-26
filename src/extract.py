"""Build nonoverlapping-within-snapshot chains from two NGSIM sites and five TGSIM tables.
Usage in replication/ : python src/extract.py [I80 US101 ...]"""
from pathlib import Path
import os, sys, gzip, hashlib, json, collections
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from time import perf_counter
D=Path("data")
OUT=Path('datasets')
OUT.mkdir(exist_ok=True)
NG=Path(os.environ.get('NGSIM_DIR','data'))
SOURCES={'I80':'i-80','US101':'us-101','I294L1':'7zjf-a4zf','I294L2':'tpsq-zrwa',
         'I90S':'9uas-hf8b','I90M':'6a6e-vfvi','I395':'97n2-kuqi'}
LENGTHS=[4,8,12,16]
def digest(f):
    h=hashlib.sha256()
    with open(f,'rb') as r:
        for b in iter(lambda:r.read(1048576),b''):h.update(b)
    return h.hexdigest()
def normalize(tag):
    c=SOURCES[tag]; ng=tag in ('I80','US101')
    path=(NG if ng else D)/(c+'.csv.gz')
    sha=digest(path)
    if ng:
        cols=['vehicle_id','frame_id','global_time','local_y','v_length','lane_id','v_vel','preceding']
        df=pd.read_csv(path,usecols=cols,low_memory=False,float_precision='round_trip')
        df.columns=[{'vehicle_id':'id','frame_id':'tick','local_y':'u','v_length':'length','lane_id':'lane','v_vel':'v'}.get(a,a) for a in df.columns]
        df['run']=df.pop('global_time')-100*df.tick
        df[['u','length','v']]=df[['u','length','v']]*0.3048
        df['w']=0.
        assert df.run.nunique()==3
    else:
        cert=json.loads((D/(c+'.receipt.json')).read_text())
        assert cert['sha256']==sha
        df=pd.read_csv(path,low_memory=False,float_precision='round_trip')
        assert len(df)==cert['rows']
        if 'run_index' not in df:
            assert tag=='I395'
            df['run_index']=1
        ticks=df.time.to_numpy()*10
        assert np.allclose(ticks,ticks.round(),atol=1e-5,rtol=0)
        df['tick']=np.rint(ticks).astype('int64')
        if tag=='I395':df['u'],df['w']=df.yloc_kf,df.xloc_kf
        else:df['u'],df['w']=df.xloc_kf,df.yloc_kf
        df=df.rename(columns={'run_index':'run','length_smoothed':'length','lane_kf':'lane','speed_kf':'v'})
        df['preceding']=-1
    nraw=len(df)
    for col in ['run','id','lane','tick']:
        assert np.isfinite(df[col]).all() and (df[col]%1==0).all()
        df[col]=df[col].astype(np.int64)
    key=['run','tick','id']
    df=df.drop_duplicates().copy()
    ndup=nraw-len(df)
    disputed=df.duplicated(key,keep=False)
    bad=df.loc[disputed,['run','id']].drop_duplicates()
    if len(bad):
        assert (df.loc[disputed].groupby(key)[['u','w','lane']].nunique(dropna=False)<=1).all().all()
        df['disputed']=pd.MultiIndex.from_frame(df[['run','id']]).isin(pd.MultiIndex.from_frame(bad))
        df=df.drop_duplicates(key)
    else:df['disputed']=False
    assert not df.duplicated(key).any()
    stat=dict(source=tag,tag=c,sha256=sha,raw=int(nraw),duplicates=int(ndup),
        conflicting_rows=int(disputed.sum()),disputed_ids=len(bad),unique=len(df),runs=int(df.run.nunique()))
    df=df[['run','id','tick','u','w','v','length','lane','disputed','preceding']]
    return df,stat
def baselines(tag,run):
    code=SOURCES[tag]
    if tag=='I395':
        f,=D.glob(code+'*boundaries*.csv')
        a=pd.read_csv(f)*0.30
        return {lane:np.c_[a.y.to_numpy(), (a[f'x{j}']+a[f'x{j+1}']).to_numpy()/2] for lane,j in [(-5,1),(-4,2),(-3,3)]}
    paths=sorted(D.glob(f'{code}*Run_{run}-geometry-with-ramps.csv'))
    if not paths:return {}
    assert len(set(map(digest,paths)))==1
    a=pd.read_csv(paths[0]); lanes={}
    for col in a:
        if not col.startswith('x_'):continue
        lane=int(col[2:])
        if tag.startswith('I294') and abs(lane) not in (2,3,4,5):continue
        xy=a[[col,'y_'+col[2:]]].dropna().to_numpy(float)
        if len(xy)>2: lanes[lane]=xy[xy[:,0].argsort()]
    return lanes
def project(xy,u,w):
    a,b=xy.T
    assert np.all(np.diff(a)>0)
    b=gaussian_filter1d(b,2./np.median(np.diff(a)),truncate=3,mode='nearest')
    d=np.gradient(b,a)
    ar=np.r_[0.,np.hypot(np.diff(a),np.diff(b)).cumsum()]
    z=u.copy()
    for _ in range(5):
        dy=np.interp(z,a,d)
        off=z-np.clip(z,a[0],a[-1])
        pk=np.interp(z,a,b)+dy*off
        z+=((u-z)+(w-pk)*dy)/(1+dy*dy)
    dy=np.interp(z,a,d);off=z-np.clip(z,a[0],a[-1]);pk=np.interp(z,a,b)+dy*off
    scale=np.hypot(1.,dy)
    return np.interp(z,a,ar)+off*scale, np.abs(w-pk-(u-z)*dy)/scale,abs(off)*scale
def run_table(tag,run,d,chord=False,phase_ticks=50,reverse=False):
    ng=tag in ('I80','US101')
    ref=int(d.tick.min())+phase_ticks
    delta=(d.tick-ref+5)%100-5
    t=d.loc[(delta<=5)&(d.tick>=ref-5)].copy().reset_index(drop=True)
    t['mid']=t.tick-((t.tick-ref+5)%100-5)
    rec=dict(site=tag,run=int(run),raw_unique=len(d),ticks=int(d.tick.nunique()),snap_windows=int(t.mid.nunique()),
        sampled=len(t),mapped=0,landmarks=0,n_lane_frames=0,centers=0,links=0,stable=0,chains={str(n):0 for n in LENGTHS})
    if not len(t):return rec,[]
    u,w,l=[t[z].to_numpy() for z in ['u','w','lane']]
    if ng:
        s=u.copy();lat=np.zeros(len(t));end=lat.copy();lanes=[1,2,3,4,5] if tag=='US101' else [1,2,3,4,5,6]
    elif chord:
        if tag=='I395':lanes=[-5,-4,-3]
        elif tag.startswith('I294'):lanes=[-5,-4,-3,-2,2,3,4,5]
        elif tag=='I90S' and run%2==0:lanes=list(range(10,16))
        else:lanes=list(range(1,7))
        s=u.copy()
        s[~np.isfinite(w)]=np.nan
        lat=np.zeros(len(t));end=lat.copy()
    else:
        maps=baselines(tag,run)
        lanes=list(maps)
        s=np.full(len(t),np.nan);lat=s.copy();end=s.copy()
        for k,pts in maps.items():
            b=(l==k)&np.isfinite(u)&np.isfinite(w)
            if b.any():s[b],lat[b],end[b]=project(pts,u[b],w[b])
    rec['landmarks']=len(lanes)
    if not len(lanes):return rec,[]
    t['s']=s
    t['valid']=np.isfinite(s)&(lat<=3.)&(end<=2.)&np.isfinite(t.v)&np.isfinite(t.length)&(t.length>0)&~t.disputed
    t=t.loc[t.lane.isin(lanes)].copy()
    # No chain may bridge an unordered vehicle at any frame.
    whole=t.groupby(['tick','lane']).s.transform('count')==t.groupby(['tick','lane']).s.transform('size')
    t=t[whole].sort_values(['tick','lane','s','id'],ascending=[True,True,False,True],ignore_index=True)
    rec['n_lane_frames']=int(t.groupby(['tick','lane']).ngroups)
    rec['mapped']=int(t.valid.sum())
    if not len(t): return rec,[]
    # Each link remains in the same lane between the same consecutive IDs for all 11 frames.
    i=t.id.to_numpy();s=t.s.to_numpy();valid=t.valid.to_numpy();le=t.length.to_numpy()
    tm=t.tick.to_numpy();mid=t.mid.to_numpy();lane=t.lane.to_numpy();v=t.v.to_numpy()
    gap=s[:-1]-s[1:]-(le[:-1] if ng else (le[:-1]+le[1:])/2.)
    if chord:
        gap=np.hypot(np.diff(t.u.to_numpy()),np.diff(t.w.to_numpy()))-(le[:-1]+le[1:])/2
    central=np.flatnonzero(tm==mid)
    rec['centers']=len(central)
    a=(tm[1:]==tm[:-1])&(lane[:-1]==lane[1:])&valid[:-1]&valid[1:]&(gap>0)
    if ng:a &= i[:-1]==t.preceding.to_numpy()[1:]
    idx=np.flatnonzero(a)
    rec['links']=int((a & (tm[:-1]==mid[:-1])).sum())
    if not len(idx):return rec,[]
    pairs=pd.DataFrame(dict(mid=mid[idx],ln=lane[idx],p=i[idx],q=i[idx+1]))
    group=pairs.groupby(['mid','ln','p','q'],sort=False)
    counts=group.p.transform('size').to_numpy()
    assert np.max(counts)<=11
    b=idx[(counts==11)&(tm[idx]==mid[idx])]
    rec['stable']=len(b)
    ok=np.zeros(len(t),dtype=bool); ok[b]=True
    coast=(v>=3)&(v<=40)
    # Auxiliary speed measured from the flanking endpoints of the one-second segment.
    edge=t.loc[(tm==mid-5)|(tm==mid+5),['mid','id','s','tick']].copy()
    sec=edge.assign(phase=edge.tick-edge.mid).pivot(index=['mid','id'],columns='phase',values='s')
    keys=pd.MultiIndex.from_arrays([mid[central],i[central]])
    vs=np.full(len(t),np.nan)
    if 5 in sec and -5 in sec:vs[central]=(sec[5]-sec[-5]).reindex(keys).to_numpy()
    elig=np.flatnonzero(ok)
    rec['abs_speed_discrepancy_median']=float(np.median(abs(v[elig]-vs[elig]))) if len(elig) else None
    rec['sampled_links_nearby']=int((ok & coast).sum())
    rows=[]
    for n in LENGTHS:
        last=len(t) if reverse else -1
        for j in (elig[::-1] if reverse else elig):
            if (j+n>=last if reverse else j<=last) or j+n>=len(t):continue
            if not ok[j:j+n].all() or not coast[j:j+n+1].all(): continue
            sl=slice(j,j+n+1)
            assert len(set(i[sl]))==n+1 and np.isfinite(vs[sl]).all()
            rows.append(dict(site=tag,run=int(run),tick=int(tm[j]),lane=int(lane[j]),n=n,
                id=i[sl].copy(),v=v[sl].copy(),g=gap[j:j+n].copy(),w=vs[sl].copy(),length=le[sl].copy()))
            rec['chains'][str(n)]+=1
            last=j if reverse else j+n
    return rec,rows
def build(tag,chord=False):
    start=perf_counter()
    df,stat=normalize(tag)
    records=[];rows=[]
    for run,d in df.groupby('run',sort=True):
        r,a=run_table(tag,run,d,chord);records.append(r);rows.extend(a)
        print(tag,run,'centers',r['centers'],'links',r['stable'],'n',r['chains'],'v_err',r.get('abs_speed_discrepancy_median'),flush=True)
    prefix=tag+('_chord' if chord else '')
    stat['coverage']=records;stat['counts']={}
    for n in LENGTHS:
        a=[row for row in rows if row['n']==n]
        stat['counts'][n]=len(a)
        if not a:continue
        base={k:np.stack([row[k] for row in a]) for k in a[0]}
        seen=set();unique=[];same=set()
        for row in a:
            k={(row['run'],int(i)) for i in row['id']}
            unique.append(not seen.intersection(k))
            if unique[-1]:seen.update(k)
            v={(row['run'],row['tick'],int(i)) for i in row['id']}
            assert not same.intersection(v)
            same.update(v)
        base['unique']=np.array(unique)
        assert (base['g']>0).all()
        np.savez_compressed(OUT/f'{prefix}_{n}.npz',**base)
    (OUT/f'{prefix}.json').write_text(json.dumps(stat,indent=2,allow_nan=False)+'\n')
    print('done',tag,stat['counts'],'elapsed',round(perf_counter()-start,2),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:] or list(SOURCES):build(tag)
