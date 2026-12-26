"""Geometry and source-identifier checks independent of stopping outcomes."""
from extract import *
import math
def qual(tag):
    df,stat=normalize(tag)
    ng=tag in ['I80','US101']
    logs=[];bounds=[]
    for run,d in df.groupby('run'):
        ref=d.tick.min()+50
        if ng:
            t0=run+100*d.tick.min();t1=run+100*d.tick.max()
            bounds.append([run,t0,t1])
        maps={} if ng else baselines(tag,run)
        first=d.loc[(d.tick>=ref-5)&(((d.tick-ref+5)%100)<=10)].sort_values(['id','tick'])
        for lane,k in first.groupby('lane'):
            delta=k.tick.diff()
            per=(k.id==k.id.shift(1))&(delta==1)&(k.v>3.)&np.isfinite(k.u)
            du=k.u.diff().loc[per].to_numpy()
            orient=np.nanmedian(du) if len(du) else np.nan
            good=k[(np.isfinite(k.u))&(np.isfinite(k.w))]
            off=np.nan;prop=np.nan
            if lane in maps and len(good):
                _,errs,edge=project(maps[lane],good.u.to_numpy(),good.w.to_numpy())
                off=np.median(errs);prop=np.mean((errs<=3.)&(edge<=2.))
            keep=(orient>0 and (ng or off<=1.8))
            logs.append(dict(site=tag,run=run,lane=lane,sampled=len(k),finite=len(good),steps=len(du),
                      step_m=orient,lateral_median_m=off,point_screen=prop,quality=int(keep)))
    log=pd.DataFrame(logs)
    log.to_csv(OUT/f'{tag}_map.csv',index=False,float_format='%.12g')
    if ng:
        # Public table row counts, including repeated observations.
        col=next(j for j in json.loads((D/'8ect-6jqj.json').read_text())['columns'] if j['fieldName']=='location')
        seen=int(next(i['count'] for i in col['cachedContents']['top'] if i['item']==SOURCES[tag]))
        assert seen==stat['raw']
        pd.DataFrame(bounds,columns=['run','min_ms','max_ms']).to_csv(OUT/f'{tag}_times.csv',index=False)
    else:
        records=[];rows=[]
        for run,d in df.groupby('run'):
            r,a=run_table(tag,run,d,chord=True);rows.extend([q for q in a if q['n']==8]);records.append(r)
        if rows:
            base={k:np.stack([row[k] for row in rows]) for k in rows[0]}
            np.savez_compressed(OUT/f'{tag}_chord_8.npz',**base)
        (OUT/f'{tag}_chord.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    path=OUT/f'{tag}_8.npz'
    if not path.is_file():print(tag,'no 8-link windows');return
    record=dict(np.load(path,allow_pickle=False))
    idx=screen(tag,record,True)
    direc=screen(tag,record,False)
    print(tag,'points',len(idx),'orientation passed',sum(direc),'map passed',sum(idx),
          'chord',len(rows) if not ng else '-',flush=True)
    print('negative or missing orientation',log[~(log.step_m>0)&(log.sampled>30)][['run','lane','step_m']].to_dict('records')[:10])
def screen(tag,tab,good=True):
    df=pd.read_csv(OUT/f'{tag}_map.csv')
    z={(r.run,r.lane):(r.quality==1 if good else r.step_m>0) for r in df.itertuples()}
    return np.array([z.get((run,lane),False) for run,lane in zip(tab['run'],tab['lane'])],bool)
def timeclear(tag,tab):
    times=pd.read_csv(OUT/f'{tag}_times.csv')
    # Avoid any other run's timestamp interval, plus a 180 s buffer on either end.
    ok=np.ones(len(tab['tick']),bool)
    for a in times.itertuples():
        t=tab['run']+100*tab['tick']
        ok&=(tab['run']==a.run)|(t<a.min_ms-180000)|(t>a.max_ms+180000)
    return ok
if __name__=='__main__':
    for tag in sys.argv[1:] or list(SOURCES):qual(tag)
