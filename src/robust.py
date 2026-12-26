"""Order, recording separation, leader strength and point-screen audit. No pooled inference."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from extract import SOURCES,OUT
from quality import screen,timeclear
from roads import describe,formula,simulate,bulk
def leader(g,v,lead):
    V=np.broadcast_to(v[:,None],(len(v),9)).copy()
    r=np.ones_like(g)
    res={}
    for label,m,k,clock in [('C',0,0,0.),('D',0,1,0.),('S',1,0,0.),('T',1,0,.2),
                             ('C4',0,4,0.),('C8',0,8,0.),('C16',0,16,0.)]:
        p,h=bulk(g,V,r,3.,7.,m,k,0,0.,clock,1e-9,lead)
        res[label]=p
    return res
def compare(tag):
    rows=[];quality=[];lag=[]
    def at(variant,res,idx=None):
        rows.append(dict(source=tag,variant=variant,**describe(res,8,idx)))
    ng=tag in ('I80','US101')
    if not ng:
        f=OUT/f'{tag}_chord_8.npz'
        if f.exists():
            chord=dict(np.load(f,allow_pickle=False))
            cv=np.median(chord['v'],axis=1)
            ok=screen(tag,chord,False)
            cr=formula(chord['g'],cv,np.ones_like(chord['g']))
            at('chord',cr,ok)
            at('chord_filtered',cr,screen(tag,chord,True))
    pf=OUT/f'{tag}_8.npz'
    if not pf.exists():return rows,quality,lag
    tab=dict(np.load(pf,allow_pickle=False))
    v=np.median(tab['v'],axis=1)
    g=tab['g'];r=np.ones_like(g)
    p=formula(g,v,r,True)
    valid=screen(tag,tab,True)
    direction=screen(tag,tab,False)
    assert direction.all(),(tag,'wrong orientation',int((~direction).sum()))
    for run in np.unique(tab['run']):
        for ln in np.unique(tab['lane'][tab['run']==run]):
            ii=(tab['run']==run)&(tab['lane']==ln)
            quality.append(dict(source=tag,run=run,lane=ln,valid=int(valid[ii][0]),N=ii.sum(),
                v_error=np.median(abs(tab['v'][ii]-tab['w'][ii])),
                v_bad=((tab['v'][ii]-tab['w'][ii])**2>4.).mean(),
                secant_nonpositive=(tab['w'][ii]<=0.).mean()))
    at('primary_point_only',p)
    at('point_plus_lane',p,valid)
    at('lane_unique',p,valid&tab['unique'])
    if ng:
        band=timeclear(tag,tab)
        at('time_clear',p,band)
        at('time_clear_unique',p,band&tab['unique'])
    for lead in [3.,5.,7.]:
        l=leader(g,v,lead)
        if lead==3.:
            for k in l:assert (l[k]==p[k]).all(),(tag,k)
        at('lead_%.0f'%lead,l,valid)
    at('recorded',simulate(g,tab['v'],r),valid)
    at('slew',simulate(g,np.broadcast_to(v[:,None],tab['v'].shape).copy(),r,J=25.),valid)
    at('both',simulate(g,tab['v'],r,J=25.),valid)
    for d in [-.5,.5]:at('delta%+.1f'%d,formula(g+d,v,r),valid)
    for i in range(5,16):
        a=formula(g,v,r*(i/10.))
        lag.append(dict(source=tag,delay=i/10.,**describe(a,8,valid)))
    # Independent geometry on the identical member IDs. No reselection of valid chains here.
    if not ng:
        from extract import normalize
        a,_=normalize(tag)
        a=a.set_index(['run','tick','id']).sort_index()
        key=pd.MultiIndex.from_arrays([np.repeat(tab['run'],9),np.repeat(tab['tick'],9),tab['id'].ravel()])
        co=a[['u','w']].reindex(key).values.reshape(len(g),9,2)
        dd=np.linalg.norm(np.diff(co,axis=1),axis=2)-(tab['length'][:,:-1]+tab['length'][:,1:])/2.
        assert np.isfinite(dd).all()
        alt=formula(dd,v,r)
        at('same_ids_chord',alt)
        at('same_ids_chord_lane',alt,valid)
        for rec in quality:
            ids=(tab['run']==rec['run'])&(tab['lane']==rec['lane'])
            delta=np.abs(g[ids]-dd[ids]).ravel()
            rec.update(dict(median_abs_gap=np.median(delta),p95_abs_gap=np.quantile(delta,.95),
                        pairs_flip_C=int(((alt['C'][ids]==8)!=(p['C'][ids]==8)).sum()),
                        pairs_flip_D=int(((alt['D'][ids]==8)!=(p['D'][ids]==8)).sum())))
    return rows,quality,lag
if __name__=='__main__':
    reports=[];checks=[];lags=[]
    for tag in sys.argv[1:] or list(SOURCES):
        r,q,b=compare(tag)
        reports.extend(r);checks.extend(q);lags.extend(b)
        print(tag,'quality',[(a['variant'],a['N'],a['C'],a['D'],a['T']) for a in r if a['variant'] in ['chord','point_plus_lane','primary_point_only','lead_7','lead_5','recorded','both','time_clear_unique']])
    if len(sys.argv)==1:
        for key,a in [('robust',reports),('checked_lag',lags),('lane_diag',checks)]:
            pd.DataFrame(a).to_csv('results/'+key+'.csv',index=False,float_format='%.12g')
        pd.concat([pd.read_csv(OUT/f'{tag}_map.csv') for tag in SOURCES],ignore_index=True).to_csv('results/map_diagnostics.csv',index=False,float_format='%.12g')
