"""Secondary checks of the phase, packing, bounding box anchor and ramp flags."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from extract import normalize,SOURCES,OUT,D,run_table
from quality import screen
from roads import describe,formula
def summary(tag):
    rows=[]
    df,_=normalize(tag)
    def evaluate(tab,variant,gaps=None,idx=None):
        mask=screen(tag,tab)
        if idx is not None:mask=mask & idx
        if gaps is None:gaps=tab['g']
        v=np.median(tab['v'],axis=1)
        res=formula(gaps,v,np.ones_like(gaps))
        for key,ok in [('point',idx if idx is not None else np.ones(len(mask),bool)),('lane',mask)]:
            d=describe(res,8,ok)
            rows.append(dict(source=tag,screen=key,variant=variant,nonpositive=int(((gaps.min(axis=1)<=0)&ok).sum()),
                    **{k:d[k] for k in ['N','C','D','S','T','loss','rescue','CnotT','TnotC','C4','C8','C16']}))
    mainfile=OUT/f'{tag}_8.npz'
    for variant,q,reverse in [('standard',50,False),('back_first',50,True),('early',25,False),('late',75,False)]:
        a=[]
        for run,r in df.groupby('run'):
            _,tmp=run_table(tag,run,r,phase_ticks=q,reverse=reverse)
            a.extend(p for p in tmp if p['n']==8)
        if not a:
            if variant=='standard':assert not mainfile.exists()
            continue
        tab={k:np.stack([p[k] for p in a]) for k in a[0]}
        if variant=='standard':
            m=np.load(mainfile)
            for k in tab:assert np.array_equal(tab[k],m[k]),(tag,k)
        evaluate(tab,variant)
    if not mainfile.exists() or tag in ('I80','US101'):return rows
    t=dict(np.load(mainfile))
    change=(t['length'][:,1:]-t['length'][:,:-1])/2.
    positive=((t['g']-abs(change)).min(axis=1)>0)
    for a,b in [('front',1.),('center',0.),('rear',-1.)]:
        evaluate(t,a,t['g']+b*change)
        evaluate(t,a+'_common',t['g']+b*change,positive)
    if tag!='I395':
        df=df.set_index(['run','tick','id']).sort_index()
        verified=np.zeros(len(t['run']),bool)
        for run in np.unique(t['run']):
            path=sorted(D.glob(f'{SOURCES[tag]}*Run_{run}-geometry-with-ramps.csv'))[0]
            mm=pd.read_csv(path)
            for lane in np.unique(t['lane'][t['run']==run]):
                j=np.flatnonzero((t['run']==run)&(t['lane']==lane))
                mi=pd.MultiIndex.from_arrays([np.repeat(t['run'][j],9),np.repeat(t['tick'][j],9),t['id'][j].ravel()])
                u=df['u'].reindex(mi).values
                z=mm[['x_'+str(lane),'ramp_'+str(lane)]].dropna().sort_values('x_'+str(lane)).values
                assert len(z)>1
                jj=np.searchsorted(z[:,0],u)
                jj=np.clip(jj,1,len(z)-1)
                jj-=(abs(u-z[jj-1,0])<=abs(u-z[jj,0]))
                flags=z[jj,1].reshape(len(j),9)
                verified[j]=np.all(flags==0,axis=1)
        evaluate(t,'unflagged',idx=verified)
    return rows
if __name__=='__main__':
    a=[]
    for key in sys.argv[1:] or SOURCES:
        s=summary(key)
        pd.DataFrame(s).to_csv('results/road/'+key+'_geometry_extra.csv',index=False)
        a.extend(s)
        print(key,'n_accepted,loss,rescue',[(q['variant'],q['N'],q['loss'],q['rescue']) for q in s if q['screen']=='lane'],flush=True)
    if len(sys.argv)==1:pd.DataFrame(a).to_csv('results/extraction.csv',index=False)

