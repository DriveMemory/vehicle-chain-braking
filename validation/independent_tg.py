"""Check the five TGSIM samples against an alternate implementation of the stated mapping.
Does not validate the camera calibration, anchor assumption or any behavioral model.
No project imports. Reads input tables and independently computes arc positions and stable links.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
TAGS={'I294L1':'7zjf-a4zf','I294L2':'tpsq-zrwa','I90S':'9uas-hf8b','I90M':'6a6e-vfvi','I395':'97n2-kuqi'}

class Map:
    def __init__(self,a,b):
        keep=np.isfinite(a)&np.isfinite(b)
        idx=np.argsort(a[keep])
        a=a[keep][idx]
        b=b[keep][idx]
        assert len(a)>2 and np.diff(a).min()>0
        h=np.diff(a)
        sd=2/np.median(h)
        radius=int(np.floor(3*sd+.5))
        weights=np.exp(-.5*(np.arange(-radius,radius+1)/sd)**2)
        y=np.convolve(np.pad(b,radius,'edge'),weights/weights.sum(),mode='valid')
        # Derivatives of the quadratic Lagrange interpolants, secants at the edges.
        secants=np.diff(y)/h
        d=np.r_[secants[0],(h[1:]*secants[:-1]+h[:-1]*secants[1:])/(h[1:]+h[:-1]),secants[-1]]
        self.x=a
        self.h=h
        self.y=y
        self.d=d
        self.arc=np.r_[0.,np.cumsum(np.sqrt(h*h+np.diff(y)**2))]
    def locate(self,z):
        s=np.minimum(self.x[-1],np.maximum(self.x[0],z))
        i=np.clip(np.searchsorted(self.x,s,'left')-1,0,len(self.h)-1)
        weight=(s-self.x[i])/self.h[i]
        def linear(v):return v[i]*(1-weight)+v[i+1]*weight
        excess=z-s
        d=linear(self.d)
        return linear(self.y)+excess*d,d,linear(self.arc),excess
    def project(self,points):
        x,y=points
        z=x
        for _ in range(5):
            lateral,m,_,_=self.locate(z)
            z=z+((x-z)+m*(y-lateral))/(m*m+1)
        lateral,m,ar,extra=self.locate(z)
        width=np.sqrt(m*m+1)
        yerr=((y-lateral)-(x-z)*m)/width
        station=ar+width*extra
        return station,(abs(yerr)<=3)&(abs(extra)*width<=2)

def maps(data,s,r):
    if s=='I395':
        file,=data.glob(TAGS[s]+'_*boundaries*.csv')
        m=np.genfromtxt(file,delimiter=',',names=True,dtype=float,encoding='utf-8-sig')
        return {l:Map(m['y']*.30,(m['x'+str(i)]+m['x'+str(i+1)])*.15)
                for i,l in enumerate([-5,-4,-3],start=1)}
    files=list(data.glob(TAGS[s]+'_*Run_'+str(r)+'-geometry-with-ramps.csv'))
    if not files:
        assert s=='I294L1' and r==1
        return {}
    assert len(set(f.read_bytes() for f in files))==1
    table=np.genfromtxt(files[0],delimiter=',',skip_header=1,encoding='utf-8-sig')
    with files[0].open(encoding='utf-8-sig') as f:
        head=next(csv.reader(f))
    keys=[2,3,4,5,-2,-3,-4,-5] if s.startswith('I294') else (range(10,16) if s=='I90S' and r%2==0 else range(1,7))
    return {a:Map(table[:,head.index('x_'+str(a))],table[:,head.index('y_'+str(a))]) for a in keys if 'x_'+str(a) in head}
def windows(site,raw):
    table=pd.read_csv(raw/(TAGS[site]+'.csv.gz'),float_precision='round_trip',low_memory=False)
    if site=='I395':table['run_index']=1
    before=len(table)
    table=table.drop_duplicates().copy()
    dup=table.duplicated(['run_index','time','id'],keep=False)
    conflict=table.loc[dup]
    assert conflict.empty or (conflict.groupby(['run_index','time','id'])[['lane_kf','xloc_kf','yloc_kf']].nunique(dropna=False)==1).all().all()
    flag=conflict.groupby('run_index').id.unique().to_dict()
    selected=table.drop_duplicates(['run_index','time','id'])
    bad=int(sum(len(a) for a in flag.values()))
    streams={n:{} for n in (4,8,12,16)}
    assert np.max(np.abs(selected.time*10-np.rint(selected.time*10)))<=1.e-5
    for r,df in selected.groupby('run_index'):
        r=int(r)
        geom=maps(raw,site,r)
        first=int(round(df.time.min()*10))+50
        tick=np.rint(df.time*10).astype(np.int64)
        c=np.rint((tick-first)/100.).astype(np.int64)
        mask=(c>=0)&(abs(tick-first-100*c)<=5)
        for lane,d in df[mask].groupby('lane_kf'):
            lane=int(lane)
            if lane not in geom:continue
            pts=d[['xloc_kf','yloc_kf']].to_numpy().T
            if site=='I395':pts=pts[::-1]
            stations,ok=geom[lane].project(pts)
            length=d.length_smoothed.to_numpy()
            speed=d.speed_kf.to_numpy()
            codes=d.id.to_numpy(dtype=np.int64)
            ok&=~np.isin(codes,flag.get(r,[]))
            ok&=(length>0)&np.isfinite(length)&np.isfinite(speed)
            f=np.rint(d.time.to_numpy()*10).astype(np.int64)
            # Work from each central chain candidate. At each time, look up
            # the full neighboring sequence and require the same lane and order.
            frames={}
            for i,t in enumerate(f):
                frames.setdefault(int(t),[]).append(i)
            links={}
            for t,indices in frames.items():
                if not np.isfinite(stations[indices]).all():continue
                ix=sorted(indices,key=lambda a:(-stations[a],codes[a]))
                successor={int(codes[a]):int(codes[b]) for a,b in zip(ix,ix[1:]) if ok[a] and ok[b] and
                    2*(stations[a]-stations[b])>length[a]+length[b]}
                links[t]=(ix,successor)
            for t in sorted(links):
                if (t-first)%100 or not all(t+j in links for j in range(-5,6)):continue
                order=links[t][0]
                stable={a:b for a,b in links[t][1].items() if all(links[t+j][1].get(a)==b for j in range(-5,6))}
                def take(path):
                    for n,member in streams.items():
                        for k in range(0,len(path)-n,n+1):
                            ids=path[k:k+n+1]
                            v=speed[ids].copy()
                            h=-np.diff(stations[ids])-length[ids[1:]]*.5-length[ids[:-1]]*.5
                            key=(r,t,lane,tuple(int(u) for u in codes[ids]))
                            assert key not in member
                            member[key]=(v,h)
                live=[]
                for i in order:
                    if live and stable.get(codes[live[-1]])!=codes[i]:
                        take(live);live=[]
                    if 3<=speed[i]<=40:live.append(i)
                    elif live:take(live);live=[]
                take(live)
    return streams,dict(raw=before,ambiguous_ids=bad)
def compare(site,raw,ref):
    windows_by_n,result=windows(site,raw)
    result['lengths']={}
    for n,pool in windows_by_n.items():
        snap=np.load(ref/(site+'_'+str(n)+'.npz'),allow_pickle=False)
        names=['run','tick','lane','id','v','g']
        observed={(int(r),int(t),int(l),tuple(int(a) for a in ids)):(v,g) for r,t,l,ids,v,g in zip(*(snap[c] for c in names))}
        assert len(observed)==len(snap['id'])
        missing=set(observed)-set(pool)
        extra=set(pool)-set(observed)
        both=set(pool)&set(observed)
        peak=[max((np.max(np.abs(pool[k][j]-observed[k][j])) for k in both),default=0.) for j in [0,1]]
        digest=hashlib.sha256(''.join(repr(k)+'\n' for k in sorted(pool)).encode()).hexdigest()
        result['lengths'][n]=dict(reference=len(observed),independent=len(pool),matched=len(both),missed=len(missing),extra=len(extra),
            max_error_g=float(peak[1]),max_error_ms=float(peak[0]),sha_membership=digest)
        print(site,n,len(both),'missing',len(missing),'extra',len(extra),'v/g',peak,flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--ref',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    report={s:compare(s,args.raw,args.ref) for s in TAGS}
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    assert all(a['missed']==a['extra']==0 and max(a['max_error_g'],a['max_error_ms'])<1.e-8 for v in report.values() for a in v['lengths'].values())
