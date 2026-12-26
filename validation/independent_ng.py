"""Independent input-layer audit. No project imports. Input CSV and extraction snapshots are never changed."""
import csv, math, gzip, argparse, json, time, hashlib, itertools
from pathlib import Path
from collections import defaultdict
import numpy as np

def files(site):
    return ('i-80',6) if site=='I80' else ('us-101',5)
def read(path):
    with gzip.open(path,'rt',newline='',encoding='utf-8') as stream:
        iterator=csv.reader(stream)
        names=next(iterator)
        f,g,l,v,t,a,b,p=[names.index(k) for k in 'frame_id global_time lane_id vehicle_id local_y v_length v_vel preceding'.split()]
        for x in iterator:
            frame=int(x[f])
            origin=int(x[g])-100*frame
            yield origin,frame,x,l,v,t,a,b,p
def independent(raw,site):
    name,lastlane=files(site)
    file=raw/(name+'.csv.gz')
    first=defaultdict(lambda:2**63)
    n0=0
    for r,j,*_ in read(file):
        first[r]=min(first[r],j)
        n0+=1
    assert len(first)==3
    anchor={r:k+50 for r,k in first.items()}
    print(site,'raw records',n0,'first frames',dict(first),flush=True)
    # For each eligible observation window, form a stable road ordering
    # separately at each frame and intersect the ordered pair keys.
    groups=defaultdict(dict)
    duplicates=0
    for r,j,x,l,v,t,a,b,p in read(file):
        k=anchor[r]+100*((j-anchor[r]+50)//100)
        if k<anchor[r] or abs(k-j)>5: continue
        lane=int(x[l])
        if not 1<=lane<=lastlane:continue
        key=(r,k,lane,j-k)
        uid=int(x[v])
        rec=(float(x[t]),float(x[a]),float(x[b]),int(x[p]))
        if uid in groups[key]:
            assert groups[key][uid]==rec, (r,k,lane,uid)
            duplicates+=1
        groups[key][uid]=rec
    def edges(frame):
        order=sorted(frame,key=lambda i:(-frame[i][0],i))
        ok=set()
        for front,back in zip(order,order[1:]):
            sf,lf,vf,_=frame[front]
            sb,lb,vb,fid=frame[back]
            if fid==front and min(lf,lb)>0 and math.isfinite(vf) and math.isfinite(vb) and sf-sb>lf:
                ok.add((front,back))
        return order,ok
    sets={4:{},8:{},12:{},16:{}}
    candidates=0
    for r,k,lane,j in sorted(groups):
        if j!=0:continue
        frame=groups[r,k,lane,0]
        order,stable=edges(frame)
        for s in (-5,-4,-3,-2,-1,1,2,3,4,5):
            stable.intersection_update(edges(groups.get((r,k,lane,s),{}))[1])
            if not stable:break
        if not stable:continue
        path=[]
        runs=[]
        for i in order:
            if path and (path[-1],i) not in stable:
                runs.append(path);path=[]
            if 3 <= 0.3048*frame[i][2] <= 40:path.append(i)
            elif path:runs.append(path);path=[]
        if path:runs.append(path)
        for chain in runs:
            candidates+=max(0,len(chain)-8)
            for n,collection in sets.items():
                for z in range(0,len(chain)-n,n+1):
                    members=tuple(chain[z:z+n+1])
                    speed=tuple(0.3048*frame[u][2] for u in members)
                    gaps=tuple(0.3048*(frame[i][0]-frame[j][0]-frame[i][1]) for i,j in zip(members,members[1:]))
                    key=(r,k,lane,members)
                    assert key not in collection
                    collection[key]=(speed,gaps)
    print(site,'recomputed',[(n,len(v)) for n,v in sets.items()],flush=True)
    return sets,dict(raw=n0,frames=first,duplicate_sampled_rows=duplicates,eligible_overlapping_n8=candidates)
def reconcile(raw,site,ref):
    sets,summary=independent(raw,site)
    summary['lengths']={}
    for n,items in sets.items():
        table=np.load(ref/(site+'_'+str(n)+'.npz'),allow_pickle=False)
        a={(int(r),int(k),int(l),tuple(map(int,i))):(v,g) for r,k,l,i,v,g in zip(table['run'],table['tick'],table['lane'],table['id'],table['v'],table['g'])}
        assert len(a)==len(table['id'])
        missed=set(a)-set(items)
        excess=set(items)-set(a)
        matched=sorted(set(a)&set(items))
        peak=[max(abs(a[key][j]-np.asarray(items[key][j])).max() for key in matched) for j in (0,1)]
        hash_full=hashlib.sha256(''.join(repr(key)+'\n' for key in sorted(items)).encode()).hexdigest()
        summary['lengths'][n]=dict(reference=len(a),independent=len(items),missed=len(missed),extra=len(excess),
            matched=len(matched),max_error_ms=float(peak[0]),max_error_g=float(peak[1]),sha_membership=hash_full)
        if missed or excess:print(site,n,'missing',sorted(missed)[:2],'extra',sorted(excess)[:2])
        print(site,n,summary['lengths'][n],flush=True)
    return summary
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--ref',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    p=parser.parse_args()
    t0=time.time()
    report={k:reconcile(p.raw,k,p.ref) for k in ['I80','US101']}
    p.out.write_text(json.dumps(report,indent=2)+'\n')
    print('runtime s',round(time.time()-t0,2))
    assert all(x['missed']==x['extra']==0 and max(x['max_error_ms'],x['max_error_g'])<5e-12 for k in report.values() for x in k['lengths'].values())

