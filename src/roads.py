"""Finite ensembles of road geometries and imposed emergency stops. No incident labels."""
import itertools, math,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit,prange
from kinematics import bulk,bulk_res,reserve,critical
from extract import OUT as INPUT,SOURCES
OUT=Path('results/road')
OUT.mkdir(exist_ok=True,parents=True)
@njit(cache=True)
def clock_res(g,v,r,b,c,dt,kind,tol=1e-12):
    # 0: regular reciprocal rates, 1: regular physical rates
    # 2: physical switch times, 3: constant rates matched to the clock's terminal advances
    # 4: clock endpoint-only screen, 5: switched profiles matched to reciprocal grid
    results=np.zeros(len(g),np.int16)
    for j in range(len(g)):
        T=v[j]/b
        B=v[j]*(1/b-1/c)/2
        K=int(math.ceil(T/dt))
        if kind==0 or kind==1 or kind==5:
            mode=1 if kind==5 else 0
            grid=1 if kind==1 else 0
            results[j]=reserve(g[j],v[j],r[j],b,c,mode,K,grid,tol)[0]
            continue
        mode=1 if kind==2 else (0 if kind==3 else 2)
        x=0.
        for i in range(g.shape[1]):
            g0=g[j,i]
            if g0<=0:break
            a=critical(x,B,g0/v[j],r[j,i],mode)
            if a>=B-tol:break
            if a < -tol:x=0.
            else:
                q=math.sqrt((a+tol)/B)
                k=max(0,int(math.ceil((1-q)*T/dt))-1)
                x=B*(1-dt*k/T)**2
                # Ties/roundoff very close to a switch time.
                if x<=a+tol and k>0:
                    k-=1
                    x=B*(1-dt*k/T)**2
                if k+1<=K and B*max(0.,1-dt*(k+1)/T)**2>a+tol:
                    k+=1
                    x=B*(1-dt*k/T)**2
            results[j]=i+1
    return results

@njit(cache=True,parallel=True)
def permute(allg,allv,orders):
    # Exact enumeration, all eight-link permutations, all clocks set to 1 s.
    m=len(allg)
    counts=np.zeros((m,5),np.int32)
    for j in prange(m):
        g=allg[j];v=allv[j]
        B=v*(1/3.-1/7.)/2
        a=np.empty(8);z=np.empty(8);w=np.empty(8)
        for i in range(8):
            h=g[i]/v
            a[i]=critical(0.,B,h,1.,0)
            z[i]=1.-h
            w[i]=B*max(0.,z[i]-1./(4*B))**2
        for p in range(len(orders)):
            c0=0.;e0=0.;s0=0.
            c=True;e=True;s=True
            for idx in orders[p]:
                if c:
                    c0=max(0.,c0+a[idx])
                    c=c0<B-1.e-12
                if e:
                    x=e0+a[idx]
                    e=x<B-1.e-12
                    e0=B if x>=-1.e-12 else 0.
                if s:
                    s0=max(0.,z[idx]+max(s0,w[idx]))
                    s=s0<B-1.e-12
                if not (c or e or s):break
            counts[j,0]+=c
            counts[j,1]+=e
            counts[j,2]+=s
            counts[j,3]+=c and not s
            counts[j,4]+=s and not c
    return counts
def simulate(g,V,r,J=0.,tol=1e-9):
    # use direct, all-time free trajectories
    results={}
    n=g.shape[1]
    for label,m,k,grid,dt in [('C',0,0,0,0.),('D',0,1,0,0.),('S',1,0,0,0.),('T',1,0,0,.2),
                              ('C4',0,4,0,0.),('C8',0,8,0,0.),('C16',0,16,0,0.)]:
        p,h=bulk(g,V,r,3.,7.,m,k,grid,J,dt,tol)
        results[label]=p
        if label=='C':results['earlyC']=h
    return results
def formula(g,v,r,wide=False,tol=1e-12):
    results={}
    for label,m,k in [('C',0,0),('D',0,1),('S',1,0),('H',2,0),('HD',2,1)]:
        results[label]=bulk_res(g,v,r,3.,7.,m,k,0,tol)
    results['T']=clock_res(g,v,r,3.,7.,.2,2,tol)
    for k in (2,4,8,16,32):
        results[f'C{k}']=bulk_res(g,v,r,3.,7.,0,k,0,tol)
        if wide:
            for lbl,m,grid in [('B',0,1),('Sx',1,0),('Ss',1,2),('Cs',0,2)]:
                results[f'{lbl}{k}']=bulk_res(g,v,r,3.,7.,m,k,grid,tol)
    if wide:
        for k,label in enumerate(['equiX','equiB','T','matchT','HT','equiS']):
            results[label]=clock_res(g,v,r,3.,7.,.2,k,tol)
        for step in [.1,.4]:
            results['T%d'%int(step*10)]=clock_res(g,v,r,3.,7.,step,2,tol)
    return results
def count(q):return int(np.sum(q))
def describe(res,n,index=None):
    flags={k:np.array(w if index is None else w[index])==n for k,w in res.items() if k!='earlyC'}
    c,d,s,t=[flags[k] for k in ['C','D','S','T']]
    assert not np.any(d&~c) and not np.any(d&~s) and not np.any(d&~t) and not np.any(t&~s)
    assert not np.any((flags['C4']&~flags['C8'])|(flags['C8']&~flags['C16']))
    if 'H' in flags:assert not np.any((c|s)&~flags['H'])
    out=dict(N=len(c),C=count(c),D=count(d),S=count(s),T=count(t),
             loss=count(c&~d),rescue=count(c&~d&t),CnotT=count(c&~t),TnotC=count(t&~c),
             CnotS=count(c&~s),SnotC=count(s&~c),SnotT=count(s&~t))
    for k,q in flags.items():
        if k in out:continue
        out[k]=count(q)
        if k=='matchT' or k=='equiX' or k=='equiB':
            out[k+'notT']=count(q&~t);out['Tnot'+k]=count(t&~q)
    if 'earlyC' in res:
        out['earlyC']=count(res['earlyC'] if index is None else res['earlyC'][index])
    assert out['rescue']+out['CnotT']==out['loss']
    return out
def sitejob(tag):
    main=[];misc=[];prefix=[];extra=[];robust=[];perm=[];runs=[];record=[];geom=[]
    def add(label,src,idx=None):
        misc.append(dict(source=tag,links=n,variant=label,**describe(src,n,idx)))
    for n in (4,8,12,16):
        p=INPUT/f'{tag}_{n}.npz'
        if not p.exists():continue
        tab=dict(np.load(p,allow_pickle=False))
        V=tab['v'];g=tab['g'];W=tab['w'];v=np.median(V,axis=1)
        m=len(g);r=np.ones_like(g)
        U=np.broadcast_to(v[:,None],V.shape).copy()
        primary=formula(g,v,r,wide=n==8)
        add('base',primary)
        add('unique',primary,tab['unique'])
        if n!=8:continue
        main.append(dict(source=tag,**describe(primary,n)))
        for k in np.unique(tab['run']):
            sub=k==tab['run']
            runs.append(dict(source=tag,run=k,**describe(primary,n,sub)))
        assert np.median(np.abs(V-W))<1.5,(tag,'position and speed mismatch',np.median(np.abs(V-W)))
        # All motion tests retain absolute starts and continuous clearance up to both stops.
        aux=simulate(g,U,r)
        for k in ('C','D','T','S','C4','C8','C16'):
            neq=primary[k]!=aux[k]
            assert not np.any(neq),(tag,k,np.where(neq)[0][:10],primary[k][neq][:10],aux[k][neq][:10])
        for err in [0.,1e-10,1e-8]:
            rr=formula(g,v,r,tol=err)
            robust.append(dict(source=tag,tol_s=err,**{k:count(primary[k]!=q) for k,q in rr.items()}))
        meas=simulate(g,V,r)
        slew=simulate(g,U,r,25.)
        full=simulate(g,V,r,25.)
        subset=np.ptp(V,axis=1)<=2.
        add('observed_speeds',meas)
        add('equal_slew25',slew)
        add('observed_slew25',full)
        add('near_equal_common',primary,subset)
        add('near_equal_observed',meas,subset)
        valid=(W.min(axis=1)>=3.)&(W.max(axis=1)<=40.)
        add('secant_common',formula(g[valid],np.median(W[valid],axis=1),r[valid]))
        add('secant_baseline',primary,valid)
        add('secant_observed',simulate(g[valid],W[valid],r[valid]))
        for gap in [-.5,.5]:add('gap%+.1f'%gap,formula(g+gap,v,r))
        for lag in [.5,.6,.7,.8,.9,1.,1.1,1.2,1.3,1.4,1.5]:
            add('lag%.1f'%lag,formula(g,v,r*lag))
        for parity in (0,1):
            rr=r.copy();rr[:,parity::2]=.8;rr[:,1-parity::2]=1.2
            add('lag_alt%d'%parity,formula(g,v,rr))
        add('reverse',formula(g[:,::-1].copy(),v,r))

        # Exact conditional comparison with all orders (positions are indexed even if gaps tie).
        order=np.array(list(itertools.permutations(range(8))),np.int8)
        pp=permute(g,v,order)
        assert not (pp[:,1]>pp[:,0]).any()
        assert (pp[:,0]-pp[:,2]==pp[:,3]-pp[:,4]).all()
        for idx,key in enumerate(['C','D','S','CnotS','SnotC']):
            if idx<3:
                assert ((pp[:,idx]>0)|(primary[key]<n)).all()
                assert ((pp[:,idx]<len(order))|(primary[key]==n)).all()
            perm.append(dict(source=tag,quantity=key,N=m,orderings=len(order),original=main[-1][key],
                count=int(pp[:,idx].sum()),pooled_fraction=pp[:,idx].mean()/len(order),
                always=count(pp[:,idx]==len(order)),never=count(pp[:,idx]==0),
                order_dependent=count((pp[:,idx]>0)&(pp[:,idx]<len(order)))))
        # How often are all individual links feasible when all predecessors start at the lowest rate?
        B=v*(1/3.-1/7.)/2; h=g/v[:,None];z=r-h
        xc=z+np.maximum(z-r/2,0.)**2/h
        xs=z+B[:,None]*np.maximum(z/r-r/(4*B[:,None]),0.)**2
        deficit=(xc.max(axis=1)>=B-1e-12)
        block=primary['C']<n
        # Common domain of the two link updates for every incoming x.
        kernel=(z<=np.minimum(r/2,r*r/(4*B[:,None]))).all(axis=1)
        assert (primary['C'][kernel]==primary['S'][kernel]).all()
        assert not np.any(deficit&~block)
        enough=(xs.max(axis=1)<B-1e-12)
        assert not np.any((~enough)&(primary['S']==n))
        low=primary['D']<n
        extra.append(dict(source=tag,N=m,C_intrinsic=count(deficit),C_cumulative=count(block&~deficit),
                          S_intrinsic=count(~enough),S_cumulative=count(enough&(primary['S']<n)),
                          D_intrinsic=count(deficit),D_cumulative=count(low&~deficit),kernel=count(kernel),
                          D_multi=count((z>=-1e-12).sum(axis=1)>=2),endpoint_pass_C_fail=count((primary['H']==n)&block),
                          endpoint_pass_D_fail=count((primary['HD']==n)&low),
                          endpoint_pass_S_fail=count((primary['H']==n)&(primary['S']<n)),
                          endpoint_pass_T_fail=count((primary['HT']==n)&(primary['T']<n))))
        for k in ['C','D','S','T','C2','C4','C8','C16','C32']:
            for l in range(n+1):prefix.append(dict(source=tag,key=k,length=l,N=m,ok=count(primary[k]>=l)))
        df=pd.DataFrame(dict(source=tag,run=tab['run'],tick=tab['tick'],lane=tab['lane'],
                            lead=tab['id'][:,0],unique=tab['unique'].astype(int),**primary))
        for name,result in [('obs',meas),('slew',slew),('both',full)]:
            for k,pref in result.items():df[name+'_'+k]=pref.astype(int)
        for j,k in enumerate(['C','D','S','CnotS','SnotC']):df['perm_'+k]=pp[:,j]
        for j in range(n+1):df['id_'+str(j)]=tab['id'][:,j]
        df['intrinsic_C']=deficit.astype(int)
        df['shared_kernel']=kernel.astype(int)
        assert len(df.drop_duplicates(['source','run','tick','lane','lead']))==m
        record.append(df)
        for name,data in [('gap_m',g),('headway_s',h),('median_speed_ms',v),('speed_range_ms',np.ptp(V,axis=1)),
                ('abs_speed_check_ms',abs(V-W)),('B_s',B),('K_clock',np.ceil(v/(3*.2))),
                ('initial_z_over_B',z/B[:,None]),('largest_z_over_B',(z/B[:,None]).max(axis=1))]:
            vals=np.quantile(data,[0,.05,.25,.5,.75,.95,1])
            geom.append(dict(source=tag,quantity=name,N=data.size,**dict(zip(['min','p05','q1','median','q3','p95','max'],vals))))
        print(tag,'main',str(main[-1])[:230],'observed',str(describe(meas,n))[:185],flush=True)
    for a,label in [(main,'main'),(misc,'sensitivity'),(prefix,'prefix'),(extra,'extra'),(robust,'tolerance'),
                (perm,'order'),(runs,'runs'),(geom,'geometry')]:
        if a:pd.DataFrame(a).to_csv(OUT/(tag+'_'+label+'.csv'),index=False,float_format='%.12g')
    if record:pd.concat(record).to_csv(OUT/(tag+'_cases.csv.gz'),index=False,
                   compression=dict(method='gzip',compresslevel=6,mtime=0))
    print(tag,'done',flush=True)
def collate():
    coverage=[]
    for tag in SOURCES:
        r=json.loads((INPUT/f'{tag}.json').read_text())
        for a in r['coverage']:
            coverage.append(dict(**{k:b for k,b in a.items() if k!='chains'},**{'n'+k:v for k,v in a['chains'].items()}))
    pd.DataFrame(coverage).to_csv('results/coverage.csv',index=False,float_format='%.12g')
    for k in ['main','sensitivity','prefix','extra','tolerance','order','runs','geometry']:
        a=[OUT/(tag+'_'+k+'.csv') for tag in SOURCES]
        pd.concat([pd.read_csv(f) for f in a if f.exists()],ignore_index=True).to_csv('results/'+k+'.csv',index=False,float_format='%.12g')
    print(pd.read_csv('results/main.csv')[['source','N','C','D','S','T','loss','rescue','CnotT','TnotC','CnotS','SnotC','C4','C8','C16','equiX','equiB']].to_string(index=False))
if __name__=='__main__':
    for tag in sys.argv[1:] or list(SOURCES)+['join']:
        if tag=='join':collate()
        else:sitejob(tag)
