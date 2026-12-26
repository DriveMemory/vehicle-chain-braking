"""Independent claim ledger and consistency checks.
Read only analysis products, raw chain IDs and numeric table fragments. Do not import the motion model.
Run from the root after run.sh assemble. Agreement is checked at the resolution in the article.
"""
from pathlib import Path
import hashlib,json,gzip,re,math
import numpy as np
import pandas as pd
R=Path('results')
C=Path('checks')
T=Path('tables')
roads={'I80':'I-80','US101':'US-101','I294L1':'I-294 L1','I294L2':'I-294 L2','I90S':'I-90/94 S','I90M':'I-90/94 M','I395':'I-395'}
ledger=[]
def read(fname):return pd.read_csv(R/(fname+'.csv'),float_precision='round_trip')
def rec(name):return json.loads((C/(name+'.json')).read_text())
def row(q,**kw):
    for k,v in kw.items():q=q[q[k]==v]
    assert len(q)==1,(kw,len(q))
    return q.iloc[0]
def check(scope,source,name,x,val,places=0,way='='):
    f=float(x)
    if way=='=':
        ok=abs(f-val)<.50000001*10.**(-places)
        text=f'{val:.{places}f}'
    elif way=='<':ok=f<val;text='%g'%val
    elif way=='<=':ok=f<=val;text='%g'%val
    else:raise ValueError(way)
    assert ok,(scope,source,name,x,way,val,places)
    ledger.append(dict(section=scope,source=source,statistic=name,estimate=repr(f),relation=way,shown=text))
def group(scope,source,d,keys,vals,places=0):
    assert len(keys.split())==len(vals)
    for key,target in zip(keys.split(),vals):check(scope,source,key,d[key],target,places)
def numbers():
    f=read('finite');mc=read('montecarlo')
    q=lambda **kw:row(f,**dict(dict(grid='x',law='U',inv=128,alpha=0.,chi=4.),**kw))
    def cp(s,x,b,d=0,t='='):check('Finite systems','finite.csv',s,x,b,d,t)
    cp('number of systems',len(f),307)
    cp('smallest K',f.K.min(),16)
    cp('largest K',f.K.max(),18432)
    cp('max absolute residual',abs(f.residual).max(),2.36e-9,0,'<')
    supports=(f.law.map({'T':math.sqrt(6),'U':math.sqrt(3)})/f.inv+f.alpha/f.inv**2)*2
    cp('largest imbalance (s)',supports.max(),.125,0,'<=')
    assert ((f.K*f.chi)==(f.inv**2)).all()
    assert np.max(abs(f.scaled-f['mean']/f.inv**2))<2e-13
    for k,a in [(0,.38130),(-1,1.01628),(1,.38129)]:cp('x, m=128, alpha='+str(k),q(alpha=k,chi=2 if k else 4).scaled,a,5)
    cp('x, chi=4, limiting mean',q().limit,.37729,5)
    cp('near, m=128, chi=4',q(grid='near').scaled,1.01646,5)
    for g,x in [('s',.17645),('b',.19826),('x',.21876),('reg',.23060)]:
        cp('limiting mean chi=8, '+g,q(grid=g,chi=8).limit,x,5)
    sel=f[f.chi.isin([1,2,4,8])&(f.grid!='near')&(f.alpha==0.)]
    for law,m,x in [('U',32,5.68),('U',128,1.39),('T',48,4.05),('T',128,1.50)]:
        z=sel[(sel.inv==m)&(sel.law==law)]
        assert len(z)==16
        cp('max relative discrepancy %, '+law+' m='+str(m),100*abs(z.scaled/z.limit-1).max(),x,2)
    for b,n,u in [(True,24,1402000),(False,4,275000)]:
        v=mc.loc[(mc.K!=0)==b]
        check('Finite systems','montecarlo.csv','finite='+str(b)+' settings',len(v),n)
        check('Finite systems','montecarlo.csv','finite='+str(b)+' paths',v.M.sum(),u)
    check('Finite systems','montecarlo.csv','max discrepancy SE',mc.deviation_in_SE.abs().max(),3.09,2)
    for j in mc.itertuples():
        if j.K:
            x=q(law=j.law,grid=j.grid,alpha=j.alpha,chi=j.chi,inv=j.inv).scaled
            assert abs(x-j.exact)<1.e-12 and abs((j.sample-x)/j.SE-j.deviation_in_SE)<1.e-9
    a=read('distribution').dropna(subset=['exact'])
    assert len(a)==512 and (a.groupby('chi').size()==128).all()
    check('Finite systems','distribution.csv','max survival error, matrix vs diffusion',abs(a.exact-a.lim).max(),.0373,0,'<')
    check('Finite systems','distribution.csv','max survival error, MC vs matrix',abs(a.exact-a.mc).max(),.0036,0,'<')
    for k,m,u,p in [(4096,1024,8169.56,2),(16,32,34,0)]:
        check('Finite systems','coarse.csv','K='+str(k)+' m='+str(m),row(read('coarse'),inv=m,K=k)['mean'],u,p)
    for beta,ind,vals in [(-.5,0,(1.587,.006,1.603)),(.5,0,(.487,.002,.466)),(.5,1,(.746,.004,.736))]:
        a=row(read('dependent'),beta=beta,inv=96,independent=ind,chi=1)
        group('Dependence','dependent.csv beta='+str(beta)+' independent='+str(ind),a,'sample SE limit',vals,3)
        assert a.M==25000
    for tie,y,z in [(1,.5720,.56767),(0,.7427,.73576)]:
        a=row(read('atoms'),inv=192,atom_tie=tie)
        for field,x,p in [('scaled',y,4),('limit',z,5)]:check('Atoms','atoms.csv','tie='+str(tie)+' '+field,a[field],x,p)
    d=read('envelope');w=row(d,chi=8.)
    group('Design','envelope.csv chi=8',w,'optimum floor05',(.23146,.23139),5)
    check('Design','envelope.csv','gain at chi=8 (%)',100*(w.optimum/w.uniform-1),5.81,2)
    check('Design','envelope.csv','mixture gain at chi=8 (%)',100*(w.floor05/w.uniform-1),5.77,2)
    e=read('extra_grids')
    for m,x,g,p in [(128,8,5.18,2),(32,64,-.057,3)]:
        a=row(e,inv=m,chi=x)
        check('Design','extra_grids.csv','mixture gain % m='+str(m)+' chi='+str(x),100*(a.floor05/a.uniform-1),g,p)
    for mode,p in [('reg',[.236653,.234642,.000650,.236601,.000266,-3.09,-.19]),
                    ('continuous',[1.016179,.995540,.005057,1.017070,.001858,-4.08,.48])]:
        a=row(read('followup'),grid=mode)
        group('S2','followup.csv '+mode,a,'reference old_mean old_se mean se',p[:5],6)
        for j,k in enumerate(['old_','']):
            se=(a[k+'mean']-a.reference)/a[k+'se']
            check('S2','followup.csv '+mode,k+'standardized',se,p[5+j],2)
    s=rec('replay')
    group('S2','replay.json',s,'sum_links n',(407773267,25000))
    assert abs(s['mean']-s['sum_links']/s['n']/128**2)<1.e-13
    v=rec('verification');a=v['direct_check']
    group('S2','verification.json',a,'draws modes threshold_tests',(10000,2,60000))
    check('S2','verification.json','peak error seconds',max(a['max_abs_error_s'][:2]),2.2e-14,0,'<')
    check('S2','verification.json','inverse error seconds',max(a['max_abs_error_s'][2:]),9.8e-13,0,'<')
    group('S2','verification.json chain',v['chain_check'],'condition_chains discrepant',(544000,0))
    group('S2','verification.json direct enumeration',v['enumerate_check'],'condition_chains action_vectors discrepant',(768,196608,0))
    group('S2','verification.json ramp',v['ode_check'],'pairs',(120,))
    check('S2','verification.json ramp','gap error m',v['ode_check']['max_abs_error_gap_m'],8.9e-7,0,'<')
    a=rec('delay')
    group('S2','delay.json',a['pair'],'cases',(20000,))
    check('S2','delay.json','root error m',a['pair']['root_max_abs_m'],1.5e-13,0,'<')
    group('S2','delay.json',a['structured'],'cases tie',(10000,1227))
    a=rec('minimax')
    group('S3','minimax.json',a,'sharp_family_cases arbitrary_family_cases motion_checks positive_transient_correction',(2688,9408,48384,6926))
    check('S3','minimax.json','attainment max error (s)',max(a['largest_error_s'].values()),4e-15,0,'<')


def roads_data():
    table=read('main');order=read('ordercheck');speed=read('speed')
    phys=read('delay');sites=read('sources');alt=read('sensitivity')
    cert=read('certificates');shapes=read('minimax');trial=read('tolerance')
    assert set(roads)==set(table.source)
    pairs=rec('i395_duplicates')
    group('S1','i395_duplicates.json',pairs,'conflicting_keys',(26649,))
    group('S1','i395_duplicates.json',pairs['field_differences'],
          'xloc_kf yloc_kf lane_kf speed_kf acceleration_kf length_smoothed width_smoothed type_most_common',
          (0,0,0,26649,26649,1901,1901,1901))
    group('S1','sources.csv',row(sites,series='I395'),'conflicted_ids',(78,))
    group('S1','sources.csv',row(sites,series='US101'),'exact_duplicates',(704000,))
    checks=[]
    for name,road in roads.items():
        source='road/'+name
        m=row(table,source=name)
        a=pd.read_csv(R/(source+'_cases.csv.gz'))
        l=pd.read_csv(R/(source+'_limits.csv.gz'))
        d=dict(np.load('datasets/'+name+'_8.npz',allow_pickle=False))
        assert len(a)==len(l)==len(d['id'])==m.N
        keys=['source','run','tick','lane','lead']
        assert not a.duplicated(keys).any()
        assert a[keys].equals(l[keys])
        v=np.median(d['v'],axis=1)
        h=d['g']/v[:,None];b=v*2/21
        np.testing.assert_array_equal(a[['id_'+str(k) for k in range(9)]].values,d['id'])
        np.testing.assert_array_equal(a[['run','tick','lane']].values,np.c_[d['run'],d['tick'],d['lane']])
        assert (h>0).all() and d['v'].min()>=3. and d['v'].max()<=40.
        # Direct block sums and integer recurrence with all possible block starts.
        z=1.-h
        pen=np.maximum(0,z-.5)**2/h
        bump=b[:,None]*np.maximum(0.,z-.25/b[:,None])**2
        for mode,corr,incr in [('C',0*bump,z+pen),('S',bump,z),('H',0*bump,z)]:
            worst=np.maximum.reduce([np.sum(incr[:,i:j+1],axis=1)+corr[:,i] for i in range(8) for j in range(i,8)])
            assert np.array_equal(worst<b-1.e-12,a[mode].values==8),(name,mode)
            if mode!='H':
                for k in (1,2,4,8,16,32):
                    def up(t):return np.floor((t+1.e-12)*k/b[:,None]).astype(int)+1
                    next_int=up(incr)
                    first=up(incr+corr)
                    hmax=np.maximum.reduce([first[:,i]+np.sum(next_int[:,i+1:j+1],axis=1)
                                         for i in range(8) for j in range(i,8)])
                    key='D' if k==1 else ('C' if mode=='C' else 'Sx')+str(k)
                    assert np.array_equal(hmax<=k,a[key].values==8),(name,mode,k)
        # Recompute paired events from per-chain records.
        def sets(pref=''):
            c,p,t,s=[a[pref+k].values==8 for k in 'CDTS']
            assert not np.any(p&~(c&s&t))
            return dict(N=len(a),C=c.sum(),D=p.sum(),T=t.sum(),S=s.sum(),loss=(c&~p).sum(),
                        rescue=(c&~p&t).sum(),CnotT=(c&~t).sum(),TnotC=(t&~c).sum(),
                        CnotS=(c&~s).sum(),SnotC=(s&~c).sum())
        for key0,pref in [('base',''),('observed_speeds','obs_'),('equal_slew25','slew_'),('observed_slew25','both_')]:
            agg=sets(pref)
            r0=row(alt,source=name,variant=key0,links=8)
            for k,z0 in agg.items():
                assert z0==r0[k],(name,key0,k,z0,r0[k])
                if not pref:assert z0==m[k]
        # Formula for indexed orderings with resets. Count each indexed ordering, including duplicates.
        hits=(z>=-1.e-12).sum(axis=1)
        reset=(z<-b[:,None]-1.e-12).sum(axis=1)
        fatal=((z+pen)>=b[:,None]-1.e-12).any(axis=1)
        perm=np.array([0 if veto else math.factorial(8)*math.comb(int(u)+1,int(o))//math.comb(int(o+u),int(o))
                         for o,u,veto in zip(hits,reset,fatal)])
        assert np.array_equal(perm,a.perm_D)
        for c,key0 in zip(['C','D','S','T','X','B','M','fast','slow'],['C','D','S','T','equiX','equiB','matchT','T1','T4']):
            assert np.array_equal(l[c].values>1+1e-12,a[key0].values==8)
        l0=row(phys,source=name,scope='all',screen='point')
        loss=np.maximum(0.,l.C-l.D)
        ret=np.maximum(0.,np.minimum(l.C,l['T'])-l.D)
        assert abs(loss.mean()-l0.L_mean)<1.e-10
        assert abs(ret.mean()-l0.R_mean)<1.e-10
        if loss.sum()>1.e-8:
            assert abs(ret.sum()/loss.sum()-l0.coverage)<1.e-9
        assert np.max(loss-7*b/8.)<1.e-10
        assert np.max((l.C-l.X)-7*b/8./np.ceil(v/3./.2))<1.e-9
        cap=row(speed,source=name,group='point')
        assert cap.coast<=cap.weak_pre<=cap.intrinsic and cap.intrinsic+cap.extra_C_fail+cap.C==cap.N
        g=(d['g']+np.diff(-d['v'],axis=1)*np.arange(1,9))
        assert ((g<=1.e-9).any(axis=1)).sum()==cap.coast
        # Check sensitivity to floating point ticks at a stopping time.
        for v0 in (d['v'],v):
            y0=v0/3./.2
            assert np.all(np.ceil(y0-1.e-12)==np.ceil(y0)),name
        s0=shapes[shapes.source==name]
        assert len(s0)==52 and s0.max_excess.max()<1.e-9
        assert (s0.passed-s0.x_passed==s0.only_shape-s0.only_x).all()
        checks.append(dict(site=name,N=len(a),block_forms=3,integer_block_forms=12,
            flags_vs_id=4,lag_vs_id=9,permutations=40320*len(a),
            grid_groups=len(s0),max_ratio=s0.max_ratio.max(),max_bound_excess=s0.max_excess.max(),
            max_change_in_prefix_count=int(trial.loc[trial.source==name].iloc[:,2:].max().max())))
    pd.DataFrame(checks).to_csv(C/'chain_audit.csv',index=False)


    for site,counts,flags,ordr,permfrac,run,speedcase,delay,slew,single in [
          ('I80',(2181,2018,1718,2019,2010,300,291,9,1,1,2,2009,5,6),(6,13),(120,58,285,501),(80.03,78.77),
          (209,1730,150),(610,1216,920,148,135),(1630,.193,91.3,94.2,93.4),(251,273),(66,68)),
          ('US101',(2903,2837,2103,2831,2818,734,715,19,0,7,1,2830,12,0),(5,18),(30,313,457,766),(73.42,72.44),
          (469,2085,336),(507,1080,1713,457,435),(2641,.319,92.3,95.2,94.4),(673,694),(119,122))]:
        m=row(table,source=site)
        group('Roads and abstract','main.csv '+site,m,'N C D S T loss rescue CnotT TnotC CnotS SnotC equiX',counts[:12])
        group('Roads','main.csv '+site,m,'equiXnotT TnotequiX',counts[12:])
        if site=='US101':group('Roads','main.csv '+site,m,'C2 B2 C8 B8',(2640,2548,2814,2814))
        check('Roads','main.csv '+site,'matched endpoints disagreements',m.matchTnotT+m.TnotmatchT,flags[0])
        check('Roads','geometry.csv '+site,'median clock K',row(read('geometry'),source=site,quantity='K_clock')['median'],flags[1])
        group('Order','ordercheck.csv '+site,row(order,site=site),'fatal no_permutation order_failure order_dependent',ordr)
        r=row(read('order'),source=site,quantity='D')
        check('Order','order.csv '+site,'feasible all orders %',100*r.pooled_fraction,permfrac[0],2)
        check('Order','main.csv '+site,'feasible original %',100*m.D/m.N,permfrac[1],2)
        a=row(cert,source=site,K=1,screen='point',family='C')
        group('Roads','certificates.csv '+site,a,'forced_fail half_success',run[:2])
        check('Roads','certificates.csv '+site,'total heuristic errors',a.false_pass+a.false_fail,run[2])
        group('Speeds','speed.csv '+site,row(speed,source=site,group='point'),'coast intrinsic C loss rescue',speedcase)
        for k,z1 in [('equal_slew25',slew),('unique',single)]:
            group('Roads','sensitivity.csv '+site+' '+k,row(alt,source=site,variant=k,links=8),'rescue loss',z1)
        s=row(phys,source=site,scope='all',screen='point')
        check('Delays','delay.csv '+site,'pairs first',s.pair_first,delay[0])
        check('Delays','delay.csv '+site,'loss mean',s.L_mean,delay[1],3)
        for c,x in [('coverage',delay[2]),('frac_X',delay[3])]:
            check('Delays','delay.csv '+site,c+' %',100*s[c],x,1)
        check('Delays','delay.csv '+site,'recovery band %',100*row(phys,source=site,scope='band',screen='point').coverage,delay[4],1)
    group('Roads','extra.csv I395',row(read('extra'),source='I395'),'kernel endpoint_pass_C_fail N',(835,154,2177))
    group('Roads','extra.csv I80',row(read('extra'),source='I80'),'endpoint_pass_C_fail',(17,))
    for site,k,x0,l0 in [('I80',4,43.,44.),('US101',4,73.7,72.9)]:
        r=row(shapes,source=site,family='C',shape='limit',K=k)
        for key,y in [('mean_x_loss',x0),('mean_delay_loss',l0)]:check('Design','minimax.csv '+site,key+' ms',r[key]*1000,y,1)
    group('Design','minimax.csv I80',row(shapes,source='I80',family='C',K=4,shape='limit'),'x_passed passed',(1981,1984))
    z0=row(shapes,source='US101',family='C',K=8,shape='limit')
    assert z0.mean_delay_loss>z0.mean_x_loss
    return checks


def placement():
    cap=read('cap');m=read('cap_matrices');s=read('cap_independent')
    def cc(name,x,target,places=0,op='=',ref='cap.csv'):
        check('Bounded loss',ref,name,x,target,places,op)
    cc('parameter combinations',len(cap),72)
    cc('matrix controls',len(m),15,ref='cap_matrices.csv')
    cc('independent optimizations',len(s),36,ref='cap_independent.csv')
    cc('max integration discrepancy',abs(cap.filter(like='err_')).max().max(),1.e-11,op='<')
    cc('largest 64-cell gap',s[s.bins==64].gap.max(),2.4e-5,op='<',ref='cap_independent.csv')
    for c,slice0 in cap.groupby('chi'):
        v=slice0.sort_values('gamma')
        assert len(v)==9 and np.all(np.diff(v.optimum)>0)
        np.testing.assert_allclose(v.uniform,2*(c-1+math.exp(-c))/c**2,rtol=1.e-12)
        np.testing.assert_allclose(v.gain_pct,(v.optimum/v.uniform-1)*100,atol=2.e-11)
        np.testing.assert_allclose(v.share_pct,v.gain_pct*v.uniform/(v.unconstrained-v.uniform),atol=1.e-10)
        assert np.all((v.grid64<=v.optimum)&(v.best_random<=v.optimum)&(v.optimum<v.unconstrained))
    assert min(s.gap)>0
    np.testing.assert_allclose(s.target-s.piece,s.gap,atol=1.e-12)
    z=row(cap,chi=8,gamma=1.25)
    cc('chi 8 gamma 1.25 mean',z.optimum,.22522,5)
    cc('chi 8 gain percent',z.gain_pct,2.95,2)
    cc('chi 8 gain share percent',z.share_pct,50.83,2)
    for inv,dp in [(32,2.22),(64,2.63),(128,2.79)]:
        r=row(m,chi=8,inv=inv)
        cc('chi 8 finite gain percent at '+str(inv),100*(r.finite/r.uniform-1.),dp,2,ref='cap_matrices.csv')
        cc('chi 8 finite max factor at '+str(inv),r.worst_ratio,1.25,8,ref='cap_matrices.csv')
    np.testing.assert_allclose(100*(m.finite/m.uniform-1),m.delta_pct,atol=1.e-11)
    assert (m.worst_ratio<=m.gamma+1.e-10).all()

def small_grid():
    a=read('small_grid')
    b=read('paired_check')
    r=read('cap_roads')
    check('Small grids','small_grid.csv','matrix count',len(a),72)
    check('Small grids','small_grid.csv','independent cutoffs',((a.loc[a.family!='End','K']+1)**2).sum(),530448)
    check('Small grids','small_grid.csv','maximum cutoff error',a.max_threshold_error.max(),1.e-12,way='<')
    check('Small grids','small_grid.csv','maximum residual',a.max_residual.max(),1.5e-13,way='<')
    check('Small grids','small_grid.csv','simulations',a.sim_avg.notna().sum(),24)
    assert len(a[a.paths==50000])==24
    assert len(a[(a.K==2)&(a.gain_pct==0)])==9
    s=a.dropna(subset=['paths'])
    np.testing.assert_allclose(s.sim_avg,s.sum_links/s.paths,atol=1.e-10)
    np.testing.assert_allclose((s.sim_avg-s['mean'])/s.se,s.sim_deviation_se,atol=1.e-8)
    v=row(a,K=4,family='S',shape='x')
    check('Small grids','small_grid.csv','largest discrepancy, K=4 switched x',v.sim_deviation_se,3.03,2)
    assert s.sim_deviation_se.abs().max()==v.sim_deviation_se
    for k,zc,zs in [(4,-.90,-.32),(8,1.30,1.97),(128,2.22,2.22)]:
        for f,x in [('C',zc),('S',zs)]:
            j=row(a,K=k,family=f,shape='bounded')
            h=row(a,K=k,family=f,shape='x')
            check('Small grids','small_grid.csv',f+' gain % K='+str(k),100*(j['mean']/h['mean']-1),x,2)
    for f,y in [('C',5.5),('S',5.34432),('End',6.)]:
        check('Small grids','small_grid.csv',f+' mean at K=2',row(a,K=2,family=f,shape='x')['mean'],y,5)
    assert b.paths.min()==b.paths.max()==200000 and len(b)==12
    for z in b.itertuples():
        target=row(a,K=z.K,family=z.family,shape=z.shape)
        assert abs(z.finite-target['mean'])<1.e-10
        assert abs(z.measured-z.sum_links/z.paths)<1.e-10
        if z.shape!='x':
            assert z.diff*z.finite_difference>0 and abs((z.diff-z.finite_difference)/z.se_difference-z.paired_err_se)<1.e-8
    check('Small grids','paired_check.csv','follow-up S K=4 x',row(b,K=4,family='S',shape='x').err_se,2.67,2)
    check('Small grids','paired_check.csv','max paired absolute discrepancy',b.paired_err_se.abs().max(),2.03,2)
    assert len(r)==70 and (r.max_excess_loss<1.e-10).all()
    assert np.all(r.mean_width_ratio<=1.25+1.e-12)
    np.testing.assert_allclose(r.mean_x_loss-r.mean_loss,r.gain_ms*.001,atol=1.e-10)
    assert np.all(r.passed-r.only_bounded==r.x_passed-r.only_x)
    group('Small grids','cap_roads.csv I-80',row(r,source='I80',K=4,family='C'),'only_bounded only_x threshold_higher threshold_lower',(4,2,435,441))
    group('Small grids','cap_roads.csv US-101',row(r,source='US101',K=4,family='C'),'only_bounded only_x threshold_higher threshold_lower',(12,10,874,675))
    for site,m4,m8 in [('I80',-.16,.42),('US101',1.74,.37)]:
        for k,x in [(4,m4),(8,m8)]:
            j=row(r,source=site,K=k,family='C')
            check('Small grids','cap_roads.csv',site+' gain ms, K='+str(k),j.gain_ms,x,2)

def restricted_prefix():
    detailed=pd.read_csv(R/'prefix_survival.csv',float_precision='round_trip')
    means=read('restricted')
    assert detailed.successful_permutations.dtype==np.dtype(np.int64)
    assert len(means)==14 and len(detailed)==182
    for (s,n),a in detailed.groupby(['source','n']):
        a=a.sort_values('k')
        p=row(means,source=s,n=n)
        assert a.k.tolist()==list(range(n+1))
        assert (a.total_permutations==p.N*math.factorial(n)).all()
        assert (a.N==p.N).all()
        assert (a.successful_permutations.diff().dropna()<=0).all()
        np.testing.assert_allclose(a.shuffled,a.successful_permutations/a.total_permutations,atol=1.e-14)
        for key in ['C','S','T','D','equiX','matchT','shuffled']:
            if key!='shuffled':
                assert a[key].iloc[0]==p.N
                assert (a[key].diff().dropna()<=0).all()
                assert (a[key]>=a['D']).all()
            v=a[key].iloc[1:].sum()/(1 if key=='shuffled' else p.N)
            assert abs(v-p[key])<1.e-12
        if n==8:
            obs=pd.read_csv(R/'road'/(s+'_cases.csv.gz'))
            assert (obs['T']>obs.D).sum()==p.T_extends
            assert (obs['equiX']>obs.D).sum()==p.X_extends
            assert obs.perm_D.sum()==a.successful_permutations.iloc[-1]
    for s,d in [('I80',(2181,7.133,7.673,7.671)),('US101',(2903,6.929,7.867,7.884))]:
        r=row(means,source=s,n=8)
        group('Prefixes','restricted.csv '+s+' n8',r,'N D T equiX',d,3)
    for s,d,z in [('US101',(1058,11.327,11.158,15.343,15.400),(424,961)),('I90S',(324,10.031,12.010,13.062,13.114),(163,244))]:
        r=row(means,source=s,n=16)
        group('Prefixes','restricted.csv '+s+' n16',r,'N D shuffled T equiX',d,3)
        g=row(detailed,source=s,n=16,k=16)
        group('Prefixes','prefix_survival.csv '+s+' n16',g,'D T',z)
        check('Prefixes','prefix_survival.csv '+s+' n16','shuffled %',g.shuffled*100,45.83 if s=='US101' else 55.65,2)
        check('Prefixes','prefix_survival.csv '+s+' n16','observed %',g.D/g.N*100,40.08 if s=='US101' else 50.31,2)

def table_cells():
    report=[]
    spec=pd.read_csv(T/'table_ledger.csv')
    for a in spec.itertuples():
        f=T/(a.table+'.tex')
        r=0
        for line in f.read_text().splitlines():
            if line.startswith((r'\midrule',r'\addlinespace')): continue
            assert line.endswith(r'\\'),line
            fields=[x.strip() for x in line[:-2].split('&')]
            assert len(fields)==a.columns,(a.table,fields,a.columns)
            r+=1
            for col,x in enumerate(fields,1):
                if not x or x=='---':continue
                if re.fullmatch(r'[+\-]?\d+(\.\d+)?([/:]\d+)?',x):
                    if '/' in x:
                        n,d=map(int,x.split('/'))
                        assert 0<=n<=d
                    report.append(dict(name=a.table,row=r,col=col,entry=x,raw=a.sources))
        assert r==a.records
    pd.DataFrame(report).to_csv(C/'numeric_cells.csv',index=False)
    return len(report)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('The published verification requires Python assertions.')
    numbers()
    placement()
    small_grid()
    restricted_prefix()
    site_checks=roads_data()
    cells=table_cells()
    pd.DataFrame(ledger).to_csv(C/'claim_values.csv',index=False)
    result=dict(sites=len(site_checks),geometry_rows=sum(int(j['N']) for j in site_checks),
       paired_orderings=sum(int(j['permutations']) for j in site_checks),
       numeric_fragments=cells,claims=len(ledger))
    print(result)
    (C/'audit.json').write_text(json.dumps(result,indent=2)+'\n')

