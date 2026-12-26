"""Build the complete numeric LaTeX table bodies and a provenance map, from research outputs.
Run after src/run.sh or in its final phase. The local build expands these fragments verbatim.
"""
from pathlib import Path
import json,sys
import pandas as pd
import numpy as np
from extract import SOURCES
out=Path('tables')
out.mkdir(exist_ok=True)
R=Path('results')
short={'I80':'I-80','US101':'US-101','I294L1':'I-294 L1','I294L2':'I-294 L2',
       'I90S':'I-90/94 S','I90M':'I-90/94 M','I395':'I-395'}
keys=list(short)
ledger=[]
def read(s):
    return pd.read_csv(R/(s+'.csv'))
def pick(items,k):
    return [int(items[i]) for i in k.split()]
def pct(x,y):
    return '---' if y==0 else '%.1f'%(x*100/y)
def fmt(x,prec=3):
    return '---' if pd.isna(x) else f'{x:.{prec}f}'
def body(name,refs,rows):
    lines=[]
    ncol=None
    count=0
    for row in rows:
        if isinstance(row,str):
            lines.append(row)
        else:
            if ncol is None:ncol=len(row)
            assert ncol==len(row),(name,ncol,row)
            lines.append(' & '.join(map(str,row))+r' \\')
            count+=1
    (out/(name+'.tex')).write_text('\n'.join(lines)+'\n')
    ledger.append(dict(table=name,sources=refs,records=count,columns=ncol))
def main():
    m=read('main').set_index('source')
    q=read('ordercheck').set_index('site')
    e=read('extra').set_index('source')
    f=read('robust').set_index(['source','variant'])
    perf=[];ordr=[];outcomes=[];pairs=[];resolution=[];nominal=[]
    for s in keys:
        if s not in m.index:continue
        a=m.loc[s];b=q.loc[s];h=e.loc[s]
        if s=='I294L1':perf.append(r'\midrule')
        assert a.C-a.D==a.loss and a['T']==a.D+a.rescue+a.TnotC
        perf.append([short[s],*pick(a,'N C D S T loss'),pct(a.loss,a.N),pct(a.loss,a.C),
                *pick(a,'rescue CnotT TnotC')])
        assert a.N-a.D==b.fatal+b.no_permutation+b.order_failure
        ordr.append([short[s],*pick(b,'fatal no_permutation order_failure order_dependent'),*pick(h,'kernel endpoint_pass_C_fail endpoint_pass_S_fail')])
        pairs.append([short[s],*pick(a,'T equiX equiXnotT TnotequiX equiB matchT matchTnotT TnotmatchT T1 T4')])
        for grid,pre in [('Reciprocal','C'),('Rate','B'),('Switch','Ss')]:
            vals=[a.D]+[a[pre+str(k)] for k in (2,4,8,16,32)]
            assert (np.diff(vals)>=0).all()
            resolution.append([short[s] if pre=='C' else '',grid,*[int(x) for x in vals],int(a.S if pre=='Ss' else a.C)])
        if s!=keys[-1]:resolution.append(r'\addlinespace[2pt]')
        z=f.loc[(s,'point_plus_lane')]
        for lbl,ide in (('Lane','point_plus_lane'),('Chord','same_ids_chord'),('Chord rebuilt','chord'),('Distinct','lane_unique')):
            if (s,ide) not in f.index:continue
            r=f.loc[(s,ide)]
            outcomes.append([short[s] if ide=='point_plus_lane' else '',lbl,*pick(r,'N C D S T loss rescue')])
        if s!=keys[-1]:outcomes.append(r'\addlinespace[2pt]')
        a0=read('geometry');a0=a0[a0.source==s].set_index('quantity')
        nominal.append([short[s],fmt(a0.loc['median_speed_ms','median'],2),fmt(a0.loc['headway_s','median'],2),
                  fmt(a0.loc['abs_speed_check_ms','median'],3),fmt(a0.loc['speed_range_ms','median'],2),
                  fmt(a0.loc['B_s','median'],2),*[f"{a0.loc['K_clock',x]:g}" for x in ['q1','median','q3']]])
    body('base','main.csv | N, C, D, S, T, loss, loss/N, loss/C, rescue, CnotT, TnotC',perf)
    body('orders','ordercheck.csv | fatal, no_permutation, order_failure, order_dependent. extra.csv | kernel, endpoint_pass_C_fail, endpoint_pass_S_fail',ordr)
    body('matches','main.csv | T, equiX, equiXnotT, TnotequiX, equiB, matchT, matchTnotT, TnotmatchT, T1, T4',pairs)
    body('fixed','main.csv | D, C/B/Ss at 2, 4, 8, 16, 32, C or S',resolution)
    body('quality','robust.csv | point_plus_lane, same_ids_chord, chord, lane_unique',outcomes)
    body('scales','geometry.csv | median v, h, abs_speed_check, speed_range, B, quartiles K_clock',nominal)

def details():
    perf=[];speed=[];growth=[];screen=[];area=[];cert=[];folds=[];ratios=[];coast=[]
    source=read('sources').set_index('series')
    coverage=read('coverage')
    g=read('extraction')
    w=read('speed')
    q=read('sensitivity')
    certs=read('certificates')
    b=read('delay')
    u=read('runs')
    for s in keys:
        p=coverage[coverage.site==s]
        m=source.loc[s]
        perf.append([short[s],*pick(m,'rows exact_duplicates unresolved_rows runs'),
                int((p.n8>0).sum()),int(p.centers.sum()),int(p.stable.sum()),int(m.n8)])
        if not m.n8:continue
        y=w[(w.source==s)&(w.group=='point')].iloc[0]
        speed.append([short[s],*pick(y,'N coast weak_pre intrinsic extra_C_fail C D T X loss rescue')])
        for sel in ['all','band']:
            r=b[(b.source==s)&(b.screen=='point')&(b.scope==sel)].iloc[0]
            if sel=='all':
                area.append([short[s],int(r.pair_first),fmt(r.L_mean),fmt(r.L_med),pct(r.coverage,1.),pct(r.frac_X,1.),fmt(r.CnotT*1000,2),fmt(r.TnotC*1000,2)])
            else:
                area[-1].extend([fmt(r.L_mean),pct(r.coverage,1.),pct(r.frac_X,1.)])
        for k in [1,2,4,8]:
            h=certs[(certs.source==s)&(certs.screen=='point')&(certs.family=='C')&(certs.K==k)].iloc[0]
            cert.append([short[s] if k==1 else '',k,*pick(h,'continuous success forced_fail guaranteed undecided false_pass false_fail')])
        if s!=keys[-1]:cert.append(r'\addlinespace[2pt]')
        z=g[(g.source==s)&(g.screen=='point')].set_index('variant')
        screen.append([short[s],*['%d/%d'%(z.loc[a,'loss'],z.loc[a,'N']) if a in z.index else '---'
                               for a in ['standard','early','late','back_first','front','rear','unflagged']]])
        if s in ['I80','US101']:
            for j,(_,v) in enumerate(u[u.source==s].sort_values('run').iterrows()):
                folds.append([short[s]+' '+str(j+1),*pick(v,'N C D S T loss rescue equiX matchT')])
        x=q[(q.source==s)&(q.variant=='base')].set_index('links')
        growth.append([short[s]]+['%d/%d'%(x.loc[k,'loss'],x.loc[k,'N']) if k in x.index else '---' for k in [4,8,12,16]])
        sub=q[(q.source==s)&(q.links==8)].set_index('variant')
        for j,(lbl,k) in enumerate([('Individual','observed_speeds'),('Slew','equal_slew25'),
                                  ('Both','observed_slew25'),('Secant','secant_observed'),('Small spread','near_equal_observed')]):
            row=sub.loc[k]
            coast.append([short[s] if j==0 else '',lbl,*pick(row,'N C D T loss rescue CnotT TnotC')])
        if s!=keys[-1]:coast.append(r'\addlinespace[2pt]')
        v0=read('robust')
        v0=v0[v0.source==s].set_index('variant')
        ratios.append([short[s],int(v0.loc['point_plus_lane','N'])]+[
                  '%d/%d'%(v0.loc[k,'rescue'],v0.loc[k,'loss']) for k in ['lead_3','lead_5','lead_7','delta-0.5','delta+0.5']])
    body('inputs','sources.csv and coverage.csv | raw, duplicates, unresolved rows, runs, retained runs, centers, stable, n8',perf)
    body('vel','speed.csv point | N, coast, weak_pre, intrinsic, extra_C_fail, C, D, T, X, loss, rescue',speed)
    body('windows','delay.csv point all and band | pair_first, L_mean, L_med, coverage, frac_X, CnotT, TnotC, band(L_mean, coverage, frac_X)',area)
    body('certificate','certificates.csv | point, C, K, continuous, success, forced_fail, guaranteed, undecided, false_pass, false_fail',cert)
    body('sampling','extraction.csv | point loss/N for standard, early, late, back_first, front, rear, unflagged',screen)
    body('recording','runs.csv NGSIM | sorted by run, N C D S T loss rescue equiX matchT',folds)
    body('length','sensitivity.csv base | loss/N by links',growth)
    body('motion','sensitivity.csv | observed_speeds, equal_slew25, observed_slew25, secant_observed, near_equal_observed',coast)
    body('ratios','robust.csv | point_plus_lane N, lead 3,5,7 and gaps -/+0.5 recoveries/losses',ratios)

if __name__=='__main__':
    main()
    details()
    risk=read('minimax')
    shapes=[]
    for s in keys:
        for f in ['C','S']:
            for k in (4,8):
                a=risk[(risk.source==s)&(risk.family==f)&(risk.K==k)].set_index('shape')
                x=a.loc['x'];l=a.loc['limit']
                assert l.passed-l.only_shape==x.passed-l.only_x
                shapes.append([short[s] if k==4 and f=='C' else '',f if k==4 else '',k,
                   *[fmt(1000*j,1) for j in [x.mean_delay_loss,l.mean_delay_loss,x.mean_bound,l.mean_bound]],
                   *[int(j) for j in (x.passed,l.passed,l.only_x,l.only_shape)]])
        if s!=keys[-1]:shapes.append(r'\addlinespace[2pt]')
    body('shapes','minimax.csv | family K mean_delay_loss mean_bound passed only_x only_shape for x and limit (seconds to ms)',shapes)
    cap=read('cap')
    mat=read('cap_matrices')
    fit=read('cap_independent')
    extra=[]
    for c in sorted(cap.chi.unique()):
        f=cap[(cap.chi==c)&(cap.gamma==1.25)].iloc[0]
        g=mat[mat.chi==c].set_index('inv')
        extra.append([fmt(c,1),fmt(f.uniform,5),fmt(f.optimum,5),fmt(f.unconstrained,5),
                      fmt(f.gain_pct,2),fmt(f.share_pct,2),
                      *[(fmt(g.loc[n,'delta_pct'],2) if n in g.index else '---') for n in [32,64,128]]])
    body('cap','cap.csv | gamma=1.25, uniform optimum unconstrained gain_pct share_pct + cap_matrices.csv | delta_pct m=32,64,128',extra)
    tests=[]
    for n,g in fit.groupby('bins'):
        tests.append([int(n),len(g),fmt(g.gap.min()*1.e6,3),fmt(g.gap.median()*1.e6,3),fmt(g.gap.max()*1.e6,3)])
    body('step','cap_independent.csv | bins, count, min, median and max of 1e6*gap',tests)
    low=read('small_grid')
    paired=read('paired_check')
    lowroad=read('cap_roads')
    aux=[]
    for k,g in low.groupby('K'):
        docs=g.set_index(['family','shape'])
        z=[int(k)]
        for f in ['C','S','End']:
            z+=[fmt(docs.loc[(f,'x'),'mean'],3),
                fmt(docs.loc[(f,'bounded'),'gain_pct'],3),
                fmt(docs.loc[(f,'mixture'),'gain_pct'],3)]
        aux.append(z)
    body('coarse','small_grid.csv | means x, gain_pct bounded and mixture by family',aux)
    points=[]
    for k,z in lowroad.groupby('K'):
        if k==2:continue
        x=z.set_index(['source','family'])
        for f in ['C','S']:
            points.append([f,int(k)]+[fmt(x.loc[(s,f),'gain_ms'],2) for s in keys])
    body('coarseroad','cap_roads.csv | gain_ms = 1000 * (critical lag with constrained levels minus with uniform)',points)
    diffs=[]
    for k,z in lowroad.groupby('K'):
        if k==2:continue
        x=z.set_index(['source','family'])
        for f in ['C','S']:
            deltas=[]
            for s in keys:
                j=x.loc[(s,f)]
                deltas.append('%d:%d'%(j.only_bounded,j.only_x))
            diffs.append([f,int(k)]+deltas)
    body('compare','cap_roads.csv | only_bounded and only_x among all snapshot chains at r=1',diffs)
    prefix=read('restricted')
    pack=[]
    for n in [8,16]:
        if n==16:pack.append(r'\midrule')
        for s in keys:
            t=prefix[(prefix.n==n)&(prefix.source==s)].iloc[0]
            pack.append([short[s],n,int(t.N)]+[fmt(t[z],3) for z in ['D','shuffled','C','S','T','equiX','matchT']]
                         +[int(t.T_extends),int(t.X_extends)])
    body('restricted','restricted.csv | sites n N D shuffled C S T equiX matchT T_extends X_extends',pack)
    trials=[]
    for s in paired.itertuples():
        if s.shape=='x':continue
        trials.append([s.family,s.K,'B' if s.shape=='bounded' else 'M',
                       fmt(s.finite_difference,5),fmt(s.diff,5),fmt(s.se_difference,5),
                       fmt(s.paired_err_se,2)])
    body('pair','paired_check.csv | finite_difference diff se_difference paired_err_se',trials)
    mesh=read('continuous').query("inv==128")
    body('mesh','continuous.csv | m=128, q, nodes, estimate, residual, lower, upper',
         [[int(r.subcells),int(r.points),fmt(r.estimate,6),fmt(r.residual,6),fmt(r.lower,6),fmt(r.upper,6)] for r in mesh.itertuples()])
    pd.DataFrame(ledger).to_csv(out/'table_ledger.csv',index=False)
    print(pd.DataFrame(ledger)[['table','records','columns']].to_string(index=False))
