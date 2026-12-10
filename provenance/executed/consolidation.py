"""Consolidate completed Phase-10 evaluations. No raster evaluation, training, or inference.
Retrospective statistical families are explicitly distinguished from historical registrations.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys, shutil, traceback, importlib.util, math
import numpy as np
import pandas as pd
import scipy
sys.dont_write_bytecode = True
ROOT=Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1/phase10_manuscript_revision_experiments')
C=ROOT/'phase10C_baseline_evaluation'
AB=ROOT/'phase10G_consolidated_analysis/phase10AB2_unified_evaluation/attempt_20261207T052427141111Z'
FREEZE=ROOT/'phase10_0_preflight/phase10_0C3A/attempt_20261206T143325920972Z'
PARENTS={
'freeze':(FREEZE,'phase10_0C3A_execution_manifest.json','cf60f3bc23b4f42380f20b1ed8cbd167a0b006109f0d32464d6f7967565b4c2d','P1_P2_TRAINING_CONTRACT_FROZEN'),
'ab':(AB,'phase10AB2_evaluation_manifest.json','9efe9ffd6a449c87e989a70caa5e8ddbf9f5808d66c38cbafbc490b74563f27b','P1_P2_UNIFIED_EVALUATION_COMPLETE'),
'p3':(C/'phase10C1_P3/attempt_20261207T111148652959Z','phase10C1_P3_completion_manifest.json','16538392a4e34a32a38537f2497865a7de9a21356b9714546f8e20e9ae2994e2','P3_BASELINE_EVALUATION_COMPLETE'),
'guided':(C/'phase10C2B_P3b_guided_baselines/attempt_20261207T120056296924Z','phase10C2B_P3b_guided_manifest.json','638c1f0dd11f362d92f6fa1e53eb3922adfebb85ed29f9585bfc33d73ea4c334','P3B_GUIDED_BASELINES_COMPLETE_PENDING_CONSOLIDATION'),
'shallow':(C/'phase10C2C_R1_P3b_shallow_baseline/attempt_20261207T121514810584Z','phase10C2C_P3b_shallow_manifest.json','ce2137896f49d2d9397d7ca783ed2c0360661aa71880f5379414db77173edeb7','P3B_SHALLOW_BASELINE_COMPLETE_PENDING_CONSOLIDATION'),
'null':(C/'phase10C2D_P3b_null_baselines/attempt_20261207T122135527129Z','phase10C2D_P3b_null_manifest.json','7150ed2a69be37dba374fd8f9d5059f4cc6aa124c493d90d4b67423f94086b8c','P3B_NULL_BASELINES_COMPLETE_PENDING_CONSOLIDATION'),
'multi':(C/'phase10C2E_P3b_multiscale/attempt_20261207T123206030656Z','phase10C2E_P3b_multiscale_manifest.json','25922b050f33067276b33074b6917870c5086670603d26c18d8355c6353f8127','P3B_MULTISCALE_COMPLETE_PENDING_CONSOLIDATION'),
'spectral':(C/'phase10C2F_P3b_spectral/attempt_20261207T125243279937Z','phase10C2F_P3b_spectral_manifest.json','e030fb5a90b49e4e5aa8ca96b86adea769e7e2e0137dfc6ec37ebd4e21796fda','P3B_SPECTRAL_COMPLETE_PENDING_CONSOLIDATION')}
KEYS=['split','roi_id','patch_name']; SEEDS=(42,123,2026)
VARIANTS=['E2c','E2a','E2b','no_optical','no_derivatives']
EXTERNAL=['srcnn_dem','edsr_lite_dem','pix2pix_dem_optical','rrdb_gan_lite_dem']
OTHER=['srtm','fdsr_dem','dctnet_dem','b4b']
NULL=['flat_patch_mean']+[f'gaussian_sigma_{s}m' for s in (2,4,8,16,32)]
SINGLE=EXTERNAL+OTHER+NULL
EXTRA={'stream_f1_tol2_500m2':('stream_500m2_tol2_f1',True),'stream_f1_tol2_2000m2':('stream_2000m2_tol2_f1',True),'sink_recall_0p1m':('sink_0p1m_pixel_recall',True),'sink_precision_0p1m':('sink_0p1m_pixel_precision',True),'sink_depth_mae_reference_0p1m':('sink_0p1m_depth_mae_reference_support_m',False)}
PARAMS={'srtm':0,**{n:0 for n in NULL},'srcnn_dem':57281,'edsr_lite_dem':1219841,'pix2pix_dem_optical':4167265,'rrdb_gan_lite_dem':2471185,'fdsr_dem':601105,'dctnet_dem':482865,'b4b':77281,'E2c':3807489,'E2a':3807169,'E2b':3807169,'no_optical':3807489,'no_derivatives':3807489}
LABELS={'srtm':'Calibrated SRTM','flat_patch_mean':'Flat surface','srcnn_dem':'SRCNN-DEM','edsr_lite_dem':'EDSR-lite-DEM','pix2pix_dem_optical':'Pix2Pix-DEM+Optical','rrdb_gan_lite_dem':'RRDB-lite-DEM','fdsr_dem':'FDSR-DEM','dctnet_dem':'DCTNet-DEM','b4b':'Shallow residual CNN','E2c':'DGRR-Net','E2a':'Global-only','E2b':'Local-only','no_optical':'Without NAIP','no_derivatives':'Without terrain derivatives',**{f'gaussian_sigma_{s}m':f'Gaussian sigma {s} m' for s in (2,4,8,16,32)}}
SUPPORT={'patches':25,'elevation_pixels':1627964,'terrain_valid_cells':1602514,'aspect_count':1441158,'hydrology_pixels':1438170}
CONTROL='E2c_three_seed_metric_mean'

def check(b,m):
    if not b:raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def verify(d,n,h,s):
    p=d/n;check(sha(p)==h,'Manifest hash '+str(p));m=read(p);check(m['status']==s and m['failed_gates']==[],'Manifest status '+n)
    check(bool(m['output_sha256']),'Empty registry '+n)
    for k,v in m['output_sha256'].items():
        q=(d/k).resolve();check(q.is_relative_to(d.resolve()) and sha(q)==v,'Output hash '+str(q))
    return m

def load(path):
    spec=importlib.util.spec_from_file_location('frozen_evaluator',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def csv(parent,name):return pd.read_csv(PARENTS[parent][0]/name)
def exact(frame,model,idx):
    x=frame[frame.model==model].set_index(KEYS).sort_index();check(x.index.is_unique and x.index.equals(idx),'Patch identity '+model);return x

def strict_mean(arr):
    a=np.asarray(arr,float);return np.where(np.isfinite(a).all(axis=0),a.mean(axis=0),np.nan)
def variant_mean(frame,variant,idx,cols):
    a=np.stack([exact(frame,f'{variant}_seed{s}',idx)[cols].to_numpy(float) for s in SEEDS]);return pd.DataFrame(strict_mean(a),index=idx,columns=cols)

def summarize(frame,cols,group):
    rows=[]
    for k,g in frame.groupby(group,sort=False,dropna=False):
        k=k if isinstance(k,tuple) else (k,); meta=dict(zip(group,k));model=meta['analysis_model'];n=3 if model in VARIANTS else 1
        check(len(g)==n,'Unexpected replicate count '+str(meta));check(n==1 or set(g.seed)==set(SEEDS),'Seed coverage '+str(meta))
        row=dict(**meta,label=LABELS[model],parameters=PARAMS[model],n_runs=n)
        for col in cols:
            a=g[col].to_numpy(float);defined=int(np.isfinite(a).sum());row[col+'_mean']=float(a.mean()) if defined==n else np.nan;row[col+'_sd']=float(a.std(ddof=1)) if n==3 and defined==n else np.nan;row[col+'_n_defined']=defined
        rows.append(row)
    return pd.DataFrame(rows)

def add_family(E,raw,label,expected):
    check(len(raw)==expected,'Family size '+label);rows=E.adjust_family(raw.to_dict('records'),expected);f=pd.DataFrame(rows);f['family']=label;return f

def validate_raw(raw,comps,metrics):
    check(len(raw)==len(comps)*len(metrics) and not raw.duplicated(['comparator','metric']).any(),'Raw family duplicate/count')
    check(set(zip(raw.comparator,raw.metric))=={(c,m) for c in comps for m in metrics},'Raw family membership')
    check((raw.n_total==25).all() and ((raw.better+raw.worse+raw.ties)==raw.n_paired).all() and ((raw.n_paired+raw.n_excluded)==25).all(),'Pair counts')

def compare_effects(raw,control,bs,metrics,idx):
    # Validate saved raw statistics against the canonical CSV-derived effect and counts.
    # Do not rerun the already computed 10,000-resample bootstrap.
    for r in raw.itertuples():
        col,higher=metrics[r.metric];a=control[col].to_numpy(float);b=bs[r.comparator][col].to_numpy(float);v=(a-b if higher else b-a);f=v[np.isfinite(v)]
        check(len(f)==r.n_paired,'Saved pair count '+r.comparator+' '+r.metric)
        check(np.isclose(f.mean() if len(f) else np.nan,r.mean_effect,atol=1e-10,rtol=1e-8,equal_nan=True),'Saved mean effect '+r.comparator+' '+r.metric)
        # CSV roundtripping can affect exact zero ties only; require sign-count parity except sub-1e-12 effects.
        z=int((np.abs(f)<=1e-12).sum());check(abs(int((f>0).sum())-r.better)<=z and abs(int((f<0).sum())-r.worse)<=z,'Saved sign counts '+r.comparator+' '+r.metric)

def sensitivity(a,b,metrics,idx,sub,comp,family):
    rows=[];diff=[]
    groups={'all_25':list(idx),'nonoverlap_14':[k for k in idx if k[1:] in sub]}
    groups.update({r:[k for k in idx if k[1]==r] for r in sorted(set(idx.get_level_values('roi_id')))})
    for met,(col,higher) in metrics.items():
        d=a[col]-b[col] if higher else b[col]-a[col]
        diff.extend(dict(zip(KEYS,k),family=family,comparator=comp,metric=met,control_value=a.loc[k,col],comparator_value=b.loc[k,col],effect_favoring_control=v) for k,v in d.items())
        for scope,keys in groups.items():
            v=d.loc[keys].to_numpy(float);f=v[np.isfinite(v)];rows.append(dict(family=family,comparator=comp,metric=met,scope=scope,n_total=len(v),n_defined=len(f),better=int((f>0).sum()),worse=int((f<0).sum()),ties=int((f==0).sum()),mean_effect=float(f.mean()) if len(f) else np.nan))
    return rows,diff

def synthetic(E):
    a=np.array([[1.,2.,np.nan],[2.,3.,4.],[3.,4.,5.]])
    check(np.allclose(strict_mean(a)[:2],[2,3]) and np.isnan(strict_mean(a)[2]),'Strict averaging')
    z=E.adjust_family([{'p_raw':.01},{'p_raw':.04},{'p_raw':np.nan}],3);check(np.isclose(z[0]['p_holm'],.03) and np.isclose(z[1]['p_holm'],.08) and np.isnan(z[2]['p_holm']),'Holm undefined slot')
    f=pd.DataFrame({'analysis_model':['E2c']*3+['srtm'],'seed':[42,123,2026,-1],'x':[1.,2.,3.,4.]});q=summarize(f,['x'],['analysis_model']);check(q.iloc[0].x_mean==2 and q.iloc[0].x_sd==1 and np.isnan(q.iloc[1].x_sd),'Pooled seed summary')

def main():
    out=ROOT/'phase10G_consolidated_analysis/phase10C3_P3b_consolidation'/('attempt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,out/'executed_consolidation.py');gates=[];status='P3B_CONSOLIDATION_BLOCKED';counts={}
    def gate(n,d):gates.append(dict(gate=n,status='PASS',detail=str(d)));print('[PASS]',n,':',d,flush=True)
    def save(n,f):f.to_csv(out/n,index=False);counts[n]=len(f)
    try:
        m={k:verify(*v) for k,v in PARENTS.items()};gate('Immutable parent manifests and output hashes',sum(len(x['output_sha256']) for x in m.values()))
        E=load(FREEZE/'unified_evaluator.py');ct=read(FREEZE/'execution_contract.json');rt=ct['runtime'];check((np.__version__,pd.__version__,scipy.__version__)==(rt['numpy'],rt['pandas'],rt['scipy']),'Numerical runtime');synthetic(E);gate('Frozen evaluator and synthetic consolidation tests',3)
        primary=E.PRIMARY;nullmetrics={**primary,**EXTRA};abmetrics={**primary,'elevation_rmse':('elevation_rmse',False),'sink_recall_0p1m':EXTRA['sink_recall_0p1m']};check(len(primary)==6 and len(nullmetrics)==11 and len(abmetrics)==8,'Metric registry')
        # Freeze family definitions before calculating the pending adjusted p-values.
        contract=dict(P4='deferred',P5='deferred',P6='not scheduled',historical_diagnostics_reproduction=False,scope='retrospective consolidation of previously evaluated held-out predictions; no test-driven selection',control='strict mean of the three separately computed patch metric values; all three finite required; not a DEM ensemble',pooled='mean of independently pooled seed metrics; sample SD; no SD for single-run or deterministic surfaces',paired='two-sided Wilcoxon, zero_method wilcox; ROI-stratified 10000 bootstrap resamples seed 2026; percentile 95% CI, rank-biserial; undefined p occupies Holm slot as 1',families={'fresh_external_24':{'comparators':EXTERNAL,'metrics':primary,'status':'preserve completed P3b family'},'other_benchmark_24':{'comparators':OTHER,'metrics':primary,'status':'retrospective consolidation of saved 18+6 raw tests'},'null_66':{'comparators':NULL,'metrics':nullmetrics,'status':'retrospective full sweep, no sigma selection'},'multiscale_70':{'status':'preserve completed scale family'},'ablation_32':{'comparators':VARIANTS[1:],'metrics':abmetrics,'status':'new retrospective audit, not verification of unavailable independent T12'},'guided_vs_srtm_12':{'comparators':['fdsr_dem','dctnet_dem'],'metrics':primary,'status':'new retrospective supplemental audit'}},limitations=['complete-ROI reference-conditioned calibration and validity','overlapping patches and four fixed regions; CIs/p-values conditional; no population generalization','Gaussian, scale and spectral diagnostics newly specified; not exact reproduction of historical T1-T7','single-run external baselines; RRDB selected before adversarial warm-up','practical tie is not statistical equivalence','Laplacian RMSE is not graph mean curvature RMSE','flat correlation and other undefined metrics remain missing'])
        write(out/'consolidation_contract.json',contract)
        sp=Path(ct['common']['split']);check(sha(sp)==ct['common']['split_sha256'],'Frozen split hash');sd=pd.read_csv(sp);idx=sd[sd.split=='test'].set_index(KEYS).sort_index().index;check(len(idx)==25 and idx.is_unique,'Test membership');s=pd.read_csv(FREEZE/'nonoverlap_membership.csv');sub=set(zip(s[s.selected].roi_id,s[s.selected].patch_name));check(len(sub)==14 and set(zip(s.roi_id,s.patch_name))==set(k[1:] for k in idx),'Nonoverlap membership')
        sources=['ab','p3','guided','shallow','null'];expected_counts={'ab':16,'p3':4,'guided':2,'shallow':1,'null':6};frames={}
        for name,file in [('pooled','pooled_metrics.csv'),('patch','per_patch_metrics.csv'),('roi','per_roi_metrics.csv')]:
            q=[]
            for src in sources:
                t=csv(src,file);t=t[t.split=='test'].copy();check(len(t)==expected_counts[src]*{'pooled':1,'patch':25,'roi':4}[name],'Coverage '+src+' '+name);t['source_stage']=src;t['analysis_model']=t.model
                for v in VARIANTS:
                    t.loc[t.model.isin([f'{v}_seed{s}' for s in SEEDS]),'analysis_model']=v
                q.append(t)
            f=pd.concat(q,ignore_index=True,sort=False);check(len(f)==29*{'pooled':1,'patch':25,'roi':4}[name],'Combined coverage '+name);check(not f.duplicated(['model','split']+({'pooled':[],'patch':['roi_id','patch_name'],'roi':['roi_id']}[name])).any(),'Duplicate '+name);frames[name]=f;save('combined_test_'+name+'.csv',f)
        pp,pt,rr=[frames[x] for x in ('pooled','patch','roi')];models=SINGLE+[f'{v}_seed{s}' for v in VARIANTS for s in SEEDS];check(set(pp.model)==set(models) and len(models)==29,'Model identities')
        for model in models:
            a=exact(pt,model,idx);base=exact(pt,'srtm',idx)
            for k in SUPPORT:
                check(np.array_equal(a[k],base[k]),'Per-patch support '+model+' '+k)
            q=pp[pp.model==model].iloc[0];check(all(q[k]==v for k,v in SUPPORT.items()),'Pooled support '+model)
        gate('29 model configurations, 725 matched patch rows, common support',len(pt))
        metrics={**nullmetrics,**abmetrics};cols=list(dict.fromkeys([v[0] for v in metrics.values()]+['elevation_bias','slope_deg_mae','predicted_slope_std_deg','reference_slope_std_deg','mean_curvature_per_m_rmse','slope_std_error_deg','aspect_circular_mae_deg']))
        check(set(cols)<=set(pp.columns) and set(cols)<=set(pt.columns) and set(cols)<=set(rr.columns),'Reporting metric schema')
        summary=summarize(pp,cols,['analysis_model']);regions=summarize(rr,cols,['analysis_model','roi_id']);save('benchmark_three_seed_summary.csv',summary);save('T9_per_region.csv',regions)
        a=variant_mean(pt,'E2c',idx,cols);bs={n:exact(pt,n,idx) for n in SINGLE};vmeans={v:variant_mean(pt,v,idx,cols) for v in VARIANTS};save('seed_averaged_patch_metrics.csv',pd.concat([v.assign(analysis_model=k).reset_index() for k,v in vmeans.items()],ignore_index=True))
        ext=csv('p3','paired_tests_fresh_three_seed_external.csv');validate_raw(ext,EXTERNAL,primary);compare_effects(ext,a,bs,primary,idx);ext['family']='fresh_external_24';check((ext.family_size==24).all(),'External family size');re=add_family(E,ext,'fresh_external_24',24);check(np.allclose(ext.p_holm,re.p_holm,equal_nan=True,atol=1e-12),'External Holm replay')
        raw=pd.concat([csv('guided','paired_effects_raw_pending_holm.csv'),csv('shallow','paired_effects_raw_pending_holm.csv')],ignore_index=True);validate_raw(raw,OTHER,primary);compare_effects(raw,a,bs,primary,idx);other=add_family(E,raw,'other_benchmark_24',24)
        raw=csv('null','paired_effects_raw_pending_holm.csv');validate_raw(raw,NULL,nullmetrics);compare_effects(raw,a,bs,nullmetrics,idx);null=add_family(E,raw,'null_66',66)
        multi=csv('multi','paired_tests_multiscale_holm.csv');check(len(multi)==70 and not multi.duplicated(['scale_m','comparator','metric']).any() and (multi.family_size==70).all(),'Multiscale family');check(set(zip(multi.scale_m,multi.comparator,multi.metric))=={(s,c,k) for s in (1,2,4,8,16) for c in ['srtm']+NULL for k in ('slope_deg_rmse','gradient_magnitude_pearson')},'Multiscale family identities');re=add_family(E,multi,'multiscale_70',70);check(np.allclose(multi.p_holm,re.p_holm,equal_nan=True,atol=1e-12),'Multiscale Holm replay');multi['family']='multiscale_70'
        gate('Preserved and consolidated benchmark/null/multiscale families',(24,24,66,70))
        save('paired_tests_fresh_external_24.csv',ext);save('paired_tests_other_benchmark_24.csv',other);save('paired_tests_null_66.csv',null);save('paired_tests_multiscale_70.csv',multi)
        # Retrospective ablation and guided-vs-input audits; no selection decisions change.
        def new_family(control,comparators,mets,label):
            rows=[]
            for name,b in comparators.items():
                for metric,(col,higher) in mets.items():rows.append(dict(comparator=name,metric=metric,**E.paired_effect(control[col],b[col],idx.get_level_values('roi_id'),higher)))
                print('[PASS] Raw retrospective tests',label,name,flush=True)
            return add_family(E,pd.DataFrame(rows),label,len(comparators)*len(mets))
        abl=new_family(a,{v:vmeans[v] for v in VARIANTS[1:]},abmetrics,'ablation_32');save('T12_ablation_retrospective_32.csv',abl)
        # Sign convention: positive favors the adapted guided-SR method, not SRTM.
        guided=[]
        for n in ['fdsr_dem','dctnet_dem']:
            for met,(col,higher) in primary.items():guided.append(dict(control=n,comparator='srtm',metric=met,**E.paired_effect(bs[n][col],bs['srtm'][col],idx.get_level_values('roi_id'),higher)))
        guided=add_family(E,pd.DataFrame(guided),'guided_vs_srtm_12',12);save('guided_vs_srtm_retrospective_12.csv',guided)
        gate('Retrospective supplemental families',(32,12))
        sens=[];diff=[];seed_effects=[]
        for label,comps,mets in [('fresh_external_24',EXTERNAL,primary),('other_benchmark_24',OTHER,primary),('null_66',NULL,nullmetrics),('ablation_32',VARIANTS[1:],abmetrics)]:
            for comp in comps:
                b=vmeans[comp] if comp in VARIANTS else bs[comp];s,d=sensitivity(a,b,mets,idx,sub,comp,label);sens+=s;diff+=d
                for seed in SEEDS:
                    c=pp[pp.model==f'E2c_seed{seed}'].iloc[0];p=pp[pp.model==(f'{comp}_seed{seed}' if comp in VARIANTS else comp)].iloc[0]
                    for met,(col,higher) in mets.items():seed_effects.append(dict(family=label,comparator=comp,metric=met,seed=seed,control=c[col],comparator_value=p[col],effect_favoring_control=c[col]-p[col] if higher else p[col]-c[col]))
        save('paired_patch_differences.csv',pd.DataFrame(diff));save('patch_sensitivity.csv',pd.DataFrame(sens));ef=pd.DataFrame(seed_effects);save('pooled_seed_effects.csv',ef)
        seedcounts=[]
        for key,g in ef.groupby(['family','comparator','metric']):
            v=g.effect_favoring_control.to_numpy(float);seedcounts.append(dict(zip(['family','comparator','metric'],key),n_defined=int(np.isfinite(v).sum()),better=int((v>0).sum()),worse=int((v<0).sum()),ties=int((v==0).sum())))
        save('pooled_seed_counts.csv',pd.DataFrame(seedcounts))
        # Manuscript tables retain numeric columns (mean, SD, and defined-run count).
        def table(name,metrics,frame=summary):
            cols=['analysis_model','label','parameters','n_runs']+[f'{k}_{s}' for k in metrics for s in ('mean','sd','n_defined')];save(name,frame[cols])
        table('T1_elevation.csv',['elevation_mae','elevation_rmse','elevation_bias']);table('T3_drainage.csv',['stream_500m2_tol2_f1','stream_1000m2_tol2_f1','stream_2000m2_tol2_f1','sink_0p1m_pixel_recall','sink_0p1m_pixel_precision','log10_flow_accumulation_rmse','d8_direction_agreement']);table('T5_terrain.csv',['slope_deg_rmse','slope_deg_mae','laplacian_m_per_m2_rmse','predicted_slope_std_deg','reference_slope_std_deg','mean_curvature_per_m_rmse']);table('T10_ablation_test.csv',cols,summary[summary.analysis_model.isin(VARIANTS+['srtm'])])
        alltests=pd.concat([ext,other,null],ignore_index=True,sort=False);save('T2_elevation_paired.csv',alltests[alltests.metric=='elevation_mae']);save('T4_null_paired.csv',null)
        val=csv('ab','pooled_metrics.csv');val=val[val.split=='val'].copy();val['analysis_model']=val.variant;v=summarize(val,['elevation_mae','legacy_slope_mae','stream_1000m2_tol2_f1'],['analysis_model']);save('T11_validation.csv',v);shutil.copyfile(AB/'validation_decision.json',out/'validation_decision.json')
        for src,filename,dest in [('multi','pooled_metrics.csv','T6_multiscale_pooled.csv'),('multi','seed_summary.csv','T6_multiscale_seed_summary.csv'),('multi','patch_sensitivity.csv','T6_multiscale_sensitivity.csv'),('spectral','pooled_band_metrics.csv','T7_spectral_pooled.csv'),('spectral','seed_summary_band.csv','T7_spectral_seed_summary.csv'),('spectral','pooled_dog_metrics.csv','T7_dog_pooled.csv'),('spectral','seed_summary_dog.csv','T7_dog_seed_summary.csv')]:save(dest,csv(src,filename))
        families=pd.concat([ext,other,null,multi,abl,guided],ignore_index=True,sort=False);save('all_paired_families.csv',families)
        fs=[]
        for family,g in families.groupby('family'):
            fs.append(dict(family=family,slots=len(g),defined=int(g.p_holm.notna().sum()),significant_favors_control=int(((g.p_holm<.05)&(g.mean_effect>0)).sum()),significant_favors_comparator=int(((g.p_holm<.05)&(g.mean_effect<0)).sum()),not_significant=int((g.p_holm>=.05).sum()),undefined=int(g.p_holm.isna().sum())))
        save('family_summary.csv',pd.DataFrame(fs));print(pd.DataFrame(fs).to_string(index=False),flush=True)
        print('\nELEVATION PAIRED RESULTS',flush=True);print(alltests[alltests.metric=='elevation_mae'][['family','comparator','n_paired','better','mean_effect','ci_low','ci_high','p_holm']].to_string(index=False),flush=True)
        print('\nNULL BASELINE TESTS',flush=True);print(null[['comparator','metric','n_paired','better','mean_effect','p_holm']].to_string(index=False),flush=True)
        print('\nMULTISCALE 8/16 m SLOPE TESTS',flush=True);print(multi[(multi.scale_m.isin([8,16]))&(multi.metric=='slope_deg_rmse')][['scale_m','comparator','n_paired','better','mean_effect','p_holm']].to_string(index=False),flush=True)
        print('\nABLATION AUDIT',flush=True);print(abl[['comparator','metric','n_paired','better','mean_effect','p_holm']].to_string(index=False),flush=True)
        gate('Manuscript tables and statistical family coverage',{'test_models':29,'patch_rows':725,'family_slots':len(families),'tables':len(counts)});check(len(families)==228,'Total family slots');status='P3B_CONSOLIDATION_COMPLETE_PENDING_CLAIMS_REVIEW'
    except Exception as exc:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(exc)));(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        pd.DataFrame(gates).to_csv(out/'gate_results.csv',index=False);mp=out/'phase10C3_P3b_consolidation_manifest.json';write(mp,dict(status=status,failed_gates=[x['gate'] for x in gates if x['status']=='FAIL'],parents={str(d/n):h for d,n,h,s in PARENTS.values()},output_rows=counts,training_performed=False,model_inference_performed=False,raster_evaluation_performed=False,P4_P5_deferred=True,claims_review_pending=True,output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p!=mp}));print('STATUS:',status,'\nRequired failures:',[x['gate'] for x in gates if x['status']=='FAIL'],'\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
    if status!='P3B_CONSOLIDATION_COMPLETE_PENDING_CLAIMS_REVIEW':raise RuntimeError(status)
if __name__=='__main__':main()
