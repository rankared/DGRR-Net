"""P3: score four frozen Phase-8 archives on the common test set.
Preserve historical registered 24-test family; fresh three-seed family is separate.
No model inference or training. P4/P5 deferred.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, math, shutil, sys, traceback, importlib.util
import numpy as np
import pandas as pd
import scipy
sys.dont_write_bytecode = True
ROOT = Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1/phase10_manuscript_revision_experiments')
PRE = ROOT/'phase10_0_preflight'
FREEZE = PRE/'phase10_0C3A/attempt_20261206T143325920972Z'
ANCHOR = PRE/'phase10_0C2C1/attempt_20261206T124539978328Z'
PARITY = PRE/'phase10_0B4_R2/attempt_20261206T120655204172Z'
AB2 = ROOT/'phase10G_consolidated_analysis/phase10AB2_unified_evaluation/attempt_20261207T052427141111Z'
PARENTS = [
 (FREEZE,'phase10_0C3A_execution_manifest.json','cf60f3bc23b4f42380f20b1ed8cbd167a0b006109f0d32464d6f7967565b4c2d','P1_P2_TRAINING_CONTRACT_FROZEN'),
 (ANCHOR,'phase10_0C2C1_evaluator_manifest.json','dc18ac5b2f27c5d2ea79d54fa284a95020d3858c9715dbeeda3faeda2268fbfd','UNIFIED_EVALUATOR_ANCHOR_PASS_PENDING_RECONCILIATION'),
 (PARITY,'phase10_0B4_R2_parity_manifest.json','93a2e31faf07055357f1ca718fe4f6072bbf443faa6d9a3344e64beff0107552','BASELINE_ARCHIVE_PARITY_PASS'),
 (AB2,'phase10AB2_evaluation_manifest.json','9efe9ffd6a449c87e989a70caa5e8ddbf9f5808d66c38cbafbc490b74563f27b','P1_P2_UNIFIED_EVALUATION_COMPLETE')]
MODELS = {'srcnn_dem':39,'edsr_lite_dem':55,'pix2pix_dem_optical':4,'rrdb_gan_lite_dem':4}
SEEDS = (42,123,2026)
KEYS = ['split','roi_id','patch_name']
SUPPORT = dict(patches=25,elevation_pixels=1627964,terrain_valid_cells=1602514,aspect_count=1441158,hydrology_pixels=1438170)

def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def write(p,x):Path(p).write_text(json.dumps(clean(x),indent=2,sort_keys=True,allow_nan=False)+'\n')
def verify(d,name,h,status):
    p=d/name;check(sha(p)==h,'Manifest hash '+name);m=read(p)
    check(m['status']==status and not m['failed_gates'],'Parent status '+name)
    check(bool(m['output_sha256']),'Empty registry '+name)
    for k,v in m['output_sha256'].items():
        q=(d/k).resolve();check(q.is_relative_to(d.resolve()) and sha(q)==v,'Registered output mismatch '+str(q))
    return m
def name_of(v):
    n=str(v);check(Path(n).name==n,'Patch name not basename');return n if n.endswith('.npz') else n+'.npz'
def mask_of(z,k):
    m=z[k];check(m.shape==(256,256) and np.isin(m,[0,1]).all(),'Invalid mask');return m.astype(bool)
def dem_of(z,k,m):
    a=z[k];check(a.shape==m.shape and a.dtype==np.float32 and np.isfinite(a[m]).all(),'Invalid DEM '+k);return a

def exact_group(df,model,expected):
    q=df[df.model==model].set_index(KEYS).sort_index()
    check(q.index.is_unique and q.index.equals(expected),'Patch identity '+model);return q

def seed_mean_patch(fresh,expected,cols):
    # Never average predictions. Require finite metric in all three runs, no skipna.
    parts=[]
    for s in SEEDS:
        q=exact_group(fresh,f'E2c_seed{s}',expected)
        check(set(cols)<=set(q.columns),'Fresh metric schema');parts.append(q[cols].to_numpy(float))
    a=np.stack(parts);v=np.where(np.isfinite(a).all(axis=0),a.mean(axis=0),np.nan)
    q=pd.DataFrame(v,index=expected,columns=cols).reset_index();q['model']='E2c_three_seed_metric_mean';return q

def sensitivities(E,frame,control,expected,nonoverlap):
    a=exact_group(frame,control,expected);out=[]
    for bname in MODELS:
        b=exact_group(frame,bname,expected)
        for metric,(col,higher) in E.PRIMARY.items():
            d=(a[col]-b[col] if higher else b[col]-a[col]);
            groups={'all_25':list(expected),'nonoverlap_14':[k for k in expected if k[1:] in nonoverlap]}
            groups.update({str(r):[k for k in expected if k[1]==r] for r in sorted(set(expected.get_level_values('roi_id')))})
            for scope,idx in groups.items():
                v=d.loc[idx].to_numpy(float);f=v[np.isfinite(v)];out.append(dict(control=control,comparator=bname,metric=metric,scope=scope,n_total=len(v),n_defined=len(f),better=int((f>0).sum()),worse=int((f<0).sum()),ties=int((f==0).sum()),mean_effect=float(f.mean()) if len(f) else np.nan))
    return out

def synthetic(E):
    E.H['run_synthetic_tests']()
    y,x=np.indices((32,32));r=(2*x+3*y).astype(np.float32);c=E.reference_context(r,np.ones(r.shape,bool));q=E.summary(E.patch_store(r+2,c));check(q['elevation_mae']==2 and q['slope_deg_rmse']==0,'Evaluator synthetic')
    idx=pd.MultiIndex.from_tuples([('test','a','1'),('test','a','2'),('test','b','3')],names=KEYS)
    cols=[v[0] for v in E.PRIMARY.values()];rows=[]
    for i,s in enumerate(SEEDS):
        for j,k in enumerate(idx):rows.append(dict(zip(KEYS,k),model=f'E2c_seed{s}',**{c:float(i+j) for c in cols}))
    f=pd.DataFrame(rows);f.loc[0,cols[0]]=np.nan
    a=seed_mean_patch(f,idx,cols);check(np.isnan(a[cols[0]].iloc[0]) and np.allclose(a[cols[1]],[1,2,3]),'Strict seed mean')
    for model in MODELS:
        b=a.copy();b['model']=model
        for col,higher in E.PRIMARY.values():b[col]=b[col]+(-1 if higher else 1)
        a0=b if model==next(iter(MODELS)) else pd.concat([a0,b],ignore_index=True)
    frame=pd.concat([a,a0],ignore_index=True);p=E.paired_family(frame,'E2c_three_seed_metric_mean',list(MODELS));check(len(p)==24 and all(z['family_size']==24 and z['worse']==0 and z['rank_biserial']==1 for z in p),'Paired test synthetic')

def main():
    out=ROOT/'phase10C_baseline_evaluation'/'phase10C1_P3'/('attempt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/'executed_evaluation.py');gates=[];pooled=[];patch=[];roi=[];inventory=[];status='P3_BASELINE_EVALUATION_BLOCKED'
    def gate(n,d):gates.append(dict(gate=n,status='PASS',detail=str(d)));print('[PASS]',n,':',d,flush=True)
    try:
        fm,am,bm,ab= [verify(*p) for p in PARENTS];check(bm['verified_archives']==208 and bm['completed_model_split_pairs']==8 and ab['model_split_rows']==32 and ab['patch_rows']==832,'Parent completeness');check(fm['output_sha256']['unified_evaluator.py']==am['output_sha256']['unified_evaluator.py'],'Evaluator lineage');gate('All four immutable parents and output registries',4)
        contract=read(FREEZE/'execution_contract.json');rt=contract['runtime'];check((np.__version__,pd.__version__,scipy.__version__)==(rt['numpy'],rt['pandas'],rt['scipy']),'CPU runtime differs from frozen contract');gate('CPU runtime',(np.__version__,pd.__version__,scipy.__version__))
        spec=importlib.util.spec_from_file_location('unified_evaluator',FREEZE/'unified_evaluator.py');E=importlib.util.module_from_spec(spec);spec.loader.exec_module(E)
        design=read(FREEZE/'experimental_design.json');check(list(E.PRIMARY)==design['P3']['primary_paired_metrics'] and list(MODELS)==design['P3']['models'],'P3 registered family identity');synthetic(E);gate('Frozen evaluator and seed-average statistics synthetic checks',24)
        # Freeze both families before baseline scoring; historical family is unchanged.
        write(out/'evaluation_contract.json',dict(P3=dict(control='historical E2c',comparators=MODELS,metrics=E.PRIMARY,holm_family_size=24),P3b_external_family=dict(control='arithmetic mean of three per-patch metric values, not ensemble DEM',seeds=SEEDS,comparators=MODELS,metrics=E.PRIMARY,holm_family_size=24,undefined='require all three finite, else undefined'),statistics=design['statistics'],P4='deferred',P5='deferred',P6='not scheduled',RRDB_caveat='Historical selected checkpoint epoch 4 precedes adversarial warm-up epoch 10; report as archived adapted baseline, not fully adversarial RRDB',historical_comparison='audit only; fresh comparison used in manuscript'))
        sp=Path(contract['common']['split']);check(sha(sp)==contract['common']['split_sha256'],'Split hash');df=pd.read_csv(sp);df=df[df.split=='test'].copy();expected=df.set_index(KEYS).sort_index().index;check(len(expected)==25 and expected.is_unique,'Test split identity');df=df.set_index('patch_name');check(df.index.is_unique,'Patch names unique')
        anchors=pd.read_csv(ANCHOR/'archive_inventory.csv');check(len(anchors)==25 and anchors.patch_name.is_unique and set(anchors.patch_name)==set(df.index),'Anchor coverage')
        contexts={};bases={}
        for a in anchors.itertuples():
            p=Path(a.path);check(sha(p)==a.sha256,'Anchor archive hash '+str(p));r=df.loc[a.patch_name];k=('test',r.roi_id,a.patch_name)
            with np.load(p,allow_pickle=False) as z:
                check(str(z['source_patch_file'].item())==str(r.patch_file) and str(z['roi_id'].item())==str(r.roi_id) and int(z['checkpoint_epoch'].item())==63,'Anchor identity');m=mask_of(z,'valid_mask');contexts[k]=E.reference_context(dem_of(z,'reference_dem',m),m);bases[k]=dem_of(z,'srtm_bc',m).copy()
        check(sum(int(c['mask'].sum()) for c in contexts.values())==SUPPORT['elevation_pixels'] and sum(int(c['terrain']['support_mask'].sum()) for c in contexts.values())==SUPPORT['terrain_valid_cells'] and sum(int(c['aspect'].sum()) for c in contexts.values())==SUPPORT['aspect_count'] and sum(int(c['hydro_mask'].sum()) for c in contexts.values())==SUPPORT['hydrology_pixels'],'Common reference support');gate('Frozen reference context and common support',SUPPORT)
        inv=pd.read_csv(PARITY/'archive_parity.csv');inv=inv[inv.split=='test'];check(len(inv)==100 and set(inv.model)==set(MODELS) and inv.path.is_unique and not inv.duplicated(['model']+KEYS).any(),'100 unique baseline archives')
        old=pd.read_csv(PARITY/'pooled_elevation.csv');old=old[old.split=='test'].set_index('model');check(old.index.is_unique and set(old.index)==set(MODELS),'Historical elevation table')
        for model,epoch in MODELS.items():
            group=exact_group(inv,model,expected);store=E.empty();regions={};local=[]
            for k,a in group.iterrows():
                p=Path(a.path);check(sha(p)==a.sha256,'Baseline hash '+str(p));c=contexts[k];r=df.loc[k[2]]
                with np.load(p,allow_pickle=False) as z:
                    check(name_of(z['patch_name'].item())==k[2] and str(z['roi_id'].item())==k[1] and str(z['patch_id'].item())==str(r.patch_id) and str(z['model_id'].item())==model and int(z['checkpoint_epoch'].item())==epoch==int(a.checkpoint_epoch),'Archive identity '+str(p))
                    if 'split' in z:check(str(z['split'].item())=='test','Split metadata')
                    m=mask_of(z,a.mask_key);check(np.array_equal(m,c['mask']) and np.array_equal(dem_of(z,'reference_dem',m)[m],c['ref'][m]) and np.array_equal(dem_of(z,'srtm_bc',m)[m],bases[k][m]),'Common arrays '+str(p));pred=dem_of(z,a.prediction_key,m)
                    ps,ph=E.patch_store(pred,c,return_metrics=True)
                q=E.summary(ps);q.update(ph);row=dict(zip(KEYS,k),model=model,checkpoint_epoch=epoch,**q);local.append(row);E.merge(store,ps);E.merge(regions.setdefault(k[1],E.empty()),ps);inventory.append(dict(zip(KEYS,k),model=model,path=str(p),sha256=a.sha256,checkpoint_epoch=epoch))
            q=E.summary(store);check(all(q[k]==v for k,v in SUPPORT.items()),'Pooled support '+model);check(int(old.loc[model,'valid_pixels'])==q['elevation_pixels'] and all(math.isclose(q['elevation_'+k],float(old.loc[model,k]),abs_tol=1e-7,rel_tol=1e-6) for k in ('mae','rmse','bias')),'Historical elevation parity '+model)
            pooled.append(dict(split='test',model=model,checkpoint_epoch=epoch,**q));patch.extend(local);roi.extend(dict(split='test',model=model,roi_id=r,checkpoint_epoch=epoch,**E.summary(s)) for r,s in sorted(regions.items()))
            gd=out/'groups'/model;gd.mkdir(parents=True);write(gd/'pooled.json',pooled[-1]);pd.DataFrame(local).to_csv(gd/'per_patch.csv',index=False);gate(model,{k:q[k] for k in ('elevation_mae','slope_deg_rmse','laplacian_m_per_m2_rmse','stream_1000m2_tol2_f1','d8_direction_agreement')});del store,regions,ps
        pt=pd.DataFrame(patch);check(len(pooled)==4 and len(pt)==100 and len(roi)==16,'Baseline evaluation coverage')
        hist=pd.read_csv(ANCHOR/'per_patch_metrics.csv');hist=hist[hist.model=='e2c'].copy();exact_group(hist,'e2c',expected)
        fresh=pd.read_csv(AB2/'per_patch_metrics.csv');fresh=fresh[(fresh.split=='test')&(fresh.variant=='E2c')];check(len(fresh)==75 and set(fresh.seed)==set(SEEDS),'Fresh cohort identities');cols=[v[0] for v in E.PRIMARY.values()];mean=seed_mean_patch(fresh,expected,cols)
        # Save seed-level metrics and means with the baseline table for independent analyses.
        fresh[KEYS+['model','seed']+cols].to_csv(out/'fresh_control_per_seed_patch.csv',index=False);mean.to_csv(out/'fresh_control_seed_mean_patch.csv',index=False)
        sub=pd.read_csv(FREEZE/'nonoverlap_membership.csv');check(len(sub)==25 and set(sub.selected.unique())<={True,False},'Nonoverlap schema');nonoverlap=set(zip(sub[sub.selected].roi_id,sub[sub.selected].patch_name));check(len(nonoverlap)==14 and set(zip(sub.roi_id,sub.patch_name))==set((k[1],k[2]) for k in expected),'Nonoverlap identities')
        sens=[]
        for label,control,cdf in [('historical_registered','e2c',hist),('fresh_three_seed_external','E2c_three_seed_metric_mean',mean)]:
            frame=pd.concat([cdf[KEYS+['model']+cols],pt[KEYS+['model']+cols]],ignore_index=True);r=E.paired_family(frame,control,list(MODELS));check(len(r)==24,'Family count '+label);pd.DataFrame([dict(family=label,**x) for x in r]).to_csv(out/('paired_tests_'+label+'.csv'),index=False);sens.extend(sensitivities(E,frame,control,expected,nonoverlap));gate(label+' paired tests',len(r))
        pd.DataFrame(sens).to_csv(out/'paired_patch_sensitivity.csv',index=False)
        bp=pd.DataFrame(pooled);ap=pd.read_csv(AB2/'pooled_metrics.csv');ap=ap[(ap.split=='test')&(ap.variant=='E2c')];check(len(ap)==3 and set(ap.seed)==set(SEEDS),'Fresh pooled identities');rows=[]
        # Include all numeric evaluator metrics shared by four baseline and three fresh pooled rows.
        for k in bp.columns.intersection(ap.columns):
            if k in ('split','model','checkpoint_epoch') or not pd.api.types.is_numeric_dtype(bp[k]) or not pd.api.types.is_numeric_dtype(ap[k]):continue
            v=ap[k].to_numpy(float);ok=np.isfinite(v).all();rows.append(dict(model='E2c_three_seed',metric=k,n_defined=int(np.isfinite(v).sum()),mean=float(v.mean()) if ok else np.nan,sd=float(v.std(ddof=1)) if ok else np.nan))
            for _,a in bp.iterrows():
                val=a[k];rows.append(dict(model=a.model,metric=k,n_defined=int(np.isfinite(val)),mean=val,sd=np.nan))
        pd.DataFrame(rows).to_csv(out/'pooled_benchmark_long.csv',index=False)
        ap.to_csv(out/'fresh_control_pooled.csv',index=False)
        effects=[]
        for model in MODELS:
            b=bp[bp.model==model].iloc[0]
            for metric,(col,higher) in E.PRIMARY.items():
                for _,a in ap.sort_values('seed').iterrows():
                    d=(a[col]-b[col]) if higher else (b[col]-a[col]);effects.append(dict(comparator=model,metric=metric,seed=int(a.seed),full=a[col],comparator_value=b[col],effect_favoring_full=d))
        ef=pd.DataFrame(effects);check(len(ef)==72,'Seed effect count');ef.to_csv(out/'fresh_vs_external_seed_effects.csv',index=False)
        ss=[]
        for (model,metric),g in ef.groupby(['comparator','metric']):
            d=g.effect_favoring_full.to_numpy(float);v=d[np.isfinite(d)];ss.append(dict(comparator=model,metric=metric,n_defined=len(v),seeds_better=int((v>0).sum()),seeds_worse=int((v<0).sum()),seeds_tied=int((v==0).sum())))
        pd.DataFrame(ss).to_csv(out/'fresh_vs_external_seed_counts.csv',index=False)
        print('\nFRESH THREE-SEED EXTERNAL FAMILY — positive effect favors E2c',flush=True)
        print(pd.read_csv(out/'paired_tests_fresh_three_seed_external.csv')[['comparator','metric','n_paired','better','mean_effect','ci_low','ci_high','p_holm']].to_string(index=False),flush=True)
        gate('Complete P3 evaluation and both separate statistical families',(4,100,16,24,24));status='P3_BASELINE_EVALUATION_COMPLETE'
    except Exception as e:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(e)));(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        for name,rows in [('pooled_metrics',pooled),('per_patch_metrics',patch),('per_roi_metrics',roi),('prediction_inventory',inventory),('gate_results',gates)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        m=dict(status=status,failed_gates=[x['gate'] for x in gates if x['status']=='FAIL'],parents={str(d/n):h for d,n,h,s in PARENTS},baseline_models=len(pooled),patch_rows=len(patch),roi_rows=len(roi),training_performed=False,model_inference_performed=False,checkpoint_selection_changed=False,P3b_complete=False,P4_P5_deferred=True,output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()});mp=out/'phase10C1_P3_completion_manifest.json';write(mp,m);print('STATUS:',status,'\nRequired failures:',m['failed_gates'],'\nBaseline models:',len(pooled),'\nPatch rows:',len(patch),'\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
    if status!='P3_BASELINE_EVALUATION_COMPLETE':raise RuntimeError(status)
if __name__=='__main__':main()
