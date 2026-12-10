"""Phase-10AB.2: score frozen prediction archives, no model inference/training.
P1/P2 descriptive matched-seed evaluation; P3 inferential family remains separate.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, math, sys, traceback, shutil, importlib.util
import numpy as np
import pandas as pd
import scipy
sys.dont_write_bytecode=True
ROOT=Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1/phase10_manuscript_revision_experiments')
PRE=ROOT/'phase10_0_preflight'
FREEZE=PRE/'phase10_0C3A/attempt_20261206T143325920972Z'
COHORT=PRE/'phase10_0C3B/attempt_20261207T045732889666Z'
INF=ROOT/'phase10G_consolidated_analysis/phase10AB1_frozen_inference/attempt_20261207T051528272074Z'
ANCHOR=PRE/'phase10_0C2C1/attempt_20261206T124539978328Z'
FREEZE_SHA='cf60f3bc23b4f42380f20b1ed8cbd167a0b006109f0d32464d6f7967565b4c2d'
COHORT_SHA='ed9aa464726f023f2d8f1584e7b312447f3c1b137958d1cedd35ee075ee127e3'
INF_SHA='20b142b71ec38fd5f939e358a25869cbfe077b75d3d7b20e77e51032aaaafa40'
ANCHOR_SHA='dc18ac5b2f27c5d2ea79d54fa284a95020d3858c9715dbeeda3faeda2268fbfd'
VARIANTS=('E2c','no_optical','no_derivatives','E2a','E2b'); SEEDS=(42,123,2026)
SUPPORT={'val':(27,1764644,1737134,1499731),'test':(25,1627964,1602514,1441158)}
# Archive-derived float64 metrics vs legacy GPU float32 reductions, not equivalence tests.
ATOL=1e-6; RTOL=1e-6
METRICS={'elevation_mae':False,'elevation_rmse':False,'elevation_bias':None,'slope_deg_mae':False,'slope_deg_rmse':False,'laplacian_m_per_m2_rmse':False,'mean_curvature_per_m_rmse':False,'slope_std_error_deg':False,'stream_1000m2_tol2_f1':True,'log10_flow_accumulation_rmse':False,'d8_direction_agreement':True,'aspect_circular_mae_deg':False}
# Only keys confirmed in frozen evaluator summaries are used; fail on any absent key.
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def write(p,x):Path(p).write_text(json.dumps(clean(x),indent=2,sort_keys=True,allow_nan=False)+'\n')
def verify(p,h,status):
    check(sha(p)==h,str(p)+' hash');m=read(p);check(m['status']==status and not m['failed_gates'],str(p)+' status')
    reg=m['output_sha256'];check(bool(reg),'Empty registry')
    for k,v in reg.items():
        q=(p.parent/k).resolve();check(q.is_relative_to(p.parent.resolve()) and sha(q)==v,'Output mismatch: '+k)
    return m
def close(a,b):return math.isclose(float(a),float(b),rel_tol=RTOL,abs_tol=ATOL)
def finite_summary(x):
    a=np.asarray(x,dtype=float);a=a[np.isfinite(a)]
    return dict(n_defined=len(a),mean=float(a.mean()) if len(a) else np.nan,sd=float(a.std(ddof=1)) if len(a)>1 else np.nan)
def comparisons(pooled,patch,nonoverlap):
    # Full cohort, no selection using test. No seed-wise or patch-wise p-values in P1/P2.
    agg=[];delta=[];sensitivity=[];decisions={}
    for split in ('val','test'):
        for variant in VARIANTS:
            a=pooled[(pooled.split==split)&(pooled.variant==variant)].set_index('seed').loc[list(SEEDS)]
            for k in METRICS:
                agg.append(dict(split=split,variant=variant,metric=k,**finite_summary(a[k])))
        for variant in VARIANTS[1:]:
            a=pooled[(pooled.split==split)&(pooled.variant=='E2c')].set_index('seed').loc[list(SEEDS)]
            b=pooled[(pooled.split==split)&(pooled.variant==variant)].set_index('seed').loc[list(SEEDS)]
            for k,higher in METRICS.items():
                if higher is None:continue
                d=a[k]-b[k] if higher else b[k]-a[k]
                for seed in SEEDS:delta.append(dict(split=split,comparator=variant,metric=k,seed=seed,full=a.loc[seed,k],comparator_value=b.loc[seed,k],effect_favoring_full=d.loc[seed]))
                if split=='val' and variant in ('no_optical','no_derivatives') and k in ('elevation_mae','stream_1000m2_tol2_f1'):
                    decisions.setdefault(variant,{})[k]=dict(effects=d.tolist(),all_three_strictly_favor_full=bool(np.isfinite(d).all() and (d>0).all()),decision='SUPPORTED' if np.isfinite(d).all() and (d>0).all() else 'INCONCLUSIVE_UNDER_REGISTERED_RULE')
            if split!='test':continue
            for seed in SEEDS:
                pa=patch[(patch.split=='test')&(patch.variant=='E2c')&(patch.seed==seed)].set_index(['roi_id','patch_name']).sort_index()
                pb=patch[(patch.split=='test')&(patch.variant==variant)&(patch.seed==seed)].set_index(['roi_id','patch_name']).sort_index()
                check(pa.index.equals(pb.index),'Paired identity')
                for k,higher in METRICS.items():
                    if higher is None:continue
                    d=pa[k]-pb[k] if higher else pb[k]-pa[k]
                    for scope,idx in [('all_25',d.index),('nonoverlap_14',[i for i in d.index if i in nonoverlap])]+[(r,[i for i in d.index if i[0]==r]) for r in sorted(set(d.index.get_level_values(0)))]:
                        v=d.loc[idx].to_numpy(float);n=len(v);v=v[np.isfinite(v)]
                        sensitivity.append(dict(comparator=variant,seed=seed,metric=k,scope=scope,n_total=n,n_defined=len(v),mean_patch_effect=float(v.mean()) if len(v) else np.nan,better=int((v>0).sum()),worse=int((v<0).sum()),ties=int((v==0).sum())))
    return agg,delta,sensitivity,decisions

def main():
    out=ROOT/'phase10G_consolidated_analysis'/'phase10AB2_unified_evaluation'/('attempt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/'executed_evaluation.py');gates=[];pooled=[];patch=[];roi=[];status='P1_P2_UNIFIED_EVALUATION_BLOCKED'
    def gate(n,d):gates.append(dict(gate=n,status='PASS',detail=str(d)));print('[PASS]',n,':',d,flush=True)
    try:
        fm=verify(FREEZE/'phase10_0C3A_execution_manifest.json',FREEZE_SHA,'P1_P2_TRAINING_CONTRACT_FROZEN')
        cm=verify(COHORT/'phase10_0C3B_cohort_manifest.json',COHORT_SHA,'P1_P2_COHORT_FROZEN_VALIDATION_ONLY')
        im=verify(INF/'phase10AB1_inference_manifest.json',INF_SHA,'P1_P2_FROZEN_INFERENCE_COMPLETE')
        am=verify(ANCHOR/'phase10_0C2C1_evaluator_manifest.json',ANCHOR_SHA,'UNIFIED_EVALUATOR_ANCHOR_PASS_PENDING_RECONCILIATION')
        check(cm['freeze_manifest_sha256']==FREEZE_SHA and cm['verified_runs']==15 and im['freeze_manifest_sha256']==FREEZE_SHA and im['cohort_sha256']==COHORT_SHA and im['predictions']==780 and im['completed_model_splits']==30 and im['test_access_started'] and not im['training_performed'] and not im['checkpoint_selection_changed'],'Parent scope')
        check(fm['output_sha256']['unified_evaluator.py']==am['output_sha256']['unified_evaluator.py'],'Evaluator identity')
        tg=read(INF/'test_inference_gate.json');check(tg['status']=='AUTHORIZED_AFTER_ALL_VALIDATION_REPLAYS' and tg['cohort_sha256']==COHORT_SHA and tg['inference_contract_sha256']==sha(INF/'inference_contract.json') and len(tg['validation_replays'])==15 and tg['architecture_selection_unchanged'],'Test inference gate')
        gate('Immutable parent manifests and all registered outputs',len(im['output_sha256']))
        contract=read(FREEZE/'execution_contract.json');runtime=contract['runtime'];check(np.__version__==runtime['numpy'] and pd.__version__==runtime['pandas'] and scipy.__version__==runtime['scipy'],'CPU numerical runtime mismatch')
        gate('CPU numerical runtime',dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
        spec=importlib.util.spec_from_file_location('unified_evaluator',FREEZE/'unified_evaluator.py');E=importlib.util.module_from_spec(spec);spec.loader.exec_module(E)
        # Same frozen definitions, including stream undefined convention.
        E.H['run_synthetic_tests']();y,x=np.indices((32,32));r=(x+2*y).astype(np.float32);c=E.reference_context(r,np.ones(r.shape,bool));q=E.summary(E.patch_store(r+2,c));check(q['elevation_mae']==2 and q['slope_deg_rmse']==0 and q['laplacian_m_per_m2_rmse']==0,'Synthetic evaluator parity');check(set(METRICS)<=set(q),'Metric schema mismatch '+str(set(METRICS)-set(q)));gate('Frozen evaluator synthetic and metric schema',len(METRICS))
        design=read(FREEZE/'experimental_design.json');check(design['P1']['seeds']==list(SEEDS) and design['P2']['seeds']==list(SEEDS),'Seed registry')
        decision=read(COHORT/'validation_decision.json');check(decision['P2']['selected_variant']=='E2c','Architecture selection')
        sealed={s['run_id']:s for s in read(COHORT/'sealed_checkpoints.json')};check(set(sealed)=={f'{v}_seed{s}' for v in VARIANTS for s in SEEDS},'Sealed cohort')
        sp=Path(contract['common']['split']);check(sha(sp)==contract['common']['split_sha256'],'Split hash');df=pd.read_csv(sp);df=df[df.split.isin(['val','test'])]
        inv=pd.read_csv(INF/'prediction_inventory.csv');old=pd.read_csv(INF/'legacy_metrics_per_run.csv');check(len(inv)==780 and not inv.duplicated(['model_id','split','roi_id','patch_name']).any() and inv.path.is_unique and len(old)==30 and not old.duplicated(['run_id','split']).any(),'Archive inventory identity')
        check(set(inv.model_id)==set(sealed) and set(inv.split)=={'val','test'} and {k:v for k,v in im['output_sha256'].items() if k.startswith('predictions/')}==dict(zip(inv.path,inv.sha256)),'Registered archives')
        sub=pd.read_csv(FREEZE/'nonoverlap_membership.csv');check(len(sub)==25 and set(sub.selected.unique())<={True,False},'Nonoverlap schema');nonoverlap=set(zip(sub[sub.selected].roi_id,sub[sub.selected].patch_name));check(len(nonoverlap)==14 and set(zip(sub.roi_id,sub.patch_name))==set(zip(df[df.split=='test'].roi_id,df[df.split=='test'].patch_name)),'Nonoverlap membership')
        write(out/'evaluation_contract.json',dict(inference_sha256=INF_SHA,cohort_sha256=COHORT_SHA,evaluator_sha256=fm['output_sha256']['unified_evaluator.py'],selection=decision,scope='all 15 fresh runs, both splits, SRTM anchor once per split; P1/P2 descriptive only',metrics=METRICS,elevation_replay_atol=ATOL,elevation_replay_rtol=RTOL,stream_undefined='preserve NaN; all three finite strict improvements required',aspect='supplemental only; historical flat-cell caveat',hydrology='patch-internal 8-pixel crop after erosion',test_nonoverlap_count=14))
        for split in ('val','test'):
            expected=df[df.split==split].set_index(['roi_id','patch_name']).sort_index();n,el,terr,asp=SUPPORT[split];check(len(expected)==n,'Split count')
            # Build each reference context only once per split; shared archive fields must be exact.
            contexts={};bases={}
            for rid in ['E2c_seed42']:
                group=inv[(inv.model_id==rid)&(inv.split==split)].set_index(['roi_id','patch_name']).sort_index();check(group.index.equals(expected.index),'Anchor identities')
                for k,a in group.iterrows():
                    with np.load(INF/a.path,allow_pickle=False) as z:
                        contexts[k]=E.reference_context(z['reference_dem'],z['valid_mask']);bases[k]=z['srtm_bc'].copy()
            hs=sum(int(c['hydro_mask'].sum()) for c in contexts.values());check(sum(int(c['mask'].sum()) for c in contexts.values())==el and sum(int(c['terrain']['support_mask'].sum()) for c in contexts.values())==terr and sum(int(c['aspect'].sum()) for c in contexts.values())==asp and (split!='test' or hs==1438170),'Reference support');gate(split+' reference support',(n,el,terr,asp,hs))
            for rid in ['srtm']+list(sealed):
                s=sealed.get(rid);meta=dict(split=split,model=rid,variant=s['variant'] if s else 'srtm',seed=s['seed'] if s else -1,best_epoch=s['best_epoch'] if s else -1)
                group=inv[(inv.model_id==(rid if s else 'E2c_seed42'))&(inv.split==split)].set_index(['roi_id','patch_name']).sort_index();check(group.index.equals(expected.index),'Archive group membership '+rid)
                store=E.empty();regions={};local=[]
                for k,a in group.iterrows():
                    rr=expected.loc[k];c=contexts[k];base=bases[k]
                    check(str(a.source_patch_file)==str(rr.patch_file) and int(a.valid_pixels)==int(c['mask'].sum()),'Inventory identity '+str(k))
                    with np.load(INF/a.path,allow_pickle=False) as z:
                        # Identity fields must agree with sealed record and inventory, even on anchor path.
                        ss=sealed[rid if s else 'E2c_seed42']
                        for name,value in dict(model_id=ss['run_id'],variant=ss['variant'],seed=ss['seed'],split=split,roi_id=k[0],patch_name=k[1],source_patch_file=str(rr.patch_file),checkpoint_epoch=ss['best_epoch'],checkpoint_sha256=ss['best_model_sha256']).items():check(z[name].item()==value and a[name]==value if name not in ('roi_id','patch_name') else z[name].item()==value,'Archive metadata '+name)
                        check(np.array_equal(z['reference_dem'],c['ref']) and np.array_equal(z['valid_mask'],c['mask']) and np.array_equal(z['srtm_bc'],base),'Reference/base/mask mismatch '+str(k))
                        pred=z['pred_dem'] if s else base
                        ps,ph=E.patch_store(pred,c,return_metrics=True)
                    p=E.summary(ps);p.update(ph);local.append(dict(**meta,roi_id=k[0],patch_name=k[1],**p));E.merge(store,ps);E.merge(regions.setdefault(k[0],E.empty()),ps)
                p=E.summary(store);check(tuple(p[k] for k in ('patches','elevation_pixels','terrain_valid_cells','aspect_count','hydrology_pixels'))==(n,el,terr,asp,hs),'Pooled support '+rid)
                if s:
                    o=old[(old.run_id==rid)&(old.split==split)].iloc[0];check(int(o.valid_pixels)==el and all(close(p[a],o[b]) for a,b in [('elevation_mae','mae'),('elevation_rmse','rmse'),('elevation_bias','bias')]),'Elevation replay '+rid)
                    p['legacy_slope_mae']=float(o.slope_mae)
                elif split=='test':
                    a=read(ANCHOR/'pooled_metrics.json')['srtm'];check(all((v is None and not np.isfinite(p[k])) or (v is not None and close(p[k],v)) for k,v in a.items()),'Historical SRTM anchor replay')
                pooled.append(dict(**meta,**p));patch.extend(local);roi.extend(dict(**meta,roi_id=k,**E.summary(st)) for k,st in sorted(regions.items()))
                # Save incremental group evidence, but never authorize a partial cohort.
                groupdir=out/'groups'/split/rid;groupdir.mkdir(parents=True,exist_ok=False);write(groupdir/'pooled.json',pooled[-1]);pd.DataFrame(local).to_csv(groupdir/'patch.csv',index=False);pd.DataFrame([r for r in roi if r['split']==split and r['model']==rid]).to_csv(groupdir/'roi.csv',index=False)
                gate(split+' '+rid,{k:p[k] for k in ('elevation_mae','slope_deg_rmse','stream_1000m2_tol2_f1','d8_direction_agreement')});del store,regions,ps
            del contexts,bases
        pp=pd.DataFrame(pooled);pt=pd.DataFrame(patch);check(len(pp)==32 and len(pt)==832 and len(roi)==128,'Evaluation coverage')
        agg,delta,sensitivity,decisions=comparisons(pp,pt,nonoverlap)
        check(all(decisions[v]['elevation_mae']['all_three_strictly_favor_full'] for v in ('no_optical','no_derivatives')),'Registered validation decision replay')
        for name,rows in [('seed_summary',agg),('matched_seed_differences',delta),('test_patch_sensitivity',sensitivity)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        write(out/'validation_decision.json',dict(P1=decisions,P2=decision['P2'],test_selection_changed=False,statistical_significance_claimed=False));print(json.dumps(clean(decisions),indent=2),flush=True)
        gate('Complete cohort and SRTM evaluation',(len(pp),len(pt),len(roi)));status='P1_P2_UNIFIED_EVALUATION_COMPLETE'
    except Exception as e:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(e)));(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        for name,rows in [('pooled_metrics',pooled),('per_patch_metrics',patch),('per_roi_metrics',roi),('gate_results',gates)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        m=dict(status=status,failed_gates=[g['gate'] for g in gates if g['status']=='FAIL'],inference_sha256=INF_SHA,cohort_sha256=COHORT_SHA,model_split_rows=len(pooled),patch_rows=len(patch),roi_rows=len(roi),training_performed=False,model_inference_performed=False,checkpoint_selection_changed=False,output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()});mp=out/'phase10AB2_evaluation_manifest.json';write(mp,m);print('STATUS:',status,'\nRequired failures:',m['failed_gates'],'\nModel/split rows:',len(pooled),'\nPatch rows:',len(patch),'\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
    if status!='P1_P2_UNIFIED_EVALUATION_COMPLETE':raise RuntimeError(status)
if __name__=='__main__':main()
