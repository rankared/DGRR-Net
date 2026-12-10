"""P3b part 1: re-score original FDSR/DCTNet test archives, no model inference.
Freeze lineage and check historical numeric parity. Save three-seed patch effects
without assigning new Holm families; final families will be consolidated separately.
"""
from pathlib import Path
from datetime import datetime, timezone
import importlib.util, hashlib, json, shutil, sys, traceback, math
import numpy as np
import pandas as pd
import scipy
sys.dont_write_bytecode=True
TRACK=Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1')
ROOT=TRACK/'phase10_manuscript_revision_experiments'
P3=ROOT/'phase10C_baseline_evaluation/phase10C1_P3/attempt_20261207T111148652959Z'
INV=ROOT/'phase10C_baseline_evaluation/phase10C2A_P3b_source_inventory/attempt_20261207T112717259966Z'
GUIDED=TRACK/'phase9_sota_dem_optical_benchmark'
F=GUIDED/'phase9B_fdsr_dem'; D=GUIDED/'phase9C_dctnet_dem'
FE=F/'phase9B3_frozen_evaluation'; DR=D/'phase9C2C_frozen_test_evaluation/runs/phase9C2C_20260824T104452Z'
DH=D/'phase9C3_frozen_terrain_hydrology/runs/phase9C3_20260824T111848Z'
PARENTS=[(P3/'phase10C1_P3_completion_manifest.json','16538392a4e34a32a38537f2497865a7de9a21356b9714546f8e20e9ae2994e2','P3_BASELINE_EVALUATION_COMPLETE'),(INV/'phase10C2A_P3b_inventory_manifest.json','b8ec006d6c45e0653ae8b6d5d95aee90dea2f16d390662b1933c99ab049b34bf','P3B_SOURCE_INVENTORY_COMPLETE_PENDING_REVIEW')]
SOURCES={
 F/'metrics/phase9B2_fdsr_per_patch_elevation_metrics_v3.csv':'011c910a193de3b1791e9d8ab4b5afcefbc86964cb82d938bd50789635d27865',
 FE/'reports/phase9B3_step2C_adapter_inventory.csv':'64c509a9b7786747ca149b43177a0f406df5e83428b2dfe6c8f04c19b3ab51b7',
 FE/'reports/phase9B3_step2C_test_only_adapter_manifest.json':'04bcb35f0fb067096f70262dc17dcbb58dd9b7250e9b082bf66855b71cfa4d48',
 FE/'runs/step3A_20260821T120328Z/metrics/phase9B3_fdsr_test_pooled_hydrological_metrics.json':'78ddfe09af5e8c7254429fdec664b5f01d72189ee1d97f64eb2a0234283a6d20',
 FE/'runs/step4D_20260821T124703Z/metrics/phase9B3_fdsr_test_pooled_terrain_metrics.json':'aaf66517c7b4385c5975253384bcd4b98850597e2c08347082d357993b2abe3c',
 DR/'reports/phase9C2C_frozen_test_evaluation_report.json':'2b3604de1dd6c32d0b12a48f342bff1cff1e39bde57a19de4f51aac8422a8d42',
 DR/'tables/phase9C2C_prediction_inventory.csv':'aa330f99186c5ffb4142f1e911d3d2fcf81c8fbbf29c58b04573ac03d316ef8b',
 DR/'tables/phase9C2C_dctnet_test_per_patch_elevation_metrics.csv':'22f90a1f6b09ace0e7a1020c32b9e985601a419d5772a8fd894f5c71650f1664',
 DH/'metrics/phase9C3_dctnet_test_pooled_hydrology_metrics.json':'870efb8b94043297fefba6404b9f277193690d81a12e7fe31d72c74c9a1563df',
 DH/'metrics/phase9C3_dctnet_test_pooled_terrain_metrics.json':'83688c6594701bd45383c94aeb87e9909e08b4dd46578ce29f2f617083412c28',
 TRACK/'phase7_hydrological_terrain_evaluation/baselines/phase7F_existing_protocolA/phase7_report/b4b_reproduction_summary.json':'4e18e8563bf03c810a906f86e8193b81c462378ed7faa3d8b5ff7ac1638c562a'}
MODELS={'fdsr_dem':(37,'d0319cd1ee80be138183d40cf0245029871ed5b87bc0e4f33358cd5d75b90d80'), 'dctnet_dem':(4,'7088d5c57bc928fa23b61a5274ea0782e98310193fbe477a7ca0e0f51c8511af')}
KEYS=['split','roi_id','patch_name']
def check(b,m):
    if not b:raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def verify(p,h,s):
    check(sha(p)==h,'Manifest hash: '+str(p));m=read(p);check(m['status']==s and not m['failed_gates'],'Manifest status '+str(p));check(bool(m['output_sha256']),'Empty registry')
    for n,v in m['output_sha256'].items():
        q=(p.parent/n).resolve();check(q.is_relative_to(p.parent.resolve()) and sha(q)==v,'Output hash '+str(q))
    return m
def close(a,b):return math.isclose(float(a),float(b),abs_tol=1e-6,rel_tol=1e-6)
def patch_identity(df,expected):
    q=df.set_index(KEYS).sort_index();check(q.index.is_unique and q.index.equals(expected),'Patch identity mismatch');return q

def main():
    out=ROOT/'phase10C_baseline_evaluation/phase10C2B_P3b_guided_baselines'/('attempt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,out/'executed_evaluation.py')
    gates=[];pool=[];patch=[];roi=[];inventory=[];parity=[];status='P3B_GUIDED_BASELINES_BLOCKED'
    def gate(n,d):gates.append(dict(gate=n,status='PASS',detail=str(d)));print('[PASS]',n,':',d,flush=True)
    def compare(model,scope,metric,a,b):
        ok=close(a,b);parity.append(dict(model=model,scope=scope,metric=metric,observed=float(a),historical=float(b),absolute_delta=abs(float(a)-float(b)),passed=ok));check(ok,'Historical metric mismatch '+str(parity[-1]))
    try:
        p3,im=[verify(*p) for p in PARENTS];check(sha(INV/'P3b_source_review_bundle.zip')=='f9df022bb42f1597320d901b9beb389c6f4aaebcf87e003c48701e03f681f5ff','Review ZIP hash');gate('P3 and source-inventory registries',2)
        for p,h in SOURCES.items():check(sha(p)==h,'Historical source hash '+str(p))
        gate('Historical provenance files',len(SOURCES))
        # Reuse the executed, hash-registered P3 helper and evaluator, never reimplement them.
        P=load('p3_helpers',P3/'executed_evaluation.py');fm,am,bm,ab=[P.verify(*p) for p in P.PARENTS];check(fm['output_sha256']['unified_evaluator.py']==am['output_sha256']['unified_evaluator.py'],'Evaluator lineage')
        rt=P.read(P.FREEZE/'execution_contract.json')['runtime'];check((np.__version__,pd.__version__,scipy.__version__)==(rt['numpy'],rt['pandas'],rt['scipy']),'CPU runtime mismatch');E=load('unified_evaluator',P.FREEZE/'unified_evaluator.py');P.synthetic(E);gate('Frozen evaluator and numerical runtime',24)
        contract=P.read(P.FREEZE/'execution_contract.json');sp=Path(contract['common']['split']);check(sha(sp)==contract['common']['split_sha256'],'Split hash');df=pd.read_csv(sp);df=df[df.split=='test'].copy();expected=df.set_index(KEYS).sort_index().index;check(len(expected)==25 and expected.is_unique,'Test membership');df=df.set_index('patch_name');check(df.index.is_unique,'Patch names unique')
        candidates=pd.read_csv(INV/'prediction_candidates.csv');check(candidates.path.is_unique,'Inventory duplicate path');cand=candidates.set_index('path')
        fmanifest=read(FE/'reports/phase9B3_step2C_test_only_adapter_manifest.json');dmanifest=read(DR/'reports/phase9C2C_frozen_test_evaluation_report.json');check(fmanifest['status']=='COMPLETED_PASSED' and all(fmanifest['hard_gates'].values()) and dmanifest['status']=='COMPLETED_FROZEN_TEST_ELEVATION_EVALUATION','Historical provenance status')
        check(fmanifest['fdsr_frozen_run']['best_checkpoint_sha256']==MODELS['fdsr_dem'][1] and fmanifest['fdsr_frozen_run']['checkpoint_epoch']==37 and dmanifest['immutable_inputs']['best_checkpoint_sha256']==MODELS['dctnet_dem'][1] and dmanifest['immutable_inputs']['best_checkpoint_epoch']==4,'Checkpoint lineage')
        fi=pd.read_csv(FE/'reports/phase9B3_step2C_adapter_inventory.csv');di=pd.read_csv(DR/'tables/phase9C2C_prediction_inventory.csv');di=di[di.split=='test'];check(len(fi)==len(di)==25 and fi.filename.is_unique and di.source_patch_file.is_unique,'Original inventory counts')
        fe=pd.read_csv(F/'metrics/phase9B2_fdsr_per_patch_elevation_metrics_v3.csv');fe=fe[fe.split=='test'];de=pd.read_csv(DR/'tables/phase9C2C_dctnet_test_per_patch_elevation_metrics.csv');check(len(fe)==len(de)==25 and fe.source_patch_file.is_unique and de.source_patch_file.is_unique,'Historical elevation table counts');fe=fe.set_index('source_patch_file');de=de.set_index('source_patch_file')
        source={m:{} for m in MODELS}
        for a in fi.itertuples():
            p=Path(a.canonical_source_path);q=Path(a.adapter_path);check(p.parent==F/'predictions/test' and p.name==a.filename and p.name in df.index and q.name==p.name,'FDSR original path');check(bool(a.byte_identical) and sha(p)==sha(q)==a.canonical_sha256==a.adapter_sha256,'FDSR byte-copy parity');check(cand.loc[str(p),'sha256']==a.canonical_sha256 and cand.loc[str(q),'sha256']==a.canonical_sha256,'FDSR inventory hash');source['fdsr_dem'][p.name]=(p,a.canonical_sha256)
        for a in di.itertuples():
            p=Path(a.prediction_archive);n=Path(a.source_patch_file).name;check(p.parent==DR/'predictions/test' and n in df.index and str(df.loc[n,'patch_file'])==a.source_patch_file and int(a.checkpoint_epoch)==4,'DCTNet source identity');check(sha(p)==a.prediction_archive_sha256==cand.loc[str(p),'sha256'],'DCTNet original archive hash');source['dctnet_dem'][n]=(p,a.prediction_archive_sha256)
        check(all(set(x)==set(df.index) for x in source.values()),'Original archive coverage');gate('50 canonical archives and 25 FDSR adapter byte copies',75)
        write(out/'evaluation_contract.json',dict(control='three separately scored E2c seeds; arithmetic mean per patch, all three finite required',seeds=[42,123,2026],comparators=['srtm',*MODELS],metrics=list(E.PRIMARY),statistics='raw paired Wilcoxon, rank-biserial and ROI-stratified bootstrap CI; no new Holm family assigned in this substep',P4='deferred',P5='deferred',historical_parity_abs_tol=1e-6,historical_parity_rel_tol=1e-6,training=False,inference=False))
        anchors=pd.read_csv(P.ANCHOR/'archive_inventory.csv');check(len(anchors)==25 and anchors.patch_name.is_unique and set(anchors.patch_name)==set(df.index),'Anchor coverage');contexts={};bases={}
        for a in anchors.itertuples():
            p=Path(a.path);r=df.loc[a.patch_name];k=('test',r.roi_id,a.patch_name);check(sha(p)==a.sha256,'Reference archive hash')
            with np.load(p,allow_pickle=False) as z:
                check(str(z['source_patch_file'].item())==str(r.patch_file) and str(z['roi_id'].item())==str(r.roi_id) and int(z['checkpoint_epoch'].item())==63,'Reference archive identity');m=P.mask_of(z,'valid_mask');contexts[k]=E.reference_context(P.dem_of(z,'reference_dem',m),m);bases[k]=P.dem_of(z,'srtm_bc',m).copy()
        check(sum(int(c['mask'].sum()) for c in contexts.values())==P.SUPPORT['elevation_pixels'] and sum(int(c['terrain']['support_mask'].sum()) for c in contexts.values())==P.SUPPORT['terrain_valid_cells'] and sum(int(c['aspect'].sum()) for c in contexts.values())==P.SUPPORT['aspect_count'] and sum(int(c['hydro_mask'].sum()) for c in contexts.values())==P.SUPPORT['hydrology_pixels'],'Reference supports');gate('Common reference support',P.SUPPORT)
        for model,(epoch,ck) in MODELS.items():
            store=E.empty();regions={};local=[]
            for k in expected:
                n=k[2];p,h=source[model][n];r=df.loc[n];c=contexts[k];check(sha(p)==h,'Archive changed')
                with np.load(p,allow_pickle=False) as z:
                    check(str(z['source_patch_file'].item())==str(r.patch_file) and str(z['roi_id'].item())==k[1] and str(z['split'].item())=='test' and int(z['checkpoint_epoch'].item())==epoch and str(z['checkpoint_sha256'].item())==ck,'Prediction identity '+str(p));m=P.mask_of(z,'valid_mask');check(np.array_equal(m,c['mask']) and np.array_equal(P.dem_of(z,'reference_dem',m)[m],c['ref'][m]) and np.array_equal(P.dem_of(z,'srtm_bc',m)[m],bases[k][m]),'Common arrays '+str(p));pred=P.dem_of(z,'pred_dem',m);ps,ph=E.patch_store(pred,c,return_metrics=True)
                q=E.summary(ps);q.update(ph);old=(fe if model=='fdsr_dem' else de).loc[str(r.patch_file)];check(int(old.valid_pixels)==q['elevation_pixels'] and str(old.roi_id)==k[1],'Historical patch support');cols=('mae','rmse','bias') if model=='fdsr_dem' else ('dctnet_MAE','dctnet_RMSE','dctnet_Bias')
                for a,b in zip(('mae','rmse','bias'),cols):compare(model,n,'elevation_'+a,q['elevation_'+a],old[b])
                local.append(dict(zip(KEYS,k),model=model,checkpoint_epoch=epoch,**q));E.merge(store,ps);E.merge(regions.setdefault(k[1],E.empty()),ps);inventory.append(dict(zip(KEYS,k),model=model,path=str(p),sha256=h,checkpoint_epoch=epoch,checkpoint_sha256=ck))
            q=E.summary(store);check(all(q[k]==v for k,v in P.SUPPORT.items()),'Pooled support');short='fdsr' if model=='fdsr_dem' else 'dctnet';t=read(FE/'runs/step4D_20260821T124703Z/metrics/phase9B3_fdsr_test_pooled_terrain_metrics.json' if short=='fdsr' else DH/'metrics/phase9C3_dctnet_test_pooled_terrain_metrics.json')[short];hy=read(FE/'runs/step3A_20260821T120328Z/metrics/phase9B3_fdsr_test_pooled_hydrological_metrics.json' if short=='fdsr' else DH/'metrics/phase9C3_dctnet_test_pooled_hydrology_metrics.json')[short]
            for metric in ('slope_deg_rmse','slope_deg_mae','laplacian_m_per_m2_rmse','mean_curvature_per_m_rmse'):compare(model,'pooled',metric,q[metric],t[metric])
            for metric in ('stream_500m2_tol2_f1','stream_1000m2_tol2_f1','stream_2000m2_tol2_f1','log10_flow_accumulation_rmse','d8_direction_agreement'):compare(model,'pooled',metric,q[metric],hy[metric])
            if short=='fdsr':
                olds=dict(mae=fe.abs_sum.sum()/fe.valid_pixels.sum(),rmse=math.sqrt(fe.squared_sum.sum()/fe.valid_pixels.sum()),bias=fe.signed_sum.sum()/fe.valid_pixels.sum())
            else:olds={k:dmanifest['test_elevation']['DCTNet'][v] for k,v in [('mae','MAE'),('rmse','RMSE'),('bias','Bias')]}
            for a,b in olds.items():compare(model,'pooled','elevation_'+a,q['elevation_'+a],b)
            pool.append(dict(split='test',model=model,checkpoint_epoch=epoch,**q));patch.extend(local);roi.extend(dict(split='test',model=model,roi_id=r,checkpoint_epoch=epoch,**E.summary(s)) for r,s in sorted(regions.items()));gate(model,{k:q[k] for k in ('elevation_mae','slope_deg_rmse','laplacian_m_per_m2_rmse','stream_1000m2_tol2_f1','d8_direction_agreement')});del store,regions,ps
        pt=pd.DataFrame(patch);check(len(pt)==50 and len(pool)==2 and len(roi)==8,'Complete guided baseline rows');fresh=pd.read_csv(P.AB2/'per_patch_metrics.csv');fresh=fresh[(fresh.split=='test')&(fresh.variant=='E2c')];cols=[v[0] for v in E.PRIMARY.values()];a=patch_identity(P.seed_mean_patch(fresh,expected,cols),expected);srtm=pd.read_csv(P.AB2/'per_patch_metrics.csv');srtm=srtm[(srtm.split=='test')&(srtm.model=='srtm')];bframes={'srtm':patch_identity(srtm,expected)};bframes.update({m:patch_identity(pt[pt.model==m],expected) for m in MODELS});effects=[];tests=[]
        for model,b in bframes.items():
            for metric,(col,higher) in E.PRIMARY.items():
                d=(a[col]-b[col]) if higher else (b[col]-a[col]);effects.extend(dict(zip(KEYS,k),comparator=model,metric=metric,control_metric=a.loc[k,col],comparator_metric=b.loc[k,col],effect_favoring_full=v) for k,v in d.items());tests.append(dict(comparator=model,metric=metric,**E.paired_effect(a[col],b[col],expected.get_level_values('roi_id'),higher)))
        check(len(tests)==18 and len(effects)==450,'Effect coverage');pd.DataFrame(tests).to_csv(out/'paired_effects_raw_pending_holm.csv',index=False);pd.DataFrame(effects).to_csv(out/'paired_patch_differences.csv',index=False)
        b4b=read(next(p for p in SOURCES if p.name=='b4b_reproduction_summary.json'));bp=Path(b4b['predictions_directory']);bfiles=list(bp.rglob('*.npz')) if bp.is_dir() else [];write(out/'remaining_source_status.json',dict(b4b_expected_prediction_directory=str(bp),b4b_npz_count=len(bfiles),b4b_prediction_candidates=[str(p) for p in sorted(bfiles)],diagnostic_zip_recovered=False,holm_families_pending=True));gate('Guided evaluation complete; raw paired effects saved',18);print('B4b original prediction directory:',bp,'NPZ count:',len(bfiles),flush=True);status='P3B_GUIDED_BASELINES_COMPLETE_PENDING_CONSOLIDATION'
    except Exception as e:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(e)));(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        for n,r in [('pooled_metrics',pool),('per_patch_metrics',patch),('per_roi_metrics',roi),('prediction_inventory',inventory),('historical_metric_parity',parity),('gate_results',gates)]:pd.DataFrame(r).to_csv(out/(n+'.csv'),index=False)
        m=dict(status=status,failed_gates=[r['gate'] for r in gates if r['status']=='FAIL'],parents={str(p):h for p,h,s in PARENTS},historical_sources={str(p):h for p,h in SOURCES.items()},baseline_models=len(pool),patch_rows=len(patch),roi_rows=len(roi),training_performed=False,model_inference_performed=False,checkpoint_selection_changed=False,P3b_complete=False,holm_consolidation_pending=True,P4_P5_deferred=True,output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()});mp=out/'phase10C2B_P3b_guided_manifest.json';write(mp,m);print('STATUS:',status,'\nRequired failures:',m['failed_gates'],'\nBaseline models:',len(pool),'\nPatch rows:',len(patch),'\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
    if status!='P3B_GUIDED_BASELINES_COMPLETE_PENDING_CONSOLIDATION':raise RuntimeError(status)
if __name__=='__main__':main()
