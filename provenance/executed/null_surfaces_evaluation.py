"""P3b new null diagnostic protocol; NOT historical Gaussian reproduction.
All six deterministic surfaces scored on common test support. No training,
model inference, validation-based width selection or calibration changes.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, shutil, sys, traceback, importlib.util
import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import gaussian_filter
sys.dont_write_bytecode=True
ROOT=Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1/phase10_manuscript_revision_experiments')
C=ROOT/'phase10C_baseline_evaluation'
P3=C/'phase10C1_P3/attempt_20261207T111148652959Z'
PARENTS=[
(P3,'phase10C1_P3_completion_manifest.json','16538392a4e34a32a38537f2497865a7de9a21356b9714546f8e20e9ae2994e2','P3_BASELINE_EVALUATION_COMPLETE'),
(C/'phase10C2A_P3b_source_inventory/attempt_20261207T112717259966Z','phase10C2A_P3b_inventory_manifest.json','b8ec006d6c45e0653ae8b6d5d95aee90dea2f16d390662b1933c99ab049b34bf','P3B_SOURCE_INVENTORY_COMPLETE_PENDING_REVIEW'),
(C/'phase10C2B_P3b_guided_baselines/attempt_20261207T120056296924Z','phase10C2B_P3b_guided_manifest.json','638c1f0dd11f362d92f6fa1e53eb3922adfebb85ed29f9585bfc33d73ea4c334','P3B_GUIDED_BASELINES_COMPLETE_PENDING_CONSOLIDATION'),
(C/'phase10C2C_R1_P3b_shallow_baseline/attempt_20261207T121514810584Z','phase10C2C_P3b_shallow_manifest.json','ce2137896f49d2d9397d7ca783ed2c0360661aa71880f5379414db77173edeb7','P3B_SHALLOW_BASELINE_COMPLETE_PENDING_CONSOLIDATION')]
MODELS={'flat_patch_mean':None, **{f'gaussian_sigma_{s}m':s for s in (2,4,8,16,32)}}
KEYS=['split','roi_id','patch_name']
EXTRA={'stream_f1_tol2_500m2':('stream_500m2_tol2_f1',True),'stream_f1_tol2_2000m2':('stream_2000m2_tol2_f1',True),'sink_recall_0p1m':('sink_0p1m_pixel_recall',True),'sink_precision_0p1m':('sink_0p1m_pixel_precision',True),'sink_depth_mae_reference_0p1m':('sink_0p1m_depth_mae_reference_support_m',False)}

def check(b,m):
    if not b: raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def verify(d,n,h,s):
    p=d/n;check(sha(p)==h,'Manifest hash '+str(p));m=json.loads(p.read_text());check(m['status']==s and not m['failed_gates'],'Parent status '+str(p));check(bool(m['output_sha256']),'Empty output registry')
    for k,v in m['output_sha256'].items():
        q=(d/k).resolve();check(q.is_relative_to(d.resolve()) and sha(q)==v,'Registered output '+str(q))
    return m

def null_dem(srtm,mask,sigma):
    """One 256x256 patch; mask-normalized Gaussian, reflect, truncate=4.
    Float64 arithmetic and float32 output. Invalid input values never contribute.
    No reference elevations enter this transformation; mask is historical.
    """
    a=np.asarray(srtm,dtype=np.float64);m=np.asarray(mask,dtype=bool)
    check(a.shape==m.shape and a.ndim==2 and m.any() and np.isfinite(a[m]).all(),'Invalid null input')
    out=np.full(a.shape,np.nan,dtype=np.float32)
    if sigma is None:
        out[m]=np.float32(a[m].mean(dtype=np.float64))
    else:
        check(sigma in (2,4,8,16,32),'Unregistered sigma')
        n=gaussian_filter(np.where(m,a,0.0),sigma=float(sigma),mode='reflect',truncate=4.0,output=np.float64)
        d=gaussian_filter(m.astype(np.float64),sigma=float(sigma),mode='reflect',truncate=4.0,output=np.float64)
        check(np.isfinite(d[m]).all() and (d[m]>0).all(),'Gaussian denominator')
        out[m]=(n[m]/d[m]).astype(np.float32)
    check(np.isfinite(out[m]).all() and np.isnan(out[~m]).all(),'Null output support')
    return out

def synthetic():
    m=np.ones((64,64),bool);m[20:27,12:19]=False;a=np.full(m.shape,123.25,np.float32);a[~m]=np.nan
    for s in MODELS.values():
        q=null_dem(a,m,s);check(np.array_equal(q[m],a[m]),'Constant preservation');b=a.copy();b[~m]=1e20;check(np.array_equal(q,null_dem(b,m,s),equal_nan=True),'Invalid pixels leaked')
    y,x=np.indices(m.shape);a=(0.1*y+0.2*x).astype(np.float32);m[:]=True
    for s in (2,4,8,16,32):
        q=null_dem(a,m,s);expected=gaussian_filter(a.astype(np.float64),sigma=s,mode='reflect',truncate=4).astype(np.float32);check(np.array_equal(q,expected),'Full-mask Gaussian parity')
    check(np.all(null_dem(a,m,None)==np.float32(a.astype(np.float64).mean())),'Flat mean')

def main():
    out=C/'phase10C2D_P3b_null_baselines'/('attempt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,out/'executed_evaluation.py')
    gates=[];pool=[];patch=[];roi=[];inventory=[];effects=[];tests=[];status='P3B_NULL_BASELINES_BLOCKED'
    def gate(n,d):gates.append(dict(gate=n,status='PASS',detail=str(d)));print('[PASS]',n,':',d,flush=True)
    try:
        parents=[verify(*p) for p in PARENTS];check(parents[2]['patch_rows']==50 and parents[3]['patch_rows']==25,'Learned comparator coverage');gate('Immutable P3/P3b parent registries',len(parents))
        P=load('p3_helpers',P3/'executed_evaluation.py');fm,am,bm,ab=[P.verify(*p) for p in P.PARENTS];check(fm['output_sha256']['unified_evaluator.py']==am['output_sha256']['unified_evaluator.py'],'Evaluator lineage');E=load('unified_evaluator',P.FREEZE/'unified_evaluator.py');rt=P.read(P.FREEZE/'execution_contract.json')['runtime'];check((np.__version__,pd.__version__,scipy.__version__)==(rt['numpy'],rt['pandas'],rt['scipy']),'CPU runtime mismatch');P.synthetic(E);synthetic();gate('Frozen evaluator and new null synthetic tests',len(MODELS))
        metrics={**E.PRIMARY,**EXTRA};check(len(metrics)==11,'Metric registry');contract=P.read(P.FREEZE/'execution_contract.json')
        # Freeze protocol before generating or scoring any new null surfaces.
        P.write(out/'evaluation_contract.json',dict(protocol='new retrospective patch-local null diagnostic; historical diagnostic implementation unrecovered; not historical parity',models=MODELS,grid_m=1,flat='arithmetic mean of valid calibrated SRTM cells within each patch',gaussian='G_sigma(S*mask)/G_sigma(mask), float64, reflect boundaries, truncate=4, cast float32',invalid_output='NaN outside original validity mask',input='archived complete-ROI calibrated SRTM and historical reference-conditioned validity mask; no new calibration or reference elevation input',test_sweep='all five widths reported; no selection, no validation-selected claim',control='mean of separately scored seeds 42,123,2026 per patch; all three finite required',metrics=metrics,statistics='raw paired effects; Holm pending consolidation; 10000 ROI-stratified bootstrap samples, seed 2026',P4='deferred',P5='deferred',training=False,inference=False))
        sp=Path(contract['common']['split']);check(sha(sp)==contract['common']['split_sha256'],'Split hash');df=pd.read_csv(sp);df=df[df.split=='test'].copy();expected=df.set_index(KEYS).sort_index().index;check(len(expected)==25 and expected.is_unique,'Test membership');df=df.set_index('patch_name');check(df.index.is_unique,'Patch names')
        anchors=pd.read_csv(P.ANCHOR/'archive_inventory.csv');check(len(anchors)==25 and anchors.patch_name.is_unique and set(anchors.patch_name)==set(df.index),'Anchor coverage');contexts={};bases={};source={}
        for a in anchors.itertuples():
            p=Path(a.path);r=df.loc[a.patch_name];k=('test',r.roi_id,a.patch_name);check(sha(p)==a.sha256,'Anchor hash')
            with np.load(p,allow_pickle=False) as z:
                check(str(z['source_patch_file'].item())==str(r.patch_file) and str(z['roi_id'].item())==k[1] and int(z['checkpoint_epoch'].item())==63,'Anchor identity');m=P.mask_of(z,'valid_mask');contexts[k]=E.reference_context(P.dem_of(z,'reference_dem',m),m);bases[k]=P.dem_of(z,'srtm_bc',m).copy();source[k]=(p,a.sha256)
        observed=dict(patches=len(contexts),elevation_pixels=sum(int(c['mask'].sum()) for c in contexts.values()),terrain_valid_cells=sum(int(c['terrain']['support_mask'].sum()) for c in contexts.values()),aspect_count=sum(int(c['aspect'].sum()) for c in contexts.values()),hydrology_pixels=sum(int(c['hydro_mask'].sum()) for c in contexts.values()));check(observed==P.SUPPORT,'Reference support');gate('Exact common reference support',observed)
        fresh=pd.read_csv(P.AB2/'per_patch_metrics.csv');fresh=fresh[(fresh.split=='test')&(fresh.variant=='E2c')];cols=[v[0] for v in metrics.values()];check(set(cols)<=set(fresh.columns),'Fresh metric schema');control=P.seed_mean_patch(fresh,expected,cols).set_index(KEYS).sort_index();check(control.index.equals(expected),'Seed mean membership')
        # SRTM sanity check using exactly the arrays that feed the null surfaces.
        srtm_store=E.empty()
        for k in expected:E.merge(srtm_store,E.patch_store(bases[k],contexts[k]))
        q=E.summary(srtm_store);old=pd.read_csv(P.AB2/'pooled_metrics.csv');old=old[(old.split=='test')&(old.model=='srtm')];check(len(old)==1,'SRTM anchor row')
        for col in cols:
            a,b=float(q[col]),float(old.iloc[0][col]);check(np.isclose(a,b,rtol=1e-6,atol=1e-6,equal_nan=True),'SRTM anchor mismatch '+col)
        del srtm_store;gate('SRTM anchor metric parity',len(cols))
        for model,sigma in MODELS.items():
            store=E.empty();regions={};local=[]
            for k in expected:
                c=contexts[k];m=c['mask'];pred=null_dem(bases[k],m,sigma);ps,ph=E.patch_store(pred,c,return_metrics=True);q=E.summary(ps);q.update(ph);check(all(q[x]>0 for x in ('elevation_pixels','terrain_valid_cells','hydrology_pixels')),'Patch support');local.append(dict(zip(KEYS,k),model=model,**q));E.merge(store,ps);E.merge(regions.setdefault(k[1],E.empty()),ps)
                p=out/'predictions'/model/k[1]/k[2];p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,pred_dem=pred,reference_dem=c['ref'],srtm_bc=bases[k],valid_mask=m.astype(np.uint8),roi_id=k[1],patch_name=k[2],split='test',model_id=model,source_patch_file=str(df.loc[k[2],'patch_file']),source_anchor_sha256=source[k][1]);h=sha(p)
                with np.load(p,allow_pickle=False) as z:check(np.array_equal(z['pred_dem'],pred,equal_nan=True) and np.array_equal(z['valid_mask'].astype(bool),m),'Prediction readback')
                inventory.append(dict(zip(KEYS,k),model=model,path=str(p),sha256=h,source_anchor_path=str(source[k][0]),source_anchor_sha256=source[k][1]))
            q=E.summary(store);check(all(q[x]==v for x,v in P.SUPPORT.items()),'Pooled support');pool.append(dict(split='test',model=model,**q));patch.extend(local);roi.extend(dict(split='test',model=model,roi_id=r,**E.summary(s)) for r,s in sorted(regions.items()));b=pd.DataFrame(local).set_index(KEYS).sort_index();check(b.index.equals(expected),'Comparator membership')
            for metric,(col,higher) in metrics.items():
                a=control[col];v=b[col];d=a-v if higher else v-a;effects.extend(dict(zip(KEYS,k),comparator=model,metric=metric,control_metric=a.loc[k],comparator_metric=v.loc[k],effect_favoring_full=x) for k,x in d.items());tests.append(dict(comparator=model,metric=metric,**E.paired_effect(a,v,expected.get_level_values('roi_id'),higher)))
            gate(model,{k:q[k] for k in ('elevation_mae','slope_deg_rmse','laplacian_m_per_m2_rmse','stream_1000m2_tol2_f1','d8_direction_agreement')});del store,regions,ps
        check((len(pool),len(patch),len(roi),len(inventory),len(tests),len(effects))==(6,150,24,150,66,1650),'Complete null workload');gate('Complete null sweep and raw paired effects',(6,150,24,66));status='P3B_NULL_BASELINES_COMPLETE_PENDING_CONSOLIDATION'
    except Exception as e:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(e)));(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        for n,r in [('pooled_metrics',pool),('per_patch_metrics',patch),('per_roi_metrics',roi),('prediction_inventory',inventory),('paired_effects_raw_pending_holm',tests),('paired_patch_differences',effects),('gate_results',gates)]:pd.DataFrame(r).to_csv(out/(n+'.csv'),index=False)
        m=dict(status=status,failed_gates=[r['gate'] for r in gates if r['status']=='FAIL'],parents={str(d/n):h for d,n,h,s in PARENTS},baseline_models=len(pool),patch_rows=len(patch),roi_rows=len(roi),prediction_archives=len(inventory),raw_tests=len(tests),historical_diagnostic_reproduction=False,training_performed=False,model_inference_performed=False,P4_P5_deferred=True,holm_consolidation_pending=True,P3b_complete=False,output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()});mp=out/'phase10C2D_P3b_null_manifest.json';mp.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n');print('STATUS:',status,'\nRequired failures:',m['failed_gates'],'\nPatch rows:',len(patch),'\nRaw tests:',len(tests),'\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
    if status!='P3B_NULL_BASELINES_COMPLETE_PENDING_CONSOLIDATION':raise RuntimeError(status)
if __name__=='__main__':main()
