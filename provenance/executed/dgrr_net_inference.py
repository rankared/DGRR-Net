"""Phase-10AB.1: validation replay of all 15 sealed models, then frozen test inference.
No optimizer, no checkpoint selection, no edits to historical or training artifacts.
"""
from pathlib import Path
import os, sys, json, math, shutil, traceback, csv
from datetime import datetime, timezone
sys.dont_write_bytecode = True
ROOT=Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1/phase10_manuscript_revision_experiments')
PRE=ROOT/'phase10_0_preflight'
FREEZE=PRE/'phase10_0C3A/attempt_20261206T143325920972Z'
COHORT=PRE/'phase10_0C3B/attempt_20261207T045732889666Z'
FREEZE_SHA='cf60f3bc23b4f42380f20b1ed8cbd167a0b006109f0d32464d6f7967565b4c2d'
COHORT_SHA='ed9aa464726f023f2d8f1584e7b312447f3c1b137958d1cedd35ee075ee127e3'
RUNNER_SHA='675b73700a946c0fdaa6fa6e54ac2b239f8f1bff70f44111332f66200fd74a04'
VARIANTS=('E2c','no_optical','no_derivatives','E2a','E2b')
SEEDS=(42,123,2026)
SUPPORT={'val':(27,1764644,3515479),'test':(25,1627964,3243153)}
# Same-runtime validation replay tolerance, not a scientific equivalence threshold.
ATOL=1e-7; RTOL=1e-6

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def make_dataset(core,df,split,norm,variant):
    # Do not edit training core or relabel test rows. Reuse original base loader
    # and exact audited channel adapter, but explicitly permit inference splits.
    class InferenceDataset(core.CommonDataset):
        def __init__(self):
            check(split in ('val','test') and variant in core.VARIANTS,'Inference scope')
            core.ProtocolADualScaleDataset.__init__(self,df,split,norm)
            self.variant=variant
    return InferenceDataset()

def legacy_sums(p,r,m):
    import torch
    e=p-r
    vx=m[:,:,:,1:]*m[:,:,:,:-1]; vy=m[:,:,1:,:]*m[:,:,:-1,:]
    dx=(p[:,:,:,1:]-p[:,:,:,:-1])-(r[:,:,:,1:]-r[:,:,:,:-1])
    dy=(p[:,:,1:,:]-p[:,:,:-1,:])-(r[:,:,1:,:]-r[:,:,:-1,:])
    return [float((e.abs()*m).sum().item()),float((e.square()*m).sum().item()),float((e*m).sum().item()),float(m.sum().item()),float((dx.abs()*vx).sum().item()+(dy.abs()*vy).sum().item()),float(vx.sum().item()+vy.sum().item())]

def summarize(a):
    ae,se,be,n,ge,g=a
    check(n>0 and g>0,'Empty legacy support')
    return dict(mae=ae/n,rmse=math.sqrt(se/n),bias=be/n,slope_mae=ge/g,valid_pixels=int(n),valid_slope_pairs=int(g))

def infer(R,core,H,cfg,norm,df,device,s,split,out,inventory):
    import torch,numpy as np
    from torch.utils.data import DataLoader
    rid=s['run_id'];v=s['variant'];seed=int(s['seed'])
    R.verify(s['best_model'],s['best_model_sha256']);b=torch.load(s['best_model'],map_location='cpu',weights_only=True)
    check(b['variant']==v and b['seed']==seed and b['best_epoch']==s['best_epoch'] and b['run_spec_sha256']==s['run_spec_sha256'] and b['validation_metrics']['mae']==s['best_validation_mae'],rid+' checkpoint identity')
    check(H.digest(b['model_state_dict'])==s['best_model_state_sha256'],rid+' checkpoint tensor digest')
    core.seed_all(seed);model=core.make_model(v,cfg).to(device);model.load_state_dict(b['model_state_dict'],strict=True);model.eval()
    expected=df[df.split==split].set_index('patch_file');check(expected.index.is_unique and len(expected)==SUPPORT[split][0],split+' membership')
    ds=make_dataset(core,df,split,norm,v)
    loader=DataLoader(ds,batch_size=cfg['batch_size'],shuffle=False,num_workers=cfg['num_workers'],pin_memory=cfg['amp'],drop_last=False,generator=torch.Generator().manual_seed(seed))
    seen=set();a=[0.]*6
    with torch.no_grad():
        for batch in loader:
            check(set(batch['split_role'])=={split},'Unexpected split role')
            x=batch['x'].to(device,non_blocking=True)
            check(x.shape[1]==core.VARIANTS[v] and torch.isfinite(x).all().item(),'Invalid input tensor')
            if v in core.ZERO:check(torch.count_nonzero(x[:,list(core.ZERO[v])]).item()==0,'Ablation channels not zero')
            ref=batch['dep3'].to(device,non_blocking=True);base=batch['srtm_bc'].to(device,non_blocking=True);mask=batch['valid'].to(device,non_blocking=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=cfg['amp']):
                yn=model(x)
            residual=yn.float()*float(norm['y_std'])+float(norm['y_mean']);pred=base+residual
            check(torch.isfinite(pred).all().item() and pred.shape==ref.shape,'Invalid prediction')
            for i,source in enumerate(batch['patch_file']):
                check(source in expected.index and source not in seen,'Unexpected/duplicate patch');seen.add(source);r=expected.loc[source]
                check(str(r.roi_id)==batch['roi_id'][i],'ROI mismatch')
                a=[u+w for u,w in zip(a,legacy_sums(pred[i:i+1],ref[i:i+1],mask[i:i+1]))]
                arrays=dict(pred_dem=pred[i,0].cpu().numpy(),pred_residual=residual[i,0].cpu().numpy(),reference_dem=ref[i,0].cpu().numpy(),srtm_bc=base[i,0].cpu().numpy(),valid_mask=mask[i,0].cpu().numpy().astype(np.uint8))
                check(all(z.shape==(256,256) for z in arrays.values()),'Unexpected patch dimensions')
                # No independent input regeneration or recalibration for Protocol A.
                p=out/'predictions'/rid/split/str(r.roi_id)/str(r.patch_name);p.parent.mkdir(parents=True,exist_ok=True);check(not p.exists(),'Output already exists')
                meta=dict(model_id=rid,variant=v,seed=seed,split=split,roi_id=str(r.roi_id),patch_name=str(r.patch_name),source_patch_file=source,checkpoint_epoch=s['best_epoch'],checkpoint_sha256=s['best_model_sha256'])
                with p.open('xb') as f:np.savez_compressed(f,**arrays,**meta)
                with np.load(p,allow_pickle=False) as z:
                    check(all(np.array_equal(z[k],val) and z[k].dtype==val.dtype for k,val in arrays.items()) and all(z[k].item()==val for k,val in meta.items()),'Prediction readback mismatch')
                inventory.append(dict(**meta,path=str(p.relative_to(out)),sha256=R.sha(p),valid_pixels=int(arrays['valid_mask'].sum())))
    check(seen==set(expected.index),rid+' incomplete patch coverage');metrics=summarize(a)
    check((len(seen),metrics['valid_pixels'],metrics['valid_slope_pairs'])==SUPPORT[split],rid+' support mismatch')
    check(all(math.isfinite(z) for z in metrics.values()),rid+' nonfinite metrics')
    if split=='val':
        for k,x in metrics.items():
            old=b['validation_metrics'][k]
            check(x==old if k.startswith('valid_') else math.isclose(x,old,rel_tol=RTOL,abs_tol=ATOL),f'{rid} validation replay {k}: {x} vs {old}')
    del model,b,loader,ds
    torch.cuda.empty_cache()
    return dict(run_id=rid,variant=v,seed=seed,split=split,best_epoch=s['best_epoch'],**metrics)

def main():
    import hashlib,importlib.util
    import pandas as pd
    out=ROOT/'phase10G_consolidated_analysis'/'phase10AB1_frozen_inference'/('attempt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/'executed_inference.py')
    gates=[];inventory=[];rows=[];test_started=False;status='P1_P2_INFERENCE_BLOCKED'
    def gate(n,d):gates.append(dict(gate=n,status='PASS',detail=str(d)));print('[PASS]',n,':',d,flush=True)
    def sha(p):
        h=hashlib.sha256()
        with Path(p).open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        return h.hexdigest()
    def write(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
    def read(p):return json.loads(p.read_text())
    try:
        check(sha(FREEZE/'execution_runner.py')==RUNNER_SHA,'Runner hash')
        spec=importlib.util.spec_from_file_location('frozen_runner',FREEZE/'execution_runner.py');R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)
        fm=R.manifest(FREEZE/'phase10_0C3A_execution_manifest.json',FREEZE_SHA,R.STATUS)
        cm=R.manifest(COHORT/'phase10_0C3B_cohort_manifest.json',COHORT_SHA,'P1_P2_COHORT_FROZEN_VALIDATION_ONLY')
        check(fm['authorized_runs']==15 and fm['training_authorized'] and not fm['failed_gates'] and not fm['test_evaluation_authorized'],'Freeze scope')
        check(cm['freeze_manifest_sha256']==FREEZE_SHA and cm['verified_runs']==15 and not cm['failed_gates'] and not cm['test_arrays_loaded'] and not cm['test_evaluation_authorized'] and not cm['training_performed'],'Cohort scope')
        c=read(FREEZE/'execution_contract.json');sealed=read(COHORT/'sealed_checkpoints.json');decision=read(COHORT/'validation_decision.json')
        expected=[(v,s) for s in SEEDS for v in VARIANTS]
        check([(s['variant'],s['seed']) for s in sealed]==expected and [r['run_id'] for r in c['runs']]==[s['run_id'] for s in sealed],'Cohort identity/order')
        check(decision['P2']['selected_variant']=='E2c' and set(decision['P2']['practical_tie_members'])=={'E2b','E2c'} and not decision['test_evaluation_authorized'],'Frozen selection')
        for s in sealed:
            p=Path(s['completion_manifest']);m=R.manifest(p,s['completion_sha256'],'TRAINING_COMPLETE_VALIDATION_ONLY')
            check(not (p.parent/'ACTIVE_RUN_LOCK').exists() and m['run_id']==s['run_id'] and m['freeze_manifest_sha256']==FREEZE_SHA and m['run_spec_sha256']==s['run_spec_sha256'] and m['epochs']==80 and not m['test_arrays_loaded'] and not m['test_evaluated'] and m['best_epoch']==s['best_epoch'] and m['best_validation_mae']==s['best_validation_mae'],'Completion identity')
            check(Path(s['best_model'])==p.parent/'best_model.pt' and m['output_sha256']['best_model.pt']==s['best_model_sha256'],'Sealed model path/hash')
        gate('All 15 sealed checkpoints and both parent manifests',15)
        device,runtime=R.configure_runtime();check(runtime==c['runtime'],'Runtime differs from frozen training; no automatic relaxation');gate('Frozen CUDA runtime',runtime)
        H=R.load_module(FREEZE/'smoke_helpers.py','smoke_helpers');core=R.load_module(FREEZE/'common_core.py','common_core')
        cfg=c['common']['training'];R.verify(c['common']['split'],c['common']['split_sha256']);R.verify(c['common']['normalization'],c['common']['normalization_sha256']);norm=read(Path(c['common']['normalization']))
        df=pd.read_csv(c['common']['split']);check(df.split.value_counts().to_dict()==c['common']['counts'],'Split counts')
        inv=pd.read_csv(FREEZE/'frozen_patch_hashes.csv').set_index('patch_file');check(inv.index.is_unique,'Patch inventory uniqueness')
        write(out/'inference_contract.json',dict(phase='Phase-10AB.1',freeze_sha256=FREEZE_SHA,cohort_sha256=COHORT_SHA,scope='15 sealed selected models, val then test, forward-only',runtime=runtime,split_sha256=c['common']['split_sha256'],norm_sha256=c['common']['normalization_sha256'],best_models=sealed,selection=decision,validation_replay_atol=ATOL,validation_replay_rtol=RTOL,protocol='Historical full-ROI calibration and reference-conditioned validity; no new reference-free claim',test_gate='all 15 validation replays pass before opening test arrays',training=False))
        for split in ('val','test'):
            if split=='test':
                check(len(rows)==15 and len(inventory)==405 and all(r['split']=='val' for r in rows),'Validation gate incomplete')
                write(out/'test_inference_gate.json',dict(status='AUTHORIZED_AFTER_ALL_VALIDATION_REPLAYS',cohort_sha256=COHORT_SHA,inference_contract_sha256=sha(out/'inference_contract.json'),validation_replays=rows,architecture_selection_unchanged=True,test_access_scope='frozen inference only'))
                test_started=True
            # No test-file byte reads before validation gate.
            sdf=df[df.split==split].copy()
            for r in sdf.itertuples(index=False):
                ir=inv.loc[r.patch_file];check(ir['split']==split and ir['roi_id']==r.roi_id and ir['patch_name']==r.patch_name,'Patch identity mismatch');R.verify(r.patch_file,str(ir['sha256']))
            gate(split+' patch hashes',len(sdf))
            for i,s in enumerate(sealed,1):
                r=infer(R,core,H,cfg,norm,sdf,device,s,split,out,inventory);rows.append(r)
                gate(f'{split} {i:02d}/15 {s["run_id"]}',f'MAE={r["mae"]:.9f}; pixels={r["valid_pixels"]}; legacy slope MAE={r["slope_mae"]:.9f}')
        check(len(rows)==30 and len(inventory)==780 and len({r['path'] for r in inventory})==780,'Cohort output coverage')
        gate('All 780 prediction archives read back',780);status='P1_P2_FROZEN_INFERENCE_COMPLETE'
    except Exception as e:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(e)));(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        pd.DataFrame(gates).to_csv(out/'gate_results.csv',index=False);pd.DataFrame(inventory).to_csv(out/'prediction_inventory.csv',index=False);pd.DataFrame(rows).to_csv(out/'legacy_metrics_per_run.csv',index=False)
        # Hash all outputs, including a partial attempt if execution failed.
        reg={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        m=dict(status=status,cohort_manifest=str(COHORT/'phase10_0C3B_cohort_manifest.json'),cohort_sha256=COHORT_SHA,freeze_manifest_sha256=FREEZE_SHA,failed_gates=[g['gate'] for g in gates if g['status']=='FAIL'],predictions=len(inventory),completed_model_splits=len(rows),test_access_started=test_started,training_performed=False,checkpoint_selection_changed=False,output_sha256=reg)
        mp=out/'phase10AB1_inference_manifest.json';write(mp,m);print('STATUS:',status,'\nRequired failures:',m['failed_gates'],'\nPrediction archives:',len(inventory),'\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
    if status!='P1_P2_FROZEN_INFERENCE_COMPLETE':raise RuntimeError(status)

if __name__=='__main__':main()
