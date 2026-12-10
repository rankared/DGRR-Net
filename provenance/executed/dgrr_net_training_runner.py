"""Phase-10.0C.3A. Freeze P1/P2 training; record P3 evaluation policy.
No training in freeze mode. Explicit train mode, one registered run, no test access.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, hashlib, shutil, traceback, math, importlib.util, argparse, uuid, contextlib

ROOT=Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1')
PHASE=ROOT/'phase10_manuscript_revision_experiments'
PRE=PHASE/'phase10_0_preflight'
C1=PRE/'phase10_0C1/attempt_20261206T121408226751Z'
A=PRE/'phase10_0A/attempt_20261206T105716025704Z'
DESIGN_SHA='9ff5f11b386ce206858a4f1b39d7987edeeaa51cd258d64cc806604fcf563e88'
CORE_SHA='df8a07e8faeeffe89bf66d683ba2335c0122182c2c738ecba263e8044ef49ca3'
ANCHORS=[
('phase10_0C1/attempt_20261206T121408226751Z/phase10_0C1_design_manifest.json','368bd1a3108a7f45fd3bcd858c701414573531f6a33595eff99e76d1a01cf8ce','DESIGN_REGISTERED_PENDING_IMPLEMENTATION_GATES'),
('phase10_0C2A/attempt_20261206T122615255577Z/phase10_0C2A_core_manifest.json','1fb8d35ba90810883f3945e369366fabc9ad15be5e6d14d25cbc96f38183ad78','COMMON_CORE_PASS_PENDING_SMOKE_TEST'),
('phase10_0C2B/attempt_20261206T123318964377Z/phase10_0C2B_smoke_manifest.json','ffc643355793a436bbc9a619496950c628da6653c65511a82b797b59680ff5d7','TRAINING_SMOKE_PASS_PENDING_EVALUATOR'),
('phase10_0C2C1/attempt_20261206T124539978328Z/phase10_0C2C1_evaluator_manifest.json','dc18ac5b2f27c5d2ea79d54fa284a95020d3858c9715dbeeda3faeda2268fbfd','UNIFIED_EVALUATOR_ANCHOR_PASS_PENDING_RECONCILIATION'),
('phase10_0C2C2/attempt_20261206T133003540367Z/phase10_0C2C2_reconciliation_manifest.json','05b3f0fd8a8ce5cb8588db861550af1f7a21bf545bd29f15be2c9c510e10117a','METRIC_PROVENANCE_PASS_PENDING_SOURCE_REVIEW'),
('phase10_0C2C3/attempt_20261206T134415001442Z/phase10_0C2C3_aspect_manifest.json','ae09bee3e13e09741bcf6b9ea713b9643a04e8ed5367bf9c0e811bb72e68da4e','ASPECT_RECONCILIATION_PASS'),
('phase10_0C2D2_R2/attempt_20261206T142704066236Z/phase10_0C2D2_R2_parity_manifest.json','6e8ea2e471d4c0cbde87e648e184a3a18fd36a868b6c2b9deeb7493427cb93d6','HISTORICAL_ARCHIVED_OFFSET_REPLAY_PASS')]
# D1 path is obtained from the verified R2 parent_manifest, never guessed.
VARIANTS=('E2c','no_optical','no_derivatives','E2a','E2b')
SEEDS=(42,123,2026)
STATUS='P1_P2_TRAINING_CONTRACT_FROZEN'

def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify(p,h):
    p=Path(p);check(p.is_file() and sha(p)==h,'Hash mismatch: '+str(p))
def readj(p):return json.loads(Path(p).read_text())
def writej(p,obj):
    p=Path(p);tmp=p.with_name(p.name+'.tmp_'+uuid.uuid4().hex)
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False,default=str);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def registry(p,m):
    reg=m['output_sha256'];check(bool(reg),'Empty registry: '+str(p))
    for name,h in reg.items():
        q=(p.parent/name).resolve();check(q.is_relative_to(p.parent.resolve()),'Unsafe registry path');verify(q,h)
    return len(reg)
def manifest(p,h,status=None):
    p=Path(p);verify(p,h);m=readj(p)
    if status is not None:check(m['status']==status,'Unexpected status: '+str(p))
    registry(p,m);return m
def stamp():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
def load_module(p,name):
    spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def run_matrix(matrix):
    rows={r['run_id']:r for r in matrix if r['experiment'] in ('P1','P2')}
    expected={f'{v}_seed{s}' for v in VARIANTS for s in SEEDS}
    check(len(matrix)==19 and len({r['run_id'] for r in matrix})==19 and set(rows)==expected,'Run matrix mismatch')
    ordered=[]
    for s in SEEDS:
        for v in VARIANTS:
            r=rows[f'{v}_seed{s}'];check(r['variant']==v and int(r['seed'])==s and r['experiment']==('P2' if v.startswith('E2') else 'P1'),'Variant identity mismatch')
            ordered.append(dict(run_id=r['run_id'],variant=v,seed=s,experiment=r['experiment']))
    return ordered

def freeze():
    import pandas as pd
    out=PRE/'phase10_0C3A'/('attempt_'+stamp());out.mkdir(parents=True,exist_ok=False)
    gates=[];status='EXECUTION_CONTRACT_BLOCKED';contract={}
    def gate(n,d):gates.append(dict(gate=n,status='PASS',detail=str(d)));print('[PASS]',n,':',d,flush=True)
    try:
        print('PHASE-10.0C.3A — P1/P2 EXECUTION CONTRACT FREEZE\nOutput:',out,flush=True)
        verified=[]; ms={}
        for rel,h,st in ANCHORS:
            p=PRE/rel;m=manifest(p,h,st);check(not m['failed_gates'] and m['training_authorized'] is False,'Parent gate failure: '+p.name);ms[p.name]=m
            verified.append(dict(path=str(p),sha256=h,status=st));gate(p.name,len(m['output_sha256']))
        r2=ms['phase10_0C2D2_R2_parity_manifest.json'];check(r2['patch_rows']==213,'Historical replay coverage')
        d1=Path(r2['parent_manifest']);check(r2['parent_sha256']=='35c5a5a0ff2ebf629b0873fb334651491c0bcba32e9dd485ca7b1c1eea588767','D1 identity');m=manifest(d1,r2['parent_sha256'],'PREPROCESSING_INVENTORY_COMPLETE_PENDING_SOURCE_REVIEW');check(not m['failed_gates'],'D1 failed');verified.append(dict(path=str(d1),sha256=r2['parent_sha256'],status=m['status']));gate('D1 verified parent',len(m['output_sha256']))
        for r in readj(C1/'lineage.json'):
            p=Path(r['path']);m=manifest(p,r['sha256'],r['status']);verified.append(r);gate('Prior '+p.name,len(m['output_sha256']))
        designfile=C1/'experimental_design.json';verify(designfile,DESIGN_SHA);d=readj(designfile);c=d['common'];verify(c['split'],c['split_sha256']);verify(c['normalization'],c['normalization_sha256']);gate('Design/split/normalization',DESIGN_SHA)
        matrix=pd.read_csv(C1/'training_run_matrix.csv',keep_default_na=False).to_dict('records');runs=run_matrix(matrix);gate('Registered P1/P2 cohort',len(runs))
        smoke=ms['phase10_0C2B_smoke_manifest.json'];check(smoke['smoke_summary']==dict(actual_updates=130,attempted_updates=130,full_epoch_smoke=True,resume_exact=True,variants=5),'Smoke-test summary')
        smoke_dir=(PRE/ANCHORS[2][0]).parent;core_dir=(PRE/ANCHORS[1][0]).parent;eval_dir=(PRE/ANCHORS[3][0]).parent;recon_dir=(PRE/ANCHORS[4][0]).parent
        verify(core_dir/'common_core.py',CORE_SHA);verify(smoke_dir/'common_core.py',CORE_SHA)
        runtime=readj(smoke_dir/'first_worker.json')['runtime'];check(runtime==readj(smoke_dir/'repeat_worker.json')['runtime'],'Smoke runtime mismatch');gate('Pinned deterministic runtime',runtime)
        for src,name in [(core_dir/'common_core.py','common_core.py'),(smoke_dir/'executed_audit.py','smoke_helpers.py'),(eval_dir/'unified_evaluator.py','unified_evaluator.py'),(recon_dir/'nonoverlap_membership.csv','nonoverlap_membership.csv'),(designfile,'experimental_design.json'),(Path(__file__),'execution_runner.py')]:shutil.copyfile(src,out/name)
        df=pd.read_csv(c['split']);check(df.split.value_counts().to_dict()==c['counts'],'Split counts');inv=pd.read_csv(A/'patch_inventory.csv').set_index('path');check(inv.index.is_unique,'Patch inventory uniqueness')
        rows=[]
        for r in df.itertuples(index=False):
            h=str(inv.loc[r.patch_file,'sha256']);rows.append(dict(split=r.split,roi_id=r.roi_id,patch_name=r.patch_name,patch_file=r.patch_file,sha256=h))
            if r.split in ('train','val'):verify(r.patch_file,h)
        pd.DataFrame(rows).to_csv(out/'frozen_patch_hashes.csv',index=False);gate('Train/val patch hashes',134)
        pd.DataFrame(runs).to_csv(out/'authorized_runs.csv',index=False)
        contract=dict(schema='phase10-P1P2-execution-v1',design_sha256=DESIGN_SHA,runs=runs,runtime=runtime,common=c,training_authorized=True,authorized_scope='P1/P2 train/validation only; no scientific test access',P1=d['P1'],P2=d['P2'],P3=d['P3'],statistics=d['statistics'],P3_execution_authorized=False,P3_note='evaluation policy frozen; separate archive-evaluation runner required',P4_P5_P6_authorized=False,selection='strict minimum pooled historical validation MAE; earliest exact tie',epoch_checkpoint='after validation and scheduler update; current model, optimizer, scheduler, scaler, all RNGs, best weights and selection metadata; immutable epoch receipts; retain latest two verified checkpoint generations',run_order='seed-major, E2c then no_optical then no_derivatives then E2a then E2b; all 15 runs required, no outcome-based stopping',evaluation_policy='freeze all 15 best checkpoints before new test evaluation; validation stream F1 computed from selected checkpoints using unified evaluator, not checkpoint selection; historical E2c retained separately for P3',aspect='Phase7C secondary only; flat-cell caveat; Phase7FB not interchangeable',nonoverlap='frozen 14 patch membership; descriptive sensitivity only',limitations=['Protocol-A full ROI calibration includes later test reference pixels','historical E2a training loop provenance unresolved','smoke test verifies short-run exactness only','P4 historical smoothing source unavailable; P5/P6 separate leakage-control gates','historical offset replay exact, independently recomputed offsets not bitwise identical'])
        writej(out/'execution_contract.json',contract);writej(out/'lineage.json',verified)
        gate('Contract scope','15 P1/P2 training runs; test evaluation disabled; P3 policy frozen only');status=STATUS
    except Exception as e:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(e)));(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        pd.DataFrame(gates).to_csv(out/'gate_results.csv',index=False)
        mp=out/'phase10_0C3A_execution_manifest.json';writej(mp,dict(phase='Phase-10.0C.3A',status=status,failed_gates=[g['gate'] for g in gates if g['status']=='FAIL'],design_sha256=DESIGN_SHA,training_authorized=status==STATUS,authorized_runs=len(contract.get('runs',[])) if status==STATUS else 0,P3_execution_authorized=False,test_evaluation_authorized=False,scientific_runs_started=0,output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
        print('\nSTATUS:',status,'\nRequired failures:',readj(mp)['failed_gates'],'\nAuthorized training runs:',readj(mp)['authorized_runs'],'\nScientific runs started: 0\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
    check(status==STATUS,'Contract freeze blocked; inspect manifest')

# Epoch receipts are committed only after their checkpoint has been written and hashed.
def receipts(run):
    paths=sorted((run/'epochs').glob('epoch_*.json'));rs=[]
    for i,p in enumerate(paths,1):
        r=readj(p);check(p.name==f'epoch_{i:03d}.json' and r['epoch']==i,'Non-contiguous epoch receipt');check(r['previous_receipt_sha256']==(sha(paths[i-2]) if i>1 else None),'Broken receipt lineage');rs.append(r)
    for r in rs[-2:]:verify(run/'checkpoints'/r['checkpoint_file'],r['checkpoint_sha256'])
    return paths,rs

def commit_epoch(run,epoch,state,receipt,previous):
    import torch
    ck=run/'checkpoints'/f'epoch_{epoch:03d}_{uuid.uuid4().hex}.pt';tmp=ck.with_suffix('.tmp')
    torch.save(state,tmp);os.replace(tmp,ck);h=sha(ck)
    # Read the serialized checkpoint before committing the receipt.
    restored=torch.load(ck,map_location='cpu',weights_only=True);check(restored['state']['epoch']==epoch and restored['run_spec_sha256']==state['run_spec_sha256'],'Checkpoint readback mismatch');del restored
    p=run/'epochs'/f'epoch_{epoch:03d}.json';check(not p.exists(),'Epoch already committed')
    receipt.update(epoch=epoch,checkpoint_file=ck.name,checkpoint_sha256=h,previous_receipt_sha256=sha(previous) if previous else None)
    writej(p,receipt);verify(ck,h)
    # Keep the last two committed generations; receipts for all epochs remain.
    paths,rs=receipts(run)
    for r in rs[:-2]:
        old=run/'checkpoints'/r['checkpoint_file']
        if old.exists():old.unlink()
    return p

def configure_runtime():
    check(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','Launch in fresh process with CUBLAS_WORKSPACE_CONFIG=:4096:8')
    import torch,numpy as np,pandas as pd,scipy
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    check(torch.cuda.is_available(),'CUDA unavailable');device=torch.device('cuda:0')
    r=dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(device),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],deterministic=torch.are_deterministic_algorithms_enabled(),cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32)
    return device,r

def train(mp,expected_hash,run_id):
    import pandas as pd,numpy as np
    mp=Path(mp);m=manifest(mp,expected_hash,STATUS);check(m['training_authorized'] is True and not m['failed_gates'] and m['authorized_runs']==15 and not m['test_evaluation_authorized'],'Unauthorized contract')
    out=mp.parent;check(sha(__file__)==m['output_sha256']['execution_runner.py'],'Runner identity mismatch')
    c=readj(out/'execution_contract.json');check(c['training_authorized'] and not c['P3_execution_authorized'] and not c['P4_P5_P6_authorized'],'Unexpected authorization scope')
    matches=[r for r in c['runs'] if r['run_id']==run_id];check(len(matches)==1,'Unregistered run');r=matches[0];seed=int(r['seed']);check(os.environ.get('PYTHONHASHSEED')==str(seed),'Set PYTHONHASHSEED before launch')
    device,runtime=configure_runtime();check(runtime==c['runtime'],'Runtime differs from smoke contract')
    import torch
    H=load_module(out/'smoke_helpers.py','smoke_helpers');core=load_module(out/'common_core.py','common_core')
    cfg=c['common']['training'];verify(c['common']['split'],c['common']['split_sha256']);verify(c['common']['normalization'],c['common']['normalization_sha256']);norm=readj(c['common']['normalization'])
    df=pd.read_csv(c['common']['split']);df=df[df.split.isin(['train','val'])].copy();check(df.split.value_counts().to_dict()=={'train':107,'val':27},'Invalid train/val membership')
    inv=pd.read_csv(out/'frozen_patch_hashes.csv').set_index('patch_file');check(inv.index.is_unique,'Duplicate patch path')
    for row in df.itertuples(index=False):check(inv.loc[row.patch_file,'split']==row.split,'Split identity mismatch');verify(row.patch_file,str(inv.loc[row.patch_file,'sha256']))
    folder='phase10A_input_ablation' if r['experiment']=='P1' else 'phase10B_seed_replicates';run=PHASE/folder/'runs'/run_id;run.mkdir(parents=True,exist_ok=True)
    lock=run/'ACTIVE_RUN_LOCK';lock.mkdir(exist_ok=False)
    try:
        writej(lock/'owner.json',dict(pid=os.getpid(),utc=stamp()))
        spec=dict(run=r,freeze_manifest=str(mp),freeze_manifest_sha256=expected_hash,runner_sha256=sha(__file__),runtime=runtime,training=cfg)
        sp=run/'run_spec.json'
        if sp.exists():check(readj(sp)==spec,'Existing run belongs to different contract')
        else:writej(sp,spec)
        spec_sha=sha(sp);done=run/'completion_manifest.json'
        if done.exists():
            d=readj(done);check(d['status']=='TRAINING_COMPLETE_VALIDATION_ONLY' and d['run_spec_sha256']==spec_sha,'Invalid completion manifest');registry(done,d);print('Already complete:',run,flush=True);return
        (run/'epochs').mkdir(exist_ok=True);(run/'checkpoints').mkdir(exist_ok=True)
        paths,rs=receipts(run);check(len(rs)<=cfg['epochs'],'Too many epochs')
        for rr in rs:check(rr['run_spec_sha256']==spec_sha,'Receipt run identity mismatch')
        core.seed_all(seed);model=core.make_model(r['variant'],cfg).to(device);trainloader,valloader=core.make_loaders(df,norm,r['variant'],seed,cfg);opt,sched,scaler=core.make_optimization(model,cfg)
        check(len(trainloader)==54 and len(valloader)==14,'Loader count mismatch')
        init=H.digest(model.state_dict());best_mae=float('inf');best_epoch=0;best=None;best_metrics=None;best_roi=None;start=0
        if rs:
            last=rs[-1];saved=torch.load(run/'checkpoints'/last['checkpoint_file'],map_location='cpu',weights_only=True)
            check(saved['run_spec_sha256']==spec_sha and saved['initialization_sha256']==init,'Resume identity mismatch');s=saved['state'];check(s['epoch']==len(rs),'Resume epoch mismatch')
            H.restore(s,model,opt,sched,scaler,trainloader,valloader);check(H.digest(H.state(model,opt,sched,scaler,trainloader,valloader,s['epoch'],s['best_mae'],s['best_epoch']))==last['state_sha256'],'Restored training state mismatch')
            start=s['epoch'];best_mae=s['best_mae'];best_epoch=s['best_epoch'];best=saved['best_model'];best_metrics=saved['best_metrics'];best_roi=saved['best_roi'];check(H.digest(best)==last['best_model_state_sha256'],'Restored best model mismatch');del saved,s
        print('Run:',run_id,'\nStart epoch:',start+1,'\nOutput:',run,flush=True)
        for epoch in range(start+1,cfg['epochs']+1):
            lr=float(opt.param_groups[0]['lr']);steps=[]
            for batch in trainloader:steps.append(H.train_batch(core,model,opt,scaler,batch,cfg,device))
            seen=[p for st in steps for p in st['patches']];check(len(steps)==54 and len(seen)==107 and set(seen)==set(df.loc[df.split=='train','patch_file']),'Training epoch coverage')
            updates=sum(int(s['updated']) for s in steps);check(updates>0,'No actual optimizer steps in epoch')
            with torch.no_grad():metrics,roi=core.evaluate_validation(model,valloader,norm,cfg,device)
            metrics={k:(int(v) if k in ('valid_pixels','valid_slope_pairs') else float(v)) for k,v in metrics.items()};roirec=json.loads(roi.to_json(orient='records',double_precision=15))
            check(metrics['valid_pixels']==1764644 and len(roi)==4 and int(roi.patches.sum())==27 and all(math.isfinite(float(v)) for v in metrics.values()),'Validation gate')
            if core.checkpoint_improved(metrics['mae'],best_mae):
                best_mae=metrics['mae'];best_epoch=epoch;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_metrics=metrics.copy();best_roi=roirec
            sched.step();next_lr=float(opt.param_groups[0]['lr']);expected=cfg['eta_min']+(cfg['learning_rate']-cfg['eta_min'])*(1+math.cos(math.pi*epoch/cfg['epochs']))/2;check(math.isclose(next_lr,expected,rel_tol=1e-10,abs_tol=1e-14),'Scheduler mismatch')
            s=H.state(model,opt,sched,scaler,trainloader,valloader,epoch,best_mae,best_epoch)
            state=dict(run_spec_sha256=spec_sha,initialization_sha256=init,state=s,best_model=best,best_metrics=best_metrics,best_roi=best_roi)
            receipt=dict(run_spec_sha256=spec_sha,initialization_sha256=init,state_sha256=H.digest(s),best_model_state_sha256=H.digest(best),best_epoch=best_epoch,best_mae=best_mae,lr=lr,next_lr=next_lr,attempted_updates=54,actual_updates=updates,amp_skips=54-updates,train_loss_mean={k:sum(st[k] for st in steps)/54 for k in ('total','residual','slope')},steps=steps,validation=metrics,validation_per_roi=roirec)
            p=commit_epoch(run,epoch,state,receipt,paths[-1] if paths else None);paths.append(p);rs.append(receipt);del state,s
            print(f'Epoch {epoch:02d}/80 | val MAE {metrics["mae"]:.6f} | best {best_mae:.6f} @ {best_epoch} | updates {updates}/54',flush=True)
        check(len(rs)==80 and best_epoch==min(range(1,81),key=lambda i:rs[i-1]['validation']['mae']),'Best checkpoint selection mismatch')
        # Publish final weights only after the complete 80-epoch cohort member is trained.
        bp=run/'best_model.pt';tmp=bp.with_suffix('.tmp');torch.save(dict(model_state_dict=best,best_epoch=best_epoch,validation_metrics=best_metrics,run_spec_sha256=spec_sha,variant=r['variant'],seed=seed),tmp);os.replace(tmp,bp)
        b=torch.load(bp,map_location='cpu',weights_only=True);check(H.digest(b['model_state_dict'])==H.digest(best),'Best weights readback mismatch');del b
        history=[]
        for rr in rs:history.append(dict(epoch=rr['epoch'],lr=rr['lr'],next_lr=rr['next_lr'],actual_updates=rr['actual_updates'],amp_skips=rr['amp_skips'],best_epoch=rr['best_epoch'],best_mae=rr['best_mae'],**{'train_'+k:v for k,v in rr['train_loss_mean'].items()},**{'val_'+k:v for k,v in rr['validation'].items()}))
        pd.DataFrame(history).to_csv(run/'training_history.csv',index=False);pd.DataFrame(best_roi).to_csv(run/'best_val_per_roi_metrics.csv',index=False)
        writej(run/'best_validation_metrics.json',best_metrics)
        outputs=[sp,bp,run/'training_history.csv',run/'best_val_per_roi_metrics.csv',run/'best_validation_metrics.json',*paths,*[run/'checkpoints'/rr['checkpoint_file'] for rr in rs[-2:]]]
        writej(done,dict(status='TRAINING_COMPLETE_VALIDATION_ONLY',run_id=run_id,run_spec_sha256=spec_sha,freeze_manifest_sha256=expected_hash,epochs=80,best_epoch=best_epoch,best_validation_mae=best_mae,attempted_updates=sum(rr['attempted_updates'] for rr in rs),actual_updates=sum(rr['actual_updates'] for rr in rs),test_arrays_loaded=False,test_evaluated=False,output_sha256={str(p.relative_to(run)):sha(p) for p in outputs}));print('STATUS: TRAINING_COMPLETE_VALIDATION_ONLY\nManifest:',done,'\nManifest SHA-256:',sha(done),flush=True)
    except BaseException:
        (run/('interruption_'+stamp()+'.txt')).write_text(traceback.format_exc());raise
    finally:shutil.rmtree(lock)

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--train',metavar='RUN_ID');p.add_argument('--manifest');p.add_argument('--manifest-sha256');a=p.parse_args()
    check(bool(a.freeze)!=bool(a.train),'Select exactly one of --freeze or --train')
    if a.freeze:freeze()
    else:check(a.manifest and a.manifest_sha256,'Explicit freeze manifest path/hash required');train(a.manifest,a.manifest_sha256,a.train)
if __name__=='__main__':main()
