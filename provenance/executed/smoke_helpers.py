"""Phase-10.0C.2B: isolated deterministic GPU smoke tests. No scientific runs.
Parent verifies immutable inputs, then launches two fresh Python subprocesses.
Temporary weights are discarded; no test patch is opened.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, hashlib, subprocess, tempfile, shutil, traceback, math, random, importlib.util

ROOT=Path('/content/drive/MyDrive/GDEMSR/DEM_SR_Track1')
PRE=ROOT/'phase10_manuscript_revision_experiments/phase10_0_preflight'
C1=PRE/'phase10_0C1/attempt_20261206T121408226751Z'
C2A=PRE/'phase10_0C2A/attempt_20261206T122615255577Z'
A=PRE/'phase10_0A/attempt_20261206T105716025704Z'
C1_SHA='368bd1a3108a7f45fd3bcd858c701414573531f6a33595eff99e76d1a01cf8ce'
C2A_SHA='1fb8d35ba90810883f3945e369366fabc9ad15be5e6d14d25cbc96f38183ad78'
DESIGN_SHA='9ff5f11b386ce206858a4f1b39d7987edeeaa51cd258d64cc806604fcf563e88'
VARIANTS=['E2a','E2b','E2c','no_optical','no_derivatives']
SEED=42
PREFIX=8

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def writej(p,o):Path(p).write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n')
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def verify(p,h):check(Path(p).is_file() and sha(p)==h,f'Hash mismatch: {p}')
def registry(p,m):
    reg=m['output_sha256'];check(bool(reg),f'Empty registry: {p}')
    for rel,h in reg.items():verify(p.parent/rel,h)
    return len(reg)

def digest(obj):
    """Canonical state-content digest, not a torch.save container-byte hash."""
    import torch
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,torch.Tensor):
            t=v.detach().cpu().contiguous();h.update(b'T');add(str(t.dtype));add(list(t.shape));h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            h.update(b'D');add(len(v))
            for k in sorted(v,key=lambda x:(type(x).__name__,repr(x))):add(k);add(v[k])
        elif isinstance(v,(tuple,list)):
            h.update(b'L' if isinstance(v,list) else b'Q');add(len(v))
            for x in v:add(x)
        else:
            s=json.dumps(v,allow_nan=False,sort_keys=True).encode();h.update(b'J'+str(len(s)).encode()+b':'+s)
    add(obj);return h.hexdigest()

def rng_state(train,val):
    import torch,numpy as np
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=(n[0],n[1].tolist(),int(n[2]),int(n[3]),float(n[4])),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],train_generator=train.generator.get_state(),val_generator=val.generator.get_state())
def restore_rng(s,train,val):
    import torch,numpy as np
    random.setstate(s['python']);n=s['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(s['torch_cpu'].cpu())
    if s['torch_cuda']:torch.cuda.set_rng_state_all([x.cpu() for x in s['torch_cuda']])
    train.generator.set_state(s['train_generator'].cpu());val.generator.set_state(s['val_generator'].cpu())

def state(model,opt,sched,scaler,train,val,epoch,best_mae,best_epoch):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),rng=rng_state(train,val),epoch=epoch,best_mae=best_mae,best_epoch=best_epoch)
def restore(s,model,opt,sched,scaler,train,val):
    model.load_state_dict(s['model'],strict=True);opt.load_state_dict(s['optimizer']);sched.load_state_dict(s['scheduler']);scaler.load_state_dict(s['scaler']);restore_rng(s['rng'],train,val)

def train_batch(core,model,opt,scaler,batch,cfg,device):
    import torch
    model.train();check(all(s=='train' for s in batch['split_role']),'Non-training data in training batch')
    x,y,v=(batch[k].to(device,non_blocking=True) for k in ('x','y_norm','valid'))
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=cfg['amp']):
        pred=model(x);total,residual,slope=core.loss_terms(pred,y,v,cfg['lambda_slope'])
    check(bool(torch.isfinite(torch.stack([total,residual,slope])).all()),'Non-finite loss')
    before=float(scaler.get_scale());scaler.scale(total).backward();scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm'])
    # Track actual optimizer calls, not merely attempted scaled steps.
    calls=[];hook=opt.register_step_post_hook(lambda *_:calls.append(1))
    try:scaler.step(opt);scaler.update()
    finally:hook.remove()
    after=float(scaler.get_scale());updated=len(calls)==1
    check(len(calls)<=1 and (updated or after<before),'Unexpected AMP step/scale state')
    check(not updated or bool(torch.isfinite(norm)),'Nonfinite gradient norm on executed optimizer step')
    if updated:check(all(bool(torch.isfinite(p).all()) for p in model.parameters()),'Nonfinite parameters after update')
    return dict(patches=list(batch['patch_file']),total=float(total.item()),residual=float(residual.item()),slope=float(slope.item()),grad_norm=float(norm) if bool(torch.isfinite(norm)) else None,scale_before=before,scale_after=after,updated=updated)

def worker(mode,tmp,out):
    # Fresh subprocess only. Environment set by parent before importing torch.
    check(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','Missing pre-import cuBLAS configuration')
    import numpy as np,pandas as pd,torch,scipy
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    check(torch.cuda.is_available(),'CUDA is required for this audit')
    device=torch.device('cuda:0');check('T4' in torch.cuda.get_device_name(device),'Expected T4 GPU')
    runtime=dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(device),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],deterministic=torch.are_deterministic_algorithms_enabled(),cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32)
    prev=readj(C1/'runtime_snapshot.json')
    check(all(runtime[k]==prev[k] for k in ('python','torch','cuda','gpu','numpy','pandas','scipy')),'Runtime differs from C1 snapshot; do not mix environments')
    print('Runtime:',runtime,flush=True)
    spec=importlib.util.spec_from_file_location('common_core',out/'common_core.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    design=readj(C1/'experimental_design.json');common=design['common'];cfg=common['training'];norm=readj(common['normalization']);df=pd.read_csv(common['split']);df=df[df.split.isin(['train','val'])].copy()
    check(df.split.value_counts().to_dict()=={'train':107,'val':27},'Train/val counts')
    def setup(variant):
        core.seed_all(SEED);model=core.make_model(variant,cfg).to(device);train,val=core.make_loaders(df,norm,variant,SEED,cfg);opt,sched,scaler=core.make_optimization(model,cfg)
        check(len(train)==54 and len(val)==14,'Batch counts');check(len(train.dataset)==107 and len(val.dataset)==27,'Dataset counts')
        return model,opt,sched,scaler,train,val
    records={};updates=0;attempts=0
    for variant in VARIANTS:
        print(f'[{mode}] {variant}: fresh initialization; AMP + deterministic backward',flush=True)
        model,opt,sched,scaler,train,val=setup(variant)
        init=digest(model.state_dict());batch_rows=[];it=iter(train);count=54 if mode=='first' and variant=='E2c' else PREFIX
        for i in range(count):
            row=train_batch(core,model,opt,scaler,next(it),cfg,device);batch_rows.append(row);attempts+=1;updates+=int(row['updated'])
            if i+1==PREFIX:
                prefix=dict(initialization_sha256=init,steps=batch_rows.copy(),state_sha256=digest(state(model,opt,sched,scaler,train,val,0,None,0)))
                check(any(x['updated'] for x in batch_rows),f'{variant}: no optimizer update in {PREFIX} attempts')
                check(digest(model.state_dict())!=init,f'{variant}: model weights unchanged')
                print(f'[{mode}] {variant}: {sum(x["updated"] for x in batch_rows)}/{PREFIX} actual updates; prefix state {prefix["state_sha256"]}',flush=True)
            if count==54 and (i+1)%18==0:print(f'[{mode}] E2c smoke epoch: {i+1}/54 batches',flush=True)
        records[variant]=prefix
        if count==54:
            check(next(it,None) is None,'Unexpected additional training batches')
            seen=[p for row in batch_rows for p in row['patches']]
            check(len(seen)==107 and len(set(seen))==107 and set(seen)==set(df.loc[df.split=='train','patch_file']),'Full epoch patch coverage')
            check(len(batch_rows[-1]['patches'])==1,'Last training batch was dropped')
            before=digest(model.state_dict())
            with torch.no_grad():metrics,roi=core.evaluate_validation(model,val,norm,cfg,device)
            check(metrics['valid_pixels']==common['support']['val_elevation'] and len(roi)==4 and int(roi.patches.sum())==27,'Validation support/coverage')
            check(all(math.isfinite(float(x)) for x in metrics.values()),'Nonfinite validation metric');check(digest(model.state_dict())==before,'Validation changed model')
            check(core.checkpoint_improved(metrics['mae'],float('inf')) and not core.checkpoint_improved(metrics['mae'],metrics['mae']),'Checkpoint selection rule')
            lr=opt.param_groups[0]['lr'];sched.step();next_lr=opt.param_groups[0]['lr'];expected=cfg['eta_min']+(cfg['learning_rate']-cfg['eta_min'])*(1+math.cos(math.pi/cfg['epochs']))/2
            check(math.isclose(next_lr,expected,rel_tol=1e-12,abs_tol=1e-15),'Scheduler value mismatch')
            # Post-scheduler epoch-boundary checkpoint; do not reuse as research weights.
            checkpoint=state(model,opt,sched,scaler,train,val,1,float(metrics['mae']),1);ckpt=tmp/'smoke_epoch1.pt';torch.save(checkpoint,ckpt)
            checkpoint_hash=digest(checkpoint);file_hash=sha(ckpt)
            del checkpoint
            # Next epoch continuation from the live state.
            it2=iter(train);continued=[]
            for _ in range(2):
                row=train_batch(core,model,opt,scaler,next(it2),cfg,device);continued.append(row);attempts+=1;updates+=int(row['updated'])
            epoch=dict(train_batches=54,train_patches=107,validation_batches=14,validation_patches=27,validation_valid_pixels=int(metrics['valid_pixels']),validation_finite=True,validation_unchanged_model=True,train_updates=sum(x['updated'] for x in batch_rows),train_amp_skips=sum(not x['updated'] for x in batch_rows),lr=lr,next_lr=next_lr,checkpoint_state_sha256=checkpoint_hash,checkpoint_file_sha256=file_hash,continuation_steps=continued,continuation_state_sha256=digest(state(model,opt,sched,scaler,train,val,1,float(metrics['mae']),1)))
            writej(out/'full_epoch_smoke.json',epoch);print('[first] E2c full epoch and validation: PASS; temporary checkpoint written',flush=True);del it2
        del it,model,opt,sched,scaler,train,val
        torch.cuda.empty_cache()
    if mode=='repeat':
        model,opt,sched,scaler,train,val=setup('E2c');epoch=readj(out/'full_epoch_smoke.json');ckpt=tmp/'smoke_epoch1.pt';verify(ckpt,epoch['checkpoint_file_sha256'])
        s=torch.load(ckpt,map_location='cpu',weights_only=True);check(digest(s)==epoch['checkpoint_state_sha256'],'Serialized checkpoint contents differ')
        restore(s,model,opt,sched,scaler,train,val);check(digest(state(model,opt,sched,scaler,train,val,s['epoch'],s['best_mae'],s['best_epoch']))==epoch['checkpoint_state_sha256'],'Restored state mismatch')
        it=iter(train);resumed=[]
        for _ in range(2):
            row=train_batch(core,model,opt,scaler,next(it),cfg,device);resumed.append(row);attempts+=1;updates+=int(row['updated'])
        rsha=digest(state(model,opt,sched,scaler,train,val,s['epoch'],s['best_mae'],s['best_epoch']))
        check(resumed==epoch['continuation_steps'] and rsha==epoch['continuation_state_sha256'],'Resume continuation mismatch')
        writej(out/'resume_smoke.json',dict(exact=True,restored_state_sha256=epoch['checkpoint_state_sha256'],continuation_state_sha256=rsha,steps=resumed));print('[repeat] Fresh-process checkpoint resume: EXACT',flush=True)
    writej(out/f'{mode}_worker.json',dict(runtime=runtime,variants=records,attempted_updates=attempts,actual_updates=updates));print(f'[{mode}] worker complete',flush=True)

def main():
    import pandas as pd
    out=PRE/'phase10_0C2B'/('attempt_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False)
    gates=[];status='TRAINING_SMOKE_BLOCKED';summary={}
    def require(n,ok,d=''):
        gates.append(dict(gate=n,status='PASS' if ok else 'FAIL',detail=str(d)));print(f'[{gates[-1]["status"]}] {n}: {d}',flush=True);check(ok,n)
    print('TRACK-1 PHASE-10.0C.2B — ISOLATED DETERMINISTIC TRAINING SMOKE\nOutput:',out,flush=True)
    try:
        for p,h,st in [(C1/'phase10_0C1_design_manifest.json',C1_SHA,'DESIGN_REGISTERED_PENDING_IMPLEMENTATION_GATES'),(C2A/'phase10_0C2A_core_manifest.json',C2A_SHA,'COMMON_CORE_PASS_PENDING_SMOKE_TEST')]:
            verify(p,h);m=readj(p);require(p.name,m['status']==st and not m['failed_gates'] and m['training_authorized'] is False,registry(p,m))
        m=readj(C2A/'phase10_0C2A_core_manifest.json');require('C2A lineage',m['parent_sha256']==C1_SHA and m['design_sha256']==DESIGN_SHA and m['verified_patches']==134 and m['optimizer_steps']==0,134)
        for r in readj(C1/'lineage.json'):
            p=Path(r['path']);verify(p,r['sha256']);pm=readj(p);require('Prior '+p.name,pm['status']==r['status'],registry(p,pm))
        verify(C1/'experimental_design.json',DESIGN_SHA);d=readj(C1/'experimental_design.json');c=d['common'];verify(Path(c['split']),c['split_sha256']);verify(Path(c['normalization']),c['normalization_sha256'])
        require('Registered design',d['training_authorized'] is False and d['total_new_training_runs']==19,DESIGN_SHA)
        core=C2A/'common_core.py';verify(core,m['output_sha256']['common_core.py']);shutil.copyfile(core,out/'common_core.py');require('Verified common core',True,sha(core))
        df=pd.read_csv(c['split']);sub=df[df.split.isin(['train','val'])];inv=pd.read_csv(A/'patch_inventory.csv').set_index('path');require('Train/val patch inventory',len(sub)==134 and inv.index.is_unique,134)
        for p in sub.patch_file:verify(Path(p),str(inv.loc[p,'sha256']))
        require('All train/val input hashes',True,134)
        env=os.environ.copy();env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED=str(SEED),PYTHONDONTWRITEBYTECODE='1')
        writej(out/'smoke_contract.json',dict(seed=SEED,prefix_batches=PREFIX,variants=VARIANTS,full_epoch_variant='E2c',resume_batches=2,deterministic_algorithms=True,warn_only=False,cudnn_benchmark=False,cudnn_deterministic=True,tf32=False,cublas_workspace=':4096:8',checkpoint_boundary='after validation and scheduler step',no_test_arrays=True,scientific_training_authorized=False,checkpoint_retention='temporary only; no research use',acceptance='exact state hashes and step traces across fresh processes; >=1 actual optimizer update per prefix; AMP skips explicitly tracked'))
        with tempfile.TemporaryDirectory(prefix='phase10_smoke_') as tmp:
            for mode in ('first','repeat'):
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',mode,tmp,str(out)]
                with (out/f'{mode}_worker.log').open('w') as log:
                    proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                    for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                    rc=proc.wait()
                require(mode+' fresh-process execution',rc==0,rc)
            a=readj(out/'first_worker.json');b=readj(out/'repeat_worker.json');require('Identical pinned runtime',a['runtime']==b['runtime'],a['runtime'])
            for v in VARIANTS:require(v+' exact repeat prefix',a['variants'][v]==b['variants'][v],a['variants'][v]['state_sha256'])
            require('Matched E2c ablation initialization',len({a['variants'][v]['initialization_sha256'] for v in ('E2c','no_optical','no_derivatives')})==1,'identical weights')
            require('Matched sample order across variants',len({tuple(p for s in a['variants'][v]['steps'] for p in s['patches']) for v in VARIANTS})==1,'same first 8 batches')
            ep=readj(out/'full_epoch_smoke.json');require('Full epoch and validation',ep['train_batches']==54 and ep['train_patches']==107 and ep['validation_patches']==27 and ep['validation_valid_pixels']==1764644 and ep['validation_finite'],ep['validation_valid_pixels'])
            require('Exact epoch-boundary checkpoint resume',readj(out/'resume_smoke.json')['exact'] is True,'2 resumed batches')
            summary=dict(attempted_updates=a['attempted_updates']+b['attempted_updates'],actual_updates=a['actual_updates']+b['actual_updates'],variants=5,full_epoch_smoke=True,resume_exact=True)
        require('Temporary checkpoint cleanup',not Path(tmp).exists(),'temporary weights removed')
        status='TRAINING_SMOKE_PASS_PENDING_EVALUATOR'
    except Exception as e:
        gates.append(dict(gate='Execution',status='FAIL',detail=repr(e)));print(traceback.format_exc());(out/'traceback.txt').write_text(traceback.format_exc())
    finally:
        shutil.copyfile(__file__,out/'executed_audit.py');pd.DataFrame(gates).to_csv(out/'gate_results.csv',index=False)
        manifest=dict(phase='Phase-10.0C.2B',status=status,parent_manifest=str(C2A/'phase10_0C2A_core_manifest.json'),parent_sha256=C2A_SHA,design_sha256=DESIGN_SHA,failed_gates=[g['gate'] for g in gates if g['status']=='FAIL'],smoke_summary=summary,training_authorized=False,scientific_runs_started=0,test_arrays_loaded=False,historical_artifacts_modified=False,output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
        mp=out/'phase10_0C2B_smoke_manifest.json';writej(mp,manifest);print('\nSTATUS:',status,'\nRequired failures:',manifest['failed_gates'],'\nSmoke summary:',summary,'\nScientific training authorized: NO\nManifest:',mp,'\nManifest SHA-256:',sha(mp),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
    else:main()
