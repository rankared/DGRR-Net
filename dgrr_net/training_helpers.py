"""Training-step and state helpers used for the three-seed DGRR-Net runs.

The function bodies below are copied unchanged from the executed helper module
(provenance/executed/smoke_helpers.py, SHA-256 03b54716...). Only that module's
path constants, subprocess smoke-test driver and entry point are omitted.
"""
import hashlib, json, random

def check(ok,msg):
    if not ok:raise RuntimeError(msg)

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
