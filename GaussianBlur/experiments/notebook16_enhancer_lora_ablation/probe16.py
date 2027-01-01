from common16 import *
cfg,c,ref,train,dev,e,geom=preflight_data()
model,processor,visual,info,targets=model_load(cfg)
enh=enhancer_load(cfg,ref)
z=train[0]
for mode in ('raw','enhanced'):
 model.train()
 for p in visual.parameters():assert not p.requires_grad
 model.zero_grad(set_to_none=True)
 torch.cuda.reset_peak_memory_stats()
 ce,tokens=loss(model,visual,processor,enh,z,geom,cfg,mode,debug=mode=='enhanced')
 print('FORWARD',mode,float(ce.detach()),tokens,flush=True)
 ce.backward()
 grads=[p.grad for n,p in model.named_parameters() if p.requires_grad]
 assert any(x is not None and torch.isfinite(x).all() and x.abs().sum()>0 for x in grads)
 assert all(p.grad is None for p in visual.parameters())
 assert all(p.grad is None for p in enh.parameters())
 print('GRAD_OK',mode,'peak_gb',torch.cuda.max_memory_allocated()/2**30,flush=True)
 model.zero_grad(set_to_none=True)
print('TRAIN_PROBE_OK',flush=True)
