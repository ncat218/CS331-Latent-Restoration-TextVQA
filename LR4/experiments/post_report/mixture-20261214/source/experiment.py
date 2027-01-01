"""Frozen-Qwen runtime, checkpointed matched training, metrics and cost protocol."""
import argparse
import gc
import math
import os
import signal
import sys
import time
from pathlib import Path

from support import (MIX_CONDITIONS,MIX_MODELS,atomic_torch,bind,bootstrap,cluster_randomization,
                     degrade,digest,file_hash,holm,mix_plan,read,sparse_saves,validate_predictions,write)


def prepare(run,config,study):
    cfg=read(config);sys.path.insert(0,cfg['source_snapshot'])
    from qlrg.s1_manifests import read_s1_manifests,check_disjoint
    original=read(cfg['reference_run']);paths=original['shared']['paths'];model=original['shared']['model']
    manifests,hashes=read_s1_manifests(Path(original['dataset_dir']),Path(paths['textvqa']))
    check_disjoint(manifests.values())
    images=manifests['train_inner']['images'];evaluation=manifests[cfg['eval_split']]['images']
    if (len(images),sum(len(i['questions']) for i in images))!=(cfg['train_images'],31129):raise ValueError('Unexpected full training cohort')
    if (len(evaluation),sum(len(i['questions']) for i in evaluation))!=(cfg['eval_images'],cfg['eval_questions']):raise ValueError('Unexpected evaluation cohort')
    recipe=dict(original['config']);recipe.update(seed=cfg['seed'],epochs=cfg['epochs'],train_images='all')
    if (recipe['hidden'],recipe['spatial_blocks'],recipe['accumulate'],recipe['clean_fraction'])!=(224,2,4,0.4):raise ValueError('Changed 11305 recipe')
    source_files=['qlrg/s1_model.py','qlrg/s1_data.py','qlrg/qwen_wrapper.py','qlrg/grid_alignment.py','qlrg/feature_injection.py','qlrg/evaluation.py']
    lock=dict(study=study,config=cfg,paths=paths,model=model,recipe=recipe,manifest_hashes=hashes,
              train_hash=digest(images),eval_hash=digest(evaluation),reference_sha256=file_hash(cfg['reference_checkpoint']),
              source_hashes={f:file_hash(Path(cfg['source_snapshot'])/f) for f in source_files},
              worker_hashes={p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    if study=='selective':lock['textocr_sha256']=file_hash(paths['textocr'])
    run.mkdir(parents=True,exist_ok=True);bind(run/'binding.json',lock)
    bind(run/'train_manifest.json',dict(images=images));bind(run/'eval_manifest.json',dict(images=evaluation,split=cfg['eval_split']))
    write(run/'preflight.json',dict(train_images=len(images),train_questions=31129,epochs=recipe['epochs'],visits_per_train_arm=31129*recipe['epochs'],
                                   updates_per_train_arm=math.ceil(31129*recipe['epochs']/recipe['accumulate']),
                                   eval_images=len(evaluation),eval_questions=cfg['eval_questions'],split_disjoint=True,
                                   persistent_feature_cache=False,storage_estimate='JSON predictions + small checkpoints, approximately <2 GB; not user quota measurement'))
    print('PREPARED',study,run,flush=True)


def setup(run):
    locked=read(run/'binding.json');cfg=locked['config'];sys.path.insert(0,cfg['source_snapshot'])
    # Catch a changed shared snapshot on resume rather than silently mixing paths.
    for f,h in locked['source_hashes'].items():
        if file_hash(Path(cfg['source_snapshot'])/f)!=h:raise ValueError('Shared source changed: '+f)
    return locked,cfg


def load_image(locked,record):
    from qlrg.data import load_clean,verify_pillow
    verify_pillow()
    im,orientation,_=load_clean(Path(locked['paths']['textvqa'])/record['image_rel'],record['image_sha256'])
    if list(im.size)!=record['size'] or orientation!=record['exif_orientation']:raise ValueError('Changed image geometry')
    return im


def model_for(locked):
    import torch
    from qlrg.qwen_wrapper import Qwen
    torch.manual_seed(locked['recipe']['seed']);torch.backends.cuda.matmul.allow_tf32=False
    return Qwen(locked['model'],locked['paths']['hf_hub'])


def adapter_for(model,locked,state=None):
    import torch
    from qlrg.s1_model import VisualResidual
    torch.manual_seed(locked['recipe']['seed'])
    a=VisualResidual(model.model.config.text_config.hidden_size,locked['recipe']['hidden'],locked['recipe']['spatial_blocks']).to(model.device)
    if state is not None:a.load_state_dict(state,strict=True)
    return a


def old_adapter(model,locked):
    import torch
    path=locked['config']['reference_checkpoint']
    if file_hash(path)!=locked['reference_sha256']:raise ValueError('Reference checkpoint changed')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['arm']!='S1b' or state['examples']!=62258:raise ValueError('Wrong S1b checkpoint')
    return adapter_for(model,locked,state['adapter']).eval().requires_grad_(False)


class Cache:
    """Only one image's features remain resident. No NFS feature cache."""
    def __init__(self,model,locked):self.model,self.locked,self.current,self.condition=model,locked,None,None
    def load(self,image,condition):
        from qlrg.grid_alignment import image_grid
        from qlrg.qwen_wrapper import assert_aligned
        if self.current!=image['image_id']:
            self.clean=load_image(self.locked,image);self.question=image['questions'][0]['question']
            self.clean_batch=self.model.prepare(self.clean,self.question)
            self.clean_feature=self.model.encode(self.clean_batch).clone()
            self.current=image['image_id'];self.condition=None
        if condition!=self.condition:
            self.pixels=degrade(self.clean,condition)
            self.batch=self.model.prepare(self.pixels,self.question)
            assert_aligned(self.clean_batch,self.batch)
            self.base=self.clean_feature if condition=='CLEAN' else self.model.encode(self.batch).clone()
            self.grid=image_grid(self.batch['image_grid_thw'][0].tolist());self.condition=condition
    def prompt(self,question):
        p=self.model.prepare(self.pixels,question)
        import torch
        if not torch.equal(p['image_grid_thw'],self.batch['image_grid_thw']):raise ValueError('Question changed feature grid')
        return p


def objective(model,net,cache,q,answer,recipe):
    import torch
    from qlrg.s1_model import teacher_forced_loss
    restored,delta=net(cache.base,cache.grid)
    feature=torch.nn.functional.mse_loss(restored,cache.clean_feature.float())
    tokens=model.processor.tokenizer.encode(answer,add_special_tokens=False)[:recipe['max_answer_tokens']]
    tokens.append(model.processor.tokenizer.eos_token_id)
    vqa=teacher_forced_loss(model,cache.prompt(q['question']),restored.to(model.dtype),tokens)
    weight=recipe['residual_weight']+(recipe.get('clean_residual_weight',0) if cache.condition=='CLEAN' else 0)
    reg=weight*delta.square().mean()
    loss=vqa+recipe['feature_weight']*feature+reg
    return loss,dict(vqa=float(vqa.detach()),feature=float(feature.detach()),regularization=float(reg.detach()))


def plan_for(run,locked,domain):
    from qlrg.s1_data import training_examples
    return mix_plan(read(run/'train_manifest.json')['images'],locked['recipe']['epochs'],locked['recipe']['seed'],
                    locked['recipe']['clean_fraction'],domain,training_examples)


def train(run,domain):
    import torch
    from qlrg.s1_model import text_training
    locked,cfg=setup(run);model=model_for(locked);recipe=locked['recipe']
    plan,counts=plan_for(run,locked,domain)
    out=run/'train'/domain;out.mkdir(parents=True,exist_ok=True);key=digest([locked,domain]);final=out/'final.pt'
    if (out/'COMPLETE.json').exists():
        c=read(out/'COMPLETE.json')
        if c['binding']!=key or c['sha256']!=file_hash(final):raise ValueError('Invalid completed training')
        return
    bind(out/'exposures.json',counts)
    net=adapter_for(model,locked)
    init=digest({k:file_hash_bytes(v.detach().cpu().numpy().tobytes()) for k,v in net.state_dict().items()})
    bind(run/'initial_adapter.json',dict(sha256=init,parameters=sum(p.numel() for p in net.parameters())))
    optimizer=torch.optim.AdamW(net.parameters(),lr=recipe['learning_rate'],weight_decay=recipe['weight_decay'])
    cache=Cache(model,locked);offset=0;step=0;history=[];last=out/'last.pt'
    if last.exists():
        st=torch.load(last,map_location='cpu',weights_only=True)
        if st['binding']!=key or st['plan_hash']!=digest_plan(plan):raise ValueError('Changed checkpoint or sample sequence')
        net.load_state_dict(st['adapter']);optimizer.load_state_dict(st['optimizer']);offset=st['offset'];step=st['step'];history=st['history']
        torch.set_rng_state(st['rng']);torch.cuda.set_rng_state_all(st['cuda_rng'])
        if offset!=min(step*recipe['accumulate'],len(plan)):raise ValueError('Invalid checkpoint offset')
    plan_hash=digest_plan(plan)
    bind(out/'plan.json',dict(hash=plan_hash,visits=len(plan),updates=math.ceil(len(plan)/recipe['accumulate'])))
    total=math.ceil(len(plan)/recipe['accumulate']);saves=sparse_saves(total,cfg['checkpoint_writes_per_arm']);stop=[False]
    signal.signal(signal.SIGUSR1,lambda *_:stop.__setitem__(0,True))
    started=time.perf_counter();net.train()
    with text_training(model.model,True):
        while offset<len(plan):
            group=plan[offset:offset+recipe['accumulate']];optimizer.zero_grad(set_to_none=True);parts=dict(vqa=0.,feature=0.,regularization=0.)
            for im,q,condition,answer in group:
                cache.load(im,condition);loss,values=objective(model,net,cache,q,answer,recipe)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite train loss')
                (loss/len(group)).backward()
                for k,v in values.items():parts[k]+=v/len(group)
            norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),recipe['max_grad_norm'],error_if_nonfinite=True))
            if step==0 and (norm<=0 or any(p.grad is not None for p in model.model.parameters())):raise RuntimeError('Invalid frozen-backbone gradient path')
            optimizer.step();offset+=len(group);step+=1
            history.append(dict(step=step,visits=offset,grad_norm=norm,**parts))
            if step%250==0 or step in saves:print('TRAIN',domain,step,total,parts,flush=True)
            if step in saves or stop[0]:
                atomic_torch(last,dict(binding=key,plan_hash=plan_hash,adapter=net.state_dict(),optimizer=optimizer.state_dict(),
                                       offset=offset,step=step,history=history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
            if stop[0]:raise SystemExit(99)
    atomic_torch(final,dict(binding=key,domain=domain,adapter=net.state_dict(),examples=offset,updates=step,recipe=recipe))
    write(out/'history.json',history)
    write(out/'COMPLETE.json',dict(binding=key,sha256=file_hash(final),examples=offset,updates=step,seconds_this_session=time.perf_counter()-started,
                                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))


def digest_plan(plan):return digest([(im['image_id'],q['question_id'],c,a) for im,q,c,a in plan])
def file_hash_bytes(x):return __import__('hashlib').sha256(x).hexdigest()


def predict(model,batch,feature,length=None):
    if length is None:return model.generate(batch,feature)
    with model.replacement(batch,feature):
        return model.model.generate(**batch,do_sample=False,num_beams=1,use_cache=True,min_new_tokens=length,max_new_tokens=length,
                                    repetition_penalty=model.config['repetition_penalty'])


def write_result_tables(run,result,stem='summary'):
    write(run/(stem+'.json'),result)
    lines=['# '+result['study'],'',f"{result['images']} images / {result['questions']} questions, {result['split']}.",'',
           '| arm | Accuracy % | Tokens |','|---|---:|---:|']
    for a,r in sorted(result['accuracy'].items()):lines.append(f"| {a} | {r['accuracy_pct']:.3f} | {r['mean_visual_tokens']:.1f} |")
    lines+=['','| target minus reference | Delta pp [95% image-cluster CI] |','|---|---:|']
    for r in result['contrasts']:
        ci=r['ci'];lines.append(f"| {r['target']} - {r['reference']} | {ci['delta_pp']:+.3f} [{ci['ci_low']:+.3f}; {ci['ci_high']:+.3f}] |")
    if result.get('primary_eligible_contrasts'):
        lines+=['','## Primary contrasts on the common text-mask eligible cohort','','| Condition | text minus control | Delta pp [95% CI] | Holm p |','|---|---|---:|---:|']
        for r in result['primary_eligible_contrasts']:
            v=r['ci'];lines.append(f"| {r['condition']} | {r['reference']} | {v['delta_pp']:+.3f} [{v['ci_low']:+.3f}; {v['ci_high']:+.3f}] | {r['p_holm']:.5f} |")
    lines+=['','One training seed. Pointwise 95% CIs are not simultaneous; primary-family randomization p-values use Holm adjustment.',
            'No token pruning. Native full-image reader throughout. Ground-truth masks, if used, are diagnostic only.']
    (run/(stem+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8')


def generic_report(rows,images,expected,pairs,study,primary=()):
    import numpy as np
    by=validate_predictions(rows,images,expected);keys=sorted(next(iter(by.values())));groups=[k[0] for k in keys]
    scores={a:np.array([by[a][k]['score']*100 for k in keys]) for a in by}
    acc={a:dict(accuracy_pct=float(v.mean()),mean_visual_tokens=float(np.mean([r['visual_tokens'] for r in by[a].values()]))) for a,v in scores.items()}
    contrasts=[];ps=[]
    for target,ref in sorted(set(pairs)):
        delta=scores[target]-scores[ref];entry=dict(target=target,reference=ref,ci=bootstrap(delta,groups),improved=int((delta>0).sum()),worsened=int((delta<0).sum()))
        if (target,ref) in primary:entry['primary']=True;entry['p_raw']=cluster_randomization(delta,groups);ps.append(entry)
        contrasts.append(entry)
    for entry,p in zip(ps,holm([x['p_raw'] for x in ps])):entry['p_holm']=p
    return dict(study=study,split='val_inner',images=len(set(groups)),questions=len(keys),accuracy=acc,contrasts=contrasts,
                bootstrap_unit='image_id',bootstrap_resamples=10000),by,scores,keys,groups


def new_adapters(run,model,locked):
    import torch
    out={'A0':None,'S1b_11305':old_adapter(model,locked)}
    for domain in ('LR4','BLUR','MIX'):
        p=run/'train'/domain/'final.pt';c=read(p.parent/'COMPLETE.json')
        if c['binding']!=digest([locked,domain]) or c['sha256']!=file_hash(p):raise ValueError('Wrong trained checkpoint')
        st=torch.load(p,map_location='cpu',weights_only=True)
        out[domain]=adapter_for(model,locked,st['adapter']).eval().requires_grad_(False)
    return out


def measure_cost(run,locked,model,names,conditions,call,scope):
    import numpy as np
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    cfg=locked['config'];images=sorted(read(run/'eval_manifest.json')['images'],key=lambda im:digest([cfg['seed'],'cost',im['image_id']]))[:cfg['cost_images']]
    rows=[];binding=digest(locked)
    with torch.inference_mode():
        for index,im in enumerate(images):
            p=run/'cost_shards'/(im['image_id']+'.json')
            if p.exists():
                value=read(p)
                if value['binding']!=binding:raise ValueError('Changed cost shard')
            else:
                clean=load_image(locked,im);q=im['questions'][0];records=[]
                specs=[(n,c) for n in names for c in conditions]
                if index%2:specs.reverse()
                for n,c in specs:
                    px=degrade(clean,c)
                    for _ in range(2):call(im,px,q,n,c,cfg['fixed_decode_tokens'])
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();samples=[]
                    for _ in range(cfg['cost_repeats']):
                        torch.cuda.synchronize();t=time.perf_counter()
                        tokens,_=call(im,px,q,n,c,cfg['fixed_decode_tokens'])
                        torch.cuda.synchronize();samples.append((time.perf_counter()-t)*1000)
                    peak=torch.cuda.max_memory_allocated();flops=None
                    if index<cfg['flop_images']:
                        with FlopCounterMode(display=False) as counter:call(im,px,q,n,c,cfg['fixed_decode_tokens'])
                        flops=int(counter.get_total_flops())
                        if flops<=0:raise RuntimeError('Zero registered FLOPs')
                    records.append(dict(arm=n+'__'+c,latency_ms=samples,visual_tokens=tokens,
                                        registered_flops=flops,peak_cuda_allocated_bytes=peak))
                value=dict(binding=binding,rows=records);write(p,value)
            rows.extend(value['rows']);print('COST',index+1,len(images),flush=True)
    summary={}
    for a in sorted({r['arm'] for r in rows}):
        rs=[r for r in rows if r['arm']==a];ts=[t for r in rs for t in r['latency_ms']];fs=[r['registered_flops'] for r in rs if r['registered_flops'] is not None]
        summary[a]=dict(p50_ms=float(np.median(ts)),p95_ms=float(np.percentile(ts,95)),
                        registered_tflops=float(np.mean(fs))/1e12,mean_visual_tokens=float(np.mean([r['visual_tokens'] for r in rs])),
                        peak_cuda_allocated_bytes=max(r['peak_cuda_allocated_bytes'] for r in rs))
    result=dict(arms=summary,latency_images=len(images),flop_images=cfg['flop_images'],repeats=cfg['cost_repeats'],
                fixed_decode_tokens=cfg['fixed_decode_tokens'],scope=scope,
                caveat='Registered operator FLOPs, not TFLOP/s; excludes unsupported operators. All model weights loaded concurrently for evaluation; allocated peak is not isolated per-model residency.')
    write(run/'cost.json',result)
    lines=['# Cost: warmed full-image inference','','| Arm | p50 / p95 ms | Registered TFLOPs | Visual tokens |','|---|---:|---:|---:|']
    for a,r in summary.items():lines.append(f"| {a} | {r['p50_ms']:.2f} / {r['p95_ms']:.2f} | {r['registered_tflops']:.5f} | {r['mean_visual_tokens']:.1f} |")
    lines+=['',scope,'',result['caveat']];(run/'cost.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def probe(run):
    import torch
    from qlrg.grid_alignment import image_grid
    from qlrg.s1_model import text_training
    from torch.utils.flop_counter import FlopCounterMode
    locked,cfg=setup(run);model=model_for(locked);im=read(run/'eval_manifest.json')['images'][0];q=im['questions'][0];cache=Cache(model,locked);out={}
    for c in MIX_CONDITIONS:
        cache.load(im,c);batch=cache.prompt(q['question']);base=cache.base
        if not torch.equal(model.prefill_logits(batch),model.prefill_logits(batch,base)):raise RuntimeError('Identity prefill mismatch: '+c)
        with torch.inference_mode():
            zero=adapter_for(model,locked).eval();features,_=zero(base,cache.grid)
            if not torch.equal(features.to(model.dtype),base):raise RuntimeError('Nonzero initial residual')
        out[c]=dict(identity_exact=True,grid=list(cache.grid))
    for c in ('LR4','BLUR'):
        cache.load(im,c);net=adapter_for(model,locked)
        if cache.base.is_inference():raise RuntimeError('Inference tensor used in training')
        with text_training(model.model,True):
            loss,_=objective(model,net,cache,q,next(a for a in q['answers'] if a.strip()),locked['recipe']);loss.backward()
        n=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True))
        if n<=0 or any(p.grad is not None for p in model.model.parameters()):raise RuntimeError('Gradient probe failed')
        out[c]['grad_norm']=n;del loss,net
    with torch.inference_mode(),FlopCounterMode(display=False) as counter:
        batch=cache.prompt(q['question']);f=model.encode(batch);predict(model,batch,f,cfg['fixed_decode_tokens'])
    out['registered_flop_probe']=int(counter.get_total_flops())
    if out['registered_flop_probe']<=0:raise RuntimeError('FLOP probe failed')
    out['runtime']=dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),job_id=os.environ['SLURM_JOB_ID'],
                        trainable_backbone_parameters=sum(p.numel() for p in model.model.parameters() if p.requires_grad))
    write(run/'gpu_probe.json',out)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','probe','train','evaluate','cost'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--config',type=Path);p.add_argument('--study',choices=['selective','mixture'])
    p.add_argument('--domain',choices=['LR4','BLUR','MIX']);args=p.parse_args()
    if args.stage=='prepare':prepare(args.run,args.config,args.study);return
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU stage requires Slurm')
    locked,cfg=setup(args.run)
    if args.stage=='probe':probe(args.run)
    elif args.stage=='train':train(args.run,args.domain)
    elif locked['study']=='selective':
        import selective
        (selective.evaluate if args.stage=='evaluate' else selective.cost)(args.run)
    else:
        import mixture
        (mixture.evaluate if args.stage=='evaluate' else mixture.cost)(args.run)


if __name__=='__main__':main()
