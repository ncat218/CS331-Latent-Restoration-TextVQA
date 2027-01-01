"""T01-T06. Immutable inputs, sequential stages, per-image restart, no feature cache."""
from pathlib import Path
import os,sys,time,json,gzip,math,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'mixture-20261214'
sys.path.insert(0,str(SRC/'source'))
import experiment as e
from support import read,write,bind,digest,file_hash,bootstrap,random_mask,seed_for,degrade
LOCK,CFG=e.setup(SRC)
TUAN=SRC.parents[2]
sys.path.insert(0,str(TUAN/'qlrg-restore2'))
IMAGES=read(SRC/'eval_manifest.json')['images']
assert len(IMAGES)==2195 and sum(len(i['questions']) for i in IMAGES)==3473
for key in ('train','eval'):
    assert digest(read(SRC/(key+'_manifest.json'))['images'])==LOCK[key+'_hash']
BASE=SRC/'train/LR4'
assert read(BASE/'COMPLETE.json')['binding']==digest([LOCK,'LR4'])
assert file_hash(BASE/'final.pt')==read(BASE/'COMPLETE.json')['sha256']


def net_for(model,name):
    if name=='S1b':return e.old_adapter(model,LOCK)
    path=ROOT/'train'/name
    assert file_hash(path/'final.pt')==read(path/'COMPLETE.json')['sha256']
    state=torch.load(path/'final.pt',map_location='cpu',weights_only=True)
    assert state['examples']==62258
    return e.adapter_for(model,LOCK,state['adapter']).eval().requires_grad_(False)


def emit(stage,rows,pairs,images=IMAGES):
    arms=sorted({r['arm'] for r in rows})
    result,*_=e.generic_report(rows,images,arms,pairs,stage,primary=pairs)
    result['protocol']=read(ROOT/'protocol.json')
    write(ROOT/(stage+'.json'),result)
    with gzip.open(ROOT/(stage+'.jsonl.gz'),'wt',encoding='utf8') as f:
        for row in rows:f.write(json.dumps(row)+'\n')


def cached(stage,callback):
    rows=[]
    for j,im in enumerate(IMAGES,1):
        dest=ROOT/'shards'/stage/(im['image_id']+'.json')
        if dest.exists():value=read(dest)
        else:
            value=dict(binding=digest(read(ROOT/'protocol.json')),rows=callback(im))
            write(dest,value)
        assert value['binding']==digest(read(ROOT/'protocol.json'))
        rows.extend(value['rows'])
        if j==3:
            assert rows and all(np.isfinite(r['score']) for r in rows)
            print('PILOT PASS',stage,'continuing full cohort',flush=True)
        if j%100==0:print(stage,j,len(IMAGES),flush=True)
    return rows


def record(model,batch,feature,im,q,arm):
    answer=e.predict(model,batch,feature)['answer']
    refs=scorer._compute_answer_scores(q['answers'])
    return dict(arm=arm,image_id=im['image_id'],question_id=str(q['question_id']),answer=answer,
        score=refs.get(scorer.answer_processor(answer),0.),visual_tokens=len(feature))


def timing(call,flops=False):
    from torch.utils.flop_counter import FlopCounterMode
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    if flops:
        with FlopCounterMode(display=False) as count:value=call()
        work=count.get_total_flops()
    else:value=call();work=None
    torch.cuda.synchronize()
    return value,dict(ms=(time.perf_counter()-start)*1000,registered_flops=work,
                      allocated_peak_bytes=torch.cuda.max_memory_allocated())


def t1(arm):
    from r2.sr import load_swinir,restore,weights_sha256
    model=e.model_for(LOCK)
    net=net_for(model,'S1b') if arm=='S1b' else None
    sr=load_swinir(model.device) if arm=='SwinIR' else None
    def pipeline(im,length):
        clean=e.load_image(LOCK,im)
        px=restore(sr,clean)[1] if sr is not None else degrade(clean,'LR4')
        b=model.prepare(px,im['questions'][0]['question'])
        x=model.encode(b)
        if net is not None:x=net(x,image_grid(b['image_grid_thw'][0].tolist()))[0].to(model.dtype)
        e.predict(model,b,x,length)
        return len(x)
    with torch.inference_mode():
        for i in range(3):pipeline(IMAGES[i],8)
        costs=[]
        for im in IMAGES[:40]:
            for rep in range(3):
                n,t=timing(lambda:pipeline(im,8))
                costs.append(dict(image_id=im['image_id'],visual_tokens=n,**t))
        flops=[timing(lambda:pipeline(im,8),True)[1]['registered_flops'] for im in IMAGES[:10]]
        write(ROOT/('T01_'+arm+'_cost.json'),dict(samples=costs,registered_flops=flops,
              p50_ms=float(np.median([x['ms'] for x in costs])),p95_ms=float(np.percentile([x['ms'] for x in costs],95)),
              total_parameters=sum(p.numel() for p in model.model.parameters())+
                  (sum(p.numel() for p in net.parameters()) if net else 0)+(sum(p.numel() for p in sr.parameters()) if sr else 0),
              module_parameters=sum(p.numel() for p in (net or sr).parameters()) if (net or sr) else 0,
              swinir_sha256=weights_sha256() if sr else None,
              note='Isolated process per arm. Three warmups, 40 identical images x3. Fixed 8-token decode. Load excluded. PIL preparation and encoder included. Registered FLOPs omit unsupported operators.'))
        def one(im):
            clean=e.load_image(LOCK,im)
            px=restore(sr,clean)[1] if sr is not None else degrade(clean,'LR4')
            b=model.prepare(px,im['questions'][0]['question']);x=model.encode(b)
            if net is not None:x=net(x,image_grid(b['image_grid_thw'][0].tolist()))[0].to(model.dtype)
            return [record(model,model.prepare(px,q['question']),x,im,q,arm) for q in im['questions']]
        rows=cached('T01_'+arm,one)
        write(ROOT/('T01_'+arm+'.json'),dict(rows=rows))


def t3():
    from selective import load_words
    words=load_words(LOCK,IMAGES);model=e.model_for(LOCK);cache=e.Cache(model,LOCK)
    eligible=[]
    def one(im):
        info=words[im['image_id']]
        if not info['valid']:return []
        cache.load(im,'LR4')
        mask=project(info['words'],cache.clean.size,cache.grid,'overlap',CFG['mask_overlap']).flatten()
        if not 0<mask.sum()<len(mask):return []
        eligible.append(im)
        base=cache.base
        features={'LR4':base,'CLEAN':cache.clean_feature}
        for key,m in [('text',mask)]+[('random'+str(s),random_mask(cache.grid,int(mask.sum()),seed_for(42,'oracle',s,im['image_id'])).flatten()) for s in range(3)]:
            assert int(m.sum())==int(mask.sum())
            x=base.clone();sel=torch.as_tensor(m,device=base.device)
            x[sel]=cache.clean_feature[sel];features[key]=x
        return [dict(record(model,cache.prompt(q['question']),x,im,q,a),replaced_tokens=int(mask.sum()) if a not in ('CLEAN','LR4') else (0 if a=='LR4' else len(mask))) for q in im['questions'] for a,x in features.items()]
    with torch.inference_mode():rows=cached('T03',one)
    ids={r['image_id'] for r in rows};images=[i for i in IMAGES if i['image_id'] in ids]
    pairs=[('text','LR4'),('text','CLEAN')]+[('text','random'+str(s)) for s in range(3)]
    emit('T03',rows,pairs,images)


def t5():
    from PIL import ImageFilter,Image
    model=e.model_for(LOCK);net=net_for(model,'S1b')
    def one(im):
        clean=e.load_image(LOCK,im);w,h=clean.size
        pixels={'LR2':clean.resize((max(1,w//2),max(1,h//2)),Image.Resampling.BICUBIC).resize(clean.size,Image.Resampling.BICUBIC),
                'LR8':clean.resize((max(1,w//8),max(1,h//8)),Image.Resampling.BICUBIC).resize(clean.size,Image.Resampling.BICUBIC),
                'BLUR4':clean.filter(ImageFilter.GaussianBlur(4))}
        out=[]
        for c,px in pixels.items():
            b=model.prepare(px,im['questions'][0]['question']);x=model.encode(b)
            y=net(x,image_grid(b['image_grid_thw'][0].tolist()))[0].to(model.dtype)
            for q in im['questions']:
                prompt=model.prepare(px,q['question'])
                for a,f in [('A0',x),('S1b',y)]:out.append(record(model,prompt,f,im,q,a+'__'+c))
        return out
    with torch.inference_mode():rows=cached('T05',one)
    emit('T05',rows,[('S1b__'+c,'A0__'+c) for c in ['LR2','LR8','BLUR4']])


def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]


def t6():
    raw=read(LOCK['paths']['textocr']);model=e.model_for(LOCK);net=net_for(model,'S1b')
    def one(im):
        meta=raw['imgs'].get(im['image_id'])
        if not meta or [meta['width'],meta['height']]!=im['size']:return []
        candidates=[raw['anns'][str(k)] for k in raw['imgToAnns'].get(im['image_id'],[]) if raw['anns'][str(k)]['utf8_string'].strip() not in ('','.')]
        if not candidates:return []
        ann=sorted(candidates,key=lambda a:digest([42,a['id']]))[0]
        xy=ann['points'];w,h=im['size']
        box=[round(1000*min(xy[0::2])/w),round(1000*min(xy[1::2])/h),round(1000*max(xy[0::2])/w),round(1000*max(xy[1::2])/h)]
        question='Read only the text inside the bounding box '+str(box)+'. Coordinates are normalized to 0-1000.'
        target=ann['utf8_string'].strip();out=[]
        clean=e.load_image(LOCK,im)
        for c in ['CLEAN','LR4','BLUR']:
            b=model.prepare(degrade(clean,c),question);x=model.encode(b);y=net(x,image_grid(b['image_grid_thw'][0].tolist()))[0].to(model.dtype)
            for a,f in [('A0',x),('S1b',y)]:
                ans=e.predict(model,b,f)['answer'].strip()
                out.append(dict(arm=a+'__'+c,image_id=im['image_id'],question_id=str(ann['id']),answer=ans,target=target,
                    score=float(ans.casefold()==target.casefold()),cer=edit(ans.casefold(),target.casefold())/max(len(target),1),visual_tokens=len(f)))
        return out
    with torch.inference_mode():rows=cached('T06',one)
    output={}
    for c in ['CLEAN','LR4','BLUR']:
        a=sorted([r for r in rows if r['arm']=='A0__'+c],key=lambda r:r['image_id'])
        b=sorted([r for r in rows if r['arm']=='S1b__'+c],key=lambda r:r['image_id'])
        assert [r['image_id'] for r in a]==[r['image_id'] for r in b]
        output[c]=dict(images=len(a),exact_gain=bootstrap([(y['score']-x['score'])*100 for x,y in zip(a,b)],[r['image_id'] for r in a]),
            cer_gain=bootstrap([y['cer']-x['cer'] for x,y in zip(a,b)],[r['image_id'] for r in a]),
            metrics={k:dict(exact_pct=float(np.mean([x['score'] for x in rr])*100),macro_cer=float(np.mean([x['cer'] for x in rr]))) for k,rr in [('A0',a),('S1b',b)]})
    write(ROOT/'T06.json',dict(conditions=output,note='Same one deterministic word/image, GT box in question, full image input, answer never supplied. Casefold exact and macro CER.'))
    with gzip.open(ROOT/'T06.jsonl.gz','wt') as f:
        for row in rows:f.write(json.dumps(row)+'\n')


def loss_ablation(arm):
    from qlrg.s1_model import teacher_forced_loss
    recipe=LOCK['recipe']
    def objective(model,net,cache,q,answer,r):
        y,d=net(cache.base,cache.grid)
        feat=F.mse_loss(y,cache.clean_feature.float())
        vqa=feat.new_zeros(())
        if arm!='no_vqa':
            tokens=model.processor.tokenizer.encode(answer,add_special_tokens=False)[:r['max_answer_tokens']]+[model.processor.tokenizer.eos_token_id]
            vqa=teacher_forced_loss(model,cache.prompt(q['question']),y.to(model.dtype),tokens)
        reg=(r['residual_weight']+(r['clean_residual_weight'] if cache.condition=='CLEAN' else 0))*d.square().mean()
        loss=vqa+(r['feature_weight']*feat if arm!='no_feature' else 0)+(reg if arm!='no_reg' else 0)
        return loss,dict(vqa=float(vqa.detach()),feature=float(feat.detach()),regularization=float(reg.detach()))
    plan,counts=e.plan_for(SRC,LOCK,'LR4')
    assert e.digest_plan(plan)==read(BASE/'plan.json')['hash']
    e.plan_for=lambda *_:(plan,counts)
    e.setup=lambda *_:(LOCK,CFG)
    e.objective=objective
    pilot=ROOT/'pilot'/arm;pilot.mkdir(parents=True,exist_ok=True)
    bind(pilot/'eval_manifest.json',dict(images=[read(SRC/'train_manifest.json')['images'][0]]))
    if arm!='no_vqa':e.probe(pilot)
    else:
        m=e.model_for(LOCK);n=e.adapter_for(m,LOCK);c=e.Cache(m,LOCK)
        c.load(read(pilot/'eval_manifest.json')['images'][0],'LR4')
        q=c.current
        objective(m,n,c,{},'',recipe)[0].backward()
        assert any(v.grad is not None and v.grad.norm()>0 for v in n.parameters())
        assert all(v.grad is None for v in m.model.parameters())
        del n,m,c
    import gc
    gc.collect();torch.cuda.empty_cache()
    print('PILOT PASS',arm,'training full',flush=True)
    e.train(ROOT,arm)


def t4eval():
    model=e.model_for(LOCK)
    nets={a:net_for(model,a) for a in ['uniform','no_vqa','no_feature','no_reg']}
    def one(im):
        out=[];clean=e.load_image(LOCK,im)
        for c in ['CLEAN','LR4','BLUR']:
            px=degrade(clean,c);b=model.prepare(px,im['questions'][0]['question']);x=model.encode(b);grid=image_grid(b['image_grid_thw'][0].tolist())
            features={a:n(x,grid)[0].to(model.dtype) for a,n in nets.items()}
            features['A0']=x
            for q in im['questions']:
                prompt=model.prepare(px,q['question'])
                for a,y in features.items():out.append(record(model,prompt,y,im,q,a+'__'+c))
        return out
    with torch.inference_mode():rows=cached('T04',one)
    emit('T04',rows,[(a+'__'+c,'uniform__'+c) for c in ['CLEAN','LR4','BLUR'] for a in ['no_vqa','no_feature','no_reg','A0']])


def summarize():
    rows=[]
    for a in ['A0','S1b','SwinIR']:rows.extend(read(ROOT/('T01_'+a+'.json'))['rows'])
    emit('T01',rows,[('S1b','A0'),('SwinIR','A0'),('SwinIR','S1b')])
    write(ROOT/'COMPLETE.json',dict(tasks=['T01','T02','T03','T04','T05','T06'],job=os.environ.get('SLURM_JOB_ID')))


if __name__=='__main__':
    import torch
    from torch.nn import functional as F
    from qlrg.grid_alignment import image_grid,project
    from qlrg.evaluation import evaluator
    stage=sys.argv[1]
    if stage=='check':
        from r2.sr import WEIGHTS
        assert WEIGHTS.is_file()
        assert edit('abc','adc')==1
        plan,_=e.plan_for(SRC,LOCK,'LR4')
        assert len(plan)==62258 and e.digest_plan(plan)==read(BASE/'plan.json')['hash']
        print('CHECK OK',len(IMAGES));sys.exit()
    assert os.environ.get('SLURM_JOB_ID')
    scorer=evaluator()
    if stage.startswith('T01_'):t1(stage[4:])
    elif stage=='T03':t3()
    elif stage=='T05':t5()
    elif stage=='T06':t6()
    elif stage.startswith('train_'):loss_ablation(stage[6:])
    elif stage=='T04':t4eval()
    elif stage=='summary':summarize()
