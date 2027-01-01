"""Diagnostic, ground-truth text masks on the SAME frozen residual checkpoint."""
import time
from pathlib import Path
import numpy as np

from support import (POLICIES,SELECTIVE_CONDITIONS,bind,bootstrap,cluster_randomization,
                     degrade,digest,holm,random_mask,read,seed_for,write)
from experiment import (generic_report,load_image,model_for,old_adapter,predict,setup,write_result_tables)


def load_words(locked,images):
    raw=read(locked['paths']['textocr']);out={}
    for im in images:
        meta=raw['imgs'].get(im['image_id']);valid=bool(meta and [meta['width'],meta['height']]==im['size'])
        words=[]
        if valid:
            for ident in raw['imgToAnns'].get(im['image_id'],[]):
                pts=raw['anns'][str(ident)]['points']
                if len(pts)>=6 and len(pts)%2==0 and np.isfinite(pts).all():words.append({'polygon':list(zip(pts[::2],pts[1::2]))})
        out[im['image_id']]=dict(words=words,valid=valid)
    return out


def masks_for(info,size,grid,iid,cfg):
    from qlrg.grid_alignment import project,random_region
    mask=project(info['words'],size,grid,'overlap',cfg['mask_overlap'])
    k=int(mask.sum());n=mask.size
    masks={'text':mask,'nontext':~mask}
    modes={}
    for j in range(3):
        masks[f'random{j}']=random_mask(grid,k,seed_for(cfg['seed'],'random',j,iid))
        if k:
            translated,mode=random_region(mask,seed_for(cfg['seed'],'translated',j,iid))
        else:translated,mode=mask.copy(),'empty'
        if int(translated.sum())!=k:raise ValueError('Translation changed token budget')
        masks[f'translated{j}']=translated;modes[f'translated{j}']=mode
    return masks,dict(mask_valid=info['valid'],eligible=info['valid'] and 0<k<n,text_tokens=k,total_tokens=n,
                      text_fraction=k/n,translation_modes=modes)


def corrected(base,delta,policy,masks,meta):
    import torch
    if policy=='A0':return base,dict(corrected_fraction=0.,correction_norm_ratio=0.,realized_correction_norm_ratio=0.)
    # Missing annotation retains global S1b; record fallback and also report the common eligible cohort.
    if policy=='global' or not meta['mask_valid']:
        gate=torch.ones(base.shape[0],device=base.device)
    elif policy=='constant_fraction':gate=torch.full((base.shape[0],),meta['text_fraction'],device=base.device)
    elif policy=='constant_norm':
        text=torch.as_tensor(masks['text'].reshape(-1),device=base.device)
        norm=delta.square().sum().sqrt();numerator=delta[text].square().sum().sqrt()
        ratio=numerator/norm.clamp_min(1e-12)
        gate=torch.ones(base.shape[0],device=base.device)*ratio
    else:gate=torch.as_tensor(masks[policy].reshape(-1),device=base.device,dtype=delta.dtype)
    effective=delta*gate[:,None]
    norm_ratio=float(effective.norm()/delta.norm().clamp_min(1e-12))
    value=(base.float()+effective).to(base.dtype)
    full=(base.float()+delta).to(base.dtype).float()-base.float()
    realized=float((value.float()-base.float()).norm()/full.norm().clamp_min(1e-12))
    return value,dict(corrected_fraction=float(gate.mean()),correction_norm_ratio=norm_ratio,realized_correction_norm_ratio=realized)


def feature_errors(base,restored,clean,text):
    import torch
    mask=torch.as_tensor(text.reshape(-1),device=base.device)
    out={}
    for name,m in [('text',mask),('nontext',~mask)]:
        if m.any():
            out[name]=dict(tokens=int(m.sum()),base_mse=float((base[m].float()-clean[m].float()).square().mean()),
                           restored_mse=float((restored[m].float()-clean[m].float()).square().mean()))
    return out


def evaluate(run):
    import torch
    from qlrg.evaluation import evaluator
    from qlrg.grid_alignment import image_grid
    locked,cfg=setup(run);images=read(run/'eval_manifest.json')['images'];wordmap=load_words(locked,images)
    model=model_for(locked);net=old_adapter(model,locked);scorer=evaluator();rows=[];feature_rows=[]
    key=digest(locked)
    with torch.inference_mode():
        for i,im in enumerate(images):
            path=run/'shards'/(im['image_id']+'.json')
            if path.exists():
                value=read(path)
                if value['binding']!=key:raise ValueError('Changed selective shard')
            else:
                clean=load_image(locked,im);q0=im['questions'][0]['question'];cb=model.prepare(clean,q0);cf=model.encode(cb)
                records=[];features=[]
                for c in SELECTIVE_CONDITIONS:
                    px=degrade(clean,c);batch=model.prepare(px,q0);base=model.encode(batch);grid=image_grid(batch['image_grid_thw'][0].tolist())
                    if base.shape!=cf.shape:raise ValueError('Teacher/degraded grid mismatch')
                    if i<3 and not torch.equal(model.prefill_logits(batch),model.prefill_logits(batch,base)):raise RuntimeError('Selective injection parity failed')
                    _,delta=net(base,grid);masks,meta=masks_for(wordmap[im['image_id']],px.size,grid,im['image_id'],cfg)
                    selected={p:corrected(base,delta,p,masks,meta) for p in POLICIES}
                    for p,(f,stats) in selected.items():
                        features.append(dict(image_id=im['image_id'],condition=c,policy=p,**meta,**stats,
                                             errors=feature_errors(base,f,cf,masks['text'])))
                    for q in im['questions']:
                        prompt=model.prepare(px,q['question'])
                        if not torch.equal(prompt['image_grid_thw'],batch['image_grid_thw']):raise ValueError('Changed question grid')
                        refs=scorer._compute_answer_scores(q['answers'])
                        for p,(f,stats) in selected.items():
                            result=predict(model,prompt,f)
                            records.append(dict(arm=p+'__'+c,image_id=im['image_id'],question_id=str(q['question_id']),condition=c,policy=p,
                                                answer=result['answer'],score=refs.get(scorer.answer_processor(result['answer']),0.),
                                                visual_tokens=base.shape[0],eligible=meta['eligible'],mask_valid=meta['mask_valid'],**stats))
                value=dict(binding=key,rows=records,feature_metrics=features);write(path,value)
            rows.extend(value['rows']);feature_rows.extend(value['feature_metrics'])
            if (i+1)%50==0:print('SELECTIVE',i+1,len(images),flush=True)
    expected=[p+'__'+c for p in POLICIES for c in SELECTIVE_CONDITIONS]
    pairs=[]
    for c in SELECTIVE_CONDITIONS:
        pairs.extend((p+'__'+c,'global__'+c) for p in POLICIES if p!='global')
        pairs.extend((p+'__'+c,'A0__'+c) for p in POLICIES if p!='A0')
    result,by,scores,keys,groups=generic_report(rows,images,expected,pairs,'Residual location diagnostic (GT masks, checkpoint 11305)')
    # Same eligible cohort in all policies, chosen only by annotation geometry, never by answers/scores.
    eligible=[j for j,k in enumerate(keys) if by['text__LR4'][k]['eligible']]
    result['eligible_questions']=len(eligible);result['mask_unavailable_questions']=sum(not by['text__LR4'][k]['mask_valid'] for k in keys)
    primary=[]
    for c in ('LR4','BLUR'):
        use=np.array(eligible);g=[groups[j] for j in eligible]
        if not len(use):raise ValueError('No text mask eligible cohort')
        for ref in ('constant_norm','random_mean','translated_mean'):
            rv=np.mean([scores[ref.replace('_mean',str(j))+'__'+c][use] for j in range(3)],axis=0) if ref.endswith('_mean') else scores[ref+'__'+c][use]
            d=scores['text__'+c][use]-rv
            primary.append(dict(condition=c,target='text',reference=ref,questions=len(use),ci=bootstrap(d,g),p_raw=cluster_randomization(d,g)))
    for r,p in zip(primary,holm([r['p_raw'] for r in primary])):r['p_holm']=p
    result['primary_eligible_contrasts']=primary
    result['mask_scope']='GT TextOCR word polygons (not answer-specific), overlap .05. Same random masks across conditions; translated control may report sampled/no-alternative fallback.'
    result['interpretation']='Masking a global-trained residual diagnoses this checkpoint only; it does not settle the potential of a separately trained selective restorer. Constant_norm matches pre-cast L2 correction magnitude; actual BF16-cast correction norm is also reported. Constant_fraction matches mean gate mass.'
    result['mask_statistics']={}
    for c in SELECTIVE_CONDITIONS:
        for p in POLICIES:
            rs=[r for r in feature_rows if r['condition']==c and r['policy']==p and r['eligible']]
            result['mask_statistics'][p+'__'+c]={k:float(np.mean([r[k] for r in rs])) for k in ['text_fraction','corrected_fraction','correction_norm_ratio','realized_correction_norm_ratio']}
    write(run/'feature_metrics.json',feature_rows);write_result_tables(run,result)


def cost(run):
    import torch
    from qlrg.grid_alignment import image_grid
    from experiment import measure_cost
    locked,cfg=setup(run);model=model_for(locked);net=old_adapter(model,locked)
    images=read(run/'eval_manifest.json')['images'];wordmap=load_words(locked,images)
    # Prepare geometry outside the measured pass. These are oracle/provided masks, not detector cost.
    def call(im,px,q,p,c,length):
        batch=model.prepare(px,q['question']);base=model.encode(batch);grid=image_grid(batch['image_grid_thw'][0].tolist())
        if p=='A0':f=base
        else:
            _,delta=net(base,grid);masks,meta=masks_for(wordmap[im['image_id']],px.size,grid,im['image_id'],cfg)
            f,_=corrected(base,delta,p,masks,meta)
        output=predict(model,batch,f,length)
        return int(base.shape[0]),output
    measure_cost(run,locked,model,POLICIES,SELECTIVE_CONDITIONS,call,
                 scope='GT word-mask projection included, annotation load excluded; no learned detector/gate. All visual tokens retained. Registered FLOPs include dense restorer, not sparse execution.')
