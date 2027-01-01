"""Evaluation of three freshly trained, budget-matched S1b restorers."""
import numpy as np
from support import (MIX_CONDITIONS,MIX_MODELS,bootstrap,degrade,digest,read,write)
from experiment import (generic_report,load_image,model_for,new_adapters,predict,setup,write_result_tables)


def evaluate(run):
    import torch
    from qlrg.evaluation import evaluator
    from qlrg.grid_alignment import image_grid
    locked,cfg=setup(run);images=read(run/'eval_manifest.json')['images'];model=model_for(locked)
    nets=new_adapters(run,model,locked);scorer=evaluator();rows=[];binding=digest(locked)
    with torch.inference_mode():
        for index,im in enumerate(images):
            path=run/'shards'/(im['image_id']+'.json')
            if path.exists():
                value=read(path)
                if value['binding']!=binding:raise ValueError('Stale mixture prediction shard')
            else:
                clean=load_image(locked,im);records=[];q0=im['questions'][0]['question']
                for c in MIX_CONDITIONS:
                    px=degrade(clean,c);b=model.prepare(px,q0);base=model.encode(b);grid=image_grid(b['image_grid_thw'][0].tolist())
                    if index<3 and not torch.equal(model.prefill_logits(b),model.prefill_logits(b,base)):raise RuntimeError('Mixture identity mismatch')
                    corrected={'A0':base}
                    for n,net in nets.items():
                        if net is not None:corrected[n]=net(base,grid)[0].to(model.dtype)
                    for q in im['questions']:
                        prompt=model.prepare(px,q['question']);refs=scorer._compute_answer_scores(q['answers'])
                        if not torch.equal(prompt['image_grid_thw'],b['image_grid_thw']):raise ValueError('Changed evaluation grid')
                        for n,f in corrected.items():
                            result=predict(model,prompt,f)
                            records.append(dict(arm=n+'__'+c,model=n,condition=c,image_id=im['image_id'],question_id=str(q['question_id']),
                                                answer=result['answer'],score=refs.get(scorer.answer_processor(result['answer']),0.),visual_tokens=base.shape[0]))
                value=dict(binding=binding,rows=records);write(path,value)
            rows.extend(value['rows'])
            if (index+1)%50==0:print('MIXTURE EVAL',index+1,len(images),flush=True)
    expected=[n+'__'+c for n in MIX_MODELS for c in MIX_CONDITIONS];pairs=[]
    for c in MIX_CONDITIONS:
        pairs.extend((n+'__'+c,'A0__'+c) for n in MIX_MODELS if n!='A0')
        pairs.extend(('MIX__'+c,n+'__'+c) for n in ['LR4','BLUR','S1b_11305'])
    primary=[('MIX__LR4','LR4__LR4'),('MIX__BLUR','BLUR__BLUR')]
    result,by,scores,keys,groups=generic_report(rows,images,expected,pairs,'Matched S1b: LR4 / Blur / mixed-domain training',primary)
    result['held_out_conditions']=['BLUR2_THEN_LR4','LR4_THEN_JPEG50']
    result['training_exposures']={n:read(run/'train'/n/'exposures.json') for n in ['LR4','BLUR','MIX']}
    result['interactions']=[]
    for n in ['LR4','BLUR','MIX','S1b_11305']:
        for c in MIX_CONDITIONS:
            if c=='CLEAN':continue
            x=(scores[n+'__'+c]-scores['A0__'+c])-(scores[n+'__CLEAN']-scores['A0__CLEAN'])
            result['interactions'].append(dict(model=n,condition=c,definition='gain degraded minus gain CLEAN',ci=bootstrap(x,groups)))
    result['robustness']={n:dict(mean_degraded_accuracy=float(np.mean([scores[n+'__'+c].mean() for c in MIX_CONDITIONS if c!='CLEAN'])),
                               worst_condition_accuracy=min(float(scores[n+'__'+c].mean()) for c in MIX_CONDITIONS if c!='CLEAN')) for n in MIX_MODELS}
    result['limitations']='One seed, two fixed single-degradation training operators. Held-out compositions are synthetic stress tests, not evidence of real-camera robustness. Historical 11305 is a reference, not the matched control. Final checkpoint after 2 epochs, no early stopping.'
    write_result_tables(run,result)


def cost(run):
    from experiment import measure_cost
    from qlrg.grid_alignment import image_grid
    locked,cfg=setup(run);model=model_for(locked);nets=new_adapters(run,model,locked)
    def call(im,px,q,n,c,length):
        batch=model.prepare(px,q['question']);base=model.encode(batch);grid=image_grid(batch['image_grid_thw'][0].tolist())
        f=base if nets[n] is None else nets[n](base,grid)[0].to(model.dtype)
        return int(base.shape[0]),predict(model,batch,f,length)
    measure_cost(run,locked,model,MIX_MODELS,MIX_CONDITIONS,call,
                 scope='Fresh full-image prepare + frozen vision + S1b if enabled + frozen LLM, native visual token count. No crop, detector, or selector.')
