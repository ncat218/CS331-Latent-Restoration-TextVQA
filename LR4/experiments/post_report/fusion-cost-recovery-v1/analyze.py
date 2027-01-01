from pathlib import Path
import sys,json,gzip,collections
import numpy as np
P=Path(__file__).resolve().parent
O=P.parent/'completion-bench-v1'
sys.path.insert(0,str(O))
import completion_bench as b
from qlrg.evaluation import evaluator
sc=evaluator()
meta=b.read(O/'T04.json')
ims=b.IMAGES
truth={(x['image_id'],str(q['question_id'])):sc._compute_answer_scores(q['answers']) for x in ims for q in x['questions']}
data={}
for r in map(json.loads,gzip.open(O/'T04.jsonl.gz','rt')):
 k=r['image_id'],str(r['question_id'])
 assert r['score']==truth[k].get(sc.answer_processor(r['answer']),0.)
 assert k not in data.setdefault(r['arm'],{})
 data[r['arm']][k]=r['score']
assert len(data)==15 and all(v.keys()==truth.keys() for v in data.values())
keys=sorted(truth);groups=[k[0] for k in keys]
s={a:np.array([v[k]*100 for k in keys]) for a,v in data.items()}
out=dict(scoring_verified=52095,images=len(ims),questions=len(keys),train={})
out['extra_contrasts']={}
for arm in ['uniform','no_feature','no_reg','no_vqa']:
 d=O/'train'/arm;complete=b.read(d/'COMPLETE.json')
 assert b.file_hash(d/'final.pt')==complete['sha256'] and complete['examples']==62258 and complete['updates']==15565
 out['train'][arm]=dict(complete=complete,plan=b.read(d/'plan.json'))
 assert out['train'][arm]['plan']['hash']==b.read(b.BASE/'plan.json')['hash']
 for c in ['CLEAN','LR4','BLUR']:
  a=s[arm+'__'+c];ref=s['uniform__'+c];a0=s['A0__'+c]
  ci=b.bootstrap(a-ref,groups)
  out['extra_contrasts'][arm+'-'+c]=dict(vs_A0=b.bootstrap(a-a0,groups),vs_uniform=ci,
   rescue_01=int(((a==100)&(ref==0)).sum()),harm_10=int(((a==0)&(ref==100)).sum()),
   gain_full=int(((a==100)&(ref<100)).sum()),lose_full=int(((a<100)&(ref==100)).sum()))
  if arm!='uniform':
   old=next(r['ci'] for r in meta['contrasts'] if r['target']==arm+'__'+c)
   assert all(abs(old[k]-ci[k])<1e-8 for k in old)
 out['extra_contrasts'][arm+'-interaction']=b.bootstrap(s[arm+'__LR4']-s['uniform__LR4']-s[arm+'__CLEAN']+s['uniform__CLEAN'],groups)
b.write(P/'analysis.json',out)
print(json.dumps(out['extra_contrasts'],indent=1))
