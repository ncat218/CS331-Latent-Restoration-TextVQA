"""Lock retrospective image controls before running blank/swapped image inference."""
import hashlib,json,random
from pathlib import Path
ROOT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1')
NB16=ROOT.parent/'notebook16_enhancer_lora_ablation'

def readrows(path):return {int(z['question_id']):z for z in map(json.loads,Path(path).read_text().splitlines())}
def main():
 base={int(z['question_id']):z for z in json.loads((NB16/'input/evaluation_manifest.json').read_text())['entries']}
 b=readrows(NB16/'predictions/B.jsonl');f=readrows(NB16/'predictions/F.jsonl')
 assert set(base)==set(b)==set(f) and len(base)==1000
 changed=[q for q in sorted(base) if b[q]['prediction']!=f[q]['prediction']]
 unchanged=[q for q in sorted(base) if b[q]['prediction']==f[q]['prediction']]
 groups={'improved':[],'worsened':[],'score_tied_answer_changed':[]}
 for q in changed:
  diff=f[q]['soft_accuracy']-b[q]['soft_accuracy']
  groups['improved' if diff>0 else 'worsened' if diff<0 else 'score_tied_answer_changed'].append(q)
 rng=random.Random(1616)
 for vals in groups.values():rng.shuffle(vals)
 rng.shuffle(unchanged)
 selected=groups['improved'][:40]+groups['worsened'][:40]+groups['score_tied_answer_changed'][:40]+unchanged[:80]
 assert len(selected)==200 and len(set(selected))==200
 ids=sorted(base);index={q:i for i,q in enumerate(ids)}
 entries=[]
 for q in selected:
  donor=ids[(index[q]+317)%len(ids)]
  assert donor!=q and base[donor]['image_id']!=base[q]['image_id']
  entries.append({'question_id':q,'image_id':base[q]['image_id'],'donor_question_id':donor,
   'donor_image_id':base[donor]['image_id'],'changed_B_F':q in changed,'score_group':('improved' if f[q]['soft_accuracy']>b[q]['soft_accuracy'] else 'worsened' if f[q]['soft_accuracy']<b[q]['soft_accuracy'] else 'answer_changed_score_tied' if q in changed else 'answer_unchanged')})
 obj={'entries':entries,'selection':'seeded 40 improved, 40 worsened, 40 answer-changed score-tied, 80 answer-unchanged' ,
  'seed':1616,'donor_mapping':'index plus 317 modulo 1000 in sorted historical question IDs',
  'n_changed':120,'n_unchanged':80,'retrospective_selection':True,
  'not_ground_truth':'blank/swapped persistence is a proxy, not a visual correctness label'}
 p=ROOT/'image_control_manifest.json';p.write_text(json.dumps(obj,indent=2)+'\n')
 print('CONTROL_LOCKED',len(entries),120,80,hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':main()
