"""Exploratory question-family and paired changed-answer review."""
from __future__ import annotations
import csv,re,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from common16 import P
from postprocess16 import write_csv,boot_ci
def family(q):
 s=q.casefold()
 if re.search(r'\b(how many|number|digit|price|cost|time|date|year)\b',s):return 'number_time_count'
 if re.search(r'\b(colou?r|shade)\b',s):return 'color'
 if re.search(r'\b(written|word|text|letter|spell|read|sign|label|say)\b',s):return 'explicit_text'
 return 'other'
def main():
 with (P/'metrics/per_question_results.csv').open(newline='',encoding='utf8') as f:x=list(csv.DictReader(f))
 assert len(x)==1000
 groups=defaultdict(list)
 for z in x:groups[family(z['question'])].append(z)
 out=[]
 for i,(name,g) in enumerate(sorted(groups.items())):
  row={'question_family':name,'n':len(g)}
  for title,a,b in [('C_minus_A','C','A'),('F_minus_B','F','B'),('D_minus_C','D','C'),('E_minus_F','E','F')]:
   d=np.asarray([float(z['score_'+a])-float(z['score_'+b]) for z in g])
   ci,_=boot_ci(d,3616+i)
   row[title]=float(d.mean());row[title+'_ci_low']=ci[0];row[title+'_ci_high']=ci[1]
  out.append(row)
 write_csv(P/'metrics/question_subgroups.csv',list(out[0]),out)
 changed=[]
 for z in x:
  d=float(z['score_F'])-float(z['score_B'])
  if d:
   changed.append({'question_id':z['question_id'],'image_id':z['image_id'],'question':z['question'],
    'answers_json':z['answers_json'],'pred_B':z['pred_B'],'score_B':z['score_B'],
    'pred_F':z['pred_F'],'score_F':z['score_F'],'F_minus_B':d,
    'question_family':family(z['question'])})
 changed.sort(key=lambda z:(-abs(z['F_minus_B']),int(z['question_id'])))
 write_csv(P/'metrics/changed_cases_F_vs_B.csv',list(changed[0]) if changed else ['question_id','image_id','question','answers_json','pred_B','score_B','pred_F','score_F','F_minus_B','question_family'],changed)
 lines=['','## Exploratory question families','',
  'Family labels below use question keywords only; they are not human ground truth. Intervals are descriptive and no subgroup hypothesis was prespecified.','',
  '| Family | n | C?A (pp) | F?B (pp) |','|---|---:|---:|---:|']
 for z in out:lines.append(f'| {z["question_family"]} | {z["n"]} | {100*z["C_minus_A"]:+.2f} | {100*z["F_minus_B"]:+.2f} |')
 lines+=['','The full paired answer changes are in `metrics/changed_cases_F_vs_B.csv`. Whether changes reflect improved visual reading or learned answer priors cannot be resolved from keyword groups and predictions alone; image-level verification or a dedicated image-control experiment is needed.']
 with (P/'final_report.md').open('a',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
 print('SUBGROUP_POSTPROCESS_COMPLETE',len(changed),flush=True)
if __name__=='__main__':main()
