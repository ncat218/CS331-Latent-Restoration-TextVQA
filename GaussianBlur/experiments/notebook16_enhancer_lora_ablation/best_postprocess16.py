"""Secondary dev-selected checkpoint comparison, separate from fixed step-800 primary."""
import json
from pathlib import Path
import numpy as np
from common16 import P
from postprocess16 import rows,write_csv,boot_ci
def main():
 primary={a:rows(P/'predictions'/(a+'.jsonl')) for a in 'AB'}
 best={a:rows(P/'predictions'/('best_'+a+'.jsonl')) for a in 'CDEF'}
 ids=list(primary['A'])
 assert all(set(z)==set(ids) for z in [*primary.values(),*best.values()])
 score={**{a:np.asarray([primary[a][q]['soft_accuracy'] for q in ids]) for a in 'AB'},
        **{a:np.asarray([best[a][q]['soft_accuracy'] for q in ids]) for a in 'CDEF'}}
 selections={a:json.loads((P/'predictions'/('best_'+a+'_complete.json')).read_text()) for a in ('raw','enhanced')}
 out=[]
 for i,(name,a,b) in enumerate([('best_C-A','C','A'),('best_F-B','F','B'),('best_F-best_C','F','C')]):
  d=score[a]-score[b];ci,_=boot_ci(d,4616+i)
  out.append({'comparison':name,'diff':float(d.mean()),'ci95_low':ci[0],'ci95_high':ci[1]})
 write_csv(P/'metrics/dev_best_comparisons.csv',list(out[0]),out)
 lines=['','## Secondary: checkpoint chosen by internal dev loss','','Checkpoint selection used 100 image-disjoint train-split dev questions, never the historical evaluation scores. Primary findings above remain fixed step 800.','',
  '| Adapter | Dev-selected step | Dev answer-token CE |','|---|---:|---:|']
 for a,z in selections.items():lines.append(f'| {a} | {z["best_step"]} | {z["dev_ce"]:.4f} |')
 lines+=['','| Contrast | Difference (pp) | 95% CI (pp) |','|---|---:|---:|']
 for z in out:lines.append(f'| {z["comparison"]} | {100*z["diff"]:+.2f} | [{100*z["ci95_low"]:+.2f}, {100*z["ci95_high"]:+.2f}] |')
 with (P/'final_report.md').open('a',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
 print('BEST_POSTPROCESS_COMPLETE',flush=True)
if __name__=='__main__':main()
