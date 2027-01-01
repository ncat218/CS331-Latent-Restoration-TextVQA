"""Secondary clean-image paired accuracy supplement."""
from pathlib import Path
import json,csv
import numpy as np
from common16 import P
from postprocess16 import rows,write_csv,boot_ci,sign_p
def main():
 by={a:rows(P/'predictions/clean'/(a+'.jsonl')) for a in 'ABCDEF'}
 ids=list(by['A']);assert all(set(by[a])==set(ids) for a in 'ABCDEF')
 scores={a:np.asarray([by[a][q]['soft_accuracy'] for q in ids],float) for a in 'ABCDEF'}
 acc=[{'arm':a,'n':len(ids),'clean_soft_accuracy':float(scores[a].mean())} for a in 'ABCDEF']
 write_csv(P/'metrics/clean_accuracy_summary.csv',list(acc[0]),acc)
 comp=[]
 for i,(name,a,b) in enumerate([('C-A','C','A'),('F-B','F','B'),('E-A','E','A'),('D-B','D','B')]):
  d=scores[a]-scores[b];ci,_=boot_ci(d,2616+i)
  comp.append({'comparison':name,'diff':float(d.mean()),'ci95_low':ci[0],'ci95_high':ci[1],
   'p_signflip':sign_p(d,2616+i),'win':int((d>0).sum()),'loss':int((d<0).sum()),'tie':int((d==0).sum())})
 write_csv(P/'metrics/clean_paired_comparisons.csv',list(comp[0]),comp)
 lines=['','## Secondary clean-image check','','Same historical 1,000 questions, locked ROI, adapters trained only on blur radius 2. This check was not used for tuning.','',
 '| Arm | Clean soft accuracy |','|---|---:|']
 for z in acc:lines.append(f'| {z["arm"]} | {100*z["clean_soft_accuracy"]:.2f}% |')
 lines+=['','| Paired contrast | Difference (pp) | 95% CI (pp) |','|---|---:|---:|']
 for z in comp:lines.append(f'| {z["comparison"]} | {100*z["diff"]:+.2f} | [{100*z["ci95_low"]:+.2f}, {100*z["ci95_high"]:+.2f}] |')
 with (P/'final_report.md').open('a',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
 print('CLEAN_POSTPROCESS_COMPLETE',flush=True)
if __name__=='__main__':main()
