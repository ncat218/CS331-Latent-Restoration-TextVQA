"""Read-only NB16 supplement status."""
import json,subprocess
from pathlib import Path
P=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1')
def count(path):return sum(1 for _ in path.open()) if path.exists() else 0
def state(job):
 try:
  cmd=f'source /etc/profile; squeue -h -j {int(job)} -o %T'
  out=subprocess.run(['bash','-lc',cmd],capture_output=True,text=True,check=True).stdout.strip()
  if out:return out
  cmd=f'source /etc/profile; sacct -j {int(job)} -n -X -o State'
  out=subprocess.run(['bash','-lc',cmd],capture_output=True,text=True,check=True).stdout.strip()
  return out.splitlines()[0].strip() if out else 'NOT_FOUND'
 except Exception as e:return 'UNKNOWN:'+str(e)
def main():
 for job,name in [(221768,'ROI'),(221790,'Image control')]:print(name,job,state(job))
 jobs=P/'audit/evaluation_jobs.json'
 if jobs.exists():
  for name,z in json.loads(jobs.read_text()).items():print('Confirmation',name,z['job_id'],state(z['job_id']))
 print('ROI manifest', (P/'roi_manifest.json').exists())
 for a in 'ABCDEF':
  print(a,'confirmation',count(P/'predictions'/f'confirm_{a}.jsonl'),
   'gray',count(P/'predictions'/f'control_gray_{a}.jsonl'),
   'other',count(P/'predictions'/f'control_other_image_{a}.jsonl'))
 print('statistics',(P/'metrics/confirmation_statistics.json').exists(),(P/'metrics/image_control_statistics.json').exists())
if __name__=='__main__':main()
