"""Run CPU analysis once all locked NB16 supplementary artifacts are complete."""
import fcntl,json,subprocess,sys
from pathlib import Path
ROOT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1')

def ready():
 roi=ROOT/'roi_manifest.json';control=ROOT/'image_control_manifest.json'
 if not roi.is_file() or not control.is_file():return False
 n=len(json.loads(roi.read_text())['entries']);m=len(json.loads(control.read_text())['entries'])
 for a in 'ABCDEF':
  p=ROOT/'predictions'/f'confirm_{a}.jsonl'
  if not p.is_file() or sum(1 for _ in p.open())!=n:return False
  for variant in ('gray','other_image'):
   q=ROOT/'predictions'/f'control_{variant}_{a}.jsonl'
   if not q.is_file() or sum(1 for _ in q.open())!=m:return False
 return True

def main():
 (ROOT/'work').mkdir(exist_ok=True)
 with (ROOT/'work/analysis.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (ROOT/'metrics/confirmation_statistics.json').exists() and (ROOT/'metrics/image_control_statistics.json').exists():
   print('ANALYSIS_ALREADY_COMPLETE',flush=True);return
  if not ready():print('ANALYSIS_WAITING_FOR_COMPLETE_FILES',flush=True);return
  subprocess.run([sys.executable,str(ROOT/'analyze.py')],check=True)
if __name__=='__main__':main()
