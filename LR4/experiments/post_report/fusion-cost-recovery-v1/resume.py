from pathlib import Path
import os,sys,time,subprocess
R=Path(__file__).resolve().parent
O=R.parent/'completion-bench-v1'
sys.path.insert(0,str(O))
import completion_bench as b
binding=b.read(O/'protocol.json')
for file,sha in binding['sources'].items():assert b.file_hash(file)==sha,file
stages=['T01_A0','T01_S1b','T01_SwinIR','T03','T05','T06','train_uniform','train_no_feature','train_no_reg','train_no_vqa','T04']
assert all((O/'done'/(s+'.json')).is_file() for s in stages)
b.bind(R/'binding.json',dict(original=b.digest(binding),source=b.file_hash(R/'SHA256'),completed=stages))
if not (R/'T02.json').exists():
 subprocess.run([sys.executable,'-B','-u',str(R/'fusion_live_cost.py'),'run'],check=True)
v=b.read(R/'T02.json')
assert len(v['samples'])==240
assert all(v['summary'][mode]['p50_ms']>0 for mode in ['fair','native'])
b.bind(O/'T02.json',dict(v,recovery_run=str(R),recovery_sha256=b.file_hash(R/'T02.json')))
b.write(O/'done/run.json',dict(stage='run',job_id=os.environ['SLURM_JOB_ID'],recovery_run=str(R)))
subprocess.run([sys.executable,'-B','-u',str(O/'completion_bench.py'),'summary'],cwd=O,check=True)
b.write(R/'COMPLETE.json',dict(job=os.environ['SLURM_JOB_ID'],T02=b.file_hash(R/'T02.json'),original_T04=b.file_hash(O/'T04.json'),utc=time.time()))
