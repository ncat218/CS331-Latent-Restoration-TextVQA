"""One Slurm allocation, sequential restartable stages, independent failures retained."""
from pathlib import Path
import os,sys,subprocess,time
ROOT=Path(__file__).resolve().parent
import completion_bench as b
STAGES=[('T01_A0','completion_bench.py'),('T01_S1b','completion_bench.py'),('T01_SwinIR','completion_bench.py'),
        ('T03','completion_bench.py'),('T05','completion_bench.py'),('T06','completion_bench.py'),
        *[(s,'completion_bench.py') for s in ['train_uniform','train_no_feature','train_no_reg','train_no_vqa','T04']],
        ('run','fusion_live_cost.py'),('summary','completion_bench.py')]
errors=[]
for stage,script in STAGES:
    marker=ROOT/'done'/(stage+'.json')
    if marker.exists():continue
    for file,sha in b.read(ROOT/'protocol.json')['sources'].items():
        if b.file_hash(file)!=sha:raise RuntimeError('Source changed '+file)
    if stage=='T04' and any(not (ROOT/'train'/a/'COMPLETE.json').exists() for a in ['uniform','no_feature','no_reg','no_vqa']):
        errors.append(stage);continue
    if stage=='summary' and errors:continue
    print('START',stage,time.strftime('%FT%T'),flush=True)
    result=subprocess.run([sys.executable,'-B','-u',str(ROOT/script),stage],cwd=ROOT)
    if result.returncode:
        errors.append(stage)
        b.write(ROOT/'errors.json',dict(stages=errors))
        continue
    b.write(marker,dict(stage=stage,job_id=os.environ.get('SLURM_JOB_ID'),utc=time.strftime('%FT%TZ',time.gmtime())))
    if stage.startswith('train_'):
        directory=ROOT/'train'/stage[6:]
        if b.file_hash(directory/'final.pt')==b.read(directory/'COMPLETE.json')['sha256']:
            last=directory/'last.pt'
            if last.is_file() and not last.is_symlink() and last.resolve().is_relative_to(ROOT.resolve()):
                last.unlink()
if errors:raise SystemExit('Failed stages '+repr(errors))
