"""Two independent grouped allocations; standard-library launcher on login."""
import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from support import digest,file_hash,read,write


def inside(run):
    from filelock import FileLock
    cfg=read(run/'config.json');study=read(run/'study.json')['study'];source=Path(__file__).parent
    os.environ.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                      TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    active=[None]
    def stop(*_):
        if active[0] is not None:
            active[0].send_signal(signal.SIGUSR1 if 'train' in active[0].args else signal.SIGTERM)
            active[0].wait()
        raise SystemExit(99)
    signal.signal(signal.SIGUSR1,stop)
    def stage(name,arguments):
        marker=run/(name+'.done.json')
        if marker.exists():print('SKIP',name,flush=True);return
        cmd=[cfg['python'],'-B',str(source/'experiment.py'),*arguments,'--run',str(run)]
        print('START',name,time.strftime('%F %T'),flush=True)
        active[0]=subprocess.Popen(cmd);status=active[0].wait();active[0]=None
        if status:raise SystemExit(status)
        write(marker,dict(command=cmd,utc=time.strftime('%FT%TZ',time.gmtime())))
    with FileLock(str(run/'.allocation.lock'),timeout=0):
        stage('prepare',['prepare','--config',str(run/'config.json'),'--study',study])
        stage('gpu_probe',['probe'])
        if study=='mixture':
            for domain in ('LR4','BLUR','MIX'):stage('train_'+domain,['train','--domain',domain])
        stage('evaluate',['evaluate']);stage('cost',['cost'])
        write(run/'COMPLETE.json',dict(binding=digest(read(run/'binding.json')),summary_sha256=file_hash(run/'summary.json'),cost_sha256=file_hash(run/'cost.json')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=['selective','mixture']);p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    p.add_argument('--run',type=Path);p.add_argument('--resume',type=Path);p.add_argument('--dry-run',action='store_true');p.add_argument('--inside',action='store_true')
    a=p.parse_args()
    if a.inside:
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Requires Slurm allocation')
        inside(a.run.resolve());return
    if a.resume:
        run=a.resume.resolve();cfg=read(run/'config.json');study=read(run/'study.json')['study']
    else:
        if not a.study:p.error('--study is required for a new run')
        study=a.study;cfg=read(a.config);run=(a.run or Path(__file__).parent/'runs'/(study+'-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()))).resolve()
        if run.exists():raise FileExistsError('Use --resume for existing experiment')
        run.mkdir(parents=True);write(run/'config.json',cfg);write(run/'study.json',dict(study=study))
        for f in Path(__file__).parent.glob('*.py'):
            (run/'source').mkdir(exist_ok=True);shutil.copy2(f,run/'source'/f.name)
    # Lock the check + sbatch + job-id transaction; guard even pending duplicate launches.
    import fcntl
    with (run/'.submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (run/'COMPLETE.json').exists():print('Already complete',run);return
        if (run/'job_id.txt').exists():
            jid=(run/'job_id.txt').read_text().strip()
            q=subprocess.run(['squeue','-h','-j',jid,'-o','%T'],capture_output=True,text=True)
            if q.stdout.strip():raise RuntimeError('Active/pending job already exists: '+jid)
        logs=run/'logs';logs.mkdir(exist_ok=True)
        batch=run/'run.sbatch'
        batch.write_text('#!/usr/bin/env bash\nset -euo pipefail\nnvidia-smi\nexec '+shlex.join([cfg['python'],'-B',str(run/'source/launch.py'),'--inside','--run',str(run)])+'\n',encoding='utf-8')
        name='qlrg-residual-probe' if study=='selective' else 'qlrg-mix-full'
        cmd=['sbatch','--parsable','--job-name='+name,'--account='+cfg['account'],'--partition='+cfg['partition'],'--qos='+cfg['qos'],
             '--gres='+cfg['gres'],'--cpus-per-task='+str(cfg['cpus']),'--mem='+cfg['memory'],'--time='+cfg[study+'_time'],
             '--signal=B:USR1@180','--output='+str(logs/'%x-%j.out'),'--error='+str(logs/'%x-%j.err'),'--chdir='+str(run),str(batch)]
        print(shlex.join(cmd),flush=True)
        if a.dry_run:return
        jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        (run/'job_id.txt').write_text(jid+'\n',encoding='utf-8');print('Submitted',jid,study,run,flush=True)


if __name__=='__main__':main()
