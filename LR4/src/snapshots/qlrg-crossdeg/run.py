"""One Python launcher: freeze source/config, make Slurm script, submit or resume."""
import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from core import digest, read, write


def orchestrate(run):
    from filelock import FileLock
    cfg=read(run/"config.json")
    source=Path(__file__).parent
    os.environ.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",
                      RAYON_NUM_THREADS="2",UV_CONCURRENT_DOWNLOADS="2",PYTHONDONTWRITEBYTECODE="1",
                      PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    active=[None]
    def signal_stop(*_):
        if active[0] is not None:
            is_train="train" in active[0].args
            active[0].send_signal(signal.SIGUSR1 if is_train else signal.SIGTERM)
            active[0].wait()
        raise SystemExit(99)
    signal.signal(signal.SIGUSR1,signal_stop)
    def stage(name,cmd,selector=False):
        marker=run/(name+".done.json")
        if marker.exists():print("SKIP",name,flush=True);return
        env=dict(os.environ)
        if selector:
            for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV"):env.pop(key,None)
            env["PYTHONPATH"]=cfg["selector_site_packages"]
            env["LD_PRELOAD"]=cfg["selector_libexpat"]
        print("START",name,time.strftime("%F %T"),flush=True)
        active[0]=subprocess.Popen(cmd,env=env)
        status=active[0].wait();active[0]=None
        if status:raise SystemExit(status)
        write(marker,{"command":cmd,"completed_utc":time.strftime("%FT%TZ",time.gmtime())})
    py=cfg["python"]; workflow=str(source/"workflow.py"); selector=str(source/"selector.py")
    with FileLock(str(run/".allocation.lock"),timeout=0):
        stage("prepare",[py,"-B",workflow,"prepare","--run",str(run),"--config",str(run/"config.json")])
        stage("selector_smoke",[cfg["selector_python"],"-B",selector,"--run",str(run),"--smoke"],True)
        stage("gpu_probe",[py,"-B",workflow,"probe","--run",str(run)])
        stage("selector_full",[cfg["selector_python"],"-B",selector,"--run",str(run)],True)
        # Get the requested no-retraining answer first, before spending any training budget.
        stage("old_transfer",[py,"-B",workflow,"evaluate","--run",str(run),"--models","A0","S1b_11305"])
        for domain in ("LR4","BLUR"):
            stage("train_"+domain,[py,"-B",workflow,"train","--run",str(run),"--domain",domain])
        stage("cross_eval",[py,"-B",workflow,"evaluate","--run",str(run)])
        stage("cost",[py,"-B",workflow,"cost","--run",str(run)])
        write(run/"COMPLETE.json",{"binding":digest(read(run/"binding.json")),
                                   "summary_sha256":__import__("core").file_hash(run/"summary.json"),
                                   "cost_sha256":__import__("core").file_hash(run/"cost.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path(__file__).with_name("config.json"))
    p.add_argument("--run",type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--inside",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    if args.inside:
        if not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("Inside stage needs Slurm")
        orchestrate(args.run.resolve());return
    if args.resume:
        run=args.resume.resolve();cfg=read(run/"config.json")
        if (run/"COMPLETE.json").exists():print("Already complete:",run);return
    else:
        cfg=read(args.config)
        run=(args.run or Path(__file__).parent/"runs"/(time.strftime("crossdeg-%Y%m%dT%H%M%SZ",time.gmtime()))).resolve()
        if run.exists():raise FileExistsError("Use --resume for an existing run")
        run.mkdir(parents=True)
        write(run/"config.json",cfg)
        for f in Path(__file__).parent.glob("*.py"):
            dest=run/"source"/f.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(f,dest)
    # Guard repeated submissions, including a pending job that has not acquired the allocation lock yet.
    record=run/"job_id.txt"
    if record.exists():
        query=subprocess.run(["squeue","-h","-j",record.read_text().strip(),"-o","%T"],capture_output=True,text=True)
        if query.stdout.strip():raise RuntimeError("This run already has an active/pending job: "+record.read_text())
    logs=run/"logs";logs.mkdir(exist_ok=True)
    batch=run/"crossdeg.sbatch"
    script="\n".join(["#!/usr/bin/env bash","set -euo pipefail",
                       "export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1",
                       "nvidia-smi", "exec "+shlex.join([cfg["python"],"-B",str(run/"source/run.py"),"--inside","--run",str(run)])])+"\n"
    batch.write_text(script,encoding="utf-8")
    cmd=["sbatch","--parsable","--job-name=qlrg-crossdeg","--account="+cfg["account"],"--partition="+cfg["partition"],
         "--qos="+cfg["qos"],"--gres="+cfg["gres"],"--cpus-per-task="+str(cfg["cpus"]),"--mem="+cfg["memory"],
         "--time="+cfg["time"],"--signal=B:USR1@180","--output="+str(logs/"%x-%j.out"),
         "--error="+str(logs/"%x-%j.err"),"--chdir="+str(run),str(batch)]
    print(shlex.join(cmd),flush=True)
    if args.dry_run:return
    job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
    record.write_text(job+"\n",encoding="utf-8")
    print("Submitted",job,"Run:",run,flush=True)


if __name__=="__main__":main()
