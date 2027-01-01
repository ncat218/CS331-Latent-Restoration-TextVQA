"""Reuse the verified Vision-RL2 ROI head on each current image condition."""
import argparse
import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path

from core import CONDITIONS, bind, degrade, digest, padded_box, ranked, read, write


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("Selector must run in a GPU allocation")
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    locked=read(args.run/"binding.json"); cfg=locked["config"]
    sys.path.insert(0,cfg["source_snapshot"])
    sys.path.insert(0,cfg["selector_repo"])
    from qlrg.data import load_clean,verify_pillow
    verify_pillow()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    spec=importlib.util.spec_from_file_location("pinned_visionrl_worker",cfg["selector_worker"])
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    selector=worker.Selector(Path(cfg["selector_vendor"]),Path(cfg["selector_checkpoint"]),Path(cfg["selector_processor"]))
    images=read(args.run/"eval_manifest.json")["images"]
    cost_images=ranked(images,cfg["seed"]+100)[:cfg["latency_images"]]
    profile_keys={(im["image_id"],str(im["questions"][0]["question_id"])) for im in cost_images}
    if args.smoke:images=images[:2]
    for condition in CONDITIONS:
        out=args.run/"selector"/condition
        binding=digest([locked,condition])
        bind(out/"binding.json",{"binding":binding})
        clean,_,_=load_clean(Path(locked["paths"]["textvqa"])/images[0]["image_rel"],images[0]["image_sha256"])
        px=degrade(clean,condition)
        text=locked["model"]["prompt"].format(question=images[0]["questions"][0]["question"])
        for _ in range(2):selector.locate(px,text)
        for i,im in enumerate(images):
            path=out/(str(im["image_id"])+".json")
            if path.exists():
                old=read(path)
                if old["binding"]!=binding or set(old["questions"])!={str(q["question_id"]) for q in im["questions"]}:
                    raise ValueError("Stale/incomplete ROI shard")
                continue
            clean,orientation,_=load_clean(Path(locked["paths"]["textvqa"])/im["image_rel"],im["image_sha256"])
            if orientation!=im["exif_orientation"] or list(clean.size)!=im["size"]:raise ValueError("Changed geometry")
            pixels=degrade(clean,condition); results={}
            for q in im["questions"]:
                text=locked["model"]["prompt"].format(question=q["question"])
                torch.cuda.synchronize(); start=time.perf_counter()
                value=selector.locate(pixels,text)
                torch.cuda.synchronize(); seconds=time.perf_counter()-start
                entry={"raw_box":value["box"],"box":padded_box(value["box"],pixels.size),
                       "selector_seconds":seconds,"registered_selector_flops":None}
                if (im["image_id"],str(q["question_id"])) in profile_keys:
                    # Separate warmed timing from the instrumentation pass.
                    measured=[];repeat_equal=[]
                    for _ in range(cfg["latency_repeats"]):
                        torch.cuda.synchronize();start=time.perf_counter()
                        repeat=selector.locate(pixels,text)
                        torch.cuda.synchronize();measured.append(time.perf_counter()-start)
                        repeat_equal.append(repeat["box"]==value["box"])
                    entry["selector_seconds"]=sorted(measured)[len(measured)//2]
                    entry["selector_latency_seconds"]=measured
                    entry["repeat_roi_equal"]=all(repeat_equal)
                    try:
                        with FlopCounterMode(display=False) as counter:selector.locate(pixels,text)
                        entry["registered_selector_flops"]=int(counter.get_total_flops())
                        if entry["registered_selector_flops"]<=0:raise RuntimeError("No selector FLOPs counted")
                    except (NotImplementedError,RuntimeError) as exc:
                        entry["registered_selector_flops"]=None
                        entry["flop_error"]=str(exc)
                results[str(q["question_id"])]=entry
            write(path,dict(binding=binding,image_id=im["image_id"],image_sha256=im["image_sha256"],
                            source_pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),condition=condition,
                            questions=results))
            if (i+1)%100==0 or i+1==len(images):print("ROI",condition,i+1,len(images),flush=True)
        write(out/"profile.json",dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                                     condition=condition,binding=binding))


if __name__=="__main__":main()
