"""GPU stages. Existing frozen Qwen/S1b code is imported from a recorded snapshot."""
import argparse
import gc
import io
import math
import os
import signal
import sys
import time
from functools import lru_cache
from pathlib import Path

from core import (BUDGETS, CONDITIONS, LAYOUTS, MODELS, arm, bind, cohort, degrade,
                  digest, file_hash, padded_box, ranked, read, schedule, summarize, write)


def setup(run):
    locked = read(run / "binding.json")
    cfg = locked["config"]
    sys.path.insert(0, cfg["source_snapshot"])
    return locked, cfg


def prepare(run, config):
    cfg = read(config)
    sys.path.insert(0, cfg["source_snapshot"])
    from qlrg.s1_manifests import read_s1_manifests
    original = read(cfg["reference_run"])
    paths, model = original["shared"]["paths"], original["shared"]["model"]
    manifests, hashes = read_s1_manifests(Path(original["dataset_dir"]), Path(paths["textvqa"]))
    selected = cohort(manifests, cfg["train_images"], cfg["seed"])
    if cfg["questions_per_image"] != 1: raise ValueError("This study matches 6400 image/question visits")
    selected = [{**im,"questions":[min(im["questions"], key=lambda q: digest([cfg["seed"],q["question_id"]]))]}
                for im in selected]
    source_files = ["qlrg/qwen_wrapper.py", "qlrg/s1_model.py", "qlrg/s1_data.py",
                    "qlrg/feature_injection.py", "scripts/crop_fusion.py", "scripts/crop_matrix.py"]
    required = [cfg[n] for n in ("python", "selector_python", "selector_worker", "reference_checkpoint")]
    required += [str(Path(cfg["selector_processor"]) / "chat_template.json")]
    required += [str(Path(cfg["selector_site_packages"])/"transformers"/"__init__.py")]
    for f in required:
        if not Path(f).is_file(): raise FileNotFoundError(f)
    for asset in ("selector_checkpoint", "selector_processor"):
        if not Path(cfg[asset]).is_dir(): raise FileNotFoundError(cfg[asset])
    recipe = dict(original["config"])
    recipe.update(train_images=cfg["train_images"], seed=cfg["seed"], epochs=cfg["epochs"],
                  accumulate=cfg["accumulate"],warmup_updates=cfg["warmup_updates"])
    # Preserve the final 11305 recipe rather than silently matching a different OCR objective.
    if (recipe["hidden"], recipe["spatial_blocks"], recipe["clean_fraction"]) != (224,2,0.4):
        raise ValueError("Reference S1b recipe changed")
    values = {"config": cfg, "model": model, "paths": paths, "recipe": recipe,
              "reference_run_sha256": file_hash(cfg["reference_run"]),
              "reference_checkpoint_sha256": file_hash(cfg["reference_checkpoint"]),
              "manifest_hashes": hashes, "train_manifest_hash": digest(selected),
              "eval_manifest_hash": digest(manifests[cfg["eval_split"]]),
              "source_hashes": {f: file_hash(Path(cfg["source_snapshot"])/f) for f in source_files},
              "worker_hashes": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
              "selector_worker_sha256": file_hash(cfg["selector_worker"]),
              "selector_config_sha256": file_hash(Path(cfg["selector_checkpoint"])/"config.json"),
              "selector_index_sha256": file_hash(Path(cfg["selector_checkpoint"])/"model.safetensors.index.json"),
              "selector_processor_sha256": file_hash(Path(cfg["selector_processor"])/"chat_template.json"),
              "protocol": {"LR4": "Pillow 11.3 bicubic floor(W/4),floor(H/4), up original",
                           "BLUR": "Pillow 11.3 GaussianBlur(radius=2.0) at original canvas",
                           "crop": "Vision-RL2 7B from current degraded image + query; pad 20% per side",
                           "reader": "frozen Qwen2.5-VL-3B; only full view restored; crop never restored"}}
    run.mkdir(parents=True, exist_ok=True)
    bind(run/"binding.json", values)
    bind(run/"train_manifest.json", {"images": selected})
    bind(run/"eval_manifest.json", manifests[cfg["eval_split"]])
    train_q = sum(len(im["questions"]) for im in selected)
    report = {"train_images": len(selected), "train_questions_per_epoch": train_q,
              "training_visits_per_arm": train_q*recipe["epochs"],
              "optimizer_updates_per_arm": math.ceil(train_q*recipe["epochs"]/recipe["accumulate"]),
              "eval_images": len(manifests[cfg["eval_split"]]["images"]),
              "eval_questions": sum(len(im["questions"]) for im in manifests[cfg["eval_split"]]["images"]),
              "no_train_eval_overlap_ids_sha256_qids": True,
              "persistent_feature_cache": False,
              "disk_note": "No feature/image cache. Last+final per new arm, JSON predictions/proposals only.",
              "matched_to_Danh": "800 updates, effective batch 8, AdamW lr 2e-4, WD .01, warmup 50, clip 1, seed 1337",
              "not_matched_to_Danh": "6400 distinct full images + VQA/feature/reg, 40% CLEAN; Danh uses OCR crops/CE and a different module/dtype."}
    write(run/"preflight.json", report)
    print(report, flush=True)


def load_clean_record(locked, image):
    from qlrg.data import load_clean
    clean, orientation, _ = load_clean(Path(locked["paths"]["textvqa"])/image["image_rel"], image["image_sha256"])
    if list(clean.size) != image["size"] or orientation != image["exif_orientation"]:
        raise ValueError("Changed source image geometry")
    return clean


def gpu_model(locked):
    import torch
    from scripts.crop_fusion import FusionQwen
    torch.manual_seed(locked["recipe"]["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    return FusionQwen(locked["model"], locked["paths"]["hf_hub"])


def adapter(model, recipe, state=None):
    from qlrg.s1_model import VisualResidual
    import torch
    torch.manual_seed(recipe["seed"])
    value = VisualResidual(model.model.config.text_config.hidden_size, recipe["hidden"],
                           recipe["spatial_blocks"]).to(model.device)
    if state is not None: value.load_state_dict(state, strict=True)
    return value


class FeatureCache:
    """Exactly one image pair on GPU; no persistent feature files."""
    def __init__(self, model, locked, domain):
        self.model, self.locked, self.domain, self.current = model, locked, domain, None

    def load(self, image):
        if self.current == image["image_id"]: return
        from qlrg.qwen_wrapper import assert_aligned
        from qlrg.grid_alignment import image_grid
        clean = load_clean_record(self.locked, image)
        self.images = {"CLEAN": clean, "LR4": degrade(clean, self.domain)}
        q = image["questions"][0]["question"]
        # Use the single-image wrapper during training, not the multi-image replacement override.
        from qlrg.qwen_wrapper import Qwen
        batches = {k: Qwen.prepare(self.model, v, q) for k,v in self.images.items()}
        assert_aligned(batches["CLEAN"], batches["LR4"])
        self.grid = image_grid(batches["LR4"]["image_grid_thw"][0].tolist())
        self.thw = batches["LR4"]["image_grid_thw"][0].tolist()
        # encode() returns inference tensors: clone outside inference_mode for differentiable loss.
        self.features = {k: Qwen.encode(self.model,b).clone() for k,b in batches.items()}
        self.current = image["image_id"]

    def prompt(self, condition, question):
        from qlrg.qwen_wrapper import Qwen
        batch = Qwen.prepare(self.model, self.images[condition], question)
        if batch["image_grid_thw"][0].tolist() != self.thw: raise RuntimeError("Changed training grid")
        return batch


def train(run, domain):
    import torch
    from qlrg.common import atomic_write
    from qlrg.s1_data import training_examples
    from qlrg.s1_model import text_training, teacher_forced_loss
    # Training uses Qwen's single-image injection path, identical to 11305.
    from qlrg.qwen_wrapper import Qwen
    locked, cfg = setup(run)
    recipe = locked["recipe"]
    model = Qwen(locked["model"], locked["paths"]["hf_hub"])
    torch.backends.cuda.matmul.allow_tf32 = False
    images = read(run/"train_manifest.json")["images"]
    plan = list(training_examples(images, recipe["epochs"], recipe["seed"], recipe["clean_fraction"]))
    out = run/"train"/domain
    out.mkdir(parents=True,exist_ok=True)
    binding = digest([locked,domain])
    final = out/"final.pt"
    if (out/"COMPLETE.json").exists():
        done = read(out/"COMPLETE.json")
        if done["binding"] != binding or done["sha256"] != file_hash(final): raise ValueError("Invalid final checkpoint")
        return
    net = adapter(model,recipe)
    optimizer = torch.optim.AdamW(net.parameters(),lr=recipe["learning_rate"],weight_decay=recipe["weight_decay"])
    cache = FeatureCache(model,locked,domain)
    total = math.ceil(len(plan)/recipe["accumulate"])
    saves = schedule(total,cfg["checkpoint_writes_per_arm"])
    offset, update, history = 0,0,[]
    last = out/"last.pt"
    if last.exists():
        st = torch.load(last,map_location="cpu",weights_only=True)
        if st["binding"] != binding: raise ValueError("Changed training checkpoint binding")
        net.load_state_dict(st["adapter"],strict=True); optimizer.load_state_dict(st["optimizer"])
        offset, update, history = st["offset"],st["update"],st["history"]
        torch.set_rng_state(st["rng"]); torch.cuda.set_rng_state_all(st["cuda_rng"])
        if offset != min(update*recipe["accumulate"],len(plan)): raise ValueError("Invalid resume offset")
    stop = [False]
    signal.signal(signal.SIGUSR1,lambda *_: stop.__setitem__(0,True))
    started = time.perf_counter()
    net.train()
    with text_training(model.model,True):
        while offset < len(plan):
            group = plan[offset:offset+recipe["accumulate"]]
            optimizer.zero_grad(set_to_none=True)
            parts = dict(vqa=0.0,feature=0.0,regularization=0.0)
            for im,q,condition,answer in group:
                cache.load(im)
                restored,delta = net(cache.features[condition],cache.grid)
                feat = torch.nn.functional.mse_loss(restored,cache.features["CLEAN"].float())
                tokens = model.processor.tokenizer.encode(answer,add_special_tokens=False)[:recipe["max_answer_tokens"]]
                tokens.append(model.processor.tokenizer.eos_token_id)
                vqa = teacher_forced_loss(model,cache.prompt(condition,q["question"]),restored.to(model.dtype),tokens)
                weight = recipe["residual_weight"]+(recipe.get("clean_residual_weight",0) if condition=="CLEAN" else 0)
                reg = weight*delta.square().mean()
                loss = vqa+recipe["feature_weight"]*feat+reg
                if not torch.isfinite(loss): raise RuntimeError("Nonfinite S1b loss")
                (loss/len(group)).backward()
                for k,v in (("vqa",vqa),("feature",feat),("regularization",reg)): parts[k]+=float(v.detach())/len(group)
            norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),recipe["max_grad_norm"],error_if_nonfinite=True))
            if update==0 and (norm<=0 or any(p.grad is not None for p in model.model.parameters())):
                raise RuntimeError("Frozen-backbone / trainable-S1b gradient gate failed")
            scale=min(1.0,(update+1)/max(1,recipe.get("warmup_updates",0)))
            for pg in optimizer.param_groups:pg["lr"]=recipe["learning_rate"]*scale
            optimizer.step(); offset+=len(group); update+=1
            history.append(dict(update=update,offset=offset,grad_norm=norm,**parts))
            if update%100==0 or update in saves: print(domain,update,total,parts,flush=True)
            if update in saves or stop[0]:
                buf=io.BytesIO()
                torch.save(dict(binding=binding,domain=domain,adapter=net.state_dict(),optimizer=optimizer.state_dict(),
                                offset=offset,update=update,history=history,rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state_all()),buf)
                atomic_write(last,buf.getvalue())
            if stop[0]: raise SystemExit(99)
    buf=io.BytesIO()
    torch.save(dict(binding=binding,domain=domain,recipe=recipe,adapter=net.state_dict(),
                    examples=offset,updates=update),buf)
    atomic_write(final,buf.getvalue())
    write(out/"history.json",history)
    write(out/"COMPLETE.json",dict(binding=binding,sha256=file_hash(final),updates=update,examples=offset,
                                  seconds_this_session=time.perf_counter()-started,
                                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))


def load_adapters(model, locked, run, names):
    import torch
    result={"A0":None}
    for name in names:
        if name=="A0":continue
        path = Path(locked["config"]["reference_checkpoint"]) if name=="S1b_11305" else run/"train"/name.split("_")[1]/"final.pt"
        st=torch.load(path,map_location="cpu",weights_only=True)
        if name=="S1b_11305":
            if st["arm"]!="S1b" or st["examples"]!=62258:raise ValueError("Wrong old checkpoint")
            if file_hash(path)!=locked["reference_checkpoint_sha256"]:raise ValueError("Reference checkpoint changed")
        else:
            domain=name.split("_")[1]
            done=read(path.parent/"COMPLETE.json")
            if done["sha256"]!=file_hash(path) or st["binding"]!=digest([locked,domain]):raise ValueError("Wrong new checkpoint")
        result[name]=adapter(model,locked["recipe"],st["adapter"]).eval().requires_grad_(False)
    return result


@lru_cache(maxsize=9)
def proposal_binding(run,condition):
    return digest([read(run/"binding.json"),condition])


def proposal(run,condition,image,question):
    item=read(run/"selector"/condition/(str(image["image_id"])+".json"))
    if (item["image_sha256"]!=image["image_sha256"] or item["condition"]!=condition
        or item["binding"]!=proposal_binding(run,condition)):
        raise ValueError("Proposal condition/image/binding mismatch")
    return item["questions"][str(question["question_id"])]


def view_batch(model,pixels,box,layout,budget,question):
    from scripts.crop_matrix import view_plan
    views,names,_,tokens=view_plan(pixels,box,layout,budget,(False,False) if layout=="fusion" else (False,))
    batch,grids=model.prepare_views(list(views),question,exact_budget=tokens is not None)
    return batch,grids,names


def restored_features(model,batch,grids,net):
    base=tuple(model.encode_views(batch))
    if net is None:return base
    # All tokens of the full view are corrected; crop feature tensor stays exactly unchanged.
    corrected,_=net(base[0],grids[0])
    return (corrected.to(model.dtype),*base[1:])


def fixed_generate(model,batch,features,length):
    with model.replacement(batch,features):
        return model.model.generate(**batch,do_sample=False,num_beams=1,use_cache=True,
                                    min_new_tokens=length,max_new_tokens=length,
                                    repetition_penalty=model.config["repetition_penalty"])


def infer(model,net,pixels,box,layout,budget,q,fixed=None):
    import torch
    torch.cuda.synchronize(); started=time.perf_counter()
    batch,grids,names=view_batch(model,pixels,box,layout,budget,q)
    features=restored_features(model,batch,grids,net)
    result=model.generate(batch,features) if fixed is None else fixed_generate(model,batch,features,fixed)
    torch.cuda.synchronize(); seconds=time.perf_counter()-started
    return result,grids,seconds


def gates(model,locked,run,smoke=False):
    import torch
    images=read(run/"train_manifest.json")["images"]
    image=images[0]; q=image["questions"][0]; clean=load_clean_record(locked,image)
    results=[]
    for c in CONDITIONS:
        px=degrade(clean,c)
        box=[0,0,px.width,px.height]
        for b in BUDGETS:
            for l in LAYOUTS:
                batch,grids,_=view_batch(model,px,box,l,b,q["question"])
                features=tuple(model.encode_views(batch))
                if not torch.equal(model.prefill_logits(batch),model.prefill_logits(batch,features)):
                    raise RuntimeError(f"Identity failed {c}/{b}/{l}")
                zero=adapter(model,locked["recipe"]).eval()
                corrected,_=zero(features[0],grids[0])
                if not torch.equal(corrected.to(model.dtype),features[0]):raise RuntimeError("Zero-init changed full features")
                results.append(dict(condition=c,budget=b,layout=l,logits_exact=True))
                del features,corrected,zero
    write(run/"identity.json",results)
    return results


def probe(run):
    """Exercise real gradients on both domains and FLOP/injection on the target GPU."""
    import torch
    from qlrg.qwen_wrapper import Qwen
    from qlrg.s1_model import teacher_forced_loss,text_training
    from torch.utils.flop_counter import FlopCounterMode
    locked,cfg=setup(run)
    model=Qwen(locked["model"],locked["paths"]["hf_hub"])
    im=read(run/"train_manifest.json")["images"][0]
    q=im["questions"][0];results={}
    for domain in ("LR4","BLUR"):
        cache=FeatureCache(model,locked,domain);cache.load(im)
        if any(t.is_inference() for t in cache.features.values()):raise RuntimeError("Inference tensor in train cache")
        net=adapter(model,locked["recipe"])
        tokens=model.processor.tokenizer.encode(q["answers"][0],add_special_tokens=False)[:32]
        tokens.append(model.processor.tokenizer.eos_token_id)
        with text_training(model.model,True):
            restored,delta=net(cache.features["LR4"],cache.grid)
            vqa=teacher_forced_loss(model,cache.prompt("LR4",q["question"]),restored.to(model.dtype),tokens)
            loss=vqa+torch.nn.functional.mse_loss(restored,cache.features["CLEAN"].float())+0.01*delta.square().mean()
            loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True))
        if norm<=0 or any(p.grad is not None for p in model.model.parameters()):raise RuntimeError("Gradient gate failed")
        results[domain]="finite positive adapter gradient, frozen backbone"
        del net,cache,loss,vqa,restored,delta
    del model;gc.collect();torch.cuda.empty_cache()
    multi=gpu_model(locked)
    with torch.inference_mode():
        results["identity"]=gates(multi,locked,run)
        px=degrade(load_clean_record(locked,im),"BLUR")
        box=[0,0,px.width,px.height]
        net=adapter(multi,locked["recipe"]).eval().requires_grad_(False)
        for b in BUDGETS:
            for l in LAYOUTS:
                with FlopCounterMode(display=False) as counter:
                    infer(multi,net,px,box,l,b,q["question"],cfg["cost_decode_tokens"])
                if counter.get_total_flops()<=0:raise RuntimeError("Reader FLOP gate failed")
    write(run/"gpu_probe.json",results)


def evaluate(run,names):
    import torch
    from qlrg.evaluation import evaluator
    locked,cfg=setup(run)
    model=gpu_model(locked)
    nets=load_adapters(model,locked,run,names)
    scorer=evaluator()
    images=read(run/"eval_manifest.json")["images"]
    with torch.inference_mode():
        gates(model,locked,run)
        for name in names:
            output=run/"evaluation"/name
            for i,image in enumerate(images):
                path=output/(str(image["image_id"])+".json")
                binding=digest([locked,name])
                if path.exists():
                    if read(path)["binding"]!=binding:raise ValueError("Stale evaluation shard")
                    continue
                clean=load_clean_record(locked,image)
                rows=[]
                for condition in CONDITIONS:
                    px=degrade(clean,condition)
                    for q in image["questions"]:
                        region=proposal(run,condition,image,q)
                        for b in BUDGETS:
                            for layout in LAYOUTS:
                                result,grids,seconds=infer(model,nets[name],px,region["box"],layout,b,q["question"])
                                refs=scorer._compute_answer_scores(q["answers"])
                                normalized=scorer.answer_processor(result["answer"])
                                rows.append(dict(arm=arm(name,condition,b,layout),model=name,condition=condition,
                                                 budget=b,layout=layout,image_id=image["image_id"],question_id=q["question_id"],
                                                 answer=result["answer"],score=refs.get(normalized,0.0),
                                                 view_tokens=[h*w for h,w in grids],
                                                 restored_views=[] if name=="A0" else ["full"],
                                                 fallback=layout=="fusion" and region["box"] is None,
                                                 crop_xyxy=region["box"] if layout=="fusion" else None,
                                                 reader_seconds_uncached=seconds,
                                                 selector_seconds=region["selector_seconds"] if layout=="fusion" else 0.0))
                write(path,dict(binding=binding,rows=rows))
                if (i+1)%50==0:print("EVAL",name,i+1,len(images),flush=True)
    report(run,names)


def report(run,names):
    locked,cfg=setup(run)
    images=read(run/"eval_manifest.json")["images"]
    rows=[]
    for n in names:
        for im in images:
            value=read(run/"evaluation"/n/(str(im["image_id"])+".json"))
            if value["binding"]!=digest([locked,n]):raise ValueError("Changed evaluation binding")
            rows.extend(value["rows"])
    result=summarize(rows,images,names)
    filename="summary" if len(names)==len(MODELS) else "transfer_summary"
    write(run/(filename+".json"),result)
    lines=["# S1b cross-degradation: same-image paired evaluation", "",
           f"{result['images']} images / {result['questions']} questions, frozen Qwen; crop never restored.","",
           "| Model / condition / reader budget / layout | Accuracy % [95% CI] | Mean tokens |", "|---|---:|---:|"]
    for a,r in result["accuracy"].items():
        v=r["accuracy_pct"]
        lines.append(f"| {a} | {v['mean']:.3f} [{v['ci_low']:.3f}; {v['ci_high']:.3f}] | {r['mean_visual_tokens']:.1f} |")
    lines += ["", "## Paired contrasts (target minus reference)","", "| Contrast | Delta pp [95% CI] |", "|---|---:|"]
    for r in result["comparisons"]:
        v=r["delta_pp"]
        lines.append(f"| {r['target']} - {r['reference']} | {v['mean']:+.3f} [{v['ci_low']:+.3f}; {v['ci_high']:+.3f}] |")
    lines += ["", "CI resamples image clusters 10,000 times; one training seed. Same 6,400 original images for both new training arms.",
              "11305 uses 19,758 images, so its comparison with 6,400-image arms does not isolate degradation alone.",
              "Fair576 matches reader visual tokens only. Selector has separate latency/FLOPs. Native token counts can differ.",
              "Official validation was previously observed; this is not an untouched test set."]
    (run/(filename+".md")).write_text("\n".join(lines)+"\n",encoding="utf-8")


def cost(run):
    import numpy as np
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    locked,cfg=setup(run)
    model=gpu_model(locked); nets=load_adapters(model,locked,run,MODELS)
    images=ranked(read(run/"eval_manifest.json")["images"],cfg["seed"]+100)[:cfg["latency_images"]]
    with torch.inference_mode():
        for index,image in enumerate(images):
            path=run/"cost_shards"/(str(image["image_id"])+".json")
            if path.exists():
                if read(path)["binding"]!=digest(locked):raise ValueError("Stale cost shard")
                continue
            px0=load_clean_record(locked,image); q=image["questions"][0]; rows=[]
            specs=[(m,c,b,l) for m in MODELS for c in CONDITIONS for b in BUDGETS for l in LAYOUTS]
            if index%2:specs.reverse()
            for m,c,b,l in specs:
                px=degrade(px0,c); region=proposal(run,c,image,q)
                for _ in range(2): infer(model,nets[m],px,region["box"],l,b,q["question"],cfg["cost_decode_tokens"])
                torch.cuda.reset_peak_memory_stats()
                samples=[]
                for _ in range(cfg["latency_repeats"]):
                    _,grids,t=infer(model,nets[m],px,region["box"],l,b,q["question"],cfg["cost_decode_tokens"])
                    samples.append(t*1000)
                peak=torch.cuda.max_memory_allocated()
                flop=None
                if index<cfg["flop_images"]:
                    with FlopCounterMode(display=False) as counter:
                        infer(model,nets[m],px,region["box"],l,b,q["question"],cfg["cost_decode_tokens"])
                    flop=int(counter.get_total_flops())
                    if flop<=0:raise RuntimeError("No registered reader FLOPs counted")
                rows.append(dict(arm=arm(m,c,b,l),reader_latency_ms=samples,registered_reader_flops=flop,
                                 selector_seconds=region["selector_seconds"] if l=="fusion" else 0,
                                 registered_selector_flops=region.get("registered_selector_flops") if l=="fusion" else 0,
                                 peak_cuda_allocated_bytes=peak,visual_tokens=sum(h*w for h,w in grids)))
            write(path,dict(binding=digest(locked),rows=rows))
            print("COST",index+1,len(images),flush=True)
    rows=[r for im in images for r in read(run/"cost_shards"/(str(im["image_id"])+".json"))["rows"]]
    summary={}
    for a in sorted({r["arm"] for r in rows}):
        rs=[r for r in rows if r["arm"]==a]
        ts=[t for r in rs for t in r["reader_latency_ms"]]
        totals=[t+r["selector_seconds"]*1000 for r in rs for t in r["reader_latency_ms"]]
        fs=[r["registered_reader_flops"] for r in rs if r["registered_reader_flops"] is not None]
        # Total FLOPs only combines matching per-image reader and selector costs, not unmatched means.
        total_fs=[r["registered_reader_flops"]+r["registered_selector_flops"] for r in rs
                  if r["registered_reader_flops"] is not None and r["registered_selector_flops"] is not None]
        summary[a]=dict(reader_p50_ms=float(np.median(ts)),reader_p95_ms=float(np.percentile(ts,95)),
                        composed_pipeline_p50_ms=float(np.median(totals)),composed_pipeline_p95_ms=float(np.percentile(totals,95)),
                        registered_reader_tflops=float(np.mean(fs))/1e12,
                        registered_pipeline_tflops=float(np.mean(total_fs))/1e12 if total_fs else None,
                        peak_cuda_allocated_bytes=max(r["peak_cuda_allocated_bytes"] for r in rs),
                        mean_visual_tokens=float(np.mean([r["visual_tokens"] for r in rs])))
    write(run/"cost.json",dict(arms=summary,latency_images=len(images),repeats=cfg["latency_repeats"],
                               flop_images=cfg["flop_images"],fixed_decode_tokens=cfg["cost_decode_tokens"],
                               scope="Reader fresh prepare+vision+full-restorer+LLM; warmed, fixed 8 decode tokens. Selector measured separately in same allocation; composed pipeline, not a fresh joint-model pass. Registered FLOPs exclude unregistered operations.",
                               selector_peak_cuda_allocated_bytes=read(run/"selector"/"CLEAN"/"profile.json")["peak_cuda_allocated_bytes"]))
    lines=["# Cost (registered TFLOPs, warmed fixed-length reader)","", "| Arm | Reader p50 / p95 ms | Composed pipeline p50 / p95 ms | Reader TFLOPs | Pipeline TFLOPs | Tokens |", "|---|---:|---:|---:|---:|---:|"]
    for a,r in summary.items():
        tf=r['registered_pipeline_tflops']
        lines.append(f"| {a} | {r['reader_p50_ms']:.1f} / {r['reader_p95_ms']:.1f} | {r['composed_pipeline_p50_ms']:.1f} / {r['composed_pipeline_p95_ms']:.1f} | {r['registered_reader_tflops']:.5f} | {tf:.5f} | {r['mean_visual_tokens']:.1f} |" if tf is not None else f"| {a} | see cost.json | see cost.json | {r['registered_reader_tflops']:.5f} | not measured | {r['mean_visual_tokens']:.1f} |")
    (run/"cost.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","probe","train","evaluate","cost"])
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--config",type=Path)
    p.add_argument("--domain",choices=["LR4","BLUR"])
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    args=p.parse_args()
    if args.stage=="prepare":prepare(args.run,args.config);return
    if not os.environ.get("SLURM_JOB_ID"):raise RuntimeError("GPU stages require Slurm allocation")
    # Import the pinned source before any functions import qlrg.
    setup(args.run)
    if args.stage=="probe":probe(args.run)
    elif args.stage=="train":train(args.run,args.domain)
    elif args.stage=="evaluate":evaluate(args.run,args.models)
    else:cost(args.run)


if __name__=="__main__":main()
