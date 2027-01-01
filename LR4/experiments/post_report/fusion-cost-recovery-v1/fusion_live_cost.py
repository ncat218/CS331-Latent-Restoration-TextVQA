"""Direct steady-state selector + reader timing using a resident selector service."""
from pathlib import Path
import sys,os,json,time,io,base64,subprocess,tempfile,zipfile
ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent/'completion-bench-v1'
sys.path.insert(0,str(ORIGINAL))
import completion_bench as b
TUAN=b.TUAN
CROP=TUAN/'Q-LRG-crop'
HUB=CROP/'local/visionrl2/hub'
CHECKPOINT=HUB/'models--YuhengSSS--VisionRL2-Qwen2.5-VL-7B/snapshots/47d656abd90a837d902d296c4f986ca6acc7415d'
PROCESSOR=HUB/'models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5'
LAUNCH=b.read(CROP/'runs/a2-fusion-official-20261110T115853Z-k5mhzwkw/launch.json')


def serve():
    import torch
    from PIL import Image
    sys.path.insert(0,str(CROP))
    from scripts.visionrl2_select import Selector
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    sys.stdout=sys.stderr
    selector=Selector(CROP/'local/visionrl2/source',CHECKPOINT,PROCESSOR)
    def send(value):
        sys.__stdout__.write(json.dumps(value)+'\n');sys.__stdout__.flush()
    send(dict(ready=True,parameters=sum(x.numel() for x in selector.model.parameters())))
    for line in sys.stdin:
        req=json.loads(line)
        px=Image.open(io.BytesIO(base64.b64decode(req['png']))).convert('RGB')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        region=selector.locate(px,req['query'])
        torch.cuda.synchronize()
        send(dict(**region,selector_ms=(time.perf_counter()-start)*1000,
                  selector_peak_bytes=torch.cuda.max_memory_allocated()))


def main():
    import torch
    b.torch=torch
    from qlrg.grid_alignment import image_grid
    from scripts.crop_fusion import FusionQwen,fit_token_canvas
    from scripts.query_crop import padded_box,PADDING
    # Reader code comes from the pinned snapshot, crop utilities from the recorded file hashes.
    env={k:v for k,v in os.environ.items() if k not in ['PYTHONPATH','PYTHONHOME','VIRTUAL_ENV']}
    scratch=tempfile.TemporaryDirectory(prefix='qlrg-selector-')
    for wheel in sorted((ORIGINAL/'wheels').glob('*.whl')):
        with zipfile.ZipFile(wheel) as z:z.extractall(scratch.name)
    env['PYTHONPATH']=scratch.name
    log=(ROOT/'selector.stderr').open('a')
    worker=subprocess.Popen([b.CFG['python'],'-B','-u',str(__file__),'serve'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,env=env,bufsize=1)
    try:
        hello=json.loads(worker.stdout.readline());assert hello['ready']
        model=FusionQwen(b.LOCK['model'],b.LOCK['paths']['hf_hub'])
        net=b.e.old_adapter(model,b.LOCK)
        def pipeline(im,mode,length):
            clean=b.e.load_image(b.LOCK,im);px=b.degrade(clean,'LR4')
            buf=io.BytesIO();px.save(buf,format='PNG')
            q=im['questions'][0]['question']
            worker.stdin.write(json.dumps(dict(png=base64.b64encode(buf.getvalue()).decode(),query=b.LOCK['model']['prompt'].format(question=q)))+'\n')
            worker.stdin.flush()
            region=json.loads(worker.stdout.readline())
            box=region['box']
            crop=px if box is None else px.crop(padded_box(box,px.size,PADDING['pad20']))
            if mode=='fair':views=[fit_token_canvas(x,288)[0] for x in [px,crop]]
            else:views=[px,crop]
            batch,grids=model.prepare_views(views,q,exact_budget=mode=='fair')
            features=model.encode_views(batch)
            if torch.is_tensor(features):
                features=list(features.split([h*w for h,w in grids]))
            features=list(features)
            assert len(features)==len(grids)==2
            assert all(x.shape==(h*w,model.model.config.text_config.hidden_size) for x,(h,w) in zip(features,grids))
            if mode not in identities:
                native=model.prefill_logits(batch)
                injected=model.prefill_logits(batch,features)
                assert torch.equal(native,injected)
                identities[mode]=True
                b.write(ROOT/'identity.json',identities)
            features[0]=net(features[0],grids[0])[0].to(model.dtype)
            x=torch.cat(features,dim=0)
            b.e.predict(model,batch,features,length)
            return dict(reader_tokens=len(x),selector_tokens=region['foreground_tokens'],**{k:v for k,v in region.items() if k in ['selector_ms','selector_peak_bytes']})
        identities={}
        rows=[]
        with torch.inference_mode():
            for mode in ['fair','native']:
                for im in b.IMAGES[:3]:pipeline(im,mode,8)
                for j,im in enumerate(b.IMAGES[:40],1):
                    for rep in range(3):
                        shard=ROOT/'shards'/(mode+'_'+str(j)+'_'+str(rep)+'.json')
                        if shard.exists():r=b.read(shard)
                        else:
                            val,cost=b.timing(lambda:pipeline(im,mode,8))
                            r=dict(image_id=im['image_id'],mode=mode,repeat=rep,**val,**cost)
                            b.write(shard,r)
                        assert r['image_id']==im['image_id'] and r['mode']==mode and r['repeat']==rep
                        rows.append(r)
                    if j==3:print('PILOT PASS T02',mode,'continuing',flush=True)
                    if j%10==0:print('T02',mode,j,flush=True)
        output={m:dict(p50_ms=float(b.np.median([r['ms'] for r in rows if r['mode']==m])),
            p95_ms=float(b.np.percentile([r['ms'] for r in rows if r['mode']==m],95))) for m in ['fair','native']}
        b.write(ROOT/'T02.json',dict(samples=rows,summary=output,selector_parameters=hello['parameters'],
            note='Direct wall time includes image load, degradation, PNG IPC, live Vision-RL2 7B, padding20, reader vision, S1b on full only, frozen Qwen decode8. Model load excluded. Resident models. Two-process VRAM reported separately, not isolated total.'))
    finally:
        worker.terminate()
        worker.wait(timeout=30)
        log.close()
        scratch.cleanup()


if __name__=='__main__':
    if sys.argv[1]=='check':
        assert CHECKPOINT.is_dir() and PROCESSOR.is_dir()
        assert len(list((ORIGINAL/'wheels').glob('*.whl')))==2
        print('T02 ASSETS OK')
    elif sys.argv[1]=='serve':serve()
    else:
        sys.path.insert(0,str(CROP))
        sys.path.insert(0,b.CFG['source_snapshot'])
        main()
