"""Pure-CPU definitions for the matched mixture and residual-location studies."""
import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path

SELECTIVE_CONDITIONS = ("CLEAN", "LR4", "BLUR")
MIX_CONDITIONS = (*SELECTIVE_CONDITIONS, "BLUR2_THEN_LR4", "LR4_THEN_JPEG50")
POLICIES = ("A0", "global", "text", "nontext", "constant_fraction", "constant_norm",
            "random0", "random1", "random2", "translated0", "translated1", "translated2")
MIX_MODELS = ("A0", "S1b_11305", "LR4", "BLUR", "MIX")


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".atomic-",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(value,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def bind(path,value):
    if Path(path).exists() and read(path)!=value:raise ValueError(f"Changed binding: {path}")
    write(path,value)


def atomic_torch(path,state):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".checkpoint-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            torch.save(state,f);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def seed_for(*x):return int(digest(x)[:16],16)%(2**32)


def degrade(clean,kind):
    from PIL import Image,ImageFilter
    if kind=="CLEAN":return clean.copy()
    if kind=="BLUR":return clean.filter(ImageFilter.GaussianBlur(2.0))
    if kind=="LR4":
        w,h=clean.size
        return clean.resize((max(1,w//4),max(1,h//4)),Image.Resampling.BICUBIC).resize(clean.size,Image.Resampling.BICUBIC)
    if kind=="BLUR2_THEN_LR4":return degrade(degrade(clean,"BLUR"),"LR4")
    if kind=="LR4_THEN_JPEG50":
        b=io.BytesIO();degrade(clean,"LR4").save(b,format="JPEG",quality=50,subsampling=2)
        b.seek(0)
        with Image.open(b) as im:return im.convert("RGB")
    raise ValueError(kind)


def random_mask(shape,k,seed):
    import numpy as np
    n=math.prod(shape)
    if not 0<=k<=n:raise ValueError("Invalid random mask budget")
    m=np.zeros(n,dtype=bool)
    m[np.random.default_rng(seed).choice(n,k,replace=False)]=True
    return m.reshape(shape)


def mix_plan(records,epochs,seed,clean_fraction,domain,sampler):
    """Identical samples/answers/clean assignment; change only degraded-image type."""
    n=sum(len(im["questions"]) for im in records)
    raw=list(sampler(records,epochs,seed,clean_fraction))
    if len(raw)!=n*epochs:raise ValueError("Unexpected original sampler length")
    output=[];counts=[]
    for epoch in range(epochs):
        chunk=raw[epoch*n:(epoch+1)*n]
        ids=sorted({im["image_id"] for im,q,c,a in chunk if c!="CLEAN"},
                   key=lambda iid:digest([seed,"mixed-domain",epoch,iid]))
        lr_ids=set(ids[:len(ids)//2])
        hist={c:{"visits":0,"images":set()} for c in SELECTIVE_CONDITIONS}
        for im,q,c,a in chunk:
            actual="CLEAN" if c=="CLEAN" else ("LR4" if im["image_id"] in lr_ids else "BLUR") if domain=="MIX" else domain
            hist[actual]["visits"]+=1;hist[actual]["images"].add(im["image_id"])
            output.append((im,q,actual,a))
        counts.append({c:{"visits":v["visits"],"images":len(v["images"])} for c,v in hist.items()})
    return output,counts


def bootstrap(values,groups,repeats=10000,seed=42):
    import numpy as np
    x=np.asarray(values,dtype=float)
    if len(x)!=len(groups) or not len(x) or not np.isfinite(x).all():raise ValueError("Invalid bootstrap sample")
    _,idx=np.unique(np.asarray(groups),return_inverse=True)
    cnt=np.bincount(idx);sums=np.bincount(idx,weights=x);rng=np.random.default_rng(seed);ys=[]
    for i in range(0,repeats,128):
        j=rng.integers(len(cnt),size=(min(128,repeats-i),len(cnt)))
        ys.append(sums[j].sum(1)/cnt[j].sum(1))
    lo,hi=np.quantile(np.concatenate(ys),[.025,.975])
    return dict(delta_pp=float(x.mean()),ci_low=float(lo),ci_high=float(hi))


def holm(values):
    """Adjusted two-sided sign-randomization p-values; primary contrast family only."""
    order=sorted(range(len(values)),key=lambda i:values[i]);out=[0.0]*len(values);last=0.0
    for j,i in enumerate(order):last=max(last,min(1.0,values[i]*(len(values)-j)));out[i]=last
    return out


def cluster_randomization(values,groups,repeats=10000,seed=42):
    import numpy as np
    x=np.asarray(values,float);_,idx=np.unique(np.asarray(groups),return_inverse=True)
    sums=np.bincount(idx,weights=x);rng=np.random.default_rng(seed);observed=abs(sums.sum());hits=0
    for i in range(0,repeats,128):
        signs=rng.integers(0,2,size=(min(128,repeats-i),len(sums)))*2-1
        hits+=int((np.abs((signs*sums).sum(1))>=observed-1e-12).sum())
    return (hits+1)/(repeats+1)


def validate_predictions(rows,images,expected):
    keys={(im["image_id"],str(q["question_id"])) for im in images for q in im["questions"]}
    by={}
    for row in rows:
        a=row["arm"];k=(row["image_id"],str(row["question_id"]))
        if k in by.setdefault(a,{}):raise ValueError(f"Duplicate prediction: {a}/{k}")
        if not math.isfinite(row["score"]) or not 0<=row["score"]<=1:raise ValueError("Invalid score")
        by[a][k]=row
    if set(by)!=set(expected) or any(set(v)!=keys for v in by.values()):raise ValueError("Unmatched/incomplete cohorts")
    return by


def sparse_saves(steps,n=5):return {math.ceil(steps*i/n) for i in range(1,n+1)}
