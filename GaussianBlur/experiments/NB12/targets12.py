"""Training-only TextOCR word coverage and approximate canonical glyph targets."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import string

import numpy as np
from PIL import Image,ImageDraw,ImageFont

ALPHABET=string.ascii_lowercase+string.ascii_uppercase+string.digits+"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
CHAR_TO_ID={c:i+1 for i,c in enumerate(ALPHABET)}
N_CLASSES=len(ALPHABET)+1

def font_identity(path):
    p=Path(path)
    return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
            'family':'DejaVu Sans','classes':N_CLASSES,'alphabet':ALPHABET}

def matched_words(raw_words,sample):
    """Match only historical retained labels, by text and projected word bbox."""
    x1,y1,x2,y2=sample.crop_box
    fw,fh=sample.blur_crop.size
    sx,sy=fw/(x2-x1),fh/(y2-y1)
    selected=[];used=set()
    for label in sample.words[:sample.n_words_kept or len(sample.words)]:
        candidates=[]
        for idx,word in enumerate(raw_words):
            if idx in used or word.utf8_string.strip()!=label.text:continue
            a,b,c,d=word.xyxy
            box=[max(0,min(fw,(a-x1)*sx)),max(0,min(fh,(b-y1)*sy)),
                 max(0,min(fw,(c-x1)*sx)),max(0,min(fh,(d-y1)*sy))]
            candidates.append((sum(abs(u-v) for u,v in zip(box,label.box)),idx,word))
        if candidates:
            error,index,word=min(candidates,key=lambda item:item[0])
            if error<=4:selected.append(word);used.add(index)
    return selected

def project_polygon(word,crop_box,fitted_size):
    x1,y1,x2,y2=crop_box;fw,fh=fitted_size
    pts=word.polygon_points
    if len(pts)<6 or len(pts)%2:return []
    p=[((pts[i]-x1)*fw/(x2-x1),(pts[i+1]-y1)*fh/(y2-y1)) for i in range(0,len(pts),2)]
    if not all(np.isfinite(x) and np.isfinite(y) for x,y in p):return []
    return p

def _soft_resize(image,shape):
    h,w=shape
    return np.asarray(image.resize((w,h),Image.Resampling.BOX),np.float32)/255.

def binary_target(words,sample):
    fw,fh=sample.blur_crop.size;h,w=sample.merged_hw
    assert (fw,fh)==(w*28,h*28)
    union=Image.new('L',(fw,fh));draw=ImageDraw.Draw(union)
    count=0
    for word in words:
        p=project_polygon(word,sample.crop_box,(fw,fh))
        if p:draw.polygon(p,fill=255);count+=1
    target=_soft_resize(union,(h,w))
    # Exterior may contain unannotated text. Give it low weak-negative weight,
    # never the same weight or confidence as annotated polygon foreground.
    weight=np.where(target>0,1.,.1).astype(np.float32)
    return target,weight,{'matched_polygons':count,'positive_cells':int((target>0).sum()),
                         'weak_negative_cells':int((target==0).sum()),
                         'foreground_fraction':float(target.mean())}

def glyph_target(words,sample,font_path,scale=2):
    """G1: render each word in its approximate polygon box; no char GT claim."""
    fw,fh=sample.blur_crop.size;h,w=sample.merged_hw
    high_shape=(h*scale,w*scale)
    channels={};valid_union=Image.new('L',(fw,fh));valid_draw=ImageDraw.Draw(valid_union)
    supported=0;unsupported=Counter();collisions=0;visible=[]
    for word in words:
        text=word.utf8_string.strip()
        p=project_polygon(word,sample.crop_box,(fw,fh))
        if not p or not text or text=='.':continue
        missing=[c for c in text if c not in CHAR_TO_ID and not c.isspace()]
        if missing:
            unsupported.update(missing)
            continue
        left=max(0,int(min(x for x,_ in p)));right=min(fw,int(max(x for x,_ in p))+1)
        top=max(0,int(min(y for _,y in p)));bottom=min(fh,int(max(y for _,y in p))+1)
        if right-left<2 or bottom-top<2:continue
        polygon=Image.new('L',(fw,fh));ImageDraw.Draw(polygon).polygon(p,fill=255)
        valid_draw.polygon(p,fill=255)
        size=max(4,int((bottom-top)*.85))
        font=ImageFont.truetype(str(font_path),size)
        while size>4 and font.getlength(text)>right-left:
            size-=1;font=ImageFont.truetype(str(font_path),size)
        total=font.getlength(text)
        cursor=left+max(0,(right-left-total)/2)
        bbox=font.getbbox(text)
        baseline=top+max(0,(bottom-top-(bbox[3]-bbox[1]))/2)-bbox[1]
        word_visible=0
        for ch in text:
            width=font.getlength(ch)
            if ch in CHAR_TO_ID:
                cls=CHAR_TO_ID[ch]
                char_image=Image.new('L',(fw,fh))
                ImageDraw.Draw(char_image).text((cursor,baseline),ch,font=font,fill=255)
                alpha=np.minimum(np.asarray(char_image,np.uint8),np.asarray(polygon,np.uint8))
                if np.any(alpha):
                    old=channels.get(cls)
                    channels[cls]=np.maximum(old,alpha) if old is not None else alpha
                    word_visible+=int(np.count_nonzero(alpha))
            cursor+=width
        supported+=1;visible.append(word_visible)
    valid=_soft_resize(valid_union,high_shape)
    target=np.zeros((N_CLASSES,*high_shape),np.float32)
    for cls,channel in channels.items():
        target[cls]=_soft_resize(Image.fromarray(channel,'L'),high_shape)
    foreground=np.clip(target[1:].sum(0),0,1)
    target[0]=np.clip(valid-foreground,0,1)
    masses=target.sum(0)
    over=masses>valid+1e-4;collisions=int(over.sum())
    target[:,over]*=(valid[over]/masses[over])
    return target,valid>0,{'supported_words':supported,'unsupported':dict(unsupported),
                           'visible_pixels_per_word':visible,'collision_cells':collisions,
                           'valid_cells':int((valid>0).sum()),
                           'foreground_mass':float(foreground.sum())}
