"""TextVQA loader with auto-discovery of annotation file and image directory.

Supported layouts under the input root (default ``/kaggle/input``, override via the
``root`` argument or the ``TEXTVQA_ROOT`` env var), e.g.::

    <root>/<any>/TextVQA_0.5.1_train.json
    <root>/<any>/TextVQA_0.5.1_val.json
    <root>/<any>/train_val_images/train_images/<image_id>.jpg
    <root>/<any>/train_images/<image_id>.jpg      (also flat train_val_images/)

Nothing is fabricated: if data is missing a ``DataNotFoundError`` is raised that
names exactly what was not found and where it was searched.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_ROOT = "/kaggle/input"
IMG_EXTS = (".jpg", ".jpeg", ".png")

# split -> candidate image directory names (checked in order)
_IMAGE_DIR_NAMES = {
    "train": ["train_images", "train_val_images", "images"],
    "val": ["train_images", "train_val_images", "images"],  # val images live in train_images
    "test": ["test_images", "images"],
}


class DataNotFoundError(FileNotFoundError):
    """Raised when required dataset files are missing."""


@dataclass
class Sample:
    question_id: int
    image_id: str
    question: str
    answers: List[str]
    image_path: str
    split: str
    width: Optional[int] = None
    height: Optional[int] = None
    extra: dict = field(default_factory=dict)


def _resolve_root(root: Optional[str]) -> str:
    return root or os.environ.get("TEXTVQA_ROOT") or DEFAULT_ROOT


DEFAULT_WORK_ROOT = "/kaggle/working"


def search_roots(root: Optional[str] = None) -> List[str]:
    """Thư mục cần quét: root (mặc định /kaggle/input) và, chỉ khi dùng root mặc định,
    thêm thư mục working (file tải về bằng data_fetch nằm ở đó; đổi bằng env
    ``TEXTVQA_WORK``). Root truyền tường minh thì chỉ quét đúng root đó."""
    root = _resolve_root(root)
    roots = [root]
    if root == DEFAULT_ROOT:
        extra = os.environ.get("TEXTVQA_WORK") or DEFAULT_WORK_ROOT
        if extra not in roots:
            roots.append(extra)
    return roots


def find_annotation_file(split: str, root: Optional[str] = None) -> str:
    """Find ``TextVQA_*_<split>.json`` under root (and the working dir for the default root)."""
    roots = search_roots(root)
    existing = [r for r in roots if os.path.isdir(r)]
    if not existing:
        raise DataNotFoundError(
            f"TextVQA: input root '{roots[0]}' does not exist. Add the TextVQA dataset to the notebook."
        )
    suffix = f"_{split}.json"
    for r in existing:  # input trước, working sau
        hits = []
        for dp, _dn, fns in os.walk(r):
            for fn in fns:
                low = fn.lower()
                if low.startswith("textvqa") and low.endswith(suffix) and "cap" not in low:
                    hits.append(os.path.join(dp, fn))
        if hits:
            return sorted(hits)[0]
    raise DataNotFoundError(
        f"TextVQA: annotation file 'TextVQA_*{suffix}' not found under {existing}."
    )


def find_image_dir(split: str, root: Optional[str] = None, ann_path: Optional[str] = None) -> str:
    """Find the directory holding the split's images (``train_val_images`` etc.)."""
    roots = search_roots(root)
    names = _IMAGE_DIR_NAMES.get(split, ["images"])
    candidates: List[str] = []
    for r in roots:
        for dp, dn, _fn in os.walk(r):
            for d in dn:
                if d in names or d == "train_val_images":
                    candidates.append(os.path.join(dp, d))
    # prefer by name priority, then deepest (train_val_images/train_images over its parent)
    def key(p: str):
        b = os.path.basename(p)
        pri = names.index(b) if b in names else len(names)
        return (pri, -p.count(os.sep), p)

    for c in sorted(candidates, key=key):
        if _has_images(c):
            return c
        # nested layout: train_val_images/train_images
        for n in names:
            sub = os.path.join(c, n)
            if os.path.isdir(sub) and _has_images(sub):
                return sub
    raise DataNotFoundError(
        f"TextVQA: image directory for split '{split}' (looked for {names}) with image files "
        f"not found under {roots}."
    )


def _has_images(d: str) -> bool:
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.is_file() and e.name.lower().endswith(IMG_EXTS):
                    return True
    except OSError:
        pass
    return False


def _find_image(image_dir: str, image_id: str) -> Optional[str]:
    for ext in IMG_EXTS:
        p = os.path.join(image_dir, image_id + ext)
        if os.path.isfile(p):
            return p
    return None


_CACHE: Dict[str, Dict[int, List[str]]] = {}


def load_textvqa(
    split: str,
    root: Optional[str] = None,
    ann_path: Optional[str] = None,
    image_dir: Optional[str] = None,
    require_images: bool = True,
) -> List[Sample]:
    """Load a TextVQA split. Samples whose image file is missing are skipped only if
    ``require_images`` is False; otherwise a DataNotFoundError lists the missing count."""
    ann_path = ann_path or find_annotation_file(split, root)
    image_dir = image_dir or find_image_dir(split, root, ann_path)
    with open(ann_path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    rows = blob["data"] if isinstance(blob, dict) and "data" in blob else blob
    if not isinstance(rows, list):
        raise ValueError(f"TextVQA: unexpected annotation format in '{ann_path}'")

    samples: List[Sample] = []
    missing: List[str] = []
    answers_map: Dict[int, List[str]] = {}
    for r in rows:
        iid = str(r["image_id"])
        path = _find_image(image_dir, iid)
        if path is None:
            missing.append(iid)
            continue
        qid = int(r["question_id"])
        ans = list(r.get("answers", []))
        answers_map[qid] = ans
        samples.append(
            Sample(
                question_id=qid,
                image_id=iid,
                question=r["question"],
                answers=ans,
                image_path=path,
                split=split,
                width=r.get("image_width"),
                height=r.get("image_height"),
                extra={"ocr_tokens": r.get("ocr_tokens")} if "ocr_tokens" in r else {},
            )
        )
    if missing and require_images:
        raise DataNotFoundError(
            f"TextVQA: {len(missing)} image file(s) missing in '{image_dir}' "
            f"(e.g. {sorted(set(missing))[:3]})."
        )
    _CACHE[split] = answers_map
    return samples


def load_answers(question_id: int, split: Optional[str] = None, **kw) -> List[str]:
    """Return the 10 human answers for ``question_id``. Searches loaded splits first,
    then loads the given split (or val, then train) if needed."""
    qid = int(question_id)
    for m in _CACHE.values():
        if qid in m:
            return m[qid]
    for sp in ([split] if split else ["val", "train"]):
        try:
            load_textvqa(sp, **kw)
        except DataNotFoundError:
            continue
        if qid in _CACHE.get(sp, {}):
            return _CACHE[sp][qid]
    raise KeyError(f"TextVQA: question_id {qid} not found in any available split.")
