"""Shared setup, text masks, feature metrics and statistics for the restoration-v2 experiments.

Data, preprocessing, the Qwen wrapper and scoring come from the pinned qlrg snapshot, so every arm
follows exactly the protocol of the earlier Q-LRG jobs.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from qlrg.common import dataset_paths, read_config, read_json
from qlrg.grid_alignment import dilate, project
from qlrg.s1_manifests import read_s1_manifests

TUAN = Path("/datastore/dungmt/textvqa/Tuan")
MAIN_S1 = TUAN / "Q-LRG-Robust-Scene-Text-VQA/runs/s1-20261107T051836Z-wymhdtwk/s1"
SNAPSHOT = TUAN / "qlrg-checkpoint-matrix-3ca5992"
PATHS_CONFIG = TUAN / "Q-LRG-crop/configs/paths_hpc.yaml"
P0_RESULTS = TUAN / "qlrg-p0-diagnostics/results"
OVERLAP = 0.05
HEIGHT_BINS = ((0, 8), (8, 12), (12, 16), (16, 24), (24, 40), (40, float("inf")))
BIN_LABELS = tuple(f"h{lo}-{hi}" if hi != float("inf") else f"h{lo}+" for lo, hi in HEIGHT_BINS)


def setup():
    run = read_json(MAIN_S1 / "run.json")
    paths = dataset_paths(read_config(PATHS_CONFIG))
    model_config = read_config(SNAPSHOT / "configs/model_qwen.yaml")
    manifests, hashes = read_s1_manifests(Path(run["dataset_dir"]), paths["textvqa"])
    return {"s1_config": run["config"], "paths": paths, "model_config": model_config,
            "manifests": manifests, "dataset_hashes": hashes}


def fraction(key):
    """Deterministic number in [0, 1) from a string."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(1 << 48)


def ids_hash(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _pairs(points):
    return [[float(points[i]), float(points[i + 1])] for i in range(0, len(points) - 1, 2)]


def load_textocr_words(textocr_path, images):
    """TextOCR polygons for train-split images; drops images whose annotated size differs."""
    with open(textocr_path, encoding="utf-8") as handle:
        ocr = json.load(handle)
    words, mismatched = {}, 0
    for image in images:
        image_id = image["image_id"]
        meta = ocr["imgs"].get(image_id)
        rows = []
        if meta is not None and [meta["width"], meta["height"]] == image["size"]:
            for annotation_id in ocr["imgToAnns"].get(image_id, []):
                points = ocr["anns"][str(annotation_id)]["points"]
                if len(points) >= 6 and len(points) % 2 == 0:
                    rows.append({"polygon": _pairs(points)})
        elif meta is not None:
            mismatched += 1
        words[image_id] = rows
    del ocr
    return words, mismatched


def load_split_words(split):
    """Compact word table written by the P0 diagnostics (val_inner or official_val)."""
    return read_json(P0_RESULTS / split / f"ocr_words_{split}.json")


def load_grounding(split):
    path = P0_RESULTS / split / f"question_grounding_{split}.json"
    return {row["question_id"]: row for row in read_json(path)} if path.is_file() else {}


def region_masks(words, size, grid):
    text = project(words, size, grid, "overlap", OVERLAP) if words else np.zeros(grid, dtype=bool)
    near = dilate(text, 1)
    return {"text": text.reshape(-1), "ring": (near & ~text).reshape(-1), "background": (~near).reshape(-1)}


@torch.no_grad()
def region_errors(feature, clean, masks):
    """Per-region sums of token MSE and cosine against the CLEAN reference feature."""
    f, c = feature.float(), clean.float()
    err = (f - c).pow(2).mean(-1).double().cpu().numpy()
    cos = torch.nn.functional.cosine_similarity(f, c, dim=-1).double().cpu().numpy()
    return {name: {"tokens": int(m.sum()), "err": float(err[m].sum()), "cos": float(cos[m].sum())}
            for name, m in masks.items()}


def cluster_bootstrap(values, groups, repeats=2000, seed=20261126):
    """Mean and 95% interval from resampling image clusters; returns (mean, low, high)."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    counts = np.bincount(index).astype(float)
    sums = np.bincount(index, weights=values)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, repeats, 256):
        draw = rng.integers(len(counts), size=(min(256, repeats - start), len(counts)))
        estimates.append(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
    low, high = np.quantile(np.concatenate(estimates), [0.025, 0.975])
    return float(values.mean()), float(low), float(high)
