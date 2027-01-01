"""Tách Train/Holdout theo image_id bằng hash có seed; kiểm tra rò rỉ.

Split by image_id with a seeded hash so a given image_id always lands in the same
side for a given seed (stable, reproducible, order-independent).
"""
from __future__ import annotations

import hashlib
from typing import Iterable, List, Tuple


def _bucket(image_id: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{image_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)  # in [0, 1)


def split_by_image_id(
    image_ids: Iterable, seed: int, holdout_ratio: float
) -> Tuple[List[str], List[str]]:
    """Trả về (train_ids, holdout_ids) là các image_id duy nhất, đã sắp xếp."""
    if not 0.0 <= holdout_ratio <= 1.0:
        raise ValueError(f"holdout_ratio must be in [0, 1], got {holdout_ratio}")
    uniq = sorted({str(i) for i in image_ids})
    train, holdout = [], []
    for i in uniq:
        (holdout if _bucket(i, seed) < holdout_ratio else train).append(i)
    return train, holdout


def assert_no_leak(train: Iterable, holdout: Iterable, val_ids: Iterable) -> None:
    """Báo lỗi nếu train/holdout có image_id chung, hoặc giao với TextVQA val."""
    tr, ho, va = {str(i) for i in train}, {str(i) for i in holdout}, {str(i) for i in val_ids}
    both = tr & ho
    if both:
        raise AssertionError(
            f"Leak: {len(both)} image_id in both train and holdout (e.g. {sorted(both)[:3]})"
        )
    leak = (tr | ho) & va
    if leak:
        raise AssertionError(
            f"Leak: {len(leak)} train/holdout image_id overlap TextVQA val (e.g. {sorted(leak)[:3]})"
        )
