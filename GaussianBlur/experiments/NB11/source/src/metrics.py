"""Metrics: VQA soft accuracy (EvalAI/MMF), CER, Word_Accuracy, paired bootstrap.

numpy only. No plain exact match is used as the main VQA metric.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

# --------------------------------------------------------------------------
# EvalAI answer processing (as in MMF m4c_evaluators / EvalAIAnswerProcessor)
# --------------------------------------------------------------------------
_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "didnt": "didn't", "doesnt": "doesn't", "dont": "don't",
    "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't", "hed": "he'd",
    "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's",
    "id": "i'd", "im": "i'm", "ive": "i've", "isnt": "isn't", "itd": "it'd",
    "itll": "it'll", "lets": "let's", "maam": "ma'am", "mightve": "might've",
    "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't",
    "shant": "shan't", "shed": "she'd", "shes": "she's", "shouldve": "should've",
    "shouldnt": "shouldn't", "thats": "that's", "thered": "there'd",
    "theres": "there's", "theyd": "they'd", "theyll": "they'll",
    "theyre": "they're", "theyve": "they've", "wasnt": "wasn't", "wed": "we'd",
    "weve": "we've", "werent": "weren't", "whatll": "what'll",
    "whatre": "what're", "whats": "what's", "whatve": "what've",
    "whens": "when's", "whered": "where'd", "wheres": "where's",
    "whereve": "where've", "whod": "who'd", "wholl": "who'll", "whos": "who's",
    "whove": "who've", "whyll": "why'll", "whyre": "why're", "whys": "why's",
    "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't",
    "yall": "y'all", "youd": "you'd", "youll": "you'll", "youre": "you're",
    "youve": "you've",
}
_NUMBER_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10",
}
_ARTICLES = {"a", "an", "the"}
_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
_PUNCT = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_",
          "-", ">", "<", "@", "`", ",", "?", "!"]


def _process_punctuation(text: str) -> str:
    out = text
    for p in _PUNCT:
        if (p + " " in text or " " + p in text) or (re.search(_COMMA_STRIP, text) is not None):
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return _PERIOD_STRIP.sub("", out)


def _process_digit_article(text: str) -> str:
    words = []
    for w in text.lower().split():
        w = _NUMBER_MAP.get(w, w)
        if w in _ARTICLES:
            continue
        words.append(_CONTRACTIONS.get(w, w))
    return " ".join(words)


def normalize_answer(answer: str) -> str:
    """EvalAI answer normalisation: lowercase, punctuation, number words, articles."""
    answer = str(answer).replace("\n", " ").replace("\t", " ").strip().lower()
    answer = _process_punctuation(answer)
    return _process_digit_article(answer)


def vqa_accuracy(pred: str, gts10: Sequence[str]) -> float:
    """Soft VQA accuracy: mean over leave-one-out subsets of min(#match/3, 1).

    For 10 answers this averages the 10 choose-9 subsets.
    """
    p = normalize_answer(pred)
    gts = [normalize_answer(g) for g in gts10]
    n = len(gts)
    if n == 0:
        return 0.0
    total_match = sum(g == p for g in gts)
    accs = []
    for i in range(n):
        m = total_match - (1 if gts[i] == p else 0)
        accs.append(min(m / 3.0, 1.0))
    return float(np.mean(accs))


# --------------------------------------------------------------------------
# Recognition metrics
# --------------------------------------------------------------------------
def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return int(prev[-1])


def cer(pred: str, gt: str) -> float:
    """Character error rate = edit distance / len(gt). Empty gt: 0 if pred empty else 1."""
    if len(gt) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return _levenshtein(pred, gt) / len(gt)


def word_accuracy(preds: Sequence[str], gts: Sequence[str]) -> float:
    """Fraction of recognised words that equal the ground-truth word (STR word accuracy)."""
    if len(preds) != len(gts):
        raise ValueError(f"length mismatch: {len(preds)} vs {len(gts)}")
    if len(gts) == 0:
        return 0.0
    return float(np.mean([p == g for p, g in zip(preds, gts)]))


# --------------------------------------------------------------------------
# Paired comparison
# --------------------------------------------------------------------------
def paired_bootstrap_ci(a, b, n: int = 10000, seed: int = 0, alpha: float = 0.05,
                        chunk: int = 500) -> tuple[float, float]:
    """95% percentile CI of mean(b - a) via paired bootstrap over samples."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length")
    if a.size == 0:
        raise ValueError("empty input")
    diff = b - a
    rng = np.random.default_rng(seed)
    means = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        idx = rng.integers(0, diff.size, size=(e - s, diff.size))
        means[s:e] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_counts(a, b, eps: float = 1e-9) -> dict:
    """Count samples where b improved / worsened / equals a. Sums to len(a)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a and b must have equal shape")
    d = b - a
    improved = int((d > eps).sum())
    worsened = int((d < -eps).sum())
    return {"improved": improved, "worsened": worsened,
            "unchanged": int(d.size - improved - worsened)}
