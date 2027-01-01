"""Tests task 3 (eval_runner, qwen_wrap.build_messages/generate_answer, VisionGuard). Fake, không GPU."""
import json
import os
import sys
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import eval_runner, qwen_wrap  # noqa: E402
from src.config import get_config  # noqa: E402
from src.manifest import Manifest, ManifestEntry  # noqa: E402


# ----------------------------------------------------------------------------- helpers
def _cfg(tmp_path):
    cfg = get_config()
    cfg.paths.work_root = str(tmp_path / "work")
    cfg.paths.input_root = str(tmp_path / "input")
    os.makedirs(cfg.paths.work_root, exist_ok=True)
    return cfg


def _pattern_img(path, wh=(200, 120)):
    """Ảnh có nhiều chi tiết sắc nét để blur khác clean rõ rệt."""
    im = Image.new("RGB", wh)
    px = im.load()
    for x in range(wh[0]):
        for y in range(wh[1]):
            px[x, y] = (255 * ((x // 2 + y // 2) % 2),) * 3
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path)
    return path


def _entry(qid, image_id, fallback=None, bbox=(40, 30, 100, 70), expanded=(28, 22, 112, 78)):
    return ManifestEntry(question_id=qid, image_id=image_id, question=f"q{qid}?", answers=["cat"] * 10,
                         roi_bbox_original=list(bbox), roi_bbox_expanded=list(expanded), roi_source="fallback_qwen3b_grounding",
                         blur_radius=2.0, seed=1, roi_fallback=fallback)


def _manifest(entries, locked=True):
    return Manifest(seed=1, size=len(entries), created_at="t", entries=entries, results_seen=locked)


@pytest.fixture
def world(tmp_path):
    cfg = _cfg(tmp_path)
    ents, paths = [], {}
    for i in range(5):
        iid = f"img{i}"
        paths[iid] = _pattern_img(str(tmp_path / "input" / "train_images" / f"{iid}.jpg"))
        ents.append(_entry(100 + i, iid, fallback="full_image" if i == 4 else None))
    return cfg, _manifest(ents), paths


def _gen_ok(answer="cat"):
    def fn(g, q, roi):
        return {"raw": answer, "n_image_tokens": 10, "nonfinite_scores": False}
    return fn


# ----------------------------------------------------------------------------- VisionGuard
class FakeOut(OrderedDict):
    pass


def test_guard_measures_real_max_abs_tensor():
    g = qwen_wrap.VisionGuard(torch.float16)
    out = g(None, (), torch.tensor([[1.0, -7.5], [3.0, 2.0]]))
    assert g.max_abs == 7.5 and g.flags()["vision_max_abs"] == 7.5
    assert out.dtype == torch.float16 and g.calls == 1 and not g.flags()["vision_unmeasured"]


def test_guard_handles_modeloutput_and_tuple():
    g = qwen_wrap.VisionGuard(torch.float16)
    mo = FakeOut(last_hidden_state=torch.tensor([2.0]), pooler_output=torch.tensor([[-9.0, 1.0]]))
    res = g(None, (), mo)
    assert g.max_abs == 9.0 and res["pooler_output"].dtype == torch.float16
    g.reset()
    res = g(None, (), (torch.tensor([4.0]), torch.tensor([-11.0])))
    assert g.max_abs == 11.0 and all(t.dtype == torch.float16 for t in res)


def test_guard_unmeasured_is_visible_not_silent_zero():
    g = qwen_wrap.VisionGuard(torch.float16)
    g(None, (), "không có tensor")
    f = g.flags()
    assert f["vision_unmeasured"] is True and f["vision_calls"] == 1 and f["vision_max_abs"] == 0.0


def test_guard_nonfinite_and_clamp():
    g = qwen_wrap.VisionGuard(torch.float16)
    out = g(None, (), torch.tensor([float("nan"), 1.0]))
    assert g.nonfinite and torch.isnan(out[0])
    g.reset()
    out = g(None, (), torch.tensor([1e6, 1.0]))
    assert g.clamped and not g.nonfinite and float(out[0]) == 65504.0 and g.max_abs == 1e6


def test_guard_registered_on_real_module():
    mod = torch.nn.Linear(2, 2)
    g = qwen_wrap.VisionGuard(torch.float16)
    mod.register_forward_hook(g)
    mod(torch.ones(1, 2))
    assert g.calls == 1 and g.max_abs > 0.0


# ----------------------------------------------------------------------------- build_messages / generate_answer
def test_build_messages_same_prompt_and_roi_hint():
    cfg = get_config()
    a, r = Image.new("RGB", (10, 10)), Image.new("RGB", (5, 5))
    m_ab = qwen_wrap.build_messages(a, "what is it?", None, cfg.prompt_template)
    m_c = qwen_wrap.build_messages(a, "what is it?", r, cfg.prompt_template)
    prompt = cfg.prompt_template.format(question="what is it?")
    assert [c["type"] for c in m_ab[0]["content"]] == ["image", "text"]
    assert [c["type"] for c in m_c[0]["content"]] == ["image", "image", "text"]
    assert m_ab[0]["content"][-1]["text"] == prompt
    assert m_c[0]["content"][-1]["text"] == qwen_wrap.ROI_HINT + "\n" + prompt
    assert m_c[0]["content"][1]["image"] is r and "zoomed" in qwen_wrap.ROI_HINT


def test_fit_roi_crop_bounds():
    big = Image.new("RGB", (2000, 1500))
    out = qwen_wrap.fit_roi_crop(big, max_pixels=512 * 28 * 28)
    assert out.size[0] % 28 == 0 and out.size[1] % 28 == 0 and out.size[0] * out.size[1] <= 512 * 28 * 28
    tiny = qwen_wrap.fit_roi_crop(Image.new("RGB", (30, 20)))
    assert tiny.size[0] * tiny.size[1] >= qwen_wrap.MIN_PIXELS


class FakeProcessor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = []
        for c in messages[0]["content"]:
            parts.append("<IMG>" if c["type"] == "image" else c["text"])
        return "|".join(parts)

    def __call__(self, text, images, return_tensors):
        self.calls.append((text[0], [im.size for im in images]))
        grid = torch.tensor([[1, 2 * (im.size[1] // 28), 2 * (im.size[0] // 28)] for im in images])
        return _Inputs({"input_ids": torch.ones(1, 5, dtype=torch.long), "image_grid_thw": grid})

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in ids[0])]


class _Inputs(dict):
    def to(self, dev):
        return self


class FakeModel:
    device = "cpu"

    def __init__(self, nan_step=False):
        self.kwargs = None
        self.nan_step = nan_step

    def generate(self, **kw):
        self.kwargs = kw
        seq = torch.cat([kw["input_ids"], torch.tensor([[7, 8]])], dim=1)
        s = torch.zeros(1, 4)
        bad = torch.full((1, 4), float("nan")) if self.nan_step else s
        return SimpleNamespace(sequences=seq, scores=(s, bad))


def test_generate_answer_uses_cfg_decoding_and_counts_tokens():
    cfg = get_config()
    proc, model = FakeProcessor(), FakeModel()
    guard = qwen_wrap.VisionGuard(torch.float16)
    res = qwen_wrap.generate_answer(model, proc, Image.new("RGB", (280, 280)), "q?", cfg,
                                    roi_image=Image.new("RGB", (100, 60)), guard=guard)
    assert model.kwargs["num_beams"] == 1 and model.kwargs["do_sample"] is False
    assert model.kwargs["max_new_tokens"] == cfg.decoding.max_new_tokens
    assert res["raw"] == "7 8" and not res["nonfinite_scores"]
    assert len(res["image_tokens_each"]) == 2 and res["n_image_tokens"] == sum(res["image_tokens_each"])
    assert res["vision_unmeasured"] is True  # fake model không chạy hook: phải lộ ra, không im lặng
    assert FakeModel(nan_step=True) and qwen_wrap.generate_answer(
        FakeModel(nan_step=True), FakeProcessor(), Image.new("RGB", (28, 28)), "q", cfg)["nonfinite_scores"]


def test_same_prompt_across_configs_through_generate_answer(world):
    cfg, man, paths = world
    proc = FakeProcessor()
    model = FakeModel()
    gen = lambda g, q, r: qwen_wrap.generate_answer(model, proc, g, q, cfg, roi_image=r)  # noqa: E731
    e = man.entries[0]
    for c in "ABC":
        gi, ri = eval_runner.config_inputs(c, e, paths[e.image_id])
        gen(gi, e.question, ri)
    prompt = cfg.prompt_template.format(question=e.question)
    ta, tb, tc = (t for t, _ in proc.calls)
    assert ta == tb == f"<IMG>|{prompt}"
    assert tc == f"<IMG>|<IMG>|{qwen_wrap.ROI_HINT}\n{prompt}"
    sizes_a, sizes_b = proc.calls[0][1], proc.calls[1][1]
    assert sizes_a == sizes_b and len(proc.calls[2][1]) == 2 and proc.calls[2][1][0] == sizes_a[0]


# ----------------------------------------------------------------------------- config_inputs
def test_config_inputs_a_b_c(world):
    cfg, man, paths = world
    e = man.entries[0]
    clean = Image.open(paths[e.image_id]).convert("RGB")
    ga, ra = eval_runner.config_inputs("A", e, paths[e.image_id])
    gb, rb = eval_runner.config_inputs("B", e, paths[e.image_id])
    gc, rc = eval_runner.config_inputs("C", e, paths[e.image_id])
    assert ra is None and rb is None and list(ga.getdata()) == list(clean.getdata())
    blurred = clean.filter(ImageFilter.GaussianBlur(2.0))
    assert list(gb.getdata()) == list(blurred.getdata()) == list(gc.getdata())
    box = (28, 22, 112, 78)
    assert rc.size == (84, 56)
    assert list(rc.getdata()) == list(blurred.crop(box).getdata())          # crop từ ảnh BLUR
    assert list(rc.getdata()) != list(clean.crop(box).getdata())            # không phải từ ảnh clean


def test_config_c_full_image_rule(world):
    cfg, man, paths = world
    e = man.entries[4]
    assert e.roi_fallback == "full_image"
    gc, rc = eval_runner.config_inputs("C", e, paths[e.image_id])
    assert rc.size == gc.size and list(rc.getdata()) == list(gc.getdata())


def test_config_inputs_bad_name(world):
    cfg, man, paths = world
    with pytest.raises(ValueError):
        eval_runner.config_inputs("D", man.entries[0], paths["img0"])


# ----------------------------------------------------------------------------- run_config
def test_run_config_records_fields_and_scores(world):
    cfg, man, paths = world
    logs = []
    s = eval_runner.run_config("A", man, cfg, _gen_ok("cat"), paths, log=logs.append)
    recs = eval_runner.load_preds(eval_runner.preds_path(cfg.paths.work_root, "A"))
    assert s["n_ok_total"] == 5 and len(recs) == 5
    r = recs[100]
    for k in ("question_id", "pred", "raw", "vqa_acc", "n_image_tokens", "latency_s", "nonfinite", "error"):
        assert k in r
    assert r["vqa_acc"] == 1.0 and r["error"] is None and r["nonfinite"] is False


def test_run_config_requires_locked_manifest(world):
    cfg, man, paths = world
    man.results_seen = False
    with pytest.raises(RuntimeError, match="mark_results_seen"):
        eval_runner.run_config("A", man, cfg, _gen_ok(), paths, log=lambda *_: None)
    assert not os.path.exists(eval_runner.preds_path(cfg.paths.work_root, "A"))


def test_resume_skips_done_and_retries_errors(world):
    cfg, man, paths = world
    calls, fail = [], {"on": True}

    def gen(g, q, r):
        calls.append(q)
        if q == "q102?" and fail["on"]:
            raise RuntimeError("boom")
        return {"raw": "cat", "n_image_tokens": 1}

    eval_runner.run_config("B", man, cfg, gen, paths, limit=3, log=lambda *_: None)
    assert len(calls) == 3
    calls.clear()
    fail["on"] = False
    s = eval_runner.run_config("B", man, cfg, gen, paths, log=lambda *_: None)
    # q100, q101 đã xong -> bỏ qua; q102 (lỗi lần trước) chạy lại + q103, q104
    assert calls == ["q102?", "q103?", "q104?"] and s["n_skipped_resume"] == 2
    recs = eval_runner.load_preds(eval_runner.preds_path(cfg.paths.work_root, "B"))
    assert len(recs) == 5 and all(r["error"] is None for r in recs.values())


def test_failures_are_recorded_not_dropped(world):
    cfg, man, paths = world
    paths = dict(paths)
    del paths["img1"]  # thiếu ảnh

    def gen(g, q, r):
        if q == "q103?":
            raise MemoryError("oom giả")
        return {"raw": "dog", "n_image_tokens": 3}

    eval_runner.run_config("C", man, cfg, gen, paths, log=lambda *_: None)
    recs = eval_runner.load_preds(eval_runner.preds_path(cfg.paths.work_root, "C"))
    assert len(recs) == 5
    assert "không tìm thấy ảnh" in recs[101]["error"] and "MemoryError" in recs[103]["error"]
    assert recs[101]["vqa_acc"] is None and recs[100]["vqa_acc"] == 0.0


def test_stops_after_consecutive_errors(world):
    cfg, man, paths = world

    def gen(g, q, r):
        raise RuntimeError("x")

    with pytest.raises(RuntimeError, match="lỗi liên tiếp"):
        eval_runner.run_config("A", man, cfg, gen, paths, max_consecutive_errors=2, log=lambda *_: None)
    assert len(eval_runner.load_preds(eval_runner.preds_path(cfg.paths.work_root, "A"))) == 2


def test_time_estimate_after_n_samples(world):
    cfg, man, paths = world
    logs, t = [], [0.0]

    def clock():
        t[0] += 1.0
        return t[0]

    eval_runner.run_config("A", man, cfg, _gen_ok(), paths, estimate_after=2, log=logs.append, clock=clock)
    assert any("ĐO THỰC TẾ sau 2 mẫu" in l for l in logs)


def test_load_preds_ignores_truncated_last_line(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text('{"question_id": 1, "error": null}\n{"question_id": 2, "err', encoding="utf-8")
    assert list(eval_runner.load_preds(str(p))) == [1]


def test_find_image_paths(tmp_path):
    p = _pattern_img(str(tmp_path / "in" / "a" / "train_images" / "xyz.jpg"))
    _pattern_img(str(tmp_path / "in" / "b" / "other" / "w.png"))
    got = eval_runner.find_image_paths(["xyz", "w", "nope"], str(tmp_path / "in"))
    assert got["xyz"] == p and "w" in got and "nope" not in got


# ----------------------------------------------------------------------------- tổng hợp
def _fake_preds(man, accs):
    out = {}
    for c, vals in accs.items():
        out[c] = {}
        for e, v in zip(man.entries, vals):
            out[c][e.question_id] = ({"question_id": e.question_id, "vqa_acc": v, "error": None, "pred": "x",
                                      "nonfinite": False, "latency_s": 1.0, "n_image_tokens": 5}
                                     if v is not None else
                                     {"question_id": e.question_id, "vqa_acc": None, "error": "ValueError: x"})
    return out


def test_compute_results_same_excluded_set_and_subsets(world):
    cfg, man, _ = world
    preds = _fake_preds(man, {"A": [1, 1, 0, 0, 1], "B": [0, 1, 0, None, 1], "C": [1, 1, 1, 0, 0]})
    res = eval_runner.compute_results(man, preds, n_boot=200, seed=3)
    assert res["n_excluded_common"] == 1 and list(res["excluded"]) == ["103"]
    assert res["n_failed_per_config"] == {"A": 0, "B": 1, "C": 0}
    allsub = res["subsets"]["all"]
    assert allsub["n"] == 4 and allsub["accuracy"]["A"] == pytest.approx(75.0)
    assert allsub["exp1_B_minus_A"]["improved"] == 0 and allsub["exp1_B_minus_A"]["worsened"] == 1
    assert res["subsets"]["real_roi"]["n"] == 3   # img4 (full_image) bị loại, q103 bị loại
    assert allsub["exp2_C_minus_B"]["ci95"][0] <= allsub["exp2_C_minus_B"]["diff"] <= allsub["exp2_C_minus_B"]["ci95"][1]
    assert eval_runner.results_rows(res)


def test_error_groups_and_sanity(world):
    cfg, man, _ = world
    preds = _fake_preds(man, {"A": [1, 1, 0, 1, 1], "B": [0, 1, 0, 0, 1], "C": [1, 0, 1, 1, 1]})
    preds["B"][100]["pred"] = "!!!!!!!!"
    preds["A"][101]["nonfinite"] = True
    g = eval_runner.error_groups(man, preds)
    assert g["A_right_B_wrong"] == [100, 103] and g["B_wrong_C_right"] == [100, 102, 103]
    assert g["C_worse_than_B"] == [101]
    rep = eval_runner.sanity_report(man, preds)
    assert rep["B"]["n_degenerate_answers"] == 1 and rep["A"]["n_nonfinite"] == 1


def test_run_parallel_runs_all_and_reraises():
    seen = []
    res = eval_runner.run_parallel({0: ["C"], 1: ["A", "B"]}, lambda d, n: seen.append((d, n)) or n)
    assert sorted(seen) == [(0, "C"), (1, "A"), (1, "B")] and set(res) == {"A", "B", "C"}

    def bad(d, n):
        raise ValueError("x")

    with pytest.raises(RuntimeError, match="GPU0"):
        eval_runner.run_parallel({0: ["C"], 1: []}, bad)
