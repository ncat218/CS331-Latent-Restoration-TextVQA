"""Smoke test: chạy các cell THẬT của 02_plugnet_adaptation_training.ipynb trên ổ đĩa giả (TextOCR giả, ảnh nhiễu, vision tower
mini có hoán vị cửa sổ thật, processor giả dùng image processor thật). Không GPU, không ghi ra ngoài thư mục tạm.
Kiểm tra LUỒNG cell (không kiểm tra khả năng học: việc đó có test riêng ở test_task_4.py)."""
import ast
import contextlib
import io
import json
import os
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from fakes02 import FakeQwenProcessor, fake_image, fake_words, make_tiny_visual, small_cfg  # noqa: E402
from src import qwen_wrap  # noqa: E402
from src.manifest import Manifest, ManifestEntry, save_manifest  # noqa: E402

NB_PATH = os.path.join(ROOT, "02_plugnet_adaptation_training.ipynb")
ORDER = ["c01", "c03", "c05", "c07", "c09", "c11", "c13", "c15", "c17", "c19", "c21", "c23", "c25", "c27", "c29", "c31",
         "c33", "c35", "c37", "c39"]


def test_notebook_valid_and_cells_parse():
    import nbformat
    nb = nbformat.read(NB_PATH, as_version=4)
    nbformat.validate(nb)
    ids = [c["id"] for c in nb.cells]
    assert len(ids) == len(set(ids)) and set(ORDER) <= set(ids)
    pos = {i: k for k, i in enumerate(ids)}
    assert all(pos[a] < pos[b] for a, b in zip(ORDER, ORDER[1:]))
    for c in nb.cells:
        if c.cell_type == "code":
            ast.parse(c.source)
    src = {c["id"]: c.source for c in nb.cells}
    assert src["c25"].index("require_gates") < src["c25"].index("T.train(")          # guard TRƯỚC khi huấn luyện
    md = "".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for kw in ("PlugNet-inspired adaptation", "CTC", "STR-vs-VLM", "FSM", "FEM", "PSU", "probe_raw", "probe_clean", "Gate_3", "FP32"):
        assert kw in md, kw
    assert "gate1_passed" in src["c05"] and "assert_no_leak" in src["c05"]


def _write_disk(tmp_path):
    inp = tmp_path / "kaggle" / "input"
    imgs = inp / "datasets" / "u" / "textocr" / "train_val_images" / "train_images"
    imgs.mkdir(parents=True)
    train_ids, hold_ids = [f"tr{i:02d}" for i in range(10)], [f"ho{i:02d}" for i in range(5)]
    anns, imgs_meta, k = {}, {}, 0
    for n, iid in enumerate(train_ids + hold_ids):
        fake_image(640, 480, n).save(imgs / f"{iid}.jpg", quality=95)
        imgs_meta[iid] = {"id": iid, "width": 640, "height": 480}
        for w in fake_words(iid, 640, 480, 6, n):
            anns[f"a{k}"] = {"image_id": iid, "bbox": w.bbox, "utf8_string": w.utf8_string, "points": []}
            k += 1
    (inp / "datasets" / "u" / "textocr" / "TextOCR_0.1_train.json").write_text(json.dumps({"imgs": imgs_meta, "anns": anns}))
    prev = inp / "notebooks" / "u" / "nb00-output"
    prev.mkdir(parents=True)
    (prev / "split.json").write_text(json.dumps({"seed": 1337, "holdout_ratio": 0.1, "train": train_ids, "holdout": hold_ids,
                                                 "val_leak_checked": True}))
    (prev / "architecture_inspection.json").write_text(json.dumps({
        "status": "ok", "attn_implementation": "sdpa", "config_depth": 32, "fullatt_block_indexes": [7, 15, 23, 31], "window_size": 112,
        "spatial_merge_size": 2, "patch_size": 14, "hidden_size": 8, "out_hidden_size": 64, "tokens_pre_merger": 704,
        "tokens_post_merger": 176, "merged_grid_hw": [11, 16], "vit_tap_levels_used": [7, 15, 23, 31], "base_gpu_gb": 7.1,
        "evidence": ["ok"], "decision": {"enhancer_position": "after_merger"}}))
    (prev / "gate_state.json").write_text(json.dumps({"gate1_passed": True, "gate1_report": {"num_samples": 16}}))
    entries = [ManifestEntry(question_id=i, image_id="val00", question="q?", answers=["a"] * 10, roi_bbox_original=[10, 10, 60, 40],
                             roi_bbox_expanded=[0, 0, 70 + 3 * i, 50 + 2 * i], roi_source="x", blur_radius=2.0, seed=1) for i in range(60)]
    save_manifest(Manifest(seed=1, size=60, created_at="t", entries=entries), str(prev / "manifest.json"))
    work = tmp_path / "kaggle" / "working"
    work.mkdir()
    return inp, work


def _run(tmp_path, monkeypatch, cell_ids, ns=None, cfg=None):
    import nbformat
    nb = nbformat.read(NB_PATH, as_version=4)
    src = {c["id"]: c.source for c in nb.cells}
    ns = ns if ns is not None else {}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for cid in cell_ids:
            exec(compile(src[cid], f"<cell {cid}>", "exec"), ns)
            if cid == "c01":
                ns["get_config"] = lambda: cfg
    return out.getvalue()


def _cfg(inp, work):
    cfg = small_cfg()
    cfg.paths.work_root, cfg.paths.input_root = str(work), str(inp)
    cfg.train.num_workers, cfg.train.holdout_n, cfg.train.max_steps = 0, 3, 4
    cfg.gates.g1_vis_samples, cfg.gates.g3_small_set_size, cfg.gates.g3_max_steps, cfg.gates.g3_log_every = 2, 4, 6, 3
    # smoke chỉ kiểm tra LUỒNG: nới tiêu chí Gate_3 (khả năng học được kiểm ở test_task_4.py)
    cfg.gates.g3_cer_max, cfg.gates.g3_word_acc_min, cfg.gates.g3_loss_drop, cfg.gates.g3_identity_eps = 100.0, 0.0, 100.0, 0.0
    return cfg


def test_run_notebook_cells_end_to_end(tmp_path, monkeypatch):
    inp, work = _write_disk(tmp_path)
    cfg = _cfg(inp, work)
    proc = FakeQwenProcessor()
    vis = make_tiny_visual(cfg.enhancer.d_model)
    monkeypatch.setattr(qwen_wrap, "load_qwen_visual", lambda c, **kw: (
        vis, proc, {"n_visual_params": sum(p.numel() for p in vis.parameters()), "vision_param_dtypes": ["torch.float32"], "vram": {}}))
    monkeypatch.chdir(ROOT)
    ns = {"__name__": "nb02_test", "WORK_ROOT": str(work), "N_STATS": 6, "THROUGHPUT_STEPS": 3, "BOOT_N": 40, "N_QUAL": 4}
    text = _run(tmp_path, monkeypatch, ORDER, ns, cfg)

    assert "assert_no_leak OK" in text and "Gate_1b: PASS" in text and "Gate_2 PASS" in text and "Gate_3 PASS" in text
    assert "NGÂN SÁCH ĐƯỢC CHỌN: 4 step" in text and "Xong: step 4/4" in text
    assert "Cache đặc trưng ra đĩa:" in text and "cache tắt trong config" in text
    assert "Domain match" in text and "Holdout: 3 crop" in text
    gs = json.loads((work / "gate_state.json").read_text(encoding="utf-8"))
    assert all(gs[k] is True for k in ("gate1_passed", "gate1b_passed", "gate2_passed", "gate3_passed"))
    ck = work / "ckpt"
    assert (ck / "last.pt").is_file() and (ck / "best.pt").is_file() and (ck / "train_plan.json").is_file()
    import torch
    st = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
    # probe_clean bật lại mặc định (lần 3): checkpoint có head_clean
    assert st["step"] == 4 and set(st["modules"]) == {"enhancer", "head", "psu", "head_raw", "head_clean"}
    assert not any(k.startswith(("visual", "model")) for m in st["modules"].values() for k in m)
    logs = (work / "logs" / "train_log.jsonl").read_text().strip().splitlines()
    assert len(logs) == 4 and {"rec", "sr", "raw", "clean", "alpha", "ident_med", "grad_norm_main"} <= set(json.loads(logs[0]))
    assert (work / "logs" / "eval_log.jsonl").is_file()
    met = json.loads((work / "notebook02_metrics.json").read_text(encoding="utf-8"))
    assert met["steps_done"] == 4 and met["params"]["enhancer"] > 0 and "main-raw" in met["holdout_bootstrap"]
    assert {"main", "raw", "clean"} <= set(met["holdout_final"]["best"])
    figs = {p.name for p in (work / "figs").glob("fig02_*.png")}
    assert {"fig02_gate1b_00.png", "fig02_gate3.png", "fig02_training_curves.png", "fig02_breakdown.png", "fig02_qualitative.png",
            "fig02_feature_diag.png", "fig02_domain_match.png", "fig02_supervision.png"} <= figs
    names = set(zipfile.ZipFile(work / "notebook02_results.zip").namelist())
    assert {"notebook02_metrics.json", "config_dump.json", "gate_state.json", "logs/train_log.jsonl", "logs/eval_log.jsonl"} <= names
    assert not any(n.endswith((".pt", ".pth", ".safetensors", ".bin")) for n in names)
    # Qwen (vision giả) không bị đổi
    assert not any(p.requires_grad for p in vis.parameters())
    for sub in ("working", "input", "_helpers"):                  # không ghi vào /kaggle thật (= <ổ đĩa>:\kaggle trên Windows)
        assert not os.path.exists(os.path.abspath("/kaggle/" + sub)), sub

    # resume: chạy lại c21+c25 trong namespace mới -> dùng lại plan, nhận checkpoint, không huấn luyện thêm
    ns2 = {"__name__": "nb02_test2", "WORK_ROOT": str(work), "N_STATS": 4, "THROUGHPUT_STEPS": 3, "BOOT_N": 20, "N_QUAL": 2}
    text2 = _run(tmp_path, monkeypatch, ORDER[:13], ns2, cfg)
    assert "Dùng lại kế hoạch đã lưu: 4 step" in text2 and "RESUME từ" in text2 and "Đã đủ 4 step" in text2


def test_training_refused_when_a_gate_failed(tmp_path, monkeypatch):
    inp, work = _write_disk(tmp_path)
    cfg = _cfg(inp, work)
    proc = FakeQwenProcessor()
    vis = make_tiny_visual(cfg.enhancer.d_model)
    monkeypatch.setattr(qwen_wrap, "load_qwen_visual", lambda c, **kw: (
        vis, proc, {"n_visual_params": 1, "vision_param_dtypes": ["torch.float32"], "vram": {}}))
    monkeypatch.chdir(ROOT)
    ns = {"__name__": "nb02_refuse", "WORK_ROOT": str(work), "N_STATS": 4, "THROUGHPUT_STEPS": 3}
    _run(tmp_path, monkeypatch, ORDER[:12], ns, cfg)               # tới holdout (c23), chưa train
    from src import gates
    gates.write_gate_state(cfg, gate3_passed=False)                 # một gate bị đánh dấu thất bại
    with pytest.raises(gates.GateError, match="gate3_passed"):
        _run(tmp_path, monkeypatch, ["c25"], ns, cfg)
    assert not (work / "ckpt" / "last.pt").exists()
