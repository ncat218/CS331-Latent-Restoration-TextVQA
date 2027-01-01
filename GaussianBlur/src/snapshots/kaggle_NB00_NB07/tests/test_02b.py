"""Smoke test: chạy các cell THẬT của 02b_plugnet_llm_reader_training.ipynb trên ổ đĩa giả (TextOCR giả, ảnh nhiễu, LM/vision giả,
processor giả dùng image processor thật). CPU, không tải model, mọi ghi nằm trong thư mục tạm.
Logic từng thành phần (target, mask, identity, gradient, scaler, Gate_0b, stop rule, resume) được test ở test_llm_reader.py;
ở đây kiểm tra LUỒNG cell, guard và nhánh Gate_0b FAIL, cùng vài bất biến của notebook."""
import ast
import contextlib
import io
import json
import os
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from fakes02 import small_cfg  # noqa: E402
from fakes_llm import make_tiny_llm  # noqa: E402
from test_notebook02_smoke import _write_disk  # noqa: E402
from src import gates, qwen_wrap, train_llm as TL  # noqa: E402

NB_PATH = os.path.join(ROOT, "02b_plugnet_llm_reader_training.ipynb")
ORDER = ["c01", "c03", "c05", "c07", "c09", "c11", "c13", "c14", "c14b", "c15", "c17", "c19", "c21", "c23", "c25", "c27", "c29", "c31", "c33", "c35"]
TRAIN_END = ORDER.index("c21") + 1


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
    assert src["c14b"].index("gate0b_report_corpus") > 0 and "gate0b_message" in src["c14b"] and "n_over1" in src["c13"]
    assert "gần như đọc crop clean, không có gì" not in src["c14b"]                        # thông báo sai cũ không còn trong cell
    assert src["c21"].index("require_llm_gates") < src["c21"].index("TL.train(")          # guard TRƯỚC khi huấn luyện
    for cid in ("c15", "c17", "c19", "c21", "c23", "c25", "c27", "c29", "c31"):             # mọi cell sau Gate_0b bị bọc guard
        assert src[cid].startswith(("if STOP_REASON", "if STOP_REASON or not")), cid
    assert "gate1_passed" in src["c05"] and "assert_no_leak" in src["c05"] and "llm_baselines.json" in src["c13"]
    assert "notebook02b_results.zip" in src["c35"] and "BAD_EXT" in src["c35"] and "ckpt_llm" in src["c35"]
    md = "".join(c.source for c in nb.cells if c.cell_type == "markdown")
    assert "SAU khi thấy kết quả Gate_0b" in md and "cer_crop" in md and "0.156" in md and "0.207" in md          # giải thích lệch kế hoạch
    for kw in ("LLM-in-the-loop", "Gate_0b", "Gate_2b", "Gate_3b", "cấu hình thứ 4", "chưa tune", "mm_token_type_ids", "Config D", "GradScaler",
               "adapted", "newly proposed", "inherited", "Save Version", "2e-4"):
        assert kw in md, kw
    assert "0.947" in md and "0.997" in md and "78.72" in md                              # bối cảnh trung thực của các lần chạy trước


def _run(cell_ids, ns, cfg):
    import nbformat
    nb = nbformat.read(NB_PATH, as_version=4)
    src = {c["id"]: c.source for c in nb.cells}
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
    r = cfg.llm_reader
    r.num_workers, r.holdout_n, r.max_steps = 0, 3, 4
    r.grad_accum, r.warmup_steps, r.eval_every, r.ckpt_every, r.log_every, r.throughput_steps = 2, 1, 2, 1, 1, 3
    r.max_target_tokens, r.gen_margin, r.bootstrap_n = 20, 4, 40
    r.stop_rule_step = 10 ** 6                                                   # smoke: quy tắc dừng có test riêng
    r.gate3b_n, r.gate3b_max_steps, r.gate3b_check_every, r.gate3b_loss_drop, r.gate3b_cer_margin = 4, 4, 2, 100.0, -100.0
    cfg.gates.g1_vis_samples = 2
    return cfg


def _patch(monkeypatch, cfg, passed):
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    monkeypatch.setattr(qwen_wrap, "load_qwen", lambda c, **kw: (model, proc, {"vision_param_dtypes": ["torch.float32"], "lm_param_dtypes": ["torch.float32"], "vram": {}}))
    real = TL.restore_gap_decision

    def decide(raw, clean, gap, n=2000, seed=0):
        d = real(raw, clean, gap, n, seed)
        return {**d, "passed": passed}                                           # LM giả không có khoảng cách raw→clean có ý nghĩa: ép nhánh cần test
    monkeypatch.setattr(TL, "restore_gap_decision", decide)
    monkeypatch.chdir(ROOT)
    return model


def test_run_notebook_cells_end_to_end(tmp_path, monkeypatch):
    inp, work = _write_disk(tmp_path)
    cfg = _cfg(inp, work)
    model = _patch(monkeypatch, cfg, True)
    ns = {"__name__": "nb02b_test", "N_STATS": 5, "N_QUAL": 3}
    text = _run(ORDER, ns, cfg)

    assert "assert_no_leak OK" in text and "Gate_1b: PASS" in text and "Gate_0b:" in text and "-> PASS" in text
    assert "Gate_2b PASS" in text and "Gate_3b PASS" in text and "NGÂN SÁCH ĐƯỢC CHỌN: 4 step" in text and "Xong: step 4/4" in text
    assert "NGƯỠNG ĐẶT TRƯỚC" in text and "Gate_0b" in text.split("NGƯỠNG ĐẶT TRƯỚC")[1][:400]
    gs = json.loads((work / "gate_state.json").read_text(encoding="utf-8"))
    assert gs["gate0b_report"]["metric"] == "cer_crop" and "corpus_gap" in gs["gate0b_report"] and "gate0b_report_corpus" in gs
    assert all(gs[f"{n}_passed"] is True for n in TL.GATE_NAMES) and gs["gate1_passed"] is True and gs["gate_llm_hash"] == TL.llm_config_hash(cfg)
    ck = work / "ckpt_llm"
    assert (ck / "last.pt").is_file() and (ck / "best.pt").is_file() and (ck / "train_plan.json").is_file()
    assert not (work / "ckpt").exists()                                          # không đụng thư mục checkpoint của notebook 02
    st = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
    assert st["step"] == 4 and set(st["modules"]) == {"enhancer", "psu"} and "scaler" in st
    assert not any(k.startswith(("visual", "model", "lm_head", "embed")) for m in st["modules"].values() for k in m)   # không có trọng số Qwen
    logs = (work / "logs_llm" / "train_log.jsonl").read_text().strip().splitlines()
    assert len(logs) == 4 and {"ce", "sr", "grad_norm", "skipped", "loss_scale", "alpha", "ident_med"} <= set(json.loads(logs[0]))
    assert (work / "logs_llm" / "eval_log.jsonl").is_file() and (work / "llm_baselines.json").is_file()
    met = json.loads((work / "notebook02b_metrics.json").read_text(encoding="utf-8"))
    assert met["primary_metric"] == "cer_crop" and "cer_crop" in met["baseline"]["raw"] and "bootstrap_corpus" in met and "gate0b_corpus" in met
    assert met["steps_done"] == 4 and met["stop_reason"] is None and "main_best-raw" in met["bootstrap"] and "clean-raw" in met["bootstrap"]
    assert met["gate2b"]["passed"] and met["gate3b"]["passed"] and met["baseline"]["raw"]["n"] == 3 and met["params"]["enhancer"] > 0
    figs = {p.name for p in (work / "figs").glob("fig02b_*.png")}
    assert {"fig02b_data_check.png", "fig02b_target_stats.png", "fig02b_gate3b.png", "fig02b_training_curves.png", "fig02b_eval_curves.png",
            "fig02b_breakdown_height.png", "fig02b_metric_outliers.png", "fig02b_qualitative.png", "fig02b_feature_diag.png"} <= figs
    names = set(zipfile.ZipFile(work / "notebook02b_results.zip").namelist())
    assert {"notebook02b_metrics.json", "config_dump_02b.json", "gate_state.json", "logs_llm/train_log.jsonl", "llm_baselines.json"} <= names
    assert not any(n.endswith((".pt", ".pth", ".safetensors", ".bin")) for n in names)
    assert not any(p.requires_grad for p in model.parameters())                  # Qwen (giả) vẫn frozen
    for sub in ("working", "input", "_helpers"):                                 # không ghi vào /kaggle thật
        assert not os.path.exists(os.path.abspath("/kaggle/" + sub)), sub

    # resume: chạy lại tới cell huấn luyện trong namespace mới -> dùng lại baseline + plan, nhận checkpoint, không huấn luyện thêm
    ns2 = {"__name__": "nb02b_test2", "N_STATS": 3}
    text2 = _run(ORDER[:TRAIN_END], ns2, cfg)
    assert "Dùng lại baseline đã tính" in text2 and "Dùng lại kế hoạch đã lưu: 4 step" in text2 and "RESUME từ" in text2 and "Đã đủ 4 step" in text2


def test_gate0b_fail_skips_training_and_still_reports(tmp_path, monkeypatch):
    inp, work = _write_disk(tmp_path)
    cfg = _cfg(inp, work)
    _patch(monkeypatch, cfg, False)
    text = _run(ORDER, {"__name__": "nb02b_g0b", "N_STATS": 4}, cfg)
    assert "-> FAIL" in text and "KHÔNG huấn luyện" in text and "Gate_0b FAIL" in text and "CER corpus" in text and "bỏ qua cell này" in text
    assert "Gate_2b PASS" not in text and "Gate_3b PASS" not in text and "Xong: step" not in text
    assert not (work / "ckpt_llm" / "last.pt").exists() and not (work / "ckpt_llm" / "train_plan.json").exists()
    gs = json.loads((work / "gate_state.json").read_text(encoding="utf-8"))
    assert gs["gate0b_passed"] is False and gs.get("gate2b_passed") is None
    met = json.loads((work / "notebook02b_metrics.json").read_text(encoding="utf-8"))
    assert met["stop_reason"] and "Gate_0b FAIL" in met["stop_reason"] and "steps_done" not in met and met["baseline"]["clean"]["n"] == 3
    names = set(zipfile.ZipFile(work / "notebook02b_results.zip").namelist())
    assert {"notebook02b_metrics.json", "llm_baselines.json"} <= names


def test_training_refused_when_a_gate_failed(tmp_path, monkeypatch):
    inp, work = _write_disk(tmp_path)
    cfg = _cfg(inp, work)
    _patch(monkeypatch, cfg, True)
    ns = {"__name__": "nb02b_refuse", "N_STATS": 4}
    _run(ORDER[:TRAIN_END - 1], ns, cfg)                                         # tới hết throughput (c19), chưa train
    TL.write_llm_gate(cfg, "gate3b", False)
    with pytest.raises(gates.GateError, match="gate3b_passed"):
        _run(["c21"], ns, cfg)
    assert not (work / "ckpt_llm" / "last.pt").exists()


def test_build_inputs_rejects_missing_mm_token_type_ids():
    from fakes_llm import FakeLLMProcessor
    from fakes02 import fake_image

    class NoMM(FakeLLMProcessor):
        def __call__(self, *a, **k):
            o = super().__call__(*a, **k)
            o.pop("mm_token_type_ids")
            return o
    with pytest.raises(RuntimeError, match="mm_token_type_ids"):
        TL.build_inputs(NoMM(), fake_image(224, 224, 0), "x")


def test_lm_train_mode_restores_eval():
    model, _ = make_tiny_llm(64)
    assert not model.training
    with TL.lm_train_mode(model, True):
        assert model.training
    assert not model.training
    with TL.lm_train_mode(model, False):
        assert not model.training


def test_baselines_reused_from_kaggle_input_without_regeneration(tmp_path, monkeypatch):
    """Phiên mới: output phiên trước (llm_baselines.json + gate_state.json cũ với Gate_0b FAIL) nằm dưới /kaggle/input/... lồng sâu.
    Không được gọi lại eval_reader (generate); Gate_0b tính lại từ ed/len đã lưu và ghi đè gate_state, giữ quyết định cũ."""
    import shutil
    inp, work1 = _write_disk(tmp_path / "s1")
    cfg1 = _cfg(inp, work1)
    _patch(monkeypatch, cfg1, True)
    ns1 = {"__name__": "nb02b_s1", "N_STATS": 3}
    _run(ORDER[:ORDER.index("c13") + 1], ns1, cfg1)
    saved = json.loads((work1 / "llm_baselines.json").read_text(encoding="utf-8"))
    # biến baseline thành "phiên trước": xoá cer_crop (file cũ không có), gate_state cũ có gate0b FAIL theo corpus
    for k in ("raw", "clean"):
        for f in ("crop_cer", "cer_crop", "n_over1", "crop_cer_ci", "cer_crop_ci", "n_over1_ci"):
            saved[k].pop(f, None)
    prev = inp / "notebooks" / "u" / "nb02b-output" / "v1"
    prev.mkdir(parents=True)
    (prev / "llm_baselines.json").write_text(json.dumps(saved), encoding="utf-8")
    old = {"gate1_passed": True, "gate_llm_hash": TL.llm_config_hash(cfg1), "gate0b_passed": False,
           "gate0b_report": {"gap": 0.156, "lo": -0.121, "hi": 0.436, "min_gap": 0.05}}
    (prev / "gate_state.json").write_text(json.dumps(old), encoding="utf-8")

    inp2, work2 = _write_disk(tmp_path / "s2")                                   # phiên mới, working trống
    shutil.copytree(prev.parent.parent, inp2 / "notebooks" / "u" / "nb02b-output")
    cfg2 = _cfg(inp2, work2)
    _patch(monkeypatch, cfg2, True)
    monkeypatch.undo()                                                           # bỏ patch ép passed; patch lại chỉ load_qwen
    model, proc = make_tiny_llm(cfg2.enhancer.d_model)
    monkeypatch.setattr(qwen_wrap, "load_qwen", lambda c, **kw: (model, proc, {"vision_param_dtypes": [], "lm_param_dtypes": [], "vram": {}}))
    monkeypatch.chdir(ROOT)
    calls = []
    monkeypatch.setattr(TL, "eval_reader", lambda *a, **k: calls.append(a[-1]) or (_ for _ in ()).throw(AssertionError("eval_reader không được gọi")))
    monkeypatch.setattr(TL, "generate_text", lambda *a, **k: (_ for _ in ()).throw(AssertionError("generate_text không được gọi")))
    ns2 = {"__name__": "nb02b_s2", "N_STATS": 3}
    text = _run(["c01", "c03", "c05", "c07", "c09", "c11", "c13", "c14", "c14b"], ns2, cfg2)
    assert not calls and "Dùng lại baseline đã tính" in text and "KHÔNG sinh lại raw/clean" in text
    assert ns2["RAW"]["cer_crop"] == pytest.approx(sum(ns2["RAW"]["crop_cer"]) / len(ns2["RAW"]["crop_cer"])) and ns2["RAW"]["preds"] == saved["raw"]["preds"]
    assert (work2 / "llm_baselines.json").is_file()                              # chép về working để Save Version giữ lại
    assert "Gate_0b:" in text and "Gate_0b của phiên trước" in text
    gs = json.loads((work2 / "gate_state.json").read_text(encoding="utf-8"))
    assert gs["gate0b_report"]["metric"] == "cer_crop" and gs["gate0b_report_corpus"]["metric"] == "cer_corpus"
    assert gs["gate0b_prior_run"]["passed"] is False and gs["gate0b_prior_run"]["report"]["gap"] == 0.156
    assert gs["gate0b_passed"] == ns2["G0B"]["passed"] and gs["gate0b_passed_corpus"] == ns2["G0B"]["corpus_passed"]
    assert (work2 / "figs" / "fig02b_metric_outliers.png").is_file()
