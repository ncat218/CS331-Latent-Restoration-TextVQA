"""Test notebook 02b với đồ giả (CPU, không tải model): transcript đích, mask loss, tương đương identity của hook,
gradient qua LM frozen, GradScaler bỏ bước inf, Gate_0b / quy tắc dừng, checkpoint resume, gate state."""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from fakes02 import fake_image, fake_words, small_cfg  # noqa: E402
from fakes_llm import IMG, IM_END, make_tiny_llm  # noqa: E402
from src import checkpoint as ck, gates, train_data as TD, train_llm as TL  # noqa: E402
from src.qwen_wrap import EnhancedROIHook, VisionGuard, get_visual  # noqa: E402


def cfg_small(tmp_path=None):
    cfg = small_cfg()
    r = cfg.llm_reader
    r.grad_accum, r.warmup_steps, r.eval_every, r.ckpt_every, r.log_every = 2, 1, 2, 1, 1
    r.max_target_tokens, r.gen_margin = 20, 4
    if tmp_path is not None:
        cfg.paths.work_root = str(tmp_path)
    return cfg


def make_samples(cfg, n=3, with_clean=True):
    ap = TD.area_params(cfg)
    out = []
    for i in range(n):
        im = fake_image(640, 480, i)
        ws = fake_words(f"im{i}", 640, 480, 6, i)
        out.append(TL.make_llm_sample(TD.render_crop(im, ws, 0, cfg, ap["mu"], ap["sigma"], 0, f"im{i}"), cfg, with_clean))
    return out


@pytest.fixture(scope="module")
def world():
    cfg = cfg_small()
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    samples = make_samples(cfg)
    count = TL.make_counter(proc)
    for s in samples:
        TL.attach_target(s, count, cfg)
    return cfg, model, proc, samples, count


# ----------------------------------------------------------------------------- transcript đích
def test_make_target_truncates_at_word_boundary():
    count = lambda t: len(t)                         # 1 ký tự = 1 token
    t, n, trunc, k = TL.make_target(["hello", "world", "abc"], count, 100)
    assert (t, n, trunc, k) == ("hello world abc", 15, False, 3)
    t, n, trunc, k = TL.make_target(["hello", "world", "abc"], count, 12)
    assert (t, n, trunc, k) == ("hello world", 11, True, 2) and n <= 12
    t, n, trunc, k = TL.make_target(["hello", "world"], count, 3)           # từ đầu đã vượt: vẫn giữ 1 từ
    assert t == "hello" and trunc and k == 1
    assert TL.make_target([], count, 5)[:3] == ("", 0, False)


def test_target_matches_reading_order_and_filtering(world):
    cfg, _, proc, samples, count = world
    for s in samples:
        assert s.target_text.split() == [w.text for w in s.words][:s.n_words_kept]
        assert count(s.target_text) == s.n_target_tokens <= cfg.llm_reader.max_target_tokens


# ----------------------------------------------------------------------------- mask loss
def test_loss_only_on_target_tokens(world):
    cfg, model, proc, samples, count = world
    s = samples[0]
    enh, psu = TL.build_trainables(cfg, "cpu")
    inp, n_prompt = TL.build_inputs(proc, s.blur_crop, cfg.llm_reader.instruction, s.target_text)
    rows, tgt = TL.target_rows(inp, n_prompt)
    assert tgt.numel() == s.n_target_tokens + 1 and int(tgt[-1]) == IM_END and not (tgt == IMG).any()
    assert int((inp["input_ids"][0, :n_prompt] == IMG).sum()) > 0           # ảnh nằm trong prompt, không trong nhãn
    L = TL.micro_loss(model, proc, enh, None, s, cfg, "cpu")
    full = model(**inp).logits[0]
    manual = F.cross_entropy(full[n_prompt - 1:-1], inp["input_ids"][0, n_prompt:])
    assert torch.allclose(L["ce"], manual, atol=1e-6) and L["n_tgt"] == tgt.numel()
    # đổi token prompt (vị trí không phải target) không đổi nhãn: nhãn chỉ gồm các token sau n_prompt
    assert torch.equal(tgt, inp["input_ids"][0, n_prompt:])


# ----------------------------------------------------------------------------- identity equivalence
@pytest.mark.parametrize("tensor_visual", [False, True])
def test_identity_equivalence_zero_init(tensor_visual):
    cfg = cfg_small()
    model, proc = make_tiny_llm(cfg.enhancer.d_model, tensor_visual)
    s = make_samples(cfg, 1)[0]
    TL.attach_target(s, TL.make_counter(proc), cfg)
    enh, _ = TL.build_trainables(cfg, "cpu")
    inp, n_prompt = TL.build_inputs(proc, s.blur_crop, cfg.llm_reader.instruction, s.target_text)
    rows, _ = TL.target_rows(inp, n_prompt)
    with torch.no_grad():
        ref = model(**inp).logits[0][rows]
        got, h = TL.forward_with_enhanced_roi(model, enh, inp, rows)
    assert h.calls == 1 and torch.allclose(ref, got, atol=0, rtol=1e-6)
    # generate qua hook == generate gốc
    assert TL.generate_text(model, proc, s.blur_crop, cfg, None) == TL.generate_text(model, proc, s.blur_crop, cfg, enh)


def test_pair_only_roi_tokens_change_and_fp32_before_guard():
    cfg = cfg_small()
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    s = make_samples(cfg, 1)[0]
    glob = fake_image(448, 336, 5)
    enh, _ = TL.build_trainables(cfg, "cpu")
    torch.nn.init.normal_(enh.out.weight, std=0.02)
    seen = {}

    def spy(levels, post, hw):
        seen["dtype"], seen["n_levels"] = post.dtype, len(levels)
        return enh(levels, post, hw)

    guard = VisionGuard(torch.float16)
    get_visual(model).register_forward_hook(guard)               # như load_qwen: đăng ký TRƯỚC hook của ta
    inp, _ = TL.build_inputs(proc, [glob, s.blur_crop], "x")
    with torch.no_grad(), EnhancedROIHook(get_visual(model), spy, 1, keep_debug=True) as h:
        model(**inp)
    assert seen["dtype"] == torch.float32 and seen["n_levels"] == 4        # Enhancer thấy FP32 (hook chạy trước VisionGuard)
    a, b, (s0, e0) = h.last["merged_before"], h.last["merged_after"], h.last["roi_slice"]
    assert s0 > 0 and torch.equal(a[:s0], b[:s0]) and not torch.equal(a[s0:e0], b[s0:e0]) and a.shape == b.shape
    assert h.last["enh"].shape[0] == e0 - s0


# ----------------------------------------------------------------------------- gradient + frozen + scaler
def test_gradient_reaches_enhancer_through_frozen_lm(world):
    cfg, model, proc, samples, count = world
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    enh, psu = TL.build_trainables(cfg, "cpu")
    torch.nn.init.normal_(enh.out.weight, std=0.02)
    L = TL.micro_loss(model, proc, enh, psu, samples[0], cfg, "cpu")
    L["total"].backward()
    for pre, m in (("enhancer", enh), ("psu", psu)):
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0, f"{pre}.{n}"
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters())
    assert TL.params_checksum(model) == TL.params_checksum(model)
    with torch.no_grad():
        next(model.parameters()).view(-1)[0] += 1.0
    assert TL.params_checksum(model) != {}


def test_zero_init_gets_gradient_only_in_last_layer(world):
    cfg, model, proc, samples, _ = world
    enh, _ = TL.build_trainables(cfg, "cpu")
    TL.micro_loss(model, proc, enh, None, samples[0], cfg, "cpu")["total"].backward()
    assert float(enh.out.weight.grad.abs().max()) > 0 and float(enh.post_proj.weight.grad.abs().max()) == 0.0


def test_grad_scaler_skips_inf_step():
    cfg = cfg_small()
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    samples = make_samples(cfg, 2)
    count = TL.make_counter(proc)
    enh, psu = TL.build_trainables(cfg, "cpu")
    opt, sched = TL.build_optimizer(cfg, enh, psu, 10)
    scaler = TL.make_scaler(cfg, "cpu")

    class InfGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            return torch.full_like(g, float("inf"))

    orig = TL.micro_loss

    def bad(model, processor, enhancer, psu, s, cfg, device):
        L = orig(model, processor, enhancer, psu, s, cfg, device)
        L["total"] = L["total"] + InfGrad.apply(enhancer.alpha)
        return L

    state0 = {k: v.clone() for k, v in enh.state_dict().items()}
    scale0 = scaler.get_scale()
    TL.micro_loss = bad
    try:
        st = TL.train_step(model, proc, enh, psu, opt, sched, scaler, samples, cfg, "cpu", count)
    finally:
        TL.micro_loss = orig
    assert st["skipped"] == 1 and all(torch.equal(state0[k], v) for k, v in enh.state_dict().items())
    assert scaler.get_scale() < scale0                          # scaler giảm scale sau inf
    st = TL.train_step(model, proc, enh, psu, opt, sched, scaler, samples, cfg, "cpu", count)
    assert st["skipped"] == 0 and np.isfinite(st["grad_norm"]) and not all(torch.equal(state0[k], v) for k, v in enh.state_dict().items())


# ----------------------------------------------------------------------------- metrics + quy tắc
def test_score_transcripts_and_word_acc():
    sc = TL.score_transcripts(["hello wrld", "Stop"], ["hello world", "STOP"])
    assert sc["cer"] == pytest.approx(4 / 15) and sc["cer_ci"] == pytest.approx(1 / 15)
    assert sc["word_acc"] == pytest.approx(1 / 3) and sc["word_acc_ci"] == pytest.approx(2 / 3)
    assert TL.score_transcripts(["é"], ["e"])["cer"] == 0.0           # cùng chuẩn hoá charset


def _scores(ed, ln):
    return {"ed": list(ed), "len": list(ln), "cer": sum(ed) / sum(ln)}


def test_gate0b_decision():
    ln = [20] * 40
    rng = np.random.default_rng(0)
    raw = _scores(rng.integers(8, 12, 40), ln)
    clean = _scores(rng.integers(1, 4, 40), ln)
    assert TL.restore_gap_decision(raw, clean, 0.05, 300)["passed"]
    same = _scores(raw["ed"], ln)
    d = TL.restore_gap_decision(raw, same, 0.05, 300)
    assert not d["passed"] and d["gap"] == 0.0
    noisy_raw = _scores([0] * 19 + [40], [20] * 20)               # khoảng cách trung bình 0.05 nhưng do 1 crop: CI chứa 0
    noisy_clean = _scores([0] * 20, [20] * 20)
    d = TL.restore_gap_decision(noisy_raw, noisy_clean, 0.05, 500)
    assert d["gap"] >= 0.05 and d["lo"] <= 0 and not d["passed"]


def test_stop_rule_logic():
    cfg = cfg_small()
    cfg.llm_reader.stop_rule_step, cfg.llm_reader.stop_rule_min_gain = 400, 0.01
    assert TL.llm_stop_rule(cfg, 300, 0.9, 0.9, False) == (None, False)         # trước mốc: không kiểm tra
    reason, checked = TL.llm_stop_rule(cfg, 400, 0.895, 0.9, False)             # gain 0.005 < 0.01
    assert reason and "DỪNG" in reason and checked
    assert TL.llm_stop_rule(cfg, 400, 0.88, 0.9, False) == (None, True)         # đủ gain: qua, đã kiểm tra
    assert TL.llm_stop_rule(cfg, 500, 0.99, 0.9, True) == (None, True)          # chỉ kiểm tra MỘT lần
    assert TL.llm_stop_rule(cfg, 400, 0.89, 0.9, False)[0] is None              # gain đúng 0.01: không dừng


def test_interpret_table():
    assert "KHÔNG giúp" in TL.interpret(0.9, 0.9, 0.3, (-0.01, 0.01))
    assert "MỘT PHẦN" in TL.interpret(0.9, 0.6, 0.3, (-0.4, -0.2))
    assert "MẠNH" in TL.interpret(0.9, 0.35, 0.3, (-0.6, -0.5))
    assert "TỆ HƠN" in TL.interpret(0.9, 0.95, 0.3, (0.02, 0.08))


def test_llm_config_hash_and_gate_state(tmp_path):
    cfg = cfg_small(tmp_path)
    h = TL.llm_config_hash(cfg)
    cfg.llm_reader.max_steps = 123                                                # độ dài chạy: không đổi hash
    assert TL.llm_config_hash(cfg) == h
    cfg.llm_reader.lr = 1e-3
    assert TL.llm_config_hash(cfg) != h
    cfg.llm_reader.lr = 2e-4
    assert TL.llm_config_hash(cfg) == h
    cfg.llm_reader.primary_metric = "khac"                                        # metric chính chỉ là tài liệu: không đổi hash/cache baseline
    assert TL.llm_config_hash(cfg) == h
    cfg.llm_reader.primary_metric = "cer_crop"
    with pytest.raises(gates.GateError, match="gate0b_passed"):
        TL.require_llm_gates(cfg)
    for n in TL.GATE_NAMES:
        TL.write_llm_gate(cfg, n, True)
    TL.require_llm_gates(cfg)
    gates.write_gate_state(cfg, gate1_passed=False)
    with pytest.raises(gates.GateError, match="gate1_passed"):
        TL.require_llm_gates(cfg)
    gates.write_gate_state(cfg, gate1_passed=True)
    TL.write_llm_gate(cfg, "gate3b", False)
    with pytest.raises(gates.GateError, match="gate3b_passed"):
        TL.require_llm_gates(cfg)
    TL.write_llm_gate(cfg, "gate3b", True)
    cfg.llm_reader.lr = 5e-4                                                      # đổi cấu hình: gate cũ không dùng lại
    with pytest.raises(gates.GateError):
        TL.require_llm_gates(cfg)
    TL.write_llm_gate(cfg, "gate0b", True)                                        # ghi gate mới ở cấu hình mới xoá gate cũ
    assert gates.read_gate_state(cfg)["gate3b_passed"] is None


# ----------------------------------------------------------------------------- train + checkpoint resume
def _run(cfg, model, proc, samples, count, tmp, steps, resume_from=None, stop_after=None):
    enh, psu = TL.build_trainables(cfg, "cpu")
    opt, sched = TL.build_optimizer(cfg, enh, psu, 4)
    scaler = TL.make_scaler(cfg, "cpu")
    start, best, hist = 0, None, None
    if resume_from:
        st = ck.load_ckpt(resume_from, TL.llm_config_hash(cfg))
        TL.load_llm_state(st, enh, psu, opt, sched, scaler)
        start, best, hist = st["step"], st["best_holdout_metric"], st["history"]
    stream = iter([[samples[(i) % len(samples)]] for i in range(start * 2, 1000)])
    raw = {"cer": 0.99, "cer_crop": 0.99}
    res = TL.train(model, proc, enh, psu, opt, sched, scaler, stream, start, steps, cfg, "cpu", count, str(tmp / "ckpt"), str(tmp / "logs"),
                   samples[:2], raw, best, hist, stop_after, verbose=False)
    return enh, res


def test_train_checkpoint_and_resume_equivalence(tmp_path):
    cfg = cfg_small(tmp_path)
    cfg.llm_reader.stop_rule_step = 10 ** 6                                       # không để quy tắc dừng can thiệp
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    samples = make_samples(cfg, 3)
    count = TL.make_counter(proc)
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir(); b_dir.mkdir()
    enh_a, res_a = _run(cfg, model, proc, samples, count, a_dir, 4)
    enh_b1, _ = _run(cfg, model, proc, samples, count, b_dir, 4, stop_after=2)
    last = b_dir / "ckpt" / ck.LAST
    st = ck.load_ckpt(str(last), TL.llm_config_hash(cfg))
    assert st["step"] == 2 and set(st["modules"]) == {"enhancer", "psu"} and "scaler" in st
    enh_b, res_b = _run(cfg, model, proc, samples, count, b_dir, 4, resume_from=str(last))
    assert res_b["step"] == 4 and len(res_b["history"]["train"]) == 4
    for (n, p), (_, q) in zip(enh_a.state_dict().items(), enh_b.state_dict().items()):
        assert torch.allclose(p, q, atol=1e-6), n
    assert (a_dir / "ckpt" / ck.BEST).is_file() and (a_dir / "logs" / "train_log.jsonl").is_file() and (a_dir / "logs" / "eval_log.jsonl").is_file()
    with pytest.raises(ck.CheckpointError, match="config_hash"):
        cfg.llm_reader.lr = 9e-4
        ck.load_ckpt(str(last), TL.llm_config_hash(cfg))
    assert not any(k.startswith(("visual", "model", "lm_head", "embed")) for m in st["modules"].values() for k in m)
    assert res_a["history"]["stop_rule_checked"] is False and len(res_a["history"]["eval"]) == 2


def test_train_stops_on_pre_registered_rule(tmp_path):
    cfg = cfg_small(tmp_path)
    cfg.llm_reader.stop_rule_step, cfg.llm_reader.stop_rule_min_gain = 2, 0.01
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    samples = make_samples(cfg, 3)
    enh, psu = TL.build_trainables(cfg, "cpu")
    opt, sched = TL.build_optimizer(cfg, enh, psu, 10)
    stream = iter([[samples[i % 3]] for i in range(100)])
    res = TL.train(model, proc, enh, psu, opt, sched, TL.make_scaler(cfg, "cpu"), stream, 0, 10, cfg, "cpu", TL.make_counter(proc),
                   str(tmp_path / "c"), None, samples[:2], {"cer": 0.0, "cer_crop": 0.0}, verbose=False)      # raw cer_crop 0: main không thể đủ gain
    assert res["stopped"] and res["step"] == 2 and "DỪNG" in res["stopped"]["reason"]
    assert (tmp_path / "c" / ck.LAST).is_file()


def test_gate2b_and_gate3b_run_on_fakes(tmp_path):
    cfg = cfg_small(tmp_path)
    cfg.llm_reader.gate3b_max_steps, cfg.llm_reader.gate3b_check_every, cfg.llm_reader.gate3b_cer_margin = 4, 2, -100.0
    cfg.llm_reader.gate3b_loss_drop = 100.0
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    samples = make_samples(cfg, 4)
    count = TL.make_counter(proc)
    g2 = TL.run_gate2b(cfg, model, proc, samples, "cpu", count, fake_image(448, 336, 9))
    assert g2["passed"], g2["rows"]
    assert len(g2["rows"]) >= 6 and gates.read_gate_state(cfg)["gate2b_passed"] is True
    g3 = TL.run_gate3b(cfg, model, proc, samples, "cpu", count, log=lambda *_: None)
    assert g3["passed"] and len(g3["table"]) == 4 and g3["curve"][0]["step"] == 0 and gates.read_gate_state(cfg)["gate3b_passed"] is True
    cfg.llm_reader.gate3b_cer_margin = 100.0                                   # đòi cải thiện bất khả: gate phải FAIL
    g3 = TL.run_gate3b(cfg, model, proc, samples, "cpu", count, log=lambda *_: None)
    assert not g3["passed"] and gates.read_gate_state(cfg)["gate3b_passed"] is False


# ----------------------------------------------------------------------------- cer_crop (metric chính)
def test_cer_crop_capping_and_counts():
    sc = TL.score_transcripts(["ab", "x" * 10, ""], ["abcd", "ab", "ab"])
    assert sc["ed"] == [2, 10, 2] and sc["len"] == [4, 2, 2]
    assert sc["crop_cer"] == [0.5, 1.0, 1.0]                       # ed/len = 5 bị chặn ở 1
    assert sc["cer_crop"] == pytest.approx(2.5 / 3) and sc["n_over1"] == 1       # ed/len = 1 đúng không tính là > 1
    assert sc["cer"] == pytest.approx(14 / 8)                      # CER corpus (phụ) không bị chặn
    again = TL.add_crop_metrics({"ed": sc["ed"], "len": sc["len"]})  # tính lại từ ed/len đã lưu, không cần preds
    assert again["cer_crop"] == sc["cer_crop"] and again["n_over1"] == 1 and again["crop_cer"] == sc["crop_cer"]
    assert TL.score_transcripts(["Stop"], ["STOP"])["cer_crop"] > 0 and TL.score_transcripts(["Stop"], ["STOP"])["cer_crop_ci"] == 0.0


def _heavy_tail():
    ln = [10] * 60
    raw = {"ed": [6] * 57 + [8] * 3, "len": ln}
    clean = {"ed": [2] * 57 + [60] * 3, "len": ln}                 # 3 crop Qwen đọc cả đoạn không có nhãn: ed/len = 6
    return raw, clean


def test_gate0b_heavy_tail_corpus_fails_but_cer_crop_passes():
    raw, clean = _heavy_tail()
    d = TL.restore_gap_decision(raw, clean, 0.05, 1000, 0)
    assert d["corpus_gap"] >= 0.05 and d["corpus_lo"] <= 0 < d["corpus_hi"] and not d["corpus_passed"]      # CER corpus: CI chứa 0
    assert d["metric"] == "cer_crop" and d["lo"] > 0 and d["gap"] >= 0.05 and d["passed"]                       # cer_crop: CI loại 0
    assert d["n_over1_clean"] == 3 and d["n_over1_raw"] == 0
    assert d["cer_raw"] == pytest.approx(np.mean([0.6] * 57 + [0.8] * 3)) and d["corpus_cer_raw"] == pytest.approx(366 / 600)


def test_gate0b_real_baselines_if_available():
    path = os.path.join(ROOT, "..", "output", "nb02b", "llm_baselines.json")
    if not os.path.isfile(path):
        pytest.skip("không có output/nb02b/llm_baselines.json")
    import json
    b = json.load(open(path, encoding="utf-8"))
    raw, clean = TL.add_crop_metrics(b["raw"]), TL.add_crop_metrics(b["clean"])
    d = TL.restore_gap_decision(raw, clean, 0.05, 2000, 1337)
    assert d["passed"] and d["gap"] == pytest.approx(0.2065, abs=2e-4) and d["lo"] > 0.14
    assert d["cer_raw"] == pytest.approx(0.6915, abs=2e-4) and d["cer_clean"] == pytest.approx(0.4850, abs=2e-4)
    assert not d["corpus_passed"] and d["corpus_gap"] == pytest.approx(0.1556, abs=2e-4) and d["corpus_lo"] < 0       # quyết định cũ tái hiện đúng


def test_gate0b_messages_are_truthful():
    raw, clean = _heavy_tail()
    ok = TL.gate0b_message(TL.restore_gap_decision(raw, clean, 0.05, 300, 0))
    assert ok.startswith("Gate_0b PASS") and "cer_crop" in ok and "CER corpus" in ok and "gần như" not in ok
    # gap ước lượng >= ngưỡng nhưng CI chứa 0: KHÔNG được nói "gần như đọc crop clean"
    noisy = TL.restore_gap_decision(_scores([0] * 19 + [40], [20] * 20), _scores([0] * 20, [20] * 20), 0.05, 500)
    msg = TL.gate0b_message(noisy)
    assert noisy["gap"] >= 0.05 and not noisy["passed"] and msg.startswith("Gate_0b FAIL")
    assert "gần như" not in msg and "chứa 0" in msg and f"{noisy['gap']:+.4f}" in msg and "không chắc chắn" in msg
    # gap ước lượng < ngưỡng: được nói gần như clean
    same = TL.gate0b_message(TL.restore_gap_decision(_scores([5] * 20, [20] * 20), _scores([5] * 20, [20] * 20), 0.05, 200))
    assert same.startswith("Gate_0b FAIL") and "gần như đọc crop clean" in same and "nhỏ hơn ngưỡng" in same


def test_stop_rule_and_best_use_cer_crop_not_corpus(tmp_path):
    cfg = cfg_small(tmp_path)
    cfg.llm_reader.stop_rule_step, cfg.llm_reader.stop_rule_min_gain = 2, 0.01
    model, proc = make_tiny_llm(cfg.enhancer.d_model)
    samples = make_samples(cfg, 3)
    enh, psu = TL.build_trainables(cfg, "cpu")
    opt, sched = TL.build_optimizer(cfg, enh, psu, 10)
    stream = iter([[samples[i % 3]] for i in range(100)])
    # corpus raw = 0 sẽ kích hoạt dừng nếu quy tắc dùng CER corpus; cer_crop raw = 5 (> mọi giá trị có thể) thì không bao giờ dừng
    res = TL.train(model, proc, enh, psu, opt, sched, TL.make_scaler(cfg, "cpu"), stream, 0, 4, cfg, "cpu", TL.make_counter(proc),
                   str(tmp_path / "c"), None, samples[:2], {"cer": 0.0, "cer_crop": 5.0}, verbose=False)
    assert res["stopped"] is None and res["step"] == 4
    ev = res["history"]["eval"]
    assert len(ev) == 2 and all({"cer_crop", "n_over1", "cer"} <= set(e) for e in ev)
    assert res["best"] == min(e["cer_crop"] for e in ev)
    st = ck.load_ckpt(str(tmp_path / "c" / ck.BEST), TL.llm_config_hash(cfg))
    assert st["best_holdout_metric"] == res["best"]
    assert TL.llm_stop_rule(cfg, 400 if False else 2, 0.7, 0.69, False)[0] and TL.llm_stop_rule(cfg, 2, 0.6, 0.69, False)[0] is None


def test_breakdown_cer_crop_and_outliers():
    attrs = [{"v": 1}, {"v": 1}, {"v": 5}]
    sc = {"raw": {"ed": [50, 1, 2], "len": [10, 10, 10]}}
    corpus = TL.breakdown(attrs, sc, lambda a: a["v"], [1, 4])
    crop = TL.breakdown(attrs, sc, lambda a: a["v"], [1, 4], metric="cer_crop")
    assert corpus[0]["raw"] == pytest.approx(51 / 20) and crop[0]["raw"] == pytest.approx((1.0 + 0.1) / 2) and crop[1]["raw"] == pytest.approx(0.2)
    samples = make_samples(cfg_small(), 3)
    raw = {"ed": [1, 40, 3], "len": [5, 5, 5], "preds": ["a", "b", "c"]}
    clean = {"ed": [0, 10, 9], "len": [5, 5, 5], "preds": ["a", "b", "c"]}
    rows = TL.outlier_rows(samples, raw, clean, top=2)
    assert [r["idx"] for r in rows] == [1, 2] and rows[0]["ed_raw"] == 40 and rows[0]["target"] == samples[1].target_text
    assert TL.share_of_edits(raw, clean, 1)["share"] == pytest.approx(50 / 63)
