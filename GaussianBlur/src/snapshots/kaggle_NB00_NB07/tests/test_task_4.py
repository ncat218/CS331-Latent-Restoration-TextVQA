"""Test đơn vị cho task 4 (notebook 02): window_index, regroup, Enhancer, CTC, ánh xạ từ->ô token, dữ liệu huấn luyện,
PSU, checkpoint/resume, logic chặn gate, Gate_1b/2/3 trên đồ giả (CPU)."""
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from fakes02 import (FakeQwenProcessor, IMG_TOKEN_ID, TinyVisual, fake_image, fake_words, make_tiny_visual,  # noqa: E402
                     ref_window_order, small_cfg)
from src import checkpoint as ck  # noqa: E402
from src import gates, qwen_wrap as qw  # noqa: E402
from src.charset import NUM_CLASSES, decode, encode  # noqa: E402
from src.enhancer import (Enhancer, PSU, RecognitionHead, count_params, greedy_ctc_decode, word_cell_span,  # noqa: E402
                          word_sequences)
from src.split import assert_no_leak  # noqa: E402
from src.supervision import check_alignment  # noqa: E402
from src.data_textocr import WordBox  # noqa: E402
from src.train import (CachedItem, build_models, build_optimizers, cache_features, do_step, evaluate, load_state,  # noqa: E402
                       make_state, predict_items, summarize, train)
from src.train_data import (TrainCropDataset, area_params, caching_decision, eligible_pool, estimate_cache_bytes,  # noqa: E402
                            fit_lognormal, pick_fixed, render_crop, sample_context_box, supervision_report, to_sample)

GRIDS = [(8, 8), (10, 14), (2, 2), (30, 22), (16, 40), (4, 6), (28, 28)]


# ----------------------------------------------------------------------------- window_index / regroup
@pytest.mark.parametrize("gh,gw", GRIDS)
def test_window_index_matches_bruteforce(gh, gw):
    got = qw.window_index([[1, gh, gw]])
    assert torch.equal(got, ref_window_order(gh // 2, gw // 2))
    assert sorted(got.tolist()) == list(range(gh // 2 * gw // 2))


def test_window_index_multi_image_offsets():
    g = torch.tensor([[1, 8, 12], [1, 10, 6]])
    got = qw.window_index(g)
    n0 = 4 * 6
    assert torch.equal(got[:n0], ref_window_order(4, 6))
    assert torch.equal(got[n0:], ref_window_order(5, 3) + n0)


@pytest.mark.parametrize("gh,gw", GRIDS[:4])
def test_window_index_matches_transformers_if_available(gh, gw):
    vu = pytest.importorskip("transformers.vision_utils")
    ref, _ = vu.get_vision_window_index(torch.tensor([[1, gh, gw]]), spatial_merge_size=2, window_size=112, patch_size=14)
    assert torch.equal(qw.window_index([[1, gh, gw]]), ref)


def test_regroup_level_row_major_and_unit_order():
    gh, gw = 10, 14
    wi = qw.window_index([[1, gh, gw]])
    n = wi.numel()
    # hidden theo thứ tự cửa sổ: patch j của ô merge wi[k] mang (id ô, j)
    hid = torch.stack([wi.repeat_interleave(4).float(), torch.arange(4).repeat(n).float()], dim=1)
    out = qw.regroup_level(hid, wi).reshape(n, 4, 2)
    assert torch.equal(out[:, :, 0], torch.arange(n).float()[:, None].expand(n, 4))   # hàng m = ô row-major m
    assert torch.equal(out[:, :, 1], torch.arange(4).float()[None].expand(n, 4))      # thứ tự 4 patch giữ nguyên
    with pytest.raises(ValueError):
        qw.regroup_level(hid[:-1], wi)


def _sample_inputs(h_patch=32, w_patch=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(h_patch * w_patch, 1176, generator=g), (1, h_patch, w_patch)


def test_vision_features_tiny_visual_consistency():
    vis = make_tiny_visual()
    pv, grid = _sample_inputs(20, 28)
    f = qw.vision_features(vis, pv, grid, (7, 15, 23, 31))
    mh, mw = 10, 14
    assert f.merged_hw == (mh, mw) and f.patch_hw == (20, 28)
    assert f.post.shape == (mh * mw, 64) and len(f.levels) == 4 and all(l.shape == (mh * mw, 32) for l in f.levels)
    with torch.no_grad():
        assert torch.allclose(vis.merger(f.levels[-1].reshape(-1, 8)), f.post, atol=1e-6)   # regroup + đảo hoán vị đúng
    assert not f.post.requires_grad
    with pytest.raises(ValueError):
        qw.vision_features(vis, torch.zeros(2 * 400, 1176), [[1, 20, 20], [1, 20, 20]])


def test_inject_tokens_and_mask():
    g = torch.tensor([[1, 8, 8], [1, 4, 6]])
    ntok = qw.n_roi_tokens(g)
    assert ntok == [16, 6]
    allv = torch.randn(22, 5)
    new = torch.randn(6, 5)
    out = qw.inject_tokens(allv, new, g, 1)
    assert out.shape == allv.shape and torch.equal(out[:16], allv[:16]) and torch.equal(out[16:], new)
    ids = torch.tensor([[1, 2] + [IMG_TOKEN_ID] * 16 + [3] + [IMG_TOKEN_ID] * 6 + [4]])
    mask = qw.build_roi_mask(ids, IMG_TOKEN_ID, g, 1)
    assert mask.sum() == 6 and mask[19:25].all() and not mask[:19].any()
    emb = qw.scatter_image_embeds(torch.zeros(ids.shape[1], 5), ids, IMG_TOKEN_ID, out)
    assert torch.equal(emb[mask], new) and (emb[0] == 0).all()
    with pytest.raises(ValueError):
        qw.inject_tokens(allv, new[:5], g, 1)
    assert qw.clamp_cast_fp16(torch.tensor([1e6, -1e6, 3.0])).tolist() == [65504.0, -65504.0, 3.0]


def test_check_patch_order_real_processor():
    proc = FakeQwenProcessor()
    ok, err = gates.check_patch_order(qw.make_preprocess(proc), proc.image_processor.image_mean, proc.image_processor.image_std)
    assert ok, err


# ----------------------------------------------------------------------------- Enhancer
def _enh_inputs(cfg, h=4, w=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    lv = [torch.randn(h * w, cfg.enhancer.level_dim, generator=g) for _ in cfg.vit_tap_levels]
    return lv, torch.randn(h * w, cfg.enhancer.d_model, generator=g) * 3, (h, w)


def _nonzero_out(e, std=0.02):
    """Enhancer thật zero-init lớp cuối; các test cấu trúc cần một lớp cuối khác 0 để có tín hiệu."""
    with torch.no_grad():
        e.out.weight.normal_(0.0, std, generator=torch.Generator().manual_seed(0))
    return e


def test_enhancer_zero_init_is_identity_and_still_learns():
    cfg = small_cfg()
    e = Enhancer(cfg)
    lv, post, hw = _enh_inputs(cfg)
    assert torch.equal(e(lv, post, hw), post)              # lúc khởi tạo: không đổi token nào
    e(lv, post, hw).pow(2).mean().backward()
    assert e.out.weight.grad is not None and e.out.weight.grad.norm() > 0   # lớp cuối vẫn nhận gradient -> rời 0
    opt = torch.optim.SGD(e.parameters(), lr=0.1)
    opt.step()
    assert not torch.equal(e(lv, post, hw), post)


def test_enhancer_shape_alpha0_identity_and_levels_assertion():
    cfg = small_cfg()
    e = _nonzero_out(Enhancer(cfg))
    lv, post, hw = _enh_inputs(cfg)
    out = e(lv, post, hw)
    assert out.shape == post.shape and not torch.allclose(out, post)
    with torch.no_grad():
        e.alpha.zero_()
    assert torch.equal(e(lv, post, hw), post)           # α = 0 -> đúng identity
    with pytest.raises(AssertionError):
        e(lv[:-1], post, hw)
    with pytest.raises(AssertionError):
        e(lv, post, (3, 5))


def test_enhancer_gradients_finite_nonzero_for_every_param():
    cfg = small_cfg()
    e = _nonzero_out(Enhancer(cfg))
    lv, post, hw = _enh_inputs(cfg)
    e(lv, post, hw).pow(2).mean().backward()
    for n, p in e.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0, n


def test_enhancer_locality_not_transposed():
    cfg = small_cfg()
    e = _nonzero_out(Enhancer(cfg)).eval()
    th, tw, r0, c0 = 5, 7, 1, 5
    g = torch.Generator().manual_seed(1)
    lv = [torch.randn(th * tw, cfg.enhancer.level_dim, generator=g) for _ in range(4)]
    po = torch.randn(th * tw, cfg.enhancer.d_model, generator=g)
    a = e(lv, po, (th, tw))
    k = r0 * tw + c0
    lv2 = [x.clone() for x in lv]
    po2 = po.clone()
    for x in lv2:       # nhiễu ngẫu nhiên (hằng số +1 bị LayerNorm triệt tiêu)
        x[k] += torch.randn(x.shape[1], generator=g)
    po2[k] += torch.randn(po.shape[1], generator=g)
    changed = ((a - e(lv2, po2, (th, tw))).abs().amax(1) > 1e-6).view(th, tw)
    exp = torch.zeros(th, tw, dtype=torch.bool)
    exp[0:3, 4:7] = True
    assert torch.equal(changed, exp)


def test_param_counts_default_config():
    from src.config import get_config
    cfg = get_config()
    n_enh, n_head, n_psu = count_params(Enhancer(cfg)), count_params(RecognitionHead(cfg)), count_params(PSU(cfg))
    assert 12e6 < n_enh < 15e6, n_enh
    # BiLSTM head (mặc định): LN + proj 2048->256 + BiLSTM 2 lớp 256/chiều + Linear(512, C)
    h, p = cfg.rec_head.lstm_hidden, cfg.rec_head.proj_dim
    lstm = 2 * (4 * h * (p + h) + 8 * h) + 2 * (4 * h * (2 * h + h) + 8 * h)
    assert n_head == 2048 * 2 + (2048 * p + p) + lstm + (2 * h * NUM_CLASSES + NUM_CLASSES), n_head
    assert n_psu < 2e6
    cfg.rec_head.encoder = "linear"
    assert count_params(RecognitionHead(cfg)) == 2048 * 2 + 2048 * NUM_CLASSES + NUM_CLASSES


def test_bilstm_head_can_emit_more_chars_than_input_columns():
    """Hồi quy cho Gate_3 lần 1: 2 cột token khác nhau, nội suy lên T=16, nhãn 6 ký tự.
    Head Linear không fit được (logit nội suy tuyến tính giữa 2 điểm); BiLSTM phải fit được."""
    from src.config import get_config
    from src.enhancer import greedy_ctc_decode
    torch.manual_seed(0)
    cfg = get_config()
    cfg.enhancer.d_model = 16
    cfg.rec_head.proj_dim, cfg.rec_head.lstm_hidden = 32, 32
    cols = torch.randn(2, 2, 16)                                   # 2 từ, mỗi từ 2 cột token
    seqs = torch.nn.functional.interpolate(cols.transpose(1, 2), size=16, mode="linear",
                                           align_corners=False).transpose(1, 2)
    tg = [encode("PRESER"), encode("ADDED1")]
    head = RecognitionHead(cfg)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(400):
        opt.zero_grad()
        head.loss(head(seqs), tg).backward()
        opt.step()
    assert greedy_ctc_decode(head(seqs)) == ["PRESER", "ADDED1"]


def test_psu_output_size_and_range():
    cfg = small_cfg()
    psu = PSU(cfg)
    tok = torch.randn(3 * 5, cfg.enhancer.d_model) * 100
    out = psu(tok, (3, 5))
    assert out.shape == (3, 3 * 8, 5 * 8) and out.min() >= 0 and out.max() <= 1
    out.mean().backward()
    assert all(p.grad is not None for p in psu.parameters())
    cfg.psu.scale = 6
    with pytest.raises(ValueError):
        PSU(cfg)


# ----------------------------------------------------------------------------- CTC
def test_encode_decode_round_trip_case_sensitive():
    for s in ["Hello", "STOP", "a1b2", "50%", "it's", "x.y/z", "A B"]:
        assert decode(encode(s)) == s


def test_greedy_ctc_decode_collapses_repeats_and_blank():
    ids = encode("hello")                                  # h e l l o
    # chuỗi khung: h h blank e l blank l o o  -> "hello" (l lặp cách bởi blank)
    frames = [ids[0], ids[0], 0, ids[1], ids[2], 0, ids[3], ids[4], ids[4]]
    lp = torch.full((1, len(frames), NUM_CLASSES), -10.0)
    for t, i in enumerate(frames):
        lp[0, t, i] = 0.0
    assert greedy_ctc_decode(lp) == ["hello"]
    frames2 = [ids[0], ids[0], ids[1], ids[2], ids[2], ids[4]]          # "l l" liền nhau bị gộp -> "helo"
    lp2 = torch.full((1, len(frames2), NUM_CLASSES), -10.0)
    for t, i in enumerate(frames2):
        lp2[0, t, i] = 0.0
    assert greedy_ctc_decode(lp2) == ["helo"]


def test_recognition_head_ctc_loss_decreases_and_attention_flag():
    cfg = small_cfg()
    head = RecognitionHead(cfg)
    seqs = torch.randn(3, 16, cfg.enhancer.d_model)
    tg = [encode("cat"), encode("Dog"), encode("a1")]
    opt = torch.optim.Adam(head.parameters(), 0.05)
    l0 = head.loss(head(seqs), tg).item()
    for _ in range(80):
        opt.zero_grad()
        head.loss(head(seqs), tg).backward()
        opt.step()
    assert head.loss(head(seqs), tg).item() < 0.2 * l0
    assert greedy_ctc_decode(head(seqs)) == ["cat", "Dog", "a1"]
    cfg.rec_head.type = "attention"
    with pytest.raises(NotImplementedError):
        RecognitionHead(cfg)


# ----------------------------------------------------------------------------- ánh xạ từ -> ô token qua crop + resize
def _dataset(cfg, tmp_path, n_img=4, with_clean=True, mode="stream", keep_images=False):
    paths, words = {}, {}
    for i in range(n_img):
        iid = f"img{i:02d}"
        fake_image(640, 480, i).save(tmp_path / f"{iid}.jpg", quality=95)
        paths[iid] = str(tmp_path / f"{iid}.jpg")
        words[iid] = fake_words(iid, 640, 480, 6, i)
    proc = FakeQwenProcessor()
    ap = area_params(cfg)
    pool = eligible_pool(words, sorted(words), cfg, {k: (640, 480) for k in words}, lambda i: i in paths)
    entries = pool if mode == "stream" else pick_fixed(pool, n_img, cfg.seed)
    return TrainCropDataset(entries, words, paths, cfg, qw.make_preprocess(proc), ap, mode, with_clean, True, keep_images), words, paths, proc


def test_word_to_cell_mapping_through_crop_and_resize(tmp_path):
    cfg = small_cfg()
    ds, words, paths, _ = _dataset(cfg, tmp_path)
    for n in range(6):
        r = ds.render(n)
        mh, mw = r.merged_hw
        W, H = r.blur_crop.size
        assert (W, H) == (mw * 28, mh * 28)
        cw, ch = r.crop_box[2] - r.crop_box[0], r.crop_box[3] - r.crop_box[1]
        for lab in r.words:
            # từ gốc tương ứng (theo text + nằm trong crop) -> hộp độc lập tính lại
            cand = [w for w in words[r.image_id] if (w.utf8_string or "").strip() == lab.text]
            hit = []
            for w in cand:
                x1, y1, x2, y2 = w.xyxy
                b = [(max(x1 - r.crop_box[0], 0)) * W / cw, (max(y1 - r.crop_box[1], 0)) * H / ch,
                     min(x2 - r.crop_box[0], cw) * W / cw, min(y2 - r.crop_box[1], ch) * H / ch]
                hit.append(np.allclose(b, lab.box, atol=1e-6))
            assert any(hit)
            r0, r1, c0, c1 = word_cell_span(lab.box, (mh, mw))
            x1, y1, x2, y2 = lab.box
            assert c0 == int(x1 // 28) and r0 == int(y1 // 28)                 # ô đầu chứa góc trên-trái của từ
            assert c1 == min(mw - 1, int(np.ceil(x2 / 28)) - 1) and r1 == min(mh - 1, int(np.ceil(y2 / 28)) - 1)
            al = check_alignment(WordBox("i", [x1, y1, x2 - x1, y2 - y1], lab.text), (mh * 2, mw * 2))
            assert al.ok, al.reasons
            assert lab.rows == r1 - r0 + 1 and lab.cols == c1 - c0 + 1


def test_word_sequences_pools_rows_and_interpolates():
    mh, mw, D, T = 4, 6, 3, 10
    tok = torch.zeros(mh * mw, D)
    for r in range(mh):
        for c in range(mw):
            tok[r * mw + c] = torch.tensor([float(c), float(r), 1.0])
    seq = word_sequences(tok, (mh, mw), [[28 * 2 + 1, 28 + 1, 28 * 5 - 1, 28 * 3 - 1]], T)   # cột 2..4, hàng 1..2
    assert seq.shape == (1, T, D)
    assert torch.allclose(seq[0, :, 1], torch.full((T,), 1.5))                      # trung bình hàng 1,2
    assert seq[0, 0, 0] >= 1.9 and seq[0, -1, 0] <= 4.1 and (seq[0, 1:, 0] >= seq[0, :-1, 0]).all()
    with pytest.raises(ValueError):
        word_cell_span([1000, 1000, 1100, 1100], (mh, mw))


# ----------------------------------------------------------------------------- dữ liệu huấn luyện
def test_training_crop_determinism_and_variants(tmp_path):
    cfg = small_cfg()
    ds, _, _, _ = _dataset(cfg, tmp_path)
    a, b = ds.render(3), ds.render(3)
    assert a.crop_box == b.crop_box and a.key == b.key and [w.box for w in a.words] == [w.box for w in b.words]
    assert np.array_equal(np.asarray(a.blur_crop), np.asarray(b.blur_crop))
    ds2, _, _, _ = _dataset(cfg, tmp_path)                       # dataset mới, cùng seed -> giống hệt
    assert ds2.render(3).crop_box == a.crop_box
    P = len(ds.image_ids)                                        # stream lấy mẫu THEO ẢNH: một epoch = P ảnh
    nxt = ds.render(3 + P)                                       # epoch kế: cùng ảnh không đảm bảo, nhưng variant tăng
    assert nxt.key.split("|")[-1] == "1"
    cfg2 = small_cfg()
    cfg2.seed = 999
    ds3, _, _, _ = _dataset(cfg2, tmp_path)
    assert [ds3.render(n).crop_box for n in range(5)] != [ds.render(n).crop_box for n in range(5)]


def test_stream_samples_images_uniformly_not_words(tmp_path):
    """Lần train 2: hoán vị trên danh sách TỪ làm ảnh nhiều chữ bị chọn nhiều hơn hẳn (18.7 từ/crop train vs 4.4 holdout).
    Bây giờ mỗi epoch mỗi ảnh xuất hiện đúng một lần, kể cả khi số từ hạt giống/ảnh lệch rất mạnh."""
    from src.train_data import TrainCropDataset
    cfg = small_cfg()
    entries = [("dense", j) for j in range(200)] + [("a", 0), ("b", 0), ("c", 0)]
    ds = TrainCropDataset(entries, {}, {}, cfg, None, {"mu": 0, "sigma": 1}, "stream")
    P = len(ds.image_ids)
    assert P == 4
    for ep in range(3):
        seen = [ds._entry(ep * P + i, 0)[0][0] for i in range(P)]
        assert sorted(seen) == ["a", "b", "c", "dense"], seen
    picks = {ds._entry(ep * P + i, 0)[0][1] for ep in range(40) for i in range(P) if ds._entry(ep * P + i, 0)[0][0] == "dense"}
    assert len(picks) > 10                                        # từ hạt giống trong ảnh dày chữ vẫn thay đổi theo epoch


def test_psu_has_own_lr_and_stop_rule_and_collapse_metric():
    from src.train import build_models, build_optimizers, stop_rule, summarize
    cfg = small_cfg()
    m = build_models(cfg, "cpu")
    o, s = build_optimizers(cfg, m, 1e-3, 100, warmup=0)
    groups = o["main"].param_groups
    psu_ids = {id(p) for p in m["psu"].parameters()}
    psu_g = [g for g in groups if {id(p) for p in g["params"]} == psu_ids]
    assert len(groups) == 2 and len(psu_g) == 1 and psu_g[0]["lr"] == cfg.psu.lr == 1e-4
    assert [g for g in groups if g is not psu_g[0]][0]["lr"] == 1e-3
    n_all = sum(1 for k in ("enhancer", "head", "psu") for _ in m[k].parameters())
    assert sum(len(g["params"]) for g in groups) == n_all
    recs = [{"text": t, "pred_main": "1", "pred_raw": "1", "pred_clean": t} for t in ("cat", "dog", "info", "mag", "1")]
    sm = summarize(recs)
    assert sm["main"]["top1_share"] == 1.0 and sm["main"]["n_unique_pred"] == 1 and sm["clean"]["top1_share"] == 0.2
    ev = {"step": 1000, **sm}
    assert stop_rule(cfg, ev) is not None                         # raw CER cao ở step 1000 -> dừng
    assert stop_rule(cfg, {**ev, "step": 750}) is None            # trước mốc: không dừng
    good = {"step": 1000, "raw": {"cer": 0.5}}
    assert stop_rule(cfg, good) is None


def test_crop_is_cut_from_blurred_whole_image_and_pair_aligned(tmp_path):
    cfg = small_cfg()
    ds, _, paths, _ = _dataset(cfg, tmp_path)
    r = ds.render(1, keep_full=True)
    res = gates.run_gate1b(_cfg_with_work(cfg, tmp_path), [ds.render(i, keep_full=True) for i in range(4)])
    assert res["passed"], res["failures"]
    # nếu ta cắt TỪ ảnh clean rồi blur crop thì khác (viền): kiểm tra gate phát hiện crop sai
    from src.blur import blur_image
    bad = ds.render(1, keep_full=True)
    bad.blur_crop = blur_image(r.clean_full.crop(r.crop_box), cfg.blur_radius).resize(r.blur_crop.size)
    assert not gates.run_gate1b(_cfg_with_work(cfg, tmp_path), [bad])["passed"]


def _cfg_with_work(cfg, tmp_path):
    cfg.paths.work_root = str(tmp_path / "work")
    return cfg


def test_pool_uses_only_given_ids_and_leak_assertion():
    cfg = small_cfg()
    words = {"a": fake_words("a", 640, 480), "b": fake_words("b", 640, 480), "v": fake_words("v", 640, 480)}
    pool = eligible_pool(words, ["a", "b"], cfg, {k: (640, 480) for k in words})
    assert {i for i, _ in pool} <= {"a", "b"} and pool
    assert_no_leak(["a"], ["b"], ["v"])
    with pytest.raises(AssertionError):
        assert_no_leak(["a", "v"], ["b"], ["v"])
    with pytest.raises(AssertionError):
        assert_no_leak(["a"], ["a"], [])


def test_context_box_area_distribution_matches_target():
    cfg = small_cfg()
    mu, sg = fit_lognormal(15000, 105000)
    rng = np.random.default_rng(0)
    areas = []
    for _ in range(600):
        b = sample_context_box([900, 700, 960, 720], (2000, 1600), rng, mu, sg, 0.3)
        assert b[0] <= 900 and b[2] >= 960 and b[1] <= 700 and b[3] >= 720            # luôn chứa từ hạt giống
        areas.append((b[2] - b[0]) * (b[3] - b[1]) * 1.96)
    assert 11000 < np.median(areas) < 21000 and 70000 < np.percentile(areas, 90) < 150000
    assert area_params(cfg, [10000.0] * 49)["source"].startswith("config")
    ap = area_params(cfg, list(np.linspace(5000, 50000, 60)))
    assert ap["source"].startswith("Manifest") and ap["median"] < ap["p90"]


def test_supervision_report_and_skips(tmp_path):
    cfg = small_cfg()
    ds, _, _, _ = _dataset(cfg, tmp_path)
    rep = supervision_report([ds.render(i) for i in range(5)])
    assert rep["n_crops"] == 5 and rep["words_total"] >= 5 and rep["words_per_crop_mean"] >= 1
    cfg2 = small_cfg()
    cfg2.rec_head.max_label_len = 3                     # mọi từ >3 ký tự bị bỏ và được đếm
    ds2, _, _, _ = _dataset(cfg2, tmp_path)
    r = ds2.render(0)
    assert all(len(w.ids) <= 3 for w in r.words)


def test_to_sample_shapes_and_cache_decision(tmp_path):
    cfg = small_cfg()
    ds, _, _, _ = _dataset(cfg, tmp_path, keep_images=True)
    s = ds[0]
    mh, mw = s.merged_hw
    assert s.pixel_values.shape == (mh * mw * 4, 1176) and s.pixel_values_clean.shape == s.pixel_values.shape
    assert s.target.shape == (8 * mh, 8 * mw, 3) and s.vis["blur_crop"].shape == (mh * 28, mw * 28, 3)
    big = estimate_cache_bytes(12000, 273)
    ok, why = caching_decision(big, int(19.5 * 1024 ** 3), enabled=True)
    assert not ok and "không cache" in why and big > 100 * 1024 ** 3
    assert caching_decision(10, 10 ** 9, enabled=True)[0] and not caching_decision(10, 10 ** 9, enabled=False)[0]


# ----------------------------------------------------------------------------- huấn luyện, checkpoint, resume
def _items(cfg, tmp_path, n=4, seed=0):
    ds, _, _, _ = _dataset(cfg, tmp_path, n_img=max(n, 4), mode="fixed")
    vis = make_tiny_visual(cfg.enhancer.d_model)
    return cache_features([ds[i] for i in range(n)], vis, cfg, "cpu"), vis, ds


def test_do_step_updates_main_and_probes_independently(tmp_path):
    cfg = small_cfg()
    items, _, _ = _items(cfg, tmp_path)
    m = build_models(cfg, "cpu")
    o, s = build_optimizers(cfg, m, 1e-2, 10)
    w0 = {k: [p.detach().clone() for p in v.parameters()] for k, v in m.items()}
    st = do_step(m, o, s, [items[:2]], cfg, "cpu", None, 2)
    for k, v in m.items():
        assert any(not torch.equal(a, b) for a, b in zip(w0[k], v.parameters())), k
    assert np.isfinite([st[k] for k in ("rec", "sr", "raw", "clean", "grad_norm_main")]).all() and st["n_crops"] == 2
    # probe_raw không nhận gradient từ main: đầu vào của probe là token detach, tham số tách biệt
    ids = {id(p) for k in ("enhancer", "head", "psu") for p in m[k].parameters()}
    assert not ids & {id(p) for p in m["head_raw"].parameters()}


def test_checkpoint_roundtrip_missing_field_and_no_qwen(tmp_path):
    cfg = small_cfg()
    m = build_models(cfg, "cpu")
    o, s = build_optimizers(cfg, m, 1e-3, 10)
    st = make_state(cfg, m, o, s, 5, 0.5)
    p = ck.save_ckpt(st, str(tmp_path / "ckpt" / "last.pt"))
    back = ck.load_ckpt(p, ck.config_hash(cfg))
    assert back["step"] == 5 and back["best_holdout_metric"] == 0.5 and set(back["modules"]) == set(m)
    m2 = build_models(cfg, "cpu")
    o2, s2 = build_optimizers(cfg, m2, 1e-3, 10)
    m2["enhancer"].alpha.data.fill_(7.0)
    load_state(back, m2, o2, s2)
    assert torch.equal(m["enhancer"].alpha, m2["enhancer"].alpha)
    for field in ck.REQUIRED_FIELDS:                              # thiếu trường nào -> lỗi nêu đúng tên trường
        bad = {k: v for k, v in st.items() if k != field}
        with pytest.raises(ck.CheckpointError, match=field):
            ck.save_ckpt(bad, str(tmp_path / "bad.pt"))
    qwen_like = dict(st)
    qwen_like["modules"] = {**st["modules"], "visual": {"visual.blocks.0.w": torch.zeros(1)}}
    with pytest.raises(ck.CheckpointError, match="Qwen"):
        ck.save_ckpt(qwen_like, str(tmp_path / "q.pt"))
    (tmp_path / "corrupt.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ck.CheckpointError, match="corrupt.pt"):
        ck.load_ckpt(str(tmp_path / "corrupt.pt"))
    with pytest.raises(ck.CheckpointError, match="config_hash"):
        ck.load_ckpt(p, "deadbeef")
    cfg2 = small_cfg()
    cfg2.enhancer.d_hidden = 32
    assert ck.config_hash(cfg2) != ck.config_hash(cfg)
    cfg3 = small_cfg()
    cfg3.train.max_steps = 12345
    assert ck.config_hash(cfg3) == ck.config_hash(cfg)             # đổi ngân sách step không làm mất khả năng resume


def test_select_best_and_find_resume(tmp_path):
    assert ck.select_best(0.3, None) and ck.select_best(0.3, float("inf")) and ck.select_best(0.2, 0.3)
    assert not ck.select_best(0.4, 0.3) and not ck.select_best(float("nan"), 0.3) and not ck.select_best(0.3, 0.3)
    cfg = small_cfg()
    m = build_models(cfg, "cpu")
    o, s = build_optimizers(cfg, m, 1e-3, 10)
    work, inp = tmp_path / "working" / "ckpt", tmp_path / "input" / "nb" / "ckpt"      # cùng tên thư mục ckpt như trong notebook
    assert ck.find_resume_ckpt(str(work), str(tmp_path / "input")) is None
    ck.save_ckpt(make_state(cfg, m, o, s, 4, 0.5), str(inp / "last.pt"))
    assert ck.find_resume_ckpt(str(work), str(tmp_path / "input")).endswith(os.path.join("ckpt", "last.pt"))
    ck.save_ckpt(make_state(cfg, m, o, s, 9, 0.4), str(work / "last.pt"))
    assert ck.find_resume_ckpt(str(work), str(tmp_path / "input")) == str(work / "last.pt")      # step lớn hơn thắng
    (work / "last.pt").write_bytes(b"xx")
    with pytest.raises(ck.CheckpointError):
        ck.find_resume_ckpt(str(work), str(tmp_path / "input"))


def test_train_resume_equals_uninterrupted(tmp_path):
    cfg = small_cfg()
    items, _, _ = _items(cfg, tmp_path, n=4)

    def batches(start):
        k = start * cfg.train.grad_accum
        while True:
            yield [items[k % 4]]
            k += 1

    def run(total, stop_after=None, state=None, ckpt_dir=None):
        m = build_models(cfg, "cpu")
        o, s = build_optimizers(cfg, m, 5e-3, total)
        start = 0
        if state is not None:
            load_state(state, m, o, s)
            start = state["step"]
        out = train(cfg, None, m, o, s, batches(start), start, total, "cpu", ckpt_dir, None, items[:2], None, None,
                    stop_after, verbose=False)
        return m, out

    full, _ = run(4)
    d = str(tmp_path / "ck")
    run(4, stop_after=2, ckpt_dir=d)
    state = ck.load_ckpt(os.path.join(d, ck.LAST), ck.config_hash(cfg))
    assert state["step"] == 2 and os.path.isfile(os.path.join(d, ck.BEST))
    resumed, out = run(4, state=state)
    assert out["step"] == 4
    for k in full:
        for a, b in zip(full[k].parameters(), resumed[k].parameters()):
            assert torch.allclose(a, b, atol=1e-6), k


# ----------------------------------------------------------------------------- gate logic
def test_require_gates_refuses_until_all_pass(tmp_path):
    cfg = small_cfg()
    cfg.paths.work_root = str(tmp_path)
    with pytest.raises(gates.GateError, match="gate1_passed"):
        gates.require_gates(cfg)
    gates.write_gate_state(cfg, gate1_passed=True)
    gates.write_nb02_gate(cfg, "gate1b", True)
    gates.write_nb02_gate(cfg, "gate2", True)
    with pytest.raises(gates.GateError, match="gate3_passed"):
        gates.require_gates(cfg)
    gates.write_nb02_gate(cfg, "gate3", False)
    with pytest.raises(gates.GateError, match="gate3_passed"):
        gates.require_gates(cfg)
    gates.write_nb02_gate(cfg, "gate3", True)
    assert gates.require_gates(cfg)["gate3_passed"] is True
    cfg.enhancer.d_hidden = 99                                   # cấu hình đổi -> gate cũ vô hiệu
    with pytest.raises(gates.GateError, match="cấu hình khác"):
        gates.require_gates(cfg)


def test_run_gate2_passes_on_fake_model_and_detects_wrong_order(tmp_path):
    cfg = _cfg_with_work(small_cfg(), tmp_path)
    ds, _, _, proc = _dataset(cfg, tmp_path, n_img=4)
    vis = make_tiny_visual(cfg.enhancer.d_model)
    r = ds.render(0, keep_full=True)
    from src.blur import blur_image
    pair = (blur_image(r.clean_full, cfg.blur_radius), r.blur_crop)
    samples = [ds[0], ds[1]]
    res = gates.run_gate2(cfg, vis, proc, qw.make_preprocess(proc), samples, build_models(cfg, "cpu"), "cpu", pair)
    fails = [x for x in res["rows"] if x["result"] == "FAIL"]
    assert res["passed"], fails
    assert len(res["rows"]) >= 14 and gates.read_gate_state(cfg)["gate2_passed"] is True

    # model có hoán vị cửa sổ KHÁC (cửa sổ 2 thay vì 4) -> kiểm tra window-order phải FAIL
    import fakes02

    class WrongWindow(TinyVisual):
        def forward(self, pixel_values, grid_thw):
            old = fakes02.ref_window_index
            try:
                fakes02.ref_window_index = lambda g, ws=4, merge=2: old(g, 2, merge)
                return super().forward(pixel_values, grid_thw)
            finally:
                fakes02.ref_window_index = old

    wrong = WrongWindow(cfg.enhancer.d_model)
    for p in wrong.parameters():
        p.requires_grad_(False)
    res2 = gates.run_gate2(cfg, wrong.eval(), proc, qw.make_preprocess(proc), samples, build_models(cfg, "cpu"), "cpu", pair)
    assert not res2["passed"] and any("window order" in x["check"] and x["result"] == "FAIL" for x in res2["rows"])
    assert gates.read_gate_state(cfg)["gate2_passed"] is False


def _synthetic_items(cfg, n=8, seed=0):
    """Token mang ký tự: cột k của từ = embedding ngẫu nhiên cố định của ký tự thứ k -> head tuyến tính học được."""
    from src.train_data import CropSample, WordLabel
    rng = np.random.default_rng(seed)
    emb = torch.tensor(rng.standard_normal((NUM_CLASSES, cfg.enhancer.d_model)), dtype=torch.float32)
    alphabet = "abcdefghij"
    out = []
    for i in range(n):
        text = "".join(alphabet[int(x)] for x in rng.integers(0, 10, int(rng.integers(3, 6))))
        ids = encode(text)
        mh, mw = 3, len(ids) + 2
        # nền nhiễu nhỏ (token thật không bao giờ bằng 0; token 0 làm trần max_rel_update = 0 -> Enhancer không đổi được)
        post = torch.tensor(rng.standard_normal((mh * mw, cfg.enhancer.d_model)), dtype=torch.float32) * 0.3
        for k, cid in enumerate(ids):
            post[1 * mw + 1 + k] = emb[cid] * 3
        lv = [torch.randn(mh * mw, cfg.enhancer.level_dim) * 0.1 for _ in cfg.vit_tap_levels]
        box = [28.0 + 2, 28.0 + 2, 28.0 * (1 + len(ids)) - 2, 28.0 * 2 - 2]
        s = CropSample(f"fake{i}", "fake", (0, 0, mw * 28, mh * 28), [WordLabel(text, ids, box, 1, len(ids))], {}, 1, (mh, mw))
        s.target = np.zeros((8 * mh, 8 * mw, 3), np.uint8)
        from src.qwen_wrap import VisualFeats
        out.append(CachedItem(s, VisualFeats(post, lv, (mh, mw), (mh * 2, mw * 2)), post.clone()))
    return out


def test_run_gate3_passes_on_learnable_data_and_fails_when_unlearnable(tmp_path):
    cfg = _cfg_with_work(small_cfg(), tmp_path)
    cfg.psu.enabled = False
    cfg.gates.g3_max_steps, cfg.gates.g3_log_every, cfg.gates.g3_lr = 250, 10, 3e-2
    cfg.rec_head.seq_len = 24
    items = _synthetic_items(cfg)
    res = gates.run_gate3(cfg, items, "cpu")
    assert res["passed"], (res["checks"], res["final"])
    assert res["final"]["main"]["cer"] <= cfg.gates.g3_cer_max and res["passed_at"] is not None and res["steps_run"] <= 250
    assert gates.read_gate_state(cfg)["gate3_passed"] is True
    assert {"raw", "clean"} <= set(res["final"])                     # probe_clean bật lại (lần 3)
    assert all("top1_share" in res["final"][k] for k in ("main", "raw", "clean"))
    # nhãn bị xáo (không học được từ token) -> Gate_3 phải FAIL và có chẩn đoán
    bad = _synthetic_items(cfg)
    labels = [(it.sample.words[0].text, it.sample.words[0].ids) for it in bad]
    for it, (t, ids) in zip(bad, labels[1:] + labels[:1]):
        w = it.sample.words[0]
        w.text, w.ids = t, ids
    cfg.gates.g3_max_steps = 40
    res2 = gates.run_gate3(cfg, bad, "cpu")
    assert not res2["passed"] and res2["diagnosis"] and gates.read_gate_state(cfg)["gate3_passed"] is False
    with pytest.raises(gates.GateError):
        gates.raise_if_failed(res2, gates.Gate3Error)


def test_evaluate_summary_and_analysis():
    from src import analysis02 as an
    recs = [{"text": "abc", "pred_main": "abc", "pred_raw": "abd", "pred_clean": "abc", "label_len": 3, "rows": 1, "cols": 3},
            {"text": "Hi", "pred_main": "hi", "pred_raw": "xx", "pred_clean": "Hi", "label_len": 2, "rows": 2, "cols": 2},
            {"text": "zz", "pred_main": "zz", "pred_raw": "z", "pred_clean": "zz", "label_len": 2, "rows": 1, "cols": 2}]
    s = summarize(recs)
    assert s["main"]["cer"] == pytest.approx(1 / 7) and s["main"]["word_acc"] == pytest.approx(2 / 3)
    assert s["main"]["word_acc_ci"] == 1.0 and s["clean"]["cer"] == 0.0 and s["raw"]["cer"] == pytest.approx(4 / 7)
    b = an.bootstrap_cer_diff(recs, "main", "raw", n=200, seed=1)
    assert b["diff"] == pytest.approx(1 / 7 - 4 / 7) and b["lo"] <= b["diff"] <= b["hi"]
    rows = an.breakdown_by(recs, lambda r: r["rows"], [1, 2])
    assert [r["n"] for r in rows] == [2, 1] and rows[0]["main"] == pytest.approx(0.0)


def test_enhancer_update_is_capped_relative_to_token_norm():
    """Gate_3 lần 2 trên Kaggle: median ‖out−in‖/‖in‖ = 49 (head/PSU có LayerNorm nên không ràng buộc độ lớn).
    Trần max_rel_update phải giữ ‖out − in‖ ≤ max_rel · ‖in‖ cho mọi token, và không đổi gì khi dưới trần."""
    cfg = small_cfg()
    cfg.enhancer.max_rel_update = 0.5
    e = _nonzero_out(Enhancer(cfg))
    lv, po, hw = _enh_inputs(cfg, 3, 4)
    e.alpha.data.fill_(1e4)                                   # cố tình làm update rất lớn
    out = e(lv, po, hw)
    rel = (out - po).norm(dim=1) / po.norm(dim=1)
    assert float(rel.max()) <= 0.5 + 1e-4
    out.sum().backward()
    assert e.alpha.grad is not None and torch.isfinite(e.alpha.grad)
    e.alpha.data.fill_(1e-6)                                  # dưới trần: đúng bằng post + alpha·delta
    with torch.no_grad():
        assert torch.allclose(e(lv, po, hw), po + e.alpha * e.delta(lv, po, hw))
    cfg.enhancer.max_rel_update = None
    e2 = _nonzero_out(Enhancer(cfg))
    e2.alpha.data.fill_(1e4)
    with torch.no_grad():
        assert float(((e2(lv, po, hw) - po).norm(dim=1) / po.norm(dim=1)).max()) > 0.5
