"""Blur r=2 ROI pipeline cost: live Qwen grounding, Raw versus NB06 no-PSU.

Latency is an independent image-to-answer pass per arm. Registered PyTorch FLOPs
are collected in separate passes because FlopCounterMode perturbs timings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1')
NB = ROOT / 'plugnet_notebook14_h200'
TUAN_SRC = ROOT / 'tuan_blur_transfer/reference/source'
IMAGES = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA/train_images')
MANIFEST = NB / 'input/evaluation_manifest.json'
CKPT = NB / 'input/nb06/no_psu_best.pt'
HF_HUB = Path('/datastore/dungmt/textvqa/data/huggingface/hub')
EXPECTED_CKPT_SHA = '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54'
SEED = 20261228
WARMUP = 5
N_LATENCY = 100
N_FLOPS = 12
BLUR_RADIUS = 2.0


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_entries():
    blob = json.loads(MANIFEST.read_text(encoding='utf-8'))
    by_image = {}
    for entry in sorted(blob['entries'], key=lambda x: (str(x['image_id']), int(x['question_id']))):
        by_image.setdefault(str(entry['image_id']), entry)
    entries = list(by_image.values())
    random.Random(SEED).shuffle(entries)
    needed = WARMUP + N_LATENCY
    if len(entries) < needed:
        raise RuntimeError(f'Only {len(entries)} unique images; need {needed}')
    selected = entries[:needed]
    for entry in selected:
        path = IMAGES / (str(entry['image_id']) + '.jpg')
        if not path.is_file():
            raise FileNotFoundError(path)
        if not str(entry.get('question', '')).strip():
            raise ValueError(f'Empty question: {entry["question_id"]}')
    return blob, selected


def percentile(values, p):
    ordered = sorted(float(x) for x in values)
    if not ordered:
        return None
    i = (len(ordered) - 1) * p / 100
    a, b = math.floor(i), math.ceil(i)
    return ordered[a] + (ordered[b] - ordered[a]) * (i - a)


class Pipeline:
    def __init__(self):
        import torch
        import yaml
        from scripts.crop_fusion import FusionQwen
        from src import checkpoint as CK, train_llm as TL
        from src.config import get_config
        from src.enhancer import Enhancer

        self.torch = torch
        config = yaml.safe_load((TUAN_SRC / 'configs/model_qwen.yaml').read_text())
        self.reader = FusionQwen(config, HF_HUB)
        self.reader.model.eval().requires_grad_(False)
        self.cfg = get_config()
        if sha(CKPT) != EXPECTED_CKPT_SHA:
            raise RuntimeError('NB06 checkpoint SHA mismatch')
        state = CK.load_ckpt(str(CKPT), TL.llm_config_hash(self.cfg))
        if state.get('arm') != 'no_psu' or int(state.get('step', -1)) != 300:
            raise RuntimeError('Expected NB06 no_psu best.pt at step 300')
        self.enhancer = Enhancer(self.cfg).to(self.reader.device).eval()
        self.enhancer.load_state_dict(state['modules']['enhancer'], strict=True)
        self.enhancer.requires_grad_(False)
        self.levels = self.cfg.vit_tap_levels
        self.config = config

    def sync(self):
        self.torch.cuda.synchronize()

    def timed(self, function):
        self.sync()
        start = time.perf_counter()
        result = function()
        self.sync()
        return result, time.perf_counter() - start

    def ground_inputs(self, blurred, question):
        from src import roi_gen as RG
        messages = [{'role': 'user', 'content': [
            {'type': 'image'},
            {'type': 'text', 'text': RG.GROUNDING_PROMPT.format(question=question)},
        ]}]
        prompt = self.reader.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.reader.processor(text=[prompt], images=[blurred], return_tensors='pt')
        return {key: val.to(self.reader.device) for key, val in batch.items()}

    def ground_generate(self, batch):
        return self.reader.model.generate(**batch, max_new_tokens=64, do_sample=False, num_beams=1)

    def ground_box(self, output, batch, image_size):
        from src import roi_gen as RG
        from src.roi import expand_bbox, validate_bbox
        ids = output[0, batch['input_ids'].shape[1]:]
        raw = self.reader.processor.decode(ids, skip_special_tokens=True)
        grid = batch['image_grid_thw'][0]
        resized_wh = (int(grid[2]) * 14, int(grid[1]) * 14)
        parsed = RG.parse_bbox(raw)
        reason = 'bbox_parse_failed' if parsed is None else None
        if parsed is not None:
            original = RG._clip(RG.to_original_pixels(parsed, resized_wh, image_size), image_size)
            reason = validate_bbox(original, image_size)
        if reason is None:
            expanded = expand_bbox(original, image_size, 0.2)
            box = [math.floor(expanded[0]), math.floor(expanded[1]), math.ceil(expanded[2]), math.ceil(expanded[3])]
        else:
            box = [0, 0, image_size[0], image_size[1]]
        if not (0 <= box[0] < box[2] <= image_size[0] and 0 <= box[1] < box[3] <= image_size[1]):
            raise RuntimeError('Grounding bbox outside original image')
        return box, reason, raw, len(ids)

    def answer_vision(self, batch, enhanced, capture=None):
        from src import qwen_wrap as DQ
        if not enhanced or len(batch['image_grid_thw']) == 1:
            return tuple(self.reader.encode_views(batch)), 0

        def enhance(levels, post, hw):
            values = [value.float() for value in levels]
            post = post.float()
            if capture is not None:
                capture['args'] = (values, post, hw)
            return self.enhancer(values, post, hw)

        with DQ.EnhancedROIHook(self.reader.model.model.visual, enhance,
                                roi_index=1, levels=self.levels) as hook:
            features = tuple(self.reader.encode_views(batch))
        if hook.calls != 1:
            raise RuntimeError(f'Expected one ROI enhancer call, got {hook.calls}')
        return features, hook.calls

    def common_pass(self, entry):
        from PIL import Image, ImageFilter
        torch = self.torch
        timings = {}
        self.sync()
        start = time.perf_counter()
        path = IMAGES / (str(entry['image_id']) + '.jpg')

        def load_image():
            with Image.open(path) as image:
                return image.convert('RGB')
        clean, timings['image_load_s'] = self.timed(load_image)
        blurred, timings['blur_s'] = self.timed(lambda: clean.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS)))
        question = entry['question']
        g_batch, timings['ground_preprocess_s'] = self.timed(lambda: self.ground_inputs(blurred, question))
        g_output, timings['ground_model_s'] = self.timed(lambda: self.ground_generate(g_batch))
        (box, reason, grounding_text, grounding_tokens), timings['bbox_map_s'] = self.timed(
            lambda: self.ground_box(g_output, g_batch, blurred.size))
        self.sync()
        timings['common_total_s'] = time.perf_counter() - start
        return {
            'entry': entry, 'blurred': blurred, 'box': box, 'reason': reason,
            'grounding_text': grounding_text, 'grounding_tokens': grounding_tokens,
            'image_width': clean.width, 'image_height': clean.height,
            'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
            'timings': timings,
        }

    def answer_pass(self, common, arm):
        from src import qwen_wrap as DQ
        torch = self.torch
        if arm not in ('raw', 'nb06'):
            raise ValueError(arm)
        entry = common['entry']
        blurred, box, reason = common['blurred'], common['box'], common['reason']
        question = entry['question']
        timings = {}
        self.sync()
        start = time.perf_counter()

        def make_views():
            if reason is not None:
                return [blurred]
            crop = DQ.fit_roi_crop(blurred.crop(tuple(box)))
            return [blurred, crop]
        views, timings['crop_resize_s'] = self.timed(make_views)
        (batch, grids), timings['answer_preprocess_s'] = self.timed(
            lambda: self.reader.prepare_views(views, question, exact_budget=False))
        (features, hook_calls), timings['vision_enhancer_s'] = self.timed(
            lambda: self.answer_vision(batch, arm == 'nb06'))
        generated, timings['answer_generate_s'] = self.timed(
            lambda: self.reader.generate(batch, features))
        self.sync()
        timings['answer_total_s'] = time.perf_counter() - start
        timings['full_pipeline_composed_s'] = common['timings']['common_total_s'] + timings['answer_total_s']
        return {
            'question_id': entry['question_id'], 'image_id': entry['image_id'], 'arm': arm,
            'image_width': common['image_width'], 'image_height': common['image_height'],
            'bbox_xyxy': box, 'fallback_reason': reason, 'grounding_text': common['grounding_text'],
            'grounding_output_tokens': common['grounding_tokens'], 'answer': generated['answer'],
            'answer_output_tokens': len(generated['token_ids']),
            'visual_tokens': sum(h * w for h, w in grids),
            'view_tokens': [h * w for h, w in grids],
            'enhancer_hook_calls': hook_calls,
            'peak_allocated_gb': max(common['peak_allocated_gb'], torch.cuda.max_memory_allocated() / 1e9),
            **common['timings'], **timings,
        }

    def flop_common(self, entry, locked):
        """Separate pass: registered PyTorch ops only; not a full system FLOP count."""
        from PIL import Image, ImageFilter
        from torch.utils.flop_counter import FlopCounterMode
        with Image.open(IMAGES / (str(entry['image_id']) + '.jpg')) as source:
            blurred = source.convert('RGB').filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))
        batch_g = self.ground_inputs(blurred, entry['question'])
        with FlopCounterMode(display=False) as count_g:
            output_g = self.ground_generate(batch_g)
        self.sync()
        generated_box, generated_reason, _, g_tokens = self.ground_box(output_g, batch_g, blurred.size)
        return {
            'entry': entry, 'blurred': blurred,
            'box': locked['bbox_xyxy'], 'reason': locked['fallback_reason'],
            'grounding_profile_box_matches_locked':
                generated_box == locked['bbox_xyxy'] and generated_reason == locked['fallback_reason'],
            'grounding_tokens': g_tokens,
            'grounding_registered_flops': int(count_g.get_total_flops()),
        }

    def flop_answer(self, common, arm):
        from src import qwen_wrap as DQ
        from torch.utils.flop_counter import FlopCounterMode
        entry = common['entry']
        blurred, box, reason = common['blurred'], common['box'], common['reason']
        views = [blurred] if reason is not None else [blurred, DQ.fit_roi_crop(blurred.crop(tuple(box)))]
        batch, grids = self.reader.prepare_views(views, entry['question'], exact_budget=False)
        capture = {}
        with FlopCounterMode(display=False) as count_v:
            features, calls = self.answer_vision(batch, arm == 'nb06', capture)
        self.sync()
        with FlopCounterMode(display=False) as count_a:
            answer = self.reader.generate(batch, features)
        self.sync()
        enhancer_flops = 0
        if calls:
            with FlopCounterMode(display=False) as count_e:
                self.enhancer(*capture['args'])
            self.sync()
            enhancer_flops = int(count_e.get_total_flops())
        g = common['grounding_registered_flops']
        v, a = (int(counter.get_total_flops()) for counter in (count_v, count_a))
        return {
            'question_id': entry['question_id'], 'image_id': entry['image_id'], 'arm': arm,
            'bbox_xyxy': box, 'fallback_reason': reason,
            'grounding_profile_box_matches_locked': common['grounding_profile_box_matches_locked'],
            'grounding_tokens': common['grounding_tokens'], 'answer_tokens': len(answer['token_ids']),
            'visual_tokens': sum(h * w for h, w in grids), 'enhancer_hook_calls': calls,
            'grounding_registered_flops': g,
            'vision_and_enhancer_registered_flops': v,
            'enhancer_only_registered_flops': enhancer_flops,
            'answer_generate_registered_flops': a,
            'total_registered_flops': g + v + a,
        }


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def summarize(rows, key):
    result = {}
    for arm in ('raw', 'nb06'):
        subset = [row for row in rows if row['arm'] == arm]
        values = [row[key] for row in subset]
        result[arm] = {'n': len(values), 'mean': statistics.mean(values) if values else None,
                       'p50': percentile(values, 50), 'p95': percentile(values, 95)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    blob, selected = select_entries()
    print('PREFLIGHT', json.dumps({
        'manifest': str(MANIFEST), 'manifest_sha256': sha(MANIFEST),
        'checkpoint': str(CKPT), 'checkpoint_sha256': sha(CKPT),
        'selected_unique_images': len(selected), 'warmup': WARMUP,
        'latency_cases': N_LATENCY, 'flops_cases': N_FLOPS,
        'manifest_content_hash': blob.get('content_hash'),
    }), flush=True)
    if sha(CKPT) != EXPECTED_CKPT_SHA:
        raise RuntimeError('Checkpoint mismatch in preflight')
    if args.preflight:
        return
    if args.out is None:
        parser.error('--out is required for GPU run')
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / 'selection.json').write_text(json.dumps({
        'seed': SEED, 'manifest_sha256': sha(MANIFEST),
        'warmup': [{'question_id': e['question_id'], 'image_id': e['image_id']} for e in selected[:WARMUP]],
        'measured': [{'question_id': e['question_id'], 'image_id': e['image_id']} for e in selected[WARMUP:]],
    }, indent=2), encoding='utf-8')

    sys.path[:0] = [str(TUAN_SRC), str(NB / 'source')]
    import torch
    import transformers
    pipeline = Pipeline()
    torch.cuda.empty_cache()
    metadata = {
        'protocol': 'batch=1; one live Qwen grounding per image, one locked bbox shared by Raw/NB06; common stage plus independent answer runs',
        'cohort': 'historical NB14 evaluation manifest; previously inspected; cost only',
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'transformers': transformers.__version__, 'seed': SEED,
        'warmup': WARMUP, 'latency_cases': N_LATENCY, 'flops_cases': N_FLOPS,
        'manifest_sha256': sha(MANIFEST), 'checkpoint_path': str(CKPT),
        'checkpoint_sha256': sha(CKPT),
        'model_config_sha256': sha(TUAN_SRC / 'configs/model_qwen.yaml'),
        'benchmark_sha256': sha(Path(__file__)),
        'demo_reference_sha256': sha(ROOT / 'textvqa_demo_h200/server.py'),
        'roi_gen_sha256': sha(NB / 'source/src/roi_gen.py'),
        'roi_preprocess_hook_sha256': sha(NB / 'source/src/qwen_wrap.py'),
        'enhancer_source_sha256': sha(NB / 'source/src/enhancer.py'),
        'fusion_reader_sha256': sha(TUAN_SRC / 'scripts/crop_fusion.py'),
        'qwen_reader_sha256': sha(TUAN_SRC / 'qlrg/qwen_wrapper.py'),
        'model_revision': pipeline.config['revision'], 'answer_prompt': pipeline.config['prompt'],
        'grounding_prompt_source': str(NB / 'source/src/roi_gen.py'),
        'answer_max_new_tokens': pipeline.config['max_new_tokens'],
        'grounding_max_new_tokens': 64, 'precision': 'Qwen BF16; NB06 enhancer FP32',
        'latency_scope': 'full_pipeline_composed_s = measured common_total_s + measured answer_total_s; shared grounding is charged once to either arm. This is a synchronized stage sum, not one uninterrupted wall clock timer.',
        'flops_scope': 'FlopCounterMode registered PyTorch operators only; excludes PIL, tokenizer, CPU bbox/resize and unsupported operators. Profile pass separate from latency; answer uses latency-locked bbox.',
    }
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    with torch.inference_mode():
        # Correctness gate outside latency: same global tokens, ROI changed, one hook call.
        from PIL import Image, ImageFilter
        from src import qwen_wrap as DQ
        for check_entry in selected[:WARMUP]:
            with Image.open(IMAGES / (str(check_entry['image_id']) + '.jpg')) as source:
                check_blur = source.convert('RGB').filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))
            check_gbatch = pipeline.ground_inputs(check_blur, check_entry['question'])
            check_output = pipeline.ground_generate(check_gbatch)
            check_box, check_reason, _, _ = pipeline.ground_box(check_output, check_gbatch, check_blur.size)
            if check_reason is None:
                break
        if check_reason is None:
            check_views = [check_blur, DQ.fit_roi_crop(check_blur.crop(tuple(check_box)))]
            check_batch, _ = pipeline.reader.prepare_views(check_views, check_entry['question'], exact_budget=False)
            raw_features, _ = pipeline.answer_vision(check_batch, False)
            enh_features, hook_calls = pipeline.answer_vision(check_batch, True)
            if hook_calls != 1 or not torch.equal(raw_features[0], enh_features[0]):
                raise RuntimeError('Correctness gate failed: global feature changed or hook missing')
            if torch.equal(raw_features[1], enh_features[1]):
                raise RuntimeError('Correctness gate failed: NB06 did not change ROI feature')
            print('CORRECTNESS_GATE_PASS', check_entry['question_id'], flush=True)
        else:
            raise RuntimeError('Correctness gate unavailable: all warmup grounding attempts fell back')
        for i, entry in enumerate(selected[:WARMUP], 1):
            torch.cuda.reset_peak_memory_stats()
            common = pipeline.common_pass(entry)
            for arm in ('raw', 'nb06'):
                torch.cuda.reset_peak_memory_stats()
                pipeline.answer_pass(common, arm)
            print(f'WARMUP {i}/{WARMUP}', flush=True)

        rows = []
        jsonl = out / 'latency_rows.jsonl'
        for i, entry in enumerate(selected[WARMUP:], 1):
            arms = ('raw', 'nb06') if i % 2 else ('nb06', 'raw')
            torch.cuda.reset_peak_memory_stats()
            common = pipeline.common_pass(entry)
            pair = []
            for arm in arms:
                torch.cuda.reset_peak_memory_stats()
                row = pipeline.answer_pass(common, arm)
                pair.append(row)
                rows.append(row)
                with jsonl.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            if pair[0]['bbox_xyxy'] != pair[1]['bbox_xyxy']:
                raise RuntimeError('Shared ROI invariant failed')
            if i % 10 == 0:
                print(f'LATENCY {i}/{N_LATENCY}', flush=True)

        write_csv(out / 'latency_rows.csv', rows)
        timing_keys = [key for key in rows[0] if key.endswith('_s')]
        summary = {key: summarize(rows, key) for key in timing_keys}
        summary['fallback_cases'] = len({row['question_id'] for row in rows if row['fallback_reason'] is not None})
        summary['visual_tokens'] = summarize(rows, 'visual_tokens')
        summary['grounding_output_tokens'] = summarize(rows, 'grounding_output_tokens')
        summary['answer_output_tokens'] = summarize(rows, 'answer_output_tokens')
        summary['peak_allocated_gb'] = summarize(rows, 'peak_allocated_gb')
        (out / 'latency_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

        flops = []
        failures = []
        lock_by_qid = {str(row['question_id']): row for row in rows if row['arm'] == 'raw'}
        for i, entry in enumerate(selected[WARMUP:WARMUP + N_FLOPS], 1):
            try:
                common = pipeline.flop_common(entry, lock_by_qid[str(entry['question_id'])])
            except Exception as error:
                failures.append({'question_id': entry['question_id'], 'arm': 'common_grounding',
                                 'error': f'{type(error).__name__}: {error}'})
                print(f'FLOPS {i}/{N_FLOPS} common failed', flush=True)
                continue
            for arm in ('raw', 'nb06'):
                try:
                    result = pipeline.flop_answer(common, arm)
                    flops.append(result)
                    with (out / 'flops_rows.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                except Exception as error:
                    failures.append({'question_id': entry['question_id'], 'arm': arm,
                                     'error': f'{type(error).__name__}: {error}'})
            print(f'FLOPS {i}/{N_FLOPS}', flush=True)
        write_csv(out / 'flops_rows.csv', flops)
        (out / 'flops_failures.json').write_text(json.dumps(failures, indent=2), encoding='utf-8')
        flops_summary = {}
        if flops:
            flops_summary = {key: summarize(flops, key) for key in (
                'grounding_registered_flops', 'vision_and_enhancer_registered_flops',
                'enhancer_only_registered_flops', 'answer_generate_registered_flops',
                'total_registered_flops')}
            (out / 'flops_summary.json').write_text(json.dumps(flops_summary, indent=2), encoding='utf-8')
        lines = [
            '# Blur r=2 ROI pipeline cost', '',
            'Historical manifest sampled for cost only; not an independent VQA accuracy result.',
            f'Images measured: {N_LATENCY}; warmup images: {WARMUP}; FLOP images: {N_FLOPS}.',
            f'Grounding fallback images: {summary["fallback_cases"]}.',
            'Qwen predicts ROI once per image; Raw and NB06 reuse the same bbox.',
            'full_pipeline_composed_s adds the measured common stage and an independent answer stage for each arm.',
            '', '## Latency (seconds, synchronized stage sum; model loading and network excluded)', '',
            '| Stage | Raw p50 | Raw p95 | NB06 p50 | NB06 p95 |',
            '|---|---:|---:|---:|---:|',
        ]
        for key in timing_keys:
            raw, enh = summary[key]['raw'], summary[key]['nb06']
            lines.append(f'| {key} | {raw["p50"]:.4f} | {raw["p95"]:.4f} | '
                         f'{enh["p50"]:.4f} | {enh["p95"]:.4f} |')
        lines += ['', '## Workload and GPU memory', '',
                  '| Metric | Raw p50 | Raw p95 | NB06 p50 | NB06 p95 |',
                  '|---|---:|---:|---:|---:|']
        for key in ('visual_tokens', 'grounding_output_tokens', 'answer_output_tokens', 'peak_allocated_gb'):
            raw, enh = summary[key]['raw'], summary[key]['nb06']
            lines.append(f'| {key} | {raw["p50"]:.2f} | {raw["p95"]:.2f} | '
                         f'{enh["p50"]:.2f} | {enh["p95"]:.2f} |')
        lines += ['', '## Registered PyTorch FLOPs (GFLOPs; separate profiling pass)', '',
                  '| Stage | Raw n | Raw p50 | NB06 n | NB06 p50 |',
                  '|---|---:|---:|---:|---:|']
        for key, arms in flops_summary.items():
            raw, enh = arms['raw'], arms['nb06']
            value = lambda item: 'unknown' if item['p50'] is None else f'{item["p50"] / 1e9:.3f}'
            lines.append(f'| {key} | {raw["n"]} | {value(raw)} | {enh["n"]} | {value(enh)} |')
        lines += ['', f'FLOP profile failures: {len(failures)}; details in flops_failures.json.',
                  'FLOPs omit PIL Blur, resize/crop, tokenizer, CPU bbox mapping and unsupported operators.',
                  'Enhancer-only FLOPs are included within vision-and-enhancer FLOPs and must not be added twice.',
                  'Qwen output length varies by case and arm; see token counts in row-level CSV files.',
                  'FLOP profiling re-runs grounding, then evaluates the answer on the bbox locked during latency measurement.',
                  'grounding_profile_box_matches_locked records whether that extra grounding run proposed the same bbox.',
                  'A fallback case uses the full image, so NB06 enhancer is not applied.',
                  'Checkpoint, source hashes, prompt and software versions are in metadata.json.', '']
        (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
        if failures:
            print('FLOPS_INCOMPLETE', len(failures), flush=True)
        print('BENCHMARK_COMPLETE', str(out), flush=True)


if __name__ == '__main__':
    main()
