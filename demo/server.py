"""Read-only TextVQA comparison demo, served from one Slurm GPU allocation."""
import base64
import hashlib
import io
import json
import math
import os
import statistics
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw, ImageFilter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from tools.configuration import read_paths, checkpoint
PATHS = read_paths()
ROOT = REPO / 'GaussianBlur/experiments' 
NB = ROOT / 'NB14'
TUAN = REPO / 'demo/dependencies'
TUAN_SRC = TUAN / 'workflow_A_reference'
IMAGES = Path(PATHS['textvqa']) / 'train_images'
MANIFEST = REPO / 'demo/fixtures/evaluation_manifest.json'
SOURCE = Path(__file__).parent
sys.path[:0] = [str(TUAN_SRC), str(NB / 'source')]
entries = {str(x['question_id']): x for x in json.loads(MANIFEST.read_text())['entries']}
TOKEN = os.environ['DEMO_ACCESS_TOKEN']
lock = threading.Lock()
engine = None


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def variants(clean):
    bicubic = Image.Resampling.BICUBIC
    w, h = clean.size
    return {
        'clean': clean,
        'blur': clean.filter(ImageFilter.GaussianBlur(radius=2.0)),
        'lr4': clean.resize((max(1, w // 4), max(1, h // 4)), bicubic).resize(clean.size, bicubic),
    }


def box_for(e, image):
    if e.get('roi_fallback') == 'full_image' or not e.get('roi_bbox_expanded'):
        return (0, 0, image.width, image.height), True
    b = e['roi_bbox_expanded']
    box = (math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3]))
    if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
        raise ValueError('ROI vượt khỏi ảnh')
    return box, False


def get_case(body):
    qid = str(body.get('question_id', ''))
    if qid in entries and not body.get('image_b64'):
        e = entries[qid]
        with Image.open(IMAGES / (e['image_id'] + '.jpg')) as im:
            clean = im.convert('RGB')
        box, fallback = box_for(e, clean)
        return clean, box, fallback, e['question'], {'question_id': qid, 'image_id': e['image_id'], 'answers': e['answers'], 'roi_source': e['roi_source']}
    raw = base64.b64decode(body['image_b64'], validate=True)
    if len(raw) > 12_000_000:
        raise ValueError('Ảnh quá 12 MB')
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        if im.width * im.height > 12_000_000:
            raise ValueError('Ảnh quá 12 megapixel')
        clean = im.convert('RGB')
    b = body.get('box')
    if not isinstance(b, list) or len(b) != 4:
        raise ValueError('Chưa có ROI; cần chạy Qwen grounding trước')
    box = tuple(int(round(float(v))) for v in b)
    if not (0 <= box[0] < box[2] <= clean.width and 0 <= box[1] < box[3] <= clean.height):
        raise ValueError('ROI không hợp lệ')
    question = str(body.get('question', '')).strip()
    if not question or len(question) > 500:
        raise ValueError('Nhập câu hỏi (tối đa 500 ký tự)')
    return clean, box, bool(body.get('roi_fallback', False)), question, {'question_id': None, 'image_id': None, 'answers': [], 'roi_source': body.get('roi_source', 'manual'), 'grounding_raw': body.get('grounding_raw')}


def jpg_data(im):
    im.thumbnail((1100, 850))
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=83)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def preview(body):
    clean, box, fallback, question, meta = get_case(body)
    views = variants(clean)
    panels = {}
    for name, image in views.items():
        outlined = image.copy()
        d = ImageDraw.Draw(outlined)
        d.rectangle(box, outline='#f97316', width=max(2, clean.width // 240))
        panels[name] = {'image': jpg_data(outlined), 'crop': jpg_data(image.crop(box)), 'size': list(image.size)}
    return {'views': panels, 'box': box, 'fallback': fallback, 'question': question, **meta}


class Engine:
    def __init__(self):
        import torch
        import yaml
        from qlrg.s1_run import make_adapter
        from scripts.crop_fusion import FusionQwen
        from src import checkpoint as CK, qwen_wrap as DQ, train_llm as TL
        from src.config import get_config
        from src.enhancer import Enhancer
        self.torch, self.DQ = torch, DQ
        model_config = yaml.safe_load((TUAN_SRC / 'configs/model_qwen.yaml').read_text())
        self.reader = FusionQwen(model_config, PATHS['hf_hub'])
        self.reader.model.eval().requires_grad_(False)
        self.model_config = model_config
        self.adapters = {}
        specs = {
            'blur': (checkpoint(PATHS,'A_S1b_blur'), json.loads((REPO/'LR4/experiments/post_report/blur_s1b_recovery_binding.json').read_text(encoding='utf-8-sig'))['training_config']),
            'lr4': (checkpoint(PATHS,'A_S1b'), json.loads((REPO/'LR4/configs/s1b_11305.json').read_text())),
        }
        self.checkpoint_hashes = {}
        for condition, (path, config) in specs.items():
            adapter = make_adapter(self.reader, 'S1b', config).eval()
            state = torch.load(path, map_location='cpu', weights_only=True)
            if state.get('arm') != 'S1b':
                raise ValueError('Wrong S1b checkpoint: ' + str(path))
            adapter.load_state_dict(state['adapter'], strict=True)
            adapter.requires_grad_(False)
            self.adapters[condition] = adapter
            self.checkpoint_hashes[condition] = sha(path)
        cfg = get_config()
        ckpath = checkpoint(PATHS,'B_NB06')
        if sha(ckpath) != '57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54':
            raise ValueError('Danh checkpoint hash mismatch')
        state = CK.load_ckpt(str(ckpath), TL.llm_config_hash(cfg))
        if state.get('arm') != 'no_psu' or state.get('step') != 300:
            raise ValueError('Wrong Danh checkpoint')
        self.danh = Enhancer(cfg).to(self.reader.device).eval()
        self.danh.load_state_dict(state['modules']['enhancer'], strict=True)
        self.danh.requires_grad_(False)
        self.levels = cfg.vit_tap_levels
        self.checkpoint_hashes['crop_danh'] = sha(ckpath)

    def ground(self, body):
        """Question-guided bbox on the blurred image; same pinned Qwen model as the demo."""
        import torch
        from src import roi_gen as RG
        from src.roi import expand_bbox, validate_bbox
        raw_bytes = base64.b64decode(body['image_b64'], validate=True)
        if len(raw_bytes) > 12_000_000:
            raise ValueError('Ảnh quá 12 MB')
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            if im.width * im.height > 12_000_000:
                raise ValueError('Ảnh quá 12 megapixel')
            clean = im.convert('RGB')
        question = str(body.get('question', '')).strip()
        if not question or len(question) > 500:
            raise ValueError('Nhập câu hỏi trước khi dự đoán ROI')
        blurred = variants(clean)['blur']
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': RG.GROUNDING_PROMPT.format(question=question)}]}]
        prompt = self.reader.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.reader.processor(text=[prompt], images=[blurred], return_tensors='pt')
        inputs = {key: val.to(self.reader.device) for key, val in inputs.items()}
        with torch.inference_mode():
            output = self.reader.model.generate(**inputs, max_new_tokens=64, do_sample=False, num_beams=1)
        raw = self.reader.processor.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        grid = inputs['image_grid_thw'][0]
        resized_wh = (int(grid[2]) * 14, int(grid[1]) * 14)
        parsed = RG.parse_bbox(raw)
        reason = 'không parse được bbox' if parsed is None else None
        if parsed is not None:
            original = RG._clip(RG.to_original_pixels(parsed, resized_wh, clean.size), clean.size)
            reason = validate_bbox(original, clean.size)
        if reason is None:
            expanded = expand_bbox(original, clean.size, 0.2)
            box = [math.floor(expanded[0]), math.floor(expanded[1]), math.ceil(expanded[2]), math.ceil(expanded[3])]
            fallback = False
        else:
            box = [0, 0, clean.width, clean.height]
            fallback = True
        return {**body, 'box': box, 'roi_fallback': fallback, 'roi_source': 'live_qwen3b_grounding', 'grounding_raw': raw, 'grounding_failure': reason}

    def run(self, body):
        torch, DQ = self.torch, self.DQ
        clean, box, fallback, question, meta = get_case(body)
        condition = body.get('condition', 'blur')
        if condition not in ('clean', 'blur', 'lr4'):
            raise ValueError('Unknown condition')
        image = variants(clean)[condition]
        crop = DQ.fit_roi_crop(image.crop(box))
        views = [image] if fallback else [image, crop]
        start = time.perf_counter()
        with torch.inference_mode():
            batch, grids = self.reader.prepare_views(views, question, exact_budget=False)
            base = tuple(self.reader.encode_views(batch))
            if len(base) != len(views):
                raise RuntimeError('Image feature count mismatch')
            restored_full = self.adapters[condition](base[0], grids[0])[0].to(self.reader.dtype) if condition in self.adapters else None
            restored_crop = None
            if not fallback:
                def enhance(levels, post, hw):
                    return self.danh([v.float() for v in levels], post.float(), hw)
                with DQ.EnhancedROIHook(self.reader.model.model.visual, enhance, roi_index=1, levels=self.levels) as hook:
                    modified = tuple(self.reader.encode_views(batch))
                if hook.calls != 1 or not torch.equal(base[0], modified[0]):
                    raise RuntimeError('ROI enhancer changed global features')
                restored_crop = modified[1]
            arms = {'raw_global_crop': base}
            if restored_full is not None:
                arms['restored_global_crop_raw'] = (restored_full, *base[1:])
            if restored_crop is not None:
                arms['global_raw_crop_danh'] = (base[0], restored_crop)
                if restored_full is not None:
                    arms['restored_global_crop_danh'] = (restored_full, restored_crop)
            arm_order = body.get('arm_order') or list(arms)
            if sorted(arm_order) != sorted(arms):
                raise ValueError('Invalid benchmark arm order')
            rows = []
            for label in arm_order:
                features = arms[label]
                t0 = time.perf_counter()
                output = self.reader.generate(batch, features)
                rows.append({'arm': label, 'answer': output['answer'],
                             'output_tokens': len(output['token_ids']),
                             'generation_s': round(output['generation_seconds'], 3),
                             'total_arm_s': round(time.perf_counter()-t0, 3)})
        return {'condition': condition, 'rows': rows, 'total_s': round(time.perf_counter()-start, 3), 'visual_tokens': sum(h*w for h,w in grids), 'view_tokens': [h*w for h,w in grids], 'box': box, 'fallback': fallback, 'checkpoint_sha256': self.checkpoint_hashes, 'precision': 'Qwen BF16; Danh enhancer FP32', 'protocol': 'Tuan prompt/processor, Danh ROI resize; qualitative demo, dynamic tokens',
                'timing_scope': 'generation_s: CUDA-synchronized model.generate, sequential fixed order, variable output length; total_s: shared preprocessing/encoding plus all arms, excludes image loading, degradation, grounding, network', **meta}

    def benchmark(self, body, repeats=4):
        """Warm once, then rotate arm order; compare synchronized generation only."""
        warm = self.run(body)
        names = [row['arm'] for row in warm['rows']]
        measurements = {name: [] for name in names}
        lengths = {name: [] for name in names}
        for i in range(repeats):
            order = names[i % len(names):] + names[:i % len(names)]
            sample = self.run({**body, 'arm_order': order})
            for row in sample['rows']:
                measurements[row['arm']].append(row['generation_s'])
                lengths[row['arm']].append(row['output_tokens'])
        return {'warmup_excluded': 1, 'repeats': repeats, 'order': 'rotated',
                'metric': 'CUDA-synchronized generation time only; shared image encoding and preprocessing excluded',
                'arms': {name: {'median_generation_s': round(statistics.median(measurements[name]), 3),
                                'times_s': measurements[name], 'output_tokens': lengths[name]}
                         for name in names}}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        from hmac import compare_digest
        return compare_digest(parse_qs(urlparse(self.path).query).get('token', [''])[0], TOKEN)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/client.js':
            data = (SOURCE/'client.js').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if not self.authorized():
            return self.send(403, {'error': 'Forbidden'})
        if path == '/':
            data = (SOURCE/'index.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == '/api/cases':
            self.send(200, {'cases': [{'question_id': k, 'question': v['question'], 'image_id': v['image_id']} for k,v in entries.items()]})
        elif path == '/api/health':
            self.send(200, {'ok': True, 'model_loaded': engine is not None, 'n_cases': len(entries)})
        else:
            self.send(404, {'error': 'Not found'})

    def do_POST(self):
        global engine
        if not self.authorized():
            return self.send(403, {'error': 'Forbidden'})
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length < 17_000_000:
            return self.send(413, {'error': 'Request too large'})
        try:
            body = json.loads(self.rfile.read(length))
            path = urlparse(self.path).path
            if path == '/api/preview':
                if body.get('image_b64') and body.get('box') is None:
                    with lock:
                        if engine is None:
                            engine = Engine()
                        body = engine.ground(body)
                result = preview(body)
            elif path == '/api/run':
                with lock:
                    if engine is None:
                        engine = Engine()
                    if body.get('image_b64') and body.get('box') is None:
                        body = engine.ground(body)
                    result = engine.run(body)
            elif path == '/api/benchmark':
                with lock:
                    if engine is None:
                        engine = Engine()
                    if body.get('image_b64') and body.get('box') is None:
                        body = engine.ground(body)
                    result = engine.benchmark(body)
            else:
                return self.send(404, {'error': 'Not found'})
            self.send(200, result)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.send(400, {'error': str(e)})


if __name__ == '__main__':
    if os.environ.get('DEMO_SMOKE_QID'):
        engine = Engine()
        test = engine.run({'question_id': os.environ['DEMO_SMOKE_QID'], 'condition': 'blur'})
        if len(test['rows']) != 4 or not all('answer' in row for row in test['rows']):
            raise RuntimeError('Smoke comparison incomplete')
        print('DEMO_SMOKE_OK', test['question_id'], test['visual_tokens'], test['total_s'], flush=True)
    port = int(os.environ.get('DEMO_PORT', '7860'))
    print('DEMO_READY', port, flush=True)
    ThreadingHTTPServer((os.environ.get('DEMO_HOST','127.0.0.1'), port), Handler).serve_forever()
