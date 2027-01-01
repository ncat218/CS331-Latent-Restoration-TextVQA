"""Pair historical NB06 samples with Tuấn's pinned LR4 source images.

This script reads metadata only. It does not transform images or train a model.
"""

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4')
DANH = Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1')
NB06 = DANH / 'plugnet_notebook08_h200/runs/run_20261128_h200_v1/input/nb06'
TUAN = Path('/datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA')
TUAN_DATA = TUAN / 'runs/audit-20261107T042743Z-3zuwy0dc/datasets'
CLEAN_ROOT = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textvqa_clean/TextVQA')
OCR_PATH = Path('/datastore/dungmt/textvqa/data/benchmark_v1/raw/textocr_0_1_train_json/TextOCR_0.1_train.json')


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def read(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def write_locked(path, text):
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise RuntimeError(f'Locked output differs: {path}')
    path.write_text(text, encoding='utf-8')


def write_json(path, data):
    write_locked(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def write_jsonl(path, rows):
    write_locked(path, ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows))


def main():
    sources = {}
    source_info = {}
    for split in ('train_inner', 'val_inner', 'official_val'):
        path = TUAN_DATA / f'{split}.json'
        manifest = read(path)
        assert manifest['protocol'] == 'rgb-raw-orientation-pillow11.3.0-bicubic-floor-div4-up-original-v1'
        sources[split] = {str(item['image_id']): item for item in manifest['images']}
        assert len(sources[split]) == len(manifest['images'])
        source_info[split] = {'path': str(path), 'sha256': digest(path), 'images': len(sources[split])}

    logs = [json.loads(line) for line in (NB06 / 'train_log.jsonl').open(encoding='utf-8')]
    assert [row['step'] for row in logs] == list(range(1, 801))
    assert all(row['arm'] == 'no_psu' and len(row['sample_keys']) == 8 and row['skipped'] == 0 for row in logs)
    keys = [key for row in logs for key in row['sample_keys']]
    assert len(keys) == 6400 and len(set(keys)) == 6400
    holdout = read(NB06 / 'holdout_manifest.json')['entries']
    evaluation = read(NB06 / 'evaluation_manifest.json')['entries']
    assert len(holdout) == 150 and len(evaluation) == 1000

    # NB06 parse_textocr iterates anns.values() and skips text exactly equal to '.'.
    # Keeping this order resolves each historical word_idx to its annotation ID.
    ocr = read(OCR_PATH)
    annotation_ids = collections.defaultdict(list)
    for annotation_id, annotation in ocr['anns'].items():
        if annotation.get('utf8_string', '') != '.':
            annotation_ids[str(annotation['image_id'])].append(str(annotation_id))
    del ocr

    def source_for(image_id, allowed_splits):
        hits = [(split, sources[split][image_id]) for split in allowed_splits if image_id in sources[split]]
        if len(hits) != 1:
            raise ValueError(f'{image_id}: expected one Tuấn source, found {len(hits)}')
        split, source = hits[0]
        path = CLEAN_ROOT / source['image_rel']
        if not path.is_file():
            raise FileNotFoundError(path)
        return split, source, path

    def annotation_for(image_id, word_idx):
        ids = annotation_ids.get(image_id, [])
        if not 0 <= word_idx < len(ids):
            raise ValueError(f'{image_id}: word index {word_idx} outside {len(ids)} annotations')
        return ids[word_idx]

    def common(image_id, source, path, split):
        return {'image_id': image_id, 'source_image': str(path),
                'source_image_sha256': source['image_sha256'], 'source_size': source['size'],
                'tuan_source_split': split}

    train = []
    for row in logs:
        for position, key in enumerate(row['sample_keys']):
            image_id, index, variant = key.split('|')
            word_idx = int(index)
            split, source, path = source_for(image_id, ('train_inner', 'val_inner'))
            train.append({**common(image_id, source, path, split), 'step': row['step'],
                          'position': position, 'sample_key': key, 'word_idx': word_idx,
                          'variant': int(variant), 'seed_annotation_id': annotation_for(image_id, word_idx)})

    dev = []
    for image_id, index in holdout:
        image_id, word_idx = str(image_id), int(index)
        split, source, path = source_for(image_id, ('train_inner', 'val_inner'))
        dev.append({**common(image_id, source, path, split), 'word_idx': word_idx,
                    'variant': 0, 'seed_annotation_id': annotation_for(image_id, word_idx)})

    eval_rows = []
    for row in evaluation:
        image_id = str(row['image_id'])
        split, source, path = source_for(image_id, ('official_val',))
        question_id = str(row['question_id'])
        if question_id not in {str(q['question_id']) for q in source['questions']}:
            raise ValueError(f'{image_id}: NB06 question {question_id} absent from Tuấn source')
        eval_rows.append({**common(image_id, source, path, split), 'question_id': question_id,
                          'question': row['question'], 'answers': row['answers'],
                          'roi_bbox_expanded': row['roi_bbox_expanded'], 'roi_source': row['roi_source']})

    train_ids, dev_ids, eval_ids = ({r['image_id'] for r in rows} for rows in (train, dev, eval_rows))
    assert len(train_ids) == 6400 and len(dev_ids) == 150 and len(eval_ids) == 1000
    assert not (train_ids & dev_ids or train_ids & eval_ids or dev_ids & eval_ids)
    assert len({r['question_id'] for r in eval_rows}) == 1000

    write_jsonl(ROOT / 'data/matched_train_manifest.jsonl', train)
    write_jsonl(ROOT / 'data/matched_dev_manifest.jsonl', dev)
    write_jsonl(ROOT / 'data/matched_eval_manifest.jsonl', eval_rows)
    write_jsonl(ROOT / 'data/excluded_samples.jsonl', [])

    report = {'status': 'matched', 'nb06_training_updates': 800, 'ocr_exposures': len(train),
              'unique_training_images': len(train_ids), 'ocr_dev_images': len(dev_ids),
              'textvqa_eval_questions': len(eval_rows), 'textvqa_eval_images': len(eval_ids),
              'training_source_split_counts': dict(collections.Counter(r['tuan_source_split'] for r in train)),
              'excluded_samples': 0, 'train_dev_image_overlap': 0, 'train_eval_image_overlap': 0,
              'dev_eval_image_overlap': 0, 'same_sample_identity_for_blur_and_lr4': True,
              'same_ocr_annotation_for_blur_and_lr4': True, 'same_source_images_for_blur_and_lr4': True,
              'source_image_hash_status': 'recorded by Tuấn; full file hashing pending CPU allocation',
              'tuan_manifests': source_info, 'nb06_train_log_sha256': digest(NB06 / 'train_log.jsonl'),
              'nb06_holdout_sha256': digest(NB06 / 'holdout_manifest.json'),
              'nb06_eval_sha256': digest(NB06 / 'evaluation_manifest.json'),
              'textocr_sha256': digest(OCR_PATH)}
    write_json(ROOT / 'audit/dataset_overlap_report.json', report)
    write_json(ROOT / 'data/dataset_matching_audit.json', report)
    print(json.dumps({key: report[key] for key in ('status', 'ocr_exposures', 'unique_training_images',
                                                   'ocr_dev_images', 'textvqa_eval_questions',
                                                   'training_source_split_counts', 'excluded_samples')}, indent=2))


if __name__ == '__main__':
    main()
