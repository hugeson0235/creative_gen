"""Rank native PhotoQuilt crops with a pinned local vision model."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.contextual import FAMILIES_V3, FEATURES_V3
from pokemon_mosaic.core import file_sha256
from pokemon_mosaic.data_v2 import FAMILIES as APPROVED_ASSET_FAMILIES
from pokemon_mosaic.data_v3 import _local

REVIEW_SCRIPT = ROOT / 'runs/photoquilt-retune'
MODEL = 'openai/clip-vit-large-patch14'
REVISION = '32bd64288804d66eefd0ccbe215aa642df71cc41'
MODEL_SHA256 = 'a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb'
STAGES = ('parent', 'sample', 'repeat')
GRID = 16
NATIVE_SIZE = 512
CLIP_SIZE = 224
BATCH_SIZE = 8
TEXTURE_FLOOR = .055
FLAT_BORDER_PENALTY = .045


def read(path):
    return json.loads(Path(path).read_bytes())


def _ordered(score, **fields):
    rows = [{'index': i, 'score': round(float(value), 6),
             **{key: round(float(column[i]), 6) for key, column in fields.items()}}
            for i, value in enumerate(score)]
    return sorted(rows, key=lambda row: (-row['score'], row['index']))


def border_texture(image):
    pixels = np.asarray(image.resize((96, 96), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    edges = (np.abs(pixels[1:, 1:] - pixels[1:, :-1])
             + np.abs(pixels[1:, 1:] - pixels[:-1, 1:])).mean(axis=2)
    band = 12
    border = np.concatenate((edges[:band].ravel(), edges[-band:].ravel(),
                             edges[band:-band, :band].ravel(), edges[band:-band, -band:].ravel()))
    return np.quantile(border, .65)


def rank_identity(image_scores, text_scores, target, texture):
    """Rank the expected species by absolute match and its margins over the other stages."""
    adjacent = [index for index in range(image_scores.shape[1]) if index != target]
    image_match, text_match = image_scores[:, target], text_scores[:, target]
    image_margin = image_match - image_scores[:, adjacent].max(axis=1)
    text_margin = text_match - text_scores[:, adjacent].max(axis=1)
    flat_penalty = FLAT_BORDER_PENALTY * np.maximum(0, 1 - texture / TEXTURE_FLOOR)
    score = .35 * image_match + .35 * image_margin + .15 * text_match + .15 * text_margin - flat_penalty
    return _ordered(score, image_cosine=image_match, image_margin=image_margin,
                    text_cosine=text_match, text_margin=text_margin, border_texture=texture,
                    flat_border_penalty=flat_penalty)


def rank_repeat(crops, target, cosine):
    """Rank similarity to the actual outer target by layout and vision features."""
    def layout(image):
        return np.asarray(image.resize((24, 24), Image.Resampling.BILINEAR), dtype=np.float32) / 255

    canonical = layout(target)
    error = np.array([np.mean(np.abs(layout(crop) - canonical)) for crop in crops])
    score = .70 * (1 - error) + .30 * cosine
    return _ordered(score, rgb_mae=error, canonical_cosine=cosine)


def evolution_line(run, family):
    line = run.get('gen1_line', FAMILIES_V3.get(family))
    if (not isinstance(line, (list, tuple)) or len(line) not in (2, 3) or line[-1] != family
            or any(not isinstance(stage, str) or not stage for stage in line)
            or len(set(line)) != len(line)):
        raise ValueError(f'Invalid evolution path for {family}')
    return line


def stage_for(run):
    if 'root_species' in run:
        stage, family = 'repeat', run['root_species']
    elif 'parent_species' in run:
        stage, family = 'sample', run['parent_species']
    else:
        stage, family = 'parent', run['species']
    line = evolution_line(run, family)
    relations = {'parent': (line[-1], line[-2]), 'repeat': (line[0], line[-1])}
    if len(line) == 3:
        relations['sample'] = (line[1], line[0])
    if (run['species'], run['tile_species']) != relations.get(stage) or run['tile_size'] != NATIVE_SIZE:
        raise ValueError(f'Render does not match the expected {family} {stage} review')
    return stage, family


def _verified_image(path, checksum, mode, size=None):
    with Path(path).open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != checksum:
            raise ValueError(f'Image does not match its recorded digest: {path}')
        stream.seek(0)
        with Image.open(stream) as image:
            if image.format != 'PNG' or image.mode != mode or (size is not None and image.size != size):
                raise ValueError(f'Invalid rendered or source image: {path}')
            image.load()
            return image.copy()


class ClipReviewer:
    def __init__(self, corpus, threads, *, device='cpu', descriptions=None):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, CLIPImageProcessor, CLIPTextModelWithProjection, CLIPVisionModelWithProjection

        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        checkpoint = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
        if file_sha256(checkpoint / 'model.safetensors') != MODEL_SHA256:
            raise ValueError('Local CLIP checkpoint differs from the pinned visual reviewer')
        options = {'local_files_only': True, 'use_safetensors': True}
        self.device = device
        self.descriptions = descriptions or {}
        self.vision = CLIPVisionModelWithProjection.from_pretrained(checkpoint, **options).to(device).eval()
        self.text = CLIPTextModelWithProjection.from_pretrained(checkpoint, **options).to('cpu').eval()
        self.processor = CLIPImageProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.torch = torch
        self.corpus = corpus
        provenance = corpus / 'provenance.json'
        self.provenance_sha256 = file_sha256(provenance)
        self.sources = read(provenance)['source_records']
        self.references = {}
        self.text_features = {}

    def _normalize(self, features):
        return self.torch.nn.functional.normalize(features, dim=-1)

    def embed(self, images):
        features = []
        with self.torch.inference_mode():
            for start in range(0, len(images), BATCH_SIZE):
                batch = self.processor(images=images[start:start + BATCH_SIZE], return_tensors='pt').to(self.device)
                features.append(self._normalize(self.vision(**batch).image_embeds).cpu().numpy())
        return np.concatenate(features, axis=0)

    def reference(self, name):
        if name not in self.references:
            assets = [row for row in self.sources if row['species'] == name]
            families = {row['source_family'] for row in assets}
            if len(assets) != len(families) or not families or not families <= set(APPROVED_ASSET_FAMILIES):
                raise ValueError(f'Invalid artwork reference coverage for {name}')
            records, images = [], []
            for row in assets:
                source = _local(self.corpus, row['source_file'])
                if file_sha256(source) != row['source_sha256']:
                    raise ValueError(f'Artwork source differs from the corpus: {source}')
                alpha = _verified_image(_local(self.corpus, row['normalized_alpha_file']),
                                        row['normalized_alpha_sha256'], 'RGBA', (NATIVE_SIZE, NATIVE_SIZE))
                canvas = Image.new('RGB', alpha.size, (140, 140, 140))
                canvas.paste(alpha, mask=alpha.getchannel('A'))
                images.append(canvas)
                records.append({key: row[key] for key in (
                    'source_family', 'source_url', 'source_sha256', 'normalized_alpha_sha256',
                )})
            self.references[name] = (self.embed(images).mean(axis=0), records)
        return self.references[name]

    def text_feature(self, name):
        if name not in self.text_features:
            description = FEATURES_V3.get(name, self.descriptions.get(name, ''))
            prompt = f'A full body illustration of {name}, the Pokémon. {description}'
            if name in FEATURES_V3:
                prompt = f'A full body illustration of {name}, the Pokémon, {description}.'
            inputs = self.tokenizer([prompt], return_tensors='pt')
            with self.torch.inference_mode():
                features = self._normalize(self.text(**inputs).text_embeds).numpy()
            self.text_features[name] = features[0]
        return self.text_features[name]

    def rank(self, run, stage, family, record, crops):
        if stage == 'repeat':
            outer_path = record.parent.parent / family / 'run.json'
            outer_raw = outer_path.read_bytes()
            outer = json.loads(outer_raw)
            if stage_for(outer) != ('parent', family) or outer['adapter'] != run['adapter']:
                raise ValueError('Repeat target does not belong to its canonical outer render')
            canonical = _verified_image(outer['target'], outer['target_sha256'], 'RGB')
            cosine = self.embed(crops) @ self.embed([canonical])[0]
            return rank_repeat(crops, canonical, cosine), {
                'canonical_run_sha256': hashlib.sha256(outer_raw).hexdigest(),
                'canonical_target_sha256': outer['target_sha256'],
                'metric_weights': {'layout': .70, 'clip_image': .30},
            }
        chain = evolution_line(run, family)
        references = {name: self.reference(name) for name in chain}
        embeddings = self.embed(crops)
        image_scores = embeddings @ np.stack([references[name][0] for name in chain]).T
        text_scores = embeddings @ np.stack([self.text_feature(name) for name in chain]).T
        texture = np.array([border_texture(crop) for crop in crops])
        return rank_identity(image_scores, text_scores, chain.index(run['tile_species']), texture), {
            'artwork_references': {name: entries[1] for name, entries in references.items()},
            'metric_weights': {'image_cosine': .35, 'image_margin': .35, 'text_cosine': .15, 'text_margin': .15},
            'flat_border_penalty': {'texture_floor': TEXTURE_FLOOR, 'maximum': FLAT_BORDER_PENALTY},
        }


def _existing_review(selection, record, record_sha, run, stage):
    selected = read(selection)
    expected = {
        'run': str(record), 'run_sha256': record_sha, 'mosaic_sha256': run['mosaic_sha256'],
        'target_sha256': run['target_sha256'], 'adapter_sha256': run['adapter']['sha256'],
    }
    if any(selected.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Existing review belongs to a different render: {selection}')
    crop = selection.parent / selected[f'{stage}_crop']
    if file_sha256(crop) != selected[f'{stage}_crop_sha256']:
        raise ValueError(f'Existing reviewed crop differs from its receipt: {crop}')
    return selection


def _publish_review(bind, write_json, run, record, mosaic, coord, stage, folder, observation, limitations):
    # Use the native binder in staging so a retry can recover between the two
    # final links and an existing review can never be overwritten.
    with TemporaryDirectory(dir=folder, prefix='.review-') as temporary:
        temporary = Path(temporary)
        receipt = bind(run, record, mosaic, *coord, stage, temporary, observation, limitations)
        selected = read(receipt)
        staged_crop = Path(selected[f'{stage}_crop'])
        crop = folder / staged_crop.name
        try:
            os.link(staged_crop, crop)
        except FileExistsError:
            if file_sha256(crop) != selected[f'{stage}_crop_sha256']:
                raise
        selected[f'{stage}_crop'] = str(crop)
        write_json(receipt, selected)
        final_receipt = folder / receipt.name
        os.link(receipt, final_receipt)
        return final_receipt


def review_record(record, review_root, load_reviewer, *, request=None):
    sys.path.insert(0, str(REVIEW_SCRIPT))
    from review import bind, tile
    from supervise import write_json

    raw = record.read_bytes()
    record_sha = hashlib.sha256(raw).hexdigest()
    run = json.loads(raw)
    stage, family = stage_for(run)
    if request is not None:
        requested = read(request)
        fields = ('species', 'tile_species', 'mosaic', 'mosaic_sha256', 'target_sha256')
        if (request.name != f'request-{stage}.json' or request.parent.name != family
                or requested['family'] != family or requested['run_sha256'] != record_sha
                or Path(requested['record']).resolve() != record
                or requested['adapter_sha256'] != run['adapter']['sha256']
                or any(requested[key] != run[key] for key in fields)):
            raise ValueError(f'Review request does not match its native run: {request}')
    folder = review_root / family
    folder.mkdir(parents=True, exist_ok=True)
    selection = folder / f'selected-{stage}.json'
    with (folder / 'automatic-review.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if selection.exists():
            return _existing_review(selection, record, record_sha, run, stage)
        extent = GRID * NATIVE_SIZE
        mosaic = _verified_image(run['mosaic'], run['mosaic_sha256'], 'RGB', (extent, extent))
        _verified_image(run['target'], run['target_sha256'], 'RGB')
        crops = [tile(mosaic, row, col).resize((CLIP_SIZE, CLIP_SIZE), Image.Resampling.BICUBIC)
                 for row in range(GRID) for col in range(GRID)]
        reviewer = load_reviewer()
        ranked, evidence = reviewer.rank(run, stage, family, record, crops)
        for item in ranked:
            item['tile'] = list(divmod(item.pop('index'), GRID))
        best = ranked[0]
        if file_sha256(record) != record_sha:
            raise ValueError(f'Run changed during automatic review: {record}')
        ranking = folder / stage / 'automatic-ranking.json'
        write_json(ranking, {
            'method': f'{reviewer.device}-clip-photoquilt-v2', 'clip_model': MODEL, 'clip_revision': REVISION,
            'clip_checkpoint_sha256': MODEL_SHA256, 'run_sha256': record_sha,
            'mosaic_sha256': run['mosaic_sha256'], 'render_target_sha256': run['target_sha256'],
            'corpus_provenance_sha256': reviewer.provenance_sha256,
            'expected_species': run['tile_species'], 'compared_chain': evolution_line(run, family),
            **evidence, 'ranked_tiles': ranked,
        })
        metric_summary = ', '.join(f'{key}={value:.6f}' for key, value in best.items() if key != 'tile')
        observation = (f'Automatic CLIP ranking among all {GRID ** 2} tiles for '
                       f'{run["tile_species"]}, at row {best["tile"][0]}, column {best["tile"][1]}. '
                       f'{metric_summary}. Ranking SHA-256 {file_sha256(ranking)}.')
        limitations = ('Automated visual similarity can miss anatomical errors, framing and background artifacts. '
                       'The native crop is bound to the rendered mosaic and the ranking uses resized visual inputs.')
        if selection.exists():
            return _existing_review(selection, record, record_sha, run, stage)
        try:
            return _publish_review(bind, write_json, run, record, mosaic, best['tile'], stage, folder,
                                   observation, limitations)
        except FileExistsError:
            if not selection.exists():
                raise
            return _existing_review(selection, record, record_sha, run, stage)


def watch(work, load_reviewer, *, once, poll_interval):
    review_root = work / 'reviews'
    state_path = work / 'state.json'
    seen = set()
    while True:
        for request in sorted(review_root.glob('*/request-*.json')):
            if request.stem.removeprefix('request-') not in STAGES:
                continue
            fingerprint = file_sha256(request)
            if (request, fingerprint) in seen:
                continue
            record = Path(read(request)['record']).resolve()
            selection = review_record(record, review_root, load_reviewer, request=request)
            print(selection, flush=True)
            seen.add((request, fingerprint))
        if once:
            return
        if state_path.exists():
            state = read(state_path)
            if state['status'] == 'complete':
                return
            if state['status'] in {'failed', 'blocked'}:
                raise RuntimeError(f'Native queue stopped: {state.get("error", state["status"])}')
        time.sleep(poll_interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--record', type=Path)
    scope.add_argument('--work-root', type=Path)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--review-root', type=Path, help='Independent destination for a direct record review')
    parser.add_argument('--once', action='store_true', help='Process current requests and exit')
    parser.add_argument('--poll-interval', type=float, default=4)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if (args.record is not None) != (args.review_root is not None) or (args.once and args.work_root is None):
        parser.error('Use --review-root with --record and --once with --work-root')
    if args.threads < 1 or args.poll_interval <= 0:
        parser.error('Use positive --threads and --poll-interval values')
    reviewer = None

    def load_reviewer():
        nonlocal reviewer
        if reviewer is None:
            reviewer = ClipReviewer(args.corpus.resolve(), args.threads)
        return reviewer

    if args.record is not None:
        print(review_record(args.record.resolve(), args.review_root.resolve(), load_reviewer), flush=True)
    else:
        watch(args.work_root.resolve(), load_reviewer, once=args.once, poll_interval=args.poll_interval)


if __name__ == '__main__':
    main()
