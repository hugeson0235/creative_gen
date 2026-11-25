"""Versioned generation, verification, staging, figures and research bundles.

python -m pokemon_mosaic.release generate --recipe recipes/gallery-v2.json
Generation is sequential unless --parallel-methods is explicitly requested after
GPU profiling. Parallel mode prewarms targets, then runs at most one job per method.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import zipfile

from .core import MODEL_ID, MODEL_REVISION, MosaicConfig, atomic_json, file_sha256, stable_seed
from .evolution import predecessor_path
from .prompts import validate_prompt_plan

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS = {'bootstrap', 'guided'}
SOURCE_KEYS = ('adapter', 'catalog', 'training_record', 'dataset_metadata', 'dataset_provenance')
OPTIONAL_SOURCE_KEYS = ('initial_adapter', 'initial_training_record')
OUTPUT_KEYS = ('output_root', 'report_root', 'figure', 'site_output')
BUNDLE_SOURCES = (
    'README.md','CITATIONS.md','docs/RESULTS.md','pyproject.toml','requirements.txt',
    'docs/DATA-v2.md',
    'requirements.lock','requirements-dev.txt','scripts/setup.sh',
    'scripts/generate_gallery.py','scripts/verify_gallery.py','scripts/browser_check.py',
    'scripts/package_research.py','scripts/plot_gallery.py',
    'scripts/assess_panels.py','scripts/sample_checkpoints.py','recipes/checkpoint-panel-v2.json',
    'pokemon_mosaic/__init__.py','pokemon_mosaic/core.py','pokemon_mosaic/data.py',
    'pokemon_mosaic/evolution.py','pokemon_mosaic/train.py','pokemon_mosaic/diffusion.py',
    'pokemon_mosaic/generate.py','pokemon_mosaic/export.py','pokemon_mosaic/gallery.py',
    'pokemon_mosaic/prompts.py','pokemon_mosaic/release.py','pokemon_mosaic/data_v2.py',
    'web/package.json','web/dist/index.html','web/dist/styles.css','web/dist/app.js',
    'web/dist/viewer.js','web/tests/viewer.test.mjs','tests/__init__.py',
    'tests/test_core.py','tests/test_data.py','tests/test_evolution.py',
    'tests/test_training_config.py','tests/test_training_continuation.py',
    'tests/test_diffusion_math.py','tests/test_generation.py','tests/test_prompt_profiles.py',
    'tests/test_gallery.py','tests/test_gallery_integrity.py','tests/test_research_tools.py',
    'tests/test_browser_check.py','tests/test_release.py',
    'tests/test_data_v2.py','tests/test_checkpoint_samples.py',
)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _source_keys(data):
    return SOURCE_KEYS + tuple(key for key in OPTIONAL_SOURCE_KEYS if key in data or key+'_sha256' in data)


def _path(root, relative, *, exists=False):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or '..' in Path(relative).parts or relative == '.':
        raise ValueError(f'Expected a project-relative path: {relative}')
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'Path escapes project: {relative}')
    current = root
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Symlink source/output path is not allowed: {relative}')
    if exists and not path.is_file():
        raise FileNotFoundError(f'Missing release source: {relative}')
    return path


@dataclass(frozen=True)
class Release:
    root: Path
    recipe_path: Path
    data: dict
    sha256: str
    catalog: dict

    def path(self, key):
        return _path(self.root, self.data[key])

    def config(self, method):
        if method not in self.data['methods']:
            raise ValueError(f'Method absent from release: {method}')
        config = MosaicConfig(**self.data['config'], method=method)
        config.validate()
        return config

    def pairs(self, species=None, methods=None):
        selected = []
        for values, key in ((species, 'species'), (methods, 'methods')):
            values = self.data[key] if values is None else values
            if not values or len(values) != len(set(values)) or set(values) - set(self.data[key]):
                raise ValueError(f'Invalid {key} release filter')
            selected.append(values)
        return [(name, method) for name in selected[0] for method in selected[1]]

    def run_path(self, species, method):
        if (species, method) not in self.pairs():
            raise ValueError('Run is not declared by release')
        return self.path('output_root') / species / method


def load_release(path, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError('Recipe path must be inside project') from error
    path = _path(root, relative, exists=True)
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get('schema_version') != 2:
        raise ValueError('Expected a schema_version 2 release recipe')
    if not isinstance(data.get('name'), str) or not re.fullmatch(r'[a-z0-9-]+', data['name']):
        raise ValueError('Release name must be a safe nonempty slug')
    for key in ('species', 'methods'):
        values = data.get(key)
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or not re.fullmatch(r'[a-z0-9-]+', v) for v in values) or len(values) != len(set(values)):
            raise ValueError(f'Release {key} must be unique nonempty names')
    if set(data['methods']) - METHODS:
        raise ValueError('Unsupported release method')
    for key in _source_keys(data):
        source = _path(root, data.get(key), exists=True)
        expected = data.get(key + '_sha256')
        if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected) or file_sha256(source) != expected:
            raise ValueError(f'Release source hash mismatch: {key}')
    evidence=data.get('evidence_files',{})
    if not isinstance(evidence,dict):
        raise ValueError('evidence_files must map explicit metadata paths to SHA256 values')
    for relative,digest in evidence.items():
        source=_path(root,relative,exists=True)
        if source.suffix not in {'.json','.jsonl','.csv','.md','.txt'} or file_sha256(source)!=digest:
            raise ValueError(f'Release evidence metadata hash/type mismatch: {relative}')
    for key in OUTPUT_KEYS:
        _path(root, data.get(key))
    if data.get('browser_report'):
        _path(root, data['browser_report'])
    if 'method' in data.get('config', {}):
        raise ValueError('Common release config must not include method')
    try:
        for method in data['methods']:
            MosaicConfig(**data['config'], method=method).validate()
    except (TypeError, KeyError) as error:
        raise ValueError(f'Invalid release config: {error}') from error
    catalog = json.loads((root/data['catalog']).read_text())
    training = json.loads((root/data['training_record']).read_text())
    if training.get('status') != 'complete' or training.get('completed_steps', 0) <= 0:
        raise ValueError('Release training record is not complete')
    if training.get('completed_steps') != training.get('config', {}).get('steps'):
        raise ValueError('Release training steps do not match its completed configuration')
    rank=training.get('config',{}).get('rank')
    if training.get('model')!=MODEL_ID or training.get('revision')!=MODEL_REVISION:
        raise ValueError('Selected training model/revision does not match the approved checkpoint')
    if type(rank) is not int or rank<=0:
        raise ValueError('Selected training rank must be a positive integer')
    for field, key in [('adapter_sha256','adapter'), ('dataset_metadata_sha256','dataset_metadata'), ('dataset_provenance_sha256','dataset_provenance')]:
        if training.get(field) != data[key + '_sha256']:
            raise ValueError(f'Release training evidence does not match {key}')
    initialization=training.get('initialization')
    if data.get('initial_training_record') or data.get('initial_adapter') or initialization is not None:
        if not data.get('initial_training_record') or not data.get('initial_adapter') or not isinstance(initialization,dict):
            raise ValueError('Recorded initialization requires both actual parent sources')
        initial=json.loads((root/data['initial_training_record']).read_text())
        if initial.get('status')!='complete' or not initial.get('identity') or initial.get('adapter_sha256')!=data['initial_adapter_sha256']:
            raise ValueError('Initial training record does not match the warm-start adapter')
        expected_initialization={'adapter_sha256':data['initial_adapter_sha256'],
            'training_identity':initial['identity'],'model':MODEL_ID,'revision':MODEL_REVISION,
            'rank':rank,'completed_steps':initial.get('completed_steps')}
        if (initial.get('model')!=MODEL_ID or initial.get('revision')!=MODEL_REVISION
            or initial.get('config',{}).get('rank')!=rank
            or any(initialization.get(key)!=value for key,value in expected_initialization.items())):
            raise ValueError('Selected initialization does not match the actual parent training identity/model/rank')
    prompts = data.get('prompts')
    if not isinstance(prompts, dict) or set(prompts) != set(data['species']):
        raise ValueError('Release prompts must cover exactly its root species')
    for species in data['species']:
        validate_prompt_plan(prompts[species], predecessor_path(catalog, species))
    return Release(root, path, data, canonical_sha256(data), catalog)


def _current(release):
    fresh = load_release(release.recipe_path, root=release.root)
    if fresh.sha256 != release.sha256:
        raise ValueError('Release recipe changed while action was running')
    return fresh


def expected_tree(release, species, method):
    """Predict the deterministic sparse tree without loading a generative model."""
    from .generate import select_expansions
    config = release.config(method)
    entries = {entry['name']: entry for entry in release.catalog['species']}
    predecessor_path(release.catalog, species)
    queue = [('root', species, None, None)]
    tree, created = {}, 1
    while queue:
        node_id, name, parent, parent_tile = queue.pop(0)
        predecessor = entries[name].get('predecessor')
        grid = (config.grid if parent is None else (config.child_grid or config.grid)) if predecessor else 1
        row = {'species': name, 'parent_id': parent, 'parent_tile': parent_tile,
               'grid': grid, 'tiles': grid*grid if predecessor else 0, 'selected_tiles': []}
        if predecessor and entries[predecessor].get('predecessor'):
            candidates = set(select_expansions(grid, config.expansion_fraction, config.seed, node_id))
            for y in range(grid):
                for x in range(grid):
                    if (y,x) in candidates and created < config.max_nodes:
                        row['selected_tiles'].append([y,x])
                        queue.append((f'{node_id}-{y}-{x}', predecessor, node_id, [y,x]))
                        created += 1
        tree[node_id] = row
    return tree


def _identity(release, species, method):
    from .generate import generation_recipe
    recipe, digest = generation_recipe(release.config(method), species, release.catalog,
        release.data['adapter_sha256'], prompt_plan=release.data['prompts'][species], release_sha256=release.sha256)
    return {'run_hash': digest, **recipe}


def _verify_run(release, species, method):
    from scripts.verify_gallery import verify_run
    return verify_run(release.run_path(species, method), species, method, release.catalog,
        release.path('adapter'), release.config(method), prompt_plan=release.data['prompts'][species], release_sha256=release.sha256)


def _assert_tree(release,species,method,manifest):
    tree=expected_tree(release,species,method)
    if set(manifest['nodes'])!=set(tree):
        raise ValueError('Generated node coverage differs from expected sparse release tree')
    for node_id,expected in tree.items():
        node=manifest['nodes'][node_id]
        if any(node[key]!=expected[key] for key in ('species','parent_id','parent_tile','grid','selected_tiles')) or len(node['tiles'])!=expected['tiles']:
            raise ValueError('Generated node differs from expected sparse release tree')


def completed_run(release, species, method):
    """Reject stale identities; return None only when same-recipe assets need repair."""
    directory = release.run_path(species, method)
    if not directory.exists():
        return None
    run_path = directory/'run.json'
    if not run_path.is_file():
        if any(directory.iterdir()):
            raise ValueError(f'Existing output lacks a provable run recipe identity: {directory}')
        return None
    if json.loads(run_path.read_text()) != _identity(release, species, method):
        raise ValueError(f'Existing output has a different release recipe identity: {directory}')
    manifest_path = directory/'manifest.json'
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return None
    from scripts.verify_gallery import validate_run_identity
    validate_run_identity(directory, species, method, release.catalog, release.path('adapter'),
        release.config(method), prompt_plan=release.data['prompts'][species], release_sha256=release.sha256)
    if manifest.get('complete') is not True:
        return None
    try:
        result=_verify_run(release, species, method)['manifest']
        _assert_tree(release,species,method,result)
        return result
    except (ValueError, OSError, KeyError, RuntimeError, EOFError):
        return None


def _prompt_file(release, species):
    path = release.path('report_root')/'resolved-prompts'/f'{species}.json'
    if path.is_file() and json.loads(path.read_text()) != release.data['prompts'][species]:
        raise ValueError('Resolved prompt evidence belongs to a different release recipe')
    atomic_json(path, release.data['prompts'][species])
    return path


def generation_command(release, species, method):
    config = release.config(method)
    command = [sys.executable, '-m', 'pokemon_mosaic.generate', '--species', species,
        '--method', method, '--adapter', str(release.path('adapter')), '--catalog', str(release.path('catalog')),
        '--output', str(release.run_path(species, method)), '--prompt-plan', str(_prompt_file(release,species)),
        '--release-sha256', release.sha256, '--target-cache', str(release.path('output_root')/'.target-cache')]
    for key in ('seed','grid','child_grid','steps','tile_size','strength','guidance','expansion_fraction','max_nodes','guidance_weight','guidance_steps'):
        value = getattr(config,key)
        if value is not None:
            command.extend(['--'+key.replace('_','-'), str(value)])
    return command


def _run_process(release, command, label, *, cancel=None):
    logs = release.path('report_root'); logs.mkdir(parents=True,exist_ok=True)
    with (logs/f'{label}.log').open('a',buffering=1) as log:
        process = subprocess.Popen(command,cwd=release.root,stdout=log,stderr=subprocess.STDOUT)
        started, heartbeat = time.monotonic(), time.monotonic()
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError('Parallel release lane cancelled')
                try:
                    code = process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic()-heartbeat >= 15:
                        print(f'PROGRESS {label} {time.monotonic()-started:.0f}s',flush=True)
                        heartbeat = time.monotonic()
            if code:
                raise RuntimeError(f'{label} exited {code}; see {logs/f"{label}.log"}')
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
            raise


def generate_release(release, *, species=None, methods=None, parallel_methods=False):
    release = _current(release)
    pairs = release.pairs(species,methods)
    # Identity disagreements are checked for every requested run before any GPU job.
    initial = {pair:completed_run(release,*pair) for pair in pairs}
    pending = [pair for pair in pairs if initial[pair] is None]
    cancel = threading.Event()
    def run_pair(pair):
        _current(release)
        name, method = pair
        print(f'START/RESUME {name}/{method}',flush=True)
        _run_process(release,generation_command(release,name,method),f'{name}-{method}',cancel=cancel)
        manifest = completed_run(release,name,method)
        if manifest is None:
            raise ValueError(f'Generator exited without verified complete artifacts: {name}/{method}')
        print(f'COMPLETE {name}/{method}',flush=True)
        return manifest
    if parallel_methods and pending:
        names = list(dict.fromkeys(pair[0] for pair in pending))
        command = [sys.executable,'-m','pokemon_mosaic.release','_targets','--recipe',str(release.recipe_path),'--species',*names]
        _run_process(release,command,'target-prewarm',cancel=cancel)
        # One sequential lane per unique method; at most one guided process exists.
        def lane(method):
            return [(pair,run_pair(pair)) for pair in pending if pair[1]==method]
        with ThreadPoolExecutor(max_workers=min(2,len(release.data['methods']))) as executor:
            futures = [executor.submit(lane,method) for method in release.data['methods'] if any(p[1]==method for p in pending)]
            try:
                for future in as_completed(futures):
                    initial.update(future.result())
            except BaseException:
                cancel.set()
                raise
    else:
        for pair in pending:
            initial[pair] = run_pair(pair)
    return [{'species':name,'method':method,'run_hash':initial[(name,method)]['run_hash'],
             'metrics':initial[(name,method)]['metrics']} for name,method in pairs]


def _prewarm_targets(release,species=None):
    """Internal subprocess action: load one model and cache roots sequentially."""
    from .diffusion import DiffusionBackend
    from .generate import _cached_target
    release = _current(release)
    names = list(dict.fromkeys(name for name,_ in release.pairs(species)))
    config = release.config(release.data['methods'][0])
    backend = None
    for name in names:
        plan = release.data['prompts'][name]
        if backend is None:
            backend = DiffusionBackend(config,release.path('adapter'),negative_prompt=plan['negative_prompt'])
        backend.negative_prompt = plan['negative_prompt']
        _cached_target(backend,config,plan['species'][name],stable_seed(config.seed,name,'target'),
            release.data['adapter_sha256'],release.path('output_root')/'.target-cache',negative_prompt=plan['negative_prompt'])
        print(f'TARGET CACHED {name}',flush=True)


def _sources(release):
    result={key:{'path':release.data[key],'sha256':release.data[key+'_sha256']} for key in _source_keys(release.data)}
    result['evidence_files']=release.data.get('evidence_files',{})
    return result


def verify_release(release, *, species=None, methods=None):
    release = _current(release)
    pairs = release.pairs(species,methods)
    results, anchors = [], {}
    for name,method in pairs:
        result = _verify_run(release,name,method)
        manifest = result['manifest']
        _assert_tree(release,name,method,manifest)
        outer = manifest['nodes'][manifest['root_id']]
        if name in anchors and anchors[name] != outer['anchor_sha256']:
            raise ValueError(f'Methods do not share the same root target: {name}')
        anchors[name] = outer['anchor_sha256']
        directory = release.run_path(name,method)
        results.append({'species':name,'method':method,'nodes':result['nodes'],'tiles':result['tiles'],
            'global_mse_64':outer['coarse_mse_64'],'global_psnr_64':outer['coarse_psnr_64'],
            'metrics':manifest['metrics'],'run_hash':manifest['run_hash'],
            'manifest_sha256':file_sha256(directory/'manifest.json'),'run_json_sha256':file_sha256(directory/'run.json')})
    complete = set(pairs)==set(release.pairs())
    report = {'schema_version':2,'passed':True,'complete_release':complete,'release_sha256':release.sha256,
        'sources':_sources(release),'recipes':results,'total_nodes':sum(r['nodes'] for r in results),
        'total_tiles':sum(r['tiles'] for r in results)}
    name = 'verification.json' if complete else f'verification-subset-{canonical_sha256(pairs)[:12]}.json'
    atomic_json(release.path('report_root')/name,report)
    return report


def validate_verification(release):
    release = _current(release)
    report = json.loads((release.path('report_root')/'verification.json').read_text())
    rows = report.get('recipes',[])
    if (report.get('passed') is not True or report.get('complete_release') is not True
        or report.get('release_sha256') != release.sha256 or report.get('sources') != _sources(release)
        or len(rows) != len(release.pairs()) or {(r['species'],r['method']) for r in rows} != set(release.pairs())):
        raise ValueError('Verification evidence is stale or does not cover this complete release')
    for row in rows:
        directory = release.run_path(row['species'],row['method'])
        for filename,key in [('manifest.json','manifest_sha256'),('run.json','run_json_sha256')]:
            if file_sha256(directory/filename) != row.get(key):
                raise ValueError(f'Verification evidence hash is stale: {directory/filename}')
        if json.loads((directory/'run.json').read_text()) != _identity(release,row['species'],row['method']):
            raise ValueError('Verified run recipe identity differs from current release')
    return report


def stage_release(release):
    from .gallery import stage_gallery
    verify_release(release)
    catalog = dict(release.catalog,release_sha256=release.sha256,release_name=release.data['name'])
    return stage_gallery(catalog,[release.run_path(*pair) for pair in release.pairs()],release.path('site_output'),optimize=True)


def _comparison_sources(release):
    validate_verification(release)
    sources, images = [], {}
    for name,method in release.pairs():
        directory = release.run_path(name,method)
        manifest = json.loads((directory/'manifest.json').read_text())
        outer = manifest['nodes'][manifest['root_id']]
        source = {'species':name,'method':method,'run_hash':manifest['run_hash'],
            'manifest_sha256':file_sha256(directory/'manifest.json'),'run_json_sha256':file_sha256(directory/'run.json'),
            'anchor_sha256':outer['anchor_sha256']}
        for kind in ('target','preview'):
            path = _path(release.root,(directory/outer[kind]).relative_to(release.root).as_posix(),exists=True)
            raw = path.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
            if outer['asset_sha256'].get(path.name) != digest:
                raise ValueError(f'Figure source image hash differs from recorded evidence: {path}')
            relative = path.relative_to(release.root).as_posix()
            source[kind] = {'path':relative,'sha256':digest}; images[relative]=raw
        sources.append(source)
    return sources,images


def figure_release(release, *, panel_size=320):
    from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps
    release = _current(release)
    if not 128 <= panel_size <= 1024 or set(release.data['methods']) != METHODS:
        raise ValueError('Comparison figure needs both methods and panel_size between 128 and 1024')
    sources, images = _comparison_sources(release)
    by_pair = {(row['species'],row['method']):row for row in sources}
    margin, row_label, header = 16, 120, 52
    width = row_label+3*panel_size+4*margin
    height = header+len(release.data['species'])*panel_size+(len(release.data['species'])+1)*margin
    canvas = Image.new('RGB',(width,height),'white'); draw=ImageDraw.Draw(canvas); font=ImageFont.load_default(size=18)
    for col,title in enumerate(('Generated target','Bootstrap','Guided')):
        draw.text((row_label+margin+col*(panel_size+margin)+panel_size//2,header//2),title,fill='black',font=font,anchor='mm')
    for row,name in enumerate(release.data['species']):
        bootstrap,guided = by_pair[(name,'bootstrap')],by_pair[(name,'guided')]
        with Image.open(io.BytesIO(images[bootstrap['target']['path']])) as a, Image.open(io.BytesIO(images[guided['target']['path']])) as b:
            if a.size != b.size or ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox():
                raise ValueError(f'Figure methods have different decoded targets: {name}')
        y=header+margin+row*(panel_size+margin)
        draw.text((margin,y+panel_size//2),name.title(),fill='black',font=font,anchor='lm')
        for col,relative in enumerate((bootstrap['target']['path'],bootstrap['preview']['path'],guided['preview']['path'])):
            with Image.open(io.BytesIO(images[relative])) as image:
                thumb=ImageOps.pad(image.convert('RGB'),(panel_size,panel_size),method=Image.Resampling.LANCZOS,color='white')
            canvas.paste(thumb,(row_label+margin+col*(panel_size+margin),y))
    path=release.path('figure'); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    try:
        canvas.save(temporary,format='JPEG',quality=95,subsampling=0)
        provenance={'schema_version':2,'release_sha256':release.sha256,'sources':sources,
            'verification_sha256':file_sha256(release.path('report_root')/'verification.json'),
            'image':{'file_name':path.name,'sha256':file_sha256(temporary)},
            'render':{'species':release.data['species'],'panel_size':panel_size,'dimensions':[width,height],
                      'columns':['generated target','bootstrap','guided']}}
        temporary.replace(path); atomic_json(path.with_suffix('.json'),provenance)
    finally:
        temporary.unlink(missing_ok=True)
    return {'output':str(path),'sha256':provenance['image']['sha256'],'dimensions':[width,height]}


def bundle_release(release, *, output=None):
    release=_current(release); report=validate_verification(release)
    figure=release.path('figure'); provenance=json.loads(figure.with_suffix('.json').read_text())
    sources,_ = _comparison_sources(release)
    if (provenance.get('schema_version')!=2 or provenance.get('release_sha256')!=release.sha256
        or provenance.get('sources')!=sources or provenance.get('image')!={'file_name':figure.name,'sha256':file_sha256(figure)}
        or provenance.get('verification_sha256')!=file_sha256(release.path('report_root')/'verification.json')):
        raise ValueError('Figure provenance is stale or does not match current verified sources')
    browser = (_path(release.root,release.data['browser_report']) if release.data.get('browser_report') else release.path('report_root')/'browser/report.json')
    qa=json.loads(browser.read_text())
    if (qa.get('release_sha256')!=release.sha256 or qa.get('page_errors')!=[]
        or {(row['species'],row['method']) for row in qa.get('tested_pairs',[])} != set(release.pairs())):
        raise ValueError('Browser QA evidence does not bind this release and its full pair coverage')
    staged_catalog=release.path('site_output')/'catalog.json'
    public_catalog=json.loads(staged_catalog.read_text())
    served=qa.get('served_catalog',{})
    if (public_catalog.get('release_sha256')!=release.sha256 or served.get('release_sha256')!=release.sha256
        or served.get('sha256')!=file_sha256(staged_catalog)):
        raise ValueError('Browser served catalog evidence differs from this staged release')
    public_entries=public_catalog.get('gallery',[])
    if len(public_entries)!=len(release.pairs()) or {(e['species'],e['method']) for e in public_entries}!=set(release.pairs()):
        raise ValueError('Staged gallery does not cover the verified release pairs')
    verified={(row['species'],row['method']):row for row in report['recipes']}
    public_metadata=[staged_catalog]
    for entry in public_entries:
        path=_path(release.root,(release.path('site_output')/entry['manifest']).relative_to(release.root).as_posix(),exists=True)
        public=json.loads(path.read_text()); pair=(entry['species'],entry['method'])
        observed=qa.get('served_manifests',{}).get('/'.join(pair),{})
        if (public.get('release_sha256')!=release.sha256 or observed.get('release_sha256')!=release.sha256
            or public.get('run_hash')!=verified[pair]['run_hash'] or observed.get('run_hash')!=verified[pair]['run_hash']
            or observed.get('sha256')!=file_sha256(path)):
            raise ValueError(f'Browser served manifest differs from verified/staged recipe: {pair}')
        public_metadata.append(path)
    paths=set(BUNDLE_SOURCES)
    if (release.root/'docs/RESULTS-v2.md').is_file():
        paths.add('docs/RESULTS-v2.md')
    paths.update(release.data[key] for key in _source_keys(release.data))
    paths.update(release.data.get('evidence_files',{}))
    paths.update(path.relative_to(release.root).as_posix() for path in public_metadata)
    paths.update((release.recipe_path.relative_to(release.root).as_posix(),
        figure.relative_to(release.root).as_posix(),figure.with_suffix('.json').relative_to(release.root).as_posix(),
        (release.path('report_root')/'verification.json').relative_to(release.root).as_posix(),browser.relative_to(release.root).as_posix()))
    loss=release.path('training_record').parent/'loss.jsonl'
    if loss.is_file(): paths.add(loss.relative_to(release.root).as_posix())
    if release.data.get('initial_training_record'):
        initial_loss=release.path('initial_training_record').parent/'loss.jsonl'
        if initial_loss.is_file(): paths.add(initial_loss.relative_to(release.root).as_posix())
    for name,method in release.pairs():
        paths.update((release.run_path(name,method)/filename).relative_to(release.root).as_posix() for filename in ('manifest.json','run.json'))
    payloads={relative:_path(release.root,relative,exists=True).read_bytes() for relative in sorted(paths)}
    payloads['BUNDLE_README.md']=(f'# {release.data["name"]} research release\n\n'
        f'Release recipe SHA256: {release.sha256}\nVerified {len(report["recipes"])} recipes.\n\n'
        'Contains source, the selected team-trained adapter, training and dataset provenance, verified recipes, '
        'comparison figure and browser QA. Original training images, source Parquet, base weights, optimizer/RNG '
        'checkpoints, credentials, hosting configuration and full generated gallery pixels are excluded. '
        'Regenerate pixels with python -m pokemon_mosaic.release generate --recipe '+release.recipe_path.relative_to(release.root).as_posix()+'.\n'
        'Dataset license declarations do not establish underlying artwork clearance or species-recognition accuracy.\n').encode()
    manifest={'schema_version':2,'release_sha256':release.sha256,'final_gallery_verified':True,
        'files':{name:{'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)} for name,raw in sorted(payloads.items())}}
    payloads['BUNDLE_MANIFEST.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    output=Path(output) if output else release.root/'deliverables'/f'{release.data["name"]}-research.zip'
    if not output.is_absolute(): output=release.root/output
    output=_path(release.root,output.relative_to(release.root).as_posix())
    if output.name=='research.zip' or output in [release.root/name for name in paths]:
        raise ValueError('Bundle must not replace the baseline research ZIP or a source file')
    output.parent.mkdir(parents=True,exist_ok=True); temporary=output.with_name(output.name+'.tmp')
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for name,raw in sorted(payloads.items()):
                info=zipfile.ZipInfo(name,date_time=(2000,1,1,0,0,0)); info.create_system=3; info.external_attr=0o100644<<16
                info.compress_type=zipfile.ZIP_DEFLATED; archive.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
        temporary.replace(output)
    finally: temporary.unlink(missing_ok=True)
    return {'output':str(output),'files':len(payloads),'bytes':output.stat().st_size,'sha256':file_sha256(output),'release_sha256':release.sha256}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['generate','verify','stage','figure','bundle','_targets'])
    parser.add_argument('--recipe',type=Path,required=True)
    parser.add_argument('--species',nargs='+'); parser.add_argument('--methods',nargs='+')
    parser.add_argument('--parallel-methods',action='store_true',help='Opt in only after GPU profiling; one bootstrap and one guided lane maximum')
    parser.add_argument('--panel-size',type=int,default=320); parser.add_argument('--output',type=Path)
    args=parser.parse_args(); release=load_release(args.recipe)
    if args.action not in {'generate','verify','_targets'} and (args.species or args.methods):
        parser.error('Filters are supported only for generate and verify; final publication actions require the full release')
    if args.action=='generate': result=generate_release(release,species=args.species,methods=args.methods,parallel_methods=args.parallel_methods)
    elif args.action=='verify': result=verify_release(release,species=args.species,methods=args.methods)
    elif args.action=='stage': result=stage_release(release); result={'release_sha256':release.sha256,'entries':len(result['gallery'])}
    elif args.action=='figure': result=figure_release(release,panel_size=args.panel_size)
    elif args.action=='bundle': result=bundle_release(release,output=args.output)
    else: _prewarm_targets(release,args.species); result={'targets_prewarmed':True}
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
