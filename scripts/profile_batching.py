"""Profile fixed singleton/batch2/batch4 UNet groups on generated native512 tiles.

No reference artwork enters inference. Guidance and final VAE decoding remain
serial per item. Run on CUDA only when the root has reserved a profiling slot.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from pokemon_mosaic.contextual import FAMILIES_V3, contextual_plan
from pokemon_mosaic.core import MosaicConfig, atomic_json, file_sha256, stable_seed
from pokemon_mosaic.diffusion import DiffusionBackend, tensor_sha256
from pokemon_mosaic.export import atomic_image
from pokemon_mosaic.generate import _cached_target, _save_tensor
from pokemon_mosaic.prompts import resolve_tile_context

DEFAULT_COORDINATES = [(6,8),(6,9),(10,8),(10,9)]


def validate_profile_options(batch_sizes,repeats,coordinates):
    if (not isinstance(batch_sizes,list) or not batch_sizes or 1 not in batch_sizes
        or len(batch_sizes)!=len(set(batch_sizes))
        or any(type(size) is not int or not 1<=size<=8 for size in batch_sizes)):
        raise ValueError('Profile requires unique sizes in 1..8, including singleton reference 1')
    if type(repeats) is not int or repeats<2:
        raise ValueError('At least two repeats are required to assess numerical repeatability')
    if (not coordinates or len(coordinates)<max(batch_sizes)
        or any(not isinstance(pair,(tuple,list)) or len(pair)!=2
               or any(type(value) is not int or not 0<=value<16 for value in pair) for pair in coordinates)
        or len({tuple(pair) for pair in coordinates})!=len(coordinates)):
        raise ValueError('Profile needs enough unique coordinates inside the 16x16 grid')


def latent_difference(actual,reference):
    if actual.shape!=reference.shape:
        raise ValueError('Compared latent shapes must match')
    delta=actual.detach().float().cpu()-reference.detach().float().cpu()
    if not torch.isfinite(delta).all():
        raise FloatingPointError('Profile latent difference is not finite')
    return {'equal':torch.equal(actual,reference),'max_abs':float(delta.abs().max()),
            'rms':float(delta.square().mean().sqrt())}


def profile(adapter,output,*,species='charizard',batch_sizes=None,repeats=2,
            coordinates=None,steps=30,strength=.95,guidance_weight=.15,foreground_protection=.9,
            methods=('bootstrap','guided')):
    batch_sizes=[1,2,4] if batch_sizes is None else batch_sizes
    coordinates=DEFAULT_COORDINATES if coordinates is None else coordinates
    validate_profile_options(batch_sizes,repeats,coordinates)
    if (species not in FAMILIES_V3 or not methods or set(methods)-{'bootstrap','guided'}
        or len(methods)!=len(set(methods))):
        raise ValueError('Profile requires a supported root and methods')
    # Always compute singleton reference before larger groups.
    batch_sizes=sorted(batch_sizes)
    config=MosaicConfig(grid=16,child_grid=8,tile_size=512,steps=steps,strength=strength,
                        seed=42,guidance_weight=guidance_weight)
    config.validate()
    if type(foreground_protection) not in (int,float) or not 0<=foreground_protection<=1:
        raise ValueError('Invalid profile foreground protection')
    adapter=Path(adapter)
    if adapter.is_dir():adapter=adapter/'pytorch_lora_weights.safetensors'
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report_path=output/'profile.json'
    if report_path.exists():
        raise ValueError('Use a fresh profile output directory; timing records are never silently reused')
    plan=contextual_plan(list(reversed(FAMILIES_V3[species])),foreground_protection=foreground_protection)
    recipe={'version':1,'adapter_sha256':file_sha256(adapter),'species':species,
        'config':asdict(config),'methods':list(methods),'coordinates':coordinates,
        'batch_sizes':batch_sizes,'repeats':repeats,'prompts':plan,
        'execution':'batched UNet/DDIM; original serial per-item VAE guidance and decode',
        'warmup':'All unique tile prompts are encoded before any sampling; each method and batch shape is warmed before timing',
        'timing':'synchronized sampling plus serial final decode; excludes file writing, model/target setup and exports'}
    report={'recipe':recipe,'identity':hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest(),
            'complete':False,'results':[]}
    atomic_json(report_path,report)
    if not torch.cuda.is_available():raise RuntimeError('Actual native512 profiling requires CUDA')
    backend=DiffusionBackend(config,adapter,negative_prompt=plan['negative_prompt'])
    target,root_recipe=_cached_target(backend,config,plan['species'][species],
        stable_seed(config.seed,species,'target'),recipe['adapter_sha256'],output/'.target-cache',
        negative_prompt=plan['negative_prompt'])
    image=backend.decode(target);atomic_image(output/'generated-target.png',image)
    # Match production's exact latent and pixel interpolation modes.
    from PIL import Image
    canvas=image.resize((8192,8192),Image.Resampling.LANCZOS)
    expanded=F.interpolate(target.float(),size=(1024,1024),mode='bicubic',align_corners=False)
    report['target']={'recipe':root_recipe,'latent_sha256':tensor_sha256(target),
                      'image_sha256':file_sha256(output/'generated-target.png')}
    predecessor=FAMILIES_V3[species][-2]
    items=[]
    for row,col in coordinates:
        crop=canvas.crop((col*512,row*512,(col+1)*512,(row+1)*512))
        context=resolve_tile_context(plan,predecessor,config.seed,'root',row,col,crop)
        anchor=expanded[:,:,row*64:(row+1)*64,col*64:(col+1)*64].contiguous()
        items.append({'anchor':anchor,'prompt':context['prompt'],
                      'seed':stable_seed(config.seed,'root','tile',row,col),
                      'target':crop,'controls':context['controls'],'coordinate':[row,col]})
    report['inputs']=[{'coordinate':item['coordinate'],'seed':item['seed'],'prompt':item['prompt'],
        'controls':item['controls'],'anchor_sha256':tensor_sha256(item['anchor']),
        'target_crop_sha256':hashlib.sha256(item['target'].tobytes()).hexdigest()} for item in items]
    atomic_json(report_path,report)
    # Prompt variants must have identical cache state for every batch size.
    # Otherwise singleton timing alone pays for unseen scene text encoding.
    for prompt in dict.fromkeys(item['prompt'] for item in items):
        backend._condition(prompt)
    torch.cuda.synchronize()
    started=time.monotonic()

    def sample_group(group,current):
        return backend.sample_tiles([item['anchor'] for item in group],
            [item['prompt'] for item in group],[item['seed'] for item in group],current,
            target_images=[item['target'] for item in group] if current.method=='guided' else None,
            controls=[item['controls'] for item in group])

    for method in methods:
        current=replace(config,method=method)
        singleton_reference=None
        for size in batch_sizes:
            first_repeat=None
            try:
                torch.cuda.empty_cache()
                # Warm up each actual shape before timing, including guidance.
                warm=sample_group(items[:size],current)
                for value in warm:backend.decode(value)
                del warm
                torch.cuda.synchronize()
                for repeat in range(repeats):
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize();tick=time.monotonic()
                    outputs,images=[],[]
                    group_sizes=[]
                    for offset in range(0,len(items),size):
                        group=items[offset:offset+size]
                        group_sizes.append(len(group))
                        clean=sample_group(group,current)
                        outputs.extend(clean)
                        images.extend(backend.decode(value) for value in clean)
                    torch.cuda.synchronize();elapsed=time.monotonic()-tick
                    metrics={'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                             'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
                    if size==1 and repeat==0:singleton_reference=outputs
                    if first_repeat is None:first_repeat=outputs
                    row={'method':method,'batch_size':size,'repeat':repeat,'status':'complete',
                         'actual_group_sizes':group_sizes,'elapsed_seconds':elapsed,
                         'tiles_per_second':len(items)/elapsed,**metrics,'tiles':[]}
                    for item,clean,picture,reference,initial in zip(items,outputs,images,singleton_reference,first_repeat):
                        y,x=item['coordinate'];relative=f'{method}/batch-{size}/repeat-{repeat}/{y}_{x}'
                        atomic_image(output/(relative+'.png'),picture)
                        _save_tensor(output/(relative+'.pt'),clean)
                        row['tiles'].append({'coordinate':item['coordinate'],'seed':item['seed'],
                            'latent_sha256':tensor_sha256(clean),'image':relative+'.png','latent':relative+'.pt',
                            'image_sha256':file_sha256(output/(relative+'.png')),
                            'vs_singleton':latent_difference(clean,reference),
                            'vs_first_repeat':latent_difference(clean,initial)})
                    report['results'].append(row);atomic_json(report_path,report)
                    print(json.dumps({key:row[key] for key in ('method','batch_size','repeat','elapsed_seconds',
                        'tiles_per_second','peak_allocated_bytes','peak_reserved_bytes')}),flush=True)
            except torch.cuda.OutOfMemoryError as error:
                report['results'].append({'method':method,'batch_size':size,'status':'oom','error':str(error)[:1000]})
                atomic_json(report_path,report)
                torch.cuda.empty_cache()
                if size==1:
                    # Larger groups have no meaningful comparison without a
                    # complete singleton reference for this method.
                    raise
            except BaseException as error:
                report['error']={'method':method,'batch_size':size,'type':type(error).__name__,'message':str(error)[:1000]}
                atomic_json(report_path,report)
                raise
    report.update(complete=True,elapsed_seconds=time.monotonic()-started,
        limitations='Allocator peaks are process-local; use the root-owned nvidia-smi monitor for total-device usage. '
                     'Batched kernels may differ numerically from singleton kernels. No speedup is assumed.')
    atomic_json(report_path,report)
    return report


def coordinate(value):
    try:return tuple(map(int,value.split(',')))
    except ValueError as error:raise argparse.ArgumentTypeError('Use row,col') from error


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--species',default='charizard')
    parser.add_argument('--batch-sizes',type=int,nargs='+',default=[1,2,4])
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--coordinates',type=coordinate,nargs='+',default=DEFAULT_COORDINATES)
    parser.add_argument('--methods',choices=['bootstrap','guided'],nargs='+',default=['bootstrap','guided'])
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--strength',type=float,default=.95)
    parser.add_argument('--guidance-weight',type=float,default=.15)
    parser.add_argument('--foreground-protection',type=float,default=.9)
    arguments=parser.parse_args()
    result=profile(arguments.adapter,arguments.output,species=arguments.species,batch_sizes=arguments.batch_sizes,
        repeats=arguments.repeats,coordinates=arguments.coordinates,methods=arguments.methods,steps=arguments.steps,
        strength=arguments.strength,guidance_weight=arguments.guidance_weight,
        foreground_protection=arguments.foreground_protection)
    print(json.dumps({'complete':result['complete'],'output':str(arguments.output/'profile.json')}),flush=True)
