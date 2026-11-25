"""Deterministic CPU image exports and node-local multiresolution pyramids."""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

from PIL import Image

from .core import file_sha256


def atomic_image(path: Path, image: Image.Image, *, format='PNG', **options):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name, suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        image.save(temporary, format=format, **options)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return file_sha256(path)


def build_pyramid(image, directory, relative_directory, tile_size=256):
    """Smallest level first. Paths resolve relative to the run manifest."""
    sizes = [image.size]
    while max(sizes[-1]) > tile_size:
        width, height = sizes[-1]
        sizes.append(((width+1)//2, (height+1)//2))
    levels = []
    for level, size in enumerate(reversed(sizes)):
        scaled = image.resize(size, Image.Resampling.LANCZOS) if size != image.size else image
        columns, rows = math.ceil(size[0]/tile_size), math.ceil(size[1]/tile_size)
        for x in range(columns):
            for y in range(rows):
                tile = scaled.crop((x*tile_size, y*tile_size,
                                    min((x+1)*tile_size, size[0]), min((y+1)*tile_size, size[1])))
                atomic_image(Path(directory)/str(level)/f'{x}_{y}.webp', tile,
                             format='WEBP', quality=90, method=4)
        levels.append({'level': level, 'width': size[0], 'height': size[1],
                       'columns': columns, 'rows': rows,
                       'path_template': f'{relative_directory}/{level}/{{x}}_{{y}}.webp'})
    return {'tile_size': tile_size, 'width': image.width, 'height': image.height, 'levels': levels}


def export_node(output, node_id, target, tiles, grid, tile_size, pyramids=True):
    output = Path(output)
    relative = f'nodes/{node_id}'
    directory = output/relative
    atomic_image(directory/'target.png', target)
    if tiles:
        canvas = Image.new('RGB', (grid*tile_size, grid*tile_size))
        for tile in tiles:
            with Image.open(output/tile['image']) as image:
                if image.size != (tile_size, tile_size):
                    raise ValueError('Backend decoded an unexpected tile size')
                canvas.paste(image.convert('RGB'), (tile['col']*tile_size, tile['row']*tile_size))
    else:
        canvas = target.copy().convert('RGB')
    atomic_image(directory/'mosaic.png', canvas)
    preview = canvas.copy()
    preview.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    atomic_image(directory/'preview.webp', preview, format='WEBP', quality=92, method=4)
    pyramid = build_pyramid(canvas, directory/'pyramid', f'{relative}/pyramid') if pyramids else None
    # Raw low-resolution error is diagnostic, not a species-recognition score.
    import numpy as np
    coarse = np.asarray(canvas.resize((64,64), Image.Resampling.LANCZOS), dtype=np.float32)/255
    base = np.asarray(target.convert('RGB').resize((64,64), Image.Resampling.LANCZOS), dtype=np.float32)/255
    mse = float(np.mean((coarse-base)**2))
    return {'preview': f'{relative}/preview.webp', 'target': f'{relative}/target.png',
            'mosaic': f'{relative}/mosaic.png', 'pyramid': pyramid,
            'width': canvas.width, 'height': canvas.height,
            'asset_sha256': {name: file_sha256(directory/name)
                             for name in ('target.png', 'mosaic.png', 'preview.webp')},
            'coarse_mse_64': mse, 'coarse_psnr_64': -10*math.log10(mse) if mse > 0 else None}
