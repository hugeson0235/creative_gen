import json
from pathlib import Path


def rendered_review(work, family, key, stage, *, species, tile_species, coordinate):
    from supervise import digest

    adapter = 'a' * 64
    mosaic = 'b' * 64
    target = 'c' * 64
    record = work / f'{key}.json'
    record.write_text(json.dumps({
        'species': species, 'tile_species': tile_species, 'adapter': {'sha256': adapter},
        'mosaic_sha256': mosaic, 'target_sha256': target, 'parent_tile': [7, 11],
    }))
    result = {'key': key, 'record': str(record), 'mosaic_sha256': mosaic, 'run_sha256': digest(record)}
    path = work / 'reviews' / family / f'selected-{stage}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    crop = path.with_suffix('.png')
    crop.write_bytes(b'crop fingerprint fixture')
    path.write_text(json.dumps({
        'species': species, 'tile_species': tile_species, 'run': str(record), 'run_sha256': digest(record),
        'mosaic_sha256': mosaic, 'target_sha256': target, 'adapter_sha256': adapter,
        f'{stage}_tile': coordinate, f'{stage}_crop': str(crop), f'{stage}_crop_sha256': digest(crop),
    }))
    return result, path


def test_recursive_render_plan_waits_for_reviewed_sample_and_repeat(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'runs/photoquilt-retune'))
    from supervise import Queue

    queue = Queue.__new__(Queue)
    queue.work, queue.families, queue.recursive_family = tmp_path, ['charizard', 'venusaur'], 'venusaur'
    queue.predecessors = {'venusaur': 'ivysaur', 'ivysaur': 'bulbasaur'}
    queue.state = {'completed_roots': [], 'completed_children': [], 'completed_grandchildren': []}
    assert queue.next_job() == ('running', ('venusaur', None, None))

    queue.families = ['venusaur']
    outer, _ = rendered_review(tmp_path, 'venusaur', 'venusaur', 'parent', species='venusaur',
                               tile_species='ivysaur', coordinate=[7, 11])
    queue.state['completed_roots'].append(outer)
    assert queue.next_job() == ('running', ('venusaur', (7, 11), None))

    middle, sample = rendered_review(tmp_path, 'venusaur', 'venusaur-child-7-11', 'sample', species='ivysaur',
                                     tile_species='bulbasaur', coordinate=[10, 14])
    queue.state['completed_children'].append(middle)
    assert queue.next_job() == ('running', ('venusaur', (7, 11), sample))

    base, repeat = rendered_review(tmp_path, 'venusaur', 'venusaur-child-7-11-child-10-14', 'repeat', species='bulbasaur',
                                   tile_species='venusaur', coordinate=[9, 4])
    queue.state['completed_grandchildren'].append(base)
    assert queue.next_job() == ('complete', None)
    repeat.unlink()
    assert queue.next_job() == ('waiting_for_repeat_review', None)
    sample.unlink()
    assert queue.next_job() == ('waiting_for_sample_review', None)


def test_all_recursive_lines_require_distinct_reviewed_repeat_assets(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'runs/photoquilt-retune'))
    from supervise import Queue

    queue = Queue.__new__(Queue)
    queue.work, queue.recursive_family = tmp_path, None
    queue.families = queue.recursive_families = ['charizard', 'venusaur']
    queue.predecessors = {'charizard': 'charmeleon', 'charmeleon': 'charmander',
                          'venusaur': 'ivysaur', 'ivysaur': 'bulbasaur'}
    queue.state = {'completed_roots': [], 'completed_children': [], 'completed_grandchildren': []}

    for family in queue.families:
        middle = queue.predecessors[family]
        base = queue.predecessors[middle]
        assert queue.next_job() == ('running', (family, None, None))
        rendered, _ = rendered_review(tmp_path, family, family, 'parent', species=family,
                                       tile_species=middle, coordinate=[7, 11])
        queue.state['completed_roots'].append(rendered)
        assert queue.next_job() == ('running', (family, (7, 11), None))
        nested, sample = rendered_review(tmp_path, family, f'{family}-child-7-11', 'sample',
                                         species=middle, tile_species=base, coordinate=[10, 14])
        queue.state['completed_children'].append(nested)
        assert queue.next_job() == ('running', (family, (7, 11), sample))
        bottom, last = rendered_review(tmp_path, family, f'{family}-child-7-11-child-10-14', 'repeat',
                                        species=base, tile_species=family, coordinate=[9, 4])
        queue.state['completed_grandchildren'].append(bottom)

    assert queue.next_job() == ('complete', None)
    last.unlink()
    assert queue.next_job() == ('waiting_for_repeat_review', None)
