"""Prepare review images as verified runs land on disk."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

from supervise import WORK, digest, read, require, write_json


def prepare(work):
    review_root = work / 'reviews'
    prepared = 0
    for request in sorted(review_root.glob('*/request-*.json')):
        stage = request.stem.removeprefix('request-')
        if stage not in {'parent', 'sample', 'repeat'}:
            continue
        payload = read(request)
        record = Path(payload['record'])
        require(digest(record) == payload['run_sha256'], f'Review request changed: {request}')
        receipt = request.parent / stage / 'sheets-ready.json'
        fingerprint = digest(request)
        if not receipt.exists():
            subprocess.run([
                sys.executable, str(WORK / 'review.py'), str(record),
                '--review-root', str(review_root), '--old-hint',
            ], check=True)
            write_json(receipt, {'request_sha256': fingerprint, 'run_sha256': payload['run_sha256']})
        require(read(receipt)['request_sha256'] == fingerprint, f'Review sheet snapshot differs: {request}')
        prepared += 1
    return prepared


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, default=WORK)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    work = args.work_root.resolve()
    state_path = work / 'state.json'
    while True:
        count = prepare(work)
        if args.once:
            break
        if state_path.exists():
            state = read(state_path)
            cyclic = state.get('recursive_families') or ([state['recursive_family']] if state.get('recursive_family') else [])
            expected = 2 * len(state['families']) + len(cyclic)
            if count == expected:
                break
            require(state['status'] != 'failed', f'Render queue failed: {state.get("error")}')
        time.sleep(4)
