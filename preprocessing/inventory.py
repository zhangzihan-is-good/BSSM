"""Read-only source/header inventory for vocabulary planning and source screening."""
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from adapters import DATASET_IDS, enumerate_recordings, recording_header
from core import select_channels


def inspect(spec):
    try:
        header = recording_header(spec)
        if header.get('truncated'):
            raise ValueError('Raw signal is shorter than its declared header length')
        names = header.get('usable_eeg_names', header['channel_names'])
        if spec['dataset_id'] == 'eegmmi':
            names = [n.rstrip('.') for n in names]
        _, kept = select_channels(names)
        return dict(spec, header=header, selected_channel_names=kept, valid=True)
    except Exception as e:
        return dict(spec, valid=False, error=type(e).__name__ + ': ' + str(e))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('processed'))
    parser.add_argument('--raw', type=Path, default=Path('raw'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 47:
        parser.error('workers must be 1..47, plus one coordinator, at most 48 processes')
    folder = args.root / 'inventory'
    folder.mkdir(parents=True, exist_ok=True)
    all_names = set()
    for dataset in DATASET_IDS:
        specs = enumerate_recordings(args.raw, dataset)
        if not specs:
            raise ValueError('Missing dataset %s: no readable input recordings' % dataset)
        target = folder / (dataset + '.jsonl')
        with ProcessPoolExecutor(max_workers=args.workers) as pool, target.open('w', encoding='utf-8') as stream:
            for item in pool.map(inspect, specs, chunksize=8):
                stream.write(json.dumps(item, ensure_ascii=False, default=str) + '\n')
                if item['valid']:
                    all_names.update(item['selected_channel_names'])
    (folder / 'observed_channel_union.json').write_text(json.dumps(sorted(all_names)), encoding='utf-8')


if __name__ == '__main__':
    main()
