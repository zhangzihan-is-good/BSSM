"""CPU-only continuous EEG preprocessing."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import traceback
import time

import numpy as np
from adapters import DATASET_IDS, enumerate_recordings, read_recording
from core import process_signal, select_channels, segment_starts, save_pretrain_array


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp.%s' % os.getpid())
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def csv_write(path, fields, rows):
    temp = Path(str(path) + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def stable_split(specs, seed):
    subjects = sorted({s['subject_id'] for s in specs})
    if len(subjects) < 5:
        raise ValueError('The complete dataset must contain at least five subjects')
    keys = list(subjects)
    random.Random(seed).shuffle(keys)
    count = max(1, int(np.ceil(len(keys) * 0.02)))
    chosen = set(keys[:count])
    result = {s['recording_uid']: 'val' if s['subject_id'] in chosen else 'train' for s in specs}
    return result, {'seed': seed, 'level': 'subject', 'validation_keys': sorted(chosen),
                    'subject_count': len(subjects), 'reason': 'subject disjoint'}


def spec_signature(specs):
    ordered = sorted(specs, key=lambda spec: spec['recording_uid'])
    return hashlib.sha256(json.dumps(ordered, sort_keys=True).encode('utf-8')).hexdigest()


def prepare_input_manifest(output, specs, seed, validation_subjects=None):
    """Reuse only the same source universe, seed and subject split."""
    path = Path(output) / 'input_manifest.json'
    signature = spec_signature(specs)
    planned = shared_tuh_split(specs, seed, validation_subjects) if validation_subjects is not None else None
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous.get('seed', previous.get('split', {}).get('seed')) != seed:
            raise ValueError('Seed differs from the frozen input manifest')
        if spec_signature(previous['specs']) != signature:
            raise ValueError('Source identities differ from the frozen input manifest')
        splits = previous.get('split_assignments')
        if splits is None:
            splits, _ = stable_split(previous['specs'], seed)
        if planned is not None and splits != planned[0]:
            raise ValueError('Saved split differs from the shared TUH validation cohort')
        return splits, planned[1] if planned is not None else previous['split']
    splits, info = planned if planned is not None else stable_split(specs, seed)
    write_json(path, {'specs': specs, 'seed': seed, 'signature': signature,
                      'split': info, 'split_assignments': splits})
    return splits, info


def recording_fingerprint(spec):
    source = Path(__file__)
    modules = [source] + [source.with_name(name) for name in
                         ('adapters.py', 'core.py', 'wrc_units.py', 'shu_reader.py')]
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in modules}
    return hashlib.sha256(json.dumps({'spec': spec, 'processor_version': 1, 'sources': sources},
                                    sort_keys=True).encode('utf-8')).hexdigest()


def progress(dataset, completed, total, started, retained=None, target=None):
    elapsed = time.monotonic() - started
    if target is None:
        eta = elapsed * max(0, total - completed) / completed if completed else None
    else:
        eta = elapsed * max(0, target - retained) / retained if retained else None
    remaining = 'unknown' if eta is None else '%.2f h' % (eta / 3600)
    print('%s: %d/%d recordings, ETA %s' % (dataset, completed, total, remaining), flush=True)


def patient_key(subject):
    value = str(subject).strip().lower()
    return (value.lstrip('0') or '0') if value.isdigit() else value


def patient_id_system(specs):
    systems = set()
    for spec in specs:
        value = str(spec['subject_id']).strip().lower()
        systems.add('numeric' if value.isdigit() else 'alphabetic' if re.fullmatch('[a-z]+', value) else 'other')
    return systems


def shared_tuh_split(specs, seed, validation_subjects):
    """A patient has one split throughout the shared TUAB/TUSZ namespace."""
    subjects = {patient_key(spec['subject_id']) for spec in specs}
    shared = {patient_key(subject) for subject in validation_subjects}
    chosen = subjects & shared
    if not subjects or not chosen:
        raise ValueError('Global TUH validation cohort has no subject in this dataset')
    splits = {spec['recording_uid']: 'val' if patient_key(spec['subject_id']) in shared else 'train'
              for spec in specs}
    info = {'seed': seed, 'level': 'subject', 'validation_keys': sorted(chosen),
            'subject_count': len(subjects), 'validation_subject_count': len(chosen),
            'actual_validation_subject_fraction': len(chosen) / len(subjects),
            'global_TUH_namespace': True, 'global_validation_subjects': sorted(shared),
            'reason': 'Shared TUAB/TUSZ patient validation cohort; all recordings of each patient use one split'}
    return splits, info


def plan_tuh_validation(root, tuab_specs, tusz_specs, seed):
    """Freeze a shared 2% union cohort, supplementing an uncovered dataset once."""
    if not tuab_specs or not tusz_specs:
        raise ValueError('Global TUH split requires nonempty complete TUAB and TUSZ recording manifests')
    systems = [patient_id_system(specs) for specs in (tuab_specs, tusz_specs)]
    if any(len(system) != 1 or 'other' in system for system in systems) or len(set.union(*systems)) != 1:
        raise ValueError('Global TUH split requires matching anonymous patient ID systems; identity mapping required')
    by_dataset = {'tuab': sorted({patient_key(spec['subject_id']) for spec in tuab_specs}),
                  'tusz': sorted({patient_key(spec['subject_id']) for spec in tusz_specs})}
    union = sorted(set(by_dataset['tuab']) | set(by_dataset['tusz']))
    path = Path(root) / 'tuh_validation_subjects.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous.get('seed') != seed or previous.get('subjects_by_dataset') != by_dataset:
            raise ValueError('Saved TUH subject universe or seed differs from current inputs')
        cohort = previous.get('validation_subjects')
        if (not isinstance(cohort, list) or len(cohort) != len(set(cohort)) or
                not set(cohort) <= set(union) or
                any(not set(cohort) & set(subjects) for subjects in by_dataset.values())):
            raise ValueError('Saved TUH validation cohort is invalid')
        return cohort, previous
    shuffled = list(union)
    random.Random(seed).shuffle(shuffled)
    cohort = set(shuffled[:max(1, int(np.ceil(0.02 * len(union))))])
    supplements = []
    for dataset, subjects in by_dataset.items():
        if not cohort & set(subjects):
            subject = min(subjects, key=lambda value: hashlib.sha256(('%s|%s|%s' % (seed, dataset, value)).encode()).hexdigest())
            cohort.add(subject)
            supplements.append({'dataset_id': dataset, 'subject_id': subject,
                                'reason': 'ensure at least one validation subject in this dataset'})
    cohort = sorted(cohort)
    record = {'seed': seed, 'global_TUH_namespace': True, 'namespace_datasets': ['tuab', 'tusz'],
              'subjects_by_dataset': by_dataset, 'union_subject_count': len(union),
              'validation_subjects': cohort, 'validation_subject_count': len(cohort),
              'actual_union_validation_fraction': len(cohort) / len(union),
              'target_fraction': 0.02, 'supplements': supplements,
              'input_recording_counts': {'tuab': len(tuab_specs), 'tusz': len(tusz_specs)},
              'datasets': {dataset: {'subject_count': len(subjects),
                                   'validation_subject_count': len(set(subjects) & set(cohort)),
                                   'actual_validation_subject_fraction': len(set(subjects) & set(cohort)) / len(subjects)}
                           for dataset, subjects in by_dataset.items()},
              'policy': 'Seeded 2% patient-union sample, with deterministic uncovered-dataset supplement; frozen before full output'}
    write_json(path, record)
    return cohort, record


def prepare_tueg_candidates(tueg, tuab, tusz, seed):
    """Different anonymous-ID systems cannot prove patient exclusion."""
    if not tuab or not tusz:
        raise ValueError('TUEG blocked: complete TUAB and TUSZ manifests are required for patient exclusion')
    systems = [patient_id_system(group) for group in (tueg, tuab, tusz)]
    if any(len(system) != 1 or 'other' in system for system in systems) or len(set.union(*systems)) != 1:
        raise ValueError('TUEG blocked: incompatible or ambiguous anonymous patient ID systems %s; authoritative identity mapping required' % systems)
    exclusions = {patient_key(spec['subject_id']) for spec in tuab + tusz}
    groups = {}
    for spec in tueg:
        if patient_key(spec['subject_id']) not in exclusions:
            groups.setdefault((str(spec['subject_id']), str(spec['session_id'])), []).append(spec)
    sessions = sorted(groups)
    random.Random(seed).shuffle(sessions)
    ordered = [spec for session in sessions for spec in sorted(groups[session], key=lambda s: s['recording_uid'])]
    return ordered, {'seed': seed, 'excluded_subjects': sorted(exclusions),
                     'patient_id_system': sorted(set.union(*systems)), 'sampling_unit': 'session',
                     'sessions': sessions, 'recordings': ordered}


def worker(payload):
    spec, output, split = payload
    output = Path(output)
    uid = spec['recording_uid']
    record_path = output / '_records' / (uid + '.json')
    array_path = output / 'recordings' / (uid + '.npy')
    fingerprint = recording_fingerprint(spec)
    try:
        if record_path.exists() and array_path.exists():
            previous = json.loads(record_path.read_text(encoding='utf-8'))
            if previous.get('complete') and previous.get('fingerprint') == fingerprint:
                saved = np.load(array_path, mmap_mode='r', allow_pickle=False)
                if (saved.shape != (previous['n_channels'], previous['n_samples']) or
                        saved.dtype != np.float16 or len(previous['channel_names']) != previous['n_channels']):
                    raise ValueError('Completed recording array disagrees with its metadata')
                previous['split'] = split
                return previous
        loaded = read_recording(spec)
        indices, names = select_channels(loaded['names'])
        if not indices:
            raise ValueError('No canonical EEG channels remain')
        data = np.asarray(loaded['data_uv'])[indices]
        processed = process_signal(data, loaded['sfreq'], spec['line_freq'])
        starts = segment_starts(processed)
        save_pretrain_array(array_path, processed)
        result = {k: spec[k] for k in ('recording_uid', 'dataset_id', 'corpus', 'subject_id', 'session_id', 'source_file', 'line_freq')}
        result.update(complete=True, fingerprint=fingerprint, split=split, channel_names=names,
                      n_channels=len(names), n_samples=processed.shape[1], orig_sfreq=float(loaded['sfreq']),
                      retained_seconds=len(starts) * 4, segment_starts=starts)
        write_json(record_path, result)
        return result
    except Exception as error:
        result = dict(spec, complete=False, error=type(error).__name__ + ': ' + str(error),
                      traceback=traceback.format_exc())
        write_json(output / '_errors' / (uid + '.json'), result)
        return result


RECORD_FIELDS = ['recording_uid', 'dataset_id', 'corpus', 'subject_id', 'session_id',
                 'n_channels', 'n_samples', 'channel_names', 'channel_ids', 'orig_sfreq', 'line_freq', 'source_file']


def finalize(root, dataset, selected_uids, split_assignments):
    output = root / 'pretrain' / dataset
    records = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((output / '_records').glob('*.json'))]
    records = [record for record in records if record.get('complete') and record['recording_uid'] in selected_uids]
    for record in records:
        record['split'] = split_assignments[record['recording_uid']]
        write_json(output / '_records' / (record['recording_uid'] + '.json'), record)
    vocab_path = root / 'channel_vocab.json'
    vocab = json.loads(vocab_path.read_text(encoding='utf-8'))
    if not isinstance(vocab, list) or len(vocab) != len(set(vocab)):
        raise ValueError('channel_vocab.json must be a unique JSON list')
    additions = sorted(set(c for record in records for c in record['channel_names']) - set(vocab))
    if additions:
        raise ValueError('Observed EEG channels missing from the planned vocabulary: %s' % additions)
    ids = {channel: index for index, channel in enumerate(vocab)}
    rows, segments = [], []
    for record in records:
        row = dict(record)
        row['channel_names'] = ';'.join(record['channel_names'])
        row['channel_ids'] = ';'.join(str(ids[channel]) for channel in record['channel_names'])
        rows.append(row)
        segments.extend({'recording_uid': record['recording_uid'], 'start': start, 'length': 1000, 'split': record['split']}
                        for start in record['segment_starts'])
    csv_write(output / 'recordings.csv', RECORD_FIELDS, rows)
    csv_write(output / 'segments.csv', ['recording_uid', 'start', 'length', 'split'], segments)


def session_groups(specs):
    groups = {}
    for spec in specs:
        groups.setdefault((str(spec['subject_id']), str(spec['session_id'])), []).append(spec)
    return list(groups.values())


def process_dataset(args, dataset, specs):
    output = args.root / 'pretrain' / dataset
    output.mkdir(parents=True, exist_ok=True)
    validation_subjects = args.tuh_validation_subjects if dataset in ('tuab', 'tusz') else None
    if dataset in ('tuab', 'tusz') and validation_subjects is None:
        raise ValueError('TUAB/TUSZ require a shared validation cohort from both complete manifests')
    splits, _ = prepare_input_manifest(output, specs, args.seed, validation_subjects)
    selected = specs
    selection_path = args.root / 'tueg_selected_sessions.json'
    frozen_selection = None
    if dataset == 'tueg' and selection_path.exists():
        previous = json.loads(selection_path.read_text(encoding='utf-8'))
        if previous.get('complete'):
            if previous['seed'] != args.seed or previous.get('target_hours') != args.tueg_target_hours:
                raise ValueError('TUEG seed or target differs from the saved session selection')
            current = {spec['recording_uid']: spec for spec in specs}
            selected = previous['selected']
            if len(selected) != len({spec['recording_uid'] for spec in selected}):
                raise ValueError('Saved TUEG session selection contains duplicate recordings')
            if any(spec['recording_uid'] not in current or spec_signature([spec]) !=
                   spec_signature([current[spec['recording_uid']]]) for spec in selected):
                raise ValueError('Saved TUEG selection differs from the current source manifest')
            frozen_selection = previous
    groups = session_groups(selected) if dataset == 'tueg' else [selected]
    retained, completed = 0.0, 0
    attempted = []
    completed_uids, failed = set(), []
    started = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in groups:
            if dataset == 'tueg' and frozen_selection is None and retained >= args.tueg_target_hours * 3600:
                break
            attempted.extend(group)
            for offset in range(0, len(group), args.workers):
                if shutil.disk_usage(args.root).free < 50 * 2**30:
                    raise RuntimeError('Free space fell below 50 GiB; stopping before next batch')
                batch = group[offset:offset + args.workers]
                payloads = [(spec, str(output), splits[spec['recording_uid']]) for spec in batch]
                for result in pool.map(worker, payloads):
                    completed += 1
                    if result['complete']:
                        retained += result['retained_seconds']
                        completed_uids.add(result['recording_uid'])
                    else:
                        failed.append(result['recording_uid'])
                target = args.tueg_target_hours * 3600 if dataset == 'tueg' and frozen_selection is None else None
                progress(dataset, completed, len(selected), started, retained, target)
    if failed:
        raise RuntimeError('Dataset %s failed for recordings: %s' % (dataset, ', '.join(failed)))
    if dataset == 'tueg':
        splits, split_info = stable_split(attempted, args.seed)
        write_json(selection_path, {'complete': True, 'seed': args.seed,
            'target_hours': args.tueg_target_hours, 'retained_hours': retained / 3600,
            'selected': attempted, 'split': split_info, 'split_assignments': splits})
        if retained < args.tueg_target_hours * 3600:
            raise RuntimeError('TUEG exhausted all eligible sessions before the retained-hours target')
    finalize(args.root, dataset, completed_uids, splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('processed'))
    parser.add_argument('--raw', type=Path, default=Path('raw'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261128)
    parser.add_argument('--tueg-target-hours', type=float, default=700)
    args = parser.parse_args()
    if not 1 <= args.workers <= 47:
        parser.error('workers must be between 1 and 47; including the coordinator, at most 48 processes')
    args.root.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (args.root / 'preprocessing.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    all_specs = {}
    for dataset in DATASET_IDS:
        specs = enumerate_recordings(args.raw, dataset)
        if not specs:
            raise ValueError('Missing dataset %s: no readable input recordings' % dataset)
        all_specs[dataset] = specs
    args.tuh_validation_subjects, _ = plan_tuh_validation(
        args.root, all_specs['tuab'], all_specs['tusz'], args.seed)
    from tueg_screen import screen_tueg_specs
    all_specs['tueg'] = screen_tueg_specs(all_specs['tueg'], args.root)
    all_specs['tueg'], sampling = prepare_tueg_candidates(
        all_specs['tueg'], all_specs['tuab'], all_specs['tusz'], args.seed)
    if not all_specs['tueg']:
        raise ValueError('No eligible TUEG sessions after patient exclusions')
    write_json(args.root / 'tueg_sampling_candidates.json', sampling)
    for dataset, specs in all_specs.items():
        process_dataset(args, dataset, specs)


if __name__ == '__main__':
    main()
