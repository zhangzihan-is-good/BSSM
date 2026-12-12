"""Narrow, evidenced exclusion of one known nonreferential TUEG session.

The full header inventory remains immutable. Any error other than the two
explicitly identified bipolar files blocks screening; nothing is reconstructed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

try:
    from .adapters import edf_file_header
    from .core import normalize_channel_name, select_channels, standard_channel_names
except ImportError:
    from adapters import edf_file_header
    from core import normalize_channel_name, select_channels, standard_channel_names

EXPECTED_CANDIDATE_COUNT = 68178
EXPECTED_ERROR = 'ValueError: No unambiguously mapped EEG channels'
SOURCE_KEYS = ('recording_uid', 'dataset_id', 'subject_id', 'session_id', 'source_file',
               'source_size', 'source_mtime_ns')


def _source_fingerprint(spec):
    identity = {key: spec[key] for key in SOURCE_KEYS}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':'),
                                      ensure_ascii=False).encode('utf-8')).hexdigest()


def _aggregate_fingerprint(by_uid):
    digest = hashlib.sha256()
    for uid in sorted(by_uid):
        digest.update((uid + ':' + by_uid[uid] + '\n').encode('utf-8'))
    return digest.hexdigest()


def _fresh_bad_header(spec, allowed_names):
    source = Path(spec['source_file'])
    before = source.stat()
    if (before.st_size, before.st_mtime_ns) != (spec['source_size'], spec['source_mtime_ns']):
        raise ValueError('Known bipolar source changed after enumeration: %s' % source)
    header = edf_file_header(source)
    after = source.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError('Source changed during read-only header screening: %s' % source)
    if header.get('truncated') or not header.get('size_matches_header'):
        raise ValueError('Known exception is not a complete EDF file: %s' % source)
    if not math.isfinite(float(header['duration_seconds'])) or float(header['duration_seconds']) <= 0:
        raise ValueError('Known bipolar exception has invalid duration: %s' % source)
    names = header['channel_names']
    try:
        indices, selected = select_channels(names)
    except ValueError as error:
        if str(error) != 'No unambiguously mapped EEG channels':
            raise
        indices, selected = [], []
    if indices or selected:
        raise ValueError('Known exception contains mapped referential EEG; exclusion evidence invalid: %s' % source)
    bipolar, auxiliary = [], []
    for original in names:
        value = str(original).strip().upper()
        if re.fullmatch(r'(?:EEG\s+)?(?:EKG1|LOC|ROC)-REF', value):
            auxiliary.append(original)
            continue
        match = re.fullmatch(r'EEG\s+([A-Z]+\d*)-([A-Z]+\d*)', value)
        if not match or any(normalize_channel_name(electrode) not in allowed_names for electrode in match.groups()):
            raise ValueError('Unexplained channel in known bipolar exception: %s / %s' % (source, original))
        bipolar.append(original)
    if not bipolar:
        raise ValueError('No explicit bipolar electrode pair found in known exception: %s' % source)


def screen_tueg_specs(specs, root):
    """Verify all source headers, then exclude the two known bipolar files' session."""
    inventory = Path(root) / 'inventory' / 'tueg.jsonl'
    if len(specs) != EXPECTED_CANDIDATE_COUNT:
        raise ValueError('Screening requires all %d TUEG candidates; received %d' % (EXPECTED_CANDIDATE_COUNT, len(specs)))
    by_uid, by_source = {}, {}
    current_fingerprints = {}
    for spec in specs:
        if spec['dataset_id'] != 'tueg':
            raise ValueError('Non-TUEG spec passed to TUEG header screen')
        uid, source = spec['recording_uid'], spec['source_file']
        if uid in by_uid or source in by_source:
            raise ValueError('Duplicate source or recording UID in current TUEG manifest')
        by_uid[uid], by_source[source] = spec, spec
        current_fingerprints[uid] = _source_fingerprint(spec)
    with inventory.open(encoding='utf-8') as stream:
        bad_rows = [row for line in stream if (row := json.loads(line)).get('valid') is False]
    if len(bad_rows) != 2 or any(row.get('error') != EXPECTED_ERROR for row in bad_rows):
        raise ValueError('Expected exactly two unmappable-channel headers; every other error blocks')
    bad_sessions = {(str(row['subject_id']), str(row['session_id'])) for row in bad_rows}
    if len(bad_sessions) != 1:
        raise ValueError('The two bipolar-header exceptions must belong to one complete session')
    excluded_session = next(iter(bad_sessions))
    known_sources = {row['source_file'] for row in bad_rows}
    if not known_sources <= set(by_source):
        raise ValueError('The two exception sources are not both in the complete manifest')
    if any((str(by_source[source]['subject_id']), str(by_source[source]['session_id'])) != excluded_session
           for source in known_sources):
        raise ValueError('Known exception paths disagree with their patient/session identities')
    observed_fingerprints, errors, seen = {}, [], set()
    with inventory.open('rb') as stream:
        for line_number, raw_line in enumerate(stream, 1):
            if not raw_line.strip():
                raise ValueError('Blank inventory line %d prevents complete accounting' % line_number)
            row = json.loads(raw_line)
            uid = row.get('recording_uid')
            if uid not in by_uid or uid in seen:
                raise ValueError('Unknown or duplicate inventory recording UID at line %d' % line_number)
            seen.add(uid)
            current = by_uid[uid]
            if any(row.get(key) != value for key, value in current.items()):
                raise ValueError('Inventory source/spec fingerprint is stale at line %d: %s' % (line_number, uid))
            observed_fingerprints[uid] = _source_fingerprint(row)
            if row.get('valid') is False:
                if row.get('error') != EXPECTED_ERROR or row['source_file'] not in known_sources:
                    raise ValueError('Unrecognized TUEG header error must block: %s / %s' % (row['source_file'], row.get('error')))
                errors.append(row)
                continue
            if row.get('valid') is not True or not row.get('header') or not row.get('selected_channel_names'):
                raise ValueError('Incomplete valid-header evidence at line %d' % line_number)
            header = row['header']
            duration = float(header['duration_seconds'])
            if header.get('truncated') or not math.isfinite(duration) or duration <= 0:
                raise ValueError('Invalid or truncated valid-header record at line %d' % line_number)
    if len(seen) != EXPECTED_CANDIDATE_COUNT or seen != set(by_uid):
        raise ValueError('Full inventory does not cover the current TUEG manifest exactly')
    if len(errors) != 2 or {row['source_file'] for row in errors} != known_sources:
        raise ValueError('Header errors are not exactly the two identified bipolar files')
    if _aggregate_fingerprint(current_fingerprints) != _aggregate_fingerprint(observed_fingerprints):
        raise ValueError('Full inventory/current source fingerprint mismatch')
    # Ear/mastoid labels and T1/T2 are admitted only as explicit bipolar endpoints.
    allowed_names = standard_channel_names() | {'A1', 'A2', 'M1', 'M2', 'T1', 'T2'}
    for source in sorted(known_sources):
        _fresh_bad_header(by_source[source], allowed_names)
    return [spec for spec in specs if (str(spec['subject_id']), str(spec['session_id'])) != excluded_session]
