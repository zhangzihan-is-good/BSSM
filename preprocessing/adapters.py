"""Read-only continuous-recording adapters.

No adapter downloads, unpacks, changes raw files, or substitutes trial caches.
Archives must be unpacked separately under ``raw/<dataset_id>/``. All
readers return calibrated EEG in microvolts. Unknown channel locations are
dropped, never guessed.
"""
from __future__ import annotations

import hashlib
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    from .core import select_channels
except ImportError:
    from core import select_channels

DATASET_IDS = ("tuab", "tusz", "tueg", "emobrain", "seed", "bi2015a",
               "trujillo", "siena", "chisco", "grasp", "eegmmi",
               "kaya2018", "shu", "dreyer2023", "wrc2019", "bciciv1")
SOURCE_COUNTS = {"tuab": 2993, "tusz": 7158, "tueg": 68178}
CORPUS = {name: 1 if i < 9 else 2 for i, name in enumerate(DATASET_IDS)}
LINE_FREQ = {name: (60 if name in {"tuab", "tusz", "tueg", "trujillo", "eegmmi"} else 50)
             for name in DATASET_IDS}
_FILE_ENTRIES = {}
INVADER_CHANNELS = "FP1 FP2 AFZ F7 F3 F4 F8 FC5 FC1 FC2 FC6 T7 C3 CZ C4 T8 CP5 CP1 CP2 CP6 P7 P3 PZ P4 P8 PO7 O1 OZ O2 PO8 PO9 PO10".split()


def _id(dataset_id):
    value = str(dataset_id).lower()
    if value not in DATASET_IDS:
        raise ValueError("Unsupported pretraining dataset_id: %s" % value)
    return value


def _walk_files(root, suffix):
    root = Path(root)
    if not root.is_dir():
        return
    pending = [root]
    while pending:
        base = pending.pop()
        with os.scandir(base) as stream:
            entries = sorted(stream, key=lambda e: e.name)
        directories = []
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                directories.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                path = Path(entry.path)
                if path.suffix.lower() in suffix:
                    _FILE_ENTRIES[str(path)] = entry
                    yield path
        pending.extend(reversed(directories))


def _source_stat(path):
    entry = _FILE_ENTRIES.pop(str(path), None)
    return entry.stat(follow_symlinks=False) if entry is not None else path.stat()


def edf_file_header(path):
    """Parse only EDF/BDF fixed headers, including per-channel sampling/units.

    The header reader does not assume auxiliary and EEG sampling rates match.
    ``sfreq``/``n_samples`` use the maximum non-annotation sampling frequency;
    per-channel values are supplied for precise EEG-only accounting.
    """
    path = Path(path)
    with path.open("rb") as stream:
        fixed = stream.read(256)
        if len(fixed) != 256:
            raise ValueError("Truncated EDF/BDF header: %s" % path)
        if fixed[:3] == b"GDF":
            raise ValueError("GDF needs its dedicated MNE header reader")
        header_bytes = int(fixed[184:192].strip())
        n_records = int(fixed[236:244].strip())
        record_seconds = float(fixed[244:252].strip())
        n_channels = int(fixed[252:256].strip())
        if n_channels < 1 or header_bytes < 256 + 256 * n_channels or record_seconds <= 0:
            raise ValueError("Invalid EDF/BDF dimensions: %s" % path)
        variable = stream.read(256 * n_channels)
    if len(variable) != 256 * n_channels:
        raise ValueError("Truncated EDF/BDF channel header: %s" % path)
    offset = 0
    def field(width):
        nonlocal offset
        result = [variable[offset + j * width:offset + (j + 1) * width].decode("latin1").strip()
                  for j in range(n_channels)]
        offset += width * n_channels
        return result
    names = field(16)
    transducers = field(80)
    units = field(8)
    physical_min = [float(x) for x in field(8)]
    physical_max = [float(x) for x in field(8)]
    digital_min = [int(x) for x in field(8)]
    digital_max = [int(x) for x in field(8)]
    prefilters = field(80)
    samples_per_record = [int(x) for x in field(8)]
    field(32)
    bytes_per_sample = 3 if fixed[:1] == b"\xff" or path.suffix.lower() == ".bdf" else 2
    record_bytes = bytes_per_sample * sum(samples_per_record)
    file_size = path.stat().st_size
    inferred_records = False
    if n_records < 0:
        if (file_size - header_bytes) % record_bytes:
            raise ValueError("Unknown record count with partial EDF/BDF record")
        n_records = (file_size - header_bytes) // record_bytes
        inferred_records = True
    freqs = [x / record_seconds for x in samples_per_record]
    signal_indices = [i for i, name in enumerate(names) if "annotation" not in name.lower()]
    sfreq = max(freqs[i] for i in signal_indices)
    duration = n_records * record_seconds
    expected = header_bytes + record_bytes * n_records
    return {"sfreq": sfreq, "n_samples": int(round(sfreq * duration)),
            "n_channels": n_channels, "channel_names": names, "units": units,
            "sampling_rates": freqs, "samples_per_record": samples_per_record,
            "n_records": n_records, "record_seconds": record_seconds,
            "duration_seconds": duration, "data_bytes": file_size,
            "header_bytes": header_bytes, "expected_bytes": expected,
            "size_matches_header": file_size == expected, "truncated": file_size < expected,
            "record_count_inferred": inferred_records, "transducers": transducers,
            "physical_min": physical_min, "physical_max": physical_max,
            "digital_min": digital_min, "digital_max": digital_max,
            "prefilters": prefilters, "unit": "header_per_channel"}


def cnt_file_header(path):
    """Read Neuroscan CNT v3 metadata without reading waveform payloads."""
    path = Path(path)
    with path.open("rb") as stream:
        fixed = stream.read(900)
        if len(fixed) < 900 or not fixed[:20].startswith(b"Version"):
            raise ValueError("Unrecognized Neuroscan CNT header")
        n_channels = struct.unpack_from("<H", fixed, 370)[0]
        sfreq = struct.unpack_from("<H", fixed, 376)[0]
        event_offset = struct.unpack_from("<i", fixed, 886)[0]
        labels = []
        for _ in range(n_channels):
            channel = stream.read(75)
            if len(channel) != 75:
                raise ValueError("Truncated CNT channel table")
            labels.append(channel[:10].split(b"\x00")[0].decode("latin1").strip())
    data_start = 900 + 75 * n_channels
    if event_offset <= data_start or event_offset > path.stat().st_size:
        raise ValueError("CNT event offset invalid for int32 waveform")
    samples, remainder = divmod(event_offset - data_start, 4 * n_channels)
    if remainder:
        raise ValueError("CNT int32 sample layout is not integral")
    return {"sfreq": float(sfreq), "n_samples": samples, "n_channels": n_channels,
            "channel_names": labels, "unit": "CNT_calibrated_by_MNE",
            "duration_seconds": samples / sfreq, "data_bytes": path.stat().st_size,
            "event_offset": event_offset, "data_format": "int32"}


def enumerate_recordings(raw_root, dataset_id):
    """Return a deterministic list of continuous recordings, without loading EEG.

    TUEG reference-only screening is performed here.  The caller MUST additionally
    exclude TUAB/TUSZ patient IDs and draw complete sessions with a fixed seed.
    Pretraining and downstream IDs have disjoint enumerators.
    """
    dataset_id = _id(dataset_id)
    raw_root = Path(raw_root)
    original = raw_root
    downloads = raw_root
    dataset_files = None
    def source_files(suffix, tokens):
        nonlocal dataset_files
        if dataset_files is None:
            dedicated = raw_root / dataset_id
            # Scan only this dataset directory.
            if dedicated.is_dir():
                dataset_files = list(_walk_files(dedicated, {".edf", ".bdf", ".gdf", ".mat", ".cnt"}))
            else:
                dataset_files = []
        return [p for p in dataset_files if p.suffix.lower() in suffix
                and any(token in str(p).lower() for token in tokens)]
    if dataset_id == "tuab":
        paths = source_files({".edf"}, ["tuh_eeg_abnormal", "/tuab/"])
        paths += list(_walk_files(original / "tuab", {".edf"}))
    elif dataset_id == "tusz":
        paths = source_files({".edf"}, ["tuh_eeg_seizure", "/tusz/"])
        paths += list(_walk_files(original / "tusz", {".edf"}))
    elif dataset_id == "tueg":
        all_tueg_paths = list(_walk_files(original / "tueg", {".edf"}))
        paths = [p for p in all_tueg_paths
                 if re.search(r"(?:^|/)(?:\d+_)?tcp_(?:ar|le)(?:_a)?(?:/|$)", p.as_posix(), re.I)]
    elif dataset_id == "emobrain":
        paths = list(_walk_files(original / "emobrain", {".bdf"}))
    elif dataset_id == "seed":
        # Never mix French/German variants or official trial-cut MATs with raw CNT.
        paths = list(_walk_files(downloads / "seed", {".cnt"}))
    elif dataset_id == "bi2015a":
        paths = [p for p in source_files({".mat"}, ["invader", "bi2015a"])
                 if re.search(r"subject[_-]\d+", p.name, re.I) and p.name.lower() != "header.mat"]
    elif dataset_id == "trujillo":
        paths = source_files({".bdf"}, ["trujillo"])
    elif dataset_id == "siena":
        paths = source_files({".edf"}, ["siena"])
    elif dataset_id == "chisco":
        paths = [p for p in _walk_files(downloads / "chisco", {".edf"})
                 if "task-imagine" in p.name]
    elif dataset_id == "grasp":
        paths = [p for p in _walk_files(original / "grasp", {".mat"}) if p.name.startswith("HS_")]
        paths += [p for p in source_files({".mat"}, ["grasp", "p9"]) if p.name.startswith("HS_")]
    elif dataset_id == "eegmmi":
        paths = list(_walk_files(original / "eegmmi", {".edf"}))
    elif dataset_id == "kaya2018":
        paths = [p for p in _walk_files(downloads / "kaya2018", {".mat"})
                 if re.search(r"-Subject[A-M]-", p.name)]
    elif dataset_id == "shu":
        paths = [p for p in source_files({".edf"}, ["/shu/", "shu.", "ma2022"])
                 if re.search(r"sub-\d+_ses-\d+", p.name)]
    elif dataset_id == "dreyer2023":
        paths = source_files({".gdf"}, ["dreyer", "bci database"])
    elif dataset_id == "wrc2019":
        paths = [p for p in source_files({".bdf"}, ["wbcic", "yang2025", "wrc2019"])
                 if p.name.lower() == "data.bdf" and "sourcedata" in p.as_posix().lower()]
    elif dataset_id == "bciciv1":
        paths = [p for p in _walk_files(original / "bciciv1", {".mat"})
                 if re.match(r"BCICIV_(?:calib|eval)_ds1[a-g]_1000Hz", p.stem, re.I)]
    else:
        raise AssertionError(dataset_id)
    specs = []
    seen = set()
    paths = sorted(set(paths))
    if dataset_id in SOURCE_COUNTS and len(paths) != SOURCE_COUNTS[dataset_id]:
        raise ValueError("%s requires %d source recordings; found %d" %
                         (dataset_id, SOURCE_COUNTS[dataset_id], len(paths)))
    # A bounded thread pool avoids
    # repeating synchronous lstat/stat calls for each of tens of thousands of EDFs.
    if len(paths) > 1000:
        with ThreadPoolExecutor(max_workers=16) as pool:
            source_stats = list(pool.map(_source_stat, paths))
    else:
        source_stats = [_source_stat(path) for path in paths]
    for path, source_info in zip(paths, source_stats):
        subject, session = _subject_session(dataset_id, path)
        identity = "%s/%s" % (dataset_id, path.name)
        if dataset_id in {"wrc2019", "tueg", "tuab", "tusz"}:
            identity = "%s/%s/%s/%s" % (dataset_id, subject, session, path.name)
        if identity in seen:
            raise ValueError("Duplicate recording representation requires explicit review: %s" % identity)
        seen.add(identity)
        uid = "%s_%s_%s_%s" % (dataset_id, subject, session,
                                  hashlib.sha256(identity.encode()).hexdigest()[:12])
        reader = "mne" if path.suffix.lower() in {".edf", ".bdf", ".gdf", ".cnt"} else dataset_id
        specs.append({"recording_uid": re.sub(r"[^A-Za-z0-9_.-]", "_", uid),
                      "dataset_id": dataset_id, "corpus": CORPUS[dataset_id],
                      "subject_id": subject, "session_id": session,
                      "source_file": str(path), "line_freq": LINE_FREQ[dataset_id],
                      "reader": reader, "source_size": source_info.st_size,
                      "source_mtime_ns": source_info.st_mtime_ns,
                      "reference_only_path_check": dataset_id == "tueg"})
    return specs


def _subject_session(dataset_id, path):
    text, stem = path.as_posix(), path.stem
    if dataset_id in {"tuab", "tusz", "tueg"}:
        match = re.search(r"([a-z0-9]{8})_(s\d+)_t\d+", stem, re.I)
        if not match:
            raise ValueError("Unknown TUH patient/session identity: %s" % path)
        session = next((p for p in path.parts if re.fullmatch(r"s\d+_\d{4}", p)), match[2])
        return match[1], session
    if dataset_id == "emobrain":
        match = re.search(r"Part(\d+).*SES(\d+)", stem, re.I)
        if match:
            return "P%02d" % int(match[1]), "S%02d" % int(match[2])
    elif dataset_id == "seed":
        match = re.match(r"(\d+)_(\d+)", stem)
        if match:
            return "S%02d" % int(match[1]), match[2]
    elif dataset_id == "bi2015a":
        match = re.search(r"subject[_-](\d+)", stem, re.I)
        if match:
            session = re.search(r"session[_-](\d+)", stem, re.I)
            return "S%02d" % int(match[1]), "S%02d" % int(session[1]) if session else "baseline"
    elif dataset_id == "trujillo":
        match = re.search(r"S(\d+)", stem, re.I)
        if match:
            return "S%02d" % int(match[1]), "1"
    elif dataset_id == "siena":
        match = re.search(r"PN\d+", text, re.I)
        if match:
            return match[0].upper(), stem
    elif dataset_id in {"chisco", "shu", "wrc2019"}:
        sub = re.search(r"sub-(\d+)", text)
        ses = re.search(r"ses-?(\d+)", text) if dataset_id == 'wrc2019' else re.search(r"ses-(\d+)", text)
        if sub and ses:
            cohort = ""
            if dataset_id == "wrc2019":
                group = re.search(r"([23])C dataset", text, re.I)
                if not group:
                    raise ValueError("WRC cohort missing; duplicate subject numbers cannot be merged")
                cohort = group[1] + "C_"
            return cohort + "S%03d" % int(sub[1]), "S%02d" % int(ses[1])
    elif dataset_id == "grasp":
        match = re.match(r"HS_P(\d+)_(S\d+|ST)", stem)
        if match:
            return "P%02d" % int(match[1]), match[2]
    elif dataset_id == "eegmmi":
        match = re.match(r"S(\d+)R(\d+)", stem)
        if match:
            return "S%03d" % int(match[1]), "1"
    elif dataset_id == "kaya2018":
        match = re.search(r"Subject([A-M])-(\d+)", stem)
        if match:
            return match[1], match[2]
    elif dataset_id == "dreyer2023":
        match = re.match(r"([ABC]\d+)_", stem)
        if match:
            return match[1], "1"
    elif dataset_id == "bciciv1":
        match = re.search(r"(calib|eval)_ds1([a-g])", stem, re.I)
        if match:
            return match[2].lower(), match[1].lower()
    raise ValueError("Cannot establish subject/session identity: %s (%s)" % (path, dataset_id))


def _finish(data_uv, names, sfreq):
    names = [str(x).strip() for x in np.asarray(names).ravel()]
    data = np.asarray(data_uv)
    if data.ndim != 2 or data.shape[0] != len(names):
        raise ValueError("Continuous EEG must be [channels,samples] with explicit channel names")
    indices, canonical = select_channels(names)
    return {"data_uv": np.asarray(data[indices], dtype=np.float64), "names": canonical,
            "sfreq": float(sfreq)}


def _mne_recording(spec):
    if spec['dataset_id'] == 'shu':
        from shu_reader import read_shu
        return read_shu(spec)
    import mne
    path = Path(spec["source_file"])
    suffix = path.suffix.lower()
    reader = {".edf": mne.io.read_raw_edf, ".bdf": mne.io.read_raw_bdf,
              ".gdf": mne.io.read_raw_gdf, ".cnt": mne.io.read_raw_cnt}[suffix]
    kwargs = {"preload": False, "verbose": "ERROR"}
    if suffix in {".edf", ".bdf"}:
        header = edf_file_header(path)
        if header["truncated"]:
            raise ValueError("Raw EDF/BDF is shorter than its header declares")
        header_names = header["channel_names"]
        cleaned = [name.rstrip(".") for name in header_names] if spec["dataset_id"] == "eegmmi" else header_names
        header_indices, _ = select_channels(cleaned)
        # Select electrodes in the reader, so faster auxiliary channels cannot
        # trigger MNE's implicit interpolation of all EEG before our polyphase step.
        kwargs["include"] = [header_names[i] for i in header_indices]
    if suffix == ".cnt":
        kwargs["data_format"] = "int32"
        kwargs["eog"] = "auto"
    raw = reader(str(path), **kwargs)
    try:
        source_names = list(raw.ch_names)
        names = [name.rstrip(".") for name in source_names] if spec["dataset_id"] == "eegmmi" else source_names
        indices, canonical = select_channels(names)
        units = getattr(raw, "_orig_units", {})
        if suffix in {".edf", ".bdf"}:
            accepted_units = {"uv", "µv", "μv", "mv", "v", "nv"}
            for i in indices:
                value = units.get(source_names[i], "").strip().lower()
                if value not in accepted_units and spec['dataset_id'] != 'wrc2019':
                    raise ValueError("Unknown physical EEG unit for %s: %r" % (source_names[i], value))
            # MNE interpolates heterogeneous EDF channels internally.  The
            # preprocessing requires explicit polyphase resampling; never silently
            # use an auxiliary channel's sampling rate for otherwise slower EEG.
            selected_rates = {header["sampling_rates"][i] for i in header_indices}
            if len(selected_rates) != 1 or abs(next(iter(selected_rates)) - raw.info["sfreq"]) > 1e-8:
                raise ValueError("Selected EEG and MNE stream sampling rates differ; explicit per-rate reader needed")
        if spec['dataset_id'] == 'wrc2019':
            from wrc_units import wrc_to_microvolts
            applied = np.asarray(raw._raw_extras[0].get('units', []), dtype=float)
            if applied.shape != (len(raw.ch_names),):
                raise ValueError('MNE BDF calibration factor alignment unavailable')
            data = wrc_to_microvolts(raw.get_data(picks=indices), path,
                                                [source_names[i] for i in indices], applied[indices])
        else:
            data = raw.get_data(picks=indices) * 1e6  # Recognized-unit MNE readers return SI volts.
        return {"data_uv": np.asarray(data, dtype=np.float64), "names": canonical,
                "sfreq": float(raw.info["sfreq"])}
    finally:
        raw.close()


def read_recording(spec):
    """Load exactly one full continuous recording; no artifact removal or epochs."""
    if spec["reader"] == "mne":
        return _mne_recording(spec)
    from scipy.io import loadmat
    dataset_id = _id(spec["dataset_id"])
    path = Path(spec["source_file"])
    mat = loadmat(path, simplify_cells=True)
    if dataset_id == "grasp":
        obj = mat["hs"]
        eeg = obj["eeg"]
        return _finish(np.asarray(eeg["sig"]).T, eeg["names"], eeg["samplingrate"])
    if dataset_id == "kaya2018":
        obj = mat["o"]
        waveform = np.asarray(obj['data'])
        declared_names = np.asarray(obj['chnames']).ravel()
        if waveform.shape[1] != len(declared_names):
            known_unlabelled = {'CLA-SubjectJ-170504-3St-LRHand-Inter.mat',
                               'CLA-SubjectJ-170508-3St-LRHand-Inter.mat',
                               'CLA-SubjectJ-170510-3St-LRHand-Inter.mat'}
            if path.name not in known_unlabelled or waveform.shape[1] != 22 or len(declared_names) != 21:
                raise ValueError('Kaya signal columns do not match declared electrode labels')
            # These official files omit the last column's name. Preserve only
            # the 21 explicitly named columns; do not invent its location/type.
            waveform = waveform[:, :21]
        return _finish(waveform.T, declared_names, obj["sampFreq"])
    if dataset_id == "bciciv1":
        obj = mat["nfo"]
        return _finish(np.asarray(mat["cnt"], dtype=np.float64).T * 0.1,
                       obj["clab"], obj["fs"])
    if dataset_id == "bi2015a":
        if "DATA" in mat:
            values = np.asarray(mat["DATA"])
            if values.ndim != 2 or values.shape[1] != 35:
                raise ValueError("bi2015a task DATA requires time+32 EEG+2 trigger columns")
            eeg = values[:, 1:33].T
        elif "mat_data" in mat:
            values = np.asarray(mat["mat_data"])
            if values.ndim != 2 or values.shape[1] != 33:
                raise ValueError("bi2015a resting mat_data requires time+32 EEG columns")
            eeg = values[:, 1:33].T
        else:
            raise ValueError("Unknown bi2015a continuous MATLAB schema")
        return _finish(eeg, INVADER_CHANNELS, 512)
    raise ValueError("No continuous MATLAB reader for %s" % dataset_id)


def recording_header(spec):
    """Header metadata for inventory; MATLAB readers require waveform decoding."""
    path = Path(spec["source_file"])
    if spec['dataset_id'] == 'shu':
        from shu_reader import shu_file_header
        return shu_file_header(path)
    suffix = path.suffix.lower()
    if suffix in {".edf", ".bdf"}:
        return edf_file_header(path)
    if suffix == ".cnt":
        return cnt_file_header(path)
    if suffix == ".gdf":
        import mne
        raw = mne.io.read_raw_gdf(path, preload=False, verbose="ERROR")
        try:
            return {"sfreq": float(raw.info["sfreq"]), "n_samples": int(raw.n_times),
                    "n_channels": len(raw.ch_names), "channel_names": list(raw.ch_names),
                    "duration_seconds": float(raw.n_times / raw.info["sfreq"]),
                    "units": getattr(raw, "_orig_units", {}), "data_bytes": path.stat().st_size}
        finally:
            raw.close()
    result = read_recording(spec)
    return {"sfreq": result["sfreq"], "n_samples": result["data_uv"].shape[1],
            "n_channels": len(result["names"]), "channel_names": result["names"],
            "duration_seconds": result["data_uv"].shape[1] / result["sfreq"],
            "unit": "uV", "data_bytes": path.stat().st_size,
            "header_method": "MATLAB waveform decoded to verify nested structure"}
