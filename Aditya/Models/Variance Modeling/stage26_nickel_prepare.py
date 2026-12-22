"""Nickel et al. (2022) broadband preprocessing + the same features as Stage 25.

Fixed energies for everyone: 3.0 J (low) and 3.5 J (high), 80 trials each over
four runs. Cues manipulate expectation (75/25), so each trial records its cue.
Preprocessing deliberately matches stage25_munich_prepare (same lab, amplifier,
cap and reference): 0.5-120 Hz, 50 Hz notch, 500 Hz, label-blind bad-channel
interpolation, FCz restored, average reference, 25-component ICA with Fp1/Fp2
ocular proxies, epochs -1..1 s around actual Laser markers. Runs are filtered
separately and concatenated before bad-channel detection and ICA.

Per-person caches live outside OneDrive; raw files of a person are deleted once
their features are written (pass --keep-raw to retain them).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import json
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parent
for key, folder in [('NUMBA_CACHE_DIR', '.numba-cache'), ('MPLCONFIGDIR', '.mpl-cache')]:
    os.environ.setdefault(key, str(ROOT / folder))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import mne
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from stage23_bsv86_prepare import markers
import stage25_munich_prepare as munich
from stage26_fetch_nickel import DATA, OUT

CACHE = DATA.parent / 'nickel_cache'
SUBJECTS = CACHE / 'subjects'
munich.OUT = CACHE  # extract_features writes to OUT/'subjects'
CHANNELS = munich.CHANNELS
ENERGIES = {1: 3.0, 2: 3.5}
# Event dictionary (task-cueing_events.json): S1 liLE, S2 hiLE, S3 hiHE, S4 liHE.
CONDITIONS = {1: (1, 'LE'), 2: (2, 'LE'), 3: (2, 'HE'), 4: (1, 'HE')}


def trial_table(vmrk, run, start_order):
    person = re.search(r'(sub-\d+)', vmrk.name)[1]
    rows, pending, catch_pending = [], None, False
    for kind, desc, sample in markers(vmrk):
        if kind == 'Stimulus' and re.fullmatch(r'S\s*[1234]', desc):
            if pending is not None:
                raise ValueError(f'Condition code without laser: {vmrk}')
            pending = int(desc[-1]), sample
        elif kind == 'Laser' and re.fullmatch(r'L\s*1', desc):
            if pending is None:
                raise ValueError(f'Laser without condition code: {vmrk}')
            code, command = pending
            level, cue = CONDITIONS[code]
            rows.append(dict(global_subject='nickel_' + person, session=1, subject_session=f'nickel_{person}',
                dataset='nickel2022', run=run, condition_code=code, intensity_level=level,
                laser_power=ENERGIES[level], laser_energy_j=ENERGIES[level], expectation_cue=cue,
                cue_congruent=(level == 2) == (cue == 'HE'), laser_sample_run=sample, command_sample=command,
                rating=np.nan, rating_sample=np.nan, rating_count=0, rating_ambiguous=False, catch_trial=False))
            pending = None
        elif kind == 'Stimulus' and re.fullmatch(r'S\s*8', desc) and rows:
            rows[-1]['catch_trial'] = True
        elif kind == 'Comment' and rows and re.fullmatch(r'\d+(\.\d+)?', desc):
            row = rows[-1]
            if row['rating_count'] and row['rating'] != float(desc):
                row['rating_ambiguous'] = True
            row['rating'], row['rating_sample'] = float(desc), sample
            row['rating_count'] += 1
    if pending is not None or not 36 <= len(rows) <= 40:
        raise ValueError(f'Unexpected laser count {len(rows)}: {vmrk}')
    d = pd.DataFrame(rows)
    d['trial_order'] = start_order + np.arange(len(d))
    d['onset_run_s'] = d.laser_sample_run / 1000
    d['previous_isi_s'] = d.onset_run_s.diff()  # NaN at each run start
    d['command_to_laser_s'] = (d.laser_sample_run - d.command_sample) / 1000
    d['rating_latency_s'] = (d.rating_sample - d.laser_sample_run) / 1000
    return d


def session_table(person):
    parts, order = [], 1
    for run in [1, 2, 3, 4]:
        t = trial_table(DATA / f'{person}_task-cueing_run-{run}_eeg.vmrk', run, order)
        order += len(t)
        parts.append(t)
    d = pd.concat(parts, ignore_index=True)
    d['epoch'] = np.arange(len(d))
    d['previous_intensity'] = d.intensity_level.shift()
    d.loc[d.run != d.run.shift(), 'previous_intensity'] = np.nan
    d['trial_fraction'] = (d.trial_order - 1) / max(1, len(d) - 1)
    d['half'] = np.where(d.run <= 2, 'early', 'late')
    d['block'] = d.run
    d['rating_raw'] = d.rating
    d['rating_out_of_range'] = d.rating.notna() & ~d.rating.between(0, 100)
    d.loc[d.rating_ambiguous | d.rating_out_of_range, 'rating'] = np.nan
    counts = d.groupby('intensity_level').size().reindex([1, 2], fill_value=0)
    if not counts.between(70, 80).all():
        raise ValueError(f'Unexpected dose counts {counts.to_dict()}: {person}')
    return d


def load_run(person, run, log):
    header = DATA / f'{person}_task-cueing_run-{run}_eeg.vhdr'
    info = json.loads(header.with_suffix('.json').read_text())
    if info['SamplingFrequency'] != 1000 or info['SoftwareFilters']['low_pass']['cutoff'] != '250 Hz':
        raise ValueError('Acquisition metadata mismatch')
    channels = pd.read_csv(DATA / f'{person}_task-cueing_run-{run}_channels.tsv', sep='\t')
    with contextlib.redirect_stdout(log):
        raw = mne.io.read_raw_brainvision(header, preload=True, verbose='ERROR')
        raw.pick(channels.loc[channels.type == 'EEG', 'name'].tolist())
        raw.set_channel_types({c: 'eeg' for c in raw.ch_names}, verbose='ERROR')
        raw.set_montage('standard_1005', on_missing='raise', verbose='ERROR')
        raw.filter(.5, 120, method='iir', iir_params={'order': 4, 'ftype': 'butter'}, verbose='ERROR')
        raw.notch_filter([50], method='iir', verbose='ERROR')
        raw.resample(500, verbose='ERROR')
        # Runs can differ in amplifier resolution (calibration); data are already
        # in volts, so rebuild as a plain array to allow concatenation.
        info = raw.info.copy()
        with info._unlock():
            for ch in info['chs']:
                ch['cal'], ch['range'] = 1., 1.
        raw = mne.io.RawArray(raw.get_data(), info, verbose='ERROR')
    return raw


def process(person, keep_raw=False):
    dest = SUBJECTS / f'{person}.npz'
    complete = SUBJECTS / f'{person}_complete.json'
    if complete.exists():
        return person, 'cached'
    with threadpool_limits(limits=1), (SUBJECTS / f'{person}.log').open('a', encoding='utf-8') as log:
        meta = session_table(person)
        if not dest.exists():
            runs = [load_run(person, run, log) for run in [1, 2, 3, 4]]
            offsets = np.cumsum([0] + [r.n_times for r in runs[:-1]])
            with contextlib.redirect_stdout(log):
                raw = mne.concatenate_raws(runs, verbose='ERROR')
                sd = raw.get_data(reject_by_annotation='omit').std(axis=1)
                logs = np.log(np.maximum(sd, 1e-15))
                mad = np.median(abs(logs - np.median(logs))) * 1.4826
                bad = (sd < 1e-9) | (abs(logs - np.median(logs)) > max(6 * mad, 1.5))
                bad_names = [raw.ch_names[i] for i in np.flatnonzero(bad)]
                if len(bad_names) > 8:
                    raise ValueError(f'Too many bad channels: {bad_names}')
                raw.info['bads'] = bad_names
                if bad_names:
                    raw.interpolate_bads(reset_bads=True, verbose='ERROR')
                raw = mne.add_reference_channels(raw, ['FCz'], copy=False)
                raw.set_montage('standard_1005', verbose='ERROR')
                raw.set_eeg_reference('average', projection=False, verbose='ERROR')
                fit = raw.copy().filter(1, None, method='iir', verbose='ERROR')
                ica = mne.preprocessing.ICA(n_components=25, method='fastica', random_state=25,
                    max_iter=500, fit_params={'tol': .001})
                ica.fit(fit, picks='eeg', decim=5, reject_by_annotation=True, verbose='ERROR')
                excluded, _ = ica.find_bads_eog(fit, ch_name=['Fp1', 'Fp2'], threshold=.5,
                    measure='correlation', verbose='ERROR')
                ica.exclude = sorted(set(map(int, excluded)))
                ica.apply(raw, verbose='ERROR')
                del fit
                samples = np.rint(meta.laser_sample_run.to_numpy() * .5).astype(int) + offsets[meta.run.to_numpy() - 1]
                events = np.c_[samples, np.zeros(len(meta), int), meta.intensity_level.to_numpy()]
                ep = mne.Epochs(raw, events, event_id={str(i): i for i in ENERGIES}, tmin=-1, tmax=.998,
                    baseline=(-1, -.002), picks='eeg', preload=True, reject_by_annotation=False, verbose='ERROR')
                if len(ep) != len(meta):
                    raise ValueError('Epoch boundary loss')
                all_x = ep.get_data(copy=True) * 1e6
                meta['peak_abs_uv'] = abs(all_x).max(axis=(1, 2))
                meta['peak_to_peak_uv'] = np.ptp(all_x, axis=-1).max(axis=1)
                meta['qc_keep'] = meta.peak_abs_uv <= 150
                meta['qc_keep_100uv'] = meta.peak_abs_uv <= 100
                ep.pick(CHANNELS).reorder_channels(CHANNELS)
                x = (ep.get_data(copy=True) * 1e6).astype(np.float32)
                with dest.with_suffix('.partial.npz').open('wb') as stream:
                    np.savez_compressed(stream, X=x, power=meta.laser_power.to_numpy(),
                        dataset=meta.dataset.to_numpy(str), global_subject=meta.global_subject.to_numpy(str),
                        epoch=meta.epoch.to_numpy(), ch_names=np.array(CHANNELS), sfreq=500., tmin=-1.)
                meta.to_csv(dest.with_name(dest.stem + '_metadata.csv'), index=False)
                qc = {'bad_channels': bad_names, 'ica_excluded': ica.exclude, 'ica_iterations': int(ica.n_iter_),
                      'ica_converged': bool(ica.n_iter_ < 500), 'n_keep_150uv': int(meta.qc_keep.sum()),
                      'n_keep_100uv': int(meta.qc_keep_100uv.sum()), 'ocular_proxy': 'Fp1/Fp2 correlation > .5',
                      'analysis_band_hz': [.5, 120], 'sfreq': 500, 'reference': 'average with restored FCz'}
                dest.with_name(dest.stem + '_qc.json').write_text(json.dumps(qc, indent=2))
                dest.with_suffix('.partial.npz').replace(dest)
                del raw, ep, all_x, x, runs
        else:
            meta = pd.read_csv(dest.with_name(dest.stem + '_metadata.csv'))
        munich.extract_features(dest, meta, '1s', log)
        complete.write_text(json.dumps({'id': person, 'time': time.time()}))
    if not keep_raw:
        for f in DATA.glob(f'{person}_task-*'):
            f.unlink()
    return person, int(meta.qc_keep.sum())


def ready(person):
    need = [f'{person}_task-cueing_run-{r}_{s}' for r in [1, 2, 3, 4]
            for s in ['eeg.eeg', 'eeg.vhdr', 'eeg.vmrk', 'eeg.json', 'channels.tsv']]
    return all((DATA / n).exists() for n in need)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch', action='store_true', help='keep polling while the download runs')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--keep-raw', action='store_true')
    ap.add_argument('--subjects', nargs='*')
    args = ap.parse_args()
    SUBJECTS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    inventory = json.loads((OUT / 'inventory.json').read_text())
    people = sorted({f['attributes']['name'].split('_')[0] for f in inventory if f['attributes']['name'].startswith('sub-')})
    if args.subjects:
        people = [p for p in people if p in args.subjects]
    failed, active = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            for person in people:
                if len(active) >= args.workers:
                    break
                if person in failed or person in active or (SUBJECTS / f'{person}_complete.json').exists():
                    continue
                if ready(person):
                    active[person] = pool.submit(process, person, args.keep_raw)
            for person, job in list(active.items()):
                if job.done():
                    try:
                        print('Processed', job.result(), flush=True)
                    except Exception as exc:
                        import traceback
                        traceback.print_exc()
                        failed[person] = repr(exc)
                        (SUBJECTS / f'{person}_error.txt').write_text(repr(exc))
                    del active[person]
            done = [p for p in people if (SUBJECTS / f'{p}_complete.json').exists()]
            if not active and (len(done) + len(failed) == len(people) or not args.watch):
                (OUT / 'processing_status.json').write_text(json.dumps({'complete': len(done),
                    'failed': failed, 'people': len(people)}, indent=2))
                return
            time.sleep(5)


if __name__ == '__main__':
    main()
