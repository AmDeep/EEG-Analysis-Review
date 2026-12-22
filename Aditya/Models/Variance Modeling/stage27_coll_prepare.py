"""ds006897 (Coll lab, contact heat) preprocessing + the same features as Stages 25/26.

Two individually calibrated temperatures (low_pain / high_pain), 80 trials each,
crossed with rhythmic visual stimulation (control, 10, 20, 40 Hz; 20 trials per
cell). Epochs are time-locked to the thermode STIMULATE trigger ("CN/Lo",
"40/Hi", ...); flicker starts ~6 s earlier, so baseline and response windows
both contain the same flicker and baseline normalization cancels most of the
steady-state visual response. Preprocessing matches Stage 25 except: data are
already 500 Hz (no resampling) and mains is 60 Hz (single 60 Hz notch; 120 Hz is at the low-pass edge).
Ratings are 0-10 (0.5 steps). Raw files are deleted once features exist.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import json
import os
from pathlib import Path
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

import stage25_munich_prepare as munich
from stage27_fetch_coll import DATA, OUT

CACHE = DATA.parent / 'coll_cache'
SUBJECTS = CACHE / 'subjects'
munich.OUT = CACHE
CHANNELS = munich.CHANNELS
TRIAL = r'^(CN|10|20|40)/(Lo|Hi)$'


def trial_table(person):
    e = pd.read_csv(DATA / f'{person}_task-eegsvr_events.tsv', sep='\t')
    p = e[e.trial_type.str.match(TRIAL)].copy().reset_index(drop=True)
    parts = p.trial_type.str.extract(TRIAL)
    level = parts[1].map({'Lo': 1, 'Hi': 2})
    if not (level == p.temp_condition.map({'low_pain': 1, 'high_pain': 2})).all():
        raise ValueError(f'Marker/temperature condition mismatch: {person}')
    temperature = np.where(level == 1, p['low'], p['high']).astype(float)
    d = pd.DataFrame(dict(global_subject='coll_' + person, session=1, subject_session='coll_' + person,
        dataset='coll2026', epoch=np.arange(len(p)), trial_order=np.arange(1, len(p) + 1),
        intensity_level=level, laser_power=temperature, temperature_c=temperature,
        flicker=parts[0].replace({'CN': 'control'}), sample=p['sample'].astype(int), onset_s=p.onset,
        rating_raw=pd.to_numeric(p.subResponse, errors='coerce')))
    counts = d.groupby('intensity_level').size().reindex([1, 2], fill_value=0)
    if not counts.between(70, 80).all():
        raise ValueError(f'Unexpected trial counts {counts.to_dict()}: {person}')
    d['rating_out_of_range'] = d.rating_raw.notna() & ~d.rating_raw.between(0, 10)
    d['rating'] = d.rating_raw.where(~d.rating_out_of_range)
    d['previous_isi_s'] = d.onset_s.diff()
    d['previous_intensity'] = d.intensity_level.shift()
    d['trial_fraction'] = (d.trial_order - 1) / max(1, len(d) - 1)
    d['half'] = np.where(d.trial_order <= len(d) / 2, 'early', 'late')
    d['temperature_gap_c'] = float(p['high'].iloc[0] - p['low'].iloc[0])
    return d


def process(person, keep_raw=False):
    dest = SUBJECTS / f'{person}.npz'
    long_dest = SUBJECTS / f'{person}_3s.npz'
    complete = SUBJECTS / f'{person}_complete.json'
    if complete.exists():
        return person, 'cached'
    header = DATA / f'{person}_task-eegsvr_eeg.vhdr'
    with threadpool_limits(limits=1), (SUBJECTS / f'{person}.log').open('a', encoding='utf-8') as log:
        meta = trial_table(person)
        if not dest.exists() or not long_dest.exists():
            # Deterministic (fixed ICA seed), so rerunning for the 3 s check reproduces the 1 s epochs.
            info = json.loads(header.with_suffix('.json').read_text())
            if info['PowerLineFrequency'] != 60:
                raise ValueError('Acquisition metadata mismatch')
            # eeg.json says 500 Hz for everyone, but some headers (sub-044..049) are 1000 Hz;
            # trust the header, resample to 500 Hz, and place epochs by onset time.
            with contextlib.redirect_stdout(log):
                raw = mne.io.read_raw_brainvision(header, preload=True, verbose='ERROR')
                raw.set_channel_types({c: 'eeg' for c in raw.ch_names}, verbose='ERROR')
                raw.set_annotations(None)
                raw.set_montage('standard_1005', on_missing='raise', verbose='ERROR')
                raw.filter(.5, 120, method='iir', iir_params={'order': 4, 'ftype': 'butter'}, verbose='ERROR')
                raw.notch_filter([60], method='iir', verbose='ERROR')
                recorded_sfreq = raw.info['sfreq']
                if recorded_sfreq != 500:
                    raw.resample(500, verbose='ERROR')
                # Some released recordings end before their event log does (sub-050: EEG
                # stops at ~2338 s, events run to ~4237 s). Keep trials whose full -3..3 s
                # window is recorded, for both windows, and report how many were lost.
                inside = (meta.onset_s - 3 >= 0) & (meta.onset_s + 3 < raw.times[-1])
                n_outside = int((~inside).sum())
                meta = meta[inside].reset_index(drop=True)
                sd = raw.get_data().std(axis=1)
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
                ica.fit(fit, picks='eeg', decim=5, verbose='ERROR')
                excluded, _ = ica.find_bads_eog(fit, ch_name=['Fp1', 'Fp2'], threshold=.5,
                    measure='correlation', verbose='ERROR')
                ica.exclude = sorted(set(map(int, excluded)))
                ica.apply(raw, verbose='ERROR')
                del fit
                events = np.c_[np.rint(meta.onset_s.to_numpy() * 500).astype(int), np.zeros(len(meta), int), meta.intensity_level.to_numpy()]
                ep = mne.Epochs(raw, events, event_id={'1': 1, '2': 2}, tmin=-1, tmax=.998, baseline=(-1, -.002),
                    picks='eeg', preload=True, reject_by_annotation=False, verbose='ERROR')
                if len(ep) != len(meta):
                    raise ValueError('Epoch boundary loss')
                # Secondary contact-heat window: heat lasts seconds and the original paper used 0-5 s,
                # so also keep -3..0 s baseline vs 0..3 s response (flicker is on throughout both).
                long_ep = mne.Epochs(raw, events, event_id={'1': 1, '2': 2}, tmin=-3, tmax=2.998, baseline=(-3, -.002),
                    picks='eeg', preload=True, reject_by_annotation=False, verbose='ERROR')
                if len(long_ep) != len(meta):
                    raise ValueError('Long-epoch boundary loss')
                long_x = long_ep.get_data(copy=True) * 1e6
                meta['qc_keep_3s'] = abs(long_x).max(axis=(1, 2)) <= 150
                long_ep.pick(CHANNELS).reorder_channels(CHANNELS)
                with long_dest.with_suffix('.partial.npz').open('wb') as stream:
                    np.savez_compressed(stream, X=(long_ep.get_data(copy=True) * 1e6).astype(np.float32),
                        power=meta.laser_power.to_numpy(), dataset=meta.dataset.to_numpy(str),
                        global_subject=meta.global_subject.to_numpy(str), epoch=meta.epoch.to_numpy(),
                        ch_names=np.array(CHANNELS), sfreq=500., tmin=-3.)
                long_dest.with_suffix('.partial.npz').replace(long_dest)
                del long_ep, long_x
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
                      'analysis_band_hz': [.5, 120], 'notch_hz': [60], 'sfreq': 500, 'recorded_sfreq': recorded_sfreq, 'n_trials_outside_recording': n_outside,
                      'reference': 'average with restored FCz'}
                dest.with_name(dest.stem + '_qc.json').write_text(json.dumps(qc, indent=2))
                if dest.exists():
                    dest.unlink()
                dest.with_suffix('.partial.npz').replace(dest)
                del raw, ep, all_x, x
        else:
            meta = pd.read_csv(dest.with_name(dest.stem + '_metadata.csv'))
        munich.extract_features(dest, meta, '1s', log)
        munich.extract_features(long_dest, meta, '3s', log)
        complete.write_text(json.dumps({'id': person, 'time': time.time()}))
    if not keep_raw:
        for f in DATA.glob(f'{person}_task-*'):
            f.unlink()
    return person, int(meta.qc_keep.sum())


def ready(person):
    return all((DATA / f'{person}_task-eegsvr_{s}').exists()
               for s in ['eeg.eeg', 'eeg.vhdr', 'eeg.vmrk', 'eeg.json', 'events.tsv'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--keep-raw', action='store_true')
    ap.add_argument('--subjects', nargs='*')
    args = ap.parse_args()
    SUBJECTS.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((OUT / 'inventory.json').read_text())
    people = sorted({f['key'].split('/')[1] for f in inventory if f['key'].split('/')[1].startswith('sub-')})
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
