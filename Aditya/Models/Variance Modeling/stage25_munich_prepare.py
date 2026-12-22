"""Broadband Munich preprocessing and original/expanded/review EEG features.

Each participant/session is cached independently. Epochs use actual Laser
markers, not preceding stimulus commands. No outcomes enter artifact cleaning.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data_munich'
OUT = ROOT / 'stage25_munich'
for key, folder in [('NUMBA_CACHE_DIR', '.numba-cache'), ('MPLCONFIGDIR', '.mpl-cache')]:
    os.environ.setdefault(key, str(ROOT / folder))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from threadpoolctl import threadpool_limits

from stage23_bsv86_prepare import CHANNELS as OLD_CHANNELS, markers
import stage17_extract_features as expanded
import stage18_review_feature_score as review
from stage24_matched_measurements import bandpass, gamma_tfr

CHANNELS = OLD_CHANNELS + ['CPz']
ENERGIES = {1: 2.5, 2: 3.0, 3: 3.5, 4: 4.0}


def trial_table(path):
    ident = re.search(r'(sub-\d+)_ses-(\d+)', path.name)
    person, session = ident[1], int(ident[2])
    parsed=markers(path)
    block,segment=1,0
    rows, pending, command_index, missing_commands = [], None, 0, []
    for kind, desc, sample in parsed:
        if kind=='Stimulus' and re.fullmatch(r'S\s*(8|10|12|14)',desc):
            block={8:1,10:2,12:3,14:4}[int(desc[1:].strip())]
            if block==1:segment+=1
        if kind == 'Stimulus' and re.fullmatch(r'S\s*[1234]', desc):
            if pending is not None:
                missing_commands.append(pending)
            command_index += 1
            pending = int(desc[-1]), sample, command_index
        elif kind == 'Laser' and re.fullmatch(r'L\s*1', desc):
            if pending is None:
                raise ValueError(f'Laser without command: {path}')
            level, command, command_order = pending
            # Habituation follows delivered exposures. Aborted commands and
            # restarted block labels must not create duplicate/reversed order.
            epoch=len(rows)
            order=epoch+1
            rows.append(dict(global_subject='munich_' + person, session=session,
                subject_session=f'munich_{person}_ses-{session}', dataset=f'munich_session{session}',
                epoch=epoch, trial_order=order, intensity_level=level,
                laser_power=ENERGIES[level], laser_energy_j=ENERGIES[level],
                command_order=command_order,recorded_block=block,recorded_segment=segment,
                laser_sample=sample, command_sample=command, rating=np.nan,
                rating_sample=np.nan, rating_count=0, rating_ambiguous=False))
            pending = None
        elif kind == 'Comment' and rows and re.fullmatch(r'\d+(\.\d+)?', desc):
            row = rows[-1]
            if row['rating_count'] and row['rating'] != float(desc):
                row['rating_ambiguous'] = True
            row['rating'] = float(desc)
            row['rating_sample'] = sample
            row['rating_count'] += 1
    if pending:
        missing_commands.append(pending)
    if not 74 <= len(rows) <= 80 or command_index > 90:
        raise ValueError(f'Unexpected laser/command counts {len(rows)}/{command_index}: {path}')
    d = pd.DataFrame(rows)
    counts = d.groupby('intensity_level').size().reindex([1,2,3,4],fill_value=0)
    if not counts.between(14,20).all():
        raise ValueError(f'Unexpected dose counts: {path}')
    d['missing_laser_commands'] = len(missing_commands)
    d['recorded_commands'] = command_index
    d['restart_count'] = max(0,segment-1)
    d['rating_raw'] = d.rating
    d['rating_out_of_range'] = d.rating.notna() & ~d.rating.between(0,100)
    d.loc[d.rating_ambiguous, 'rating'] = np.nan
    d.loc[d.rating_out_of_range,'rating'] = np.nan
    d['onset_s'] = d.laser_sample / 1000
    d['previous_isi_s'] = d.onset_s.diff()
    d['previous_intensity'] = d.intensity_level.shift()
    d['trial_fraction'] = (d.trial_order-1)/max(1,len(d)-1)
    d['half'] = np.where(d.trial_order <= 40, 'early', 'late')
    d['block'] = (d.trial_order-1)//20 + 1
    d['command_to_laser_s'] = (d.laser_sample-d.command_sample)/1000
    d['rating_latency_s'] = (d.rating_sample-d.laser_sample)/1000
    return d


def extract_features(npz, meta, window, log):
    dest = OUT / 'subjects' / f'{npz.stem}_features_{window}.csv'
    if dest.exists():
        return
    exp_path = dest.with_name(dest.stem + '_expanded.csv')
    rv_path = dest.with_name(dest.stem + '_review.csv')
    with contextlib.redirect_stdout(log):
        original_argv = sys.argv
        try:
            sys.argv = ['stage17_extract_features.py', '--input', str(npz), '--output', str(exp_path)]
            expanded.main()
        finally:
            sys.argv = original_argv
        rv = review.extract(npz, rv_path, chunk=80)
    raw = pd.read_csv(exp_path)
    rv = rv.rename(columns={c: 'review_'+c for c in rv if c.startswith('spectral_entropy_')})
    keys = ['dataset', 'global_subject', 'epoch', 'laser_power']
    raw = raw.merge(rv, on=keys, validate='one_to_one')
    raw = raw.copy()  # Consolidate blocks before adding diagnostic columns.
    with np.load(npz) as z:
        x = z['X'].astype(float)
        names = z['ch_names'].tolist()
    cz = x[:, names.index('Cz')]
    half = x.shape[-1]//2
    for suffix, seg in [('baseline', cz[:, :half]), ('response', cz[:, half:])]:
        f, psd = welch(seg, fs=500, nperseg=seg.shape[-1], nfft=2000, axis=-1)
        sel, total = (f>=1)&(f<=4), (f>=1)&(f<=100)
        power = np.trapezoid(psd[:, sel], f[sel], axis=-1)
        raw['delta_power_abs_'+suffix] = power
        raw['delta_power_rel_'+suffix] = power/np.trapezoid(psd[:, total], f[total], axis=-1)
    if window == '1s':
        # Separate predefined fixed-window ERP check; do not tune windows to dose effects.
        erp = bandpass(cz, 500, 1, 30)
        erp -= erp[:, :500].mean(axis=-1, keepdims=True)
        for suffix, offset in [('baseline', 0), ('response', 500)]:
            raw['focused_n2_'+suffix] = -erp[:, offset+112:offset+128].mean(axis=-1)
            raw['focused_p2_'+suffix] = erp[:, offset+180:offset+196].mean(axis=-1)
        b, r = gamma_tfr(x[:, [names.index('Cz')]], 500)
        raw['focused_gamma_'+ 'baseline'] = np.log10(np.maximum(b, 1e-30))
        raw['focused_gamma_'+ 'response'] = np.log10(np.maximum(r, 1e-30))
    extra = [c for c in meta if c not in keys]
    raw = raw.merge(meta[keys+extra], on=keys, validate='one_to_one')
    temp = dest.with_suffix('.partial.csv')
    raw.to_csv(temp, index=False)
    temp.replace(dest)


def process(header):
    header = Path(header)
    ident = header.name.split('_task-')[0]
    dest = OUT / 'subjects' / f'{ident}.npz'
    complete = OUT / 'subjects' / f'{ident}_complete.json'
    if complete.exists():
        return ident, 'cached'
    with threadpool_limits(limits=1), (OUT / 'subjects' / f'{ident}.log').open('a', encoding='utf-8') as log:
        meta = trial_table(header.with_suffix('.vmrk'))
        if not dest.exists():
            info = json.loads(header.with_name(header.stem + '.json').read_text())
            if info['SamplingFrequency'] != 1000 or info['SoftwareFilters']['low_pass']['cutoff'] != '250 Hz':
                raise ValueError('Acquisition metadata mismatch')
            with contextlib.redirect_stdout(log):
                raw = mne.io.read_raw_brainvision(header, preload=True, verbose='ERROR')
                raw.set_channel_types({c:'misc' for c in raw.ch_names if c.startswith('GSR')}, verbose='ERROR')
                raw.pick('eeg')
                raw.set_montage('standard_1005', on_missing='raise', verbose='ERROR')
                raw.filter(.5, 120, method='iir', iir_params={'order':4,'ftype':'butter'}, verbose='ERROR')
                raw.notch_filter([50], method='iir', verbose='ERROR')
                raw.resample(500, verbose='ERROR')
                sd = raw.get_data().std(axis=1)
                logs = np.log(np.maximum(sd, 1e-15))
                mad = np.median(abs(logs-np.median(logs)))*1.4826
                bad = (sd < 1e-9) | (abs(logs-np.median(logs)) > max(6*mad,1.5))
                bad_names = [raw.ch_names[i] for i in np.flatnonzero(bad)]
                if len(bad_names)>8:
                    raise ValueError(f'Too many bad channels: {bad_names}')
                raw.info['bads'] = bad_names
                if bad_names:
                    raw.interpolate_bads(reset_bads=True, verbose='ERROR')
                raw = mne.add_reference_channels(raw, ['FCz'], copy=False)
                raw.set_montage('standard_1005', verbose='ERROR')
                raw.set_eeg_reference('average', projection=False, verbose='ERROR')
                fit = raw.copy().filter(1, None, method='iir', verbose='ERROR')
                ica = mne.preprocessing.ICA(n_components=25, method='fastica', random_state=25,
                    max_iter=500, fit_params={'tol':.001})
                ica.fit(fit, picks='eeg', decim=5, verbose='ERROR')
                # No recorded EOG: conservative frontal-channel ocular proxies.
                excluded, _ = ica.find_bads_eog(fit, ch_name=['Fp1','Fp2'], threshold=.5,
                    measure='correlation', verbose='ERROR')
                ica.exclude = sorted(set(map(int, excluded)))
                ica.apply(raw, verbose='ERROR')
                del fit
                events = np.c_[np.rint(meta.laser_sample.to_numpy()*.5).astype(int),
                               np.zeros(len(meta), int), meta.intensity_level.to_numpy()]
                ep = mne.Epochs(raw, events, event_id={str(i):i for i in ENERGIES},
                    tmin=-1, tmax=.998, baseline=(-1,-.002), picks='eeg', preload=True,
                    reject_by_annotation=False, verbose='ERROR')
                if len(ep)!=len(meta):
                    raise ValueError('Epoch boundary loss')
                all_x = ep.get_data(copy=True)*1e6
                meta['peak_abs_uv'] = abs(all_x).max(axis=(1,2))
                meta['peak_to_peak_uv'] = np.ptp(all_x, axis=-1).max(axis=1)
                meta['qc_keep'] = meta.peak_abs_uv <= 150
                meta['qc_keep_100uv'] = meta.peak_abs_uv <= 100
                ep.pick(CHANNELS).reorder_channels(CHANNELS)
                x = (ep.get_data(copy=True)*1e6).astype(np.float32)
                with dest.with_suffix('.partial.npz').open('wb') as stream:
                    np.savez_compressed(stream, X=x, power=meta.laser_power.to_numpy(),
                        dataset=meta.dataset.to_numpy(str), global_subject=meta.global_subject.to_numpy(str),
                        epoch=meta.epoch.to_numpy(), ch_names=np.array(CHANNELS), sfreq=500., tmin=-1.)
                meta.to_csv(dest.with_name(dest.stem+'_metadata.csv'), index=False)
                qc = {'bad_channels':bad_names,'ica_excluded':ica.exclude,'ica_iterations':int(ica.n_iter_),
                      'ica_converged':bool(ica.n_iter_<500), 'n_keep_150uv':int(meta.qc_keep.sum()),
                      'n_keep_100uv':int(meta.qc_keep_100uv.sum()), 'ocular_proxy':'Fp1/Fp2 correlation > .5',
                      'analysis_band_hz':[.5,120], 'sfreq':500, 'reference':'average with restored FCz'}
                dest.with_name(dest.stem+'_qc.json').write_text(json.dumps(qc, indent=2))
                dest.with_suffix('.partial.npz').replace(dest)
                del raw, ep, all_x, x
        else:
            meta = pd.read_csv(dest.with_name(dest.stem+'_metadata.csv'))
        extract_features(dest, meta, '1s', log)
        short = dest.with_name(dest.stem+'_600ms.npz')
        if not short.exists():
            with np.load(dest) as z:
                bundle = {k:z[k] for k in z.files}
            bundle['X'] = bundle['X'][:,:,200:800]
            bundle['tmin'] = -.6
            np.savez_compressed(short, **bundle)
        extract_features(short, meta, '600ms', log)
        complete.write_text(json.dumps({'id':ident,'time':time.time()}))
    return ident, int(meta.qc_keep.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--max-sessions', type=int)
    args = ap.parse_args()
    (OUT / 'subjects').mkdir(parents=True, exist_ok=True)
    failed, active, finished = set(), {}, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            for header in sorted(DATA.glob('*task-varPain_eeg.vhdr')):
                if len(active)>=args.workers:
                    break
                ident = header.name.split('_task-')[0]
                if ident in failed or ident in active or (OUT/'subjects'/f'{ident}_complete.json').exists():
                    continue
                if all(header.with_suffix(ext).exists() for ext in ['.eeg','.vmrk','.json']):
                    active[ident] = pool.submit(process, str(header))
                    if len(active)>=args.workers:
                        break
            for ident, job in list(active.items()):
                if job.done():
                    try:
                        print('Processed', job.result(), flush=True)
                    except Exception as exc:
                        import traceback
                        traceback.print_exc()
                        failed.add(ident)
                        (OUT/'subjects'/f'{ident}_error.txt').write_text(repr(exc))
                    del active[ident]
                    finished += 1
            if args.max_sessions and finished>=args.max_sessions:
                return
            complete_download = (DATA/'download_complete.json').exists()
            available = list(DATA.glob('*task-varPain_eeg.vhdr'))
            completed = list((OUT/'subjects').glob('*_complete.json'))
            if not active and (complete_download or not args.watch):
                if len(completed)+len(failed) != len(available):
                    continue
                (OUT/'processing_status.json').write_text(json.dumps({'complete':len(completed),
                    'failed':sorted(failed),'available':len(available)}, indent=2))
                return
            time.sleep(3)


if __name__ == '__main__':
    main()
