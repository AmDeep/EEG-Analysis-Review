"""Download Mendeley yj52xrfgtz v4 and derive comparable resting windows."""
from urllib.request import urlopen, Request
import json
root = 'https://data.mendeley.com/public-api/datasets/yj52xrfgtz/'

def get(path):
    return urlopen(Request(root + path, headers={'User-Agent': 'Mozilla/5.0'}), timeout=40).read()

def files(folder='root'):
    return json.loads(get('files?folder_id=' + folder + '&version=4'))
import hashlib, io, zipfile, xml.etree.ElementTree as ET

def sheet(raw):
    z = zipfile.ZipFile(io.BytesIO(raw))
    strings = [''.join(el.itertext()) for el in ET.fromstring(z.read('xl/sharedStrings.xml'))]
    for row in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//{*}row'):
        line = {}
        for cell in row.findall('{*}c'):
            v = cell.findtext('{*}v')
            if v is not None:
                line[cell.get('r').rstrip('0123456789')] = strings[int(v)] if cell.get('t') == 's' else v
        yield line
from pathlib import Path
import tempfile, shutil
import mne
import numpy as np
import pandas as pd

def features(x, fs, names):
    data = x[:, [names.index(c) for c in ('c3', 'cz', 'c4')]]
    taper = np.hanning(len(x))
    power = abs(np.fft.rfft((data - data.mean(axis=0)) * taper[:, None], axis=0)) ** 2
    power *= 2 / (fs * np.square(taper).sum())
    freq = np.fft.rfftfreq(len(x), 1 / fs)
    return {name: np.log10(power[(freq >= lo) & (freq < hi)].sum(axis=0) * fs / len(x)).mean() for name, lo, hi in [('sensorimotor_alpha', 8, 13), ('sensorimotor_beta', 13, 30)]}

def main():
    zpath = Path(tempfile.gettempdir()) / 'nurovo_yj52xrfgtz_v4.zip'
    if not zpath.exists() or not zipfile.is_zipfile(zpath):
        with urlopen(Request('https://data.mendeley.com/public-api/zip/yj52xrfgtz/download/4', headers={'User-Agent': 'Mozilla/5.0'}), timeout=120) as src, zpath.open('wb') as dest:
            shutil.copyfileobj(src, dest)
    z = zipfile.ZipFile(zpath)
    a = files()
    out = Path('stage39_temporal')
    out.mkdir(exist_ok=True)
    outcomes = {}
    seen = {}
    rows = []
    qc = []
    for entry in z.infolist():
        name = Path(entry.filename).name.replace('(1)', '')
        if not name.endswith(('.gdf', '.xlsx')):
            continue
        raw = z.read(entry)
        digest = hashlib.sha256(raw).hexdigest()
        assert digest in {f['content_details']['sha256_hash'] for f in a if f['filename'] == name}
        if name.endswith('.xlsx'):
            outcomes = {r['A']: float(r['B']) for r in sheet(raw) if r.get('A', '').isdigit()}
            continue
        pid = name[2:-4]
        if pid in seen:
            assert seen[pid] == digest
            continue
        assert digest not in seen.values()
        seen[pid] = digest
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'record.gdf'
            path.write_bytes(raw)
            rec = mne.io.read_raw_gdf(path, verbose='ERROR')
            fs = int(rec.info['sfreq'])
            assert fs == 250
            marks = rec.annotations.onset[rec.annotations.description == '33025']
            assert len(marks) == 1 and 295 <= marks[0] <= 315, (pid, rec.annotations)
            names = [n.lower() for n in rec.ch_names]
            scalp = [i for i, n in enumerate(names) if n not in ('m1', 'm2')]
            assert len(scalp) == 22
            start = round(marks[0] * fs)
            data = rec.get_data(start=start, stop=start + 295 * fs).T * 1000000.0
            rec.close()
        for sec in [5, 10]:
            for t in range(10, 290, sec):
                x = data[t * fs:(t + sec) * fs]
                if len(x) != sec * fs:
                    continue
                art = np.max(abs(x[:, scalp] - np.median(x[:, scalp], axis=0)))
                if not np.isfinite(art) or art > 150:
                    continue
                rows.append(dict(participant='MX' + pid, visit='closed', seconds=sec, start_s=t, artifact_uv=art, **features(x, fs, names)))
        qc.append(dict(participant='MX' + pid, marker=marks[0], sha256=digest))
    assert set(seen) == set(outcomes) and len(seen) == 36
    w = pd.DataFrame(rows)
    w.to_csv(out / 'mexico_windows.csv', index=False)
    pd.DataFrame(qc).assign(actual=lambda d: d.participant.map(lambda name: outcomes[name[2:]])).to_csv(out / 'mexico_labels.csv', index=False)
    print(w.query('start_s<90').groupby(['seconds', 'participant']).size().groupby(level=0).describe())


if __name__ == "__main__":
    main()
