"""Resume/hash-verify public Nickel et al. (2022) cueing-paradigm EEG from OSF jw8rv.

Only raw subject EEG (sub-XX/eeg) and root metadata are fetched; preprocessed
derivatives and code are not. No credentials. Raw files go to a local folder
OUTSIDE OneDrive (NUROVO_RAW, default ~/nurovo_raw/nickel) so tens of GB are
not synced; preparation deletes each subject's raw files once features exist.
Paper: https://doi.org/10.1073/pnas.2116616119 ; data: https://osf.io/jw8rv/
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

from stage25_fetch_munich import curl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'stage26_nickel'
DATA = Path(os.environ.get('NUROVO_RAW', Path.home() / 'nurovo_raw')) / 'nickel'
API = 'https://api.osf.io/v2/nodes/jw8rv/files/osfstorage/'
DATA_FOLDER = '61c2d50bda6320004cfe5fd9'


def pages(url):
    while url:
        page = json.loads(curl(url))
        yield from page['data']
        url = page['links'].get('next')
        time.sleep(.5)


def inventory():
    final = OUT / 'inventory.json'
    if final.exists():
        return json.loads(final.read_text())
    files = []
    for item in pages(f'{API}{DATA_FOLDER}/?page[size]=100'):
        a = item['attributes']
        if a['kind'] == 'file':
            files.append(item)
        elif a['name'].startswith('sub-'):
            for sub in pages(item['relationships']['files']['links']['related']['href'] + '?page[size]=100'):
                if sub['attributes']['kind'] == 'folder' and sub['attributes']['name'] == 'eeg':
                    files += [f for f in pages(sub['relationships']['files']['links']['related']['href'] + '?page[size]=100')
                              if f['attributes']['kind'] == 'file']
            print(f'Inventory {a["name"]}: {len(files)} files', flush=True)
    OUT.mkdir(exist_ok=True)
    final.write_text(json.dumps(files, indent=1), encoding='utf-8')
    return files


def wanted(name):
    return not name.startswith('sub-') or name.endswith(('_eeg.eeg', '_eeg.vhdr', '_eeg.vmrk', '_eeg.json', '_events.tsv', '_channels.tsv'))


def processed(name):
    ident = name.split('_task-')[0]
    return name.startswith('sub-') and (OUT / 'subjects' / f'{ident}_complete.json').exists()


def fetch(item):
    a = item['attributes']
    name = a['name']
    if Path(name).name != name:
        raise ValueError(name)
    path = DATA / name
    checksum = a.get('extra', {}).get('hashes', {}).get('sha256')
    def valid(p):
        if not p.exists() or p.stat().st_size != a['size']:
            return False
        with p.open('rb') as stream:
            return not checksum or hashlib.file_digest(stream, 'sha256').hexdigest() == checksum
    if valid(path):
        return name
    partial = path.with_name(name + '.partial')
    curl(item['links']['download'], partial)
    if not valid(partial):
        partial.unlink()
        raise ValueError('Invalid size/hash: ' + name)
    partial.replace(path)
    print(f'Verified {name} ({a["size"]/1e6:.1f} MB)', flush=True)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory-only', action='store_true')
    ap.add_argument('--subjects', nargs='*', help='e.g. sub-01 sub-02 (default: all)')
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    files = [f for f in inventory() if wanted(f['attributes']['name'])]
    eeg = [f for f in files if f['attributes']['name'].endswith('_eeg.eeg')]
    print(f'{len(files)} files, {sum(f["attributes"]["size"] for f in eeg)/1e9:.2f} GB of EEG', flush=True)
    if args.inventory_only:
        return
    if args.subjects:
        files = [f for f in files if not f['attributes']['name'].startswith('sub-')
                 or f['attributes']['name'].split('_')[0] in args.subjects]
    # Subjects in order so preparation (and raw deletion) can trail the download.
    files = sorted((f for f in files if not processed(f['attributes']['name'])), key=lambda f: f['attributes']['name'])
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch, f): f['attributes']['name'] for f in files}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as exc:
                failures.append(jobs[job])
                print('FAILED', jobs[job], exc, flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} failed downloads; rerun to resume')
    if not args.subjects:
        (DATA / 'download_complete.json').write_text(json.dumps({'time': time.time(), 'files': len(files)}))


if __name__ == '__main__':
    main()
