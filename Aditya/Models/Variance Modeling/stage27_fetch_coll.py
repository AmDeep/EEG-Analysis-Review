"""Resume/verify public OpenNeuro ds006897 (Roy ... Coll, Pain 2026) raw EEG.

Contact-heat pain at two individually calibrated temperatures with rhythmic
visual stimulation. Public S3 bucket, no credentials. Raw files go OUTSIDE
OneDrive (NUROVO_RAW, default ~/nurovo_raw/coll); preparation deletes each
person's raw recording once their features exist.
Data: https://openneuro.org/datasets/ds006897 ; paper: https://doi.org/10.1097/j.pain.0000000000004044
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time

from stage25_fetch_munich import curl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'stage27_coll'
DATA = Path(os.environ.get('NUROVO_RAW', Path.home() / 'nurovo_raw')) / 'coll'
BUCKET = 'https://s3.amazonaws.com/openneuro.org'
PREFIX = 'ds006897/'


def inventory():
    final = OUT / 'inventory.json'
    if final.exists():
        return json.loads(final.read_text())
    files, token = [], None
    while True:
        url = f'{BUCKET}?list-type=2&prefix={PREFIX}' + (f'&continuation-token={token}' if token else '')
        text = curl(url).decode()
        for block in re.findall(r'<Contents>(.*?)</Contents>', text, re.S):
            key = re.search(r'<Key>([^<]+)</Key>', block)[1]
            etag = re.search(r'<ETag>([^<]+)</ETag>', block)[1].replace('&quot;', '').strip('"')
            files.append(dict(key=key, etag=etag, size=int(re.search(r'<Size>(\d+)</Size>', block)[1])))
        token = re.search(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', text)
        if not token:
            break
        from urllib.parse import quote
        token = quote(token[1], safe='')
    OUT.mkdir(exist_ok=True)
    final.write_text(json.dumps(files, indent=1))
    return files


def wanted(key):
    name = key.split('/')[-1]
    if '/' not in key[len(PREFIX):]:
        return name in ['participants.tsv', 'dataset_description.json', 'README.md']
    return '/eeg/' in key and name.endswith(('_eeg.eeg', '_eeg.vhdr', '_eeg.vmrk', '_eeg.json', '_events.tsv', '_channels.tsv'))


def processed(name):
    ident = name.split('_task-')[0]
    return name.startswith('sub-') and (DATA.parent / 'coll_cache' / 'subjects' / f'{ident}_complete.json').exists()


def fetch(item):
    name = item['key'].split('/')[-1]
    path = DATA / name
    def valid(p):
        if not p.exists() or p.stat().st_size != item['size']:
            return False
        if '-' in item['etag']:  # multipart upload: ETag is not an MD5, size check only
            return True
        with p.open('rb') as stream:
            return hashlib.file_digest(stream, 'md5').hexdigest() == item['etag']
    if valid(path):
        return name
    partial = path.with_name(name + '.partial')
    if valid(partial):  # finished by an earlier, interrupted run
        partial.replace(path)
        return name
    curl(f'{BUCKET}/{item["key"]}', partial)
    if not valid(partial):
        partial.unlink()
        raise ValueError('Invalid size/hash: ' + name)
    partial.replace(path)
    print(f'Verified {name} ({item["size"]/1e6:.1f} MB)', flush=True)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory-only', action='store_true')
    ap.add_argument('--subjects', nargs='*')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    files = [f for f in inventory() if wanted(f['key'])]
    print(f'{len(files)} files, {sum(f["size"] for f in files if f["key"].endswith(".eeg"))/1e9:.2f} GB of EEG', flush=True)
    if args.inventory_only:
        return
    if args.subjects:
        files = [f for f in files if not f['key'].split('/')[-1].startswith('sub-') or f['key'].split('/')[-1].split('_')[0] in args.subjects]
    files = sorted((f for f in files if not processed(f['key'].split('/')[-1])), key=lambda f: f['key'])
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch, f): f['key'] for f in files}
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
