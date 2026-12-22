"""Resume/hash-verify public Munich EEG downloads; cache every OSF listing.

Only varPain recordings and small metadata are fetched, not resting EEG.
No credentials. Source: https://osf.io/z2h86/ (three raw-data components).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data_munich'
CACHE = DATA / 'inventory_pages'
REQUEST_LOCK = threading.Lock()
LAST_REQUEST = 0.


def curl(url, dest=None, retries=5):
    args = ['curl.exe', '--globoff', '-L', '--fail', '--silent', '--show-error',
            '--retry', str(retries), '--retry-all-errors', '--retry-delay', '10',
            '--connect-timeout', '20', '--max-time', '900', url]
    if dest:
        subprocess.run(args + ['--continue-at', '-', '--output', str(dest)], check=True)
    else:
        return subprocess.check_output(args)


def listing(url):
    global LAST_REQUEST
    cache = CACHE / (hashlib.sha256(url.encode()).hexdigest() + '.json')
    if cache.exists():
        return json.loads(cache.read_text())
    with REQUEST_LOCK:
        time.sleep(max(0, 1.5-(time.monotonic()-LAST_REQUEST)))
        LAST_REQUEST = time.monotonic()
    try:
        page = json.loads(curl(url,retries=0))
    except subprocess.CalledProcessError:
        # Both are documented public listing interfaces for the same objects.
        bits=url.rstrip('/').split('/')
        node,folder=bits[bits.index('resources')+1],bits[-1]
        fallback=f'https://api.osf.io/v2/nodes/{node}/files/osfstorage/{folder}/?page[size]=100'
        page=json.loads(curl(fallback))
    cache.write_text(json.dumps(page), encoding='utf-8')
    return page


def inventory():
    final = DATA / 'inventory.json'
    if final.exists():
        return json.loads(final.read_text())
    # Public file service (WaterButler), also used by OSF's download interface.
    folders = {'sq2gv': '67ceb9d6bf3262486cfd71bd',
               'xau2j': '67cec930942665c9c5c9bcac',
               'ehnyr': '67cf405564a7e7d56e227bfb'}
    urls = [(f'https://files.de-1.osf.io/v1/resources/{node}/providers/osfstorage/{folder}/', node)
            for node, folder in folders.items()]
    seen, files = set(), []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {}
        while urls or jobs:
            for url, node in urls:
                if url not in seen:
                    seen.add(url)
                    jobs[pool.submit(listing, url)] = node
            urls = []
            completed = next(as_completed(jobs))
            node = jobs.pop(completed)
            page = completed.result()
            for item in page['data']:
                if item['attributes']['kind'] == 'folder':
                    urls.append((item['links']['move'].rstrip('/')+'/', node))
                else:
                    item['component'] = node
                    files.append(item)
            if page.get('links', {}).get('next'):
                urls.append((page['links']['next'], node))
            if len(seen) % 50 == 0:
                print(f'Inventory: {len(seen)} folders/pages, {len(files)} files', flush=True)
                (DATA/'inventory_partial.json').write_text(json.dumps(files), encoding='utf-8')
    final.write_text(json.dumps(files, indent=2), encoding='utf-8')
    return files


def _fetch(item):
    a = item['attributes']
    name = a['name']
    if Path(name).name != name:
        raise ValueError(name)
    # Subject filenames are unique. Root metadata are kept per component.
    folder = DATA if name.startswith('sub-') else DATA / item['component']
    folder.mkdir(exist_ok=True)
    path = folder / name
    checksum = a.get('extra', {}).get('hashes', {}).get('sha256')
    def valid(p):
        if not p.exists() or p.stat().st_size != a['size']:
            return False
        with p.open('rb') as stream:
            return not checksum or hashlib.file_digest(stream, 'sha256').hexdigest() == checksum
    if valid(path):
        return name
    partial = path.with_name(path.name + '.partial')
    if valid(partial):
        partial.replace(path)
        return name
    # Direct public file-service URLs avoid a redundant OSF GUID/API lookup.
    curl(item['links'].get('move', item['links']['download']), partial)
    if not valid(partial):
        raise ValueError('Invalid size/hash: ' + name)
    partial.replace(path)
    print(f'Verified {name} ({a["size"]/1e6:.2f} MB)', flush=True)
    return name


def fetch(item):
    name=item['attributes']['name']
    lock=DATA/(name+'.downloadlock')
    while True:
        try:
            with lock.open('x') as stream:
                stream.write(str(os.getpid()))
            break
        except FileExistsError:
            time.sleep(3)
    try:
        return _fetch(item)
    finally:
        lock.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download-eeg', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--metadata-workers', type=int, default=2)
    p.add_argument('--cached-files', action='store_true', help='download files already listed, while inventory continues')
    p.add_argument('--only-eeg', action='store_true', help='fetch listed binary recordings only')
    p.add_argument('--ready-metadata', action='store_true', help='metadata for already verified recordings only')
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.cached_files:
        records = {}
        for cache in CACHE.glob('*.json'):
            for r in json.loads(cache.read_text())['data']:
                if r['attributes']['kind']=='file':
                    r['component'] = r.get('component') or r['attributes'].get('resource') or r.get('relationships',{}).get('node',{}).get('data',{}).get('id')
                    records[r['attributes']['name']] = r
        rows = list(records.values())
    else:
        rows = inventory()
    selected = [r for r in rows if ('task-varPain' in r['attributes']['name']
                and (args.download_eeg or not r['attributes']['name'].endswith('.eeg')))
                or (not r['attributes']['name'].startswith('sub-') and r['attributes']['size'] < 2_000_000)]
    if args.only_eeg:
        selected=[r for r in selected if r['attributes']['name'].endswith('.eeg')]
    if args.ready_metadata:
        ready={p.name.split('_task-')[0] for p in DATA.glob('*varPain_eeg.eeg')}
        selected=[r for r in selected if not r['attributes']['name'].startswith('sub-')
                  or r['attributes']['name'].split('_task-')[0] in ready]
    names = [r['attributes']['name'] for r in selected if r['attributes']['name'].startswith('sub-')]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate subject filenames')
    size = sum(r['attributes']['size'] for r in selected)
    print(f'Selected {len(selected)} files, {size/1e9:.2f} GB; free {shutil.disk_usage(DATA).free/1e9:.1f} GB', flush=True)
    # Metadata before binaries makes audit and processing possible during downloads.
    selected.sort(key=lambda r: (r['attributes']['name'].endswith('.eeg'), r['attributes']['name']))
    failures=[]
    for binary in [False, True]:
        batch = [r for r in selected if r['attributes']['name'].endswith('.eeg') == binary]
        with ThreadPoolExecutor(max_workers=args.workers if binary else args.metadata_workers) as pool:
            jobs={pool.submit(fetch,r):r for r in batch}
            for job in as_completed(jobs):
                try:
                    job.result()
                except Exception as exc:
                    failures.append(jobs[job])
                    print('Failed',jobs[job]['attributes']['name'],str(exc),flush=True)
    if failures:
        (DATA/('cached_failures.json' if args.cached_files else 'fetch_failures.json')).write_text(json.dumps(failures,indent=2))
        raise RuntimeError(f'{len(failures)} file downloads failed; rerun resumes the remaining files')
    if not args.cached_files and not args.only_eeg:
        (DATA / 'download_complete.json').write_text(json.dumps({'files': len(selected), 'bytes': size, 'time': time.time()}, indent=2))


if __name__ == '__main__':
    main()
