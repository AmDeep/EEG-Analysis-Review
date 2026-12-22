"""Optional lossless compressed transport for OSF session folders.

Downloads the provider's documented folder ZIP, extracts only varPain files,
and verifies the exact same canonical SHA256 hashes as the individual-file
downloader. Coordinates through the same binary-file locks. Analysis inputs
remain byte-identical. Resting recordings in the transport ZIP are discarded.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

from stage25_fetch_munich import DATA,CACHE


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    manifest=json.loads((DATA/'inventory.json').read_text())
    canonical={r['attributes']['name']:r for r in manifest if 'task-varPain' in r['attributes']['name']}
    folder_urls={}
    for path in CACHE.glob('*.json'):
        for row in json.loads(path.read_text())['data']:
            a=row['attributes']
            material=a.get('materialized',a.get('materialized_path',''))
            match=re.search(r'/(sub-\d+)/ses-(\d+)/eeg/$',material)
            if a['kind']=='folder' and match:
                folder_urls[f'{match[1]}_ses-{match[2]}']=row['links']['move'].rstrip('/')+'/?zip='

    def valid(path,row):
        a=row['attributes']
        if not path.exists() or path.stat().st_size!=a['size']:return False
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()==a['extra']['hashes']['sha256']

    def fetch(ident):
        name=f'{ident}_task-varPain_eeg.eeg'
        row=canonical[name]
        target=DATA/name
        if valid(target,row):return ident,'cached'
        lock=DATA/(name+'.downloadlock')
        try:
            with lock.open('x') as stream:stream.write(str(os.getpid()))
        except FileExistsError:
            return ident,'reserved by individual-file transfer'
        archive=DATA/(ident+'_transport.zip.partial')
        try:
            subprocess.run(['curl.exe','--globoff','-L','--fail','--silent','--show-error',
                '--connect-timeout','20','--max-time','900','--retry','2','--retry-all-errors',
                '--retry-delay','15','--output',str(archive),folder_urls[ident]],check=True)
            archive_bytes=archive.stat().st_size
            with zipfile.ZipFile(archive) as zipped:
                members=[n for n in zipped.namelist() if 'task-varPain' in n]
                if name not in members:raise ValueError('Missing pain recording in ZIP')
                for member in members:
                    if Path(member).name!=member or member not in canonical:
                        raise ValueError('Unexpected ZIP member path')
                    dest=DATA/member
                    expected=canonical[member]
                    if valid(dest,expected):continue
                    partial=dest.with_name(dest.name+'.zip-partial')
                    with zipped.open(member) as source,partial.open('wb') as sink:
                        shutil.copyfileobj(source,sink)
                    if not valid(partial,expected):raise ValueError('ZIP size/SHA256 mismatch')
                    partial.replace(dest)
            if not valid(target,row):raise ValueError('Unverified extracted EEG')
            target.with_name(target.name+'.partial').unlink(missing_ok=True)
            archive.unlink()
            print(f'ZIP verified {ident}: {archive_bytes/1e6:.1f} MB transported; '
                  f'{row["attributes"]["size"]/1e6:.1f} MB canonical EEG',flush=True)
            return ident,'verified'
        finally:
            lock.unlink(missing_ok=True)

    ids=sorted(folder_urls,reverse=True)
    ids=[i for i in ids if f'{i}_task-varPain_eeg.eeg' in canonical]
    print(f'Compressed transport candidates: {len(ids)}',flush=True)
    failed=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(fetch,i):i for i in ids}
        for job in as_completed(jobs):
            try:job.result()
            except Exception as exc:
                failed.append({'session':jobs[job],'error':str(exc)})
                print('ZIP failed',jobs[job],str(exc),flush=True)
    (DATA/'zip_transport_failures.json').write_text(json.dumps(failed,indent=2))


if __name__=='__main__':main()
