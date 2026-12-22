"""Fetch public OSF bsv86 metadata or perception-condition EEG; verify hashes.

Uses Windows curl's system certificate store. No credentials are required.
Run with --download-eeg after inspecting metadata; reruns reuse verified files.
"""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data_bsv86"


def curl(url, destination=None):
    args = ["curl.exe", "--globoff", "--fail", "--location", "--silent", "--show-error",
            "--retry", "3", "--retry-all-errors", "--retry-max-time", "120",
            "--connect-timeout", "20", "--max-time", "300", url]
    if destination is not None:
        subprocess.run(args + ["--continue-at", "-", "--output", str(destination)], check=True)
    else:
        return subprocess.check_output(args)


def inventory():
    target = ROOT / "osf_inventory.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    rows = []
    url = "https://api.osf.io/v2/nodes/bsv86/files/osfstorage/?page[size]=100"
    while url:
        page = json.loads(curl(url))
        rows.extend(page["data"])
        url = page["links"]["next"]
        print(f"Listed {len(rows)} files", flush=True)
    target.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def fetch(row):
    a = row["attributes"]
    name = a["name"]
    if Path(name).name != name:
        raise ValueError(f"Unexpected filename: {name}")
    target = ROOT / name
    expected = a["extra"]["hashes"].get("sha256")

    def valid(path):
        if not path.exists() or path.stat().st_size != a["size"]:
            return False
        with path.open("rb") as stream:
            return not expected or hashlib.file_digest(stream, "sha256").hexdigest() == expected

    if valid(target):
        return name
    partial = target.with_name(target.name + ".partial")
    curl(row["links"]["download"], partial)
    if not valid(partial):
        raise ValueError(f"Size/hash mismatch: {name}")
    partial.replace(target)
    print(f"Downloaded {name} ({a['size'] / 1e6:.1f} MB)", flush=True)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download-eeg", action="store_true")
    ap.add_argument("--only-eeg", action="store_true", help="fetch just perception binary recordings")
    ap.add_argument("--all-markers", action="store_true", help="also retrieve other tasks' markers to audit prior exposure")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ROOT.mkdir(exist_ok=True)
    rows = inventory()
    summary = [{"name": r["attributes"]["name"], "size": r["attributes"].get("size"),
                "url": r["links"].get("download")} for r in rows]
    (ROOT / "file_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    selected = []
    for r in rows:
        attr = r["attributes"]
        name = attr["name"]
        if attr["kind"] != "file":
            print("FOLDER", name, r["relationships"].get("files"), flush=True)
            continue
        perception = "Paradigm1" in name
        supporting = not name.lower().endswith((".eeg", ".vhdr", ".vmrk"))
        if a.only_eeg:
            include = perception and name.endswith(".eeg")
        else:
            include = supporting or (perception and (a.download_eeg or not name.endswith(".eeg"))) or (a.all_markers and name.endswith(".vmrk"))
        if include:
            selected.append(r)
    print(f"Selected {len(selected)} files, {sum(r['attributes']['size'] for r in selected)/1e9:.3f} GB", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(fetch, selected))
    verified = [{"name": r["attributes"]["name"], "size": r["attributes"]["size"],
                 "sha256": r["attributes"]["extra"]["hashes"].get("sha256"), "verified": True}
                for r in selected]
    filename = "verified_perception_eeg.json" if a.only_eeg else "verified_metadata.json"
    (ROOT / filename).write_text(json.dumps(verified, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
