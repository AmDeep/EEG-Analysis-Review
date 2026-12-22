"""Extract resting EEG features from the first 80 seconds after a 10-second guard.

Requires NumPy. Source: https://osf.io/a8bpx/ and raw metadata at https://osf.io/gywtc/.
Only derived window data are cached locally. Reruns resume missing recordings.
"""

import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "resting_windows"
BASE = "https://files.osf.io/v1/resources/a8bpx/providers/osfstorage/"
SUBJECTS = "/61979e300b0c1e05067fbc00/"
BANDS = {
    "central_theta": (("Cz",), 4, 8),
    "sensorimotor_alpha": (("C3", "Cz", "C4"), 8, 13),
    "posterior_alpha": (("O1", "Oz", "O2"), 8, 13),
    "sensorimotor_beta": (("C3", "Cz", "C4"), 13, 30),
    "central_low_gamma": (("Cz",), 30, 45),
}


def get(url, byte_range=None):
    headers = {} if byte_range is None else {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"}
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=35) as response:
                if byte_range is not None:
                    expected = f"bytes {byte_range[0]}-{byte_range[1]}/"
                    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                        raise ValueError("Server returned an unexpected byte range.")
                return response.read()
        except (TimeoutError, ConnectionError, URLError) as error:
            if attempt == 3 or isinstance(error, HTTPError) and error.code in (403, 404):
                raise
            retry_after = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            if isinstance(error, HTTPError) and error.code == 429:
                time.sleep(int(retry_after) if retry_after.isdecimal() else 10 * (attempt + 1))
            else:
                time.sleep(1 + attempt)


def children(path):
    data = json.loads(get(f"{BASE}{path.strip('/')}/?page[size]=100"))["data"]
    return {item["attributes"]["name"]: item for item in data}


def child_path(item):
    return item["attributes"]["path"]


def read_header(content):
    header = content.decode("utf-8-sig", errors="replace")
    fields = dict(re.findall(r"^(\w+)=(.+)$", header, flags=re.M))
    if fields["DataOrientation"].strip() != "MULTIPLEXED" or fields.get("UseBigEndianOrder", "NO").strip() != "NO":
        raise ValueError("Unexpected BrainVision data orientation or byte order.")
    dtype = {"INT_32": "<i4", "INT_16": "<i2", "IEEE_FLOAT_32": "<f4"}[fields["BinaryFormat"].strip()]
    channel_section = header.split("[Channel Infos]", 1)[1].split("\n[", 1)[0]
    channels = re.findall(r"^Ch\d+=([^,\r\n]+),[^,\r\n]*,([^,\r\n]+),([^,\r\n]+)",
                          channel_section, flags=re.M)
    names = [name.lower() for name, _, _ in channels]
    if len(names) != int(fields["NumberOfChannels"]):
        raise ValueError("Header channel count does not match channel definitions.")
    if any(unit.strip() != "µV" for _, _, unit in channels):
        raise ValueError("Unexpected BrainVision channel unit.")
    scale = np.array([float(resolution) for _, resolution, _ in channels])
    fs = round(1_000_000 / float(fields["SamplingInterval"]))
    return fs, names, scale, np.dtype(dtype)


def marked_intervals(content):
    intervals = []
    for line in content.decode("utf-8-sig", errors="replace").splitlines():
        if not re.match(r"^Mk\d+=", line):
            continue
        kind, description, sample, size, *_ = line.split("=", 1)[1].split(",")
        start = int(sample) - 1
        label = f"{kind} {description}".lower()
        if "new segment" in label and start > 0 or any(term in label for term in ("bad", "artifact", "boundary")):
            intervals.append((start, start + max(1, int(size))))
    return intervals


def features(epoch, fs, names):
    selected = sorted({channel.lower() for channel_group, _, _ in BANDS.values() for channel in channel_group})
    indices = [names.index(channel) for channel in selected]
    data = epoch[:, indices]
    taper = np.hanning(len(data))
    power = np.abs(np.fft.rfft((data - data.mean(axis=0)) * taper[:, None], axis=0)) ** 2
    power *= 2 / (fs * np.square(taper).sum())
    freq = np.fft.rfftfreq(len(epoch), 1 / fs)
    return {
        metric: float(np.log10(power[(freq >= low) & (freq < high)][:, [selected.index(c.lower()) for c in group]]
                               .sum(axis=0) * fs / len(epoch)).mean())
        for metric, (group, low, high) in BANDS.items()
    }


def read_visit(person, visit, folder):
    files = children(child_path(folder))
    eeg = children(child_path(files["eeg"]))
    prefix = f"{person}_{visit}_task-RestEyesClosed_eeg"
    fs, names, scale, dtype = read_header(get(eeg[prefix + ".vhdr"]["links"]["download"]))
    markers = marked_intervals(get(eeg[prefix + ".vmrk"]["links"]["download"]))
    eeg_file = eeg[prefix + ".eeg"]
    row_bytes = len(names) * dtype.itemsize
    start = 10 * fs
    stop = min(90 * fs, eeg_file["attributes"]["size"] // row_bytes)
    if stop - start < 60 * fs:
        raise ValueError("Recording has fewer than 60 seconds in the selected interval.")
    payload = get(eeg_file["links"]["download"], (start * row_bytes, stop * row_bytes - 1))
    data = np.frombuffer(payload, dtype=dtype).reshape(stop - start, len(names)) * scale
    scalp = [i for i, name in enumerate(names) if name not in ("le", "re", "heog", "veog", "ecg", "eog")]
    rows = []
    for seconds in (5, 10):
        width = seconds * fs
        for first in range(start, stop - width + 1, width):
            if any(first < end and first + width > begin for begin, end in markers):
                continue
            epoch = data[first - start:first - start + width]
            scalp_data = epoch[:, scalp]
            artifact_uv = np.max(np.abs(scalp_data - np.median(scalp_data, axis=0)))
            if np.isfinite(artifact_uv) and artifact_uv <= 150:
                row = dict(participant=person, visit=visit, seconds=seconds, start_s=first / fs,
                           artifact_uv=artifact_uv)
                row.update(features(epoch, fs, names))
                rows.append(row)
    return rows


def extract_subject(person, item, wanted):
    errors = []
    wanted = [visit for visit in wanted if not (CACHE / f"{person}_{visit}.csv").exists()]
    if not wanted:
        return errors
    folders = children(child_path(item))
    for visit in wanted:
        destination = CACHE / f"{person}_{visit}.csv"
        try:
            rows = read_visit(person, visit, folders[visit])
            columns = ["participant", "visit", "seconds", "start_s", "artifact_uv", *BANDS]
            with destination.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            print(person, visit, len(rows), flush=True)
        except (ValueError, KeyError, OSError) as error:
            errors.append(dict(participant=person, visit=visit, error=str(error)))
    return errors


def main():
    CACHE.mkdir(exist_ok=True)
    subjects = children(SUBJECTS)
    with (ROOT / "heitmann_participants.tsv").open(newline="", encoding="utf-8-sig") as handle:
        cohort = list(csv.DictReader(handle, delimiter="\t"))
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {}
        for row in cohort:
            person = row["participant_id"]
            if person not in subjects:
                continue
            wanted = [visit for visit, suffix in (("ses-baseline", "BL"), ("ses-followup", "FU"))
                      if row[f"avg_pain_{suffix}"] != "n/a"]
            futures[pool.submit(extract_subject, person, subjects[person], wanted)] = person
        for future in as_completed(futures):
            try:
                failures.extend(future.result())
            except (ValueError, KeyError, OSError) as error:
                failures.append(dict(participant=futures[future], visit="", error=str(error)))
    (ROOT / "heitmann_fetch_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(f"{len(list(CACHE.glob('*.csv')))} recordings extracted, {len(failures)} source or processing errors.")


if __name__ == "__main__":
    main()
