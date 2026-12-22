"""Run the repository's Stage 17 and Stage 18 feature extractors on bsv86.

Outputs remain under stage23_bsv86. Original Zhao artifacts are never replaced.
Runs on all trials so amplitude rejection sensitivity analyses remain possible.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "stage23_bsv86"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")


def run(script, arguments, output):
    if output.exists():
        print(f"Reusing {output.name}", flush=True)
        return
    with (OUT / f"{output.stem}.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-u", str(ROOT / script), *map(str, arguments)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"Saved {output.name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    epochs = OUT / "epochs_all.npz"
    while not epochs.exists() or not (OUT / "epoch_metadata.csv").exists():
        if not a.watch:
            raise SystemExit("Run stage23_bsv86_prepare.py first")
        time.sleep(10)
    # prepare writes this last: avoid reading an archive while it is being written.
    while not (OUT / "epochs_qc.npz").exists():
        time.sleep(5)
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    for window in ["1s", "600ms"]:
        source = epochs
        if window == "600ms":
            source = OUT / "epochs_600ms.npz"
            if not source.exists():
                with np.load(epochs, allow_pickle=False) as z:
                    data = {k: z[k] for k in z.files}
                data["X"] = data["X"][:, :, 200:800]
                data["tmin"] = -0.6
                np.savez_compressed(source, **data)
        expanded = OUT / f"features_expanded_{window}.csv"
        run("stage17_extract_features.py", ["--input", source, "--output", expanded], expanded)
        review = OUT / f"features_review_{window}.csv"
        if not review.exists():
            import stage18_review_feature_score as s18
            with threadpool_limits(limits=2):
                s18.extract(source, review, chunk=100)
        raw = pd.read_csv(expanded)
        rv = pd.read_csv(review)
        # Avoid colliding with the original (0-100 Hz) Stage 1 spectral_entropy name.
        rv = rv.rename(columns={c: "review_" + c for c in rv.columns if c.startswith("spectral_entropy_")})
        keys = ["dataset", "global_subject", "epoch", "laser_power"]
        raw = raw.merge(rv, on=keys, how="inner", validate="one_to_one")
        if len(raw) != 3060:
            raise ValueError("Feature alignment loss")
        # Add delta to the original theta/alpha/beta/gamma bands. Short windows limit low-frequency resolution.
        with np.load(source, allow_pickle=False) as z:
            x = z["X"][:, z["ch_names"].tolist().index("Cz")]
        half = x.shape[-1] // 2
        for name, segment in [("baseline", x[:, :half]), ("response", x[:, half:])]:
            f, psd = __import__("scipy.signal", fromlist=["welch"]).welch(segment, fs=500,
                nperseg=segment.shape[-1], nfft=2000, axis=-1)
            sel = (f >= 1) & (f <= 4)
            total = (f >= 1) & (f <= 100)
            power = np.trapezoid(psd[:, sel], f[sel], axis=-1)
            raw[f"delta_power_abs_{name}"] = power
            raw[f"delta_power_rel_{name}"] = power / np.trapezoid(psd[:, total], f[total], axis=-1)
        raw.to_csv(OUT / f"features_combined_{window}.csv", index=False)
        print(f"Combined features ({window}): {raw.shape}", flush=True)


if __name__ == "__main__":
    main()
