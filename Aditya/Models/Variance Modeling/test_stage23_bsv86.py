"""Scientific regression checks: event timing, grouped scoring, variance recovery."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from stage23_bsv86_prepare import trial_table
from stage23_bsv86_analysis import ORIGINAL, REVIEW, scores, variance_table


class ReplicationChecks(unittest.TestCase):
    def test_actual_laser_and_out_of_order_comments(self):
        lines = []
        number = 1
        # Write each comment after the following trial's command, as in source vp17.
        for t in range(60):
            command = 10000 + t * 10000
            for entry in [f"Stimulus,S  {t % 3 + 1},{command},1,0",
                          f"Laser,L  1,{command + 1000},1,0"]:
                lines.append(f"Mk{number}={entry}")
                number += 1
        for t in range(60):
            lines.append(f"Mk{number}=Comment,{10 + t % 3 * 20},{11500 + t * 10000},1,0")
            number += 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_vp01.vmrk"
            path.write_text("\n".join(lines), encoding="utf-8")
            d = trial_table(path)
        self.assertEqual(len(d), 60)
        self.assertEqual(d.laser_sample.iloc[0], 10999)
        np.testing.assert_allclose(d.command_to_laser_s, 1)
        np.testing.assert_allclose(d.rating_latency_s, 0.5)
        self.assertFalse(d.rating_ambiguous.any())

    def test_scores_do_not_use_heldout_participants_labels(self):
        rng = np.random.default_rng(5)
        n = 12 * 30
        d = pd.DataFrame({"global_subject": np.repeat([f"p{i:02}" for i in range(12)], 30),
                          "intensity_level": np.tile(np.tile([1, 2, 3], 10), 12)})
        families = sorted(set(ORIGINAL + REVIEW))
        for f in families:
            d[f + "_z"] = d.intensity_level * rng.uniform(-1, 1) + rng.normal(size=n)
            d[f + "_personal_z"] = d[f + "_z"] + rng.normal(size=n) * 0.1
        changed = d.copy()
        chosen = d.global_subject == "p03"
        changed.loc[chosen, "intensity_level"] = 4 - changed.loc[chosen, "intensity_level"]
        with threadpool_limits(limits=1), contextlib.redirect_stdout(io.StringIO()):
            a, _, _ = scores(d, families, repeats=1)
            b, _, _ = scores(changed, families, repeats=1)
        np.testing.assert_allclose(a.loc[chosen], b.loc[chosen], atol=1e-12)

    def test_recovers_known_variance_growth(self):
        rng = np.random.default_rng(8)
        rows = []
        for subject in range(80):
            latent = rng.normal()
            for level in [1, 2, 3]:
                for trial in range(25):
                    rows.append({"global_subject": f"p{subject}", "intensity_level": level,
                                 "growing": latent * level + rng.normal(scale=level)})
        d = pd.DataFrame(rows)
        with threadpool_limits(limits=1):
            result, _ = variance_table(d, ["growing"], "synthetic", boots=499)
        r = result.iloc[0]
        self.assertGreater(r.between_ratio_ci_low, 1)
        self.assertGreater(r.within_ratio_ci_low, 1)
        self.assertLess(r.within_variance_p, 0.001)
        self.assertAlmostEqual(r.within_geomean_var_ratio, 9, delta=2)


if __name__ == "__main__":
    unittest.main()
