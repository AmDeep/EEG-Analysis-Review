"""Checks for fixed response windows, filtering and participant-held-out scores."""
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from stage24_matched_measurements import bandpass,gamma_tfr,measurements,COMMON
from stage24_matched_analysis import select_three,grouped_score


class MatchedChecks(unittest.TestCase):
    def test_fixed_erp_windows_and_polarity(self):
        fs=500
        t=np.arange(1000)/fs-1
        x=np.tile(.01*np.sin(2*np.pi*10*t),(2,len(COMMON),1))
        cz=COMMON.index("Cz")
        x[:,cz,590:605]=-3
        x[:,cz,645:660]=5
        result=measurements(x,fs,COMMON,lowpassed=True)
        np.testing.assert_allclose(result.n2_magnitude_uv,3,atol=1e-10)
        np.testing.assert_allclose(result.p2_mean_uv,5,atol=1e-10)
        np.testing.assert_allclose(result.n2p2_mean_uv,8,atol=1e-10)
        np.testing.assert_allclose(result.n2_baseline_magnitude_uv,-x[:,cz,90:105].mean(-1),atol=1e-10)

    def test_gamma_window_detects_short_80hz_response(self):
        fs=500
        t=np.arange(1000)/fs-1
        rng=np.random.default_rng(24)
        x=.2*rng.normal(size=(15,3,1000))+np.sin(2*np.pi*80*t)[None,None,:]
        burst=(t>=.025)&(t<=.475)
        x[:,:,burst]+=2*np.sin(2*np.pi*80*t[burst])[None,None,:]
        b,r=gamma_tfr(x,fs)
        self.assertTrue(np.all(r/b>4))
        # The same extraction on stationary 80 Hz data should not invent a burst.
        steady=np.tile(np.sin(2*np.pi*80*t),(15,3,1))
        b0,r0=gamma_tfr(steady,fs)
        np.testing.assert_allclose(r0/b0,1,atol=.02)

    def test_lowpass_preserves_erp_frequency_and_removes_gamma(self):
        fs=500
        t=np.arange(1000)/fs
        out=bandpass(np.sin(2*np.pi*10*t)+np.sin(2*np.pi*80*t),fs,1,30)
        middle=slice(200,800)
        a10=2*np.mean(out[middle]*np.sin(2*np.pi*10*t[middle]))
        a80=2*np.mean(out[middle]*np.sin(2*np.pi*80*t[middle]))
        self.assertGreater(a10,.9)
        self.assertLess(abs(a80),.02)

    def test_three_level_selection_uses_energy_only(self):
        d=pd.DataFrame({"global_subject":["a"]*5+["b"]*3,
                        "laser_power":[1,2,3,4,5,2,3,4],"outcome":np.arange(8)})
        got,mapping=select_three(d)
        self.assertEqual(mapping.iloc[0].middle_j,3)
        self.assertEqual(got[got.global_subject=="a"].laser_power.tolist(),[1,3,5])
        self.assertEqual(got.groupby("global_subject").intensity_level.nunique().tolist(),[3,3])

    def test_no_heldout_label_leakage(self):
        rng=np.random.default_rng(24)
        d=pd.DataFrame({"global_subject":np.repeat(np.arange(12),30),
                        "intensity_level":np.tile([1,2,3],120),"f":rng.normal(size=360)})
        changed=d.copy()
        person=d.global_subject==4
        changed.loc[person,"intensity_level"]=4-changed.loc[person,"intensity_level"]
        with threadpool_limits(limits=1):
            a=grouped_score(d,["f"])
            b=grouped_score(changed,["f"])
        np.testing.assert_allclose(a[person],b[person],atol=1e-12)


if __name__=="__main__":
    unittest.main()
