"""Scientific invariants for Munich dose labels, sessions, and variance tests."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from stage25_munich_prepare import trial_table
from stage25_munich_analysis import normalize_session, order_adjust, demographic_adjust
from stage23_bsv86_analysis import variance_table
from sklearn.model_selection import GroupKFold


class MunichChecks(unittest.TestCase):
    def test_demographic_adjustment_preserves_within_person_variation(self):
        rows=[]
        for person in range(20):
            age=20+2*person;female=person%2
            for level in [1,2,3,4]:
                for residual in [-1,0,1]:
                    rows.append(dict(global_subject=str(person),intensity_level=level,
                        recorded_age_years=age,recorded_sex='f' if female else 'm',
                        f=level+.2*age+female+residual))
        d=pd.DataFrame(rows)
        original,adjusted=demographic_adjust(d,['f'])
        keys=['global_subject','intensity_level']
        np.testing.assert_allclose(adjusted.groupby(keys).f.var(),original.groupby(keys).f.var())
        self.assertLess(adjusted.groupby(keys).f.mean().unstack().std().max(),1e-10)

    def test_missing_trial_counts_only_delivered_exposures(self):
        lines=[];j=0
        for i in range(80):
            if i%20==0:
                j+=1;lines.append(f'Mk{j}=Stimulus,S {8+2*(i//20)},{10000*(i+1)-100},1,0')
            if i==12:continue
            for kind,desc,sample in [('Stimulus',f'S {i%4+1}',10000*(i+1)),
                ('Laser','L 1',10000*(i+1)+3020),('Comment','40',10000*(i+1)+6100)]:
                j+=1;lines.append(f'Mk{j}={kind},{desc},{sample},1,0')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'sub-097_ses-1_task-varPain_eeg.vmrk'
            p.write_text('\n'.join(lines));d=trial_table(p)
        self.assertEqual(d.recorded_commands.iloc[0],79)
        self.assertEqual(d.trial_order.max(),79)
        self.assertEqual(d.groupby('recorded_block').size().tolist(),[19,20,20,20])
        self.assertEqual(d.trial_fraction.max(),1)

    def test_laser_alignment_and_missing_pulse(self):
        lines=['Brain Vision Data Exchange Marker File, Version 1.0']
        j=0
        for i in range(80):
            level=i%4+1
            for kind,desc,sample in [('Stimulus',f'S  {level}',10000*(i+1)),
                ('Laser','L  1',10000*(i+1)+3020),('Comment','40',10000*(i+1)+6100)]:
                if i==12 and kind!='Stimulus':continue
                j+=1;lines.append(f'Mk{j}={kind},{desc},{sample},1,0')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'sub-001_ses-1_task-varPain_eeg.vmrk'
            p.write_text('\n'.join(lines))
            d=trial_table(p)
        self.assertEqual(len(d),79)
        self.assertEqual(d.missing_laser_commands.iloc[0],1)
        self.assertEqual(d.epoch.max(),78)
        self.assertEqual(d.trial_order.max(),79)
        np.testing.assert_allclose(d.command_to_laser_s,3.020)
        self.assertEqual(d.groupby('intensity_level').laser_energy_j.first().tolist(),[2.5,3,3.5,4])

    def test_baseline_normalization_is_session_specific(self):
        d=pd.DataFrame(dict(global_subject=['p']*8,subject_session=['p1']*4+['p2']*4,
            f_baseline=[1,2,3,4,10,20,30,40],f_response=[2,3,4,5,20,30,40,50]))
        out=normalize_session(d)
        np.testing.assert_allclose(out.f_z,out.f_z.iloc[0])
        self.assertEqual(out.global_subject.unique().tolist(),['p'])

    def test_fourth_dose_is_high_not_third(self):
        rows=[]
        rng=np.random.default_rng(25)
        for person in range(30):
            samples=rng.normal(size=20)
            samples=(samples-samples.mean())/samples.std(ddof=1)
            for k in [1,2,3,4]:
                scale=2 if k==4 else 1
                for value in scale*samples+person:
                    rows.append(dict(global_subject=str(person),intensity_level=k,f=value))
        with threadpool_limits(limits=1):
            v,l=variance_table(pd.DataFrame(rows),['f'],'test',boots=99,level_values=[1,2,3,4])
        self.assertAlmostEqual(v.within_geomean_var_ratio.iloc[0],4)
        self.assertEqual(l.intensity_level.tolist(),[1,2,3,4])
        spread=l.set_index('intensity_level').within_geomean_sd
        self.assertAlmostEqual(spread.loc[4]/spread.loc[1],2)

    def test_order_adjustment_removes_synthetic_habituation(self):
        rows=[]
        for person in range(15):
            for trial in range(80):
                k=trial%4+1;t=trial/79
                rows.append(dict(global_subject=str(person),intensity_level=k,trial_fraction=t,
                    previous_intensity=2.5,previous_isi_s=10.,outcome=person+2*k-3*(t-.5)))
        d=pd.DataFrame(rows)
        adjusted,_,_=order_adjust(d,['outcome'])
        expected=np.array([int(p)+2*k for p,k in zip(d.global_subject,d.intensity_level)])
        np.testing.assert_allclose(adjusted.outcome,expected,atol=1e-10)

    def test_both_sessions_stay_in_same_fold(self):
        people=np.repeat(np.arange(20),160)
        d=pd.DataFrame({'person':people})
        for train,test in GroupKFold(5,shuffle=True,random_state=23).split(d,groups=people):
            self.assertFalse(set(people[train])&set(people[test]))
            self.assertTrue(all(np.sum(people[test]==p)==160 for p in set(people[test])))


if __name__=='__main__':unittest.main()
