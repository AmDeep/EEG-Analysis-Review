import numpy as np
import stage45_reference as s
import stage46_personal_reference as p


def test_stationary_pre_post():
    x=np.random.default_rng(45).normal(size=(10,28,500))
    x[:,:,275:400]=x[:,:,75:200]
    stats=s.screen(x)
    np.testing.assert_allclose(stats["log_change"],0)
    np.testing.assert_allclose(stats["evoked"],stats["placebo"])
    for c in s.CENTRAL:
        assert np.isclose(stats[c+"_corr"][s.CHANNELS.index(c)],1)


def test_personal_reference_avoids_direct_self_weight():
    x=np.random.default_rng(46).normal(size=(18,28,500))
    for target in s.CENTRAL:
        for weights in p.references(x,target).values():
            assert weights[s.CHANNELS.index(target)]==0
            assert np.isfinite(weights).all()


def test_later_ratings_do_not_change_reference():
    x=np.random.default_rng(47).normal(size=(20,28,500))
    i,j=np.array([10,12,15]),np.array([11,13,17])
    a=p.evaluate(x,"Cz",i,j,np.arange(20))
    b=p.evaluate(x,"Cz",i,j,-np.arange(20))
    for first,second in zip(a,b):
        assert first["match"]==second["match"]
        assert first["energy"]==second["energy"]
        assert np.isclose(first["sd"]+second["sd"],1)
