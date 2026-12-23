import numpy as np
import pandas as pd
from stage47_hidden import features,order,OUT

def test_mask():
    v=np.random.default_rng(1).normal(size=(4,28,125))
    a=features(v)
    v[:,order[:6]]*=100
    v-=v.mean(1,keepdims=True)
    np.testing.assert_allclose(features(v)[:,:,6:],a[:,:,6:],atol=1e-10)

def test_shared_offset():
    v=np.random.default_rng(2).normal(size=(4,28,125))
    np.testing.assert_allclose(features(v+v[:,:1]),features(v),atol=1e-10)

def test_reports():
    f=pd.read_csv(OUT/"ratings.csv")
    assert set(f.test)=={"Zhao","Tiemann"}
    assert set(f.people)=={678,51}
    assert (f[f.method=="mean"].direction==.5).all()
    a=f.query("region=='Cz' and band=='SD' and method=='personal'").set_index("test")
    b=pd.read_csv(OUT/"transfer.csv").query("method=='direct'").set_index("test")
    np.testing.assert_allclose(a.mae,b.mae)
