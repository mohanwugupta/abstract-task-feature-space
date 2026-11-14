import numpy as np
import pytest
from feature_space_pilot.utility_validation.feature_interpretation.numeric import recover, decompose, allocate, neutralize, block_interval


def test_pca_exact_centering_scaling_and_pooling():
    e=np.array([[1.,2.,3.],[4.,5.,6.]])
    model=dict(mode='pca',k=2,ridge=dict(weights=[2.,-3.],scale=[2.,4.],mean=[.4,-.2],intercept=1.3),pca=dict(axes=[[1.,0.,0.],[0.,1.,0.]],mean=[.1,.2,.3]))
    r=np.array([.5,.6,.7]); w,a=recover(model,r)
    parts=decompose(e,[.25,.75],w,r,a)
    m=np.array([.25,.75])@e
    expected=1.3+(((m-np.array([.1,.2,.3]))[:2]-[.4,-.2])/[2.,4.])@np.array([2.,-3.])
    assert parts['prediction']==pytest.approx(expected)
    assert parts['prediction']==pytest.approx(a+sum(parts['contributions']))


def test_basis_sign_and_orthogonal_change_invariance():
    model=dict(mode='pca',k=2,ridge=dict(weights=[2.,-3.],scale=[1.,1.],mean=[.4,-.2],intercept=1.3),pca=dict(axes=[[1.,0.,0.],[0.,1.,0.]],mean=[.1,.2,.3]))
    q=np.array([[0.,-1.],[1.,0.]])
    altered=dict(model,ridge=dict(model['ridge'],weights=(q@model['ridge']['weights']).tolist(),mean=(q@model['ridge']['mean']).tolist()),pca=dict(model['pca'],axes=(q@model['pca']['axes']).tolist()))
    w,a=recover(model,[.5,.6,.7]);v,b=recover(altered,[.5,.6,.7])
    assert np.allclose(w,v) and a==pytest.approx(b)


def test_mean_reference_changes_offset_not_predictions():
    model=dict(mode='mean',ridge=dict(weights=[2.,0.],scale=[4.,1.],mean=[1.,2.],intercept=3.))
    e=np.array([[1.,4.],[2.,5.]])
    w,a=recover(model,[0.,0.]); v,b=recover(model,[10.,20.])
    assert decompose(e,[.5,.5],w,[0.,0.],a)['prediction']==pytest.approx(decompose(e,[.5,.5],v,[10.,20.],b)['prediction'])


def test_multilabel_conservation_and_neutralization_no_renormalizing():
    c=np.array([2.,-1.,3.]); labels=[['a','b'],['b'],[]]
    allocated=allocate(c,labels)
    assert sum(allocated.values())==pytest.approx(sum(c))
    assert neutralize(4.,c,labels,'b')==pytest.approx(3.)
    assert neutralize(4.,c,labels,'uncodable')==pytest.approx(1.)


def test_group_bootstrap_keeps_outcomes_together():
    r=block_interval([1.,1.,2.,2.,3.,3.],['a','a','b','b','c','c'],seed=2,repetitions=100)
    assert r['low']>=1 and r['high']<=3 and r['n_groups']==3
    assert block_interval([1.,3.],['a','b'],seed=2,repetitions=100)['low'] is None


def test_neutralization_matches_actual_reference_embedding_substitution():
    model=dict(mode='mean',ridge=dict(weights=[2.,-1.],scale=[2.,3.],mean=[.2,-.3],intercept=3.))
    e=np.array([[1.,2.],[3.,5.],[-1.,3.]]);weights=np.array([.1,.3,.6]);reference=np.array([.5,.1])
    w,a=recover(model,reference);before=decompose(e,weights,w,reference,a)
    replaced=e.copy();replaced[[0,2]]=reference
    direct=3.+((weights@replaced-np.array([.2,-.3]))/[2.,3.])@np.array([2.,-1.])
    assert neutralize(before['prediction'],before['contributions'],[['target'],['other'],['target','other']],'target')==pytest.approx(direct)
