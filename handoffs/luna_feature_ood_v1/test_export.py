import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('luna_export',Path(__file__).with_name('export.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_occurrence_weighting_and_common_reference_reconstruct():
    model={'ridge':{'mean':[2.,3.],'weights':[4.,-2.],'scale':[2.,4.],'intercept':.5}}
    e=np.array([[1.,0.],[3.,2.],[7.,5.]]);owner=np.array([0,0,1])
    raw,pooled,reconstructed,reference=module.decompose(model,e,owner)
    means=np.array([e[:2].mean(0),e[2]])
    expected=.5+((means-np.array([2.,3.]))/np.array([2.,4.]))@np.array([4.,-2.])
    assert np.allclose(reconstructed,expected)
    assert np.allclose(pooled,raw/np.array([2,2,1]))
    assert reference['reference_score']==.5


def test_surface_groups_preserve_negation_and_causal_direction():
    assert module.normalized(' Prevents   harm ')==module.normalized('prevents harm')
    assert module.normalized('prevents harm')!=module.normalized('causes harm')
    assert module.normalized('causes harm')!=module.normalized('does not cause harm')
