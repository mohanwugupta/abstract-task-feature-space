import numpy as np
from feature_space_pilot.utility_validation.method_appendix import modeling


def fixture():
    rng=np.random.default_rng(5)
    return rng.normal(size=(32,8)),np.repeat(np.arange(8),4),rng.normal(size=(8,8)),[str(i//2) for i in range(8)]


def test_pca_training_only_and_outcome_balanced_covariance():
    e,owner,text,groups=fixture()
    c=modeling.Cache(e,owner,text,groups,balanced=True,max_k=2)
    p=c.pca([0,1,2,3])
    mutant=e.copy(); mutant[owner>=4]+=10000
    d=modeling.Cache(mutant,owner,text,groups,balanced=True,max_k=2)
    q=d.pca([0,1,2,3])
    assert np.allclose(p['axes'],q['axes'])
    assert np.allclose(p['mean'],q['mean'])
    assert set(p['training_feature_indices'])==set(np.flatnonzero(owner<4))
    assert np.allclose(c.fitting_weights([0,1,2,3]),.25)


def test_stored_sentence_weights_reconstruct_outcome_vector():
    e,owner,text,groups=fixture()
    weights=np.tile([.1,.2,.3,.4],8)
    c=modeling.Cache(e,owner,text,groups,sentence_weights=weights,max_k=2)
    for i in range(8): assert np.allclose(c.mean[i],weights[owner==i]@e[owner==i])


def test_final_fit_never_receives_validation_labels_and_replays():
    e,owner,text,groups=fixture()
    c=modeling.Cache(e,owner,text,groups,max_k=2)
    y=np.arange(6.)
    config={'components':[2],'alphas':[1.], 'inner_folds':3,'cv_seed':10}
    p,model=modeling.final_predict(c,y,list(range(6)),[6,7],config,mode='pca')
    assert len(p)==2
    assert model['training_indices']==list(range(6))
    assert np.allclose(p,modeling.replay_model(c,model,[6,7]))


def test_simpler_within_one_category_standard_error():
    result=modeling.select_candidate({'B0':[1,1,1,1], 'B1':[.95,1.05,.95,1.05], 'B2':[.5,.6,.5,.6]}, ['a','a','b','b'], ['B0','B1','B2'])
    assert result['selected']=='B2'
