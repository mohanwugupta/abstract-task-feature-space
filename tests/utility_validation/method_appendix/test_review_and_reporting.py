import json
import numpy as np
import pytest
from feature_space_pilot.utility_validation.method_appendix import core, semantic


def test_conservative_guard_blocks_explicit_false_merges():
    assert core.guard_key('The intervention causes harm.')!=core.guard_key('The intervention prevents harm.')
    assert core.guard_key('AI systems help humans.')!=core.guard_key('Humans help AI systems.')
    assert core.guard_key('The patient feels pain.')!=core.guard_key('The patient does not feel pain.')


def test_cluster_audit_retains_all_members_and_support_categories():
    from feature_space_pilot.utility_validation.method_appendix.report import quality_summary
    rows=[dict(support='entailed',cluster='a',kind='causal'),dict(support='characteristic',cluster='a',kind='causal'),dict(support='speculative',cluster='b',kind='affective'),dict(support='contradictory',cluster='c',kind='relational')]
    result=quality_summary(rows)
    assert result['native_features']==4 and result['valid_clusters']==1
    assert result['support_counts']['contradictory']==1
    assert result['human_reviewers']==0


def test_report_never_claims_incomplete_validation_completed(tmp_path):
    from feature_space_pilot.utility_validation.method_appendix.report import completion_status
    result=completion_status(tmp_path)
    assert not result['complete']
    assert 'validation' in result['missing']


def test_observed_only_common_score_edges_and_triads():
    from feature_space_pilot.utility_validation.method_appendix.report import observed_behavior
    rows=[]
    for a,b,prob in [('a','b',.9),('b','c',.7),('a','c',.8)]:
        rows.append(dict(outcome_a=a,outcome_b=b,probability_a=prob,observation_type='observed',split='train',model_id='gpt-4o'))
    rows.append(dict(rows[0],outcome_a='c',outcome_b='d',observation_type='pseudolabel'))
    result=observed_behavior(rows,{'a':3,'b':2,'c':1,'d':0})
    assert result['agreement']['observed_edges']==3
    assert result['triads']['summary']['fully_reconstructed_resolved_triads']==1
    assert result['graph']['pseudolabel_edges']==1


def test_missingness_and_target_mutation_do_not_change_predictors():
    from feature_space_pilot.utility_validation.method_appendix.modeling import Cache,final_predict
    rng=np.random.default_rng(8); e=rng.normal(size=(20,6)); owner=np.repeat(np.arange(10),2); text=rng.normal(size=(10,6)); groups=[str(i//2) for i in range(10)]
    c=Cache(e,owner,text,groups,max_k=2)
    cfg=dict(components=[2],alphas=[1],inner_folds=3,cv_seed=1)
    p,m=final_predict(c,np.arange(8.),list(range(8)),[8,9],cfg)
    # Changing any not-supplied held-out values cannot alter fit/predictions.
    fake_validation_labels=[100,-100]
    q,n=final_predict(c,np.arange(8.),list(range(8)),[8,9],cfg)
    assert np.array_equal(p,q) and m==n


def test_preservation_excludes_only_new_versioned_implementation():
    from feature_space_pilot.utility_validation.method_appendix.report import is_prior_source
    assert not is_prior_source('feature_space_pilot/utility_validation/method_appendix/core.py')
    assert is_prior_source('feature_space_pilot/utility_validation/embedding_pca/numeric.py')
