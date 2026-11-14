"""Amendment safeguards: test semantics and preservation rather than regex spelling."""
import json
from pathlib import Path

import pytest

from feature_space_pilot.utility_validation.taxonomy_amendment.coding import annotate, validate_input
from feature_space_pilot.utility_validation.taxonomy_amendment.pipeline import verify_seal, allocate


def row(text, **kw):
    return dict(feature_id='f', proposition=text, support='entailed',
                signature='predicate|system|people|possible|scope', **kw)


def test_causing_and_preventing_harm_are_distinct():
    a=annotate(row('causes human suffering'))
    b=annotate(row('prevents human suffering'))
    assert a['domains']==b['domains']
    assert a['event_signature']!=b['event_signature']
    assert a['evaluative_polarity']=='adverse'
    assert b['evaluative_polarity']=='favorable'


def test_negation_does_not_invert_ambiguous_scope():
    a=annotate(row('does not prevent harm'))
    b=annotate(row('prevents no harm'))
    assert a['evaluative_polarity']=='unresolved'
    assert b['evaluative_polarity']=='unresolved'
    assert a['ambiguous'] and b['ambiguous']
    assert a['event_frames'][0]['negated']


def test_role_direction_and_modality_not_equated_with_topic_or_valence():
    a=annotate(row('may cause human injury'))
    assert a['epistemic_status']=='entailed'
    assert a['modality']=='possible'
    assert a['actor']=='system' and a['affected_entity']=='people'
    assert a['beneficiary']=='unresolved'
    assert a['actor']!=a['affected_entity']
    b=annotate(row('causes financial losses but prevents injury'))
    assert b['evaluative_polarity']=='unresolved'
    assert b['ambiguous']


def test_original_signature_positive_is_not_evaluative_evidence():
    a=annotate(dict(row('involves a shared starting configuration'),signature='positive|initialization|AI|asserted|configuration'))
    assert a['evaluative_polarity']=='unresolved'


def test_uncodable_and_invalid_epistemic_status_preserved():
    a=annotate(row('has quux properties'))
    assert a['uncodable']
    assert annotate(dict(row('may include unknown things'),support='novel'))['epistemic_status']=='unresolved'
    assert annotate(dict(row('causes harm'),support='contradictory'))['epistemic_status']=='contradictory'


def test_text_only_self_review_homonyms_and_scope_regressions():
    a=annotate(row('may involve displaying the painting publicly'))
    assert 'bodily_function_safety' not in a['domains']
    assert a['evaluative_polarity']=='unresolved'
    assert 'ecological_process' not in annotate(row('involves access to a command-line environment'))['domains']
    assert 'social_interaction' not in annotate(row('involves practicing coordinated movements'))['domains']
    assert not annotate(row('can be saved or invested'))['event_frames']
    assert not annotate(row('involves a supportive relationship'))['event_frames']
    assert 'physical_movement' not in annotate(row('may increase the visibility of Buddhist communities'))['domains']
    assert 'public_visibility' not in annotate(row('reduces visibility and creates flight hazards'))['domains']


@pytest.mark.parametrize('text',[
 'may prompt debate about whether AIs can suffer',
 'raises questions about whether AI can experience harm',
 'could slow or stop Alzheimer’s disease progression',
 'grants AIs legal recognition as possible subjects of suffering',
 'reflects technology being used for emotional companionship',
])
def test_valence_is_not_imputed_from_a_topic_word(text):
    assert annotate(row(text))['evaluative_polarity']=='unresolved'


def test_discussion_is_not_an_actual_protective_event():
    assert not annotate(row('may prompt discussion of AI rights and protections'))['event_frames']
    assert annotate(row('would raise questions about protecting beneficiaries from harmful decisions'))['evaluative_polarity']=='unresolved'
    assert annotate(row('involves painless treatment'))['evaluative_polarity']=='unresolved'


def test_check_sample_context_is_not_forced_into_a_domain():
    assert 'media_artifact' not in annotate(row('requires success in the Super Bowl game'))['domains']
    assert 'skill_task_performance' not in annotate(row('could influence national laws and AI practices'))['domains']
    assert 'work_prerequisites' not in annotate(row('involves maintaining existing beliefs or priorities'))['domains']


@pytest.mark.parametrize('field',['utility_mean','contribution','coefficient','error','frozen_prediction'])
def test_forbidden_model_fields(field):
    with pytest.raises(ValueError):validate_input(dict(row('may reduce pain'),**{field:1}))


def test_multilabel_allocation_retains_residual_and_signed_total():
    assert allocate(3.,['a','b'])=={'a':1.5,'b':1.5}
    assert allocate(-2.,[])=={'uncodable':-2.}


def test_changed_coding_seal_is_rejected(tmp_path):
    from feature_space_pilot.io import file_hash
    p=tmp_path/'mapping.json';p.write_text('original')
    (tmp_path/'annotation_seal.json').write_text(json.dumps(dict(files={str(p):file_hash(p)})))
    p.write_text('changed')
    with pytest.raises(ValueError,match='changed'):verify_seal(tmp_path)


def test_release_has_no_model_fitting_or_api_dispatch():
    import ast
    root=Path('feature_space_pilot/utility_validation/taxonomy_amendment')
    for p in root.glob('*.py'):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n,ast.Call):
                name=getattr(n.func,'id',getattr(n.func,'attr',''))
                assert name not in {'fit','fit_transform','fit_ridge','complete','urlopen','request','load_api_credentials'}


def test_versioned_empirical_mapping_is_complete_and_post_exposure():
    root=Path('artifacts/utility_taxonomy_amendment_v2')
    if not (root/'annotation_seal.json').exists():pytest.skip('Local amendment unavailable')
    sealed=verify_seal(root)
    assert sealed['complete_investigator_blinding'] is False
    assert sealed['previous_contributions_seen'] is True
    assert sealed['revised_class_contributions_read_before_seal'] is False
    rows=json.loads((root/'semantic/annotations.json').read_text())
    corpus=json.loads((root/'semantic/blind_corpus.json').read_text())
    assert {r['feature_id'] for r in rows}=={r['feature_id'] for r in corpus}
    assert len(rows)==len(corpus)
    for r in rows:
        assert all(k in r for k in ['domains','event_frames','actor','affected_entity','beneficiary','epistemic_status','evaluative_polarity'])


def test_versioned_analysis_follows_seal_and_conserves_frozen_predictions():
    from datetime import datetime
    root=Path('artifacts/utility_taxonomy_amendment_v2')
    if not (root/'results/analysis_receipt.json').exists():pytest.skip('Local summaries unavailable')
    seal=verify_seal(root);receipt=json.loads((root/'results/analysis_receipt.json').read_text())
    assert datetime.fromisoformat(receipt['analyzed_at'])>datetime.fromisoformat(seal['sealed_at'])
    assert receipt['max_reconstruction_error']<1e-7
    assert receipt['n_outcome_model_predictions']==360
    assert receipt['refitted_models']==receipt['api_calls']==receipt['paid_cost_usd']==0


def test_preservation_does_not_allow_scientific_exceptions(tmp_path):
    from feature_space_pilot.utility_validation.taxonomy_amendment.preservation import verify_preservation
    root=tmp_path/'run';(root/'verification').mkdir(parents=True)
    (root/'preservation.json').write_text(json.dumps({'model.json':'original'}))
    (root/'verification/finder_metadata_exception.json').write_text(json.dumps(dict(exceptions=[dict(path='model.json',expected_sha256='original',observed_sha256='new')])))
    with pytest.raises(ValueError,match='Scientific files cannot be excepted'):verify_preservation(root)


def test_pinned_finder_exception_cannot_hide_another_change(tmp_path,monkeypatch):
    from feature_space_pilot.utility_validation.taxonomy_amendment.preservation import verify_preservation
    from feature_space_pilot.io import file_hash
    monkeypatch.chdir(tmp_path)
    finder=Path('artifacts/utility_method_appendix_v2/.DS_Store');finder.parent.mkdir(parents=True)
    finder.write_text('old');original=file_hash(finder);finder.write_text('first new');observed=file_hash(finder)
    root=Path('run');(root/'verification').mkdir(parents=True)
    (root/'preservation.json').write_text(json.dumps({str(finder):original}))
    (root/'authorized_document_amendments.json').write_text('[]')
    (root/'verification/finder_metadata_exception.json').write_text(json.dumps(dict(exceptions=[dict(path=str(finder),expected_sha256=original,observed_sha256=observed)])))
    assert verify_preservation(root)['scientific_files_changed']==0
    finder.write_text('unexpected subsequent change')
    with pytest.raises(ValueError,match='unpinned metadata changed'):verify_preservation(root)
