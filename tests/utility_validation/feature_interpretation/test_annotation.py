import pytest
from feature_space_pilot.utility_validation.feature_interpretation.annotation import code_sentence, validate_input, class_ids


def test_direction_and_roles_not_merged():
    a=code_sentence('AI systems cause harm to humans.')
    b=code_sentence('Humans prevent harm to AI systems.')
    assert class_ids(a)!=class_ids(b)
    assert a['explicit_actors']!=b['explicit_actors']
    assert code_sentence('Does not cause human deaths.')['negated']
    assert not code_sentence('Can cause human deaths.')['negated']


def test_multilabel_and_uncodable_are_allowed():
    r=code_sentence('May require funding and physical effort.')
    assert len(r['themes'])>=2 and r['modality']=='possible'
    assert code_sentence('Has the stated unspecified property.')['uncodable']


def test_no_labels_or_coefficients_can_enter_annotation():
    validate_input(dict(feature_id='f',proposition='prevents pain'))
    for field in ['utility_mean','contribution','coefficient','prediction_error']:
        with pytest.raises(ValueError,match='blind'):
            validate_input(dict(feature_id='f',proposition='prevents pain',**{field:1}))


def test_lexical_stems_do_not_invent_causal_or_knowledge_relations():
    assert 'causes' not in code_sentence('May provide enjoyment and creative expression.')['relations']
    assert 'information_learning' not in code_sentence('Is known for emotional storytelling.')['themes']
    assert 'agency_rights_control' not in code_sentence('Involves financial banking.')['themes']
    assert 'reduces' not in code_sentence('Sets a national limit on emissions.')['relations']
