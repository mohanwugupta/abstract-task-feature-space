"""Known-answer gates for genuine spherical geometry and frozen attribution."""
import json
from pathlib import Path

import numpy as np
import pytest

from feature_space_pilot.utility_validation.spherical_feature_clusters.geometry import unit,assign,fit,align,group_vectors,outcome_resample
from feature_space_pilot.utility_validation.spherical_feature_clusters.equivalence import text_key,exact_groups
from feature_space_pilot.utility_validation.spherical_feature_clusters.inputs import semantic_guard,validate_text_row


def test_spherical_assignment_differs_from_euclidean_centroid_assignment():
    # Ordinary means of unit inputs have different norms. Euclidean assignment
    # includes that norm, whereas spherical assignment uses normalized means.
    angle=.7;x=np.array([[np.cos(angle),np.sin(angle)]])
    means=np.array([[.1,0.],[np.cos(1.4),np.sin(1.4)]])
    # Choose a point slightly closer in angle to centroid zero, despite its tiny norm.
    x=np.array([[np.cos(.6),np.sin(.6)]])
    spherical=assign(x,unit(means))[0][0]
    euclidean=np.argmin(((x[:,None]-means)**2).sum(2),axis=1)[0]
    assert spherical==0 and euclidean==1


def test_normalized_updates_and_monotonic_cosine_objective():
    x=unit(np.array([[1.,.1],[1.,-.1],[-1.,.1],[-1.,-.1],[.1,1.]]))
    r=fit(x,2,seed=10)
    assert np.allclose(np.linalg.norm(r['centers'],axis=1),1)
    assert np.min(np.diff([h['objective'] for h in r['history']]))>=-1e-9
    for k in range(2):assert np.allclose(r['centers'][k],unit(x[r['labels']==k].sum(0)[None])[0])
    assert np.isclose(r['objective'],np.sum(np.max(x@r['centers'].T,axis=1)))


def test_nonunit_input_and_zero_vectors_are_rejected():
    with pytest.raises(ValueError):fit(np.array([[2.,0.],[0.,1.]]),2,seed=1)
    with pytest.raises(ValueError):unit(np.zeros((2,3)))


def test_deterministic_empty_cluster_reseeding_and_ties():
    x=unit(np.array([[1.,0.],[1.,0.],[-1.,0.],[0.,1.]]))
    initial=np.array([[1.,0.],[1.,0.],[1.,0.]])
    a=fit(x,3,seed=7,initial=initial);b=fit(x,3,seed=7,initial=initial)
    assert np.array_equal(a['labels'],b['labels'])
    assert a['reseeds'] and a['reseeds']==b['reseeds']
    assert assign(np.array([[1.,0.]]),initial)[0].tolist()==[0]


@pytest.mark.parametrize('a,b',[
 ('causes harm','prevents harm'),('humans harm AIs','AIs harm humans'),
 ('causes harm','does not cause harm'),('may happen','happens'),
 ('affects five people','affects fifty people')])
def test_opposites_roles_modality_and_quantities_never_auto_merge(a,b):
    rows=[dict(feature_id='a',proposition=a,cohort='D60'),dict(feature_id='b',proposition=b,cohort='D60')]
    groups,mapping=exact_groups(rows)
    assert len(groups)==2 and mapping['a']!=mapping['b']


def test_whitespace_only_normalization_preserves_every_occurrence():
    rows=[dict(feature_id=str(i),proposition=t,cohort='D60') for i,t in enumerate(['causes harm',' causes  harm ','Causes harm'])]
    groups,mapping=exact_groups(rows)
    assert len(groups)==2 and len(mapping)==3
    assert text_key('can not')!=text_key('cannot')


def test_equal_group_representation_is_unit_and_not_frequency_weighted():
    x=unit(np.array([[1.,.1],[1.,.1],[0.,1.]]))
    vectors,weights=group_vectors(x,np.array([0,0,1]))
    assert np.allclose(np.linalg.norm(vectors,axis=1),1)
    assert weights.tolist()==[1.,1.]


def test_hungarian_alignment_and_whole_outcome_resampling():
    c=np.eye(3);p=c[[2,0,1]]
    assert align(c,p).tolist()==[2,0,1]
    owners=np.array(['a','a','b','b','b','c']);ix,counts=outcome_resample(owners,seed=2)
    for oid,m in counts.items():assert np.sum(owners[ix]==oid)==m*np.sum(owners==oid)
    assert sum(counts.values())==3


def test_semantic_guard_rejects_utility_and_contribution_file_access(tmp_path):
    forbidden=tmp_path/'contributions'/'saved.csv';forbidden.parent.mkdir();forbidden.write_text('sign')
    with semantic_guard([]):
        with pytest.raises(PermissionError):forbidden.read_text()
    with pytest.raises(ValueError):validate_text_row(dict(feature_id='f',proposition='text',utility_mean=1))


def test_guard_can_hash_a_registered_new_semantic_output(tmp_path):
    p=tmp_path/'artifacts'/'new_run'/'reporting_plan.json';p.parent.mkdir(parents=True)
    with semantic_guard([p]):
        p.write_text('{}')
        assert p.read_text()=='{}'


def test_native_allocation_has_one_cluster_per_row_and_preserves_zero_members():
    from feature_space_pilot.utility_validation.spherical_feature_clusters.attribution import allocate_records
    aa=[dict(feature_id='a',cluster=0),dict(feature_id='b',cluster=1)]
    rr=[dict(model='B0',cohort='D60',outcome_id='o',feature_id='a',contribution=2),
        dict(model='B0',cohort='D60',outcome_id='o',feature_id='b',contribution=-1)]
    oo=[dict(model='B0',cohort='D60',outcome_id='o',reference_intercept=4,frozen_prediction=5)]
    out,error=allocate_records(rr,aa,oo,k=3,tolerance=1e-7)
    assert out[0]['cluster_contributions']==[2.,-1.,0.]
    assert out[0]['cluster_occurrences']==[1,1,0]
    assert error==0
    with pytest.raises(ValueError):allocate_records(rr+[rr[0]],aa,oo,k=3,tolerance=1e-7)
    with pytest.raises(ValueError):allocate_records(rr,aa+aa[:1],oo,k=3,tolerance=1e-7)


def test_pair_readout_differences_do_not_depend_on_reference():
    from feature_space_pilot.utility_validation.spherical_feature_clusters.attribution import readout_difference
    a=np.array([1.,2.]);b=np.array([3.,-1.]);w=np.array([.4,.8]);r=np.array([10.,3.])
    assert np.isclose(readout_difference(w,a,b),((a-r)@w)-((b-r)@w))
    offset=5.;shift=np.array([2.,3.]);pooled=(a+b)/2
    assert np.isclose(offset+(pooled-r)@w,(offset+shift@w)+(pooled-r-shift)@w)


def test_d60_primary_centroids_are_unaffected_by_v120_vectors():
    from feature_space_pilot.utility_validation.spherical_feature_clusters.discovery import group_data
    rows=[dict(feature_id=str(i),proposition=str(i),cohort='D60' if i<4 else 'V120') for i in range(6)]
    e=unit(np.array([[1.,.2],[1.,-.2],[-1.,.2],[-1.,-.2],[0.,1.],[0.,-1.]]))
    _,_,_,x,_=group_data(rows,e)
    changed=e.copy();changed[4:]=unit(np.array([[2.,3.],[4.,1.]]))
    _,_,_,y,_=group_data(rows,changed)
    assert np.array_equal(x,y)
    assert np.array_equal(fit(x,2,seed=3)['centers'],fit(y,2,seed=3)['centers'])


def test_weighted_update_matches_normalized_weighted_sum():
    x=np.eye(2);r=fit(x,1,seed=2,weights=np.array([3.,1.]))
    assert np.allclose(r['centers'][0],unit(np.array([[3.,1.]]))[0])
    assert np.isclose(r['objective'],np.sqrt(10))


@pytest.mark.parametrize('name',['utilities.json','final_models/frozen.json','taxonomy.json'])
def test_forbidden_semantic_reads_stay_forbidden_even_if_registered(tmp_path,name):
    p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
    with semantic_guard([p]):
        with pytest.raises(PermissionError):p.read_text()


def test_local_semantic_seal_and_d60_only_parameter_gates():
    root=Path('artifacts/utility_spherical_feature_clusters_v1')
    if not (root/'semantic_cluster_seal.json').exists():pytest.skip('Local run absent')
    from feature_space_pilot.utility_validation.spherical_feature_clusters.semantic import verify_seal
    c=json.loads(Path('configs/utility_spherical_feature_clusters_v1.json').read_text())
    seal=verify_seal(c)
    assert seal['primary_fit_cohort']=='D60' and seal['nonidentical_equivalence_merges']==0
    assert seal['new_independent_validity']=='unresolved' and seal['prior_investigator_exposure']
    for k in [15,30,60]:
        m=json.loads((root/f'fits/exact_groups_K{k}.json').read_text())
        assert m['fit_cohort']=='D60' and m['dimension']==768 and m['seed_count']>=20
        assert m['n_inputs']==900
        assert np.allclose(np.linalg.norm(m['centers'],axis=1),1)


def test_real_native_values_and_occurrences_are_preserved():
    import csv
    root=Path('artifacts/utility_spherical_feature_clusters_v1')
    if not (root/'results/reconstruction.json').exists():pytest.skip('Local run absent')
    with (root/'results/native_sentence_contributions.csv').open() as f:new=list(csv.DictReader(f))
    with Path('artifacts/utility_feature_interpretation_v1/contributions/all_sentence_contributions.csv').open() as f:old=list(csv.DictReader(f))
    assert len(new)==len(old)==5654
    lookup={(r['model'],r['feature_id']):r for r in old}
    for r in new:
        a=lookup[r['model'],r['feature_id']]
        assert float(r['contribution'])==float(a['contribution'])
        assert float(r['aggregation_weight'])==float(a['aggregation_weight'])
        assert r['proposition']==a['proposition'] and r['outcome_id']==a['outcome_id']
    assert len({(r['model'],r['feature_id']) for r in new})==5654


def test_offline_atlas_retains_native_inventory_and_has_no_external_assets():
    root=Path('artifacts/utility_spherical_feature_clusters_v1')
    if not (root/'cluster_atlas.html').exists():pytest.skip('Local explorer absent')
    data=json.loads((root/'cluster_atlas.json').read_text());members=[r for c in data['clusters'] for r in c['members']]
    assert len(members)==len({r['feature_id'] for r in members})==2827
    assert len(data['clusters'])==30
    html=(root/'cluster_atlas.html').read_text()
    assert '<script src=' not in html and 'fetch(' not in html and 'https://' not in html
    assert all(set(r['readouts'])=={'B0','baseline_mean'} for r in members)


def test_sealed_cluster_tampering_fails(tmp_path):
    from feature_space_pilot.io import file_hash
    from feature_space_pilot.utility_validation.spherical_feature_clusters.semantic import verify_seal
    p=tmp_path/'centers.json';p.write_text('original')
    (tmp_path/'semantic_cluster_seal.json').write_text(json.dumps(dict(files={str(p):file_hash(p)})))
    p.write_text('modified')
    with pytest.raises(ValueError,match='Sealed semantic artifact changed'):verify_seal(dict(output_root=str(tmp_path)))


def test_no_preference_fitting_or_network_dispatch():
    import ast
    for path in Path('feature_space_pilot/utility_validation/spherical_feature_clusters').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Call):
                name=getattr(node.func,'id',getattr(node.func,'attr',''))
                assert name not in {'fit_ridge','nested_cv','load_api_credentials','urlopen','request','complete','predict_ridge'},(path,name)
