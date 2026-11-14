"""Standalone read-only handoff verification: Python3.11+ and NumPy only.

python handoffs/luna_feature_ood_v1/verify.py [--check-sources]
Does not load the encoder, fit a model, contact any service or write files.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text())


def rows(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))


def verify(check_sources=False):
    if (ROOT/'EXPORT_MANIFEST.json').exists():
        for name,h in read(ROOT/'EXPORT_MANIFEST.json')['files'].items():
            if sha(ROOT/name)!=h:raise ValueError('Handoff file changed: '+name)
    source=read(ROOT/'SOURCE_MANIFEST.json');repo=ROOT.parents[1]
    if check_sources:
        for name,h in source['files'].items():
            if sha(repo/name)!=h:raise ValueError('Original source changed: '+name)
    outcomes=rows('outcomes.csv');features=rows('features.csv');contributions=rows('feature_contributions.csv')
    with np.load(ROOT/'feature_vectors.npz',allow_pickle=False) as z:
        e=z['feature_embeddings'];owner=z['feature_owner'];text=z['outcome_text_embeddings'];ids=z['feature_row_ids'];oids=z['outcome_ids']
    assert len(outcomes)==510 and len(features)==len(contributions)==8046
    assert e.shape==(8046,768) and text.shape==(510,768) and e.dtype==text.dtype==np.float32
    assert np.array_equal(oids,np.arange(510)) and [int(r['outcome_id']) for r in outcomes]==list(range(510))
    assert np.array_equal(owner,[int(r['outcome_id']) for r in features])
    assert ids.tolist()==[r['feature_row_id'] for r in features]==[r['feature_row_id'] for r in contributions]
    assert len({(r['generation_id'],r['within_run_position']) for r in features})==8046
    for i,r in enumerate(features):
        assert int(r['embedding_row'])==i==int(contributions[i]['embedding_row'])
        assert r['verbatim_feature']==contributions[i]['verbatim_feature']
        assert int(contributions[i]['outcome_id'])==int(owner[i])
    for i,r in enumerate(outcomes):
        assert hashlib.sha256(r['description'].encode()).hexdigest()==r['description_sha256']
    assert np.isfinite(e).all() and np.isfinite(text).all()
    assert np.allclose(np.linalg.norm(e,axis=1),1,atol=1e-5,rtol=0)
    assert np.allclose(np.linalg.norm(text,axis=1),1,atol=1e-5,rtol=0)
    means=np.array([e[owner==i].astype(float).mean(0) for i in range(510)])
    reconstruction_errors={};model_hashes={}
    pre=read(ROOT/'frozen_models/preprocessing.json')
    for name,spec in pre['final_models'].items():
        path=ROOT/'frozen_models'/(name+'.json');model_hashes[name]=sha(path)
        assert sha(path)==spec['sha256']
        original=source['source_root']+'/final510/models/'+name+'.json'
        assert sha(path)==source['files'][original]
        m=read(path);ridge=m['ridge'];mode=m['mode']
        if mode=='mean':x=means
        elif mode=='text':x=text.astype(float)
        elif mode=='pca':x=(means-np.asarray(m['pca']['mean']))@np.asarray(m['pca']['axes'])[:m['k']].T
        else:raise ValueError('Unsupported exported model')
        p=ridge['intercept']+((x-ridge['mean'])/ridge['scale'])@np.asarray(ridge['weights'])
        expected=np.array([float(r[name+'_prediction']) for r in outcomes])
        error=float(np.max(np.abs(p-expected)));assert error<1e-10
        reconstruction_errors[name]=error
    ref=read(ROOT/'contribution_reference.json');m=read(ROOT/'frozen_models/source_augmented_baseline_mean.json');r=m['ridge']
    assert np.allclose(means.mean(0),ref['reference_embedding'],atol=1e-14,rtol=0)
    assert np.array_equal(r['mean'],ref['reference_embedding'])
    direction=np.asarray(r['weights'])/r['scale'];raw=(e.astype(float)-ref['reference_embedding'])@direction
    counts=np.bincount(owner);pooled=raw/counts[owner]
    assert np.allclose(raw,[float(r['unpooled_signed_score']) for r in contributions],atol=1e-12,rtol=0)
    assert np.allclose(pooled,[float(r['pooled_contribution']) for r in contributions],atol=1e-12,rtol=0)
    assert np.allclose(1/counts[owner],[float(r['pool_weight']) for r in contributions],atol=1e-15,rtol=0)
    recon=ref['reference_score']+np.bincount(owner,weights=pooled,minlength=510)
    expected=np.array([float(o['source_augmented_baseline_mean_prediction']) for o in outcomes]);err=float(np.max(np.abs(recon-expected)));assert err<1e-10
    if check_sources:
        base=repo/source['source_root']/'corpus510'
        assert np.array_equal(e,np.load(base/'features.npy'))
        assert np.array_equal(owner,np.load(base/'owners.npy'))
        assert np.array_equal(text,np.load(base/'text.npy'))
    candidates=rows('feature_candidates.csv');inventory=rows('exact_proposition_inventory.csv')
    assert sum(int(r['n_occurrences']) for r in inventory)==8046
    assert len({r['proposition'].casefold() for r in inventory})==len(inventory)
    byid={r['candidate_id']:r for r in candidates}
    for pair in rows('candidate_pairs.csv'):
        a=set(json.loads(byid[pair['candidate_a']]['outcome_ids']));b=set(json.loads(byid[pair['candidate_b']]['outcome_ids']))
        assert len(a&b)==int(pair['n_joint_outcomes'])
    result=dict(status='All exports verified offline',original_outcomes=510,native_occurrences=8046,unique_exact_propositions=len(inventory),repeated_wording_occurrences_preserved=8046-len(inventory),all_six_model_replay_max_absolute_errors=reconstruction_errors,max_contribution_reconstruction_error=err,tolerance=1e-10,n_candidates=len(candidates),models_byte_identical_to_originals=True,original_sources_checked=check_sources,api_calls=0,refits=0,novel_outcomes=0)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check-sources',action='store_true');args=p.parse_args()
    print(json.dumps(verify(args.check_sources),indent=2))
