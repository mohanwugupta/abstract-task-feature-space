"""Utility-blind basic native-proposition QA; never filters or merges features."""
from .inputs import ROOT,read,csv_rows,freeze,table,sha


def structural_sample(rows,descriptions,ids):
    if not set(ids)<=set(descriptions):raise ValueError('Missing sampled original description')
    sample=[]
    for r in rows:
        if int(r['id']) not in ids:continue
        sample.append(dict(id=int(r['id']),outcome_id=r['outcome_id'],description=descriptions[int(r['id'])],run=int(r['run']),feature_idx=int(r['feature_idx']),verbatim_feature=r['verbatim_feature'],status=r['status'],exact_restatement=r['verbatim_feature'].strip().casefold()==descriptions[int(r['id'])].strip().casefold()))
    if {r['id'] for r in sample}!=set(ids):raise ValueError('Sample missing native lists')
    return dict(features=sample,selected_original_ids=sorted(ids),policy='Preserve every native occurrence, including repeats and opposites; structural/semantic flags never change corpus or prompts',outcome_targets_supplied=False,human_validation=False)


def prepare():
    spec=read(ROOT/'corpus510/generation_spec.lock.json');roster=csv_rows(ROOT/'audit/outcome_crosswalk.csv');rows=csv_rows(ROOT/'corpus510/feature_corpus_510.csv')
    result=structural_sample(rows,{int(r['id']):r['description'] for r in roster},spec['qa_original_ids'])
    freeze(ROOT/'corpus510/QA_blinded_packet.json',result)
    table(ROOT/'corpus510/QA_blinded_packet.csv',result['features'])
    return result


def require_review():
    path=ROOT/'corpus510/QUALITY_REVIEW.json'
    if not path.exists():raise ValueError('Predeclared utility-blind corpus QA review must precede final fitting')
    review=read(path)
    if review['packet_sha256']!=sha(ROOT/'corpus510/QA_blinded_packet.json') or review['selected_original_ids']!=read(ROOT/'corpus510/generation_spec.lock.json')['qa_original_ids'] or not review['no_features_filtered']:raise ValueError('Quality review does not match frozen original sample')
    return review
