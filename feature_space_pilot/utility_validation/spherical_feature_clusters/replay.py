"""Offline deterministic replay of all fits/resamples and frozen accounting."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score

from ...io import file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read
from .inputs import load,semantic_guard,source_paths
from .preservation import verify_preservation
from .geometry import unit,multistart,assign,align,group_vectors,outcome_resample
from .discovery import group_data
from .semantic import verify_seal,csv_rows
from .attribution import allocate_records


def run(config):
    seal=verify_seal(config);preservation=verify_preservation(config);root=Path(config['output_root'])
    maximum=0.;bootstrap_error=0.;fits_replayed=0
    with semantic_guard([*source_paths(config).values(),*root.rglob('*')]):
        rows,e,_=load(config);gg,mapping,gi,x,_=group_data(rows,e)
        owners=np.array([r['outcome_id'] for r in rows[:944]])
        variants=[(f'exact_groups_K{k}',x,k,None) for k in [config['primary_k'],*config['sensitivity_k']]]
        variants += [('native_occurrences_K30',unit(e[:944]),30,None),('outcome_equal_K30',unit(e[:944]),30,np.array([1/np.sum(owners==oid) for oid in owners]))]
        for tag,v,k,weight in variants:
            best,_=multistart(v,k,config['initialization_seeds'],weights=weight,max_iter=config['max_iterations'],tolerance=config['convergence_tolerance'])
            old=read(root/'fits'/(tag+'.json'));maximum=max(maximum,float(np.max(abs(best['centers']-np.asarray(old['centers'])))))
            if best['seed']!=old['best_seed'] or best['labels'].tolist()!=old['labels'] or maximum>1e-12:raise ValueError('Spherical replay differs from frozen centers/labels')
            fits_replayed+=len(config['initialization_seeds'])
        original=read(root/'fits/exact_groups_K30.json');centers=np.asarray(original['centers']);labels=np.asarray(original['labels'])
        resamples=read(root/'validity/outcome_bootstrap.json')
        for b,record in enumerate(resamples):
            ix,counts=outcome_resample(owners,seed=config['bootstrap_seed']+b);present=np.array(sorted(set(gi[ix])));v,_=group_vectors(e[ix],gi[ix])
            best,_=multistart(v,30,config['initialization_seeds'][:config['bootstrap_initializations']],max_iter=config['max_iterations'],tolerance=config['convergence_tolerance'])
            aligned=align(centers,best['centers'])[best['labels']]
            error=max(abs(best['objective']-record['best_objective']),abs(adjusted_rand_score(labels[present],aligned)-record['ARI']),abs(normalized_mutual_info_score(labels[present],aligned)-record['NMI']))
            bootstrap_error=max(bootstrap_error,error)
            if counts!=record['outcome_multiplicities'] or error>1e-10:raise ValueError('Whole-outcome bootstrap replay differs')
            fits_replayed+=config['bootstrap_initializations']
        aa=read(root/'semantic/assignments.json')
        if [r['feature_id'] for r in aa]!=[r['feature_id'] for r in rows]:raise ValueError('Assignment occurrence order changed')
        gid={g['normalized_text']:i for i,g in enumerate(gg)}
        from .equivalence import text_key
        nearest,_,_=assign(unit(e),centers)
        for i,r in enumerate(rows):
            g=gid.get(text_key(r['proposition']));c=int(labels[g]) if g is not None else int(nearest[i])
            if c!=aa[i]['cluster']:raise ValueError('Frozen D60/V120 assignment replay differs')
    # Deliberately outside semantic guard, after the intact seal: attribution only.
    native=csv_rows(root/'results/native_sentence_contributions.csv')
    outcomes=csv_rows(Path(config['attribution_root'])/'contributions/outcome_decompositions.csv')
    _,error=allocate_records(native,aa,outcomes,k=30,tolerance=config['reconstruction_tolerance'])
    for p,h in read(root/'report/figure_source_receipt.json')['files'].items():
        if file_hash(p)!=h:raise ValueError('Figure source table changed')
    result=dict(all_initializations_replayed=fits_replayed,bootstrap_resamples_replayed=len(resamples),max_centroid_replay_error=maximum,max_bootstrap_replay_error=bootstrap_error,
         n_predictions_reconstructed=360,max_prediction_error=error,source_tables_unchanged=True,semantic_seal_unchanged=True,
         prior_scientific_files_unchanged=len(read(root/'audit/preservation.json')),api_calls=0,paid_cost_usd=0,preference_models_refitted=0)
    freeze(root/'verification/extended_preservation.json',preservation)
    freeze(root/'verification/offline_replay.json',result);return result
