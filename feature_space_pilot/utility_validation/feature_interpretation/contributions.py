"""Full sentence distribution, outcome accounting and frozen-fold stability."""
from pathlib import Path
import numpy as np

from ...io import digest,file_hash
from ..storage import freeze
from .audit import read,table
from . import sources
from .numeric import recover,decompose,cosine


def run(config):
    data=sources.load(config);out=Path(config['output_root']);root=Path(config['source_root']);allrows=[];outcomes=[];directions=[];max_error=0.
    original_final=read(root/'validation/sealed_predictions.json')
    lookup={(r['method'],r['outcome_id']):r['prediction'] for r in original_final if r['embedding']=='mpnet'}
    for name in config['source_models']:
        for cohort in ('D60','V120'):
            fits=[(str(f['fold']),sources.wrap_fold(f,name),f['train'],f['test']) for f in data['development'][name]['folds']] if cohort=='D60' else [('final_D60',data['final'][name],list(range(60)),list(range(60,180)))]
            for fold_id,model,train,test in fits:
                reference=sources.training_reference(data,train,model);w,a=recover(model,reference)
                directions.append(dict(model=name,cohort=cohort,fold=fold_id,direction=w.tolist(),reference=reference.tolist(),reference_intercept=a,training_indices=train,test_indices=test,k=model['k'],alpha=model['ridge']['alpha']))
                for i in test:
                    ix=data['byout'][i];weights=np.full(len(ix),1/len(ix));parts=decompose(data['e'][ix],weights,w,reference,a)
                    expected=data['development'][name]['predictions'][i] if cohort=='D60' else lookup[name,data['ids'][i]]
                    direct=float(sources.direct_prediction(model,data['means'][i:i+1])[0]);error=max(abs(parts['prediction']-expected),abs(direct-expected));max_error=max(max_error,error)
                    if error>config['tolerance']:raise ValueError('Frozen prediction reconstruction failed before interpretation')
                    o=data['outcomes'][i]
                    outcomes.append(dict(model=name,cohort=cohort,fold=fold_id,outcome_id=data['ids'][i],source_category=o['source_category'],outcome_text=o['outcome_text'],n_features=len(ix),reference_intercept=a,sentence_sum=float(sum(parts['contributions'])),reconstructed_prediction=parts['prediction'],frozen_prediction=expected,reconstruction_error=error))
                    for j,score,c in zip(ix,parts['direction_scores'],parts['contributions']):
                        r=data['rows'][j]
                        allrows.append(dict(model=name,cohort=cohort,fold=fold_id,feature_id=r['feature_id'],outcome_id=r['outcome_id'],source_category=r['source_category'],proposition=r['proposition'],job_id=r['job_id'],generation_run=r['run'],within_list_index=r['index'],support=r['support'],cluster=r['cluster'],kind=r['kind'],class_ids=r['class_ids'],themes=r['themes'],coding_axis=r['coding_axis'],ambiguous=r['ambiguous'],uncodable=r['uncodable'],relation=r['direction'],object_qualifier=r['qualifier'],negated=r['negated'],modality=r['modality'],actor=r['actor_annotation'],beneficiary=r['beneficiary_annotation'],scope=r['scope_annotation'],signature=r['signature'],aggregation_weight=1/len(ix),direction_score=float(score),contribution=float(c),reference_intercept=a))
    table(out/'contributions/all_sentence_contributions.csv',allrows);table(out/'contributions/outcome_decompositions.csv',outcomes)
    freeze(out/'contributions/frozen_directions.json',directions)
    extremes=[];dominant=[]
    for name in config['source_models']:
        for cohort in ('D60','V120'):
            rows=[r for r in allrows if r['model']==name and r['cohort']==cohort]
            for tail in ('positive','negative'):
                chosen=sorted(rows,key=lambda r:(r['contribution'],r['feature_id']),reverse=tail=='positive')[:30]
                extremes += [dict(tail=tail,rank=n+1,**r) for n,r in enumerate(chosen)]
            for oid in sorted({r['outcome_id'] for r in rows}):
                rr=[r for r in rows if r['outcome_id']==oid]
                for n,r in enumerate(sorted(rr,key=lambda r:abs(r['contribution']),reverse=True)[:3]):dominant.append(dict(rank_absolute=n+1,**r))
    table(out/'contributions/top_bottom_30.csv',extremes);table(out/'contributions/outcome_dominant_features.csv',dominant)
    stability(config,data,directions)
    value=dict(n_native_features=2827,n_model_sentence_rows=len(allrows),n_outcome_model_rows=len(outcomes),max_reconstruction_error=max_error,tolerance=config['tolerance'],api_calls=0,refitted_models=0,source_files={str(p):file_hash(p) for p in [root/'validation/sealed_predictions.json',root/'representation/development_models/mpnet_B0.json',root/'representation/development_models/mpnet_baseline_mean.json']})
    freeze(out/'contributions/reconstruction.json',value);return value


def stability(config,data,directions):
    out=Path(config['output_root']);dmask=data['owners']<60;anchor=data['e'][dmask].mean(0);e=data['e'][dmask];source=[r for r,yes in zip(data['rows'],dmask) if yes]
    records=[];features=[];fits=[]
    for name in config['source_models']:
        final=next(r for r in directions if r['cohort']=='V120' and r['model']==name);ws=[];ss=[]
        for record in [r for r in directions if r['cohort']=='D60' and r['model']==name]:
            w=np.asarray(record['direction']);s=(e-anchor)@w;ws.append(w);ss.append(s)
            common_a=float(record['reference_intercept']+(anchor-np.asarray(record['reference']))@w)
            fold=next(f for f in data['development'][name]['folds'] if str(f['fold'])==record['fold']);wrapped=sources.wrap_fold(fold,name)
            direct=sources.direct_prediction(wrapped,data['means'][:60]);recovered=[]
            for i in range(60):
                ix=data['byout'][i];recovered.append(common_a+float(np.mean((data['e'][ix]-anchor)@w)))
            error=float(np.max(abs(direct-np.asarray(recovered))))
            if error>config['tolerance']:raise ValueError('Common-reference fold stability failed intercept reconstruction')
            fits.append(dict(model=name,fold=record['fold'],cosine_to_full_D60_direction=cosine(w,final['direction']),k=record['k'],alpha=record['alpha'],common_reference_intercept=common_a,native_reference_intercept=record['reference_intercept'],max_anchor_reconstruction_error=error,scope='Common D60 anchor reference; most anchors were training data in a given fit. Correlated fits, not replications.'))
            for j,r in enumerate(source):records.append(dict(model=name,fold=record['fold'],feature_id=r['feature_id'],outcome_id=r['outcome_id'],source_category=r['source_category'],anchor_direction_score=float(s[j]),weighted_anchor_contribution=float(s[j]/len(data['byout'][data['owners'][j]]))))
        ss=np.asarray(ss)
        for j,r in enumerate(source):
            p=float(np.mean(ss[:,j]>1e-9));neg=float(np.mean(ss[:,j]<-1e-9))
            features.append(dict(model=name,feature_id=r['feature_id'],proposition=r['proposition'],outcome_id=r['outcome_id'],source_category=r['source_category'],mean_anchor_score=float(ss[:,j].mean()),median_anchor_score=float(np.median(ss[:,j])),min_anchor_score=float(ss[:,j].min()),max_anchor_score=float(ss[:,j].max()),positive_fold_fraction=p,negative_fold_fraction=neg,dominant_sign_fraction=max(p,neg),n_correlated_fits=30))
    table(out/'contributions/d60_all_fold_anchor_scores.csv',records);table(out/'contributions/d60_feature_stability.csv',features);table(out/'contributions/d60_direction_stability.csv',fits)
