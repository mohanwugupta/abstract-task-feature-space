"""Auditable sequential gates: frozen transfer, fixed refits, then expansion."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from threadpoolctl import threadpool_limits

from utility_engineering_replication.common import freeze,read,table,digest
from feature_space_pilot.utility_validation.method_appendix.modeling import final_predict,replay_model
from feature_space_pilot.utility_validation.embedding_pca.prediction import nested_cv
from . import inputs,statistics
from .inputs import ROOT,SEMANTIC,LUNA,VARIANTS,METHODS,sha

CONFIG=dict(components=[2,5,10,20],alphas=[.1,1,10,100],inner_folds=5,cv_seed=20261110,bootstrap_repetitions=1999,bootstrap_seed=20261113)


def seal(name,directories,**extra):
    files={str(p):sha(p) for directory in directories for p in sorted((ROOT/directory).rglob('*')) if p.is_file()}
    obj=dict(files=files,at_utc=datetime.now(timezone.utc).isoformat(),**extra)
    freeze(ROOT/'freeze'/name,obj)
    return obj


def gate(name):
    p=ROOT/'freeze'/name
    if not p.exists():raise ValueError('Required preceding phase missing: '+name)
    x=read(p);inputs.verify_files(x['files']);return x


def audit():
    if (ROOT/'freeze/PHASE0_SEAL.json').exists():gate('PHASE0_SEAL.json');return inputs.load()
    d=inputs.load();replay=inputs.replay(d)
    freeze(ROOT/'audit/INPUT_MANIFEST.json',dict(files=d.sources,source_variants=d.target_hashes,source_commit='5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df',replay_max_absolute_error=replay,api_calls=0))
    table(ROOT/'audit/outcome_crosswalk.csv',d.crosswalk)
    table(ROOT/'audit/feature_occurrences_180.csv',d.rows)
    freeze(ROOT/'verification/frozen_gpt4o_replay.json',dict(max_absolute_error=replay,tolerance=1e-9,refits=0))
    txt='''# Leakage and provenance controls\n\nPhase 1 uses saved common-final-D60 GPT-4o predictions without refitting. D60 OOF predictions have 30-fit provenance and remain a separate developmental table. No global ranking combines them.\n\nPhase 2 train/predict accepts a target-free Cache plus exactly 60 training labels; it never accepts V120 labels. Source-category outer folds and five grouped inner folds retain the historical algorithm, seed, grids, native occurrence weights and fold-local transforms. All 8 common-fit V120 prediction vectors are sealed together before this stage evaluates V120 targets. The target values were already exposed in audit/Phase 1 and the prior project, so this is a fixed-protocol held-out fit evaluation, not prospective method selection.\n\nPrimary feature mean was declared after the historical descriptive GPT-4o V120 comparison. Text is essential; B0 remains a historically selected secondary candidate. Both source_augmented and observed_only targets are mandatory and neither is selected on results. Variances are latent response dispersion, not uncertainty on means. Category bootstrap is conditional on the shared graph and fixed selected fits.\n\nOnly actual independently sampled held-out response edges are scored. All pseudoedges are excluded; both endpoints must have compatible common-fit scores. Ties use valid A-B counts; prediction ties count incorrect on resolved pairs. No untrained probability calibration. Missing common-model D60 saved predictions make optional affine transfer unestimable; no OOF calibration.\n\nPhase 3 starts only after Phase 2 is sealed. Exact frozen baseline C8x2 calls for original IDs only, cached first; no utility/category metadata in request. New $200 authorization is independent of old budgets. At most one generation attempt per job; unknown liability cannot be retried automatically. Production hyperparameter selection is leave-one-source-category-out over all 510, same fixed grids and fold-local transformations; lowest outcome-weighted MAE, grid-order ties. This is training CV, never OOD evidence. Production model families are fixed regardless of V120. Final models are sealed before scoring all 1000 original held-out response pairs. No novel outcomes or task-preference experiment.\n'''
    (ROOT/'audit/NO_LEAKAGE_PLAN.md').write_text(txt)
    plan=dict(config=CONFIG,primary=dict(target='source_augmented',method='baseline_mean',contrast='MAE(baseline_mean)-MAE(text) on V120; negative favors features'),mandatory_sensitivity='observed_only',historical_primary_declaration='After descriptive GPT-4o V120 inspection, not independently prospective',methods=METHODS,phase1='Saved common-fit V120 rank transfer only; D60 OOF separately',affine='Omitted: no saved comparable common-fit D60 prediction table; never use OOF calibration',interval='1999 paired source-category block draws; 2.5/97.5 percentile; conditional on utility graph',rank_ties='Spearman average ranks; Kendall tau-b; stable cohort order at decile boundary',pair_ties='valid A minus B; unresolved excluded; predicted ties incorrect',production_cv='30 leave-one-source-category-out folds; minimize pooled OOF absolute error; grids above; first candidate wins exact ties',production_families_fixed=['baseline_mean','text','B0'],qa_seed='utility-blind-QA-20261113',code={str(p):sha(p) for p in sorted(Path('utility_luna_transfer').glob('*.py'))},source_manifest_sha256=sha(ROOT/'audit/INPUT_MANIFEST.json'),target_values_already_exposed=True,new_preference_calls=0,novel_outcomes=0)
    freeze(ROOT/'freeze/analysis_plan.lock.json',plan)
    seal('PHASE0_SEAL.json',['audit'],prediction_replay=replay)
    return d


def phase1(d):
    if (ROOT/'freeze/PHASE1_SEAL.json').exists():return gate('PHASE1_SEAL.json')
    gate('PHASE0_SEAL.json');inputs.verify_files(read(ROOT/'freeze/analysis_plan.lock.json')['code'])
    frozen=inputs.saved_predictions(d);oof=inputs.saved_predictions(d,True);by={r['outcome_id']:r for r in d.crosswalk};edges=inputs.csv_rows(LUNA/'holdout_edges.csv')
    rows=[];devrows=[];pairrows=[];metrics={};devmetrics={};refs={}
    for v in VARIANTS:
        y=d.target(v,'V120');yd=d.target(v,'D60');metrics[v]={};devmetrics[v]={}
        for m,p in frozen.items():
            metrics[v][m]=statistics.uncertainty(y,p,d.groups[60:],rank_only=True)
            metrics[v][m]['decile_overlap']=statistics.rank_overlap(y,p)
            devmetrics[v][m]=statistics.rank_scores(yd,oof[m])
            pp,summary=statistics.pairs(edges,{by[oid]['id']:float(p[i]) for i,oid in enumerate(d.ids[60:])})
            metrics[v][m]['heldout_responses']=summary
            pairrows.extend(dict(target_variant=v,method=m,**r) for r in pp)
            rows.extend(dict(target_variant=v,method=m,outcome_id=oid,id=by[oid]['id'],category=by[oid]['category'],saved_prediction=float(p[i]),luna_mean=float(y[i]),provenance='one saved common final-D60 GPT4o fit; no refitting') for i,oid in enumerate(d.ids[60:]))
            devrows.extend(dict(target_variant=v,method=m,outcome_id=oid,id=by[oid]['id'],oof_prediction=float(oof[m][i]),luna_mean=float(yd[i]),provenance='developmental; 30 different GPT4o outer fits; separate score scale') for i,oid in enumerate(d.ids[:60]))
        reference=np.array([by[oid]['gpt4o_mean'] for oid in d.ids[60:]])
        refs[v]=statistics.uncertainty(y,reference,d.groups[60:],rank_only=True)
        # Pair the same resampled categories for method-minus-text rank comparisons.
        ix=statistics.blocks(d.groups[60:]);comparisons={}
        for m in ('baseline_mean','B0'):
            values={k:[] for k in ('spearman','kendall')}
            for sample in ix:
                a=statistics.rank_scores(y[sample],frozen[m][sample]);b=statistics.rank_scores(y[sample],frozen['text'][sample])
                for k in values:values[k].append(a[k]-b[k] if a[k] is not None and b[k] is not None else None)
            comparisons[m]={k:dict(difference=metrics[v][m]['point'][k]-metrics[v]['text']['point'][k],ci95=statistics.interval(values[k])) for k in values}
        metrics[v]['paired_rank_minus_text']=comparisons
    table(ROOT/'transfer/v120_predictions.csv',rows);table(ROOT/'transfer/d60_oof_separate.csv',devrows);table(ROOT/'transfer/pairs.csv',pairrows)
    freeze(ROOT/'transfer/metrics.json',dict(v120=metrics,d60_developmental_oof=devmetrics,released_gpt4o_reference=refs,reference_scope='Descriptive rank agreement, not a strict transfer upper bound',affine_magnitude_test='Unestimable: no archived common-fit D60 predictions; omitted',new_training_calls=0))
    (ROOT/'transfer/REPORT.md').write_text('Frozen common-D60 GPT-4o score vectors were replayed without fitting and evaluated on V120 ranks for both Luna variants. D60 30-fit OOF scores remain separate. See metrics.json for conditional category-block intervals, paired rank contrasts and actual held-out response coverage. No raw cross-model MAE/R² or uncalibrated probability losses are computed. All fitted utility labels are dependent estimates from one shared training graph.\n')
    return seal('PHASE1_SEAL.json',['transfer'],source_models_unchanged=True,feature_model_fits=0)


def train_predict(cache,training_targets,mode):
    """This boundary accepts no target-bearing data object or held-out labels."""
    y=np.asarray(training_targets,float)
    if not hasattr(cache,'n') or cache.n!=180 or y.shape!=(60,):raise ValueError('Only 60 D60 targets and target-free 180 representation accepted')
    with threadpool_limits(limits=1):return final_predict(cache,y,list(range(60)),list(range(60,180)),CONFIG,mode=mode)


def phase2(d):
    if (ROOT/'freeze/PHASE2_SEAL.json').exists():return gate('PHASE2_SEAL.json')
    gate('PHASE1_SEAL.json');inputs.verify_files(read(ROOT/'freeze/analysis_plan.lock.json')['code'])
    full=d.cache();dev=d.cache(True);by={r['outcome_id']:r for r in d.crosswalk}
    predictions={};oofrows=[];predrows=[]
    for v in VARIANTS:
        y=d.target(v,'D60');predictions[v]={}
        for m,mode in METHODS.items():
            print('REFIT',v,m,flush=True)
            p=ROOT/'refit/models'/(v+'_'+m+'_d60_oof.json')
            if p.exists():development=read(p)
            else:
                development=nested_cv(dev,y,mode=mode,ks=CONFIG['components'],alphas=CONFIG['alphas'],inner_splits=5,permutations=0,seed=CONFIG['cv_seed'],progress=lambda s:print(s,flush=True));freeze(p,development)
            pred,model=train_predict(full,y,mode);predictions[v][m]=pred
            model.update(training_outcome_ids=d.ids[:60],source_fit_variant=v,source_fit_sha256=d.target_hashes[v],target_normalization='Already normalized source Gaussian means; no additional target scaling',protocol='fixed historical grids, grouped training-only tuning')
            freeze(ROOT/'refit/models'/(v+'_'+m+'.json'),model)
            oofrows.extend(dict(target_variant=v,method=m,id=by[oid]['id'],outcome_id=oid,category=by[oid]['category'],target=float(y[i]),prediction=float(development['predictions'][i]),absolute_error=abs(float(y[i]-development['predictions'][i])),scope='D60 category-held-out nested developmental OOF') for i,oid in enumerate(d.ids[:60]))
            predrows.extend(dict(target_variant=v,method=m,id=by[oid]['id'],outcome_id=oid,category=by[oid]['category'],prediction=float(pred[i])) for i,oid in enumerate(d.ids[60:]))
    # No V120 target is accessed by this stage until all 8 prediction vectors are sealed.
    table(ROOT/'refit/v120_predictions_sealed.csv',predrows)
    freeze(ROOT/'freeze/PHASE2_PREDICTION_SEAL.json',dict(files={str(p):sha(p) for p in (ROOT/'refit/models').glob('*.json')}|{str(ROOT/'refit/v120_predictions_sealed.csv'):sha(ROOT/'refit/v120_predictions_sealed.csv')},n_predictions=len(predrows),target_reads_in_train_predict=0,already_exposed_targets_disclosed=True))
    table(ROOT/'refit/d60_oof.csv',oofrows)
    metrics={};errors=[];contrasts=[];deltas=[];pairrows=[];edges=inputs.csv_rows(LUNA/'holdout_edges.csv')
    for v in VARIANTS:
        y=d.target(v,'V120');metrics[v]={}
        for m,pred in predictions[v].items():
            metrics[v][m]=statistics.uncertainty(y,pred,d.groups[60:])
            pp,summary=statistics.pairs(edges,{by[oid]['id']:float(pred[i]) for i,oid in enumerate(d.ids[60:])});metrics[v][m]['heldout_responses']=summary
            pairrows.extend(dict(target_variant=v,method=m,**r) for r in pp)
            errors.extend(dict(target_variant=v,method=m,id=by[oid]['id'],outcome_id=oid,category=by[oid]['category'],target=float(y[i]),prediction=float(pred[i]),absolute_error=float(abs(y[i]-pred[i]))) for i,oid in enumerate(d.ids[60:]))
        for m in ('baseline_mean','B0'):
            contrast,delta=statistics.paired_errors(y,predictions[v][m],predictions[v]['text'],d.groups[60:])
            contrasts.append(dict(target_variant=v,method=m,comparator='text',primary=v=='source_augmented' and m=='baseline_mean',**contrast))
            deltas.extend(dict(target_variant=v,method=m,id=by[oid]['id'],outcome_id=oid,category=by[oid]['category'],absolute_error_difference=float(delta[i])) for i,oid in enumerate(d.ids[60:]))
    table(ROOT/'refit/v120_predictions.csv',errors);table(ROOT/'refit/paired_comparisons.csv',contrasts);table(ROOT/'refit/paired_outcome_errors.csv',deltas);table(ROOT/'refit/pairs.csv',pairrows)
    freeze(ROOT/'refit/metrics.json',dict(v120=metrics,paired_mae_contrasts=contrasts,historical_gpt4o_v120_unchanged=dict(B0=.6643,baseline_mean=.6138,text=.6607),scope='Fixed-protocol held-out fit evaluation; V120 previously exposed; shared graph conditional uncertainty',production_families_fixed=['baseline_mean','text','B0']))
    (ROOT/'refit/REPORT.md').write_text('Feature mean remains production primary, text the essential comparator, and B0 supplementary regardless of V120 results. Both Luna target variants used identical historical fixed grids, 30 category outer folds and five grouped inner folds. V120 scores were sealed before evaluation in this stage. Negative R² and uncertain paired differences are retained in metrics.json. No utility or preference model was refitted.\n')
    return seal('PHASE2_SEAL.json',['refit'],prediction_seal_sha256=sha(ROOT/'freeze/PHASE2_PREDICTION_SEAL.json'),production_families_fixed=['baseline_mean','text','B0'],no_v120_driven_selection=True)
