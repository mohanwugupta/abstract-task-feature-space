"""Read-only end-to-end acceptance of the complete, paid original-roster run."""
import json
import numpy as np
import pytest
from utility_luna_transfer import inputs,inference,production
from utility_luna_transfer.inputs import ROOT,read,sha

pytestmark=pytest.mark.skipif(not (ROOT/'final510/FINAL_MODEL_SEAL.json').exists(),reason='Final bundle not yet produced')


def test_final510_all_native_scores_and_variants_reconstruct():
    result=production.verify()
    assert len(result['max_absolute_errors'])==6
    assert max(result['max_absolute_errors'].values())<1e-10
    assert result['n_original_outcomes']==510


def test_actual_nested_folds_and_native_training_rows():
    d=inputs.load()
    for variant in inputs.VARIANTS:
        for method in inputs.METHODS:
            dev=read(ROOT/'refit/models'/(variant+'_'+method+'_d60_oof.json'))
            assert len(dev['folds'])==30
            for f in dev['folds']:
                assert not ({d.groups[i] for i in f['train']}&{d.groups[i] for i in f['test']})
                for g in f['inner_splits']:
                    assert set(g['train'])<=set(f['train'])
                    assert set(g['test'])<=set(f['train'])
                    assert not ({d.groups[i] for i in g['train']}&{d.groups[i] for i in g['test']})
                if method=='B0':
                    assert set(d.owner[f['pca']['training_feature_indices']])<=set(f['train'])
            m=read(ROOT/'refit/models'/(variant+'_'+method+'.json'))
            assert m['training_indices']==list(range(60))
            assert m['test_indices']==list(range(60,180))


def test_exact510_receipts_and_successful_budget_accounting():
    from utility_luna_transfer.generation import Journal
    coverage=inputs.csv_rows(ROOT/'corpus510/coverage.csv')
    production.validate_coverage([dict(r,id=int(r['id'])) for r in coverage])
    journal=Journal(ROOT/'corpus510/budget',cap=200,approved=200,live=False).report()
    assert journal['complete']==660 and journal['reserved_or_unknown_usd']==0
    assert 0<journal['settled_usd']<200
    allrows=inputs.csv_rows(ROOT/'corpus510/feature_corpus_510.csv')
    keys=[(r['job_id'],r['feature_idx']) for r in allrows]
    assert len(keys)==len(set(keys))
    assert len(list((ROOT/'corpus510/generation_receipts').glob('*/response.json')))==660
    assert all(int(r['calls'])==2 for r in coverage)


def test_seal_order_and_observed_response_denominators():
    p1=read(ROOT/'freeze/PHASE1_SEAL.json');p2=read(ROOT/'freeze/PHASE2_SEAL.json')
    assert p1['at_utc']<p2['at_utc']
    metrics=read(ROOT/'final510/heldout_metrics.json')
    assert metrics['pair_overlap']['observed_training_edges']==0
    assert metrics['pair_overlap']['earlier_v120_response_checks']==48
    assert read(ROOT/'final510/FINAL_MODEL_SEAL.json')['sealed_at_utc']<metrics['evaluated_at_utc']
    for v in inputs.VARIANTS:
        for m in ('baseline_mean','text','B0'):
            p=metrics['metrics'][v][m]
            assert p['covered_edges']==1000 and p['resolved_edges']==978
            assert p['observed_ties']==22
            assert p['n_original']==10000 and p['n_flipped']==10000
            assert p['n_valid']+p['n_invalid']==20000
    refit=read(ROOT/'refit/metrics.json')['v120']
    assert all(refit[v]['training_mean']['point']['r2']<0 for v in inputs.VARIANTS)


def test_adapter_reencodes_original_outcome_offline():
    # An already measured original outcome, never an OOD generation/test.
    rows=inputs.csv_rows(ROOT/'corpus510/feature_corpus_510.csv')
    crosswalk=inputs.csv_rows(ROOT/'audit/outcome_crosswalk.csv');o=crosswalk[0]
    features=[r for r in rows if int(r['id'])==0 and r['status']=='native']
    generations=[dict(outcome_id=o['outcome_id'],features=[dict(proposition=r['verbatim_feature']) for r in features if int(r['run'])==run]) for run in (1,2)]
    result=inference.predict_outcomes([dict(description=o['description'],generations=generations)],ROOT/'final510',comparison_set=[])
    expected=next(float(r['prediction']) for r in inputs.csv_rows(ROOT/'final510/predictions.csv') if int(r['id'])==0 and r['method']=='baseline_mean' and r['target_variant']=='source_augmented')
    # Encoding different batch padding can change float32 roundoff; native-array replay is exact.
    assert abs(result[0]['utility_score']-expected)<1e-5
    assert result[0]['rank']==1 and result[0]['fallback']==False
