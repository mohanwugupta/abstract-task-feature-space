"""Reaggregate saved native contributions after semantic sealing; never fit."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import json

import numpy as np

from ...io import file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read,table
from ..feature_interpretation.numeric import block_interval
from .inputs import load,verify_preservation
from .semantic import verify_seal,csv_rows


def readout_difference(direction,a,b):return float((np.asarray(a)-np.asarray(b))@np.asarray(direction))


def allocate_records(records,assignments,outcomes,*,k,tolerance):
    mapping={r['feature_id']:int(r['cluster']) for r in assignments}
    if len(mapping)!=len(assignments):raise ValueError('Duplicate semantic occurrence assignment')
    sums=defaultdict(lambda:np.zeros(k));counts=defaultdict(lambda:np.zeros(k,int));seen=set();models=defaultdict(set)
    for r in records:
        marker=r['model'],r['feature_id']
        if marker in seen or r['feature_id'] not in mapping:raise ValueError('Native contribution duplicated or missing assignment')
        seen.add(marker);models[r['model']].add(r['feature_id']);key=r['model'],r['cohort'],r['outcome_id'];cluster=mapping[r['feature_id']]
        sums[key][cluster]+=float(r['contribution']);counts[key][cluster]+=1
    if any(ids!=set(mapping) for ids in models.values()):raise ValueError('A frozen model lost native occurrences')
    output=[];maxerr=0.
    if {(r['model'],r['cohort'],r['outcome_id']) for r in outcomes}!=set(sums):raise ValueError('Outcome decomposition inventory mismatch')
    for r in outcomes:
        key=r['model'],r['cohort'],r['outcome_id'];a=float(r['reference_intercept']);saved=float(r['frozen_prediction'])
        reconstructed=float(a+sums[key].sum());error=abs(reconstructed-saved);maxerr=max(maxerr,error)
        if error>tolerance:raise ValueError('Cluster allocation fails frozen prediction reconstruction')
        output.append(dict(r,cluster_contributions=sums[key].tolist(),cluster_occurrences=counts[key].tolist(),
                           reconstructed_prediction=reconstructed,reconstruction_error=error))
    return output,maxerr


def run(config):
    verify_seal(config);verify_preservation(config);root=Path(config['output_root']);source=Path(config['attribution_root'])
    assignments=read(root/'semantic/assignments.json');mapping={r['feature_id']:r for r in assignments}
    original=csv_rows(source/'contributions/all_sentence_contributions.csv');outcomes=csv_rows(source/'contributions/outcome_decompositions.csv')
    enriched=[];by=defaultdict(list)
    # Select numerical/provenance fields only. Old thematic/polarity labels are
    # intentionally not used as an opposition label or clustering comparator.
    for r in original:
        a=mapping[r['feature_id']]
        if any(r[k]!=a[k] for k in ['outcome_id','proposition','source_category','cohort','job_id']):raise ValueError('Attribution/provenance join differs')
        value={k:r[k] for k in ['model','cohort','fold','feature_id','outcome_id','source_category','proposition','job_id','generation_run','within_list_index']}
        for k in ['contribution','direction_score','aggregation_weight','reference_intercept']:value[k]=float(r[k])
        value.update(cluster=a['cluster'],cluster_name=a['cluster_name'],equivalence_group=a['equivalence_group'])
        enriched.append(value);by[r['model'],r['cohort'],a['cluster']].append(value)
    decomposed,maxerr=allocate_records(enriched,assignments,outcomes,k=config['primary_k'],tolerance=config['reconstruction_tolerance'])
    # Independently verify native sums before assigning clusters as well.
    raw_sums=defaultdict(float)
    for r in enriched:raw_sums[r['model'],r['cohort'],r['outcome_id']]+=r['contribution']
    max_native=max(abs(float(r['reference_intercept'])+raw_sums[r['model'],r['cohort'],r['outcome_id']]-float(r['frozen_prediction'])) for r in outcomes)
    if max_native>config['reconstruction_tolerance']:raise ValueError('Native attribution already fails reconstruction')
    table(root/'results/native_sentence_contributions.csv',enriched)
    table(root/'cluster_outcome_decompositions.csv',decomposed)
    allocations=[]
    for r in decomposed:
        for c,(value,n) in enumerate(zip(r['cluster_contributions'],r['cluster_occurrences'])):
            allocations.append(dict(model=r['model'],cohort=r['cohort'],outcome_id=r['outcome_id'],source_category=r['source_category'],
                                    cluster=c,allocated_contribution=value,n_occurrences=n,encoded=n>0,
                                    absence_note='No encoded member, not evidence that the property is false.' if not n else ''))
    table(root/'results/cluster_outcome_allocations.csv',allocations)
    summary=[];category_signs=[];contrary=[]
    names={r['cluster']:r['name'] for r in read(root/'semantic/cluster_names.json')}
    for model in ['B0','baseline_mean']:
      for cohort in ['D60','V120']:
       for c in range(config['primary_k']):
        rr=by[model,cohort,c];aa=[r for r in allocations if r['model']==model and r['cohort']==cohort and r['cluster']==c and r['encoded']]
        values=[r['allocated_contribution'] for r in aa];groups=[r['source_category'] for r in aa]
        interval=block_interval(values,groups,seed=config['bootstrap_seed'],repetitions=config['interval_repetitions'],minimum_groups=config['minimum_interval_categories'])
        cats=defaultdict(list)
        for r in aa:cats[r['source_category']].append(r['allocated_contribution'])
        positive=negative=0
        for cat,v in cats.items():
            m=float(np.mean(v));positive+=m>0;negative+=m<0
            category_signs.append(dict(model=model,cohort=cohort,cluster=c,source_category=cat,mean_allocated=m,n_outcomes=len(v)))
        eligible=len(aa)>=config['minimum_rank_outcomes'] and len(cats)>=config['minimum_rank_categories']
        estimate=interval['estimate'];sign=np.sign(estimate) if estimate is not None else 0
        for r in sorted([r for r in rr if np.sign(r['contribution'])!=sign],key=lambda r:-abs(r['contribution']))[:3]:contrary.append(dict(reason='Opposite sign to conditional cluster mean',**r))
        summary.append(dict(model=model,cohort=cohort,cluster=c,cluster_name=names[c],n_occurrences=len(rr),n_outcomes=len(aa),n_categories=len(cats),
             mean_allocated=estimate,median_allocated=float(np.median(values)) if values else None,low=interval['low'],high=interval['high'],interval_status=interval['status'],
             mean_absolute_allocated=float(np.mean(np.abs(values))) if values else None,
             mean_sentence_score=float(np.mean([r['direction_score'] for r in rr])) if rr else None,
             median_sentence_score=float(np.median([r['direction_score'] for r in rr])) if rr else None,
             positive_categories=int(positive),negative_categories=int(negative),ranking_eligible=eligible,
             ranking_status='coverage eligible; exploratory only' if eligible else 'ranking suppressed: low coverage'))
    table(root/'cluster_contributions.csv',summary);table(root/'results/cluster_category_signs.csv',category_signs)
    table(root/'results/contrary_contribution_examples.csv',contrary)
    compare=[];aa={(r['model'],r['cohort'],r['outcome_id'],r['cluster']):r for r in allocations}
    for key,r in aa.items():
        if r['model']!='B0':continue
        m=aa['baseline_mean',*key[1:]]
        compare.append(dict(cohort=r['cohort'],outcome_id=r['outcome_id'],source_category=r['source_category'],cluster=r['cluster'],n_occurrences=r['n_occurrences'],
                    PCA=r['allocated_contribution'],feature_mean=m['allocated_contribution'],PCA_minus_mean=r['allocated_contribution']-m['allocated_contribution']))
    table(root/'pca_vs_mean_cluster_comparison.csv',compare)
    lookup={(r['model'],r['cohort'],r['outcome_id']):r for r in decomposed};difference_error=0.
    for r in [r for r in decomposed if r['model']=='B0']:
        m=lookup['baseline_mean',r['cohort'],r['outcome_id']]
        delta=sum(a-b for a,b in zip(r['cluster_contributions'],m['cluster_contributions']))+float(r['reference_intercept'])-float(m['reference_intercept'])
        difference_error=max(difference_error,abs(delta-(float(r['frozen_prediction'])-float(m['frozen_prediction']))))
    if difference_error>config['reconstruction_tolerance']:raise ValueError('Cluster differences do not account for frozen model differences')
    folds(config,mapping)
    contrasts(config,mapping)
    receipt=dict(n_native_occurrences=2827,n_sentence_model_rows=len(enriched),n_outcome_model_rows=len(decomposed),n_clusters=config['primary_k'],
       max_native_reconstruction_error=max_native,max_cluster_reconstruction_error=maxerr,max_PCA_mean_difference_error=difference_error,
       source_files={str(p):file_hash(p) for p in [source/'contributions/all_sentence_contributions.csv',source/'contributions/outcome_decompositions.csv',source/'contributions/frozen_directions.json']},
       semantic_seal_hash=file_hash(root/'semantic_cluster_seal.json'),api_calls=0,paid_cost_usd=0,refitted_preference_models=0,
       target_access=False,scope='Exploratory after prior exposure. Clusters are semantic groupings, not unique causal preference contributions.')
    freeze(root/'results/reconstruction.json',receipt);return receipt


def folds(config,mapping):
    root=Path(config['output_root']);source=Path(config['attribution_root']);grouped=defaultdict(list)
    for r in csv_rows(source/'contributions/d60_all_fold_anchor_scores.csv'):
        a=mapping[r['feature_id']];grouped[r['model'],r['fold'],a['cluster'],r['outcome_id']].append(float(r['weighted_anchor_contribution']))
    records=[];summaries=[];by=defaultdict(list)
    for (model,fold,c,oid),v in grouped.items():
        total=sum(v);records.append(dict(model=model,fold=fold,cluster=c,outcome_id=oid,common_reference_cluster_sum=total,
                        scope='Shared D60 anchors; most are training cases; fits are correlated, not independent replications.'))
        by[model,c,fold].append(total)
    for model in ['B0','baseline_mean']:
      for c in range(config['primary_k']):
        means=[float(np.mean(v)) for (m,k,f),v in by.items() if m==model and k==c]
        summaries.append(dict(model=model,cluster=c,n_correlated_fits=len(means),min_fold_mean=min(means),max_fold_mean=max(means),
             positive_fraction=float(np.mean(np.asarray(means)>0)),negative_fraction=float(np.mean(np.asarray(means)<0)),
             scope='Common reference anchor sensitivity, not new OOF predictions.'))
    table(root/'results/d60_cluster_fold_anchor_totals.csv',records);table(root/'results/d60_cluster_fold_sensitivity.csv',summaries)


def contrasts(config,mapping):
    root=Path(config['output_root']);source=Path(config['attribution_root']);rows,e,_=load(config);byid={r['feature_id']:i for i,r in enumerate(rows)}
    review=read(root/'review/same_analyst_decisions.json');decisions={r['pair_id']:r for r in review['pair_reviews']}
    candidates=read(root/'semantic/opposition_candidates.json');directions=read(source/'contributions/frozen_directions.json')
    pairrows=[];foldrows=[]
    for pair in candidates:
        decision=decisions.get(pair['pair_id']);a=e[byid[pair['left_feature']]];b=e[byid[pair['right_feature']]]
        for model in ['B0','baseline_mean']:
            final=next(r for r in directions if r['model']==model and r['cohort']=='V120');w=np.asarray(final['direction']);ref=np.asarray(final['reference'])
            left=float((a-ref)@w);right=float((b-ref)@w);delta=readout_difference(w,a,b)
            if abs(delta-(left-right))>1e-7:raise ValueError('Pair difference loses reference invariance')
            side=decision['semantic_higher_side'] if decision else None
            oriented=delta if side=='left' else -delta if side=='right' else None
            pairrows.append(dict(pair_id=pair['pair_id'],model=model,cluster=pair['cluster'],left_text=pair['left_text'],right_text=pair['right_text'],
                left_feature=pair['left_feature'],right_feature=pair['right_feature'],left_outcome=pair['left_outcome'],right_outcome=pair['right_outcome'],
                left_category=pair['left_category'],right_category=pair['right_category'],cosine=pair['cosine'],
                same_topic_judgment=decision['same_topic_or_concept'] if decision else 'unreviewed',complete_property_judgment=decision['same_complete_property'] if decision else 'unreviewed',
                audited_directional_contrast=bool(decision and decision['audited_directional_contrast']),
                semantic_axis=decision['semantic_axis'] if decision else 'unresolved',semantic_higher_side=side or 'unresolved',
                local_evaluative_order=decision['local_evaluative_order'] if decision else 'unresolved',
                left_final_readout=left,right_final_readout=right,left_minus_right=delta,semantic_high_minus_low=oriented,
                within_source_category=pair['left_category']==pair['right_category'],
                independent_semantic_validation=False,readout_fit='Single frozen full-D60 fit; auxiliary common readout even for D60 text. Native OOF contributions unchanged.',
                comparison_note=decision['note'] if decision else 'Unreviewed; no directional claim.'))
            if oriented is not None:
                for f in [r for r in directions if r['model']==model and r['cohort']=='D60']:
                    d=readout_difference(f['direction'],a,b)*(1 if side=='left' else -1)
                    foldrows.append(dict(pair_id=pair['pair_id'],model=model,fold=f['fold'],semantic_high_minus_low=d,
                         scope='30 correlated frozen D60 fits on same original pair texts; not independent or prospective evidence.'))
    table(root/'within_cluster_directional_contrasts.csv',pairrows)
    table(root/'results/within_cluster_contrast_fold_sensitivity.csv',foldrows,fields=['pair_id','model','fold','semantic_high_minus_low','scope'])
    cross=[]
    for family in sorted({r['semantic_axis'] for r in pairrows if r['audited_directional_contrast']}):
      for model in ['B0','baseline_mean']:
        rr=[r for r in pairrows if r['model']==model and r['semantic_axis']==family and r['audited_directional_contrast']]
        categories={r[k] for r in rr for k in ['left_category','right_category']};within=[r for r in rr if r['within_source_category']]
        within_cats=sorted({r['left_category'] for r in within})
        vals=[r['semantic_high_minus_low'] for r in rr];same_category_signs={c:float(np.mean([r['semantic_high_minus_low'] for r in within if r['left_category']==c])) for c in within_cats}
        cross.append(dict(semantic_axis=family,model=model,n_audited_pairs=len(rr),n_distinct_texts=len({r[k] for r in rr for k in ['left_feature','right_feature']}),
           n_source_categories_touched=len(categories),source_categories=sorted(categories),n_within_category_pairs=len(within),n_within_contrast_categories=len(within_cats),
           within_category_signed_means=same_category_signs,n_positive_differences=sum(v>0 for v in vals),n_negative_differences=sum(v<0 for v in vals),
           mean_semantic_high_minus_low=float(np.mean(vals)),independent_validity=False,
           status='inconclusive: fewer than three within-category contrast domains' if len(within_cats)<3 else 'exploratory consistency only; semantic validity not independently resolved',
           caveat='Shared sentences/pairs correlated; touched categories are not independent within-topic replications. Semantic axis is not assumed utility desirability.'))
    table(root/'cross_topic_consistency.csv',cross,fields=list(cross[0]) if cross else ['semantic_axis','status'])
