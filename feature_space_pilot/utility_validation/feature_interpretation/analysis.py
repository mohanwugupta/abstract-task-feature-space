"""Descriptive class, topic and model-comparison analyses; no fitting/selection."""
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
import csv
import json
import numpy as np

from ...io import digest,file_hash
from ..storage import freeze
from .audit import read,table
from .annotation import verify_seal
from .numeric import block_interval,association,demean,cosine
from . import sources


def contribution_rows(config):
    path=Path(config['output_root'])/'contributions/all_sentence_contributions.csv'
    with path.open() as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k in ('contribution','direction_score','aggregation_weight','reference_intercept'):r[k]=float(r[k])
        for k in ('class_ids','themes'):r[k]=json.loads(r[k])
    return rows


def outcomes(config):
    with (Path(config['output_root'])/'contributions/outcome_decompositions.csv').open() as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k in ('reference_intercept','frozen_prediction'):r[k]=float(r[k])
    return rows


def summarize(config):
    verify_seal(config);out=Path(config['output_root']);rows=contribution_rows(config);outcome_rows=outcomes(config)
    by=defaultdict(list);allocated=[];category=[];conditional=[];examples=[];summary=[];neutral=[];max_conservation=0.
    for r in rows:
        labels=r['class_ids'];share=1/len(labels)
        for label in labels:
            a=dict(r,class_id=label,class_allocation_weight=share,allocated_contribution=r['contribution']*share)
            by[r['model'],r['cohort'],label].append(a);allocated.append(a)
    table(out/'classes/all_class_membership_contributions.csv',allocated)
    channel=defaultdict(float)
    for r in allocated:channel[r['model'],r['cohort'],r['outcome_id']]+=r['allocated_contribution']
    for r in outcome_rows:
        err=abs(r['reference_intercept']+channel[r['model'],r['cohort'],r['outcome_id']]-r['frozen_prediction']);max_conservation=max(max_conservation,err)
    if max_conservation>config['tolerance']:raise ValueError('Fractional class accounting fails conservation')
    for (model,cohort,label),rr in sorted(by.items()):
        byout=defaultdict(list)
        for r in rr:byout[r['outcome_id']].append(r)
        c=[];raw=[];groups=[];bycat=defaultdict(list)
        for oid,members in byout.items():
            total=sum(r['allocated_contribution'] for r in members);score=float(np.mean([r['direction_score'] for r in members]));cat=members[0]['source_category']
            c.append(total);raw.append(score);groups.append(cat);bycat[cat].append((oid,total,score))
            conditional.append(dict(model=model,cohort=cohort,class_id=label,outcome_id=oid,source_category=cat,n_members=len(members),class_contribution=total,mean_direction_score=score,full_membership_contribution=sum(r['contribution'] for r in members)))
        ci=block_interval(c,groups,seed=config['seed'],repetitions=config['bootstrap_repetitions'],minimum_groups=config['interval_min_categories'])
        rawci=block_interval(raw,groups,seed=config['seed'],repetitions=config['bootstrap_repetitions'],minimum_groups=config['interval_min_categories'])
        catmeans=[np.mean([x[2] for x in v]) for v in bycat.values()];positive=sum(x>1e-9 for x in catmeans);negative=sum(x<-1e-9 for x in catmeans)
        record=dict(model=model,cohort=cohort,class_id=label,n_propositions=len(rr),n_outcomes=len(byout),n_categories=len(bycat),mean_sentence_contribution=float(np.mean([r['allocated_contribution'] for r in rr])),median_sentence_contribution=float(np.median([r['allocated_contribution'] for r in rr])),q05_sentence_contribution=float(np.quantile([r['allocated_contribution'] for r in rr],.05)),q95_sentence_contribution=float(np.quantile([r['allocated_contribution'] for r in rr],.95)),mean_raw_direction_score=float(np.mean([r['direction_score'] for r in rr])),median_raw_direction_score=float(np.median([r['direction_score'] for r in rr])),mean_outcome_class_contribution=ci['estimate'],ci_low=ci['low'],ci_high=ci['high'],mean_outcome_typical_direction=rawci['estimate'],typical_ci_low=rawci['low'],typical_ci_high=rawci['high'],total_allocated_contribution=float(sum(c)),positive_categories=positive,negative_categories=negative,category_dominant_sign_fraction=max(positive,negative)/len(bycat),grounded_fraction=float(np.mean([r['support'] in ('entailed','characteristic') for r in rr])),ambiguity_fraction=float(np.mean([r['ambiguous']=='True' for r in rr])),uncertainty_status=ci['status'],status='descriptive cross-category pattern' if len(bycat)>=config['class_min_categories'] and max(positive,negative)/len(bycat)>=.75 else 'mixed or insufficient category support')
        summary.append(record)
        for cat,entries in bycat.items():
            category.append(dict(model=model,cohort=cohort,class_id=label,source_category=cat,n_outcomes=len(entries),mean_outcome_contribution=float(np.mean([x[1] for x in entries])),mean_direction_score=float(np.mean([x[2] for x in entries]))))
        # Always retain both signs, including cases contrary to the class mean.
        for kind,chosen in [('most_positive',max(rr,key=lambda r:r['contribution'])),('most_negative',min(rr,key=lambda r:r['contribution']))]:
            examples.append(dict(model=model,cohort=cohort,class_id=label,example_type=kind,feature_id=chosen['feature_id'],outcome_id=chosen['outcome_id'],source_category=chosen['source_category'],proposition=chosen['proposition'],support=chosen['support'],contribution=chosen['contribution'],direction_score=chosen['direction_score'],opposes_class_mean=chosen['direction_score']*rawci['estimate']<0))
    # An unencoded stratum has an exact zero recorded total, not a false property
    # or a zero estimated property effect. Conditional means/intervals stay NA.
    labels=sorted({key[2] for key in by});present={(r['model'],r['cohort'],r['class_id']) for r in summary}
    template=list(summary[0])
    for model in config['source_models']:
        for cohort in ('D60','V120'):
            for label in labels:
                if (model,cohort,label) not in present:
                    r={k:None for k in template};r.update(model=model,cohort=cohort,class_id=label,n_propositions=0,n_outcomes=0,n_categories=0,total_allocated_contribution=0.,positive_categories=0,negative_categories=0,status='not encoded in this cohort; applicability unknown',uncertainty_status='not estimable')
                    summary.append(r)
    table(out/'classes/class_estimates.csv',summary);table(out/'classes/class_outcomes_present.csv',conditional);table(out/'classes/category_patterns.csv',category);table(out/'classes/supporting_and_challenging_examples.csv',examples)
    eligible=read(out/'semantic/analysis_classes.json')['neutralization_classes'];byout=defaultdict(list)
    for r in rows:byout[r['model'],r['cohort'],r['outcome_id']].append(r)
    effect_summary=[]
    for o in outcome_rows:
        rr=byout[o['model'],o['cohort'],o['outcome_id']]
        for label in eligible:
            selected=[r for r in rr if label in r['class_ids']];removed=sum(r['contribution'] for r in selected);p=o['frozen_prediction']-removed
            neutral.append(dict(model=o['model'],cohort=o['cohort'],outcome_id=o['outcome_id'],source_category=o['source_category'],class_id=label,n_replaced=len(selected),prediction=o['frozen_prediction'],neutralized_prediction=p,prediction_change=-removed,intercept_retained=o['reference_intercept'],weights_renormalized=False,interpretation='Embedding/reference substitution in frozen predictor only; not outcome or GPT-4o preference causality'))
    table(out/'classes/neutralization_outcomes.csv',neutral)
    grouped=defaultdict(list)
    for r in neutral:grouped[r['model'],r['cohort'],r['class_id']].append(r)
    for (model,cohort,label),rr in sorted(grouped.items()):
        present=[r for r in rr if r['n_replaced']];ci=block_interval([r['prediction_change'] for r in rr],[r['source_category'] for r in rr],seed=config['seed'],repetitions=config['bootstrap_repetitions'])
        effect_summary.append(dict(model=model,cohort=cohort,class_id=label,n_outcomes_total=len(rr),n_outcomes_replaced=len(present),mean_all_outcome_change=ci['estimate'],ci_low=ci['low'],ci_high=ci['high'],mean_changed_outcome_effect=float(np.mean([r['prediction_change'] for r in present])) if present else None,mean_absolute_change=float(np.mean([abs(r['prediction_change']) for r in rr])),max_absolute_change=max(abs(r['prediction_change']) for r in rr),eligible_without_utilities=True))
    table(out/'classes/neutralization_estimates.csv',effect_summary)
    class_stability(config)
    return dict(class_estimate_rows=len(summary),membership_rows=len(allocated),neutralization_rows=len(neutral),max_class_reconstruction_error=max_conservation)


def class_stability(config):
    out=Path(config['output_root']);coding={r['feature_id']:r for r in read(out/'semantic/feature_classes.json')};grouped=defaultdict(list)
    with (out/'contributions/d60_all_fold_anchor_scores.csv').open() as f:
        for r in csv.DictReader(f):
            for label in coding[r['feature_id']]['class_ids']:grouped[r['model'],r['fold'],label].append(float(r['anchor_direction_score']))
    foldrows=[dict(model=m,fold=f,class_id=c,mean_anchor_direction_score=float(np.mean(v)),n_anchor_sentences=len(v)) for (m,f,c),v in sorted(grouped.items())]
    table(out/'classes/d60_class_fold_scores.csv',foldrows)
    aggregate=defaultdict(list)
    for r in foldrows:aggregate[r['model'],r['class_id']].append(r['mean_anchor_direction_score'])
    table(out/'classes/d60_class_stability.csv',[dict(model=m,class_id=c,n_correlated_models=len(v),mean_fold_score=float(np.mean(v)),min_fold_score=min(v),max_fold_score=max(v),positive_fraction=float(np.mean(np.asarray(v)>1e-9)),negative_fraction=float(np.mean(np.asarray(v)<-1e-9)),dominant_sign_fraction=max(float(np.mean(np.asarray(v)>1e-9)),float(np.mean(np.asarray(v)<-1e-9))),scope='Common D60 anchors; descriptive correlated-fit stability, not independent replications') for (m,c),v in sorted(aggregate.items())])


def topic_and_within(config):
    verify_seal(config);out=Path(config['output_root']);data=sources.load(config);y=sources.released_targets(config,data['ids']);target=dict(zip(data['ids'],y));rows=contribution_rows(config);oo=outcomes(config)
    values=defaultdict(float);presence=set();axis=defaultdict(float)
    for r in rows:
        for c in r['class_ids']:values[r['model'],r['cohort'],r['outcome_id'],c]+=r['contribution']/len(r['class_ids']);presence.add((r['model'],r['cohort'],r['outcome_id'],c))
        axis[r['model'],r['cohort'],r['outcome_id'],r['coding_axis']]+=r['contribution']
    descriptive=[];pairrows=[];variance=[];covariance=[];within=[]
    selected=read(out/'semantic/analysis_classes.json')['neutralization_classes']
    taggroups=defaultdict(list)
    for r in data['rows']:
        for label in r['class_ids']:taggroups[r['cohort'],label].append(r)
    tags=[]
    for (cohort,label),rr in sorted(taggroups.items()):
        tt=defaultdict(set)
        for r in rr:
            for tag in r['topics']:tt[tag].add(r['outcome_id'])
        tags.append(dict(cohort=cohort,class_id=label,n_source_categories=len({r['source_category'] for r in rr}),n_broad_topic_tags=len(tt),topic_outcome_counts={k:len(v) for k,v in tt.items()},no_topic_tag_sentences=sum(not r['topics'] for r in rr),interpretation='Source categories are not guaranteed unrelated semantic domains; topic tags are partial, utility-blind and nonexclusive'))
    table(out/'topic/class_broad_topic_coverage.csv',tags)
    for model in config['source_models']:
        for cohort in ('D60','V120'):
            rr=[r for r in oo if r['model']==model and r['cohort']==cohort];ids=[r['outcome_id'] for r in rr];cats=[r['source_category'] for r in rr];yy=np.asarray([target[i] for i in ids]);pp=np.asarray([r['frozen_prediction'] for r in rr]);bycat=defaultdict(list)
            for j,c in enumerate(cats):bycat[c].append(j)
            pwithin=demean(pp,cats);ywithin=demean(yy,cats)
            within.append(dict(model=model,cohort=cohort,component='total_prediction',**association(pwithin,ywithin),n_categories=len(bycat),n_categories_with_pairs=sum(len(ix)>1 for ix in bycat.values()),n_informative_outcomes=sum(len(ix) for ix in bycat.values() if len(ix)>1),scope='Descriptive post-validation within-category target association; D60 utility-stratified development reuse; singleton residuals are zero'))
            for label in selected:
                x=np.asarray([values[model,cohort,i,label] for i in ids]);a=association(demean(x,cats),ywithin)
                ncat=sum(any((model,cohort,ids[j],label) in presence for j in ix) for ix in bycat.values())
                descriptive.append(dict(model=model,cohort=cohort,class_id=label,**a,n_categories_present=ncat,n_outcomes_present=sum((model,cohort,i,label) in presence for i in ids),status='descriptive only' if ncat>=4 else 'unresolved category coverage',zero_interpretation='No encoded member; does not assert absence of property'))
                for cat,ix in bycat.items():
                    for a,b in combinations(ix,2):
                        if ids[a]>ids[b]:a,b=b,a
                        pairrows.append(dict(model=model,cohort=cohort,class_id=label,source_category=cat,outcome_a=ids[a],outcome_b=ids[b],paper_utility_delta=float(yy[b]-yy[a]),frozen_prediction_delta=float(pp[b]-pp[a]),class_contribution_delta=float(x[b]-x[a]),class_encoded_a=(model,cohort,ids[a],label) in presence,class_encoded_b=(model,cohort,ids[b],label) in presence,pair_rule='All unordered same-category pairs, canonical ID orientation; pairs are dependent'))
            names=['topic_only','directional_only','mixed','unresolved','reference_intercept'];x=np.asarray([[axis[model,cohort,oid,n] if n!='reference_intercept' else r['reference_intercept'] for n in names] for oid,r in zip(ids,rr)])
            if not np.allclose(x.sum(1),pp,atol=config['tolerance']):raise ValueError('Topic/direction/intercept accounting does not reconstruct predictions')
            predvar=float(np.var(pp));co=np.cov(x,rowvar=False,ddof=0)
            for j,name in enumerate(names):
                z=x[:,j];center=demean(z,cats);withinvar=float(np.mean(center**2));between=float(np.var(z)-withinvar)
                variance.append(dict(model=model,cohort=cohort,component=name,mean_signed_contribution=float(z.mean()),mean_absolute_contribution=float(np.mean(abs(z))),variance=float(np.var(z)),within_category_variance=withinvar,between_category_variance=between,covariance_share_of_prediction_variance=float(np.cov(z,pp,ddof=0)[0,1]/predvar),within_target_pearson=association(center,ywithin)['pearson'],interpretation='Covariance allocation, not independent explained variance or causal importance; shares may be negative or exceed one'))
                for k,other in enumerate(names):covariance.append(dict(model=model,cohort=cohort,component_a=name,component_b=other,covariance=float(co[j,k])))
            variance.append(dict(model=model,cohort=cohort,component='total_prediction',mean_signed_contribution=float(pp.mean()),mean_absolute_contribution=float(np.mean(abs(pp))),variance=predvar,within_category_variance=float(np.mean(pwithin**2)),between_category_variance=predvar-float(np.mean(pwithin**2)),covariance_share_of_prediction_variance=1.,within_target_pearson=association(pwithin,ywithin)['pearson'],interpretation='Between/within decomposition is descriptive; fixed source categories are not independent randomized mechanisms'))
    table(out/'topic/within_category_class_associations.csv',descriptive);table(out/'topic/all_within_category_pairs.csv',pairrows);table(out/'topic/within_category_prediction_associations.csv',within);table(out/'topic/topic_direction_accounting.csv',variance);table(out/'topic/component_covariance.csv',covariance)
    model_comparison(config,data,rows,oo)
    return dict(within_pair_class_rows=len(pairrows),classes_tested_without_new_selection=len(selected),newly_fitted_models=0)


def model_comparison(config,data,rows,outcome_rows):
    out=Path(config['output_root']);directions=read(out/'contributions/frozen_directions.json');final={r['model']:r for r in directions if r['cohort']=='V120'}
    p=np.asarray(final['B0']['direction']);m=np.asarray(final['baseline_mean']['direction']);axes=np.asarray(data['final']['B0']['pca']['axes'])[:data['final']['B0']['k']];projected=axes.T@(axes@m);residual=m-projected
    anchor=data['e'][data['owners']<60];center=anchor-anchor.mean(0)
    sp=center@p;sm=center@m;parallel=center@projected;orthogonal=center@residual
    comparison=dict(final_direction_cosine=cosine(p,m),feature_mean_direction_fraction_in_retained_pca=float(projected@projected/(m@m)),feature_mean_direction_fraction_outside_retained_pca=float(residual@residual/(m@m)),pca_direction_outside_kept_subspace_norm=float(np.linalg.norm(p-axes.T@(axes@p))),training_sentence_score_pearson=association(sp,sm)['pearson'],mean_score_variance=float(np.var(sm)),mean_parallel_score_variance=float(np.var(parallel)),mean_orthogonal_score_variance=float(np.var(orthogonal)),parallel_orthogonal_score_covariance=float(np.cov(parallel,orthogonal,ddof=0)[0,1]),explanation='PCA and mean Ridge use different frozen scalers and regularization. Raw coefficient norms depend strongly on inverse scaling. Score variances include a covariance term; norm fractions are not explained-variance fractions or a causal explanation of performance. No preferred model selected.')
    freeze(out/'classes/model_direction_comparison_covariance.json',comparison)
    ridge=data['final']['baseline_mean']['ridge'];scale=np.asarray(ridge['scale']);beta=np.asarray(ridge['weights']);coordinate=[]
    for i in np.argsort(abs(m))[::-1]:
        coordinate.append(dict(coordinate=int(i),training_outcome_scale=float(scale[i]),standardized_ridge_weight=float(beta[i]),original_space_weight=float(m[i]),training_sentence_coordinate_sd=float(np.std(anchor[:,i])),coefficient_squared_norm_share=float(m[i]**2/(m@m)),status='Post hoc numerical diagnostic after contribution recovery; not a semantic label or a refitted/filtered model'))
    table(out/'classes/mean_coordinate_scaling_diagnostic.csv',coordinate)
    lookup={(r['model'],r['cohort'],r['feature_id']):r for r in rows};rank=[];delta=[]
    for cohort in ('D60','V120'):
        pp=[r for r in rows if r['model']=='B0' and r['cohort']==cohort];mm=[lookup['baseline_mean',cohort,r['feature_id']] for r in pp]
        a=association([r['contribution'] for r in pp],[r['contribution'] for r in mm])
        pos=[{r['feature_id'] for r in sorted(rr,key=lambda r:r['contribution'],reverse=True)[:30]} for rr in (pp,mm)];neg=[{r['feature_id'] for r in sorted(rr,key=lambda r:r['contribution'])[:30]} for rr in (pp,mm)]
        rank.append(dict(cohort=cohort,**a,top30_positive_overlap=len(pos[0]&pos[1]),top30_negative_overlap=len(neg[0]&neg[1]),sign_agreement=float(np.mean([np.sign(a['direction_score'])==np.sign(b['direction_score']) for a,b in zip(pp,mm)]))))
        for a,b in zip(pp,mm):delta.append(dict(cohort=cohort,feature_id=a['feature_id'],outcome_id=a['outcome_id'],source_category=a['source_category'],proposition=a['proposition'],pca_contribution=a['contribution'],mean_contribution=b['contribution'],mean_minus_pca_contribution=b['contribution']-a['contribution'],class_ids=a['class_ids']))
    table(out/'classes/model_sentence_rank_agreement.csv',rank);table(out/'classes/mean_minus_pca_feature_differences.csv',delta)
    outcome_lookup={(r['model'],r['cohort'],r['outcome_id']):r for r in outcome_rows};deltas=[]
    for r in outcome_rows:
        if r['model']!='B0':continue
        q=outcome_lookup['baseline_mean',r['cohort'],r['outcome_id']];members=[x for x in delta if x['cohort']==r['cohort'] and x['outcome_id']==r['outcome_id']];intercept=q['reference_intercept']-r['reference_intercept'];total=intercept+sum(x['mean_minus_pca_contribution'] for x in members)
        if abs(total-(q['frozen_prediction']-r['frozen_prediction']))>config['tolerance']:raise ValueError('Model difference accounting failed')
        deltas.append(dict(cohort=r['cohort'],outcome_id=r['outcome_id'],source_category=r['source_category'],pca_prediction=r['frozen_prediction'],mean_prediction=q['frozen_prediction'],intercept_difference=intercept,sentence_difference_sum=sum(x['mean_minus_pca_contribution'] for x in members),reconstructed_prediction_difference=total))
    table(out/'classes/mean_minus_pca_outcome_differences.csv',deltas)
