"""D60-only property groups, prespecified spherical fits and outcome bootstrap."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import json

import numpy as np
from scipy.stats import entropy
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score

from ...io import digest,file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read,table
from .inputs import load
from .equivalence import exact_groups,text_key
from .geometry import unit,assign,multistart,align,group_vectors,outcome_resample


def closed(config):
    if (Path(config['output_root'])/'semantic_cluster_seal.json').exists():raise ValueError('Semantic discovery sealed; create a new version')


def group_data(rows,e):
    rr=[r for r in rows if r['cohort']=='D60'];groups,mapping=exact_groups(rr)
    lookup={g['group_id']:j for j,g in enumerate(groups)}
    gi=np.array([lookup[mapping[r['feature_id']]] for r in rr]);x,weights=group_vectors(e[:len(rr)],gi)
    return groups,mapping,gi,x,weights


def groups(config):
    closed(config);root=Path(config['output_root']);rows,e,_=load(config);gg,mapping,gi,x,_=group_data(rows,e)
    freeze(root/'semantic/equivalence_protocol.json',dict(normalization=config['equivalence'],
         candidate_rule=f"Union of each D60 exact group's {config['candidate_neighbors']} nearest nonidentical groups by cosine; no threshold or utility-based calibration.",
         automatic_nonidentical_merges=0,independent_review_available=False,all_group_members_checked_by_full_normalized_text=True,
         no_transitive_similarity_chains=True,source='D60 only',frozen_before_spherical_fit=True))
    freeze(root/'semantic/d60_equivalence_groups.json',gg)
    table(root/'equivalence_groups.csv',[dict(group_id=g['group_id'],normalized_text=g['normalized_text'],n_occurrences=g['n_native_occurrences'],feature_ids=g['feature_ids'],verification=g['verification']) for g in gg])
    similarities=x@x.T;np.fill_diagonal(similarities,-np.inf);pairs=set()
    for i in range(len(gg)):
        for j in np.lexsort((np.arange(len(gg)),-similarities[i]))[:config['candidate_neighbors']]:pairs.add(tuple(sorted((i,int(j)))))
    candidates=[]
    for i,j in sorted(pairs):
        candidates.append(dict(pair_id='eqp_'+digest([gg[i]['group_id'],gg[j]['group_id']])[:16],
             left_group=gg[i]['group_id'],right_group=gg[j]['group_id'],left_feature=gg[i]['feature_ids'][0],right_feature=gg[j]['feature_ids'][0],
             left_text=gg[i]['normalized_text'],right_text=gg[j]['normalized_text'],cosine=float(similarities[i,j]),
             status='unverified_suggestion_only',merged=False))
    table(root/'equivalence_candidates.csv',candidates)
    decisions=[dict(pair_id=r['pair_id'],left_feature=r['left_feature'],right_feature=r['right_feature'],merged=False,
                    decision='do_not_merge_without_independent_equivalence_review',reviewer='none',reason='Cosine is not complete-property equivalence.') for r in candidates]
    table(root/'equivalence_decisions.csv',decisions);table(root/'unresolved_pairs.csv',candidates)
    calibration=sorted(candidates,key=lambda r:digest([config['semantic_sample_seed'],r['pair_id']]))[:32]
    table(root/'review/equivalence_text_only_sample.csv',calibration)
    result=dict(n_native_d60=944,n_exact_groups=len(gg),n_collapsed_duplicates=944-len(gg),n_candidates=len(candidates),
         nonidentical_merges=0,all_original_occurrences_retained=True,review_status='Independent equivalence review unavailable; exact-text fallback required by PRD.')
    freeze(root/'semantic/equivalence_summary.json',result);return result


def record_run(r):
    return {k:v for k,v in r.items() if k not in {'centers','labels'}}|dict(labels=r['labels'].tolist(),centroid_hash=digest(r['centers'].tolist()))


def fit_variant(config,x,k,tag,weights=None):
    root=Path(config['output_root']);best,runs=multistart(x,k,config['initialization_seeds'],weights=weights,
              max_iter=config['max_iterations'],tolerance=config['convergence_tolerance'])
    freeze(root/'fits'/(tag+'.json'),dict(variant=tag,k=k,n_inputs=len(x),best_seed=best['seed'],objective=best['objective'],
          objective_definition='sum of clustering_weight * dot(unit input, unit assigned centroid)',
          centers=best['centers'].tolist(),labels=best['labels'].tolist(),centroid_hash=digest(best['centers'].tolist()),
          runs=[record_run(r) for r in runs],seed_count=len(runs),selection='Maximum cosine objective, then earlier initialization on exact tie.',
          fit_cohort='D60',dimension=x.shape[1],weights='equal group' if weights is None else 'explicit per-occurrence weights'))
    matches=[];agree=np.zeros((len(runs),len(x)),bool)
    for s,r in enumerate(runs):
        mapping=align(best['centers'],r['centers']);aligned=mapping[r['labels']];agree[s]=aligned==best['labels']
        matches.append(dict(variant=tag,seed=r['seed'],ARI=adjusted_rand_score(best['labels'],aligned),NMI=normalized_mutual_info_score(best['labels'],aligned),
             matched_cosine_mean=float(np.mean(np.sum(best['centers'][mapping]*r['centers'],axis=1))),
             label_agreement=float(np.mean(agree[s])),converged=r['converged'],n_reseeds=len(r['reseeds'])))
    table(root/'validity'/(tag+'_seed_stability.csv'),matches)
    return best,runs,agree


def cluster(config):
    closed(config);root=Path(config['output_root']);rows,e,_=load(config);gg,mapping,gi,x,weights=group_data(rows,e)
    if read(root/'semantic/d60_equivalence_groups.json')!=gg:raise ValueError('Frozen grouping changed')
    results={};seed_agree=None
    for k in [config['primary_k'],*config['sensitivity_k']]:
        tag=f'exact_groups_K{k}';best,runs,agreement=fit_variant(config,x,k,tag);results[k]=best
        if k==config['primary_k']:seed_agree=agreement.mean(0)
    best=results[config['primary_k']];centers=best['centers'];group_labels=best['labels']
    variant_rows=[]
    for tag,weight in [('native_occurrences_K30',None),('outcome_equal_K30',np.array([1/sum(a['outcome_id']==r['outcome_id'] for a in rows[:944]) for r in rows[:944]]))]:
        b,_,_=fit_variant(config,unit(e[:944]),config['primary_k'],tag,weights=weight)
        comparison=adjusted_rand_score(group_labels[gi],b['labels'])
        variant_rows.append(dict(variant=tag,ARI_to_primary_native=comparison,fit_cohort='D60',V120_used_for_fit=False))
    for k,b in results.items():
        variant_rows.append(dict(variant=f'exact_groups_K{k}',ARI_to_primary_native=adjusted_rand_score(group_labels,b['labels']),fit_cohort='D60',V120_used_for_fit=False))
    table(root/'validity/sensitivity_comparisons.csv',variant_rows)
    # All medoids and cluster names come from D60 native sentences only.
    medoids={};profiles=[];representatives=[]
    native_labels=group_labels[gi];scores=e[:944]@centers.T
    for c in range(config['primary_k']):
        ix=np.flatnonzero(native_labels==c);ii=sorted(ix,key=lambda i:(-scores[i,c],rows[i]['feature_id']))
        if not len(ii):raise ValueError('Primary cluster unexpectedly empty')
        medoids[c]=rows[ii[0]]
        random=sorted(ix,key=lambda i:digest([config['semantic_sample_seed'],rows[i]['feature_id']]))[:10]
        low=sorted(ix,key=lambda i:(scores[i,c],rows[i]['feature_id']))[:3]
        for selection,chosen in [('medoid',ii[:1]),('nearest',ii[:10]),('random',random),('low_affinity',low)]:
            for i in chosen:representatives.append(dict(cluster=c,selection=selection,feature_id=rows[i]['feature_id'],proposition=rows[i]['proposition'],outcome_id=rows[i]['outcome_id'],source_category=rows[i]['source_category'],cosine=float(scores[i,c])))
        cats=Counter(rows[i]['source_category'] for i in ix);owners={rows[i]['outcome_id'] for i in ix};affinity=scores[ix,c]
        profiles.append(dict(cluster=c,name=medoids[c]['proposition'],medoid_feature=medoids[c]['feature_id'],n_groups=int(np.sum(group_labels==c)),n_occurrences=len(ix),
            n_d60_outcomes=len(owners),n_d60_categories=len(cats),single_outcome=len(owners)==1,category_concentration=max(cats.values())/len(ix),
            category_entropy=float(entropy(list(cats.values()))),mean_affinity=float(affinity.mean()),min_affinity=float(affinity.min()),
            median_affinity=float(np.median(affinity)),seed_membership_agreement=float(seed_agree[group_labels==c].mean()),
            independently_validated=False,naming='verbatim D60 medoid; no utility-informed synthesis'))
    assignments=[];group_by_text={g['normalized_text']:j for j,g in enumerate(gg)}
    nearest,affinity,margins=assign(unit(e),centers)
    for i,r in enumerate(rows):
        key=text_key(r['proposition']);known=group_by_text.get(key)
        c=int(group_labels[known]) if known is not None else int(nearest[i])
        cs=unit(e[i:i+1])@centers.T;other=np.delete(cs[0],c)
        assignments.append(dict(r,equivalence_group=gg[known]['group_id'] if known is not None else 'vtext_'+digest(key)[:20],
            cluster=c,cluster_name=medoids[c]['proposition'],medoid_feature=medoids[c]['feature_id'],
            assignment_rule='frozen_D60_exact_group' if known is not None else 'nearest_frozen_D60_centroid',
            cosine=float(cs[0,c]),margin=float(cs[0,c]-max(other)),nearest_centroid_cluster=int(nearest[i]),
            semantic_equivalence='identical_text_only',independent_validity='unresolved'))
    table(root/'cluster_assignments.csv',assignments);freeze(root/'semantic/assignments.json',assignments)
    table(root/'validity/cluster_representatives.csv',representatives)
    # Exact within/between distributions over unique D60 property-group pairs.
    pair_i,pair_j=np.triu_indices(len(x),1);similarity=np.sum(x[pair_i]*x[pair_j],axis=1)
    same=group_labels[pair_i]==group_labels[pair_j]
    np.savez_compressed(root/'validity/similarity_distributions.npz',within=similarity[same],between=similarity[~same],group_i=pair_i,group_j=pair_j)
    freeze(root/'validity/similarity_summary.json',dict(within=dict(n=int(same.sum()),mean=float(similarity[same].mean()),quantiles=np.quantile(similarity[same],[.05,.5,.95]).tolist()),
          between=dict(n=int((~same).sum()),mean=float(similarity[~same].mean()),quantiles=np.quantile(similarity[~same],[.05,.5,.95]).tolist())))
    table(root/'validity/cluster_profiles.csv',profiles)
    freeze(root/'semantic/cluster_names.json',[dict(cluster=c,name=medoids[c]['proposition'],medoid_feature=medoids[c]['feature_id']) for c in medoids])
    return dict(primary_k=config['primary_k'],n_groups=len(gg),n_assignments=len(assignments),best_seed=best['seed'],objective=best['objective'],n_single_outcome_clusters=sum(p['single_outcome'] for p in profiles))


def bootstrap(config):
    closed(config);root=Path(config['output_root']);rows,e,_=load(config);gg,mapping,gi,x,_=group_data(rows,e)
    model=read(root/'fits'/f'exact_groups_K{config["primary_k"]}.json');centers=np.asarray(model['centers']);labels=np.asarray(model['labels'])
    owners=np.array([r['outcome_id'] for r in rows[:944]]);records=[];cluster_rows=[]
    for b in range(config['bootstrap_outcomes']):
        ix,counts=outcome_resample(owners,seed=config['bootstrap_seed']+b)
        present=np.array(sorted(set(gi[ix])));vectors,_=group_vectors(e[ix],gi[ix])
        best,runs=multistart(vectors,config['primary_k'],config['initialization_seeds'][:config['bootstrap_initializations']],max_iter=config['max_iterations'],tolerance=config['convergence_tolerance'])
        matched=align(centers,best['centers']);projected=matched[best['labels']];cosine=np.sum(centers[matched]*best['centers'],axis=1)
        categories=Counter()
        for oid,n in counts.items():categories[next(r['source_category'] for r in rows[:944] if r['outcome_id']==oid)]+=n
        records.append(dict(resample=b,seed=config['bootstrap_seed']+b,n_distinct_outcomes=len(counts),n_shared_groups=len(present),outcome_multiplicities=counts,source_category_counts=dict(categories),
             ARI=adjusted_rand_score(labels[present],projected),NMI=normalized_mutual_info_score(labels[present],projected),
             matched_cosine_mean=float(cosine.mean()),best_seed=best['seed'],best_objective=best['objective'],
             initializations=[dict(seed=r['seed'],objective=r['objective'],converged=r['converged'],n_reseeds=len(r['reseeds'])) for r in runs]))
        for c in range(config['primary_k']):
            mask=labels[present]==c;j=int(np.flatnonzero(matched==c)[0]);agreement=float(np.mean(projected[mask]==c)) if mask.any() else None
            cluster_rows.append(dict(resample=b,cluster=c,n_shared_groups=int(mask.sum()),membership_agreement=agreement,matched_centroid_cosine=float(cosine[j]),survives=bool(mask.any() and cosine[j]>=config['cluster_survival_cosine']),bootstrap_unit='whole outcomes; not sentences'))
    freeze(root/'validity/outcome_bootstrap.json',records);table(root/'validity/outcome_bootstrap_clusters.csv',cluster_rows)
    summary=[]
    for c in range(config['primary_k']):
        rr=[r for r in cluster_rows if r['cluster']==c];valid=[r['membership_agreement'] for r in rr if r['membership_agreement'] is not None]
        summary.append(dict(cluster=c,n_resamples=len(rr),n_resamples_with_shared_members=len(valid),mean_membership_agreement=float(np.mean(valid)),
             mean_matched_cosine=float(np.mean([r['matched_centroid_cosine'] for r in rr])),survival_fraction=float(np.mean([r['survives'] for r in rr]))))
    table(root/'validity/bootstrap_cluster_summary.csv',summary)
    return dict(n_resamples=len(records),initializations_per_resample=config['bootstrap_initializations'],mean_ARI=float(np.mean([r['ARI'] for r in records])),mean_NMI=float(np.mean([r['NMI'] for r in records])))
