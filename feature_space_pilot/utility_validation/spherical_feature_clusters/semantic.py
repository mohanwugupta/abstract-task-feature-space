"""Utility-free cluster validity packets, opposition audit and semantic seal."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import csv
import json

import numpy as np

from ...io import digest,file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read,table
from .inputs import load
from .discovery import closed
from .geometry import unit
from .equivalence import text_key
from .relations import opposition,tokens,screen


def csv_rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def packets(config):
    closed(config);root=Path(config['output_root']);rows,e,_=load(config)
    aa=read(root/'semantic/assignments.json');byid={r['feature_id']:i for i,r in enumerate(rows)}
    # One representative per exact text per cluster for candidate search; retain
    # all raw occurrence IDs on each side, never duplicate a downstream row.
    grouped=defaultdict(list)
    for r in aa:grouped[r['cluster'],text_key(r['proposition'])].append(r)
    rr=[v[0] for _,v in sorted(grouped.items())];vectors=unit(e[[byid[r['feature_id']] for r in rr]])
    candidates=[];seen=set();bycluster=defaultdict(list)
    for i,r in enumerate(rr):bycluster[r['cluster']].append(i)
    for cluster,ix in sorted(bycluster.items()):
        sims=vectors[ix]@vectors[ix].T;np.fill_diagonal(sims,-np.inf)
        for local,i in enumerate(ix):
            neighbors=set(np.lexsort((np.arange(len(ix)),-sims[local]))[:config['opposition_neighbor_limit']].tolist())
            for other in range(len(ix)):
                if other==local:continue
                j=ix[int(other)];pair=tuple(sorted((i,j)))
                if pair in seen:continue
                a,b=rr[pair[0]],rr[pair[1]];tags,x,y=opposition(a['proposition'],b['proposition'])
                directional=any('relation' in t or 'adverse' in t or 'worsening' in t for t in tags)
                if other not in neighbors and not directional:continue
                seen.add(pair)
                if not tags:continue
                at=tokens(x['target']);bt=tokens(y['target']);overlap=len(at&bt)/max(1,len(at|bt))
                if overlap<config['opposition_min_token_jaccard']:continue
                candidates.append(dict(pair_id='opp_'+digest([a['feature_id'],b['feature_id']])[:16],cluster=cluster,
                   left_feature=a['feature_id'],right_feature=b['feature_id'],left_text=a['proposition'],right_text=b['proposition'],
                   left_outcome=a['outcome_text'],right_outcome=b['outcome_text'],left_category=a['source_category'],right_category=b['source_category'],
                   left_occurrences=[r['feature_id'] for r in grouped[cluster,text_key(a['proposition'])]],
                   right_occurrences=[r['feature_id'] for r in grouped[cluster,text_key(b['proposition'])]],
                   cosine=float(vectors[pair[0]]@vectors[pair[1]]),target_jaccard=overlap,opposition_hints=tags,
                   left_screen=x,right_screen=y,independently_verified=False,status='candidate_only'))
    candidates.sort(key=lambda r:(r['cluster'],-r['cosine'],r['pair_id']))
    # Preserve the initial nearest-neighbor screen when broadening the text-only
    # adversarial search before sealing. No contribution has been opened.
    old=root/'semantic/opposition_candidates.json'
    if old.exists() and read(old)!=candidates:
        archive=root/'semantic/review_drafts'/digest(read(old));archive.mkdir(parents=True,exist_ok=True)
        for p in [old,root/'review/opposition_candidates.csv',root/'review/opposition_text_only_packet.csv',root/'review/independent_blinded_pair_packet.csv',root/'review/independent_pair_key.json']:
            if p.exists():p.rename(archive/p.name)
    table(root/'review/opposition_candidates.csv',candidates)
    freeze(root/'semantic/opposition_candidates.json',candidates)
    freeze(root/'semantic/opposition_search_protocol.json',dict(primary_screen='12 cosine-nearest unique texts within each fixed cluster, plus exhaustive explicit directional-opposition screens within that cluster.',
          lexical_target_jaccard_min=config['opposition_min_token_jaccard'],
          revision='Initial neighbor-only draft archived before attribution access. Expanded to avoid missing semantic opposites that are not cosine-nearest neighbors.',
          labels='Candidate hints only; complete-property/local-order judgments require text review.'))
    # Preserve all candidates, with one high-similarity relation candidate per
    # cluster prioritized. No contribution, score or utility enters selection.
    chosen=[];chosen_ids=set()
    for c in range(config['primary_k']):
        cr=[r for r in candidates if r['cluster']==c and any('relation' in t or 'adverse' in t for t in r['opposition_hints'])]
        if cr:chosen.append(cr[0]);chosen_ids.add(cr[0]['pair_id'])
    more=sorted([r for r in candidates if r['pair_id'] not in chosen_ids],key=lambda r:(not any('relation' in t or 'adverse' in t for t in r['opposition_hints']),-r['cosine'],r['pair_id']))
    chosen+=more[:max(0,60-len(chosen))]
    table(root/'review/opposition_text_only_packet.csv',chosen)
    representative=csv_rows(root/'validity/cluster_representatives.csv')
    review=[]
    for c in range(config['primary_k']):
        r=[v for v in representative if int(v['cluster'])==c]
        use=[v for v in r if v['selection']=='medoid']+[v for v in r if v['selection']=='random'][:2]+[v for v in r if v['selection']=='low_affinity'][:2]
        review.extend(use)
    table(root/'review/cluster_text_only_inspection.csv',review)
    independent=[]
    for i,r in enumerate(chosen):
        independent.append(dict(review_id=f'P{i+1:03d}',left_text=r['left_text'],right_text=r['right_text'],
          left_outcome=r['left_outcome'],right_outcome=r['right_outcome'],same_topic_or_concept='',same_complete_property='',
          causal_direction='',negation_scope='',actor_affected_beneficiary='',modality_quantity='',local_effect_order='',notes=''))
    table(root/'review/independent_blinded_pair_packet.csv',independent)
    freeze(root/'review/independent_pair_key.json',[dict(review_id=f'P{i+1:03d}',pair_id=r['pair_id']) for i,r in enumerate(chosen)])
    return dict(n_opposition_candidates=len(candidates),n_text_review_pairs=len(chosen),n_inspection_rows=len(review),independent_review='unavailable; same-analyst inspection only')


def seal(config):
    root=Path(config['output_root']);closed(config)
    review=read(root/'review/same_analyst_decisions.json');names=read(root/'semantic/cluster_names.json')
    if review['prior_investigator_exposure'] is not True or review['independent_raters']!=0:raise ValueError('Review exposure/status must be explicit')
    valid_ids={r['pair_id'] for r in read(root/'semantic/opposition_candidates.json')}
    if any(r['pair_id'] not in valid_ids for r in review['pair_reviews']):raise ValueError('Invented review pair')
    plan=dict(primary_k=config['primary_k'],sensitivity_k=config['sensitivity_k'],names=names,
       rank_support=dict(min_outcomes=config['minimum_rank_outcomes'],min_categories=config['minimum_rank_categories']),
       interval_repetitions=config['interval_repetitions'],interval_unit='source-category blocks of whole outcomes',
       figures='All 30 clusters in F1/F2; F3 all audited directional contrasts, including negative and ambiguous results. No contribution-based filtering.',
       within_cluster='Original sentence readout differences. Only text-audited local-order contrasts receive directional sign checks. Matched outcome-held-out model context for D60; V120 common model. Do not compare different D60 OOF fits as one readout.',
       local_order_scope='AI-assisted, conditional semantic hypothesis; not preference truth or an independently validated polarity label.',
       directional_support_rule='Require audited within-category oppositions in at least three source categories, cross-model/sign checks and stable membership; without independent semantic review any positive result remains exploratory. Merely touching several categories in cross-category pairs is not replication.',
       discovery_corpus='D60 only, 944 native occurrences / exact groups',V120='Frozen-centroid semantic transfer; utility interpretation remains post-exposure descriptive.',
       old_taxonomies='Not loaded, not constraints, not ground truth.',api_calls=0)
    freeze(root/'semantic/reporting_plan.json',plan)
    paths=[root/'audit/config.json',root/'audit/source_manifest.json',*list((root/'semantic').rglob('*')),
           *list((root/'fits').rglob('*')),*list((root/'validity').rglob('*')),*list((root/'review').rglob('*')),
           root/'equivalence_candidates.csv',root/'equivalence_decisions.csv',root/'equivalence_groups.csv',root/'unresolved_pairs.csv',root/'cluster_assignments.csv']
    paths += [Path(__file__).parent/name for name in ['geometry.py','equivalence.py','inputs.py','discovery.py','relations.py','semantic.py']]
    paths=[p for p in paths if p.is_file()]
    value=dict(sealed_at=datetime.now(timezone.utc).isoformat(),files={str(p):file_hash(p) for p in paths},
        prior_investigator_exposure=True,computational_utility_blinding=True,complete_human_blinding=False,
        new_independent_validity='unresolved',nonidentical_equivalence_merges=0,n_occurrences=2827,primary_fit_cohort='D60',
        interpretation='Exploratory post-exposure. Semantic/parameter/name decisions precede attribution access in this run.',api_calls=0)
    freeze(root/'semantic_cluster_seal.json',value);return dict(sealed_at=value['sealed_at'],n_files=len(paths),seal_hash=file_hash(root/'semantic_cluster_seal.json'))


def verify_seal(config):
    root=Path(config['output_root']);s=read(root/'semantic_cluster_seal.json')
    changed=[p for p,h in s['files'].items() if not Path(p).is_file() or file_hash(p)!=h]
    if changed:raise ValueError('Sealed semantic artifact changed: '+str(changed[:5]))
    return s
