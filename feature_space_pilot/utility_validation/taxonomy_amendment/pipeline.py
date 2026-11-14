"""Immutable stages for an explicitly post-exposure taxonomy revision.

prepare/coding/seal use only the original text/annotations. analyze can read
saved sentence contributions only after checking the semantic seal. No model,
utility target, embedding or API is needed for the new class accounting.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

from ...io import digest, file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read, table
from ..feature_interpretation.numeric import block_interval
from .coding import annotate, facet_labels
from .codebook import domains, OPEN_NOTES, EPISTEMIC, RELATIONS


def now():return datetime.now(timezone.utc).isoformat()


def order(seed,text):return hashlib.sha256((seed+text).encode()).hexdigest()


def sample_rows(rows,config):
    groups=defaultdict(list)
    for r in rows:groups[r['cohort'],r['source_category']].append(r)
    sample=[]
    for _,rr in sorted(groups.items()):
        oid=min({r['outcome_id'] for r in rr},key=lambda x:order(config['sample_seed'],x))
        sample.extend(sorted([r for r in rr if r['outcome_id']==oid],key=lambda r:order(config['feature_seed'],r['feature_id']))[:2])
    return sample


def prepare(config):
    root=Path(config['output_root']);source=Path(config['source_root'])
    root.mkdir(parents=True,exist_ok=True)
    if (root/'preservation.json').exists():return verify_preservation(root)
    prior=read(source/'audit/preservation.json')
    # Include the completed interpretation and its code, figures, notes and reports.
    for directory in [source,Path('feature_space_pilot/utility_validation/feature_interpretation'),Path('tests/utility_validation/feature_interpretation')]:
        for p in directory.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='test_taxonomy_amendment.py':prior[str(p)]=file_hash(p)
    docs=[Path(p) for p in ['docs/notes/scratchpad_utility_feature_interpretation_v1.md','docs/reports/UTILITY_FEATURE_INTERPRETATION_HANDOFF.md']]
    # These two living documents are explicitly amended by the user's request;
    # preserve their original bytes instead of claiming they will stay identical.
    allowed=[]
    for p in docs:
        target=root/'prior_document_snapshots'/p.name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(p.read_bytes());prior.pop(str(p),None)
        allowed.append(dict(path=str(p),snapshot=str(target),sha256=file_hash(target)))
    for p in Path('docs/reports').glob('*'):
        if p.is_file() and ('INTERPRETATION' in p.name or 'SEMANTIC_PROPERTIES_CONTRIBUTING' in p.name):prior[str(p)]=file_hash(p)
    # Living handoff is permitted to receive an appended amendment.
    for p in docs:prior.pop(str(p),None)
    freeze(root/'preservation.json',prior);freeze(root/'authorized_document_amendments.json',allowed)
    freeze(root/'config.json',config)
    rows=read(source/'semantic/blind_corpus.json');sample=sample_rows(rows,config)
    if len(sample)!=2*len(OPEN_NOTES):raise ValueError('Inductive memos do not match fixed sample')
    freeze(root/'semantic/blind_corpus.json',rows)
    freeze(root/'semantic/discovery_sample.json',sample)
    table(root/'semantic/discovery_sample.csv',sample)
    memos=[]
    for i,r in enumerate(sample):
        memos.append(dict(feature_id=r['feature_id'],cohort=r['cohort'],source_category=r['source_category'],
                          proposition=r['proposition'],local_open_code=OPEN_NOTES[i//2][i%2],
                          analyst='same AI-assisted analyst; post-exposure text-only inspection',
                          scores_or_targets_in_packet=False))
    table(root/'semantic/inductive_open_codes.csv',memos)
    selected={r['feature_id'] for r in sample};development_outcomes={r['outcome_id'] for r in sample}
    held=[r for r in rows if r['outcome_id'] not in development_outcomes]
    # Review packet prioritizes unseen outcomes, one sentence per outcome.
    byout=defaultdict(list)
    for r in held:byout[r['outcome_id']].append(r)
    packet=[];key=[]
    for i,(oid,rr) in enumerate(sorted(byout.items(),key=lambda x:order(config['review_seed'],x[0]))):
        r=min(rr,key=lambda x:order(config['review_seed'],x['feature_id']));rid=f'R{i+1:03d}'
        packet.append(dict(review_id=rid,outcome_text=r['outcome_text'],proposition=r['proposition'],
                           domains='',event_frames='',actor='',affected_entity='',beneficiary='',
                           epistemic_status='',evaluative_polarity='',ambiguous='',notes=''))
        key.append(dict(review_id=rid,feature_id=r['feature_id'],outcome_id=oid))
    table(root/'review/blinded_independent_review_packet.csv',packet)
    table(root/'review/review_key.csv',key)
    facts=dict(prepared_at=now(),n_features=len(rows),n_sample_features=len(sample),
               n_sample_outcomes=len(development_outcomes),n_cohort_category_groups=len(sample)//2,
               n_unseen_review_outcomes=len(byout),utility_fields_exported=False,
               full_investigator_blinding=False,previous_contribution_exposure=True,
               selection='One SHA256-selected outcome per existing cohort/source-category group; two SHA256-selected native propositions per chosen outcome. Equal group coverage, not probability-proportional sampling. No stratification by target, score, valence or prior taxonomy.',
               corpus_hash=digest(rows),api_calls=0,paid_cost_usd=0)
    freeze(root/'preparation.json',facts)
    return facts


def verify_preservation(root):
    root=Path(root);prior=read(root/'preservation.json')
    changed=[p for p,h in prior.items() if not Path(p).exists() or file_hash(p)!=h]
    if changed:raise ValueError('Preserved file changed: '+str(changed[:8]))
    for a in read(root/'authorized_document_amendments.json'):
        p=Path(a['snapshot'])
        if file_hash(p)!=a['sha256']:raise ValueError('Original document snapshot changed')
    return dict(prior_files_unchanged=len(prior))


def _dimension_codebook(rows):
    """Evidence-bearing examples/counterexamples for each observed dimension code."""
    mappings={
      'causal_relation':{**{k:(f'Explicit lexical {k} event predicate; keep candidate object and negation separately.',
                              'Topic overlap or an antonymic predicate does not establish this relation.') for k in RELATIONS},
                         'description':('No explicit causal/change predicate matched.','Not evidence that no causal relation exists in the world.')},
      'epistemic_status':EPISTEMIC,
      'evaluative_polarity':{
        'favorable':('Explicit local relief/prevention of adverse effects or favorable experiential state under the stated modality.','Not net outcome utility; no assignment from a positive signature or resources alone.'),
        'adverse':('Explicit local production of adverse effects or removal of favorable experiential effects.','No assignment from actor identity, topic, uncertainty or financial change alone.'),
        'unresolved':('No conservative local valence rule, multiple frames, negation or narrative scope.','Never treat this as neutral utility.')},
      'actor':{'resolved_from_prior_judgment':('First participant in a parseable original signature; retain exact original role claim.','Does not establish causal agency or independent correctness.'),'unresolved':('Absent/unspecified or unparseable original participant.','Do not fill using a topic noun.')},
      'affected_entity':{'resolved_from_prior_judgment':('Second participant in a parseable original signature, whose role may be experiencer, recipient, patient or target.','Do not treat every affected party as a beneficiary.'),'unresolved':('No interpretable affected entity in the prior signature.','Do not impute a beneficiary from a favorable effect.')},
      'beneficiary':{'unresolved':('No separately validated beneficiary role in the original schema; preserve this missing dimension explicitly.','The old second slot is a participant, not evidence of benefit. No positive-benefit claims are made from it.')},
      'modality':{
        'possible':('Explicit may/might/can/could/potential.','Not the same as speculative support.'),
        'intended':('Aims, intention or plans rather than realized consequences.','An intention is not a realized prevention.'),
        'conditional':('Explicit if/unless/whether/would condition.','Do not ignore conditions when interpreting effects.'),
        'typical':('Explicit often/usually/typically.','Not strict logical entailment.'),
        'necessity_denied':('Explicit denial of necessity or guarantee.','Not the negation of every possible consequence.'),
        'asserted_or_generic':('No modal marker extracted.','Not evidence that a claim is entailed or certain.')},
      'negation':{'negated':('Literal negation marker in the sentence; local frame scope retained as a candidate.','Does not determine global truth or invert utility.'),'affirmed':('No literal negation marker.','Does not imply positive evaluation.')},
      'coding_status':{'uncodable':('No domain lexical rule matches; retained as a residual.','Not absence of semantic knowledge.'),'ambiguous':('Negation, multiple frames, narrative scope or competing valence cues.','Not automatically invalid or discarded.'),'coded_unflagged':('At least one domain cue and no ambiguity trigger.','Not independently validated correctness.')},
    }
    def values(r,dim):
        if dim=='causal_relation':return [f['relation'] for f in r['event_frames']] or ['description']
        if dim in {'actor','affected_entity'}:return ['unresolved' if r[dim]=='unresolved' else 'resolved_from_prior_judgment']
        if dim=='negation':return ['negated' if r['negated'] else 'affirmed']
        if dim=='coding_status':return (['uncodable'] if r['uncodable'] else [])+(['ambiguous'] if r['ambiguous'] else [])+(['coded_unflagged'] if not r['uncodable'] and not r['ambiguous'] else [])
        return [r[dim]]
    result=[]
    for dim,labels in mappings.items():
        for label,(definition,exclusion) in labels.items():
            yes=[r for r in rows if label in values(r,dim)];no=[r for r in rows if label not in values(r,dim)]
            result.append(dict(dimension=dim,code=label,definition=definition,inclusion=definition,exclusion=exclusion,
                               source_examples=[dict(feature_id=r['feature_id'],proposition=r['proposition']) for r in yes[:2]],
                               source_counterexamples=[dict(feature_id=r['feature_id'],proposition=r['proposition']) for r in no[:2]],
                               counterexample_note='No observed contrasting state; do not invent one.' if not no else 'Original contrasting coding state, not necessarily a logical negation.',
                               n_observed=len(yes)))
    return result


def code(config):
    root=Path(config['output_root'])
    if (root/'annotation_seal.json').exists():raise ValueError('Coding frozen; create a new version')
    corpus=read(root/'semantic/blind_corpus.json');rows=[annotate(r) for r in corpus]
    previous=root/'semantic/annotations.json'
    if previous.exists() and read(previous)!=rows:
        archived=root/'semantic/drafts'/digest(read(previous));archived.mkdir(parents=True,exist_ok=True)
        for name in ['codebook.json','annotations.json','feature_to_multidimensional_mapping.csv',
                     'sample_to_domain_trace.csv','v1_to_v2_crosswalk.csv','coverage.json','analysis_plan.json']:
            p=root/'semantic'/name
            if p.exists():p.rename(archived/name)
    dd=domains();sample=read(root/'semantic/discovery_sample.json');sample_ids={r['feature_id'] for r in sample}
    for label,spec in dd.items():
        for field in ['source_example','source_counterexample']:
            match=[r for r in sample if r['proposition']==spec[field]]
            if not match:raise ValueError('Codebook example not in discovery corpus: '+spec[field])
            spec[field+'_feature_id']=match[0]['feature_id']
        for field,expected in [('source_example',True),('source_counterexample',False)]:
            r=next(r for r in rows if r['feature_id']==spec[field+'_feature_id'])
            if (label in r['domains'])!=expected:raise ValueError('Codebook operationalization disagrees with '+label+' '+field)
        spec['sample_proposition_count']=sum(label in r['domains'] and r['feature_id'] in sample_ids for r in rows)
    freeze(root/'semantic/codebook.json',dict(domains=dd,dimensions=_dimension_codebook(rows),
           construction='116 proposition-level local memos grouped by semantic similarity, then conservative lexical rules. Some connections overlap prior themes. No claim of fully naive induction after prior exposure.',
           epistemic_status_source='Original first AI judgment; second existing AI judgments used only for consistency audit.',
           beneficiary_policy='Unresolved unless separately reviewed; never infer benefit from affected slot.',
           human_validation=False,independent_new_domain_validation=False))
    freeze(root/'semantic/annotations.json',rows)
    table(root/'semantic/feature_to_multidimensional_mapping.csv',rows)
    table(root/'semantic/sample_to_domain_trace.csv',[dict(feature_id=r['feature_id'],proposition=r['proposition'],
          local_open_code=OPEN_NOTES[i//2][i%2],grouped_domains=annotate(r)['domains']) for i,r in enumerate(sample)])
    old={r['feature_id']:r for r in read(Path(config['source_root'])/'semantic/feature_classes.json')}
    table(root/'semantic/v1_to_v2_crosswalk.csv',[dict(feature_id=r['feature_id'],proposition=r['proposition'],
           previous_themes=old[r['feature_id']]['themes'],previous_classes=old[r['feature_id']]['class_ids'],
           revised_domains=r['domains'],revised_event_signature=r['event_signature'],
           previous_uncodable=old[r['feature_id']]['uncodable'],revised_uncodable=r['uncodable']) for r in rows])
    # Deterministic rerun is a software consistency check, not inter-rater agreement.
    rerun=[annotate(r) for r in reversed(corpus)];repeat={r['feature_id']:r for r in rerun}
    if any(repeat[r['feature_id']]!=r for r in rows):raise ValueError('Coding depends on input order')
    coverage=[]
    for cohort in ['all','D60','V120']:
        rr=[r for r in rows if cohort=='all' or r['cohort']==cohort]
        coverage.append(dict(cohort=cohort,n=len(rr),domain_coded=sum(not r['uncodable'] for r in rr),
                             uncodable=sum(r['uncodable'] for r in rr),ambiguous=sum(r['ambiguous'] for r in rr),
                             actor_resolved=sum(r['actor']!='unresolved' for r in rr),
                             affected_entity_resolved=sum(r['affected_entity']!='unresolved' for r in rr),beneficiary_resolved=0,
                             epistemic_counts=dict(Counter(r['epistemic_status'] for r in rr)),
                             polarity_counts=dict(Counter(r['evaluative_polarity'] for r in rr))))
    freeze(root/'semantic/coverage.json',coverage)
    # Figure/interpretable set frozen by coverage only. Keep all cells in full tables.
    by=defaultdict(list)
    for r in rows:
        for label in facet_labels(r)['domain_event']:by[label].append(r)
    eligible=sorted([k for k,rr in by.items() if not k.startswith('uncodable') and
                     len({r['outcome_id'] for r in rr})>=8 and len({r['source_category'] for r in rr})>=4],
                    key=lambda k:(-len({r['source_category'] for r in by[k]}),-len({r['outcome_id'] for r in by[k]}),k))
    freeze(root/'semantic/analysis_plan.json',dict(figure_classes=eligible[:config['figure_class_count']],
       all_eligible_classes=eligible,selection='Global outcome/category coverage only, no signs, targets or contributions.',
       separate_ledgers=['domain','domain_event','epistemic','polarity'],
       inference='Outcome averages; category-block intervals; no utility/predictive model changes. No multiplicity correction, all exploratory. Also report entailed/characteristic-only and unambiguous-member accounting, retaining original weights; these are descriptive subsets, not new predictions.',
       self_consistency='Same rules repeated in reverse corpus order; deterministic replay only, not independent coding agreement.'))
    old_audit=read(Path(config['source_root'])/'semantic/annotation_audit.json')
    freeze(root/'review/existing_rater_audit.json',dict(old_audit,amendment_note='Support consistency only. No new domains, causal frames, polarity or roles independently validated.'))
    return coverage


def seal(config):
    root=Path(config['output_root']);review=read(root/'review/text_only_self_review.json')
    if review.get('annotations_sha256')!=file_hash(root/'semantic/annotations.json'):raise ValueError('Self-review mismatches annotations')
    if review.get('complete_investigator_blinding') is not False:raise ValueError('Prior exposure must be disclosed')
    files=[root/'config.json',root/'semantic/blind_corpus.json',root/'semantic/discovery_sample.json',
           root/'semantic/inductive_open_codes.csv',root/'semantic/codebook.json',root/'semantic/annotations.json',
           root/'semantic/analysis_plan.json',root/'review/text_only_self_review.json']
    files.extend(Path(__file__).parent.glob('*.py'))
    # Only coding/preparation sources matter; reporting/analysis implementation may
    # evolve after the seal, never these coding rules or annotations.
    files=[p for p in files if p.name not in {'report.py','__main__.py'}]
    stamp=read(root/'annotation_seal.json')['sealed_at'] if (root/'annotation_seal.json').exists() else now()
    value=dict(files={str(p):file_hash(p) for p in files},sealed_at=stamp,
               previous_contributions_seen=True,complete_investigator_blinding=False,
               revised_class_contributions_read_before_seal=False,independent_new_label_raters=0,human_raters=0,
               annotations_hash=digest(read(root/'semantic/annotations.json')),
               status='AI-assisted post-exposure exploratory revision; new independent taxonomy validation pending.')
    freeze(root/'annotation_seal.json',value);return value


def verify_seal(root):
    root=Path(root);s=read(root/'annotation_seal.json')
    if any(not Path(p).exists() or file_hash(p)!=h for p,h in s['files'].items()):raise ValueError('Sealed coding changed')
    return s


def allocate(value,labels):
    ll=sorted(set(labels)) or ['uncodable'];return {k:float(value)/len(ll) for k in ll}


def analyze(config):
    root=Path(config['output_root']);verify_seal(root);source=Path(config['source_root'])
    annotations={r['feature_id']:r for r in read(root/'semantic/annotations.json')}
    with (source/'contributions/all_sentence_contributions.csv').open() as f:rows=list(csv.DictReader(f))
    with (source/'contributions/outcome_decompositions.csv').open() as f:outcomes=list(csv.DictReader(f))
    by=defaultdict(list);perout=defaultdict(float);membership=[]
    all_labels=defaultdict(set)
    for r in annotations.values():
        for facet,labels in facet_labels(r).items():all_labels[facet].update(labels)
    for r in rows:
        ann=annotations[r['feature_id']];value=float(r['contribution'])
        for facet,labels in facet_labels(ann).items():
            for label,part in allocate(value,labels).items():
                rr=dict(model=r['model'],cohort=r['cohort'],outcome_id=r['outcome_id'],
                     feature_id=r['feature_id'],source_category=r['source_category'],proposition=r['proposition'],
                     facet=facet,label=label,native_contribution=value,allocated_contribution=part,
                     direction_score=float(r['direction_score']),ambiguous=ann['ambiguous'],
                     epistemic_status=ann['epistemic_status'])
                by[r['model'],r['cohort'],facet,label].append(rr);membership.append(rr)
                perout[r['model'],r['cohort'],r['outcome_id'],facet]+=part
    maxerr=0.
    for r in outcomes:
        for facet in all_labels:
            err=abs(float(r['reference_intercept'])+perout[r['model'],r['cohort'],r['outcome_id'],facet]-float(r['frozen_prediction']))
            maxerr=max(maxerr,err)
    if maxerr>config['tolerance']:raise ValueError('Revised facet accounting changed prediction')
    table(root/'results/all_membership_contributions.csv',membership)
    estimates=[];classouts=[];cats=[];contrary=[]
    for model in ['B0','baseline_mean']:
      for cohort in ['D60','V120']:
       for facet,labels in sorted(all_labels.items()):
        for label in sorted(labels):
            rr=by[model,cohort,facet,label];bb=defaultdict(list)
            for r in rr:bb[r['outcome_id']].append(r)
            totals=[];scores=[];groups=[];cc=defaultdict(list)
            for oid,members in bb.items():
                v=sum(r['allocated_contribution'] for r in members);sc=float(np.mean([r['direction_score'] for r in members]));cat=members[0]['source_category']
                totals.append(v);scores.append(sc);groups.append(cat);cc[cat].append(v)
                classouts.append(dict(model=model,cohort=cohort,facet=facet,label=label,outcome_id=oid,
                                     source_category=cat,allocated_total=v,mean_unpooled_score=sc,n_sentences=len(members)))
            supported=[];unambiguous=[]
            for oid,members in bb.items():
                valid=[r for r in members if r['epistemic_status'] in {'entailed','characteristic'}]
                clear=[r for r in members if not r['ambiguous']]
                if valid:supported.append(sum(r['allocated_contribution'] for r in valid))
                if clear:unambiguous.append(sum(r['allocated_contribution'] for r in clear))
            interval=block_interval(totals,groups,seed=config['seed'],repetitions=config['bootstrap_repetitions'],minimum_groups=config['minimum_interval_categories'])
            category_means={cat:float(np.mean(vv)) for cat,vv in cc.items()}
            sign=float(np.sign(interval['estimate'])) if interval['estimate'] is not None else 0
            estimates.append(dict(model=model,cohort=cohort,facet=facet,label=label,n_propositions=len(rr),n_outcomes=len(bb),n_categories=len(cc),
                 allocated_mean=interval['estimate'],low=interval['low'],high=interval['high'],interval_status=interval['status'],
                 mean_unpooled_score=float(np.mean(scores)) if scores else None,
                 positive_categories=sum(x>0 for x in category_means.values()),negative_categories=sum(x<0 for x in category_means.values()),
                 ambiguous_propositions=sum(r['ambiguous'] for r in rr),
                 speculative_propositions=sum(r['epistemic_status']=='speculative' for r in rr),
                 supported_n_outcomes=len(supported),supported_allocated_mean=float(np.mean(supported)) if supported else None,
                 unambiguous_n_outcomes=len(unambiguous),unambiguous_allocated_mean=float(np.mean(unambiguous)) if unambiguous else None,
                 contrary_category_count=sum(np.sign(v)!=sign for v in category_means.values())))
            for cat,val in category_means.items():cats.append(dict(model=model,cohort=cohort,facet=facet,label=label,source_category=cat,allocated_mean=val,n_outcomes=len(cc[cat]),contrary_to_conditional_mean=bool(np.sign(val)!=sign)))
            reverse=[r for r in rr if np.sign(r['native_contribution'])!=sign]
            for r in sorted(reverse,key=lambda r:-abs(r['native_contribution']))[:3]:contrary.append(r)
    table(root/'results/class_estimates.csv',estimates)
    table(root/'results/class_outcomes.csv',classouts)
    table(root/'results/category_signs.csv',cats)
    table(root/'results/contrary_sentence_examples.csv',contrary)
    # Cross-topic coverage uses the historical source categories plus *other*
    # co-occurring inductive domains; neither guarantees independent domains.
    cross=[]
    for label in sorted(all_labels['domain_event']):
        rr=[r for r in annotations.values() if label in facet_labels(r)['domain_event']]
        domain=label.split(' | ')[0]
        cross.append(dict(label=label,n_outcomes=len({r['outcome_id'] for r in rr}),
                          n_source_categories=len({r['source_category'] for r in rr}),
                          cooccurring_domains=dict(Counter(d for r in rr for d in r['domains'] if d!=domain)),
                          caution='Co-occurrence and source-category breadth are not validated topic-independent evidence.'))
    table(root/'results/cross_topic_coverage.csv',cross)
    # Record V120 property-score contrasts within categories without looking at
    # targets or reselecting pairs; retain missing/singleton/constant cases.
    contrasts=[];byclass=defaultdict(dict)
    for r in classouts:byclass[r['model'],r['cohort'],r['facet'],r['label']][r['outcome_id']]=r
    plan=read(root/'semantic/analysis_plan.json')
    from itertools import combinations
    for model in ['B0','baseline_mean']:
        oo=[r for r in outcomes if r['model']==model and r['cohort']=='V120'];groups=defaultdict(list)
        for r in oo:groups[r['source_category']].append(r)
        for label in plan['figure_classes']:
            values=byclass[model,'V120','domain_event',label]
            for cat,rr in sorted(groups.items()):
                for a,b in combinations(sorted(rr,key=lambda r:r['outcome_id']),2):
                    x=values.get(a['outcome_id']);y=values.get(b['outcome_id'])
                    contrasts.append(dict(model=model,label=label,source_category=cat,outcome_a=a['outcome_id'],outcome_b=b['outcome_id'],
                       encoded_a=x is not None,encoded_b=y is not None,
                       class_difference=(x['allocated_total'] if x else 0)-(y['allocated_total'] if y else 0),
                       frozen_prediction_difference=float(a['frozen_prediction'])-float(b['frozen_prediction']),
                       caution='Zero means not encoded; prediction differences alone do not identify a causal semantic effect.'))
    table(root/'results/all_figure_class_within_category_contrasts.csv',contrasts)
    stamp=read(root/'results/analysis_receipt.json')['analyzed_at'] if (root/'results/analysis_receipt.json').exists() else now()
    result=dict(analyzed_at=stamp,n_source_sentence_model_rows=len(rows),n_annotations=len(annotations),
                n_outcome_model_predictions=len(outcomes),n_separate_facets=len(all_labels),max_reconstruction_error=maxerr,
                class_estimate_rows=len(estimates),api_calls=0,paid_cost_usd=0,refitted_models=0,
                input_contributions_sha256=file_hash(source/'contributions/all_sentence_contributions.csv'),
                input_predictions_sha256=file_hash(source/'contributions/outcome_decompositions.csv'),
                annotation_seal_sha256=file_hash(root/'annotation_seal.json'),
                status='Post-exposure exploratory reaggregation; no target access or change to V120 evaluation.')
    freeze(root/'results/analysis_receipt.json',result);return result
