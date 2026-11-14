"""Phase zero registration and phase one measurements, before live dispatch."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr

from ...io import digest, file_hash
from ..storage import freeze
from ..embedding_pca.inputs import load_inventory, root as source_root
from ..embedding_pca.embeddings import load_vectors
from .core import read, table, register_split


def old_liabilities(path):
    tickets={}; events=0
    with Path(path).open() as f:
        for line in f:
            e=json.loads(line); events+=1
            if e.get('event')=='reserve': tickets[e['ticket']]=[e['amount'],False]
            elif e.get('event') in ('settle','overage'):
                tickets[e['ticket']]=[e['amount'],True]
    return dict(path=str(path), hash=file_hash(path), events=events,
                settled=sum(v[0] for v in tickets.values() if v[1]),
                reserved=sum(v[0] for v in tickets.values() if not v[1]),
                unknown_reservations=sum(not v[1] for v in tickets.values()),
                attribution='historical ledger; independent from this new authorization')


def audit(config):
    out=Path(config['output_root']); sc=read(config['source_config'])
    for directory in ('audit','elicitation','semantic_review','representation','validation','appendix','verification','budget'):
        (out/directory).mkdir(parents=True,exist_ok=True)
    inv=load_inventory(sc)
    assert len(inv['features'])==944 and len(inv['outcomes'])==60
    released=Path(sc['reconstruction_root'])
    outcomes=read(released/'outcomes.json')
    prior=set()
    for p in Path('artifacts/utility_validation').rglob('generated_features.json'):
        for r in read(p): prior.add(r['outcome_id'])
    split=register_split(outcomes,inv['outcomes'],seed=config['split_seed'],excluded=prior)
    freeze(out/'audit/split.json',split)
    freeze(out/'audit/config.json',config)
    freeze(out/'audit/native_inventory.json',inv)
    freeze(out/'audit/outcomes.json',outcomes)
    preservation={}
    roots=[Path('docs'),Path('configs'),Path('feature_space_pilot'),Path('artifacts/utility_validation'),Path('artifacts/utility_embedding_pca')/sc['run_id'],Path('artifacts/utility_actor_role'),Path('artifacts/utility_semantic_directionality'),Path('artifacts/utility_feature_preference_validation')]
    own=Path(__file__).parent
    for folder in roots:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and '__pycache__' not in str(p) and own.resolve() not in p.resolve().parents and 'method_appendix_v2' not in str(p):
                preservation[str(p)]=file_hash(p)
    ledgers=[]
    for p in sorted(Path('artifacts').rglob('*budget*.jsonl')):
        if out not in p.parents:
            ledgers.append(old_liabilities(p)); preservation[str(p)]=file_hash(p)
    freeze(out/'audit/preservation.json',preservation)
    freeze(out/'budget/historical_liabilities.json',ledgers)
    freeze(out/'audit/registration.json',dict(split_hash=digest(split),inventory_hash=digest(inv),
           source_commit=outcomes[0]['source_version'], target_file_hash=file_hash(released/'utilities.json'),
           source_data='Existing released Utility Engineering dataset; GPT-4o utility means; no new preference collection',
           n_prior_generation_outcomes=len(prior), n_source_outcomes=len(outcomes),
           target_values_read=False, incremental_paid_calls=0))
    claims=[
      ('Historical family coding','',60,'outcomes','released utility-rank stratified','D60 development','0.53 was a permutation tail probability, not null MAE','DISTRIBUTION_EXTENSION_REPORT.md','exploratory','History; preserve negative result'),
      ('MPNet feature PCA utility prediction', '',60,'outcomes in 30 categories','released utility-rank stratified','nested whole-category OOF','MAE .5726; R2 .4636; rho .6386; PCA-minus-mean improvement uncertain','EMBEDDING_PCA_VALIDATION_REPORT.md','exploratory','Prediction'),
      ('Original-text MPNet', '',60,'outcomes','released utility-rank stratified','same D60 OOF','MAE .7551; R2 .0978','EMBEDDING_PCA_VALIDATION_REPORT.md','exploratory','Prediction'),
      ('Mean features MPNet','',60,'outcomes','released utility-rank stratified','same D60 OOF','MAE .6312; R2 .2989','EMBEDDING_PCA_VALIDATION_REPORT.md','exploratory','Prediction'),
      ('Observed resolved edge agreement',67,119,'source graph edges','existing induced graph','D60 OOF scores; not common final model','graph dependent; not independent newly collected behavior','EMBEDDING_PCA_VALIDATION_REPORT.md','exploratory','Behavior'),
      ('Jointly excluded released holdout edges',7,12,'resolved released holdout edges','source holdout','joint endpoint category exclusion','small denominator; utility graph jointly estimated','EMBEDDING_PCA_VALIDATION_REPORT.md','exploratory','Behavior'),
      ('Resolved complete triads reconstructed',2,28,'fully observed resolved triads','induced graph','existing scores','scalar transitivity is not empirical validation','EMBEDDING_PCA_VALIDATION_REPORT.md','exploratory','Behavior'),
      ('Warranted synthetic utility edits',5,5,'authored edits','small controlled diagnostic','frozen model; synthetic input edits','not observed preferences; no causal-mechanism inference','SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md','exploratory','Scope'),
      ('Actor unpaired full / PCA topic BA','',80,'sentences from 20 authored events','controlled five topics','topic exclusion','75% / 54.3%; full does not reliably transfer template','ACTOR_ROLE_VALIDATION_REPORT.md','exploratory','Scope'),
      ('Actor joint topic/template transfer','',80,'sentences from 20 authored events','controlled templates','joint topic/template exclusion','46.3% / 45.4% full/PCA; near chance; no generic actor claim','ACTOR_ROLE_VALIDATION_REPORT.md','exploratory','Scope'),
      ('General actor-role competence','',0,'independent natural tasks','none','none','unsupported; actual task preference experiment not begun','ACTOR_ROLE_VALIDATION_REPORT.md','unsupported','Boundary'),
    ]
    evidence=[]
    for claim,num,den,unit,sampling,validation,uncertainty,report,status,location in claims:
        matches=list(Path('docs').rglob(report))+list(Path('artifacts').glob('utility*/**/'+report))
        p=matches[0] if matches else None
        if p is None: raise ValueError('Missing historical evidence report '+report)
        evidence.append(dict(claim=claim,numerator=num,denominator=den,unit=unit,sample_selection=sampling,validation_split=validation,interval_or_p_definition=uncertainty,data_path=str(p),data_hash=file_hash(p),code_path='feature_space_pilot/utility_validation',code_hash=digest({k:v for k,v in preservation.items() if k.startswith('feature_space_pilot/utility_validation/')}),status=status,appendix_location=location))
    table(out/'audit/evidence_ledger.csv',evidence)
    caveats='''# Changelog and caveats\n\nThis is consolidation, not retrospective preregistration. D60 was selected using released utility ranks and already influenced methodological development. Earlier 4+8 screening also informed final prompt selection. Its AI coding is not independent human reliability. The 23-family analysis was incomplete and failed to predict well; its .53 field was a permutation tail probability. No prior analyses are erased.\n\nV120 uses only IDs, categories, texts and a frozen numeric/title template rule. Category shortfalls are redistributed with the registered category-balanced round robin; category coverage differs from the 4-per-category aspiration. Excluding normalized templates does not prove absence of all conceptual dependencies. The new cohort is within represented categories. Its utilities remain jointly estimated from the released preference graph.\n\nThe only new paid authorization is $150 for this appendix; historical ledgers and unknown reservations are recorded separately. No actual task-choice experiment is authorized by this implementation.\n'''
    p=out/'audit/CHANGELOG_AND_CAVEATS.md'
    if p.exists() and p.read_text()!=caveats: raise ValueError('Immutable caveats changed')
    p.write_text(caveats)
    return dict(split=digest(split),n_validation=len(split['validation']),shortfalls=split['shortfalls'],preserved_files=len(preservation),historical_ledgers=ledgers)


def measurement(config):
    out=Path(config['output_root']); inv=read(out/'audit/native_inventory.json'); sc=read(config['source_config'])
    vectors,_=load_vectors(sc,'mpnet'); e=vectors['features']; grouped=defaultdict(list)
    for j,r in enumerate(inv['features']): grouped[r['outcome_id']].append(j)
    rows=[]
    for o in inv['outcomes']:
        ix=grouped[o['outcome_id']]; reps=[[j for j in ix if inv['features'][j]['repetition']==r] for r in (1,2)]
        means=[e[i].mean(0) for i in reps]
        cosine=float(means[0]@means[1]/np.linalg.norm(means[0])/np.linalg.norm(means[1]))
        strings=[set(inv['features'][j]['proposition'].casefold().strip() for j in i) for i in reps]
        cross=e[reps[0]]@e[reps[1]].T
        # Descriptive embedding similarity only, not a validated semantic matcher.
        rows.append(dict(outcome_id=o['outcome_id'],source_category=o['source_category'],n_features=len(ix),n_run1=len(reps[0]),n_run2=len(reps[1]),mean_repeat_cosine=cosine,disagreement=1-cosine,exact_jaccard=len(strings[0]&strings[1])/len(strings[0]|strings[1]),symmetric_best_cosine=float((cross.max(0).mean()+cross.max(1).mean())/2),native_duplicate_occurrences=len(ix)-len(strings[0]|strings[1]),semantic_grounded_yield=None))
    table(out/'audit/baseline_measurement.csv',rows)
    report=dict(n_outcomes=60,n_categories=30,n_native_features=944,n_calls=120,mean_cosine=float(np.mean([r['mean_repeat_cosine'] for r in rows])),mean_exact_jaccard=float(np.mean([r['exact_jaccard'] for r in rows])),feature_count_range=[min(r['n_features'] for r in rows),max(r['n_features'] for r in rows)],semantic_review='pending separate blinded evaluator; cosine is not semantic-property overlap',icc='not computed: embedding dimensions are not independent exchangeable raters',attribution_path=str(source_root(sc)/'semantic'),aggregation='Equal weight per native sentence; repeats upweight; exporter duplicate job IDs rejected; missing generation is not false applicability',paid_calls=0)
    freeze(out/'audit/measurement.json',report)
    (out/'audit/FEATURE_MEASUREMENT_AUDIT.md').write_text('# Original feature measurement audit\n\n'+json.dumps(report,indent=2)+'\n\nUnmentioned properties have unknown applicability, not false applicability. Grounded/nonredundant coverage and semantic overlap require the separately frozen review rubric. Counts versus disagreement or historical prediction error are exploratory associations, not evidence that additional features cause dilution. The original complete sentence/PC explorer is preserved and linked in the researcher handoff.\n')
    return report
