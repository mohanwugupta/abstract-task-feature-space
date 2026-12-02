"""One-time provenance audit; training receives a physically separate allowlist."""
from collections import defaultdict,Counter
from contextlib import contextmanager
from pathlib import Path
import builtins,io,os,json,hashlib,shutil
import numpy as np
from .core import *

def validate_edges(edges,index):
    seen=set()
    for e in edges:
        if e['pair_id'] in seen or e.get('is_pseudolabel') is not False:raise ValueError('Duplicate/pseudo edge')
        seen.add(e['pair_id'])
        if e['a'] not in index or e['b'] not in index or e['a']==e['b']:raise ValueError('Unresolved edge identity')
        qs=set()
        for c in e['cells']:
            if c['q'] not in [-1,0,1] or c['q'] in qs or not all(type(c[k]) is int for k in ['k','n']) or not 0<=c['k']<=c['n']:raise ValueError('Invalid observed count/order')
            qs.add(c['q'])
        if sum(c['n'] for c in e['cells'])<=0:raise ValueError('No valid observations')
    return True

def split_edges(edges,index,held_categories):
    val=[e for e in edges if index[e['a']]['category'] in held_categories or index[e['b']]['category'] in held_categories]
    train=[e for e in edges if index[e['a']]['category'] not in held_categories and index[e['b']]['category'] not in held_categories]
    return train,val

@contextmanager
def training_access(prepared):
    """Reject file reads of target/baseline data during optimizer/selection stages.

    This is an accidental-leakage guard, not a malicious-code security sandbox.
    The manifest's raw historical artifacts are also denied, including via
    Path.read_text/numpy/pandas. Only source training identities/counts/splits
    are read by the training modules; no evaluation module is imported.
    """
    prepared=Path(prepared).resolve();target=prepared/'targets';allowed=prepared/'training'
    deny=[]
    manifest=prepared/'audit/input_manifest.json'
    if manifest.exists():deny=[Path(p).resolve() for p in read(manifest).get('original_sources',{})]
    opens=(builtins.open,io.open,os.open)
    def check(file,mode='r'):
        if isinstance(file,(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(file)).resolve()
            if p.is_relative_to(target) or p in deny:raise PermissionError('Evaluation/original label source forbidden in training: '+str(p))
            if p.is_relative_to(prepared) and p.suffix in ['.json','.csv','.npy','.jsonl'] and not p.is_relative_to(allowed):
                # Hash-bound training seal/config only; no global target seal.
                if p not in [prepared/'analysis_plan.lock.json',prepared/'TRAINING_SEAL.json']:raise PermissionError('Nontraining dataset import forbidden')
    def wrap(original):
        def guarded(file,*args,**kwargs):check(file);return original(file,*args,**kwargs)
        return guarded
    builtins.open,io.open,os.open=map(wrap,opens)
    try:yield
    finally:builtins.open,io.open,os.open=opens

def load_training(prepared):
    prepared=Path(prepared);verify_seal(prepared/'TRAINING_SEAL.json')
    edges=read(prepared/'training/edges.json')['rows'];index={r['outcome_id']:r for r in read(prepared/'training/outcomes.json')['rows']};splits=read(prepared/'training/splits.json')
    validate_edges(edges,index)
    if any(e['split']!='train' for e in edges):raise ValueError('Nontraining observation')
    return edges,index,splits

def group_source(rows_,role):
    groups={}
    for r in rows_:
        p=r['pair'];e=groups.setdefault(p,dict(pair_id=p,a='source:'+str(r['a']),b='source:'+str(r['b']),cells=[],is_pseudolabel=False,split='train' if role=='train' else 'reserved'))
        if r['is_pseudolabel'] is not False:raise ValueError('Pseudo-edge found')
        e['cells'].append(dict(q=r['q'],k=r['k'],n=r['n']))
    return list(groups.values())

def token_audit(out,source):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(PACKAGE/'model_metadata',local_files_only=True,trust_remote_code=False);tok.padding_side='right'
    roster=read(source/'OUTCOME_ROSTER.json')['rows'];byid={r['outcome_id']:r for r in roster};splits=read(source/'SPLIT_CONTRACT.json')
    ids=set(p for fold in splits['primary_inner_edges'] for p in fold)|set(splits['reserved_edge_owner_fold'])
    pairs=[dict(pair_id=p,a='source:'+p.split('_')[0],b='source:'+p.split('_')[1]) for p in sorted(ids)]
    pairs += [dict(pair_id=r['pair_id'],a=r['outcome_i_id'],b=r['outcome_j_id']) for r in read(source/'FACTORIAL_PAIRS.json')['rows']]
    traces=[]
    for r in roster:
        t=tok(r['text'],truncation=False)['input_ids'];assert t[0]==tok.cls_token_id
        traces.append(dict(kind='single',id=r['outcome_id'],tokens=len(t)))
    for start in range(0,len(pairs),512):
        batch=pairs[start:start+512]
        for direction in [1,-1]:
            aa=[byid[r['a' if direction==1 else 'b']]['text'] for r in batch];bb=[byid[r['b' if direction==1 else 'a']]['text'] for r in batch]
            tokens=tok(aa,text_pair=bb,truncation=False)['input_ids']
            for r,t in zip(batch,tokens):
                assert t[0]==tok.cls_token_id
                traces.append(dict(kind='pair',id=r['pair_id'],direction=direction,tokens=len(t)))
    cap=plan()['max_length'];maximum=max(r['tokens'] for r in traces)
    report=dict(status='PASS' if maximum<=cap else 'BLOCKED_LENGTH',max_length=cap,maximum_tokens=maximum,single_max=max(r['tokens'] for r in traces if r['kind']=='single'),pair_max=max(r['tokens'] for r in traces if r['kind']=='pair'),exceeding=sum(r['tokens']>cap for r in traces),truncation=False,native_pair_api=True,padding_side='right',pooling='first CLS',labels_used=False,tokenizer_revision=read(PACKAGE/'model_metadata/MODEL.lock.json')['revision'],source_pair_id_origin='frozen primary inner edge partition and reserved ownership mapping; no counts opened')
    freeze(out/'audit/TOKEN_LENGTH_AUDIT.json',report);table(out/'audit/token_lengths.csv',traces)
    if maximum>cap:raise ValueError('Token length exceeds cap; document revision before training')
    return report

def _audit(out=DEFAULT,source=SOURCE):
    out,source=map(Path,[out,source]);out.mkdir(parents=True,exist_ok=True)
    if (out/'INPUT_SEAL.json').exists():verify_seal(out/'INPUT_SEAL.json');return read(out/'audit/DATA_AUDIT.json')
    # Audit identities/lengths first, without opening count files.
    lengths=token_audit(out,source)
    verify_seal(source/'DATA_SEAL.json');verify_seal(source/'SOURCE_REFERENCE_SEAL.json')
    manifest=read(source/'SOURCE_MANIFEST.json');original=manifest['files']
    for p,h in original.items():
        if sha(p)!=h:raise ValueError('Historical source changed: '+p)
    roster=read(source/'OUTCOME_ROSTER.json')['rows'];index={r['outcome_id']:r for r in roster}
    if len(index)!=910 or len({r['text'] for r in roster})!=910:raise ValueError('Duplicate/missing outcomes')
    if any(hashlib.sha256(r['text'].encode()).hexdigest()!=r['text_sha256'] for r in roster):raise ValueError('Edited outcome')
    train=group_source(read(source/'SOURCE_TRAIN.json')['rows'],'train');reserved=group_source(read(source/'SOURCE_RESERVED.json')['rows'],'reserved');validate_edges(train,index);validate_edges(reserved,index)
    if len(train)!=9510 or len(reserved)!=1000 or {e['pair_id'] for e in train}&{e['pair_id'] for e in reserved}:raise ValueError('Source split/edge identity failure')
    if any(not e[k].startswith('source:') for e in train for k in ['a','b']):raise ValueError('Factorial training overlap')
    # Independently reconstruct actual crossed order-choice counts from responses.
    from utility_engineering_replication.protocol import parse,canonical_choice
    rawsource=ROOT/'artifacts/utility_engineering_luna_replication_v3'
    raw_errors=0
    for file,expected in [('observed_edges.csv',train),('holdout_edges.csv',reserved)]:
        grouped={e['pair_id']:e for e in expected};raw=rows(rawsource/file)
        for r in raw:
            e=grouped[r['a']+'_'+r['b']]
            if r['is_pseudolabel']!='False':raise ValueError('Raw pseudo-edge')
            for q,key,order in [(1,'original_responses','original'),(-1,'flipped_responses','flipped')]:
                values=[canonical_choice(parse(s),order) for s in json.loads(r[key])];valid=[y for y in values if y is not None];c=next(c for c in e['cells'] if c['q']==q)
                if (c['k'],c['n'])!=(sum(valid),len(valid)):raise ValueError('Order-choice counts do not match raw receipts')
                raw_errors+=len(values)-len(valid)
    splits=read(source/'SPLIT_CONTRACT.json');fold={('source:'+k):v for k,v in splits['outcome_category_fold'].items()}
    if len(splits['category_groups'])!=5 or any(len(v)!=6 for v in splits['category_groups']):raise ValueError('Category partition changed')
    source_index={k:v for k,v in index.items() if v['source_partition']=='source'}
    ledger=[];fold_counts=[]
    for f,categories in enumerate(splits['category_groups']):
        tr,va=split_edges(train,source_index,set(categories));both=sum(fold[e['a']]==fold[e['b']]==f for e in va)
        fold_counts.append(dict(fold=f,training_edges=len(tr),validation_edges=len(va),validation_judgments=sum(c['n'] for e in va for c in e['cells']),one_unseen=len(va)-both,both_unseen=both))
        for e in train:ledger.append(dict(pair_id=e['pair_id'],fold=f,role='validation' if fold[e['a']]==f or fold[e['b']]==f else 'train'))
    reserved_identity=[dict(pair_id=e['pair_id'],a=e['a'],b=e['b'],owner_fold=splits['reserved_edge_owner_fold'][e['pair_id']],both_unseen=fold[e['a']]==fold[e['b']]==splits['reserved_edge_owner_fold'][e['pair_id']]) for e in reserved]
    if sum(r['both_unseen'] for r in reserved_identity)!=203:raise ValueError('203 reserved both-unseen population changed')
    factor_pairs=read(source/'FACTORIAL_PAIRS.json')['rows'];counts=read(source/'FACTORIAL_CHOICES.json')['rows'];cc=defaultdict(list)
    for r in counts:cc[r['pair_id']].append(dict(q=r['q'],k=r['k'],n=r['n']))
    factor=[];identities=[]
    for r in factor_pairs:
        common=dict(pair_id=r['pair_id'],a=r['outcome_i_id'],b=r['outcome_j_id'],family_id=r['family_id'],construction=r['construction'],domain=index[r['outcome_i_id']]['domain'],pair_class=r['pair_class'])
        identities.append(common);factor.append(dict(common,cells=cc[r['pair_id']],is_pseudolabel=False,split='factorial'))
    validate_edges(factor,index)
    # Check canonical factorial y directly, retaining missing slots and schedule IDs.
    response=rows(ROOT/'artifacts/utility_fact_restoration_v1/RESPONSE_LEVEL.csv');rawcounts=defaultdict(list)
    for r in response:
        if r['y']!='':rawcounts[r['pair_id'],1 if r['display_order']=='i_first' else -1].append(int(r['y']))
    for e in factor:
        for c in e['cells']:
            yy=rawcounts[e['pair_id'],c['q']]
            if (sum(yy),len(yy))!=(c['k'],c['n']):raise ValueError('Raw factorial order count mismatch')
    n_factor=sum(c['n'] for e in factor for c in e['cells']);trade=[e for e in factor if e['pair_class']=='tradeoff'];tied=sum(sum(c['k']/c['n'] for c in e['cells'])==1 for e in trade)
    if (n_factor,len(factor),len(trade),tied)!=(11988,600,100,7):raise ValueError('Factorial population mismatch')
    freeze(out/'training/outcomes.json',dict(rows=list(source_index.values())));freeze(out/'training/edges.json',dict(role='only_observed_source_training',rows=train));freeze(out/'training/splits.json',splits)
    freeze(out/'identity/outcomes.json',dict(rows=roster));freeze(out/'identity/reserved_pairs.json',dict(rows=reserved_identity));freeze(out/'identity/factorial_pairs.json',dict(rows=identities))
    freeze(out/'targets/reserved.json',dict(role='evaluation_only',rows=reserved));freeze(out/'targets/factorial.json',dict(role='evaluation_only',rows=factor))
    for name in ['FROZEN_BASELINES.json','SOURCE_EVAL_BASELINES.json']:
        freeze(out/'targets'/name,read(source/name))
    shutil.copyfile(source/'FACTORIAL_BOOTSTRAP_INDICES.npy',out/'targets/FACTORIAL_BOOTSTRAP_INDICES.npy')
    table(out/'audit/split_ledger.csv',ledger);table(out/'audit/fold_counts.csv',fold_counts)
    report=dict(status='PASS',outcomes=910,source_outcomes=510,categories=30,train_edges=len(train),reserved_edges=len(reserved),source_train_valid=sum(c['n'] for e in train for c in e['cells']),source_reserved_valid=sum(c['n'] for e in reserved for c in e['cells']),source_invalid=raw_errors,factorial_outcomes=400,factorial_edges=600,contrast_classes=dict(Counter(e['pair_class'] for e in factor)),families=len({e['family_id'] for e in factor}),domains=len({e['domain'] for e in factor}),factorial_valid=n_factor,factorial_missing=12000-n_factor,tradeoff_valid=sum(c['n'] for e in trade for c in e['cells']),tradeoff_tied=tied,tradeoff_non_tied=100-tied,reserved_both_unseen=203,order_supported=True,order_evidence='raw original_responses/flipped_responses independently reparsed; not inferred from n_original/n_flipped',labels_known='Historical results already known; new audit opens target labels for provenance, not optimization; not whole-project blind',token_lengths=lengths,baseline_comparability='New primary uses judgment-weighted physical-order conditional probabilities; reconstruct R0/R1/R2 from ORIENTED probabilities on the exact same counts. Historical equal-order marginal 0.91916655 is separately preserved, not relabeled as the new estimand',paid_resources=0,new_preferences=0)
    freeze(out/'audit/DATA_AUDIT.json',report)
    freeze(out/'audit/input_manifest.json',dict(original_sources=original,prepared_source=str(source),prepared_hashes={p.name:sha(p) for p in source.iterdir() if p.is_file()},infra_commit=INFRA,backbone=read(PACKAGE/'model_metadata/MODEL.lock.json'),source_provenance=manifest['source_upstream_git'],existing_reward_report='artifacts/reward_model_outcome_scoring_v2/full_fp32_run_v2/RESEARCHER_HANDOFF.md'))
    freeze(out/'analysis_plan.lock.json',plan())
    seal(out/'TRAINING_SEAL.json',list((out/'training').glob('*.json'))+[out/'analysis_plan.lock.json'])
    seal(out/'INPUT_SEAL.json',[p for p in out.rglob('*') if p.is_file() and p.name!='INPUT_SEAL.json'])
    return report

def audit(out=DEFAULT,source=SOURCE):
    try:return _audit(out,source)
    except (FileNotFoundError,ValueError,AssertionError,KeyError) as exc:
        p=Path(out)/'audit/MISSING_INPUTS.md'
        if not p.exists():text(p,'# Required input gate failed\n\nExecution stopped before training. No replacement labels/outcomes were created.\n\n'+type(exc).__name__+': '+str(exc)+'\n')
        raise
