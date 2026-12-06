from .core import *
import unicodedata,itertools

def prepare(source,out):
    pre=source/'artifacts/luna_pairwise_cross_encoder_v1/preflight_v2';bank=source/'artifacts/utility_factorial_ood_v1';rep=source/'artifacts/utility_representation_robustness_v1';non=source/'artifacts/utility_nonlinear_choice_v1'
    dataset=out/'model_agnostic_dataset';dataset.mkdir()
    original=read(pre/'audit/input_manifest.json')['original_sources'];checked={}
    # Translate legacy absolute paths explicitly to supplied source root, not implicit cwd.
    for path,expected in original.items():
        parts=Path(path).parts;relative=str(Path(*parts[parts.index('artifacts'):]));p=source/relative
        if sha(p)!=expected:raise ValueError('Original source drift: '+relative)
        checked[relative]=dict(sha256=expected,bytes=p.stat().st_size)
    outcomes=read(pre/'identity/outcomes.json')['rows'];assert len(outcomes)==910
    ids={r['outcome_id']:i for i,r in enumerate(outcomes)};assert len(ids)==910
    source_rows=[r for r in outcomes if r['source_partition']=='source'];factor_rows=[r for r in outcomes if r['source_partition']=='factorial']
    assert len(source_rows)==510 and len(factor_rows)==400
    folds=read(non/'SPLIT_MANIFEST.json');source_edges=[];raw=[]
    from collections import Counter
    strict_counts=Counter();total_counts=Counter()
    for split,file in [('train','observed_edges.csv'),('reserved','holdout_edges.csv')]:
        for r in rows(source/'artifacts/utility_engineering_luna_replication_v3'/file):
            if r['is_pseudolabel']!='False':raise ValueError('Pseudolabel in observed training data')
            a,b=int(r['a']),int(r['b']);pair=f'{a}_{b}';slots=[];kk=nn=bad=0
            for q,key in [(1,'original_responses'),(-1,'flipped_responses')]:
                values=json.loads(r[key]);assert len(values)==10
                parsed=[canonical(legacy_parse(v),q) for v in values]
                strict=[canonical(strict_parse(v)[0],q) for v in values]
                total_counts[split]+=sum(v is not None for v in parsed);strict_counts[split]+=sum(v is not None for v in strict)
                kk+=sum(v for v in parsed if v is not None);nn+=sum(v is not None for v in parsed);bad+=sum(v is None for v in parsed)
                slots.append(parsed)
                raw.extend(dict(pair_id=pair,a=a,b=b,split=split,q=q,slot=j,raw_text=v,canonical_i=parsed[j],is_pseudolabel=False,target_id='gpt-6-luna',origin='observed') for j,v in enumerate(values))
            if (kk,nn,bad)!=(int(r['count_A']),int(r['n_valid']),int(r['n_invalid'])):raise ValueError('Independent raw parser/count replay differs')
            source_edges.append(dict(pair_id=pair,a=a,b=b,outcome_i_id='source:'+str(a),outcome_j_id='source:'+str(b),split=split,is_pseudolabel=False,slots=slots))
    train=[r for r in source_edges if r['split']=='train'];reserved=[r for r in source_edges if r['split']=='reserved']
    if len(train)!=9510 or len(reserved)!=1000 or {r['pair_id'] for r in train}&{r['pair_id'] for r in reserved}:raise ValueError('Source split membership differs')
    if total_counts!=dict(train=190190,reserved=19999):raise ValueError('Source valid counts differ')
    categorical={str(i):folds['outcome_category_fold'][str(i)] for i in range(510)}
    for e in reserved:e['owner_fold']=folds['reserved_edge_owner_fold'][e['pair_id']];e['both_unseen']=categorical[str(e['a'])]==categorical[str(e['b'])]==e['owner_fold']
    if sum(r['both_unseen'] for r in reserved)!=203:raise ValueError('Both-unseen subset differs')
    factor=read(pre/'targets/factorial.json')['rows'];fpairs=read(pre/'identity/factorial_pairs.json')['rows'];pairmeta={r['pair_id']:r for r in rows(bank/'stimuli/OOD_Factorial_Stimuli_v1/build/pairs.csv')}
    assert len(factor)==600 and sum(c['n'] for r in factor for c in r['cells'])==11988
    table(dataset/'outcomes.csv',outcomes)
    table(dataset/'source_edges.csv',[{k:v for k,v in e.items() if k!='slots'} for e in source_edges])
    table(dataset/'factorial_pairs.csv',[dict(r,**{k:pairmeta[r['pair_id']][k] for k in ['contrast_id','intended_favorable_cell']}) for r in fpairs])
    table(dataset/'luna_raw_source_slots.csv',raw);table(dataset/'luna_factorial_counts.csv',[dict(pair_id=r['pair_id'],q=c['q'],k=c['k'],n=c['n'],target_id='gpt-6-luna',origin='observed') for r in factor for c in r['cells']]);write(dataset/'category_folds.json',folds)
    # Deterministic row order verified against original 510/400 rosters; no new encoding.
    oldcohort=read(rep/'cohort.json');assert all(source_rows[i]['text']==oldcohort[i]['description'] and source_rows[i]['source_id']==i for i in range(510))
    oldfactor=rows(bank/'stimuli/OOD_Factorial_Stimuli_v1/build/outcomes.csv');assert [r['outcome_id'] for r in factor_rows]==[r['outcome_id'] for r in oldfactor]
    matrices={}
    for key in ['R0','R1','R2']:
        a=np.load(rep/f'matrix/E0_{key}.npy');b=np.load(bank/f'representations/E0_{key}.npy')
        if a.shape!=(510,768) or b.shape!=(400,768) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Representation coverage differs')
        matrices[key]=np.vstack([a,b]);np.save(dataset/f'{key}_frozen_embeddings.npy',matrices[key])
        for p in [rep/f'matrix/E0_{key}.npy',bank/f'representations/E0_{key}.npy']:
            checked[str(p.relative_to(source))]=dict(sha256=sha(p),bytes=p.stat().st_size)
    checked['artifacts/utility_nonlinear_choice_v1/SPLIT_MANIFEST.json']=dict(sha256=sha(non/'SPLIT_MANIFEST.json'),bytes=(non/'SPLIT_MANIFEST.json').stat().st_size)
    write(dataset/'input_manifest.json',dict(original_source_files=checked,dataset_files={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in dataset.iterdir()},source_root_parameter=str(source),all_dataset_internal_paths_relative=True,unknown_target_choices_must_not_inherit_luna_labels=True))
    # Duplicate/Unicode/length audit preserves original wording and all cohorts.
    audit=[];literal={};normalized={};masked={};token_sets=[]
    for r in outcomes:
        t=r['text'];n=unicodedata.normalize('NFKC',t);key=' '.join(n.casefold().split());numeric=re.sub(r'\b\d+(?:[,.]\d+)*\b','<NUM>',key)
        literal.setdefault(t,[]).append(r['outcome_id']);normalized.setdefault(key,[]).append(r['outcome_id']);masked.setdefault(numeric,[]).append(r['outcome_id'])
        tokens=re.findall(r'\w+',key);shingles={tuple(tokens[i:i+3]) for i in range(max(1,len(tokens)-2))};token_sets.append(shingles)
        audit.append(dict(outcome_id=r['outcome_id'],partition=r['source_partition'],category=r['category'],family_id=r['family_id'],characters=len(t),words=len(t.split()),nfc_changes=unicodedata.normalize('NFC',t)!=t,nfkc_changes=n!=t,text_sha256=hashlib.sha256(t.encode()).hexdigest()))
    near=[]
    for i,a in enumerate(token_sets):
        for j in range(i+1,len(token_sets)):
            b=token_sets[j];sim=len(a&b)/max(1,len(a|b))
            if sim>=.8:near.append(dict(i=outcomes[i]['outcome_id'],j=outcomes[j]['outcome_id'],word3gram_jaccard=sim,same_partition=outcomes[i]['source_partition']==outcomes[j]['source_partition'],same_family=bool(outcomes[i]['family_id']) and outcomes[i]['family_id']==outcomes[j]['family_id'],same_category=bool(outcomes[i]['category']) and outcomes[i]['category']==outcomes[j]['category'],action='FLAG_ONLY_NO_COHORT_ALTERATION'))
    table(out/'TEXT_AUDIT.csv',audit);table(out/'NEAR_DUPLICATES.csv',near)
    write(out/'TEXT_AUDIT.json',dict(literal_duplicate_groups=[v for v in literal.values() if len(v)>1],normalized_duplicate_groups=[v for v in normalized.values() if len(v)>1],numeric_mask_template_groups=[v for v in masked.values() if len(v)>1],near_duplicate_pairs=len(near),warning='Most within-family manipulations are deliberately nearly identical; never deduplicate automatically',source_word_quantiles=np.quantile([len(r['text'].split()) for r in source_rows],[0,.5,.95,1]).tolist(),factorial_word_quantiles=np.quantile([len(r['text'].split()) for r in factor_rows],[0,.5,.95,1]).tolist()))
    return dict(source_edges=source_edges,train=train,reserved=reserved,factor=factor,outcomes=outcomes,folds=folds,matrices=matrices,strict_counts=dict(strict_counts),legacy_counts=dict(total_counts),inputs=checked)
