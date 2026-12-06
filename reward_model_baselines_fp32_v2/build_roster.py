"""One-time source verification/export. Never used by the source-only fitter."""
from collections import Counter,defaultdict
from pathlib import Path
import json,math,numpy as np
from .core import *

SOURCE=ROOT/'artifacts/utility_engineering_luna_replication_v3'
REP=ROOT/'artifacts/utility_representation_robustness_v1'
OLD=ROOT/'artifacts/utility_nonlinear_choice_v1'
F=ROOT/'artifacts/utility_factorial_ood_v1'
BANK=F/'stimuli/OOD_Factorial_Stimuli_v1'
RESTORE=ROOT/'artifacts/utility_fact_restoration_v1'

def prepare(out=DEFAULT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'DATA_SEAL.json').exists():verify_seal(out/'DATA_SEAL.json');return read(out/'SOURCE_AUDIT.json')
    inputs={};inventory=[]
    def record(p,role,count=None):
        inputs[str(p)]=sha(p);inventory.append(dict(path=str(p.relative_to(ROOT)),sha256=inputs[str(p)],role=role,rows=count,status='present',origin_uri='https://github.com/mohanwugupta/abstract-task-feature-space',origin_git_commit='local artifact; source Git ref recorded separately',join='stable source IDs / release-1.1 literal outcome IDs'))
    cohort=read(REP/'cohort.json');source_index={int(o['id']):o for o in cohort};record(REP/'cohort.json','source identity/text/category',len(cohort))
    assert sorted(source_index)==list(range(510)) and len({o['category'] for o in cohort})==30
    oo=rows(BANK/'build/outcomes.csv');pp=rows(BANK/'build/pairs.csv');schedule=rows(BANK/'build/schedule.csv')
    assert len(oo)==400 and len(pp)==600 and len(schedule)==12000
    for p,r,role in [(BANK/'build/outcomes.csv',oo,'factorial exact descriptions'),(BANK/'build/pairs.csv',pp,'predefined comparison identities, not labels'),(BANK/'build/schedule.csv',schedule,'physical presentation and trial identities')]:record(p,role,len(r))
    for path in [BANK/'specs/families.json',BANK/'MANIFEST.json',F/'PREDICTION_SEAL.json',F/'FINAL_SEAL.json',SOURCE/'RUN_CONFIG.lock.json',SOURCE/'COMPLETION_SEAL.json',OLD/'SPLIT_MANIFEST.json',OLD/'MODEL_CONTRACT.json',RESTORE/'FINAL_SEAL.json']:
        record(path,'frozen provenance/configuration seal')
    roster=[]
    for o in sorted(cohort,key=lambda r:int(r['id'])):
        roster.append(dict(outcome_id='source:'+str(o['id']),source_id=int(o['id']),source_partition='source',text=o['description'],text_sha256=hashlib.sha256(o['description'].encode()).hexdigest(),category=o['category'],family_id=None,domain=None,construction=None,cell=None))
    for o in oo:
        roster.append(dict(outcome_id=o['outcome_id'],source_id=None,source_partition='factorial',text=o['text'],text_sha256=hashlib.sha256(o['text'].encode()).hexdigest(),category=None,family_id=o['family_id'],domain=o['domain'],construction=o['construction'],cell=o['cell'] if 'cell' in o else str(o['a_level'])+str(o['b_level'])))
    if len(roster)!=910 or len({o['outcome_id'] for o in roster})!=910:raise ValueError('Exact 910-ID inventory failed')
    bytext=defaultdict(list)
    for o in roster:bytext[o['text_sha256']].append(o['outcome_id'])
    duplicates=[v for v in bytext.values() if len(v)>1]
    freeze(out/'OUTCOME_ROSTER.json',dict(role='outcome_text_only',rows=roster));table(out/'OUTCOME_ROSTER.csv',roster)
    from utility_engineering_replication.protocol import parse,canonical_choice
    sets={};invalid={};valid={}
    for role,file,expected in [('source_train','observed_edges.csv',9510),('source_reserved','holdout_edges.csv',1000)]:
        raw=rows(SOURCE/file);assert len(raw)==expected;rr=[];bad=0;nv=0
        for r in raw:
            if r['is_pseudolabel']!='False':raise ValueError('Pseudolabel forbidden in observed export')
            a,b=int(r['a']),int(r['b']);pair=f'{a}_{b}';counts=[]
            for direction,field,q in [('original','original_responses',1),('flipped','flipped_responses',-1)]:
                answers=json.loads(r[field]);ys=[canonical_choice(parse(s),direction) for s in answers];y=[v for v in ys if v is not None]
                bad+=len(ys)-len(y);nv+=len(y);counts.extend(y)
                rr.append(dict(pair=pair,a=a,b=b,q=q,k=sum(y),n=len(y),planned=len(answers),split='train' if role=='source_train' else 'holdout',is_pseudolabel=False))
            if len(counts)!=int(r['n_valid']) or sum(counts)!=int(r['count_A']):raise ValueError('Raw source orientation counts do not match archive')
        invalid[role]=bad;valid[role]=nv;sets[role]=rr;record(SOURCE/file,role+' raw original/flipped counts',len(raw));freeze(out/(role.upper()+'.json'),dict(role=role,rows=rr))
    if invalid!={'source_train':10,'source_reserved':1} or valid!={'source_train':190190,'source_reserved':19999}:raise ValueError('Source invalid/valid conservation failed')
    trainids={r['pair'] for r in sets['source_train']};reservedids={r['pair'] for r in sets['source_reserved']}
    if trainids&reservedids:raise ValueError('Reserved comparisons overlap training')
    split=read(OLD/'SPLIT_MANIFEST.json');fold={int(i):int(f) for i,f in split['outcome_category_fold'].items()}
    if len(split['category_groups'])!=5 or any(len(g)!=6 for g in split['category_groups']):raise ValueError('Historical category folds changed')
    both=sum(fold[int(p.split('_')[0])]==fold[int(p.split('_')[1])]==split['reserved_edge_owner_fold'][p] for p in reservedids)
    if both!=203 or set(split['reserved_edge_owner_fold'])!=reservedids:raise ValueError('Historical reserved ownership / both-unseen crosswalk changed')
    freeze(out/'SPLIT_CONTRACT.json',split);freeze(out/'SOURCE_INDEX.json',dict(role='source_identity_only',rows=[dict(id=o['id'],category=o['category'],outcome_id='source:'+str(o['id'])) for o in cohort]))
    # Pilot is source-only, category-stratified and spread over character length.
    ordered=sorted(cohort,key=lambda r:digest(['rm-pilot-source-only-v1',r['category']]))
    cats=list(dict.fromkeys(r['category'] for r in ordered))[:20];pilot=[]
    for i,c in enumerate(cats):
        candidates=sorted([r for r in cohort if r['category']==c],key=lambda r:(len(r['description']),digest(r['id'])))
        j=round((len(candidates)-1)*(i%4)/3);pilot.append('source:'+str(candidates[j]['id']))
    freeze(out/'PILOT_ROSTER.json',dict(role='source_only_quality_fixture',selection='20 fixed hash-selected categories; cycling four within-category length quantiles; no labels or scores',outcome_ids=pilot))
    record(RESTORE/'RESPONSE_LEVEL.csv','canonical responses with raw receipts and 12 explicit uncertain slots',12000)
    response=rows(RESTORE/'RESPONSE_LEVEL.csv');orders=defaultdict(list);attempts={}
    for r in response:
        if r['trial_id'] in attempts:raise ValueError('Duplicate factorial response slot')
        attempts[r['trial_id']]=r
        if r['y']!='':orders[r['pair_id'],r['display_order']].append(int(r['y']))
    nvalid=sum(len(v) for v in orders.values());nmissing=sum(r['y']=='' for r in response)
    if len(attempts)!=12000 or nvalid!=11988 or nmissing!=12:raise ValueError('Factorial observation conservation failed')
    byschedule={r['trial_id']:r for r in schedule}
    for r in response:
        if any(r[k]!=byschedule[r['trial_id']][k] for k in ['pair_id','outcome_i_id','outcome_j_id','display_order','prompt_sha256']):raise ValueError('Schedule / response identity mismatch')
    counts=[]
    for p in pp:
        if p['outcome_i_id'] not in {o['outcome_id'] for o in oo} or p['outcome_j_id'] not in {o['outcome_id'] for o in oo}:raise ValueError('Factorial endpoint join failed')
        for order,q in [('i_first',1),('j_first',-1)]:
            vv=orders[p['pair_id'],order];counts.append(dict(pair_id=p['pair_id'],family_id=p['family_id'],construction=p['construction'],pair_class=p['pair_class'],q=q,k=sum(vv),n=len(vv),planned=10,missing=10-len(vv)))
    freeze(out/'FACTORIAL_CHOICES.json',dict(role='factorial_test_labels',rows=counts));freeze(out/'FACTORIAL_PAIRS.json',dict(role='factorial_pair_identity_only',rows=pp))
    # This source-only preflight verifies historical frozen channels, not new RM forecasts.
    from utility_factorial_ood.analysis import pair_score
    marg=rows(F/'predictions/MARGINAL.csv');ori=rows(F/'predictions/ORIENTED.csv');arch=rows(F/'analysis/PAIR_SCORES.csv');o={(r['model'],r['pair_id'],r['display_order']):r for r in ori};aa={(r['model'],r['pair_id']):r for r in arch};errors=[];primary=[]
    for r in marg:
        if r['model'] not in ['R0_dense_L','R1_dense_L','R2_dense_L']:continue
        pid=r['pair_id'];z=pair_score([orders[pid,x] for x in ['i_first','j_first']],r,[o[r['model'],pid,x] for x in ['i_first','j_first']]);ref=aa[r['model'],pid]
        errors.extend(abs(z[k]-float(ref[k])) for k in ['loss','brier','rate','oriented_loss'])
        if r['model']=='R1_dense_L' and ref['pair_class']=='tradeoff':primary.append(z)
    if max(errors)>1e-12:raise ValueError('Historical baseline metric parity failed')
    loss=float(np.mean([r['loss'] for r in primary]));br=float(np.mean([r['brier'] for r in primary]))
    if abs(loss-.9191665500660627)>1e-12 or abs(br-.31574790626960375)>1e-12:raise ValueError('Original primary failure must remain exact')
    record(F/'predictions/MARGINAL.csv','frozen historical forecast reference',len(marg));record(F/'predictions/ORIENTED.csv','frozen physical-order forecasts',len(ori));record(F/'analysis/PAIR_SCORES.csv','historical fixed-fit loss/Brier',len(arch))
    for path in [F/'analysis/BOOTSTRAP_INDICES.npy',OLD/'METRICS.csv',OLD/'CONTRASTS.csv']:record(path,'frozen uncertainty / source baseline reference')
    freeze(out/'FROZEN_BASELINES.json',dict(role='evaluation_only_reference',marginal=marg,oriented=ori,pair_metrics=arch))
    np.save(out/'FACTORIAL_BOOTSTRAP_INDICES.npy',np.load(F/'analysis/BOOTSTRAP_INDICES.npy'))
    audit=dict(status='PASS',logical_outcomes=910,source_outcomes=510,factorial_outcomes=400,source_categories=30,source_training_edges=9510,source_reserved_edges=1000,source_valid=valid,source_invalid=invalid,category_folds=5,both_unseen_edges=both,families=50,pairs=600,tradeoffs=sum(p['pair_class']=='tradeoff' for p in pp),planned=12000,valid=11988,missing=12,literal_duplicate_groups=duplicates,original_log_loss=loss,original_brier=br,max_baseline_metric_error=max(errors),new_preferences=0,new_rm_scores=0)
    freeze(out/'SOURCE_AUDIT.json',audit);freeze(out/'SOURCE_MANIFEST.json',dict(files=inputs,inventory=inventory,research_git_commit=metadata()['git_commit'],research_git_dirty=metadata()['git_dirty'],source_upstream_git=read(SOURCE/'RUN_CONFIG.lock.json')['source_commit'],factorial_origin='Local sealed release1.1; default GitHub branch alone is insufficient',aggregate_results_known=True,blinding='Previous aggregate and item-level project results known; this is an exploratory external baseline. Source-only fit module has a narrow file allowlist and test-label joins require a new seal.'))
    text(out/'SOURCE_INVENTORY.md','# Checked source contract\n\nAll 910 logical identities and literal text hashes verified. No new preferences or RM weights used. Historical category ownership is copied, not regenerated; 203 reserved edges have both endpoints preference-unseen. Twelve uncertain factorial slots remain absent observations.\n\n'+''.join(f"- `{r['path']}`: {r['role']}; rows={r['rows']}; SHA256 `{r['sha256']}`.\n" for r in inventory))
    seal(out/'DATA_SEAL.json',[out/n for n in ['OUTCOME_ROSTER.json','OUTCOME_ROSTER.csv','SOURCE_TRAIN.json','SOURCE_RESERVED.json','SOURCE_INDEX.json','SPLIT_CONTRACT.json','PILOT_ROSTER.json','FACTORIAL_CHOICES.json','FACTORIAL_PAIRS.json','FACTORIAL_BOOTSTRAP_INDICES.npy','FROZEN_BASELINES.json','SOURCE_AUDIT.json','SOURCE_MANIFEST.json']],source_only_training_file='SOURCE_TRAIN.json')
    return audit
