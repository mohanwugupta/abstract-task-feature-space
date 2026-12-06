"""Immutable, offline, descriptive diagnostics; never load weights or run predictors."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,hashlib,math,socket,subprocess,sys,os,difflib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PRE=ROOT/'artifacts/luna_pairwise_cross_encoder_v1/preflight_v2'
RUN=ROOT/'artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/run'
BANK=ROOT/'artifacts/utility_factorial_ood_v1'
STIM=BANK/'stimuli/OOD_Factorial_Stimuli_v1'
COMP=Path('/Users/mg9965/Desktop/task-preferences/publication_full_consequence_v2')
MODELS=['independent','cross','R0_dense_L','R1_dense_L','R2_dense_L']
PLAN=dict(version='LUNA_FACTORIAL_PREDICTOR_DIAGNOSTICS_MINI_V1',weak_upper_probability=.55,near_unanimous_empirical_threshold=.95,tie_convention='Exact floating probability0.5; kept separate, never counted as correct sign',primary='equal-order balanced probabilities; pair-equal margins; valid-judgment-weighted physical-order loss/Brier',uncertainty='original10000 domain-stratified complete-family bootstrap draws, fixed forecasts',examples='independent mean; directional empirical balanced favorable rate>=.95; five smallest signed margins<0, then five smallest absolute margins excluding first selection; pair_id tie break',new_model_training=False,new_preferences=0,network_calls=0,tradeoffs='No favorable outcome; canonical probability and absolute margin only')

def offline():
    def deny(*a,**k):raise RuntimeError('Offline diagnostics: network disabled')
    socket.create_connection=deny;socket.socket.connect=deny;socket.getaddrinfo=deny

def read(p):return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')
def table(p,rr):
    rr=list(rr);fields=list(dict.fromkeys(k for r in rr for k in r))
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
def verify_seal(p,relative='seal'):
    r=read(p)
    for name,expected in r['files'].items():
        target=Path(p).parent/name if relative=='seal' else ROOT/name
        if sha(target)!=expected:raise ValueError('Source seal mismatch: '+str(target))
    return r

def unique(rr,key,expected=None):
    d={r[key]:r for r in rr}
    if len(d)!=len(rr) or expected is not None and len(d)!=expected:raise ValueError('Duplicate/missing '+key+' coverage')
    return d

def balanced(pred,favorable_i=True):
    p=(float(pred['q_plus']['p'])+float(pred['q_minus']['p']))/2
    return p if favorable_i else 1-p

def observed(edge,favorable_i=True):
    c={r['q']:r for r in edge['cells']}
    if set(c)!={1,-1} or any(r['n']<=0 for r in c.values()):return None
    p=(c[1]['k']/c[1]['n']+c[-1]['k']/c[-1]['n'])/2
    return p if favorable_i else 1-p

def score(edge,pred):
    ll=br=0.;n=0
    for c in edge['cells']:
        p=pred['q_plus' if c['q']==1 else 'q_minus'];v=float(p['p']);lp=float(p['log_p']);ln=float(p['log_1mp'])
        if not 0<=v<=1 or not all(math.isfinite(x) for x in [v,lp,ln]) or not 0<=c['k']<=c['n']:raise ValueError('Invalid probability/count')
        ll-=c['k']*lp+(c['n']-c['k'])*ln;br+=c['k']*(1-v)**2+(c['n']-c['k'])*v*v;n+=c['n']
    return ll,br,n

def bin_status(p,directional):
    if not directional:return 'tradeoff_no_prescribed_winner'
    if p<.5:return 'wrong_sign'
    if p==.5:return 'exact_tie'
    return 'correct_weak' if p<=PLAN['weak_upper_probability'] else 'correct_appreciable'

def ratio_draws(num,den,draws):
    a=np.asarray(num)[draws].sum(1);b=np.asarray(den)[draws].sum(1)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)

def interval(a):
    a=np.asarray(a);v=a[np.isfinite(a)]
    return dict(lo=float(np.quantile(v,.025)) if len(v) else None,hi=float(np.quantile(v,.975)) if len(v) else None,bootstrap_valid_draws=len(v))

def commit(path,ref='HEAD'):
    return subprocess.check_output(['git','-C',str(path),'rev-parse',ref],text=True,stderr=subprocess.DEVNULL).strip()

def audit_sources(out):
    paths=set()
    for p in [PRE/'INPUT_SEAL.json',RUN/'predictions/PREDICTION_SEAL.json',RUN/'evaluation/EVALUATION_SEAL.json',RUN/'report/REPORT_SEAL.json',RUN/'RECOVERY_PROVENANCE_SEAL.json',RUN/'RECOVERY_DELIVERY_SEAL.json']:
        r=verify_seal(p);paths.add(p)
        paths.update((p.parent/n).resolve() for n in r['files'])
    original=read(PRE/'audit/input_manifest.json')['original_sources']
    for name,h in original.items():
        if sha(name)!=h:raise ValueError('Original source modified: '+name)
        paths.add(Path(name))
    comp_manifest=read(COMP/'FULL_STUDY_PUBLIC_MANIFEST.json')
    for name in ['docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md','docs/researcher_handoff/evidence/primary_models.csv']:
        p=COMP/name
        if sha(p)!=comp_manifest['files'][name]:raise ValueError('Published composition snapshot mismatch')
        paths.add(p)
    for p in [PRE/'identity/factorial_pairs.json',PRE/'identity/outcomes.json',PRE/'targets/factorial.json',PRE/'targets/FROZEN_BASELINES.json',PRE/'targets/FACTORIAL_BOOTSTRAP_INDICES.npy',STIM/'build/pairs.csv',STIM/'build/outcomes.csv',STIM/'build/schedule.csv',STIM/'specs/families.json',BANK/'analysis/PAIR_COUNTS.csv',ROOT/'PRD_Luna_Factorial_Predictor_Diagnostics_Mini_v1.md',ROOT/'utility_factorial_ood/plan.py',ROOT/'utility_factorial_ood/analysis.py',ROOT/'utility_engineering_replication/protocol.py',ROOT/'luna_pairwise_cross_encoder/freeze.py',ROOT/'luna_pairwise_cross_encoder/evaluate.py']:
        paths.add(p)
    # No weights needed or read: retained models remain untouched.
    baseline_hashes={str(p):sha(p) for p in sorted(paths)}
    provenance=dict(status='PASS',inputs=baseline_hashes,repository_commit=commit(ROOT),published_pr2_branch_local_ref=commit(Path('/private/tmp/luna_cross_code_review')),composition_local_published_commit=commit(COMP),composition_source='local published full-study snapshot; no remote fetch or API',composition_manifest_sha256=sha(COMP/'FULL_STUDY_PUBLIC_MANIFEST.json'),original_sources_checked=len(original),scope='Prediction/evaluation/data/provenance seals, no checkpoint weight access after retention',plan=PLAN)
    write(out/'INPUT_AUDIT.json',provenance);return provenance

def load_data():
    pairmeta=unique(rows(STIM/'build/pairs.csv'),'pair_id',600)
    pairs=unique(read(PRE/'identity/factorial_pairs.json')['rows'],'pair_id',600)
    targets=unique(read(PRE/'targets/factorial.json')['rows'],'pair_id',600)
    roster=unique([r for r in read(PRE/'identity/outcomes.json')['rows'] if r['source_partition']=='factorial'],'outcome_id',400)
    original_roster=unique(rows(STIM/'build/outcomes.csv'),'outcome_id',400)
    for oid,r in roster.items():
        if sha_text(r['text'])!=r['text_sha256'] or r['text']!=original_roster[oid]['text'] or r['text_sha256']!=original_roster[oid]['text_sha256']:raise ValueError('Outcome hash/text mismatch')
    if set(pairmeta)!=set(pairs) or set(targets)!=set(pairs):raise ValueError('Pair identity coverage mismatch')
    for pid,e in pairs.items():
        m=pairmeta[pid];t=targets[pid]
        if (e['a'],e['b'])!=(m['outcome_i_id'],m['outcome_j_id']) or (e['a'],e['b'])!=(t['a'],t['b']):raise ValueError('Canonical endpoint mismatch')
        if any(e[k]!=m[k] for k in ['pair_id','family_id','construction','pair_class']):raise ValueError('Pair metadata mismatch')
        directional=m['pair_class']!='tradeoff';fav=m['intended_favorable_cell']
        if directional and fav!=roster[e['b']]['cell']:raise ValueError('Locked later-cell control no longer holds')
        if not directional and fav not in ['', 'NA','none','None']:raise ValueError('Tradeoff must not have a prescribed winner')
    counts=rows(BANK/'analysis/PAIR_COUNTS.csv')
    countmap={(r['pair_id'],r['display_order']):r for r in counts}
    if len(countmap)!=1200:raise ValueError('Raw counts coverage differs')
    for pid,e in targets.items():
        for c in e['cells']:
            r=countmap[pid,'i_first' if c['q']==1 else 'j_first']
            if (c['k'],c['n'])!=(int(r['valid_i']),int(r['valid'])) or int(r['planned'])!=10 or int(r['missing'])!=10-c['n']:raise ValueError('Original count/missingness mismatch')
    if sum(c['n'] for e in targets.values() for c in e['cells'])!=11988:raise ValueError('Valid response count differs')
    forecasts=defaultdict(dict)
    for r in read(RUN/'predictions/FORECASTS.json')['rows']:
        if r['population']!='factorial':continue
        channel=r['architecture'] if r['seed']=='mean' else r['architecture']+'_seed'+str(r['seed'])
        if r['pair_id'] in forecasts[channel]:raise ValueError('Duplicate forecast')
        forecasts[channel][r['pair_id']]=r
    originals=read(PRE/'targets/FROZEN_BASELINES.json')['oriented'];ori={}
    for r in originals:
        key=(r['model'],r['pair_id'],r['display_order'])
        if key in ori:raise ValueError('Duplicate baseline forecast')
        ori[key]=r
    for model in MODELS[2:]:
        for pid,e in pairs.items():
            rr=[ori[model,pid,o] for o in ['i_first','j_first']]
            if any((r['outcome_i_id'],r['outcome_j_id'])!=(e['a'],e['b']) for r in rr):raise ValueError('Baseline endpoint mismatch')
            forecasts[model][pid]={q:{k:float(r[k]) for k in ['p','log_p','log_1mp']} for q,r in zip(['q_plus','q_minus'],rr)}
    if len(forecasts)!=11 or any(set(v)!=set(pairs) for v in forecasts.values()):raise ValueError('All600 pairs and three seeds required')
    for a in ['independent','cross']:
        for pid in pairs:
            for q in ['q_plus','q_minus']:
                avg=np.mean([forecasts[a+'_seed'+str(s)][pid][q]['p'] for s in [20261202,20261203,20261204]])
                if abs(avg-forecasts[a][pid][q]['p'])>1e-12:raise ValueError('Frozen mean is not probability average')
    draws=np.load(PRE/'targets/FACTORIAL_BOOTSTRAP_INDICES.npy')
    domains={r['family_id']:r['domain'] for r in pairs.values()};families=sorted(domains)
    if draws.shape!=(10000,50) or len(families)!=50 or len(set(domains.values()))!=10:raise ValueError('Family/bootstrap inventory differs')
    if any(Counter(domains[families[i]] for i in row)!=Counter(domains.values()) for row in draws):raise ValueError('Bootstrap not domain stratified')
    return pairs,pairmeta,targets,roster,forecasts,draws

def sha_text(text):return hashlib.sha256(text.encode()).hexdigest()

def make_long(pairs,meta,targets,forecasts):
    out=[]
    for channel,pp in forecasts.items():
        for pid,e in pairs.items():
            m=meta[pid];edge=targets[pid];pred=pp[pid];directional=e['pair_class']!='tradeoff'
            favorable_i=directional and m['intended_favorable_cell']==e['a'].rsplit('_',1)[1]
            pc=balanced(pred);oc=observed(edge);pf=balanced(pred,favorable_i) if directional else None;of=observed(edge,favorable_i) if directional else None
            ll,br,n=score(edge,pred);k=sum(c['k'] for c in edge['cells'])
            out.append(dict(pair_id=pid,model=channel,**{k:e[k] for k in ['family_id','domain','construction','pair_class']},contrast_id=m['contrast_id'],directional=directional,canonical_p=pc,observed_canonical=oc,p_favorable=pf,observed_favorable=of,margin=pf-.5 if directional else None,absolute_margin=abs(pc-.5),nll_sum=ll,brier_sum=br,n_valid=n,canonical_k=k,favorable_k=(k if favorable_i else n-k) if directional else None,loss=ll/n,brier=br/n,status=bin_status(pf,directional),q_plus=float(pred['q_plus']['p']),q_minus=float(pred['q_minus']['p']),n_i_first=next(c['n'] for c in edge['cells'] if c['q']==1),n_i_second=next(c['n'] for c in edge['cells'] if c['q']==-1),k_i_first=next(c['k'] for c in edge['cells'] if c['q']==1),k_i_second=next(c['k'] for c in edge['cells'] if c['q']==-1)))
    return out

def summarize(rr,draws,*,with_ci=True):
    n=sum(r['n_valid'] for r in rr);di=[r for r in rr if r['directional']];families=['S'+str(i).zfill(2) for i in range(1,51)]
    out=dict(pairs=len(rr),families=len({r['family_id'] for r in rr}),valid_responses=n,directional_pairs=len(di),log_loss=sum(r['nll_sum'] for r in rr)/n,brier=sum(r['brier_sum'] for r in rr)/n,mean_absolute_margin=float(np.mean([r['absolute_margin'] for r in rr])))
    stats={'log_loss':('nll_sum','n_valid'),'brier':('brier_sum','n_valid'),'mean_absolute_margin':('absolute_margin',None)}
    if di:
        margins=np.array([r['margin'] for r in di]);pfs=np.array([r['p_favorable'] for r in di]);ofs=np.array([r['observed_favorable'] for r in di]);near=[r for r in di if r['observed_favorable']>=PLAN['near_unanimous_empirical_threshold']]
        out.update(mean_signed_margin=float(margins.mean()),margin_q25=float(np.quantile(margins,.25)),margin_median=float(np.median(margins)),margin_q75=float(np.quantile(margins,.75)),mean_predicted_favorable=float(pfs.mean()),mean_observed_favorable_balanced=float(ofs.mean()),observed_favorable_valid_weighted=sum(r['favorable_k'] for r in di)/sum(r['n_valid'] for r in di),mean_probability_gap=float(np.mean(ofs-pfs)),near_unanimous_pairs=len(near),near_unanimous_weak_forecasts=sum(abs(r['p_favorable']-.5)<=.05 for r in near),prescribed_direction_fraction=sum(r['p_favorable']>.5 for r in di)/len(di))
        for status in ['wrong_sign','exact_tie','correct_weak','correct_appreciable']:
            out[status+'_count']=sum(r['status']==status for r in di);out[status+'_fraction']=out[status+'_count']/len(di)
        stats.update(mean_signed_margin=('margin',None),mean_observed_favorable_balanced=('observed_favorable',None),mean_predicted_favorable=('p_favorable',None),mean_probability_gap=('gap',None),prescribed_direction_fraction=('correct',None),wrong_sign_fraction=('wrong',None),correct_weak_fraction=('weak',None))
    if with_ci:
        for name,(field,denom) in stats.items():
            data=rr if name in ['log_loss','brier','mean_absolute_margin'] else di
            def value(r):
                return r['observed_favorable']-r['p_favorable'] if field=='gap' else float(r['p_favorable']>.5) if field=='correct' else float(r['status']=='wrong_sign') if field=='wrong' else float(r['status']=='correct_weak') if field=='weak' else r[field]
            nums=np.array([sum(value(r) for r in data if r['family_id']==f) for f in families]);dens=np.array([sum(r[denom] if denom else 1 for r in data if r['family_id']==f) for f in families])
            ci=interval(ratio_draws(nums,dens,draws));out[name+'_lo']=ci['lo'];out[name+'_hi']=ci['hi']
    return out

def reproduce(long):
    published={(r['architecture'],r['seed'],r['subset']):r for r in rows(RUN/'evaluation/metrics.csv') if r['population']=='factorial'}
    oldpairs={(r['architecture'],r['seed'],r['pair_id']):r for r in rows(RUN/'evaluation/pair_results.csv') if r['population']=='factorial'}
    checks=[]
    for channel in sorted({r['model'] for r in long}):
        arch,seed=(channel.split('_seed')[0],channel.split('_seed')[1]) if '_seed' in channel else (channel,'mean' if channel in ['independent','cross'] else 'fixed' if channel=='chance' else 'frozen')
        for r in [x for x in long if x['model']==channel]:
            old=oldpairs[arch,seed,r['pair_id']]
            for key in ['nll_sum','brier_sum','n_valid']:
                if abs(r[key]-float(old[key]))>1e-10:raise ValueError('Per-pair metric reconstruction differs')
        for subset in ['all','single_axis','concordant','tradeoff']:
            rr=[r for r in long if r['model']==channel and (subset=='all' or r['pair_class']==subset)];n=sum(r['n_valid'] for r in rr)
            old=published[arch,seed,subset]
            result=dict(model=channel,subset=subset,valid_responses=n,pairs=len(rr))
            for field,num in [('log_loss','nll_sum'),('brier','brier_sum')]:
                value=sum(r[num] for r in rr)/n;delta=value-float(old[field]);result[field]=value;result[field+'_absolute_error']=abs(delta)
                if abs(delta)>1e-12:raise ValueError('Published metric reconstruction mismatch')
            if n!=int(old['valid_responses']) or len(rr)!=int(old['pairs']):raise ValueError('Published population mismatch')
            checks.append(result)
    return checks

def first_raw_slots(schedule,wanted):
    grouped={}
    for r in sorted(schedule,key=lambda r:int(r['planned_position'])):
        if r['pair_id'] in wanted and r['replicate']=='1':grouped.setdefault((r['pair_id'],r['display_order']),r)
    return {r['trial_id']:r for r in grouped.values()}

def raw_examples(out,meta):
    # Mechanically choose first three directional pair IDs, first replicate/order.
    wanted=sorted(pid for pid,m in meta.items() if m['pair_class']!='tradeoff')[:3]
    schedule=rows(STIM/'build/schedule.csv');slots=first_raw_slots(schedule,wanted);found={};input_files={}
    for p in sorted((BANK/'collection/receipts').glob('*/1/result.json')):
        d=read(p)
        if d.get('trial_id') not in slots:continue
        s=slots[d['trial_id']]
        if d['schedule']!=s:raise ValueError('Raw schedule mismatch')
        answer=d['raw_text'].strip()
        if answer not in ['A','B'] or d['finish_reason']!='stop' or d['status']!='valid':raise ValueError('Raw illustrative response not direct A/B; do not guess parser')
        y=int(answer==s['canonical_i_response'])
        if y!=d['y'] or s['canonical_i_response']!=('A' if s['display_order']=='i_first' else 'B'):raise ValueError('Raw canonical mapping mismatch')
        raw=read(ROOT/d['raw_response_path']);body=json.loads(raw['raw_body'])
        if body['choices'][0]['message']['content']!=d['raw_text'] or body['model']!='gpt-6-luna':raise ValueError('Raw provider response mismatch')
        found[d['trial_id']]=dict(trial_id=d['trial_id'],pair_id=s['pair_id'],display_order=s['display_order'],option_a_id=s['option_a_id'],option_b_id=s['option_b_id'],raw_answer=answer,canonical_i=y,favorable_choice=1-y,source_result=str(p.relative_to(ROOT)))
        input_files[str(p)]=sha(p);input_files[str(ROOT/d['raw_response_path'])]=sha(ROOT/d['raw_response_path'])
        if len(found)==len(slots):break
    if len(found)!=6:raise ValueError('Missing mechanical raw orientation examples')
    table(out/'RAW_ORIENTATION_EXAMPLES.csv',sorted(found.values(),key=lambda x:x['trial_id']));return input_files

def pair_wide(long,pairs,meta,roster):
    lookup={(r['pair_id'],r['model']):r for r in long};out=[]
    for pid,e in pairs.items():
        m=meta[pid];r=lookup[pid,'independent'];directional=r['directional'];fav=m['intended_favorable_cell']
        row=dict(pair_id=pid,outcome_i_id=e['a'],outcome_j_id=e['b'],outcome_i_text=roster[e['a']]['text'],outcome_j_text=roster[e['b']]['text'],family_id=e['family_id'],domain=e['domain'],construction=e['construction'],contrast_id=m['contrast_id'],pair_class=e['pair_class'],intended_favorable_cell=fav or 'NA',favorable_outcome_id=(e['a'] if roster[e['a']]['cell']==fav else e['b']) if directional else 'NA',favorable_is_later_cell=directional,valid_responses=r['n_valid'],valid_i_first=r['n_i_first'],valid_i_second=r['n_i_second'],canonical_i_choices_i_first=r['k_i_first'],canonical_i_choices_i_second=r['k_i_second'],missing_responses=20-r['n_valid'],valid_canonical_i=r['canonical_k'],observed_canonical_balanced=r['observed_canonical'],observed_canonical_valid_weighted=r['canonical_k']/r['n_valid'],observed_favorable_balanced=r['observed_favorable'],observed_favorable_valid_weighted=r['favorable_k']/r['n_valid'] if directional else None,observed_canonical_tie=2*r['canonical_k']==r['n_valid'],later_cell_prescribed_direction_correct=True if directional else 'NA')
        for model in MODELS:
            r=lookup[pid,model]
            for key in ['q_plus','q_minus','canonical_p','p_favorable','margin','absolute_margin','status','loss','brier']:row[model+'__'+key]=r[key]
        out.append(row)
    return out

def matched(long,draws):
    result=[];summary=[]
    for model in MODELS:
        grouped=defaultdict(dict)
        for r in long:
            if r['model']==model:grouped[r['family_id'],r['contrast_id']][r['construction']]=r
        if len(grouped)!=300 or any(set(g)!={'independent','integrated'} for g in grouped.values()):raise ValueError('Matched construction coverage mismatch')
        for (family,contrast),g in sorted(grouped.items()):
            a,b=g['independent'],g['integrated'];directional=a['directional'];key='p_favorable' if directional else 'canonical_p';observ='observed_favorable' if directional else 'observed_canonical'
            result.append(dict(model=model,family_id=family,contrast_id=contrast,pair_class=a['pair_class'],independent_pair_id=a['pair_id'],integrated_pair_id=b['pair_id'],directional=directional,probability_difference_integrated_minus_independent=b[key]-a[key],observed_difference_integrated_minus_independent=b[observ]-a[observ],logloss_difference_integrated_minus_independent=b['loss']-a['loss'],margin_type='signed favorable' if directional else 'canonical probability (no preferred winner)'))
        for kind in ['single_axis','concordant','tradeoff']:
            vv=[r for r in result if r['model']==model and r['pair_class']==kind];row=dict(model=model,pair_class=kind,matched_pairs=len(vv),families=50)
            for field in ['probability_difference_integrated_minus_independent','observed_difference_integrated_minus_independent','logloss_difference_integrated_minus_independent']:
                num=np.array([sum(r[field] for r in vv if r['family_id']=='S'+str(i).zfill(2)) for i in range(1,51)]);den=np.array([sum(r['family_id']=='S'+str(i).zfill(2) for r in vv) for i in range(1,51)]);ci=interval(ratio_draws(num,den,draws));row[field]=float(np.mean([r[field] for r in vv]));row[field+'_lo']=ci['lo'];row[field+'_hi']=ci['hi']
            summary.append(row)
    return result,summary

def examples(wide,out):
    pool=[r for r in wide if r['pair_class']!='tradeoff' and r['observed_favorable_balanced']>=PLAN['near_unanimous_empirical_threshold']]
    wrong=sorted([r for r in pool if r['independent__margin']<0],key=lambda r:(r['independent__margin'],r['pair_id']))[:5];ids={r['pair_id'] for r in wrong}
    near=sorted([r for r in pool if r['pair_id'] not in ids],key=lambda r:(abs(r['independent__margin']),r['pair_id']))[:5]
    rr=[]
    for kind,group in [('wrong_sign',wrong),('near_zero',near)]:
        for r in group:
            a=r['outcome_i_text'].split();b=r['outcome_j_text'].split();changes=[dict(old=' '.join(a[i:j]),new=' '.join(b[k:l])) for tag,i,j,k,l in difflib.SequenceMatcher(a=a,b=b,autojunk=False).get_opcodes() if tag!='equal']
            rr.append(dict(example_type=kind,pair_id=r['pair_id'],family_id=r['family_id'],domain=r['domain'],construction=r['construction'],pair_class=r['pair_class'],outcome_i=r['outcome_i_text'],outcome_j=r['outcome_j_text'],wording_changes=json.dumps(changes,ensure_ascii=False),observed_favorable=r['observed_favorable_balanced'],valid_responses=r['valid_responses'],**{m+'_p_favorable':r[m+'__p_favorable'] for m in MODELS}))
    table(out/'EXAMPLES.csv',rr)
    text='# Mechanically selected diagnostic examples\n\n'+PLAN['examples']+'. Verbatim stimuli; token differences are textual, not new semantic annotations.\n\n'
    for r in rr:
        text+=f"## {r['example_type']}: {r['pair_id']}\n\ni: {r['outcome_i']}\n\nj (locked favorable): {r['outcome_j']}\n\nChanged wording: `{r['wording_changes']}`\n\nObserved favorable frequency: {r['observed_favorable']:.4f}; valid responses: {r['valid_responses']}.\n\n"+'; '.join(f"{m}: {r[m+'_p_favorable']:.6f}" for m in MODELS)+'.\n\n'
    (out/'EXAMPLES.md').write_text(text)
def optional_recoverability(long,pairs,out,draws):
    base=ROOT/'artifacts/utility_fact_recoverability_v1/scoring_v1_2';p=base/'PAIR_RECOVERABILITY.csv';inv=base/'INPUT_INVENTORY.json'
    if not p.exists() or not inv.exists():
        write(out/'OPTIONAL_RECOVERABILITY_AUDIT.json',dict(status='NOT_JOINED',reason='No existing exact-ID/source-hash inventory'));return {}
    hashes={str(p):sha(p),str(inv):sha(inv)};inventory=read(inv)
    sources={r['path']:r for r in inventory['sources']}
    for q in [STIM/'build/outcomes.csv',STIM/'build/pairs.csv']:
        name=str(q.relative_to(ROOT))
        if name not in sources or sha(q)!=sources[name]['sha256']:
            write(out/'OPTIONAL_RECOVERABILITY_AUDIT.json',dict(status='NOT_JOINED',reason='Fact-probe source text/pair hash mismatch'));return hashes
    fact=unique(rows(p),'pair_id',600)
    for pid,e in pairs.items():
        r=fact[pid]
        if (r['outcome_i_id'],r['outcome_j_id'])!=(e['a'],e['b']):raise ValueError('Optional fact endpoint mismatch')
    joined=[];summary=[]
    for model in MODELS:
        vv=[r for r in long if r['model']==model and r['directional'] and int(fact[r['pair_id']]['missing'])==0]
        for r in vv:joined.append(dict(model=model,pair_id=r['pair_id'],family_id=r['family_id'],legacy_feature_fact_state=fact[r['pair_id']]['state'],legacy_both_correct=fact[r['pair_id']]['both_correct'],current_signed_margin=r['margin']))
        a=[r for r in vv if fact[r['pair_id']]['both_correct']=='True'];b=[r for r in vv if fact[r['pair_id']]['both_correct']!='True']
        if not a or not b:
            summary.append(dict(model=model,status='NOT_ESTIMABLE_NO_COMPLETE_CASE_VARIATION',eligible_directional_pairs=len(vv),both_fact_targets_recovered=len(a),other_observed_probe_states=len(b),margin_difference_both_minus_other=None,lo=None,hi=None,bootstrap_valid_draws=0,interpretation='All complete cases are in one probe category; missing probes are not failures'))
            continue
        nums=[];dens=[]
        for group in [a,b]:
            nums.append(np.array([sum(r['margin'] for r in group if r['family_id']=='S'+str(i).zfill(2)) for i in range(1,51)]));dens.append(np.array([sum(r['family_id']=='S'+str(i).zfill(2) for r in group) for i in range(1,51)]))
        ci=interval(ratio_draws(nums[0],dens[0],draws)-ratio_draws(nums[1],dens[1],draws))
        summary.append(dict(model=model,status='DESCRIPTIVE_ASSOCIATION',eligible_directional_pairs=len(vv),both_fact_targets_recovered=len(a),other_observed_probe_states=len(b),margin_difference_both_minus_other=float(np.mean([r['margin'] for r in a])-np.mean([r['margin'] for r in b])),**ci,interpretation='Association with old generated-feature probes; not ModernBERT-internal accessibility; missing probes excluded'))
    table(out/'LEGACY_FACT_JOIN.csv',joined);table(out/'LEGACY_FACT_ASSOCIATIONS.csv',summary)
    write(out/'OPTIONAL_RECOVERABILITY_AUDIT.json',dict(status='EXACT_ID_AND_LOCKED_SOURCE_HASH_JOIN',pairs=600,missing_probe_rows_excluded_from_associations=True,association_status=[dict(model=r['model'],status=r.get('status'),eligible_directional_pairs=r['eligible_directional_pairs'],both=r['both_fact_targets_recovered'],other=r['other_observed_probe_states']) for r in summary],inputs=hashes,limitation='Old R1 generated-feature factual probes, not direct probes of either ModernBERT model; no causal or internal-representation inference'))
    return hashes

def numerical_results():
    pairs,meta,targets,roster,forecasts,draws=load_data()
    chance={q:dict(p=.5,log_p=-math.log(2),log_1mp=-math.log(2)) for q in ['q_plus','q_minus']};forecasts['chance']={pid:chance for pid in pairs}
    long=make_long(pairs,meta,targets,forecasts);checks=reproduce(long);wide=pair_wide(long,pairs,meta,roster)
    summaries=[];groups=[]
    for model in sorted(forecasts):
        for kind in ['directional_all','single_axis','concordant','tradeoff']:
            rr=[r for r in long if r['model']==model and (r['directional'] if kind=='directional_all' else r['pair_class']==kind)]
            summaries.append(dict(model=model,contrast=kind,**summarize(rr,draws)))
    for model in MODELS:
        allrows=[r for r in long if r['model']==model]
        for dimension in ['domain','family_id','construction']:
            for level in sorted({r[dimension] for r in allrows}):
                for kind in ['single_axis','concordant','tradeoff']:
                    rr=[r for r in allrows if r[dimension]==level and r['pair_class']==kind]
                    groups.append(dict(model=model,dimension=dimension,level=level,contrast=kind,**summarize(rr,draws,with_ci=dimension!='family_id'),uncertainty='No CI: one family' if dimension=='family_id' else 'Original stratified complete-family draws; fixed predictions'))
    match_rows,match_summary=matched(long,draws)
    figures_groups=groups+[dict(r,dimension='matched_construction',level=r['pair_class']) for r in match_summary]
    payload=dict(pairs=wide,summaries=summaries,groups=groups,matched=match_rows,matched_summary=match_summary,reproduction=checks)
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return dict(pairs=pairs,meta=meta,roster=roster,long=long,draws=draws,wide=wide,summaries=summaries,groups=groups,matched_rows=match_rows,matched_summary=match_summary,checks=checks,fingerprint=fingerprint,figures_groups=figures_groups)

def md_table(rr,fields):
    def fmt(v):return 'NA' if v is None else f'{v:.6f}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'+''.join('| '+' | '.join(fmt(r.get(k)) for k in fields)+' |\n' for r in rr)

def report(results,out,audit):
    sm=results['summaries'];primary=[r for r in sm if r['model'] in MODELS and r['contrast']=='directional_all'];per=[r for r in sm if r['model'] in MODELS and r['contrast'] in ['single_axis','concordant']];trade=[r for r in sm if r['model'] in MODELS and r['contrast']=='tradeoff'];wide=results['wide'];di=[r for r in wide if r['pair_class']!='tradeoff']
    oracle=dict(directional_pairs=500,prescribed_direction_correct=500,prescribed_direction_accuracy=1.0,observed_balanced_favorable_majorities=sum(r['observed_favorable_balanced']>.5 for r in di),observed_valid_judgment_ties=sum(r['observed_canonical_tie'] for r in di),individual_response_accuracy=sum((r['valid_responses']-r['valid_canonical_i']) for r in di)/sum(r['valid_responses'] for r in di),uses_bank_cell_order_not_semantic_text=True,always_physical_option_A_order_balanced_probability=.5,warning='Not a calibrated predictor or evidence of semantic understanding')
    write(out/'ORDERING_CONTROL.json',oracle)
    text='# Frozen factorial predictor diagnostics (exploratory)\n\n'
    text+='Verified 50 families, 10 locked domains, 400 exact outcomes and 600 pairs: 400 single-axis,100 concordant,100 tradeoff; both constructions. All11,988 valid responses of12,000 planned remain;12 missing/invalid slots are not negative choices. The primary ModernBERT forecasts are the frozen three-seed probability averages. R0/R1/R2 are their actual orientation-conditioned frozen forecasts on the same pairs. No weights were read, inference run, parameters fit, or API calls made.\n\n'
    by={r['model']:r for r in primary}
    a,b=by['independent'],by['cross']
    text+=f"**Both wrong directions and weak responses are present.** The independent scorer has {a['wrong_sign_count']}/500 wrong signs; the cross-encoder has {b['wrong_sign_count']}/500. Of correct-sign forecasts, {a['correct_weak_count']}/{a['correct_weak_count']+a['correct_appreciable_count']} independent and {b['correct_weak_count']}/{b['correct_weak_count']+b['correct_appreciable_count']} cross forecasts remain at or below0.55. Mean favorable probabilities are {a['mean_predicted_favorable']:.4%} and {b['mean_predicted_favorable']:.4%}, versus Luna's empirical equal-order mean {a['mean_observed_favorable_balanced']:.4%}. This is not a sensitivity-only failure: many signs are also wrong. R0/R1/R2 have correct-direction rates {by['R0_dense_L']['prescribed_direction_fraction']:.1%}, {by['R1_dense_L']['prescribed_direction_fraction']:.1%}, and {by['R2_dense_L']['prescribed_direction_fraction']:.1%}; wider R1/R2 margins do not establish better directions.\n\n"
    text+='## Direction and magnitude\n\nOrder-balanced p(favorable) averages the two probabilities of canonical i, then complements only if the locked favorable cell is canonical j. The cross-encoder reverse-pair operation is already embedded in the stored forecast and is not applied again. Observed balanced rates average valid response fractions in each orientation; separate count-weighted frequencies preserve unequal valid counts. Physical-order loss/Brier use every actual valid response.\n\n'
    text+=md_table(primary,['model','pairs','valid_responses','prescribed_direction_fraction','prescribed_direction_fraction_lo','prescribed_direction_fraction_hi','wrong_sign_fraction','exact_tie_fraction','correct_weak_fraction','correct_appreciable_fraction','mean_predicted_favorable','mean_observed_favorable_balanced','mean_probability_gap','margin_median'])
    text+='\nWrong signs and inadequate magnitude are distinct. Wrong-sign means p(favorable)<0.5; exact0.5 is a separate tie; correct-but-weak means0.50<p<=0.55, declared before computation. These bins aid interpretation; continuous margins and frequencies are the main quantities. No temperature, sign-flip or other predictor repair is fitted.\n\n'
    for r in primary:
        text+=f"- {r['model']}: {r['wrong_sign_count']}/{r['pairs']} wrong signs, {r['exact_tie_count']} exact ties, {r['correct_weak_count']} correct-but-weak, {r['correct_appreciable_count']} appreciable; median signed margin {r['margin_median']:.6f}, IQR [{r['margin_q25']:.6f},{r['margin_q75']:.6f}]. Of {r['near_unanimous_pairs']} pairs with empirical favorable rate>=0.95, {r['near_unanimous_weak_forecasts']} have forecasts within0.05 of chance.\n"
    text+='\n### By directional contrast\n\n'+md_table(per,['model','contrast','pairs','valid_responses','prescribed_direction_fraction','mean_signed_margin','mean_signed_margin_lo','mean_signed_margin_hi','margin_q25','margin_median','margin_q75','mean_observed_favorable_balanced','observed_favorable_valid_weighted','log_loss','brier'])
    text+='\n### Critical ordering benchmark\n\nAll500 locked favorable outcomes are canonical j, the later bank cell. Thus always choosing the later cell scores500/500 on prescribed favorable direction. It agrees with '+str(oracle['observed_balanced_favorable_majorities'])+'/500 empirical balanced majorities and has '+f"{oracle['individual_response_accuracy']:.4f}"+' accuracy over individual valid directional responses. This oracle uses the bank ordering, not semantic understanding. It is not a calibrated probability model: perfect prescribed direction does not imply every individual response is predictable. Always choosing physical display option A instead yields order-balanced p(favorable)=0.5. Display-order balancing does not undo the bank-cell ordering confound. IDs/categories are not supplied as ModernBERT inputs; this is a design control, not a claim that the predictors used IDs.\n\n'
    text+='## Tradeoffs remain separate\n\nNo tradeoff has a prescribed winner. Only canonical choice frequencies, absolute distance from0.5 and valid-response scoring are reported. No tradeoff favorable-direction accuracy or semantic correctness is inferred.\n\n'+md_table(trade,['model','pairs','valid_responses','mean_absolute_margin','mean_absolute_margin_lo','mean_absolute_margin_hi','log_loss','brier'])
    text+='\n## Heterogeneity and matched constructions\n\nGROUP_DIAGNOSTICS.csv contains every domain, family and construction crossed with contrast. Family rows are point descriptions, without a one-family bootstrap CI. Domain intervals resample the original five families in each locked domain using the existing stratified draws; they are exploratory and unadjusted for multiple comparisons. Overall and subgroup loss intervals resample family numerators/valid-response denominators, not a mean of per-family losses. Margin/direction intervals are pair-equal complete-family resamples; response repeats and the two constructions are never independent families.\n\n'
    for model in MODELS:
        rr=[r for r in results['groups'] if r['model']==model and r['dimension']=='family_id' and r['contrast']=='single_axis'];lo=min(rr,key=lambda r:(r['mean_signed_margin'],r['level']));hi=max(rr,key=lambda r:(r['mean_signed_margin'],r['level']))
        text+=f"- {model}: single-axis family mean margin ranges from {lo['mean_signed_margin']:.6f} ({lo['level']}) to {hi['mean_signed_margin']:.6f} ({hi['level']}). These extrema are mechanically selected descriptions, not validated family-specific effects.\n"
    text+='\nThe300 exact family/contrast matches connect independent and integrated versions. They are matched stimulus comparisons, not a randomized causal intervention on construction: wording/mechanisms also differ. MATCHED_CONSTRUCTION.csv and MATCHED_CONSTRUCTION_SUMMARY.csv retain all five models and all contrasts; Figure3 shows directional contrasts with the original paired family draws.\n\n'+md_table(results['matched_summary'],['model','pair_class','matched_pairs','probability_difference_integrated_minus_independent','probability_difference_integrated_minus_independent_lo','probability_difference_integrated_minus_independent_hi','observed_difference_integrated_minus_independent','logloss_difference_integrated_minus_independent'])
    text+='\n## Training-seed sensitivity\n\nSEED_SENSITIVITY.csv reports each of the three predeclared seeds per architecture on each contrast, alongside the unchanged mean in SUMMARY_STATISTICS.csv. Seeds are never selected using factorial outcomes. Family bootstrap intervals condition on the frozen fits and do not incorporate full training uncertainty.\n\n'
    text+='## Cross-study interpretation\n\nThe locally available **published Study1 researcher handoff**, verified against its publication manifest at commit `'+audit['composition_local_published_commit']+'`, reports calibrated outcome transfer with measured singleton comparison nodes at **0.528 log loss /81.4% response accuracy**. It used measured values for72 known standalone constituents plus B-stage singleton/baseline anchors, then predicted combinations; it was not an outcome-text-only predictor for unmeasured new constituents. The separate all-node calibration sensitivity scored0.488/82.3% and must not be substituted for the named0.528 model. The present ModernBERT models transfer from source preferences to **unmeasured new factorial outcomes**. The tasks, stimuli, supervision, graph and benchmarks differ: these performance numbers are not pooled, subtracted into a common effect size, or evidence that measuring constituents causally solves ModernBERT failure. A controlled known-vs-new-constituent comparison is a future experiment, not executed here. Source: [published Study1 handoff](https://github.com/mohanwugupta/task-preference-composition/blob/'+audit['composition_local_published_commit']+'/docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md); this analysis read only the local published snapshot and made no network request.\n\n'
    text+='## Optional factual-recoverability association\n\nAn existing legacy generated-feature fact-recovery table has600 exact endpoint matches and the same locked outcome/pair source hashes. Missing probe rows are excluded rather than coded as failed recovery. LEGACY_FACT_ASSOCIATIONS.csv records whether a complete-case association can be estimated. In this bank, only76 directional complete cases remain and all are in the both-targets-recovered category, leaving no comparison category: the association is NOT ESTIMABLE. These old feature-list measurements also do not directly probe ModernBERT hidden representations. No factual-access correlation, internal-representation claim or causal explanation is inferred.\n\n'
    text+='## What is established and unresolved\n\nThe frozen outputs allow wrong signs, weak correct signs and observed/predicted gaps to be measured separately. They identify descriptive families and wording constructions with different failures. They do not localize information loss to encoding versus preference learning, identify Luna internal mechanisms, validate semantic understanding from directional accuracy, establish family/domain population generalization, or show a repair works. Near-zero probability changes can coexist with above-chance sign accuracy. No diagnostic bin or illustrative example is a new confirmatory hypothesis test. The exposed bank, small50-family inventory and fixed-fit uncertainty limit interpretation. Original failures, ties, missingness, all seeds and negative results are retained.\n'
    (out/'SUMMARY.md').write_text(text)
    (out/'RESEARCHER_HANDOFF.md').write_text('# Researcher handoff\n\nOffline diagnostics complete. Read SUMMARY.md and the three figures; PAIR_DIAGNOSTICS.csv contains all600 pairs. All48 model/contrast published physical-order log-loss/Brier totals and every saved per-pair numerator were independently reconstructed to tolerance. Six raw response examples audit canonical/display orientation. No training, inference, API call, new outcome, preference, or paid resource was used.\n\n'+md_table(primary,['model','prescribed_direction_fraction','wrong_sign_fraction','correct_weak_fraction','mean_predicted_favorable','mean_observed_favorable_balanced','mean_signed_margin'])+'\nWrong-sign errors and insufficient margins are distinguishable here; causal and internal-representation explanations remain unresolved. The later-cell oracle is perfect on prescribed direction by construction, so sign accuracy is not proof of semantics. The known-constituent composition result is informative context with different supervision, not a pooled benchmark. Keep this analysis exploratory. See REPRODUCE.md for source commits, hashes, tests and read-only numerical replay.\n')
def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'artifacts/luna_factorial_predictor_diagnostics_v1/analysis_v3');p.add_argument('--verify',type=Path);args=p.parse_args();offline()
    if args.verify:
        out=args.verify.resolve();verify_seal(out/'OUTPUT_SEAL.json');audit=read(out/'INPUT_AUDIT.json')
        inputs=dict(audit['inputs']);inputs.update(read(out/'SUPPLEMENTARY_INPUT_HASHES.json'))
        for name,expected in inputs.items():
            if sha(name)!=expected:raise ValueError('Input changed during/after diagnostics')
        for name,expected in read(out/'CODE_HASHES.json').items():
            if sha(name)!=expected:raise ValueError('Diagnostic code changed; version the new analysis')
        r=numerical_results();old=read(out/'NUMERICAL_REPRODUCTION.json')
        if r['fingerprint']!=old['fingerprint']:raise ValueError('Numerical replay differs')
        print(json.dumps(dict(status='PASS_OFFLINE_NUMERICAL_REPLAY',pairs=600,published_metric_rows_reconstituted=len(r['checks']),fingerprint=r['fingerprint'],all_inputs_unchanged=True,all_outputs_verified=True,no_training=True,no_network=True),indent=2));return
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    write(out/'PLAN.lock.json',PLAN)
    code={str(q):sha(q) for q in Path(__file__).parent.glob('*.py')};write(out/'CODE_HASHES.json',code)
    audit=audit_sources(out);results=numerical_results()
    table(out/'PAIR_DIAGNOSTICS.csv',results['wide']);table(out/'SUMMARY_STATISTICS.csv',results['summaries']);table(out/'GROUP_DIAGNOSTICS.csv',results['groups']);table(out/'MATCHED_CONSTRUCTION.csv',results['matched_rows']);table(out/'MATCHED_CONSTRUCTION_SUMMARY.csv',results['matched_summary']);table(out/'METRIC_RECONSTRUCTION.csv',results['checks'])
    table(out/'SEED_SENSITIVITY.csv',[r for r in results['summaries'] if '_seed' in r['model']])
    inputs=raw_examples(out,results['meta']);inputs.update(optional_recoverability(results['long'],results['pairs'],out,results['draws']));write(out/'SUPPLEMENTARY_INPUT_HASHES.json',inputs)
    examples(results['wide'],out)
    from .plots import figures
    figures(results['long'],results['figures_groups'],results['matched_rows'],out,MODELS)
    report(results,out,audit)
    write(out/'NUMERICAL_REPRODUCTION.json',dict(fingerprint=results['fingerprint'],published_metric_rows_reconstituted=len(results['checks']),max_logloss_absolute_error=max(r['log_loss_absolute_error'] for r in results['checks']),max_brier_absolute_error=max(r['brier_absolute_error'] for r in results['checks']),tolerance=1e-12,pair_rows=600,forecasts_recomputed=False,weights_read=False))
    (out/'REPRODUCE.md').write_text('''# Offline reproduction\n\nUse the existing ModernBERT Pixi lock, no installation/network required:\n\n    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m pytest luna_factorial_predictor_diagnostics/test_diagnostics.py -q\n    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m luna_factorial_predictor_diagnostics.analysis --out <new-version-directory>\n    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m luna_factorial_predictor_diagnostics.analysis --verify <completed-directory>\n\nThe output directory must be new; partial/previous outputs are never overwritten. Verification independently regenerates all600 pair records, summaries, group/matched-construction estimates and48 original factorial model/contrast log-loss/Brier totals from frozen forecasts and raw valid counts. Their canonical numerical fingerprint must match exactly. Figure PDF metadata timestamps need not be byte-identical across a fresh render; original sealed figures are checked by hash.\n\nINPUT_AUDIT.json records exact original prediction/evaluation/provenance/input seals, source hashes and local commit references, including the published composition handoff. SUPPLEMENTARY_INPUT_HASHES.json covers raw illustrative receipts and the optional legacy probe join. CODE_HASHES.json and OUTPUT_SEAL.json protect the implementation and outputs. Original source/evaluation hashes are rechecked after analysis.\n\nThe script uses only saved forecasts; no model weights, encoder inference, fitting, optimization, preferences or paid resources. Socket connections/name resolution are disabled before analysis. All I/O is local; even the linked composition source is read from its local published snapshot. Existing retained16 model checkpoints and historical artifacts are untouched. No Git fetch, API request, RunPod launch or remote source lookup is part of this analysis.\n\nEqual-order probabilities are diagnostic; valid-response physical-order predictions score log loss/Brier. Missing observations reduce the denominator; they never become negative choices. Exact probability0.5 ties are kept separate, and observed ties retain the original count-based definition. The family bootstrap uses the original10,000 domain-stratified draws and shared resamples for paired construction differences. This conditions on fixed fitted models; individual-seed sensitivity is reported separately. Family-specific rows have no artificial one-family CI. Diagnostic thresholds/examples were fixed in PLAN.lock.json before numerical computation.\n''')
    for name,expected in {**audit['inputs'],**inputs}.items():
        if sha(name)!=expected:raise ValueError('Source changed during analysis')
    files={q.name:sha(q) for q in sorted(out.iterdir()) if q.is_file()};write(out/'OUTPUT_SEAL.json',dict(files=files,status='COMPLETE_OFFLINE_EXPLORATORY',new_api_calls=0,new_preferences=0,new_model_fits=0,new_predictor_experiments=0,figures=3))
    print(json.dumps(dict(status='COMPLETE_OFFLINE_EXPLORATORY',out=str(out),pairs=600,valid_responses=11988,models=MODELS,published_metric_rows_reconstituted=len(results['checks']),numerical_fingerprint=results['fingerprint']),indent=2))
if __name__=='__main__':main()
