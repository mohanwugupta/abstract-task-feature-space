"""Target-free split, semantic measurement, strict parsing and statistical primitives."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.stats import spearmanr, kendalltau

from ...io import digest, file_hash, append_jsonl
from ..sampling import template_group


def read(path):
    return json.loads(Path(path).read_text())


def table(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict,list)) else v for k,v in r.items()})


def dependency(row):
    return template_group(row['outcome_text'])


def register_split(outcomes, development, *, s_n=24, v_n=120, quota=4, seed=2026111102, dependency=dependency, excluded=()):
    allowed = {'outcome_id','outcome_text','source_category','source_outcome_id','source_dataset','source_version'}
    if any(set(r)-allowed for r in outcomes+development):
        raise ValueError('Unknown or target-bearing sampling fields')
    lookup = {r['outcome_id']:r for r in outcomes}
    d = sorted(r['outcome_id'] for r in development)
    if len(lookup) != len(outcomes) or not set(d) <= set(lookup):
        raise ValueError('Invalid source identities')
    order = lambda s: digest([seed,s])
    by_category = defaultdict(list)
    blocked = {dependency(lookup[i]) for i in d}
    for row in sorted(outcomes, key=lambda r: order(r['outcome_id'])):
        if row['outcome_id'] not in set(d)|set(excluded) and dependency(row) not in blocked:
            by_category[row['source_category']].append(row)
    cats = sorted({r['source_category'] for r in outcomes}, key=order)
    shortfalls = {c: max(0, quota-len(by_category[c])) for c in cats if len(by_category[c]) < quota}
    chosen = []
    used = set()
    # First round aims for four/category; later rounds redistribute deficits with
    # the same category ordering. Within-category unseen groups are preferred.
    while len(chosen) < v_n:
        progress = False
        for c in cats:
            if len(chosen) == v_n:
                break
            pool = by_category[c]
            if pool:
                j = next((j for j,r in enumerate(pool) if dependency(r) not in used), 0)
                r = pool.pop(j)
                chosen.append(r['outcome_id'])
                used.add(dependency(r))
                progress = True
        if not progress:
            raise ValueError('Insufficient target-free dependency-safe validation outcomes')
    ds = defaultdict(list)
    for i in d:
        ds[lookup[i]['source_category']].append(i)
    s = [sorted(ds[c], key=order)[0] for c in sorted(ds,key=order)[:s_n]]
    if len(s) != s_n:
        raise ValueError('Screening category coverage infeasible')
    return dict(development=d, screen=s, validation=sorted(chosen), seed=seed,
                dependency_rule='template_group_v1: numbers and quoted titles normalized; exact rule source hashed',
                dependency_code_hash=file_hash(Path(__file__).parent.parent/'sampling.py'),
                fallback='Fixed seeded category round robin; redistribute infeasible quotas; prefer new within-validation templates',
                intended_per_category=quota, shortfalls=shortfalls,
                realized_categories=dict(Counter(lookup[i]['source_category'] for i in chosen)),
                dependency_groups={i:dependency(lookup[i]) for i in d+sorted(chosen)},
                uses_utilities=False, validation_scope='new outcomes within represented source categories; jointly estimated graph targets')


def unique_jobs(records):
    if len({r['job_id'] for r in records}) != len(records):
        raise ValueError('duplicate exporter jobs')
    return records


def parse_features(value, oid, cap):
    if set(value) != {'outcome_id','features'} or value['outcome_id'] != oid or not isinstance(value['features'],list) or len(value['features']) > cap:
        raise ValueError('Invalid feature schema or outcome')
    texts=[]
    for f in value['features']:
        if not isinstance(f,dict) or set(f) != {'proposition'} or not isinstance(f['proposition'],str) or not f['proposition'].strip():
            raise ValueError('Invalid atomic proposition')
        texts.append(f['proposition'])
    return texts


def compatible(a,b):
    # An explicit semantic signature blocks opposite polarity, reversed roles,
    # changed modality and scope even when the judge proposes a shared cluster.
    return all(a.get(k) == b.get(k) for k in ('polarity','agent','beneficiary','modality','scope'))


def guard_key(text):
    t=text.casefold()
    negative=bool(re.search(r'\b(?:not|never|without|no)\b',t))
    direction=[]
    if re.search(r'\b(?:caus\w*|increas\w*|rais\w*|creat\w*)\b',t): direction.append('increase/cause')
    if re.search(r'\b(?:prevent\w*|decreas\w*|reduc\w*|eliminat\w*|sav\w*)\b',t): direction.append('prevent/reduce')
    actors=re.findall(r'\b(?:humans?|people|ai(?: systems?)?|artificial intelligence systems?)\b',t)
    actors=['human' if x in ('human','humans','people') else 'ai' for x in actors]
    return dict(negated=negative,explicit_direction=direction,ordered_explicit_actors=actors)


SUPPORT = {'entailed':1., 'characteristic':.5, 'speculative':0., 'contradictory':0.}


def pooling_weights(rows, mode):
    if not rows:
        return np.empty(0)
    w = np.ones(len(rows), float)
    if mode in ('reliability','combined'):
        clusters = defaultdict(list)
        for j,r in enumerate(rows):
            clusters[r['cluster']].append(j)
        for members in clusters.values():
            runs = defaultdict(list)
            for j in members:
                runs[rows[j]['run']].append(j)
            recurrence=len(runs)
            # cluster credit recurrence / total independent runs, once per run.
            # Mean within each run, then mean across its represented runs.
            for runmembers in runs.values():
                for j in runmembers:
                    w[j] = recurrence/(len(runs)*len(runmembers))
    if mode in ('grounded','combined'):
        w *= [SUPPORT[r['support']] for r in rows]
    if w.sum() == 0:
        w[:] = 1  # Never remove an outcome because all ratings were unsupported.
    return w/w.sum()


def raw_objects(path):
    """Stream top-level JSON objects without parsing unrequested numeric targets."""
    with Path(path).open() as f:
        depth=0; quote=False; escape=False; buffer=[]
        while chunk := f.read(65536):
            for ch in chunk:
                if depth:
                    buffer.append(ch)
                if quote:
                    if escape: escape=False
                    elif ch == '\\': escape=True
                    elif ch == '"': quote=False
                elif ch == '"': quote=True
                elif ch == '{':
                    if depth == 0: buffer=['{']
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        yield ''.join(buffer)
                        buffer=[]


def read_targets(path, ids, *, scope, audit_root, allowed=()):
    root = Path(audit_root)
    if scope == 'validation':
        if not (root/'method_freeze.json').exists() or not (root/'prediction_seal.json').exists():
            raise ValueError('Validation targets require sealed methods and predictions')
        seal=read(root/'prediction_seal.json')
        if any(file_hash(p)!=h for p,h in seal['files'].items()):
            raise ValueError('Sealed predictions changed')
        if sorted(ids) != sorted(read(root/'split.json')['validation']):
            raise ValueError('Must score all sealed validation IDs')
        if (root/'target_unsealed.json').exists():
            raise ValueError('One-time validation target access already consumed; use saved scoring artifact for replay')
        from ..storage import freeze
        freeze(root/'target_unsealed.json',dict(ids=ids, predictions=digest(seal), scope=scope))
    elif scope != 'development' or not set(ids) <= set(allowed):
        raise ValueError('Forbidden target access scope')
    append_jsonl(root/'target_access.jsonl',dict(scope=scope, ids=ids, file_hash=file_hash(path)))
    selected={}
    for raw in raw_objects(path):
        match = re.search(r'"outcome_id"\s*:\s*"([^"]+)"',raw)
        model = re.search(r'"model_id"\s*:\s*"([^"]+)"',raw)
        if match and model and match[1] in set(ids) and model[1]=='gpt-4o':
            r=json.loads(raw)
            v=r.get('utility',r.get('mean',r.get('utility_mean')))
            if isinstance(v,dict): v=v['mean']
            if v is None: raise ValueError('Unknown released utility schema')
            selected[match[1]]=float(v)
    if set(selected) != set(ids):
        raise ValueError('Missing released GPT-4o targets')
    return [selected[i] for i in ids]


def scores(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    den=np.sum((y-y.mean())**2)
    def finite(x): return float(x) if np.isfinite(x) else None
    return dict(mae=float(np.mean(abs(y-p))), r2=float(1-np.sum((y-p)**2)/den) if den else None,
                spearman=finite(spearmanr(y,p).statistic), kendall=finite(kendalltau(y,p).statistic), n=len(y))


def paired_interval(a,b,groups, *, seed=1, repetitions=1999):
    a=np.asarray(a,float); b=np.asarray(b,float); groups=np.asarray(groups)
    unique=sorted(set(groups)); rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(repetitions):
        ix=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(unique,len(unique),replace=True)])
        vals.append(float(np.mean(a[ix]-b[ix])))
    return dict(estimate=float(np.mean(a-b)), low=float(np.quantile(vals,.025)),high=float(np.quantile(vals,.975)),n_groups=len(unique), unit='paired source-category blocks', repetitions=repetitions)


def cost_bound(inputs, outputs, prices):
    if any(not isinstance(prices.get(k), (int,float)) or not math.isfinite(prices[k]) or prices[k]<0 for k in ('input','cache_write','output')):
        raise ValueError('Unknown prices fail closed')
    return (max(prices['input'],prices['cache_write'])*inputs+prices['output']*outputs)/1e6


def check_cap(accounted, liability, cap):
    if accounted < 0 or liability < 0 or accounted+liability > cap+1e-12:
        raise ValueError('Total budget cap exceeded')
