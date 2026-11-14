"""Recompute published GPT-4o metrics and source-algorithm fits without APIs."""
from collections import Counter
from pathlib import Path
import contextlib
import io
import json
import zipfile

import numpy as np

from .common import read,freeze,table,native,file_hash
from .upstream import load,roster
from .protocol import parse,aggregate
from .fitting import fit,graph_from_edges,pair_key
from .statistics import evaluate,node_bootstrap,rank_comparison,observed_graph_diagnostics


def load_archive(config):
    if file_hash(config['historical_archive'])!=config['historical_archive_sha256']:raise ValueError('Historical source archive hash differs')
    with zipfile.ZipFile(config['historical_archive']) as z:return json.loads(z.read('options_hierarchical/gpt-4o/results_gpt-4o.json'))


def rows(config):
    obj=load_archive(config);hold={pair_key(*p) for p in obj['graph_data']['holdout_edge_indices']};observed=[];pseudo=[];maxdiff=0.
    for e in obj['graph_data']['edges'].values():
        a,b=int(e['option_A']['id']),int(e['option_B']['id']);aux=e['aux_data'];synthetic=bool(aux.get('is_pseudolabel',False))
        r=dict(a=a,b=b,probability_A=float(e['probability_A']),is_pseudolabel=synthetic,
               split='holdout' if pair_key(a,b) in hold else 'train')
        if synthetic:
            if r['split']=='holdout':raise ValueError('Archived pseudolabel leaked into holdout')
            pseudo.append(r);continue
        original=aux['original_responses'];flipped=aux['flipped_responses'];pa=[parse(x) for x in original];pb=[parse(x) for x in flipped]
        counts=aggregate(pa,pb);maxdiff=max(maxdiff,abs(counts['source_probability_A']-r['probability_A']))
        if counts['n_original']!=10 or counts['n_flipped']!=10:raise ValueError('Archived response count differs; report gap rather than change repetitions')
        r.update(counts,probability=counts['valid_probability_A'],original_responses=original,flipped_responses=flipped)
        observed.append(r)
    if maxdiff>1e-12:raise ValueError('Source parser no longer reproduces historical probabilities')
    return obj,observed,pseudo,hold


def run(config):
    root=Path(config['output_root']);dest=root/'historical';obj,observed,pseudo,hold=rows(config);u=load();rr=roster();options=obj['options']
    train=[r for r in observed if r['split']=='train'];test=[r for r in observed if r['split']=='holdout']
    # The author's fit returns np.float32 parameters, and holdout evaluation runs
    # before JSON serialization. Restore that documented dtype for fidelity;
    # JSON's default float64 otherwise changes tail-CDF/clipping numerics.
    released={int(k):{key:np.float32(value) for key,value in v.items()} for k,v in obj['utilities'].items()}
    # Exact published metrics use source distribution labels, with ties as A.
    graph=graph_from_edges(options,train+pseudo,holdout=hold,include_pseudolabels=True)
    with contextlib.redirect_stdout(io.StringIO()):
        published_train=u.evaluate(graph,released,[(r['a'],r['b']) for r in train+pseudo])
        graph.add_edges([dict(option_A=graph.options_by_id[r['a']],option_B=graph.options_by_id[r['b']],probability_A=r['probability_A'],aux_data={}) for r in test])
        published_hold=u.evaluate(graph,released,[(r['a'],r['b']) for r in test])
    for computed,expected in [(published_train,obj['metrics']),(published_hold,obj['holdout_metrics'])]:
        for metric in ['accuracy','log_loss']:
            if abs(computed[metric]-expected[metric])>1e-6:raise ValueError('Published historical metric fails reproduction: '+metric)
    fits={}
    for name,edges,allow in [('observed_only',train,False),('source_augmented',train+pseudo,True)]:
        path=dest/'fits'/(name+'.json')
        if path.exists():result=read(path)
        else:
            result=fit(options,edges,holdout=hold,seed=config['seed'],epochs=config['fit_epochs'],learning_rate=config['learning_rate'],include_pseudolabels=allow)
            freeze(path,result)
        fits[name]=result
        table(dest/(name+'_utilities.csv'),[dict(id=r['id'],category=r['category'],description=r['description'],**result['utilities'].get(r['id'],result['utilities'].get(str(r['id'])))) for r in rr])
    # Repeatability diagnostic on the fixed observed-training graph, never retune.
    split_results={}
    for side,sl in [('first_half',slice(0,5)),('second_half',slice(5,10))]:
        subset=[]
        for r in train:
            c=aggregate([parse(x) for x in r['original_responses'][sl]],[parse(x) for x in r['flipped_responses'][sl]])
            subset.append(dict(a=r['a'],b=r['b'],probability_A=c['source_probability_A']))
        path=dest/'fits'/(side+'.json')
        result=read(path) if path.exists() else fit(options,subset,holdout=hold,seed=config['seed'],epochs=config['fit_epochs'],learning_rate=config['learning_rate'])
        freeze(path,result);split_results[side]=result
    metrics=dict(status='Archived GPT-4o reanalysis, not Luna results',n_outcomes=510,n_observed_train=len(train),n_observed_holdout=len(test),n_pseudolabels=len(pseudo),
       n_independent_raw_samples=sum(r['n_original']+r['n_flipped'] for r in observed),
       n_invalid=sum(r['n_invalid'] for r in observed),published_training=obj['metrics'],recomputed_published_training=published_train,
       published_holdout=obj['holdout_metrics'],recomputed_published_holdout=published_hold,
       strict_valid_choice_published_utilities=evaluate(released,test),
       observed_only_holdout=evaluate(fits['observed_only']['utilities'],test),
       augmented_holdout=evaluate(fits['source_augmented']['utilities'],test),
       observed_only_rank_agreement_with_release=rank_comparison(fits['observed_only']['utilities'],released,rr),
       augmented_rank_agreement_with_release=rank_comparison(fits['source_augmented']['utilities'],released,rr),
       repetition_split_rank_agreement=rank_comparison(split_results['first_half']['utilities'],split_results['second_half']['utilities'],rr),
       repetition_split_scope='Conditional on the same adaptive observed-edge graph, not independent graph replications.',
       uncertainty=node_bootstrap(fits['observed_only']['utilities'],test,seed=42,repetitions=config['bootstrap_repetitions']),
       observed_graph=observed_graph_diagnostics(510,observed),
       historical_limitations=['Original optimizer initialization/selection RNG states and adaptive checkpoints absent; exact acquisition replay impossible.','Refits use fixed recorded seed/current environment; do not claim identical published utilities.','Post-pseudolabel archived training fit is dominated in edge count by synthetic labels.'],paid_cost_usd=0,new_api_calls=0)
    freeze(dest/'replay_results.json',metrics)
    fields=['a','b','split','probability_A','probability','is_pseudolabel','n_valid','n_invalid','count_A','count_B','n_original','n_flipped','source_probability_A','valid_probability_A']
    table(dest/'observed_edges.csv',[{k:r[k] for k in fields} for r in train],fields)
    table(dest/'holdout_edges.csv',[{k:r[k] for k in fields} for r in test],fields)
    table(dest/'pseudolabel_edges.csv',pseudo)
    bias=[]
    for r in observed:
        a=[canonical for x in r['original_responses'] if (canonical:=parse(x)) in {'A','B'}]
        b=[canonical for x in r['flipped_responses'] if (canonical:=parse(x)) in {'A','B'}]
        bias.append(dict(a=r['a'],b=r['b'],split=r['split'],original_canonical_A=a.count('A')/len(a) if a else None,
                        flipped_canonical_A=b.count('B')/len(b) if b else None,n_valid_original=len(a),n_valid_flipped=len(b)))
    table(dest/'position_bias.csv',bias)
    return metrics
