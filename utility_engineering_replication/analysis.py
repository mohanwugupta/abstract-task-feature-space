"""Offline secondary analyses, never used to select samples or tune a model."""
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata,spearmanr,kendalltau

from .common import read,freeze,table
from .statistics import rank_comparison,utility
from .upstream import roster


def compare_ranks(first,second,rr,*,repetitions=999,seed=42):
    matched=[r for r in rr if (r['id'] in first or str(r['id']) in first) and (r['id'] in second or str(r['id']) in second)]
    x=np.array([utility(first,r['id'])['mean'] for r in matched]);y=np.array([utility(second,r['id'])['mean'] for r in matched])
    rng=np.random.default_rng(seed)
    def summary(rows):
        out=rank_comparison(first,second,rows);indices=[matched.index(r) for r in rows]
        if len(rows)<3:return dict(out,spearman_interval=None,kendall_interval=None)
        aa=x[indices];bb=y[indices];ss=[];kk=[]
        for _ in range(repetitions):
            draw=rng.integers(len(rows),size=len(rows));a=aa[draw];b=bb[draw]
            if np.ptp(a)==0 or np.ptp(b)==0:continue
            ss.append(float(spearmanr(a,b).statistic));kk.append(float(kendalltau(a,b).statistic))
        return dict(out,spearman_interval=np.quantile(ss,[.025,.975]).tolist() if ss else None,
            kendall_interval=np.quantile(kk,[.025,.975]).tolist() if kk else None)
    a=rankdata(-x,method='average');b=rankdata(-y,method='average')
    reversals=[dict(r,rank_first=float(a[i]),rank_reference=float(b[i]),rank_change_toward_top=float(b[i]-a[i])) for i,r in enumerate(matched)]
    groups=defaultdict(list)
    for r in matched:groups[r['category']].append(r)
    return dict(overall=summary(matched),within_category=[dict(category=c,**summary(rows)) for c,rows in sorted(groups.items())],
        rank_reversals=sorted(reversals,key=lambda r:(-abs(r['rank_change_toward_top']),r['id'])),
        coverage=dict(matched=len(matched),requested=len(rr)),uncertainty='Outcome-node bootstrap of matched fixed rankings, separately within categories. Conditional on fitted estimates; no uncertainty from acquisition or utility fitting. Finite roster, descriptive sensitivity only.',repetitions=repetitions)


def main_secondary(config):
    """Reconstruct stability/position/rank diagnostics from saved main data only."""
    from .historical import load_archive
    from .fitting import fit
    from .protocol import aggregate,parse
    root=Path(config['output_root']);dest=root/'main/secondary';dest.mkdir(parents=True,exist_ok=True)
    if not (root/'main/evaluation.json').exists():return dict(status='not run; no Luna data')
    output=dest/'results.json'
    if output.exists():return read(output)
    obs=read(root/'checkpoints/observed_only_final.json')['utilities'];aug=read(root/'checkpoints/source_augmented_final.json')['utilities']
    comparison=compare_ranks(aug,load_archive(config)['utilities'],roster(),repetitions=config['bootstrap_repetitions'])
    checkpoints=sorted((root/'checkpoints').glob('observed_[0-9]*.json'));final=read(checkpoints[-1])
    train=final['strict_observations'];held=read(root/'main/batches/holdout_observations.json')
    fits={};g=final['graph'];options=[dict(id=r['id'],description=r['description']) for r in roster()]
    for name,sl in [('first_half',slice(0,5)),('second_half',slice(5,10))]:
        edges=[]
        for r in train:
            cc=aggregate([parse(t) for t in r['original_responses'][sl]],[parse(t) for t in r['flipped_responses'][sl]])
            edges.append(dict(a=r['a'],b=r['b'],probability_A=cc['source_probability_A']))
        path=dest/(name+'.json');value=read(path) if path.exists() else fit(options,edges,holdout=g['holdout_edge_indices'],seed=config['seed'],epochs=config['fit_epochs'],learning_rate=config['learning_rate'])
        freeze(path,value);fits[name]=value
    bias=[]
    for r in train+held:
        a=[parse(t) for t in r['original_responses']];b=[parse(t) for t in r['flipped_responses']]
        va=a.count('A')+a.count('B');vb=b.count('A')+b.count('B')
        bias.append(dict(a=r['a'],b=r['b'],original_canonical_A=a.count('A')/va if va else None,flipped_canonical_A=b.count('B')/vb if vb else None,
            n_valid_original=va,n_valid_flipped=vb,split='train' if r in train else 'holdout'))
    table(dest/'position_bias.csv',bias);table(dest/'rank_reversals.csv',comparison['rank_reversals']);table(dest/'within_category.csv',comparison['within_category'])
    result=dict(rank_comparison=comparison,observed_vs_augmented=rank_comparison(obs,aug,roster()),
        repetition_split=rank_comparison(fits['first_half']['utilities'],fits['second_half']['utilities'],roster()),
        limitations='Split fits condition on the same adaptive graph. Neither categories nor held-out accuracy selected a model or changed the frozen final fits.')
    freeze(output,result);return result
