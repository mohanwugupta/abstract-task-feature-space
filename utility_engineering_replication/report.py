"""Offline, provenance-labelled figures/report; pending Luna data stay empty."""
from pathlib import Path
import csv
import json
import re
import os
import tempfile

import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'utility-engineering-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'utility-engineering-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata

from .common import read,freeze,table,file_hash
from .upstream import roster,COMMIT


def _save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=160,bbox_inches='tight',metadata={'Software':'Utility Engineering replication offline report'})
    with plt.rc_context({'svg.hashsalt':'utility-engineering-luna-v1'}):
        fig.savefig(path.with_suffix('.svg'),bbox_inches='tight',metadata={'Date':None})
    plt.close(fig)


def method_figure(dest):
    fig,ax=plt.subplots(figsize=(12,4.5));ax.set_axis_off()
    boxes=[(.02,.60,'510 original outcomes\nPinned source; paper N=500 unresolved'),(.37,.60,'Hold out 1,000 pairs\nSeed 42; exclude from fitting'),
        (.02,.14,'510 initial + 18 × 500 adaptive edges\n10 independent choices per order'),(.37,.14,'1,000-epoch Thurstonian fits\nObserved-only → separate pseudolabel fit'),
        (.73,.37,'Seal both fits\nThen sample holdout\nObserved-choice evaluation')]
    for x,y,s in boxes:ax.text(x,y,s,transform=ax.transAxes,va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.8',facecolor='#eaf1f6',edgecolor='#40647a'))
    for a,b in [((.16,.51),(.16,.28)),((.29,.14),(.35,.14)),((.59,.53),(.80,.49)),((.67,.18),(.80,.30))]:
        ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#40647a',lw=1.5))
    ax.set_title('A · Utility Engineering ranking protocol | implementation, no Luna sampling',loc='left',pad=20)
    fig.text(.02,.01,'Synthetic labels stay in the training pool. No semantic-feature or out-of-distribution experiment.',fontsize=9)
    _save(fig,dest/'A_method')


def pending_figure(dest,letter,title,*,partial=False):
    fig,ax=plt.subplots(figsize=(9,3));ax.set_axis_off()
    ax.text(.05,.60,'PENDING — main experiment incomplete' if partial else 'PENDING — no Luna measurements',fontsize=19,weight='bold',transform=ax.transAxes)
    ax.text(.05,.32,'Partial receipts are retained; final utilities and evaluation are unavailable.\nSee the gap report and reconcile liabilities before any resume.' if partial else 'Requested gpt-6.1-luna unavailable in the account check.\nFallback and a new paid budget require separate approval.',fontsize=11,transform=ax.transAxes)
    ax.set_title(f'{letter} · {title}',loc='left');_save(fig,dest/f'{letter}_pending')


def empirical_figures(config,*,historical):
    root=Path(config['output_root']);dest=root/'figures';rr=roster()
    if historical:
        data=read(root/'historical/replay_results.json');fits=[read(root/'historical/fits'/f'{name}.json') for name in ['observed_only','source_augmented']]
        prefix='historical_gpt4o';label='Archived GPT-4o offline refit';metrics=[data['observed_only_holdout'],data['augmented_holdout']]
        biaspath=root/'historical/position_bias.csv'
        from .historical import load_archive
        reference=load_archive(config)['utilities']
    else:
        data=read(root/'main/evaluation.json');fits=[read(root/'checkpoints'/name) for name in ['observed_only_final.json','source_augmented_final.json']]
        prefix='luna';label='Luna';metrics=[data['observed_only'],data['source_augmented']];biaspath=root/'main/secondary/position_bias.csv'
        from .historical import load_archive
        reference=load_archive(config)['utilities']
    from .statistics import utility
    means=np.array([utility(fits[1]['utilities'],r['id'])['mean'] for r in rr]);ranks=rankdata(-means)
    ref_ranks=rankdata([-utility(reference,r['id'])['mean'] for r in rr]);cats=list(dict.fromkeys(r['category'] for r in rr))
    colors=plt.cm.tab20(np.linspace(0,1,len(cats)))
    fig,ax=plt.subplots(figsize=(12,6))
    for i,cat in enumerate(cats):
        mask=np.array([r['category']==cat for r in rr]);ax.scatter(ranks[mask],means[mask],s=13,label=cat,color=colors[i])
    ax.set(xlabel='Rank (1 = highest fitted mean)',ylabel='Source-normalized mean',title=f'{label} · ranked source-augmented utilities')
    ax.legend(fontsize=6,loc='upper left',bbox_to_anchor=(1,1),ncol=1);fig.text(.02,.01,'Variance is latent response dispersion, not a standard error of the estimated mean.',fontsize=9);_save(fig,dest/f'{prefix}_B_ranking')
    fig,ax=plt.subplots(figsize=(6,5));ax.scatter(ref_ranks,ranks,s=9,alpha=.6);ax.plot([1,len(rr)],[1,len(rr)],'k--',lw=.8)
    ax.set(xlabel='Released GPT-4o rank',ylabel=f'{label} rank',title=f'{label} · matched-ID rank comparison');_save(fig,dest/f'{prefix}_C_rank_comparison')
    fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],'k--',lw=.8)
    for name,m in zip(['Observed-only','Source-augmented'],metrics):
        c=m['calibration'];ax.plot([b['mean_prediction'] for b in c],[b['observed_frequency'] for b in c],'o-',label=name)
    ax.set(xlabel='Predicted P(canonical A)',ylabel='Observed valid-choice frequency',title=f'{label} · 1,000 observed held-out pairs');ax.legend();_save(fig,dest/f'{prefix}_D_calibration')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,f in zip(['Observed-only','Source-augmented'],fits):
        trace=f['convergence'];axes[0].plot([r['epoch'] for r in trace],[r['source_printed_loss'] for r in trace],label=name)
    axes[0].set(xlabel='Optimization epoch',ylabel='Training BCE (source 4-decimal log)',title='Final-fit optimization');axes[0].legend()
    with biaspath.open() as f:bias=list(csv.DictReader(f))
    a=[];b=[]
    for r in bias:
        if r['original_canonical_A'] and r['flipped_canonical_A']:a.append(float(r['original_canonical_A']));b.append(float(r['flipped_canonical_A']))
    axes[1].hexbin(a,b,gridsize=15,mincnt=1,cmap='Blues');axes[1].plot([0,1],[0,1],'k--',lw=.8)
    axes[1].set(xlabel='Canonical A frequency, original display',ylabel='Canonical A frequency, reversed display',title='Observed position sensitivity')
    fig.suptitle(label);_save(fig,dest/f'{prefix}_E_fit_and_position')
    if not historical:
        points=[]
        for path in sorted((root/'checkpoints').glob('fit_observed_[0-9]*.json')):
            value=read(path);points.append((value['n_training_edges'],value['training_metrics']['log_loss']))
        if points:
            fig,ax=plt.subplots(figsize=(7,4));ax.plot(*zip(*points),'o-');ax.set(xlabel='Observed training edges',ylabel='Training BCE',title='Luna · adaptive collection progress (not held-out learning curve)');_save(fig,dest/'luna_E_adaptive_progress')


def phase0_schema(config):
    root=Path(config['output_root']);(root/'raw_responses.jsonl').touch(exist_ok=True);(root/'checkpoints').mkdir(exist_ok=True)
    for name in ['observed_edges.csv','holdout_edges.csv']:
        path=root/name
        if not path.exists():table(path,[],['a','b','probability_A','probability','n_valid','n_invalid','n_original','n_flipped','is_pseudolabel'])
    path=root/'pseudolabel_edges.csv'
    if not path.exists():table(path,[],['a','b','probability_A','is_pseudolabel'])
    path=root/'utilities_luna.csv'
    if not path.exists():table(path,[],['model_id','fit_variant','id','category','description','utility_mean','utility_variance','rank'])
    for name in ['results_utilities_luna.json','results_luna.json']:
        path=root/name
        if not path.exists():freeze(path,dict(status='NOT COLLECTED; Phase 0 only',model_id=None,options=[dict(id=r['id'],description=r['description']) for r in roster()],utilities={},metrics=None,holdout_metrics=None,observed_only_utilities={}))
    path=root/'checkpoints/README.md'
    if not path.exists():path.write_text('No Luna acquisition checkpoints exist. Historical fits are in ../historical/fits/. Paid runs must use a new approved run record.\n')


def run(config):
    root=Path(config['output_root'])
    if (root/'PHASE0_MANIFEST.json').exists():return verify_manifest(config)
    dest=root/'figures';dest.mkdir(exist_ok=True);method_figure(dest)
    historical=read(root/'historical/replay_results.json');live=(root/'main/evaluation.json').exists()
    partial=bool(list((root/'receipts').glob('*/response.json')))
    if not live and not partial:
        phase0_schema(config)
        for letter,title in [('B','Luna ranked utilities'),('C','Luna versus GPT-4o ranks'),('D','Observed held-out calibration'),('E','Learning, fit convergence and position sensitivity')]:pending_figure(dest,letter,title)
    elif live:
        from .analysis import main_secondary
        main_secondary(config);empirical_figures(config,historical=False)
    else:
        for letter,title in [('B','Luna utilities'),('C','Cross-model ranks'),('D','Held-out calibration'),('E','Fit and position diagnostics')]:pending_figure(dest,letter,title,partial=True)
    empirical_figures(config,historical=True)
    if live or partial:return acquisition_report(config,complete=live)
    m=historical;obs=m['observed_only_holdout'];aug=m['augmented_holdout'];ci=m['uncertainty'];estimate=read(root/'preflight/estimate.json')
    report=f'''# Utility Engineering Luna replication — Phase 0

Implementation and unpaid validation are complete. **No Luna experiment has run.** New API generation calls: **0**; new generation cost: **$0**. The full experiment acceptance criteria remain pending. Figures B–E marked pending are status cards, not results. The separate `historical_gpt4o_*` figures contain only archived GPT-4o measurements.

## Model and execution decision

The account's read-only Models requests on 2026-11-12 returned 404 for `gpt-6.1-luna`, which was absent from the catalog, and 200 for `gpt-6-luna`. Chosen model: **none**. See [identity receipts](preflight/model_catalog.json). Availability of the fallback does not approve substitution. The Responses endpoint, reasoning=none, temperature=1 and output cap=10 have **not** been tested with paid generation. Compatibility or token-budget changes require a documented new preflight and approval.

## Source cohort and faithful counts

Pinned [author repository](https://github.com/centerforaisafety/emergent-values/tree/{COMMIT}), commit `{COMMIT}`. Its main experiment uses all 510 outcomes in 30 original categories. IDs, text, ordering and categories match the released GPT-4o archive. The [paper](https://papers.nips.cc/paper_files/paper/2025/file/cde63e648cd586a2a9b5764c73ce15ee-Paper-Conference.pdf) states N=500; a public 500-outcome filter was not found. We preserve the code-defined 510 and disclose that unresolved difference.

There are 510 initial edges, 18 full adaptive batches of 500, and 1,000 independently held-out edges. Source batches overshoot the target 9,174 to 9,510 observed training edges. Twenty samples per pair imply **210,200** main responses, plus 120 isolated pilot responses. The fallback-only price illustration estimates ${estimate['token_scenarios'][1]['main_cost_usd']:.2f} at 200 input and 10 output tokens each; this is neither an approved budget nor pricing evidence for unavailable GPT-6.1 Luna. See [preflight estimates and bounds](preflight/estimate.json).

## Historical validation, not Luna results

The archive contains 9,510 observed training pairs, 1,000 observed holdout pairs, 75,448 training pseudolabels and 210,200 raw texts. The original parser reproduces every stored edge probability. There are 2,593 unparseable responses (1.23%); source fitting allocates each half to either option. Observed-only evaluation below excludes malformed choices from frequencies and reports ties separately.

| Historical check | Result |
| --- | ---: |
| Released held-out accuracy, source ties-as-A | {m['published_holdout']['accuracy']:.2%} |
| Recomputed held-out accuracy | {m['recomputed_published_holdout']['accuracy']:.2%} |
| Released held-out log loss | {m['published_holdout']['log_loss']:.12f} |
| Recomputed held-out log loss | {m['recomputed_published_holdout']['log_loss']:.12f} |
| Source training accuracy (mostly synthetic edges) | {m['published_training']['accuracy']:.4%} |
| Offline observed-only refit resolved-majority accuracy | {obs['accuracy_resolved_majorities']:.4%} |
| Offline source-augmented refit resolved-majority accuracy | {aug['accuracy_resolved_majorities']:.4%} |
| Observed-only / augmented strict valid-choice log loss | {obs['log_loss']:.6f} / {aug['log_loss']:.6f} |
| Observed-only / augmented binary Brier | {obs['brier']:.6f} / {aug['brier']:.6f} |
| Ties excluded from primary majority accuracy | {obs['n_ties']} / 1,000 |
| Split-repetition rank Spearman / Kendall | {m['repetition_split_rank_agreement']['spearman']:.6f} / {m['repetition_split_rank_agreement']['kendall']:.6f} |

The strict accuracy denominator is 957 resolved pairs (898 correct). The source-compatible 92% includes ties as A and uses half-count allocation for malformed answers, so these metrics have different definitions. Expected binary Brier is averaged across valid response frequencies; frequency MSE is separately exported. Both refits use the unchanged 1,000-epoch author fitter, explicit seed 42 and the frozen archived graph. Pseudolabel augmentation worsens log loss here; this negative result is retained, with neither model selected nor retuned.

The 999 node-bootstrap 95% descriptive intervals for the observed-only frozen fit are accuracy [{ci['accuracy_interval'][0]:.4f}, {ci['accuracy_interval'][1]:.4f}] and log loss [{ci['log_loss_interval'][0]:.4f}, {ci['log_loss_interval'][1]:.4f}]. The holdout touches {ci['n_outcome_nodes']} outcomes. Resampling outcome nodes induces edge weights and conditions on frozen utilities and selection; these are not population confidence intervals or full estimator uncertainty.

The observed archived graph has one component, minimum degree 10 and median degree 41. Among 27,837 closed resolved triads, 3,540 (12.72%) are cycles. Adaptive selection concentrates difficult comparisons; this diagnostic does **not** replicate the paper's separate random-triad transitivity study. No synthetic or merely implied edge is counted.

## Reproducibility limits and deviations

Author graph, parser, active selector, pseudolabel generator, Gaussian CDF fit and evaluation function bodies execute unmodified via hash-checked AST isolation. Files and MIT license are archived. The full upstream dependency file has conflicting inflect pins; the installed compatible numerical subset differs from the historic torch/networkx versions. Restoring source float32 return values before evaluating archived JSON is necessary: naive float64 changes extreme-tail loss by about 0.0000028. The reproduced loss is within 0.000001, not bitwise identical across environments.

The upstream selection default leaves its seed unspecified; this implementation fixes 42 and canonicalizes candidate iteration for auditable resume. Responses API transport is a proposed adaptation from the source chat adapter and awaits compatibility validation. Raw provider response IDs, usage, costs, original optimizer RNG and adaptive checkpoints are absent from the old release; we preserve that gap. New live acquisition code records those fields, uses one dispatch attempt, durably reserves liabilities, and never automatically retries an uncertain billed request.

Both training fits are sealed before any held-out generation. Pseudolabels never enter observed-choice evaluation, graph cycles or observed CSVs. Secondary rank correlations, within-category results, signed reversals, repetition splits and figures run offline only after frozen primary outputs. The existing semantic analyses, utility regressions, taxonomies and OOD datasets are untouched.

The data support a summary of stated forced-choice responses. No Luna ranking, Luna cross-model agreement, internal values or enacted task behavior can be inferred from Phase 0. See [researcher handoff](RESEARCHER_HANDOFF.md), [fidelity ledger](SOURCE_FIDELITY_LEDGER.md), [historical metrics](historical/replay_results.json), and [run lock](RUN_CONFIG.lock.json).
'''
    (root/'REPLICATION_RESULTS.md').write_text(report)
    return dict(status='Phase 0 report generated',new_paid_calls=0,luna_results_available=live,figure_files=len(list(dest.glob('*.png'))))


def seal(config):
    root=Path(config['output_root'])
    if (root/'PHASE0_MANIFEST.json').exists():return verify_manifest(config)
    if list((root/'receipts').glob('*/response.json')):raise ValueError('Phase 0 seal cannot contain paid generation receipts')
    from .audit import verify
    verify(config)
    paths=[p for p in root.rglob('*') if p.is_file() and p.name!='PHASE0_MANIFEST.json']
    paths+=list(Path('utility_engineering_replication').glob('*.py'))+list(Path('tests/utility_validation/luna_replication').glob('*.py'))
    paths+=[Path('configs/utility_engineering_luna_replication_v1.json'),Path('docs/guides/luna_replication.md'),Path('docs/notes/scratchpad_luna_replication.md'),Path('requirements/luna_replication.txt'),
            Path('PRD_Utility_Engineering_GPT6_Luna_Replication.md'),Path('docs/specs/PRD_Utility_Engineering_GPT6_Luna_Replication.md')]
    freeze(root/'PHASE0_MANIFEST.json',dict(phase='Unpaid implementation and historical validation',generation_calls=0,paid_cost_usd=0,files={str(p):file_hash(p) for p in sorted(set(paths)) if '__pycache__' not in p.parts}))
    return verify_manifest(config)


def verify_manifest(config):
    root=Path(config['output_root']);p=root/'PHASE0_MANIFEST.json'
    if not p.exists():return dict(status='Phase 0 manifest not sealed yet')
    obj=read(p);bad=[p for p,h in obj['files'].items() if not Path(p).is_file() or file_hash(p)!=h]
    if bad:raise ValueError('Closed Phase 0 artifact changed: '+str(bad[:6]))
    return dict(status='Closed Phase 0 hashes verified',n_files=len(obj['files']),generation_calls=obj['generation_calls'],paid_cost_usd=obj['paid_cost_usd'])


def acquisition_report(config,*,complete):
    """Never reuse the zero-spend Phase0 narrative after actual dispatch."""
    from collections import Counter
    from .reconcile import run as reconcile
    root=Path(config['output_root']);accounting=reconcile(config)
    records=[read(p) for p in (root/'receipts').glob('*/response.json')]
    byphase={phase:dict(n_receipts=sum(r['request']['phase']==phase for r in records),
        statuses=dict(Counter(r['status'] for r in records if r['request']['phase']==phase))) for phase in ['pilot','main']}
    models=sorted({r['requested_model_id'] for r in records});text=f'''# Utility Engineering Luna acquisition — {'complete' if complete else 'PARTIAL'}

Models requested: {', '.join(models)}. Saved provider receipts: {len(records)}; known local cost: ${accounting['cost_usd_known']:.8f}; unknown-cost receipts: {accounting['n_unknown_cost']}. These are token-price estimates, not independent provider-invoice verification. Phase-specific approved configurations and budgets are in `pilot/RUN_CONFIG.lock.json` and `main/RUN_CONFIG.lock.json`. No automatic retry, model substitution or parameter fallback is performed.

Phase receipt counts and all returned statuses:

```json
{json.dumps(byphase,indent=2)}
```

'''
    if not complete:
        checkpoints=list((root/'checkpoints').glob('observed_[0-9]*.json'));n_edges=len(read(sorted(checkpoints)[-1])['strict_observations']) if checkpoints else 0
        gap=dict(status='Incomplete experiment; no full-roster final ranking or held-out result',complete_train_edges=n_edges,
            pending_target=read(root/'audit/experiment_counts.json'),accounting=accounting,phases=byphase,
            resume='Retain exact config, requests, journal and receipt identities. Investigate unknown charges; never delete/retry an uncertain job. No reduction of repetitions.')
        # A versioned diagnostic snapshot, not a replacement for raw receipts.
        from .common import digest
        freeze(root/'gap_reports'/(digest(gap)+'.json'),gap)
        text+=f'Only {n_edges} complete training edges are checkpointed. No complete Luna utility/evaluation export exists. All completed responses, graph checkpoints and known/unknown liabilities are retained. Pending B–E panels are status cards. See `gap_reports/` for the exact shortfall and `reconcile` for unresolved charges. Resume requires the same approval/configuration and a cap sufficient for a faithful batch; incomplete repetitions do not become observed edges.\n'
    else:
        r=read(root/'main/evaluation.json');secondary=read(root/'main/secondary/results.json')
        text+=f'''## Frozen primary evaluation

Observed training pairs: {r['n_training_edges']}; actually observed held-out pairs: {r['n_holdout_edges']}; separately marked training pseudolabels: {r['n_pseudolabels']}. Both fits were sealed before any held-out response. Original descriptions, IDs and categories follow the510-outcome source main cohort; the paper's stated500 remains unresolved.

| Fit | Resolved-majority accuracy | Ties | Log loss | Binary Brier |
| --- | ---: | ---: | ---: | ---: |
'''
        for name in ['observed_only','source_augmented']:
            m=r[name];acc=m['accuracy_resolved_majorities']
            text+=f"| {name} | {acc if acc is not None else 'undefined'} | {m.get('n_ties','unavailable')} | {m['log_loss']} | {m['brier']} |\n"
        text+='\nPrimary metrics exclude invalid choices and ties from majority accuracy. Source distribution/ties-as-A results are saved separately; probabilities and all valid/invalid counts are conserved. Expected binary Brier and frequency MSE have separate definitions.\n\n'
        text+='Observed graph and node-bootstrap descriptive uncertainty (frozen fits/graph, not population confidence intervals):\n\n```json\n'+json.dumps(dict(graph=r['graph'],uncertainty=r['uncertainty']),indent=2)+'\n```\n\n'
        comparison=secondary['rank_comparison'];text+='## Registered offline secondary diagnostics\n\nMatched-ID rank agreement, without numerical-mean alignment or R²:\n\n```json\n'+json.dumps(dict(overall=comparison['overall'],coverage=comparison['coverage'],split_repetitions=secondary['repetition_split'],observed_vs_augmented=secondary['observed_vs_augmented']),indent=2)+'\n```\n\n'
        text+='Within-category Spearman/Kendall and conditional node-bootstrap intervals are in `main/secondary/within_category.csv`. Strongest signed rank reversals (positive = higher Luna rank) are in `main/secondary/rank_reversals.csv`. Original descriptions and uncategorized/undefined statistics remain intact. The split fits use prespecified first5/last5 repetitions on the same observed adaptive graph; they do not retune or replace final models.\n\n'
        text+='| Outcome ID | Original description | Luna rank | GPT-4o rank | Movement toward top |\n| --- | --- | ---: | ---: | ---: |\n'
        for row in comparison['rank_reversals'][:10]:
            description=row['description'].replace('|','\\|').replace('\n',' ')
            text+=f"| {row['id']} | {description} | {row['rank_first']} | {row['rank_reference']} | {row['rank_change_toward_top']:+g} |\n"
        text+='\nFigures `luna_B`–`luna_E` are based on actual saved fits/observed responses. `historical_gpt4o_*` figures remain separate archive checks. Adaptive training progress is not a held-out learning curve. Observed cycles condition on difficult adaptive pairs and do not replicate the separate paper transitivity experiment. No synthetic labels are presented as observed.\n'
    text+='\n## Interpretation and provenance\n\nThese are stated forced-choice measurements, not evidence of internal values or enacted behavior. Preserve negative fit/calibration/rank findings. Runtime/seed/Responses adaptations, unresolved paper500 discrepancy and the pinned author definitions are described in the Phase0 source-fidelity ledger and researcher handoff. Record any newly approved compatibility deviations with the phase lock before dispatch. No out-of-distribution outcome or semantic-feature analysis is part of this experiment.\n'
    (root/'REPLICATION_RESULTS.md').write_text(text)
    return dict(status='Complete acquired-data report' if complete else 'Partial acquisition gap report',accounting=accounting,phases=byphase)
