"""Render readable appendix tables from already-computed, sealed results.

Presentation only: never fits, selects, reads released targets, or dispatches API
requests. The underlying statistical implementation remains method-sealed.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil

from feature_space_pilot.io import file_hash, digest
from feature_space_pilot.utility_validation.storage import freeze

ROOT=Path('artifacts/utility_method_appendix_v2')


def read(p): return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))


def fmt(v,d=4): return '—' if v is None else f'{float(v):.{d}f}'
def md(headers,values):
    return '\n'+'| '+' | '.join(headers)+' |\n| '+' | '.join('---' for _ in headers)+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in r)+' |' for r in values)+'\n'


def clarify_saturation_figure(dest,measures):
    """Presentation only: use the already-computed point estimates/intervals."""
    import os
    os.environ.setdefault('MPLCONFIGDIR','/tmp/utility-method-appendix-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'utility-method-appendix-v2','axes.spines.top':False,'axes.spines.right':False})
    source=[r for r in rows(dest/'figure_source_rows.csv') if r['figure']=='B']
    fig,axs=plt.subplots(1,3,figsize=(14,4.5));caption_ns=[]
    for j,arm in enumerate(('C8x2','C8x4','C16x2','C8+8x2')):
        rr=sorted([r for r in source if r['arm']==arm],key=lambda r:int(r['depth'])); x=[int(r['depth']) for r in rr]; m=[float(r['value']) for r in rr]; n=[int(r['n_outcomes']) for r in rr]
        axs[0].plot(x,m,'o-',label=arm+' (N='+','.join(map(str,n))+')')
        axs[0].fill_between(x,[float(r['low']) for r in rr],[float(r['high']) for r in rr],alpha=.12)
        for depth,v,count in zip(x,m,n):
            if depth>=24: axs[0].annotate('n='+str(count),(depth,v),xytext=(3,-15),textcoords='offset points',fontsize=8)
        caption_ns.append(arm+': '+', '.join(str(d)+'→'+str(c) for d,c in zip(x,n)))
        qq=[r for r in measures if r['arm']==arm];mean=lambda k:sum(float(r[k]) for r in qq)/len(qq)
        axs[1].bar(j,mean('unsupported_fraction'),color='#698baa');axs[2].scatter(mean('cost_usd'),mean('grounded_yield'),s=65)
        axs[2].annotate(arm,(mean('cost_usd'),mean('grounded_yield')),xytext=(4,4),textcoords='offset points',fontsize=8)
    axs[0].legend(fontsize=7.5);axs[0].set(xlabel='Native propositions sampled; conditional on reaching depth',ylabel='Grounded distinct property clusters',title='S24 conditional saturation; N varies')
    axs[1].set_xticks(range(4),('8×2','8×4','16×2','8+8×2'));axs[1].set(ylabel='Unsupported / contradictory fraction',title='AI-coded validity')
    axs[2].set(xlabel='Incremental generation USD / outcome',ylabel='Grounded distinct property clusters',title='Receipt reuse: zero new baseline cost')
    fig.tight_layout()
    for ext in ('svg','pdf','png'):
        path=dest/'figures'/('Figure_B_measurement.'+ext);prior=path.with_name('Figure_B_measurement_machine_draft.'+ext)
        if not prior.exists():shutil.copyfile(path,prior)
        fig.savefig(path,dpi=220,bbox_inches='tight')
    plt.close(fig)
    return '; '.join(caption_ns)


def main():
    dest=ROOT/'appendix'; p=dest/'APPENDIX_METHOD_VALIDATION.md'
    text=p.read_text(); source_copy=dest/'APPENDIX_METHOD_VALIDATION_machine_draft.md'
    source_copy.write_text(text)
    protocol=read(ROOT/'elicitation/selected_protocol.json')
    measures=rows(ROOT/'semantic_review/arm_measures.csv'); by=defaultdict(list)
    exact_ns=clarify_saturation_figure(dest,measures)
    for r in measures: by[r['arm']].append(r)
    stats=[]
    for arm in ('C8x2','C8x4','C16x2','C8+8x2'):
        rr=by[arm]; mean=lambda k:sum(float(r[k]) for r in rr)/len(rr)
        eligible='historical baseline' if arm=='C8x2' else str(next(r['eligible'] for r in protocol['comparisons'] if r['arm']==arm))
        stats.append([arm,fmt(mean('n_features'),2),fmt(mean('grounded_yield'),2),fmt(mean('nonparaphrase_yield'),2),fmt(mean('unsupported_fraction'),3),fmt(mean('semantic_jaccard'),3),eligible])
    replacement='Semantic selection: **'+protocol['selected']+'**, using no utility information. The table reports outcome means across the 24 source categories.'
    replacement+=md(['Arm','Native propositions','Grounded clusters','Non-paraphrase clusters','Unsupported fraction','Cross-run Jaccard','Passed gate'],stats)
    replacement+='\nThe selected arm increased grounded yield by '+fmt(protocol['comparisons'][-1]['grounded_yield']['estimate'],2)+' properties/outcome (95% paired category-block interval '+fmt(protocol['comparisons'][-1]['grounded_yield']['low'],2)+' to '+fmt(protocol['comparisons'][-1]['grounded_yield']['high'],2)+'). The C8×4 and C16×2 failures remain part of the result. Conservative matching may split real paraphrases; the exact alternative counts and every member/signature judgment are available for inspection. The independent-sampling and long-list arms often produced more propositions, but that did not make them valid winners.\n'
    start=text.index('Semantic selection: '); end=text.index('\n\n![Figure B]',start); text=text[:start]+replacement+text[end:]
    decision=read(ROOT/'representation/selected_candidate.json')
    marker='Selection result: '; start=text.index(marker); end=text.index('\n\nControls include',start)
    text=text[:start]+marker+'**'+decision['selected']+' (baseline fallback)**. B0 had the lowest D60 MAE; the richer elicitation and weighting variants did not improve it. The one-category-standard-error band was '+fmt(decision['one_category_standard_error'])+'. No extra model search was opened after this result.'+text[end:]
    dev=rows(ROOT/'representation/development_metrics.csv')
    devtable=md(['D60 method (MPNet)','MAE','R²','Spearman','Null mean MAE','Permutation tail p'],[[r['method'],fmt(r['mae']),fmt(r['r2']),fmt(r['spearman']),fmt(r['null_mean_mae']),fmt(r['permutation_tail_p_mae'],3)] for r in dev])
    marker='## Prospective prediction and uncertainty'; text=text.replace(marker,'### All D60 development comparisons\n\nThese are nested category OOF estimates on the reused development cohort. Negative R² is retained. Paired intervals and every fitted K/alpha choice are in the representation artifacts. The prose control aligned to fallback B0 is `baseline_prose_pca`; the original selected-arm prose results remain separately visible.\n'+devtable+'\n'+marker)
    scores=read(ROOT/'validation/scores.json')
    dataset=read('data/utility_validation/source_manifest.json')
    text=text.replace('## Development history and preserved negative results','The archived data release is `'+dataset['release_revision']+'`; source code commit and archive-member hashes are retained in the existing [data registry](../../../data/utility_validation/README.md). The GPT-4o utility member is `options_hierarchical/gpt-4o/results_utilities_gpt-4o.json`.\n\n## Development history and preserved negative results')
    old_reason='Hold for predictive measurement failure: the sealed feature method does not improve paired MAE estimates against both original text and training mean. Preserve the result; do not retune V120.'
    new_reason='Hold for the unresolved incremental-prediction criterion: the frozen feature-PCA method does not demonstrate an MAE advantage over original text. The interval is compatible with either direction; this is not proof that features are intrinsically worse. Preserve the result and do not retune V120.'
    text=text.replace(old_reason,new_reason)
    start=text.index('{"n_validation"') if '{"n_validation"' in text else -1
    # The generator's in-memory JSON key order is not a scientific interface.
    begin=text.index('V120 generation is permitted only after:') if 'V120 generation is permitted only after:' in text else -1
    anchor='No V120 result changes methods, sample IDs, QA or feature interpretation.\n\n'
    start=text.index(anchor)+len(anchor); end=text.index('\n\nThe primary contrast is',start)
    prospective='The one-time V120 evaluation included **120 outcomes in '+str(scores['n_categories'])+' source categories**. B0 was frozen as fallback, so there is **no improved-versus-self primary contrast**. Each row below uses one model fitted on D60, not category-specific scores.\n'
    prospective+=md(['V120 embedding / method','MAE (95% category-block interval)','R²','Spearman','Kendall'],[[r['embedding']+' / '+r['method'],fmt(r['mae'])+' ['+fmt(r['intervals']['mae']['low'])+', '+fmt(r['intervals']['mae']['high'])+']',fmt(r['r2']),fmt(r['spearman']),fmt(r['kendall'])] for r in scores['metrics']])
    prospective+='\nThe secondary paired contrasts below use candidate-minus-comparator absolute error; negative values favor the frozen candidate. Intervals are descriptive category-block bootstraps, and the secondary comparisons are not multiplicity-adjusted.\n'
    prospective+=md(['Secondary comparator','Paired MAE difference','95% interval'],[[r['comparator'],fmt(r['estimate']),'['+fmt(r['low'])+', '+fmt(r['high'])+']'] for r in scores['secondary']])
    prospective+='\nThe unweighted feature-mean control had a smaller prospective point MAE than the frozen PCA candidate. It remains a descriptive control; it was not promoted after seeing V120. Released utility means are treated as fixed targets: category bootstraps do not propagate source utility-estimation variance or graph-fitting uncertainty. The reported intervals are conditional on the released estimates.\n'
    text=text[:start]+prospective+text[end:]
    behavior=read(ROOT/'validation/behavior.json'); a=behavior['agreement']; tri=behavior['triads']['summary']; graph=behavior['graph']
    btext=f"\nProspective observed graph: {graph['observed_edges']} observed edges, {graph['holdout_edges']} marked released holdout, {graph['pseudolabel_edges']} pseudolabel edges excluded, and {a['observed_ties']} observed majority ties. The common fitted candidate agreed on {a['conditional_correct']}/{a['conditional_denominator']} resolved, non-prediction-tied edges. Complete-triad reconstruction was {tri['fully_reconstructed_resolved_triads']}/{tri['resolved_triads']} resolved complete observed triads; observed cycles: {tri['observed_cycles']}. These edges are dependent and overlap the graph used to estimate targets. Full orientation, counts, holdout labels, intervals and triad membership are in `validation/behavior.json`, `observed_edges.csv` and `observed_triads.csv`.\n"
    text=text.replace('## Transfer decision and reproducibility',btext+'\n## Transfer decision and reproducibility')
    text=text.replace('The first S24 count-only adapter failure produced no completion requests; its records and released unused reservations are preserved.','The first S24 count-only adapter failure produced no completion requests; its records and released unused reservations are preserved. The original preservation snapshot included three files newly created for this implementation; its retained scope correction excludes only this new package, and replay verifies 2,807 actual prior files.')
    text+='\nOne V120 second-review evidence citation was not a contiguous verbatim outcome span. The strict parser rejected it; a single identical-prompt, same-model retry passed before target access. Both charged responses and the explicit receipt alias are preserved in `semantic_review/validation_review_recovery.json`. No judgment rule, model, outcome, pooling rule or prediction was changed.\n'
    text+='\nReliability pooling caps within-run duplicate credit. When a cluster has at most one sentence per independent run, this recurrence-weighted cluster formula reduces to the ordinary sentence mean. B2 can therefore differ little from B1; similar scores do not independently prove that reliability weighting improved measurement. Saturation curves condition on a list actually reaching each depth; changing Ns and the small development sample limit population-level saturation claims.\n'
    text+='\nThe present support rates should not be treated as directly comparable to earlier pilot audit rates: the sampled outcomes, rubric and AI evaluators differ. Outcome bootstraps do not cover systematic judge bias or matching error. The prose comparison concerns this frozen segmentation/control procedure, not every possible elaboration method.\n'
    text+='\n\nPresentation provenance: these tables are deterministic views of already computed CSV/JSON results. The raw machine draft is retained alongside this document. No new analysis, selection or target access occurs in the renderer.\n'
    p.write_text(text)
    handoff=dest/'RESEARCHER_DEBRIEF.md'
    handoff_text=handoff.read_text().replace(old_reason,new_reason)
    handoff_text+='''
## Exact local stage commands and retained decisions

The primary protocol selected on S24 was C8+8×2; representation selection retained B0. Do not confuse a semantic measurement improvement with a predictive improvement. The final essential prose comparator is the original-initial-call subset, `baseline_prose_pca`, exactly matched to B0. The deeper selected-arm prose comparison is also retained.

Use the module prefix `.venv/bin/python -m feature_space_pilot.utility_validation.method_appendix`:

```text
audit
measurement
plan-screen
availability --execute-live
preflight --stage screening --jobs artifacts/utility_method_appendix_v2/elicitation/screening_jobs_countfix1.json
execute --execute-live --preflight-hash HASH_FROM_FRESH_PREFLIGHT
plan-review --stage screen
plan-review-second --stage screen
select
plan-development
plan-review --stage development
plan-review-second --stage development
annotate --stage development
plan-prose --stage development
segment-prose --stage development
build --stage development
develop
freeze
plan-validation
plan-validation
plan-review --stage validation
plan-review-second --stage validation
annotate --stage validation
plan-prose --stage validation
segment-prose --stage validation
build --stage validation
predict
score
appendix
replay
```

Each plan prints its exact immutable jobs path. Paid jobs are always run through a new `preflight --stage {generation|judgment|prose} --jobs PATH` followed by `execute --execute-live --preflight-hash HASH`. Never redispatch completed/unknown jobs. The two validation planning passes are intentional: first initial lists, then continuations with their own exact parent receipts. Review-second plans require completed first reviews; annotation requires completed second reviews. All 120 IDs remain required. Existing completed scoring must not be rerun; replay reads the saved numerical results without released target access.

The source-only tests do not make empirical claims; synthetic scoring fixtures are kept in temporary test directories and never mixed with experiment artifacts. Historical semantic/actor diagnostics are reused, not rerun as independent replications. The measured outcomes are not actual assistant task choices.

For a presentation-only refresh after `appendix`, run:

```bash
PYTHONPATH=. .venv/bin/python scripts/render_utility_method_appendix.py
```
'''
    handoff_text+='\nKnown QA recovery: one original second-review citation failed strict verbatim-span validation. The one allowed identical-prompt retry passed, and `semantic_review/validation_review_recovery.json` records the receipt alias used by the unchanged annotation function. Both raw responses and costs are retained. Reproduction uses the saved frozen ratings and alias; do not redispatch the failed or completed review. The recovery command was `PYTHONPATH=. .venv/bin/python scripts/retry_utility_method_review.py --execute-live --preflight-hash cfa19b2ec53d0a160fca6dd7bc6b3a5d093335ece1f10c541a0635428ba00703`.\n'
    handoff_text+='\nPreferred repeatable publication refresh: `PYTHONPATH=. .venv/bin/python scripts/build_utility_method_appendix.py`. The original frozen writer keys its derived manifest by text alone, so a refresh after adding supplements can encounter a manifest collision. This wrapper preserves the original manifest and records a new publication version; only that specific derived-manifest collision is handled. Changes to scientific seals, source data or predictions still fail. Statistical code remains exactly as sealed before target access.\n'
    handoff.write_text(handoff_text)
    cp=dest/'APPENDIX_FIGURE_CAPTIONS.md'
    cp.write_text(cp.read_text()+'\nExact Figure B outcome Ns by native-depth→N: '+exact_ns+'. The selected continuation arm reaches 24 features on only four S24 outcomes; that point is not a 24-outcome matched-depth comparison.\n')
    for name in ('APPENDIX_METHOD_VALIDATION.md','APPENDIX_FIGURE_CAPTIONS.md','RESEARCHER_DEBRIEF.md'):
        content=(dest/name).read_text()
        content=content.replace('(figures/','(../../artifacts/utility_method_appendix_v2/appendix/figures/')
        content=content.replace('(../../../data/','(../../data/')
        (Path('docs/reports')/name).write_text(content)
    shutil.copyfile(dest/'APPENDIX_CLAIM_EVIDENCE_TABLE.csv',Path('docs/reports/APPENDIX_CLAIM_EVIDENCE_TABLE.csv'))
    files={str(p):file_hash(p) for p in dest.rglob('*') if p.is_file() and not p.name.startswith('manifest_') and p.name!='publication_manifest.json'}
    manifest=dict(files=files,renderer_hash=file_hash(Path(__file__)),source_scores_hash=file_hash(ROOT/'validation/scores.json'),statistical_changes=False)
    freeze(dest/('publication_manifest_'+digest(manifest)[:20]+'.json'),manifest)
    print('Rendered appendix and handoff from sealed source artifacts.')


if __name__=='__main__': main()
