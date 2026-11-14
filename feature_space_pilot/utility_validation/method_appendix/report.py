"""Source-driven appendix, figures, one-time evaluation and offline replay."""
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import numpy as np

from ...io import digest, file_hash
from ..storage import freeze
from ..feature_preference_validation import observed_graph, pairwise_agreement
from ..embedding_pca.preferences import agreement_summary, reconstruct_triads
from .core import read, read_targets, scores, paired_interval, table
from .live import Book


def csvrows(path):
    with Path(path).open() as f: return list(csv.DictReader(f))


def quality_summary(rows):
    return dict(native_features=len(rows),valid_clusters=len({r['cluster'] for r in rows if r['support'] in ('entailed','characteristic')}),support_counts=dict(Counter(r['support'] for r in rows)),type_counts=dict(Counter(r['kind'] for r in rows)),human_reviewers=0)


def completion_status(root):
    root=Path(root)
    expected={'registration':'audit/registration.json','measurement':'audit/measurement.json','semantic_selection':'elicitation/selected_protocol.json','development':'representation/selected_candidate.json','validation':'validation/scores.json'}
    missing=[k for k,p in expected.items() if not (root/p).exists()]
    return dict(complete=not missing,missing=missing)


def observed_behavior(pairs,predictions):
    graph=observed_graph(pairs,list(predictions)); edges=pairwise_agreement(graph['edges'],predictions)
    return dict(graph=graph,edges=edges,agreement=agreement_summary(edges),triads=reconstruct_triads(graph['edges'],predictions),scope='Common D60-trained model scale; only source-observed V120 edges; globally estimated utility graph overlaps source responses; not independent newly collected behavior')


def metric_intervals(y,p,groups, *, seed,repetitions):
    rng=np.random.default_rng(seed); groups=np.asarray(groups); unique=sorted(set(groups)); y=np.asarray(y); p=np.asarray(p)
    values=defaultdict(list)
    for _ in range(repetitions):
        ix=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(unique,len(unique),replace=True)])
        for k,v in scores(y[ix],p[ix]).items():
            if k!='n' and v is not None: values[k].append(v)
    return {k:dict(low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)),n_groups=len(unique),unit='source-category blocks') for k,v in values.items()}


def graph_interval(edges,categories,seed,repetitions):
    resolved=[r for r in edges if r['observed_direction']]
    unique=sorted(set(categories.values())); rng=np.random.default_rng(seed); vals=[]
    for _ in range(repetitions):
        multiplicities=Counter(rng.choice(unique,len(unique),replace=True)); num=den=0.
        for r in resolved:
            a=categories[r['outcome_a']]; b=categories[r['outcome_b']]
            w=multiplicities[a] if a==b else multiplicities[a]*multiplicities[b]
            credit=.5 if not r['predicted_direction'] else float(r['correct'])
            num+=w*credit; den+=w
        if den: vals.append(num/den)
    return dict(low=float(np.quantile(vals,.025)) if vals else None,high=float(np.quantile(vals,.975)) if vals else None,definition='descriptive category-vertex/pigeonhole bootstrap, both incident categories weighted; shared graph means no IID-edge inference',draws=len(vals))


def score(config):
    out=Path(config['output_root'])
    if (out/'validation/scores.json').exists(): raise ValueError('Final evaluation already exists; use replay, never reselect')
    split=read(out/'audit/split.json'); ids=split['validation']
    reg=read(out/'audit/registration.json'); source=Path(read(config['source_config'])['reconstruction_root'])
    sealed=read(out/'audit/method_freeze.json'); prediction_seal=read(out/'audit/prediction_seal.json')
    if prediction_seal['method_freeze_hash']!=file_hash(out/'audit/method_freeze.json') or any(file_hash(p)!=h for p,h in sealed['files'].items()):
        raise ValueError('Prospective method or code seal changed')
    if file_hash(source/'utilities.json')!=reg['target_file_hash']: raise ValueError('Released target bytes changed')
    rows=read(out/'validation/sealed_predictions.json')
    targets=read_targets(source/'utilities.json',ids,scope='validation',audit_root=out/'audit')
    target=dict(zip(ids,targets)); groups={r['outcome_id']:r['source_category'] for r in rows}
    models=defaultdict(dict)
    for r in rows: models[r['embedding'],r['method']][r['outcome_id']]=r['prediction']
    summary=[]; predrows=[]; contrasts=[]
    baseline=np.asarray([models['mpnet','B0'][i] for i in ids]); candidate=read(out/'audit/method_freeze.json')['candidate']
    for (embedding,name),lookup in models.items():
        if set(lookup)!=set(ids): raise ValueError('Incomplete prospective predictions')
        p=np.asarray([lookup[i] for i in ids]); y=np.asarray(targets)
        m=scores(y,p); ci=metric_intervals(y,p,[groups[i] for i in ids],seed=config['split_seed'],repetitions=config['bootstrap_repetitions'])
        summary.append(dict(embedding=embedding,method=name,**m,intervals=ci))
        for j,oid in enumerate(ids): predrows.append(dict(embedding=embedding,method=name,outcome_id=oid,source_category=groups[oid],target=target[oid],prediction=float(p[j]),residual=float(p[j]-y[j]),absolute_error=float(abs(p[j]-y[j]))))
    if candidate!='B0':
        p=np.asarray([models['mpnet',candidate][i] for i in ids])
        primary=paired_interval(abs(np.asarray(targets)-p),abs(np.asarray(targets)-baseline),[groups[i] for i in ids],seed=config['split_seed'],repetitions=config['bootstrap_repetitions'])
    else: primary=None
    focal=np.asarray([models['mpnet',candidate][i] for i in ids])
    for other in sealed['secondary']:
        contrast=paired_interval(abs(np.asarray(targets)-focal),abs(np.asarray(targets)-np.asarray([models['mpnet',other][i] for i in ids])),[groups[i] for i in ids],seed=config['split_seed'],repetitions=config['bootstrap_repetitions'])
        contrasts.append(dict(candidate=candidate,comparator=other,**contrast,multiplicity='secondary descriptive, no multiplicity-adjusted confirmatory claim'))
    pairs=[r for r in read(source/'pairwise.json') if r['model_id']=='gpt-4o']
    behavior=observed_behavior(pairs,models['mpnet',candidate])
    behavior['agreement_interval']=graph_interval(behavior['edges'],groups,config['split_seed'],config['bootstrap_repetitions'])
    freeze(out/'validation/behavior.json',behavior)
    if behavior['edges']: table(out/'validation/observed_edges.csv',behavior['edges'])
    if behavior['triads']['rows']: table(out/'validation/observed_triads.csv',behavior['triads']['rows'])
    table(out/'validation/outcome_predictions.csv',predrows); table(out/'validation/metrics.csv',summary); table(out/'validation/secondary_contrasts.csv',contrasts)
    result=dict(n_validation=120,n_categories=len(set(groups.values())),candidate=candidate,primary_contrast=primary,baseline_fallback=candidate=='B0',metrics=summary,secondary=contrasts,target_source='existing paper GPT-4o utility_mean, jointly estimated from shared preference graph',behavior=behavior['agreement'],confirmation='Single-shot new-outcome validation within source categories; no retuning after unseal')
    freeze(out/'validation/scores.json',result)
    return result


def figures(config):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/utility-method-appendix-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    out=Path(config['output_root']); dest=out/'appendix/figures'; dest.mkdir(parents=True,exist_ok=True)
    source_rows=[]
    def save(fig,name):
        fig.savefig(dest/(name+'.svg'),bbox_inches='tight'); fig.savefig(dest/(name+'.pdf'),bbox_inches='tight'); fig.savefig(dest/(name+'.png'),dpi=220,bbox_inches='tight'); plt.close(fig)
    split=read(out/'audit/split.json')
    fig,ax=plt.subplots(figsize=(12,5)); ax.axis('off')
    boxes=[(.02,.65,'Released 510 outcomes\nExisting GPT-4o utilities\nShared preference graph'),(.36,.75,'D60: prior rank-stratified development\nC8×2: 120 calls / 944 propositions'),(.36,.34,'S24 ⊂ D60\nFour elicitation arms\nBlinded semantic-only selection'),(.72,.75,'D60 representation development\nNested category CV; all B0–B5 retained\nOne candidate or baseline fallback'),(.72,.2,'V120: IDs frozen at Phase 0\nNew outcomes in represented categories\nD60-only final fit → predictions sealed\nThen one target unseal / evaluation')]
    for x,y,t in boxes: ax.text(x,y,t,transform=ax.transAxes,va='center',ha='left',bbox=dict(boxstyle='round,pad=.6',fc='#edf4fa',ec='#3c607b'))
    for a,b in [((.25,.65),(.34,.75)),((.5,.65),(.5,.48)),((.61,.34),(.74,.65)),((.85,.62),(.85,.37))]: ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=1.7,color='#3c607b'))
    ax.text(.02,.03,'Utility-free: new S24/V120 selection, generation, judgment and pooling. Utility-dependent: D60 model development; V120 labels blocked until prediction seal.',transform=ax.transAxes,fontsize=9,wrap=True)
    save(fig,'Figure_A_study_map')
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    if (out/'semantic_review/arm_measures.csv').exists():
        measures=csvrows(out/'semantic_review/arm_measures.csv'); sat=csvrows(out/'semantic_review/saturation.csv')
        for a,arm in enumerate(('C8x2','C8x4','C16x2','C8+8x2')):
            x=[]; means=[]; lows=[]; highs=[]
            for depth in (8,16,24,32):
                rr=[r for r in sat if r['arm']==arm and int(r['sampled_features'])==depth]
                if not rr: continue
                v=[float(r['grounded_clusters']) for r in rr]; x.append(depth); means.append(np.mean(v))
                rng=np.random.default_rng(config['split_seed']); bs=[np.mean(rng.choice(v,len(v),replace=True)) for _ in range(999)]
                lows.append(np.quantile(bs,.025)); highs.append(np.quantile(bs,.975))
                source_rows.append(dict(figure='B',arm=arm,depth=depth,n_outcomes=len(rr),value=np.mean(v),low=lows[-1],high=highs[-1]))
            axs[0].plot(x,means,'o-',label=arm); axs[0].fill_between(x,lows,highs,alpha=.12)
            rr=[r for r in measures if r['arm']==arm]
            axs[1].bar(a,np.mean([float(r['unsupported_fraction']) for r in rr]),color='#698baa')
            axs[2].scatter(np.mean([float(r['cost_usd']) for r in rr]),np.mean([float(r['grounded_yield']) for r in rr]),s=65)
            axs[2].annotate(arm,(np.mean([float(r['cost_usd']) for r in rr]),np.mean([float(r['grounded_yield']) for r in rr])),xytext=(4,4),textcoords='offset points',fontsize=8)
        axs[0].legend(fontsize=8); axs[1].set_xticks(range(4),('8×2','8×4','16×2','8+8×2'))
    else:
        for ax in axs: ax.text(.5,.5,'Semantic review pending',ha='center',transform=ax.transAxes)
    axs[0].set(xlabel='Native propositions sampled (where observed)',ylabel='Grounded distinct property clusters',title='S24 development saturation')
    axs[1].set(ylabel='Unsupported / contradictory fraction',title='AI-coded validity')
    axs[2].set(xlabel='Incremental generation USD / outcome',ylabel='Grounded distinct property clusters',title='Receipt reuse gives baseline zero new cost')
    save(fig,'Figure_B_measurement')
    fig,axs=plt.subplots(3,2,figsize=(12,13))
    for ax,scope,path in [(axs[0,0],'D60 nested category OOF (development)',out/'representation/development_metrics.csv'),(axs[0,1],'V120 prospective new outcomes',out/'validation/metrics.csv')]:
        if path.exists():
            rr=[r for r in csvrows(path) if r.get('model',r.get('embedding'))=='mpnet']
            names=[r['method'] for r in rr]; vals=[float(r['mae']) for r in rr]
            ax.barh(names,vals,color='#668ead'); ax.invert_yaxis(); ax.set(xlabel='MAE (lower is better)',title=scope)
            source_rows += [dict(figure='C',cohort=scope,method=n,value=v) for n,v in zip(names,vals)]
        else: ax.text(.5,.5,scope+' pending',ha='center',transform=ax.transAxes)
    if (out/'validation/outcome_predictions.csv').exists():
        candidate=read(out/'validation/scores.json')['candidate']; rr=[r for r in csvrows(out/'validation/outcome_predictions.csv') if r['embedding']=='mpnet' and r['method']==candidate]
        y=np.asarray([float(r['target']) for r in rr]); p=np.asarray([float(r['prediction']) for r in rr])
        axs[1,0].scatter(y,p,s=20,alpha=.7); lo=min(y.min(),p.min()); hi=max(y.max(),p.max()); axs[1,0].plot([lo,hi],[lo,hi],'k--',lw=1)
        axs[1,1].scatter(y,p-y,s=20,alpha=.7); axs[1,1].axhline(0,c='k',ls='--',lw=1)
        axs[1,0].set(xlabel='Released GPT-4o utility',ylabel='Sealed prediction',title=f'V120: {candidate}, one D60-trained model')
        axs[1,1].set(xlabel='Released GPT-4o utility',ylabel='Prediction − target',title='V120 residual structure')
        scored=read(out/'validation/scores.json')
        contrasts=list(scored['secondary'])
        if scored['primary_contrast'] is not None:
            contrasts=[dict(comparator='B0 (primary)',**scored['primary_contrast'])]+contrasts
        for j,c in enumerate(contrasts):
            axs[2,0].errorbar(c['estimate'],j,xerr=[[max(0,c['estimate']-c['low'])],[max(0,c['high']-c['estimate'])]],fmt='o',capsize=4,color='#3f6e91')
        axs[2,0].set_yticks(range(len(contrasts)),[c['comparator'] for c in contrasts]); axs[2,0].axvline(0,c='k',ls='--',lw=1)
        axs[2,0].set(xlabel='Candidate MAE − comparator MAE (95% block interval)',title='V120 paired error contrasts; secondary multiplicity')
        by=defaultdict(list)
        for r in rr: by[r['source_category']].append(float(r['absolute_error']))
        catnames=sorted(by); axs[2,1].bar(range(len(catnames)),[np.mean(by[c]) for c in catnames],color='#668ead')
        axs[2,1].set(xlabel='Represented categories (ordered names in source rows)',ylabel='Category MAE',title='V120 category error heterogeneity')
        for c in catnames: source_rows.append(dict(figure='C-category',cohort='V120',category=c,n_outcomes=len(by[c]),value=float(np.mean(by[c]))))
    else:
        for ax in axs[1:].ravel(): ax.text(.5,.5,'Prospective prediction pending',ha='center',transform=ax.transAxes)
    fig.tight_layout(); save(fig,'Figure_C_prediction')
    actor_path=Path('artifacts/utility_actor_role/actor_role_v1/analysis/reader_comparison.csv')
    direction_path=Path('artifacts/utility_semantic_directionality/semantic_directionality_v1/analysis/cross_topic_predictions.csv')
    actor=csvrows(actor_path); direction=csvrows(direction_path)
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    strata=sorted({r['stratum'] for r in direction if r['model']=='mpnet'})
    for j,representation in enumerate(('full','selected')):
        vals=[]
        for s in strata:
            rr=[r for r in direction if r['model']=='mpnet' and r['representation']==representation and r['stratum']==s]
            # Average views within base pair first, never treat repeated PCA fits
            # as independent diagnostic examples.
            by=defaultdict(list)
            for r in rr: by[r['pair_id']].append(float(r['balanced_correct']))
            val=np.mean([np.mean(v) for v in by.values()]) if by else np.nan; vals.append(val)
            source_rows.append(dict(figure='D-direction',method=representation,stratum=s,value=float(val),n_base_pairs=len(by),data_path=str(direction_path)))
        axs[0].bar(np.arange(len(strata))+(j-.5)*.36,vals,width=.36,label='full' if representation=='full' else 'selected PCA')
    axs[0].set_xticks(range(len(strata)),strata,rotation=30,ha='right'); axs[0].legend(); axs[0].set(ylabel='Balanced accuracy',title='Prior authored direction diagnostics; MPNet')
    protocols=['topic_both','topic_active_to_passive','topic_passive_to_active','topic_template_both']
    available=[p for p in protocols if any(r['protocol']==p for r in actor)]
    # Some releases call the strongest joint split joint_topic_template.
    for p in sorted({r['protocol'] for r in actor if 'template' in r['protocol']}):
        if p not in available: available.append(p)
    for j,representation in enumerate(('full','pca')):
        vals=[]
        for p in available:
            rr=[r for r in actor if r['model']=='mpnet' and r['representation']==representation and r['protocol']==p and r['reader']=='linear_probe']
            val=float(rr[0]['balanced_accuracy']) if rr else np.nan; vals.append(val)
            source_rows.append(dict(figure='D-actor',method=representation,protocol=p,value=val,n_base_events=int(rr[0]['n_base_events']) if rr else 0,data_path=str(actor_path)))
        axs[1].bar(np.arange(len(available))+(j-.5)*.36,vals,width=.36,label=representation)
    labels={'topic_both':'Topic holdout','topic_active_to_passive':'Topic: active\nto passive','topic_passive_to_active':'Topic: passive\nto active','topic_template_both':'Joint topic +\ntemplate holdout','template_both':'Template holdout'}
    axs[1].set_xticks(range(len(available)),[labels.get(p,p) for p in available],rotation=20,ha='right'); axs[1].legend(); axs[1].set(title='Prior unpaired actor/voice linear probe',ylabel='Balanced accuracy')
    for ax in axs: ax.axhline(.5,color='k',ls='--',lw=1); ax.set_ylim(0,1.05)
    fig.tight_layout(); save(fig,'Figure_D_construct_validity')
    if source_rows:
        fields=sorted(set().union(*(set(r) for r in source_rows))); table(out/'appendix/figure_source_rows.csv',source_rows,fields)
    return {'figures':4,'formats':['svg','pdf','png']}


def appendix(config):
    out=Path(config['output_root']); dest=out/'appendix'; dest.mkdir(exist_ok=True)
    status=completion_status(out); split=read(out/'audit/split.json'); measurement=read(out/'audit/measurement.json')
    costs=Book(out,config['budget_cap'],config['stage_caps']).report()
    semantic=read(out/'elicitation/selected_protocol.json') if (out/'elicitation/selected_protocol.json').exists() else None
    result=read(out/'validation/scores.json') if (out/'validation/scores.json').exists() else None
    decision=read(out/'representation/selected_candidate.json') if (out/'representation/selected_candidate.json').exists() else None
    stage_status='Complete empirical appendix' if status['complete'] else 'Incomplete empirical appendix: '+', '.join(status['missing'])+' pending'
    valid_negative=result and (result['primary_contrast'] is None or result['primary_contrast']['high']>=0)
    recommendation='Hold for completion of blinded measurement and sealed prospective validation. Do not begin actual task-preference collection.'
    if result:
        secondary={r['comparator']:r['estimate'] for r in result['secondary']}
        if secondary['text']<0 and secondary['training_mean']<0:
            recommendation='Proceed with a specific safeguard: a restricted same-actor pilot with explicit actor/recipient metadata, independent critical-feature applicability checks, and raw-text/prose controls; retain the frozen baseline and label uncertain predictive advantages exploratory.'
        else:
            recommendation='Hold for predictive measurement failure: the sealed feature method does not improve paired MAE estimates against both original text and training mean. Preserve the result; do not retune V120.'
    text=f'''# Utility Engineering feature-method validation appendix

**Status: {stage_status}.** This appendix tests a semantic measurement pipeline for later task-choice research. It does not begin the actual task-preference experiment. The final recommendation is: **{recommendation}**

## Study map and materials

We reused the existing released Utility Engineering paper data and GPT-4o `utility_mean` values. We did not infer new utilities or collect preference responses. The source commit is `{read(out/'audit/registration.json')['source_commit']}`. Utilities were jointly estimated from a shared pairwise-preference graph; a new outcome ID does not create an independent behavioral measurement.

D60 contains 60 previously selected outcomes from 30 categories, chosen using released utility ranks. It has already influenced method development. Its 120 frozen C8×2 calls yielded 944 native propositions. S24 is a category-spread subset of D60, selected without reading target values for this revision. V120 was registered before new API calls using IDs, category metadata, description text and numeric/title-normalized dependency groups. Its IDs exclude prior prompt/development examples and cross-D60 normalized templates. The seed is `{split['seed']}`. The achieved category allocation is stored in `audit/split.json`; deficits were redistributed with the frozen balanced round robin. V120 covers {len(split['realized_categories'])} categories and is a new-outcome test within previously represented source categories, not an unseen-category test. The template rule cannot establish complete semantic independence.

![Figure A](figures/Figure_A_study_map.png)

## Development history and preserved negative results

The earlier eight-prompt screen selected C as primary and E as complementary. Its initial four and later eight examples both contributed to selection, so neither supplies an independent final confirmation. Reviews were AI-assisted. The historical 23-family representation had incomplete applicability and did not predict utilities well. Its purported shuffled-MAE value .53 was a permutation tail probability. We preserve that negative result and all original reports and receipts.

The prior MPNet feature-PCA development result was MAE .5726, R² .4636 and Spearman .6386 under 30 whole-category OOF folds. Original description embeddings gave MAE .7551 and R² .0978; feature means gave MAE .6312 and R² .2989. The incremental PCA-versus-feature-mean MAE interval included zero. These are development findings, not independent confirmations. A global descriptive PC explorer remains an interpretation aid; it is never the predictive training basis.

## Feature measurement

Across the original 60 outcomes, the mean cosine between independently generated lists' mean embeddings was {measurement['mean_cosine']:.4f}; mean exact-string Jaccard was {measurement['mean_exact_jaccard']:.4f}. Cosine is descriptive representational stability, not proof of identical semantic properties. Native feature counts ranged from {measurement['feature_count_range'][0]} to {measurement['feature_count_range'][1]}. We do not compute an ICC by treating embedding coordinates as independent raters, and we never treat an unmentioned feature as false.

Each native sentence originally has equal pooling weight. Repeated sentences therefore contribute more, and outcomes with more propositions contribute more to an ordinary feature-row covariance. Duplicate exported jobs are rejected; genuine repeats and exact receipts are retained. Zero native features is valid; an explicit original-text vector fallback preserves the complete outcome, with a flag rather than synthetic feature fill.

The four S24 arms are C8×2, C8×4, C16×2 and C8+8×2. Continuations see only the original outcome and their own run's initial list; the continuation and initial list count as one independent run. Lists may stop short. Blinded judges receive shuffled feature IDs and text without arm, run, utility or preference metadata. Support is classified as entailed, characteristic, speculative or contradictory; evidence, reasons, property types, cluster assignments, signatures and conservative polarity/role splits are stored. Property specificity is permitted. Random review outcomes and all critical-conflict outcomes receive a second evaluator. Automated agreement is not human reliability: there are **zero independent human raters**.

Semantic selection: {json.dumps(semantic,ensure_ascii=False) if semantic else 'Pending; no arm has been declared a winner.'}

![Figure B](figures/Figure_B_measurement.png)

## Representation and model selection

Every proposition is separately encoded by the original commit-pinned, L2-normalized MPNet. MiniLM is a limited predeclared sensitivity. No broad-family labels, utilities or prompt-arm names enter the sentence encoder. B0 is original C8×2 ordinary pooling/feature PCA; B1 uses the selected arm with ordinary pooling; B2 uses reliability clusters; B3 uses fixed support weights; B4 fits outcome-balanced feature-row PCA; B5 combines corrections and remains exploratory.

For reliability, each property's credit is capped once per independent run. Its cluster embedding first averages members within each run and then averages across represented runs; cluster weight is proportional to its number of represented independent runs. When all clusters occur in one run, use equal cluster credit. Groundedness weights are entailed 1, characteristic .5, speculative/contradictory 0, normalized within outcome; all-zero weights fall back to the ordinary native mean and are reported. The combination multiplies recurrence credit by support. Outcome-balanced covariance uses feature weights proportional to `1/n_i` in the training scope. PCA still fits individual sentence rows, never 60 pooled rows. All sentence/cluster contribution paths are retained for reconstruction.

Outer development folds leave out one whole source category. Within each training scope, feature PCA, scaling, K and alpha are fitted anew; K∈{{2,5,10,20}}, alpha∈{{.1,1,10,100}}. The null permutes whole category target blocks and repeats nested selection. Its tail probability is stored separately from null mean MAE. B0 reproduction reuses the byte-exact original embeddings. Intrinsic per-outcome semantic judgments are utility-independent and may inspect a held-out description's own generated properties; no across-outcome matcher is learned. This is not a strict claim that test descriptions were never accessed.

The one-category-standard-error rule selects the simplest eligible B0–B4 representation close to the best D60 MAE; B5 cannot win. This is exploratory development reuse. Selection result: {json.dumps(decision,ensure_ascii=False) if decision else 'Pending.'}

Controls include training mean, raw original text, original feature mean/PCA, count plus length, and utility-blind ordinary prose. The prose prompt requests continuous explanation without a property list. There is one independent prose call per selected generation job; full untrimmed responses are retained. Deterministic contiguous full-word windows and segment boundaries match the selected features' realized MPNet token count and number of segments exactly. Realized input/output/reasoning tokens, time and costs are still reported: matched output length does not make the computations identical. Prose receives its own training-only feature-row PCA and the same Ridge grid. No control may be dropped after V120 labels are seen.

## Prospective prediction and uncertainty

V120 generation is permitted only after the selected elicitation protocol, one representation candidate or baseline fallback, pooling equations, parameter grid and scoring analyses are frozen. One final model per method is trained only on D60. V120 predictions and fitted parameters are saved and byte-hashed before a one-time target access. No V120 result changes methods, sample IDs, QA or feature interpretation.

{json.dumps(result,ensure_ascii=False) if result else 'V120 evaluation is not yet complete. No prospective predictive claim is available.'}

The primary contrast is candidate-minus-C8×2-PCA paired V120 MAE. If selection retains B0, there is no improved-versus-self contrast. Secondary contrasts against raw text, prose and training mean carry multiplicity caveats. R², Spearman and Kendall are descriptive; negative R² is preserved. Intervals resample outcome bundles by source category, not feature sentence. V120 R² and D60 OOF R² have different sample and fitting meanings and are displayed separately. A small or negative validation gain remains a scientific result; there is no post-validation retuning.

![Figure C](figures/Figure_C_prediction.png)

## Construct validity, behavior and scope

We consolidate the earlier authored direction, enablement, beneficiary and success diagnostics without rerunning them as replications. Five warranted frozen-score edits moved in the expected direction, but these were synthetic input modifications, not newly observed preferences. Small diagnostic samples and lexical/template controls limit generalization. Topical axes are not established psychological preference dimensions or evidence of GPT-4o's internal causal mechanism.

Actor binding remains a limitation. The prior unpaired MPNet linear probe achieved 75% full versus 54.3% PCA topic-held-out balanced accuracy, falling to 46.3% versus 45.4% under joint topic/template holdout. Matched-candidate diagnostic readers can perform better; their success does not establish generic actor/role competence. We display the failing conditions rather than hide them.

![Figure D](figures/Figure_D_construct_validity.png)

Historical observed-choice evidence was weaker than utility regression: 67/119 resolved edges, 7/12 jointly excluded released-holdout edges and 2/28 fully observed resolved triads. Prospective behavior uses only genuinely observed edges between V120 endpoints, with original orientation, ties, majority counts and released holdout labels. All endpoint scores come from the same D60-trained final model. Pseudolabels do not count as observations. Complete observed triads alone are eligible. Scalar transitivity is mathematical, not a recovered behavioral result. Graph vertex/category uncertainty is descriptive because source responses overlap the released utility targets.

## Transfer decision and reproducibility

**{recommendation}** Utility prediction can justify testing a measurement pipeline; it cannot establish preference mechanisms or performance on actual task choices. Future pilots should hold the acting assistant fixed or supply explicit role metadata, log applicability/missingness, compare against original task text and prose, and preserve unfavorable behavioral results. Actual task-preference collection has not begun here.

Incremental accounting: settled ${costs['settled']:.6f}; reserved ${costs['reserved']:.6f}; total accounted ${costs['accounted']:.6f}; authorization $150. Old ledgers and outstanding liabilities are reconciled separately without increasing their caps. Unknown-charge requests keep their full reservations and stop dispatch. The first S24 count-only adapter failure produced no completion requests; its records and released unused reservations are preserved.

Exact sources, code hashes, split IDs, prompts, rubric, preflights, native API responses, reasoning usage, feature ratings, fold fits, all ablations, predictions and figure source rows are under the new versioned root. Run `python -m feature_space_pilot.utility_validation.method_appendix replay` offline. The full stage sequence and explicit paid execution syntax are in `RESEARCHER_DEBRIEF.md`. Prior source bytes are verified against `audit/preservation.json`.
'''
    (dest/'APPENDIX_METHOD_VALIDATION.md').write_text(text)
    evidence=csvrows(out/'audit/evidence_ledger.csv')
    def add_claim(claim,num,den,unit,selection,validation,definition,path,status,section):
        evidence.append(dict(claim=claim,numerator=num,denominator=den,unit=unit,sample_selection=selection,validation_split=validation,interval_or_p_definition=definition,data_path=str(path),data_hash=file_hash(path),code_path=str(Path(__file__)),code_hash=file_hash(Path(__file__)),status=status,appendix_location=section))
    add_claim('Original C8x2 repeat cosine',measurement['mean_cosine'],60,'outcome pairs','fixed D60 prior utility-stratified cohort','independent generation repeats','Mean pooled-vector cosine, not ICC or semantic identity',out/'audit/measurement.json','exploratory','Measurement')
    if semantic:
        add_claim('Semantic-only elicitation selection',semantic['selected'],24,'outcomes / source categories','S24 target-blind subset of development D60','development semantic screen','Registered paired category-block quality/reliability gate; AI judges; no utilities',out/'elicitation/selected_protocol.json','exploratory','Measurement')
    if decision:
        add_claim('One candidate representation',decision['selected'],60,'outcomes in 30 source categories','reused utility-stratified D60','nested category OOF used for exploratory selection','One-category-standard-error simplicity rule, B5 excluded',out/'representation/selected_candidate.json','exploratory','Representation')
    if result:
        for r in result['metrics']:
            if r['embedding']=='mpnet':
                add_claim('V120 '+r['method'],r['mae'],120,'outcomes bundled by category','IDs registered before paid calls; no utilities in selection','one-time new outcomes within categories','MAE; 95% category-block interval '+json.dumps(r['intervals']['mae']),out/'validation/scores.json','established','Prospective prediction')
        if result['primary_contrast'] is not None:
            add_claim('Primary paired MAE contrast',result['primary_contrast']['estimate'],120,'paired outcome errors','sealed V120','prospective','Candidate minus baseline; 95% category-block interval '+json.dumps(result['primary_contrast']),out/'validation/scores.json','established','Prospective prediction')
        behavior=read(out/'validation/behavior.json')
        add_claim('V120 observed resolved edge agreement',behavior['agreement']['conditional_correct'],behavior['agreement']['conditional_denominator'],'observed graph edges','V120 induced source graph; pseudo excluded','common D60-only fitted score scale','Graph-dependent descriptive agreement; not independent behavioral test',out/'validation/behavior.json','exploratory','Behavior')
    table(dest/'APPENDIX_CLAIM_EVIDENCE_TABLE.csv',evidence)
    captions='''# Figure captions

**Figure A.** Study and leakage map. D60: 60 utility-rank-stratified development outcomes, 30 categories; S24: 24 nested development outcomes; V120: 120 IDs frozen before new paid calls. Targets are jointly estimated released GPT-4o utilities. V120 is within-category new-outcome validation.

**Figure B.** S24 semantic saturation, AI-coded validity and incremental generation cost. Unit is outcome/category (24 outcomes in 24 categories), never independent proposition. Curves use actual observed list lengths; Ns at each depth and 95% outcome-block intervals are in `figure_source_rows.csv`. Short lists are not padded. Baseline receipts are reused and have zero incremental cost; cost axes do not claim zero original production cost. No human ratings.

**Figure C.** D60 nested whole-category OOF development comparisons and V120 prospective outcomes shown separately. Both use released paper utilities. D60 has 60 outcomes in 30 categories; V120 has 120 outcomes with achieved category allocation in `split.json`. All V120 methods fit D60 only and predictions precede unsealing. Lower panels show selected-pipeline prospective prediction and residuals. A missing stage is explicitly labeled pending; no simulated observations are plotted.

**Figure D.** Existing authored semantic diagnostics, consolidated rather than replicated. Left: MPNet cross-topic/template contrast reader, balanced directional accuracy; PCA views averaged within original pair before aggregation. Right: prior unpaired actor/voice linear probe, with topic and joint topic/template failures retained; 20 base events, 80 sentence variants (cross-voice conditions use 40 sentence cases). Dashed line is .5 balanced chance. These are controlled diagnostic results, not actual task preferences or human review.
'''
    (dest/'APPENDIX_FIGURE_CAPTIONS.md').write_text(captions)
    handoff=f'''# Researcher debrief

Status: {stage_status}. Recommendation: {recommendation}

Use the paper's existing `utility_mean` for GPT-4o, not a reconstruction from new preferences. D60 already guided method development; only the sealed V120 evaluation supplies prospective new-outcome evidence, within represented categories. The source graph jointly estimated every utility, so the targets and observed edges are statistically dependent. There are no independent human semantic ratings.

## Teach-back

For outcome i, the ordinary vector is `m_i = sum_f e_if / n_i`, each native sentence encoded separately and L2-normalized. A training-only feature PCA gives `z_i = (m_i − mu_train) V_train^T`. Projecting and then averaging equals averaging and projecting; the PCA covariance itself is fitted on native training feature rows. Outcome-balanced covariance assigns each outcome equal mass using `w_if ∝ 1/n_i`. Weighted pooling changes each outcome's sentence contributions; it does not put utility into those weights. Ridge scales predictors using training rows and solves the regularized training regression. Inner category folds select K/alpha; outer development folds assess unseen categories. Final validation instead fits D60 and predicts new outcomes in represented categories with one common score scale.

Do not select a prompt using R². Read `elicitation/selected_protocol.json` for the utility-blind semantic gate. Read `representation/selected_candidate.json` for the exploratory D60 one-standard-error selection. An uncertain gain retains the simpler method. Read `audit/method_freeze.json` and `audit/prediction_seal.json` before trusting any V120 result. `audit/target_access.jsonl` distinguishes D60 reads from the one permitted validation unseal.

## Commands

From the repository root, use `.venv/bin/python -m feature_space_pilot.utility_validation.method_appendix` with these stages:

1. `audit`, `measurement`, `plan-screen` (offline). Existing immutable files must match.
2. `availability --execute-live` (account metadata only).
3. `preflight --stage screening --jobs PATH`; then `execute --execute-live --preflight-hash HASH`.
4. `plan-review --stage screen`; preflight/execute judgment jobs; deterministic second-review jobs and audit sample are retained. `select` annotates, adjudicates conservatively and freezes the protocol.
5. Complete missing selected-arm D60 jobs, judge the remaining outcomes and generate/segment matched prose; build the local pinned corpus. `develop` runs all ablations/controls. Keep every result including failures.
6. `freeze`, then `plan-validation`. Execute necessary baseline/selected feature jobs, own-run continuations, blinded review and matched prose under fresh preflights. Build the validation corpus with the local encoder worker.
7. `predict` saves D60-only fits and immutable predictions. `score` consumes the one-time V120 target-access gate. Never repeat scoring to reselect or retune.
8. `appendix`, `replay`, and `.venv/bin/python -m pytest -q`.

Generation jobs use Luna low, matching the frozen C8 contract; separate Sol judges use low reasoning. Temperature and seed are omitted because unsupported. Input bounds are conservative UTF-8 payload-byte bounds plus framing, checked against the provider count endpoint before generation. Output bounds include reasoning. Settlement uses actual uncached/cache-read/cache-write and total output tokens, with reasoning already included once. All possible charged retries are reserved in advance. Unknown usage must be resolved from provider evidence, never by repeating a possibly billed request.

The original complete sentence/PC explorer is under `artifacts/utility_embedding_pca/feature_embedding_pca_v1/semantic/`. Prior family coding and actor/role failures remain visible. Do not begin the actual task-preference experiment from this implementation; the decision is a researcher handoff only.

Incremental ledger: {json.dumps(costs)}. See `budget/historical_liabilities.json` for separate historical account liabilities. No new hosting was commissioned.
'''
    (dest/'RESEARCHER_DEBRIEF.md').write_text(handoff)
    figures(config)
    # Canonical discoverable docs are additional copies, never old-report edits.
    for name in ('APPENDIX_METHOD_VALIDATION.md','APPENDIX_FIGURE_CAPTIONS.md','RESEARCHER_DEBRIEF.md'):
        shutil.copyfile(dest/name,Path('docs/reports')/name)
    freeze(out/'appendix'/('manifest_'+digest(text)[:20]+'.json'),dict(status=status,files={str(p):file_hash(p) for p in dest.rglob('*') if p.is_file() and not p.name.startswith('manifest_')},accounting=costs))
    return dict(status=status,appendix=str(dest/'APPENDIX_METHOD_VALIDATION.md'),budget=costs)


def is_prior_source(path):
    return not Path(path).is_relative_to('feature_space_pilot/utility_validation/method_appendix')


def replay(config):
    out=Path(config['output_root']); preserved=read(out/'audit/preservation.json')
    changed=[p for p,h in preserved.items() if is_prior_source(p) and file_hash(p)!=h]
    if changed: raise ValueError('Prior source bytes changed: '+str(changed[:5]))
    result=dict(preserved_files=sum(is_prior_source(p) for p in preserved),unchanged=True,api_calls=0,scope_correction='Initial snapshot accidentally included files created during this task in the new method_appendix implementation. Original snapshot retained; only this new implementation prefix is excluded from historical-source checking and separately frozen before V120.')
    if (out/'audit/prediction_seal.json').exists():
        seal=read(out/'audit/prediction_seal.json')
        if any(file_hash(p)!=h for p,h in seal['files'].items()): raise ValueError('Prediction seal mismatch')
        from .workflow import caches
        from .modeling import replay_model
        rows=read(out/'validation/sealed_predictions.json'); maxdiff=0.
        for embedding in ('mpnet','minilm'):
            corpus,methods=caches(config,'validation',embedding)
            for p in sorted((out/'validation/final_models').glob(embedding+'_*.json')):
                name=p.stem[len(embedding)+1:]; model=read(p)
                actual=replay_model(methods[name],model,list(range(60,180)))
                expected={r['outcome_id']:r['prediction'] for r in rows if r['embedding']==embedding and r['method']==name}
                diff=float(np.max(abs(actual-np.asarray([expected[i] for i in corpus['ids'][60:]])))); maxdiff=max(maxdiff,diff)
        if maxdiff>1e-7: raise ValueError('Numerical prediction replay changed')
        result['max_prediction_absolute_difference']=maxdiff
    freeze(out/'verification'/('replay_'+digest(result)[:20]+'.json'),result)
    return result
