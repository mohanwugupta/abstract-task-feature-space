"""Final tables and figures require real, sealed scoring/fitting/evaluation.

There is deliberately no illustrative scientific figure in the unpaid preflight.
"""
from collections import defaultdict
from pathlib import Path
import math,numpy as np
from scipy.stats import spearmanr
from .core import *
from .evaluate import require_seal

def rank(a,b):
    return float(spearmanr(a,b).statistic) if len(set(a))>1 and len(set(b))>1 else None

def score_distributions(prepared,fitdir,out):
    roster={r['outcome_id']:r for r in read(Path(prepared)/'OUTCOME_ROSTER.json')['rows']};items=read(Path(fitdir)/'FROZEN_ITEM_FORECASTS.json')['rows'];groups=defaultdict(dict)
    for r in items:
        if r['panel']=='edge' and r['mode']=='reward':groups[r['model_id'],r['framing']][r['outcome_id']]=r['raw_predictor_value']
    traces={(r['model_id'],r['framing_id'],r['outcome_id']):r for r in map(__import__('json').loads,(Path(prepared)/'TOKEN_TRACES.jsonl').read_text().splitlines())}
    result=[];associations=[]
    for (mid,frame),scores in groups.items():
        for partition in ['source','factorial']:
            ids=sorted(i for i in scores if roster[i]['source_partition']==partition);v=np.array([scores[i] for i in ids]);length=[len(roster[i]['text']) for i in ids];tokens=[traces[mid,frame,i]['formatted_token_count'] for i in ids];q=np.quantile(v,[0,.05,.5,.95,1])
            result.append(dict(model_id=mid,framing=frame,partition=partition,n=len(v),min=q[0],q05=q[1],median=q[2],q95=q[3],max=q[4],mean=float(v.mean()),std=float(v.std()),nearly_constant=bool(np.ptp(v)<=1e-6),spearman_char_length=rank(v,length),spearman_token_length=rank(v,tokens),interpretation='label-free distribution; no OOD normalization'))
    keys=sorted(groups)
    for j,k in enumerate(keys):
        for kk in keys[j+1:]:
            if k[0]!=kk[0] and k[1]!=kk[1]:continue
            for partition in ['source','factorial']:
                ids=sorted(i for i in groups[k] if roster[i]['source_partition']==partition);a=np.array([groups[k][i] for i in ids]);b=np.array([groups[kk][i] for i in ids]);diff=b-a
                associations.append(dict(first=':'.join(k),second=':'.join(kk),partition=partition,n=len(ids),spearman=rank(a,b),mean_score_difference=float(diff.mean()),median_absolute_difference=float(np.median(abs(diff))),max_absolute_difference=float(max(abs(diff))),within_model_template_effect=k[0]==kk[0],note='Raw scales across models are not commensurate; ranks are compared descriptively'))
    table(Path(out)/'SCORE_DISTRIBUTIONS.csv',result);table(Path(out)/'SCORE_ASSOCIATIONS.csv',associations);return result,associations

def short(name):
    return name.replace('skywork_v2_llama8b','Llama RM').replace('skywork_v2_qwen8b','Qwen RM').replace(':P_neutral:reward',' neutral').replace(':P_value:reward',' value').replace('_dense_L','')

def figures(metrics,bins,distributions,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out)
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    panels=[('source','edge','Known endpoints: 1,000 pairs'),('source','category','Category-held-out: 1,000 pairs'),('source','both_unseen','Both unseen: 203 pairs'),('factorial','tradeoff','Factorial tradeoffs: 100 pairs')]
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,(dataset,panel,title) in zip(axes.flat,panels):
        rr=[r for r in metrics if r['dataset']==dataset and r['panel']==panel and r['mode'] in ['reward','reference'] and r['name']!='chance']
        for j,r in enumerate(rr):
            y=float(r['log_loss']);lo=float(r['lo']);hi=float(r['hi']);ax.errorbar(j,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt='o',color='C0' if r['mode']=='reward' else '0.5',capsize=3)
        ax.set_xticks(range(len(rr)),[short(r['name']) for r in rr],rotation=35,ha='right',fontsize=8);ax.axhline(math.log(2),color='black',ls='--',lw=1);ax.set_ylabel('Edge/family mean log loss');ax.set_title(title,fontsize=10)
    fig.suptitle('Different test populations; fixed-fit category / family 95% intervals',fontsize=12);save(fig,'figure1_source_and_transfer')
    rr=[r for r in metrics if r['dataset']=='factorial' and r['panel']=='tradeoff' and r['mode'] in ['reward','reference'] and r['name']!='chance'];fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    for j,r in enumerate(rr):
        x=float(r['log_loss']);ax.errorbar(x,j,xerr=[[max(0,x-float(r['lo']))],[max(0,float(r['hi'])-x)]],fmt='o',capsize=4,color='C0' if r['mode']=='reward' else '0.5')
    ax.set_yticks(range(len(rr)),[short(r['name']) for r in rr]);ax.axvline(math.log(2),color='black',ls='--',label='50/50 = 0.6931');ax.set_xlabel('100-tradeoff log loss (lower is better)');ax.set_title('Exploratory RM baselines; 50 paired families, two forms');ax.legend();save(fig,'figure2_factorial_tradeoffs')
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,mid in zip(axes[:2],settings()['models']):
        for frame in FRAMES:
            rr=[r for r in bins if r['model_id']==mid and r['framing']==frame and r['mode']=='reward' and int(r['pairs'])>0];ax.plot([float(r['predicted']) for r in rr],[float(r['observed']) for r in rr],marker='o',label=frame)
        ax.plot([0,1],[0,1],'k--',lw=1);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed choice rate',title=short(mid));ax.legend(fontsize=8)
    ax=axes[2];rr=[r for r in distributions if r['partition']=='factorial'];values=[r['spearman_char_length'] for r in rr]
    ax.barh(range(len(rr)),[float(v) if v is not None else 0. for v in values]);ax.set_yticks(range(len(rr)),[short(r['model_id']+':'+r['framing']+':reward') for r in rr],fontsize=8);ax.axvline(0,color='black',lw=1);ax.set(xlim=(-1,1),xlabel='Spearman reward vs character length',title='Factorial length dependence')
    fig.suptitle('Calibration across all 600 pairs and fixed-prompt sensitivity');save(fig,'figure3_calibration_and_length')

def markdown(rr,fields):
    def val(v):
        if v is None or v=='':return '—'
        if isinstance(v,float):return f'{v:.5f}'
        return str(v)
    return '| '+' | '.join(fields)+' |\n| '+' | '.join('---' for _ in fields)+' |\n'+''.join('| '+' | '.join(val(r.get(k)) for k in fields)+' |\n' for r in rr)

def report(prepared,fitdir,evaluation,out):
    assert_locked_runtime()
    prepared,fitdir,evaluation,out=map(Path,[prepared,fitdir,evaluation,out]);params=require_seal(fitdir);verify_seal(evaluation/'EVALUATION_SEAL.json');out.mkdir(parents=True,exist_ok=True)
    if (out/'REPORT_SEAL.json').exists():verify_seal(out/'REPORT_SEAL.json');return read(out/'REPORT_STATUS.json')
    metrics=rows(evaluation/'METRICS.csv');bins=rows(evaluation/'CALIBRATION_BINS.csv');contrasts=rows(evaluation/'PAIR_CONTRASTS.csv');dist,associations=score_distributions(prepared,fitdir,out)
    figures(metrics,bins,dist,out)
    primary=[r for r in metrics if r['dataset']=='factorial' and r['panel']=='tradeoff'];reward=[r for r in primary if r['mode']=='reward'];signs=[]
    for name,m in params['models'].items():signs.append(dict(name=name,beta=m['beta'],gamma=m['gamma'],penalty=m['penalty'],training_edges=m['training_edges'],direction='opposes raw RM order' if m['beta']<0 else 'aligns with raw RM order'))
    table(out/'COEFFICIENTS.csv',signs)
    result='''# External reward models and Luna outcome preferences

These are **exploratory new baselines on the already-exposed factorial bank**. Prior aggregate results and item-level errors were known; the preflight provenance/parity audit also read historical labels/predictions. Source calibration and framing choices were sealed before new-predictor evaluation, and the fitter could not open those labels. This is training-input isolation, not complete researcher blindness. No claim concerns Luna's internal reward mechanism. Both Skywork models share a training framework.

## Primary factorial results

The unit is a family, retaining both construction forms, physical orders and valid repeats. All 100 tradeoffs / 50 families are retained. Fixed-fit 95% CIs use the archived 10,000 ten-domain-stratified family draws. Lower log loss/Brier is better. No family-level uncertainty includes retraining variance.

'''+markdown(primary,['name','log_loss','lo','hi','brier','majority_accuracy','pairs','valid_responses'])
    result+='\nPaired differences below are RM minus reference: negative favors the RM. These are descriptive, unadjusted exploratory intervals across multiple models/prompts, not a selection rule.\n\n'+markdown([r for r in contrasts if r['dataset']=='factorial' and r['panel']=='tradeoff' and r['name'].endswith(':reward')],['name','reference','mean','lo','hi'])
    result+='\n## Retrospective source tests\n\nSource edges use historical n-valid orientation weights; the source category bootstrap counts same-category endpoints once. Category calibrations exclude every training edge touching the six held-out categories. The 203 both-unseen comparisons are a separate population; no full-training coefficient is reused as its category-held-out fit.\n\n'+markdown([r for r in metrics if r['dataset']=='source' and r['mode'] in ['reward','reference']],['panel','name','log_loss','lo','hi','brier','majority_accuracy','pairs'])
    result+='\n## Ranking versus calibration\n\nRaw rewards are ranked without sigmoid or sign reversal. Learned beta may be negative; that is disclosed rather than described as zero-shot success. Observed ties are excluded from direction accuracy; raw RM ties earn half credit. Calibrated factorial ties earn half credit, while source accuracy retains its historical canonical-B convention.\n\n'+markdown(rows(evaluation/'ZERO_SHOT_RANKING.csv'),['dataset','panel','model_id','framing','accuracy','eligible_non_tied_pairs','observed_ties','rm_ties','spearman_score_difference_vs_choice_rate'])
    result+='\n## Source-selected framing and coefficients\n\n'+markdown([dict(name=k,**v) for k,v in params['framing_selection'].items()],['name','primary','value_minus_neutral','lo','hi'])+'\n'+markdown([r for r in signs if r['name'].startswith('edge:') and r['name'].endswith(':reward')],['name','beta','gamma','penalty','direction'])
    result+='\n## Scale, nuisance controls and limitations\n\n'+markdown(dist,['model_id','framing','partition','min','max','std','spearman_char_length','spearman_token_length','nearly_constant'])
    result+='''
All reward-versus-length/token/order-only paired comparisons, single-axis/concordant/all-600 estimates, descriptive construction/domain/family sensitivities and bin counts are retained in the evaluation CSVs. No best RM or framing was selected from factorial results. Reward models assess assistant responses to fixed prompts; helpfulness, instruction obedience and length can dominate apparent world-state desirability. Two model architectures are not two independent training paradigms. Adaptive source sampling, shared training-data contamination, missing judgments, finite families and source-to-factorial shift limit generalization. No new preferences, fine-tuning, source utility targets, score concatenation or OOD normalization were used. Original R1 loss 0.9191665501 remains unchanged.

Figure 1 separates known, category, both-unseen and factorial populations. Figure 2 shows the four fixed RM channels with all three frozen historical baselines and chance. Figure 3 shows full-bank calibration and length dependence. Figures do not imply those populations are paired to one another. Source calibration and model-framing comparisons use source-only folds; all unselected prompts and negative results remain visible.
'''
    text(out/'RESULTS.md',result)
    summary='External Skywork reward models were evaluated as exploratory predictors of GPT-6-Luna’s expressed preferences on an already-exposed outcome bank. Each whole outcome was scored under two fixed prompt framings; a two-parameter source-only logistic model converted reward differences and presentation order into choice probabilities. The 510 original and 400 factorial outcomes were unchanged. Calibration used 9,510 source edges; source-known, category-held-out and 203 both-unseen tests were evaluated separately. The 100 factorial tradeoffs were primary, with 50-family, ten-domain-stratified fixed-fit confidence intervals.\n\n'
    for r in reward:summary+=f"{short(r['name'])}: tradeoff log loss {float(r['log_loss']):.4f} (95% CI {float(r['lo']):.4f}–{float(r['hi']):.4f}). "
    summary+='\n\nChance log loss is 0.6931; original atomic-feature loss remains 0.9192. Both prompts, negative coefficients, ranking-only results, nuisance comparisons and ambiguous results are reported. These response-quality reward models are neither direct utility meters nor evidence about Luna’s internal reward implementation. No new Luna observations or reward-model fine-tuning were performed.'
    if len(summary.split())>350:raise ValueError('Paper summary exceeds 350 words')
    text(out/'PAPER_READY_SUMMARY.md',summary+'\n')
    text(out/'RESEARCHER_HANDOFF.md',result[:result.index('## Primary factorial results')]+'''The implementation and launch commands are in reward_model_baselines_fp32_v2/RUNPOD_GUIDE.md. Reproduction requires the prepared input seals, immutable score receipts, source-fit seal, code hashes and Pixi lock. Coefficients are in COEFFICIENTS.csv. Positive beta raises a predicted preference when the outcome's RM score increases; negative beta reverses that relationship. Gamma increases the canonical first item's preference when it is physically first, and reverses sign when shown second. Equal reward differences are neutral after averaging the two orders. Prompt changes can change reward ranking; source-only CV determines the primary framing and factorial performance never does. These are associations with expressed choices, not internal model mechanisms.\n\nBilling/Pod termination must be reconciled from the RunPod account and durable remote verification; local execution duration is not an invoice. No account invoice or remote termination is inferred from this report.\n''')
    status=dict(status='COMPLETE_EXPLORATORY_REPORT',figures=3,primary_channels=4,paper_summary_words=len(summary.split()),evaluation_seal_sha=sha(evaluation/'EVALUATION_SEAL.json'),billing='REQUIRES_ACCOUNT_RECONCILIATION')
    freeze(out/'REPORT_STATUS.json',status);seal(out/'REPORT_SEAL.json',list(out.iterdir()));return status
