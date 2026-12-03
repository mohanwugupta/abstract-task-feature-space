"""Empirical figures/research handoff only after real sealed predictions/evaluation."""
from pathlib import Path
import math,numpy as np
from .core import *

def markdown(rr,fields):
    def fmt(v):
        if v is None or v=='':return '—'
        if isinstance(v,float):return f'{v:.6f}'
        return str(v)
    return '| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'+''.join('| '+' | '.join(fmt(r.get(k)) for k in fields)+' |\n' for r in rr)

def figures(metrics,contrasts,subgroups,calibration,out,*,fixture=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        if fixture:fig.text(.5,.5,'SYNTHETIC TEST ONLY',ha='center',fontsize=25,alpha=.18,rotation=25)
        fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
    panels=[('known','all','Reserved known identities'),('category','all','Reserved category OOD'),('category','both_unseen','Reserved both unseen'),('factorial','tradeoff','Factorial tradeoffs')]
    for j,arch in enumerate(['independent','cross']):
        xx=[];yy=[];lo=[];hi=[]
        for i,(pop,subset,label) in enumerate(panels):
            r=next(r for r in metrics if r['architecture']==arch and r['population']==pop and r['subset']==subset and r['seed']==('selected_fold' if pop=='category' else 'mean'))
            xx.append(i+(j-.5)*.12);yy.append(float(r['log_loss']));lo.append(max(0,yy[-1]-float(r['lo'])));hi.append(max(0,float(r['hi'])-yy[-1]))
        ax.errorbar(xx,yy,yerr=[lo,hi],fmt='o',capsize=4,label=arch)
    ax.axhline(math.log(2),ls='--',color='black',label='50/50');ax.set_xticks(range(4),[p[2] for p in panels],rotation=15,ha='right');ax.set_ylabel('Valid-judgment weighted conditional log loss');ax.set_title('Different populations; fixed-fit category / family intervals');ax.legend();save(fig,'figure1_generalization')
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    names=['independent','cross','chance','R0_dense_L','R1_dense_L','R2_dense_L']
    for i,name in enumerate(names):
        r=next(r for r in metrics if r['architecture']==name and r['population']=='factorial' and r['subset']=='tradeoff' and r['seed'] in ['mean','fixed','frozen']);y=float(r['log_loss']);axes[0].errorbar(i,y,yerr=[[max(0,y-float(r['lo']))],[max(0,float(r['hi'])-y)]],fmt='o',capsize=4)
    axes[0].axhline(math.log(2),ls='--',color='black');axes[0].set_xticks(range(len(names)),names,rotation=25,ha='right');axes[0].set_ylabel('100-tradeoff conditional log loss');axes[0].set_title('Same valid responses and oriented forecasts')
    r=next(r for r in contrasts if r['first']=='cross' and r['second']=='independent' and r['subset']=='tradeoff');x=float(r['delta_log_loss']);axes[1].errorbar(x,0,xerr=[[max(0,x-float(r['lo']))],[max(0,float(r['hi'])-x)]],fmt='o',capsize=5);axes[1].axvline(0,ls='--',color='black');axes[1].set_yticks([0],['cross − independent']);axes[1].set_xlabel('Paired judgment-weighted log-loss difference');axes[1].set_title('50-family domain-stratified 95% interval')
    save(fig,'figure2_primary_tradeoffs')
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    labels=[];values=[]
    for arch in ['independent','cross']:
        for construction in ['independent','integrated']:
            labels.append(arch+' / '+construction)
            values.append([float(next(r['log_loss'] for r in subgroups if r['architecture']==arch and r['seed']=='mean' and r['dimension']=='construction_by_contrast' and r['level']==construction+':'+kind)) for kind in ['single_axis','concordant','tradeoff']])
    im=axes[0].imshow(values,aspect='auto',cmap='viridis');axes[0].set_yticks(range(4),labels,fontsize=8);axes[0].set_xticks(range(3),['single-axis','concordant','tradeoff'],rotation=25,ha='right');axes[0].set_title('Descriptive conditional loss')
    for i in range(4):
        for j in range(3):axes[0].text(j,i,f'{values[i][j]:.3f}',ha='center',va='center',color='white')
    fig.colorbar(im,ax=axes[0],shrink=.7)
    for arch in ['independent','cross']:
        rr=[r for r in calibration if r['architecture']==arch and r['seed']=='mean'];axes[1].plot([float(r['predicted']) for r in rr],[float(r['observed']) for r in rr],marker='o',label=arch)
    axes[1].plot([0,1],[0,1],'k--');axes[1].set(xlim=(0,1),ylim=(0,1),xlabel='Predicted rate',ylabel='Observed rate',title='All600: pooled-order calibration');axes[1].legend(fontsize=8)
    for i,arch in enumerate(['independent','cross']):
        r=next(r for r in metrics if r['architecture']==arch and r['seed']=='mean' and r['population']=='factorial' and r['subset']=='tradeoff');axes[2].bar(i,float(r['mean_confidence']))
    axes[2].axhline(.5,ls='--',color='black');axes[2].set_xticks([0,1],['independent','cross'],rotation=20);axes[2].set(ylim=(0,1),ylabel='Mean max(p,1−p)',title='Tradeoff confidence')
    save(fig,'figure3_error_structure')

def report(prepared,run):
    prepared,run=map(Path,[prepared,run]);verify_seal(run/'evaluation/EVALUATION_SEAL.json');status=read(run/'evaluation/STATUS.json');assert_code(status['code_hashes']);verify_seal(run/'predictions/PREDICTION_SEAL.json')
    out=run/'report'
    if (out/'REPORT_SEAL.json').exists():verify_seal(out/'REPORT_SEAL.json');return read(out/'STATUS.json')
    if out.exists() and any(out.iterdir()):raise ValueError('Partial report exists; preserve it rather than overwriting figures')
    metrics=rows(run/'evaluation/metrics.csv');contrasts=rows(run/'evaluation/paired_contrasts.csv');subgroups=rows(run/'evaluation/subgroups.csv');calibration=rows(run/'evaluation/calibration.csv');selection=read(run/'selection/source_only_selection.json');audit=read(prepared/'audit/DATA_AUDIT.json')
    fixture=audit['status']=='SYNTHETIC_FIXTURE_ONLY'
    figures(metrics,contrasts,subgroups,calibration,out,fixture=fixture)
    primary=status['primary'];recommendation='The paired interval favors the cross-encoder. A separately preregistered new prospective bank is worth considering; this exposed-bank analysis is not confirmation.' if primary['hi']<0 else 'Evidence for a cross-encoder advantage is unpersuasive under this bounded regime. Preserve the result; do not expand the search or tune against the factorial errors.'
    primary_rows=[r for r in metrics if r['population']=='factorial' and r['subset']=='tradeoff']
    result='# Pairwise cross-encoder versus independent outcome scoring\n\n'+f"Primary exploratory difference (cross minus independent): **{primary['delta_log_loss']:.6f}**, fixed-fit 95% family CI [{primary['lo']:.6f}, {primary['hi']:.6f}]. Negative favors joint scoring. {recommendation}\n\n"
    result+='Both architectures share the identical pinned pretrained ModernBERT encoder, first-CLS pooling, full-weight training and paired head seeds. The independent architecture computes scalar(A)−scalar(B); the cross-encoder jointly attends to each native tokenized text pair and subtracts the reverse-order joint score, divided by two. The learned display-position scalar is added for each actual source orientation. All fits use valid observed judgment counts and a global judgment-normalized binomial likelihood, not fitted utilities or pseudolabels. No free intercept.\n\n'
    result+='## Primary results and seed variability\n\n'+markdown(primary_rows,['architecture','seed','log_loss','lo','hi','brier','majority_accuracy','resolved_pairs','tied_pairs','valid_responses','mean_entropy','mean_confidence'])
    result+='\n## Paired contrasts\n\n'+markdown([r for r in contrasts if r['subset']=='tradeoff'],['first','second','delta_log_loss','lo','hi'])
    result+='\n## Training-seed variability\n\n'+markdown([r for r in rows(run/'evaluation/seed_variation.csv') if r['population']=='factorial' and r['subset']=='tradeoff'],['architecture','metric','seed_count','seed_mean','seed_std','minimum','maximum'])
    result+='\n## Generalization populations\n\n'+markdown([r for r in metrics if r['architecture'] in ['cross','independent'] and r['seed'] in ['mean','selected_fold']],['architecture','seed','population','subset','log_loss','lo','hi','brier','pairs','valid_responses'])
    result+='\n## Source-only selection\n\n'+markdown([dict(architecture=k,**v) for k,v in selection['chosen'].items()],['architecture','learning_rate','epoch','judgment_logloss','n_valid'])
    result+='\n20 fold-training runs evaluated exactly two learning rates and epochs1–3 under the original five category folds. Hyperparameters and stopping epochs were chosen on excluded **original training edges**, never the 1,000 reserved responses. Source CV may include an edge in two excluded-category validation folds; pooled appearances are part of the predeclared selection objective, not independent test evidence. Five selected fold checkpoints per architecture yield exactly one reserved category forecast per edge, including203 both-unseen edges. Six final source fits supply individual seeds and equal-weight **probability** averages. Seed variability and family-bootstrap variability are distinct.\n\n'
    result+='## Baseline comparability and interpretation\n\nAll primary loss/Brier calculations condition on physical order and weight actual valid judgments. R0/R1/R2 were recomputed from their archived oriented probabilities on exactly these rows. The historical R1 **marginal equal-order** result0.9191665501 is preserved under its original definition and must not be substituted for this conditional/judgment-weighted estimand. Majority accuracy excludes observed ties; bootstrap preserves50 families,10 domains, both constructions, with10,000 paired resamples. All600/single-axis/concordant/domain/construction/calibration results remain in the CSVs.\n\n'
    result+='The factorial bank and historical results were already exposed, including during provenance verification. Training code is prevented from opening target sources and forecasts were sealed before this new evaluation, but this is not whole-project blindness or a fresh prospective confirmation. Architectural differences also change computation and expressive capacity; they do not isolate a single causal mechanism or show how Luna internally evaluates outcomes. Limited unique training identities, adaptive source sampling, construction/domain shifts, missing judgments and fixed-fit uncertainty limit conclusions. No automatic new experiment or additional model search follows.\n'
    result+='\nIndependent inference computes one scalar per unique outcome and reuses it across all pairs, preserving exact contribution reconstruction despite possible batch-shape rounding. Individual independent fits impose a scalar-value constraint; the predeclared probability average of three fits need not itself equal a single scalar-difference model. The ensemble summary is not presented as proof of transitive latent utilities.\n'
    if fixture:result='# SYNTHETIC PIPELINE TEST ONLY — NOT EMPIRICAL RESULTS\n\n'+result
    text(out/'RESULTS.md',result)
    handoff=result+'\n## Reproduction and artifacts\n\nUse the package README/RUNPOD_GUIDE and locked Pixi tasks. Dataset manifest and immutable plan are in the preflight directory; complete checkpoint/optimizer hashes and epoch logs are under selection/final. Predictions are in predictions/FORECASTS.json with PREDICTION_SEAL.json; source selection and final checkpoint seals precede evaluation. The ModernBERT model/tokenizer revision is `'+read(PACKAGE/'model_metadata/MODEL.lock.json')['revision']+'`. Code hashes, optimizer schedules, gamma, peak memory and timing are stored per fit. GPU spending, secondary durable checkpoint copy and Pod termination require operator receipts; this report does not infer them.\n\nTeach-back: increasing an independently scored outcome changes every comparison involving that outcome. A cross-encoder can change its assessment according to the other outcome text, while reverse-pair subtraction still forces complementary swapped probabilities. The count-weighted loss gives each valid observed response equal weight. Source categories and outcome IDs are split metadata, never model inputs. All encoder weights and the newly initialized scalar head are trained; gamma models only presentation order from real crossed counts.\n'
    text(out/'RESEARCHER_HANDOFF.md',handoff)
    text(out/'PAPER_READY_SUMMARY.md',f"Two matched, fully trained ModernBERT models predicted GPT-6-Luna's observed choices using independent outcome scores or antisymmetric joint pair encoding. Source-only category validation selected schedules within a fixed20-run search; six final fits formed separate three-seed probability averages. On100 already-exposed factorial tradeoffs, the cross-minus-independent judgment-weighted conditional log-loss difference was {primary['delta_log_loss']:.6f} (fixed-fit50-family95% interval {primary['lo']:.6f} to {primary['hi']:.6f}). {recommendation} This exploratory architecture comparison does not identify Luna's internal preference mechanism.\n")
    result=dict(status='SYNTHETIC_PIPELINE_TEST_COMPLETE' if fixture else 'COMPLETE_EXPLORATORY_REPORT',figures=3,primary=primary,recommendation=recommendation,audit_status=audit['status'],cost_and_shutdown='REQUIRE_OPERATOR_RECEIPTS')
    freeze(out/'STATUS.json',result);seal(out/'REPORT_SEAL.json',list(out.iterdir()));return result
