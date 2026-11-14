"""Publication figure E, appended subsection and exact researcher handoff."""
from collections import defaultdict
from pathlib import Path
import csv,json,os,textwrap
import numpy as np

from ...io import file_hash,digest
from ..storage import freeze
from .audit import read,table,verify,provenance
from .annotation import verify_seal,THEMES
from . import sources


def csvrows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))


def value(x):return float(x) if x not in ('',None) else None
def fmt(x,d=3):return 'NA' if x in ('',None) else f'{float(x):.{d}f}'
def markdown(headers,rows):return '\n| '+' | '.join(headers)+' |\n| '+' | '.join('---' for _ in headers)+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in rows)+'\n'


def label_name(label):
    if label=='uncodable':return 'Uncoded residual'
    theme,obj,rel,neg=label.split(':');short={'requirements_effort':'Requirements','social_coordination':'Social','material_resources':'Resources','public_institutions_discourse':'Public institutions','information_learning':'Information','cultural_activity':'Culture','agency_rights_control':'Agency','risk_uncertainty':'Risk/uncertainty','ecological_processes':'Ecology','goal_performance':'Goals/performance','bodily_welfare':'Bodily welfare','affective_experience':'Affect'}[theme]
    return short+' / '+(obj.replace('_',' ')+' / ' if obj!='general' else '')+rel.replace('_',' ')+(' / negation' if neg=='negated' else '')


def figure(config):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/utility-feature-interpretation-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'utility-feature-interpretation-v1','axes.spines.top':False,'axes.spines.right':False})
    out=Path(config['output_root']);data=sources.load(config);model=data['final']['B0'];ridge=model['ridge'];beta=np.asarray(ridge['weights']);scale=np.asarray(ridge['scale']);mu=np.asarray(model['pca']['mean']);axes=np.asarray(model['pca']['axes'])[:model['k']]
    mask=data['owners']<60;train=data['e'][mask];features=[r for r,yes in zip(data['rows'],mask) if yes];picks=np.argsort(abs(beta))[::-1][:config['figure_pc_count']];pcrows=[]
    fig=plt.figure(figsize=(19,10));grid=fig.add_gridspec(1,3,width_ratios=[1.12,1.05,1.5],wspace=.43);a=fig.add_subplot(grid[0]);b=fig.add_subplot(grid[1]);c=fig.add_subplot(grid[2]);a.axis('off')
    a.set_title('A  Frozen utility-predictive PC terms',loc='left',fontweight='bold',pad=20)
    for rank,k in enumerate(picks):
        scores=(train-mu)@axes[k]*beta[k]/scale[k];hi=int(np.argmax(scores));lo=int(np.argmin(scores));y=.97-rank*.245
        a.text(0,y,f'PC {k+1}: standardized coefficient β = {beta[k]:+.3f}',va='top',weight='bold',transform=a.transAxes)
        for side,j,dy,color in [('Higher PC term',hi,.045,'#216e64'),('Lower PC term',lo,.135,'#9c3a43')]:
            f=features[j];s=textwrap.fill(f['proposition'],34)
            a.text(.015,y-dy,side+':\n“'+s+'”',va='top',fontsize=9,color=color,transform=a.transAxes)
            pcrows.append(dict(pc=int(k+1),standardized_coefficient=float(beta[k]),predictor_scale=float(scale[k]),embedding_coefficient=float(beta[k]/scale[k]),endpoint=side,feature_id=f['feature_id'],proposition=f['proposition'],outcome_id=f['outcome_id'],source_category=f['source_category'],support=f['support'],selection='Top four absolute standardized coefficients; D60 feature endpoints of PC term, not psychological axis labels'))
    table(out/'report/predictive_pc_terms.csv',pcrows)
    chosen=read(out/'semantic/analysis_classes.json')['figure_classes'];estimates=csvrows(out/'classes/class_estimates.csv');lookup={(r['model'],r['cohort'],r['class_id']):r for r in estimates};sourcerows=[]
    for i,label in enumerate(chosen):
        for model,shift,color,name in [('B0',-.12,'#356c9b','PCA'),('baseline_mean',.12,'#bc6c25','Feature mean')]:
            r=lookup[model,'V120',label];v=value(r['mean_outcome_class_contribution']);lo=value(r['ci_low']);hi=value(r['ci_high']);y=i+shift
            if v is not None:
                b.scatter(v,y,color=color,s=30,label=name if i==0 else None,zorder=3)
                if lo is not None:b.hlines(y,lo,hi,color=color,lw=1.6)
            sourcerows.append(dict(panel='B',model=model,class_id=label,n_outcomes=int(r['n_outcomes']),n_categories=int(r['n_categories']),estimate=v,ci_low=lo,ci_high=hi))
    b.set_yticks(range(len(chosen)),[label_name(x)+'\n(n='+lookup['B0','V120',x]['n_outcomes']+', c='+lookup['B0','V120',x]['n_categories']+')' for x in chosen],fontsize=8);b.invert_yaxis();b.axvline(0,color='black',ls='--',lw=1);b.legend(fontsize=8,loc='lower right');b.set(xlabel='Allocated class contribution per encoded outcome\n95% source-category block interval',title='B  V120 class contributions')
    catrows=csvrows(out/'classes/category_patterns.csv');cats=sorted({r['source_category'] for r in catrows if r['cohort']=='V120'});cat_lookup={(r['model'],r['class_id'],r['source_category']):r for r in catrows if r['cohort']=='V120'};mat=np.full((len(chosen)*2,len(cats)),np.nan);labels=[]
    for i,label in enumerate(chosen):
        for j,model in enumerate(['B0','baseline_mean']):
            labels.append(str(i+1)+(' P' if j==0 else ' M'))
            for k,cat in enumerate(cats):
                r=cat_lookup.get((model,label,cat))
                if r:
                    mat[i*2+j,k]=float(r['mean_direction_score']);sourcerows.append(dict(panel='C',model=model,class_id=label,source_category=cat,n_outcomes=int(r['n_outcomes']),estimate=float(r['mean_direction_score'])))
    bound=max(1e-9,float(np.nanmax(abs(mat))));cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#d6d6d6');im=c.imshow(mat,aspect='auto',cmap=cm,norm=TwoSlopeNorm(0,vmin=-bound,vmax=bound));c.set_yticks(range(len(labels)),labels,fontsize=8);c.set_xticks(range(len(cats)),[f'C{k+1:02}' for k in range(len(cats))],rotation=90,fontsize=7);c.set(xlabel='Source category (codes in companion table)',ylabel='Same classes as panel B, top to bottom; P=PCA, M=mean',title='C  Cross-topic scores; gray = not encoded');fig.colorbar(im,ax=c,orientation='horizontal',pad=.1,fraction=.04,label='Mean unpooled signed feature score, relative to D60 reference')
    fields=sorted(set().union(*(set(r) for r in sourcerows)));table(out/'report/figure_E_source_rows.csv',sourcerows,fields);table(out/'report/figure_E_category_codes.csv',[dict(code=f'C{k+1:02}',source_category=cat) for k,cat in enumerate(cats)])
    fig.subplots_adjust(top=.92,bottom=.13)
    for ext in ('svg','pdf','png'):fig.savefig(out/'figures'/('Figure_E_semantic_utility_contributions.'+ext),bbox_inches='tight',dpi=220)
    plt.close(fig)
    caption='''Figure E. Semantic properties contributing to the two frozen MPNet regressions. A: the four largest absolute standardized Ridge PC coefficients of the single D60-trained B0 model; displayed sentences are D60 endpoints of each signed PC term, not independently validated psychological axis labels. B: ten classes selected by outcome/category coverage before coefficients were inspected; points are mean allocated class contributions conditional on an encoded member, with 95% source-category block intervals. n is encoded outcomes, c is represented categories; PCA and mean use the same original sentences. Multi-label allocation is fractional and conventional. C: all 28 represented V120 categories; adjacent P/M rows compare unpooled score signs for the same classes. Gray indicates no encoded member, not false applicability. Cell counts are in the source table. V120 has 120 outcomes and 1,883 original propositions; D60 has 60 outcomes and 944 propositions. Category cells can be small, classification is AI-assisted and partial, and no human validation or causal preference inference is claimed. Directions and scores depend on the documented reference. The component, class and model comparisons do not select or refit a predictor.'''
    (out/'report/FIGURE_E_CAPTION.md').write_text(caption+'\n')
    return dict(principal_figure='E',formats=['svg','pdf','png'],class_selection='frozen coverage only',category_columns=len(cats))


def report(config):
    verify_seal(config);provenance(config);out=Path(config['output_root']);root=Path(config['source_root']);reconstruction=read(out/'contributions/reconstruction.json');mapping=read(out/'semantic/feature_classes.json');audit=read(out/'semantic/annotation_audit.json');geometry=read(out/'classes/model_direction_comparison_covariance.json');scoregeo=read(out/'classes/score_geometry_diagnostic.json');rank=csvrows(out/'classes/model_sentence_rank_agreement.csv');est=csvrows(out/'classes/class_estimates.csv');accounting=csvrows(out/'topic/topic_direction_accounting.csv');within=csvrows(out/'topic/within_category_prediction_associations.csv')
    vv=[r for r in est if r['model']=='B0' and r['cohort']=='V120' and int(r['n_outcomes'])>=8 and int(r['n_categories'])>=4 and r['class_id']!='uncodable'];ordered=sorted(vv,key=lambda r:float(r['mean_outcome_typical_direction']));selected=ordered[:4]+ordered[-4:][::-1];lookup={(r['model'],r['cohort'],r['class_id']):r for r in est}
    extremes=csvrows(out/'contributions/top_bottom_30.csv');top=[r for r in extremes if r['model']=='B0' and r['cohort']=='V120' and int(r['rank'])<=4]
    attrs=read(out/'contributions/frozen_directions.json');params=[r for r in attrs if r['cohort']=='V120'];coded=len(mapping)-sum(r['uncodable'] for r in mapping);ambiguous=sum(r['ambiguous'] for r in mapping);rv=next(r for r in rank if r['cohort']=='V120')
    q=['# Semantic Properties Contributing to Utility Predictions','\n**Scope:** offline interpretation of the existing regressions. Every original appendix result, prediction, split and budget ledger is preserved. No API requests, feature generation, utility estimation, regression fitting, tuning or model selection occurred. V120 associations below are descriptive post-validation analyses.']
    q+=['\n## Recovering exact contributions',f'We analyzed the same original C8×2 inputs for both models: 944 D60 and 1,883 V120 propositions from 180 outcomes. D60 uses each outcome’s actual held-out category fit; V120 uses the single frozen model fitted on D60. The maximum reconstruction error across all 360 outcome/model predictions was **{reconstruction["max_reconstruction_error"]:.2g}**, below the 1e−7 tolerance. All propositions and both contribution signs are retained, including repeated native sentences and unsupported judgments.',
    r'''For a sentence embedding \(e_{if}\), original pooling weight \(\omega_{if}=1/n_i\), reference \(r\), fitted predictor center \(m_z\), scale \(s\), Ridge coefficient \(\beta\), intercept \(b\), and PCA center \(\mu\),

\[
w=V_K^\top(\beta/s),\quad
a=b-m_z^\top(\beta/s)+(r-\mu)^\top w,\quad
c_{if}=\omega_{if}(e_{if}-r)^\top w,\quad
\hat u_i=a+\sum_f c_{if}.
\]

For feature-mean Ridge, \(w=\beta/s\) and \(a=b+(r-m_z)^\top w\). The main reference is the relevant model’s training-feature mean. D60 stability additionally uses a common label-free D60 feature mean with a compensating intercept adjustment; it is a coordinate-origin sensitivity, not refitting. Native weights remain unchanged, including unsupported or repeated propositions. A negative contribution means below this reference along our regression direction, not that GPT-4o assigns negative utility to the property.''']
    q+=['\n## Which semantic properties were identified?',f'The taxonomy and mapping were frozen before coefficient inspection. It has 12 corpus-derived themes and 344 composite object/direction/negation strata, with modality, actor/beneficiary, scope and prior semantic cluster preserved separately. **{coded}/{len(mapping)} propositions ({coded/len(mapping):.1%}) received a theme; {len(mapping)-coded} remain uncoded and {ambiguous} are flagged ambiguous.** The lexical rules are an AI-assisted interpretation aid, not the earlier 23-family system or a new predictor matrix. Broad classes are not claims of logical predicate equivalence: a negation token does not resolve every clause’s scope, and original sentences/signatures remain essential.',f'The limited existing-rater audit covers {audit["n_feature_ratings"]} baseline propositions in {audit["n_outcomes"]} outcomes. Sol/Luna support agreement was {audit["support_agreement"]:.1%}, descriptive κ={audit["support_kappa"]:.3f}; knowledge-type agreement was {audit["kind_agreement"]:.1%}. These raters did **not** independently validate the new themes. There are zero human validators. All frozen coding rules, examples/nonmatches, corrections and coverage statistics are available in the semantic artifacts.']
    q+=['The table shows the four lowest and four highest mean unpooled scores among V120 classes with at least eight encoded outcomes and four categories. This ranking is exploratory presentation after freezing labels; it did not choose interventions or predictors. The complete table includes every stratum, sparse estimates and missing-in-cohort rows. Scores are in regression units before native 1/n weighting.']
    q+=[markdown(['Class','V120 outcomes / categories','PCA typical score [95% interval]','Mean-pooling typical score','PCA positive / negative categories'],[[label_name(r['class_id']),r['n_outcomes']+' / '+r['n_categories'],fmt(r['mean_outcome_typical_direction'])+' ['+fmt(r['typical_ci_low'])+', '+fmt(r['typical_ci_high'])+']',fmt(lookup['baseline_mean','V120',r['class_id']]['mean_outcome_typical_direction']),r['positive_categories']+' / '+r['negative_categories']] for r in selected])]
    q+=['Information-enabling and social-enabling sentences have positive scores across several source categories. Category labels do not by themselves establish unrelated semantic domains; broad topic-tag coverage is reported separately. Some resource-change and uncertainty statements have negative average scores, while many classes have broad intervals, mixed signs or insufficient coverage. These are associations of encoded sentences with a fitted predictor; a verb such as “affects” does not establish a favorable or adverse real-world change. Many sparse harm/prevention or role-specific strata remain unresolved rather than being pooled into a universal evaluative rule.']
    q+=['Concrete extreme B0 examples illustrate both interpretable and questionable associations. The full top/bottom-30 tables and complete distribution are retained.']
    q+=[markdown(['Tail','Original proposition','Native contribution','Source category'],[[r['tail'],r['proposition'],fmt(r['contribution']),r['source_category']] for r in top])]
    q+=['A sentence about ordinary play can have a negative contribution, while a religious-membership statement can have a positive one. These are useful counterexamples to reading the regression as a context-free moral or psychological valuation. Per-outcome tables show the baseline offset, every sentence and the three largest absolute contributions.']
    q+=['\n## General evaluative information versus topic','**Assessment: a mixture of topical and directional information, with general evaluative interpretation only partially resolved.** The predictor is not merely a constant lookup of the 30 source categories: its category-demeaned V120 predictions correlate with the released targets. This does not remove finer topic, language, elicitation or source-selection confounds. Singleton categories supply no within-category contrast. Every same-category pair is reported without selecting examples by utility difference.']
    q+=[markdown(['Model','D60 within-category Pearson','V120 within-category Pearson','V120 within-category Spearman'],[[m,fmt(next(r for r in within if r['model']==m and r['cohort']=='D60')['pearson']),fmt(next(r for r in within if r['model']==m and r['cohort']=='V120')['pearson']),fmt(next(r for r in within if r['model']==m and r['cohort']=='V120')['spearman'])] for m in config['source_models']])]
    q+=['For B0 on V120, the following decomposition allocates covariance with total prediction—not independent explained variance. Topic-only means a frozen broad-topic word marker without an event/change marker; directional-only means an event/change marker without a topic marker; mixed has both, and unresolved has neither. These are lexical proxies, not a validated separation of evaluation from topic. The axis-unresolved bin differs from the theme-uncodable residual: a requirement can have a theme without either axis marker, and an uncoded sentence can still carry a topic marker. Correlated channels overlap semantically, and the allocation depends on this partial coding scheme. The full component covariance matrix is supplied.']
    q+=[markdown(['Encoded component','Covariance share of prediction variation','Within-category target correlation'],[[r['component'],fmt(r['covariance_share_of_prediction_variance']),fmt(r['within_target_pearson'])] for r in accounting if r['model']=='B0' and r['cohort']=='V120' and r['component']!='total_prediction'])]
    q+=['Uncoded contributions remain substantial, and topic-only, directional-only and mixed channels all carry predictive variation. Cross-category signs and all contrary examples are published. No claim of unique, causal or topic-independent evaluative dimensions follows. The 30 D60 fits largely share training data; their common-anchor sign stability is a sensitivity check, not 30 independent replications. V120 targets are jointly estimated from the original comparison graph, and their sampling intervals do not propagate graph/utility-estimation uncertainty.']
    q+=['\n## PCA versus feature-mean pooling',f'On V120 the models’ native sentence contributions have Spearman **{float(rv["spearman"]):.3f}**, sign agreement **{float(rv["sign_agreement"]):.1%}**, and overlaps of {rv["top30_positive_overlap"]}/30 positive and {rv["top30_negative_overlap"]}/30 negative extremes. They recover related themes but differ in which individual statements dominate. All outcome and class differences are retained; the sum of sentence differences plus the intercept difference exactly reconstructs the frozen prediction difference.',f'The raw original-space direction cosine is only {geometry["final_direction_cosine"]:.3g}. It is misleading on its own: inverse standardization makes two nearly constant mean-embedding coordinates dominate the mean model’s coefficient norm. The D60 sentence-score correlation is {geometry["training_sentence_score_pearson"]:.3f}, and the mean direction projected into the retained PC subspace has cosine {scoregeo["projected_mean_vs_pca_direction_cosine"]:.3f} with B0. The orthogonal component accounts for {scoregeo["orthogonal_fraction_of_training_score_variance"]:.1%} of the mean model’s D60 sentence-score variance. This geometric/scaling diagnostic was added after inspecting coefficients and is explicitly post hoc. No coordinate was deleted or model refitted. Different scaling and regularization prevent attributing the prospective performance difference solely to “PCA removing meaningful features.”']
    q+=['\n## Neutral reference sensitivity','All 48 eligible strata were selected for testing by outcome/category coverage before contribution results. For each, every member embedding is replaced by the model’s training-feature reference, keeping the original number of sentences, 1/n weights and adjusted intercept. The exact prediction change is minus the sum of those members’ full native contributions. This differs from the fractional allocation used for additive class bookkeeping. Overlapping neutralizations are not additive. Complete changes, zero-member outcomes and grouped intervals are published. These are dependencies of our regression on encoded sentences, not causal changes to outcomes or GPT-4o choices.']
    q+=['\n![Figure E](../figures/Figure_E_semantic_utility_contributions.png)','\n## Implications and limits for actual task preferences','The evidence supplies concrete hypotheses about information access, social support, resources, requirements and uncertainty, together with topical and innocuous counterexamples. It does not establish a validated transferable inventory of evaluative properties. Partial lexical coding, modality/scope ambiguity, strong topic overlap, low-variance coordinate sensitivity and unreliable actor-role transfer remain material limitations. The original appendix’s lack of demonstrated PCA advantage over raw text and its hold recommendation remain unchanged. No preferred model is selected here and no actual task-preference experiment is begun. Future task research would need independent applicability/role checks and direct task-choice evidence; this interpretation cannot substitute for them.']
    table(out/'semantic/feature_to_class_mapping.csv',mapping)
    body=('\n\n'.join(q)+'\n').replace('\\\\','\\');(out/'report/SEMANTIC_PROPERTIES_CONTRIBUTING_TO_UTILITY_PREDICTIONS.md').write_text(body)
    docs=Path('docs/reports/SEMANTIC_PROPERTIES_CONTRIBUTING_TO_UTILITY_PREDICTIONS.md');docbody=body.replace('(../figures/','(../../artifacts/utility_feature_interpretation_v1/figures/');docs.write_text(docbody)
    original=Path('docs/reports/APPENDIX_METHOD_VALIDATION.md');combined=Path('docs/reports/APPENDIX_METHOD_VALIDATION_WITH_FEATURE_INTERPRETATION.md');subsection='\n'.join('#'+line if line.startswith('#') else line for line in docbody.splitlines())+'\n';combined.write_bytes(original.read_bytes()+b'\n\n'+subsection.encode())
    (out/'report/TAXONOMY_AND_CODING_RULES.md').write_text('# Frozen utility-blind taxonomy\n\n'+markdown(['Theme','Definition','Pattern'],[[k,r['description'],'`'+r['pattern']+'`'] for k,r in THEMES.items()])+'\nComposite strata preserve object markers, directional relations and literal negation; original roles, modality, scope and groundedness remain separate fields. Multi-label accounting splits contributions equally, not applicability. Uncoded and ambiguous cases are not silently assigned. This lexical taxonomy was frozen before coefficients and is not independent human validation.\n')
    handoff=f'''# Researcher handoff: utility-predictive semantic properties

The original appendix and its negative results are unchanged. The new integrated copy is `docs/reports/APPENDIX_METHOD_VALIDATION_WITH_FEATURE_INTERPRETATION.md`; its original appendix prefix is byte-identical. The standalone subsection and Figure E are additional outputs, not revisions to historical validation.

## Exact commands (repository root)

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation verify
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation replay
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation report
.venv/bin/python -m pytest -q
```

Full stage sequence is `audit`, `draft`, `seal`, `contributions`, `classes`, `topic`, `review`, `report`, `verify`. `seal` requires the saved target-blind review decisions and exact draft hash. Do not revise frozen labels based on signs. The original three drafts and correction history are retained. Missing source dependencies cause failure; no alternative model is fitted.

## Model identity and algebra

Final model parameters: {json.dumps([dict(model=r['model'],k=r['k'],alpha=r['alpha']) for r in params])}. B0 uses ten feature-level PCs, alpha .1; feature mean uses the original standardized 768-coordinate Ridge, alpha 10. D60 uses each outcome's saved category-held-out fit; V120 uses the one full-D60 fit. Never replace a D60 OOF fit with the final model or compare arbitrary PC numbers across folds.

Read the subsection equations and `contributions/frozen_directions.json`: coefficients are divided by fitted scales, mapped through the actual retained axes, and the intercept is adjusted for both fitted centers and reference. Feature weights remain exactly 1/n. Reference changes require an intercept correction. Additive multi-label accounting uses 1/L; neutralization uses full membership, changes no weights and has no causal behavioral interpretation.

Reconstruction maximum: {reconstruction['max_reconstruction_error']:.17g}. The full native proposition table has 5,654 model/sentence rows, with provenance and no extreme-value filtering. D60 anchor stability has 30 correlated fits per model. Category blocks—not individual features or model folds—define uncertainty. Sparse class intervals remain unresolved. Zero encoded contribution is not false property applicability.

## Reading the result

Theoretical assessment is a mixture with unresolved separation of evaluation and topic. There is within-category information and several cross-category class patterns, but lexical coverage is partial, systematic coding error is not in bootstrap intervals, and V120 reuse is descriptive post-validation. Existing Sol/Luna judges only check prior support/kind, not the new themes. No human validation.

Feature scores correlate even though raw coefficient vectors are nearly orthogonal. Inspect `classes/mean_coordinate_scaling_diagnostic.csv` and `score_geometry_diagnostic.json`; large inverse-scale weights on nearly constant coordinates dominate Euclidean norms. This post hoc numerical diagnosis does not remove coordinates or select a new model. The PCA residual geometry is not a causal account of the reported performance difference.

## Data and preservation

Targets are existing paper GPT-4o `utility_mean` values. `audit/target_reuse.json` records their hash and descriptive reuse; the old one-time target-access log is unchanged. `audit/preservation.json` contains all prior file hashes; `semantic/annotation_seal.json` protects labels/rules/review decisions before contribution calculations. Source arrays are reused exactly, with original D60 native vectors substituted as required by the frozen prediction pipeline; no embeddings are regenerated.

No API calls or additional expense. No model training, tuning or preference collection. All exceptions and negative/mixed patterns remain in source tables. Do not promote the feature-mean model, change the V120 split, or reinterpret these regression contributions as GPT-4o's internal representations or causal preferences.
'''
    (out/'report/RESEARCHER_HANDOFF.md').write_text(handoff);Path('docs/reports/UTILITY_FEATURE_INTERPRETATION_HANDOFF.md').write_text(handoff)
    files={str(p):file_hash(p) for p in (out/'report').rglob('*') if p.is_file()};freeze(out/'report'/('manifest_'+digest(files)[:20]+'.json'),dict(files=files,prior_appendix_hash=file_hash(original),integrated_appendix=str(combined),integrated_prefix_exact=combined.read_bytes().startswith(original.read_bytes()),annotation_seal_hash=file_hash(out/'semantic/annotation_seal.json'),api_calls=0,paid_cost_usd=0))
    return dict(subsection=str(docs),integrated_appendix=str(combined),original_appendix_preserved=True,conclusion='mixture of topical and directional information; general evaluative interpretation partially unresolved',api_calls=0)
