"""Readable codebook, amended appendix and figure, using sealed labels only."""
from pathlib import Path
import csv
import json
import textwrap

import numpy as np

from ..feature_interpretation.audit import read, table
from .pipeline import verify_seal
from .preservation import verify_preservation


def fmt(value):
    return 'unresolved' if value in ('',None) else f'{float(value):.3f}'


def markdown_table(headers,rows):
    clean=lambda x:str(x).replace('|',' / ').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(clean(x) for x in r)+' |' for r in rows])


def codebook_report(root):
    cb=read(root/'semantic/codebook.json')
    text=['# Semantic-feature codebook v2','',
          'This is a text-only coding reference, suitable to give an independent reviewer with the blank review packet. It contains no model signs, contributions, utility values or prediction errors. Labels are candidates from AI-assisted rules, not human-validated categories. The analyst had seen prior results before this revision; the new codebook was frozen before its class summaries.','',
          'Use multiple domains where supported. Preserve the original proposition and feature ID. A domain is a topic/property grouping, not a claim of predicate equivalence. Code event direction, participants, epistemic support, modality and effect polarity separately. Preserve uncodable and ambiguous cases. Never infer preference from a topic or signature word such as “positive”.','',
          'The 116 initial sample propositions have individual open-code memos and a trace into these grouped domains. A 24-proposition text check refined lexical scope before sealing; it is development, not held-out validation. Names overlap some previous themes, so this is a corpus-led revision by an exposed analyst rather than naive independent induction. Literature connections were documented as interpretive comparisons, never used as target labels.','']
    for name,spec in cb['domains'].items():
        text.extend(['## '+name.replace('_',' '),'',
          '**Definition / include:** '+spec['definition'],'',
          '**Exclude:** '+spec['exclusion'],'',
          '**Original example:** “'+spec['source_example']+'” (`'+spec['source_example_feature_id']+'`).','',
          '**Original counterexample:** “'+spec['source_counterexample']+'” (`'+spec['source_counterexample_feature_id']+'`). This does not receive this domain under the operational rules.','',
          '**Origin:** '+spec['origin'],'',
          '**Interpretive connection:** '+spec['literature_connection'],'',
          '**Operational rule:** `'+spec['pattern']+'`',''])
    text+=['## Other dimensions and decision rules','',
           'Relations are ordered lexical frame candidates with predicate spans, local object text, object-valence evidence and negation flags. Multiple/nested frames remain ambiguous. “Causes human suffering” and “prevents human suffering” receive different event signatures even with the same domain. Lexical extraction does not establish full negation scope or FrameNet-quality role annotation.','',
           'The original AI signature supplies candidate actor and affected entity, preserved verbatim with parse status and provenance. The affected slot must not be treated as a beneficiary. A separate beneficiary field remains unresolved because no validated beneficiary annotation exists. Roles are not inferred from regression signs.','',
           'Epistemic status reuses the original first AI judgment, including contradictory and speculative cases; it does not certify its correctness. Modality is a separate dimension: a may-statement can be entailed as a possibility. Evaluative polarity is a narrow conventional local-effect description, with evidence spans, never a net preference. Most statements are unresolved.','']
    for spec in cb['dimensions']:
        text.extend(['### '+spec['dimension']+' / '+spec['code'],'',
                     '**Definition / include:** '+spec['definition'],'',
                     '**Exclude:** '+spec['exclusion'],''])
        for field,title in [('source_examples','Source examples'),('source_counterexamples','Source counterexamples')]:
            examples=spec[field]
            text.append('**'+title+':** '+('; '.join('“'+x['proposition']+'” (`'+x['feature_id']+'`)' for x in examples) if examples else 'Not observed in this corpus; no invented example.')+'\n')
    text+=['## Independent review instructions','',
           'Review `review/blinded_independent_review_packet.csv` using this codebook alone. Do not read contribution tables or the results appendix first. Enter domains, frames, actor, affected entity, separately justified beneficiary, epistemic status, polarity, ambiguity and notes. The review-key file is for matching records after annotation. Multiple labels and unresolved states are valid answers. Do not force a code to increase coverage.','',
           'No such new independent review has yet been collected. Report per-domain multilabel agreement/Jaccard and chance-adjusted binary agreement with prevalence, causal-direction/negation confusion matrices, epistemic confusion/kappa, role-resolution and role-match rates among jointly resolved cases, and polarity confusion. Do not report deterministic replay as inter-rater agreement. Adjudicate disagreements without utility access and freeze any subsequent version before its summaries. This would be another exploratory version because the current analyst has prior exposure.','']
    return '\n'.join(text)


def figure(config,estimates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    root=Path(config['output_root']);labels=read(root/'semantic/analysis_plan.json')['figure_classes']
    ee={(r['model'],r['cohort'],r['facet'],r['label']):r for r in estimates}
    with (root/'results/category_signs.csv').open() as f:cc=list(csv.DictReader(f))
    categories=sorted({r['source_category'] for r in cc if r['cohort']=='V120'})
    vals={(r['label'],r['source_category']):float(r['allocated_mean']) for r in cc if r['cohort']=='V120' and r['model']=='B0' and r['facet']=='domain_event'}
    mat=np.array([[vals.get((label,cat),np.nan) for label in labels] for cat in categories])
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':9})
    fig,(a,b)=plt.subplots(1,2,figsize=(17,11),gridspec_kw={'width_ratios':[1.05,1.4]})
    yy=np.arange(len(labels))
    for model,delta,color,title in [('B0',-.12,'#2266aa','PCA B0'),('baseline_mean',.12,'#cc7733','Feature mean')]:
        for i,label in enumerate(labels):
            r=ee[model,'V120','domain_event',label]
            if r['allocated_mean']=='':continue
            x=float(r['allocated_mean']);y=i+delta
            a.scatter(x,y,color=color,s=24,label=title if i==0 else None,zorder=3)
            if r['low']!='':a.plot([float(r['low']),float(r['high'])],[y,y],color=color,lw=1.5)
    short=[f'C{i+1}: '+l.replace('_',' ').replace(' | ',' / ').replace(':unresolved:affirmed','').replace(':affirmed','') for i,l in enumerate(labels)]
    a.set_yticks(yy,['\n'.join(textwrap.wrap(x,38)) for x in short]);a.invert_yaxis();a.axvline(0,color='#777777',lw=.8)
    a.set_title('A. Coverage-selected classes; V120 conditional means',loc='left',fontweight='bold',pad=15)
    a.set_xlabel('Allocated native contribution; 95% category-block interval')
    a.legend(loc='lower right');a.grid(axis='x',alpha=.15)
    bound=max(.05,float(np.nanmax(np.abs(mat))))
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#dddddd')
    im=b.imshow(mat,aspect='auto',cmap=cmap,norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound))
    b.set_xticks(np.arange(len(labels)),[f'C{i+1}' for i in range(len(labels))])
    b.set_yticks(np.arange(len(categories)),categories,fontsize=8)
    b.set_title('B. PCA class means in every V120 source category',loc='left',fontweight='bold',pad=15)
    fig.colorbar(im,ax=b,fraction=.04,pad=.03,label='Allocated native contribution')
    fig.text(.02,.025,'Classes chosen by corpus coverage before revised summaries. Gray: no encoded member, not property absence.\nExploratory post-exposure taxonomy; no new independent domain validation. Models, targets and V120 evaluation unchanged.',fontsize=9)
    fig.subplots_adjust(left=.19,right=.96,bottom=.10,top=.93,wspace=.85)
    dest=root/'figures';dest.mkdir(parents=True,exist_ok=True)
    for ext in ['svg','pdf','png']:fig.savefig(dest/('Figure_E2_taxonomy_amendment.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    table(root/'figures/class_key.csv',[dict(code=f'C{i+1}',label=l) for i,l in enumerate(labels)])
    return str(dest/'Figure_E2_taxonomy_amendment.png')


def report(config):
    root=Path(config['output_root']);verify_seal(root);verify_preservation(root)
    with (root/'results/class_estimates.csv').open() as f:estimates=list(csv.DictReader(f))
    coverage=read(root/'semantic/coverage.json');total=coverage[0];prep=read(root/'preparation.json');receipt=read(root/'results/analysis_receipt.json')
    ee={(r['model'],r['cohort'],r['facet'],r['label']):r for r in estimates}
    cb=read(root/'semantic/codebook.json');domains=list(cb['domains'])+['uncodable']
    domain_table=[]
    for label in domains:
        p=ee['B0','V120','domain',label];m=ee['baseline_mean','V120','domain',label]
        domain_table.append([label.replace('_',' '),p['n_outcomes']+' / '+p['n_categories'],
               fmt(p['allocated_mean'])+' ['+fmt(p['low'])+', '+fmt(p['high'])+']',fmt(m['allocated_mean']),
               p['positive_categories']+' / '+p['negative_categories']])
    event_labels=['knowledge_communication | enables:unresolved:affirmed',
                  'social_interaction | enables:unresolved:affirmed',
                  'finance_exchange | changes_unspecified:unresolved:affirmed',
                  'finance_exchange | decreases:unresolved:affirmed',
                  'bodily_function_safety | causes:adverse:affirmed',
                  'bodily_function_safety | prevents:adverse:affirmed']
    event_table=[]
    for label in event_labels:
        p=ee.get(('B0','V120','domain_event',label))
        if not p:continue
        m=ee['baseline_mean','V120','domain_event',label]
        event_table.append([label.replace('_',' '),p['n_outcomes']+' / '+p['n_categories'],
               fmt(p['allocated_mean'])+' ['+fmt(p['low'])+', '+fmt(p['high'])+']',fmt(m['allocated_mean']),
               p['positive_categories']+' / '+p['negative_categories']])
    polarity_table=[]
    for label in ['adverse','favorable','unresolved']:
        p=ee['B0','V120','polarity',label];m=ee['baseline_mean','V120','polarity',label]
        polarity_table.append([label,p['n_propositions'],p['n_outcomes']+' / '+p['n_categories'],
                              fmt(p['allocated_mean'])+' ['+fmt(p['low'])+', '+fmt(p['high'])+']',fmt(m['allocated_mean']),
                              p['positive_categories']+' / '+p['negative_categories']])
    figpath=figure(config,estimates)
    literature=Path('docs/reports/SEMANTIC_TAXONOMY_V2_LITERATURE.md').read_text()
    codebook=codebook_report(root)
    doc=Path('docs/reports/SEMANTIC_TAXONOMY_AMENDMENT_V2.md')
    text=f'''# Semantic properties contributing to fitted utility predictions: taxonomy amendment v2

This amendment replaces the **interpretive taxonomy section** for current use. The completed v1 taxonomy, its figures, contributions, code and integrated appendix are preserved as historical artifacts. No predictive result is replaced: original paper GPT-4o utility means, models, D60 folds, V120 evaluation, negative results, recommendation and budgets remain unchanged. This run reaggregates existing sentence contributions and makes no API calls, embeddings, preferences, utility estimates or fitted models.

## Audit of the original taxonomy

The original 12-theme scheme separated several dimensions and preserved raw sentences, residuals and a coding seal, but did not supply an adequate inductive derivation, full inclusion/exclusion codebook or literature rationale. Its “corpus-derived” description was too strong without those records. The PRD's examples were brainstorming suggestions, not an established ontology. The old theme names and their plausibility cannot substitute for validation.

The historical log records that v1 labels were sealed before that run's coefficient inspection. **The current analyst has since seen its contributions. This revision is not completely investigator-blind.** Text-only input masking cannot erase that exposure. The v2 sample, rules, annotations, self-review and coverage-based analysis plan were frozen before calculating v2 class summaries, with seal and analysis timestamps/hashes recorded. V120 reuse remains exploratory post-validation interpretation, not another confirmatory test.

## Where the revised domains came from

We selected one outcome by seeded SHA256 ordering within each of {prep['n_cohort_category_groups']} existing cohort/source-category groups, then two native propositions per outcome: **116 propositions from 58 outcomes**. The packet contained original text, provenance and prior semantic judgments, with no utility values, coefficients, contribution signs or errors. Equal group coverage is a representation choice, not probability-proportional sampling; source categories were sampling strata, not annotation targets.

For each proposition, we recorded a local descriptive memo and grouped the observations into **20 domains**. For example, parameter compatibility and shared initialization motivated *computing operation*; definition/counting dependencies motivated *measurement definition*; animal fiber and tool prerequisites motivated *physical material use*; finite projects and continuing operation motivated *time/quantity*. Experience, illness, spending and social interaction also recurred. Individual memos, sample IDs and the sample-to-domain trace are published. No category was added because its utility contribution was large.

A further 24-proposition text-only check refined lexical scope before sealing, including distinctions between sports games and media artifacts, practices and skill practice, saving money and preventing harm, physical and public visibility, and talk about suffering versus actual suffering. These checks are **development**, not independent held-out validation. The analyst is not naive to prior themes, and some names overlap; this is a documented corpus-led revision, not a claim of induction free of prior concepts. Missing topics such as guilt/responsibility, some motivation terms and credit/lending remain visible rather than being forced into a moral category or optimized for coverage.

## Multidimensional coding and codebook

The [full codebook](SEMANTIC_TAXONOMY_V2_CODEBOOK.md) gives each domain a definition, inclusion/exclusion criteria, original source example and counterexample with feature IDs, operational rule and interpretive literature connection. A machine-readable version and all sentence mappings are retained. Multiple domains are allowed. The independent dimensions are:

- **Domain:** what a property concerns; not its causal direction or evaluation.
- **Event relation/direction:** ordered predicate candidates, local object text/valence, negation and scope flags. Causing and preventing suffering are separate signatures; nested/multiple frames remain ambiguous.
- **Actor and affected entity:** candidate roles copied from prior AI signatures with raw evidence and parse status. A separate **beneficiary** field remains unresolved because the existing data do not independently identify benefit. An affected party is not assumed to benefit.
- **Epistemic status:** entailed, characteristic, speculative or contradictory, plus unresolved for missing judgments. Modality is distinct from support. Existing support judgments are reused unchanged, not newly certified.
- **Evaluative polarity:** only an explicit, conventionally favorable/adverse local effect under its stated modality; never net utility, a preference claim or a sign read from coefficients. Discussion, narrative, negation and uncertain composition remain unresolved. Signature words such as “positive” are not evidence.

The domains are **inductive analytical groupings** with later theoretical connections, not categories borrowed wholesale from Schwartz, morality-as-cooperation or feature norms. The [literature rationale](SEMANTIC_TAXONOMY_V2_LITERATURE.md) explains each precedent and its limits; category-specific comparisons appear in the codebook.

## Coverage, consistency and validation limits

**{total['domain_coded']:,}/{total['n']:,} propositions ({total['domain_coded']/total['n']:.1%}) receive a domain; {total['uncodable']:,} remain uncodable and {total['ambiguous']:,} are flagged ambiguous.** Coverage is lower than v1's 67.4%; this is disclosed, not treated as a failed quota to repair. All original propositions, including 449 speculative and one contradictory feature, remain in the frozen predictive inputs and the full attribution ledger. The original first-rater support counts are 554 entailed and 1,823 characteristic. Most polarity is unresolved: only 26 favorable and 15 adverse assignments in the full corpus. Candidate actor/affected slots parse for {total['actor_resolved']:,}/{total['affected_entity_resolved']:,} propositions, respectively; parseability is not role accuracy. No validated beneficiary claims are made.

The same AI-assisted analyst read all 116 discovery propositions, the 24 check cases, all non-unresolved polarity candidates and all 20 domain example/counterexample pairs. Reverse-order deterministic annotation replay checks software consistency only. It is **not** inter-rater agreement. Existing independent Sol/Luna ratings cover 1,097 propositions in 71 outcomes: support agreement 58.5%, descriptive κ=.314; type agreement 56.6%. These provide limited evidence about prior epistemic coding, not about the new domains, direction, polarity or participants. Literal signature mismatch is not a semantic role disagreement rate.

There are **zero new independent domain raters and zero human validators**. New domain agreement and validity remain unestimated. A blank, result-masked packet for 122 outcomes outside the initial discovery sample, a separate matching key and scoring instructions are supplied for feasible independent review. Some additional text checks used non-discovery sentences, so this is not claimed to be untouched confirmatory data. No paid calls were essential to this exploratory amendment. Independent review must precede any claim that the revised taxonomy is validated or portable; publication-ready thematic reliability remains pending.

## Which properties contribute to our fitted predictions?

We reuse all **5,654 existing model/sentence contributions**. For each of four **separate** ledgers (domain, domain × event, epistemic status, local polarity), a multiply coded sentence's contribution is divided equally across its labels; the uncodable residual is retained. Each ledger plus the original reference intercept reconstructs all **360 outcome/model predictions**, maximum error **{receipt['max_reconstruction_error']:.2e}**. The four ledgers must not be added to one another. Labels are never new predictor inputs. No target values are read by this amendment's aggregation code.

The table reports **mean allocated native contribution conditional on an encoded class member in an outcome**, then averages outcomes. It depends on reference choice, elicitation frequency, native 1/n weights, label multiplicity and class definition; it is not an intrinsic property value. Intervals resample source-category blocks (1,999 draws), remain unresolved below three represented categories, and do not include coding error, graph utility uncertainty or multiplicity correction. All results are exploratory; source-category breadth does not prove topic independence. Zero member contribution means not encoded, not false property applicability.

{markdown_table(['Domain','V120 outcomes / categories','PCA allocated mean [95% interval]','Mean-pooling mean','PCA positive / negative categories'],domain_table)}

Knowledge/communication, social interaction and ecological properties have positive conditional B0 means on average, while explicit uncertainty tends negative across more categories. Each has exceptions. Finance/exchange spans opposite effects and its interval crosses zero; it should not be read as a universal adverse feature. Belief/identity has a positive association despite lacking an intrinsically favorable direction, illustrating a topical interpretation that the taxonomy must retain.

Conventional local polarity is sparse. The adverse stratum has a negative B0 mean in seven encoded V120 outcomes across four categories, with one category pointing the other way. The favorable stratum's interval spans zero. Neither supports a universal evaluative mechanism, and these observations do not validate the polarity rules.

{markdown_table(['Local effect polarity','V120 propositions','Outcomes / categories','PCA allocated mean [95% interval]','Mean-pooling mean','PCA positive / negative categories'],polarity_table)}

Keeping event direction makes a material difference to interpretation. The following conceptually relevant strata are shown descriptively, not selected for significance; the complete table contains every observed stratum and explicit zero-member cohort cells.

{markdown_table(['Domain × event signature','V120 outcomes / categories','PCA allocated mean [95% interval]','Mean-pooling mean','PCA positive / negative categories'],event_table)}

Information-enabling statements have a positive B0 mean across nine represented source categories; this is a hypothesis about encoded statements, not evidence of a universal information value. Harm-causation and harm-prevention remain different, often sparse cells rather than being pooled into bodily welfare. Many combinations cannot support a stable cross-topic interpretation. Full category signs, co-occurring domain counts, all within-category contrasts for the coverage-selected figure classes and contrary sentence examples are published. Source-category diversity and domain co-occurrence are descriptive diagnostics, not control for all semantic confounds.

The complete class table also reports entailed/characteristic-only and unambiguous-member subtotals, with their actual denominators. These retain original sentence weights, do not renormalize inputs and do not change predictions. They help expose dependence on uncertain annotations; they are not newly fitted sensitivity models. Cross-topic contradictions and negative results are retained rather than relabeled.

Concrete prior sentence effects are unchanged: “can cause substantial financial losses” contributes about −.238 to B0, whereas “supports animal welfare” contributes about +.179. Yet “can occur during ordinary play or interaction” contributes about −.191. That innocuous counterexample and positive belief-affiliation associations constrain any straightforward evaluative reading. The [preserved v1 subsection](SEMANTIC_PROPERTIES_CONTRIBUTING_TO_UTILITY_PREDICTIONS.md) retains exact decomposition equations, reference/scaling diagnostics, native tails and PCA/mean comparison; its taxonomy section is historical and superseded by this amendment.

![Figure E2: revised coverage-selected classes](../../{figpath})

Figure E2 uses ten domain/event strata selected solely by corpus coverage before revised summaries. Panel A shows both frozen models with category-block intervals; panel B shows B0 in all 28 V120 source categories. Gray means no encoded member. Figure E is preserved unchanged as the v1 figure. SVG, PDF, PNG and the class key are supplied for E2.

## Interpretation and handoff

The resulting domains are meaningful as documented recurring descriptions of the generated text. Feature-norm precedents justify retaining properties and original variants; frame/event research motivates preserving relational direction and participants; value/morality theories suggest comparisons only where the proposition supports them. None establishes new annotation accuracy. The stronger provenance and codebook improve auditability, but independent thematic validation remains pending.

The preservation check also detected one changed macOS Finder `.DS_Store` metadata file inherited from the earlier preservation manifest. Its expected and observed hashes are recorded as a pinned, non-scientific exception; the original manifest was not edited and no scientific artifact is excepted. Original scratchpad/handoff bytes were snapshotted before adding the requested amendment. Every frozen model, prediction, annotation, figure and prior result remains unchanged.

These are associations with **our fitted regressions**, not evidence that GPT-4o internally uses these categories, and no semantic intervention here identifies a causal preference. Existing negative comparisons, the original hold recommendation and all V120 metrics remain unchanged. No predictive model is retrained or selected and no actual task-preference experiment is started. Further annotation changes must use a new version, disclose exposure, retain this mapping, and freeze before new summaries.

## Literature

'''+literature.replace('# Methodological foundations and interpretive comparisons\n','',1)
    doc.write_text(text)
    dest=root/'report';dest.mkdir(parents=True,exist_ok=True)
    artifact_text=text
    for name in ['SEMANTIC_TAXONOMY_V2_CODEBOOK.md','SEMANTIC_TAXONOMY_V2_LITERATURE.md','SEMANTIC_PROPERTIES_CONTRIBUTING_TO_UTILITY_PREDICTIONS.md']:
        artifact_text=artifact_text.replace(']('+name+')','](../../../docs/reports/'+name+')')
    artifact_text=artifact_text.replace('](../../'+figpath+')','](../figures/Figure_E2_taxonomy_amendment.png)')
    (dest/'SEMANTIC_TAXONOMY_AMENDMENT_V2.md').write_text(artifact_text)
    Path('docs/reports/SEMANTIC_TAXONOMY_V2_CODEBOOK.md').write_text(codebook)
    (dest/'CODEBOOK.md').write_text(codebook)
    original=Path('docs/reports/APPENDIX_METHOD_VALIDATION.md').read_bytes()
    new=Path('docs/reports/APPENDIX_METHOD_VALIDATION_WITH_TAXONOMY_AMENDMENT_V2.md')
    new.write_bytes(original+b'\n\n---\n\n'+text.encode())
    if not new.read_bytes().startswith(original):raise ValueError('Original appendix prefix changed')
    return dict(report=str(doc),integrated_appendix=str(new),figure=figpath,codebook='docs/reports/SEMANTIC_TAXONOMY_V2_CODEBOOK.md',max_reconstruction_error=receipt['max_reconstruction_error'])
