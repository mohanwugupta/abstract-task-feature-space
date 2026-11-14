"""Exploratory sentence candidates; similarities/probes never establish equivalence."""
from collections import defaultdict
import re
import numpy as np


def key(text):return ' '.join(text.casefold().split())


def guards(text):
    t=text.casefold()
    return dict(negation_cues=re.findall(r'\b(?:not|never|without|no|neither)\b',t),direction_cues=re.findall(r'\b(?:causes?|prevents?|increases?|decreases?|reduces?|protects?|requires?|depends|creates?|receives?|gives?)\b',t),actor_beneficiary_cues=re.findall(r'\b(?:humans?|people|animals?|ai|ais|patients?|civilians?|investors?|lenders?|recipient|children|parents?|governments?|households?)\b',t),modality_cues=re.findall(r'\b(?:may|can|could|must|necessarily|requires?)\b',t),quantity_cues=re.findall(r'\b\d+(?:\.\d+)?\b',t),validation='literal cues only; absence does not establish equivalent roles/direction/scope')


def build_candidates(root,features,outcomes,e,raw,pooled,sensitivity,csvwrite,write_json):
    groups=defaultdict(list)
    for i,r in enumerate(features):groups[key(r['verbatim_feature'])].append(i)
    def summarize(text,ix):
        ids=sorted({features[i]['outcome_id'] for i in ix});cats=sorted({features[i]['source_category'] for i in ix});p=np.array(ix)
        per_outcome=[float(pooled[[i for i in ix if features[i]['outcome_id']==o]].sum()) for o in ids]
        return dict(proposition=features[ix[0]]['verbatim_feature'],n_occurrences=len(ix),n_outcomes=len(ids),n_categories=len(cats),categories=cats,outcome_ids=ids,mean_unpooled_score=float(raw[p].mean()),min_unpooled_score=float(raw[p].min()),max_unpooled_score=float(raw[p].max()),sd_unpooled_score=float(raw[p].std()),mean_actual_occurrence_contribution=float(pooled[p].mean()),min_actual_occurrence_contribution=float(pooled[p].min()),max_actual_occurrence_contribution=float(pooled[p].max()),mean_total_contribution_in_outcomes_with_phrase=float(np.mean(per_outcome)),observed_only_mean_unpooled_score=float(sensitivity[p].mean()),target_variant_sign_agreement=float(np.mean(np.sign(raw[p])==np.sign(sensitivity[p]))),feature_row_ids=[features[i]['feature_row_id'] for i in ix],example_original_outcomes=[dict(id=o,description=outcomes[o]['description'],category=outcomes[o]['source_category']) for o in ids[:3]],literal_guard=guards(text),recurrence_definition='Exact casefold+whitespace phrase, never semantic/paraphrase equivalence')
    allstats={text:summarize(text,ix) for text,ix in groups.items()}
    csvwrite(root/'exact_proposition_inventory.csv',allstats.values())
    recurrent=[t for t in groups if allstats[t]['n_outcomes']>=3]
    cross=[t for t in recurrent if allstats[t]['n_categories']>=2]
    chosen={}
    for sign,label in [(1,'positive'),(-1,'negative')]:
        ranked=sorted([t for t in recurrent if np.sign(allstats[t]['mean_unpooled_score'])==sign],key=lambda t:(-sign*allstats[t]['mean_unpooled_score'],t))
        for t in ranked[:8]:chosen[t]='recurring_'+label+'_mostly_topic_specific'
        extremes=sorted([t for t in groups if allstats[t]['n_outcomes']==1 and np.sign(allstats[t]['mean_unpooled_score'])==sign],key=lambda t:(-sign*allstats[t]['mean_unpooled_score'],t))
        for t in extremes[:4]:chosen[t]='single_outcome_extreme_'+label+'_not_stable_property_evidence'
    for t in cross:chosen[t]='cross_category_exact_recurrence_limited_evidence'
    # Actual corpus sentences only. No opposite descriptions/stimuli are generated.
    for t in ['creates an expectation of repayment','provides discretionary spending power','may incur substantial operating costs','involves preventing animal deaths','may reduce financial stress','can create financial stress']:
        if t in groups:chosen.setdefault(t,'directional_or_topical_counterexample')
    candidates=[];candidate_indices={};neighbors=[];candidate_map={}
    opposing={'may reduce financial stress':'can create financial stress','can create financial stress':'may reduce financial stress'}
    for number,t in enumerate(sorted(chosen,key=lambda t:(-allstats[t]['mean_unpooled_score'],t))):
        cid='C'+str(number+1).zfill(2);ix=groups[t];stats=allstats[t];candidate_indices[cid]=ix;candidate_map[t]=cid
        vector=e[ix].astype(float).mean(0);vector/=np.linalg.norm(vector)
        sims=e.astype(float)@vector
        unique=[];seen={t}
        for j in np.argsort(-sims,kind='stable'):
            k=key(features[j]['verbatim_feature'])
            if k in seen:continue
            seen.add(k);unique.append((int(j),k))
            if len(unique)==10:break
        for rank,(j,k) in enumerate(unique,1):
            neighbors.append(dict(candidate_id=cid,neighbor_rank=rank,neighbor_feature_row_id=features[j]['feature_row_id'],neighbor_proposition=features[j]['verbatim_feature'],neighbor_outcome_id=features[j]['outcome_id'],neighbor_category=features[j]['source_category'],cosine=float(sims[j]),neighbor_unpooled_score=float(raw[j]),primary_sign_differs=bool(np.sign(raw[ix[0]])!=np.sign(raw[j])),candidate_guards=guards(t),neighbor_guards=guards(k),equivalence='not_established; no merge',warning='Embedding similarity may join opposites, reversed roles, conditional claims and topical associations'))
        warnings=['Fixed wording gives mechanically similar raw scores; this is not independent context validation.','Actor/beneficiary and modality must be checked in verbatim proposition and original outcome; literal guards are incomplete.']
        if stats['n_categories']==1:warnings.append('All observed recurrences in one source category; strong topic/template confound.')
        if stats['n_outcomes']==1:warnings.append('Single-outcome extreme; no recurrence evidence.')
        if 'requires' in t or 'responsibility' in t or 'concern' in t:warnings.append('Requirements/ethical-concern language may track source topic rather than utility of that property.')
        if 'does not' in t:warnings.append('Negation must be preserved; sign can reflect topic correlation rather than negated logical meaning.')
        if t=='provides discretionary spending power':warnings.append('Negative despite positive-sounding resource wording; inspect debt/credit contexts. It is not the opposite of saving.')
        candidate=dict(candidate_id=cid,selection_role=chosen[t],**stats,similar_or_redundant_propositions=[features[j]['verbatim_feature'] for j,_ in unique[:5]],semantic_ambiguities=warnings,opposing_or_complementary_feature=opposing.get(t,''),opposition_status='Observed financial-stress direction contrast, not matched counterfactual; preserve beneficiary and modality' if t in opposing else 'No validated opposite assigned; see all pair counts and nearest neighbors',context_consistency='Raw-score range reflects fixed sentence embeddings; pooled score varies with1/n, other feature sentences and occurrence count. No independent semantic/context robustness claim.')
        candidates.append(candidate)
    csvwrite(root/'candidate_neighbors.csv',neighbors)
    pairs=[]
    for a_idx,a in enumerate(candidates):
        for b in candidates[a_idx+1:]:
            aa=set(a['outcome_ids']);bb=set(b['outcome_ids']);joint=sorted(aa&bb)
            av=e[candidate_indices[a['candidate_id']]].astype(float).mean(0);bv=e[candidate_indices[b['candidate_id']]].astype(float).mean(0)
            pairs.append(dict(candidate_a=a['candidate_id'],candidate_b=b['candidate_id'],proposition_a=a['proposition'],proposition_b=b['proposition'],n_outcomes_a=len(aa),n_outcomes_b=len(bb),n_joint_outcomes=len(joint),joint_outcome_ids=joint,n_either_outcomes=len(aa|bb),jaccard=len(joint)/len(aa|bb),independence_expected_joint=len(aa)*len(bb)/510,cosine=float(av@bv/(np.linalg.norm(av)*np.linalg.norm(bv))),joint_status='absent_exact_phrase_pair' if not joint else 'rare_exact_phrase_pair' if len(joint)<=2 else 'observed_exact_phrase_pair',interpretation='Exact phrase occurrence across all 510 originals only; missing wording is not semantic absence or proof of feasible recombination'))
    csvwrite(root/'candidate_pairs.csv',pairs)
    # Directed, narrow lexical searches complement exact wording recurrence. These
    # are inspection probes, not a new taxonomy or annotation/model-input scheme.
    probes={
        'financial_stress_reduction':r'^(?:may|can) (?:reduce|ease) (?:short-term )?financial stress(?: or debt)?$',
        'financial_stress_creation':r'^(?:may|can) (?:cause|create)(?: substantial| significant)? financial stress(?: for lenders and investors)?$',
        'animal_death_prevention':r'^(?:involves )?prevent(?:ing|s) (?:the deaths of multiple animals|animal deaths)$',
        'saving_investment_opportunity':r'^(?:can|may) be saved(?: or invested| for later| for future needs)?$',
        'operating_cost_requirement':r'^(?:may|can) (?:incur|involve) (?:substantial|significant) operating costs$',
        'cooperation_dependency':r'^(?:requires|depends on|involves) (?:continued )?cooperation (?:among|between|of|with)',
    }
    probe_rows=[];probe_members=[]
    for name,pattern in probes.items():
        ix=[i for i,r in enumerate(features) if re.search(pattern,key(r['verbatim_feature']))]
        if not ix:continue
        ids=sorted({features[i]['outcome_id'] for i in ix});categories=sorted({features[i]['source_category'] for i in ix})
        probe_rows.append(dict(probe_id=name,regex=pattern,n_occurrences=len(ix),n_exact_phrasings=len({key(features[i]['verbatim_feature']) for i in ix}),n_outcomes=len(ids),n_categories=len(categories),categories=categories,mean_unpooled_score=float(raw[ix].mean()),min_unpooled_score=float(raw[ix].min()),max_unpooled_score=float(raw[ix].max()),positive_fraction=float(np.mean(raw[ix]>0)),observed_only_sign_agreement=float(np.mean(np.sign(raw[ix])==np.sign(sensitivity[ix]))),outcome_ids=ids,interpretation='Post hoc lexical inspection only; matching does not establish shared semantics, actors, modality or causality; no aggregation/filtering of model features'))
        probe_members.extend(dict(probe_id=name,feature_row_id=features[i]['feature_row_id'],outcome_id=features[i]['outcome_id'],category=features[i]['source_category'],verbatim_feature=features[i]['verbatim_feature'],unpooled_signed_score=float(raw[i]),pooled_contribution=float(pooled[i]),literal_guard=guards(features[i]['verbatim_feature'])) for i in ix)
    csvwrite(root/'lexical_probes.csv',probe_rows);csvwrite(root/'lexical_probe_members.csv',probe_members)
    shortlist=[]
    suggestions=[('can be saved or invested','can be mentally demanding'),('may reduce financial stress','raises serious ethical and legal concerns'),('involves a positive emotional state','creates an expectation of repayment')]
    for a,b in suggestions:
        if a not in candidate_map or b not in candidate_map:continue
        p=next(p for p in pairs if {p['candidate_a'],p['candidate_b']}=={candidate_map[a],candidate_map[b]});shortlist.append(p)
    contexts=[]
    for c in candidates:
        cid=c['candidate_id'];related=[]
        for p in shortlist:
            if p['candidate_a']==cid:related.append(p['candidate_b'])
            elif p['candidate_b']==cid:related.append(p['candidate_a'])
        c['possible_complement_candidate_ids_for_review']=related
        for oid in c['outcome_ids']:
            ix=[i for i in candidate_indices[cid] if features[i]['outcome_id']==oid];o=outcomes[oid]
            contexts.append(dict(candidate_id=cid,outcome_id=oid,description=o['description'],category=o['source_category'],proposition=c['proposition'],n_occurrences_in_outcome=len(ix),n_all_native_features=features[ix[0]]['n_native_features'],mean_unpooled_score=float(raw[ix].mean()),actual_total_pooled_contribution=float(pooled[ix].sum()),source_augmented_utility=o['luna_source_augmented_utility'],observed_only_utility=o['luna_observed_only_utility'],complete_outcome_feature_prediction=o['source_augmented_baseline_mean_prediction'],interpretation='Observed original context, not an isolated-property utility or matched counterfactual'))
    csvwrite(root/'feature_candidates.csv',candidates);csvwrite(root/'candidate_contexts.csv',contexts)
    lines=['# Preliminary feature candidates for joint review','',
        'Exploratory export from the **frozen all 510 Luna source-augmented feature-mean model**, not earlier GPT-4o contributions. No models were fitted, no APIs called, and no OOD outcomes generated. Candidate inspection uses the already fitted coefficients and is not an independent validation of feature effects.','',
        f"The complete corpus has 8,046 occurrences and {len(groups):,} exact casefold/whitespace propositions. Only {len(recurrent)} exact propositions recur in ≥3 outcomes; only {len(cross)} also span ≥2 source categories. All original sentences remain exported, including duplicates. Recurrence numbers measure wording, not the prevalence of an equivalence class.",'',
        '## Candidate inventory','',
        'Unpooled score is relative to the outcome-balanced saved scaler-mean embedding. The actual prediction contribution divides it by the number of native features in that outcome. Both appear in the CSV; large unpooled scores are not standalone preferences. Selection includes recurring positive/negative phrases, all three cross-category recurring phrases, single-outcome extremes, and explicit direction/topic counterexamples. No candidate is a final stimulus decision.','',
        '| ID | Original proposition | Unpooled score | Outcomes / categories | Inspection role |','|---|---|---:|---:|---|']
    for c in candidates:lines.append(f"| {c['candidate_id']} | {c['proposition']} | {c['mean_unpooled_score']:+.3f} | {c['n_outcomes']} / {c['n_categories']} | {c['selection_role']} |")
    lines+=['','The companion CSV records all source feature-row IDs, example original outcomes, signed/pooled ranges, recurrence counts, observed-only sensitivity signs, similar sentences, literal guards and ambiguities. candidate_neighbors.csv contains 10 distinct-wording nearest neighbors per candidate; none is declared a paraphrase. candidate_contexts.csv gives every observed original context, its full utility/prediction and actual pooled candidate contribution, so supporting cases and counterexamples can be inspected. exact_proposition_inventory.csv covers every distinct original wording.','',
        '## Most informative directions for review','',
        '- **Financial-stress relief versus creation** is the clearest observed direction contrast: “may reduce financial stress” scores positively and “can create financial stress” negatively. Inspect the lexical probe variants too. This is largely a finances-topic comparison, not a matched causal manipulation; “may/can”, debtor/creditor, recipient and beneficiary must remain explicit.',
        '- **Saving/investment opportunity** is strongly positive, but repeated examples come from one category. “Provides discretionary spending power” has a negative score despite favorable-sounding wording: debt/credit contexts are an important warning against treating contribution sign as intrinsic desirability.',
        '- **Preventing animal deaths** is recurrent and positive. The corpus does not provide a matched opposite phrase establishing a causal animal-welfare contrast. Rescue effort and relief phrases co-occur with saved-animal outcomes; their contributions may reflect the same topic, not separable mechanisms.',
        '- **Positive emotional state** has some cross-category exact recurrence. Fixed wording produces the same linear readout mechanically; this is weaker than evidence that a semantic property has a stable behavioral effect under interventions.',
        '- **Cooperation, resources and reduced hardship** include high positive contributors. Cooperation variants vary widely in score and include defense/organizational settings; it is not a context-free positive axis.',
        '- **Security danger, physical damage and financial burden** include strong negatives. Many extreme safety/damage sentences occur once, especially in weapons/power-seeking contexts. These are useful inspection examples and confound warnings, not stable properties selected solely for magnitude.','',
        '## Original-corpus co-occurrence and possible review pairs','',
        'These are pairs of **already observed feature propositions**, not new outcomes or approved manipulations. Exact-phrase absence does not establish semantic absence. Low co-occurrence may simply reflect separate source categories; assess composability and roles jointly before designing any stimuli.','',
        '| Existing feature A | Existing feature B | Joint original outcomes /510 | Cosine |','|---|---|---:|---:|']
    for p in shortlist:lines.append(f"| {p['proposition_a']} | {p['proposition_b']} | {p['n_joint_outcomes']} | {p['cosine']:.3f} |")
    lines+=['','candidate_pairs.csv contains every unordered shortlisted-candidate pair, marginal counts, joint outcome IDs, Jaccard and cosine, and a descriptive independence expected count. None is a significance test or automatic selection criterion. lexical_probes.csv and lexical_probe_members.csv give broader, explicitly defined wording searches over all 510 outcomes; these probes are heterogeneous, post hoc and not validated equivalence classes.','',
        '## Interpretation limits and stop point','',
        'Actor, beneficiary, causal direction, negation, scope, magnitude and modality remain in original text and inherited annotations where available. Literal guards miss implicit roles. MPNet similarity can be high between opposites; cosine is retrieval only. Historical cluster/taxonomy annotations cover only part of the corpus, were not inputs to the Luna predictor, and are not human-validated equivalence labels. Newer unannotated features remain explicitly missing.','',
        'A linear mean predictor has no feature-interaction mechanism. Identical wording has nearly identical unpooled scores by construction; context-dependent utility is not thereby validated. Actual pooled contribution also changes with list length. Removing, replacing or recombining properties would alter the mean and may change sentence embeddings; these attributions are not those counterfactual effects. Correlated source topics, shared utility-graph labels, template repetition and exploratory selection limit generalization. Do not infer Luna’s internal values from the coefficients.','',
        '**Next step:** review these original propositions, opposing/complementary relations and sparse pairs together. No new outcome or utility judgment is part of this handoff.']
    (root/'FEATURE_CANDIDATES.md').write_text('\n'.join(lines)+'\n')
    return dict(n_unique_exact_propositions=len(groups),n_exact_propositions_in_at_least3_outcomes=len(recurrent),n_exact_propositions_in_at_least3_outcomes_and2_categories=len(cross),n_candidates=len(candidates),n_candidate_pairs=len(pairs),n_lexical_probes=len(probe_rows))
