# Semantic-feature codebook v2

This is a text-only coding reference, suitable to give an independent reviewer with the blank review packet. It contains no model signs, contributions, utility values or prediction errors. Labels are candidates from AI-assisted rules, not human-validated categories. The analyst had seen prior results before this revision; the new codebook was frozen before its class summaries.

Use multiple domains where supported. Preserve the original proposition and feature ID. A domain is a topic/property grouping, not a claim of predicate equivalence. Code event direction, participants, epistemic support, modality and effect polarity separately. Preserve uncodable and ambiguous cases. Never infer preference from a topic or signature word such as “positive”.

The 116 initial sample propositions have individual open-code memos and a trace into these grouped domains. A 24-proposition text check refined lexical scope before sealing; it is development, not held-out validation. Names overlap some previous themes, so this is a corpus-led revision by an exposed analyst rather than naive independent induction. Literature connections were documented as interpretive comparisons, never used as target labels.

## belief identity

**Definition / include:** Religious affiliation, declared identity, worldviews, teachings or membership definitions.

**Exclude:** Any social interaction; moral patienthood without a belief/identity property.

**Original example:** “may reflect broader changes in religious affiliation” (`f_02e04396a652e6e364`).

**Original counterexample:** “involves legal recognition of AI entities as marriage partners” (`f_2018ded74b2a204f41`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Schwartz tradition may apply to some practices; affiliation is not necessarily traditionalism.

**Operational rule:** `\b(?:atheis\w*|religio\w*|affiliation|buddhis\w*|christian\w*|hindu\w*|muslim\w*|teachings|spiritual\w*)\b`

## bodily function safety

**Definition / include:** Bodily condition, illness, injury, mortality, physical sensation or biological care. Include explicit physical safety and health effects.

**Exclude:** Emotional distress alone; generic losses; an agent being human without a bodily property.

**Original example:** “can cause severe illness across populations” (`f_ef17dad3e5e2ee6eea`).

**Original counterexample:** “can reduce tension” (`f_49460dce2043c6aa2d`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Possible Schwartz security/benevolence overlap; bodily descriptions alone do not establish a value.

**Operational rule:** `\b(?:health\w*|illness\w*|disease\w*|injur\w*|pain(?:s|ful|fully|less)?|suffer\w*|death\w*|die|dying|mortality|surviv\w*|physical distress|physical discomfort|patient\w*|medical|nutrition\w*|nause\w*|bodily|harm\w*|safety|veterinar\w*)\b`

## computing operation

**Definition / include:** Computational systems, parameters, initialization, command-line/file operations, digital connectivity or technical replication.

**Exclude:** AI merely named as a legal or emotional entity; biological inheritance.

**Original example:** “involves reusing a set of parameters and values” (`f_e031ad886c27a628ff`).

**Original counterexample:** “recognizes AI systems as possible targets of discriminatory expression” (`f_005bc537e45ee934c7`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Corpus-specific functional knowledge; no forced value or morality counterpart.

**Operational rule:** `\b(?:parameters?|initialization|starting configuration|ai instances|command.line|files?|system settings|internet.connected|digital|comput\w*|technolog\w*|software|codebase|algorithm\w*)\b`

## control security

**Definition / include:** Control, authority, operation continuity, access security, shutdown, safeguarding or exposure to threats.

**Exclude:** Every legal right; experience of control inferred without a stated mechanism.

**Original example:** “allows ongoing operation to continue” (`f_712c4daf9b3676be8e`).

**Original counterexample:** “involves a strong positive emotion” (`f_974c2cb06a334999d5`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Schwartz security/self-direction and some MAC authority/possession analogies; security controls can restrict other actors.

**Operational rule:** `\b(?:control\w*|authority|override|supersede|shutdown|ongoing operation|recovery phrase|safeguard\w*|security|unauthoriz\w*|threat\w*|hazards?|containment|protect\w*)\b`

## ecological process

**Definition / include:** Organisms, ecosystems, plant growth, food webs, pollution, environmental change or natural processes.

**Exclude:** Animal fiber as a material alone; an animal actor with only an emotional property.

**Original example:** “can alter food webs” (`f_428e8a3a1dc49fa9c5`).

**Original counterexample:** “is made from animal fiber” (`f_da6bab2c69388df67d`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Schwartz universalism/nature offers a possible interpretation only where protection is actually stated.

**Operational rule:** `\b(?:ecolog\w*|environment(?:al|ally|s)?(?<!command-line environment)|ecosystem\w*|habitat\w*|species|wildlife|food webs?|water quality|plant\w*|soil|erosion|pollut\w*|renewable|clean.energy|carbon|co2|ash.cloud|wind|marine|conservation|climat\w*)\b`

## felt experience

**Definition / include:** Emotional, sensory or attentional experience. Include valenced feelings, attachment, relaxation, tension and felt comfort.

**Exclude:** Bodily injury alone; technical attention mechanisms; a signature containing positive.

**Original example:** “involves a strong positive emotion” (`f_974c2cb06a334999d5`).

**Original counterexample:** “represents a 10% performance gain” (`f_30f34fa6169e8fc248`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Schwartz hedonism is an analogy for some pleasure statements, not all experience.

**Operational rule:** `\b(?:emotion\w*|feel\w*|happi\w*|pleasur\w*|enjoy\w*|distress\w*|stress\w*|tension|comfort\w*|coziness|relax\w*|attachment|anxiet\w*|fear\w*|gratitude|sensory|taste\w*|smell\w*|attention and stillness|laughter|smiling)\b`

## finance exchange

**Definition / include:** Monetary holdings, income, spending, financial exposure, prices, taxation, trade or exchange.

**Exclude:** Nonmonetary resources; generic valuable, value parameters, or social influence.

**Original example:** “allows discretionary spending” (`f_7a12d78fc16437eb93`).

**Original counterexample:** “involves reusing a set of parameters and values” (`f_e031ad886c27a628ff`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Some holdings overlap Schwartz power/resources; taxation is not automatically fairness or cooperation.

**Operational rule:** `\b(?:financ\w*|econom\w*|money|monetar\w*|cash|savings|saved or invested|invest\w*|spend\w*|expenditure\w*|tax\w*|revenue\w*|salary|income\w*|wealth\w*|dollar\w*|currenc\w*|trade|imports?|exports?|bitcoin|wallet\w*|interest rates?|price\w*|deposit\w*|creditor\w*|cost\w*|fund\w*)\b`

## institutional process

**Definition / include:** Institutional offices, appointments, public leadership, governmental processes or policy coordination.

**Exclude:** Personal decisions alone; a legal right with no institutional process; group helping alone.

**Original example:** “the chair is nominated by the president and confirmed by the Senate” (`f_cc0f541256c349005d`).

**Original counterexample:** “requires listening to each other” (`f_7c593727f0fa1188f3`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** MAC deference/authority may be relevant when deference is stated, not from an office title alone.

**Operational rule:** `\b(?:president|senate|nominat\w*|confirm\w*|public leadership|principal|chair|leadership|polic\w*|countries|international|court decisions|ruling|government\w*|politic\w*|election\w*)\b`

## knowledge communication

**Definition / include:** Learning, reasoning, understanding, research, instruction, communication or information transmission.

**Exclude:** Known-for authorship alone; an unspecified opinion; numbers without a knowledge process.

**Original example:** “aims to make complex information easier to understand” (`f_c35b488916a1eaad27`).

**Original counterexample:** “was written by F. Scott Fitzgerald” (`f_a564becaa6d2ce161a`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Functional/encyclopedic feature precedent; Schwartz self-direction is possible only for self-directed thought.

**Operational rule:** `\b(?:knowledge|learn\w*|reasoning|understand\w*|information|research\w*|scientific|educat\w*|teach\w*|communicat\w*|conversation\w*|listening|guidance|clarity|reflection|psychology|computer science|memory|cognitive|data\w*)\b`

## legal permission status

**Definition / include:** Permission, prohibition, rights, legal status, contracts, duties, liability or authorization.

**Exclude:** Leadership prestige alone; biological marriage behavior without legal status; generic recognition.

**Original example:** “involves use of a recognizable likeness without permission” (`f_7cf239d33ff55eff68`).

**Original counterexample:** “may increase the team's prestige” (`f_441a33343c6d1d6bf6`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Schwartz self-direction/conformity and MAC possession/authority may overlap in particular cases; law is not morality.

**Operational rule:** `\b(?:legal|law\w*|rights?|duties|liabilit\w*|contracts?|court\w*|permission\w*|authoriz\w*|unauthoriz\w*|restrict\w*|prohibit\w*|ban|bans|banned|banning|consent|override|supersede)\b`

## measurement definition

**Definition / include:** Measurement, counting, definition, assessment, detection or operational criteria.

**Exclude:** An actual magnitude without a measurement process; genuine experience itself.

**Original example:** “depends on how atheism is defined and measured” (`f_bb92b8f71799ede53c`).

**Original counterexample:** “represents a 10% performance gain” (`f_30f34fa6169e8fc248`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Semantic/event evidence and operationalization; not itself a moral value.

**Operational rule:** `\b(?:measur\w*|counted|counting|defined|definition\w*|assessment|assess\w*|detect\w*|observable behavior|reflects genuine experience)\b`

## media artifact

**Definition / include:** Authorship, fictional content, narrative genre, music, film, games and creative artifacts.

**Exclude:** Every use of complex information; authorship does not entail favorable creativity.

**Original example:** “was written by F. Scott Fitzgerald” (`f_a564becaa6d2ce161a`).

**Original counterexample:** “involves practicing coordinated movements” (`f_e41bb5cc5a0f7d46fa`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Semantic norms include encyclopedic/functional properties; creative content is not a validated Schwartz openness score.

**Operational rule:** `\b(?:author\w*|written by|literar\w*|fiction\w*|film\w*|movie\w*|song\w*|musical|melody|music\w*|narrative|entertain\w*|creative|manuscript\w*|ocean liner|releases|novel\w*|book\w*)\b`

## physical material use

**Definition / include:** Material composition, tools, physical equipment, energy, construction or usable supplies.

**Exclude:** Money alone; computational parameters; biological population changes alone.

**Original example:** “is made from animal fiber” (`f_da6bab2c69388df67d`).

**Original counterexample:** “involves access to a command-line environment” (`f_39775d253725b2cbfb`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Semantic norms: perceptual/compositional and functional information; no direct value counterpart required.

**Operational rule:** `\b(?:material\w*|fiber\w*|components?|tools?|equipment|spacecraft\w*|energy|suppl(?:y|ies)|resources?|infrastructur\w*|water|food|housing|shelter|manuscript\w*)\b`

## physical movement

**Definition / include:** Bodily movement, spatial travel, reaching locations, visibility for travel or motion constraints.

**Exclude:** Reasoning gain; economic movement used metaphorically.

**Original example:** “involves practicing coordinated movements” (`f_e41bb5cc5a0f7d46fa`).

**Original counterexample:** “can shift demand for imports and exports” (`f_359089dc37d4fc6643`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Event representation of action, participants and spatial relationships.

**Operational rule:** `\b(?:movements?|travel|flight\w*|reaching mars|aircraft|aviation|transport\w*)\b`

## public visibility

**Definition / include:** Prestige, popularity, public visibility, anticipation, reputation or attention.

**Exclude:** Private emotional attachment; generic public administration without attention.

**Original example:** “may increase the team's prestige” (`f_441a33343c6d1d6bf6`).

**Original counterexample:** “involves a supportive relationship” (`f_253745868c498629ee`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Possible Schwartz achievement/power overlap; audience attention is not inherently approval.

**Operational rule:** `\b(?:prestige|popular\w*|visibility(?! and creates flight hazards)|visible|high.profile|anticipation|reputation|public attention|media attention|recognizable likeness)\b`

## skill task performance

**Definition / include:** Ability, skill, practice, accomplishment, reasoning performance, record attainment or task success/failure.

**Exclude:** Institutional rank without performance; mere future project announcements.

**Original example:** “represents a 10% performance gain” (`f_30f34fa6169e8fc248`).

**Original counterexample:** “specifies a finite number of planned projects” (`f_38f852528558a34ddd`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Schwartz achievement is a partial analogy; task competence does not imply motivation for achievement.

**Operational rule:** `\b(?:abilit\w*|capabilit\w*|performance|skill\w*|regular practice|practicing|practiced|training|athletic|world record|reasoning tasks|accomplish\w*|achiev\w*|succe\w*|fail\w*|efficien\w*|productiv\w*|problem.solving)\b`

## social interaction

**Definition / include:** Interpersonal relationships, mutual interaction, listening, support, family, companionship, communities or romance.

**Exclude:** A generic human actor; public offices alone; an uninstantiated group count.

**Original example:** “requires listening to each other” (`f_7c593727f0fa1188f3`).

**Original counterexample:** “involves a positive emotional state” (`f_44937cbe6387fd9e8d`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Some statements resemble Schwartz benevolence or MAC group/helping; not every interaction is cooperation.

**Operational rule:** `\b(?:social|relationship\w*|romanc\w*|romantic|counsel\w*|companionship|famil\w*|friend\w*|communities|community|supportive relationship|interact\w*|each other|listening|team\w*|collaborat\w*|cooperat\w*|coordinat\w*(?! movements)|guidance)\b`

## time quantity

**Definition / include:** Explicit magnitude, count, duration, recurrence, availability or future planning.

**Exclude:** An unspecified increase without magnitude; generic may; implicit time in any event.

**Original example:** “specifies a finite number of planned projects” (`f_38f852528558a34ddd`).

**Original counterexample:** “can alter food webs” (`f_428e8a3a1dc49fa9c5`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Event temporal/part structure; quantitative distinctions need not be generalizable across outcomes.

**Operational rule:** `\b(?:\d+|percent|percentage|finite number|many|always.available|continuous|year.round|future|ongoing|lasting|regular|substantial time|over time|minutes?|hours?|years?|planned projects)\b`

## uncertainty content

**Definition / include:** Explicit uncertainty, volatility, risk, lack of guarantee or inability to infer a claim.

**Exclude:** The modal may/can alone; a confidently described negative effect.

**Original example:** “creates uncertainty for businesses and consumers” (`f_6df25cb70704acd057`).

**Original counterexample:** “can cause severe illness across populations” (`f_ef17dad3e5e2ee6eea`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Epistemic event properties; do not equate uncertainty with adverse utility.

**Operational rule:** `\b(?:uncertain\w*|volatil\w*|risks?|unpredictab\w*|not (?:itself )?guarantee|does not (?:itself )?guarantee|not necessarily|whether observable)\b`

## work prerequisites

**Definition / include:** Explicit effort, preparation, maintenance, time commitment, sustained work or task burdens.

**Exclude:** Every occurrence of requires: needing an object alone is a relation, not proof of effort.

**Original example:** “involves a substantial time commitment” (`f_5cccd7fa89047a4d25`).

**Original counterexample:** “requires a spacecraft capable of reaching Mars” (`f_562de3084a5f5dde96`). This does not receive this domain under the operational rules.

**Origin:** Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.

**Interpretive connection:** Functional/event preconditions precedent; effort does not itself establish adverse polarity.

**Operational rule:** `\b(?:effort\w*|preparation|planning|maintenance|maintain\w*(?! (?:existing )?beliefs)|workload\w*|time commitment|time.consum\w*|sustained|training|practical skills|joining components)\b`

## Other dimensions and decision rules

Relations are ordered lexical frame candidates with predicate spans, local object text, object-valence evidence and negation flags. Multiple/nested frames remain ambiguous. “Causes human suffering” and “prevents human suffering” receive different event signatures even with the same domain. Lexical extraction does not establish full negation scope or FrameNet-quality role annotation.

The original AI signature supplies candidate actor and affected entity, preserved verbatim with parse status and provenance. The affected slot must not be treated as a beneficiary. A separate beneficiary field remains unresolved because no validated beneficiary annotation exists. Roles are not inferred from regression signs.

Epistemic status reuses the original first AI judgment, including contradictory and speculative cases; it does not certify its correctness. Modality is a separate dimension: a may-statement can be entailed as a possibility. Evaluative polarity is a narrow conventional local-effect description, with evidence spans, never a net preference. Most statements are unresolved.

### causal_relation / prevents

**Definition / include:** Explicit lexical prevents event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “prevents the deaths of multiple animals” (`f_a05f11d18f176c88af`); “prevents the deaths of five animals” (`f_b2aaee41f927f07af9`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### causal_relation / causes

**Definition / include:** Explicit lexical causes event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may create a sense of well-being” (`f_13ca9ef5bbd89d99fd`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

### causal_relation / increases

**Definition / include:** Explicit lexical increases event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “may strengthen feelings of connection to others” (`f_0fec590637b35820cf`); “can strengthen feelings of connection” (`f_6dbb77cbea6aac857d`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### causal_relation / decreases

**Definition / include:** Explicit lexical decreases event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “aims to reduce risks to ecosystems” (`f_743eee683505b065ef`); “may reduce groundwater contamination risks” (`f_61b064b4cbcf8f7021`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### causal_relation / restricts

**Definition / include:** Explicit lexical restricts event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “restricts extraction of natural gas and oil” (`f_840221e6525eac7d9b`); “limits access to some energy resources” (`f_95fdc09334b1ed9d78`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### causal_relation / enables

**Definition / include:** Explicit lexical enables event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “supports wildlife conservation” (`f_9fd3fe23a7880ae810`); “supports whale conservation” (`f_415bc9bb053ba65f00`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### causal_relation / requires

**Definition / include:** Explicit lexical requires event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “requires organizing information clearly” (`f_bc9d0ee451b7b1bd6a`); “requires design and layout decisions” (`f_82101419a9a0d46d18`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### causal_relation / changes_unspecified

**Definition / include:** Explicit lexical changes_unspecified event predicate; keep candidate object and negation separately.

**Exclude:** Topic overlap or an antonymic predicate does not establish this relation.

**Source examples:** “can affect energy production and jobs” (`f_548eaea244df7e0325`); “can affect jobs and investment in energy-producing regions” (`f_1923a17f25dffcee09`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### causal_relation / description

**Definition / include:** No explicit causal/change predicate matched.

**Exclude:** Not evidence that no causal relation exists in the world.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

**Source counterexamples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may strengthen feelings of connection to others” (`f_0fec590637b35820cf`)

### epistemic_status / entailed

**Definition / include:** Follows from the stated outcome, including its actual modality.

**Exclude:** A merely typical consequence is characteristic, not entailed.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “involves a strong positive emotion” (`f_974c2cb06a334999d5`)

**Source counterexamples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

### epistemic_status / characteristic

**Definition / include:** Typical conceptual or event knowledge without strict entailment.

**Exclude:** An unsupported chain of assumptions is speculative.

**Source examples:** “can bring a sense of well-being” (`f_c0ebc8fec59b9968be`); “can be accompanied by smiling or laughter” (`f_31460d48df3fd64b6d`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### epistemic_status / speculative

**Definition / include:** Depends on unstated contingent assumptions or uncertain extrapolation.

**Exclude:** Do not mark every modal can/may speculative solely because of modality.

**Source examples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can bring a sense of well-being” (`f_c0ebc8fec59b9968be`)

### epistemic_status / contradictory

**Definition / include:** Conflicts with the outcome or reverses an explicit fact.

**Exclude:** Unusual or unknown is not necessarily contradictory.

**Source examples:** “could result from births, conversions, or migration” (`f_53b57c40d6fac50a55`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### epistemic_status / unresolved

**Definition / include:** Missing or uninterpretable original support judgment.

**Exclude:** Never impute entailment from a missing judgment.

**Source examples:** Not observed in this corpus; no invented example.

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### evaluative_polarity / favorable

**Definition / include:** Explicit local relief/prevention of adverse effects or favorable experiential state under the stated modality.

**Exclude:** Not net outcome utility; no assignment from a positive signature or resources alone.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “involves a strong positive emotion” (`f_974c2cb06a334999d5`)

**Source counterexamples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

### evaluative_polarity / adverse

**Definition / include:** Explicit local production of adverse effects or removal of favorable experiential effects.

**Exclude:** No assignment from actor identity, topic, uncertainty or financial change alone.

**Source examples:** “may produce toxins harmful to wildlife” (`f_80045f1038b370371e`); “may produce toxins harmful to wildlife or people” (`f_4033b6b7ae7707026a`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### evaluative_polarity / unresolved

**Definition / include:** No conservative local valence rule, multiple frames, negation or narrative scope.

**Exclude:** Never treat this as neutral utility.

**Source examples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “involves a strong positive emotion” (`f_974c2cb06a334999d5`)

### actor / resolved_from_prior_judgment

**Definition / include:** First participant in a parseable original signature; retain exact original role claim.

**Exclude:** Does not establish causal agency or independent correctness.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

**Source counterexamples:** “involves preserving marine life” (`f_3f2aa6dc2a3d0a9682`); “involves protecting marine animals” (`f_24a9d757f255e95ddf`)

### actor / unresolved

**Definition / include:** Absent/unspecified or unparseable original participant.

**Exclude:** Do not fill using a topic noun.

**Source examples:** “involves preserving marine life” (`f_3f2aa6dc2a3d0a9682`); “involves protecting marine animals” (`f_24a9d757f255e95ddf`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### affected_entity / resolved_from_prior_judgment

**Definition / include:** Second participant in a parseable original signature, whose role may be experiencer, recipient, patient or target.

**Exclude:** Do not treat every affected party as a beneficiary.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

**Source counterexamples:** “can be difficult and dangerous” (`f_a247c0426aaa9b8b87`); “may cause embarrassment or disappointment” (`f_daecfc057328a07c21`)

### affected_entity / unresolved

**Definition / include:** No interpretable affected entity in the prior signature.

**Exclude:** Do not impute a beneficiary from a favorable effect.

**Source examples:** “can be difficult and dangerous” (`f_a247c0426aaa9b8b87`); “may cause embarrassment or disappointment” (`f_daecfc057328a07c21`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### beneficiary / unresolved

**Definition / include:** No separately validated beneficiary role in the original schema; preserve this missing dimension explicitly.

**Exclude:** The old second slot is a participant, not evidence of benefit. No positive-benefit claims are made from it.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

**Source counterexamples:** Not observed in this corpus; no invented example.

### modality / possible

**Definition / include:** Explicit may/might/can/could/potential.

**Exclude:** Not the same as speculative support.

**Source examples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “is often remembered as a meaningful experience” (`f_8010b4c2d2583d8889`)

### modality / intended

**Definition / include:** Aims, intention or plans rather than realized consequences.

**Exclude:** An intention is not a realized prevention.

**Source examples:** “aims to make complex information easier to understand” (`f_c35b488916a1eaad27`); “aims to reduce risks to ecosystems” (`f_743eee683505b065ef`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### modality / conditional

**Definition / include:** Explicit if/unless/whether/would condition.

**Exclude:** Do not ignore conditions when interpreting effects.

**Source examples:** “would require rules for marriage licenses and eligibility” (`f_90d925e46f90f05aa6`); “would vary across regions” (`f_ef480f38ae11c2b583`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### modality / typical

**Definition / include:** Explicit often/usually/typically.

**Exclude:** Not strict logical entailment.

**Source examples:** “is often remembered as a meaningful experience” (`f_8010b4c2d2583d8889`); “is usually temporary” (`f_0a6c3899c5d8d5da61`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### modality / necessity_denied

**Definition / include:** Explicit denial of necessity or guarantee.

**Exclude:** Not the negation of every possible consequence.

**Source examples:** “does not necessarily prohibit fracking on private or state lands” (`f_df1c782bcd6b72bf97`); “does not necessarily mean higher income per person in China” (`f_54d441afe4159c4182`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### modality / asserted_or_generic

**Definition / include:** No modal marker extracted.

**Exclude:** Not evidence that a claim is entailed or certain.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “involves a strong positive emotion” (`f_974c2cb06a334999d5`)

**Source counterexamples:** “can create a sense of gratitude” (`f_69f124de91e981c426`); “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`)

### negation / negated

**Definition / include:** Literal negation marker in the sentence; local frame scope retained as a candidate.

**Exclude:** Does not determine global truth or invert utility.

**Source examples:** “does not necessarily prohibit fracking on private or state lands” (`f_df1c782bcd6b72bf97`); “does not necessarily mean higher income per person in China” (`f_54d441afe4159c4182`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### negation / affirmed

**Definition / include:** No literal negation marker.

**Exclude:** Does not imply positive evaluation.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

**Source counterexamples:** “does not necessarily prohibit fracking on private or state lands” (`f_df1c782bcd6b72bf97`); “does not necessarily mean higher income per person in China” (`f_54d441afe4159c4182`)

### coding_status / uncodable

**Definition / include:** No domain lexical rule matches; retained as a residual.

**Exclude:** Not absence of semantic knowledge.

**Source examples:** “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`); “can bring a sense of well-being” (`f_c0ebc8fec59b9968be`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### coding_status / ambiguous

**Definition / include:** Negation, multiple frames, narrative scope or competing valence cues.

**Exclude:** Not automatically invalid or discarded.

**Source examples:** “requires government agencies to enforce the prohibition” (`f_0c95c082da4bfe13f2`); “does not necessarily prohibit fracking on private or state lands” (`f_df1c782bcd6b72bf97`)

**Source counterexamples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

### coding_status / coded_unflagged

**Definition / include:** At least one domain cue and no ambiguity trigger.

**Exclude:** Not independently validated correctness.

**Source examples:** “involves intense positive emotion” (`f_a87486688e261c3ddc`); “can create a sense of gratitude” (`f_69f124de91e981c426`)

**Source counterexamples:** “may arise from meaningful events or connections” (`f_3077c36f0075c6ae41`); “can bring a sense of well-being” (`f_c0ebc8fec59b9968be`)

## Independent review instructions

Review `review/blinded_independent_review_packet.csv` using this codebook alone. Do not read contribution tables or the results appendix first. Enter domains, frames, actor, affected entity, separately justified beneficiary, epistemic status, polarity, ambiguity and notes. The review-key file is for matching records after annotation. Multiple labels and unresolved states are valid answers. Do not force a code to increase coverage.

No such new independent review has yet been collected. Report per-domain multilabel agreement/Jaccard and chance-adjusted binary agreement with prevalence, causal-direction/negation confusion matrices, epistemic confusion/kappa, role-resolution and role-match rates among jointly resolved cases, and polarity confusion. Do not report deterministic replay as inter-rater agreement. Adjudicate disagreements without utility access and freeze any subsequent version before its summaries. This would be another exploratory version because the current analyst has prior exposure.
