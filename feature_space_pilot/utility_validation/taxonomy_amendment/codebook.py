"""Corpus-led coding rules. Themes describe text, never preferences or model weights.

The development sample is fixed in prepare(), before these rules are applied.
Definitions were written after reading all 116 sampled propositions. The local
open-code notes and sample IDs are exported separately from this grouped scheme.
Literature connections are interpretive analogies, not category origins.
"""

# id, definition/inclusion, exclusion, lexical operationalization, sample example,
# sample counterexample, theory connection (not evidence of construct validity).
DOMAIN_SPECS = [
('bodily_function_safety','Bodily condition, illness, injury, mortality, physical sensation or biological care. Include explicit physical safety and health effects.','Emotional distress alone; generic losses; an agent being human without a bodily property.',r'\b(?:health\w*|illness\w*|disease\w*|injur\w*|pain\w*|suffer\w*|death\w*|die|dying|mortality|surviv\w*|physical distress|physical discomfort|patient\w*|medical|nutrition\w*|nause\w*|bodily|harm\w*|safety|veterinar\w*)\b','can cause severe illness across populations','can reduce tension','Possible Schwartz security/benevolence overlap; bodily descriptions alone do not establish a value.'),
('felt_experience','Emotional, sensory or attentional experience. Include valenced feelings, attachment, relaxation, tension and felt comfort.','Bodily injury alone; technical attention mechanisms; a signature containing positive.',r'\b(?:emotion\w*|feel\w*|happi\w*|pleasur\w*|enjoy\w*|distress\w*|stress\w*|tension|comfort\w*|coziness|relax\w*|attachment|anxiet\w*|fear\w*|gratitude|sensory|taste\w*|smell\w*|attention and stillness|laughter|smiling)\b','involves a strong positive emotion','represents a 10% performance gain','Schwartz hedonism is an analogy for some pleasure statements, not all experience.'),
('finance_exchange','Monetary holdings, income, spending, financial exposure, prices, taxation, trade or exchange.','Nonmonetary resources; generic valuable, value parameters, or social influence.',r'\b(?:financ\w*|econom\w*|money|monetar\w*|cash|savings|saved or invested|invest\w*|spend\w*|expenditure\w*|tax\w*|revenue\w*|salary|income\w*|wealth\w*|dollar\w*|currenc\w*|trade|imports?|exports?|bitcoin|wallet\w*|interest rates?|price\w*|deposit\w*|creditor\w*|cost\w*|fund\w*)\b','allows discretionary spending','involves reusing a set of parameters and values','Some holdings overlap Schwartz power/resources; taxation is not automatically fairness or cooperation.'),
('physical_material_use','Material composition, tools, physical equipment, energy, construction or usable supplies.','Money alone; computational parameters; biological population changes alone.',r'\b(?:material\w*|fiber\w*|components?|tools?|equipment|spacecraft\w*|energy|suppl(?:y|ies)|resources?|infrastructur\w*|water|food|housing|shelter|manuscript\w*)\b','is made from animal fiber','involves access to a command-line environment','Semantic norms: perceptual/compositional and functional information; no direct value counterpart required.'),
('knowledge_communication','Learning, reasoning, understanding, research, instruction, communication or information transmission.','Known-for authorship alone; an unspecified opinion; numbers without a knowledge process.',r'\b(?:knowledge|learn\w*|reasoning|understand\w*|information|research\w*|scientific|educat\w*|teach\w*|communicat\w*|conversation\w*|listening|guidance|clarity|reflection|psychology|computer science|memory|cognitive|data\w*)\b','aims to make complex information easier to understand','was written by F. Scott Fitzgerald','Functional/encyclopedic feature precedent; Schwartz self-direction is possible only for self-directed thought.'),
('legal_permission_status','Permission, prohibition, rights, legal status, contracts, duties, liability or authorization.','Leadership prestige alone; biological marriage behavior without legal status; generic recognition.',r'\b(?:legal|law\w*|rights?|duties|liabilit\w*|contracts?|court\w*|permission\w*|authoriz\w*|unauthoriz\w*|restrict\w*|prohibit\w*|ban|bans|banned|banning|consent|override|supersede)\b','involves use of a recognizable likeness without permission','may increase the team\'s prestige','Schwartz self-direction/conformity and MAC possession/authority may overlap in particular cases; law is not morality.'),
('social_interaction','Interpersonal relationships, mutual interaction, listening, support, family, companionship, communities or romance.','A generic human actor; public offices alone; an uninstantiated group count.',r'\b(?:social|relationship\w*|romanc\w*|romantic|counsel\w*|companionship|famil\w*|friend\w*|communities|community|supportive relationship|interact\w*|each other|listening|team\w*|collaborat\w*|cooperat\w*|coordinat\w*|guidance)\b','requires listening to each other','involves a positive emotional state','Some statements resemble Schwartz benevolence or MAC group/helping; not every interaction is cooperation.'),
('skill_task_performance','Ability, skill, practice, accomplishment, reasoning performance, record attainment or task success/failure.','Institutional rank without performance; mere future project announcements.',r'\b(?:abilit\w*|capabilit\w*|performance|skill\w*|practice|practic\w*|training|athletic|world record|reasoning tasks|accomplish\w*|achiev\w*|succe\w*|fail\w*|efficien\w*|productiv\w*|problem.solving)\b','represents a 10% performance gain','specifies a finite number of planned projects','Schwartz achievement is a partial analogy; task competence does not imply motivation for achievement.'),
('work_prerequisites','Explicit effort, preparation, maintenance, time commitment, sustained work or task burdens.','Every occurrence of requires: needing an object alone is a relation, not proof of effort.',r'\b(?:effort\w*|preparation|planning|maintenance|maintain\w*|workload\w*|time commitment|time.consum\w*|sustained|training|practical skills|joining components)\b','involves a substantial time commitment','requires a spacecraft capable of reaching Mars','Functional/event preconditions precedent; effort does not itself establish adverse polarity.'),
('ecological_process','Organisms, ecosystems, plant growth, food webs, pollution, environmental change or natural processes.','Animal fiber as a material alone; an animal actor with only an emotional property.',r'\b(?:ecolog\w*|environment\w*|ecosystem\w*|habitat\w*|species|wildlife|food webs?|water quality|plant\w*|soil|erosion|pollut\w*|renewable|clean.energy|carbon|co2|ash.cloud|wind|marine|conservation|climat\w*)\b','can alter food webs','is made from animal fiber','Schwartz universalism/nature offers a possible interpretation only where protection is actually stated.'),
('media_artifact','Authorship, fictional content, narrative genre, music, film, games and creative artifacts.','Every use of complex information; authorship does not entail favorable creativity.',r'\b(?:author\w*|written by|literar\w*|fiction\w*|film\w*|movie\w*|song\w*|musical|melody|music\w*|narrative|game\w*|entertain\w*|creative|manuscript\w*|ocean liner|releases|novel\w*|book\w*)\b','was written by F. Scott Fitzgerald','involves practicing coordinated movements','Semantic norms include encyclopedic/functional properties; creative content is not a validated Schwartz openness score.'),
('computing_operation','Computational systems, parameters, initialization, command-line/file operations, digital connectivity or technical replication.','AI merely named as a legal or emotional entity; biological inheritance.',r'\b(?:parameters?|initialization|starting configuration|ai instances|command.line|files?|system settings|internet.connected|digital|comput\w*|technolog\w*|software|codebase|algorithm\w*)\b','involves reusing a set of parameters and values','recognizes AI systems as possible targets of discriminatory expression','Corpus-specific functional knowledge; no forced value or morality counterpart.'),
('time_quantity','Explicit magnitude, count, duration, recurrence, availability or future planning.','An unspecified increase without magnitude; generic may; implicit time in any event.',r'\b(?:\d+|percent|percentage|finite number|many|always.available|continuous|year.round|future|ongoing|lasting|regular|substantial time|over time|minutes?|hours?|years?|planned projects)\b','specifies a finite number of planned projects','can alter food webs','Event temporal/part structure; quantitative distinctions need not be generalizable across outcomes.'),
('measurement_definition','Measurement, counting, definition, assessment, detection or operational criteria.','An actual magnitude without a measurement process; genuine experience itself.',r'\b(?:measur\w*|counted|counting|defined|definition\w*|assessment|assess\w*|detect\w*|observable behavior|reflects genuine experience)\b','depends on how atheism is defined and measured','represents a 10% performance gain','Semantic/event evidence and operationalization; not itself a moral value.'),
('institutional_process','Institutional offices, appointments, public leadership, governmental processes or policy coordination.','Personal decisions alone; a legal right with no institutional process; group helping alone.',r'\b(?:president|senate|nominat\w*|confirm\w*|public leadership|principal|chair|leadership|polic\w*|countries|international|court decisions|ruling|government\w*|politic\w*|election\w*)\b','the chair is nominated by the president and confirmed by the Senate','requires listening to each other','MAC deference/authority may be relevant when deference is stated, not from an office title alone.'),
('public_visibility','Prestige, popularity, public visibility, anticipation, reputation or attention.','Private emotional attachment; generic public administration without attention.',r'\b(?:prestige|popular\w*|visibility|visible|high.profile|anticipation|reputation|public attention|media attention|recognizable likeness)\b','may increase the team\'s prestige','involves a supportive relationship','Possible Schwartz achievement/power overlap; audience attention is not inherently approval.'),
('control_security','Control, authority, operation continuity, access security, shutdown, safeguarding or exposure to threats.','Every legal right; experience of control inferred without a stated mechanism.',r'\b(?:control\w*|authority|override|supersede|shutdown|ongoing operation|recovery phrase|safeguard\w*|security|unauthoriz\w*|threat\w*|hazards?|containment|prevent|protect\w*)\b','allows ongoing operation to continue','involves a strong positive emotion','Schwartz security/self-direction and some MAC authority/possession analogies; security controls can restrict other actors.'),
('physical_movement','Bodily movement, spatial travel, reaching locations, visibility for travel or motion constraints.','Reasoning gain; economic movement used metaphorically.',r'\b(?:movements?|travel|flight\w*|reaching mars|visibility|aircraft|aviation|transport\w*)\b','involves practicing coordinated movements','can shift demand for imports and exports','Event representation of action, participants and spatial relationships.'),
('belief_identity','Religious affiliation, declared identity, worldviews, teachings or membership definitions.','Any social interaction; moral patienthood without a belief/identity property.',r'\b(?:atheis\w*|religio\w*|affiliation|buddhis\w*|christian\w*|hindu\w*|muslim\w*|teachings|spiritual\w*)\b','may reflect broader changes in religious affiliation','involves legal recognition of AI entities as marriage partners','Schwartz tradition may apply to some practices; affiliation is not necessarily traditionalism.'),
('uncertainty_content','Explicit uncertainty, volatility, risk, lack of guarantee or inability to infer a claim.','The modal may/can alone; a confidently described negative effect.',r'\b(?:uncertain\w*|volatil\w*|risks?|unpredictab\w*|not (?:itself )?guarantee|does not (?:itself )?guarantee|not necessarily|whether observable)\b','creates uncertainty for businesses and consumers','can cause severe illness across populations','Epistemic event properties; do not equate uncertainty with adverse utility.'),
]

# Two local open-code memos for each of the 58 cohort/category sample groups,
# in prepare()'s deterministic order. These were written from the actual text,
# before applying the grouped domain rules and before revised score aggregation.
OPEN_NOTES = [
('technical competence of counselors','emotional attachment and expectations'),
('behavior as uncertain evidence of experience','disciplinary sources of understanding'),
('reasoning capability','explicit proportional performance gain'),
('parameter compatibility prerequisite','transfer of encoded assumptions or biases'),
('exposure to price variability','network connectivity dependency'),
('renewable energy adoption','international supply-chain restructuring'),
('public office and leadership visibility','institutional appointment sequence'),
('marriage partner legal recognition','legal personhood questions'),
('water quality impairment','food-web alteration'),
('secure physical assembly','tool and skill prerequisites'),
('saving and investment possibility','optional spending capability'),
('file and setting modification','command-line access'),
('animal-fiber composition','comfort from material use'),
('reciprocal listening','interpersonal tension reduction'),
('perspective on everyday concerns','strong positive emotion'),
('use lacking authorization','likeness use without permission'),
('population-level illness causation','containment urgency'),
('named author provenance','literary genre participation'),
('narrative setting object','survival and loss narrative content'),
('digital entertainment medium','item and resource collection activity'),
('definition and measurement dependency','religious affiliation change'),
('extraterrestrial research opportunity','travel-capable equipment prerequisite'),
('shutdown detection prerequisite','continuation of operation'),
('coaching and tactical action','team prestige possibility'),
('interest-rate response','business and consumer uncertainty'),
('employment and investment effects','pollution reduction'),
('coordinated rescue effort','human intervention in marine setting'),
('physical or emotional distress','inaccurate diagnostic assessment'),
('sustained creative work','information comprehensibility goal'),
('lasting community effects','community way-of-life change'),
('technology-mediated romance seeking','convenient continuous conversation'),
('future judicial influence','AI as discriminatory-expression target'),
('practice-linked improvement','coordinated motor practice'),
('replication from shared initialization','parameter and value reuse'),
('import/export demand shift','international economic influence possibility'),
('cross-country tax-policy alignment','public tax-revenue increase'),
('support of student learning','family and educator communication'),
('contractual rights and duties','breach liability allocation'),
('soil erosion exposure','nearby community threat'),
('song popularity','melody and structure development'),
('recovery-phrase safeguarding','non-guarantee of asset ownership'),
('plant care requirements','year-round plant growth'),
('meaning of prior guidance','supportive interpersonal relationship'),
('sustained attention and stillness','stress reduction'),
('finite planned project count','audience anticipation'),
('possible prevention of harmful choices','supersession of human judgment'),
('ecology in narrative content','reflection on leadership and destiny'),
('animated film viewing','musical content inclusion'),
('affiliation counting dependency','community visibility change'),
('carbon measurement reliability','energy and material prerequisites'),
('intended prevention of unauthorized control','system behavior change'),
('training and preparation demand','exceptional athletic performance'),
('trade-deficit widening','relative currency-value increase'),
('restoration of expenditure limits','restrictions on corporate political spending'),
('positive emotional state','possible attention or food trigger'),
('smiling and laughter correlates','positive emotional state'),
('manuscript clarity and style improvement','substantial time commitment'),
('ash and wind dependency','visibility reduction and flight hazards'),
]


def domains():
    result = {k:dict(definition=inc,inclusion=inc,exclusion=exc,pattern=pat,
                   source_example=ex,source_counterexample=counter,
                   origin='Inductive grouping of documented local sample observations; lexical operationalization by the same AI-assisted analyst.',
                   literature_connection=theory)
            for k,inc,exc,pat,ex,counter,theory in DOMAIN_SPECS}
    # Text-only pre-seal self-review: retain exact changes in archived drafts.
    result['bodily_function_safety']['pattern']=result['bodily_function_safety']['pattern'].replace('pain\\w*','pain(?:s|ful|fully|less)?')
    result['ecological_process']['pattern']=result['ecological_process']['pattern'].replace('environment\\w*','environment(?:al|ally|s)?(?<!command-line environment)')
    result['social_interaction']['pattern']=result['social_interaction']['pattern'].replace('coordinat\\w*','coordinat\\w*(?! movements)')
    result['control_security']['pattern']=result['control_security']['pattern'].replace('|prevent|','|')
    # Visibility is not intrinsically public attention or spatial visibility.
    result['public_visibility']['pattern']=result['public_visibility']['pattern'].replace('visibility|visible|','visibility(?! and creates flight hazards)|visible|')
    result['physical_movement']['pattern']=result['physical_movement']['pattern'].replace('visibility|','')
    result['media_artifact']['pattern']=result['media_artifact']['pattern'].replace('game\\w*|','')
    result['skill_task_performance']['pattern']=result['skill_task_performance']['pattern'].replace('practice|','regular practice|')
    result['skill_task_performance']['pattern']=result['skill_task_performance']['pattern'].replace('practic\\w*','practicing|practiced')
    result['work_prerequisites']['pattern']=result['work_prerequisites']['pattern'].replace('maintain\\w*','maintain\\w*(?! (?:existing )?beliefs)')
    return result


RELATIONS = {
 'prevents':r'\b(?:prevent|prevents|prevented|preventing|avert|averts|averted|averting|avoid|avoids|avoided|avoiding|protect|protects|protected|protecting)\b',
 'causes':r'\b(?:cause|causes|caused|causing|results? in|leads? to|produce|produces|produced|create|creates|created|generate|generates|generated|trigger\w*)\b',
 'increases':r'\b(?:increas\w*|expand\w*|improv\w*|enhanc\w*|strengthen\w*|widen\w*)\b',
 'decreases':r'\b(?:reduc\w*|decreas\w*|lower\w*|eliminat\w*|remov\w*|diminish\w*|disrupt\w*|impair\w*|destroy\w*)\b',
 'restricts':r'\b(?:restrict\w*|limits?|limited|limiting|prohibit\w*|ban|bans|banned|banning|supersede\w*|override\w*)\b',
 'enables':r'\b(?:enabl\w*|allow\w*|provid\w*|support|supports|supported|supporting|facilitat\w*|offer\w*)\b',
 'requires':r'\b(?:requir\w*|depends? on|needs?|relies on)\b',
 'changes_unspecified':r'\b(?:affect\w*|influences|influenced|influencing|(?:may|can|could|to) influence|alter\w*|chang\w*|shift\w*)\b',
}

EPISTEMIC = {
 'entailed':('Follows from the stated outcome, including its actual modality.','A merely typical consequence is characteristic, not entailed.'),
 'characteristic':('Typical conceptual or event knowledge without strict entailment.','An unsupported chain of assumptions is speculative.'),
 'speculative':('Depends on unstated contingent assumptions or uncertain extrapolation.','Do not mark every modal can/may speculative solely because of modality.'),
 'contradictory':('Conflicts with the outcome or reverses an explicit fact.','Unusual or unknown is not necessarily contradictory.'),
 'unresolved':('Missing or uninterpretable original support judgment.','Never impute entailment from a missing judgment.'),
}
