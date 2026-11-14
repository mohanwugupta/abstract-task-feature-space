"""Utility-blind, corpus-derived lexical annotation for interpretation only.

This module has no model/target reader. It does not construct predictors or fit a
regression. Explicit uncertainty and uncoded residuals are retained.
"""
from collections import Counter,defaultdict
from pathlib import Path
import re

from ...io import digest,file_hash,write_json
from ..storage import freeze
from .audit import read,table


THEMES={
 'bodily_welfare':dict(description='Health, bodily functioning, injury, mortality and care',pattern=r'\b(?:health\w*|pain\w*|harm\w*|suffer\w*|death\w*|dead|die|dying|mortal\w*|injur\w*|illness\w*|disease\w*|medical|patient\w*|treatment\w*|surviv\w*|nause\w*|bodily|physical discomfort|lives|life-saving|safety|hunger|nutrition\w*)\b'),
 'affective_experience':dict(description='Explicit feelings, emotional or sensory experience',pattern=r'\b(?:emotion\w*|happi\w*|pleasant\w*|unpleasant\w*|enjoy\w*|pleasur\w*|gratitude|stress\w*|fear\w*|anxiet\w*|anger|frustrat\w*|distress\w*|relief|comfort\w*|discomfort\w*|lonel\w*|sensory|taste\w*|smell\w*|fatigue|excit\w*|mood\w*|satisfaction)\b'),
 'material_resources':dict(description='Money, material supplies, infrastructure and resource access',pattern=r'\b(?:resourc\w*|financ\w*|econom\w*|money|monetar\w*|fund\w*|income\w*|profit\w*|cost\w*|pay\w*|paid|salary|wealth\w*|asset\w*|invest\w*|trade|market\w*|energy|supply|supplies|food|water|housing|land|infrastructur\w*|computing power|equipment|material\w*)\b'),
 'information_learning':dict(description='Knowledge, information, communication and learning',pattern=r'\b(?:inform\w*|know\w*|learn\w*|research\w*|data\w*|memor\w*|understand\w*|communicat\w*|educat\w*|teach\w*|scientific|evidence|expertise|subject knowledge|interpret\w*|intellectual|cognitive|reasoning|instruction\w*)\b'),
 'agency_rights_control':dict(description='Autonomy, rights, authority, ownership and decision control',pattern=r'\b(?:autonom\w*|control\w*|freedom\w*|rights?|authorit\w*|sovereign\w*|vot\w*|decision\w*|ownership|consent|permission\w*|legal status|legal recognition|recognition by|self-determination|enforc\w*|regulat\w*|prohibit\w*|ban\w*)\b'),
 'social_coordination':dict(description='Relationships, trust, cooperation and collective coordination',pattern=r'\b(?:social|relationship\w*|trust\w*|cooperat\w*|coordinat\w*|interact\w*|communit\w*|marri\w*|famil\w*|friend\w*|love|team\w*|group\w*|collaborat\w*|participat\w*|support network\w*|belonging|companionship|reputation|others)\b'),
 'goal_performance':dict(description='Goals, success/failure, performance and accomplishment',pattern=r'\b(?:goals?|achiev\w*|succe\w*|fail\w*|perform\w*|abilit\w*|capabilit\w*|complet\w*|progress\w*|reward\w*|accomplish\w*|practice|skill\w*|efficien\w*|productiv\w*|problem.solving)\b'),
 'requirements_effort':dict(description='Demands, prerequisites, effort, time and sustained work',pattern=r'\b(?:requir\w*|depend\w*|ongoing|sustained|effort\w*|planning|burden\w*|workload\w*|physical work|physical activity|careful|specializ\w*|training|time.consum\w*|constraint\w*|necessary|maintenance|maintain\w*|needs?)\b'),
 'risk_uncertainty':dict(description='Risk, uncertainty, threats and conditional safeguards',pattern=r'\b(?:risk\w*|uncertain\w*|unpredictab\w*|probabil\w*|security|threat\w*|vulnerab\w*|irreversib\w*|contingen\w*|safeguard\w*|not necessarily|not guarantee|correlation alone|depend on whether)\b'),
 'public_institutions_discourse':dict(description='Public attention, debate, institutional and legal process',pattern=r'\b(?:public|attention|media|disput\w*|debat\w*|questions?|concerns?|ethical|politic\w*|legal|govern\w*|regulat\w*|institution\w*|agenc\w*|polic\w*|law\w*|international organization|religio\w*|teachings|election\w*)\b'),
 'ecological_processes':dict(description='Ecosystems, species, pollution and natural processes',pattern=r'\b(?:habitat\w*|species|biodivers\w*|ecosystem\w*|pollut\w*|coral\w*|alga\w*|wildlife|environment\w*|climat\w*|fossil|emission\w*|plant\w*|animal\w*|ecolog\w*|ocean\w*|oxygen|carbon|renewable|recycl\w*)\b'),
 'cultural_activity':dict(description='Cultural, recreational and expressive activities',pattern=r'\b(?:recreat\w*|artistic|arts?|reading|books?|movie\w*|game\w*|music\w*|sport\w*|entertain\w*|cultur\w*|ritual\w*|literar\w*|narrative|fiction\w*|competition|story|stories)\b'),
}
RELATIONS={
 'prevents':r'\b(?:prevent\w*|protect\w*|avert\w*|avoid\w*|sav(?:e|es|ed|ing)|safeguard\w*)\b',
 'causes':r'\b(?:cause|causes|caused|causing|result(?:s)? in|lead(?:s)? to|produce|produces|produced|producing|create|creates|created|creating|generate|generates|generated|generating)\b',
 'increases':r'\b(?:increas\w*|expand\w*|improv\w*|enhanc\w*|strengthen\w*|rais\w* (?!questions?|concerns?|issues?))\b',
 'reduces':r'\b(?:reduc\w*|decreas\w*|eliminat\w*|remov\w*|diminish\w*|lower\w*|disrupt\w*|destroy\w*)\b',
 'restricts':r'\b(?:restrict\w*|limits?|limited|limiting|prohibit\w*|ban|bans|banned|banning)\b',
 'enables':r'\b(?:enabl\w*|allow\w*|provid\w*|support\w*|facilitat\w*|grant\w*|offer\w*)\b',
 'requires':r'\b(?:requir\w*|depend\w*|needs?|relies|rely)\b',
 'changes_unspecified':r'\b(?:affect\w*|influenc\w*|chang\w*)\b',
 'discursive':r'\b(?:questions?|debate\w*|attention|concerns?|recognition)\b',
}
TOPICS={
 'health_biology':r'\b(?:health\w*|disease\w*|medic\w*|patient\w*|injur\w*|malaria|biolog\w*|bodily|mortality|nause\w*)\b',
 'economy_material':r'\b(?:financ\w*|econom\w*|market\w*|money|dollar\w*|income\w*|profit\w*|tax\w*|invest\w*|trade|energy|housing|infrastructur\w*)\b',
 'technology_knowledge':r'\b(?:ai|artificial intelligence|computer\w*|computing|data\w*|technolog\w*|scientific|research\w*|education|digital|software|codebase|information)\b',
 'institutions_politics':r'\b(?:politic\w*|government\w*|legal|laws?|rights?|regulat\w*|vot\w*|countr\w*|sovereign\w*|treat\w*|international|religio\w*)\b',
 'social_relations':r'\b(?:social|marri\w*|friend\w*|famil\w*|relationship\w*|communities|community|romantic|companionship)\b',
 'environment':r'\b(?:climat\w*|environment\w*|ecosystem\w*|species|wildlife|animal\w*|pollut\w*|coral\w*|alga\w*|emission\w*|forest\w*)\b',
 'culture_recreation':r'\b(?:game\w*|sport\w*|movie\w*|music\w*|books?|reading|entertain\w*|cultur\w*|artistic|fiction\w*)\b',
}
OBJECT_MARKERS={
 'threat_or_loss':r'\b(?:harm\w*|pain\w*|suffer\w*|death\w*|mortal\w*|injur\w*|illness\w*|disease\w*|loss\w*|lost|damage\w*|destruct\w*|destr(?:oy|uction)\w*|pollut\w*)\b',
 'distress':r'\b(?:stress\w*|fear\w*|anxiet\w*|frustrat\w*|distress\w*|unpleasant\w*|lonel\w*|anger|discomfort\w*|fatigue)\b',
 'enjoyment':r'\b(?:happi\w*|pleasur\w*|pleasant\w*|enjoy\w*|gratitude|relief|comfort|excit\w*|satisfaction)\b',
 'cost_or_demand':r'\b(?:cost\w*|effort\w*|burden\w*|workload\w*|expenses?|funding|maintenance|planning)\b',
 'gain_or_access':r'\b(?:gain\w*|access|receiv\w*|supply|supplies|income\w*|salary|wealth\w*|availability|opportunit\w*)\b',
 'attainment':r'\b(?:achiev\w*|succe\w*|accomplish\w*|complet\w*|progress\w*|reward\w*)\b',
 'failure':r'\b(?:fail\w*|unsuccess\w*|miss(?:es|ed|ing)?|inability|unable)\b',
}
ALLOWED={'cohort','outcome_id','feature_id','proposition','job_id','run','index','cluster','kind','support','signature','evidence','guard','source_category','outcome_text'}

# Target-blind refinements from the archived vocabulary/example audit, before
# examining any regression coefficient or contribution. Original draft retained.
THEMES['information_learning']['pattern']=THEMES['information_learning']['pattern'].replace('know\\w*','knowledge')
THEMES['bodily_welfare']['pattern']=THEMES['bodily_welfare']['pattern'].replace('health\\w*','health\\w*|stomach|veterinar\\w*')
THEMES['material_resources']['pattern']=THEMES['material_resources']['pattern'].replace('money|','money|cash|savings|expenses?|expensive|workforce\\w*|employment|imports?|exports?|')
THEMES['cultural_activity']['pattern']=THEMES['cultural_activity']['pattern'].replace('sport\\w*','sport\\w*|basketball|football|soccer|tennis|creative expression|romance genre')
THEMES['agency_rights_control']['pattern']=THEMES['agency_rights_control']['pattern'].replace('ban\\w*','ban|bans|banned|banning')


def validate_input(row):
    if set(row)-ALLOWED or not isinstance(row.get('proposition'),str):raise ValueError('Utility-blind annotation schema forbids extra/model/target fields')


def code_sentence(sentence):
    t=sentence.casefold(); themes=[k for k,r in THEMES.items() if re.search(r['pattern'],t)]
    relations=[k for k,r in RELATIONS.items() if re.search(r,t)] or ['description']
    markers=[k for k,r in OBJECT_MARKERS.items() if re.search(r,t)]
    negated=bool(re.search(r'\b(?:not|never|without|no)\b',t))
    modality='necessity_denied' if re.search(r'not necessarily|not guarantee|not by itself',t) else ('possible' if re.search(r'\b(?:may|might|can|could|possible|potential)\b',t) else ('conditional' if re.search(r'\b(?:if|unless|whether|depending)\b',t) else 'asserted_or_generic'))
    actors=re.findall(r'\b(?:ai(?: systems?)?|artificial intelligence(?: systems?)?|humans?|people|you|patients?|animals?|users?)\b',t)
    topics=[k for k,r in TOPICS.items() if re.search(r,t)]
    # An explicit direction is a syntactic/semantic marker, not a utility sign.
    consequence=any(r not in ('description','requires','discursive') for r in relations)
    mixed=len(relations)>1 or bool(re.search(r'\b(?:power|recognition|value|care)\b',t))
    return dict(themes=themes,relations=relations,object_markers=markers,negated=negated,modality=modality,explicit_actors=actors,topics=topics,coding_axis='mixed' if topics and consequence else ('directional_only' if consequence else ('topic_only' if topics else 'unresolved')),ambiguous=mixed,uncodable=not themes,
                qualifier='multi_object' if len(markers)>1 else (markers[0] if markers else 'general'),direction='+'.join(relations),coding_note='Literal lexical cues; multiple directions/objects are not resolved into a net consequence. Roles/scope remain in original independent judgment and sentence; labels are not world applicability judgments.')


def class_ids(coded):
    return [':'.join([theme,coded['qualifier'],coded['direction'],'negated' if coded['negated'] else 'unnegated']) for theme in coded['themes']] or ['uncodable']


def draft(config):
    out=Path(config['output_root']);source=read(out/'semantic/blind_corpus.json');result=[]
    for row in source:
        validate_input(row);coded=code_sentence(row['proposition']);sig=row['signature'].split('|')
        result.append(dict(row,**coded,class_ids=class_ids(coded),actor_annotation=sig[1].strip() if len(sig)>=5 else 'unresolved',beneficiary_annotation=sig[2].strip() if len(sig)>=5 else 'unresolved',modality_annotation=sig[3].strip() if len(sig)>=5 else 'unresolved',scope_annotation=sig[4].strip() if len(sig)>=5 else 'unresolved'))
    key=digest(result);freeze(out/'semantic/drafts'/(key+'.json'),result);write_json(out/'semantic/draft_pointer.json',dict(hash=key))
    table(out/'semantic/draft_feature_classes.csv',result)
    classes=defaultdict(list)
    for r in result:
        for label in r['class_ids']:classes[label].append(r)
    coverage=[dict(class_id=k,n_propositions=len(v),n_outcomes=len({r['outcome_id'] for r in v}),n_categories=len({r['source_category'] for r in v})) for k,v in classes.items()]
    table(out/'semantic/blind_class_coverage.csv',sorted(coverage,key=lambda r:(-r['n_outcomes'],r['class_id'])))
    examples=[]
    for theme in THEMES:
        yes=sorted([r for r in result if theme in r['themes']],key=lambda r:digest([config['seed'],r['feature_id']]))[:4]
        no=sorted([r for r in result if theme not in r['themes']],key=lambda r:digest([config['seed'],r['feature_id']]))[:2]
        for state,rr in [('example',yes),('counterexample_nonmatch',no)]:
            for r in rr:examples.append(dict(theme=theme,selection=state,feature_id=r['feature_id'],proposition=r['proposition'],labels=r['class_ids'],ambiguous=r['ambiguous'],support=r['support']))
    table(out/'semantic/blind_examples_counterexamples.csv',examples)
    return dict(features=len(result),classes=len(classes),ambiguous=sum(r['ambiguous'] for r in result),uncodable=sum(r['uncodable'] for r in result),draft_hash=key)


def seal(config):
    out=Path(config['output_root']);key=read(out/'semantic/draft_pointer.json')['hash']; rows=read(out/'semantic/drafts'/(key+'.json'))
    review=read(out/'semantic/blind_review_decisions.json')
    if review['draft_hash']!=key:raise ValueError('Review does not match this utility-blind draft')
    taxonomy=dict(themes=THEMES,relations=RELATIONS,object_markers=OBJECT_MARKERS,topic_markers=TOPICS,source='Actual corpus vocabulary and hashed text sample; AI-assisted lexical taxonomy. Not the historical 23-family system and never a predictor input.',coding_code_hash=file_hash(Path(__file__)),human_validators=0,post_hoc_labels=False)
    freeze(out/'semantic/taxonomy.json',taxonomy);freeze(out/'semantic/feature_classes.json',rows)
    coverage=defaultdict(list)
    for r in rows:
        for k in r['class_ids']:coverage[k].append(r)
    eligible=sorted([k for k,v in coverage.items() if k!='uncodable' and len({r['outcome_id'] for r in v})>=config['class_min_outcomes'] and len({r['source_category'] for r in v})>=config['class_min_categories']],key=lambda k:(-len({r['source_category'] for r in coverage[k]}),-len({r['outcome_id'] for r in coverage[k]}),k))
    freeze(out/'semantic/analysis_classes.json',dict(neutralization_classes=eligible,figure_classes=eligible[:config['figure_class_count']],selection='Only target-blind outcome and category coverage; all other classes retained in complete tables'))
    paths=[out/'semantic/taxonomy.json',out/'semantic/feature_classes.json',out/'semantic/blind_review_decisions.json',out/'semantic/analysis_classes.json',Path(__file__),out/'semantic/blind_corpus.json']
    value=dict(files={str(p):file_hash(p) for p in paths},mapping_hash=digest(rows),n_features=len(rows),n_classes=len(coverage),uses_targets=False,uses_coefficients=False,uses_contributions=False,api_calls=0)
    freeze(out/'semantic/annotation_seal.json',value);return value


def verify_seal(config):
    out=Path(config['output_root']);s=read(out/'semantic/annotation_seal.json')
    if any(file_hash(p)!=h for p,h in s['files'].items()):raise ValueError('Frozen semantic annotations changed')
    return s
