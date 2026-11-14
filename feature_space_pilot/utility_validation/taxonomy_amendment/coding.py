"""Text-only, conservative multidimensional annotation. No scores or targets read."""
import re

from .codebook import domains, RELATIONS, EPISTEMIC

ALLOWED = {'cohort','outcome_id','feature_id','proposition','job_id','run','index',
           'cluster','kind','support','signature','evidence','guard',
           'source_category','outcome_text'}
ADVERSE = r'\b(?:harm|harms|harmful|harmed|harming|suffer\w*|injur\w*|illness\w*|disease\w*|pain(?:s|ful|fully)?|death|dying|distress\w*|stress|pollution|financial losses|losses for|loss of life)\b'
FAVORABLE = r'\b(?:happi\w*|pleasur\w*|enjoy\w*|positive emotion\w*|relax\w*|comfort|coziness|companionship)\b'
NEGATION = r'\b(?:not|never|without|no|cannot)\b|n[’\']t\b'


def validate_input(row):
    if set(row)-ALLOWED or not isinstance(row.get('proposition'),str):
        raise ValueError('Text-only coding forbids extra/model/target fields')


def roles(signature):
    """Reuse old AI judgment, do not infer that an affected party benefits."""
    raw=signature.strip();parts=raw.split('|');format_='pipe'
    if len(parts)!=5:
        parts=raw.split(';');format_='semicolon'
        if len(parts)==6 and parts[0].casefold() in {'positive','negative'}:parts=parts[1:]
    if len(parts)!=5:
        return dict(actor='unresolved',affected_entity='unresolved',beneficiary='unresolved',
                    role_scope='unresolved',role_modality='unresolved',role_parse='unresolved',
                    role_evidence=raw)
    def clean(s):
        s=re.sub(r'^(?:agent|actor|beneficiary|affected)\s*=\s*','',s.strip(),flags=re.I)
        return 'unresolved' if s.casefold() in {'none','unspecified','n/a','unknown',''} else s
    return dict(actor=clean(parts[1]),affected_entity=clean(parts[2]),beneficiary='unresolved',
                role_scope=clean(parts[4]),role_modality=clean(parts[3]),role_parse=format_,
                role_evidence=raw)


def event_frames(text):
    """Record ordered predicate spans and local object text; never merge opposite verbs.

    This is a lexical frame candidate extractor, not semantic role labeling.
    Multiple/nested frames, negation and representational context stay ambiguous.
    """
    hits=[]
    for rel,pattern in RELATIONS.items():
        for m in re.finditer(pattern,text):hits.append((m.start(),m.end(),rel,m.group()))
    hits.sort();frames=[]
    for i,(start,end,rel,cue) in enumerate(hits):
        stop=hits[i+1][0] if i+1<len(hits) else len(text)
        obj=text[end:stop].strip(' ,.;:')
        before=text[max(0,start-35):start]
        clause_before=re.split(r'[,;]|\b(?:and|but)\b',before)[-1]
        negated=bool(re.search(NEGATION,clause_before) or re.search(NEGATION,obj))
        bad=re.findall(ADVERSE,obj);good=re.findall(FAVORABLE,obj)
        valence='mixed' if bad and good else 'adverse' if bad else 'favorable' if good else 'unresolved'
        frames.append(dict(relation=rel,cue=cue,start=start,end=end,object_text=obj,
                           object_lexical_valence=valence,object_valence_evidence=bad+good,
                           negated=negated,scope_status='candidate_local_scope_unvalidated'))
    return frames


def annotate(row):
    validate_input(row);text=row['proposition'].casefold()
    dd=[k for k,v in domains().items() if re.search(v['pattern'],text)]
    evidence={k:[dict(text=m.group(),start=m.start(),end=m.end())
                 for m in re.finditer(domains()[k]['pattern'],text)] for k in dd}
    frames=event_frames(text);negated=bool(re.search(NEGATION,text))
    modality=('necessity_denied' if re.search(r'not necessarily|not (?:itself )?guarantee',text)
              else 'intended' if re.search(r'\b(?:aims?|intends?|planned|plans?)\b',text)
              else 'possible' if re.search(r'\b(?:may|might|can|could|possible|potential)\b',text)
              else 'conditional' if re.search(r'\b(?:if|unless|whether|depending|would)\b',text)
              else 'typical' if re.search(r'\b(?:often|usually|typically)\b',text)
              else 'asserted_or_generic')
    narrative=bool(re.search(r'\b(?:film|movie|book|fiction|novel|story|narrative)\b',
                             text+' '+row.get('outcome_text','').casefold()))
    # Effect valence is restricted to explicit conventional experiential/harm
    # predicates, not a preference, a net outcome value or the original signature.
    bad=re.findall(ADVERSE,text);good=re.findall(FAVORABLE,text)
    polarity='unresolved';polarity_evidence=[]
    discursive=bool(re.search(r'\b(?:questions?|debate|discussion|whether|recognition|theories|signs|painless|harmless)\b',text))
    if not negated and not narrative and not discursive and len(frames)<=1:
        if frames:
            frame=frames[0];base=frame['object_lexical_valence'];rel=frame['relation']
            if base in {'adverse','favorable'} and rel in {'causes','increases','enables','prevents','decreases'}:
                polarity=base
                if rel in {'prevents','decreases'}:polarity='favorable' if base=='adverse' else 'adverse'
                polarity_evidence=frame['object_valence_evidence']
        elif bool(bad)!=bool(good) and re.match(r'^(?:involves?|is|experiences?|feels?)\b',text):
            # Only a directly predicated local state, never mere discussion,
            # diagnosis/recognition or an unknown action on a valenced object.
            if not re.search(r'\b(?:signs?|recognition|assessment|weighing|potential|whether)\b',text):
                polarity='adverse' if bad else 'favorable';polarity_evidence=bad+good
    # This contains direction and object valence but leaves domains, roles,
    # epistemic status and effect polarity as independent dimensions.
    sig=';'.join(f"{f['relation']}:{f['object_lexical_valence']}:{'negated' if f['negated'] else 'affirmed'}" for f in frames)
    if not frames:sig='description:'+('negated' if negated else 'affirmed')
    ambiguous=negated or len(frames)>1 or narrative or bool(bad and good) or discursive
    support=row.get('support','unresolved')
    return dict(row,domains=dd,domain_evidence=evidence,event_frames=frames,
                event_signature=sig,negated=negated,modality=modality,
                epistemic_status=support if support in EPISTEMIC else 'unresolved',
                epistemic_source='Existing first AI support judgment, unchanged; not a new validated label.',
                evaluative_polarity=polarity,polarity_evidence=polarity_evidence,
                polarity_scope='Conventional local effect under its stated modality; never net outcome utility or a model preference.',
                representation_context=narrative,ambiguous=ambiguous,uncodable=not dd,
                **roles(row.get('signature','')))


def facet_labels(row):
    dd=row['domains'] or ['uncodable']
    return dict(domain=dd,domain_event=[k+' | '+row['event_signature'] for k in dd],
                epistemic=[row['epistemic_status']],polarity=[row['evaluative_polarity']])
