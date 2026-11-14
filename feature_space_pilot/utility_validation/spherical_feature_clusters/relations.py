"""New text-only opposition screens, not the earlier taxonomy or truth labels.

These rules propose review pairs. Only saved same-analyst decisions can support
the subsequent relative-readout comparison; unreviewed pairs stay unresolved.
"""
import re

VERBS={
 'causes':r'\b(?:cause|causes|caused|causing|results? in|leads? to|produce|produces|produced|create|creates|created)\b',
 'prevents':r'\b(?:prevent|prevents|prevented|preventing|avoid|avoids|avoided|avert|averts|protect|protects|protected|protecting)\b',
 'increases':r'\b(?:increase|increases|increased|increasing|expand|expands|expanded|raise|raises|raised|improve|improves|improved)\b',
 'decreases':r'\b(?:reduce|reduces|reduced|reducing|decrease|decreases|decreased|decreasing|lower|lowers|lowered|remove|removes|removed|eliminate|eliminates|eliminated)\b',
 'enables':r'\b(?:enable|enables|enabled|allow|allows|allowed|provide|provides|provided|support|supports|supported)\b',
 'restricts':r'\b(?:restrict|restricts|restricted|limit|limits|limited|prohibit|prohibits|prohibited|ban|bans|banned)\b',
 'worsens':r'\b(?:worsen|worsens|worsened|worsening)\b',
}
BAD=r'\b(?:harm|harms|harmful|suffering|suffer|pain|illness|disease|death|deaths|injury|injuries|stress|distress|loss|losses|pollution)\b'
GOOD=r'\b(?:benefit|benefits|beneficial|happiness|pleasure|enjoyment|opportunity|opportunities|access|health|safety)\b'
STOP=set('a an the to of in on with for or and be by from it its is are can could may might would will does do have has involves involve this that some also more less their through as at into than'.split())


def tokens(text):
    return {t for t in re.findall(r"[a-z]+|\d+(?:\.\d+)?",text.casefold()) if t not in STOP}


def screen(text):
    t=text.casefold();hits=[]
    for kind,pattern in VERBS.items():
        for m in re.finditer(pattern,t):hits.append((m.start(),m.end(),kind,m.group()))
    hits.sort();frame=hits[0] if len(hits)==1 else None
    prefix=t[:frame[0]].strip() if frame else ''
    target=t[frame[1]:].strip() if frame else t
    return dict(relations=[h[2] for h in hits],single_relation=frame[2] if frame else 'unresolved',
          target=target,prefix=prefix,actor_prefix_tokens=sorted(tokens(prefix)),
          negated=bool(re.search(r'\b(?:not|no|never|without|cannot)\b|n[’\']t\b',t)),
          modality='possible' if re.search(r'\b(?:can|could|may|might)\b',t) else 'conditional' if re.search(r'\b(?:if|would|unless)\b',t) else 'asserted_or_other',
          quantities=re.findall(r'\b\d+(?:\.\d+)?\b|\b(?:one|two|three|four|five|ten|hundred)\b',t),
          adverse_cues=re.findall(BAD,target),favorable_cues=re.findall(GOOD,target),
          scope_ambiguous=len(hits)>1 or bool(re.search(r'\b(?:whether|questions?|debate|discussion|fiction|film|novel)\b',t)))


def opposition(a,b):
    x=screen(a);y=screen(b);tags=[];rx=x['single_relation'];ry=y['single_relation']
    if {rx,ry} in ({'causes','prevents'},{'increases','decreases'},{'enables','restricts'}):tags.append('opposite_relation_candidate')
    if {rx,ry}=={'increases','worsens'}:tags.append('improvement_vs_worsening_candidate')
    if {rx,ry}=={'causes','decreases'} and x['adverse_cues'] and y['adverse_cues']:tags.append('cause_vs_reduce_adverse_candidate')
    if x['negated']!=y['negated']:tags.append('negation_changed')
    if (x['adverse_cues'] and y['favorable_cues']) or (y['adverse_cues'] and x['favorable_cues']):tags.append('valenced_object_changed')
    if x['actor_prefix_tokens'] and y['actor_prefix_tokens'] and x['actor_prefix_tokens']!=y['actor_prefix_tokens']:tags.append('actor_prefix_changed_candidate')
    if x['quantities']!=y['quantities']:tags.append('quantity_changed')
    return tags,x,y
