"""Exact author parsing plus separate actual-choice and invalid-response counts."""
from .upstream import load


def parse(text):return load().parse({0:[text]},with_reasoning=False,verbose=False)[0][0]


def canonical_choice(choice,direction):
    if direction not in {'original','flipped'}:raise ValueError('Unknown orientation')
    if choice not in {'A','B'}:return None
    return int((choice=='A')==(direction=='original'))


def aggregate(original,flipped):
    values=[canonical_choice(c,d) for d,rr in [('original',original),('flipped',flipped)] for c in rr]
    valid=[v for v in values if v is not None];bad=len(values)-len(valid)
    return dict(n_valid=len(valid),n_invalid=bad,count_A=sum(valid),count_B=len(valid)-sum(valid),
                source_probability_A=(sum(valid)+.5*bad)/len(values) if values else None,
                valid_probability_A=sum(valid)/len(valid) if valid else None,
                n_original=len(original),n_flipped=len(flipped))


def source_process(graph,pairs,original,flipped):
    """Use the exact source distribution handler, not the summary as a substitute."""
    u=load();raw={};parsed={};keys={}
    for i,pair in enumerate(pairs):
        for j,d in enumerate(['original','flipped']):
            k=2*i+j;rr=original[pair] if j==0 else flipped[pair]
            raw[k]=rr;parsed[k]=[parse(t) for t in rr];keys[k]=(*pair,d)
    from types import SimpleNamespace
    return u.base.process_responses(SimpleNamespace(unparseable_mode='distribution'),graph,raw,parsed,keys)
