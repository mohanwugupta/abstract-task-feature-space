from .core import *
from collections import Counter,defaultdict

def run(source,out,data):
    rr=rows(source/'artifacts/utility_fact_restoration_v1/RESPONSE_LEVEL.csv');assert len(rr)==12000
    result=defaultdict(lambda:[0,0]);counts=Counter();models=Counter();hashes={};export=[]
    for r in rr:
        q=1 if r['display_order']=='i_first' else -1;raw=None;finish='missing';path=r['raw_path'];p=source/path if path else None
        if p and p.is_file():
            receipt=read(p);body=json.loads(receipt['raw_body']);models[body['model']]+=1;choice=body['choices'][0];raw=choice['message']['content'];finish=choice['finish_reason'];hashes[path]=sha(p)
        y=canonical(legacy_parse(raw),q);strict,status=strict_parse(raw,finish);counts[status]+=1
        recorded=None if r['y']=='' else int(float(r['y']))
        if y!=recorded:raise ValueError('Independent factorial raw/count replay differs '+r['trial_id'])
        if y is not None:result[r['pair_id'],q][0]+=y;result[r['pair_id'],q][1]+=1
        export.append(dict(trial_id=r['trial_id'],pair_id=r['pair_id'],q=q,raw_text=raw,finish=finish,canonical_i=y,strict_status=status,source_path=path,target_id='gpt-6-luna',origin='observed' if y is not None else 'missing_or_invalid'))
    for e in data['factor']:
        for c in e['cells']:
            if result[e['pair_id'],c['q']]!=[c['k'],c['n']]:raise ValueError('Factorial aggregate mismatch')
    table(out/'model_agnostic_dataset/luna_raw_factorial_slots.csv',export)
    write(out/'FACTORIAL_RECEIPT_AUDIT.json',dict(status='PASS',slots=len(rr),valid=sum(v[1] for v in result.values()),strict_categories=dict(counts),models=dict(models),source_csv_sha256=sha(source/'artifacts/utility_fact_restoration_v1/RESPONSE_LEVEL.csv'),receipt_hashes=hashes,source_transport='source replication Responses; factorial receipts Chat Completions; not interchangeable adapter assumptions'))
    return dict(counts)
