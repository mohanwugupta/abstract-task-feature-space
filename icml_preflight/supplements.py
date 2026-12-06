from .core import *
from collections import Counter

def run(source,out):
    dataset=out/'model_agnostic_dataset';rep=source/'artifacts/utility_representation_robustness_v1';fact=source/'artifacts/utility_factorial_ood_v1/representations';provenance={};strings=[]
    for relative,partition in [('artifacts/utility_representation_robustness_v1/native_occurrences.json','source'),('artifacts/utility_representation_robustness_v1/controls/texts.json','source'),('artifacts/utility_factorial_ood_v1/representations/occurrences.json','factorial')]:
        p=source/relative;provenance[relative]=sha(p)
        for r in read(p):
            representation=r.get('representation','R1')
            if representation not in ['R1','R2']:continue
            oid='source:'+str(r.get('owner',r.get('outcome_id'))) if partition=='source' else r['outcome_id']
            strings.append(dict(outcome_id=oid,partition=partition,representation=representation,run=r['run'],text=r['text'],occurrence_id=r['id'],generation_id=r.get('generation_id',r.get('job_id','')),source_file=relative,metadata_adjudicated=r.get('metadata_adjudicated','not_declared'),fallback=r.get('fallback',False)))
    table(dataset/'frozen_representation_strings.csv',strings);write(dataset/'representation_text_sources.json',provenance)
    sourcecounts=Counter();change=[]
    for r in rows(dataset/'luna_raw_source_slots.csv'):
        legacy=legacy_parse(r['raw_text']);strict,status=strict_parse(r['raw_text']);sourcecounts[r['split']+'_'+status]+=1
        if legacy!=strict:change.append(dict(pair_id=r['pair_id'],q=r['q'],raw_text=r['raw_text'],legacy=legacy,strict=strict,status=status))
    write(out/'PARSER_MIGRATION.json',dict(source_counts=dict(sourcecounts),changed_slots=change,warning='source CSV lacks finish reason; source strict counts here text-only, factorial receipt audit includes finish reason; historical replay always retains legacy parser'))
    ff=rows(dataset/'factorial_pairs.csv');directional=[r for r in ff if r['pair_class']!='tradeoff'];assert len(directional)==500
    later=sum(r['intended_favorable_cell']==r['b'].split('_')[-1] for r in directional);assert later==500
    write(out/'ORDERING_AUDIT.json',dict(directional_pairs=500,favorable_later_bank_cell=later,physical_order='balanced independently; this is bank-cell index not physicalA/B',interpretation='ID/bank oracle forbidden; old factorial bank cannot isolate semantic comprehension from writing/numeric format shifts'))
    write(dataset/'FINAL_DATASET_MANIFEST.json',dict(files={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(dataset.iterdir()) if p.is_file()},target_unknown_labels_empty=True,Luna_labels_separate_files=True,strings_are_original_unchanged=True))
