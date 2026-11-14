"""Offline prediction/class-accounting replay with no fitting or target reads."""
from collections import defaultdict
from pathlib import Path
import csv,json
import numpy as np

from ...io import digest,file_hash
from ..storage import freeze
from .audit import read,verify
from .annotation import verify_seal
from .numeric import recover,decompose
from . import sources


def run(config):
    out=Path(config['output_root']);preservation=verify(config);verify_seal(config);data=sources.load(config);saved={}
    with (out/'contributions/outcome_decompositions.csv').open() as f:
        for r in csv.DictReader(f):saved[r['model'],r['cohort'],r['outcome_id']]=float(r['frozen_prediction'])
    maximum=0.;n=0
    for name in config['source_models']:
        fits=[('D60',sources.wrap_fold(f,name),f['train'],f['test']) for f in data['development'][name]['folds']]+[('V120',data['final'][name],list(range(60)),list(range(60,180)))]
        for cohort,model,train,test in fits:
            ref=sources.training_reference(data,train,model);w,a=recover(model,ref)
            for i in test:
                ix=data['byout'][i];p=decompose(data['e'][ix],np.full(len(ix),1/len(ix)),w,ref,a)['prediction'];expected=saved[name,cohort,data['ids'][i]];maximum=max(maximum,abs(p-expected));n+=1
    grouped=defaultdict(float)
    with (out/'classes/all_class_membership_contributions.csv').open() as f:
        for r in csv.DictReader(f):grouped[r['model'],r['cohort'],r['outcome_id']]+=float(r['allocated_contribution'])
    with (out/'contributions/outcome_decompositions.csv').open() as f:
        for r in csv.DictReader(f):maximum=max(maximum,abs(float(r['reference_intercept'])+grouped[r['model'],r['cohort'],r['outcome_id']]-float(r['frozen_prediction'])))
    if maximum>config['tolerance']:raise ValueError('Original prediction or class accounting replay failed')
    original=Path('docs/reports/APPENDIX_METHOD_VALIDATION.md');combined=Path('docs/reports/APPENDIX_METHOD_VALIDATION_WITH_FEATURE_INTERPRETATION.md')
    if combined.exists() and not combined.read_bytes().startswith(original.read_bytes()):raise ValueError('Integrated appendix changed original prefix')
    result=dict(api_calls=0,paid_cost_usd=0,refitted_models=0,replayed_predictions=n,max_absolute_error=maximum,prior_files_unchanged=preservation['files'],semantic_seal_unchanged=True,original_appendix_hash=file_hash(original),original_appendix_prefix_preserved=True)
    freeze(out/'verification'/('replay_'+digest(result)[:20]+'.json'),result)
    return result
