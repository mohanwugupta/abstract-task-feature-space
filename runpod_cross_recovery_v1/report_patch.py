"""Formatting-only overlay: real selection rows already contain architecture."""
import importlib,inspect

def corrected_function():
    module=importlib.import_module('luna_pairwise_cross_encoder.report')
    source=inspect.getsource(module.report)
    old='dict(architecture=k,**v)';new='dict(v,architecture=k)'
    if source.count(old)!=1:raise ValueError('Unexpected frozen report source; fail closed')
    namespace=dict(module.__dict__)
    exec(compile(source.replace(old,new),'<external_report_format_patch_v1>','exec'),namespace)
    return namespace['report']

def main():
    import sys
    from pathlib import Path
    from luna_pairwise_cross_encoder.core import offline,assert_locked_runtime,freeze,seal,sha,DEFAULT,read
    offline();assert_locked_runtime();run=Path(sys.argv[1])
    selection=read(run/'selection/source_only_selection.json')['chosen']
    if any(v['architecture']!=k for k,v in selection.items()):raise ValueError('Conflicting source selection architecture')
    module=importlib.import_module('luna_pairwise_cross_encoder.report')
    freeze(run/'REPORT_ASSEMBLY_PATCH.json',dict(kind='FORMATTING_ONLY_V1',source_sha256=sha(module.__file__),overlay_sha256=sha(__file__),change='dict(architecture=k,**v) -> dict(v,architecture=k)',metrics_predictions_models_changed=False))
    result=corrected_function()(DEFAULT,run)
    seal(run/'RECOVERY_DELIVERY_SEAL.json',[run/'REPORT_ASSEMBLY_PATCH.json',run/'RECOVERY_PROVENANCE_SEAL.json',run/'predictions/PREDICTION_SEAL.json',run/'evaluation/EVALUATION_SEAL.json',run/'report/REPORT_SEAL.json'])
    print(result)
if __name__=='__main__':main()
