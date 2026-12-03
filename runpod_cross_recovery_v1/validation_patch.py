"""Versioned validation-only correction; original production inference unchanged.

Frozen freeze.py compared production inference on a full edge list with swaps
of only20 edges. Independent inference sorts all unique IDs into microbatches;
subsetting changes their batch membership/padding and BF16 rounding. Check the
FULL swapped list, retaining identical ID universe and cross edge grouping.
No thresholds, weights, forward predictions, metrics or model choices change.
"""
AUDIT=[]
def check_swaps(model,tok,edges,index,cfg,pred,device,infer_fn):
    swapped=[dict(e,a=e['b'],b=e['a']) for e in edges]
    inv=infer_fn(model,tok,swapped,index,cfg['max_length'],cfg['microbatch_edges'],device)
    if len(inv)!=len(pred):raise ValueError('Swap prediction coverage differs')
    error=max(abs(p['delta']+q['delta']) for p,q in zip(pred,inv))
    subset=infer_fn(model,tok,swapped[:20],index,cfg['max_length'],cfg['microbatch_edges'],device)
    original_error=max(abs(p['delta']+q['delta']) for p,q in zip(pred,subset))
    if error>1e-5:raise ValueError('Inference antisymmetry failed with matched full population')
    return error,dict(checked_pairs=len(inv),original_subset_error=original_error,matched_full_error=error,threshold=1e-5)

def checkpoint_predict(run,path,epoch,arch,seed,snapshot,edges,index):
    # Exact frozen production forward path. Only validation calls differ.
    import torch
    from pathlib import Path
    from safetensors.torch import load_file
    from luna_pairwise_cross_encoder.core import verify_seal
    from luna_pairwise_cross_encoder.train import new_model,infer,training_plan
    from luna_pairwise_cross_encoder.freeze import probability_record
    verify_seal(Path(path)/f'epoch_{epoch}/EPOCH_SEAL.json')
    model,tok=new_model(snapshot,arch,seed,True)
    model.load_state_dict(load_file(str(Path(path)/f'epoch_{epoch}/weights.safetensors')));model.to('cuda')
    cfg=training_plan(run)
    pred=infer(model,tok,edges,index,cfg['max_length'],cfg['microbatch_edges'],'cuda')
    error,diagnostic=check_swaps(model,tok,edges,index,cfg,pred,'cuda',infer)
    AUDIT.append(dict(architecture=arch,checkpoint=str(Path(path).relative_to(run)),epoch=epoch,seed=seed,**diagnostic))
    records=[dict(r,**probability_record(r['delta'],r['gamma'])) for r in pred]
    del model;torch.cuda.empty_cache()
    return records,error

def main():
    import sys,importlib
    from pathlib import Path
    from luna_pairwise_cross_encoder.core import offline,assert_locked_runtime,freeze,seal,sha,DEFAULT,code_hashes
    offline();assert_locked_runtime()
    run,snapshot,authorization=map(Path,sys.argv[1:4])
    module=importlib.import_module('luna_pairwise_cross_encoder.freeze')
    provenance=dict(kind='VALIDATION_ONLY_RECOVERY_V1',original_training_code_hashes=code_hashes(),validation_patch_sha256=sha(__file__),original_production_inference_unchanged=True,swap_population='full requested edge list',threshold_unchanged=1e-5,training_or_selection_changes=False,preference_labels_accessed=False)
    freeze(run/'RECOVERY_VALIDATION_PATCH.json',provenance)
    module.checkpoint_predict=checkpoint_predict
    result=module.freeze_predictions(DEFAULT,run,snapshot,authorization)
    freeze(run/'RECOVERY_SWAP_AUDIT.json',dict(rows=AUDIT))
    seal(run/'RECOVERY_PROVENANCE_SEAL.json',[run/'RECOVERY_VALIDATION_PATCH.json',run/'RECOVERY_SWAP_AUDIT.json',run/'predictions/PREDICTION_SEAL.json',run/'selection/SELECTION_SEAL.json',run/'final/FINAL_FITS_SEAL.json'])
    print(result)
if __name__=='__main__':main()
