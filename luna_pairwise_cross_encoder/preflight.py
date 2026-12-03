"""Unpaid preflight and portable execution bundle; never provisions resources."""
from pathlib import Path
import gzip,io,tarfile,math,shutil
from .core import *

def preflight(prepared=DEFAULT):
    prepared=Path(prepared);verify_seal(prepared/'INPUT_SEAL.json');verify_seal(prepared/'TRAINING_SEAL.json');audit=read(prepared/'audit/DATA_AUDIT.json');cfg=plan();lock=read(PACKAGE/'model_metadata/MODEL.lock.json');folds=rows(prepared/'audit/fold_counts.csv')
    if audit['status']!='PASS' or audit['token_lengths']['exceeding']!=0:raise ValueError('Required offline gate failed')
    from .baseline_contract import audit_reference_contract
    reference=audit_reference_contract(prepared)
    freeze(prepared/'audit/BASELINE_CONTRACT_AUDIT.json',reference)
    tested=read(prepared/'audit/TEST_STATUS.json')
    if tested['status']!='PASS' or tested['code_hashes']!=code_hashes():raise ValueError('Fresh code-bound offline tests required')
    for path,h in tested['logs'].items():
        if sha(prepared/path)!=h:raise ValueError('Test evidence changed')
    training_edges=2*2*3*sum(int(r['training_edges']) for r in folds)+2*3*3*9510
    validation_edges=2*2*3*sum(int(r['validation_edges']) for r in folds)
    weight=lock['weights'][0]['size'];weights66=weight*78
    result=dict(status='OFFLINE_READY_AWAITING_NEW_AUTHORIZATION',data_gate='PASS',backbone=lock,training_edges_upper_bound=training_edges,category_validation_edge_appearances=validation_edges,selection_runs=20,selection_epoch_checkpoints=60,final_runs=6,maximum_scientific_checkpoint_count=78,scientific_checkpoint_bytes_upper_estimate=weights66,checkpoint_bytes_note='149M-class FP32 weights; AutoModel omits MLM head so this is a conservative approximate payload. Latest local-only optimizer/RNG resume states add about2x model bytes per fitted run, not78 permanent optimizer dumps.',proposed_gpu='cheapest available sufficient single GPU;24GB starting candidate, actual memory/throughput NOT MEASURED',proposed_local_disk_gb=150,training_dtype=cfg['training_dtype'],attention=cfg['attention'],smoke_scope='20 source pairs,12 training+8 held-category validation; both architectures; no test labels',requested_smoke_cap_usd=3,smoke_compute_hours_cap=2,smoke_gpu_rate_cap_usd_hour=1,smoke_noncompute_reserve_usd=1,full_gpu_hours_illustrative=[2,8],full_budget='NOT AUTHORIZED; recompute from measured smoke, including final6 fits, validation, checkpoint I/O and independent durable copy. No source/fold/seed reduction.',shared_model_addition_bytes=weight,maintainer_approval_required=True,shared_mount_availability='NOT_CHECKED_NO_AUTHORIZED_MOUNT',registry_status='ModernBERT absent in actual infra commit '+INFRA,permanent_artifact_requirement='About47GB of unique checkpoints plus predictions/logs. Require authorized private HF destination or independent verified local backup in addition to Global Volume; Global Volume alone is insufficient.',new_preferences=0,paid_resources_launched=0,checkpoints_downloaded=0,infra_commit=INFRA,code_hashes=code_hashes(),observed_source_order_counts_verified=True,methodological_exposure='Prior labels/results already known, audit reads baseline labels; selection and optimization remain target-isolated. All factorial results exploratory.')
    freeze(prepared/'audit/COMPUTE_PREFLIGHT.json',result)
    md=f'''# Unpaid compute preflight — ModernBERT paired architectures

**Implementation/offline gates ready; paid smoke, pretrained weights,20 selection fits,6 final fits and empirical evaluations NOT RUN.** No paid API/GPU resources used. All original scientific artifacts preserved.

Verified910 outcomes,9510 observed source training edges/190190 valid judgments,1000 reserved/19999,600 factorial pairs/11988 valid,12 unresolved,50 families/10 domains,100 tradeoffs/1998 valid,93 non-tied; original203 both-unseen mapping intact. Actual crossed source order-choice counts reconstructed from raw responses. Native pair tokenization max223 tokens; frozen256 cap, zero truncation. Full details: DATA_AUDIT.json, token_lengths.csv, split_ledger.csv, fold_counts.csv.

ModernBERT model/tokenizer SHA `{lock['revision']}`, Apache2.0/public. Only metadata/tokenizer fetched; no weights. The shared registry has no ModernBERT entry; mounted availability is not inferred from registry. Model pool addition requires fresh maintainer approval. Existing prior Skywork/$20 approvals are not reused.

Same full pretrained encoder and paired head seed, same original observed counts, effective16-edge batch, native pair API, first CLS pooling, no intercept, AdamW0.01 decay, gradient clipping1.0, source-only fixed five folds,2 rates,epochs1–3,3 final seeds. Eager attention; FP32 parameters/BF16 autocast where supported, FP32 count NLL. Optimizer decay excludes gamma and one-dimensional norm/bias parameters; this is identical both architectures. Source CV is judgment-weighted and may count cross-fold excluded edges twice; this is selection, not test evidence. Final schedules use selected epoch count for scheduler duration, transparently distinct from the3-epoch CV run horizon. Microbatch changes only to fit memory, effective batch16 unchanged, hash-bound once per run.

Planned20 selection runs (60 epoch checkpoints) and6 final fits (at most18 final epoch checkpoints). Worst-case training edge presentations {training_edges:,}, validation appearances {validation_edges:,}, plus fixed-model training diagnostics/inference. Unique scientific checkpoint storage estimate {weights66/1e9:.1f}GB, plus local optimizer/RNG resume scratch;150GB local disk planning. Use secondary durable checkpoint backup outside disposable Pod/Global Volume before deletion. No exact GPU throughput or full price claimed before smoke.

**Request next:** authorize at most$3 total for one two-hour smoke Pod (GPU rate ceiling$1/hour, plus$1 noncompute reserve), and adding the pinned approximately0.6GB ModernBERT snapshot if not already installed. Actual GPU choice must be cheapest fitting available and is checked against this cap. No paid launch or shared write before explicit approval. After both smoke architectures pass, return measured runtime/VRAM and a complete20+6-fit budget for separate approval. No silent seed/fold reductions or model search expansion.

Primary estimand is the three-seed probability-average cross-minus-independent **judgment-weighted conditional** tradeoff log loss, with original10000 paired domain-stratified family draws. Archived R0/R1/R2 oriented predictions are harmonized to those exact counts; the original marginal R1 loss0.91916655 is retained separately. Current results/handoff must not be mistaken for completed training. No empirical figures before real evaluation.
'''
    text(prepared/'audit/PRE_FLIGHT.md',md)
    freeze(prepared/'PREFLIGHT_SEAL.json',dict(code_hashes=code_hashes(),input_seal_sha256=sha(prepared/'INPUT_SEAL.json'),training_seal_sha256=sha(prepared/'TRAINING_SEAL.json'),plan_sha256=sha(prepared/'analysis_plan.lock.json'),compute_preflight_sha256=sha(prepared/'audit/COMPUTE_PREFLIGHT.json'),test_status_sha256=sha(prepared/'audit/TEST_STATUS.json'),baseline_contract_sha256=sha(prepared/'audit/BASELINE_CONTRACT_AUDIT.json'),status='AWAITING_USER_GPU_AND_CHECKPOINT_AUTHORIZATION'))
    return result

def bundle(prepared,destination):
    prepared,destination=map(Path,[prepared,destination]);verify_seal(prepared/'INPUT_SEAL.json');assert_code(read(prepared/'PREFLIGHT_SEAL.json')['code_hashes'])
    files=[]
    for root in [PACKAGE,prepared]:
        for p in root.rglob('*'):
            if not p.is_file() or p==destination or any(x in ['.pixi','__pycache__','.pytest_cache'] for x in p.parts):continue
            if p.name=='.env' or p.suffix in ['.safetensors','.pt','.tmp','.gz']:continue
            files.append(p)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as t:
        for p in sorted(set(files)):
            info=t.gettarinfo(str(p),arcname=str(p.relative_to(ROOT)));info.mtime=0;info.uid=info.gid=0;info.uname=info.gname=''
            with p.open('rb') as f:t.addfile(info,f)
    b=gzip.compress(buf.getvalue(),mtime=0);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if destination.read_bytes()!=b:raise ValueError('Bundle differs; choose a new version')
    else:destination.write_bytes(b)
    result=dict(status='PORTABLE_OFFLINE_BUNDLE',path=str(destination),sha256=sha(destination),bytes=len(b),files=len(files),checkpoints_included=False,secrets_included=False)
    freeze(destination.with_suffix('.manifest.json'),result);return result
