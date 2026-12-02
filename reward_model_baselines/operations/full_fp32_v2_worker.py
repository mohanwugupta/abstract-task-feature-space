"""Versioned FP32 pilot then full scoring; source fitting is local after shutdown."""
import json,os,subprocess,shutil,hashlib,tarfile,time
from pathlib import Path
PROJECT=Path('/root/projects/abstract-task-feature-space');LOCAL=Path('/root/scratch/rm_pilot');LOCAL.mkdir(parents=True,exist_ok=True)
RESULT=Path('/workspace/results/reward_model_outcome_scoring_v2')/('full_fp32_v2_'+os.environ['RUNPOD_POD_ID'])
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def save(name,data):(LOCAL/name).write_text(json.dumps(data,indent=2)+'\n')
def sync(stage):
    RESULT.mkdir(parents=True,exist_ok=True);archive=Path('/root/scratch')/('full_v2_'+stage+'.tar.gz')
    with tarfile.open(archive,'w:gz') as t:t.add(LOCAL,arcname='full_fp32_v2')
    target=RESULT/archive.name;assert not target.exists();shutil.copyfile(archive,target);assert sha(archive)==sha(target)
    record=dict(stage=stage,path=str(target),sha256=sha(target),verified=True,bytes=target.stat().st_size)
    (RESULT/('VERIFIED_'+stage+'.json')).write_text(json.dumps(record)+'\n');save('PERSISTENCE_'+stage+'.json',record)
def main():
    os.environ.update(HF_HOME='/root/scratch/hf',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_ENABLE_HF_TRANSFER='0',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_VISIBLE_DEVICES='0',SPAR_SCRATCH='/root/scratch')
    from reward_model_baselines_fp32_v2.core import settings,DEFAULT,read
    from reward_model_baselines_fp32_v2.score_outcomes import verify_snapshot
    cfg=settings();auth=read(LOCAL/'AUTHORIZATION.json');python=str(PROJECT/'reward_model_baselines_fp32_v2/.pixi/envs/default/bin/python');run=LOCAL/'scores'
    save('METHOD.json',dict(version='2.0',dtype=cfg['dtype'],backend=cfg['backend'],config=cfg,approved_scope='Both-model pilot then full910 only when both pass; source fits local afterwards',tolerances_unchanged=True,no_new_preferences=True));sync('setup')
    def invoke(mid,scope):
        with (LOCAL/(mid+'_'+scope+'.log')).open('w') as log:
            subprocess.run([python,'-m','reward_model_baselines_fp32_v2','score','--scope',scope,'--run',str(run),'--model',mid,'--checkpoint',auth['approved_model_paths'][mid],'--authorization',str(LOCAL/'AUTHORIZATION.json')],stdout=log,stderr=subprocess.STDOUT,check=True,cwd=PROJECT)
    for mid,spec in cfg['models'].items():
        dest=Path(auth['approved_model_paths'][mid]);shared=Path(spec['shared_path']);dest.mkdir(parents=True,exist_ok=True)
        names=list(spec['metadata_files'])+[w['rfilename'] for w in spec['weight_files']]+['model.safetensors.index.json']
        if all((shared/name).is_file() for name in names):
            for name in names:shutil.copyfile(shared/name,dest/name)
            source='existing shared snapshot'
        else:
            script="from huggingface_hub import snapshot_download;import sys,json;snapshot_download(sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3],allow_patterns=json.loads(sys.argv[4]),token=False,max_workers=4)"
            with (LOCAL/(mid+'_download.log')).open('w') as log:
                subprocess.run([python,'-c',script,spec['repo_id'],spec['revision'],str(dest),json.dumps(names)],env=dict(os.environ,HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0'),stdout=log,stderr=subprocess.STDOUT,check=True)
            source='authorized pinned public HF download'
        verify_snapshot(spec,dest);shared.mkdir(parents=True,exist_ok=True);verified=[]
        for name in names:
            p=dest/name;target=shared/name;expected=sha(p)
            if target.exists():
                if sha(target)!=expected:raise ValueError('Preserve mismatched shared snapshot; no overwrite')
            else:shutil.copyfile(p,target)
            if sha(target)!=expected:raise ValueError('Shared checkpoint checksum failure')
            verified.append(dict(file=name,sha256=expected,bytes=p.stat().st_size))
        save(mid+'_STORAGE.json',dict(source=source,shared_path=str(shared),revision=spec['revision'],files=verified))
        invoke(mid,'pilot');sync(mid+'_pilot')
    # The production scorer independently rechecks both passing pilot seals and Pod IDs.
    assert all(read(run/mid/'PILOT_REPORT.json')['status']=='PASS' for mid in cfg['models'])
    save('BOTH_PILOTS_PASS.json',dict(status='PASS',models=list(cfg['models']),logical_pilot_scores=80));sync('both_pilots')
    for mid in cfg['models']:
        invoke(mid,'full');sync(mid+'_full')
    assert all(read(run/mid/'COVERAGE_full.json')['logical_rows']==1820 for mid in cfg['models'])
    save('FINAL_STATUS.json',dict(status='FULL_SCORING_COMPLETE',logical_scores=3640,outcomes=910,models=2,framings=2,no_new_preferences=True,source_fitting='To run locally from sealed complete receipts'))
    sync('complete')
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save('FAILURE.json',dict(status='FAILED_STOP_NO_UNCERTAIN_SCORING_RETRY',exception_type=type(exc).__name__))
        try:sync('failure')
        except Exception:pass
        raise
