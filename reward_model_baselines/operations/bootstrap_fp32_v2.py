"""Pod-local bootstrap for the separately authorized pilot, no credentials."""
import os,subprocess,json,time,shutil
from pathlib import Path
root=Path('/root/scratch/rm_pilot');project=Path('/root/projects/abstract-task-feature-space')
pod_id=json.loads((root/'AUTHORIZATION.json').read_text())['pod_id']
os.environ.update(PYTHONPATH=str(project),RUNPOD_POD_ID=pod_id,HF_HOME='/root/scratch/hf',SPAR_SCRATCH='/root/scratch',CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_XET='1',HF_HUB_ENABLE_HF_TRANSFER='0',PIXI_CACHE_DIR='/root/scratch/pixi-cache')
status=root/'BOOTSTRAP_STATUS.json'
def record(stage,**extra):status.write_text(json.dumps(dict(stage=stage,time=time.time(),**extra))+'\n')

if __name__=='__main__':
    try:
        record('INSTALLING_LOCKED_ENVIRONMENT')
        subprocess.run(['/root/scratch/pixi-install/pixi','install','--locked','--manifest-path',str(project/'reward_model_baselines_fp32_v2/pixi.toml')],check=True,cwd=project)
        python=str(project/'reward_model_baselines_fp32_v2/.pixi/envs/default/bin/python')
        record('VERIFYING_PREPARED_INPUTS')
        subprocess.run([python,'-m','reward_model_baselines_fp32_v2','verify','--without-originals'],check=True,cwd=project)
        subprocess.run([python,'-m','pytest','reward_model_baselines_fp32_v2/tests/test_contracts.py','reward_model_baselines_fp32_v2/tests/test_extended.py::test_tiny_actual_llama_and_qwen_classification_interfaces','-q'],check=True,cwd=project)
        record('CHECKING_GPU_BF16')
        check="import torch; from reward_model_baselines_fp32_v2.core import assert_locked_runtime; assert_locked_runtime(); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); x=torch.ones((64,64),device='cuda',dtype=torch.bfloat16); assert torch.isfinite(x@x).all(); print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))"
        subprocess.run([python,'-c',check],check=True,cwd=project)
        record('RUNNING_PINNED_MODEL_PILOTS')
        subprocess.run([python,'/root/scratch/remote_pilot.py'],check=True,cwd=project)
        record('PILOT_COMPLETE')
    except BaseException as exc:
        record('FAILED',error_type=type(exc).__name__)
        result=Path('/workspace/results/reward_model_outcome_scoring_v1')/('pilot_live_v1_'+pod_id)
        try:
            result.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(status,result/'BOOTSTRAP_FAILURE.json')
            shutil.copyfile(root/'BOOTSTRAP.log',result/'BOOTSTRAP_FAILURE.log')
        except Exception:pass
        raise
