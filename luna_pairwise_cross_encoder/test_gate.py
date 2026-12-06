"""Fresh offline CPU test attestation bound to the exact scientific code hashes."""
import argparse,os,re,subprocess,sys
from pathlib import Path
from .core import *

def test_gate(prepared=DEFAULT):
    assert_locked_runtime();prepared=Path(prepared);before=code_hashes();out=prepared/'tests';out.mkdir(parents=True,exist_ok=True)
    status=prepared/'audit/TEST_STATUS.json'
    if status.exists():
        previous=read(status)
        if previous['code_hashes']!=before:raise ValueError('Code changed after test attestation; preserve it and version the preflight')
        for p,h in previous['logs'].items():
            if sha(prepared/p)!=h:raise ValueError('Test evidence changed')
        return previous
    env={k:v for k,v in os.environ.items() if k not in ['RUNPOD_API_KEY','HF_TOKEN','HUGGING_FACE_HUB_TOKEN','OPENAI_API_KEY']}
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    log=out/'PYTEST_GREEN.log'
    if log.exists():raise ValueError('Preserve previous test attempt; version the preflight')
    with log.open('x') as f:r=subprocess.run([sys.executable,'-m','pytest',str(PACKAGE/'tests'),'-q'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    output=log.read_text();matches=re.findall(r'(\d+) passed',output)
    if r.returncode or not matches:raise ValueError('Offline tests failed; evidence preserved at '+str(log))
    if code_hashes()!=before:raise ValueError('Code changed during tests')
    result=dict(status='PASS',passed=int(matches[-1]),code_hashes=before,logs={str(p.relative_to(prepared)):sha(p) for p in sorted(out.glob('*.log'))},test_scope='Tiny random ModernBERT, deterministic synthetic preferences, synthetic pipeline/figures, actual tokenizer metadata, fake API shutdown. No real pretrained weights or paid resources.',runtime=runtime())
    freeze(status,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,default=DEFAULT);a=p.parse_args();print(canonical(test_gate(a.prepared)))
