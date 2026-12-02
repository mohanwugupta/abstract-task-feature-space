"""Local sealed analysis and durable report upload before owned-Pod shutdown.

No scoring code or scientific decisions change. The independent absolute
deadline watchdog remains armed while the local CPU-only stages run.
"""
import base64
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from .control import write


def guarded_shutdown(finalize, stop):
    try:
        finalize()
    finally:
        stopped = stop()
    return stopped


def analysis_members(run):
    return sorted(p for name in ['fit', 'evaluation', 'report']
                  for p in (Path(run)/name).rglob('*') if p.is_file())


def finalize(root, api, cfg):
    root = Path(root).resolve()
    reloaded = root/'reloaded/pilot_live_v1'
    run = reloaded/'scores'
    status = reloaded/'FINAL_STATUS.json'
    if not status.exists() or json.loads(status.read_text()).get('status') != 'FULL_SCORING_COMPLETE':
        write(root/'ANALYSIS_SKIPPED.json', {'reason': 'No sealed complete full run; preserve failure without fitting'})
        return
    project = Path(__file__).resolve().parents[2]
    python = project/'reward_model_baselines/.pixi/envs/default/bin/python'
    for stage in ['fit', 'evaluate', 'report']:
        remaining = cfg['deadline_epoch']-time.time()-180
        if remaining < 120:
            raise TimeoutError('Preserve shutdown reserve; continue local analysis after termination')
        with (root/('LOCAL_'+stage.upper()+'.log')).open('w') as log:
            subprocess.run([str(python), '-m', 'reward_model_baselines_fp32_v2', stage,
                            '--run', str(run)], cwd=project, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=min(1800, remaining))
    # Each CLI is strictly offline. Validate all scientific seals independently
    # in that same locked runtime before archiving, without changing the code.
    code = "from pathlib import Path;from reward_model_baselines_fp32_v2.core import verify_seal;import sys;r=Path(sys.argv[1]);[verify_seal(r/p) for p in ['fit/TRAIN_TEST_SEAL.json','evaluation/EVALUATION_SEAL.json','report/REPORT_SEAL.json']];print('PASS')"
    subprocess.run([str(python), '-c', code, str(run)], cwd=project, check=True)
    archive = root/'FINAL_SCIENTIFIC_ANALYSIS.tar.gz'
    with tarfile.open(archive, 'w:gz') as t:
        for p in analysis_members(run):
            t.add(p, arcname='analysis/'+str(p.relative_to(run)), recursive=False)
        bundle = project/'artifacts/reward_model_outcome_scoring_v2/EXECUTION_BUNDLE_fp32_v2.tar.gz'
        t.add(bundle, arcname='reproducibility/'+bundle.name, recursive=False)
    data = archive.read_bytes()
    expected = hashlib.sha256(data).hexdigest()
    target = '/workspace/results/reward_model_outcome_scoring_v2/full_fp32_v2_'+cfg['pod_id']+'/FINAL_SCIENTIFIC_ANALYSIS.tar.gz'
    remote = '/root/scratch/final_scientific_analysis.parts'
    result = api.execute(cfg['pod_id'], ['python3', '-c', "from pathlib import Path;p=Path("+repr(remote)+");p.mkdir(exist_ok=False);print('READY')"])
    if result.get('timedOut') or result['exitCode'] != 0:
        raise RuntimeError('Final-report staging failed; do not retry uncertain mutation')
    for i, offset in enumerate(range(0, len(data), 600000)):
        chunk = base64.b64encode(data[offset:offset+600000]).decode()
        code = "import base64;from pathlib import Path;p=Path("+repr(remote+'/'+str(i).zfill(6))+");p.write_bytes(base64.b64decode("+repr(chunk)+"));print(p.stat().st_size)"
        result = api.execute(cfg['pod_id'], ['python3', '-c', code])
        if result.get('timedOut') or result['exitCode'] != 0:
            raise RuntimeError('Uncertain report chunk; stop and preserve local archive')
    code = """from pathlib import Path
import hashlib,json,shutil
parts=Path(__PARTS__);local=Path('/root/scratch/FINAL_SCIENTIFIC_ANALYSIS.tar.gz');target=Path(__TARGET__)
assert not target.exists(),'Never overwrite permanent scientific results'
with local.open('xb') as f:
 for p in sorted(parts.iterdir()):f.write(p.read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
assert sha(local)==__EXPECTED__
shutil.copyfile(local,target)
assert sha(target)==__EXPECTED__
r=dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size,readback_verified=True)
(target.parent/'FINAL_ANALYSIS_VERIFIED.json').write_text(json.dumps(r)+'\\n')
print(json.dumps(r))
""".replace('__PARTS__', repr(remote)).replace('__TARGET__', repr(target)).replace('__EXPECTED__', repr(expected))
    result = api.execute(cfg['pod_id'], ['python3', '-c', code], timeout=25)
    if result.get('timedOut') or result['exitCode'] != 0:
        raise RuntimeError('Final scientific archive persistence not confirmed')
    receipt = json.loads(result['stdout'])
    if receipt['sha256'] != expected or receipt['bytes'] != len(data) or not receipt['readback_verified']:
        raise ValueError('Final scientific archive differs on permanent storage')
    write(root/'FINAL_ANALYSIS_PERSISTENCE_VERIFIED.json', receipt)


def main(root):
    from . import monitor
    root = Path(root)
    original = monitor.shutdown
    def after_analysis(api, cfg):
        def work():
            try:
                finalize(root, api, cfg)
            except BaseException as exc:
                write(root/'FINALIZATION_FAILURE.json', {'exception_type': type(exc).__name__, 'time': time.time()})
                raise
        return guarded_shutdown(work, lambda: original(api, cfg))
    monitor.shutdown = after_analysis
    monitor.main(root)


if __name__ == '__main__':
    main(sys.argv[1])
