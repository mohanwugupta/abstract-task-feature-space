#!/usr/bin/env bash
# Run from this repository. All scientific commands below deny network access.
# Restore the isolated environment using the committed Pixi lock first if needed.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
python=reward_model_baselines/.pixi/envs/default/bin/python
artifact=artifacts/reward_model_outcome_scoring_v2/full_fp32_run_v2
prepared=artifacts/reward_model_outcome_scoring_v2/preflight_v2
out="${1:-artifacts/reward_model_outcome_scoring_v2/reproduction_v1}"
test ! -e "$out"
"$python" - "$artifact" "$out" <<'PY'
import hashlib,json,sys,tarfile
from pathlib import Path
source,out=map(Path,sys.argv[1:])
archive=source/'pilot_controller_final.tar.gz'
receipt=json.loads((source/'LOCAL_RELOAD_VERIFIED.json').read_text())
assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
# Public tokenizer JSONs are kept in the frozen portable bundle, rather than
# duplicated as large individual Git files. Restore only the missing metadata.
bundle=source.parent/'EXECUTION_BUNDLE_fp32_v2.tar.gz'
assert hashlib.sha256(bundle.read_bytes()).hexdigest()=='41da307c6f492fe74be34edda032e65c83acf27849de2cc4d3ae9f5521b7de7e'
with tarfile.open(bundle) as t:
 for m in t.getmembers():
  if m.name.startswith('reward_model_baselines_fp32_v2/model_metadata/') and m.name.endswith('/tokenizer.json'):
   p=Path(m.name);data=t.extractfile(m).read()
   if p.exists():assert p.read_bytes()==data
   else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
out.mkdir(parents=True,exist_ok=False)
with tarfile.open(archive) as t:t.extractall(out,filter='data')
PY
run="$out/pilot_live_v1/scores"
# Portable export verification; original host-specific source paths are not
# claimed to have been rechecked on another machine.
"$python" -m reward_model_baselines_fp32_v2 verify --prepared "$prepared" --without-originals
"$python" -m reward_model_baselines_fp32_v2 fit --prepared "$prepared" --run "$run"
"$python" -m reward_model_baselines_fp32_v2 evaluate --prepared "$prepared" --run "$run"
"$python" -m reward_model_baselines_fp32_v2 report --prepared "$prepared" --run "$run"
"$python" -m reward_model_baselines.operations.verify_results_v2 --prepared "$prepared" --run "$run" --out "$out/INDEPENDENT_NUMERICAL_VERIFICATION.json"
