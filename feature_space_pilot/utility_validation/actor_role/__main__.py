"""Run the sealed actor-role/voice study, with optional fresh offline replay."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from ...io import file_hash
from ..storage import freeze
from ..embedding_pca.inputs import read
from .inputs import root, audit, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/actor_role_validation.json")
    p.add_argument(
        "--stage",
        choices=["audit", "embed", "analyze", "report", "verify", "all"],
        required=True,
    )
    p.add_argument("--inference-worker", action="store_true")
    p.add_argument("--recompute", action="store_true")
    a = p.parse_args()
    c = read(a.config)
    if c["api_spending_usd"] != 0:
        raise ValueError("Paid API calls prohibited")
    for stage in (
        ["audit", "embed", "analyze", "report", "verify"]
        if a.stage == "all"
        else [a.stage]
    ):
        if stage == "audit":
            result = audit(c)
        elif stage == "embed":
            source = read(c["source_config"])
            worker = Path(source["dependency_overlay"]) / "inference_env/bin/python"
            if not a.inference_worker:
                if not worker.exists():
                    raise FileNotFoundError(
                        "Pinned local inference environment missing"
                    )
                cmd = [
                    str(worker),
                    "-m",
                    "feature_space_pilot.utility_validation.actor_role",
                    "--config",
                    a.config,
                    "--stage",
                    "embed",
                    "--inference-worker",
                ]
                if a.recompute:
                    cmd.append("--recompute")
                subprocess.run(
                    cmd,
                    check=True,
                    env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
                )
                continue
            from .embeddings import embed

            result = {
                k: dict(model=m["model"], actual=m["actual"])
                for k, m in embed(c, recompute=a.recompute).items()
            }
        elif stage == "analyze":
            from .analysis import analyze

            result = analyze(c, recompute=a.recompute)
        elif stage == "report":
            from .report import report

            result = report(c, recompute=a.recompute)
        else:
            from .analysis import verify_analysis
            from .report import verify_report
            from .embeddings import load

            seal = verify(c)
            verify_analysis(c)
            verify_report(c)
            for name in read(c["source_config"])["models"]:
                load(c, name)
            receipt = dict(
                preflight_hash=file_hash(root(c) / "preflight_seal.json"),
                prior_files_unchanged=len(seal["prior_hashes"]),
                paid_api_calls=0,
                output_hashes={
                    str(f.relative_to(root(c))): file_hash(f)
                    for f in sorted(root(c).rglob("*"))
                    if f.is_file() and f.name != "verification.json"
                },
            )
            freeze(root(c) / "verification.json", receipt)
            result = {k: v for k, v in receipt.items() if k != "output_hashes"}
        print(json.dumps(dict(stage=stage, **result), indent=2), flush=True)


if __name__ == "__main__":
    main()
