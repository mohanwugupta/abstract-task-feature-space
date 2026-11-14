"""Run the isolated, locally embedded directionality validation in sealed stages."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from ...io import file_hash
from ..storage import freeze
from ..embedding_pca.inputs import read
from .inputs import audit, root, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/semantic_directionality_validation.json"
    )
    parser.add_argument(
        "--stage",
        choices=["audit", "embed", "analyze", "report", "verify", "all"],
        required=True,
    )
    parser.add_argument("--inference-worker", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    if config["api_spending_usd"] != 0:
        raise ValueError("Paid APIs prohibited")
    stages = (
        ["audit", "embed", "analyze", "report", "verify"]
        if args.stage == "all"
        else [args.stage]
    )
    for stage in stages:
        if stage == "audit":
            result = audit(config)
        elif stage == "embed":
            source = read(config["source_config"])
            isolated = Path(source["dependency_overlay"]) / "inference_env/bin/python"
            if not args.inference_worker:
                if not isolated.exists():
                    raise FileNotFoundError(
                        "Original pinned local inference environment unavailable: "
                        + str(isolated)
                    )
                command = [
                    str(isolated),
                    "-m",
                    "feature_space_pilot.utility_validation.semantic_directionality",
                    "--config",
                    args.config,
                    "--stage",
                    "embed",
                    "--inference-worker",
                ]
                if args.recompute:
                    command.append("--recompute")
                subprocess.run(
                    command,
                    check=True,
                    env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
                )
                continue
            from .embeddings import embed

            result = {
                k: dict(model=v["model"], rows=v["actual"]["rows"])
                for k, v in embed(config, recompute=args.recompute).items()
            }
        elif stage == "analyze":
            from .analysis import analyze

            result = analyze(config, recompute=args.recompute)
        elif stage == "report":
            from .report import report

            result = report(config, recompute=args.recompute)
        else:
            from .analysis import verify_analysis
            from .report import verify_report
            from .embeddings import load

            seal = verify(config)
            verify_analysis(config)
            verify_report(config)
            source = read(config["source_config"])
            for name in source["models"]:
                load(config, name)
            result = dict(
                prior_files_unchanged=len(seal["prior_hashes"]),
                paid_api_calls=0,
                preflight_hash=file_hash(root(config) / "preflight_seal.json"),
                report_manifest_hash=file_hash(root(config) / "reports/manifest.json"),
                output_hashes={
                    str(p.relative_to(root(config))): file_hash(p)
                    for p in sorted(root(config).rglob("*"))
                    if p.is_file() and p.name != "verification.json"
                },
            )
            freeze(root(config) / "verification.json", result)
            result = {k: v for k, v in result.items() if k != "output_hashes"}
        print(json.dumps(dict(stage=stage, **result), indent=2), flush=True)


if __name__ == "__main__":
    main()
