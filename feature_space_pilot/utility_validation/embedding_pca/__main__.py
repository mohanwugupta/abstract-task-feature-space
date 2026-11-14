"""Staged local-only semantic construction, then sealed target-dependent validation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .inputs import read, root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/utility_feature_embedding_pca.json"
    )
    parser.add_argument(
        "--stage",
        choices=("audit", "embed", "interpret", "predict", "preferences", "report"),
        required=True,
    )
    parser.add_argument("--inference-worker", action="store_true")
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    if config["api_spending_usd"] != 0:
        raise ValueError("Paid API execution is prohibited")
    if args.stage == "audit":
        from .inputs import audit

        result = audit(config)
        result = {
            k: v
            for k, v in result.items()
            if k not in ("source_hashes", "ledger_hashes")
        }
    elif args.stage == "embed":
        isolated = Path(config["dependency_overlay"]) / "inference_env/bin/python"
        if isolated.exists() and not args.inference_worker:
            subprocess.run(
                [
                    str(isolated),
                    "-m",
                    "feature_space_pilot.utility_validation.embedding_pca",
                    "--config",
                    args.config,
                    "--stage",
                    "embed",
                    "--inference-worker",
                ],
                check=True,
            )
            return
        from .embeddings import embed

        result = {
            k: dict(
                model=v["model"], cache=str(root(config) / "feature_embeddings" / k)
            )
            for k, v in embed(config).items()
        }
    elif args.stage == "interpret":
        from .semantic import interpret

        result = interpret(config, seal=args.seal)
    elif args.stage == "predict":
        from .prediction import predict

        result = predict(config)
    elif args.stage == "preferences":
        from .preferences import preferences

        result = preferences(config)
    else:
        from .report import report

        result = report(config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
