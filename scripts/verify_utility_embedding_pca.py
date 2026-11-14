"""Offline cached stage replay plus fresh embeddings and all nested/null predictions."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from feature_space_pilot.io import file_hash, digest, write_json
from feature_space_pilot.utility_validation.storage import freeze
from feature_space_pilot.utility_validation.embedding_pca.inputs import (
    read,
    root,
    load_inventory,
    verify_preserved,
)
from feature_space_pilot.utility_validation.embedding_pca.embeddings import (
    load_vectors,
    model_files,
    SANITY_TRIPLETS,
)


def inference(config):
    import torch
    from sentence_transformers import SentenceTransformer

    inventory = load_inventory(config)
    torch.set_num_threads(config["torch_threads"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    texts = dict(
        features=[f["proposition"] for f in inventory["features"]],
        outcomes=[o["outcome_text"] for o in inventory["outcomes"]],
        sanity=[s for t in SANITY_TRIPLETS for s in t[1:]],
    )
    results = {}
    for name in config["models"]:
        arrays, manifest = load_vectors(config, name)
        folder, _ = model_files(config, name, allow_download=False)
        model = SentenceTransformer(
            str(folder.resolve()),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
        model.eval()
        model.default_prompt_name = None
        results[name] = {}
        for kind, sentences in texts.items():
            fresh = model.encode(
                sentences,
                batch_size=config["embedding_batch_size"],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
                prompt="",
            ).astype(np.float32)
            delta = float(np.max(np.abs(fresh - arrays[kind])))
            if delta > config["numeric_tolerances"]["replay_absolute"]:
                raise ValueError("Fresh embedding replay differs: " + name + "/" + kind)
            results[name][kind] = dict(rows=len(fresh), max_absolute_difference=delta)
    return results


def verify(config, config_path):
    from feature_space_pilot.utility_validation.embedding_pca.prediction import (
        RepresentationCache,
        nested_cv,
        load_targets,
        query_predictions,
    )
    from threadpoolctl import threadpool_limits

    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    run = root(config)

    def snapshot():
        return {
            str(p): file_hash(p)
            for p in run.rglob("*")
            if p.is_file() and "verification" not in p.parts
        }

    before = snapshot()
    stages = []
    for stage in ["audit", "embed", "interpret", "predict", "preferences", "report"]:
        print("Offline cached stage:", stage, flush=True)
        command = [
            sys.executable,
            "-m",
            "feature_space_pilot.utility_validation.embedding_pca",
            "--config",
            config_path,
            "--stage",
            stage,
        ]
        if stage == "interpret":
            command.append("--seal")
        subprocess.run(command, check=True, env=env, capture_output=True, text=True)
        stages.append(stage)
    if before != snapshot():
        raise ValueError("Cached offline replay changed artifacts")
    print("Fresh local inference for all2056 vectors", flush=True)
    executable = Path(config["dependency_overlay"]) / "inference_env/bin/python"
    process = subprocess.run(
        [
            str(executable),
            str(Path(__file__).resolve()),
            "--config",
            config_path,
            "--inference-worker",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    embeddings = json.loads(process.stdout)
    inventory = load_inventory(config)
    ids = [o["outcome_id"] for o in inventory["outcomes"]]
    groups = [o["source_category"] for o in inventory["outcomes"]]
    owner = np.asarray([ids.index(f["outcome_id"]) for f in inventory["features"]])
    y = load_targets(config)
    prediction = Path(read(run / "prediction_pointer.json")["folder"])
    caches = {}
    results = {}
    joint_results = {}
    preference = Path(read(run / "preference_pointer.json")["folder"])
    with (preference / "source_holdout_joint_predictions.csv").open() as handle:
        joint_rows = list(csv.DictReader(handle))
    for name in config["models"]:
        arrays, _ = load_vectors(config, name)
        # No disk PCA cache: refit every numeric transform from training sentences.
        caches[name] = RepresentationCache(
            arrays["features"],
            owner,
            arrays["outcomes"],
            groups,
            max_k=max(config["component_candidates"]),
        )
    with threadpool_limits(limits=1):
        for row in read(prediction / "summary.json")["models"]:
            name = row["model"]
            old = read(prediction / (name + ".json"))
            print("Fresh nested/null replay:", name, flush=True)
            fresh = nested_cv(
                caches[old["embedding"]],
                y,
                mode=old["mode"],
                ks=config["component_candidates"],
                alphas=config["alpha_candidates"],
                inner_splits=config["inner_group_folds"],
                permutations=config["prediction_permutations"],
                seed=config["seed"],
            )
            differences = {
                field: float(np.max(np.abs(np.asarray(old[field]) - fresh[field])))
                for field in ["predictions", "null_predictions"]
            }
            if (
                max(differences.values())
                > config["numeric_tolerances"]["replay_absolute"]
            ):
                raise ValueError("Fresh nested predictions differ: " + name)
            for a, b in zip(old["folds"], fresh["folds"]):
                for field in [
                    "train",
                    "test",
                    "k",
                    "alpha",
                    "inner_splits",
                    "null_selected_parameters",
                ]:
                    if a[field] != b[field]:
                        raise ValueError(
                            "Replay selection/fold differs: " + name + "/" + field
                        )
            results[name] = differences
            joint_differences = []
            for old_fit in read(preference / (name + "_joint_fits.json")):
                values, fit = query_predictions(
                    caches[old["embedding"]],
                    y,
                    old_fit["train"],
                    old_fit["test"],
                    mode=old["mode"],
                    ks=config["component_candidates"],
                    alphas=config["alpha_candidates"],
                    inner_splits=config["inner_group_folds"],
                    seed=config["seed"],
                )
                for field in ["train", "test", "k", "alpha", "inner_splits"]:
                    if old_fit[field] != fit[field]:
                        raise ValueError("Joint-fit selection changed: " + name)
                a, b = old_fit["outcome_a"], old_fit["outcome_b"]
                scores = {ids[i]: values[j, 0] for j, i in enumerate(old_fit["test"])}
                row = next(
                    r
                    for r in joint_rows
                    if r["model"] == name
                    and r["outcome_a"] == a
                    and r["outcome_b"] == b
                )
                joint_differences.append(
                    abs(float(scores[a] - scores[b]) - float(row["predicted_delta"]))
                )
            delta = max(joint_differences)
            if delta > config["numeric_tolerances"]["replay_absolute"]:
                raise ValueError("Joint predictions changed: " + name)
            joint_results[name] = dict(
                edges=len(joint_differences), max_absolute_difference=delta
            )
    if before != snapshot():
        raise ValueError("Fresh replay changed completed artifacts")
    receipt = dict(
        offline_environment={
            k: env[k] for k in ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"]
        },
        cached_stages=stages,
        cached_artifacts_identical=True,
        snapshot_manifest_hash=digest(before),
        stage_manifest_hashes={
            str(p): file_hash(p)
            for p in [
                run / "semantic_seal.json",
                run / "prediction_pointer.json",
                run / "preference_pointer.json",
                run / "final_report_pointer.json",
            ]
        },
        fresh_joint_endpoint_predictions=joint_results,
        fresh_inference=embeddings,
        fresh_nested_models=results,
        all99_null_selections_refitted=True,
        preservation=verify_preserved(config),
        tolerance=config["numeric_tolerances"]["replay_absolute"],
        script_hash=file_hash(Path(__file__)),
        paid_api_calls=0,
        paid_cost_usd=0,
    )
    receipt_path = (
        run / "verification" / ("offline_replay_" + digest(receipt)[:20] + ".json")
    )
    freeze(receipt_path, receipt)
    pointer_path = run / "verification/final_replay_pointer.json"
    pointer = dict(receipt=str(receipt_path), receipt_hash=file_hash(receipt_path))
    if pointer_path.exists():
        previous = read(pointer_path)
        freeze(
            run / "verification/replay_pointer_history" / (digest(previous) + ".json"),
            previous,
        )
    freeze(
        run / "verification/replay_pointer_history" / (digest(pointer) + ".json"),
        pointer,
    )
    if not pointer_path.exists() or read(pointer_path) != pointer:
        write_json(pointer_path, pointer)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/utility_feature_embedding_pca.json"
    )
    parser.add_argument("--inference-worker", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    if args.inference_worker:
        print(json.dumps(inference(config)))
    else:
        verify(config, args.config)
