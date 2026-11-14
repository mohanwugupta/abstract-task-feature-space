"""Local inference on sealed diagnostic text with the original pinned models."""

import importlib.metadata
from pathlib import Path
import numpy as np
from ...io import file_hash
from ..storage import freeze
from ..embedding_pca.inputs import read
from ..embedding_pca.embeddings import model_files, validate_vectors, array_once
from .inputs import root, verify


def text_inventory(dataset):
    rows = []
    for r in dataset["pairs"]:
        rows += [
            dict(row_id=r["pair_id"] + ":" + kind, text=r[kind])
            for kind in ["original", "reversal", "paraphrase"]
        ]
    for r in dataset["substitutions"]:
        rows += [
            dict(row_id=r["substitution_id"] + ":" + kind, text=r[kind])
            for kind in ["original", "replacement"]
        ]
    return rows


def embed(config, *, recompute=False):
    verify(config)
    source = read(config["source_config"])
    dataset = read(root(config) / "dataset.json")
    texts = text_inventory(dataset)
    results = {}
    for name, spec in source["models"].items():
        folder, hashes = model_files(source, name, allow_download=False)
        stage = root(config) / "embeddings" / name
        if (stage / "manifest.json").exists() and not recompute:
            results[name] = load(config, name)[1]
            continue
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(source["torch_threads"])
        torch.manual_seed(config["seed"])
        torch.use_deterministic_algorithms(True)
        model = SentenceTransformer(
            str(folder.resolve()),
            device=source["device"],
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
        model.eval()
        model.default_prompt_name = None
        print("Local controlled-sentence inference:", name, flush=True)
        e = model.encode(
            [r["text"] for r in texts],
            batch_size=source["embedding_batch_size"],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
            prompt="",
        ).astype(np.float32)
        actual = validate_vectors(e, len(texts), spec["dimension"])
        stage.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            model=spec,
            model_file_hashes=hashes,
            row_ids=[r["row_id"] for r in texts],
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            text_inventory=texts,
            vector_hash=array_once(stage / "vectors.npy", e),
            actual=actual,
            device=source["device"],
            batch_size=source["embedding_batch_size"],
            torch_threads=source["torch_threads"],
            packages={
                p: importlib.metadata.version(p)
                for p in [
                    "torch",
                    "sentence-transformers",
                    "transformers",
                    "huggingface-hub",
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "safetensors",
                ]
            },
            pooling=model[1].get_config_dict(),
            normalization="L2, float32; feature sentence alone, empty prompt",
            paid_api_calls=0,
            utility_labels_accessed=False,
        )
        freeze(stage / "manifest.json", manifest)
        results[name] = manifest
    return results


def load(config, name):
    verify(config, prior=False)
    source = read(config["source_config"])
    stage = root(config) / "embeddings" / name
    manifest = read(stage / "manifest.json")
    texts = text_inventory(read(root(config) / "dataset.json"))
    _, hashes = model_files(source, name, allow_download=False)
    if (
        manifest["preflight_hash"] != file_hash(root(config) / "preflight_seal.json")
        or manifest["row_ids"] != [r["row_id"] for r in texts]
        or manifest["text_inventory"] != texts
        or manifest["model"] != source["models"][name]
        or manifest["model_file_hashes"] != hashes
    ):
        raise ValueError("Pinned diagnostic embedding identity/order changed")
    if file_hash(stage / "vectors.npy") != manifest["vector_hash"]:
        raise ValueError("Diagnostic vectors changed")
    e = np.load(stage / "vectors.npy", allow_pickle=False)
    validate_vectors(e, len(texts), source["models"][name]["dimension"])
    return {r["row_id"]: e[i] for i, r in enumerate(texts)}, manifest
