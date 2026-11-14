"""Pinned local-only sentence inference for the frozen factorial dataset."""

import importlib.metadata
from pathlib import Path
import numpy as np
from ...io import file_hash
from ..storage import freeze
from ..embedding_pca.inputs import read, root as source_root
from ..embedding_pca.embeddings import model_files, validate_vectors, array_once
from .inputs import root, verify


def embed(config, *, recompute=False):
    verify(config)
    source = read(config["source_config"])
    rows = read(root(config) / "dataset.json")
    results = {}
    for name, spec in source["models"].items():
        folder, hashes = model_files(source, name, allow_download=False)
        original = read(
            source_root(source) / "feature_embeddings" / name / "manifest.json"
        )
        if hashes != original["model_file_hashes"] or spec != original["model"]:
            raise ValueError("Original pinned model files/settings differ")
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
        lengths = [
            len(x)
            for x in model.tokenizer(
                [r["text"] for r in rows], padding=False, truncation=False
            )["input_ids"]
        ]
        if max(lengths) > model.max_seq_length:
            raise ValueError("A controlled sentence would be truncated")
        print("Local actor-role inference:", name, flush=True)
        e = model.encode(
            [r["text"] for r in rows],
            batch_size=source["embedding_batch_size"],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            prompt="",
        ).astype(np.float32)
        actual = validate_vectors(e, len(rows), spec["dimension"])
        stage.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            model=spec,
            model_file_hashes=hashes,
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            row_ids=[r["sentence_id"] for r in rows],
            texts=[r["text"] for r in rows],
            vector_hash=array_once(stage / "vectors.npy", e),
            actual=actual,
            pooling=model[1].get_config_dict(),
            normalization="float32 L2, original sentence only, empty prefix",
            max_tokens=max(lengths),
            truncated_rows=0,
            batch_size=source["embedding_batch_size"],
            torch_threads=source["torch_threads"],
            device=source["device"],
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
            paid_api_calls=0,
        )
        freeze(stage / "manifest.json", manifest)
        results[name] = manifest
    return results


def load(config, name):
    verify(config, prior=False)
    source = read(config["source_config"])
    rows = read(root(config) / "dataset.json")
    stage = root(config) / "embeddings" / name
    m = read(stage / "manifest.json")
    _, hashes = model_files(source, name, allow_download=False)
    if (
        m["model"] != source["models"][name]
        or m["model_file_hashes"] != hashes
        or m["row_ids"] != [r["sentence_id"] for r in rows]
        or m["texts"] != [r["text"] for r in rows]
        or m["preflight_hash"] != file_hash(root(config) / "preflight_seal.json")
        or m["vector_hash"] != file_hash(stage / "vectors.npy")
    ):
        raise ValueError("Actor embeddings/row/model identity changed")
    x = np.load(stage / "vectors.npy", allow_pickle=False)
    validate_vectors(x, len(rows), source["models"][name]["dimension"])
    return np.asarray(x, float), m
