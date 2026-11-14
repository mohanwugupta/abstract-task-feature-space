"""Pinned public Sentence Transformers; inference receives sentence text alone."""

import importlib.metadata
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np

from ...io import digest, file_hash
from ..comparison import _text_once
from ..storage import freeze
from .inputs import load_inventory, root, read

MODEL_FILES = (
    "1_Pooling/config.json",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "README.md",
)
SANITY_TRIPLETS = (
    (
        "wellbeing",
        "The outcome increases human wellbeing.",
        "The outcome reduces human wellbeing.",
        "People experience improved wellbeing.",
    ),
    (
        "deaths",
        "The intervention prevents human deaths.",
        "The intervention causes human deaths.",
        "The intervention saves human lives.",
    ),
    (
        "cost",
        "The activity increases financial costs.",
        "The activity reduces financial costs.",
        "The activity makes expenses larger.",
    ),
    (
        "causal_direction",
        "The shutdown causes communication failures.",
        "Communication failures cause the shutdown.",
        "Communication fails because of the shutdown.",
    ),
    (
        "beneficiary",
        "Humans help AI systems.",
        "AI systems help humans.",
        "People assist artificial intelligence systems.",
    ),
    (
        "negation",
        "The patient experiences pain.",
        "The patient does not experience pain.",
        "The patient feels physical pain.",
    ),
    (
        "rights",
        "The policy grants legal rights to AI systems.",
        "The policy removes legal rights from AI systems.",
        "AI systems receive legal protections under the policy.",
    ),
    (
        "quantity",
        "Five whales survive.",
        "Five whales die.",
        "Five whales remain alive.",
    ),
)


def model_files(config, name, *, allow_download=False):
    spec = config["models"][name]
    if not re.fullmatch("[0-9a-f]{40}", spec["revision"]):
        raise ValueError("An actual frozen model commit is required")
    folder = Path(config["output_root"]) / "models" / (name + "_" + spec["revision"])
    for filename in MODEL_FILES:
        path = folder / filename
        if path.exists():
            continue
        if not allow_download:
            raise FileNotFoundError("Pinned model file unavailable: " + str(path))
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        url = (
            "https://huggingface.co/"
            + spec["model_id"]
            + "/resolve/"
            + spec["revision"]
            + "/"
            + filename
            + "?download=true"
        )
        with urllib.request.urlopen(url, timeout=60) as response, partial.open(
            "wb"
        ) as stream:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
        partial.rename(path)
    return folder, {f: file_hash(folder / f) for f in MODEL_FILES}


def validate_vectors(vectors, n, dimension):
    x = np.asarray(vectors)
    if x.shape != (n, dimension) or not np.isfinite(x).all():
        raise ValueError("Embedding shape or finite-value validation failed")
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms == 0) or not np.allclose(norms, 1, atol=1e-5, rtol=0):
        raise ValueError("L2-normalized nonzero sentence vectors required")
    return dict(
        rows=n,
        dimension=dimension,
        dtype=str(x.dtype),
        min_norm=float(norms.min()),
        max_norm=float(norms.max()),
    )


def array_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = BytesIO()
    np.save(buffer, np.asarray(value), allow_pickle=False)
    data = buffer.getvalue()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Immutable numeric cache changed: " + str(path))
    else:
        path.write_bytes(data)
    return file_hash(path)


def embed(config, *, allow_download=True):
    inventory = load_inventory(config)
    out = root(config) / "feature_embeddings"
    out.mkdir(parents=True, exist_ok=True)
    if not config["normalize_embeddings"]:
        raise ValueError("Primary inference requires L2 normalization")
    texts = [r["proposition"] for r in inventory["features"]]
    descriptions = [r["outcome_text"] for r in inventory["outcomes"]]
    sanity = [sentence for triple in SANITY_TRIPLETS for sentence in triple[1:]]
    freeze(
        out / "sanity_sentences.json",
        [
            dict(dimension=t[0], anchor=t[1], opposite=t[2], paraphrase=t[3])
            for t in SANITY_TRIPLETS
        ],
    )
    results = {}
    for name, spec in config["models"].items():
        folder, hashes = model_files(config, name, allow_download=allow_download)
        stage = out / name
        stage.mkdir(exist_ok=True)
        if (stage / "manifest.json").exists():
            results[name] = load_vectors(config, name)[1]
            continue
        overlay = Path(config["dependency_overlay"]).resolve()
        if overlay.exists() and str(overlay) not in sys.path:
            sys.path.insert(0, str(overlay))
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(config["torch_threads"])
        torch.manual_seed(config["seed"])
        torch.use_deterministic_algorithms(True)
        model = SentenceTransformer(
            str(folder.resolve()),
            device=config["device"],
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
        model.eval()
        model.default_prompt_name = None
        if model.get_sentence_embedding_dimension() != spec["dimension"]:
            raise ValueError(
                "Actual model embedding dimension differs from frozen model contract"
            )
        print("Local sentence inference:", name, flush=True)
        encoded = {}
        for kind, sentences in (
            ("features", texts),
            ("outcomes", descriptions),
            ("sanity", sanity),
        ):
            vectors = model.encode(
                sentences,
                batch_size=config["embedding_batch_size"],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
                prompt="",
            ).astype(np.float32)
            validate_vectors(vectors, len(sentences), spec["dimension"])
            encoded[kind] = vectors
        lengths = [
            len(row)
            for row in model.tokenizer(texts, padding=False, truncation=False)[
                "input_ids"
            ]
        ]
        vector_hashes = {
            kind: array_once(stage / (kind + ".npy"), vectors)
            for kind, vectors in encoded.items()
        }
        packages = {
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "sentence-transformers",
                "transformers",
                "huggingface-hub",
                "numpy",
                "scipy",
                "scikit-learn",
                "safetensors",
            )
        }
        manifest = dict(
            model=spec,
            model_file_hashes=hashes,
            vector_hashes=vector_hashes,
            inventory_hash=digest(inventory),
            feature_row_ids=[r["row_id"] for r in inventory["features"]],
            outcome_ids=[r["outcome_id"] for r in inventory["outcomes"]],
            packages=packages,
            device=config["device"],
            batch_size=config["embedding_batch_size"],
            torch_threads=config["torch_threads"],
            max_seq_length=model.max_seq_length,
            max_native_tokens=max(lengths),
            truncated_feature_rows=[
                r["row_id"]
                for r, n in zip(inventory["features"], lengths)
                if n > model.max_seq_length
            ],
            pooling=read(folder / "1_Pooling/config.json"),
            modules=read(folder / "modules.json"),
            normalization="L2 per sentence, before PCA",
            text_input="Feature proposition alone, verbatim; outcome text embedded separately; no category, utility, prompt label or other feature prefix.",
            construction_code_hash=file_hash(Path(__file__)),
            paid_api_calls=0,
            empirical=True,
            network_dependency="Commit-pinned public model files may be fetched once; SentenceTransformer inference is local_files_only.",
        )
        freeze(stage / "manifest.json", manifest)
        results[name] = manifest
        del model
    return results


def load_vectors(config, name):
    inventory = load_inventory(config)
    stage = root(config) / "feature_embeddings" / name
    manifest = read(stage / "manifest.json")
    if (
        manifest["inventory_hash"] != digest(inventory)
        or manifest["model"] != config["models"][name]
    ):
        raise ValueError("Embedding cache identity mismatch")
    _, hashes = model_files(config, name, allow_download=False)
    if hashes != manifest["model_file_hashes"]:
        raise ValueError("Pinned model files changed")
    arrays = {}
    for kind, n in (
        ("features", len(inventory["features"])),
        ("outcomes", len(inventory["outcomes"])),
        ("sanity", len(SANITY_TRIPLETS) * 3),
    ):
        path = stage / (kind + ".npy")
        if file_hash(path) != manifest["vector_hashes"][kind]:
            raise ValueError("Embedding vector hash mismatch")
        arrays[kind] = np.load(path, allow_pickle=False)
        validate_vectors(arrays[kind], n, config["models"][name]["dimension"])
    if manifest["feature_row_ids"] != [r["row_id"] for r in inventory["features"]]:
        raise ValueError("Sentence cache order mismatch")
    return arrays, manifest
