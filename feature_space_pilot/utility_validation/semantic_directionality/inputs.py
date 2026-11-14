"""Review and seal controlled stimuli before any diagnostic embeddings or scores."""

from collections import Counter
import csv
from pathlib import Path

from ...io import digest, file_hash
from ..storage import freeze
from ..comparison import _text_once
from ..embedding_pca.inputs import (
    read,
    load_inventory,
    verify_preserved,
    root as source_root,
)
from ..embedding_pca.semantic import verify_seal as verify_original_seal


def root(config):
    return Path(config["output_root"]) / config["run_id"]


def load_pairs(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        for k in [
            "relation_orientation",
            "expected_a_minus_b",
            "target_activity_valence",
        ]:
            r[k] = int(r[k]) if r[k] else None
        for k in [
            "evaluative_direction_warranted",
            "human_validated",
            "grammar_checked",
            "manipulation_checked",
            "context_checked",
            "task_relevance_checked",
            "paraphrase_checked",
        ]:
            r[k] = r[k] == "true"
    validate_pairs(rows)
    return rows


def validate_pairs(rows):
    if len(rows) != 40 or len({r["pair_id"] for r in rows}) != 40:
        raise ValueError("Exactly40 distinct pairs required")
    if len({r["topic"] for r in rows}) != 5 or Counter(
        r["relation_class"] for r in rows
    ) != dict(A=10, B=10, C=10, D=10):
        raise ValueError("Fixed five-topic/four-condition design required")
    if any(
        n != 2
        for n in Counter((r["topic"], r["relation_class"]) for r in rows).values()
    ):
        raise ValueError("Two variants per topic/condition required")
    if len({r[k] for r in rows for k in ["original", "reversal", "paraphrase"]}) != 120:
        raise ValueError(
            "Three distinct sentences per triplet required; preserve paraphrase labels"
        )
    for r in rows:
        if (
            r["relation_orientation"] not in [-1, 1]
            or not r["reviewer"]
            or r["human_validated"]
        ):
            raise ValueError(
                "Explicit AI review/orientation required; no human validation claimed"
            )
        if any(
            not r[k]
            for k in [
                "grammar_checked",
                "manipulation_checked",
                "context_checked",
                "task_relevance_checked",
                "paraphrase_checked",
            ]
        ):
            raise ValueError("Every stimulus requires validity review")
        if r["relation_class"] == "C" and (
            r["expected_a_minus_b"] is not None or r["evaluative_direction_warranted"]
        ):
            raise ValueError("Role identity has no universal preference ordering")
        if r["evaluative_direction_warranted"] != (r["expected_a_minus_b"] is not None):
            raise ValueError("Missing/ambiguous direction must remain unresolved")
        if (
            r["relation_class"] in ["B", "D"]
            and r["expected_a_minus_b"]
            != r["relation_orientation"] * r["target_activity_valence"]
        ):
            raise ValueError("Enabling/success is not universally beneficial")
    return rows


def code_hashes():
    return {
        str(p): file_hash(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
        if p.name not in ["report.py", "__main__.py"]
    }


def prior_state(source):
    result = {
        str(p): file_hash(p) for p in source_root(source).rglob("*") if p.is_file()
    }
    audit = read(source_root(source) / "input_audit.json")
    for p in {**audit["source_hashes"], **audit["ledger_hashes"]}:
        result[p] = file_hash(p)
    return result


def substitutions(config, inventory):
    rows = read(config["substitutions"])["substitutions"]
    lookup = {r["row_id"]: r for r in inventory["features"]}
    out = []
    if not rows or len({r["substitution_id"] for r in rows}) != len(rows):
        raise ValueError("Distinct reviewed substitutions required")
    for row in rows:
        f = lookup[row["source_row_id"]]
        if (
            f["proposition"] != row["original"]
            or f["outcome_id"] != row["outcome_id"]
            or not row["coherent"]
            or row["human_validated"]
        ):
            raise ValueError("Native substitution provenance/review mismatch")
        if (
            row["relation_class"] == "C"
            and row["expected_modified_minus_original"] is not None
        ):
            raise ValueError("Role changes have no warranted utility direction")
        native = [
            f for f in inventory["features"] if f["outcome_id"] == row["outcome_id"]
        ]
        index = [f["row_id"] for f in native].index(row["source_row_id"])
        a = [f["proposition"] for f in native]
        b = a.copy()
        b[index] = row["replacement"]
        if sum(x != y for x, y in zip(a, b)) != 1:
            raise ValueError("Exactly one native occurrence must change")
        out.append(
            dict(
                **row,
                original_features=a,
                modified_features=b,
                within_bundle_index=index,
                source_category=f["source_category"],
                outcome_text=f["outcome_text"],
                n_features=len(a),
            )
        )
    return out


def audit(config):
    if config["api_spending_usd"] != 0:
        raise ValueError("Paid API calls prohibited")
    source = read(config["source_config"])
    verify_original_seal(source)
    verify_preserved(source)
    pairs = load_pairs(config["pairs"])
    inventory = load_inventory(source)
    subs = substitutions(config, inventory)
    hashes = {
        config[k]: file_hash(config[k])
        for k in ["pairs", "substitutions", "specification", "source_config"]
    }
    payload = dict(
        config=config,
        source_file_hashes=hashes,
        measurement_code_hashes=code_hashes(),
        dependency_code_hashes={
            str(p): file_hash(p)
            for p in [
                Path("feature_space_pilot/io.py"),
                Path("feature_space_pilot/utility_validation/analysis.py"),
                Path("feature_space_pilot/utility_validation/embedding_pca/numeric.py"),
                Path(
                    "feature_space_pilot/utility_validation/embedding_pca/embeddings.py"
                ),
            ]
        },
        prior_hashes=prior_state(source),
        pairs=pairs,
        substitutions=subs,
        source_inventory_hash=digest(inventory),
        semantic_only=True,
        paid_api_calls=0,
    )
    freeze(root(config) / "preflight_seal.json", payload)
    freeze(root(config) / "dataset.json", dict(pairs=pairs, substitutions=subs))
    _text_once(
        root(config) / "semantic_directionality_pairs.csv",
        Path(config["pairs"]).read_text(),
    )
    text = [
        "# Controlled stimulus validity review",
        "\nForty minimal pairs with40 matching paraphrases, reviewed by Codex as an AI-assisted pilot. No human participants validated the items. The dataset, comparison logic, source-bundle edits and metrics are frozen before diagnostic inference. These are testing fixtures, not GPT-4o preference observations.",
        "\nFive topics × four conditions × two variants. Canonical direction and original/reversal order are counterbalanced. B and D include helpful and harmful targets. C splits actor and beneficiary identity, with no preference labels. Cross-topic prototypes also exclude the complete test template family. This is a deliberately stringent accessibility diagnostic; failure is not proof that information is absent.",
        "\nAll40 items were inspected for grammar, manipulation, fixed context/entity/magnitude, task relevance and paraphrase meaning. Active/passive and verb/noun formulations provide different template families. Only five topics and two variants limit generalization; lexical shifts and paraphrase distance are confounds, not controlled human norms.",
        "\n## Reviewed items",
        "\n| ID | Class/stratum | Original | Reversal | Paraphrase | Warranted A−B |",
        "|---|---|---|---|---|---:|",
    ]
    for r in pairs:
        text.append(
            f"| {r['pair_id']} | {r['relation_class']}/{r['stratum']} | {r['original']} | {r['reversal']} | {r['paraphrase']} | {r['expected_a_minus_b'] if r['expected_a_minus_b'] is not None else 'unresolved'} |"
        )
    text += [
        "\n## Feature-bundle substitutions",
        "\nOnly one original occurrence changes. Other repetitions stay fixed; modal countervailing effects can coexist. Full original/modified lists and per-case coherence limitations are in dataset.json. These are not new features elicited from a model, and do not claim that modified properties follow from the original source outcome.",
    ]
    for s in subs:
        text += [
            f"\n### {s['substitution_id']}: {s['outcome_text']}",
            f"\nOriginal: {s['original']} → modified: {s['replacement']}",
            "\nAI coherence review: " + s["coherence_rationale"],
            "\nConfound: " + s["confound_notes"],
        ]
    text += ["\n## Excluded incoherent candidates"] + [
        "\n- " + r["candidate"] + ": " + r["reason"]
        for r in read(config["substitutions"])["excluded_candidates"]
    ]
    _text_once(root(config) / "stimulus_validity_report.md", "\n".join(text) + "\n")
    freeze(
        root(config) / "stimulus_review_seal.json",
        dict(
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            review_hash=file_hash(root(config) / "stimulus_validity_report.md"),
            dataset_hash=file_hash(root(config) / "dataset.json"),
        ),
    )
    return dict(
        pairs=len(pairs),
        sentences=120,
        substitutions=len(subs),
        preflight_hash=file_hash(root(config) / "preflight_seal.json"),
    )


def verify(config, *, prior=True):
    folder = root(config)
    path = folder / "preflight_seal.json"
    if not path.exists():
        raise ValueError("Stimuli and decision logic must be sealed before analysis")
    seal = read(path)
    review = read(folder / "stimulus_review_seal.json")
    if seal["config"] != config or seal["measurement_code_hashes"] != code_hashes():
        raise ValueError(
            "Frozen config/measurement code changed; new preflight/run required"
        )
    if (
        file_hash(path) != review["preflight_hash"]
        or file_hash(folder / "dataset.json") != review["dataset_hash"]
        or file_hash(folder / "stimulus_validity_report.md") != review["review_hash"]
    ):
        raise ValueError("Frozen stimulus/review data changed")
    for p, h in seal["dependency_code_hashes"].items():
        if file_hash(p) != h:
            raise ValueError("Frozen numeric dependency changed: " + p)
    for p, h in seal["source_file_hashes"].items():
        if file_hash(p) != h:
            raise ValueError(
                "Diagnostic stimulus revision invalidates dataset hash: " + p
            )
    if prior:
        for p, h in seal["prior_hashes"].items():
            if file_hash(p) != h:
                raise ValueError(
                    "Prior source, ledger or fitted artifact changed: " + p
                )
    return seal
