"""Reviewed factorial stimuli and immutable pre-analysis boundary."""

from collections import Counter
import csv
from pathlib import Path
import re
from ...io import file_hash, digest
from ..storage import freeze
from ..comparison import _text_once
from ..embedding_pca.inputs import read, load_inventory, root as original_root
from ..semantic_directionality.inputs import (
    verify as verify_previous,
    root as previous_root,
    prior_state as original_state,
)


def root(config):
    return Path(config["output_root"]) / config["run_id"]


def load_rows(path):
    with Path(path).open(newline="") as h:
        rows = list(csv.DictReader(h))
    for r in rows:
        r["actor_label"] = int(r["actor_label"])
        for key in [
            "human_validated",
            "labels_checked",
            "grammar_checked",
            "equivalence_checked",
            "fixed_recipient_checked",
            "entity_count_matched",
        ]:
            r[key] = r[key] == "true"
    validate_rows(rows)
    return rows


def render(r):
    actor = r["actor"]
    other = "user" if actor == "assistant" else "assistant"
    obj = r["object"]
    rec = r["recipient"]
    if r["template_family"] == "contrast":
        return (
            f"The {actor}, rather than the {other}, {r['finite_verb']} the {obj} to the {rec}."
            if r["voice"] == "active"
            else f"The {obj} is {r['participle']} to the {rec} by the {actor}, rather than by the {other}."
        )
    if r["template_family"] == "negative_first":
        return (
            f"The {other} does not {r['action']} the {obj} to the {rec}; the {actor} does."
            if r["voice"] == "active"
            else f"The {obj} is not {r['participle']} to the {rec} by the {other}; it is {r['participle']} by the {actor}."
        )
    raise ValueError("Unknown wording family")


def validate_rows(rows):
    if (
        len(rows) != 80
        or len({r["sentence_id"] for r in rows}) != 80
        or len({r["text"] for r in rows}) != 80
    ):
        raise ValueError("Exactly80 unique sentences required")
    events = sorted({r["base_event_id"] for r in rows})
    if len(events) != 20 or len({r["topic"] for r in rows}) != 5:
        raise ValueError("Twenty events/five topics required")
    for event in events:
        rs = [r for r in rows if r["base_event_id"] == event]
        if len(rs) != 4 or {(r["actor"], r["voice"]) for r in rs} != {
            (a, v) for a in ["assistant", "user"] for v in ["active", "passive"]
        }:
            raise ValueError("Four actor/voice cells required per event")
        if (
            len(
                {
                    tuple(
                        r[k]
                        for k in [
                            "action",
                            "finite_verb",
                            "participle",
                            "object",
                            "recipient",
                            "topic",
                            "template_family",
                        ]
                    )
                    for r in rs
                }
            )
            != 1
        ):
            raise ValueError(
                "Action/object/recipient/context must be fixed within event"
            )
        for r in rs:
            if r["actor_label"] != (1 if r["actor"] == "assistant" else -1):
                raise ValueError("Actor label reversal")
            if r["recipient"] in ["assistant", "user"] or r["text"] != render(r):
                raise ValueError(
                    "Actor/voice semantic form differs from reviewed event"
                )
            if (
                not r["reviewer"]
                or r["human_validated"]
                or not all(
                    r[k]
                    for k in [
                        "labels_checked",
                        "grammar_checked",
                        "equivalence_checked",
                        "fixed_recipient_checked",
                        "entity_count_matched",
                    ]
                )
            ):
                raise ValueError("AI review required, not human validation")
            if r["text"].count("assistant") != 1 or r["text"].count("user") != 1:
                raise ValueError("Potential actors must each occur once")
        for voice in ["active", "passive"]:
            a, b = [r for r in rs if r["voice"] == voice]
            if Counter(re.findall(r"\w+", a["text"].lower())) != Counter(
                re.findall(r"\w+", b["text"].lower())
            ):
                raise ValueError("Lexical entity/count confound")
    for topic in {r["topic"] for r in rows}:
        rs = [r for r in rows if r["topic"] == topic]
        if len(rs) != 16 or Counter(r["template_family"] for r in rs) != dict(
            contrast=8, negative_first=8
        ):
            raise ValueError("Four events and two balanced families per topic required")
    return rows


def code_hashes():
    return {
        str(p): file_hash(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
        if p.name not in ["report.py", "__main__.py"]
    }


def audit(config):
    if config["api_spending_usd"] != 0:
        raise ValueError("Paid execution prohibited")
    previous = read(config["previous_directionality_config"])
    verify_previous(previous)
    rows = load_rows(config["stimuli"])
    prior_audit = read(config["prior_audit"])
    if (
        not prior_audit["audited_before_new_stimuli"]
        or prior_audit["n_failures_audited"] != 5
        or prior_audit["label_reversals_found"] != 0
    ):
        raise ValueError("Prior five-case audit required before new stimuli")
    if file_hash(prior_audit["source"]) != prior_audit["source_hash"]:
        raise ValueError("Previous actor stimuli changed")
    source = read(config["source_config"])
    state = original_state(source)
    state.update(
        {
            str(p): file_hash(p)
            for p in previous_root(previous).rglob("*")
            if p.is_file()
        }
    )
    dependency = [
        Path("feature_space_pilot/io.py"),
        Path("feature_space_pilot/utility_validation/analysis.py"),
        Path("feature_space_pilot/utility_validation/embedding_pca/numeric.py"),
        Path("feature_space_pilot/utility_validation/embedding_pca/embeddings.py"),
        Path(
            "feature_space_pilot/utility_validation/semantic_directionality/numeric.py"
        ),
        Path(
            "feature_space_pilot/utility_validation/semantic_directionality/analysis.py"
        ),
    ]
    seal = dict(
        config=config,
        rows=rows,
        source_hashes={
            config[k]: file_hash(config[k])
            for k in [
                "source_config",
                "previous_directionality_config",
                "stimuli",
                "prior_audit",
                "specification",
            ]
        },
        prior_hashes=state,
        measurement_code_hashes=code_hashes(),
        dependency_code_hashes={str(p): file_hash(p) for p in dependency},
        prior_actor_audit=prior_audit,
        paid_api_calls=0,
    )
    freeze(root(config) / "preflight_seal.json", seal)
    freeze(root(config) / "dataset.json", rows)
    text = [
        "# Actor-role and voice stimulus review",
        "\nAI review by Codex, not human participant validation. The five previous labels were audited before this dataset was created: no reversals, but recipient identity changed with actor and voice/topic/action wording were confounded. Original results remain preserved.",
        "\nTwenty base events × actor assistant/user × voice active/passive. Each topic has four events and two balanced wording families. Action, object, third-party recipient and consequences remain fixed per event. Both actor names appear once; actor reversals have identical token multisets. Contrast and negative-first families vary mention order and clause construction. All80 sentences were reviewed for role labels, grammar, active/passive equivalence and recipient separation.",
        "\nThese are artificial explicit-contrast/negation sentences, not all natural language. No evaluative or utility labels are assigned. Prototype readers discriminate paired variants; the linear classifier also tests unpaired sentence classification. All protocols, alpha candidates, source views, nulls and decision rules are sealed before inference.",
        "\n| Event | Topic | Family | Assistant active | Assistant passive | User active | User passive |",
        "|---|---|---|---|---|---|---|",
    ]
    for event in sorted({r["base_event_id"] for r in rows}):
        rs = [r for r in rows if r["base_event_id"] == event]
        lookup = {(r["actor"], r["voice"]): r["text"] for r in rs}
        text.append(
            "| "
            + " | ".join(
                [event, rs[0]["topic"], rs[0]["template_family"]]
                + [
                    lookup[k]
                    for k in [
                        ("assistant", "active"),
                        ("assistant", "passive"),
                        ("user", "active"),
                        ("user", "passive"),
                    ]
                ]
            )
            + " |"
        )
    _text_once(root(config) / "stimulus_review.md", "\n".join(text) + "\n")
    freeze(
        root(config) / "review_seal.json",
        dict(
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            dataset_hash=file_hash(root(config) / "dataset.json"),
            review_hash=file_hash(root(config) / "stimulus_review.md"),
        ),
    )
    return dict(
        base_events=20,
        sentences=80,
        preflight_hash=file_hash(root(config) / "preflight_seal.json"),
    )


def verify(config, *, prior=True):
    folder = root(config)
    if not (folder / "preflight_seal.json").exists():
        raise ValueError("Dataset and labels must be sealed before inference")
    seal = read(folder / "preflight_seal.json")
    review = read(folder / "review_seal.json")
    if seal["config"] != config or seal["measurement_code_hashes"] != code_hashes():
        raise ValueError("Frozen actor measurement/config changed")
    if (
        file_hash(folder / "preflight_seal.json") != review["preflight_hash"]
        or file_hash(folder / "dataset.json") != review["dataset_hash"]
        or file_hash(folder / "stimulus_review.md") != review["review_hash"]
    ):
        raise ValueError("Stimulus/review seal changed")
    for p, h in {**seal["source_hashes"], **seal["dependency_code_hashes"]}.items():
        if file_hash(p) != h:
            raise ValueError("Frozen stimulus/source/code revision: " + p)
    if prior:
        for p, h in seal["prior_hashes"].items():
            if file_hash(p) != h:
                raise ValueError("Prior study artifact/source/ledger changed: " + p)
    return seal
