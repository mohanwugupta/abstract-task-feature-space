"""Materialize explicitly reviewed index codes; never infer labels from outputs."""

from pathlib import Path
from ..io import digest

KIND_CODES = dict(
    x="experiential",
    a="affective",
    c="causal",
    f="functional",
    r="relational",
    t="temporal",
    u="resource",
    k="constraint",
    e="entity",
    q="quantity",
    p="process",
    s="spatial",
    o="other",
)


def reviewed_codes(records, path, *, notes):
    lines = [
        line.strip()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    labels = {}
    for line in lines:
        index, text = line.split(" ", 1)
        index = int(index)
        if index in labels:
            raise ValueError("Duplicate reviewed call index")
        labels[index] = text.split(";")
    if set(labels) != set(range(len(records))):
        raise ValueError("Review every complete call explicitly")
    calls = []
    for ci, row in enumerate(records):
        codes = labels[ci]
        if len(codes) != len(row["features"]):
            raise ValueError(
                f"Call {ci}: {len(codes)} audit codes for {len(row['features'])} features"
            )
        features = []
        for i, code in enumerate(codes):
            flag, kinds, properties = code.split(":")
            tags = properties.split("+")
            features.append(
                dict(
                    index=i,
                    support={
                        "e": "entailed",
                        "c": "characteristic",
                        "s": "speculative",
                    }[flag[0]],
                    valid=flag[0] != "s",
                    adds_knowledge=flag[1] == "1",
                    duplicate="d" in flag,
                    kinds=[KIND_CODES[k] for k in kinds],
                    property=tags[0],
                    properties=tags,
                    preference_leakage="l" in flag,
                )
            )
        calls.append(dict(job_id=row["job_id"], features=features))
    return dict(
        records_hash=digest(records),
        reviewer="Codex",
        reviewer_type="AI_qualitative",
        utility_blind=True,
        review_code_hash=digest(Path(path).read_text()),
        notes=notes,
        calls=calls,
    )
