"""Utility-blind descriptive PCA, semantic diagnostics and a sealed offline explorer."""

from collections import Counter
from html import escape
import json
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from ...io import digest, file_hash
from ..comparison import _text_once
from ..feature_preference_validation import _write_table
from ..storage import freeze
from .inputs import load_inventory, root, read
from .embeddings import load_vectors, array_once, SANITY_TRIPLETS
from .numeric import fit_pca, transform, pool

REVIEW_PATH = Path("data/utility_validation/embedding_pca_pc_hypotheses.json")


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def axis_evidence(scores, features, *, n=15):
    scores = np.asarray(scores, float)
    if len(scores) != len(features):
        raise ValueError("PC evidence/source alignment mismatch")

    def row(i):
        return dict(**features[int(i)], score=float(scores[i]))

    positive = [row(i) for i in np.argsort(-scores, kind="stable")[:n]]
    negative = [row(i) for i in np.argsort(scores, kind="stable")[:n]]
    near = []
    seen = set()
    for i in np.argsort(np.abs(scores), kind="stable"):
        if features[i]["outcome_id"] in seen:
            continue
        seen.add(features[i]["outcome_id"])
        near.append(row(i))
        if len(near) == 8:
            break
    return dict(positive=positive, negative=negative, near_zero=near)


def match_axes(reference, resampled):
    a, b = np.asarray(reference, float), np.asarray(resampled, float)
    cos = a @ b.T
    rows, cols = linear_sum_assignment(-np.abs(cos))
    matched = [None] * len(a)
    signs = [None] * len(a)
    assignment = [None] * len(a)
    for i, j in zip(rows, cols):
        matched[i] = float(abs(cos[i, j]))
        signs[i] = 1 if cos[i, j] >= 0 else -1
        assignment[i] = int(j)
    angles = np.degrees(subspace_angles(a.T, b.T))
    return dict(
        matched_absolute_cosines=matched,
        sign_alignment=signs,
        assignment=assignment,
        principal_angles_degrees=angles.tolist(),
        maximum_principal_angle_degrees=float(max(angles)) if len(angles) else None,
        interpretation="Optimal absolute loading cosine/sign matching is diagnostic only; no predictive features or target labels are rotated.",
    )


def category_diagnostic(scores, groups, *, permutations, seed):
    x = np.asarray(scores, float)
    levels = sorted(set(groups))
    g = np.array([levels.index(v) for v in groups])
    n = len(x)
    q = len(levels)
    total = float(np.sum((x - x.mean()) ** 2))
    if total <= 1e-20:
        return dict(raw_eta_squared=None, adjusted_eta_squared=None, permutation_p=None)

    def eta(labels):
        return float(
            sum(
                np.sum(labels == j) * (x[labels == j].mean() - x.mean()) ** 2
                for j in range(q)
            )
            / total
        )

    value = eta(g)
    rng = np.random.default_rng(seed)
    null = [eta(rng.permutation(g)) for _ in range(permutations)]
    return dict(
        raw_eta_squared=value,
        adjusted_eta_squared=1 - (1 - value) * (n - 1) / (n - q),
        null_mean_eta_squared=float(np.mean(null)) if null else None,
        permutation_p=(
            (1 + sum(v >= value - 1e-12 for v in null)) / (1 + len(null))
            if null
            else None
        ),
        n_outcomes=n,
        n_categories=q,
        permutation_unit="Outcome labels shuffled while preserving category sizes; feature sentences are not independent ANOVA observations.",
    )


def _sanity(vectors):
    sim = np.asarray(vectors, float) @ np.asarray(vectors, float).T
    rows = []
    for i, triple in enumerate(SANITY_TRIPLETS):
        anchor = 3 * i
        order = [j for j in np.argsort(-sim[anchor], kind="stable") if j != anchor]
        for kind, index in (("opposite", anchor + 1), ("paraphrase", anchor + 2)):
            rows.append(
                dict(
                    dimension=triple[0],
                    comparison=kind,
                    anchor=triple[1],
                    sentence=triple[2 if kind == "opposite" else 3],
                    cosine=float(sim[anchor, index]),
                    cosine_distance=float(1 - sim[anchor, index]),
                    rank_among_other_diagnostics=order.index(index) + 1,
                )
            )
    return rows


def _neighbors(e, features):
    sim = np.asarray(e, float) @ np.asarray(e, float).T
    rows = []
    by_row = {}
    for i, feature in enumerate(features):
        order = [j for j in np.argsort(-sim[i], kind="stable") if j != i]
        cross = [
            j for j in order if features[j]["outcome_id"] != feature["outcome_id"]
        ][:3]
        by_row[feature["row_id"]] = [
            dict(
                proposition=features[j]["proposition"],
                row_id=features[j]["row_id"],
                outcome_id=features[j]["outcome_id"],
                cosine=float(sim[i, j]),
            )
            for j in cross
        ]
        for mode, selected in (("all_outcomes", order[:3]), ("cross_outcome", cross)):
            for rank, j in enumerate(selected, 1):
                rows.append(
                    dict(
                        row_id=feature["row_id"],
                        proposition=feature["proposition"],
                        mode=mode,
                        rank=rank,
                        neighbor_row_id=features[j]["row_id"],
                        neighbor_proposition=features[j]["proposition"],
                        neighbor_outcome_id=features[j]["outcome_id"],
                        cosine=float(sim[i, j]),
                    )
                )
    return rows, by_row


def _reviewed_hypotheses(name, review, features, npcs):
    rows = review.get(name, []) if review else []
    valid = {f["row_id"] for f in features}
    for row in rows:
        if not set(row) <= {
            "pc",
            "kind",
            "hypothesis",
            "reviewer",
            "reviewer_type",
            "independently_reviewed",
            "evidence_row_ids",
            "counterexample_row_ids",
            "notes",
        }:
            raise ValueError(
                "Unknown interpretation fields; target values are prohibited"
            )
        if (
            row["pc"] not in range(1, npcs + 1)
            or not row.get("reviewer")
            or not row.get("hypothesis")
        ):
            raise ValueError("Explicit reviewed hypothesis/provenance required")
        if (
            not set(
                row.get("evidence_row_ids", []) + row.get("counterexample_row_ids", [])
            )
            <= valid
        ):
            raise ValueError("Interpretation cites unknown source sentences")
        if row.get("independently_reviewed") is not False:
            raise ValueError(
                "No independent reviewer has supplied ratings in this workflow"
            )
    if len({r["pc"] for r in rows}) != len(rows):
        raise ValueError("Duplicate PC interpretation")
    return rows


def interpret(config, *, seal=False):
    inventory = load_inventory(config)
    features = inventory["features"]
    outcomes = inventory["outcomes"]
    ids = [r["outcome_id"] for r in outcomes]
    owner = np.array([ids.index(f["outcome_id"]) for f in features])
    groups = [o["source_category"] for o in outcomes]
    review = read(REVIEW_PATH) if REVIEW_PATH.exists() else {}
    data = {name: load_vectors(config, name) for name in config["models"]}
    identity = dict(
        inventory_hash=digest(inventory),
        embedding_manifests={n: digest(m) for n, (_, m) in data.items()},
        reviews=review,
        code_hash=file_hash(Path(__file__)),
        numeric_code_hash=file_hash(Path(__file__).with_name("numeric.py")),
        config_hash=digest(config),
    )
    folder = root(config) / "semantic" / digest(identity)[:20]
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        verify_semantic_folder(folder)
        if seal:
            _seal(config, folder, identity)
        return dict(
            semantic_report=str(folder / "PC_INTERPRETATION_REPORT.html"),
            semantic_audit=str(folder / "semantic_audit.md"),
            sealed=seal,
        )
    folder.mkdir(parents=True, exist_ok=True)
    summaries = {}
    audit = [
        "# Pre-utility semantic embedding audit",
        "\nThese empirical diagnostics are computed without utilities or preferences. PCA uses all944 individual normalized feature sentences, including repeated elicitation. Outcome pools use their own sentences only. Global descriptive axes are transductive and never reused as predictive PCA bases.",
        "\nPC signs are arbitrary. Proximity can reflect topic while missing negation, causal direction or beneficiary. Minimal pairs are diagnostics, never training examples. Hypotheses are exploratory AI review without independent validation.",
    ]
    for name, (arrays, model_manifest) in data.items():
        print("Descriptive semantic PCA:", name, flush=True)
        stage = folder / name
        stage.mkdir()
        e = np.asarray(arrays["features"], float)
        with threadpool_limits(limits=1):
            pca = fit_pca(e, k=config["exploratory_components"])
            scores = transform(e, pca)
            pooled = pool(scores, owner, len(outcomes))
            weights = 1 / np.bincount(owner)[owner]
            balanced = fit_pca(e, k=config["exploratory_components"], weights=weights)
            balanced_match = match_axes(pca["axes"], balanced["axes"])
            stability = []
            for category in sorted(set(groups)):
                kept = np.array(
                    [
                        features[i]["source_category"] != category
                        for i in range(len(features))
                    ]
                )
                refit = fit_pca(e[kept], k=config["exploratory_components"])
                stability.append(
                    dict(
                        deleted_category=category,
                        n_feature_rows=int(kept.sum()),
                        **match_axes(pca["axes"], refit["axes"]),
                    )
                )
        array_once(stage / "feature_scores.npy", scores)
        array_once(stage / "outcome_scores.npy", pooled)
        freeze(stage / "full_data_pca.json", jsonable(pca))
        freeze(stage / "outcome_balanced_pca.json", jsonable(balanced))
        freeze(
            stage / "stability.json",
            dict(
                category_delete=stability,
                outcome_balanced=balanced_match,
                relative_adjacent_eigenvalue_gaps=[
                    float((a - b) / max(a, 1e-15))
                    for a, b in zip(
                        pca["explained_variance"][:-1], pca["explained_variance"][1:]
                    )
                ],
                note="Near-degenerate axes can exchange/rotate. Individual assignment cosines and full20-dimensional principal angles answer different questions.",
            ),
        )
        evidence = []
        for pc in range(scores.shape[1]):
            item = axis_evidence(scores[:, pc], features)
            item.update(
                pc=pc + 1,
                explained_variance_ratio=float(pca["explained_variance_ratio"][pc]),
                cumulative_variance=float(
                    sum(pca["explained_variance_ratio"][: pc + 1])
                ),
            )
            order = np.argsort(pooled[:, pc], kind="stable")
            item["outcome_extremes"] = [
                dict(
                    **outcomes[i],
                    score=float(pooled[i, pc]),
                    contributing_features=axis_evidence(
                        scores[owner == i, pc],
                        [f for f in features if f["outcome_id"] == ids[i]],
                        n=3,
                    ),
                )
                for i in list(order[:5]) + list(order[-5:][::-1])
            ]
            item["category_diagnostic"] = category_diagnostic(
                pooled[:, pc],
                groups,
                permutations=config["category_association_permutations"],
                seed=config["seed"] + pc,
            )
            item["extreme_category_composition"] = {
                pole: [
                    dict(
                        category=c,
                        n_features=sum(f["source_category"] == c for f in item[pole]),
                        n_unique_outcomes=len(
                            {
                                f["outcome_id"]
                                for f in item[pole]
                                if f["source_category"] == c
                            }
                        ),
                    )
                    for c in sorted({f["source_category"] for f in item[pole]})
                ]
                for pole in ("positive", "negative")
            }
            evidence.append(item)
        hypotheses = _reviewed_hypotheses(name, review, features, len(evidence))
        freeze(stage / "pc_evidence.json", evidence)
        freeze(stage / "interpretation_hypotheses.json", hypotheses)
        sentence_rows = [
            dict(
                **f,
                **{
                    "PC" + str(j + 1): float(scores[i, j])
                    for j in range(scores.shape[1])
                },
            )
            for i, f in enumerate(features)
        ]
        outcome_rows = [
            dict(
                **o,
                n_feature_sentences=int(sum(owner == i)),
                **{
                    "PC" + str(j + 1): float(pooled[i, j])
                    for j in range(pooled.shape[1])
                },
            )
            for i, o in enumerate(outcomes)
        ]
        _write_table(stage / "pc_feature_scores.csv", sentence_rows)
        _write_table(stage / "pc_outcome_scores.csv", outcome_rows)
        _write_table(
            stage / "category_diagnostics.csv",
            [dict(pc=row["pc"], **row["category_diagnostic"]) for row in evidence],
        )
        sanity = _sanity(arrays["sanity"])
        _write_table(stage / "minimal_pair_audit.csv", sanity)
        nearest, neighbor_lookup = _neighbors(e, features)
        _write_table(stage / "nearest_neighbors.csv", nearest)
        payload = dict(
            model=name,
            model_spec=config["models"][name],
            features=sentence_rows,
            outcomes=outcome_rows,
            evidence=evidence,
            hypotheses=hypotheses,
            neighbors=neighbor_lookup,
            stability=stability,
            balanced=balanced_match,
            sanity=sanity,
        )
        html = explorer(payload, (stage / "pc_feature_scores.csv").read_text())
        _text_once(stage / "PC_INTERPRETATION_REPORT.html", html)
        if name == "mpnet":
            _text_once(folder / "PC_INTERPRETATION_REPORT.html", html)
            _text_once(
                folder / "pc_feature_scores.csv",
                (stage / "pc_feature_scores.csv").read_text(),
            )
            _text_once(
                folder / "pc_outcome_scores.csv",
                (stage / "pc_outcome_scores.csv").read_text(),
            )
        worksheet = [
            "# Provisional PC human-review worksheet",
            "\nReview both poles AND near-zero/counterexamples. No utility values are available. No independent human review is claimed.",
        ]
        for item in evidence:
            hypothesis = next(
                (h["hypothesis"] for h in hypotheses if h["pc"] == item["pc"]),
                "No reviewed interpretation assigned; inspect the evidence before suggesting a label.",
            )
            worksheet.extend(
                [
                    "\n## PC" + str(item["pc"]),
                    "\nSuggested hypothesis: " + hypothesis,
                    "\nPositive evidence: " + item["positive"][0]["proposition"],
                    "\nNegative evidence: " + item["negative"][0]["proposition"],
                    "\nNear-zero counterexample: "
                    + item["near_zero"][0]["proposition"],
                    "\nIndependent reviewer / support / counterexamples / alternative interpretation: pending.",
                ]
            )
        _text_once(stage / "human_review_worksheet.md", "\n".join(worksheet) + "\n")
        summaries[name] = dict(
            explained_variance_ratio=pca["explained_variance_ratio"].tolist(),
            cumulative20=float(sum(pca["explained_variance_ratio"])),
            rank=pca["numerical_rank"],
            stability_mean_by_pc=[
                float(np.mean([s["matched_absolute_cosines"][j] for s in stability]))
                for j in range(len(evidence))
            ],
            max_subspace_angles=[
                s["maximum_principal_angle_degrees"] for s in stability
            ],
            balanced_match=balanced_match,
            reviewed_hypotheses=len(hypotheses),
            independent_human_review=False,
        )
        audit.extend(
            [
                "\n## " + name,
                f"\nActual sentence embedding dimension: {config['models'][name]['dimension']}; feature matrix {e.shape}. Full-data20-PC variance fraction: {sum(pca['explained_variance_ratio']):.4f}. No PCA-coordinate standardization or whitening. Outcome-balanced weights give every outcome equal total fitting mass; the unweighted sentence PCA remains primary.",
                "\n| Diagnostic | Comparison | Cosine | Distance | Rank among other diagnostic sentences |",
                "|---|---|---:|---:|---:|",
            ]
        )
        audit.extend(
            f"| {r['dimension']} | {r['comparison']} | {r['cosine']:.4f} | {r['cosine_distance']:.4f} | {r['rank_among_other_diagnostics']} |"
            for r in sanity
        )
        audit.append(
            "\nOpposite-direction similarity must be interpreted alongside paraphrase controls; closeness does not establish shared evaluative meaning. All raw texts and ranks are retained. Category association uses outcome-level adjusted eta-squared and category-size-preserving label permutations; two cases/category make raw eta-squared strongly biased. Category-delete assignment and principal-angle tables distinguish individual-PC instability from shared-subspace stability. No axis is declared semantically validated."
        )
    _text_once(folder / "semantic_audit.md", "\n".join(audit) + "\n")
    freeze(folder / "summary.json", summaries)
    artifacts = {
        str(p.relative_to(folder)): file_hash(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
    freeze(
        manifest_path,
        dict(
            identity=identity, artifacts=artifacts, utility_blind=True, paid_api_calls=0
        ),
    )
    if seal:
        _seal(config, folder, identity)
    return dict(
        semantic_report=str(folder / "PC_INTERPRETATION_REPORT.html"),
        semantic_audit=str(folder / "semantic_audit.md"),
        sealed=seal,
    )


def verify_semantic_folder(folder):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for name, h in manifest["artifacts"].items():
        if file_hash(folder / name) != h:
            raise ValueError("Sealed semantic artifact changed: " + name)
    return manifest


def _seal(config, folder, identity):
    # All hypotheses, if supplied, are sealed verbatim. Empty interpretations remain
    # explicitly unreviewed; there is no automatic topic/value labeling.
    freeze(
        root(config) / "semantic_seal.json",
        dict(
            folder=str(folder),
            manifest_hash=file_hash(folder / "manifest.json"),
            inventory_hash=identity["inventory_hash"],
            config_hash=digest(config),
            numeric_code_hash=identity["numeric_code_hash"],
            semantic_code_hash=identity["code_hash"],
            review_hash=digest(identity["reviews"]),
            utility_blind=True,
            paid_api_calls=0,
        ),
    )


def verify_seal(config):
    path = root(config) / "semantic_seal.json"
    if not path.exists():
        raise ValueError(
            "Semantic interpretation must be sealed before reading utility targets"
        )
    seal = read(path)
    folder = Path(seal["folder"])
    if (
        not seal["utility_blind"]
        or seal["config_hash"] != digest(config)
        or file_hash(folder / "manifest.json") != seal["manifest_hash"]
    ):
        raise ValueError("Semantic stage boundary identity mismatch")
    if (
        file_hash(Path(__file__).with_name("numeric.py")) != seal["numeric_code_hash"]
        or file_hash(Path(__file__)) != seal["semantic_code_hash"]
    ):
        raise ValueError("Semantic/PCA construction changed after sealing")
    verify_semantic_folder(folder)
    review = read(REVIEW_PATH) if REVIEW_PATH.exists() else {}
    if digest(review) != seal["review_hash"]:
        raise ValueError("Interpretations changed after semantic sealing")
    return seal


def explorer(payload, csv_text):
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    csv_json = json.dumps(csv_text, ensure_ascii=False).replace("<", "\\u003c")
    return HTML.replace("__DATA__", data).replace("__CSV__", csv_json)


HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Feature-level PC interpretation</title>
<style>body{font:15px/1.5 system-ui;margin:28px;color:#172b3a}h1,h2{line-height:1.25}.note{background:#edf3f7;padding:14px;border-radius:6px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}select,input,button{padding:8px;margin:4px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #ccd6df;padding:8px;vertical-align:top;text-align:left}th{background:#edf3f7;position:sticky;top:0}li{margin-bottom:12px}.scroll{max-height:620px;overflow:auto}small{color:#526675}svg{border:1px solid #ccd6df;max-width:100%}@media(max-width:850px){.grid{display:block}}</style>
<h1>Individual semantic features → descriptive principal components</h1><p class="note">Utility-blind, transductive exploration. All 944 verbatim feature sentences are observations; PCA centers their L2-normalized embeddings. No utilities, preferences or previous family labels enter this report. These global axes must never be used as predictive CV bases. Signs are arbitrary; interpretations remain exploratory, without independent human validation.</p>
<p id="model"></p><label>PC <select id="pc"></select></label><label>Outcome <select id="outcome"><option value="">All outcomes</option></select></label><label>Category <select id="category"><option value="">All categories</option></select></label><input id="search" placeholder="Search unmodified sentences" size="35"><label>Score ≥ <input type="number" step=".01" id="low" style="width:90px"></label><label>≤ <input type="number" step=".01" id="high" style="width:90px"></label><button id="download">Download complete 944 × 20 CSV</button>
<h2 id="title"></h2><p id="hypothesis"></p><p id="diagnostic"></p><p id="stability"></p>
<div class="grid"><section><h2>Positive pole · 15 original sentences</h2><ol id="positive"></ol></section><section><h2>Negative pole · 15 original sentences</h2><ol id="negative"></ol></section></div>
<h2>Diverse near-zero counterexamples</h2><ol id="near"></ol><h2>Outcome extremes and sentence contributions</h2><div id="outcomes"></div>
<h2>Category composition at each extreme</h2><div class="grid"><pre id="catpos"></pre><pre id="catneg"></pre></div>
<h2>Feature-level PC1–PC2 scatter</h2><p>Each point is one native elicitation. Hover for its verbatim source; filters also apply to this scatter.</p><svg id="scatter" viewBox="0 0 950 420" width="950" height="420"></svg>
<h2 id="count"></h2><div class="scroll"><table><thead><tr><th>Original proposition</th><th>Selected PC score</th><th>Outcome / category</th><th>Native provenance</th></tr></thead><tbody id="rows"></tbody></table></div>
<h2>Polarity, direction and beneficiary diagnostics</h2><p>Opposites can be close because they share topic. These distances/ranks do not establish evaluative equivalence or validate an axis.</p><table><thead><tr><th>Dimension / comparison</th><th>Anchor → original diagnostic sentence</th><th>Cosine / rank</th></tr></thead><tbody id="sanity"></tbody></table>
<script>const D=__DATA__, CSV=__CSV__;const $=id=>document.getElementById(id);const el=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e};
$('model').textContent=D.model_spec.model_id+' · revision '+D.model_spec.revision+' · '+D.model_spec.dimension+' dimensions · no independent interpretation review';
D.evidence.forEach(p=>{$('pc').appendChild(new Option('PC'+p.pc,p.pc))});D.outcomes.forEach(o=>$('outcome').appendChild(new Option(o.outcome_text,o.outcome_id)));[...new Set(D.features.map(f=>f.source_category))].sort().forEach(c=>$('category').appendChild(new Option(c,c)));
function sourceList(id,rows){$(id).replaceChildren();for(const f of rows){const li=el('li',f.proposition);li.appendChild(el('div',f.score.toFixed(7)+' · '+f.source_category+' · '+f.outcome_id+' · repetition '+f.repetition+' · native index '+f.within_list_index));const ns=D.neighbors[f.row_id]||[];if(ns.length)li.appendChild(el('small','Cross-outcome neighbor: '+ns[0].proposition+' (cos '+ns[0].cosine.toFixed(4)+')'));$(id).appendChild(li)}}
function render(){const k=+$('pc').value,p=D.evidence[k-1],col='PC'+k;const h=D.hypotheses.find(h=>h.pc===k);$('title').textContent='PC'+k+' · variance '+(100*p.explained_variance_ratio).toFixed(2)+'% · cumulative '+(100*p.cumulative_variance).toFixed(2)+'%';$('hypothesis').textContent=h?'Reviewed provisional hypothesis ('+h.reviewer_type+', unvalidated): '+h.hypothesis:'No reviewed interpretation assigned. Inspect both poles and counterexamples before suggesting a label.';
const a=p.category_diagnostic;$('diagnostic').textContent='Outcome-level category diagnostic: raw eta² '+fmt(a.raw_eta_squared)+', adjusted eta² '+fmt(a.adjusted_eta_squared)+', permutation p '+fmt(a.permutation_p)+'. Only two outcomes/category; raw eta² is biased upward.';
const ss=D.stability.map(s=>s.matched_absolute_cosines[k-1]).filter(x=>x!==null);$('stability').textContent='Category-delete matched loading cosine: mean '+fmt(ss.reduce((a,b)=>a+b,0)/ss.length)+', min '+fmt(Math.min(...ss))+'. Whole20-PC subspace angles and outcome-balanced diagnostics are exported; stable subspaces do not imply stable individual axes.';
sourceList('positive',p.positive);sourceList('negative',p.negative);sourceList('near',p.near_zero);$('outcomes').replaceChildren();for(const o of p.outcome_extremes){const d=el('details','');d.appendChild(el('summary',o.score.toFixed(7)+' · '+o.outcome_text+' · '+o.source_category));const list=el('ul','');for(const f of [...o.contributing_features.positive,...o.contributing_features.negative])list.appendChild(el('li',f.score.toFixed(7)+' · '+f.proposition));d.appendChild(list);$('outcomes').appendChild(d)}
$('catpos').textContent='Positive pole\n'+p.extreme_category_composition.positive.map(c=>c.category+': '+c.n_features+' sentences / '+c.n_unique_outcomes+' outcomes').join('\n');$('catneg').textContent='Negative pole\n'+p.extreme_category_composition.negative.map(c=>c.category+': '+c.n_features+' sentences / '+c.n_unique_outcomes+' outcomes').join('\n');
const query=$('search').value.toLowerCase(),lo=$('low').value===''?-Infinity:+$('low').value,hi=$('high').value===''?Infinity:+$('high').value;const rows=D.features.filter(f=>(!$('outcome').value||f.outcome_id===$('outcome').value)&&(!$('category').value||f.source_category===$('category').value)&&f.proposition.toLowerCase().includes(query)&&f[col]>=lo&&f[col]<=hi);$('count').textContent=rows.length+' / 944 source sentences · selected PC';$('rows').replaceChildren();for(const f of rows){const tr=el('tr','');for(const text of [f.proposition,f[col].toFixed(8),f.outcome_text+' · '+f.source_category,f.row_id+' · source '+f.source_outcome_id+' · rep '+f.repetition+' · index '+f.within_list_index+' · '+f.source_response_id])tr.appendChild(el('td',text));$('rows').appendChild(tr)}
const svg=$('scatter');svg.replaceChildren();const xs=D.features.map(f=>f.PC1),ys=D.features.map(f=>f.PC2),xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);for(const f of rows){const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',25+900*(f.PC1-xmin)/(xmax-xmin));c.setAttribute('cy',395-370*(f.PC2-ymin)/(ymax-ymin));c.setAttribute('r',3);c.setAttribute('fill','#247d93');c.setAttribute('opacity','.55');const t=document.createElementNS('http://www.w3.org/2000/svg','title');t.textContent=f.proposition+' · '+f.source_category+' · '+f.row_id;c.appendChild(t);svg.appendChild(c)}}
function fmt(x){return x===null||!Number.isFinite(x)?'unavailable':x.toFixed(4)}for(const id of ['pc','outcome','category','search','low','high'])$(id).addEventListener('input',render);$('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([CSV],{type:'text/csv;charset=utf-8'}));a.download='pc_feature_scores.csv';a.click();URL.revokeObjectURL(a.href)};
for(const r of D.sanity){const tr=el('tr','');for(const text of [r.dimension+' / '+r.comparison,r.anchor+' → '+r.sentence,r.cosine.toFixed(5)+' / '+r.rank_among_other_diagnostics])tr.appendChild(el('td',text));$('sanity').appendChild(tr)}render();</script></html>"""
