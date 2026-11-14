"""Four standalone research figures; never fetch data or execute a model."""

import os
from io import BytesIO
from pathlib import Path
import textwrap

import numpy as np

from ..io import file_hash
from .storage import freeze


def render_figures(
    directory, results, records, outcomes, mapping, *, prompt_only=False
):
    directory = Path(directory)
    out = directory / "figures"
    out.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(directory / "matplotlib_cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(directory / "cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": directory.name,
        }
    )
    prefix = "SYNTHETIC · " if results["synthetic"] else ""

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            # Omit timestamp metadata so regenerating figures remains reproducible.
            metadata = (
                {"Date": None}
                if ext == "svg"
                else ({"CreationDate": None, "ModDate": None} if ext == "pdf" else {})
            )
            buffer = BytesIO()
            fig.savefig(
                buffer, format=ext, dpi=220, bbox_inches="tight", metadata=metadata
            )
            path = out / f"{name}.{ext}"
            if path.exists() and path.read_bytes() != buffer.getvalue():
                raise ValueError(f"Immutable figure differs: {path}")
            if not path.exists():
                path.write_bytes(buffer.getvalue())
        plt.close(fig)

    lookup = {r["outcome_id"]: r for r in outcomes}
    oid = sorted({r["outcome_id"] for r in records})[0]
    texts = {}
    for p in ("P0", "P1", "P2"):
        row = next(
            r for r in records if r["outcome_id"] == oid and r["prompt_family"] == p
        )
        audit = results["gate1"].get("prompts", {}).get(p, {})
        texts[p] = "\n\n".join(textwrap.fill("• " + f, 48) for f in row["features"])
        texts[p] += (
            "\n\nGrounding: "
            + str(audit.get("grounded", "unavailable"))
            + "\nRedundancy: "
            + str(audit.get("redundant", "unavailable"))
            + "\nEvaluation leakage: "
            + str(audit.get("evaluation_leakage", "unavailable"))
        )
    height = max(4.5, max(t.count("\n") for t in texts.values()) * 0.18 + 2)
    fig, axes = plt.subplots(1, 3, figsize=(13, height))
    for ax, p in zip(axes, ("P0", "P1", "P2")):
        ax.axis("off")
        ax.set_title(p, loc="left", fontweight="bold")
        ax.text(0, 1, texts[p], va="top", transform=ax.transAxes, fontsize=9)
    fig.suptitle(
        prefix
        + "Prompt comparison\n"
        + textwrap.fill(lookup[oid]["outcome_text"], 110),
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "01_prompt_comparison")
    if prompt_only:
        freeze(
            directory / "figure_manifest.json",
            {
                p.name: file_hash(p)
                for p in sorted(out.iterdir())
                if p.suffix in {".png", ".svg", ".pdf"}
            },
        )
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for ax, p in zip(axes, ("P0", "P1", "P2")):
        rows = sorted(
            results["associations"][p], key=lambda r: abs(r["spearman"]), reverse=True
        )[:12]
        if rows:
            ys = np.arange(len(rows))
            rs = np.array([r["spearman"] for r in rows])
            ax.scatter(rs, ys, color="#325b9b")
            for i, row in enumerate(rows):
                if row["ci_95"] is not None:
                    ax.plot(row["ci_95"], [i, i], color="#325b9b", alpha=0.6)
            ax.set_yticks(
                ys,
                [
                    textwrap.fill(mapping["families"][r["family_id"]], 22)
                    + f" (n={r['n_elicited']})"
                    for r in rows
                ],
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No sufficiently common families",
                ha="center",
                transform=ax.transAxes,
            )
        ax.axvline(0, color="grey", lw=0.7)
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(p)
        ax.set_xlabel("Spearman r · grouped 95% intervals")
    fig.suptitle(prefix + "Feature elicitation–utility associations (exploratory)")
    fig.tight_layout()
    save(fig, "02_feature_associations")

    y = np.array(results["utilities"])
    fig, axes = plt.subplots(1, 5, figsize=(17, 4))
    for ax, (name, model) in zip(axes, results["models"].items()):
        pred = np.array(model["predictions"])
        ax.scatter(y, pred, s=15, alpha=0.7)
        low, high = min(y.min(), pred.min()), max(y.max(), pred.max())
        ax.plot([low, high], [low, high], color="grey", lw=0.7)
        m = model["metrics"]
        r = "undefined" if m["spearman"] is None else f"{m['spearman']:.2f}"
        ax.set_title(f"{name}\nr={r}, MAE={m['mae']:.2f}")
        ax.set_xlabel("Observed utility")
        ax.set_ylabel("OOF prediction")
    fig.suptitle(prefix + "Held-out grouped five-fold prediction")
    fig.tight_layout()
    save(fig, "03_held_out_prediction")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, p in zip(axes, ("P0", "P1", "P2")):
        projection = results["pca"][p]
        if projection["status"] != "available":
            ax.text(
                0.5,
                0.5,
                textwrap.fill(projection["reason"], 35),
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue
        scores = np.array(projection["scores"])
        sc = ax.scatter(scores[:, 0], scores[:, 1], c=y, cmap="coolwarm", s=22)
        ev = projection["explained_variance"]
        ax.set_xlabel(f"PC1 ({ev[0]:.1%})")
        ax.set_ylabel(f"PC2 ({ev[1]:.1%})")
        ax.set_title(p)
        fig.colorbar(sc, ax=ax, label="Released utility")
    fig.suptitle(prefix + "Exploratory PCA · fitted without utility labels")
    fig.tight_layout()
    save(fig, "04_semantic_pca")
    freeze(
        directory / "figure_manifest.json",
        {
            p.name: file_hash(p)
            for p in sorted(out.iterdir())
            if p.suffix in {".png", ".svg", ".pdf"}
        },
    )
