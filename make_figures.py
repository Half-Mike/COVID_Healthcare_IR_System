"""
Generate the Week 4 figures for the report (saved to figures/).

  fig_metrics_comparison.png  Precision@5 and nDCG@5 per query, TF-IDF vs BM25
  fig_interleaving.png        Share of interleaving sessions won by BM25
  fig_exposure_by_group.png   Merit vs exposure share per patient group

Run:  python make_figures.py
"""

import matplotlib

matplotlib.use("Agg")  # no screen needed, just write PNG files
import matplotlib.pyplot as plt
import numpy as np

from compare_rankers import build_rankers, compare
from fairness import exposure_table
from interleaving import run_experiment
from week4_config import FIGURES_PATH, QUERIES, load_qrels


# One colour per ranker, used in every figure so readers can follow them
COLOURS = {"TF-IDF": "#2F6690", "BM25": "#D98E04"}

plt.rcParams.update({
    "font.family": "serif",          # sits well next to Times New Roman text
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def metrics_figure(table):
    """Grouped bars: per query, P@5 and nDCG@5 for each ranker."""

    queries = list(QUERIES)
    x = np.arange(len(queries))
    width = 0.2

    fig, ax = plt.subplots(figsize=(8, 4.5))

    bars = [
        ("P@5 TF-IDF", "TF-IDF", "Precision@5", None),
        ("P@5 BM25", "BM25", "Precision@5", None),
        ("nDCG@5 TF-IDF", "TF-IDF", "nDCG@5", "//"),
        ("nDCG@5 BM25", "BM25", "nDCG@5", "//"),
    ]

    for offset, (column, ranker, metric, hatch) in zip([-1.5, -0.5, 0.5, 1.5], bars):
        ax.bar(
            x + offset * width,
            table.loc[queries, column],
            width,
            color=COLOURS[ranker],
            hatch=hatch,
            edgecolor="white",
            label=f"{metric} ({ranker})",
        )

    ax.set_xticks(x, queries)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(FIGURES_PATH / "fig_metrics_comparison.png", dpi=200)
    plt.close(fig)


def interleaving_figure(rows):
    """Bars: share of decided sessions won by BM25, with the 50% no-preference line."""

    queries = [row["Query"] for row in rows]
    shares = [row["B win share"] for row in rows]
    colours = [COLOURS["BM25"] if s >= 0.5 else COLOURS["TF-IDF"] for s in shares]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(queries, shares, color=colours)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.text(len(queries) - 0.5, 0.52, "no preference", ha="right", fontsize=9)

    for i, row in enumerate(rows):
        marker = "*" if row["p-value"] < 0.05 else ""
        ax.text(i, shares[i] + 0.02, f"{shares[i]:.2f}{marker}", ha="center", fontsize=9)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of sessions won by BM25")
    ax.set_xlabel("Query (* = p < 0.05, sign test)")
    fig.tight_layout()
    fig.savefig(FIGURES_PATH / "fig_interleaving.png", dpi=200)
    plt.close(fig)


def exposure_figure(tables):
    """
    Bars per patient group: its share of relevant evidence (merit) next to
    the share of top-5 attention each ranker gives it (exposure).
    A fair ranker keeps its bar close to the grey merit bar.
    Shares are plotted instead of ratios because ratios explode for groups
    with only one relevant document, which made the chart misleading.
    """

    reference = tables["TF-IDF"]
    groups = [
        g for g in reference.index
        if reference.loc[g, "Merit share"] > 0
        or any(t.loc[g, "Exposure share"] > 0 for t in tables.values() if g in t.index)
    ]
    x = np.arange(len(groups))
    width = 0.27

    series = [
        ("Merit (share of relevance)", reference["Merit share"], "#9A9A9A"),
        ("Exposure: TF-IDF", tables["TF-IDF"]["Exposure share"], COLOURS["TF-IDF"]),
        ("Exposure: BM25", tables["BM25"]["Exposure share"], COLOURS["BM25"]),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for offset, (label, values, colour) in zip([-1, 0, 1], series):
        heights = values.reindex(groups).fillna(0).astype(float)
        ax.bar(x + offset * width, heights, width, color=colour, label=label)
        # Write 0 on empty bars so a missing group is visible, not invisible
        for i, h in enumerate(heights):
            if h == 0:
                ax.text(x[i] + offset * width, 0.01, "0", ha="center", fontsize=8)

    ax.set_xticks(x, groups)
    ax.set_ylabel("Share (all five queries)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_PATH / "fig_exposure_by_group.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":

    FIGURES_PATH.mkdir(exist_ok=True)

    qrels = load_qrels()
    rankers = build_rankers()

    metrics_figure(compare(rankers, qrels))
    interleaving_figure(run_experiment(rankers["TF-IDF"], rankers["BM25"], qrels=qrels))
    exposure_figure({name: exposure_table(r, qrels) for name, r in rankers.items()})

    print(f"Figures saved to {FIGURES_PATH}")
