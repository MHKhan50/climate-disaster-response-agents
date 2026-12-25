"""Figures for the README, in the project colours."""

from __future__ import annotations

from pathlib import Path

BLUE, YELLOW, RED, GREEN = "#1f4e9c", "#e8b100", "#c8102e", "#7bc96f"
SETTINGS = ("random", "loeo", "loho", "loeo_plus_50", "loeo_plus_100")
LABELS = {
    "random": "random split",
    "loeo": "new event",
    "loho": "new hazard type",
    "loeo_plus_50": "new event + 50",
    "loeo_plus_100": "new event + 100",
}


def figures(res: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, title in zip(
        axes,
        ("auroc_mean_over_events", "type_macro_f1"),
        ("informative or not: AUROC (mean over events)", "information type: macro-F1"),
    ):
        vals = [res[s][key] for s in SETTINGS]
        cols = [YELLOW, RED, RED, BLUE, BLUE]
        ax.bar(range(len(SETTINGS)), vals, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(SETTINGS)), [LABELS[s] for s in SETTINGS], rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0.3 if "f1" in key else 0.6, 1.0)
        ax.set_title(title, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "generalisation.png", dpi=160)
    plt.close(fig)

    lab = res.get("labelling")
    if lab:
        s = lab["summary"]
        ks = sorted({int(n.rsplit("_", 1)[1]) for n in s if n != "none"})
        fig, ax = plt.subplots(figsize=(6.2, 3.9))
        style = {
            "first": (YELLOW, "-"),
            "random": (GREEN, "-"),
            "uncertainty": (RED, "-"),
            "diverse": (BLUE, "-"),
            "event_only": ("#888888", ":"),
        }
        names = {
            "first": "first k (crawl order)",
            "random": "random k",
            "uncertainty": "most uncertain k",
            "diverse": "most diverse k",
            "event_only": "first k, no past disasters",
        }
        for st, (c, ls) in style.items():
            ax.plot(ks, [s[f"{st}_{k}"]["mean_auroc"] for k in ks], color=c, ls=ls, marker="o", lw=2, label=names[st])
        ax.axhline(s["none"]["mean_auroc"], color="#555555", ls="--", lw=1.2, label="no labels from the new event")
        ax.set_xscale("log")
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("tweets labelled from the new disaster")
        ax.set_ylabel("AUROC on held-out half (mean of 26 events)")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        lo = min(v["mean_auroc"] for v in s.values())
        ax.set_ylim(np.floor(lo * 20) / 20, 1.0)
        fig.tight_layout()
        fig.savefig(out / "label_selection.png", dpi=160)
        plt.close(fig)
