"""Figure 2 (révision 2) : Δ AUROC par pathologie sur PTB-XL, moyenne de 5 graines, IC 95 % bootstrap
par patient (review2.py offline2, section 5 : bootstrap_per_label.csv).

  python scripts/fig_per_label_bootstrap.py --csv bootstrap_per_label.csv --out figures/
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import GRID, INK, MUTED, NEG, ORDER, POS, style  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    d = pd.read_csv(a.csv); d = d[d.eval_set == "ptbxl_external"]
    t = d[(d.A == "full") & (d.B == "no_text")].set_index("label")
    l = d[(d.A == "leadI_signal_only") & (d.B == "no_text")].set_index("label")
    labs = [x for x in ORDER if x in t.index and x in l.index]
    panels = [("Effect of report text\n(all modalities − no text)", t.loc[labs]),
              ("Effect of lead I alone\n(lead I − 12 leads; no text, no measurements)", l.loc[labs])]
    lim = max(float(np.abs(p[["ci_low", "ci_high"]].values).max()) for _, p in panels) * 1.15
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.3), sharey=True)
    y = np.arange(len(labs))[::-1]
    for ax, (title, p) in zip(axes, panels):
        for yi, (_, r) in zip(y, p.iterrows()):
            v = r.delta_mean if abs(r.delta_mean) >= 5e-4 else 0.0
            sig = bool(r.excludes_zero)
            ax.barh(yi, v, color=NEG if v < 0 else POS, height=0.62, alpha=1.0 if sig else 0.3)
            ax.errorbar(v, yi, xerr=[[v - r.ci_low], [r.ci_high - v]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
            x = (r.ci_high if v >= 0 else r.ci_low) + (0.006 if v >= 0 else -0.006)
            ax.text(x, yi, (f"{v:+.3f}" if v != 0 else "0.000") + ("" if sig else " (n.s.)"),
                    va="center", ha="left" if v >= 0 else "right", fontsize=7, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlim(-lim * 1.3, lim * 0.45)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Δ AUROC on PTB-XL", fontsize=8.5, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        style(ax)
    axes[0].set_yticks(y); axes[0].set_yticklabels(labs, fontsize=8.5)
    fig.text(0.01, 0.01, "Bars: mean of 5 seeds; whiskers: 95% patient-bootstrap CI (1000 resamples); "
             "faded: CI includes 0.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_per_label_effects.{ext}", dpi=300 if ext == "png" else None)
    print("écrit :", out / "fig2_per_label_effects.pdf")


if __name__ == "__main__":
    main()
