"""Figures 5-7 of the manuscript as PDFs, from outdir_gb/ (see README.md).

Usage: python manuscript_figures.py [--seed 9] [--out DIR]
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import corner
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

import lisa_gb_study as study
from plot_gb_study import FREQ_COL, OUTDIR, WDM_COL, _recenter_circular, plot_data

LABELS = study.POSTERIOR_LABELS
SAVE = {"pdf.fonttype": 42}


def corner_figure(record, grid, out):
    truth = {e["label"]: e["truth"] for e in record["freq"]}
    f0 = 10 ** truth[LABELS[0]]
    sets = {"freq": [], "wdm": []}
    t = []
    for lab in LABELS:
        f, w, x = _recenter_circular(
            lab,
            np.asarray(record["samples"]["freq"][lab]),
            np.asarray(record["samples"]["wdm"][lab]),
            truth[lab],
        )
        if lab == LABELS[0]:
            f, w, x = (10**f - f0) * 1e9, (10**w - f0) * 1e9, 0.0
        elif lab == LABELS[1]:
            f, w, x = f * 1e15, w * 1e15, x * 1e15
        sets["freq"].append(f)
        sets["wdm"].append(w)
        t.append(x)
    names = [
        r"$f_0-f_0^{\mathrm{inj}}$ [nHz]",
        r"$\dot f$ [$10^{-15}$ Hz/s]",
        r"$\log_{10} A$",
        r"$\phi_0$ [rad]",
    ]
    ranges = []
    for f, w, x in zip(sets["freq"], sets["wdm"], t):
        lo, hi = min(f.min(), w.min(), x), max(f.max(), w.max(), x)
        ranges.append((lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)))
    fig = plt.figure(figsize=(6.4, 6.4))
    for dom, color in (("freq", FREQ_COL), ("wdm", WDM_COL)):
        corner.corner(
            np.column_stack(sets[dom]), fig=fig, labels=names, range=ranges,
            color=color, bins=28, smooth=1.0, levels=(0.5, 0.9),
            plot_datapoints=False, plot_density=dom == "wdm", fill_contours=False,
            no_fill_contours=True, max_n_ticks=3, labelpad=0.12,
            hist_kwargs=dict(density=True, lw=1.4, color=color),
            contour_kwargs=dict(linewidths=1.4, colors=color),
            label_kwargs=dict(fontsize=13),
        )
    corner.overplot_lines(fig, t, color="black", lw=1.0)
    corner.overplot_points(fig, [t], marker="s", ms=4, color="black")
    axes = np.asarray(fig.axes).reshape(4, 4)
    sc = study._prior_scales(grid["t_obs"])
    prior = [(0.0, sc["delta_f0_sigma"] * 1e9), (t[1], sc["delta_fdot_sigma"] * 1e15),
             (t[2], 0.31), None]
    for i, p in enumerate(prior):
        ax = axes[i, i]
        x = np.linspace(*ax.get_xlim(), 200)
        y = np.ones_like(x) if p is None else np.exp(-0.5 * ((x - p[0]) / p[1]) ** 2)
        ax.plot(x, 0.95 * ax.get_ylim()[1] * y, color="0.45", ls=":", lw=1.3, zorder=0)
    for ax in axes.flat:
        ax.tick_params(labelsize=10)
    fig.legend(
        handles=[Patch(color=FREQ_COL, label=f"Frequency (SNR={record['snr']:.1f})"),
                 Patch(color=WDM_COL, label="WDM"),
                 plt.Line2D([], [], color="0.45", ls=":", label="Prior"),
                 plt.Line2D([], [], color="black", label="Truth")],
        loc="upper right", bbox_to_anchor=(0.97, 0.97), frameon=False, fontsize=13)
    with plt.rc_context(SAVE):
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def pp_figure(records, out):
    n = len(records)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    x = np.linspace(0, 1, 1001)
    sd = np.sqrt(x * (1 - x) / n)
    for level, shade in ((3, "0.92"), (2, "0.85"), (1, "0.76")):
        ax.fill_between(x, np.clip(x - level * sd, 0, 1), np.clip(x + level * sd, 0, 1),
                        color=shade, lw=0)
    ax.plot([0, 1], [0, 1], color="0.4", lw=0.9, ls=":")
    names = [r"$\log_{10} f_0$", r"$\dot f$", r"$\log_{10} A$", r"$\phi_0$"]
    for i, (lab, name) in enumerate(zip(LABELS, names)):
        for dom, ls in (("wdm", "-"), ("freq", "--")):
            r = np.sort([next(e["rank"] for e in rec[dom] if e["label"] == lab) for rec in records])
            ax.plot(x, np.searchsorted(r, x, side="right") / n, color=f"C{i}", ls=ls, lw=1.6,
                    label=name if dom == "wdm" else None)
    first = ax.legend(loc="upper left", frameon=False, title="parameter", fontsize=12, title_fontsize=12)
    ax.add_artist(first)
    ax.legend(handles=[plt.Line2D([], [], color="0.2", label="WDM"),
                       plt.Line2D([], [], color="0.2", ls="--", label="Frequency")],
              loc="lower right", frameon=False, fontsize=12)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.set_xlabel("credible level", fontsize=13)
    ax.set_ylabel("fraction of truths below", fontsize=13)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=12)
    with plt.rc_context(SAVE):
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--out", type=Path, default=OUTDIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grid = study._make_grid()
    plot_data(args.seed, grid, study.make_jgb(grid), args.out / "fig5_data.pdf")
    files = sorted(glob.glob(str(OUTDIR / "seed_*.json")))
    records = [json.load(open(f)) for f in files]
    corner_figure(json.load(open(OUTDIR / f"seed_{args.seed}.json")), grid, args.out / "fig6_corner.pdf")
    pp_figure(records, args.out / "fig7_pp.pdf")
    print(f"{len(records)} injections -> {args.out}")
