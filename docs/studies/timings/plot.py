"""Plot the packed Fourier-to-WDM and full FFT timing tables."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = "36344480c385dd933bfaca27e4b2f92b816c8df8"
SERIES = (
    ("cpu", "numpy", "NumPy", "#4C72B0"),
    ("cpu", "jax", "JAX [CPU]", "#DD8452"),
    ("gpu", "jax", "JAX [GPU]", "#994B4B"),
)
N = 2 ** np.arange(11, 22)


def timings():
    values = {}
    modes = ("single", "serial", "batch", "fft")
    for filename, device in (("wdm-cpu.csv", "cpu"), ("wdm-cuda.csv", "gpu")):
        with (ROOT / filename).open() as stream:
            for row in csv.DictReader(stream):
                n = int(row["n"])
                key = (row["device"], row["library"], n, row["mode"])
                if key in values or row["device"] != device or row["wdm"] != "1.0.0":
                    raise ValueError(f"Check version, device and duplicates for {key}")
                if (
                    int(row["nt"]) != 1024
                    or int(row["nf"]) * 1024 != n
                    or float(row["a"]) != 0.4
                    or int(row["d"]) != 1
                    or int(row["warmups"]) != 1
                    or int(row["seed"]) != 42
                    or not 0 <= float(row["max_rel_l2"]) < 1e-12
                ):
                    raise ValueError(
                        f"Incorrect setup or failed reconstruction for {key}"
                    )
                raw = np.array([float(row[f"run{i}_ms"]) for i in range(1, 8)])
                if not np.all(np.isfinite(raw) & (raw > 0)):
                    raise ValueError(f"Invalid times for {key}")
                values[key] = np.median(raw)
                np.testing.assert_allclose(
                    values[key], float(row["median_ms"]), rtol=1e-12
                )
    if set(values) != {
        (d, lib, n, mode) for d, lib, _, _ in SERIES for n in N for mode in modes
    }:
        raise ValueError("Incomplete or unexpected timing series")
    return [
        np.array([[values[d, lib, n, mode] for n in N] for mode in modes])
        for d, lib, _, _ in SERIES
    ]


def plot(output):
    wdm = timings()
    with mpl.rc_context(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "legend.fontsize": 7.6,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
        }
    ):
        fig, (top, bottom) = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=(3.5, 3.26),
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
        )
        keys = []
        for (_, _, label, color), (single, serial, batch, _) in zip(SERIES, wdm):
            style = dict(color=color, marker="o", ms=3.1, lw=1.5)
            (line,) = top.loglog(N, single / 1000, label=label, **style)
            keys.append(line)
            bottom.semilogx(N, serial / batch, **style)
        for (_, _, _, color), (_, _, _, single) in zip(SERIES, wdm):
            top.loglog(
                N,
                single / 1000,
                color=color,
                ls="--",
                marker="s",
                ms=2.6,
                lw=1.2,
                alpha=0.88,
            )
        reference = N * np.log2(N)
        reference = reference / reference[-1] * wdm[0][0, -1] / 1000
        (guide,) = top.loglog(N, reference, color="0.22", lw=1, label=r"$N\log_2 N$")
        keys.extend(
            [
                Line2D([], [], color="0.22", marker="o", lw=1.5, ms=3, label="WDM"),
                Line2D(
                    [],
                    [],
                    color="0.22",
                    marker="s",
                    ls="--",
                    lw=1.2,
                    ms=2.6,
                    label="FFT",
                ),
                guide,
            ]
        )
        top.set_ylabel("runtime [s]")
        top.set_ylim(3.5e-5, 0.32)
        for ax in (top, bottom):
            ax.tick_params(which="both", direction="in", right=True, top=True)
            ax.set_axisbelow(True)
            ax.grid(which="major", color="0.6", linestyle=":", lw=0.5, alpha=0.5)
        bottom.set(
            xlabel=r"input size $N$",
            ylabel="speed-up",
            xlim=(N[0] / 1.12, N[-1] * 1.12),
        )
        bottom.axhline(1.0, color="0.3", ls="--", lw=0.7, zorder=0)
        bottom.set_yticks([1, 2, 3, 4])
        bottom.margins(y=0.08)
        top.legend(
            handles=keys,
            loc="upper left",
            ncol=2,
            framealpha=1,
            facecolor="white",
            edgecolor="none",
            handlelength=1.8,
            handletextpad=0.5,
            columnspacing=1,
            labelspacing=0.3,
            borderaxespad=0.35,
        )
        fig.align_ylabels()
        fig.savefig(
            output,
            bbox_inches="tight",
            pad_inches=0.05,
            metadata={"CreationDate": None, "Subject": f"Colab timing data {SOURCE}"},
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runtimes.pdf"))
    plot(parser.parse_args().output)
