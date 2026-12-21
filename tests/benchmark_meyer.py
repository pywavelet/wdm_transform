"""Compare two Meyer implementations on the same machine, in fresh processes.

From the package root, with NumPy and JAX installed in the active environment:

    base=$(mktemp -d)
    git archive 1a9b7f0 src | tar -x -C "$base"
    for path in "$base/src" "$PWD/src"; do
        for backend in numpy jax; do
            PYTHONPATH="$path" python tests/benchmark_meyer.py "$backend"
        done
    done

Reports median wall times after three warmups and peak process RSS, including
imports, warmup and compilation. RSS is a high-water mark, not array storage.
"""

import argparse
import resource
import sys
from statistics import median
from time import perf_counter

import numpy as np

from wdm_transform import get_backend, transforms


def measure(function, arg):
    times = []
    for _ in range(24):
        start = perf_counter()
        result = function(arg)
        if hasattr(result, "block_until_ready"):
            result.block_until_ready()
        times.append((perf_counter() - start) * 1e3)
    return result, median(times[3:])


def benchmark(name, nt, nf):
    backend = get_backend(name)
    options = dict(a=1 / 3, d=1, dt=1, backend=backend)
    x = backend.asarray(np.random.default_rng(271).normal(size=nt * nf))
    w, forward = measure(
        lambda v: transforms.from_time_to_wdm(v, nt=nt, nf=nf, **options), x
    )
    y, inverse = measure(lambda v: transforms.from_wdm_to_time(v, **options), w)
    err = np.max(np.abs(np.asarray(y)[0] - np.asarray(x)))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (2**20 if sys.platform == "darwin" else 2**10)
    print(
        f"{transforms.__file__}\n{name}, {nt} x {nf}, "
        f"forward {forward:.3f} ms, inverse {inverse:.3f} ms, "
        f"peak RSS {mib:.1f} MiB, max error {err:.2e}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("numpy", "jax"))
    parser.add_argument("--nt", type=int, default=256)
    parser.add_argument("--nf", type=int, default=256)
    benchmark(**vars(parser.parse_args()))
