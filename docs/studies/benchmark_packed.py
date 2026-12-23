"""Measure the v1.0.0 Fourier-to-WDM kernel and a separate full FFT.

Run in a fresh process on each platform. Set JAX_PLATFORMS=cpu for CPU
or JAX_PLATFORMS=cuda for an NVIDIA GPU. CPU also benchmarks NumPy.
The input vectors already reside on the target device before timing.
"""

import argparse
import csv
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np

from wdm_transform import get_backend
from wdm_transform.transforms import from_freq_to_wdm, from_wdm_to_freq

NT = 1024
A = 0.4
SEED = 42
RUNS = 7


def cpu_name():
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def times(fn):
    jax.block_until_ready(fn())
    samples = []
    for _ in range(RUNS):
        t0 = perf_counter_ns()
        result = jax.block_until_ready(fn())
        samples.append((perf_counter_ns() - t0) * 1e-6)
        del result
    return dict(
        median_ms=np.median(samples),
        **{f"run{i}_ms": t for i, t in enumerate(samples, 1)},
    )


def measure(name, n):
    backend = get_backend(name)
    params = dict(a=A, d=1, dt=1.0, backend=backend)
    data = np.random.default_rng(SEED).standard_normal((3, n))
    spectrum = np.fft.fft(data, axis=-1)
    vectors = tuple(backend.asarray(x) for x in spectrum)
    batch = backend.asarray(spectrum)
    sample = backend.asarray(data[0])
    fft = jax.jit(jnp.fft.fft) if name == "jax" else np.fft.fft
    jax.block_until_ready((vectors, batch, sample))

    def project(x):
        return from_freq_to_wdm(x, nt=NT, nf=n // NT, **params)

    calls = {
        "single": lambda: project(vectors[0]),
        "serial": lambda: [project(x) for x in vectors],
        "batch": lambda: project(batch),
        "fft": lambda: fft(sample),
    }
    measurements = {mode: times(fn) for mode, fn in calls.items()}
    coeff = calls["batch"]()
    assert coeff.shape == (3, NT, n // NT) and coeff.dtype == np.float64
    np.testing.assert_allclose(
        np.asarray(coeff),
        np.concatenate(calls["serial"](), axis=0),
        rtol=1e-11,
        atol=1e-11,
    )
    recovered = np.asarray(from_wdm_to_freq(coeff, **params))
    error = np.linalg.norm(recovered - spectrum, axis=1) / np.linalg.norm(
        spectrum, axis=1
    )
    assert np.max(error) < 1e-12
    return measurements, np.max(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-power", type=int, default=21, choices=range(11, 25))
    args = parser.parse_args()
    release = version("wdm-transform")
    if release != "1.0.0":
        raise RuntimeError(f"Install wdm-transform==1.0.0 (found {release})")
    jax.config.update("jax_enable_x64", True)
    device = jax.devices()[0]
    if device.platform not in ("gpu", "cpu"):
        raise RuntimeError(f"Unsupported device: {device}")
    hardware = cpu_name() if device.platform == "cpu" else device.device_kind
    metadata = dict(
        wdm=release,
        python=platform.python_version(),
        numpy=np.__version__,
        jax=jax.__version__,
        device=device.platform,
        hardware=hardware,
        nt=NT,
        a=A,
        d=1,
        seed=SEED,
        warmups=1,
    )
    print(metadata, flush=True)
    with args.output.open("w", newline="") as stream:
        writer = None
        for power in range(11, args.max_power + 1):
            n = 2**power
            for library in (["numpy", "jax"] if device.platform == "cpu" else ["jax"]):
                results, error = measure(library, n)
                for mode, record in results.items():
                    row = dict(
                        **metadata,
                        library=library,
                        n=n,
                        nf=n // NT,
                        mode=mode,
                        max_rel_l2=error,
                        **record,
                    )
                    if writer is None:
                        writer = csv.DictWriter(
                            stream, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                print(
                    library,
                    n,
                    *(round(v["median_ms"], 6) for v in results.values()),
                    flush=True,
                )


if __name__ == "__main__":
    main()
