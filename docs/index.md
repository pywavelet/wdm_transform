# wdm-transform

[![PyPI](https://img.shields.io/pypi/v/wdm-transform.svg)](https://pypi.org/project/wdm-transform/)
[![Python](https://img.shields.io/pypi/pyversions/wdm-transform.svg)](https://pypi.org/project/wdm-transform/)
[![Tests](https://github.com/pywavelet/wdm_transform/actions/workflows/tests.yml/badge.svg)](https://github.com/pywavelet/wdm_transform/actions/workflows/tests.yml)
[![Docs](https://github.com/pywavelet/wdm_transform/actions/workflows/docs.yml/badge.svg)](https://pywavelet.github.io/wdm_transform/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.20269-b31b1b.svg)](https://arxiv.org/abs/2606.20269)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pywavelet/wdm_transform/blob/revision/orthonormal-packed-wdm/docs/examples/wdm_walkthrough.ipynb)

**A NumPy / JAX implementation of the Wilson–Daubechies–Meyer (WDM)
time-frequency transform, with exact closed-form forward
and inverse, GPU-accelerated execution, and a Whittle-style likelihood
for locally stationary inference.**

![wdm-transform demo](_static/demo.gif)

---

## Install

```bash
pip install "wdm-transform[jax] @ git+https://github.com/pywavelet/wdm_transform.git@revision/orthonormal-packed-wdm"
```

## Quickstart

```python
import numpy as np
from wdm_transform import TimeSeries

# Any 1D real signal with N = nt * nf samples (nt, nf both even)
N, dt = 2**14, 1.0 / 4096
t = np.arange(N) * dt
x = np.sin(2 * np.pi * 200 * t) + 0.1 * np.random.randn(N)

series = TimeSeries(x, dt=dt)
wdm    = series.to_wdm(nt=128)           # wdm.coeffs has shape (1, 128, 128)
recon  = wdm.to_time_series()            # round-trips to machine precision

assert np.allclose(recon.data, x, atol=1e-10)
```

**Breaking change from v0.6.** The default Meyer transform preserves time-domain
energy and returns `(batch, nt, nf)`. Column zero interleaves DC and Nyquist
from even time bins. Use `wdm.grid` for plotting. Old arrays, cached variances
and compact likelihood callers require migration. The separate Gaussian
transform retains its original layout and normalization.

See the [migration guide](guide/api-overview.md) for array conversions,
likelihood masks and variance scaling. The [inference guide](guide/reconstruction-and-inference.md)
explains when a diagonal Gaussian model is appropriate.

## Where To Go Next

<div class="grid cards" markdown>

- :material-school: **Learn the transform**

    Start with the conceptual pages before reading code.

    [What Is WDM?](guide/what-is-wdm.md) ·
    [Windows And Atoms](guide/windows-and-atoms.md) ·
    [Reconstruction And Inference](guide/reconstruction-and-inference.md)

- :material-notebook-outline: **Run the tutorial**

    Executed walkthrough with plots and timing numbers.
    Open in Colab in one click.

    [WDM Walkthrough](examples/wdm_walkthrough.py)

- :material-api: **Reference**

    Public API, package layout, and benchmark results.

    [API Overview](guide/api-overview.md) ·
    [Package Layout](guide/package-layout.md) ·
    [Benchmarks](benchmarks.ipynb)

- :material-github: **Source code**

    Issue tracker, contributing, and release notes.

    [github.com/pywavelet/wdm_transform](https://github.com/pywavelet/wdm_transform)

</div>

## Citation

If you use `wdm-transform` in academic work, please cite the companion
paper (Baghi et al., in preparation) and the package itself. A
machine-readable citation file is provided in the repository.
