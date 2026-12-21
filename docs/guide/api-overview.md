# API Overview

The public API centres on three data classes and a handful of
signal-processing helpers. The full auto-generated reference is below;
this page is a quick orientation.

## At A Glance

| Object | Purpose | Key methods |
|---|---|---|
| [`TimeSeries`](#wdm_transform.datatypes.TimeSeries) | Sampled time-domain data plus `dt` | `to_frequency_series()`, `to_wdm()`, `plot()` |
| [`FrequencySeries`](#wdm_transform.datatypes.FrequencySeries) | FFT-domain data plus `df` | `to_time_series()`, `to_wdm()`, `plot()` |
| [`WDM`](#wdm_transform.datatypes.WDM) | Packed $(N_t,\, N_f)$ Meyer coefficients plus transform metadata | `to_time_series()`, `to_frequency_series()`, `plot()` |

Series accept `(n,)` or `(batch, n)`. A Meyer `WDM` accepts `(nt, nf)` or
`(batch, nt, nf)`. Full transforms preserve a leading batch axis even for
one series. The separate modified Gaussian transform still has `nf+1` columns.

## Migration from v0.6

Both dimensions must be positive and even. With zero-based indices, for every
`k = 0, ..., nt//2-1`, `coeffs[..., 2*k, 0]` stores DC at physical time index
`2*k` and `coeffs[..., 2*k+1, 0]` stores Nyquist at that **same** time.
`dc_channel` and `nyquist_channel` return just the `nt//2` entries per series.
Columns `1:nf` retain their original physical indices. `freq_grid` describes
the plotting view, never the interleaved column.

```python
import numpy as np
from wdm_transform import TimeSeries, pack_wdm, unpack_wdm

x = np.random.default_rng(14).normal(size=64)
w = TimeSeries(x, dt=0.25).to_wdm(nt=8)
assert w.coeffs.shape == (1, 8, 8)
assert w.grid.shape == (1, 8, 9)
np.testing.assert_array_equal(pack_wdm(w.grid), w.coeffs)
np.testing.assert_array_equal(unpack_wdm(w.coeffs), w.grid)
np.testing.assert_allclose(np.sum(w.coeffs**2), x @ x)
np.testing.assert_allclose(w.to_time_series().data[0], x)
```

Use `layout="grid"` on both low-level full transform calls for a physical grid.
It has zero odd rows at both edges. The default packed inverse rejects these
odd-width arrays. Validate external grids eagerly before JAX tracing. An
invalid floating-point grid gives NaNs inside a compiled call.

For existing full Meyer data use `convert_legacy_wdm(old)` offline on the
**duplicated** grid, then `WDM(packed, dt=dt, a=a, d=1)`. This scales the first
half of each duplicated edge by $\sqrt{2/N}$ and interleaves the pair. An
interior coefficient at $(n,m)$ is multiplied by $(-1)^{nm}/\sqrt N$.
Recompute from samples if the duplicates were modified. Use the originating
package version for legacy analyses until all inputs, templates and noise
models have been migrated. Store the package version, layout, window,
normalization, cadence and tiling alongside serialized arrays.

Compact bands use consecutive physical channels and **do not change shape**.
Recompute compact data and templates together. For interior-only bands the
sign uses the absolute channel `mmin + local_index`. Divide legacy interior
variances by `nt*nf` and transform both axes of a full covariance with the
same signed rescaling. For bands touching an edge, regenerate the band and
mask structural zeros. The new `wdm_noise_variance` masks both edges by
default. Use `window="gaussian"` for the Gaussian variance convention.

For long v0.6 records, roundoff in the old Nyquist phase can make the
two copies fail the duplicate check even if neither was edited. If conversion
fails, regenerate the coefficients from the original samples.

## Weights and endpoints in version 1.0

Pass a positive, finite PSD at every interior channel to `wdm_noise_variance`.
To exclude additional pixels, mark their **variances** with `NaN` before
calling `wdm_inner_product`. A nonpositive weight is an error. Compiled JAX
calls propagate invalid weights to a nonfinite score, so check inputs
before tracing.

The rFFT periodogram and matched-filter SNR helpers omit DC and count the
real Nyquist mode once when the sample count is even. The last bin of an
odd-length transform belongs to a conjugate pair. For the SNR, supply the
one-sided PSD continued to Nyquist without halving its endpoint value.

::: wdm_transform.layout.pack_wdm

::: wdm_transform.layout.unpack_wdm

::: wdm_transform.layout.convert_legacy_wdm

## Window Selection And Reconstruction

Every full forward path accepts the same keyword-only window options:

```python
import numpy as np
from wdm_transform import TimeSeries

ts = TimeSeries(np.sin(2*np.pi*np.arange(8192)/128), dt=5.0)
meyer = ts.to_wdm(nt=256, window="meyer")
gaussian = ts.to_wdm(nt=256, window="gaussian", nu=0.5, support=16)
recovered = gaussian.to_time_series()
```

This applies to both series classes, `WDM.from_time_series`,
`WDM.from_frequency_series`, and the low-level full transform functions.
`WDM.window`, `WDM.nu`, and `WDM.support` retain the effective configuration.
Their fields follow the historical positional constructor arguments and
are keyword-only. Gaussian resolves omitted `nu` to 0.5 and omitted
`support` to `min(16,nf)`. `nu` is currently validated in `[0.3,0.8]`, and
explicit support must be an integer in `[1,nf]`.

`WDM` inverse methods automatically use these stored parameters. Inverse
functions receiving a bare coefficient array require the caller to preserve
and pass its window configuration. Identical shape does not make projections
in the two bases interchangeable: reconstruct and transform again to switch.

The full Fourier interface accepts the complete complex FFT grid, including
negative frequencies. Its existing projection onto a Hermitian spectrum is
preserved; it does not accept an rFFT half-spectrum as a substitute.

Compact subband functions and span helpers accept the same `window`, `nu` and
`support` options. Omitted Fourier bins or coefficient channels are treated
as zero. Reuse the originating settings for inverse synthesis; Gaussian
requires wider frequency margins. See [Choosing a window](choosing-a-window.md)
for support and noise-model
limitations and [full function signatures](../reference/api.md).

## Backend Selection

`wdm-transform` ships with a NumPy backend by default. The JAX backend is
opt-in:

```python
import wdm_transform as wt
wt.get_backend()                  # default NumPy backend
wt.get_backend("jax")             # opt in to the JAX backend (auto-loaded)
```

The `WDM_BACKEND` environment variable provides the same selection without
code changes (e.g. `WDM_BACKEND=jax`).

See [Reconstruction and Inference](reconstruction-and-inference.md) and
the [Benchmarks](../benchmarks.ipynb) page for a runtime comparison.

---

## Data Classes

::: wdm_transform.datatypes.TimeSeries
    options:
      show_root_heading: true
      heading_level: 3
      members_order: source
      show_source: false

::: wdm_transform.datatypes.FrequencySeries
    options:
      show_root_heading: true
      heading_level: 3
      members_order: source
      show_source: false

::: wdm_transform.datatypes.WDM
    options:
      show_root_heading: true
      heading_level: 3
      members_order: source
      show_source: false

---

## Signal Processing Helpers

::: wdm_transform.signal_processing.matched_filter_snr_rfft
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false

::: wdm_transform.signal_processing.matched_filter_snr_wdm
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false

::: wdm_transform.signal_processing.noise_characteristic_strain
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false

::: wdm_transform.signal_processing.rfft_characteristic_strain
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false

::: wdm_transform.signal_processing.rfft_periodogram_characteristic_strain
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false

::: wdm_transform.signal_processing.wdm_noise_variance
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false

---

## Backends

::: wdm_transform.backends.get_backend
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false

::: wdm_transform.backends.register_backend
    options:
      show_root_heading: true
      heading_level: 3
      show_source: false
