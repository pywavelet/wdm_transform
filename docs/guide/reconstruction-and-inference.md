# Reconstruction And Inference

WDM is useful only if it preserves the underlying signal content cleanly
enough to reconstruct and analyse it. This package supports both, with
exact closed-form inverses and a Whittle-style log-likelihood that lives
naturally on the WDM grid.

## Reconstruction Paths

Starting from a `TimeSeries`, you can move through the WDM domain and back:

```python
import numpy as np
from wdm_transform import TimeSeries

dt   = 1.0 / 4096
data = np.random.default_rng(0).standard_normal(2**12)

series = TimeSeries(data, dt=dt)
coeffs = series.to_wdm(nt=32)

recovered_time = coeffs.to_time_series()
recovered_freq = coeffs.to_frequency_series()
```

These two inverse paths answer slightly different questions:

- `to_time_series()`: do the coefficients preserve the original waveform?
- `to_frequency_series()`: do they preserve the original spectrum?

With $X=\mathrm{FFT}(x)/\sqrt N$, the inverse is
$X[\ell]=\sum_{(n,m)\in\mathcal I}\tilde g_{nm}[\ell]w_{nm}$, where
$\mathcal I$ contains all interior coordinates and even times on both
edges. The package returns the raw spectrum $\sqrt N X$ or its inverse
FFT. Full coefficients preserve time-domain energy.

## Why Work In WDM Space At All?

If your signal is localised in both time and frequency, WDM can be a more
natural analysis space than either raw time samples or a global FFT.
Typical motivations are:

- identifying localised narrow-band features
- separating signal-rich and noise-rich regions of the grid
- building likelihoods that naturally accommodate **non-stationary**
  noise, which is awkward to express in the frequency domain alone

## The WDM-Whittle Log-Likelihood

For a Gaussian time-domain noise process with covariance $\mathbf{C}$ the
log-likelihood of data $\mathbf{d}$ given a signal model $\mathbf{h}$ is

$$
\ln p(\mathbf{d}\,|\,\mathbf{h}) =
-\tfrac{1}{2}(\mathbf{d}-\mathbf{h})^{\!\top}\mathbf{C}^{-1}(\mathbf{d}-\mathbf{h})
-\tfrac{1}{2}\ln \det(2\pi\mathbf{C}) .
$$

For stationary noise this reduces in the FFT domain to the familiar
Whittle likelihood — a single sum over frequency bins weighted by the
power spectral density (PSD) $S(f)$. The diagonal form follows because
$\mathbf{C}$ is approximately circulant and the FFT diagonalises
circulant matrices.

### Retaining a subset

In a complete orthonormal basis let $J=C^{-1}$ be the precision and split
coordinates into retained $R$ and excluded $E$. The exact Gaussian marginal uses

$$
C_{RR}^{-1}=J_{RR}-J_{RE}J_{EE}^{-1}J_{ER},\qquad
\log\det C_{RR}=\log\det C+\log\det J_{EE}.
$$

Use a solve on $J_{EE}$, of dimension $N_t$ when excluding both edges.
Projecting the precision alone generally gives a different answer for coloured
noise even with diagonal Fourier covariance. White noise has zero cross-block.

### Pixel Whittle approximation

If the one-sided PSD varies little over the atoms, approximate the covariance
by independent variances $V_{nm}=S(t_n,f_m)/(2\Delta t)$. Check log likelihood
ratios and determinants against the exact marginal for representative signals.
Sharp lines or rapidly varying noise can spoil this approximation.

```python
import numpy as np
from wdm_transform import TimeSeries, wdm_noise_variance

nt, nf, dt = 8, 8, 0.25
w = TimeSeries(np.arange(64.0), dt=dt).to_wdm(nt=nt)
v = wdm_noise_variance(np.ones(nf+1), nt=nt, nf=nf, dt=dt)
keep = np.isfinite(v)
assert keep.sum() == nt*(nf-1)
r = w.coeffs[0][keep]
logp = -0.5 * np.sum(r*r/v[keep] + np.log(2*np.pi*v[keep]))
```

The default mask deliberately omits packed column zero. A physical grid
requires `layout="grid"` for the variance as well. It masks both outer
columns. Never count structural zeros in a likelihood. For Gaussian windows,
request `window="gaussian"` and validate the broader support independently.
