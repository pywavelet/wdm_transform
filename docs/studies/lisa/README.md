# A resolved LISA galactic binary in Fourier and WDM coordinates

This example compares two fixed-noise likelihoods for the same synthetic A/E/T
data. It uses JaxGB with equal-arm orbits and a stationary effective PSD. The
Fourier likelihood uses the positive-frequency bins of a local rFFT patch.
The WDM likelihood uses an approximation that assigns each interior pixel
the variance at its channel centre. Comparing their posteriors tests the
approximation for the selected sources, noise model and tiling.

## Noise and amplitude conventions

To reproduce the original simulations, the effective one-sided spectrum is
`S = H × S_reduced`, with `H = 4 x sin(x)` and `x = 2π f L / c`. The reduced
A/E/T spectra follow [Bartolo et al., Eqs. (B.14) and (B.15)](https://arxiv.org/pdf/2201.08782).
The full TDI 1.5 power response uses **H²** in place of H, by Eq. (4.14).
The example retains the historical effective spectrum in both domains.

The data generator inserts JaxGB modes directly into an unnormalized rFFT
array and adjusts their common scale `A` to achieve a drawn A+E+T SNR.
Interpret `A` as a template scale in these simulation units. For a physically
calibrated injection, continuous Fourier amplitudes from JaxGB 0.2.1 would
need division by the sampling interval before insertion, with the corresponding
noise power used consistently for injection and scoring.

## Pixel variances and channel selection

Each interior rFFT bin has `E[|X_k|²] = N S(f_k) / (2 dt)`. The orthonormal
Meyer transform accounts for the FFT normalization. The approximation used
by `domain_loglike` therefore assigns `σ²_nm = S(f_m) / (2 dt)`. Legacy
v0.6 interior coefficients convert by multiplication by `(-1)^(n m) / √N`.
Dividing the legacy variance by N leaves each squared standardized residual
unchanged. A noise-parameter fit would also require the log determinant.

Full Meyer arrays have shape `(batch, nt, nf)`. Packed column zero interleaves
DC and Nyquist, and `wdm.grid` gives all `nf + 1` physical channels. The
compact `forward_wdm_band` returns physical channels in the requested half-open
interval. This example requires `1 <= band_start < band_stop <= nf`. It
excludes both edges, including their structural zeros. The data plot uses
the same time resolution and channel interval, showing `|w_nm| / σ_nm`.

An orthonormal basis alone does not decorrelate coloured noise. A local
Fourier patch and its retained WDM pixels can also have different dimensions.
Use log likelihood *ratios* when comparing templates across domains. Exact
marginalization would require the inverse of the retained covariance.

## Simulation and sampling

Each seed produces a source near 1.386 mHz, a random sky position, orientation,
phase, SNR uniform on [20, 45], and signed frequency drift of 1–5 Fourier bins.
The analysis fixes sky position and orientation. It places Gaussian priors
on the frequency and frequency derivative, centred on the injected values
with widths 0.32/T and 10/T². This describes a localized follow-up.

At fixed frequency and derivative the template is linear in two quadratures,
`g_c = A cos(phi0)` and `g_s = A sin(phi0)`. Independent Gaussian priors on
these coordinates with standard deviation three times the injection scale
give a Rayleigh amplitude and uniform phase. Sampling these coordinates
avoids a phase boundary. The NumPyro NUTS sampler uses a fixed dense metric
estimated from the regularized likelihood Hessian at the injection in
standardized coordinates.

| Setting | Default |
| --- | --- |
| Time samples, cadence | 131072, 166.67 s |
| Meyer tiling and window | nt = 32, nf = 4096, a = 1/3, d = 1 |
| Channels | A, E, T |
| Chains | 2 |
| Warmup and retained draws per chain | 1500 and 1000 |

## Running the example

From this directory, install the optional dependencies and inspect an
injection without running the sampler.

```bash
uv venv --python 3.13 lisa_venv
uv pip install --python lisa_venv/bin/python -e '../../..[jax]' -r requirements.txt 'jaxgb==0.2.1'
lisa_venv/bin/python plot_gb_study.py --seed 9 --data-only
```

To sample one seed or run the longer population study, use the following
commands. The shell script resumes from files in `outdir_gb/`. Use a clean
output directory when changing any model settings.

```bash
lisa_venv/bin/python lisa_gb_study.py --seed 9
bash run_gb_study.sh 100
```

After sampling, `summarize_gb_study.py` reports truth ranks, marginal
differences, Jensen–Shannon divergences (JSD) and chain diagnostics.
Check convergence and configuration consistency before interpreting those
statistics. The plot script reads saved samples to produce the corner and
population plots and estimates JSD from smoothed marginal densities.

```bash
lisa_venv/bin/python summarize_gb_study.py
lisa_venv/bin/python plot_gb_study.py --seed 9
```

## Checking the likelihood without running MCMC

Use the scripts in this directory with the published 1.0.0 wheel. To repeat
the checks from the repository root with Python 3.13, run

```bash
python -m venv /tmp/wdm-lisa-check
source /tmp/wdm-lisa-check/bin/activate
python -m pip install wdm-transform==1.0.0 numpy==2.4.4 scipy==1.17.1 matplotlib==3.10.8 \
    jax==0.9.2 numpyro==0.20.1 jaxgb==0.2.1 lisaorbits==3.1.0 \
    healpy==1.20.1 astropy==7.2.0 lisaconstants==2.0.2
cd docs/studies/lisa
python likelihood_dense.py
python likelihood_lisa.py --correlations
python likelihood_lisa.py --seeds $(seq 0 99) > /tmp/wdm-lisa-check/ratios.jsonl
python likelihood_lisa.py --summarize /tmp/wdm-lisa-check/ratios.jsonl
python likelihood_line.py
```

* The dense check evaluates the inverse and determinant of a retained
  covariance block against a direct calculation for a small WDM basis.
* The LISA check regenerates the 100 injections and scores eight parameter
  offsets per injection. It compares Fourier, correlated WDM and independent
  WDM log likelihood ratios. The last two use identical retained pixels.
  The maximum differences between these WDM log ratios are 0.0124 for
  the effective spectrum and 0.000142 for the TDI 1.5 check. The latter
  uses its own consistent noise draws and rescales each binary to its
  target SNR. Neither calculation samples a posterior.
* The line test holds the frequency and its derivative fixed and solves
  for the conditional Gaussian posterior of the two amplitude components.
  For each seed it computes the larger absolute mean shift in units of the
  corresponding correlated posterior standard deviation. Increasing the
  power in bin 30276 of channel A by a factor of ten gives a median shift
  of 0.195 and maximum of 1.78 across 100 seeds. The test compares two
  noise models on paired random draws. It does not measure the bias of a
  four-parameter fit.

The study summary flags any divergent transitions or a split R-hat of
1.05 or more in a sampled coordinate. These checks on likelihood values
cannot establish chain convergence or prior-predictive calibration.

### Sampling diagnostics

The [archived study summary](https://github.com/pywavelet/wdm_transform/blob/1a9b7f01c27a4c29a5bf81d311d2e516dcfa0a3c/docs/studies/lisa/README.md#L8-L16)
reports zero divergences and split R-hat below 1.05 for all four sampled
coordinates across 100 injections. These are reported diagnostics from
the original simulations. The scripts above regenerate the likelihood
checks without regenerating the original chains.
