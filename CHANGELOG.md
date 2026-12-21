## v1.0.0 (2026-12-21)

**Breaking change from v0.6.** The default Meyer transform preserves time-domain
energy and returns `(batch, nt, nf)`. Column zero interleaves DC and Nyquist
from even time bins. Use `wdm.grid` for plotting. Old arrays, cached variances
and compact likelihood callers require migration. The separate Gaussian
transform retains its original layout and normalization.

[Migration guide](docs/guide/api-overview.md).

### Numerical changes

- NumPy and JAX use the same orthonormal Meyer atoms and the same packed FFT layout.
- The window taper uses double precision even when the input parameter is a low-precision scalar.
- Invalid interior noise weights now fail explicitly. Use NaN variances for intentionally masked pixels.
- The rFFT periodogram and SNR count a real Nyquist endpoint once.
- Time-frequency plots centre pixels on the sampled atom coordinates.

### Upgrading

Regenerate data and templates together, including compact bands. Recompute
the noise weights with the new normalization. For full v0.6 arrays,
`convert_legacy_wdm` checks the duplicated edges. If it rejects a long
record because the old copies differ, regenerate from the original samples.

## v0.6.0 (2026-10-11)

### feat

- add modified Gaussian windows and compact subbands

## v0.5.0 (2026-06-12)

### feat

- add wdm_inner_product noise-weighted inner product

## v0.4.2 (2026-06-05)

### fix

- update studies

## v0.4.1 (2026-05-29)

### fix

- update benchmarking

## v0.4.0 (2026-05-29)

### fix

- update test for benchmarking
- raise default benchmark range to 2**24
- remove docs/manuscript submodule, keep local only

## v0.3.0 (2026-05-01)

### fix

- workflows for pypi
- pytest fixes
- add gpu and cpu tracking on benchmarking

## v0.2.0 (2026-04-29)

### feat

- add corner plot generation to freq and WDM MCMC runners

### fix

- remove duplicate demo.gif, use docs/_static/demo.gif
- remove generated images from tracking, use docs/_static only

## v0.1.1 (2026-03-30)

### fix

- update api overview

## v0.1.0 (2026-03-30)

### add

- prep for v0.1.0 release

### fix

- workflows were rekt
