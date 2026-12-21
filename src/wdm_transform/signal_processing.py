"""Generic spectral and WDM-domain signal-processing helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from .backends import get_backend
from .windows import validate_transform_shape


def rfft_characteristic_strain(
    coeffs: np.ndarray,
    freqs: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Convert deterministic one-sided rFFT coefficients into characteristic strain."""
    coeffs_arr = np.asarray(coeffs, dtype=np.complex128)
    freqs_arr = np.asarray(freqs, dtype=float)
    h_c = np.zeros_like(freqs_arr, dtype=float)
    pos = freqs_arr > 0.0
    h_c[pos] = 2.0 * freqs_arr[pos] * np.abs(dt * coeffs_arr[pos])
    return h_c


def noise_characteristic_strain(noise_psd: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Convert a one-sided PSD into characteristic noise strain."""
    noise_psd_arr = np.asarray(noise_psd, dtype=float)
    freqs_arr = np.asarray(freqs, dtype=float)
    h_n = np.zeros_like(freqs_arr, dtype=float)
    pos = freqs_arr > 0.0
    h_n[pos] = np.sqrt(freqs_arr[pos] * np.maximum(noise_psd_arr[pos], 0.0))
    return h_n


def _rfft_periodogram(coeffs: np.ndarray, freqs: np.ndarray, dt: float) -> np.ndarray:
    """One-sided periodogram on contiguous rFFT bins, omitting DC."""
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")
    x = np.asarray(coeffs, dtype=np.complex128)
    if freqs.ndim != 1 or x.shape != freqs.shape:
        raise ValueError("coeffs and freqs must have matching one-dimensional shapes.")
    power = np.zeros_like(freqs)
    if freqs.size < 2:
        return power
    df = freqs[1] - freqs[0]
    if not np.isfinite(df) or df <= 0:
        raise ValueError("rFFT frequencies must be increasing.")
    pos = freqs > 0
    power[pos] = 2.0 * df * np.abs(dt * x[pos]) ** 2
    # An odd-length rFFT ends half a bin below Nyquist. Allow rounding in
    # the supplied grid without ever counting that last conjugate pair once.
    if abs(freqs[-1] - 0.5 / dt) < 0.25 * df:
        power[-1] *= 0.5
    return power


def rfft_periodogram_characteristic_strain(
    coeffs: np.ndarray,
    freqs: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Return sqrt(f S_hat) on contiguous NumPy rFFT bins, excluding DC.

    Each positive-frequency pair contributes 2 df dt² |X_k|² to the
    one-sided periodogram. Nyquist, present only for even sample counts,
    contributes df dt² |X_k|² because it is a single real mode.
    """
    freqs_arr = np.asarray(freqs, dtype=float)
    return np.sqrt(freqs_arr * _rfft_periodogram(coeffs, freqs_arr, dt))


def matched_filter_snr_rfft(
    coeffs: np.ndarray,
    noise_psd: np.ndarray,
    freqs: np.ndarray,
    *,
    dt: float,
) -> float:
    """Matched-filter SNR on contiguous NumPy rFFT bins, excluding DC.

    Supply a one-sided PSD smoothly continued to Nyquist, without halving
    its endpoint. In SNR squared, positive-frequency pairs have weight
    4 df dt² / S. The real Nyquist mode has weight 2 df dt² / S. For odd
    sample counts the final bin retains the full pair weight.
    """
    noise_psd_arr = np.asarray(noise_psd, dtype=float)
    freqs_arr = np.asarray(freqs, dtype=float)
    power = _rfft_periodogram(coeffs, freqs_arr, dt)
    if freqs_arr.shape != noise_psd_arr.shape:
        raise ValueError("noise_psd and freqs must have matching shapes.")
    pos = freqs_arr > 0.0
    psd = noise_psd_arr[pos]
    if not np.all(np.isfinite(psd) & (psd > 0)):
        raise ValueError("Positive-frequency PSD values must be finite and positive.")
    return float(np.sqrt(2.0 * np.sum(power[pos] / psd)))


def _namespace(*arrays: Any) -> Any:
    """Keep traced likelihoods on the input device without importing JAX eagerly."""
    for value in arrays:
        module = type(value).__module__.split(".")[0]
        if module in ("jax", "jaxlib"):
            return get_backend("jax").xp
        if module == "cupy":
            return get_backend("cupy").xp
    return np


def _check_eager(xp: Any, valid: Any, message: str) -> None:
    """Raise on concrete inputs. Traced callers propagate invalid values."""
    if xp.__name__ == "jax.numpy":
        from jax.core import Tracer

        if isinstance(valid, Tracer):
            return
    if not bool(valid):
        raise ValueError(message)


def wdm_inner_product(
    coeffs_a: Any,
    coeffs_b: Any,
    noise_var: Any,
) -> Any:
    """Noise-weighted inner product of two real WDM coefficient grids.

    Computes the diagonal-Whittle inner product

        <a, b> = sum_{n,m} w_a[n,m] * w_b[n,m] / sigma^2[n,m]

    NaN entries flag excluded coordinates. By default wdm_noise_variance
    masks column zero, which contains both independent Meyer edges. All
    unmasked variances must be finite and positive. Invalid values raise
    eagerly and produce a NaN result under JAX tracing.
    """
    xp = _namespace(coeffs_a, coeffs_b, noise_var)
    a = xp.asarray(coeffs_a, dtype=xp.float64)
    b = xp.asarray(coeffs_b, dtype=xp.float64)
    var = xp.asarray(noise_var, dtype=xp.float64)
    if a.shape != b.shape:
        raise ValueError("coeffs_a and coeffs_b must have matching shapes.")
    if np.broadcast_shapes(a.shape, var.shape) != a.shape:
        raise ValueError("noise_var must broadcast to the coefficient shape.")
    excluded = xp.isnan(var)
    positive = xp.isfinite(var) & (var > 0)
    valid = xp.all(excluded | positive)
    _check_eager(xp, valid, "Unmasked variances must be finite and positive.")
    # Mask before multiplication so excluded NaN data cannot poison gradients.
    a = xp.where(excluded, 0.0, a)
    b = xp.where(excluded, 0.0, b)
    value = xp.sum(a * b / xp.where(positive, var, 1.0))
    if xp is not np:
        value = xp.where(valid, value, xp.nan)
    return float(value) if xp is np else value


def matched_filter_snr_wdm(
    coeffs: Any,
    noise_var: Any,
) -> Any:
    """Matched-filter SNR for real WDM coefficients with diagonal noise variance.

    Equal to ``sqrt(<h, h>)`` with :func:`wdm_inner_product`; NaN-flagged
    DC/Nyquist edge channels are skipped automatically.
    """
    snr2 = wdm_inner_product(coeffs, coeffs, noise_var)
    xp = _namespace(snr2)
    snr = xp.sqrt(xp.maximum(snr2, 0.0))
    return float(snr) if xp is np else snr


def wdm_noise_variance(
    noise_psd: Any,
    *,
    nt: int,
    nf: int,
    dt: float,
    layout: str | None = None,
    window: str = "meyer",
) -> Any:
    """Interior pixel variances from a one-sided PSD on nf+1 channel centres.

    Meyer uses S(f_m)/(2 dt), exact for white noise. The diagonal approximation
    requires validation when the spectrum varies across a window. Both edge
    channels are masked by policy (NaN), in packed column zero or in both outer
    columns for layout="grid". Physical edge coefficients have unit norm.

    The endpoint PSDs are ignored. Supply finite positive interior PSDs,
    then set any deliberately excluded variances to NaN before calling
    wdm_inner_product. Invalid interior values raise eagerly. Under JAX
    tracing they produce zero variances so wdm_inner_product returns NaN
    rather than treating an invalid PSD as a deliberate mask.

    Explicit window="gaussian" retains the historical grid, factor nt*nf and
    masked redundant edges. Its broader window requires separate validation.
    """
    validate_transform_shape(nt, nf)
    if window not in ("meyer", "gaussian") or layout not in (None, "grid", "packed"):
        raise ValueError("Unknown window or layout.")
    if window == "gaussian" and layout == "packed":
        raise ValueError("The modified Gaussian transform requires grid layout.")
    xp = _namespace(noise_psd, dt)
    cadence = xp.asarray(dt, dtype=xp.float64)
    if cadence.ndim:
        raise ValueError("dt must be a scalar.")
    valid_dt = xp.isfinite(cadence) & (cadence > 0)
    _check_eager(xp, valid_dt, "dt must be finite and positive.")
    psd = xp.asarray(noise_psd, dtype=xp.float64)
    if psd.shape != (nf + 1,):
        raise ValueError(f"noise_psd must have shape ({nf + 1},).")
    width = nf + int(layout == "grid" or window == "gaussian")
    scale = nt * nf if window == "gaussian" else 1
    interior = psd[1:nf] * (scale / (2.0 * xp.where(valid_dt, cadence, 1.0)))
    positive = valid_dt & xp.isfinite(interior) & (interior > 0)
    _check_eager(xp, xp.all(positive), "Interior PSDs must be finite and positive.")
    if xp is not np:
        interior = xp.where(positive, interior, 0.0)
    row = xp.pad(interior, (1, width - nf), constant_values=xp.nan)
    return xp.broadcast_to(row, (nt, width)).copy()


__all__ = [
    "matched_filter_snr_rfft",
    "matched_filter_snr_wdm",
    "noise_characteristic_strain",
    "rfft_characteristic_strain",
    "rfft_periodogram_characteristic_strain",
    "wdm_inner_product",
    "wdm_noise_variance",
]
