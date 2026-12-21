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


def rfft_periodogram_characteristic_strain(
    coeffs: np.ndarray,
    freqs: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Convert one-sided rFFT coefficients into a PSD-estimator characteristic strain.

    This is the quantity comparable to :func:`noise_characteristic_strain` for a
    stochastic data realization.  It uses the one-sided periodogram
    ``S_hat = 2 * df * dt**2 * |X_k|**2`` for positive-frequency bins.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    coeffs_arr = np.asarray(coeffs, dtype=np.complex128)
    freqs_arr = np.asarray(freqs, dtype=float)
    if freqs_arr.shape != coeffs_arr.shape:
        raise ValueError("coeffs and freqs must have matching shapes.")
    h_c = np.zeros_like(freqs_arr, dtype=float)
    pos = freqs_arr > 0.0
    if pos.sum() < 2:
        return h_c
    df = float(freqs_arr[pos][1] - freqs_arr[pos][0])
    psd_hat = 2.0 * df * dt**2 * np.abs(coeffs_arr[pos]) ** 2
    h_c[pos] = np.sqrt(freqs_arr[pos] * psd_hat)
    return h_c


def matched_filter_snr_rfft(
    coeffs: np.ndarray,
    noise_psd: np.ndarray,
    freqs: np.ndarray,
    *,
    dt: float,
) -> float:
    """Matched-filter SNR using one-sided PSD and NumPy rFFT coefficients."""
    coeffs_arr = np.asarray(coeffs, dtype=np.complex128)
    noise_psd_arr = np.asarray(noise_psd, dtype=float)
    freqs_arr = np.asarray(freqs, dtype=float)
    pos = freqs_arr > 0.0
    if pos.sum() < 2:
        return 0.0
    df = float(freqs_arr[pos][1] - freqs_arr[pos][0])
    h_tilde = dt * coeffs_arr[pos]
    snr2 = 4.0 * df * np.sum(np.abs(h_tilde) ** 2 / np.maximum(noise_psd_arr[pos], 1e-60))
    return float(np.sqrt(max(float(np.real(snr2)), 0.0)))


def _namespace(*arrays: Any) -> Any:
    """Keep traced likelihoods on the input device without importing JAX eagerly."""
    for value in arrays:
        module = type(value).__module__.split(".")[0]
        if module in ("jax", "jaxlib"):
            return get_backend("jax").xp
        if module == "cupy":
            return get_backend("cupy").xp
    return np


def wdm_inner_product(
    coeffs_a: Any,
    coeffs_b: Any,
    noise_var: Any,
) -> Any:
    """Noise-weighted inner product of two real WDM coefficient grids.

    Computes the diagonal-Whittle inner product

        <a, b> = sum_{n,m} w_a[n,m] * w_b[n,m] / sigma^2[n,m]

    NaN entries flag excluded coordinates. By default wdm_noise_variance
    masks column zero, which contains both independent Meyer edges.
    """
    xp = _namespace(coeffs_a, coeffs_b, noise_var)
    a = xp.asarray(coeffs_a, dtype=xp.float64)
    b = xp.asarray(coeffs_b, dtype=xp.float64)
    var = xp.asarray(noise_var, dtype=xp.float64)
    if a.shape != b.shape:
        raise ValueError("coeffs_a and coeffs_b must have matching shapes.")
    if np.broadcast_shapes(a.shape, var.shape) != a.shape:
        raise ValueError("noise_var must broadcast to the coefficient shape.")
    mask = xp.isfinite(var) & (var > 0)
    value = xp.sum(xp.where(mask, a * b / xp.where(mask, var, 1.0), 0.0))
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

    Explicit window="gaussian" retains the historical grid, factor nt*nf and
    masked redundant edges. Its broader window requires separate validation.
    """
    validate_transform_shape(nt, nf)
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if window not in ("meyer", "gaussian") or layout not in (None, "grid", "packed"):
        raise ValueError("Unknown window or layout.")
    if window == "gaussian" and layout == "packed":
        raise ValueError("The modified Gaussian transform requires grid layout.")
    xp = _namespace(noise_psd)
    psd = xp.asarray(noise_psd, dtype=xp.float64)
    if psd.shape != (nf + 1,):
        raise ValueError(f"noise_psd must have shape ({nf + 1},).")
    width = nf + int(layout == "grid" or window == "gaussian")
    scale = nt * nf if window == "gaussian" else 1
    interior = psd[1:nf] * (scale / (2.0 * dt))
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
