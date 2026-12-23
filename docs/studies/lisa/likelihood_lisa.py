"""Local A/E/T likelihood comparison. See README.md for setup and scope."""

import argparse
import json
from functools import lru_cache

import numpy as np

# Import the source/noise routines before the transform to enable x64.
import lisa_gb_study as study
from likelihood_dense import logdet, marginal, meyer
from wdm_transform.transforms import forward_wdm_band


@lru_cache(maxsize=4)
def basis(first, stop, lo, hi):
    """Rows on the real quadratures of an interior Fourier patch, Nt=32."""
    nt = study.NT
    n = np.arange(nt)[:, None, None]
    m = np.arange(first, stop)[None, :, None]
    k = np.arange(lo, hi)
    offset = k - m * (nt // 2)
    # The atom's (-1)^(nm) cancels the channel-centre translation phase.
    cc = np.where((n + m) % 2, -1j, 1)
    z = cc * np.exp(2j * np.pi * n * offset / nt) * meyer(offset, nt)
    rows = np.concatenate([z.real, -z.imag], axis=-1).reshape(-1, 2 * len(k))
    np.testing.assert_allclose(rows @ rows.T, np.eye(len(rows)), rtol=0, atol=5e-13)
    # Complete the local coordinates (832 of 864 quadratures for seed 9).
    excluded = np.linalg.qr(rows.T, mode="complete")[0][:, len(rows) :].T
    assert len(excluded) == nt
    return rows, excluded


def population_correlations(grid):
    """PSD variation and population correlation bounds in Sec. IV A."""
    scales = study._prior_scales(grid["t_obs"])
    bands = set()
    for seed in range(100):
        truth = study.draw_source(np.random.default_rng(seed), grid)
        margin = study._signal_margin(
            grid, fdot=truth["fdot"], fdot_half=scales["delta_fdot_half"]
        )
        width = scales["delta_f0_half"]
        band = study._band_slices(
            grid, truth["f0"] - width - margin, truth["f0"] + width + margin
        )
        bands.add((band["band_start"], band["band_stop"]))
    # The widest observed band contains all the others. Their covariances
    # are principal submatrices because we retain the full atom support.
    first, stop = min(a for a, _ in bands), max(b for _, b in bands)
    assert (first, stop) in bands
    h = study.NT // 2
    lo, hi = (first - 1) * h, stop * h
    rows, _ = basis(first, stop, lo, hi)
    psd = study._psd_full(grid)[:, lo:hi]
    centers = np.arange(first, stop) * h - lo
    offsets = np.arange(-h, h)
    support = centers[:, None] + offsets[meyer(offsets, study.NT) > 0]
    variation = np.max(np.abs(psd[:, support] / psd[:, centers, None] - 1))
    rho = 0.0
    for spectrum in psd:
        covariance = (rows * np.tile(spectrum / (2 * grid["dt"]), 2)) @ rows.T
        sd = np.sqrt(covariance.diagonal())
        correlation = covariance / np.outer(sd, sd)
        np.fill_diagonal(correlation, 0)
        rho = max(rho, np.max(np.abs(correlation)))
    assert variation < 9.2e-4 and rho < 3.1e-4
    return dict(
        bands=sorted(bands), max_variation=float(variation), max_abs_rho=float(rho)
    )


def observations(seed, grid, jgb):
    """Return raw rFFT residuals and noise spectra in the analysis band."""
    inj = study.injection_for_seed(seed, grid=grid, jgb=jgb)
    truth = inj["truth"]
    band = inj["band"]
    crop = slice(band["kmin_rfft"], band["kmax_rfft"])
    psd = inj["psd_full"]
    amplitude = truth["A"]
    data = inj["data_rfft"]

    # A one-coordinate displacement in each direction, fixed sky and angles.
    t = grid["t_obs"]
    offsets = np.vstack([np.zeros(4), np.eye(4), -np.eye(4)])
    templates = []
    for df, dfdot, da, dphase in offsets:
        h, _ = study.gb_full_rfft_np(
            jgb,
            grid,
            truth["f0"] + df * 0.02 / t,
            truth["fdot"] + dfdot * 0.10 / t**2,
            amplitude * (1 + da * 0.05),
            truth["phi0"] + dphase * 0.05,
            truth["sky"],
        )
        # Verify all template power lies beyond the two patch boundary strips.
        occupied = np.flatnonzero(np.any(h != 0, axis=0))
        assert occupied.min() >= crop.start + study.NT // 2
        assert occupied.max() < crop.stop - study.NT // 2
        templates.append(h[:, crop])

    residual = data[:, crop] - np.stack(templates)
    return inj["snr"], amplitude, band, residual, psd[:, crop]


def check(seed, grid, jgb):
    snr, amplitude, band, residual, psd = observations(seed, grid, jgb)
    first, stop = band["band_start"], band["band_stop"]
    lo, hi = band["kmin_rfft"], band["kmax_rfft"]
    rows, excluded = basis(first, stop, lo, hi)
    size = grid["n_total"]
    kwargs = study._wdm_kwargs(grid, band)
    # Each raw complex Fourier mode gives two real unitary quadratures,
    # each with variance S/(2 dt). WDM coefficients use the same units.
    x = np.concatenate([residual.real, residual.imag], axis=-1) * np.sqrt(2 / size)
    d = psd / (2 * grid["dt"])
    variances = np.concatenate([d, d], axis=-1)
    # A change in template alters the discarded score only through
    # U_E D^{-1} delta_h. Measure it separately in each TDI channel.
    delta_weighted = (x[1:] - x[0]) / variances
    leakage = np.linalg.norm(delta_weighted @ excluded.T, axis=-1)
    leakage /= np.linalg.norm(delta_weighted, axis=-1)
    assert np.max(leakage) < 1e-12
    centers = np.arange(first, stop) * (study.NT // 2) - lo
    pixels = np.tile(d[:, centers], (1, study.NT))
    direct = x @ rows.T
    package = np.array(
        [
            [np.asarray(forward_wdm_band(r, **kwargs)) for r in trial]
            for trial in residual
        ]
    )
    w = package.reshape(direct.shape)
    discrepancy = np.max(np.abs((w - direct) / np.sqrt(pixels)))
    assert discrepancy < 1e-10

    freq = -0.5 * np.sum(x**2 / variances, axis=(1, 2))
    whittle = -0.5 * np.sum(w**2 / pixels, axis=(1, 2))
    exact = np.zeros_like(freq)
    ld_error = 0.0
    delta_ld = 0.0
    for c, v in enumerate(variances):
        # Solve on the Nt-dimensional local complement, not on the full grid.
        _, precision, ld = marginal(rows, excluded, v)
        exact -= 0.5 * np.sum((w[:, c] @ precision) * w[:, c], axis=1)
        # Independent check of normalization and inverse on this small patch.
        covariance = (rows * v) @ rows.T
        ld_error = max(ld_error, abs(ld - logdet(covariance)))
        delta_ld += np.log(pixels[c]).sum() - ld
        np.testing.assert_allclose(
            precision @ covariance, np.eye(len(rows)), rtol=0, atol=1e-11
        )
    assert ld_error < 1e-9

    # Fourier and WDM observe different dimensions. Compare ratios only.
    exact_delta = exact - exact[0]
    frequency_error = np.max(np.abs(freq - freq[0] - exact_delta))
    assert frequency_error < 1e-9
    errors = whittle - whittle[0] - exact_delta
    return dict(
        seed=seed,
        snr=snr,
        amplitude=amplitude,
        channels=[first, stop],
        fourier=[lo, hi],
        max_relative_boundary_projection=np.max(leakage),
        package_max_error_in_sigma=discrepancy,
        max_abs_logdet_error=ld_error,
        max_abs_delta_freq_exact=frequency_error,
        whittle_minus_exact_logdet=delta_ld,
        whittle_minus_exact_log_density_at_truth=whittle[0] - exact[0] - 0.5 * delta_ld,
        max_abs_delta_whittle_exact=np.max(np.abs(errors)),
        exact_log_ratios=exact_delta[1:].tolist(),
        whittle_minus_exact_log_ratios=errors[1:].tolist(),
    )


def summarize(path):
    """Summarize the log likelihood ratios over all seeds."""
    with open(path) as stream:
        rows = [json.loads(row) for row in stream]
    if not rows or len(rows) != len({r["seed"] for r in rows}):
        raise ValueError("Missing or duplicated seeds")
    errors = np.abs([r["whittle_minus_exact_log_ratios"] for r in rows])
    assert errors.shape == (len(rows), 8)
    metrics = (
        "package_max_error_in_sigma",
        "max_abs_logdet_error",
        "max_abs_delta_freq_exact",
        "whittle_minus_exact_logdet",
        "whittle_minus_exact_log_density_at_truth",
    )
    print(
        json.dumps(
            dict(
                trials=errors.size,
                abs_whittle_error_p50_p95_max=np.percentile(
                    errors, [50, 95, 100]
                ).tolist(),
                maxima={k: max(abs(r[k]) for r in rows) for k in metrics},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--correlations",
        action="store_true",
        help="Check the PSD across the 100 injection bands, without sampling.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[9, 0, 53])
    parser.add_argument("--summarize", metavar="JSONL")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
        raise SystemExit
    grid = study._make_grid()
    assert grid["n_total"] == 131072 and study.NT == 32
    if args.correlations:
        print(json.dumps(population_correlations(grid)))
        raise SystemExit
    jgb = study.make_jgb(grid)
    for seed in args.seeds:
        print(json.dumps(check(seed, grid, jgb)), flush=True)
