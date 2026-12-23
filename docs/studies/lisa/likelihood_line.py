"""Compare conditional amplitude posteriors with and without a narrow line."""

import numpy as np
from likelihood_lisa import basis, forward_wdm_band, study
from scipy.linalg import cho_factor, cho_solve


def posterior(products):
    """Posterior means and standard deviations in units of injected amplitude.

    The three columns in the noise-weighted products are the two waveform
    components and the data. Each scaled amplitude has prior N(0, 3**2).
    """
    precision = products[:2, :2] + np.eye(2) / 9
    mean = np.linalg.solve(precision, products[:2, 2])
    return mean, np.sqrt(np.diag(np.linalg.inv(precision)))


def compare(seed, grid, jgb, line_bin, factors):
    inj = study.injection_for_seed(seed, grid=grid, jgb=jgb)
    band, truth = inj["band"], inj["truth"]
    first, stop = band["band_start"], band["band_stop"]
    lo, hi = band["kmin_rfft"], band["kmax_rfft"]
    rows, _ = basis(first, stop, lo, hi)
    kwargs = study._wdm_kwargs(grid, band)
    centers = np.arange(first, stop) * (study.NT // 2) - lo
    assert lo < line_bin < hi and line_bin - lo not in centers
    signal = inj["signal_rfft"][:, lo:hi]
    noise = inj["data_rfft"][:, lo:hi] - signal
    templates = [
        study.gb_full_rfft_np(
            jgb, grid, truth["f0"], truth["fdot"], truth["A"], phase, truth["sky"]
        )[0][:, lo:hi]
        for phase in (0.0, np.pi / 2)
    ]
    reconstructed = (
        np.cos(truth["phi0"]) * templates[0] + np.sin(truth["phi0"]) * templates[1]
    )
    assert np.linalg.norm(signal - reconstructed) < 1e-11 * np.linalg.norm(signal)

    results = []
    for power in (1, 10):
        # The same standardized noise draw and signal are used in each pair.
        scale = np.ones_like(noise.real)
        scale[study.CHANNELS.index(0), line_bin - lo] = power
        data = signal + noise * np.sqrt(scale)
        variances = inj["psd_full"][:, lo:hi] * scale / (2 * grid["dt"])
        fourier = np.zeros((3, 3))
        exact = np.zeros_like(fourier)
        whittle = np.zeros_like(fourier)
        for c, v in enumerate(variances):
            z = np.stack((templates[0][c], templates[1][c], data[c]))
            x = np.concatenate((z.real, z.imag), axis=1).T * np.sqrt(
                2 / grid["n_total"]
            )
            w = np.column_stack(
                [np.asarray(forward_wdm_band(r, **kwargs)).ravel() for r in z]
            )
            pixels = np.tile(v[centers], study.NT)
            assert np.max(np.abs(w - rows @ x) / np.sqrt(pixels[:, None])) < 1e-10
            d = np.tile(v, 2)
            # Reuse the retained covariance factor for identical bands and PSDs.
            key = (first, stop, v.tobytes())
            if key not in factors:
                factors[key] = cho_factor((rows * d) @ rows.T)
            exact += w.T @ cho_solve(factors[key], w)
            whittle += w.T @ (w / pixels[:, None])
            fourier += x.T @ (x / d[:, None])

        mu, sd = posterior(exact)
        mu_f, sd_f = posterior(fourier)
        # These templates vanish at the patch boundaries, so both posterior
        # moments must agree even though the two data vectors differ in size.
        assert np.max(abs(mu - mu_f) / sd) < 1e-10
        assert np.max(abs(sd_f / sd - 1)) < 1e-10
        mu_w, sd_w = posterior(whittle)
        results.append((max(abs(mu_w - mu) / sd), max(abs(sd_w / sd - 1))))
    return results


if __name__ == "__main__":
    grid = study._make_grid()
    jgb = study.make_jgb(grid)
    line_bin = round(study.F0_REF * grid["t_obs"])
    print(f"Channel A, bin {line_bin}, {1000 * line_bin / grid['t_obs']:.9f} mHz")
    factors = {}
    results = np.array([compare(s, grid, jgb, line_bin, factors) for s in range(100)])
    for label, values in zip(("Smooth", "Line"), results.transpose(1, 0, 2)):
        shift, width = values.T
        print(label, "median and max mean shift (sigma)", np.median(shift), shift.max())
        print("max relative width change", width.max(), "above 1 sigma", sum(shift > 1))
