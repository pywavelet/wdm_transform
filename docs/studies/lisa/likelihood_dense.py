"""Independent finite WDM check. Run with NumPy only, without the package."""

import json

import numpy as np


def meyer(offset, nt, a=1 / 3):
    """Window on signed DFT-bin offsets, including the unit-norm factor."""
    z = (2 * np.abs(offset) / nt - a) / (1 - 2 * a)
    return np.sqrt(2 / nt) * np.where(z >= 1, 0, np.cos(0.5 * np.pi * np.maximum(z, 0)))


def packed_rows(nt=16, nf=8):
    """Direct analysis rows in packed order, on centered unitary FFT bins."""
    size = nt * nf
    ell = np.arange(-size // 2, size // 2)
    rows = []
    for i in range(nt):
        for j in range(nf):
            # Packed column 0 stores DC(2k), Nyquist(2k) on successive rows.
            n, m = (i, j) if j else (i - i % 2, nf * (i % 2))
            carrier = np.exp(-2j * np.pi * n * ell / nt)
            shift = m * nt // 2
            pos = meyer(ell - shift, nt)
            neg = meyer(ell + shift, nt)
            if m == 0:
                atom = carrier * pos
            elif m == nf:
                atom = carrier * (pos + neg)
            else:
                phase = 1j if (m + n) % 2 else 1
                atom = (
                    (-1) ** (m * n)
                    * carrier
                    * (phase * pos + phase.conjugate() * neg)
                    / np.sqrt(2)
                )
            rows.append(atom.conj())
    return ell, np.array(rows)


def logdet(a):
    """Real SPD log determinant by Cholesky."""
    return 2 * np.log(np.diag(np.linalg.cholesky(a))).sum()


def marginal(retained, excluded, diagonal):
    """Block precision and exact log determinant for orthonormal analysis rows.

    The complete covariance is U diag(diagonal) U^H, U = [retained; excluded].
    For complex rows the underlying observations are conjugate-symmetric.
    Only the excluded block needs a solve here.
    """
    rr = ((retained / diagonal) @ retained.conj().T).real
    re = ((retained / diagonal) @ excluded.conj().T).real
    ee = ((excluded / diagonal) @ excluded.conj().T).real
    corrected = rr - re @ np.linalg.solve(ee, re.T)
    return rr, corrected, np.log(diagonal).sum() + logdet(ee)


def test_marginal():
    nt, nf = 16, 8
    ell, rows = packed_rows(nt, nf)
    edge = np.arange(nt * nf) % nf == 0
    r, e = rows[~edge], rows[edge]
    assert (len(r), len(e)) == (112, 16)
    gram_error = np.linalg.norm(rows @ rows.conj().T - np.eye(len(rows)), np.inf)
    assert gram_error < 1e-11
    print(json.dumps(dict(retained=len(r), excluded=len(e), gram_inf=gram_error)))
    spectra = {
        "white": np.ones_like(ell, float),
        "slope": 1 + 4 * np.abs(ell) / 64,
        "line": 1 + 20 * np.exp(-0.5 * ((np.abs(ell) - 3) / 0.5) ** 2),
    }
    x = np.random.default_rng(42).normal(size=len(r))
    for name, d in spectra.items():
        covariance = (r * d) @ r.conj().T
        np.testing.assert_allclose(covariance.imag, 0, atol=1e-13)
        covariance = covariance.real
        exact = np.linalg.inv(covariance)
        naive, schur, ld = marginal(r, e, d)

        def error(j):
            return np.linalg.norm(j - exact, np.inf) / np.linalg.norm(exact, np.inf)

        # Compare normalized log densities in the same retained coordinates.
        norm = len(r) * np.log(2 * np.pi)
        dense_ld = logdet(covariance)
        logp = -0.5 * (norm + dense_ld + x @ np.linalg.solve(covariance, x))
        recovered = -0.5 * (norm + ld + x @ schur @ x)
        assert error(schur) < 1e-11
        assert abs(dense_ld - ld) < 1e-11
        assert abs(logp - recovered) < 1e-11
        np.testing.assert_allclose(
            error(naive),
            {"white": 0, "slope": 4.36e-4, "line": 0.314}[name],
            rtol=0.002,
            atol=1e-11,
        )
        print(
            json.dumps(
                dict(
                    model=name,
                    projected_rel_inf=error(naive),
                    corrected_rel_inf=error(schur),
                    abs_logdet_error=abs(dense_ld - ld),
                    abs_log_density_error=abs(logp - recovered),
                )
            )
        )


if __name__ == "__main__":
    test_marginal()
