"""Dense finite Wilson basis and coherent-filter checks, independent of the API.

The production FFT routines require even nt and nf. These small projections
also check the mathematical extension to odd nf, including the edge-only case.
"""

import numpy as np


def analysis(nt, nf, a):
    size = nt * nf
    ell = np.arange(size)
    h = nt // 2

    def window(offset):
        distance = np.abs((offset + size // 2) % size - size // 2) / h
        z = np.clip((distance - a) / (1 - 2 * a), 0, 1)
        return np.where(z == 1, 0, np.cos(np.pi * z / 2)) / np.sqrt(h)

    rows = []
    for j in range(nt):
        for col in range(nf):
            m = nf if col == 0 and j % 2 else col
            n = j - 1 if m == nf and nf % 2 == 0 else j
            edge = m in (0, nf)
            if edge:
                assert (n + m) % 2 == 0
            c = 1j if (m + n) % 2 else 1
            carrier = (-1) ** (n * m) * np.exp(-2j * np.pi * ell * n / nt)
            atom = carrier * (
                c * window(ell - m * h) + np.conj(c) * window(ell + m * h)
            )
            rows.append(atom.conj() / (2 if edge else np.sqrt(2)))
    return np.array(rows)


def check():
    rng = np.random.default_rng(42)
    worst_gram = worst_filter = 0.0
    for nt in (2, 6, 8, 12, 16):
        for nf in range(1, 9):
            size = nt * nf
            for a in (0.2, 1 / 3, 0.4):
                g = analysis(nt, nf, a)
                worst_gram = max(worst_gram, np.max(abs(g @ g.conj().T - np.eye(size))))
                # Transform both template and data, and rotate the full covariance.
                x, h = np.fft.fft(rng.normal(size=(2, size)), norm="ortho")
                d = 1 + 4 * np.abs(np.fft.fftfreq(size))
                w, u = g @ x, g @ h
                assert max(abs(w.imag).max(), abs(u.imag).max()) < 2e-12
                c = (g * d) @ g.conj().T
                f = np.vdot(h, x / d) / np.sqrt(np.vdot(h, h / d).real)
                v = np.linalg.solve(c, u)
                z = np.vdot(v, w) / np.sqrt(np.vdot(v, u).real)
                worst_filter = max(worst_filter, abs(f - z))
    print(f"Max absolute Gram error {worst_gram:.3g}, filter error {worst_filter:.3g}")
    assert max(worst_gram, worst_filter) < 2e-12


if __name__ == "__main__":
    check()
