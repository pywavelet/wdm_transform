# Windows And Atoms

The default Meyer transform has three ingredients.

- a smooth, compactly supported **Daubechies–Meyer frequency window** $\tilde\varphi$
- a **Wilson-basis pairing** of positive- and negative-frequency atoms
  through a phase factor $C_{nm}$
- a family of shifted, modulated atoms $\tilde g_{nm}$ in the discrete
  frequency domain

These are what make the coefficient grid interpretable and the retained
atoms exactly orthonormal.

`window="gaussian"` selects an orthogonalized modified-Gaussian window
with extended frequency support. The definitions and figures below describe
the default Meyer branch; see [Choosing a window](choosing-a-window.md) for
the time/frequency tradeoff, support convention and finite-tail error.

## The Daubechies–Meyer Window $\tilde\varphi$

The package uses the discrete frequency-domain window

$$
\tilde\varphi[\ell] = \sqrt{\tfrac{2}{N_t}}
\begin{cases}
1 & |\hat\ell| < A \\
\cos\!\left[\dfrac{\pi}{2}\!\left(\dfrac{|\hat\ell| - A}{B}\right)\right] & A \le |\hat\ell| < A + B \\
0 & \text{otherwise}
\end{cases}
$$

where $\hat\ell = \ell \cdot 2/N_t$ is the normalised frequency bin and

$$
B = 1 - 2A, \qquad A \in (0, 1/2) .
$$

So a single parameter $A$ controls the shape:

- $|\hat\ell| < A$ — flat passband
- $A \le |\hat\ell| < A + B$ — smooth cosine taper to zero
- $|\hat\ell| \ge A + B$ — exactly zero

In code this parameter is exposed as the `a` attribute of the
[`WDM`](../guide/api-overview.md) class. The default is `a = 1/3`. The
window is the $d = 1$ cosine-tapered member of the Meyer family; the
parameter $d$ is retained in the API for possible future
generalisations (e.g. $d = 4$ as in Cornish 2020 gives a flatter passband
at the cost of wider time-domain support).

### How $A$ Trades Off Time vs Frequency Localisation

- **Smaller $A$**: narrower flat passband, longer cosine taper and broader frequency support.
- **Larger $A$**: wider flat passband, shorter taper and a slower transition to negligible time-domain tails.

The figure below shows both effects side by side.

![Effect of the window parameter A](../_static/wdm_phi_parameter_comparison.png)

- Left panel: the cosine-tapered $\tilde\varphi$ shape in normalised
  frequency coordinates.
- Right panel: the implied time-domain envelope; this is what controls
  how localised each atom is in time.

## Shifted Windows Define The Channels

The same base window is shifted by $mN_t/2$ to define each channel $m$.
Adjacent compact Meyer windows overlap and obey a partition-of-unity property,
allowing exact reconstruction:

$$
\tilde\varphi^2[\ell] + \tilde\varphi^2[\ell - N_t/2] = \frac{2}{N_t}
$$

across each overlap region.

![Shifted WDM windows](../_static/wdm_shifted_windows.png)

## The Atoms $\tilde g_{nm}$

Let $h=N_t/2$ and use periodic frequency indices modulo $N$. Define $C_{nm}=1$
for even $n+m$ and $i$ otherwise. With $\kappa_m=1$ in the interior and
$1/\sqrt2$ at DC and Nyquist, the unitary Fourier atoms are

$$
\tilde g_{nm}[\ell]=\frac{\kappa_m}{\sqrt 2}(-1)^{nm}e^{-2\pi i n\ell/N_t}
\left(C_{nm}\tilde\varphi[\ell-mh]+C_{nm}^*\tilde\varphi[\ell+mh]\right).
$$

At the edges the two windows coincide. Odd $n+m$ gives zero, while even
$n+m$ gives a unit-norm lobe. Each edge has $N_t/2$ nonzero atoms.
For interiors, shifting to $\ell=mh+s$ cancels the global alternating sign
against the carrier. The fast transform selects the real or imaginary part
of the local inverse DFT, scaled by $\sqrt 2$ for an unnormalized sum on
the unitary spectrum. This yields $N$ orthonormal coordinates in all.

## Atom Shift Animation

Keeping one channel fixed and varying $n$ shifts the atom in time:

![WDM basis atom shift](../_static/wdm_basis_atom_shift.gif)

## Channel Shift Animation

Keeping one time bin fixed and varying $m$ shifts the atom in frequency:

![WDM channel shift](../_static/wdm_channel_shift.gif)

So, at a high level:

- changing $n$ at fixed $m$ moves an atom in time
- changing $m$ at fixed $n$ moves an atom in frequency

## Implementation Surface

The shared helpers that define these pieces live in:

- `wdm_transform.windows.phi_unit` — the dimensionless cosine taper
- `wdm_transform.windows.phi_window` — $\tilde\varphi$ as evaluated on the
  discrete frequency grid
- `wdm_transform.windows.cnm` — the phase factor $C_{nm}$
- `wdm_transform.windows.gnmf` — the full atom $\tilde g_{nm}$ in the
  periodic form above

The separate
`wdm_transform.windows_gaussian.gaussian_unit` and `gaussian_window` helpers
generate the modified-Gaussian samples on the host. For a dimensionless window
$\Phi_\nu$ with channel spacing one, the complete Wilson identity is

$$
\sum_p \Phi_\nu(u+p)\Phi_\nu(u+p+2j)=\delta_{j0}.
$$

The package taps $\sqrt{2/N_t}\,\Phi_\nu(2\ell/N_t)$ therefore have lattice
sum $(2/N_t)\delta_{j0}$. Checking only $j=0$ tests partition of unity;
nonzero shifts also need cancellation. Truncating Gaussian spectral support
leaves a controlled residual in both this identity and reconstruction.
