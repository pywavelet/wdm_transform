"""Batched Wilson coefficients.

Meyer uses (batch, nt, nf). Column zero interleaves DC(2k), Nyquist(2k)
in consecutive pairs. Columns 1:nf hold the interior coefficients. Use
``wdm.grid`` for physical channels. The separate modified Gaussian transform
retains its original (batch, nt, nf + 1) layout and scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Literal

from .._window_spec import resolve_window
from ..backends import Backend, get_backend
from ..layout import unpack_wdm
from ..transforms import (
    from_freq_to_wdm,
    from_time_to_wdm,
    from_wdm_to_freq,
    from_wdm_to_time,
)
from ..windows import validate_transform_shape, validate_window_parameter
from .series import FrequencySeries, TimeSeries


def _validate_gaussian_time_bins(window: str, nt: int) -> None:
    if window == "gaussian" and (
        isinstance(nt, bool) or not isinstance(nt, Integral) or nt < 2 or nt % 2
    ):
        raise ValueError("Gaussian nt must be a positive even integer.")


@dataclass(frozen=True)
class WDM:
    """Real-valued Wilson coefficients together with transform metadata.

    Parameters
    ----------
    coeffs : array
        Meyer packed coefficients of shape (nt, nf) or (batch, nt, nf).
        Pass plotting grids through pack_wdm first. Gaussian takes nf+1 columns.
    dt : float
        Sampling interval of the original time-domain signal.
    a : float
        Window roll-off parameter (default 1/3).
    d : float
        Reserved window parameter (default 1, currently unused).
    backend : Backend
        Array backend used for computation.
    window : {"meyer", "gaussian"}, keyword-only
        Window family used to compute the coefficients. Gaussian means the
        orthogonalized modified-Gaussian Wilson window, not a raw taper.
    nu : float or None, keyword-only
        Gaussian shape parameter; defaults to 0.5 for Gaussian and must be
        omitted for Meyer.
    support : int or None, keyword-only
        Gaussian half-band spacings retained on each side of the window
        center. Defaults to ``min(16, nf)`` and must be omitted for Meyer.

    Notes
    -----
    The inverse always uses these originating window parameters. Changing
    basis requires reconstructing and transforming again; changing metadata
    alone does not convert the coefficients to another basis. The default
    ``a=1/3`` and ``d=1`` are ignored for Gaussian; other values are rejected.
    """

    coeffs: Any
    dt: float
    a: float = 1.0 / 3.0
    d: float = 1.0
    backend: Backend = field(default_factory=get_backend)
    window: Literal["meyer", "gaussian"] = field(default="meyer", kw_only=True)
    nu: float | None = field(default=None, kw_only=True)
    support: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        backend = get_backend(self.backend)
        coeffs = backend.asarray(self.coeffs)
        if coeffs.dtype.kind == "c":
            raise ValueError("Wilson coefficients must be real.")
        coeffs = coeffs.astype(backend.xp.float64, copy=False)

        if coeffs.ndim not in (2, 3):
            raise ValueError("WDM coeffs must be a two- or three-dimensional array.")
        if self.dt <= 0:
            raise ValueError("dt must be positive.")
        if coeffs.ndim == 2:
            coeffs = coeffs[None, :, :]

        nt, ncols = (int(dim) for dim in coeffs.shape[-2:])
        nf = ncols - int(self.window == "gaussian")
        if self.window == "meyer" and ncols % 2:
            raise ValueError(
                "nt and nf must both be even for packed Meyer coefficients. "
                "Use pack_wdm for plotting grids or convert_legacy_wdm for v0.6."
            )
        _validate_gaussian_time_bins(self.window, nt)
        validate_transform_shape(nt, nf)
        spec = resolve_window(self.window, self.nu, self.support, nf, self.a, self.d)
        if spec.window == "meyer":
            validate_window_parameter(self.a)

        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "coeffs", coeffs)
        object.__setattr__(self, "window", spec.window)
        object.__setattr__(self, "nu", spec.nu)
        object.__setattr__(self, "support", spec.support)

    def __repr__(self) -> str:
        return (
            "WDM("
            f"batch_size={self.batch_size}, nt={self.nt}, nf={self.nf}, n={self.n}, "
            f"dt={self.dt}, df={self.df}, fs={self.fs}, nyquist={self.nyquist}, "
            f"delta_t={self.delta_t}, delta_f={self.delta_f}, "
            f"duration={self.duration}, a={self.a}, d={self.d}, "
            f"window={self.window!r}, nu={self.nu}, support={self.support}"
            ")"
        )

    @classmethod
    def from_time_series(
        cls,
        series: TimeSeries,
        *,
        nt: int,
        a: float = 1.0 / 3.0,
        d: float = 1.0,
        backend: str | Backend | None = None,
        window: Literal["meyer", "gaussian"] = "meyer",
        nu: float | None = None,
        support: int | None = None,
    ) -> "WDM":
        """Compute Wilson coefficients of a time-domain signal.

        Parameters
        ----------
        series : TimeSeries
            Input signal.  Its length must be divisible by ``nt``.
        nt : int
            Number of WDM time bins (must be even).
        a : float
            Window roll-off parameter.
        d : float
            Reserved (unused).
        backend : str, Backend, or None
            Override backend; defaults to the series' backend.
        window : {"meyer", "gaussian"}
            Window family. Meyer preserves the historical default.
        nu : float or None
            Gaussian shape parameter (default 0.5); omitted for Meyer.
        support : int or None
            Gaussian support in half-band spacings (default ``min(16, nf)``).
            Small ``nf`` can limit reconstruction accuracy.
        """
        resolved_backend = get_backend(backend or series.backend)
        _validate_gaussian_time_bins(window, nt)
        if not isinstance(nt, Integral) or nt <= 0:
            raise ValueError("nt must be a positive integer.")
        if series.n % nt != 0:
            raise ValueError(
                f"TimeSeries length {series.n} is not divisible by nt={nt}."
            )
        nf = series.n // nt
        spec = resolve_window(window, nu, support, nf, a, d)
        coeffs = from_time_to_wdm(
            series.data,
            nt=nt,
            nf=nf,
            a=a,
            d=d,
            dt=series.dt,
            backend=resolved_backend,
            window=spec.window,
            nu=spec.nu,
            support=spec.support,
        )
        return cls(
            coeffs=coeffs,
            dt=series.dt,
            a=a,
            d=d,
            backend=resolved_backend,
            window=spec.window,
            nu=spec.nu,
            support=spec.support,
        )

    @classmethod
    def from_frequency_series(
        cls,
        series: FrequencySeries,
        *,
        nt: int,
        a: float = 1.0 / 3.0,
        d: float = 1.0,
        backend: str | Backend | None = None,
        window: Literal["meyer", "gaussian"] = "meyer",
        nu: float | None = None,
        support: int | None = None,
    ) -> "WDM":
        """Compute the forward WDM transform from a frequency-domain signal.

        Any non-Hermitian component of ``series`` is discarded so the result
        matches applying the WDM transform to ``real(ifft(series.data))``.

        Parameters
        ----------
        series : FrequencySeries
            Input spectrum.  Its length must be divisible by ``nt``.
        nt : int
            Number of WDM time bins (must be even).
        a : float
            Window roll-off parameter.
        d : float
            Reserved (unused).
        backend : str, Backend, or None
            Override backend; defaults to the series' backend.
        window : {"meyer", "gaussian"}
            Window family. Meyer preserves the historical default.
        nu : float or None
            Gaussian shape parameter (default 0.5); omitted for Meyer.
        support : int or None
            Gaussian support in half-band spacings (default ``min(16, nf)``).
            Small ``nf`` can limit reconstruction accuracy.
        """
        resolved_backend = get_backend(backend or series.backend)
        _validate_gaussian_time_bins(window, nt)
        if not isinstance(nt, Integral) or nt <= 0:
            raise ValueError("nt must be a positive integer.")
        if series.n % nt != 0:
            raise ValueError(
                f"FrequencySeries length {series.n} is not divisible by nt={nt}."
            )
        nf = series.n // nt
        spec = resolve_window(window, nu, support, nf, a, d)
        coeffs = from_freq_to_wdm(
            series.data,
            nt=nt,
            nf=nf,
            a=a,
            d=d,
            dt=series.dt,
            backend=resolved_backend,
            window=spec.window,
            nu=spec.nu,
            support=spec.support,
        )
        return cls(
            coeffs=coeffs,
            dt=series.dt,
            a=a,
            d=d,
            backend=resolved_backend,
            window=spec.window,
            nu=spec.nu,
            support=spec.support,
        )

    @property
    def nt(self) -> int:
        """Number of WDM time bins."""
        return int(self.coeffs.shape[-2])

    @property
    def nf(self) -> int:
        """Number of frequency intervals (there are nf-1 interior channels)."""
        return int(self.coeffs.shape[-1]) - int(self.window == "gaussian")

    @property
    def grid(self) -> Any:
        """Physical (batch, nt, nf+1) grid, with zero odd edge rows for Meyer."""
        if self.window == "gaussian":
            return self.coeffs
        return unpack_wdm(self.coeffs, backend=self.backend)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the stored coefficient array."""
        return tuple(int(dim) for dim in self.coeffs.shape)

    @property
    def batch_size(self) -> int | None:
        """Leading batch size."""
        return int(self.coeffs.shape[0])

    @property
    def n(self) -> int:
        """Total number of time-domain samples represented by this transform."""
        return self.nt * self.nf

    @property
    def df(self) -> float:
        """Fourier-bin spacing of the underlying original signal.

        This is the discrete-Fourier spacing implied by the original sample
        cadence. For the WDM frequency-grid spacing, use :attr:`delta_f`.
        """
        return 1.0 / (self.nt * self.nf * self.dt)

    @property
    def fs(self) -> float:
        """Sampling frequency of the underlying original time series."""
        return 1.0 / self.dt

    @property
    def nyquist(self) -> float:
        """Nyquist frequency of the underlying original signal.

        This is also the frequency of the highest WDM channel,
        ``freq_grid[-1]``.
        """
        return 0.5 * self.fs

    @property
    def delta_t(self) -> float:
        """Spacing of the WDM time grid.

        Each WDM time bin spans ``nf * dt`` in the original sampling.
        For the underlying original sample spacing, use :attr:`dt`.
        """
        return self.nf * self.dt

    @property
    def delta_f(self) -> float:
        """Spacing of the WDM frequency grid.

        This is the spacing between adjacent WDM channels. For the underlying
        Fourier-bin spacing of the original signal, use :attr:`df`.
        """
        return 1.0 / (2.0 * self.delta_t)

    @property
    def duration(self) -> float:
        """Total signal duration ``nt * delta_t`` represented by this transform.

        Equivalently, this is ``nt * nf * dt``. This convention matches the
        transform construction and is not the same as ``time_grid[-1] - time_grid[0]``.
        """
        return self.nt * self.delta_t

    @property
    def time_grid(self) -> Any:
        """WDM time-grid coordinates ``arange(nt) * delta_t``."""
        return self.backend.xp.arange(self.nt) * self.delta_t

    @property
    def freq_grid(self) -> Any:
        """WDM frequency-grid coordinates ``arange(nf + 1) * delta_f``."""
        return self.backend.xp.arange(self.nf + 1) * self.delta_f

    @property
    def dc_channel(self) -> Any:
        """DC edge-channel coefficients (m = 0)."""
        if self.window == "meyer":
            return self.coeffs[..., ::2, 0]
        return self.coeffs[..., 0]

    @property
    def nyquist_channel(self) -> Any:
        """Nyquist edge-channel coefficients (m = nf)."""
        if self.window == "meyer":
            return self.coeffs[..., 1::2, 0]
        return self.coeffs[..., self.nf]

    def to_time_series(self) -> TimeSeries:
        """Reconstruct the time-domain signal via the inverse WDM transform."""
        recovered = from_wdm_to_time(
            self.coeffs,
            a=self.a,
            d=self.d,
            dt=self.dt,
            backend=self.backend,
            window=self.window,
            nu=self.nu,
            support=self.support,
        )
        return TimeSeries(recovered, dt=self.dt, backend=self.backend)

    def to_frequency_series(self) -> FrequencySeries:
        """Reconstruct the frequency-domain signal from the Gabor atom expansion."""
        recovered = from_wdm_to_freq(
            self.coeffs,
            dt=self.dt,
            a=self.a,
            d=self.d,
            backend=self.backend,
            window=self.window,
            nu=self.nu,
            support=self.support,
        )
        return FrequencySeries(recovered, df=self.df, backend=self.backend)

    def plot(self, **kwargs: Any) -> tuple[Any, Any]:
        """Plot the WDM coefficient grid using the shared plotting helper."""
        from ..plotting import plot_wdm_grid

        return plot_wdm_grid(self, **kwargs)
