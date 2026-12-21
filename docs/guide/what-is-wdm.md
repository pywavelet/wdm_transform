# What Is The WDM Domain?

The Wilson–Daubechies–Meyer (WDM) transform is a discrete Wilson
time-frequency representation for a one-dimensional sampled signal. It
maps $N$ real samples to a packed grid of $N$ real coefficients indexed
by a time bin $n$ and a frequency channel $m$.

It sits between two familiar extremes:

- A time series tells you exactly *when* something happens, but not in which
  frequency band.
- An FFT tells you exactly *which* frequencies are present, but not when they
  are active.

A short-time Fourier transform partially closes this gap with a sliding
window, but imposes a fixed time–frequency resolution across the whole
record. The WDM imposes a fixed resolution too, but uses a smooth
compactly-supported Meyer window and a Wilson-basis pairing of positive and
negative frequencies, yielding **exactly orthonormal** retained atoms and an
**exact, closed-form inverse**.

## The Core Idea

WDM represents the signal with localized atoms $g_{nm}[\ell]$:

- $n = 0, \dots, N_t - 1$ indexes a time bin
- $m = 0, \dots, N_f$ indexes a frequency channel

Each coefficient $w_{nm}$ measures the projection of the signal onto the
atom centred at time bin $n$ and frequency channel $m$:

$$
w_{nm} = \sum_{\ell=0}^{N-1} \frac{\tilde x[\ell]}{\sqrt N}\, \tilde g_{nm}^{*}[\ell] .
$$

Here $\tilde x$ is the raw DFT. The unitary Fourier spectrum is
$X=\tilde x/\sqrt N$. The inverse sums $\tilde g_{nm}w_{nm}$ over retained
coordinates to recover $X$. The raw spectrum is $\sqrt N X$.

## Packed coordinates and plotting

Both $N_t$ and $N_f$ are even. Each interior channel contributes $N_t$
coefficients. DC and Nyquist each contribute $N_t/2$, giving $N=N_t N_f$
orthonormal coordinates. The first packed column alternates the two edges,
starting at DC. [API and migration](api-overview.md) gives exact indices.

The plotting grid `wdm.grid` expands the two edges and fills unused odd
edge rows with zeros. White Gaussian noise has independent coefficients in
the packed basis. Coloured noise can correlate distinct atoms. See
[Reconstruction and Inference](reconstruction-and-inference.md).

## Reading the plotting grid

- Moving horizontally changes the time-bin index $n$
- Moving vertically changes the channel index $m$
- Bright coefficients indicate that the signal resembles that localized
  oscillatory atom

In practice, narrow-band features often occupy only a few nearby WDM
channels, while transients stay localized in time instead of being
smeared across the entire FFT.

## Frequency Packetization Animation

The animation below shows one way to interpret the forward transform:

- start from the FFT of the data
- select one active WDM channel window at a time
- compute the corresponding coefficient column
- fill the plotting grid channel by channel

![WDM frequency packetization](../_static/wdm_freq_packetization.gif)

## Why This Matters

This view is useful when you want:

- better time localization than an FFT
- a structured coefficient grid that still supports exact reconstruction
- a domain where locally stationary noise has an approximately diagonal
  covariance, giving a WDM-Whittle likelihood that naturally accommodates
  slowly-varying spectra

For a full worked example with executable plots, see the walkthrough:

- [WDM Walkthrough](../examples/wdm_walkthrough.py)
