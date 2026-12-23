# Packed WDM forward timings

The tables record one Colab session with the PyPI release of
`wdm-transform==1.0.0`. Run the [notebook on Colab](https://colab.research.google.com/github/pywavelet/wdm_transform/blob/efffc7489944fbf61dd7114391d63eccd3bea6e9/docs/studies/benchmark_packed.ipynb)
with a T4 GPU to repeat both measurements. The notebook checks the
SHA-256 of the [benchmark](../benchmark_packed.py) before running it.

Both processes used Python 3.13.18, NumPy 2.4.6 and JAX 0.11.1 on the same
host. The CPU was an Intel Xeon at 2.00 GHz and the GPU was a Tesla T4.
The notebook uses the Colab image's own JAX and NumPy versions, which may
change. It never silently substitutes CPU timings for GPU results.

The input is a batch of three real Gaussian series (seed 42). For each
length from 2^11 through 2^21, we use 1024 time bins, a = 0.4, d = 1 and
dt = 1. The WDM input is the full complex128 FFT on the target device.
The output is a packed float64 array. Each mode has one untimed warmup
then seven wall-clock measurements with a wait for completed outputs.

| Mode | Measured operation |
| --- | --- |
| single | One Fourier-to-WDM projection |
| serial | Three separate projections of pre-split inputs |
| batch | One projection of all three series |
| fft | Separate full FFT of one real series |

Each CSV records the seven times in milliseconds, their median and the
maximum relative reconstruction error across the three spectra. The
speed-up is the median serial time divided by the median batch time.
The script also checks the batched coefficients against the three separate
projections. Device transfers, compilation and validation are outside the timer.

To plot the archived measurements, run
`python docs/studies/timings/plot.py --output runtimes.pdf` at the repository root.
Only NumPy and Matplotlib are needed. The plotter verifies the sampling
parameters, reconstruction bounds and individual medians before plotting.
