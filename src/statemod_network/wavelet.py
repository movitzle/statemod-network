"""
Continuous wavelet transform (Morlet), normalized so that the modulus gives
the amplitude of a sinusoid.

From github.com/yzerlaut/Network_State_Index (nsi/functions.py), with
`np.complex` (removed from numpy) replaced by `complex`.
"""
import numpy as np
from scipy import fft as sp_fft


def my_cwt(data, frequencies, dt, w0=6.):
    """
    wavelet transform with normalization to catch the amplitude of a sinusoid

    data: 1d array sampled every `dt`, frequencies: array (same unit as 1/dt)
    returns a complex array of shape (len(frequencies), len(data)):
    for A*cos(2*pi*f*t), |output| ~ A at frequency f (~5% above with w0=6)
    (the mean is removed with a sliding window of the wavelet's length)

    Same result as the original loop of `scipy.signal.convolve(..., mode='same')`,
    computed faster: sliding means by cumulative sum, and all the frequencies
    convolved at once with batched (multi-threaded) FFTs of a common size.
    """
    data = np.asarray(data, dtype=float)
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=float))
    N = len(data)
    wavelets = [np.conj(get_Morlet_of_right_size(f, dt, w0=w0)) for f in frequencies]
    lengths = [len(wv) for wv in wavelets]  # all odd: 2k+1
    nfft = sp_fft.next_fast_len(N + max(lengths) - 1)

    # data minus its sliding mean over each wavelet's length ('same' mode,
    # zero padding outside the data), one row per frequency
    csum = np.concatenate([[0.], np.cumsum(data)])
    i = np.arange(N)
    X = np.zeros((len(frequencies), nfft))
    W = np.zeros((len(frequencies), nfft), dtype=complex)
    for ind, (wv, L) in enumerate(zip(wavelets, lengths)):
        k = (L-1)//2
        sliding_mean = (csum[np.minimum(i+k+1, N)] - csum[np.maximum(i-k, 0)])/L
        X[ind, :N] = data - sliding_mean
        W[ind, :L] = wv

    # linear convolutions through the FFT (nfft >= N+L-1: no wrap-around)
    full = sp_fft.ifft(sp_fft.fft(X, axis=1, workers=-1)
                       * sp_fft.fft(W, axis=1, workers=-1),
                       axis=1, workers=-1)

    # 'same' mode: output index i is index i+k of the full convolution
    output = np.empty((len(frequencies), N), dtype=complex)
    for ind, (freq, L) in enumerate(zip(frequencies, lengths)):
        k = (L-1)//2
        output[ind] = full[ind, k:k+N]/norm_constant_th(freq, dt, w0=w0)
    return output


### MORLET WAVELET, definition, properties and normalization

def Morlet_Wavelet(t, f, w0=6.):
    x = 2.*np.pi*f*t
    output = np.exp(1j * x)
    output *= np.exp(-0.5 * ((x/w0) ** 2))  # (Normalization comes later)
    return output


def Morlet_Wavelet_Decay(f, w0=6.):
    return 2 ** .5 * (w0/(np.pi*f))


def get_Morlet_of_right_size(f, dt, w0=6., with_t=False):
    Tmax = Morlet_Wavelet_Decay(f, w0=w0)
    t = np.arange(-int(Tmax/dt), int(Tmax/dt)+1)*dt
    if with_t:
        return t, Morlet_Wavelet(t, f, w0=w0)
    else:
        return Morlet_Wavelet(t, f, w0=w0)


def norm_constant_th(freq, dt, w0=6.):
    # from theoretical calculus:
    n = (w0/2./np.sqrt(2.*np.pi)/freq)*(1.+np.exp(-w0**2/2))
    return n/dt


def compute_freq_envelope(signal, sampling_freq, freqs):
    """
    compute the frequency power using wavelet transform

    1. performs wavelet transform of the signal
    2. transform to envelope only (absolute value)
    3. take the maximum over the considered band
    """
    return np.max(np.abs(my_cwt(signal,
                                freqs,
                                1./sampling_freq)), axis=0)


def band_ratio(signal, envelope):
    """
    sqrt(2) * sd(signal) / mean(envelope): ~1 when the fluctuations of the
    signal are a sinusoid in the band of the envelope (whose s.d. is A/sqrt(2)),
    >> 1 when they are mostly outside the band (e.g. brief bursts)
    """
    return float(np.sqrt(2)*np.std(signal)/np.mean(envelope))


def envelope_condition(envelope, interval, signal=None, ratio_max=None):
    """
    is the envelope sustained within `interval` = (lo, hi), and (if `signal`
    and `ratio_max` are given) is the signal an oscillation in the band?

    conditions: lo <= mean - sd  and  mean + sd <= hi   (envelope)
                band_ratio(signal, envelope) <= ratio_max
    (signal and envelope over the same samples)

    returns dict(mean, sd, interval, ratio, ratio_max, ok, violation,
    ratio_violation), the violations >= 0:
      violation       = max(lo - (mean - sd), (mean + sd) - hi, 0), envelope's unit
      ratio_violation = max(ratio - ratio_max, 0)  (0 without ratio_max)
    """
    envelope = np.asarray(envelope)
    lo, hi = interval
    m, s = float(np.mean(envelope)), float(np.std(envelope))
    violation = max(lo-(m-s), (m+s)-hi, 0.)
    ratio = None if signal is None else band_ratio(signal, envelope)
    ratio_violation = 0. if (ratio is None or ratio_max is None) else max(ratio-ratio_max, 0.)
    return dict(mean=m, sd=s, interval=(lo, hi), ratio=ratio, ratio_max=ratio_max,
                ok=violation == 0. and ratio_violation == 0.,
                violation=violation, ratio_violation=ratio_violation)


def band_envelope(x, dt, band, n_freqs=9, w0=6.):
    """
    freqs, |W| (len(freqs), len(x)) and envelope (max of |W| over freqs) of the
    signal x sampled every dt, with n_freqs frequencies spanning band
    (dt in s and band in Hz, or any pair of inverse units)
    """
    freqs = np.linspace(band[0], band[1], n_freqs)
    W = np.abs(my_cwt(x, freqs, dt, w0=w0))
    return freqs, W, W.max(0)


def edge_duration(fmin, w0=6.):
    """
    duration (1/fmin unit) at each end of a trace where the wavelet of fmin is
    truncated: 2 s.d. of its gaussian, 2*w0/(2*pi*fmin) (~1 s at 2 Hz)
    """
    return 2*w0/(2*np.pi*fmin)
