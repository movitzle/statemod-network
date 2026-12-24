"""
spike-train statistics of a population (spike times in ms), used by the
criteria of circuits/desynch and circuits/full
"""
import numpy as np


def cv2(i, t, t0, t1):
    """
    mean CV2 (Holt et al. 1996) of the spike trains, pooled over all pairs of
    consecutive ISIs within [t0, t1] (ms): 2|I2 - I1|/(I2 + I1), ~1 for Poisson,
    0 for regular firing, insensitive to slow rate changes; and the number of pairs
    """
    keep = (t >= t0) & (t <= t1)
    i, t = i[keep], t[keep]
    order = np.lexsort((t, i))
    i, t = i[order], t[order]
    isi, same = np.diff(t), i[1:] == i[:-1]     # ISIs, within a neuron
    I1, I2 = isi[:-1], isi[1:]
    ok = same[:-1] & same[1:] & (I1+I2 > 0)     # consecutive ISIs of one neuron
    if not ok.any():
        return np.nan, 0
    return float(np.mean(2*np.abs(I2[ok]-I1[ok])/(I2[ok]+I1[ok]))), int(ok.sum())


def count_correlation(t, N, t0, t1, bin_):
    """
    mean pairwise spike-count correlation estimated from the population counts
    in bins of bin_ (ms): c = (F - 1)/(N - 1), F = var/mean of the counts (Fano
    factor), from var(sum) = N var_i (1 + (N-1) c) with Poisson-like neurons
    (var_i = mean_i); ~0 for independent neurons, slow co-modulations included
    """
    counts = np.histogram(t, bins=np.arange(t0, t1+bin_/2, bin_))[0]
    if counts.mean() == 0:
        return np.nan
    return float((counts.var()/counts.mean()-1)/(N-1))
