"""
Optuna search for the slow-oscillation regime of the `baseline.py` network,
varying the indegrees K_<pre>_<post> and the BgExc rate (weights fixed).

`scan` (slow-oscill-v6, criterion `EnvelopeCriterion`; v5 was aborted: its
violations drove TPE into silent networks): a sustained L5Exc
oscillation near 3 Hz, whose phase may drift, rather than bursts: the 2-4 Hz
wavelet envelope of the L5Exc mean V and rate stays within an interval, the
fluctuations of both are mostly in the band, rates below RATE_MAX, V above
-85 mV.
`scan_v4` (slow-oscill-v4, criterion `OscillCriterion`): L5Exc with > 8 mV
peak-to-peak in 2-7 Hz (band-passed mean V), kept to analyze that study
(and v3: `scan_v4.STUDY_PREFIX = 'slow-oscill-v3'`).
The generic scan is in src/statemod_network/scan.py.

    uv run circuits/oscill/optuna_scan.py run --hours 10 --workers 36   # qmc
    uv run circuits/oscill/optuna_scan.py run --hours 4 --sampler tpe
    uv run circuits/oscill/optuna_scan.py show            # counts, best hits, hit ranges
    uv run circuits/oscill/optuna_scan.py summary --save  # -> data/optuna/<study>-summary.png
    uv run circuits/oscill/optuna_scan.py projections --save [--style dark]
    uv run circuits/oscill/optuna_scan.py best 3 --save   # V traces of the 3 largest hits
    uv run circuits/oscill/optuna_scan.py trial w03:12    # re-run one trial
"""
import sys, pathlib

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, welch
from brian2 import ms, Hz, nS, pA

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'prelim'))  # snd_utils, used by baseline.py
from baseline import Model
from statemod_network.scan import Scan, Criterion, AfferentRate, CellParam, all_indegrees
from statemod_network.wavelet import band_envelope, edge_duration, envelope_condition


class OscillCriterion(Criterion):
    """
    a synchronous oscillation of the membrane potential of TARGET_POPS with a
    peak-to-peak amplitude > AMP_MIN in BAND, in a physiological regime

    Measures (per population), after the initial transient:
        amp  : peak-to-peak amplitude of the BAND-passed mean V (mean over the
               recorded neurons, V clipped at VT; 2 x median Hilbert envelope)
        freq : peak frequency of the mean-V power spectrum (1-30 Hz)
        rate : population firing rate
        vlow : 1st percentile of single-neuron V
    score (maximized) = min over TARGET_POPS of amp, capped at AMP_MIN, 0 if runaway
    constraints (feasible when all <= 0):
        rate  : rate of every population below RATE_MAX
        vfloor: vlow of every population above V_FLOOR
        band  : peak frequency of TARGET_POPS in BAND
    hit = feasible and amp >= AMP_MIN for all TARGET_POPS
    """

    def __init__(self, target_pops=('L5Exc',), band=(2., 7.), amp_min=8.,
                 rate_max=None, v_floor=-85.):
        self.TARGET_POPS = list(target_pops)
        self.BAND = tuple(band)                 # Hz
        self.AMP_MIN = amp_min                  # mV peak-to-peak (also the score cap)
        self.RATE_MAX = dict(rate_max or {})    # {pop: Hz}
        self.V_FLOOR = v_floor                  # mV, 1st percentile of V
        self.CATEGORIES = {
            'runaway': 'runaway (stopped)',
            'rate': 'rate > RATE_MAX', 'vfloor': 'V below %g mV' % v_floor,
            'band': 'peak outside %g-%g Hz' % self.BAND,
            'small': 'amplitude < %g mV' % amp_min, 'hit': 'hit'}
        self.SCORE_LABEL = '%s amplitude (mV), capped at %g' % ('/'.join(self.TARGET_POPS), amp_min)

    def oscillation(self, V, dt, t_transient):
        """ peak-to-peak amplitude (mV) in BAND and peak frequency (Hz) of mean V """
        v = V[:, int(t_transient/dt):].mean(0)
        fs = 1e3/dt
        if len(v) < 2*fs or not np.all(np.isfinite(v)) or v.std() == 0:
            return 0., 0.  # stopped early (runaway), silent or corrupted
        v = v-v.mean()
        sos = butter(3, self.BAND, btype='band', fs=fs, output='sos')
        amp = 2*np.median(np.abs(hilbert(sosfiltfilt(sos, v))))
        f, P = welch(v, fs=fs, nperseg=min(len(v), int(2*fs)))
        cond = (f >= 1) & (f <= 30)
        return float(amp), float(f[cond][np.argmax(P[cond])])

    def measures(self, rec):
        BAND, TP = self.BAND, self.TARGET_POPS
        exploded = rec['exploded']
        m = dict(exploded=bool(exploded), amp={}, freq={}, rate={}, vlow={})
        for p, V in rec['V'].items():
            m['amp'][p], m['freq'][p] = self.oscillation(V, rec['dt'], rec['t_transient'])
            m['rate'][p] = float(rec['mean_rate'][p])
            v = V[:, int(rec['t_transient']/rec['dt']):]
            m['vlow'][p] = float(np.percentile(v, 1)) if v.size else 0.
        if exploded:
            m['violations'] = dict(band=1., rate=1., vfloor=1.)
        else:
            m['violations'] = dict(
                band=max(max(BAND[0]-m['freq'][p], m['freq'][p]-BAND[1], 0) for p in TP),
                rate=max(max(m['rate'][p]-self.RATE_MAX.get(p, np.inf), 0) for p in m['rate']),
                vfloor=max(max(self.V_FLOOR-m['vlow'][p], 0) for p in m['vlow']))
        m['score'] = 0. if exploded else min(min(m['amp'][p] for p in TP), self.AMP_MIN)
        return m

    def hit(self, m):
        return self.feasible(m) and all(m['amp'][p] >= self.AMP_MIN for p in self.TARGET_POPS)

    def rank(self, m):
        """ hits ordered by their (uncapped) amplitude """
        return min(m['amp'][p] for p in self.TARGET_POPS)

    def describe(self, m, pops=None):
        if pops is None:   # progress report: amplitude of the targets
            return ', '.join('%s %.1fmV@%.1fHz' % (p, m['amp'][p], m['freq'][p])
                             for p in self.TARGET_POPS)
        return ', '.join('%s %.1fmV@%.1fHz %.1fHz' % (p, m['amp'][p], m['freq'][p], m['rate'][p])
                         for p in pops)

    def trial_title(self, m, pop):
        return '%.1f mV pk-pk @ %.1f Hz, %.1f Hz' % (m['amp'][pop], m['freq'][pop], m['rate'][pop])

    def decorate_trial(self, ax, pop):
        ax.axhline(self.V_FLOOR, color='tab:red', ls=':', lw=0.5)

    def summary_panel(self, fig, ax, T, sub):
        """ amplitude vs peak frequency of TARGET_POPS[0] (physiological trials) """
        pop = self.TARGET_POPS[0]
        s = sub[np.isin(T['category'][sub], ['band', 'small', 'hit'])]
        ax.axvspan(*self.BAND, color='tab:red', alpha=0.1)
        ax.axhline(self.AMP_MIN, color='tab:red', ls=':', lw=1)
        sc = ax.scatter(T['freq_%s' % pop][s], T['amp_%s' % pop][s],
                        c=np.log10(T['rate_%s' % pop][s]+0.01), s=1, cmap='viridis',
                        vmin=-1, vmax=np.log10(self.RATE_MAX.get(pop, 50)), rasterized=True)
        fig.colorbar(sc, ax=ax, label='log10 %s rate (Hz)' % pop)
        ax.set_xlabel('%s peak frequency (Hz)' % pop)
        ax.set_ylabel('%s %g-%g Hz amplitude (mV pk-pk)' % ((pop,)+self.BAND))
        ax.set_title('B. physiological trials', loc='left')


class EnvelopeCriterion(Criterion):
    """
    a sustained oscillation in BAND of TARGET_POPS (phase free to drift), in a
    physiological regime

    Signals (per population): the mean V (V clipped at VT) and the population
    rate, sampled every v_dt. Envelope: max over BAND of the modulus of the
    normalized Morlet transform (statemod_network.wavelet; ~A for A*cos).
    The transform starts after the transient (which would leak into the analysis
    through the wavelets' tails); the statistics leave out the truncated wavelets
    at both ends (edge_duration(BAND[0]), ~1 s at 2 Hz): tstop must leave
    several cycles.

    Measures (per population):
        env_<s>, env_<s>_sd : mean and s.d. of the envelope of s = V (mV), rate (Hz)
        ratio_<s>           : sqrt(2) sd(s) / mean(envelope), ~1 for a sinusoid
                              in BAND, >> 1 for brief bursts
        freq_<s>            : frequency of the largest time-averaged |W|
        rate, vlow          : mean rate (Hz), 1st percentile of single-neuron V (mV)
    constraints (feasible when all <= 0), over TARGET_POPS for ratio/envelope:
        rate     : rate of every population below RATE_MAX
        vfloor   : vlow of every population above V_FLOOR
        ratio    : ratio_<s> <= RATIO_MAX[s]; violation 1 - RATIO_MAX/ratio, in [0, 1],
                   1 for a silent signal (ratio inf)
        envelope : lo <= env - env_sd and env + env_sd <= hi, (lo, hi) = ENV_INTERVAL[s]
                   (violation divided by hi - lo: unitless; a silent signal has env = 0)
    The violations are on comparable scales, silent the worst: while no trial is
    feasible, TPE ranks the trials by the sum of their violations (with a fixed
    violation for silent trials, smaller than that of bursting ones, it drove
    the v5 scan into silent networks).
    hit = feasible
    score (maximized) = min over TARGET_POPS and signals of 1/ratio (band-ness,
    ~1 for a pure oscillation in BAND), 0 if runaway or too short
    """
    SIGNALS = ('V', 'rate')
    UNITS = {'V': 'mV', 'rate': 'Hz'}

    def __init__(self, target_pops=('L5Exc',), band=(2., 4.), n_freqs=9, w0=6.,
                 env_interval=None, ratio_max=None, rate_max=None, v_floor=-85.,
                 min_duration=1000.):
        self.TARGET_POPS = list(target_pops)
        self.BAND = tuple(band)                         # Hz
        self.N_FREQS, self.W0 = n_freqs, w0
        self.ENV_INTERVAL = dict(env_interval or {'V': (3., 8.), 'rate': (2., 10.)})
        self.RATIO_MAX = dict(ratio_max or {'V': 1.5, 'rate': 1.5})
        self.RATE_MAX = dict(rate_max or {})            # {pop: Hz}
        self.V_FLOOR = v_floor                          # mV, 1st percentile of V
        self.MIN_DURATION = min_duration                # ms, analyzed (else as runaway)
        self.CATEGORIES = {
            'runaway': 'runaway (stopped)',
            'rate': 'rate > RATE_MAX', 'vfloor': 'V below %g mV' % v_floor,
            'ratio': 'not in %g-%g Hz (bursts, noise)' % self.BAND,
            'envelope': 'envelope outside interval', 'hit': 'hit'}
        self.SCORE_LABEL = '%s band-ness, min of mean(env)/(√2 sd)' % '/'.join(self.TARGET_POPS)

    def edge(self):
        """ ms, left out at both ends of the trace """
        return edge_duration(self.BAND[0], self.W0)*1e3

    def signal_measures(self, x, dt, s):
        """ envelope measures of the signal s ('V' or 'rate') x (analyzed part), dt (ms) """
        freqs, W, env = band_envelope(x, dt*1e-3, self.BAND, self.N_FREQS, self.W0)
        e0, e1 = int(self.edge()/dt), len(x)-int(self.edge()/dt)
        x, W, env = x[e0:e1], W[:, e0:e1], env[e0:e1]
        # silent (flat signal: the envelope can still be > 0 from activity in the
        # cut edges, which would give ratio = 0) or corrupted
        if not np.all(np.isfinite(x)) or np.std(x) == 0 or np.mean(env) == 0:
            return dict(env=0., env_sd=0., ratio=np.inf, freq=0.), None
        c = envelope_condition(env, self.ENV_INTERVAL[s], signal=x, ratio_max=self.RATIO_MAX[s])
        return dict(env=c['mean'], env_sd=c['sd'], ratio=c['ratio'],
                    freq=float(freqs[np.argmax(W.mean(1))])), c

    def measures(self, rec):
        TP, dt = self.TARGET_POPS, rec['dt']
        i0 = int(rec['t_transient']/dt)  # the transform starts after the transient
        n = rec['V'][TP[0]].shape[1]-i0
        exploded = bool(rec['exploded']) or (n*dt-2*self.edge() < self.MIN_DURATION)
        m = dict(exploded=exploded, rate={}, vlow={})
        for s in self.SIGNALS:
            for key in ['env_%s', 'env_%s_sd', 'ratio_%s', 'freq_%s']:
                m[key % s] = {}
        conds = {}
        for p, V in rec['V'].items():
            m['rate'][p] = float(rec['mean_rate'][p])
            v = V[:, int(rec['t_transient']/dt):]
            m['vlow'][p] = float(np.percentile(v, 1)) if v.size else 0.
            if exploded:
                continue
            for s, x in [('V', V.mean(0)), ('rate', rec['rate'][p])]:
                sm, conds[(p, s)] = self.signal_measures(x[i0:], dt, s)
                m['env_%s' % s][p], m['env_%s_sd' % s][p] = sm['env'], sm['env_sd']
                m['ratio_%s' % s][p], m['freq_%s' % s][p] = sm['ratio'], sm['freq']
        m['violations'] = self.violations(m)
        if exploded:
            m['score'] = 0.
            return m
        score = np.inf
        for p in TP:
            for s in self.SIGNALS:
                r = m['ratio_%s' % s][p]
                score = min(score, 0. if conds[(p, s)] is None else 1/r if r > 0 else np.inf)
        m['score'] = float(score)
        return m

    def violations(self, m):
        """
        constraints of a trial from its measures, with the current thresholds
        (RATE_MAX, V_FLOOR, RATIO_MAX, ENV_INTERVAL): used when the trial runs, and
        by the analysis of stored trials, e.g. a study re-evaluated with a looser
        RATIO_MAX (no re-simulation; see the class docstring for the definitions)
        """
        if m['exploded']:
            return dict(rate=1., vfloor=1., ratio=1., envelope=1.)
        ratio_v, env_v = 0., 0.
        for p in self.TARGET_POPS:
            for s in self.SIGNALS:
                lo, hi = self.ENV_INTERVAL[s]
                r = m['ratio_%s' % s][p]
                if not np.isfinite(r):  # silent: ratio inf, envelope 0 (below the interval)
                    ratio_v, env_v = 1., max(env_v, lo/(hi-lo))
                    continue
                mean, sd = m['env_%s' % s][p], m['env_%s_sd' % s][p]
                if r > 0:
                    ratio_v = max(ratio_v, max(1-self.RATIO_MAX[s]/r, 0.))
                env_v = max(env_v, max(lo-(mean-sd), (mean+sd)-hi, 0)/(hi-lo))
        return dict(
            rate=float(max(max(m['rate'][p]-self.RATE_MAX.get(p, np.inf), 0) for p in m['rate'])),
            vfloor=float(max(max(self.V_FLOOR-m['vlow'][p], 0) for p in m['vlow'])),
            ratio=float(ratio_v), envelope=float(env_v))

    def describe(self, m, pops=None):
        def one(p):
            if p not in m['env_V']:
                return '%s %.1fHz' % (p, m['rate'][p])
            return '%s %.1f±%.1fmV (r %.1f) %.1f±%.1fHz (r %.1f) @%.1fHz, %.1fHz' % (
                p, m['env_V'][p], m['env_V_sd'][p], m['ratio_V'][p],
                m['env_rate'][p], m['env_rate_sd'][p], m['ratio_rate'][p],
                m['freq_V'][p], m['rate'][p])
        return ', '.join(one(p) for p in (pops or self.TARGET_POPS))

    def trial_title(self, m, pop):
        if pop not in m['env_V']:
            return '%.1f Hz' % m['rate'][pop]
        return 'env %.1f±%.1f mV, ratio %.1f @ %.1f Hz, %.1f Hz' % (
            m['env_V'][pop], m['env_V_sd'][pop], m['ratio_V'][pop], m['freq_V'][pop], m['rate'][pop])

    def decorate_trial(self, ax, pop):
        ax.axhline(self.V_FLOOR, color='tab:red', ls=':', lw=0.5)

    def summary_panel(self, fig, ax, T, sub):
        """ V envelope vs rate ratio of TARGET_POPS[0] (physiological trials) """
        pop = self.TARGET_POPS[0]
        s = sub[np.isin(T['category'][sub], ['ratio', 'envelope', 'hit'])]
        ax.axhspan(*self.ENV_INTERVAL['V'], color='tab:red', alpha=0.1)
        ax.axvline(self.RATIO_MAX['rate'], color='tab:red', ls=':', lw=1)
        sc = ax.scatter(np.clip(T['ratio_rate_%s' % pop][s], 0.5, 50), T['env_V_%s' % pop][s],
                        c=T['freq_V_%s' % pop][s], s=1, cmap='viridis',
                        vmin=self.BAND[0], vmax=self.BAND[1], rasterized=True)
        fig.colorbar(sc, ax=ax, label='%s peak freq. (Hz)' % pop)
        ax.set_xscale('log')
        ax.set_xlim(0.5, 50)   # silent rates (ratio inf) at the right edge
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ['0.5', '1', '2', '5', '10', '20', '≥50'])
        ax.minorticks_off()
        ax.set_xlabel('%s rate: √2 sd / mean envelope' % pop)
        ax.set_ylabel('%s mean V envelope (mV)' % pop)
        ax.set_title('B. physiological trials (red: targets)', loc='left')


RANGE = 6.   # parameters in [x/RANGE, x*RANGE] around the baseline value x

# varied: all the indegrees and the BgExc rate (the weights stay fixed),
# and from v7 the adaptation a, b of TcExc and b of L5Exc
def make_params(range_, adaptation=True):
    params = all_indegrees(Model, range_=range_) + [AfferentRate(Model, 'BgExc', range_=range_, name='BG_rate')]
    if adaptation:
        params += [CellParam(Model, 'TcExc', 'a', nS, range_=range_),
                   CellParam(Model, 'TcExc', 'b', pA, range_=range_),
                   CellParam(Model, 'L5Exc', 'b', pA, range_=range_)]
    return params


params = make_params(RANGE)
RATE_MAX = {'TcExc': 10., 'ReInh': 10., 'L5Exc': 5., 'L5Inh': 10.}  # Hz

criterion = EnvelopeCriterion(
    target_pops=['L5Exc'],
    band=(2., 4.),                                # Hz, an oscillation near 3 Hz
    env_interval={'V': (3., 8.), 'rate': (2., 10.)},   # mV, Hz: mean +/- s.d. of the envelope
    ratio_max={'V': 1.5, 'rate': 1.5},            # sqrt(2) sd(signal) / mean(envelope)
    rate_max=RATE_MAX,
    v_floor=-85.)                                 # mV, 1st percentile of V

# 6 s: ~4 s analyzed once the transient and the edges of the wavelets (~1 s each) are removed
scan = Scan(Model, 'slow-oscill-v7', params, criterion,
            tstop=6000*ms, t_transient=500*ms,
            n_record=20, v_dt=1*ms, max_rate=50*Hz, axis_range=RANGE)

criterion_v4 = OscillCriterion(
    target_pops=['L5Exc'],
    band=(2., 7.),          # Hz
    amp_min=8.,             # mV peak-to-peak (also the score cap)
    rate_max=RATE_MAX,
    v_floor=-85.)           # mV, 1st percentile of V

RANGE_V4 = 4.   # range of the v3 and v4 studies
scan_v4 = Scan(Model, 'slow-oscill-v4', make_params(RANGE_V4, adaptation=False), criterion_v4,
            tstop=3000*ms, t_transient=500*ms,
            n_record=20, v_dt=1*ms, max_rate=50*Hz, axis_range=RANGE_V4)

if __name__ == '__main__':
    scan.cli(__doc__)
