"""
Optuna search on the full circuit (`baseline.py`, figures/Model-Drawing.svg):
the slow oscillation without arousal, and two desynchronized regimes as the
Arousal drive (onto VIP, RE and TC) steps up, varying all the indegrees
(including those of the background Bg onto every population), but the
periphery's (Periph -> TC, silent: reserved for the inputs).

Each trial simulates 20 s; the Arousal rate goes 0 -> 5 -> 10 Hz in two sigmoid
steps (500 ms width) at 5 s and 13 s (baseline.py). Target (`ArousalCriterion`),
for dExc:
  osc  (Arousal 0)       : slow oscillation (2-4 Hz envelope of the mean V)
  low  (Arousal 5 Hz)    : desynchronized at a low rate: 0.1-1 Hz, mean V in
                           [-70, -60] mV, 2-4 Hz envelope suppressed,
                           asynchronous (spike-count correlation), irregular (CV2)
  high (Arousal 10 Hz)   : desynchronized at a higher rate: 1-10 Hz, mean V
                           above -60 mV with narrow fluctuations (s.d. of the
                           single-neuron V < 4 mV), envelope suppressed,
                           asynchronous, irregular
  and, in both desynchronized phases, the other populations below RATE_MAX
The generic scan is in src/statemod_network/scan.py.

Bump the prefix (full-v2, ...) when baseline.py or the criterion change.

    uv run circuits/full/optuna_scan.py run --trials 1000 --workers 12   # qmc
    uv run circuits/full/optuna_scan.py run --hours 48 --sampler tpe --workers 36
    uv run circuits/full/optuna_scan.py show | summary --save | projections --save | best 3 | trial <id>
"""
import sys, pathlib

import numpy as np
from brian2 import ms, Hz

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from baseline import Model, AROUSAL_ONSETS, AROUSAL_WIDTH
from statemod_network.scan import Scan, Criterion, Indegree
from statemod_network.wavelet import band_envelope, edge_duration
from statemod_network.spikes import cv2, count_correlation

PHASES = ('osc', 'low', 'high')


class ArousalCriterion(Criterion):
    """
    TARGET_POPS oscillate without arousal (phase 'osc'), and fire asynchronous
    and irregular at a low rate (phase 'low'), then at a higher rate (phase
    'high'), as the arousal steps up

    Windows (ms), the steps being sigmoids at ONSETS of width WIDTH:
        osc : [t_transient + edge, ONSETS[0] - 3 WIDTH]
        low : [ONSETS[0] + 3 WIDTH, ONSETS[1] - 3 WIDTH]
        high: [ONSETS[1] + 3 WIDTH, end]
    (3 widths: the drive is within 5% of its level). The wavelet transform of
    the mean V starts after the transient; the envelope of the high phase stops
    one wavelet edge (edge_duration(BAND[0]), ~1 s at 2 Hz) before the end.

    Measures, per phase <ph> and population:
        rate_<ph>  : rate (Hz, from the spikes)
        vmean_<ph> : mean V of the recorded neurons (V clipped at VT, mV)
        vsd_<ph>   : s.d. of the V of each recorded neuron, averaged (mV)
        env_<ph>   : mean BAND envelope of the mean V (mV)
        sync_<ph>  : spike-count correlation, SYNC_BIN bins (count_correlation),
                     nan with fewer than MIN_SPIKES spikes
        cv2_<ph>   : CV2 of the ISIs, nan with fewer than MIN_PAIRS ISI pairs
    Constraints on TARGET_POPS (feasible when all <= 0), each violation in
    [0, 1], 1 for a silent target (nan sync or cv2), so that silent trials rank
    below the synchronous ones:
        oscill            : env_osc >= ENV_OSC_MIN; 1 - env/ENV_OSC_MIN
        rate_<ph>         : rate in RATE[ph] (1 - r/min below, 1 - max/r above)
        vmean_low         : vmean_low in V_INTERVAL; distance/width, capped at 1
        vmean_high        : vmean_high >= V_HIGH_MIN; distance/width of
                            V_INTERVAL, capped at 1
        vsd_high          : vsd_high <= VSD_MAX; 1 - VSD_MAX/vsd
        envelope_<ph>     : env <= ENV_MAX; 1 - ENV_MAX/env
        sync_<ph>         : sync <= SYNC_MAX; 1 - SYNC_MAX/sync
        irregular_<ph>    : cv2 >= CV2_MIN; 1 - cv2/CV2_MIN
    for ph in (low, high); and on the other populations:
        others            : rate <= RATE_MAX[pop] in low and high
    The violations are recomputed from the stored measures (`violations`): a
    study can be re-evaluated with other thresholds without re-simulating.
    hit = feasible
    score (maximized) = 1/(1 + sync/SYNC_MAX) of the targets, the worst of the
    two desynchronized phases; 0 if runaway or a (nearly) silent target
    """

    def __init__(self, onsets, width, target_pops=('dExc',), band=(2., 4.), n_freqs=9, w0=6.,
                 env_osc_min=2., env_max=1., sync_max=0.01, sync_bin=10., cv2_min=0.8,
                 min_pairs=50, min_spikes=200, v_interval=(-70., -60.),
                 v_high_min=-60., vsd_max=4., rate=None, rate_max=None):
        self.ONSETS = tuple(float(o) for o in onsets)   # ms
        self.WIDTH = float(width)                       # ms
        self.TARGET_POPS = list(target_pops)
        self.BAND = tuple(band)                 # Hz
        self.N_FREQS, self.W0 = n_freqs, w0
        self.ENV_OSC_MIN = env_osc_min          # mV, BAND envelope, osc phase
        self.ENV_MAX = env_max                  # mV, BAND envelope, desynchronized phases
        self.SYNC_MAX = sync_max                # spike-count correlation
        self.SYNC_BIN = sync_bin                # ms
        self.CV2_MIN = cv2_min
        self.MIN_PAIRS = min_pairs              # ISI pairs needed for cv2
        self.MIN_SPIKES = min_spikes            # spikes needed for sync
        self.V_INTERVAL = tuple(v_interval)     # mV, mean V of the low phase
        self.V_HIGH_MIN = v_high_min            # mV, mean V of the high phase
        self.VSD_MAX = vsd_max                  # mV, s.d. of single-neuron V, high phase
        self.RATE = dict(rate or {'low': (0.1, 1.), 'high': (1., 10.)})   # Hz, targets
        self.RATE_MAX = dict(rate_max or {})    # {pop: Hz}, other populations
        env = '%g-%g Hz env' % self.BAND
        self.CATEGORIES = {'runaway': 'runaway (stopped)',
                           'oscill': 'osc: no oscillation (env < %g mV)' % env_osc_min}
        for ph in ('low', 'high'):
            self.CATEGORIES.update({
                'rate_%s' % ph: '%s: rate outside %g-%g Hz' % ((ph,)+self.RATE[ph]),
                **({'vmean_low': 'low: mean V outside %g/%g mV' % self.V_INTERVAL}
                   if ph == 'low' else
                   {'vmean_high': 'high: mean V < %g mV' % v_high_min,
                    'vsd_high': 'high: V s.d. > %g mV' % vsd_max}),
                'envelope_%s' % ph: '%s: %s > %g mV' % (ph, env, env_max),
                'sync_%s' % ph: '%s: synchronous (c > %g)' % (ph, sync_max),
                'irregular_%s' % ph: '%s: regular (CV2 < %g)' % (ph, cv2_min)})
        self.CATEGORIES.update({'others': 'other populations above RATE_MAX', 'hit': 'hit'})
        self.SCORE_LABEL = '%s asynchrony, 1/(1 + c/%g)' % ('/'.join(self.TARGET_POPS), sync_max)

    def edge(self):
        """ ms, wavelet truncation at each end of the trace """
        return edge_duration(self.BAND[0], self.W0)*1e3

    def windows(self, t0, t1):
        """ {phase: (start, end)} (ms) given the analyzed interval [t0, t1] """
        (o1, o2), w = self.ONSETS, 3*self.WIDTH
        return dict(osc=(t0+self.edge(), o1-w), low=(o1+w, o2-w), high=(o2+w, t1))

    def envelope(self, x, dt):
        """ BAND envelope of x (sampled every dt ms), zeros for a flat signal """
        if not np.all(np.isfinite(x)) or np.std(x) == 0:
            return np.zeros(len(x))
        return band_envelope(x, dt*1e-3, self.BAND, self.N_FREQS, self.W0)[2]

    def measures(self, rec):
        dt, t0 = rec['dt'], rec['t_transient']
        t1 = rec.get('t_stop', rec['t'][-1]+dt)
        exploded = bool(rec['exploded'])
        W = self.windows(t0, t1)
        i0 = int(t0/dt)
        t = rec['t'][i0:]
        m = dict(exploded=exploded)
        for ph in PHASES:
            for q in ('rate', 'vmean', 'vsd', 'env', 'sync', 'cv2'):
                m['%s_%s' % (q, ph)] = {}
        for p, V in rec['V'].items():
            v = V[:, i0:]
            ii, ts = rec['spikes'][p]
            N = rec['N'][p]
            env = None if exploded else self.envelope(v.mean(0), dt)
            for ph, (a, b) in W.items():
                inw = (ts >= a) & (ts < b)
                m['rate_%s' % ph][p] = float(inw.sum()/N/max(b-a, dt)*1e3)
                sel = (t >= a) & (t < b)
                m['vmean_%s' % ph][p] = float(v[:, sel].mean()) if sel.any() else 0.
                m['vsd_%s' % ph][p] = float(v[:, sel].std(1).mean()) if sel.any() else 0.
                if exploded:
                    continue
                esel = sel & (t < t1-self.edge())
                m['env_%s' % ph][p] = float(env[esel].mean()) if esel.any() else 0.
                m['sync_%s' % ph][p] = (count_correlation(ts[inw], N, a, b, self.SYNC_BIN)
                                        if inw.sum() >= self.MIN_SPIKES else np.nan)
                c, npairs = cv2(ii, ts, a, b)
                m['cv2_%s' % ph][p] = c if npairs >= self.MIN_PAIRS else np.nan
        m['violations'] = self.violations(m)
        m['score'] = self.score(m)
        return m

    def violations(self, m):
        keys = [k for k in self.CATEGORIES if k not in ('runaway', 'hit')]
        if m['exploded']:
            return {k: 1. for k in keys}

        def above(x, cap):    # x <= cap; nan (silent) -> 1
            return 1. if not np.isfinite(x) else max(1-cap/x, 0.) if x > 0 else 0.

        def below(x, floor):  # x >= floor; nan (silent) -> 1
            return 1. if not np.isfinite(x) else max(1-x/floor, 0.)

        lo, hi = self.V_INTERVAL
        viol = {k: 0. for k in keys}
        for p in self.TARGET_POPS:
            viol['oscill'] = max(viol['oscill'], below(m['env_osc'][p], self.ENV_OSC_MIN))
            for ph in ('low', 'high'):
                r, (rmin, rmax) = m['rate_%s' % ph][p], self.RATE[ph]
                viol['rate_%s' % ph] = max(viol['rate_%s' % ph],
                                           below(r, rmin) if r < rmin else above(r, rmax))
                viol['envelope_%s' % ph] = max(viol['envelope_%s' % ph],
                                               above(m['env_%s' % ph][p], self.ENV_MAX))
                viol['sync_%s' % ph] = max(viol['sync_%s' % ph],
                                           above(m['sync_%s' % ph][p], self.SYNC_MAX))
                viol['irregular_%s' % ph] = max(viol['irregular_%s' % ph],
                                                below(m['cv2_%s' % ph][p], self.CV2_MIN))
            vm = m['vmean_low'][p]
            viol['vmean_low'] = max(viol['vmean_low'], min(max(lo-vm, vm-hi, 0)/(hi-lo), 1.))
            vm = m['vmean_high'][p]
            viol['vmean_high'] = max(viol['vmean_high'], min(max(self.V_HIGH_MIN-vm, 0)/(hi-lo), 1.))
            viol['vsd_high'] = max(viol['vsd_high'], above(m['vsd_high'][p], self.VSD_MAX))
        viol['others'] = max([above(m['rate_%s' % ph][p], self.RATE_MAX.get(p, np.inf))
                              for ph in ('low', 'high') for p in m['rate_low']
                              if p not in self.TARGET_POPS] or [0.])
        return {k: float(v) for k, v in viol.items()}

    def score(self, m):
        if m['exploded']:
            return 0.
        score = np.inf
        for p in self.TARGET_POPS:
            for ph in ('low', 'high'):
                s, c = m['sync_%s' % ph][p], m['cv2_%s' % ph][p]
                score = min(score, 0. if not (np.isfinite(s) and np.isfinite(c))
                            else 1/(1+max(s, 0)/self.SYNC_MAX))
        return float(score)

    def describe(self, m, pops=None):
        def one(p):
            if p not in m['env_osc']:
                return '%s %.2f/%.2f/%.2fHz' % ((p,)+tuple(m['rate_%s' % ph][p] for ph in PHASES))
            return ('%s osc env %.1fmV | low %.2fHz V %.1fmV env %.2fmV c %.3f CV2 %.2f'
                    ' | high %.2fHz V %.1f±%.1fmV env %.2fmV c %.3f CV2 %.2f') % (
                p, m['env_osc'][p], m['rate_low'][p], m['vmean_low'][p], m['env_low'][p],
                m['sync_low'][p], m['cv2_low'][p], m['rate_high'][p], m['vmean_high'][p],
                m['vsd_high'][p], m['env_high'][p],
                m['sync_high'][p], m['cv2_high'][p])
        return ', '.join(one(p) for p in (pops or self.TARGET_POPS))

    def trial_title(self, m, pop):
        rates = '/'.join('%.2f' % m['rate_%s' % ph][pop] for ph in PHASES)
        if pop not in m['env_osc']:
            return '%s Hz' % rates
        return '%s Hz | env %.1f/%.2f/%.2f mV | c %.3f/%.3f | CV2 %.2f/%.2f' % (
            rates, m['env_osc'][pop], m['env_low'][pop], m['env_high'][pop],
            m['sync_low'][pop], m['sync_high'][pop], m['cv2_low'][pop], m['cv2_high'][pop])

    def decorate_trial(self, ax, pop):
        for onset in self.ONSETS:
            ax.axvline(onset, color='tab:red', ls=':', lw=0.8)

    def summary_panel(self, fig, ax, T, sub):
        """ rate of TARGET_POPS[0] in the low vs high phase, colored by the worst sync """
        from matplotlib.patches import Rectangle
        pop = self.TARGET_POPS[0]
        s = sub[T['category'][sub] != 'runaway']
        (l0, l1), (h0, h1) = self.RATE['low'], self.RATE['high']
        ax.add_patch(Rectangle((l0, h0), l1-l0, h1-h0, color='tab:red', alpha=0.15, lw=0))
        sync = np.fmax(T['sync_low_%s' % pop][s], T['sync_high_%s' % pop][s])
        sc = ax.scatter(np.clip(T['rate_low_%s' % pop][s], 1e-2, None),
                        np.clip(T['rate_high_%s' % pop][s], 1e-2, None),
                        c=np.log10(np.clip(sync, 1e-4, None)), s=2,
                        cmap='viridis', vmin=-4, vmax=0, rasterized=True)
        fig.colorbar(sc, ax=ax, label='log10 %s count correlation (worst phase)' % pop)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('%s rate, low phase (Hz)' % pop)
        ax.set_ylabel('%s rate, high phase (Hz)' % pop)
        ax.set_title('B. non-runaway trials (red: target)', loc='left')


# all the indegrees but the periphery (Periph -> TC: silent, for the inputs):
# x1/4-x4 around the baseline (capped at the presynaptic N), the Arousal and
# background ones in K_DRIVE (N=100; Bg has a baseline of 0 but onto TC)
K_DRIVE = (1, 100)
params = [Indegree(Model, pre, post, low=K_DRIVE[0], high=K_DRIVE[1]) if pre in ('Arousal', 'Bg')
          else Indegree(Model, pre, post, range_=4.)
          for (pre, post) in Model['projections'] if pre != 'Periph']

RATE_MAX = {'TC': 10., 'RE': 20., 'sExc': 10., 'sPV': 20., 'VIP': 20., 'SST': 20.,
            'dPV': 20.}   # Hz, in the desynchronized phases

criterion = ArousalCriterion(
    onsets=[o/ms for o in AROUSAL_ONSETS], width=AROUSAL_WIDTH/ms,   # baseline.py
    target_pops=['dExc'],
    band=(2., 4.),           # Hz, the slow oscillation
    env_osc_min=2.,          # mV, 2-4 Hz envelope of the mean V, osc phase
    env_max=1.,              # mV, 2-4 Hz envelope of the mean V, low and high phases
    sync_max=0.01,           # spike-count correlation in 10 ms bins
    sync_bin=10.,            # ms
    cv2_min=0.8,             # CV2 of the ISIs (Poisson: 1)
    v_interval=(-70., -60.), # mV, mean V of the low phase
    v_high_min=-60.,         # mV, mean V of the high phase (lower bound)
    vsd_max=4.,              # mV, s.d. of the single-neuron V, high phase
    rate={'low': (0.1, 1.), 'high': (1., 10.)},   # Hz, dExc
    rate_max=RATE_MAX)

# 20 s (baseline.py): osc in [1.5, 3.5] s, low in [6.5, 11.5] s, high in [14.5, 20] s
scan = Scan(Model, 'full-v1', params, criterion,
            tstop=Model['tstop'], t_transient=500*ms,
            n_record=20, v_dt=1*ms, max_rate=50*Hz)


if __name__ == '__main__':
    scan.cli(__doc__)
