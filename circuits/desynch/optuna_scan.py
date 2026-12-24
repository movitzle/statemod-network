"""
Optuna search for a desynchronized regime of the slow-oscillation network
(`baseline.py`: `circuits/oscill/output.py` plus the reticular population
ReInh -> TcExc and the afferent ModExc), varying only the ModExc indegrees
K_ModExc_<pop> onto the populations of POPS (TcExc, ReInh; the others stay
at 0; weight and channel of ModExc as BgExc) and the BgExc indegrees
K_BgExc_<pop> onto TcExc, L5Exc and L5Inh (the last two added in baseline.py,
not yet in the oscill network); the other oscill parameters and ReInh -> TcExc
are fixed. The BgExc indegrees change the regime before the onset too: the
`oscill` constraint checks that it still oscillates.

Each trial simulates 12 s: the ModExc rate steps from 0 to MOD_rate (5 Hz) at
MOD_ONSET (5 s), smoothed by a sigmoid of width MOD_WIDTH (500 ms).
Target (`DesynchCriterion`), for L5Exc:
  before the onset, the slow oscillation is present (2-4 Hz envelope of the
  mean V above a floor);
  after the onset, low-rate, depolarized, asynchronous irregular firing:
    - slow band suppressed: 2-4 Hz wavelet envelope of the mean V below a cap
    - asynchronous: low spike-count correlation (population counts)
    - irregular: CV2 of the inter-spike intervals near 1 (Poisson)
    - depolarized: mean V in [-70, -60] mV
    - low rate: in [RATE_MIN, 1] Hz (other populations below RATE_MAX:
      20 Hz for the inhibitory L5Inh and ReInh, 10 Hz for TcExc)
The generic scan is in src/statemod_network/scan.py.

Bump the prefix (desynch-v2, ...) when baseline.py, the criterion below, or
circuits/oscill/output.py (re-exported trial) change.

    uv run circuits/desynch/optuna_scan.py run --trials 2000 --workers 12   # qmc
    uv run circuits/desynch/optuna_scan.py show
    uv run circuits/desynch/optuna_scan.py summary --save
    uv run circuits/desynch/optuna_scan.py projections --save
    uv run circuits/desynch/optuna_scan.py best 3 --save
    uv run circuits/desynch/optuna_scan.py trial w03:12
"""
import sys, pathlib

import numpy as np
from brian2 import ms, Hz

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from baseline import Model, MOD_ONSET, MOD_WIDTH
from statemod_network.scan import Scan, Criterion, Indegree
from statemod_network.wavelet import band_envelope, edge_duration
from statemod_network.spikes import cv2, count_correlation


class DesynchCriterion(Criterion):
    """
    TARGET_POPS oscillate before the onset of the modulation, and fire at a low
    rate, depolarized, asynchronous and irregular after it

    Windows (ms): the modulation is a sigmoid step at ONSET of width WIDTH
        before: [t_transient + edge, ONSET - 3 WIDTH]   (ModExc < 5% of its rate)
        after : [ONSET + 3 WIDTH, end]                   (ModExc > 95% of its rate)
    The wavelet transform of the mean V starts after the transient; its
    envelope statistics leave out the truncated wavelets at the end of the trace
    (edge_duration(BAND[0]), ~1 s at 2 Hz).

    Measures (per population):
        env_pre  : mean BAND envelope of the mean V before the onset (mV)
        rate_pre : rate before the onset (Hz)
        rate     : rate after the onset (Hz, from the spikes)
        vmean    : mean V of the recorded neurons after the onset (V clipped at VT, mV)
        vlow     : 1st percentile of single-neuron V after the transient (mV)
        env_V    : mean BAND envelope of the mean V after the onset (mV)
        sync     : spike-count correlation after the onset, SYNC_BIN bins
                   (count_correlation), nan with fewer than MIN_SPIKES spikes
        cv2      : CV2 of the ISIs after the onset (cv2), nan with fewer than
                   MIN_PAIRS ISI pairs
    constraints (feasible when all <= 0), on TARGET_POPS unless said; each
    violation is in [0, 1], 1 for a silent target (nan sync or cv2: too few
    spikes), so that silent trials rank below the bursting ones (see oscill v5):
        oscill   : env_pre >= ENV_PRE_MIN; 1 - env_pre/ENV_PRE_MIN
        rate     : RATE_MIN <= rate <= RATE_MAX[pop] for the targets
                   (1 - rate/RATE_MIN below, 1 - RATE_MAX/rate above),
                   rate <= RATE_MAX[pop] for the other populations
        vmean    : vmean in V_INTERVAL; violation = distance / width, capped at 1
        envelope : env_V <= ENV_MAX; 1 - ENV_MAX/env_V
        sync     : sync <= SYNC_MAX; 1 - SYNC_MAX/sync
        irregular: cv2 >= CV2_MIN; 1 - cv2/CV2_MIN
    hit = feasible
    score (maximized) = 1/(1 + sync/SYNC_MAX) of the targets (min), 1 for
    uncorrelated firing; 0 if runaway or a (nearly) silent target
    """

    def __init__(self, onset, width, target_pops=('L5Exc',), band=(2., 4.), n_freqs=9, w0=6.,
                 env_pre_min=2., env_max=1., sync_max=0.01, sync_bin=10., cv2_min=0.8,
                 min_pairs=50, min_spikes=200, v_interval=(-70., -60.), rate_min=0.1,
                 rate_max=None):
        self.ONSET, self.WIDTH = float(onset), float(width)   # ms
        self.TARGET_POPS = list(target_pops)
        self.BAND = tuple(band)                 # Hz
        self.N_FREQS, self.W0 = n_freqs, w0
        self.ENV_PRE_MIN = env_pre_min          # mV, BAND envelope before the onset
        self.ENV_MAX = env_max                  # mV, BAND envelope after the onset
        self.SYNC_MAX = sync_max                # spike-count correlation
        self.SYNC_BIN = sync_bin                # ms
        self.CV2_MIN = cv2_min
        self.MIN_PAIRS = min_pairs              # ISI pairs needed for cv2
        self.MIN_SPIKES = min_spikes            # spikes (after the onset) needed for sync
        self.V_INTERVAL = tuple(v_interval)     # mV, mean V
        self.RATE_MIN = rate_min                # Hz, targets
        self.RATE_MAX = dict(rate_max or {})    # {pop: Hz}
        self.CATEGORIES = {
            'runaway': 'runaway (stopped)',
            'oscill': 'no oscillation before (env < %g mV)' % env_pre_min,
            'rate': 'rate outside range', 'vmean': 'mean V outside %g/%g mV' % self.V_INTERVAL,
            'envelope': '%g-%g Hz envelope > %g mV' % (self.BAND+(env_max,)),
            'sync': 'synchronous (c > %g)' % sync_max,
            'irregular': 'regular (CV2 < %g)' % cv2_min, 'hit': 'hit'}
        self.SCORE_LABEL = '%s asynchrony, 1/(1 + c/%g)' % ('/'.join(self.TARGET_POPS), sync_max)

    def edge(self):
        """ ms, wavelet truncation at each end of the trace """
        return edge_duration(self.BAND[0], self.W0)*1e3

    def windows(self, t0, t1):
        """ (before, after) windows (ms) given the analyzed interval [t0, t1] """
        return ((t0+self.edge(), self.ONSET-3*self.WIDTH),
                (self.ONSET+3*self.WIDTH, t1))

    def envelope(self, x, dt):
        """ BAND envelope of x (sampled every dt ms), zeros for a flat signal """
        if not np.all(np.isfinite(x)) or np.std(x) == 0:
            return np.zeros(len(x))
        return band_envelope(x, dt*1e-3, self.BAND, self.N_FREQS, self.W0)[2]

    def measures(self, rec):
        TP, dt, t0 = self.TARGET_POPS, rec['dt'], rec['t_transient']
        t1 = rec.get('t_stop', rec['t'][-1]+dt)
        exploded = bool(rec['exploded'])
        (b0, b1), (a0, a1) = self.windows(t0, t1)
        i0 = int(t0/dt)
        t = rec['t'][i0:]
        pre = (t >= b0) & (t < b1)                          # envelope, before
        post = (t >= a0) & (t < a1-self.edge())             # envelope, after
        vpost = t >= a0                                      # mean V, after
        m = dict(exploded=exploded, env_pre={}, rate_pre={}, rate={}, vmean={}, vlow={},
                 env_V={}, sync={}, cv2={})
        for p, V in rec['V'].items():
            v = V[:, i0:]
            ii, ts = rec['spikes'][p]
            N = rec['N'][p]
            late = ts >= a0
            m['rate_pre'][p] = float(((ts >= t0) & (ts < b1)).sum()/N/max(b1-t0, dt)*1e3)
            m['rate'][p] = float(late.sum()/N/max(a1-a0, dt)*1e3)
            m['vmean'][p] = float(v[:, vpost].mean()) if vpost.any() else 0.
            m['vlow'][p] = float(np.percentile(v, 1)) if v.size else 0.
            if exploded:
                continue
            env = self.envelope(v.mean(0), dt)
            m['env_pre'][p] = float(env[pre].mean()) if pre.any() else 0.
            m['env_V'][p] = float(env[post].mean()) if post.any() else 0.
            m['sync'][p] = (count_correlation(ts[late], N, a0, a1, self.SYNC_BIN)
                            if late.sum() >= self.MIN_SPIKES else np.nan)
            c, npairs = cv2(ii, ts, a0, a1)
            m['cv2'][p] = c if npairs >= self.MIN_PAIRS else np.nan
        if exploded:
            m['violations'] = dict(oscill=1., rate=1., vmean=1., envelope=1., sync=1., irregular=1.)
            m['score'] = 0.
            return m

        def above(x, cap):    # x <= cap; nan (silent) -> 1
            return 1. if not np.isfinite(x) else max(1-cap/x, 0.) if x > 0 else 0.

        def below(x, floor):  # x >= floor; nan (silent) -> 1
            return 1. if not np.isfinite(x) else max(1-x/floor, 0.)

        lo, hi = self.V_INTERVAL
        others = [p for p in m['rate'] if p not in TP]
        viol = dict(oscill=0., rate=max([above(m['rate'][p], self.RATE_MAX.get(p, np.inf))
                                         for p in others] or [0.]),
                    vmean=0., envelope=0., sync=0., irregular=0.)
        score = np.inf
        for p in TP:
            r = m['rate'][p]
            viol['oscill'] = max(viol['oscill'], below(m['env_pre'][p], self.ENV_PRE_MIN))
            viol['rate'] = max(viol['rate'], below(r, self.RATE_MIN) if r < self.RATE_MIN
                               else above(r, self.RATE_MAX.get(p, np.inf)))
            viol['vmean'] = max(viol['vmean'], min(max(lo-m['vmean'][p], m['vmean'][p]-hi, 0)/(hi-lo), 1.))
            viol['envelope'] = max(viol['envelope'], above(m['env_V'][p], self.ENV_MAX))
            viol['sync'] = max(viol['sync'], above(m['sync'][p], self.SYNC_MAX))
            viol['irregular'] = max(viol['irregular'], below(m['cv2'][p], self.CV2_MIN))
            s, c = m['sync'][p], m['cv2'][p]
            score = min(score, 0. if not (np.isfinite(s) and np.isfinite(c))
                        else 1/(1+max(s, 0)/self.SYNC_MAX))
        m['violations'] = {k: float(v) for k, v in viol.items()}
        m['score'] = float(score)
        return m

    def describe(self, m, pops=None):
        def one(p):
            if p not in m['env_V']:
                return '%s %.2fHz' % (p, m['rate'][p])
            return '%s before env %.1fmV | after %.2fHz V %.1fmV env %.2fmV c %.3f CV2 %.2f' % (
                p, m['env_pre'][p], m['rate'][p], m['vmean'][p], m['env_V'][p],
                m['sync'][p], m['cv2'][p])
        return ', '.join(one(p) for p in (pops or self.TARGET_POPS))

    def trial_title(self, m, pop):
        if pop not in m['env_V']:
            return '%.2f Hz' % m['rate'][pop]
        return 'env %.1f -> %.2f mV | %.2f Hz, <V> %.1f mV, c %.3f, CV2 %.2f' % (
            m['env_pre'][pop], m['env_V'][pop], m['rate'][pop], m['vmean'][pop],
            m['sync'][pop], m['cv2'][pop])

    def decorate_trial(self, ax, pop):
        ax.axvline(self.ONSET, color='tab:red', ls=':', lw=0.8)
        if pop in self.TARGET_POPS:
            ax.axhspan(*self.V_INTERVAL, xmin=0.5, color='tab:red', alpha=0.1)

    def summary_panel(self, fig, ax, T, sub):
        """ mean V vs rate of TARGET_POPS[0] after the onset, colored by sync (not runaway) """
        from matplotlib.patches import Rectangle
        pop = self.TARGET_POPS[0]
        s = sub[T['category'][sub] != 'runaway']
        ax.add_patch(Rectangle((self.RATE_MIN, self.V_INTERVAL[0]),
                               self.RATE_MAX.get(pop, 1.)-self.RATE_MIN,
                               self.V_INTERVAL[1]-self.V_INTERVAL[0], color='tab:red', alpha=0.15, lw=0))
        sc = ax.scatter(np.clip(T['rate_%s' % pop][s], 1e-2, None), T['vmean_%s' % pop][s],
                        c=np.log10(np.clip(T['sync_%s' % pop][s], 1e-4, None)), s=2,
                        cmap='viridis', vmin=-4, vmax=0, rasterized=True)
        fig.colorbar(sc, ax=ax, label='log10 %s count correlation' % pop)
        ax.set_xscale('log')
        ax.set_xlabel('%s rate after onset (Hz)' % pop)
        ax.set_ylabel('%s mean V after onset (mV)' % pop)
        ax.set_title('B. non-runaway trials (red: target)', loc='left')


POPS = ['TcExc', 'ReInh']   # populations with ModExc inputs
K_MOD = (1, 100)   # ModExc indegrees (baseline 0, log-uniform; ModExc has N=100)

params = [Indegree(Model, 'ModExc', pop, low=K_MOD[0], high=K_MOD[1]) for pop in POPS]

# all the BgExc indegrees: onto TcExc around its oscill value (x1/4-x4, capped at
# N=100), onto L5Exc and L5Inh (baseline 0, added in baseline.py) in K_BG
K_BG = (1, 100)
params += [Indegree(Model, 'BgExc', 'TcExc', range_=4.)]
params += [Indegree(Model, 'BgExc', pop, low=K_BG[0], high=K_BG[1]) for pop in ['L5Exc', 'L5Inh']]

RATE_MAX = {'TcExc': 10., 'ReInh': 20., 'L5Exc': 1., 'L5Inh': 20.}  # Hz

criterion = DesynchCriterion(
    onset=MOD_ONSET/ms, width=MOD_WIDTH/ms,   # of the ModExc step (baseline.py)
    target_pops=['L5Exc'],
    band=(2., 4.),           # Hz, the slow oscillation
    env_pre_min=2.,          # mV, 2-4 Hz envelope of the mean V before the onset
    env_max=1.,              # mV, 2-4 Hz envelope of the mean V after the onset
    sync_max=0.01,           # spike-count correlation in 10 ms bins
    sync_bin=10.,            # ms
    cv2_min=0.8,             # CV2 of the ISIs (Poisson: 1)
    v_interval=(-70., -60.), # mV, mean V
    rate_min=0.1,            # Hz, L5Exc (upper bound: RATE_MAX)
    rate_max=RATE_MAX)

# 12 s (baseline.py): oscillation in [1.5, 3.5] s, modulated regime in [6.5, 12] s
scan = Scan(Model, 'desynch-v1', params, criterion,
            tstop=Model['tstop'], t_transient=500*ms,
            n_record=20, v_dt=1*ms, max_rate=50*Hz)


# exported trial: a script (and VS Code interactive window cells) running the
# trial's network; `__file__` is undefined in the interactive window, whose
# working directory is the file's folder (default jupyter.notebookFileRoot)
OUTPUT_TEMPLATE = '''"""
%(name)s, trial %(trial_id)s, exported from optuna_results.ipynb
(baseline.py with: %(params)s)
"""
# %%%%
import copy, pathlib, importlib.util

import matplotlib.pylab as plt
from brian2 import ms


def _folder():
    \"\"\"
    this folder (circuits/desynch): from __file__ (script), else from the file
    run by the VS Code interactive window, else searched from the working
    directory, which can be another folder (e.g. circuits/oscill when the
    interactive window's kernel was started there)
    \"\"\"
    cwd = pathlib.Path.cwd()
    candidates = [pathlib.Path(globals()[f]).resolve().parent
                  for f in ('__file__', '__vsc_ipynb_file__') if f in globals()]
    candidates += [d / 'circuits' / 'desynch' for d in (cwd, *cwd.parents)] + [cwd]
    for c in candidates:
        if c.name == 'desynch' and (c / 'baseline.py').exists() and (c / 'optuna_scan.py').exists():
            return c
    raise FileNotFoundError('circuits/desynch not found from %%s' %% cwd)


HERE = _folder()

# baseline.py by its path (a plain `import baseline` would be ambiguous)
_spec = importlib.util.spec_from_file_location('desynch_baseline', HERE / 'baseline.py')
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)
import snd_utils as su   # prelim/, put on sys.path by baseline.py

Model = copy.deepcopy(baseline.Model)
INDEGREES = %(indegrees)r
for proj, k in INDEGREES.items():
    Model['projections'][proj]['indegree'] = k

# %%%%
if __name__ == '__main__':
    from statemod_network import set_style
    set_style('dark')
    # run the simulation (V of 3 neurons per population) and plot it, onset of ModExc dotted
    data = su.simulation(Model, with_Vm=3, verbose=True)
    fig, AX = su.activity_plots(data, figsize=(10, 9))
    for ax in AX:
        ax.axvline(baseline.MOD_ONSET/ms, color='tab:red', ls=':', lw=0.8)
    plt.show()
# %%%%
'''


def export_trial(name, trial_id, output=HERE / 'output.py'):
    """ writes `output`: baseline.py's Model with the indegrees of the trial """
    params = scan.get_trial(name, trial_id).params
    src = OUTPUT_TEMPLATE % dict(
        name=name, trial_id=trial_id,
        params=', '.join('%s=%s' % kv for kv in params.items()),
        indegrees={scan.params[k].projection: int(v) for k, v in params.items()})
    pathlib.Path(output).write_text(src)
    print('trial %s -> %s' % (trial_id, output))


if __name__ == '__main__':
    scan.cli(__doc__)
