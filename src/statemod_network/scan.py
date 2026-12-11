"""
Optuna search for an oscillatory regime of a circuit, varying its connectivity
and background drive (weights fixed). Shared by the circuits of `circuits/`:
each one configures a `Scan` with its baseline model and its criteria, e.g.

    from statemod_network.scan import Scan
    from baseline import Model
    scan = Scan(Model, 'slow-oscill-v3', target_pops=['L5Exc'], band=(3., 7.), amp_min=8.)
    if __name__ == '__main__':
        scan.cli(__doc__)

Parameters (log-uniform in [x/RANGE, x*RANGE] around the baseline value x):
    K_<pre>_<post> : indegree of each projection (integer, capped at N_pre)
    BG_rate        : rate of the BG afferents (Hz)

Target: a synchronous oscillation of the membrane potential of TARGET_POPS
with a peak-to-peak amplitude > AMP_MIN in BAND, in a physiological regime.

Measures (per population, stored in the trial user attribute 'm'):
    amp  : peak-to-peak amplitude of the BAND-passed mean V (mean over
           N_RECORD neurons, V clipped at VT; 2 x median Hilbert envelope)
    freq : peak frequency of the mean-V power spectrum (1-30 Hz)
    rate : population firing rate
    vlow : 1st percentile of single-neuron V
all after the initial transient T_TRANSIENT.

score (maximized) = min over TARGET_POPS of amp, capped at AMP_MIN, 0 if runaway
constraints (feasible when all <= 0):
    band  : peak frequency of TARGET_POPS in BAND
    rate  : rate of every population below RATE_MAX
    vfloor: vlow of every population above V_FLOOR
hit = feasible and amp >= AMP_MIN for all TARGET_POPS

Samplers:
    qmc : scrambled Sobol sequence, an unbiased map of the space. One study per
          worker (data/optuna/<study>/wNN.journal), merged by the analysis;
          trial ids are 'wNN:number'.
    tpe : adaptive, concentrates around the hits. One study shared by the
          workers (data/optuna/<study>.journal); trial ids are numbers.
"""
import os, copy, time, pathlib, argparse, warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')  # one core per worker

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, welch

import optuna
import brian2 as b2
from brian2 import ms, mV, Hz
import snd

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'optuna'

CLI_USAGE = """
    uv run <circuit>/optuna_scan.py run --hours 10 --workers 36   # qmc
    uv run <circuit>/optuna_scan.py run --hours 4 --sampler tpe
    uv run <circuit>/optuna_scan.py show            # counts, best hits, hit ranges
    uv run <circuit>/optuna_scan.py summary --save  # -> data/optuna/<study>-summary.png
    uv run <circuit>/optuna_scan.py projections --save
    uv run <circuit>/optuna_scan.py best 3 --save   # V traces of the 3 largest hits
    uv run <circuit>/optuna_scan.py trial w03:12    # re-run one trial
"""


def label(name):
    """ short display name: 'K TcExc>ReInh', 'BG rate' """
    if name.startswith('K_'):
        return 'K ' + '>'.join(name.split('_')[1:])
    return name.replace('_', ' ')


def _fg():
    """ foreground color of the current matplotlib style (black, or light on dark) """
    import matplotlib
    return matplotlib.rcParams['axes.edgecolor']


def _figsize(w, h):
    """
    figure size (inches) for a layout designed with 7pt fonts, scaled with the
    font size of the current style: the font/figure ratio stays the same
    """
    import matplotlib
    s = matplotlib.rcParams['font.size']/7.
    return (w*s, h*s)


class Scan:

    def __init__(self, Model, prefix,
                 target_pops=('L5Exc',),
                 band=(3., 7.),             # Hz
                 amp_min=8.,                # mV peak-to-peak (also the score cap)
                 range_=4.,                 # parameters in [x/range_, x*range_]
                 rate_max=None,             # {pop: Hz}
                 v_floor=-85.,              # mV, 1st percentile of V
                 bg='BgExc',                # afferent whose rate is varied (None: not varied)
                 tstop=3000*ms,
                 t_transient=500*ms,
                 n_record=20,               # neurons whose V is recorded
                 v_dt=1*ms,                 # sampling of V
                 max_rate=50*Hz,            # runaway networks are stopped (infeasible)
                 data=DATA):
        self.BASELINE = Model
        self.STUDY_PREFIX = prefix
        self.TARGET_POPS = list(target_pops)
        self.BAND = tuple(band)
        self.AMP_MIN = amp_min
        self.RANGE = range_
        self.RATE_MAX = dict(rate_max or {})
        self.V_FLOOR = v_floor
        self.BG = bg
        self.TSTOP = tstop
        self.T_TRANSIENT = t_transient
        self.N_RECORD = n_record
        self.V_DT = v_dt
        self.MAX_RATE = max_rate
        self.DATA = pathlib.Path(data)
        self.CATEGORIES = {
            'runaway': 'runaway (>%g Hz, stopped)' % float(max_rate/Hz),
            'rate': 'rate > RATE_MAX', 'vfloor': 'V below %g mV' % v_floor,
            'band': 'peak outside %g-%g Hz' % self.BAND,
            'small': 'amplitude < %g mV' % amp_min, 'hit': 'hit'}

    label = staticmethod(label)

    def study_name(self, sampler):
        return '%s-%s' % (self.STUDY_PREFIX, sampler)

    # ------------------------------------------------------------------ #
    #    parameters
    # ------------------------------------------------------------------ #

    def _n_pre(self, pop):
        Model = self.BASELINE
        group = 'populations' if pop in Model['populations'] else 'afferents'
        return Model[group][pop]['N']

    def search_space(self):
        """ {name: (baseline, low, high, is_int)} """
        Model, R = self.BASELINE, self.RANGE
        space = {}
        for (pre, post), proj in Model['projections'].items():
            k = int(proj['indegree'])
            space['K_%s_%s' % (pre, post)] = (
                k, max(1, int(k/R)), max(2, min(int(k*R), self._n_pre(pre))), True)
        if self.BG:
            r = float(np.mean(Model['afferents'][self.BG]['rate']/Hz))
            space['BG_rate'] = (r, r/R, r*R, False)
        return space

    def baseline_params(self):
        return {name: v[0] for name, v in self.search_space().items()}

    def model_from_params(self, params):
        """ simulation-ready copy of the baseline with `params` applied """
        M = copy.deepcopy(self.BASELINE)
        M['tstop'] = self.TSTOP
        for (pre, post), proj in M['projections'].items():
            proj['indegree'] = int(params.get('K_%s_%s' % (pre, post), proj['indegree']))
        if self.BG and 'BG_rate' in params:
            nt = int(M['tstop']/M['dt'])
            M['afferents'][self.BG]['rate'] = params['BG_rate']*Hz*np.ones(nt)
        M['record'] = {pop: dict(spikes=True, rate=False, variables=['V'],
                                 record=self.N_RECORD, dt=self.V_DT)
                       for pop in M['populations']}
        return M

    # ------------------------------------------------------------------ #
    #    simulation and measures
    # ------------------------------------------------------------------ #

    def simulate(self, M):
        """ ({pop: V (n, T) in mV, clipped at VT}, {pop: rate in Hz}, exploded) """
        from brian2.codegen.runtime.numpy_rt import NumpyCodeObject
        b2.start_scope()
        # the varied parameters would be frozen in the compiled code (one cython
        # compilation per trial): build the connections and run the Poisson
        # drives with numpy, the cell and synapse dynamics in cython
        target, b2.prefs.codegen.target = b2.prefs.codegen.target, 'numpy'
        net = snd.build(M)
        b2.prefs.codegen.target = target
        for (pre, post), proj in M['projections'].items():
            drive = proj.get('name', '%s_to_%s' % (pre, post))
            if pre in M.get('afferents', {}) and drive in net:
                net[drive].codeobj_class = NumpyCodeObject

        pops = list(M['populations'])
        Ntot = sum(M['populations'][p]['N'] for p in pops)
        state = dict(last=0, exploded=False)
        max_rate = self.MAX_RATE

        @b2.network_operation(dt=100*ms)
        def stop_runaway(t):
            n = sum(net['%s_spikes' % p].num_spikes for p in pops)
            if (n-state['last'])/Ntot/(100*ms) > max_rate:
                state['exploded'] = True
                net.stop()
            state['last'] = n

        net.add(stop_runaway)
        net.run(M['tstop'])
        V, rates = {}, {}
        for p in pops:
            VT = float(M['populations'][p]['params']['VT']/mV)
            V[p] = np.minimum(np.array(net['%s_state' % p].V/mV), VT)
            rates[p] = net['%s_spikes' % p].num_spikes/M['populations'][p]['N']/float(M['tstop']/b2.second)
        return V, rates, state['exploded']

    def _dt(self):
        return float(self.V_DT/ms)

    def _after_transient(self, V):
        return V[:, int(float(self.T_TRANSIENT/ms)/self._dt()):]

    def oscillation(self, V):
        """ peak-to-peak amplitude (mV) in BAND and peak frequency (Hz) of mean V """
        v = self._after_transient(V).mean(0)
        fs = 1e3/self._dt()
        if len(v) < 2*fs or not np.all(np.isfinite(v)) or v.std() == 0:
            return 0., 0.  # stopped early (runaway), silent or corrupted
        v = v-v.mean()
        sos = butter(3, self.BAND, btype='band', fs=fs, output='sos')
        amp = 2*np.median(np.abs(hilbert(sosfiltfilt(sos, v))))
        f, P = welch(v, fs=fs, nperseg=min(len(v), int(2*fs)))
        cond = (f >= 1) & (f <= 30)
        return float(amp), float(f[cond][np.argmax(P[cond])])

    def measures(self, V, rates, exploded):
        """ per-population measures, constraint violations (feasible: <= 0), score """
        BAND, TP = self.BAND, self.TARGET_POPS
        m = dict(exploded=bool(exploded), amp={}, freq={}, rate={}, vlow={})
        for p in V:
            m['amp'][p], m['freq'][p] = self.oscillation(V[p])
            m['rate'][p] = float(rates[p])
            v = self._after_transient(V[p])
            m['vlow'][p] = float(np.percentile(v, 1)) if v.size else 0.
        if exploded:
            m['violations'] = dict(band=1., rate=1., vfloor=1.)
        else:
            m['violations'] = dict(
                band=max(max(BAND[0]-m['freq'][p], m['freq'][p]-BAND[1], 0) for p in TP),
                rate=max(max(m['rate'][p]-self.RATE_MAX.get(p, np.inf), 0) for p in V),
                vfloor=max(max(self.V_FLOOR-m['vlow'][p], 0) for p in V))
        m['score'] = 0. if exploded else min(min(m['amp'][p] for p in TP), self.AMP_MIN)
        return m

    def feasible(self, m):
        return all(v <= 0 for v in m['violations'].values())

    def hit(self, m):
        return self.feasible(m) and all(m['amp'][p] >= self.AMP_MIN for p in self.TARGET_POPS)

    def category(self, m):
        """ first failed criterion """
        if m['exploded']:
            return 'runaway'
        for key in ['rate', 'vfloor', 'band']:
            if m['violations'][key] > 0:
                return key
        return 'hit' if self.hit(m) else 'small'

    # ------------------------------------------------------------------ #
    #    optuna
    # ------------------------------------------------------------------ #

    def objective(self, trial):
        params = {name: (trial.suggest_int if is_int else trial.suggest_float)(name, lo, hi, log=True)
                  for name, (x, lo, hi, is_int) in self.search_space().items()}
        m = self.measures(*self.simulate(self.model_from_params(params)))
        for key, val in m['violations'].items():
            trial.set_constraint(key, val)  # used by the TPE sampler
        trial.set_user_attr('m', m)
        return m['score']

    def storage(self, name):
        """ journal of study `name` ('<study>' or '<study>/wNN') """
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend
        path = self.DATA / ('%s.journal' % name)
        path.parent.mkdir(parents=True, exist_ok=True)
        return JournalStorage(JournalFileBackend(str(path)))

    def shards(self, name):
        """ [(id prefix, study)]: the per-worker studies (qmc) or the shared one (tpe) """
        files = sorted((self.DATA / name).glob('w*.journal'))
        if files:
            return [('%s:' % f.stem, optuna.load_study(study_name='%s/%s' % (name, f.stem),
                                                      storage=self.storage('%s/%s' % (name, f.stem))))
                    for f in files]
        return [('', optuna.load_study(study_name=name, storage=self.storage(name)))]

    def get_trial(self, name, trial_id):
        """ trial from its id ('wNN:number', or 'number' for a shared study) """
        prefix, _, number = str(trial_id).rpartition(':')
        for label_, study in self.shards(name):
            if label_ == (prefix+':' if prefix else ''):
                return study.trials[int(number)]
        raise KeyError(trial_id)

    @staticmethod
    def make_sampler(sampler, worker):
        if sampler == 'qmc':  # one scrambled Sobol sequence per worker
            return optuna.samplers.QMCSampler(qmc_type='sobol', scramble=True, seed=worker,
                                              warn_asynchronous_seeding=False,
                                              warn_independent_sampling=False)
        return optuna.samplers.TPESampler(seed=worker, n_startup_trials=50)

    def _use_cache(self, name):
        """ cython cache shared by the workers of a study """
        cache = self.DATA / name / 'cython-cache'
        cache.mkdir(parents=True, exist_ok=True)
        b2.prefs.codegen.runtime.cython.cache_dir = str(cache)
        b2.BrianLogger.suppress_name('brian2')  # cache size messages

    def _report(self, study, trial):
        m = trial.user_attrs.get('m')
        if m is None:
            return
        amp = ', '.join('%s %.1fmV@%.1fHz' % (p, m['amp'][p], m['freq'][p]) for p in self.TARGET_POPS)
        print('%s %s trial %6i  %s  [%s]' % (time.strftime('%H:%M:%S'), study.study_name,
                                             trial.number, amp, self.category(m)), flush=True)

    def _worker(self, name, sampler, n_trials, hours, worker):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        warnings.filterwarnings('ignore')
        self._use_cache(name)
        if sampler == 'qmc':
            name = '%s/w%02i' % (name, worker)
            study = optuna.create_study(study_name=name, storage=self.storage(name),
                                        direction='maximize', load_if_exists=True,
                                        sampler=self.make_sampler(sampler, worker))
            if worker == 0 and len(study.trials) == 0:
                study.enqueue_trial(self.baseline_params())  # w00:0 = baseline
        else:
            study = optuna.load_study(study_name=name, storage=self.storage(name),
                                      sampler=self.make_sampler(sampler, worker))
        study.optimize(self.objective, n_trials=n_trials,
                       timeout=None if hours is None else 3600*hours,
                       callbacks=[self._report])

    def run(self, sampler, n_trials, hours, workers):
        import multiprocessing as mp
        name = self.study_name(sampler)
        if sampler == 'tpe':
            study = optuna.create_study(study_name=name, storage=self.storage(name),
                                        direction='maximize', load_if_exists=True)
            if len(study.trials) == 0:
                study.enqueue_trial(self.baseline_params())  # trial 0 = baseline
        print('%s study "%s", %i workers, %s' % (
            time.strftime('%Y-%m-%d %H:%M:%S'), name, workers,
            '%g hours' % hours if hours else '%i trials' % n_trials), flush=True)
        self._use_cache(name)  # compile once, before the workers start
        t0 = time.time()
        self.simulate(self.model_from_params(self.baseline_params()))
        print('cache warmed up in %.0fs' % (time.time()-t0), flush=True)
        if hours:
            per_worker = [None]*workers
        else:
            per_worker = [n_trials//workers+(i < n_trials % workers) for i in range(workers)]
        # the Scan (settings and baseline model) is pickled into the spawned workers
        procs = [mp.get_context('spawn').Process(target=self._worker, args=(name, sampler, n, hours, i))
                 for i, n in enumerate(per_worker) if n != 0]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        self.show(name)

    # ------------------------------------------------------------------ #
    #    analysis
    # ------------------------------------------------------------------ #

    def load_table(self, name):
        """
        completed trials as arrays:
            id, names, X (params / baseline), m, hit, feasible, score, category,
            <amp|freq|rate|vlow>_<pop>
        """
        trials, ids = [], []
        for prefix, study in self.shards(name):
            for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]):
                if 'm' in t.user_attrs:
                    trials.append(t)
                    ids.append('%s%i' % (prefix, t.number))
        base = self.baseline_params()
        names = list(base)
        M = [t.user_attrs['m'] for t in trials]
        T = dict(id=np.array(ids), names=names,
                 X=np.array([[t.params[n]/base[n] for n in names] for t in trials]).reshape(-1, len(names)),
                 m=M,
                 hit=np.array([self.hit(m) for m in M], dtype=bool),
                 feasible=np.array([self.feasible(m) for m in M], dtype=bool),
                 score=np.array([m['score'] for m in M]),
                 category=np.array([self.category(m) for m in M]))
        for key in ['amp', 'freq', 'rate', 'vlow']:
            for p in self.BASELINE['populations']:
                T['%s_%s' % (key, p)] = np.array([m[key][p] for m in M])
        return T

    def _bins(self, nbins):
        """ bins of log(value / baseline) """
        return np.linspace(-np.log(self.RANGE), np.log(self.RANGE), nbins+1)

    @staticmethod
    def _bin_index(x, bins):
        return np.clip(np.digitize(np.log(x), bins)-1, 0, len(bins)-2)

    def binned_mean(self, T, k, values, bins):
        """ mean, s.e.m. and count of `values` in the bins of parameter k """
        idx, nb = self._bin_index(T['X'][:, k], bins), len(bins)-1
        n = np.bincount(idx, minlength=nb)
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.bincount(idx, weights=values, minlength=nb)/n
            var = np.bincount(idx, weights=values**2, minlength=nb)/n-mean**2
            sem = np.sqrt(np.maximum(var, 0)/n)
        return mean, sem, n

    @staticmethod
    def binned_mean_2d(T, kx, ky, values, bins):
        """ mean of `values` in the 2D bins of parameters (kx, ky), shape (x, y) """
        lx, ly = np.log(T['X'][:, kx]), np.log(T['X'][:, ky])
        H, _, _ = np.histogram2d(lx, ly, bins=[bins, bins], weights=values)
        N, _, _ = np.histogram2d(lx, ly, bins=[bins, bins])
        with np.errstate(invalid='ignore'):
            return H/N

    def influence_order(self, T, values=None, nbins=12):
        """ parameter indices sorted by the spread of mean(values) (default: P(hit)) """
        values = T['hit'].astype(float) if values is None else values
        bins = self._bins(nbins)
        spread = [np.nanmax(m)-np.nanmin(m) if np.isfinite(m).any() else 0
                  for m in (self.binned_mean(T, k, values, bins)[0] for k in range(len(T['names'])))]
        return list(np.argsort(spread)[::-1])

    @staticmethod
    def hit_ranges(T):
        """ 5-95% range of the hits, in units of the baseline value """
        X = T['X'][T['hit']]
        return {n: tuple(np.percentile(X[:, k], [5, 95])) for k, n in enumerate(T['names'])}

    def best_hits(self, name, n=5, T=None):
        """ ids of the n hits with the largest amplitude """
        T = self.load_table(name) if T is None else T
        amp = np.min([T['amp_%s' % p] for p in self.TARGET_POPS], axis=0)
        order = np.argsort(-np.where(T['hit'], amp, -1))
        return list(T['id'][order[:min(n, T['hit'].sum())]])

    @staticmethod
    def select(T, where, tol=1.15):
        """
        the trials whose parameters lie in given ranges (in units of the baseline value)

        where: {name: (lo, hi)} or {name: x}, a single value x meaning [x/tol, x*tol]
               e.g. {'BG_rate': 0.5} or {'BG_rate': (0.4, 0.6), 'K_L5Exc_L5Exc': (1, 4)}
        """
        keep = np.ones(len(T['id']), dtype=bool)
        for n, r in where.items():
            lo, hi = r if np.ndim(r) else (r/tol, r*tol)
            x = T['X'][:, T['names'].index(n)]
            keep &= (x >= lo) & (x <= hi)
        return {k: (v if k == 'names' else
                    [v[i] for i in np.flatnonzero(keep)] if isinstance(v, list) else v[keep])
                for k, v in T.items()}

    @staticmethod
    def where_text(where, tol=1.15):
        return ', '.join('%s in x%.2g-x%.2g' % ((label(n),)+(tuple(r) if np.ndim(r) else (r/tol, r*tol)))
                         for n, r in where.items())

    def show(self, name, n_best=10):
        T = self.load_table(name)
        n = len(T['hit'])
        print('\nstudy "%s": %i completed trials' % (name, n))
        for c, text in self.CATEGORIES.items():
            k = (T['category'] == c).sum()
            print('   %-28s %6i  (%4.1f%%)' % (text, k, 100*k/max(n, 1)))
        if not T['hit'].any():
            return
        print('\nlargest hits:')
        for i in self.best_hits(name, n_best, T):
            m = T['m'][list(T['id']).index(i)]
            print('   trial %-10s ' % i + ', '.join(
                '%s %.1fmV@%.1fHz %.1fHz' % (p, m['amp'][p], m['freq'][p], m['rate'][p])
                for p in self.BASELINE['populations']))
        print('\nparameter ranges of the hits (5-95%, x baseline):')
        for k, (lo, hi) in self.hit_ranges(T).items():
            print('   %-24s x%.2f - x%.2f' % (k, lo, hi))

    # ------------------------------------------------------------------ #
    #    figures
    # ------------------------------------------------------------------ #

    @staticmethod
    def _pyplot(filename):
        import matplotlib
        if filename is not None:
            matplotlib.use('Agg')
        import matplotlib.pylab as plt
        return plt

    @staticmethod
    def _finish(plt, fig, filename, what):
        if filename is not None:
            fig.savefig(filename, dpi=120)
            print('[ok] %s saved as' % what, filename)
        else:
            plt.show()

    def _log_ticks(self, ax, axis='x', values=None, labels=True):
        values = (1/self.RANGE, 1, self.RANGE) if values is None else values
        set_ticks = ax.set_xticks if axis == 'x' else ax.set_yticks
        set_ticks(np.log(values), [('/%g' % (1/v)) if v < 1 else ('×%g' % v) for v in values]
                  if labels else [])

    def summary(self, name, filename=None, max_points=20000, T=None):
        """
        A. outcome of the trials (first failed criterion)
        B. amplitude vs peak frequency of TARGET_POPS[0] (physiological trials)
        C. P(hit) along each parameter (sorted by influence)
        D. P(hit) in the plane of the two most influential parameters
        """
        plt = self._pyplot(filename)
        T = self.load_table(name) if T is None else T
        n, pop, R = len(T['hit']), self.TARGET_POPS[0], self.RANGE
        sub = np.random.default_rng(0).permutation(n)[:max_points]
        bins = self._bins(12)
        ticks = [1/R, 1/np.sqrt(R), 1, np.sqrt(R), R]

        fig = plt.figure(figsize=_figsize(7.5, 5), layout='constrained')
        gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 1, 1.1])

        ax = fig.add_subplot(gs[0, 0])
        counts = [(T['category'] == c).sum() for c in self.CATEGORIES]
        ax.barh(range(len(counts)), counts,
                color=['tab:orange', 'tab:purple', 'tab:brown', 'tab:blue', 'grey', 'tab:red'])
        ax.set_yticks(range(len(counts)), list(self.CATEGORIES.values()))
        for i, c in enumerate(counts):
            ax.text(c, i, ' %.1f%%' % (100*c/max(n, 1)), va='center')
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(plt.MaxNLocator(2))
        ax.xaxis.set_major_formatter(lambda x, _: '%gk' % (x/1e3) if x else '0')
        ax.set_xlabel('trials')
        ax.set_title('A. %i trials, %i hits' % (n, T['hit'].sum()), loc='left')
        fig.suptitle(name, x=0.01, ha='left')

        ax = fig.add_subplot(gs[0, 1])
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

        ax = fig.add_subplot(gs[1, 0:2])
        order = self.influence_order(T)
        P = np.array([self.binned_mean(T, k, T['hit'].astype(float), bins)[0] for k in order])
        pmax = max(np.nanmax(P), 1e-3) if np.isfinite(P).any() else 1e-3
        im = ax.imshow(P, aspect='auto', cmap='magma', origin='upper',
                       extent=[bins[0], bins[-1], len(order)-0.5, -0.5], vmin=0, vmax=pmax)
        ax.set_yticks(range(len(order)), [label(T['names'][k]) for k in order])
        self._log_ticks(ax, 'x', ticks)
        ax.axvline(0, color='w', lw=0.5)
        fig.colorbar(im, ax=ax, label='P(hit)')
        ax.set_xlabel('value / baseline value')
        ax.set_title('C. hit probability along each parameter (sorted by influence)', loc='left')

        ax = fig.add_subplot(gs[:, 2])
        k1, k2 = order[:2]
        im = ax.imshow(self.binned_mean_2d(T, k1, k2, T['hit'].astype(float), bins).T, origin='lower',
                       cmap='magma', extent=[bins[0], bins[-1], bins[0], bins[-1]], aspect='equal',
                       vmin=0, vmax=pmax)
        ax.plot(0, 0, '+', color='w', ms=6)
        self._log_ticks(ax, 'x', ticks)
        self._log_ticks(ax, 'y', ticks)
        ax.set_xlabel(label(T['names'][k1]))
        ax.set_ylabel(label(T['names'][k2]))
        ax.set_title('D. P(hit), scale of C\n+: baseline, blank: no trial',
                     loc='left')

        self._finish(plt, fig, filename, 'summary')
        return fig

    def projections(self, name, params=None, n=8, nbins=10, feasible_only=True,
                    vmax=None, T=None, where=None, tol=1.15, filename=None):
        """
        projections of the score on the 2D subspaces of the parameters (corner plot)

        lower triangle: mean score in each (param_i, param_j) bin
        diagonal      : mean score along each parameter (+/- s.e.m.)
        params        : parameter names (default: the n parameters along which
                        the mean score varies most)
        feasible_only : score of the infeasible trials set to 0
        vmax          : top of the color scale (default: highest 2D bin mean;
                        AMP_MIN for the absolute scale)
        where         : only the trials with parameters in these ranges, see `select`,
                        e.g. {'BG_rate': 0.5} (x0.5 of the baseline, +/- factor tol);
                        the conditioned parameters are not shown
        """
        plt = self._pyplot(filename)
        T = self.load_table(name) if T is None else T
        if where:
            T = self.select(T, where, tol)
            if not len(T['id']):
                raise ValueError('no trial with %s' % self.where_text(where, tol))
        score = np.where(T['feasible'], T['score'], 0) if feasible_only else T['score']
        bins = self._bins(nbins)
        fixed = [T['names'].index(p) for p in (where or {})]
        keys = ([T['names'].index(p) for p in params] if params
                else [k for k in self.influence_order(T, score, nbins) if k not in fixed][:n])
        planes = {(a, b): self.binned_mean_2d(T, keys[b], keys[a], score, bins)
                  for a in range(len(keys)) for b in range(a)}
        if vmax is None:
            vmax = max([1e-3]+[np.nanmax(H) for H in planes.values() if np.isfinite(H).any()])

        fg = _fg()
        nk = len(keys)
        fig, AX = plt.subplots(nk, nk, figsize=_figsize(0.85*nk+1, 0.85*nk+0.6), squeeze=False)
        c = (bins[1:]+bins[:-1])/2
        im = None
        for a in range(nk):
            for b in range(nk):
                ax = AX[a, b]
                if b > a:
                    ax.axis('off')
                    continue
                if a == b:
                    mean, sem, _ = self.binned_mean(T, keys[a], score, bins)
                    ax.fill_between(c, mean-sem, mean+sem, color='grey', alpha=0.3, lw=0)
                    ax.plot(c, mean, '-', color=fg, lw=1)
                    ax.set_ylim(0, vmax)
                    ax.yaxis.tick_right()
                else:
                    im = ax.imshow(planes[(a, b)].T, origin='lower', cmap='viridis', vmin=0, vmax=vmax,
                                   extent=[bins[0], bins[-1], bins[0], bins[-1]], aspect='auto')
                    ax.plot(0, 0, '+', color='w', ms=5, mew=0.8)
                    self._log_ticks(ax, 'y', labels=(b == 0))
                    if b == 0:
                        yl = ax.get_yticklabels()
                        yl[0].set_va('bottom'), yl[-1].set_va('top')
                    if b == 0:
                        ax.set_ylabel(label(T['names'][keys[a]]))
                ax.set_xlim(bins[0], bins[-1])
                self._log_ticks(ax, 'x', labels=(a == nk-1))
                if a == nk-1:  # end labels inside the panel, clear of the neighbours'
                    xl = ax.get_xticklabels()
                    xl[0].set_ha('left'), xl[-1].set_ha('right')
                if a == nk-1:
                    ax.set_xlabel(label(T['names'][keys[b]]))
        W, H = fig.get_size_inches()
        fig.subplots_adjust(left=0.6/W, right=1-0.4/W, bottom=0.5/H, top=1-0.1/H, wspace=0.12, hspace=0.12)
        # colorbar and title in the empty upper triangle
        if im is not None:
            fig.colorbar(im, cax=fig.add_axes([0.55, 0.80, 0.35, 0.02]), orientation='horizontal',
                         label='mean score: %s amplitude (mV), capped at %g%s' % (
                             '/'.join(self.TARGET_POPS), self.AMP_MIN,
                             ',\n0 if infeasible (constraints violated)' if feasible_only else ''))
        fig.text(0.55, 0.88, '%s\nscore on the 2D subspaces%s\n%i trials, +: baseline, blank: not sampled'
                 % (name, '\n'+self.where_text(where, tol) if where else '', len(score)),
                 va='bottom')
        self._finish(plt, fig, filename, 'projections')
        return fig, AX

    def plot_trial(self, name, trial_id, filename=None):
        """ re-run a trial and plot V (3 neurons in grey, population mean in the foreground color) """
        plt = self._pyplot(filename)
        V, rates, _ = self.simulate(self.model_from_params(self.get_trial(name, trial_id).params))
        t = np.arange(V[self.TARGET_POPS[0]].shape[1])*self._dt()
        fg = _fg()
        fig, AX = plt.subplots(len(V), 1, figsize=_figsize(5, 1.2*len(V)), sharex=True, squeeze=False)
        AX = AX[:, 0]
        for ax, (p, v) in zip(AX, V.items()):
            amp, f = self.oscillation(v)
            ax.plot(t, v[:3].T, lw=0.3, color='grey')
            ax.plot(t, v.mean(0), color=fg)
            ax.axhline(self.V_FLOOR, color='tab:red', ls=':', lw=0.5)
            ax.set_ylabel('%s\nV (mV)' % p)
            ax.set_title('%.1f mV pk-pk @ %.1f Hz, %.1f Hz' % (amp, f, rates[p]),
                         loc='right')
        AX[-1].set_xlabel('time (ms)')
        fig.suptitle('%s, trial %s' % (name, trial_id))
        fig.tight_layout()
        self._finish(plt, fig, filename, 'trial %s' % trial_id)
        return fig

    # ------------------------------------------------------------------ #
    #    command line
    # ------------------------------------------------------------------ #

    def cli(self, doc=None, argv=None):
        parser = argparse.ArgumentParser(description=(doc or '')+CLI_USAGE,
                                         formatter_class=argparse.RawTextHelpFormatter)
        parser.add_argument('action', choices=['run', 'show', 'summary', 'projections', 'trial', 'best'])
        parser.add_argument('id', nargs='?', default=None,
                            help='trial id (for "trial", e.g. w03:120), number of hits (for "best")')
        parser.add_argument('--sampler', choices=['qmc', 'tpe'], default='qmc')
        parser.add_argument('--trials', type=int, default=200)
        parser.add_argument('--hours', type=float, default=None,
                            help='run for this duration (instead of --trials)')
        parser.add_argument('--workers', type=int, default=max(1, os.cpu_count()//2))
        parser.add_argument('--save', action='store_true',
                            help='save figures in data/optuna/ instead of showing them')
        parser.add_argument('--style', default=None,
                            help='matplotlib style of the figures, e.g. "dark"')
        args = parser.parse_args(argv)
        name = self.study_name(args.sampler)
        if args.style:
            from statemod_network import set_style
            set_style(args.style)

        def fig(suffix):
            return self.DATA/('%s-%s.png' % (name, suffix)) if args.save else None

        if args.action == 'run':
            self.run(args.sampler, args.trials, args.hours, args.workers)
        elif args.action == 'show':
            self.show(name)
        elif args.action == 'summary':
            self.summary(name, fig('summary'))
        elif args.action == 'projections':
            self.projections(name, filename=fig('projections'))
        elif args.action == 'best':
            for i in self.best_hits(name, int(args.id or 3)):
                self.plot_trial(name, i, fig('trial-%s' % i.replace(':', '-')))
        else:
            self.plot_trial(name, args.id, fig('trial-%s' % str(args.id).replace(':', '-')))
