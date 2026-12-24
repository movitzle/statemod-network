"""
Generic Optuna scan of a circuit: varies a chosen set of parameters around a
baseline model, simulates each trial, and scores it with a criterion. The
circuits of `circuits/` define what is varied and how a trial is selected:

    from statemod_network.scan import Scan, Criterion, Indegree, AfferentRate, all_indegrees
    from baseline import Model

    class MyCriterion(Criterion):
        CATEGORIES = {...}                      # see Criterion
        def measures(self, rec): ...            # -> dict with violations and score

    params = all_indegrees(Model) + [AfferentRate(Model, 'BgExc', name='BG_rate')]
    scan = Scan(Model, 'my-study-v1', params, MyCriterion())
    if __name__ == '__main__':
        scan.cli(__doc__)

Parameters (`Param` objects): log-uniform in [low, high]; every parameter of
the model that is not in the list stays at its baseline value.
    Indegree(Model, pre, post)    -> 'K_<pre>_<post>' (integer, capped at N_pre)
    AfferentRate(Model, aff)      -> '<aff>_rate' (Hz, constant in time)
    CellParam(Model, pop, key, unit) -> '<key>_<pop>' (e.g. 'b_L5Exc' in pA)
    default range: [x/range_, x*range_] around the baseline value x; a baseline
    of 0 (e.g. a projection switched off) needs explicit `low` and `high`.
In the analysis a parameter is expressed relative to its reference value: the
baseline value (or the geometric center of [low, high] when the baseline is 0).

Each trial simulates `tstop`, records V (N_RECORD neurons per population,
clipped at VT, sampled every V_DT) and the population rates, and passes this
record to the criterion; its measures are stored in the trial user attribute
'm'. Runaway networks (mean rate > MAX_RATE over 100 ms, checked after
t_transient) are stopped early.

Samplers:
    qmc : scrambled Sobol sequence, an unbiased map of the space. One study per
          worker (data/optuna/<study>/wNN.journal), merged by the analysis;
          trial ids are 'wNN:number'.
    tpe : adaptive, concentrates around the hits. One study shared by the
          workers (data/optuna/<study>.journal); trial ids are numbers.
"""
import os, copy, time, pathlib, argparse, warnings

import numpy as np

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
    uv run <circuit>/optuna_scan.py best 3 --save   # V traces of the 3 best hits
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


# ------------------------------------------------------------------ #
#    parameters
# ------------------------------------------------------------------ #

class Param:
    """
    a scanned parameter: log-uniform in [low, high], `apply(M, value)` sets it
    in a model copy (subclasses are classes, not closures: the scan is pickled
    into the workers)
    """

    def __init__(self, name, baseline, low, high, is_int=False):
        if not 0 < low < high:
            raise ValueError('%s: need 0 < low < high (log-uniform), got [%g, %g]'
                             % (name, low, high))
        self.name, self.baseline, self.low, self.high = name, baseline, low, high
        self.is_int = is_int

    @property
    def ref(self):
        """ reference value of the analysis (value / ref) """
        return self.baseline if self.baseline > 0 else np.sqrt(self.low*self.high)

    def apply(self, M, value):
        raise NotImplementedError

    def suggest(self, trial):
        f = trial.suggest_int if self.is_int else trial.suggest_float
        return f(self.name, self.low, self.high, log=True)

    def __repr__(self):
        return '%s(%s: %g in [%g, %g])' % (type(self).__name__, self.name,
                                           self.baseline, self.low, self.high)


def _n_pre(Model, pop):
    group = 'populations' if pop in Model['populations'] else 'afferents'
    return Model[group][pop]['N']


class Indegree(Param):
    """ indegree of the projection pre -> post, 'K_<pre>_<post>' """

    def __init__(self, Model, pre, post, range_=4., low=None, high=None):
        k = int(Model['projections'][(pre, post)]['indegree'])
        n_pre = _n_pre(Model, pre)
        low = max(1, int(k/range_)) if low is None else low
        high = max(2, min(int(k*range_), n_pre)) if high is None else min(high, n_pre)
        super().__init__('K_%s_%s' % (pre, post), k, low, high, is_int=True)
        self.projection = (pre, post)

    def apply(self, M, value):
        M['projections'][self.projection]['indegree'] = int(value)


class AfferentRate(Param):
    """ constant rate (Hz) of the afferent `aff`, '<aff>_rate' by default """

    def __init__(self, Model, aff, range_=4., low=None, high=None, name=None):
        r = float(np.mean(Model['afferents'][aff]['rate']/Hz))
        super().__init__(name or '%s_rate' % aff, r,
                         r/range_ if low is None else low,
                         r*range_ if high is None else high)
        self.afferent = aff

    def apply(self, M, value):
        M['afferents'][self.afferent]['rate'] = value*Hz*np.ones(int(M['tstop']/M['dt']))


class CellParam(Param):
    """ membrane parameter `key` of the population `pop` (e.g. a, b), '<key>_<pop>', in `unit` """

    def __init__(self, Model, pop, key, unit, range_=4., low=None, high=None, name=None):
        x = float(Model['populations'][pop]['params'][key]/unit)
        super().__init__(name or '%s_%s' % (key, pop), x,
                         x/range_ if low is None else low,
                         x*range_ if high is None else high)
        self.pop, self.key, self.unit = pop, key, unit

    def apply(self, M, value):
        M['populations'][self.pop]['params'][self.key] = value*self.unit


def all_indegrees(Model, range_=4., exclude=()):
    """ an Indegree for every projection of Model except those in `exclude` """
    return [Indegree(Model, pre, post, range_=range_)
            for (pre, post) in Model['projections'] if (pre, post) not in exclude]


# ------------------------------------------------------------------ #
#    criterion
# ------------------------------------------------------------------ #

class Criterion:
    """
    how a circuit's trials are measured and selected (subclassed in circuits/)

    measures(rec) must return a JSON-serializable dict with at least
        'exploded'   : bool
        'violations' : {constraint: value}, feasible when all <= 0
        'score'      : float, maximized by optuna
    plus any measures; those given per population ({pop: value}) become the
    columns '<measure>_<pop>' of Scan.load_table.

    rec, the record of a trial (see Scan.simulate):
        t (ms), dt (ms), V {pop: (n, T) mV, clipped at VT}, rate {pop: (T,) Hz,
        population rate averaged in bins of dt}, mean_rate {pop: Hz},
        spikes {pop: (neuron indices, times in ms)}, N {pop: size},
        exploded, t_transient (ms), t_stop (ms, < tstop if stopped as runaway)

    CATEGORIES: ordered {key: description} of the outcomes, for the counts:
    'runaway', then the constraints (the first violated one is the category),
    then 'small' (feasible, not a hit) and 'hit'.
    """
    CATEGORIES = {'runaway': 'runaway (stopped)', 'small': 'feasible, not a hit', 'hit': 'hit'}
    SCORE_LABEL = 'score'
    TARGET_POPS = []   # populations shown first in the trial figures

    def measures(self, rec):
        raise NotImplementedError

    def violations(self, m):
        """
        {constraint: value} of a stored trial, as used by the analysis (feasible,
        hit, category): by default those stored when the trial ran; a criterion
        can recompute them from the stored measures with its current thresholds
        (re-evaluate a study with other thresholds, no re-simulation)
        """
        return m['violations']

    def feasible(self, m):
        return all(v <= 0 for v in self.violations(m).values())

    def hit(self, m):
        return self.feasible(m)

    def rank(self, m):
        """ order of the hits in Scan.best_hits (largest first) """
        return m['score']

    def category(self, m):
        """ first failed criterion """
        if m['exploded']:
            return 'runaway'
        viol = self.violations(m)
        for key in self.CATEGORIES:
            if viol.get(key, 0) > 0:
                return key
        return 'hit' if self.hit(m) else 'small'

    def describe(self, m, pops=None):
        """ one-line summary of a trial (progress reports, Scan.show) """
        return 'score %.3g' % m['score']

    def trial_title(self, m, pop):
        """ title of the V panel of `pop` in Scan.plot_trial """
        return '%.1f Hz' % m.get('rate', {}).get(pop, np.nan)

    def decorate_trial(self, ax, pop):
        """ extra elements on the V panel of `pop` in Scan.plot_trial """

    def summary_panel(self, fig, ax, T, sub):
        """ panel B of Scan.summary (default: score histogram); sub: trial subsample """
        ax.hist(T['score'][sub], bins=40, color='grey')
        ax.set_xlabel(self.SCORE_LABEL)
        ax.set_ylabel('trials')
        ax.set_title('B. score', loc='left')


# ------------------------------------------------------------------ #
#    scan
# ------------------------------------------------------------------ #

class Scan:

    def __init__(self, Model, prefix, params, criterion,
                 tstop=3000*ms,
                 t_transient=500*ms,
                 n_record=20,               # neurons whose V is recorded
                 v_dt=1*ms,                 # sampling of V and of the population rates
                 max_rate=50*Hz,            # runaway networks are stopped (infeasible)
                 axis_range=None,           # analysis axes: [ref/axis_range, ref*axis_range]
                 data=DATA):
        self.BASELINE = Model
        self.STUDY_PREFIX = prefix
        self.params = {p.name: p for p in params}
        if len(self.params) != len(params):
            raise ValueError('duplicate parameter names')
        self.criterion = criterion
        self.TSTOP = tstop
        self.T_TRANSIENT = t_transient
        self.N_RECORD = n_record
        self.V_DT = v_dt
        self.MAX_RATE = max_rate
        self.DATA = pathlib.Path(data)
        # span of the analysis axes (default: largest |log(value/ref)| of the ranges)
        self.RANGE = float(axis_range or np.exp(max(max(np.log(p.high/p.ref), np.log(p.ref/p.low))
                                                    for p in params)))

    label = staticmethod(label)

    @property
    def CATEGORIES(self):
        return self.criterion.CATEGORIES

    def study_name(self, sampler):
        return '%s-%s' % (self.STUDY_PREFIX, sampler)

    # ------------------------------------------------------------------ #
    #    parameters
    # ------------------------------------------------------------------ #

    def search_space(self):
        """ {name: (baseline, low, high, is_int)} """
        return {n: (p.baseline, p.low, p.high, p.is_int) for n, p in self.params.items()}

    def baseline_params(self):
        """ the baseline values (clipped to the ranges), the first trial of a study """
        return {n: (int if p.is_int else float)(np.clip(p.baseline, p.low, p.high))
                for n, p in self.params.items()}

    def model_from_params(self, params):
        """ simulation-ready copy of the baseline with `params` applied """
        M = copy.deepcopy(self.BASELINE)
        M['tstop'] = self.TSTOP
        for name, value in params.items():
            self.params[name].apply(M, value)
        M['record'] = {pop: dict(spikes=True, rate=True, variables=['V'],
                                 record=self.N_RECORD, dt=self.V_DT)
                       for pop in M['populations']}
        return M

    # ------------------------------------------------------------------ #
    #    simulation
    # ------------------------------------------------------------------ #

    def simulate(self, M):
        """ record of the trial (dict, see Criterion) """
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
        max_rate, t_check = self.MAX_RATE, self.T_TRANSIENT+100*ms

        # mean rate over the last 100 ms, checked once the transient is over (a
        # synchronous burst at the start, from the initial conditions, is not a runaway)
        @b2.network_operation(dt=100*ms)
        def stop_runaway(t):
            n = sum(net['%s_spikes' % p].num_spikes for p in pops)
            if t >= t_check and (n-state['last'])/Ntot/(100*ms) > max_rate:
                state['exploded'] = True
                net.stop()
            state['last'] = n

        net.add(stop_runaway)
        net.run(M['tstop'])
        dt = float(self.V_DT/ms)
        rec = dict(dt=dt, exploded=state['exploded'], t_transient=float(self.T_TRANSIENT/ms),
                   t_stop=float(net.t/ms), V={}, rate={}, mean_rate={}, spikes={}, N={})
        for p in pops:
            VT = float(M['populations'][p]['params']['VT']/mV)
            rec['V'][p] = np.minimum(np.array(net['%s_state' % p].V/mV), VT)
            rate = np.asarray(net['%s_rate' % p].rate/Hz)
            n = max(1, int(round(dt/float(M['dt']/ms))))
            rec['rate'][p] = rate[:len(rate)//n*n].reshape(-1, n).mean(1)
            rec['mean_rate'][p] = net['%s_spikes' % p].num_spikes/M['populations'][p]['N']/float(M['tstop']/b2.second)
            sp = net['%s_spikes' % p]
            rec['spikes'][p] = (np.asarray(sp.i), np.asarray(sp.t/ms))
            rec['N'][p] = M['populations'][p]['N']
        rec['t'] = np.arange(rec['V'][pops[0]].shape[1])*dt
        return rec

    # ------------------------------------------------------------------ #
    #    optuna
    # ------------------------------------------------------------------ #

    def objective(self, trial):
        params = {n: p.suggest(trial) for n, p in self.params.items()}
        m = self.criterion.measures(self.simulate(self.model_from_params(params)))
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
        print('%s %s trial %6i  %s  [%s]' % (time.strftime('%H:%M:%S'), study.study_name,
                                             trial.number, self.criterion.describe(m),
                                             self.criterion.category(m)), flush=True)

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
        # an error in a trial is logged (with its traceback) and the trial marked
        # FAIL (left out of the analysis), the worker goes on
        study.optimize(self.objective, n_trials=n_trials,
                       timeout=None if hours is None else 3600*hours,
                       callbacks=[self._report], catch=(Exception,))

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
        print('varied: ' + ', '.join('%s [%g, %g]' % (n, p.low, p.high)
                                     for n, p in self.params.items()), flush=True)
        self._use_cache(name)  # compile once, before the workers start
        t0 = time.time()
        self.simulate(self.model_from_params(self.baseline_params()))
        print('cache warmed up in %.0fs' % (time.time()-t0), flush=True)
        if hours:
            per_worker = [None]*workers
        else:
            per_worker = [n_trials//workers+(i < n_trials % workers) for i in range(workers)]
        # the Scan (settings, parameters, criterion, baseline model) is pickled
        # into the spawned workers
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
            id, names, X (params / ref), m, hit, feasible, score, category, rank,
            <measure>_<pop> (the per-population measures of the criterion)
        """
        trials, ids = [], []
        for prefix, study in self.shards(name):
            for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]):
                if 'm' in t.user_attrs:
                    trials.append(t)
                    ids.append('%s%i' % (prefix, t.number))
        names = list(self.params)
        ref = {n: p.ref for n, p in self.params.items()}
        c = self.criterion
        M = [t.user_attrs['m'] for t in trials]
        T = dict(id=np.array(ids), names=names,
                 X=np.array([[t.params[n]/ref[n] for n in names] for t in trials]).reshape(-1, len(names)),
                 m=M,
                 hit=np.array([c.hit(m) for m in M], dtype=bool),
                 feasible=np.array([c.feasible(m) for m in M], dtype=bool),
                 score=np.array([m['score'] for m in M]),
                 rank=np.array([c.rank(m) for m in M]),
                 category=np.array([c.category(m) for m in M]))
        pops = list(self.BASELINE['populations'])
        keys = [k for k, v in (M[0].items() if M else [])
                if isinstance(v, dict) and k != 'violations' and set(v) <= set(pops)]
        for key in keys:
            for p in pops:
                T['%s_%s' % (key, p)] = np.array([m[key].get(p, np.nan) for m in M], dtype=float)
        return T

    def _bins(self, nbins):
        """ bins of log(value / ref) """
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
        """ 5-95% range of the hits, in units of the reference value """
        X = T['X'][T['hit']]
        return {n: tuple(np.percentile(X[:, k], [5, 95])) for k, n in enumerate(T['names'])}

    def best_hits(self, name, n=5, T=None):
        """ ids of the n hits ranked first by the criterion (Criterion.rank) """
        T = self.load_table(name) if T is None else T
        order = np.argsort(-np.where(T['hit'], T['rank'], -np.inf), kind='stable')
        return list(T['id'][order[:min(n, T['hit'].sum())]])

    @staticmethod
    def select(T, where, tol=1.15):
        """
        the trials whose parameters lie in given ranges (in units of the reference value)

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
        print('\nbest hits:')
        pops = list(self.BASELINE['populations'])
        for i in self.best_hits(name, n_best, T):
            m = T['m'][list(T['id']).index(i)]
            print('   trial %-10s %s' % (i, self.criterion.describe(m, pops)))
        print('\nparameter ranges of the hits (5-95%, x reference):')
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
        set_ticks(np.log(values), [('/%.2g' % (1/v)) if v < 1 else ('×%.2g' % v) for v in values]
                  if labels else [])

    def summary(self, name, filename=None, max_points=20000, T=None):
        """
        A. outcome of the trials (first failed criterion)
        B. criterion-specific panel (Criterion.summary_panel)
        C. P(hit) along each parameter (sorted by influence)
        D. P(hit) in the plane of the two most influential parameters
        """
        plt = self._pyplot(filename)
        T = self.load_table(name) if T is None else T
        n, R = len(T['hit']), self.RANGE
        sub = np.random.default_rng(0).permutation(n)[:max_points]
        bins = self._bins(12)
        ticks = [1/R, 1/np.sqrt(R), 1, np.sqrt(R), R]

        fig = plt.figure(figsize=_figsize(7.5, 5), layout='constrained')
        gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 1, 1.1])

        ax = fig.add_subplot(gs[0, 0])
        counts = [(T['category'] == c).sum() for c in self.CATEGORIES]
        colors = {'runaway': 'tab:orange', 'small': 'grey', 'hit': 'tab:red'}
        others = iter(['tab:purple', 'tab:brown', 'tab:blue', 'tab:olive', 'tab:cyan', 'tab:pink'])
        ax.barh(range(len(counts)), counts,
                color=[colors.get(c) or next(others, 'tab:gray') for c in self.CATEGORIES])
        ax.set_yticks(range(len(counts)), list(self.CATEGORIES.values()))
        for i, c in enumerate(counts):
            ax.text(c, i, ' %.1f%%' % (100*c/max(n, 1)), va='center')
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(plt.MaxNLocator(2))
        ax.xaxis.set_major_formatter(lambda x, _: '%gk' % (x/1e3) if x else '0')
        ax.set_xlabel('trials')
        ax.set_title('A. %i trials, %i hits' % (n, T['hit'].sum()), loc='left')
        fig.suptitle(name, x=0.01, ha='left')

        self.criterion.summary_panel(fig, fig.add_subplot(gs[0, 1]), T, sub)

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
        ax.set_xlabel('value / reference value')
        ax.set_title('C. hit probability along each parameter (sorted by influence)', loc='left')

        ax = fig.add_subplot(gs[:, 2])
        if len(order) > 1:
            k1, k2 = order[:2]
            im = ax.imshow(self.binned_mean_2d(T, k1, k2, T['hit'].astype(float), bins).T,
                           origin='lower', cmap='magma', extent=[bins[0], bins[-1], bins[0], bins[-1]],
                           aspect='equal', vmin=0, vmax=pmax)
            ax.plot(0, 0, '+', color='w', ms=6)
            self._log_ticks(ax, 'x', ticks)
            self._log_ticks(ax, 'y', ticks)
            ax.set_xlabel(label(T['names'][k1]))
            ax.set_ylabel(label(T['names'][k2]))
            ax.set_title('D. P(hit), scale of C\n+: reference, blank: no trial', loc='left')
        else:
            ax.axis('off')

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
        vmax          : top of the color scale (default: highest 2D bin mean)
        where         : only the trials with parameters in these ranges, see `select`,
                        e.g. {'BG_rate': 0.5} (x0.5 of the reference, +/- factor tol);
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
                         label='mean score: %s%s' % (
                             self.criterion.SCORE_LABEL,
                             ',\n0 if infeasible (constraints violated)' if feasible_only else ''))
        fig.text(0.55, 0.88, '%s\nscore on the 2D subspaces%s\n%i trials, +: reference, blank: not sampled'
                 % (name, '\n'+self.where_text(where, tol) if where else '', len(score)),
                 va='bottom')
        self._finish(plt, fig, filename, 'projections')
        return fig, AX

    def plot_trial(self, name, trial_id, filename=None):
        """ re-run a trial and plot V (3 neurons in grey, population mean in the foreground color) """
        plt = self._pyplot(filename)
        rec = self.simulate(self.model_from_params(self.get_trial(name, trial_id).params))
        m = self.criterion.measures(rec)
        fg = _fg()
        pops = list(self.criterion.TARGET_POPS) + [p for p in rec['V'] if p not in self.criterion.TARGET_POPS]
        fig, AX = plt.subplots(len(pops), 1, figsize=_figsize(5, 1.2*len(pops)), sharex=True, squeeze=False)
        AX = AX[:, 0]
        for ax, p in zip(AX, pops):
            v = rec['V'][p]
            ax.plot(rec['t'], v[:3].T, lw=0.3, color='grey')
            ax.plot(rec['t'], v.mean(0), color=fg)
            self.criterion.decorate_trial(ax, p)
            ax.set_ylabel('%s\nV (mV)' % p)
            ax.set_title(self.criterion.trial_title(m, p), loc='right')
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
