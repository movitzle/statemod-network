# Instructions for Claude

## The project

A thalamo-cortical spiking network (brian2, via the `snd` package) whose regime is modulated:

1. `circuits/oscill`: find a slow-oscillation regime with Optuna scans of the indegrees and of the background rate. Up to v4: L5Exc membrane potential oscillating at 2-7 Hz, > 8 mV peak-to-peak, physiological rates (this gave bursts: the population fires all at once). From v5: a sustained oscillation near 3 Hz with a drifting phase, i.e. a steady 2-4 Hz wavelet envelope of the L5Exc mean V and rate, with fluctuations mostly in the band.
2. `circuits/desynch` (in progress): start from the oscill regime and desynchronize it with an external modulatory drive `ModExc` switched on mid-simulation: the L5Exc slow oscillation present before the onset, low-rate (0.1-1 Hz), depolarized, asynchronous irregular firing after it.
3. `circuits/full` (in progress): the full circuit of `figures/Model-Drawing.svg` (thalamus TC, RE; cortex sExc, sPV, VIP, SST, dExc, dPV; drives Arousal and a background Bg; Periph, silent, for the inputs), three phases of arousal: slow oscillation, desynchronized at a low rate (< 1 Hz), desynchronized at a higher rate (1-10 Hz).
4. `integration/`: responses of the oscillating network to inputs (e.g. `spike_packet.py`, a spike packet onto TcExc).

`prelim/` holds the earlier exploratory networks (`*_ntwk.py`) and `snd_utils.py`.

## Setup on a new machine

```bash
git clone --recursive <url of statemod-network>    # or: git submodule update --init
uv sync                                            # Python 3.14 (.python-version), snd installed editable from the submodule
```

- brian2 compiles the models with Cython: on macOS this needs a C compiler (`xcode-select --install`). The first run of a model is slow (compilation), later runs reuse the cache.
- Run everything with `uv run ...` or the `.venv` kernel (the notebooks' kernel is "statemod-network (3.14.x)").
- Lab notebook figures: `save_fig` writes to `$STATEMOD_NOTEBOOK` (default `~/Documents/Notebook/Projects/Movitz-Postdoc/thalamo-cortical-Ntwk`), in the folder mirroring the repo folder of the script.

## Layout

- `spiking_network_dynamics/` (submodule, package `snd`, remote github.com/yzerlaut/spiking_network_dynamics): the simulation core. It has its own `CLAUDE.md`; changes there are committed and pushed in the submodule first.
- `prelim/snd_utils.py`: helpers on top of `snd`: `time_array`, `simulation(Model, with_Vm=3)`, `activity_plots(data)`, `population_rate`, `load`. Not a package: scripts put `prelim/` on `sys.path` themselves.
- `src/statemod_network/`: the package. `__init__.py`: `set_style('dark')`, `save_fig`, `notes_dir`. `scan.py`: the generic Optuna scan (`Scan`, `Criterion`, parameters `Indegree`/`AfferentRate`), see below. `wavelet.py`: Morlet wavelet transform `my_cwt` (normalized: the modulus of A·cos is ~A), `envelope_condition`. `spikes.py`: `cv2`, `count_correlation` (spike-train statistics of the desynch and full criteria).
- `circuits/oscill/`
  - `baseline.py`: the network (a nested `snd` model dict `Model`). Runnable as a script or as an interactive notebook (`# %%` cells).
  - `optuna_scan.py`: this circuit's scan: the varied parameters, the criteria, the study prefix, and the CLI. `scan` = `slow-oscill-v7` with `EnvelopeCriterion`, varying the indegrees, `BG_rate` and the adaptation `a_TcExc`, `b_TcExc`, `b_L5Exc` (v6: without the adaptation) (v5 was aborted: its violations drove TPE into silent networks; while no trial is feasible TPE ranks trials by the sum of their violations, so keep violations on comparable scales with the worst outcomes largest) (tstop 6 s: the wavelet edges take ~1 s at each end; parameters in x1/6-x6); `scan_v4` = `slow-oscill-v4` with `OscillCriterion`, kept to analyze v3/v4 (`scan_v4.STUDY_PREFIX = 'slow-oscill-v3'`).
  - `envelope.py`: wavelet envelope (2-4 Hz) of the L5Exc mean V and rate of `output.py`, with the condition mean ± s.d. of the envelope in an interval and √2·s.d.(signal)/mean(envelope) below a cap (sustained oscillation vs bursts).
  - `optuna_results.ipynb`: analysis of a study (summary, parallel coordinates of the hits, score projections, traces of a trial). Its last cell exports a trial as `output.py`.
  - `output.py`: a copy of `baseline.py` with the indegrees and the background rate of the chosen trial (currently `slow-oscill-v3-tpe`, trial 6660). Tracked: it is the input of the next steps.
- `circuits/desynch/`
  - `baseline.py`: loads `circuits/oscill/output.py` by its path (`importlib`, not `import output`), deep-copies its `Model` and adds: `BgExc` onto L5Exc and L5Inh (`indegree=0`; in oscill L5 has no external input, it is driven through TcExc only; to be moved into `oscill/baseline.py` with a new oscill study), the reticular population `ReInh` (EIF, N=100) -> TcExc (GABA, 10 nS, K=40), driven by ModExc only, and the afferent `ModExc` (same N, channel and weight as `BgExc`) onto every population with `indegree=0`. 12 s simulation; the ModExc rate is a sigmoid step from 0 to `MOD_rate` (5 Hz) at `MOD_ONSET` (5 s), width `MOD_WIDTH` (500 ms). Re-exporting a trial into `oscill/output.py` changes this baseline too.
  - `optuna_scan.py`: `scan` = `desynch-v1` with `DesynchCriterion`, varying the ModExc indegrees onto `POPS` (TcExc, ReInh; ModExc straight onto L5 only quickens a synchronous L5, and ReInh alone silences L5 by shutting TcExc) and all the BgExc indegrees. Windows: before = [transient + wavelet edge, onset - 3 widths] (constraint `oscill`: 2-4 Hz envelope of the L5Exc mean V >= 2 mV), after = [onset + 3 widths, end] (rate, mean V in -70/-60 mV, envelope < 1 mV, spike-count correlation `sync` < 0.01 in 10 ms bins, CV2 > 0.8; L5Inh and ReInh <= 20 Hz, TcExc <= 10 Hz). Violations in [0, 1], a silent L5Exc (too few spikes for sync/CV2) counting 1 on those. The windows need the 12 s: shorter, the 2 Hz wavelets see the step from the before window, and CV2 is undefined at 0.1-0.3 Hz.
  - `optuna_results.ipynb`: as oscill's, plus the constraints one by one (fraction satisfied per parameter bin) and the before/after trade-off; near-hits (smallest total violation) while there are few hits; with `EXPORT = True` it calls `optuna_scan.export_trial`, which writes `output.py`: `baseline.py`'s Model with the trial's indegrees, plus a `# %%` cell that simulates and plots it (`__file__` is undefined in the VS Code interactive window: `output.py` falls back on the working directory to find `baseline.py`).
- `circuits/full/`
  - `baseline.py`: self-contained, the drawing's names and its connections (no sExc -> dExc, no recurrent inhibition, no SST -> PV/VIP; see the daily note of 2026-12-24), plus a background `Bg` onto every population (indegree 36 onto TC, the oscill BgExc, 0 elsewhere; Periph -> TC is kept with a rate of 0, for the inputs, and not scanned): with the drawn connections alone the cortex is driven by TC only and goes silent once RE shuts TC. Starting values: the TC/dExc/dPV loop of oscill v3 trial 6660 (TcExc -> TC, L5Exc -> dExc, L5Inh -> dPV, BgExc -> Bg), Arousal onto TC and RE of desynch w02:72, the new projections copied from the analogous ones. 20 s; Arousal 0 -> 5 -> 10 Hz, sigmoid steps (500 ms) at 5 and 13 s.
  - `optuna_scan.py`: `scan` = `full-v1` with `ArousalCriterion`, varying 28 indegrees (all but Periph -> TC) (x1/4-x4, Arousal and Bg in 1-100). Phases osc [transient + edge, 3.5 s], low [6.5, 11.5 s], high [14.5, 20 s], for dExc: osc envelope >= 2 mV; low 0.1-1 Hz, mean V -70/-60 mV; low and high: envelope < 1 mV, sync < 0.01, CV2 > 0.8; high 1-10 Hz, mean V >= -60 mV, s.d. of the single-neuron V < 4 mV; other populations below RATE_MAX in low and high. Violations recomputed from the stored measures (`violations`). ~90 s per trial.
- `run.sh`: the long server scan (`slow-oscill-v7-tpe`, 96 h, 36 workers), to run inside `screen`; logs to `data/optuna/slow-oscill-v7-tpe.log`.
- `data/`: simulation outputs, not in git (`data/optuna/` is gitignored, the rest is left untracked).

## Model format

`snd` model dicts with brian2 units everywhere:

```python
Model = {'dt': 0.1*ms, 'tstop': 4000*ms, 'seed': 3,
         'channels': {'AMPA': dict(kind='exp', E=0*mV, tau=5*ms), ...},
         'populations': {'TcExc': dict(N=200, kind='AdExp', params=dict(CELL, a=60*nS, ...)), ...},
         'afferents': {'BgExc': dict(N=100)},          # Poisson drives; 'rate' = array sampled every dt, set after the dict
         'projections': {('TcExc', 'L5Exc'): dict(channel='AMPA', w=8*nS, indegree=38), ...}}
```

- Connectivity is a fixed indegree per projection (each post neuron gets exactly K inputs). `indegree=0` is valid (no input).
- Afferents are not neuron groups: each projection from an afferent is a Poisson drive of `indegree` synapses at the afferent's `rate`.
- The adaptation variable is `w_adapt`; `w` is the synaptic weight.

## Optuna scans (`src/statemod_network/scan.py`)

The generic part (`scan.py`) simulates, runs Optuna, stores and analyzes. Each circuit's `optuna_scan.py` gives `Scan(Model, prefix, params, criterion, ...)`:

- `params`: the varied parameters, every other parameter stays at its baseline value. `Indegree(Model, pre, post)` -> `K_<pre>_<post>`, `AfferentRate(Model, aff, name=...)` -> `<aff>_rate` (oscill uses `name='BG_rate'`), `CellParam(Model, pop, key, unit)` -> `<key>_<pop>` (a membrane parameter in `unit`, e.g. `b_L5Exc` in pA; cell parameters are brian2 namespace constants, read at run time: no recompilation per trial), `all_indegrees(Model, exclude=...)`. Log-uniform in [x/range_, x*range_] around the baseline x, or explicit `low`/`high` (needed for a baseline of 0, e.g. the `ModExc` projections of desynch). New kinds of parameters subclass `Param` with an `apply(M, value)` method (a class, not a closure: the scan is pickled into the spawned workers).
- `criterion`: a `Criterion` subclass defined in the circuit. `measures(rec)` returns a dict with `exploded`, `violations` (feasible when all <= 0), `score`, and per-population measures (`{pop: value}`, they become the `<measure>_<pop>` columns of `load_table`). `rec` holds V (clipped at VT), the population rates (binned at `v_dt`), the mean rates, the spike trains (`spikes[pop] = (i, t in ms)`), the population sizes `N`, `exploded`, `t_transient`, `t_stop`. Overridable: `hit`, `rank` (order of `best_hits`), `CATEGORIES`, `describe`, `trial_title`, `summary_panel` (panel B of `summary`).

Each trial simulates `tstop` (3 s by default; 6 s for the envelope criterion, which counts a trial as runaway when less than `min_duration` remains once the transient and the wavelet edges are removed) and stores the criterion's measures in the trial user attribute `m`. In the analysis, parameters are relative to their reference value (the baseline, or the center of [low, high] for a baseline of 0).

```bash
uv run circuits/oscill/optuna_scan.py run --hours 4 --sampler tpe --workers 36
uv run circuits/oscill/optuna_scan.py run --trials 40 --workers 4      # qmc (default), a quick local test
uv run circuits/oscill/optuna_scan.py show | summary --save | projections --save | best 3 | trial <id>
```

- Samplers: `qmc` (Sobol, unbiased map) writes one journal per worker, `data/optuna/<study>/wNN.journal`, with trial ids `'wNN:number'`. `tpe` (adaptive) writes one shared journal, `data/optuna/<study>.journal`, with numeric trial ids. Study name = `<prefix>-<sampler>`, e.g. `slow-oscill-v3-tpe`.
- `data/optuna/<study>/cython-cache/` holds the compiled code of the workers: machine-specific, never copy it between computers.
- **Bump the prefix (`-v4`, ...) whenever `baseline.py` or the criteria in `optuna_scan.py` change.** Hits and feasibility are read from the violations stored when each trial ran, while the analysis expresses parameters relative to the *current* baseline. Continuing a study after such a change mixes incompatible trials.

## Laptop / server workflow

Quick, small scans on the laptop; long scans on the server (`lab-server`, 40 cores, run inside `screen`). Results come back by syncing `data/optuna/`, while code goes through git. The Optuna journals are append-only text files, so a one-way rsync works, even while a scan is still running (Optuna ignores an incomplete last line).

```bash
# on the laptop, pull the server's studies (never the other way for a given study)
rsync -av --exclude 'cython-cache/' lab-server:code/yann/statemod-network/data/optuna/ data/optuna/
```

Rules:

- Before a server scan, commit and push the code (`baseline.py`, `optuna_scan.py`), then pull it on the server. The analysis on the laptop recomputes everything from the journal plus the current code, so both machines need the same `baseline.py` for a given study.
- Give laptop test scans their own prefix (e.g. `slow-oscill-v4-test`). A study written on both machines under the same name is overwritten by the next sync, and journals cannot be merged by rsync.
- Exclude `cython-cache/` from the sync (compiled for the server).
- `--workers` defaults to half the cores: set it explicitly on the laptop.

## Figures

- Plots for the lab notes use the dark style (`set_style('dark')`, white on black); `SAVE = True` cells write them with `save_fig` into the notebook folder mirroring the repo.
- Keep the notebooks light: matplotlib figures only. Interactive optuna/plotly figures made `optuna_results.ipynb` ~18 MB and were removed.

## Git

- "Commit all changes" means tracked files only (`git add -u`); `data/` and scratch files stay out unless asked.
- This repo is itself a submodule of the lab-notebook repo (`~/code/yann`). Commit and push in order: `spiking_network_dynamics` first (remote `origin` = yzerlaut), then this repo with the updated submodule pointer, then the lab-notebook pointer to this repo.
