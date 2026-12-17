# Instructions for Claude

## The project

A thalamo-cortical spiking network (brian2, via the `snd` package) whose regime is modulated:

1. `circuits/oscill`: find a slow-oscillation regime (L5Exc membrane potential oscillating at 2-7 Hz, > 8 mV peak-to-peak, physiological rates) with Optuna scans of the indegrees and of the background rate.
2. `circuits/desynch` (next step, in progress): start from the oscill regime and desynchronize it with an external modulatory drive `ModExc`.
3. `integration/`: responses of the oscillating network to inputs (e.g. `spike_packet.py`, a spike packet onto TcExc).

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
- `src/statemod_network/`: the package. `__init__.py`: `set_style('dark')`, `save_fig`, `notes_dir`. `scan.py`: the generic Optuna scan (`Scan` class), see below.
- `circuits/oscill/`
  - `baseline.py`: the network (a nested `snd` model dict `Model`). Runnable as a script or as an interactive notebook (`# %%` cells).
  - `optuna_scan.py`: configures a `Scan` for this circuit (study prefix, target, criteria) and exposes its CLI.
  - `optuna_results.ipynb`: analysis of a study (summary, parallel coordinates of the hits, score projections, traces of a trial). Its last cell exports a trial as `output.py`.
  - `output.py`: a copy of `baseline.py` with the indegrees and the background rate of the chosen trial (currently `slow-oscill-v3-tpe`, trial 6660). Tracked: it is the input of the next steps.
- `circuits/desynch/baseline.py`: loads `circuits/oscill/output.py` by its path (`importlib`, not `import output`), deep-copies its `Model` and adds the afferent `ModExc` (same N, channel and weight as `BgExc`) onto every population with `indegree=0`, at rate `MOD_rate` (= `BG_rate` for now). Re-exporting a trial into `oscill/output.py` changes this baseline too.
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

Parameters: `K_<pre>_<post>` (each projection's indegree) and `BG_rate`, log-uniform in [x/RANGE, x*RANGE] around the baseline. Weights stay fixed. Each trial simulates `tstop` (3 s), drops the transient, and stores its measures in the trial user attribute `m`: amplitude and peak frequency of the band-passed mean V, rates, 1st percentile of V, and the constraint violations.

```bash
uv run circuits/oscill/optuna_scan.py run --hours 4 --sampler tpe --workers 36
uv run circuits/oscill/optuna_scan.py run --trials 40 --workers 4      # qmc (default), a quick local test
uv run circuits/oscill/optuna_scan.py show | summary --save | projections --save | best 3 | trial <id>
```

- Samplers: `qmc` (Sobol, unbiased map) writes one journal per worker, `data/optuna/<study>/wNN.journal`, with trial ids `'wNN:number'`. `tpe` (adaptive) writes one shared journal, `data/optuna/<study>.journal`, with numeric trial ids. Study name = `<prefix>-<sampler>`, e.g. `slow-oscill-v3-tpe`.
- `data/optuna/<study>/cython-cache/` holds the compiled code of the workers: machine-specific, never copy it between computers.
- **Bump the prefix (`-v4`, ...) whenever `baseline.py` or the criteria in `optuna_scan.py` change.** Hits and feasibility are read from the violations stored when each trial ran, while the analysis expresses parameters relative to the *current* baseline. Continuing a study after such a change mixes incompatible trials.
- Known limit: a baseline indegree of 0 (the `ModExc` projections of desynch) gives a search range [1, ...] that excludes its own baseline value. Scanning `ModExc` needs its own handling in `search_space`.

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
