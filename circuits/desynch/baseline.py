"""
Baseline of the desynchronization step: the slow-oscillation network of
`circuits/oscill/output.py` (trial exported from optuna_results.ipynb),
plus an external Poisson population "ModExc" (modeled on "BgExc") projecting
onto all populations, with a zero connectivity to start with (indegree=0):
increase `indegree` in Model['projections'][('ModExc', <pop>)] to switch it on.
"""
import sys, copy, pathlib, importlib.util

import numpy as np
from brian2 import ms, mV, nS, pF, pA, Hz

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'prelim'))  # snd_utils, used by oscill/output.py
import snd_utils as su

# load circuits/oscill/output.py by its path (a plain `import output` would be ambiguous)
_spec = importlib.util.spec_from_file_location('oscill_output',
                                               HERE.parent / 'oscill' / 'output.py')
oscill = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oscill)

CELL = oscill.CELL
BG_rate = oscill.BG_rate
MOD_rate = BG_rate   # rate per ModExc synapse, same as BgExc to start with

Model = copy.deepcopy(oscill.Model)

# ModExc: same as BgExc (N, channel, weight), onto all populations, indegree 0
bg = Model['afferents']['BgExc']
bg_proj = Model['projections'][('BgExc', 'TcExc')]
Model['afferents']['ModExc'] = dict(N=bg['N'])
for pop in Model['populations']:
    Model['projections'][('ModExc', pop)] = dict(channel=bg_proj['channel'],
                                                 w=bg_proj['w'], indegree=0)

t = su.time_array(Model)
Model['afferents']['ModExc']['rate'] = MOD_rate*np.ones(len(t))
