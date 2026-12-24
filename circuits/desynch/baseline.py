"""
Baseline of the desynchronization step: the slow-oscillation network of
`circuits/oscill/output.py` (trial exported from optuna_results.ipynb),
plus BgExc projections onto L5Exc and L5Inh (indegree 0: set by the scan),
a reticular population "ReInh" (inhibiting TcExc, driven only by ModExc)
and an external Poisson population "ModExc" (modeled on "BgExc") projecting
onto all populations, with a zero connectivity to start with (indegree=0):
increase `indegree` in Model['projections'][('ModExc', <pop>)] to switch it on.

12 s simulation: the ModExc rate is a step from 0 to MOD_rate at MOD_ONSET,
smoothed by a sigmoid of width MOD_WIDTH (oscillation before, modulation after).
"""
import sys, copy, pathlib, importlib.util

import numpy as np
from brian2 import ms, mV, nS, pF, pA, Hz

# this folder (in an interactive session: no __file__, the cwd is this folder)
HERE = pathlib.Path(__file__).resolve().parent if '__file__' in globals() else pathlib.Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'prelim'))  # snd_utils, used by oscill/output.py
import snd_utils as su

# load circuits/oscill/output.py by its path (a plain `import output` would be ambiguous)
_spec = importlib.util.spec_from_file_location('oscill_output',
                                               HERE.parent / 'oscill' / 'output.py')
oscill = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oscill)

CELL = oscill.CELL
BG_rate = oscill.BG_rate
MOD_rate = 5*Hz        # rate per ModExc synapse, after the onset
MOD_ONSET = 5000*ms    # middle of the step
MOD_WIDTH = 500*ms     # sigmoid width: 1/(1 + exp(-(t - MOD_ONSET)/MOD_WIDTH))

Model = copy.deepcopy(oscill.Model)
Model['tstop'] = 12000*ms

# Reticular Nucleus population (Inh), inhibiting the thalamus; no input but
# ModExc: silent (and the oscill network unchanged) while ModExc is off
Model['populations']['ReInh'] = dict(N=100, kind='EIF', params=dict(CELL))
Model['projections'][('ReInh', 'TcExc')] = dict(channel='GABA', w=10*nS, indegree=40)

bg = Model['afferents']['BgExc']
bg_proj = Model['projections'][('BgExc', 'TcExc')]

# BgExc onto the cortex (L5Exc, L5Inh), same channel and weight as onto TcExc,
# indegree 0 (the oscill network unchanged) until the scan sets them
# (to be moved into circuits/oscill/baseline.py with a new oscill study)
for pop in ['L5Exc', 'L5Inh']:
    Model['projections'][('BgExc', pop)] = dict(channel=bg_proj['channel'],
                                                w=bg_proj['w'], indegree=0)

# ModExc: same as BgExc (N, channel, weight), onto all populations, indegree 0
Model['afferents']['ModExc'] = dict(N=bg['N'])
for pop in Model['populations']:
    Model['projections'][('ModExc', pop)] = dict(channel=bg_proj['channel'],
                                                 w=bg_proj['w'], indegree=0)

def mod_rate(t):
    """ ModExc rate at times t: sigmoid step from 0 to MOD_rate """
    return MOD_rate/(1+np.exp(-np.asarray((t-MOD_ONSET)/MOD_WIDTH, dtype=float)))


t = su.time_array(Model)
Model['afferents']['BgExc']['rate'] = BG_rate*np.ones(len(t))   # over the whole simulation
Model['afferents']['ModExc']['rate'] = mod_rate(t)
