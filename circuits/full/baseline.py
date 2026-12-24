"""
The full thalamo-cortical circuit of figures/Model-Drawing.svg

    thalamus: TC (thalamo-cortical, Exc), RE (reticular, Inh)
    cortex  : sExc, sPV (superficial), VIP, SST, dExc, dPV (deep)
    drives  : Periph (periphery -> TC, silent: rate 0, for the inputs sent later),
              Arousal (arousal modulation -> VIP, RE, TC),
              Bg (background, not in the drawing -> every population)

The connections of the drawing (no sExc -> dExc, no recurrent inhibition, no
SST -> PV/VIP), plus the background drive Bg onto every population: without it
the cortex is driven by TC only and goes silent when RE shuts TC.
Bg: same N, channel and weight as Periph; indegree 36 onto TC (the former
periphery drive of oscill), 0 onto the other populations (set by the scan).

Starting values: the TC/dExc/dPV loop and the periphery of the slow-oscillation
network (circuits/oscill/output.py: slow-oscill-v3-tpe trial 6660; TcExc -> TC,
L5Exc -> dExc, L5Inh -> dPV, BgExc -> Bg), RE as ReInh and the Arousal
indegrees onto TC and RE of the desynch near-hit (desynch-v1-test-qmc w02:72,
ModExc -> Arousal). The new projections copy the analogous ones: thalamo-cortical
as TC -> dExc, superficial recurrence as the deep one, inhibition as dPV -> dExc.
All the indegrees are scanned (optuna_scan.py).

20 s simulation, three phases of the Arousal rate (two sigmoid steps of width
AROUSAL_WIDTH at AROUSAL_ONSETS): 0 Hz (slow oscillation), AROUSAL_RATES[1]
(desynchronized, low rate), AROUSAL_RATES[2] (desynchronized, higher rate).
"""
# %%
import sys, pathlib

import numpy as np
import matplotlib.pylab as plt
from brian2 import ms, mV, nS, pF, pA, Hz

# snd_utils lives in prelim/ (in an interactive session: no __file__, the cwd is this folder)
HERE = pathlib.Path(__file__).resolve().parent if '__file__' in globals() else pathlib.Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'prelim'))
import snd_utils as su

# cellular properties shared by all populations (Vcut = VT+5*DeltaT)
CELL = dict(gL=10*nS, C=200*pF, tref=5*ms, EL=-70*mV, VT=-50*mV, Vr=-60*mV,
            DeltaT=2.5*mV, Vcut=-37.5*mV)

PERIPH_rate = 0*Hz                      # rate per Periph synapse: no input (set for inputs)
BG_rate = 1.356*Hz                      # rate per Bg synapse (the BgExc of oscill v3)
AROUSAL_RATES = (0*Hz, 5*Hz, 10*Hz)     # rate per Arousal synapse in the three phases
AROUSAL_ONSETS = (5000*ms, 13000*ms)    # middles of the two steps
AROUSAL_WIDTH = 500*ms                  # sigmoid width

EXC = dict(channel='AMPA')
INH = dict(channel='GABA', w=10*nS)

Model = {
    'dt': 0.1*ms, 'tstop': 20000*ms, 'seed': 3,

    'channels': {'AMPA': dict(kind='exp', E=0*mV, tau=5*ms),
                 'GABA': dict(kind='exp', E=-80*mV, tau=5*ms)},

    'populations': {
        # thalamus
        'TC': dict(N=200, kind='AdExp', params=dict(CELL, a=60*nS, b=70*pA, tauw=200*ms)),
        'RE': dict(N=100, kind='EIF', params=dict(CELL)),
        # superficial cortex
        'sExc': dict(N=2000, kind='AdExp', params=dict(CELL, a=0*nS, b=100*pA, tauw=200*ms)),
        'sPV': dict(N=400, kind='EIF', params=dict(CELL)),
        'VIP': dict(N=200, kind='EIF', params=dict(CELL)),
        'SST': dict(N=200, kind='EIF', params=dict(CELL)),
        # deep cortex
        'dExc': dict(N=2000, kind='AdExp', params=dict(CELL, a=0*nS, b=100*pA, tauw=200*ms)),
        'dPV': dict(N=400, kind='EIF', params=dict(CELL)),
    },

    # independent Poisson drives, rates set below
    'afferents': {'Periph': dict(N=100), 'Arousal': dict(N=100), 'Bg': dict(N=100)},

    'projections': {
        # thalamus
        ('Periph', 'TC'): dict(EXC, w=10*nS, indegree=36),
        ('RE', 'TC'): dict(INH, indegree=40),
        ('dExc', 'TC'): dict(EXC, w=5*nS, indegree=3),          # L6 feedback
        # thalamo-cortical
        ('TC', 'sExc'): dict(EXC, w=8*nS, indegree=38),
        ('TC', 'sPV'): dict(EXC, w=8*nS, indegree=38),
        ('TC', 'dExc'): dict(EXC, w=8*nS, indegree=38),
        ('TC', 'dPV'): dict(EXC, w=8*nS, indegree=38),
        # superficial cortex
        ('sExc', 'sExc'): dict(EXC, w=2*nS, indegree=85),
        ('sExc', 'sPV'): dict(EXC, w=2*nS, indegree=51),
        ('sPV', 'sExc'): dict(INH, indegree=39),
        # VIP -> SST -> apical tufts (L1) of sExc and dExc
        ('VIP', 'SST'): dict(INH, indegree=40),
        ('SST', 'sExc'): dict(INH, indegree=40),
        ('SST', 'dExc'): dict(INH, indegree=40),
        # deep cortex
        ('dExc', 'dExc'): dict(EXC, w=2*nS, indegree=85),
        ('dExc', 'dPV'): dict(EXC, w=2*nS, indegree=51),
        ('dExc', 'SST'): dict(EXC, w=2*nS, indegree=51),
        ('dPV', 'dExc'): dict(INH, indegree=39),
        # arousal modulation
        ('Arousal', 'TC'): dict(EXC, w=10*nS, indegree=3),
        ('Arousal', 'RE'): dict(EXC, w=10*nS, indegree=13),
        ('Arousal', 'VIP'): dict(EXC, w=10*nS, indegree=10),
    },
}


def arousal_rate(t):
    """ Arousal rate at times t: two sigmoid steps through AROUSAL_RATES """
    r = AROUSAL_RATES[0]/Hz*np.ones(len(t))
    for onset, r0, r1 in zip(AROUSAL_ONSETS, AROUSAL_RATES[:-1], AROUSAL_RATES[1:]):
        r += (r1-r0)/Hz/(1+np.exp(-np.asarray((t-onset)/AROUSAL_WIDTH, dtype=float)))
    return r*Hz


t = su.time_array(Model)
# background onto every population (indegree 0: the scan switches it on)
for pop in Model['populations']:
    Model['projections'][('Bg', pop)] = dict(EXC, w=10*nS, indegree=36 if pop == 'TC' else 0)

Model['afferents']['Periph']['rate'] = PERIPH_rate*np.ones(len(t))
Model['afferents']['Bg']['rate'] = BG_rate*np.ones(len(t))
Model['afferents']['Arousal']['rate'] = arousal_rate(t)

# %%
if __name__ == '__main__':
    from statemod_network import set_style
    set_style('dark')
    data = su.simulation(Model, with_Vm=3, verbose=True)
    fig, AX = su.activity_plots(data, figsize=(10, 14))
    for ax in AX:
        for onset in AROUSAL_ONSETS:
            ax.axvline(onset/ms, color='tab:red', ls=':', lw=0.8)
    plt.show()
# %%
