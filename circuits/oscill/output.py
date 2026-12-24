"""
slow-oscill-v3-tpe, trial 6660, exported from optuna_results.ipynb
(baseline.py with: K_TcExc_L5Exc=38, K_L5Exc_TcExc=3, K_L5Inh_L5Exc=39, K_L5Exc_L5Exc=85, K_L5Exc_L5Inh=51, K_BgExc_TcExc=36, BG_rate=1.356)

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

################################################################
## ------ Construct populations with their equations -------- ##
## ------------- with recurrent connections ----------------- ##
################################################################

# cellular properties shared by all populations (AdExp)
# (Vcut = VT+5*DeltaT, the spike detection of ntwk)
CELL = dict(gL=10*nS, C=200*pF, tref=5*ms, EL=-70*mV, VT=-50*mV, Vr=-60*mV,
            DeltaT=2.5*mV, Vcut=-37.5*mV)
BG_rate = 1.356*Hz

Model = {
    'dt': 0.1*ms, 'tstop': 4000*ms, 'seed': 3,

    # synaptic channels
    'channels': {'AMPA': dict(kind='exp', E=0*mV, tau=5*ms),
                 'GABA': dict(kind='exp', E=-80*mV, tau=5*ms)},

    'populations': {
        # Thalamo-Cortical population (Exc)
        'TcExc': dict(N=200, kind='AdExp',
                      params=dict(CELL, a=60*nS, b=70*pA, tauw=200*ms)),
        # Layer 5 cortical population (Exc)
        'L5Exc': dict(N=2000, kind='AdExp',
                      params=dict(CELL, a=0*nS, b=100*pA, tauw=200*ms)),
        # Layer 5 cortical population (Inh)
        'L5Inh': dict(N=400, kind='EIF', params=dict(CELL)),
    },

    # independent Poisson drives, rates set below
    'afferents': {'BgExc': dict(N=100)},

    # fixed indegree (= int(p*N_pre) of the ntwk connection probability p)
    'projections': {
        ('TcExc', 'L5Exc'): dict(channel='AMPA', w=8*nS, indegree=38),
        ('L5Exc', 'TcExc'): dict(channel='AMPA', w=5*nS, indegree=3),
        ('L5Inh', 'L5Exc'): dict(channel='GABA', w=10*nS, indegree=39),
        # L5 recurrent excitation (as Zerlaut et al. 2019: w=2nS, p=0.05)
        ('L5Exc', 'L5Exc'): dict(channel='AMPA', w=2*nS, indegree=85),
        ('L5Exc', 'L5Inh'): dict(channel='AMPA', w=2*nS, indegree=51),
        ('BgExc', 'TcExc'): dict(channel='AMPA', w=10*nS, indegree=36),
    },
}

t = su.time_array(Model)
Model['afferents']['BgExc']['rate'] = 1.356*Hz*np.ones(len(t))

# %%
if __name__ == '__main__':
    from statemod_network import set_style
    set_style('dark')
    # run the simulation (V of 3 neurons per population) and plot it
    data = su.simulation(Model, with_Vm=3, verbose=True)
    fig, AX = su.activity_plots(data, figsize=(10, 8))
    plt.show()
# %%
