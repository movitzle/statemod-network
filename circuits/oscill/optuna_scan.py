"""
Optuna search for the slow-oscillation regime of the `baseline.py` network,
varying the indegrees K_<pre>_<post> and the BgExc rate (weights fixed).

Target: L5Exc oscillates with > 8 mV peak-to-peak in 3-7 Hz, rates below
RATE_MAX, V above -85 mV. The scan itself is in src/statemod_network/scan.py.

    uv run circuits/oscill/optuna_scan.py run --hours 10 --workers 36   # qmc
    uv run circuits/oscill/optuna_scan.py run --hours 4 --sampler tpe
    uv run circuits/oscill/optuna_scan.py show            # counts, best hits, hit ranges
    uv run circuits/oscill/optuna_scan.py summary --save  # -> data/optuna/<study>-summary.png
    uv run circuits/oscill/optuna_scan.py projections --save [--style dark]
    uv run circuits/oscill/optuna_scan.py best 3 --save   # V traces of the 3 largest hits
    uv run circuits/oscill/optuna_scan.py trial w03:12    # re-run one trial
"""
import sys, pathlib
from brian2 import ms, Hz

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'prelim'))  # snd_utils, used by baseline.py
from baseline import Model
from statemod_network.scan import Scan

scan = Scan(Model, 'slow-oscill-v3',
            target_pops=['L5Exc'],
            band=(3., 7.),          # Hz
            amp_min=8.,             # mV peak-to-peak (also the score cap)
            range_=4.,              # parameters in [x/4, x*4]
            rate_max={'TcExc': 20., 'ReInh': 40., 'L5Exc': 20., 'L5Inh': 40.},  # Hz
            v_floor=-85.,           # mV, 1st percentile of V
            bg='BgExc',
            tstop=3000*ms, t_transient=500*ms,
            n_record=20, v_dt=1*ms, max_rate=50*Hz)

if __name__ == '__main__':
    scan.cli(__doc__)
