"""
Response of the slow-oscillation network (circuits/oscill/output.py, a trial
exported from optuna_results.ipynb) to a packet of spikes targetting TcExc.

The packet: N_SOURCES afferent neurons each firing one spike at a time drawn
around the packet onset (gaussian jitter), every TcExc neuron receiving
INDEGREE of them (AMPA, weight W).

    uv run integration/spike_packet.py run                     # -> data/integration/spike_packet.h5
    uv run integration/spike_packet.py run --onsets 1500 2600 --jitter 5 --w 4
    uv run integration/spike_packet.py plot [--save] [--style dark]   # packet onsets read from the file
"""
import sys, pathlib, argparse, importlib.util

import numpy as np
import matplotlib.pylab as plt
from brian2 import ms, nS

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'prelim'))  # snd_utils, used by the circuit files
import snd_utils as su

CIRCUIT = REPO / 'circuits' / 'oscill' / 'output.py'
FILENAME = REPO / 'data' / 'integration' / 'spike_packet.h5'

# packet (defaults of the command line)
PACKET = dict(onsets=[2000.],   # ms, one packet per onset
              n_sources=100,    # afferent neurons in the packet
              jitter=2.,        # ms, s.d. of the spike times around the onset
              w=5.,             # nS, AMPA weight onto TcExc
              indegree=20,      # packet sources per TcExc neuron
              seed=1)


def load_circuit(path=CIRCUIT):
    """ the `Model` of a circuit file (imported as a module) """
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def add_packet(Model, onsets, n_sources, jitter, w, indegree, seed=1,
               target='TcExc', name='Packet'):
    """
    adds to Model an afferent `name` of n_sources neurons, each firing once
    per packet at onset + N(0, jitter), projecting onto `target`
    """
    rng = np.random.default_rng(seed)
    indices = np.tile(np.arange(n_sources), len(onsets))
    times = np.concatenate([onset + jitter*rng.standard_normal(n_sources)
                            for onset in onsets])
    times = np.clip(times, 0, float(Model['tstop']/ms) - 1)
    order = np.argsort(times)
    Model['afferents'][name] = dict(N=n_sources, indices=indices[order],
                                    times=times[order]*ms,
                                    onsets=np.asarray(onsets, dtype=float)*ms)  # for the plot
    Model['projections'][(name, target)] = dict(channel='AMPA', w=w*nS,
                                                indegree=min(indegree, n_sources))
    return Model


def plot(data, onsets, tzoom=None):
    fig, AX = su.activity_plots(data, tzoom=tzoom, smoothing=2,
                                Vm_args=dict(lw=0.3), figsize=(7, 9))
    for ax in AX:
        for onset in onsets:
            ax.axvline(onset, color='tab:red', lw=1, ls=':')
    AX[0].set_title('spike packet onto TcExc (red: onsets)', loc='left')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('action', choices=['run', 'plot'])
    parser.add_argument('--onsets', type=float, nargs='+', default=PACKET['onsets'], help='ms')
    parser.add_argument('--n-sources', type=int, default=PACKET['n_sources'])
    parser.add_argument('--jitter', type=float, default=PACKET['jitter'], help='ms')
    parser.add_argument('--w', type=float, default=PACKET['w'], help='nS')
    parser.add_argument('--indegree', type=int, default=PACKET['indegree'])
    parser.add_argument('--seed', type=int, default=PACKET['seed'])
    parser.add_argument('--with-Vm', type=int, default=5, help='V traces recorded per population')
    parser.add_argument('--filename', default=str(FILENAME))
    parser.add_argument('--window', type=float, nargs=2, default=[-500, 1000],
                        help='plot window around the first onset (ms)')
    parser.add_argument('--save', action='store_true', help='save the figure in the lab notebook')
    parser.add_argument('--style', default='dark')
    args = parser.parse_args()

    if args.action == 'run':
        Model = add_packet(load_circuit(), args.onsets, args.n_sources, args.jitter,
                           args.w, args.indegree, seed=args.seed)
        pathlib.Path(args.filename).parent.mkdir(parents=True, exist_ok=True)
        su.simulation(Model, with_Vm=args.with_Vm, verbose=True, filename=args.filename)
        print('--> "uv run integration/spike_packet.py plot" to plot the results')
    else:
        from statemod_network import set_style, save_fig
        set_style(args.style)
        data = su.load(args.filename)
        onsets = np.atleast_1d(np.asarray(data['model']['afferents']['Packet']['onsets']/ms))
        t0 = onsets.min()
        fig = plot(data, onsets, tzoom=(t0 + args.window[0], t0 + args.window[1]))
        if args.save:
            save_fig(fig, HERE, pathlib.Path(args.filename).stem + '.png')
        plt.show()
