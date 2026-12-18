"""
Slow oscillation of the oscill network (circuits/oscill/output.py),
characterized by the wavelet envelope (statemod_network.wavelet: max over
BAND of the normalized Morlet transform) of the L5Exc mean V and of the L5Exc
population rate.

The envelope of A*cos(2*pi*f*t) is ~A (half the peak-to-peak amplitude).
Target: a sustained oscillation (whose phase may drift) rather than isolated
bursts, i.e. an envelope that stays within a range, and fluctuations that
are mostly in the band. Conditions, per signal:

    lo <= mean(envelope) - sd(envelope)   and   mean(envelope) + sd(envelope) <= hi
    ratio = sqrt(2)*sd(signal)/mean(envelope) <= RATIO_MAX[signal]

with (lo, hi) = ENV_INTERVAL[signal]. The ratio is ~1 for a sinusoid in the band
(even with a drifting phase) and >> 1 for brief bursts, whose fluctuations are
mostly outside the band (a regular burst train also has a steady envelope). Near the edges of the trace the wavelets
are truncated: the first and last EDGE = 2 * w0/(2*pi*fmin) (~1 s at 2 Hz) are
left out of the statistics, as is the initial transient.

    uv run circuits/oscill/envelope.py run [--tstop 10000]   # -> data/oscill/envelope.h5
    uv run circuits/oscill/envelope.py plot [--save] [--style dark]
    uv run circuits/oscill/envelope.py plot --V-interval 3 8 --rate-interval 2 10 --ratio-max 1.5 1.5
"""
import sys, copy, pathlib, argparse, importlib.util

import numpy as np
import matplotlib.pylab as plt
from brian2 import ms, mV, Hz

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'prelim'))  # snd_utils, used by the circuit files
import snd_utils as su
from statemod_network.wavelet import band_envelope, edge_duration, envelope_condition

CIRCUIT = HERE / 'output.py'
FILENAME = REPO / 'data' / 'oscill' / 'envelope.h5'

POP = 'L5Exc'
BAND = (2., 4.)        # Hz, an oscillation near 3 Hz
N_FREQS = 9
W0 = 6.                # Morlet parameter (my_cwt's default)
DT = 1.                # ms, signals averaged in bins of DT before the transform
T_TRANSIENT = 500.     # ms

# interval for mean +/- s.d. of the envelope
ENV_INTERVAL = {'V': (3., 8.),       # mV
                'rate': (2., 10.)}   # Hz
# cap on sqrt(2)*sd(signal)/mean(envelope)
RATIO_MAX = {'V': 1.5, 'rate': 1.5}
UNITS = {'V': 'mV', 'rate': 'Hz'}


def load_circuit(path=CIRCUIT):
    """ the circuit file, imported as a module (Model, BG_rate, ...) """
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_with_tstop(circuit, tstop):
    """ a copy of the circuit's Model lasting `tstop` (ms), same constant BG rate """
    Model = copy.deepcopy(circuit.Model)
    Model['tstop'] = tstop*ms
    Model['afferents']['BgExc']['rate'] = circuit.BG_rate*np.ones(len(su.time_array(Model)))
    return Model


# ------------------------------------------------------------------ #
#    analysis
# ------------------------------------------------------------------ #

def bin_average(x, n):
    """ mean of x over consecutive bins of n samples (last axis) """
    T = x.shape[-1]//n*n
    return x[..., :T].reshape(x.shape[:-1]+(-1, n)).mean(-1)


def signals(data, pop=POP, dt=DT):
    """
    t (ms), mean V (mV, V clipped at VT: spikes removed, as in the scan)
    and population rate (Hz) of `pop`, averaged in bins of dt (ms)
    """
    state, rd = data['%s_state' % pop], data['%s_rate' % pop]
    step = lambda t: float((t[1]-t[0])/ms)
    VT = float(data['model']['populations'][pop]['params']['VT']/mV)
    V = np.minimum(np.asarray(state['V']/mV), VT).mean(0)
    rate = np.asarray(rd['rate']/Hz)
    V = bin_average(V, int(round(dt/step(state['t']))))
    rate = bin_average(rate, int(round(dt/step(rd['t']))))
    T = min(len(V), len(rate))
    return np.arange(T)*dt, V[:T], rate[:T]


def wavelet_analysis(x, dt=DT, band=BAND, n_freqs=N_FREQS, w0=W0):
    """
    freqs (Hz), |W| (len(freqs), len(x)) and envelope (max of |W| over freqs)
    of the signal x sampled every dt (ms)
    """
    return band_envelope(x, dt*1e-3, band, n_freqs=n_freqs, w0=w0)


def valid(t, band=BAND, w0=W0, t_transient=T_TRANSIENT):
    """ times away from the transient and from the truncated wavelets at the edges """
    edge = edge_duration(band[0], w0)*1e3  # ms, 2 s.d. of the slowest wavelet
    return (t >= max(t_transient, edge)) & (t <= t[-1]-edge), edge


def analyze(data, intervals=ENV_INTERVAL, ratio_max=RATIO_MAX):
    t, V, rate = signals(data)
    a = dict(t=t, V=V, rate=rate)
    a['valid'], a['edge'] = valid(t)
    for key in ['V', 'rate']:
        a['freqs'], a['W_%s' % key], a['env_%s' % key] = wavelet_analysis(a[key])
        a['cond_%s' % key] = envelope_condition(a['env_%s' % key][a['valid']], intervals[key],
                                                signal=a[key][a['valid']], ratio_max=ratio_max[key])
    return a


def summary(a):
    print('%s, %.1f s analyzed (%g-%g Hz envelope)' % (POP, a['valid'].sum()*DT*1e-3, *BAND))
    for key in ['V', 'rate']:
        c, u = a['cond_%s' % key], UNITS[key]
        f = a['freqs'][np.argmax(a['W_%s' % key][:, a['valid']].mean(1))]
        print('  %-5s envelope %.2f +/- %.2f %s in [%g, %g]: %s | ratio %.2f <= %g: %s'
              ' | peak freq %.1f Hz -> %s'
              % (key, c['mean'], c['sd'], u, *c['interval'],
                 'yes' if c['violation'] == 0 else 'no (by %.2f %s)' % (c['violation'], u),
                 c['ratio'], c['ratio_max'], 'yes' if c['ratio_violation'] == 0 else 'no',
                 f, 'ok' if c['ok'] else 'FAILS'))


# ------------------------------------------------------------------ #
#    plot
# ------------------------------------------------------------------ #

def plot(a):
    """ traces with mean +/- envelope, time-frequency maps, envelope histograms """
    t = a['t']*1e-3
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(4, 2, width_ratios=[4, 1], height_ratios=[2, 1.5, 2, 1.5])
    AX = [fig.add_subplot(gs[0, 0])]
    AX += [fig.add_subplot(gs[i, 0], sharex=AX[0]) for i in range(1, 4)]
    for row, key in [(0, 'V'), (2, 'rate')]:
        x, env, c, u = a[key], a['env_%s' % key], a['cond_%s' % key], UNITS[key]
        # trace
        ax, mean = AX[row], np.mean(x[a['valid']])
        ax.plot(t, x, color='C1', lw=0.5)
        ax.plot(t, mean+env, color='w', lw=1.2, label='mean $\\pm$ envelope')
        ax.plot(t, mean-env, color='w', lw=1.2)
        ax.set_ylabel('%s\n%s (%s)' % (POP, 'mean V' if key == 'V' else 'rate', u))
        # time-frequency map
        ax = AX[row+1]
        im = ax.pcolormesh(t, a['freqs'], a['W_%s' % key], shading='nearest', cmap='magma')
        ax.set_ylabel('freq. (Hz)')
        # envelope histogram, with the interval and mean +/- s.d.
        ax = fig.add_subplot(gs[row:row+2, 1])
        ax.hist(env[a['valid']], bins=30, color='grey', orientation='horizontal')
        ax.axhspan(*c['interval'], color='tab:green', alpha=0.2, lw=0, label='interval')
        ax.axhline(c['mean'], color='w', lw=1.5)
        for y in [c['mean']-c['sd'], c['mean']+c['sd']]:
            ax.axhline(y, color='w', lw=1, ls='--')
        ax.set_ylim(0, max(c['interval'][1], env[a['valid']].max())*1.1)
        ax.set_ylabel('envelope (%s)' % u)
        ax.set_xlabel('count')
        ax.set_title('%.2f $\\pm$ %.2f %s, ratio %.1f: %s' % (c['mean'], c['sd'], u, c['ratio'],
                                                              'ok' if c['ok'] else 'fails'),
                     fontsize='medium', color='tab:green' if c['ok'] else 'tab:red')
    AX[0].legend(loc='upper right', frameon=False, fontsize='small')
    for ax in AX:
        ax.axvspan(t[0], max(a['edge'], T_TRANSIENT)*1e-3, color='grey', alpha=0.3, lw=0)
        ax.axvspan(t[-1]-a['edge']*1e-3, t[-1], color='grey', alpha=0.3, lw=0)
    for ax in AX[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    AX[-1].set_xlabel('time (s)')
    AX[0].set_title('%s: wavelet envelope, %g-%g Hz (grey: edges/transient, left out)'
                    % (POP, *BAND), loc='left', fontsize='medium')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('action', choices=['run', 'plot'])
    parser.add_argument('--tstop', type=float, default=10000., help='ms')
    parser.add_argument('--with-Vm', type=int, default=20, help='V traces recorded per population')
    parser.add_argument('--V-interval', type=float, nargs=2, default=ENV_INTERVAL['V'], help='mV')
    parser.add_argument('--rate-interval', type=float, nargs=2, default=ENV_INTERVAL['rate'], help='Hz')
    parser.add_argument('--ratio-max', type=float, nargs=2,
                        default=[RATIO_MAX['V'], RATIO_MAX['rate']], help='V rate')
    parser.add_argument('--filename', default=str(FILENAME))
    parser.add_argument('--save', action='store_true', help='save the figure in the lab notebook')
    parser.add_argument('--style', default='dark')
    args = parser.parse_args()

    if args.action == 'run':
        Model = model_with_tstop(load_circuit(), args.tstop)
        pathlib.Path(args.filename).parent.mkdir(parents=True, exist_ok=True)
        su.simulation(Model, with_Vm=args.with_Vm, verbose=True, filename=args.filename)
        print('--> "uv run circuits/oscill/envelope.py plot" to plot the results')
    else:
        from statemod_network import set_style, save_fig
        set_style(args.style)
        a = analyze(su.load(args.filename),
                    intervals={'V': tuple(args.V_interval), 'rate': tuple(args.rate_interval)},
                    ratio_max=dict(zip(['V', 'rate'], args.ratio_max)))
        summary(a)
        fig = plot(a)
        if args.save:
            save_fig(fig, HERE, pathlib.Path(args.filename).stem + '.png')
        plt.show()
