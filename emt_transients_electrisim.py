"""Electromagnetic Transients (EMT) study: instantaneous three-phase voltages and currents after an event.

Events: short circuit at a busbar or along a line, closing and opening of a breaker, lightning current.
Surge arresters can be put at busbars. The circuit comes from ``emt_network``, the solution from
``emt_solver``; the same circuit is returned as an ATP-EMTP data case (``atp_export``) so that a user with
an ATP licence can repeat the study in ATP.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

import emt_solver as emt
import pandapower_electrisim as pe
from atp_export import write_atp
from emt_network import PHASES, SIDES, EmtNetwork, find_element, friendly, num
from emt_solver import GROUND, EmtError

MAX_STEPS = 400_000
MAX_SECONDS = 40.0      # longest run with an automatic time step
HARD_SECONDS = 120.0    # longest run at all
SENT_NUMBERS = 300_000  # about this many samples go to the browser, shared by the curves;
                        # a curve with more steps goes as the minimum and maximum of equal intervals
MAX_MONITORED_BUSES = 12
MAX_MONITORED_ELEMENTS = 8
MAX_EVENTS = 12
FAULT_TYPES = {
    'abc': 'three-phase', 'abcg': 'three-phase to ground', 'ag': 'phase A to ground', 'bc': 'phase B to C',
    'bcg': 'phases B and C to ground',
}
BREAKER_TABLES = ('line', 'trafo', 'trafo3w', 'shunt', 'load', 'switch', 'ext_grid', 'gen', 'motor', 'impedance')


def _clip(value, default, low, high, what):
    if value in (None, ''):
        return default
    number = num(value, math.nan)
    if not math.isfinite(number):
        raise EmtError(f'{what} is not a number: {value}')
    if number < low or number > high:
        raise EmtError(f'{what} must be between {low:g} and {high:g}.')
    return number


def _items(value):
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else []
        except ValueError:
            raise EmtError('The event list could not be read.')
    return value if isinstance(value, list) else []


def _flag(value):
    return value in (True, 1, '1', 'true', 'True', 'yes', 'on')


def _events(net, raw):
    events = []
    for n, e in enumerate(_items(raw), start=1):
        if not isinstance(e, dict):
            continue
        kind = str(e.get('kind') or '')
        where = f'Event {n}'
        # At least one cycle fraction before the first event so that the steady state shows
        t = _clip(e.get('t_ms'), 20.0, 0.0, 10000.0, f'{where}: time') / 1000.0
        event = {'kind': kind, 't': t, 'wave': str(e.get('wave') or 'time')}
        if kind in ('fault', 'lightning'):
            found = find_element(net, e.get('target'), ('bus', 'line'))
            if not found:
                raise EmtError(f'{where}: choose the busbar or line where it happens.')
            event['element'] = found
            event['position'] = _clip(e.get('position_percent'), 50.0, 0.0, 100.0, f'{where}: position on the line') / 100
        if kind == 'fault':
            event['type'] = str(e.get('fault_type') or 'abcg')
            if event['type'] not in FAULT_TYPES:
                raise EmtError(f"{where}: unknown fault type '{event['type']}'.")
            event['r_ohm'] = _clip(e.get('r_ohm'), 0.0, 0.0, 1e6, f'{where}: fault resistance')
            event['x_ohm'] = _clip(e.get('x_ohm'), 0.0, 0.0, 1e6, f'{where}: fault reactance')
            event['duration'] = _clip(e.get('duration_ms'), 0.0, 0.0, 10000.0, f'{where}: fault duration') / 1000.0
        elif kind == 'lightning':
            event['peak'] = _clip(e.get('peak_ka'), 10.0, 0.01, 500.0, f'{where}: peak current') * 1000.0
            event['front'] = _clip(e.get('front_us'), 1.2, 0.05, 100.0, f'{where}: front time') * 1e-6
            event['tail'] = _clip(e.get('tail_us'), 50.0, 0.5, 2000.0, f'{where}: time to half value') * 1e-6
            if event['tail'] < 2.5 * event['front']:
                raise EmtError(f'{where}: the time to half value must be at least 2.5 times the front time.')
            event['phase'] = str(e.get('phase') or 'A').upper()
            if event['phase'] not in PHASES:
                raise EmtError(f'{where}: the phase is A, B or C.')
        elif kind in ('open', 'close'):
            found = find_element(net, e.get('target'), BREAKER_TABLES)
            if not found:
                raise EmtError(f'{where}: choose the element whose breaker operates.')
            table, idx = found
            side = str(e.get('side') or 'both')
            if table == 'switch' and str(net.switch.at[idx, 'et']) != 'b':
                # the Switch element of the diagram stands for the breaker of a line or transformer
                table, idx, side = _switch_target(net, idx)
            in_service = 'in_service' not in net[table].columns or bool(net[table].at[idx, 'in_service'])
            if not in_service:
                raise EmtError(f"{where}: '{friendly(net, table, idx)}' is out of service in the diagram. Put it in "
                               'service; the study opens its breaker before the start.')
            event.update(element=(table, idx), side=side,
                         spread=_clip(e.get('spread_ms'), 0.0, 0.0, 100.0, f'{where}: pole spread') / 1000.0,
                         chop=_clip(e.get('chop_a'), 0.0, 0.0, 1000.0, f'{where}: chopping current'))
        else:
            raise EmtError(f"{where}: unknown kind of event '{kind}'.")
        events.append(event)
    if not events:
        raise EmtError('Add at least one event: a short circuit, a breaker operation or a lightning stroke.')
    if len(events) > MAX_EVENTS:
        raise EmtError(f'The study takes up to {MAX_EVENTS} events.')
    return events


def _switch_target(net, idx):
    code = {'l': 'line', 't': 'trafo', 't3': 'trafo3w'}[str(net.switch.at[idx, 'et'])]
    element, bus = int(net.switch.at[idx, 'element']), int(net.switch.at[idx, 'bus'])
    columns = {'line': ('from_bus', 'to_bus'), 'trafo': ('hv_bus', 'lv_bus'), 'trafo3w': ('hv_bus', 'mv_bus', 'lv_bus')}
    for side, column in zip(SIDES[code], columns[code]):
        if int(net[code].at[element, column]) == bus:
            return code, element, side
    raise EmtError(f"Switch '{friendly(net, 'switch', idx)}' is not at an end of its element.")


def _nice(value):
    """Largest of 1, 2, 5 x 10^n that is not above the value."""
    power = 10.0 ** math.floor(math.log10(value) + 1e-9)
    return float(f'{max(m * power for m in (1, 2, 5) if m * power <= value * (1 + 1e-9)):.6g}')


def _seconds(steps, nodes, nonlinear):
    """Rough run time, measured on the development computer."""
    return steps * (120e-6 + 1.1e-9 * nodes ** 2 + (60e-6 + 6e-9 * nonlinear ** 2 if nonlinear else 0.0))


def _time_frame(net, params, events, notes):
    """Time step and end; automatic values follow the fastest event."""
    lightning = [e for e in events if e['kind'] == 'lightning']
    last = max(e['t'] + (e.get('duration') or 0.0) + e.get('spread', 0.0) for e in events)
    if len(lightning) == len(events):
        end = last + max(100e-6, 2.0 * max(e['tail'] for e in lightning))
    else:
        end = last + 0.1
    t_end = _clip(params.get('t_end_ms'), end * 1000.0, 0.001, 20000.0, 'The simulated time') / 1000.0
    first = min(e['t'] for e in events)
    if t_end <= first:
        raise EmtError(f'The simulated time ends at {1000 * t_end:g} ms, before the first event at {1000 * first:g} ms.')
    size = (3.4 * len(net.bus) + 12, 3 * (len(net.trafo) + len(net.trafo3w)) if _flag(params.get('saturation')) else 0)
    if params.get('dt_us') not in (None, ''):
        dt = _clip(params.get('dt_us'), None, 0.001, 200.0, 'The time step') * 1e-6
        if t_end / dt > MAX_STEPS or _seconds(t_end / dt, *size) > HARD_SECONDS:
            longest = min(MAX_STEPS, HARD_SECONDS / _seconds(1, *size))
            raise EmtError(f'{t_end / dt:,.0f} time steps are too many for this network (up to about {longest:,.0f}). Use a '
                           f'time step of at least {1e6 * t_end / longest:.3g} microseconds or a shorter time.')
        return dt, t_end
    if lightning:
        dt = min(min(e['front'] for e in lightning) / 24, 1e-6)
    elif any(e['kind'] == 'open' for e in events):
        dt = 2e-6
    elif any(e['kind'] == 'close' for e in events):
        dt = 5e-6
    else:
        dt = 20e-6
    dt = _nice(dt)
    shortest = _nice(t_end / min(MAX_STEPS, MAX_SECONDS / _seconds(1, *size)))
    if shortest < t_end / min(MAX_STEPS, MAX_SECONDS / _seconds(1, *size)):
        shortest = _nice(shortest * 2.6)
    if shortest > dt:
        notes.append(f'The time step is {1e6 * shortest:g} microseconds instead of {1e6 * dt:g} to keep the run short. '
                     'For the fast part of the transient simulate a shorter time.')
        dt = shortest
    return dt, t_end


def _point_on_wave(network, sim):
    """Move events that ask for a voltage zero or peak to the next rising zero or positive peak.

    Always the same polarity: with residual flux in a transformer the other one gives a different inrush.
    """
    waiting = [e for e in network.events if e['wave'] in ('zero', 'peak')]
    if not waiting:
        return
    x = sim.steady_state()

    def phasor(node):
        return 0j if node == GROUND else x[sim.node[node]]

    for e in waiting:
        if e['kind'] == 'fault':
            nodes = next(f['nodes'] for f in network.faults if f['event'] is e)
            v = phasor(nodes[1]) - phasor(nodes[2]) if e['type'] in ('bc', 'bcg') else phasor(nodes[0])
        elif e['kind'] == 'close':
            b = next(b for b in network.breakers if any(o is e for o in b['ops']))
            v = max(phasor(b['k'][0]), phasor(b['m'][0]), key=abs)
        else:
            continue
        if abs(v) < 1e-6:
            continue
        # |v| cos(w t + angle) goes up through zero at -pi/2 and has its peak at 0
        want = -math.pi / 2 if e['wave'] == 'zero' else 0.0
        now = network.w * e['t'] + float(np.angle(v))
        turn = (want - now) % (2 * math.pi)
        e['shift'] = 0.0 if turn > 2 * math.pi - 1e-6 else turn / network.w
    for switch, event, attribute in network.timed:
        if event.get('shift'):
            setattr(switch, attribute, getattr(switch, attribute) + event['shift'])
    for e in waiting:
        e['t'] += e.pop('shift', 0.0)


def _pack(y, points):
    """A curve as at most ``points`` samples, or as minimum and maximum of equal intervals."""
    y = np.asarray(y, dtype=float)

    def short(values):
        return [float(f'{v:.5g}') for v in values]

    if len(y) <= points:
        return {'y': short(y)}
    size = int(math.ceil(len(y) / (points // 2)))
    whole = len(y) // size * size
    parts = y[:whole].reshape(-1, size)
    lo, hi = parts.min(axis=1), parts.max(axis=1)
    if whole < len(y):
        lo, hi = np.append(lo, y[whole:].min()), np.append(hi, y[whole:].max())
    return {'lo': short(lo), 'hi': short(hi)}


def _points(curves):
    return min(max(SENT_NUMBERS // max(curves, 1), 3000), 20000)


def _bucket(n, points):
    return 1 if n <= points else int(math.ceil(n / (points // 2)))


def _fundamental_rms(t, y, start, stop, f):
    """RMS value of the power-frequency part over the last full cycle before ``stop``."""
    if stop - start < 1.0 / f:
        return None
    dt = t[1] - t[0]
    n = int(round(1.0 / f / dt))
    last = min(int(round(stop / dt)), len(y) - 1)
    if last - n < 0:
        return None
    window, tt = y[last - n:last], t[last - n:last]
    return float(abs(2.0 / n * np.sum(window * np.exp(-2j * math.pi * f * tt))) / math.sqrt(2))


def _describe(net, e, start=0.0):
    table, idx = e['element']
    label = friendly(net, table, idx)
    at = f'{1000 * (start + e["t"]):.6g} ms' if start else f'{1000 * e["t"]:.4g} ms'
    if e['kind'] == 'fault':
        place = f"line {label}, {100 * e['position']:g} %" if table == 'line' else label
        kind = FAULT_TYPES[e['type']]
        text = f"{kind[0].upper()}{kind[1:]} short circuit at {place}, {at}"
        if e['r_ohm'] > 0 or e['x_ohm'] > 0:
            text += f", {e['r_ohm']:g} + j{e['x_ohm']:g} ohm" if e['x_ohm'] > 0 else f", {e['r_ohm']:g} ohm"
        return text + (f", cleared after {1000 * e['duration']:g} ms" if e['duration'] else '')
    if e['kind'] == 'lightning':
        place = f"line {label}, {100 * e['position']:g} %" if table == 'line' else label
        return (f"Lightning {e['peak'] / 1000:g} kA {1e6 * e['front']:g}/{1e6 * e['tail']:g} microseconds into phase "
                f"{e['phase']} at {place}, {at}")
    side = ''
    if table in SIDES and e['side'] in SIDES[table]:
        column = f"{e['side']}_bus"
        side = f" at {friendly(net, 'bus', int(net[table].at[idx, column]))}"
    verb = 'closes' if e['kind'] == 'close' else 'opens'
    return f'Breaker of {label}{side} {verb}, {at}'


def emt_study(net, params, in_data=None):
    """Run the study; returns a JSON string (``{"error": ...}`` when it cannot run)."""
    try:
        return json.dumps(pe._sanitize_for_strict_json(run_study(net, params or {}, in_data or {})),
                          separators=(',', ':'))
    except EmtError as e:
        return json.dumps({'error': str(e)})


def _late_start(events, t_end, f_hz):
    """Skip the quiet time before a late first event: begin one cycle ahead of it. Returns the time skipped."""
    first, cycle = min(e['t'] for e in events), 1.0 / f_hz
    if first <= 2.5 * cycle:
        return 0.0, t_end
    start = math.floor((first - cycle) * 1000.0) / 1000.0
    for e in events:
        e['t'] -= start
    return start, t_end - start


def _put_back(out, start):
    """All times of the answer count from the zero the user gave the events."""
    ms = 1000.0 * start
    out['time']['start_ms'] = ms
    out['first_event_ms'] += ms
    for plot in out['plots']:
        if plot.get('stability'):
            plot['stability']['t_ms'] = [t + ms for t in plot['stability']['t_ms']]
    for table in ('buses', 'faults', 'breakers', 'arresters'):
        for row in out[table]:
            for key in row:
                if key.endswith('_ms') and row[key] is not None:
                    row[key] += ms


def run_study(net, params, in_data=None, companion=None):
    """The EMT study. ``companion`` is a stability study that runs between the set-up and the simulation:

    it has ``options`` for the network model and a method ``join(network, sim, events, start)``.
    """
    started = time.time()
    notes = []
    events = _events(net, params.get('events'))
    asked_end = params.get('t_end_ms')
    if asked_end in (None, '') or num(asked_end) > 1000.0 * min(e['t'] for e in events):
        whole = _time_frame(net, {**params, 'dt_us': 200.0}, events, [])[1]
        start, rest = _late_start(events, whole, float(net.f_hz))
        params = {**params, 't_end_ms': 1000.0 * rest}
    else:
        start = 0.0
    dt, t_end = _time_frame(net, params, events, notes)
    options = {
        **(companion.options if companion else {}),
        'dt': dt,
        'sc_case': 'min' if params.get('sc_case') == 'min' else 'max',
        'line_model': 'pi' if params.get('line_model') == 'pi' else 'auto',
        'saturation': _flag(params.get('saturation')),
        'knee_pu': _clip(params.get('knee_pu'), 1.2, 1.0, 2.0, 'The saturation knee'),
        'air_core_pu': _clip(params.get('air_core_pu'), 0.0, 0.0, 5.0, 'The air-core reactance'),
        'residual_flux': _clip(params.get('residual_flux_percent'), 0.0, -100.0, 100.0, 'The residual flux') / 100.0,
        'stray_nf': _clip(params.get('stray_nf'), 0.0, 0.0, 10000.0, 'The stray capacitance'),
    }
    arresters = []
    for a in _items(params.get('arresters')):
        found = find_element(net, a.get('bus'), ('bus',))
        if not found:
            raise EmtError('Choose the busbar of every surge arrester.')
        if found[1] in [x['bus'] for x in arresters]:
            continue
        arresters.append({'bus': found[1],
                          'residual_kv': _clip(a.get('residual_kv'), None, 0.01, 5000.0, 'The arrester residual voltage')})
    buses = []
    for ref in _items(params.get('monitor_buses')):
        found = find_element(net, ref, ('bus',))
        if found and found[1] not in buses:
            buses.append(found[1])
    elements = []
    for ref in _items(params.get('monitor_elements')):
        found = find_element(net, ref, ('line', 'trafo', 'trafo3w', 'impedance', 'load', 'shunt', 'gen', 'ext_grid', 'motor'))
        if found and found not in elements:
            elements.append(found)
    if len(elements) > MAX_MONITORED_ELEMENTS:
        raise EmtError(f'Choose up to {MAX_MONITORED_ELEMENTS} elements for the current curves.')

    if any(e['kind'] == 'lightning' for e in events):
        notes.append('Insulators do not flash over in the model. A voltage above the withstand level of the line or '
                     'station means that there would be a flashover, not that this voltage would be reached.')
    network = EmtNetwork(net, options, events, arresters, {'elements': elements}, in_data)
    circuit = network.circuit
    sim = emt.Simulation(circuit, dt, t_end)
    _point_on_wave(network, sim)
    joined = companion.join(network, sim, events, start) if companion else {}
    if _seconds(sim.steps, sim.n, sim.nm) > HARD_SECONDS:
        raise EmtError(f'{sim.steps:,} time steps with {sim.n} nodes take too long. Use a longer time step or a shorter time.')

    watched = _watched_buses(net, network, buses, sim)
    plots, record = _plan(net, network, sim, watched)
    result = sim.run([pair for _p, pairs in record for pair in pairs])
    for plot, b in zip([p for p in plots if p['kind'] == 'voltage'], watched):
        if joined.get('envelope', {}).get(b) is not None:
            plot['stability'] = joined['envelope'][b]
    out = _collect(net, network, sim, plots, record, result)
    if start:
        _put_back(out, start)
        notes.append(f'The waveforms begin at {1000 * start:g} ms, one cycle before the first event. In the ATP file that '
                     'moment is time zero.')

    output_nodes = [n for b in watched for n in network.bus[b]]
    for b in network.breakers:
        output_nodes += list(b['k']) + list(b['m'])
    for f in network.faults:
        output_nodes += list(f['nodes'])
    for end in network.open_ends:
        output_nodes += list(end['nodes'])
    names = {}
    for b, nodes in network.bus.items():
        names.setdefault(nodes[0][:-1], []).append(friendly(net, 'bus', b))
    description = [_describe(net, e, start) for e in events]
    text, atp_warnings = write_atp(circuit, dt, t_end, output_nodes, title='; '.join(description),
                                   notes=network.notes, names=[(k, ', '.join(v)) for k, v in names.items()])
    if 'residual' in atp_warnings:
        notes.append('The ATP file leaves out the residual flux of the transformers: its type 98 element starts without '
                     'it, so ATP gives a lower inrush current.')
    out.update({
        'study': 'transient_analysis',
        'events': description,
        'event_times_ms': [1000 * (start + e['t']) for e in events],
        'frequency': circuit.f_hz,
        'dt_us': float(f'{dt * 1e6:.6g}'),
        't_end_ms': 1000 * (start + sim.steps * dt),
        'steps': sim.steps,
        'nodes': sim.n,
        'wave_lines': network.wave_lines,
        'pi_lines': network.pi_lines,
        'notes': notes + network.notes,
        'atp': {'text': text, 'filename': 'electrisim_emt.atp'},
        'seconds': round(time.time() - started, 2),
    })
    return out


def _watched_buses(net, network, asked, sim):
    """Busbars with curves: the ones asked for, then those at the events."""
    near = []
    for e in network.events:
        table, idx = e['element']
        if table == 'bus':
            near.append(idx)
        else:
            columns = [c for c in ('bus', 'from_bus', 'to_bus', 'hv_bus', 'mv_bus', 'lv_bus') if c in net[table].columns]
            near += [int(net[table].at[idx, c]) for c in columns]
            if table == 'switch':
                near.append(int(net.switch.at[idx, 'element']))
    near += [a['bus'] for a in network.arrester_spec]
    chosen, seen = [], set()
    for b in list(asked) + near:
        nodes = network.bus.get(b)
        # a busbar with nothing connected before the first event is not in the circuit
        if nodes is None or nodes in seen or nodes[0] not in sim.node:
            continue
        seen.add(nodes)
        chosen.append(b)
    if len(chosen) > MAX_MONITORED_BUSES:
        network.note(f'Voltage curves are kept for the first {MAX_MONITORED_BUSES} busbars; the table has all of them.')
    return chosen[:MAX_MONITORED_BUSES]


def _plan(net, network, sim, watched):
    """The curves to keep: [(plot, solution indices)]."""
    plots, record = [], []

    def add(plot, pairs):
        plots.append(plot)
        record.append((plot, pairs))

    for b in watched:
        nodes = network.bus[b]
        vn = float(net.bus.at[b, 'vn_kv'])
        add({'kind': 'voltage', 'title': friendly(net, 'bus', b), 'unit': 'kV', 'base': math.sqrt(2 / 3) * vn,
             'channels': [{'phase': p, 'atp': {'kind': 'v', 'nodes': [n]}} for p, n in zip(PHASES, nodes)]},
            [sim.voltage_of(n) for n in nodes])
    for end in network.open_ends:
        add({'kind': 'voltage', 'title': end['label'], 'unit': 'kV', 'base': math.sqrt(2 / 3) * end['vn_kv'],
             'channels': [{'phase': p, 'atp': {'kind': 'v', 'nodes': [n]}} for p, n in zip(PHASES, end['nodes'])]},
            [sim.voltage_of(n) for n in end['nodes']])
    for f in network.faults:
        add({'kind': 'fault_current', 'title': f"Fault current at {f['label']}", 'unit': 'kA',
             'channels': [{'phase': p, 'atp': {'kind': 'i', 'pairs': [[s.k, s.m]]}} for p, s in f['poles'].items()]},
            [sim.current_of(s) for s in f['poles'].values()])
    for b in network.breakers:
        pairs, channels = [], []
        for p, chain in zip(PHASES, b['poles']):
            for s in chain:
                pairs.append(sim.current_of(s))
            channels.append({'phase': p, 'parts': len(chain), 'atp': {'kind': 'i', 'pairs': [[s.k, s.m] for s in chain]}})
        add({'kind': 'breaker_current', 'title': f"Breaker current, {b['label']}", 'unit': 'kA', 'channels': channels}, pairs)
        add({'kind': 'breaker_voltage', 'title': f"Voltage across the breaker, {b['label']}", 'unit': 'kV',
             'channels': [{'phase': p, 'atp': {'kind': 'vv', 'nodes': [k, m]}} for p, k, m in zip(PHASES, b['k'], b['m'])]},
            [sim.voltage_of(k, m) for k, m in zip(b['k'], b['m'])])
    for meter in network.meters:
        add({'kind': 'current', 'title': f"Current, {meter['label']}", 'unit': 'kA',
             'channels': [{'phase': p, 'atp': {'kind': 'i', 'pairs': [[s.k, s.m]]}} for p, s in zip(PHASES, meter['poles'])]},
            [sim.current_of(s) for s in meter['poles']])
    return plots, record


def _collect(net, network, sim, plots, record, result):
    t, waves = result['t'], result['waves'].astype(float)
    n = len(t)
    points = _points(waves.shape[1] + len(network.arresters))
    at, curves = 0, []
    for plot, pairs in record:
        block = waves[:, at:at + len(pairs)] / 1000.0
        at += len(pairs)
        if plot['kind'] == 'breaker_current':
            columns, c = [], 0
            for channel in plot['channels']:
                parts = channel.pop('parts')
                columns.append(block[:, c:c + parts].sum(axis=1))
                c += parts
            block = np.stack(columns, axis=1)
        curves.append(block)
        for channel, y in zip(plot['channels'], block.T):
            channel.update(_pack(y, points))
    if network.arresters:
        spots = {}
        for j, a in enumerate(network.arresters):
            spots.setdefault(a['bus'], []).append((a['phase'], result['arrester_current'][:, j] / 1000.0, a['element']))
        for label, rows in spots.items():
            plots.append({'kind': 'arrester_current', 'title': f'Arrester current at {label}', 'unit': 'kA',
                          'channels': [{'phase': p, 'atp': {'kind': 'i', 'pairs': [[a.k, a.m]]}, **_pack(y, points)}
                                       for p, y, a in rows]})

    t_first = min(e['t'] for e in network.events)
    phasor = sim.x_phasor
    rows, worst = [], (0.0, None)
    starts_open = any(not b['starts_closed'] for b in network.breakers)
    merged = {}
    for b, nodes in network.bus.items():
        merged.setdefault(nodes, []).append(b)
    places = [(nodes, ', '.join(friendly(net, 'bus', x) for x in buses), buses[0], float(net.bus.at[buses[0], 'vn_kv']))
              for nodes, buses in merged.items()]
    places += [(end['nodes'], end['label'], None, end['vn_kv']) for end in network.open_ends]
    for nodes, label, b, vn in places:
        base = math.sqrt(2 / 3) * vn * 1e3
        index = [sim.node[x] for x in nodes if x in sim.node]
        if len(index) < 3:
            continue
        before = float(np.abs(phasor[index]).max()) / base
        top = int(np.argmax(result['peaks'][index]))
        peak = float(result['peaks'][index][top])
        rows.append({'bus': label, 'id': str(net.bus.at[b, 'name']) if b is not None else '',
                     'vn_kv': vn, 'before_pu': before, 'peak_kv': peak / 1000.0,
                     'peak_pu': peak / base, 'phase': PHASES[top], 'time_ms': 1000.0 * float(result['peak_time'][index][top])})
        if not starts_open and b is not None:
            off = abs(before - num(network.vm.get(b)))
            if off > worst[0]:
                worst = (off, friendly(net, 'bus', b))
    rows.sort(key=lambda r: -r['peak_pu'])
    if not starts_open and worst[0] > 0.02:
        network.note(f'Before the event the voltage at {worst[1]} differs from the load flow by {100 * worst[0]:.1f} % of '
                     'rated voltage. Look for elements the study models in another way (tap changers, converters, '
                     'asymmetric data).')

    end = float(t[-1])
    faults, breakers, arresters = [], [], []
    operated = {}
    for i, kind, when in result['operations']:
        operated.setdefault(id(sim.switches[i]), {})[kind] = when
    openings = sorted(when for _i, kind, when in result['operations'] if kind == 'open')
    for f, (plot, block) in zip(network.faults, [(p, c) for p, c in zip(plots, curves) if p['kind'] == 'fault_current']):
        e = f['event']
        for j, (phase, switch) in enumerate(f['poles'].items()):
            y = block[:, j]
            top = int(np.argmax(np.abs(y)))
            done = operated.get(id(switch), {})
            # the r.m.s. value belongs to the fault as fed, before the first pole of any breaker opens
            until = next((when for when in openings if when > e['t']), end)
            faults.append({'place': f['label'], 'phase': phase, 'peak_ka': float(abs(y[top])), 'peak_ms': 1000 * float(t[top]),
                           'rms_ka': _fundamental_rms(t, y, e['t'], until, circuit_f(network)),
                           'cleared_ms': 1000 * done['open'] if 'open' in done else None})
    pairs = [(p, c) for p, c in zip(plots, curves) if p['kind'] in ('breaker_current', 'breaker_voltage')]
    for q, b in enumerate(network.breakers):
        current, voltage = pairs[2 * q][1], pairs[2 * q + 1][1]
        for j, (phase, chain) in enumerate(zip(PHASES, b['poles'])):
            y = np.abs(current[:, j])
            top = int(np.argmax(y))
            closed = [operated[id(s)]['close'] for s in chain if 'close' in operated.get(id(s), {})]
            opened = [operated[id(s)]['open'] for s in chain if 'open' in operated.get(id(s), {})]
            row = {'breaker': b['label'], 'phase': phase, 'peak_ka': float(y[top]), 'peak_ms': 1000 * float(t[top]),
                   'closed_ms': 1000 * closed[-1] if closed else None, 'opened_ms': 1000 * opened[-1] if opened else None,
                   'recovery_kv': None, 'recovery_ms': None,
                   'missed': any(s.t_open < end and 'open' not in operated.get(id(s), {}) for s in chain)}
            if opened:
                later = t >= opened[-1]
                stop = [c for c in closed if c > opened[-1]]
                if stop:
                    later &= t <= stop[0]
                u = np.abs(voltage[:, j]) * later
                row['recovery_kv'] = float(u.max())
                row['recovery_ms'] = 1000 * float(t[int(np.argmax(u))])
            breakers.append(row)
    if any(r['missed'] for r in breakers):
        network.note('A breaker pole did not find a current zero before the end of the simulated time, so it stayed closed.')
    for j, a in enumerate(network.arresters):
        y = np.abs(result['arrester_current'][:, j]) / 1000.0
        node = sim.node[a['element'].k]
        arresters.append({'bus': a['bus'], 'phase': a['phase'], 'residual_kv': a['residual_kv'], 'peak_ka': float(y.max()),
                          'peak_ms': 1000 * float(t[int(np.argmax(y))]), 'energy_kj': float(result['arrester_energy'][j]) / 1000.0,
                          'voltage_kv': float(result['peaks'][node]) / 1000.0})
    size = _bucket(n, points)
    return {'time': {'dt_ms': 1000 * sim.dt * size, 'start_ms': 0.0, 'samples_per_point': size},
            'plots': plots, 'buses': rows, 'faults': faults, 'breakers': breakers, 'arresters': arresters,
            'load_flow_check': None if starts_open else {'max_difference_pu': worst[0], 'bus': worst[1]},
            'first_event_ms': 1000 * t_first}


def circuit_f(network):
    return network.circuit.f_hz
