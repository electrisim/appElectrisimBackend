"""Transient analysis on two time scales from one list of events.

- The fast part (``emt_transients_electrisim``) gives the instantaneous three-phase waveforms of the first
  cycles: DC offset, overvoltages, breaker recovery voltages.
- The slow part (``andes_electrisim``, ANDES) gives the r.m.s. behaviour over seconds: rotor swings, voltage
  and frequency recovery, exciters, governors, converter controls.

Run together they feed each other:

- ANDES -> EMT. A synchronous machine of the EMT circuit is a voltage behind its subtransient impedance.
  ANDES gives that voltage at every moment, E''(t) = V + (ra + j x''d) I, with the decay of the rotor fluxes,
  the exciter and the swing of the rotor in it. It does not jump at a fault, so the EMT source can follow
  its ratio to the value before the event. A converter follows the change of its positive-sequence current in
  ANDES, with the control and the current limit that its dynamic model has there.
- EMT -> ANDES. ANDES knows balanced faults at a bus. For another fault type the positive sequence sees an
  impedance at the fault: Z2 + Z0 for one phase to ground, Z2 between two phases, Z2 and Z0 in parallel for
  two phases to ground (plus the fault impedance). Z2 and Z0 are measured in the three-phase EMT circuit.
  For a fault along a line the line is divided there.

The coupling goes one way at a time: the r.m.s. result does not see the DC offset or the harmonics of the
waveforms.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np

import andes_electrisim
import emt_transients_electrisim as fast
import pandapower_electrisim as pe
from emt_network import num
from emt_solver import EmtError

BASE_MVA = 100.0
NEVER = 1e6
SQ2 = math.sqrt(2.0)


def transient_analysis(in_data, key, build_net):
    """Answer of the study as a JSON string. ``build_net`` makes the pandapower network."""
    params = dict(in_data[key] or {})
    mode = params.get('mode') if params.get('mode') in ('both', 'slow') else 'fast'
    try:
        out = _run(in_data, key, params, mode, build_net)
        return json.dumps(pe._sanitize_for_strict_json(out), separators=(',', ':'))
    except EmtError as e:
        return json.dumps({'error': str(e)})


def _run(in_data, key, params, mode, build_net):
    net = build_net()
    if mode == 'fast':
        return {**fast.run_study(net, params, in_data), 'mode': 'fast'}
    companion = _Stability(in_data, key, params)
    if mode == 'both':
        out = fast.run_study(net, params, in_data, companion)
        out['notes'] = companion.notes + out['notes']
        return {**out, 'mode': 'both', 'stability': companion.result}
    # slow only: the three-phase circuit is built (and not simulated) for fault places and impedances
    events = fast._events(net, params.get('events'))
    network = sim = None
    if any(e['kind'] == 'fault' and e['type'] not in ('abc', 'abcg') for e in events):
        network = fast.EmtNetwork(net, {**companion.options, 'dt': 5e-5}, events, [], {}, in_data)
        sim = fast.emt.Simulation(network.circuit, 5e-5, 1e-2)
    companion.join(network, sim, events, 0.0, net)
    if companion.result.get('error'):
        raise EmtError(companion.result['error'])
    return {'study': 'transient_analysis', 'mode': 'slow', 'stability': companion.result, 'notes': companion.notes,
            'events': [fast._describe(net, e) for e in events], 'frequency': float(net.f_hz)}


class _Stability:
    """The ANDES part: knows the machine data beforehand, runs in ``join``."""

    def __init__(self, in_data, key, params):
        self.notes = []
        self.result = None
        self.data = copy.deepcopy(in_data)
        self.key = key
        self.params = {
            'typ': 'TransientStabilityAndes Parameters', 'sn_mva': str(BASE_MVA),
            'frequency': str(params.get('frequency') or '50'),
            'tf': fast._clip(params.get('tf_s'), 10.0, 0.1, 120.0, 'The time of the stability study'),
            'tstep': fast._clip(params.get('tstep_ms'), 0.0, 0.0, 100.0, 'The time step of the stability study') / 1000.0,
            'poi_bus': str(params.get('poi_bus') or ''), 'fault_enabled': 'false',
        }
        self.data[key] = self.params
        self.elements = [el for k, el in self.data.items() if k != key and isinstance(el, dict)]
        self.base = {}
        self.options = {'coupled': True, 'machine_impedance': self._machines()}

    # ------------------------------------------------------------------ what ANDES has

    def _machines(self):
        """(r, x) in ohm behind which each synchronous machine is a voltage source in ANDES."""
        try:
            ss, meta = andes_electrisim.build_system(copy.deepcopy(self.data), dict(self.params), grid_behind_impedance=True)
        except Exception as e:
            self.unavailable = str(e)
            return {}
        self.unavailable = ''
        found = {}
        for name, info in meta['gen_map'].items():
            model, i = self._machine(ss, info)
            if model is None:
                continue
            bus = list(ss.Bus.idx.v).index(info['bus'])
            z = float(ss.Bus.Vn.v[bus]) ** 2 / BASE_MVA
            x = model.xd2.v[i] if hasattr(model, 'xd2') else model.xd1.v[i]
            found[str(name)] = (float(model.ra.v[i]) * z, float(x) * z)
        return found

    @staticmethod
    def _machine(ss, info):
        for model in (ss.GENROU, ss.GENCLS):
            ids = [str(x) for x in model.idx.v]
            if info.get('syn_idx') and str(info['syn_idx']) in ids:
                return model, ids.index(str(info['syn_idx']))
        return None, None

    # ------------------------------------------------------------------ events

    def _element(self, name):
        return next((el for el in self.elements if str(el.get('name')) == name), None)

    def _translate(self, network, sim, events, start, net):
        """The events ANDES can take, in its own form."""
        left_out, out, away = [], [], {}
        for e in sorted(events, key=lambda e: e['t']):
            table, idx = e['element']
            label = fast.friendly(net, table, idx)
            name = str(net[table].at[idx, 'name'])
            t = start + e['t']
            if e['kind'] == 'lightning':
                left_out.append('the lightning stroke')
            elif e['kind'] == 'fault':
                r, x = self._fault_impedance(network, sim, e)
                vn = float(net[table].at[idx, 'vn_kv']) if table == 'bus' else float(net.bus.at[net.line.at[idx, 'from_bus'], 'vn_kv'])
                z = vn ** 2 / BASE_MVA
                clear = t + e['duration'] if e['duration'] else NEVER
                bus = name if table == 'bus' else self._divide(name, e['position'], net, idx)
                out.append({'kind': 'fault', 'bus': bus, 't': t, 't_clear': clear, 'r_pu': r / z, 'x_pu': x / z, 'line': name})
            elif table in ('line', 'trafo', 'gen'):
                if e['kind'] == 'close' and name not in away:
                    raise _NotSuitable(f'{label} is switched on, so it is not there at the start; ANDES needs it from the '
                                       'beginning')
                if e['kind'] == 'open' and name in away or e['kind'] == 'close' and not away[name]:
                    continue
                away[name] = e['kind'] == 'open'
                parts = self.parts.get(name, [name])
                if len(parts) == 2 and e['side'] in ('from', 'to'):
                    parts = [parts[0] if e['side'] == 'from' else parts[1]]
                for part in parts:
                    out.append({'kind': 'generator' if table == 'gen' else 'branch', 'name': part, 't': t})
                if len(parts) == 2 or name not in self.parts:
                    # a fault on this line is cut off with it
                    for f in out:
                        if f['kind'] == 'fault' and f['line'] == name and table == 'line' and f['t_clear'] > t:
                            f['t_clear'] = t
            else:
                left_out.append(f"the breaker of {label}")
        if not out:
            raise _NotSuitable('none of the events is one that moves machines or controls')
        if left_out:
            self.notes.append(f"The stability part leaves out {', '.join(dict.fromkeys(left_out))}.")
        return out

    @staticmethod
    def _fault_impedance(network, sim, e):
        """Ohm at the fault point in the positive sequence."""
        zf = complex(e['r_ohm'], e['x_ohm'])
        if e['type'] in ('abc', 'abcg'):
            return zf.real, zf.imag
        nodes = next(f['nodes'] for f in network.faults if f['event'] is e)
        z0, z2 = sim.driving_point(nodes)
        if e['type'] == 'ag':
            z = z2 + z0 + 3 * zf
        elif e['type'] == 'bc':
            z = z2 + zf
        else:
            z = 1 / (1 / z2 + 1 / (z0 + 3 * zf))
        return z.real, z.imag

    def _divide(self, name, x, net, idx):
        """Bus of a fault on a line: one of its ends, or a new bus that divides the line."""
        line = self._element(name)
        if x <= 1e-6 or x >= 1 - 1e-6:
            return str(line['busFrom'] if x < 0.5 else line['busTo'])
        if name in self.parts:
            raise _NotSuitable('two faults on one line')
        middle = f'{name}__fault'
        length = float(net.line.at[idx, 'length_km'])
        second = copy.deepcopy(line)
        second.update(name=f'{name}__2', id=f'{name}__2', userFriendlyName=f"{line.get('userFriendlyName') or name} (2)",
                      busFrom=middle, length_km=(1 - x) * length)
        far = line['busTo']
        line.update(name=f'{name}__1', userFriendlyName=f"{line.get('userFriendlyName') or name} (1)", busTo=middle,
                    length_km=x * length)
        second['busTo'] = far
        self.data[f'{name}__bus'] = {'typ': 'Bus_fault', 'name': middle, 'id': middle, 'in_service': 'true',
                                     'vn_kv': float(net.bus.at[net.line.at[idx, 'from_bus'], 'vn_kv']),
                                     'userFriendlyName': 'Fault point'}
        self.data[f'{name}__2'] = second
        # after both halves are gone the point would hang in the air: a megohm to one end holds it
        self.data[f'{name}__tie'] = {'typ': 'Line_tie', 'name': f'{name}__tie', 'id': f'{name}__tie', 'busFrom': middle,
                                     'busTo': far, 'length_km': 1.0, 'r_ohm_per_km': 0.0, 'x_ohm_per_km': 1e6,
                                     'c_nf_per_km': 0.0, 'g_us_per_km': 0.0, 'parallel': 1, 'in_service': 'true',
                                     'userFriendlyName': 'Fault point tie'}
        self.elements = [el for k, el in self.data.items() if k != self.key and isinstance(el, dict)]
        self.parts[name] = [f'{name}__1', f'{name}__2']
        return middle

    # ------------------------------------------------------------------ run and exchange

    def join(self, network, sim, events, start, net=None):
        """Run ANDES and hand its trajectories to the EMT simulation. Returns what the charts need."""
        net = net if net is not None else network.net
        self.parts = {}
        try:
            if self.unavailable:
                raise _NotSuitable(self.unavailable.rstrip('.'))
            taken = self._translate(network, sim, events, start, net)
        except _NotSuitable as e:
            self.result = {'error': f'The stability study does not run: {e}.'}
            self.notes.append(f'Only the waveforms were calculated. {self.result["error"]}')
            return {}
        seen = {}

        def keep(ss, meta, t):
            seen.update(ss=ss, meta=meta, t=t)

        self.params.update(_events=taken, _on_finished=keep, max_points=1500)
        last = max(e['t'] for e in taken)
        if self.params['tf'] < last + 0.5:
            self.params['tf'] = last + 5.0
            self.notes.append(f"The stability study runs to {self.params['tf']:g} s, beyond the last event.")
        if not self.params['tstep']:
            self.params['tstep'] = 0.01
        result = json.loads(andes_electrisim.run_tds(self.data, self.params))
        if result.get('error'):
            message = str(result.get('message') or 'ANDES could not run').strip().rstrip('.')
            self.result = {'error': f'The stability study does not run: {message}.'}
            self.notes.append(f'Only the waveforms were calculated. {self.result["error"]}')
            return {}
        self.result = {**result, 'summary': self._summary(result, taken)}
        return self._hand_over(seen, network, sim, start) if sim is not None and network is not None and seen else {}

    @staticmethod
    def _summary(result, taken):
        machines = [np.array([np.nan if v is None else v for v in s['values']], float) for s in result.get('delta') or []]
        first = min(e['t'] for e in taken)
        out = {'first_event_s': first, 'machines': len(machines), 'completed': bool(result.get('converged')),
               'end_s': result['time'][-1] if result.get('time') else None}
        if len(machines) > 1:
            angle = np.degrees(np.stack(machines))
            spread = angle.max(axis=0) - angle.min(axis=0)
            out['spread_before_deg'] = float(spread[0])
            out['spread_max_deg'] = float(np.nanmax(spread))
            out['spread_end_deg'] = float(spread[-1])
            out['in_step'] = bool(result.get('converged')) and out['spread_max_deg'] < 180.0
        volts = result.get('bus_voltage') or []
        if volts and result.get('time'):
            low = min(((s['values'][-1], s['name']) for s in volts if s['values'][-1] is not None
                       and s['name'] not in ('Fault point',)), default=None)
            if low:
                out['lowest_voltage_end_pu'], out['lowest_voltage_end_bus'] = low
        return out

    def _hand_over(self, seen, network, sim, start):
        ss, meta, t = seen['ss'], seen['meta'], np.asarray(seen['t'], float) - start
        values = andes_electrisim.tds_values
        v_all, a_all = values(ss, ss.Bus.v), values(ss, ss.Bus.a)
        column = {str(b): i for i, b in enumerate(ss.Bus.idx.v)}
        followed = []
        for name, info in meta['gen_map'].items():
            col = column.get(str(info['bus']))
            if col is None:
                continue
            v = v_all[:, col] * np.exp(1j * a_all[:, col])
            model, i = self._machine(ss, info)
            if model is not None:
                x = model.xd2.v[i] if hasattr(model, 'xd2') else model.xd1.v[i]
                frame = np.exp(1j * (values(ss, model.delta)[:, i] - math.pi / 2))
                current = (values(ss, model.Id)[:, i] + 1j * values(ss, model.Iq)[:, i]) * frame
                inner = v + complex(model.ra.v[i], x) * current
                if abs(inner[0]) > 0.1 and sim.drive(f'gen:{name}', t, inner / inner[0] - 1, True):
                    followed.append(info['name'])
                continue
            current = self._converter_current(ss, info, v, values)
            if current is not None and self._drive_converter(network, sim, name, current, t, a_all[0, col], info['bus'], ss):
                followed.append(info['name'])
        for name, info in (meta.get('statcom_map') or {}).items():
            col = column.get(str(info['bus']))
            if col is None or not info.get('ree_idx'):
                continue
            v = v_all[:, col] * np.exp(1j * a_all[:, col])
            current = self._converter_current(ss, info, v, values)
            if current is not None and self._drive_converter(network, sim, name, current, t, a_all[0, col], info['bus'], ss):
                followed.append(info['name'])
        if followed:
            self.notes.append(f'{pe._listed_names(followed)}: in the waveforms they follow the stability study (rotor flux, '
                              'exciter and swing of a machine; control and current limit of a converter). The ATP file '
                              'cannot do that: its sources keep a constant amplitude, so ATP drifts away from these '
                              'waveforms after the first cycles.')
        centres = [str(d.get('name')) for d in meta.get('data_centres') or []]
        if centres:
            self.notes.append(f'{pe._listed_names(centres)}: the UPS moves the load to its battery in the stability study only. In '
                              'the waveforms the load is a constant impedance.')
        if t[-1] < sim.steps * sim.dt - 1e-3:
            self.notes.append(f'The stability study ends at {start + t[-1]:.2f} s. After that the waveforms keep its last state.')
        steady = [e for e in network.converters if not any(e[0] == f for f in followed)]
        if steady:
            self.notes.append(f'{pe._listed_names([e[0] for e in steady])}: no dynamic model (Dynamics tab), so in the '
                              'waveforms they keep the current they had before the event.')
        return {'envelope': self._envelope(network, meta, column, v_all, t, sim)}

    @staticmethod
    def _converter_current(ss, info, v, values):
        """Positive-sequence current into the grid in p.u. of the system base, in the network frame."""
        safe = np.where(np.abs(v) < 0.02, 0.02 * np.exp(1j * np.angle(v)), v)
        if info.get('reg_idx'):
            ids = [str(x) for x in ss.REGCA1.idx.v]
            if str(info['reg_idx']) not in ids:
                return None
            i = ids.index(str(info['reg_idx']))
            return np.conj((values(ss, ss.REGCA1.Pe)[:, i] + 1j * values(ss, ss.REGCA1.Qe)[:, i]) / safe)
        if info.get('dg_idx'):
            for model in (ss.PVD1, ss.ESD1):
                ids = [str(x) for x in model.idx.v]
                if str(info['dg_idx']) in ids:
                    i = ids.index(str(info['dg_idx']))
                    active, reactive = values(ss, model.Ipout_y)[:, i], values(ss, model.Iqout_y)[:, i]
                    return (active - 1j * reactive) * np.exp(1j * np.angle(v))
        return None

    def _drive_converter(self, network, sim, name, current, t, angle, bus, ss):
        net = network.net
        for table in ('sgen', 'ssc'):
            df = net[table]
            hit = df.index[df.name.astype(str) == str(name)] if len(df) else []
            if len(hit):
                b = int(df.at[hit[0], 'bus'])
                turn = np.exp(1j * (np.angle(network._bus_phasor(b)) - angle))
                amps = SQ2 * BASE_MVA * 1e6 / (math.sqrt(3) * float(net.bus.at[b, 'vn_kv']) * 1e3)
                return sim.drive(f'conv:{name}', t, (current - current[0]) * turn * amps, False)
        return False

    def _envelope(self, network, meta, column, v_all, t, sim):
        """R.m.s. voltage of ANDES over the time of the waveforms, for every busbar."""
        end = sim.steps * sim.dt
        inside = np.flatnonzero((t >= -1e-9) & (t <= end))
        if not len(inside):
            return {}
        first, last = max(inside[0] - 1, 0), min(inside[-1] + 1, len(t) - 1)
        part = slice(first, last + 1)
        out, worst = {}, (0.0, '')
        for b in network.bus:
            name = str(network.net.bus.at[b, 'name'])
            col = column.get(str(meta['bus_map'].get(name)))
            if col is None:
                continue
            u = v_all[part, col]
            out[b] = {'t_ms': [round(1000 * float(x), 4) for x in t[part]], 'v_pu': [round(float(x), 5) for x in u]}
            off = abs(float(v_all[0, col]) - num(network.vm.get(b)))
            if off > worst[0]:
                worst = (off, fast.friendly(network.net, 'bus', b))
        if worst[0] > 0.03:
            self.notes.append(f'The stability study starts from another voltage than the load flow, by {100 * worst[0]:.0f} % at '
                              f'{worst[1]}: it leaves out three-winding transformers and static generators without a dynamic '
                              'model. Read its result with care.')
        return out


class _NotSuitable(Exception):
    """ANDES cannot take part in this study; the text says why."""
