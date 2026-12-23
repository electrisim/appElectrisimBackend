"""The diagram as a three-phase circuit for the EMT solver and for ATP-EMTP.

The load flow gives the operating point; every element then becomes the circuit an EMTP user would draw:

========================  ==========================================================================
External Grid             three-phase source behind the impedance of its short-circuit power
Generator                 constant voltage behind X"d and R"d, neutral isolated
Line, cable               travelling waves with constant parameters; a pi section when the line is
                          shorter than one time step of wave travel or its data are not a line's
Transformer               coupled windings with their vector group, clock number, tap and leakage in
                          the positive and zero sequence; magnetising branch at the low-voltage side
Load, motor, ward         constant impedance taken at the load-flow voltage
Capacitor, shunt reactor  C or L star
Converter (static         constant current: it keeps what it injected before the event
generator, storage,
STATCOM, dc terminals)
========================  ==========================================================================

Whatever is missing in the diagram is assumed and said in ``notes``.
"""
from __future__ import annotations

import math
import re
import warnings

import numpy as np

import emt_solver as emt
import pandapower_electrisim as pe
from emt_solver import GROUND, EmtError

PHASES = 'ABC'
TURN = np.exp(2j * math.pi / 3)
SQ2 = math.sqrt(2.0)
LIGHT = 299792.458          # km/s
LEAK_OHM = 1e8              # ties a part of the network without any path to ground
MARGIN_A = 0.01             # a pole also opens below this current: a decaying one never crosses zero
STAR_EARTHED_KV = 100.0     # capacitor banks and reactors from here up have an earthed star point
TABLE_LABELS = {
    'line': 'Line', 'trafo': 'Transformer', 'trafo3w': 'Three-winding transformer', 'shunt': 'Shunt',
    'load': 'Load', 'switch': 'Switch', 'ext_grid': 'External Grid', 'gen': 'Generator', 'sgen': 'Static Generator',
    'motor': 'Motor', 'storage': 'Storage', 'impedance': 'Impedance',
}
SIDES = {
    'line': ('from', 'to'), 'impedance': ('from', 'to'), 'trafo': ('hv', 'lv'), 'trafo3w': ('hv', 'mv', 'lv'),
}


def num(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def friendly(net, table, idx):
    raw = str(net[table].at[idx, 'name'])
    label = (getattr(net, 'user_friendly_names', None) or {}).get(raw)
    return str(label).strip() if label not in (None, '') and str(label).strip() else raw


def find_element(net, ref, tables):
    """(table, index) of the element with this name, cell id or label; None when there is none."""
    ref = str(ref or '').strip()
    if not ref:
        return None
    for exact in (True, False):
        for table in tables:
            df = getattr(net, table, None)
            if df is None or df.empty:
                continue
            for idx in df.index:
                keys = {str(df.at[idx, 'name'])}
                if 'id' in df.columns:
                    keys.add(str(df.at[idx, 'id']))
                if ref in keys if exact else ref == friendly(net, table, idx):
                    return table, int(idx)
    return None


class _Union:
    def __init__(self):
        self.up = {}

    def root(self, a):
        self.up.setdefault(a, a)
        while self.up[a] != a:
            self.up[a] = self.up[self.up[a]]
            a = self.up[a]
        return a

    def join(self, a, b):
        self.up[self.root(a)] = self.root(b)


class NodeNames:
    """Unique node names of five characters plus the phase letter, readable in ATP output."""

    def __init__(self):
        self.used = set()
        self.count = {}

    def take(self, label, fallback='BUS'):
        base = re.sub(r'[^A-Z0-9]', '', str(label).upper()) or fallback
        if base[0].isdigit():
            base = 'B' + base
        name = base[:5]
        serial = 1
        while name in self.used:
            serial += 1
            tail = str(serial)
            name = base[:5 - len(tail)] + tail
        self.used.add(name)
        return name

    def inner(self, letter):
        while True:
            self.count[letter] = self.count.get(letter, 0) + 1
            name = f'{letter}{self.count[letter]:03d}'
            if name not in self.used and len(name) <= 5:
                self.used.add(name)
                return name


def three(base):
    return tuple(base + p for p in PHASES)


# ---------------------------------------------------------------------- transformer vector groups

_GROUP = re.compile(r'^(YN|Y|D|ZN|Z)(YN|Y|D|ZN|Z)((?:YN|Y|D|ZN|Z)?)\d*$')


def parse_group(text):
    """['D', 'YN'] for Dyn, ['YN', 'YN', 'D'] for YNynd0d1; None when it is not a vector group."""
    found = _GROUP.match(re.sub(r'\d', '', str(text or '')).upper())
    return [g for g in found.groups() if g] if found else None


def winding_legs(kind, clock):
    """Ends (phase or 'N') of the winding on core legs A, B, C for a winding of this kind.

    A star winding of a delta-star pair is in phase with a line-to-line voltage of the other side; the
    search over all six windings connections gives any clock number. Angles count like the clock: the
    winding voltage of leg A must be at 0 degrees when phase A of this side lies at -30 x clock degrees.
    """
    angle = -30.0 * (clock % 12)
    phase = {p: angle - 120.0 * i for i, p in enumerate(PHASES)}
    vector = {p: np.exp(1j * math.radians(a)) for p, a in phase.items()}
    if kind == 'D':
        pairs = [(p, q) for p in PHASES for q in PHASES if p != q]
        value = {pair: vector[pair[0]] - vector[pair[1]] for pair in pairs}
    else:
        pairs = [(p, 'N') for p in PHASES] + [('N', p) for p in PHASES]
        value = {pair: vector[pair[0] if pair[0] != 'N' else pair[1]] * (1 if pair[1] == 'N' else -1)
                 for pair in pairs}
    legs = []
    for leg in range(3):
        want = np.exp(-1j * math.radians(120.0 * leg))
        best = min(pairs, key=lambda pair: abs(value[pair] / abs(value[pair]) - want))
        if abs(value[best] / abs(value[best]) - want) > 1e-6:
            return None
        legs.append(best)
    return legs


def side_clock(kinds, clock, side):
    """Clock number of a side as seen from the voltage on the core legs.

    The legs are referred to a star high-voltage winding (leg A in phase with phase A) or to a delta one
    (leg A in phase with A-B, 30 degrees ahead of phase A, one hour back).
    """
    shift = 1 if kinds[0] == 'D' else 0
    return ((0 if side == 0 else clock) + shift) % 12


# ---------------------------------------------------------------------- network


class EmtNetwork:
    """Builds the circuit; ``events`` describe breakers, faults, surges and arresters."""

    def __init__(self, net, options, events, arresters, monitors, in_data=None):
        self.net = net
        self.opt = options
        self.events = events
        self.arrester_spec = arresters
        self.monitor_spec = monitors
        self.in_data = in_data or {}
        self.notes = []
        self.f = float(net.f_hz)
        self.w = 2 * math.pi * self.f
        self.circuit = emt.Circuit(f_hz=self.f)
        self.names = NodeNames()
        self.breakers = []      # {'label', 'poles': [(phase, [Switch, ...])], 'ops': [...]}
        self.faults = []
        self.meters = []        # {'label', 'poles': [Switch] * 3}
        self.arresters = []
        self.surges = []
        self.open_ends = []     # element ends left open while the other end is switched on
        self.timed = []         # (switch, event, 't_close' or 't_open'): what moves with the event
        self.wave_lines = 0
        self.pi_lines = 0
        self.line_nodes = {}
        self._load_flow()
        self._buses()
        self._requests()
        self._grids_and_generators()
        self._lines()
        self._impedances()
        self._transformers()
        self._transformers3w()
        self._loads()
        self._shunts()
        self._bus_switches()
        self._faults_and_surges()
        self._arresters_at_buses()
        self._stray_capacitance()
        self._converters()
        self._leaks()

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    # ------------------------------------------------------------------ operating point

    def _load_flow(self):
        net = self.net
        for table in ('tcsc',):
            df = getattr(net, table, None)
            if df is not None and not df.empty and df.in_service.any():
                raise EmtError('A TCSC cannot be part of the electromagnetic transients study. Take it out of '
                               'service, or replace it by an Impedance.')
        assumed = [m for m in pe.ensure_gen_short_circuit_data(net, self.in_data) or [] if not m.startswith('Static Generator')]
        for message in assumed[:2]:
            self.note(message)
        if len(assumed) > 2:
            self.note(f'{len(assumed) - 2} more generators have no short-circuit data and use typical values as well.')
        kwargs = pe._electrisim_enforce_q_lims_kw(net)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                pe.electrisim_runpp_robust(net, calculate_voltage_angles=False, **kwargs)
                plain = net.res_bus.vm_pu.copy()
                self._clocks()
                try:
                    pe.electrisim_runpp_robust(net, calculate_voltage_angles=True, **kwargs)
                    off = (net.res_bus.vm_pu - plain).abs().max()
                except Exception:
                    off = 1.0
            except EmtError:
                raise
            except Exception as e:
                raise EmtError(f'The load flow that gives the state before the event does not solve: {e}')
        if num(off) > 0.02:
            raise EmtError('Transformers that work in parallel (through the network) have vector groups or clock '
                           'numbers that do not fit together, so a large current circulates between them. Set the '
                           'vector group with its clock number, e.g. Dyn11, in the transformer dialogs.')
        self.vm = net.res_bus.vm_pu
        self.va = net.res_bus.va_degree

    def _clocks(self):
        """Clock numbers from the phase shifts; a missing one gets the usual value."""
        net = self.net
        self.clock2, self.clock3 = {}, {}
        usual = 1 if self.f > 55 else 11
        assumed = []
        for idx in net.trafo.index:
            kinds = parse_group(net.trafo.at[idx, 'vector_group'] if 'vector_group' in net.trafo.columns else None)
            if not kinds or len(kinds) != 2:
                kinds = ['D', 'YN']
            # a zigzag winding acts like the star of a delta-star pair: earthed, turned by 30 degrees
            kinds = [k.replace('Z', 'Y') for k in kinds] if 'Z' not in ''.join(kinds) else self._zigzag(kinds)
            clock = int(round(num(net.trafo.at[idx, 'shift_degree']) / 30.0)) % 12
            odd = (kinds[0] == 'D') != (kinds[1] == 'D')
            if odd != bool(clock % 2):
                clock = usual if odd else 0
                if bool(net.trafo.at[idx, 'in_service']):
                    assumed.append(friendly(net, 'trafo', idx))
            self.clock2[idx] = (kinds, clock)
            net.trafo.at[idx, 'shift_degree'] = 30.0 * clock
        for idx in net.trafo3w.index:
            raw = net.trafo3w.at[idx, 'vector_group'] if 'vector_group' in net.trafo3w.columns else None
            kinds = parse_group(raw)
            clocks = [int(round(num(net.trafo3w.at[idx, c]) / 30.0)) % 12 for c in ('shift_mv_degree', 'shift_lv_degree')]
            if not kinds or len(kinds) != 3:
                kinds = ['YN'] + ['D' if c % 2 else 'YN' for c in clocks]
                if bool(net.trafo3w.at[idx, 'in_service']):
                    self.note(f"Three-winding transformer '{friendly(net, 'trafo3w', idx)}': the vector group "
                              f"'{raw}' does not name three windings, used {kinds[0]}{kinds[1].lower()}{kinds[2].lower()}.")
            kinds = [k.replace('Z', 'Y') for k in kinds]
            for s in (1, 2):
                odd = (kinds[0] == 'D') != (kinds[s] == 'D')
                if odd != bool(clocks[s - 1] % 2):
                    clocks[s - 1] = usual if odd else 0
                    if bool(net.trafo3w.at[idx, 'in_service']) and friendly(net, 'trafo3w', idx) not in assumed:
                        assumed.append(friendly(net, 'trafo3w', idx))
            self.clock3[idx] = (kinds, clocks)
            net.trafo3w.at[idx, 'shift_mv_degree'] = 30.0 * clocks[0]
            net.trafo3w.at[idx, 'shift_lv_degree'] = 30.0 * clocks[1]
        if assumed:
            self.note(f"{pe._listed_names(assumed)}: the vector group has no clock number that fits its windings, "
                      f'used {usual} for delta-star and 0 for star-star.')

    @staticmethod
    def _zigzag(kinds):
        return ['D' if 'Z' not in k else k.replace('Z', 'Y') for k in kinds]

    # ------------------------------------------------------------------ buses, breakers and meters

    def _buses(self):
        net = self.net
        union = _Union()
        split = {self._target_index(e, 'switch') for e in self.events if e['kind'] in ('open', 'close')}
        self.bus_breakers = []
        if not net.switch.empty:
            for idx in net.switch.index:
                if str(net.switch.at[idx, 'et']) != 'b':
                    continue
                if idx in split:
                    self.bus_breakers.append(idx)
                elif bool(net.switch.at[idx, 'closed']):
                    union.join(int(net.switch.at[idx, 'bus']), int(net.switch.at[idx, 'element']))
        self.union = union
        self.bus = {}
        first = {}
        for b in net.bus.index:
            if not bool(net.bus.at[b, 'in_service']) or not math.isfinite(num(self.vm.get(b), math.nan)):
                continue
            root = union.root(int(b))
            if root not in first:
                first[root] = three(self.names.take(friendly(net, 'bus', b)))
            self.bus[int(b)] = first[root]
        if not self.bus:
            raise EmtError('No busbar is connected to a source.')

    def _target_index(self, event, table):
        found = event.get('element')
        return found[1] if found and found[0] == table else None

    def _requests(self):
        """What happens at each terminal: breaker operations and current measurements."""
        self.ops, self.metered = {}, set()
        starts_open = set()
        for e in sorted((e for e in self.events if e['kind'] in ('open', 'close')), key=lambda e: e['t']):
            table, idx = e['element']
            sides = SIDES.get(table, ('',))
            chosen = sides if e.get('side') in (None, '', 'both') else (e['side'],)
            if chosen[0] not in sides:
                raise EmtError(f"{TABLE_LABELS.get(table, table)} '{friendly(self.net, table, idx)}' has no "
                               f"'{e['side']}' side.")
            for side in sides:
                key = (table, idx, side)
                if side in chosen:
                    if e['kind'] == 'open' and key in starts_open and not self.ops[key]:
                        continue  # it is open already
                    self.ops.setdefault(key, []).append(e)
                elif e['kind'] == 'close' and table in SIDES and key not in self.ops:
                    # switched on from one side: the breakers at the other sides are open from the start
                    self.ops[key] = []
                    starts_open.add(key)
        for ref in self.monitor_spec.get('elements', []):
            table, idx = ref
            for side in SIDES.get(table, ('',)):
                self.metered.add((table, idx, side))

    def _off_in_diagram(self, table, idx, bus):
        """An open Switch of the diagram between this bus and this element."""
        code = {'line': 'l', 'trafo': 't', 'trafo3w': 't3'}.get(table)
        sw = self.net.switch
        if code is None or sw.empty:
            return False
        hit = (sw.et == code) & (sw.element == idx) & (sw.bus == bus) & (~sw.closed.astype(bool))
        return bool(hit.any())

    def terminal(self, table, idx, side, bus):
        """Nodes the element is connected to: the busbar, or the far side of its breaker or meter."""
        nodes = self.bus.get(int(bus))
        if nodes is None:
            nodes = three(self.names.inner('Z'))  # a busbar without voltage: an open end
        key = (table, idx, side)
        ops = self.ops.get(key)
        label = f"{friendly(self.net, table, idx)}"
        where = friendly(self.net, 'bus', bus)
        if self._off_in_diagram(table, idx, int(bus)):
            if ops:
                raise EmtError(f"The Switch between {label} and {where} is open in the diagram. Close it there to "
                               'operate this breaker in the study.')
            return three(self.names.inner('Z'))
        if ops is not None:
            inner = three(self.names.inner('K'))
            if ops:
                self._breaker(f'{label} at {where}', nodes, inner, ops)
            else:
                self.open_ends.append({'label': f'Open end of {label} at {where}', 'nodes': inner,
                                       'vn_kv': float(self.net.bus.at[bus, 'vn_kv'])})
            return inner
        if key in self.metered:
            inner = three(self.names.inner('M'))
            poles = [self.circuit.add(emt.Switch(k, m, measuring=True, label=label)) for k, m in zip(nodes, inner)]
            self.meters.append({'label': f'{label} at {where}', 'poles': poles, 'key': key})
            return inner
        return nodes

    def _breaker(self, label, k, m, ops):
        """One ideal switch per pole; a second closing gets a switch in parallel, as in an ATP file."""
        ops = sorted(ops, key=lambda e: e['t'])
        starts_closed = ops[0]['kind'] == 'open'
        poles = []
        for i, phase in enumerate(PHASES):
            chain = [emt.Switch(k[i], m[i], t_close=-1.0, label=label)] if starts_closed else []
            for e in ops:
                t = e['t'] + e.get('spread', 0.0) * i / 2
                if e['kind'] == 'close':
                    if chain and chain[-1].t_open >= 1e3:
                        continue
                    chain.append(emt.Switch(k[i], m[i], t_close=t, label=label))
                    self.timed.append((chain[-1], e, 't_close'))
                elif chain and chain[-1].t_open >= 1e3:
                    chain[-1].t_open = t
                    chain[-1].chop = max(e.get('chop', 0.0), MARGIN_A)
            for s in chain:
                self.circuit.add(s)
            poles.append(chain)
        self.breakers.append({'label': label, 'k': k, 'm': m, 'poles': poles, 'ops': ops,
                              'starts_closed': starts_closed})

    # ------------------------------------------------------------------ sources

    def _bus_phasor(self, bus):
        """Phase A to ground, peak volts."""
        vn = float(self.net.bus.at[bus, 'vn_kv']) * 1e3
        return SQ2 * vn / math.sqrt(3) * num(self.vm.get(bus)) * np.exp(1j * math.radians(num(self.va.get(bus))))

    @staticmethod
    def _current(p_mw, q_mvar, v_peak):
        """Peak phasor of the phase-A current injected with p + jq at this voltage."""
        return np.conj(complex(p_mw, q_mvar) * 1e6 / 3 * 2 / v_peak) if abs(v_peak) > 0 else 0j

    def _grids_and_generators(self):
        net = self.net
        self.source_nodes = set()
        case = 'min' if self.opt.get('sc_case') == 'min' else 'max'
        other = 'max' if case == 'min' else 'min'
        no_ratio = []
        for idx in net.ext_grid.index:
            bus = int(net.ext_grid.at[idx, 'bus'])
            if not bool(net.ext_grid.at[idx, 'in_service']) or bus not in self.bus:
                continue
            row = net.ext_grid.loc[idx]
            label = friendly(net, 'ext_grid', idx)
            s_sc = num(row.get(f's_sc_{case}_mva'))
            if s_sc <= 0:
                s_sc = num(row.get(f's_sc_{other}_mva'))
                if s_sc > 0:
                    self.note(f"External Grid '{label}': no {case}imum short-circuit power, used the {other}imum "
                              f'({s_sc:g} MVA).')
            if s_sc <= 0:
                raise EmtError(f"External Grid '{label}' has no short-circuit power. It sets the source impedance: "
                               'enter S"k max and min in the External Grid dialog.')
            rx = num(row.get(f'rx_{case}')) or num(row.get(f'rx_{other}')) or 0.1
            vn = float(net.bus.at[bus, 'vn_kv'])
            if s_sc / (math.sqrt(3) * vn) > 150.0:
                self.note(f"External Grid '{label}': {s_sc:g} MVA means {s_sc / math.sqrt(3) / vn:.0f} kA at {vn:g} kV. "
                          'With such a stiff source fault currents are too high and overvoltages too low.')
            c = 1.1 if case == 'max' else (1.0 if vn > 1.0 else 0.95)
            z = c * vn ** 2 / s_sc
            x = z / math.sqrt(1 + rx ** 2)
            x0x, r0x0 = num(row.get(f'x0x_{case}')), num(row.get(f'r0x0_{case}'))
            if x0x <= 0:
                x0x = num(row.get(f'x0x_{other}'))
                r0x0 = r0x0 or num(row.get(f'r0x0_{other}'))
            if x0x <= 0:
                x0x = 1.0
                r0x0 = r0x0 or 0.1
                no_ratio.append(label)
            nodes = self.terminal('ext_grid', idx, '', bus)
            inner = three(self.names.inner('G'))
            v = self._bus_phasor(bus)
            i = self._current(num(net.res_ext_grid.p_mw.get(idx)), num(net.res_ext_grid.q_mvar.get(idx)), v)
            e = v + complex(rx * x, x) * i
            for p, node in enumerate(inner):
                self.circuit.add(emt.VoltageSource(node, e * TURN ** -p, note=label))
            self.circuit.add(emt.SequenceRL(inner, nodes, r0x0 * x0x * x, x0x * x / self.w, rx * x, x / self.w,
                                            note=f'External Grid {label}: {s_sc:g} MVA'))
            self.source_nodes.add(nodes[0])
        if no_ratio:
            self.note(f"External Grid {pe._listed_names(no_ratio)}: zero-sequence ratios not set, used "
                      'X0/X = 1 and R0/X0 = 0.1.')
        for idx in net.gen.index:
            bus = int(net.gen.at[idx, 'bus'])
            if not bool(net.gen.at[idx, 'in_service']) or bus not in self.bus:
                continue
            if str(net.gen.at[idx, 'name']).startswith(pe._SSC_EQUIV_PREFIX):
                continue
            label, name = friendly(net, 'gen', idx), str(net.gen.at[idx, 'name'])
            x = float(net.gen.at[idx, 'xdss_pu']) * float(net.gen.at[idx, 'vn_kv']) ** 2 / float(net.gen.at[idx, 'sn_mva'])
            r = num(net.gen.at[idx, 'rdss_ohm'])
            # with a stability study the machine has the reactance it has there
            r, x = self.opt.get('machine_impedance', {}).get(name, (r, x))
            nodes = self.terminal('gen', idx, '', bus)
            v = self._bus_phasor(bus)
            i = self._current(num(net.res_gen.p_mw.get(idx)), num(net.res_gen.q_mvar.get(idx)), v)
            short_circuit = (v + complex(r, x) * i) / complex(r, x)
            neutral = self.names.inner('N')
            for p, node in enumerate(nodes):
                # Norton form of a source behind R-L: works with an isolated neutral
                self.circuit.add(emt.CurrentSource(node, short_circuit * TURN ** -p, note=label, driver=f'gen:{name}'))
                self.circuit.add(emt.SeriesRL(node, neutral, r, x / self.w, note=f'Generator {label}: X"d'))
            self.source_nodes.add(nodes[0])
        if not self.source_nodes:
            raise EmtError('The study needs an External Grid or a synchronous generator in service.')
        if any(e.driver for e in self.circuit.of(emt.CurrentSource)) and not self.opt.get('machine_impedance'):
            self.note('Synchronous generators keep the voltage behind X"d constant; valid for the first cycles after '
                      'the event, not for the slower decay of the fault current.')

    # ------------------------------------------------------------------ lines

    def _line_data(self, idx):
        ln = self.net.line
        n = max(num(ln.at[idx, 'parallel'], 1.0), 1.0)

        def get(col):
            return num(ln.at[idx, col]) if col in ln.columns else 0.0

        r1, x1, c1 = get('r_ohm_per_km'), get('x_ohm_per_km'), get('c_nf_per_km') * 1e-9
        r0, x0, c0 = get('r0_ohm_per_km'), get('x0_ohm_per_km'), get('c0_nf_per_km') * 1e-9
        kind = str(ln.at[idx, 'type']) if 'type' in ln.columns else ''
        # 0.1 in all three fields is what a newly drawn line starts with, not data of a line
        untouched = r0 == x0 == 0.1 and c0 * 1e9 in (0.0, 0.1)
        if c0 < 0.05 * c1:
            c0 = 0.0
        if untouched or (r0 == 0 and x0 == 0):
            r0, x0 = r1, x1
            self.no_z0.append(friendly(self.net, 'line', idx))
            if c0 <= 0 < c1:
                c0 = c1
        elif c0 <= 0 < c1:
            c0 = c1 if kind == 'cs' else 0.6 * c1
            self.no_c0.append(friendly(self.net, 'line', idx))
        floor = 1e-5
        l1, l0 = max(x1, floor) / self.w, max(x0, floor) / self.w
        return dict(r0=r0 / n, l0=l0 / n, c0=c0 * n, r1=r1 / n, l1=l1 / n, c1=c1 * n)

    def _waves(self, idx, d, length):
        """Travelling-wave model possible for this piece of line?"""
        if self.opt.get('line_model') == 'pi' or d['c1'] <= 0 or d['c0'] <= 0:
            return False
        line = emt.WaveLine(three('X'), three('Y'), **d, length=length)
        fast = False
        for zc, tau, r in line.modes():
            if tau < self.opt['dt']:
                return False
            if length / tau > 1.03 * LIGHT:
                fast = True
            if r / 4 > 0.5 * zc:
                return False
        if fast:
            self.too_fast.append(friendly(self.net, 'line', idx))
            return False
        return True

    def _add_line(self, idx, k, m, d, length, note):
        if self._waves(idx, d, length):
            self.circuit.add(emt.WaveLine(k, m, **d, length=length, note=note))
            self.wave_lines += 1
        else:
            total = {key: max(value * length, 1e-12 if key[0] == 'l' else 0.0) for key, value in d.items()}
            self.circuit.add(emt.PiLine(k, m, **total, note=note))
            self.pi_lines += 1

    def _lines(self):
        net = self.net
        self.no_z0, self.no_c0, self.too_fast = [], [], []
        cuts = {}
        for e in self.events:
            if e['kind'] in ('fault', 'lightning') and e['element'][0] == 'line':
                cuts.setdefault(e['element'][1], set()).add(min(max(e.get('position', 0.5), 0.0), 1.0))
        for idx in net.line.index:
            if not bool(net.line.at[idx, 'in_service']):
                continue
            f, t = int(net.line.at[idx, 'from_bus']), int(net.line.at[idx, 'to_bus'])
            if f not in self.bus and t not in self.bus:
                continue
            d = self._line_data(idx)
            length = max(num(net.line.at[idx, 'length_km'], 1.0), 1e-4)
            label = friendly(net, 'line', idx)
            k, m = self.terminal('line', idx, 'from', f), self.terminal('line', idx, 'to', t)
            points = sorted(cuts.get(idx, ()))
            at, nodes = 0.0, k
            for x in points:
                if x <= 1e-6 or x >= 1 - 1e-6:
                    self.line_nodes[(idx, x)] = k if x < 0.5 else m
                    continue
                inner = three(self.names.inner('P'))
                self._add_line(idx, nodes, inner, d, (x - at) * length, f'{label}, first part to {100 * x:g} %')
                self.line_nodes[(idx, x)] = inner
                at, nodes = x, inner
            self._add_line(idx, nodes, m, d, (1 - at) * length, label)
        if self.no_z0:
            noun = 'Line' if len(self.no_z0) == 1 else 'Lines'
            self.note(f"{noun} {pe._listed_names(self.no_z0)}: zero-sequence data not set (0, or the starting value "
                      '0.1), used the positive-sequence values. Earth faults and earth-fault overvoltages need the real R0, X0 and C0.')
        if self.no_c0:
            self.note(f"{pe._listed_names(self.no_c0)}: zero-sequence capacitance not set, used C0 = C for cables and "
                      '0.6 C for overhead lines.')
        if self.too_fast:
            self.note(f"{pe._listed_names(self.too_fast)}: X and C give a wave speed above the speed of light, so the "
                      'line is a pi section instead of a travelling-wave model. Check X, C, X0 and C0.')

    def _impedances(self):
        net = self.net
        for idx in net.impedance.index:
            if not bool(net.impedance.at[idx, 'in_service']):
                continue
            f, t = int(net.impedance.at[idx, 'from_bus']), int(net.impedance.at[idx, 'to_bus'])
            if f not in self.bus or t not in self.bus:
                continue
            base = float(net.bus.at[f, 'vn_kv']) ** 2 / num(net.impedance.at[idx, 'sn_mva'], 1.0)

            def get(col, default=0.0):
                return num(net.impedance.at[idx, col], default) * base if col in net.impedance.columns else default * base

            r, x = get('rft_pu'), get('xft_pu')
            r0, x0 = get('rft0_pu'), get('xft0_pu')
            if x0 <= 0:
                r0, x0 = r, x
            if x <= 0:
                raise EmtError(f"Impedance '{friendly(net, 'impedance', idx)}' has no positive reactance; the "
                               'transient study cannot use it.')
            k = self.terminal('impedance', idx, 'from', f)
            m = self.terminal('impedance', idx, 'to', t)
            self.circuit.add(emt.SequenceRL(k, m, r0, x0 / self.w, r, x / self.w,
                                            note=f"Impedance {friendly(net, 'impedance', idx)}"))

    # ------------------------------------------------------------------ transformers

    def _winding_nodes(self, kinds, clocks, terminals, neutral_z, label):
        """Leg ends of all windings, in the order side by side: legs A, B, C of HV, then MV or LV."""
        k, m, neutrals = [], [], []
        for side, kind in enumerate(kinds):
            clock = side_clock(kinds, clocks[side], side)
            legs = winding_legs('D' if kind == 'D' else 'Y', clock)
            if legs is None:
                raise EmtError(f"Transformer '{label}': the vector group and the phase shift do not fit together.")
            neutral = GROUND
            if kind == 'Y' or (kind == 'YN' and neutral_z and neutral_z[side] and any(neutral_z[side])):
                neutral = self.names.inner('N')
                if kind == 'YN':
                    r, x = neutral_z[side]
                    self.circuit.add(emt.SeriesRL(neutral, GROUND, r, x / self.w, note=f'{label}: neutral earthing'))
            neutrals.append(neutral)
            at = dict(zip(PHASES, terminals[side]))
            at['N'] = neutral
            for a, b in legs:
                k.append(at[a])
                m.append(at[b])
        return tuple(k), tuple(m)

    def _add_windings(self, k, m, volts, z1, z0, label):
        """Coupled windings from leakage matrices.

        ``volts``: rated voltage of one winding per side. ``z1``/``z0``: (r, x) matrices between the first
        side and the others, in 1/VA (per-unit impedance over the rating of one leg).
        """
        sides = len(volts)
        others = sides - 1
        w = np.zeros((others, sides))
        w[:, 0] = 1.0 / volts[0]
        for j in range(others):
            w[j, j + 1] = -1.0 / volts[j + 1]
        common = np.eye(3)
        mean = np.full((3, 3), 1 / 3.0)
        # order of the branches: leg by leg inside a side, so side is the outer index
        x = np.kron(z1[1], common) + np.kron(z0[1] - z1[1], mean)
        w3 = np.kron(w, common)
        gamma = w3.T @ np.linalg.inv(x / self.w) @ w3

        def split(r):
            if sides == 2:
                return np.array([r[0, 0] / 2, r[0, 0] / 2])
            shared = r[0, 1]
            return np.array([shared, r[0, 0] - shared, r[1, 1] - shared])

        r1, r0 = split(z1[0]), split(z0[0])
        squares = np.asarray(volts) ** 2
        r = np.kron(np.diag(r1 * squares), common) + np.kron(np.diag((r0 - r1) * squares), mean)
        self.circuit.add(emt.Windings(k, m, (gamma + gamma.T) / 2, r, note=label))

    @staticmethod
    def _tap(row, side):
        if str(row.get('tap_side') or '').lower() != side or str(row.get('tap_changer_type')) == 'Ideal':
            return 1.0
        return 1.0 + (num(row.get('tap_pos')) - num(row.get('tap_neutral'))) * num(row.get('tap_step_percent')) / 100.0

    def _magnetising(self, k, m, volt, s_leg, i0_percent, pfe_leg_w, x_leak_pu, label):
        """Iron losses and magnetising inductance of the three legs, saturable when asked."""
        s0 = i0_percent / 100.0 * s_leg
        q0 = math.sqrt(max(s0 ** 2 - pfe_leg_w ** 2, 0.0))
        saturates = bool(self.opt.get('saturation'))
        if saturates and q0 < 2e-4 * s_leg:
            q0 = 1e-3 * s_leg
            self.no_i0.append(label)
        flux = SQ2 * volt / self.w
        for leg in range(3):
            if pfe_leg_w > 0:
                self.circuit.add(emt.SeriesRL(k[leg], m[leg], volt ** 2 / pfe_leg_w, 0.0, note=f'{label}: iron losses'))
            if q0 <= 0:
                continue
            l_mag = volt ** 2 / q0 / self.w
            if not saturates:
                self.circuit.add(emt.SeriesRL(k[leg], m[leg], 0.0, l_mag, note=f'{label}: magnetising branch'))
                continue
            knee = self.opt.get('knee_pu', 1.2) * flux
            x_air = self.opt.get('air_core_pu') or max(2.0 * x_leak_pu, 0.05)
            l_air = x_air * volt ** 2 / s_leg / self.w
            i_knee = knee / l_mag
            residual = self.opt.get('residual_flux', 0.0) * flux * (1.0, -0.5, -0.5)[leg]
            self.circuit.add(emt.SaturableInductor(
                k[leg], m[leg], [(i_knee, knee), (i_knee + flux / l_air, knee + flux)], residual=residual,
                note=f'{label}: magnetising branch'))

    def _transformers(self):
        net = self.net
        self.no_i0 = []
        for idx in net.trafo.index:
            if not bool(net.trafo.at[idx, 'in_service']):
                continue
            hv, lv = int(net.trafo.at[idx, 'hv_bus']), int(net.trafo.at[idx, 'lv_bus'])
            if hv not in self.bus and lv not in self.bus:
                continue
            row = net.trafo.loc[idx]
            label = friendly(net, 'trafo', idx)
            kinds, clock = self.clock2[idx]
            n = max(num(row.get('parallel'), 1.0), 1.0)
            sn = float(row['sn_mva']) * n
            vh = float(row['vn_hv_kv']) * self._tap(row, 'hv') * 1e3
            vl = float(row['vn_lv_kv']) * self._tap(row, 'lv') * 1e3
            if str(row.get('tap_changer_type')) == 'Ideal' and num(row.get('tap_pos')) != num(row.get('tap_neutral')):
                self.note(f"Transformer '{label}': the phase-shifting tap is left at its neutral position.")
            volts = [v if kind == 'D' else v / math.sqrt(3) for v, kind in zip((vh, vl), kinds)]
            s_leg = sn * 1e6 / 3

            def pair(vk, vkr):
                vk = max(vk, 1e-3)
                vkr = min(max(vkr, 0.0), 0.999 * vk)
                return (np.array([[vkr / 100 / s_leg]]), np.array([[math.sqrt(vk ** 2 - vkr ** 2) / 100 / s_leg]]))

            vk, vkr = num(row['vk_percent']), num(row['vkr_percent'])
            vk0, vkr0 = num(row.get('vk0_percent')), num(row.get('vkr0_percent'))
            if vk0 <= 0:
                vk0, vkr0 = vk, vkr
            terminals = (self.terminal('trafo', idx, 'hv', hv), self.terminal('trafo', idx, 'lv', lv))
            z_n = (num(row.get('rn_ohm')) / n, num(row.get('xn_ohm')) / n)
            # one earthing impedance per transformer in the diagram: at the low-voltage star when it has one
            side = 1 if kinds[1] == 'YN' else 0
            neutral_z = [z_n if s == side else None for s in range(2)]
            k, m = self._winding_nodes(kinds, (0, clock), terminals, neutral_z, label)
            self._add_windings(k, m, volts, pair(vk, vkr), pair(vk0, vkr0), f'Transformer {label}')
            self._magnetising(k[3:], m[3:], volts[1], s_leg, num(row.get('i0_percent')),
                              num(row.get('pfe_kw')) * 1e3 * n / 3, vk / 100, label)
        if self.no_i0:
            self.note(f"{pe._listed_names(self.no_i0)}: no-load current not set, used 0.1 % for the saturable "
                      'magnetising branch.')

    def _transformers3w(self):
        net = self.net
        for idx in net.trafo3w.index:
            if not bool(net.trafo3w.at[idx, 'in_service']):
                continue
            row = net.trafo3w.loc[idx]
            buses = [int(row[c]) for c in ('hv_bus', 'mv_bus', 'lv_bus')]
            if not any(b in self.bus for b in buses):
                continue
            label = friendly(net, 'trafo3w', idx)
            kinds, clocks = self.clock3[idx]
            v = [float(row[f'vn_{s}_kv']) * self._tap(row, s) * 1e3 for s in ('hv', 'mv', 'lv')]
            sn = [float(row[f'sn_{s}_mva']) * 1e6 / 3 for s in ('hv', 'mv', 'lv')]
            volts = [a if kind == 'D' else a / math.sqrt(3) for a, kind in zip(v, kinds)]
            # pandapower: vk_hv between HV and MV, vk_mv between MV and LV, vk_lv between HV and LV
            pairs = {'hv': min(sn[0], sn[1]), 'mv': min(sn[1], sn[2]), 'lv': min(sn[0], sn[2])}

            def matrices(prefix):
                r, x = {}, {}
                for s, base in pairs.items():
                    vk = num(row.get(f'vk{prefix}_{s}_percent'))
                    vkr = num(row.get(f'vkr{prefix}_{s}_percent'))
                    if vk <= 0:
                        vk, vkr = num(row[f'vk_{s}_percent']), num(row[f'vkr_{s}_percent'])
                    vk = max(vk, 1e-3)
                    vkr = min(max(vkr, 0.0), 0.999 * vk)
                    r[s] = vkr / 100 / base
                    x[s] = math.sqrt(vk ** 2 - vkr ** 2) / 100 / base

                def joint(z):
                    shared = (z['hv'] + z['lv'] - z['mv']) / 2
                    return np.array([[z['hv'], shared], [shared, z['lv']]])

                return joint(r), joint(x)

            z1, z0 = matrices(''), matrices('0')
            for x in (z1[1], z0[1]):
                if np.linalg.eigvalsh(x).min() <= 0:
                    raise EmtError(f"Three-winding transformer '{label}': the three short-circuit voltages do not fit "
                                   'together (no real transformer has them). Check vk HV, MV and LV.')
            terminals = [self.terminal('trafo3w', idx, s, b) for s, b in zip(('hv', 'mv', 'lv'), buses)]
            k, m = self._winding_nodes(kinds, (0, *clocks), terminals, None, label)
            self._add_windings(k, m, volts, z1, z0, f'Three-winding transformer {label}')
            s_leg = max(sn)
            self._magnetising(k[6:], m[6:], volts[2], s_leg, num(row.get('i0_percent')), num(row.get('pfe_kw')) * 1e3 / 3,
                              num(row['vk_hv_percent']) / 100, label)

    # ------------------------------------------------------------------ loads and shunts

    def _impedance_load(self, nodes, vn_kv, vm, p, q, earthed, note):
        """Constant R parallel L or C that draws p + jq (MW, Mvar) at this voltage."""
        v2 = (vn_kv * vm) ** 2 * (1.0 if earthed else 3.0)
        pairs = [(a, GROUND) for a in nodes] if earthed else [(nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[2], nodes[0])]
        for k, m in pairs:
            if p > 1e-9:
                self.circuit.add(emt.SeriesRL(k, m, v2 / p, 0.0, note=note))
            if q > 1e-9:
                self.circuit.add(emt.SeriesRL(k, m, 0.0, v2 / q / self.w, note=note))
            elif q < -1e-9:
                self.circuit.add(emt.Capacitor(k, m, -q / v2 / self.w, note=note))

    def _loads(self):
        net = self.net
        self.converters = []
        tables = [('load', 1), ('motor', 1), ('ward', 1), ('xward', 1), ('asymmetric_load', 1), ('storage', 1),
                  ('svc', 1), ('sgen', -1), ('asymmetric_sgen', -1)]
        for table, sign in tables:
            df = getattr(net, table, None)
            res = getattr(net, f'res_{table}', None)
            if df is None or df.empty or res is None or res.empty:
                continue
            for idx in df.index:
                bus = int(df.at[idx, 'bus'])
                if bus not in self.bus or not bool(df.at[idx, 'in_service']):
                    continue
                p = sign * num(res.p_mw.get(idx)) if 'p_mw' in res.columns else 0.0
                q = sign * num(res.q_mvar.get(idx)) if 'q_mvar' in res.columns else 0.0
                if abs(p) < 1e-9 and abs(q) < 1e-9 and (table, idx, '') not in self.ops:
                    continue
                label = friendly(net, table, idx)
                nodes = self.terminal(table, idx, '', bus)
                if table in ('sgen', 'asymmetric_sgen', 'storage') or p < 0:
                    self.converters.append((label, bus, nodes, -p, -q, f"conv:{df.at[idx, 'name']}"))
                    continue
                vn = float(net.bus.at[bus, 'vn_kv'])
                self._impedance_load(nodes, vn, num(self.vm.get(bus), 1.0), p, q, vn <= 1.0,
                                     f'{TABLE_LABELS.get(table, table)} {label}')
                if table == 'motor':
                    self.note('Motors are constant impedances: their contribution to a fault current is not included.')
                if table == 'asymmetric_load':
                    self.note('Asymmetric loads are spread evenly over the three phases.')
        for idx in net.gen.index:  # STATCOMs solved as voltage-controlled sources in the load flow
            if str(net.gen.at[idx, 'name']).startswith(pe._SSC_EQUIV_PREFIX) and bool(net.gen.at[idx, 'in_service']):
                bus = int(net.gen.at[idx, 'bus'])
                if bus in self.bus:
                    raw = str(net.gen.at[idx, 'name'])[len(pe._SSC_EQUIV_PREFIX):]
                    device = int(raw) if raw.isdigit() and int(raw) in net.ssc.index else None
                    self.converters.append(('STATCOM' if device is None else friendly(net, 'ssc', device), bus, self.bus[bus],
                                            num(net.res_gen.p_mw.get(idx)), num(net.res_gen.q_mvar.get(idx)),
                                            '' if device is None else f"conv:{net.ssc.at[device, 'name']}"))
        for table, ends in (('dcline', (('from_bus', 'p_from_mw', 'q_from_mvar'), ('to_bus', 'p_to_mw', 'q_to_mvar'))),
                            ('vsc', (('bus', 'p_mw', 'q_mvar'),)),
                            ('b2b_vsc', (('bus', 'p_mw', 'q_mvar'),)),
                            ('ssc', (('bus', None, 'q_mvar'),))):
            df = getattr(net, table, None)
            res = getattr(net, f'res_{table}', None)
            if df is None or df.empty or res is None or res.empty:
                continue
            for idx in df.index:
                if not bool(df.at[idx, 'in_service']):
                    continue
                for bus_col, p_col, q_col in ends:
                    bus = int(df.at[idx, bus_col])
                    p = num(res[p_col].get(idx)) if p_col in res.columns else 0.0
                    q = num(res[q_col].get(idx)) if q_col in res.columns else 0.0
                    if bus in self.bus and (abs(p) > 1e-9 or abs(q) > 1e-9):
                        self.converters.append((friendly(net, table, idx), bus, self.bus[bus], -p, -q, ''))

    def _shunts(self):
        net = self.net
        for idx in net.shunt.index:
            bus = int(net.shunt.at[idx, 'bus'])
            if not bool(net.shunt.at[idx, 'in_service']) or bus not in self.bus:
                continue
            nodes = self.terminal('shunt', idx, '', bus)
            vn = float(net.bus.at[bus, 'vn_kv'])
            p, q = num(net.res_shunt.p_mw.get(idx)), num(net.res_shunt.q_mvar.get(idx))
            earthed = vn >= STAR_EARTHED_KV
            self._impedance_load(nodes, vn, num(self.vm.get(bus), 1.0), p, q, earthed,
                                 f"{'Capacitor' if q < 0 else 'Shunt reactor'} {friendly(net, 'shunt', idx)}")

    def _bus_switches(self):
        net = self.net
        for idx in self.bus_breakers:
            a, b = int(net.switch.at[idx, 'bus']), int(net.switch.at[idx, 'element'])
            label = friendly(net, 'switch', idx)
            if a not in self.bus or b not in self.bus:
                raise EmtError(f"Switch '{label}': one of its busbars has no voltage in the load flow.")
            if self.bus[a] == self.bus[b]:
                raise EmtError(f"Switch '{label}' is bridged by another closed switch between the same busbars.")
            ops = self.ops[('switch', idx, '')]
            first = min(ops, key=lambda e: e['t'])
            if (first['kind'] == 'open') != bool(net.switch.at[idx, 'closed']):
                raise EmtError(f"Switch '{label}' is {'closed' if net.switch.at[idx, 'closed'] else 'open'} in the "
                               f"diagram, so its first event cannot be '{first['kind']}'.")
            self._breaker(label, self.bus[a], self.bus[b], ops)

    # ------------------------------------------------------------------ faults, lightning, arresters

    def _place(self, event):
        """Nodes and label of a busbar or of a point on a line."""
        table, idx = event['element']
        label = friendly(self.net, table, idx)
        if table == 'bus':
            nodes = self.bus.get(idx)
            if nodes is None:
                raise EmtError(f"Busbar '{label}' has no voltage in the load flow.")
            return nodes, label
        x = min(max(event.get('position', 0.5), 0.0), 1.0)
        nodes = self.line_nodes.get((idx, x))
        if nodes is None:
            raise EmtError(f"Line '{label}' is out of service.")
        return nodes, f'{label} at {100 * x:g} %'

    def _faults_and_surges(self):
        for e in self.events:
            if e['kind'] == 'fault':
                nodes, label = self._place(e)
                phases = {'abc': 'ABC', 'abcg': 'ABC', 'ag': 'A', 'bc': 'BC', 'bcg': 'BC'}[e['type']]
                r, x = max(e.get('r_ohm', 0.0), 0.0), max(e.get('x_ohm', 0.0), 0.0)
                solid = r == 0 and x == 0
                t_open = e['t'] + e['duration'] if e.get('duration') else 1e3
                poles = {}

                def through(end):
                    """A node behind the fault impedance to ``end``; ``end`` itself for a solid fault."""
                    if solid:
                        return end
                    node = self.names.inner('F')
                    self.circuit.add(emt.SeriesRL(node, end, r, x / self.w, note=f'Fault at {label}'))
                    return node

                # three phases: the impedance is in every phase, two phases to ground: from both to ground
                star = self.names.inner('F') if e['type'] == 'abc' else GROUND
                common = through(GROUND) if e['type'] == 'bcg' else None
                for p in 'B' if e['type'] == 'bc' else phases:
                    end = through(nodes[2]) if e['type'] == 'bc' else common if common is not None else through(star)
                    poles[p] = self.circuit.add(emt.Switch(nodes[PHASES.index(p)], end, e['t'], t_open, MARGIN_A,
                                                           label=f'Fault at {label}'))
                for s in poles.values():
                    self.timed.append((s, e, 't_close'))
                    if t_open < 1e3:
                        self.timed.append((s, e, 't_open'))
                self.faults.append({'label': label, 'nodes': nodes, 'poles': poles, 'event': e})
            elif e['kind'] == 'lightning':
                nodes, label = self._place(e)
                tau1, tau2 = emt.heidler_constants(e['front'], e['tail'])
                node = nodes[PHASES.index(e.get('phase', 'A'))]
                s = self.circuit.add(emt.SurgeCurrent(node, e['peak'], tau1, tau2, 10.0, e['t'],
                                                      note=f'Lightning at {label}'))
                self.surges.append({'label': label, 'node': node, 'source': s, 'event': e})

    # V-I curve of metal-oxide discs for 8/20 us currents in per unit of the residual voltage at 10 kA
    ARRESTER_CURVE = [(1e-3, 0.57), (1.0, 0.68), (10.0, 0.72), (100.0, 0.77), (500.0, 0.82), (1e3, 0.85), (2e3, 0.88),
                      (5e3, 0.945), (1e4, 1.0), (2e4, 1.10), (4e4, 1.25)]

    def _arresters_at_buses(self):
        for spec in self.arrester_spec:
            idx = spec['bus']
            label = friendly(self.net, 'bus', idx)
            nodes = self.bus.get(idx)
            if nodes is None:
                raise EmtError(f"Busbar '{label}' of an arrester has no voltage in the load flow.")
            vn = float(self.net.bus.at[idx, 'vn_kv'])
            residual = spec.get('residual_kv') or 2.2 * vn
            if residual < 1.45 * vn:
                raise EmtError(f"The arrester at '{label}' has a residual voltage of {residual:g} kV at 10 kA, too low for a "
                               f'{vn:g} kV network: it would conduct at the operating voltage. Usual is about '
                               f'{2.2 * vn:.3g} kV.')
            points = [(i, u * residual * 1e3) for i, u in self.ARRESTER_CURVE]
            for p, node in zip(PHASES, nodes):
                a = self.circuit.add(emt.Arrester(node, GROUND, points, label=f'{label} {p}', note=f'Arrester at {label}'))
                self.arresters.append({'bus': label, 'phase': p, 'element': a, 'residual_kv': residual})

    def _stray_capacitance(self):
        c = max(self.opt.get('stray_nf', 0.0), 0.0) * 1e-9
        if c <= 0:
            return
        # also behind every breaker: a winding cut off without any capacitance gives an endless voltage spike
        behind = [b['m'] for b in self.breakers]
        for nodes in dict.fromkeys([*self.bus.values(), *behind]):
            for node in nodes:
                self.circuit.add(emt.Capacitor(node, GROUND, c, note='Stray capacitance'))

    # ------------------------------------------------------------------ converters and loose parts

    def connected(self, open_ones=()):
        """Union of nodes that are joined before the events, transformers included."""
        union = _Union()
        for e in self.circuit.elements:
            if isinstance(e, emt.Switch) and (e.t_close >= 0 or id(e) in open_ones):
                continue
            if not hasattr(e, 'm'):
                continue
            k = e.k if isinstance(e.k, tuple) else (e.k,)
            m = e.m if isinstance(e.m, tuple) else (e.m,)
            if isinstance(e, emt.Windings):
                every = [n for n in k + m if n != GROUND]
                for n in every[1:]:
                    union.join(every[0], n)
                continue
            for a, b in zip(k, m):
                if a != GROUND and b != GROUND:
                    union.join(a, b)
        return union

    def _converters(self):
        if not self.converters:
            return
        before = self.connected()
        live = {before.root(n) for n in self.source_nodes}
        opened = {id(s) for b in self.breakers for chain in b['poles'] for s in chain if s.t_open < 1e3}
        after = self.connected(opened)
        live_after = {after.root(n) for n in self.source_nodes}
        dead, islanded, used = [], [], 0
        when = min((s.t_open for b in self.breakers for chain in b['poles'] for s in chain if s.t_open < 1e3), default=1e3)
        for label, bus, nodes, p, q, driver in self.converters:
            if before.root(nodes[0]) not in live:
                dead.append(label)
                continue
            v = self._bus_phasor(bus)
            i = self._current(p, q, v)
            if after.root(nodes[0]) not in live_after:
                # Left alone, the constant current would push the voltage of the island far up. Its own
                # breaker opens with the one of the event; what the source then still gives goes into a
                # large star of resistors, whose small current before that is added to the source.
                islanded.append(label)
                bus_nodes, nodes = nodes, three(self.names.inner('C'))
                neutral, r = self.names.inner('N'), 50.0 * abs(v) / max(abs(i), 1e-6)
                for outside, node in zip(bus_nodes, nodes):
                    self.circuit.add(emt.SeriesRL(node, neutral, r, 0.0, note=f'Converter {label}: load of the source'))
                    self.circuit.add(emt.Switch(node, outside, t_open=when, chop=MARGIN_A, label=f'Converter {label}'))
                i += v / r
            for ph, node in enumerate(nodes):
                self.circuit.add(emt.CurrentSource(node, i * TURN ** -ph, note=f'Converter {label}', driver=driver))
            used += 1
        if used and not self.opt.get('coupled'):
            self.note('Converters (static generators, storage, STATCOMs, dc terminals) keep the current they had before '
                      'the event. Their controls, limits and trips are not modelled.')
        if dead:
            self.note(f'{pe._listed_names(dead)}: behind an open breaker before the event, so they do not feed in.')
        if islanded:
            self.note(f'{pe._listed_names(islanded)}: left without a grid when the breaker opens, so their own breakers '
                      'open at the same moment. The overvoltage of a converter that keeps feeding is not covered.')

    def _leaks(self):
        """A large resistance to ground for every part that would otherwise float (isolated windings)."""
        union = _Union()
        order = []
        for e in self.circuit.elements:
            k = e.k if isinstance(e.k, tuple) else (e.k,)
            order.extend(n for n in k if n != GROUND)
            if isinstance(e, (emt.VoltageSource, emt.CurrentSource, emt.SurgeCurrent)):
                continue
            m = e.m if isinstance(e.m, tuple) else (e.m,)
            order.extend(n for n in m if n != GROUND)
            if isinstance(e, emt.Switch) and not e.measuring:
                continue
            for a, b in zip(k, m):
                union.join(a, b)
            if isinstance(e, emt.PiLine) and e.c1 > 0 or isinstance(e, emt.WaveLine):
                for a in k + m:
                    union.join(a, GROUND)
        for e in self.circuit.of(emt.VoltageSource):
            union.join(e.k, GROUND)
        done = {union.root(GROUND)}
        known = set(order)
        for node in dict.fromkeys(order):
            root = union.root(node)
            if root in done:
                continue
            # the same resistance in every phase: on one phase alone it would be an earthed corner
            for one in (node[:-1] + p for p in PHASES):
                if one in known and union.root(one) not in done or one == node:
                    self.circuit.add(emt.SeriesRL(one, GROUND, LEAK_OHM, 0.0,
                                                  note='Leakage to ground of an isolated part'))
            done.update({union.root(one) for one in (node[:-1] + p for p in PHASES) if one in known} | {root})
