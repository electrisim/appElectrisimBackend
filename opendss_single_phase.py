# -*- coding: utf-8 -*-
"""Single-phase OpenDSS networks for the import: lines with branches, two-winding and centre-tapped transformers (120/240 V),
triplex cables, loads between a leg and the neutral or between the legs, single-phase generators.

read(dss) returns the elements the editor calls "... 1ph", or None when the circuit is not a single-phase one (then the
three-phase import takes it). The voltage of a busbar is the one between the two conductors, as OpenDSS takes it for
phases=1; behind a centre tap it is the voltage between the legs (240 V).
"""
import math

_TO_KM = {1: 1.609344, 2: 0.3048, 3: 1.0, 4: 0.001, 5: 0.0003048, 6: 2.54e-5, 7: 1e-5}      # Lines.Units; 0: none, taken as km
_TAP = 0.00625                                                                                 # one step of a Transformer 1ph


def _bus(text):
    return text.split('.')[0]


def _names(values):
    return [n for n in (values or []) if n and str(n).lower() != 'none']


class _Reader:
    def __init__(self, dss):
        self.dss, self.notes = dss, []

    def activate(self, cls, name):
        self.dss.Circuit.SetActiveElement(f'{cls}.{name}')
        return self.dss.CktElement

    def value(self, cls, name, prop, default=0.0):
        self.dss.Circuit.SetActiveElement(f'{cls}.{name}')
        try:
            text = str(self.dss.Properties.Value(prop)).strip('[]() ')
            return float(text.split(',')[0].split()[0]) if text else default
        except (ValueError, IndexError, TypeError):
            return default

    def nodes(self, terminal=1):
        """Nodes of one terminal of the active element that carry a voltage."""
        element = self.dss.CktElement
        order, per = list(element.NodeOrder()), element.NumConductors()
        return [n for n in order[(terminal - 1) * per:terminal * per] if n]

    # ---- tables

    def lines(self):
        result = []
        for name in _names(self.dss.Lines.AllNames()):
            element = self.activate('Line', name)
            a, b = (_bus(x) for x in element.BusNames()[:2])
            enabled, nodes = bool(element.Enabled()), self.nodes()
            self.dss.Lines.Name(name)
            phases, unit = int(self.dss.Lines.Phases()), _TO_KM.get(int(self.dss.Lines.Units()), 1.0)
            r, x, c = (list(m()) for m in (self.dss.Lines.RMatrix, self.dss.Lines.XMatrix, self.dss.Lines.CMatrix))
            result.append({'name': name, 'from': a, 'to': b, 'phases': phases, 'nodes': nodes, 'length_km': float(self.dss.Lines.Length()) * unit,
                           'r': r[0] / unit, 'x': x[0] / unit, 'c': c[0] / unit, 'rm': r[1] / unit if phases == 2 else 0.0, 'xm': x[1] / unit if phases == 2 else 0.0,
                           'max_i_ka': float(self.dss.Lines.NormAmps()) / 1000.0, 'phase': nodes[0] if nodes else 1, 'in_service': enabled})
        return result

    def transformers(self):
        result = []
        for name in _names(self.dss.Transformers.AllNames()):
            element = self.activate('Transformer', name)
            buses, enabled, phases = [_bus(x) for x in element.BusNames()], bool(element.Enabled()), int(element.NumPhases())
            nodes = [self.nodes(t + 1) for t in range(len(buses))]
            windings = []
            for w in range(1, len(buses) + 1):
                self.dss.Transformers.Name(name)
                self.dss.Transformers.Wdg(w)
                windings.append({'bus': buses[w - 1], 'nodes': nodes[w - 1], 'kv': float(self.dss.Transformers.kV()), 'kva': float(self.dss.Transformers.kVA()),
                                 'r': float(self.dss.Transformers.R()), 'tap': float(self.dss.Transformers.Tap())})
            x = {k: self.value('Transformer', name, k) for k in ('XHL', 'XHT', 'XLT')}
            result.append({'name': name, 'phases': phases, 'windings': windings, 'x': x, 'in_service': enabled,
                           'magnetising': self.value('Transformer', name, '%noloadloss') or self.value('Transformer', name, '%imag')})
        return result

    def transformer(self, t):
        """A row for the editor, or None (and a note)."""
        w = t['windings']
        centre = len(w) == 3 and w[1]['bus'] == w[2]['bus'] and w[0]['bus'] != w[1]['bus'] and w[1]['nodes'] and w[2]['nodes'] and w[1]['nodes'] != w[2]['nodes']
        if len(w) == 2:
            hv, lv = (w[0], w[1]) if w[0]['kv'] >= w[1]['kv'] else (w[1], w[0])
            base = w[0]['kva']                  # XHL is on the rating of the first winding
            r = hv['r'] * base / hv['kva'] + lv['r'] * base / lv['kva']
            vk, vkr, half = math.hypot(t['x']['XHL'], r), r, (0.0, 0.0)
            kv_lv, sn = lv['kv'], base
        elif centre:
            hv, lv, sn = w[0], w[1], w[0]['kva']
            r_h, r_l = hv['r'], (w[1]['r'] * sn / w[1]['kva'] + w[2]['r'] * sn / w[2]['kva']) / 2
            x_l = t['x']['XLT'] / 2
            x_h = (t['x']['XHL'] + t['x']['XHT']) / 2 - x_l
            # as measured: over the whole secondary winding, and over one half of it
            vk, vkr = math.hypot(r_h + r_l / 2, x_h + x_l / 2), r_h + r_l / 2
            half = (math.hypot(r_h + r_l, x_h + x_l), r_h + r_l)
            kv_lv = w[1]['kv'] + w[2]['kv']
        else:
            self.notes.append(f"Transformer '{t['name']}' with {len(w)} windings is not drawn.")
            return None
        steps = (hv['tap'] - 1.0) / _TAP
        whole = abs(steps - round(steps)) < 1e-6
        if t['magnetising']:
            self.notes.append(f"Transformer '{t['name']}': the no-load losses and current are not part of a single-phase transformer here.")
        return {'name': t['name'], 'hv': hv['bus'], 'lv': lv['bus'], 'sn_kva': sn, 'vn_hv_kv': hv['kv'] * (1.0 if whole else hv['tap']), 'vn_lv_kv': kv_lv * lv['tap'],
                'vk_percent': vk, 'vkr_percent': vkr, 'vk_half_percent': half[0], 'vkr_half_percent': half[1], 'tap_pos': round(steps) if whole else 0,
                'center_tap': bool(centre), 'phase': hv['nodes'][0] if hv['nodes'] else 1, 'conn': 'delta' if len(hv['nodes']) > 1 else 'wye', 'in_service': t['in_service'],
                'lv_node': lv['nodes'][0] if lv['nodes'] and not centre else 0}

    def terminal(self, split):
        """Phase (or leg) and connection of the active load or generator."""
        nodes = self.nodes()
        both = len(nodes) > 1
        return {'phase': nodes[0] if nodes else 1, 'conn': 'delta' if both else 'wye', 'odd': bool(split and any(n > 2 for n in nodes))}

    def loads(self, split):
        result, models, two = [], [], []
        for name in _names(self.dss.Loads.AllNames()):
            element = self.activate('Load', name)
            bus, phases, on = _bus(element.BusNames()[0]), int(element.NumPhases()), bool(element.Enabled())
            at = self.terminal(bus in split)
            self.dss.Loads.Name(name)
            kw, kvar, kv = float(self.dss.Loads.kW()), float(self.dss.Loads.kvar()), float(self.dss.Loads.kV())
            if int(self.dss.Loads.Model()) != 1:
                models.append(name)
            if phases == 2:                     # each leg to the neutral takes one half
                two.append(name)
                for leg in (1, 2):
                    result.append({'name': f'{name} (leg {leg})', 'bus': bus, 'p_kw': kw / 2, 'q_kvar': kvar / 2, 'kv': kv / math.sqrt(3.0), 'phase': leg, 'conn': 'wye', 'in_service': on})
                continue
            result.append({'name': name, 'bus': bus, 'p_kw': kw, 'q_kvar': kvar, 'kv': kv, 'phase': at['phase'], 'conn': at['conn'], 'in_service': on})
        for name in _names(self.dss.Capacitors.AllNames()):
            element = self.activate('Capacitor', name)
            bus, on, at = _bus(element.BusNames()[0]), bool(element.Enabled()), self.terminal(False)
            self.dss.Capacitors.Name(name)
            result.append({'name': name, 'bus': bus, 'p_kw': 0.0, 'q_kvar': -float(self.dss.Capacitors.kvar()), 'kv': float(self.dss.Capacitors.kV()), 'phase': at['phase'],
                           'conn': at['conn'], 'in_service': on})
            self.notes.append(f"Capacitor '{name}' is a load with negative reactive power.")
        if models:
            self.notes.append('Loads whose power depends on the voltage in the file have constant power: ' + self.shown(models))
        if two:
            self.notes.append('Loads on both legs and the neutral are drawn as one load per leg: ' + self.shown(two))
        return result

    @staticmethod
    def shown(names):
        return ', '.join(names[:6]) + (' …' if len(names) > 6 else '') + '.'

    def generators(self):
        result = []
        for cls, interface in (('Generator', self.dss.Generators), ('PVSystem', self.dss.PVsystems)):
            for name in _names(interface.AllNames()):
                element = self.activate(cls, name)
                bus, on, at, powers = _bus(element.BusNames()[0]), bool(element.Enabled()), self.terminal(False), list(element.Powers())
                interface.Name(name)
                if cls == 'Generator':
                    kw, kvar, kv, kva = float(interface.kW()), float(interface.kvar()), float(interface.kV()), float(interface.kVARated())
                else:
                    n = len(powers) // 2
                    kw, kvar, kv, kva = -sum(powers[:n][0::2]), -sum(powers[:n][1::2]), self.value(cls, name, 'kV'), self.value(cls, name, 'kVA')
                    if not kw and not kvar:
                        kw, kvar = -sum(powers[0::2]), -sum(powers[1::2])
                    self.notes.append(f"PV system '{name}' is a generator with its present power, {kw:.3g} kW.")
                result.append({'name': name, 'bus': bus, 'p_kw': kw, 'q_kvar': kvar, 'kv': kv, 'sn_kva': kva, 'phase': at['phase'], 'conn': at['conn'], 'in_service': on})
        return result

    def sources(self, phases_at):
        result = []
        for name in _names(self.dss.Vsources.AllNames()):
            element = self.activate('Vsource', name)
            bus, phases, on, nodes = _bus(element.BusNames()[0]), int(element.NumPhases()), bool(element.Enabled()), self.nodes()
            self.dss.Vsources.Name(name)
            kv, pu, angle = float(self.dss.Vsources.BasekV()), float(self.dss.Vsources.PU()), float(self.dss.Vsources.AngleDeg())
            z1 = complex(self.value('Vsource', name, 'R1'), self.value('Vsource', name, 'X1'))
            z0 = complex(self.value('Vsource', name, 'R0'), self.value('Vsource', name, 'X0'))
            if phases > 1:
                kv, z1 = kv / math.sqrt(3.0), (2 * z1 + z0) / 3
            for i, phase in enumerate(sorted(phases_at.get(bus) or nodes[:1] or [1]) if phases > 1 else nodes[:1] or [1]):
                result.append({'name': name if not i else f'{name} (phase {phase})', 'bus': bus, 'kv': kv, 'vm_pu': pu, 'va_degree': angle - 120.0 * (phase - 1) if phases > 1 else angle,
                               's_sc_max_mva': kv * kv / abs(z1) if abs(z1) else 10000.0, 'phase': phase, 'conn': 'wye', 'in_service': on})
        return result


def renumber(transformers, lines, connected):
    """A transformer of the editor has the same phase on both sides. Behind one that goes from phase 2 to node 1, everything
    on node 1 moves to phase 2."""
    phase = {}
    for _ in range(len(transformers) + 1):
        before = dict(phase)
        for t in transformers:
            t['phase'] = phase.get(t['hv'], t['phase'])
            if not t['lv_node'] or (t['lv_node'] == t['phase'] and t['lv'] not in phase):
                continue
            area = {t['lv']}
            while True:
                more = {b for l in lines for b in (l['from'], l['to']) if l['from'] in area or l['to'] in area}
                if more <= area:
                    break
                area |= more
            phase.update({b: t['phase'] for b in area})
        if phase == before:
            break
    for l in lines:
        l['phase'] = phase.get(l['from'], l['phase'])
    for x in connected:
        x['phase'] = phase.get(x['bus'], x['phase'])
    for t in transformers:
        del t['lv_node']


def read(dss):
    """{'buses', 'lines', 'transformers', 'loads', 'generators', 'sources', 'notes'} or None."""
    reader = _Reader(dss)
    lines, transformers = reader.lines(), reader.transformers()
    if not (lines or transformers) or any(l['phases'] > 2 for l in lines) or any(t['phases'] != 1 for t in transformers):
        return None
    rows = [t for t in (reader.transformer(t) for t in transformers) if t]
    # the network behind the centre taps: two legs
    split = {t['lv'] for t in rows if t['center_tap']}
    grown = True
    while grown:
        found = {b for l in lines for b in (l['from'], l['to']) if (l['from'] in split or l['to'] in split) and l['phases'] == 2}
        grown = bool(found - split)
        split |= found
    if any(l['phases'] == 2 and l['from'] not in split for l in lines):
        return None                             # two phases of a three-phase network

    phases_at = {}
    for l in lines:
        for b in (l['from'], l['to']):
            phases_at.setdefault(b, set()).update(l['nodes'][:1])
    for t in rows:
        phases_at.setdefault(t['hv'], set()).add(t['phase'])
    sources = reader.sources(phases_at)
    loads, generators = reader.loads(split), reader.generators()

    renumber(rows, lines, loads + generators)

    # voltages: from the sources and transformers along the lines
    kv = {s['bus']: s['kv'] for s in sources}
    for t in rows:
        kv.setdefault(t['lv'], t['vn_lv_kv'])
    for _ in range(len(lines) + 1):
        new = {b: kv[a] for l in lines for a, b in ((l['from'], l['to']), (l['to'], l['from'])) if a in kv and b not in kv}
        if not new:
            break
        kv.update(new)
    for t in rows:
        kv.setdefault(t['hv'], t['vn_hv_kv'] / (math.sqrt(3.0) if t['conn'] == 'delta' else 1.0))
    order = list(dict.fromkeys([s['bus'] for s in sources] + [b for l in lines for b in (l['from'], l['to'])] + [b for t in rows for b in (t['hv'], t['lv'])]
                               + [x['bus'] for x in loads + generators]))
    for cls, interface in (('Storage', 'Storages'), ('Reactor', 'Reactors'), ('RegControl', 'RegControls'), ('CapControl', 'CapControls')):
        names = _names(getattr(getattr(dss, interface, None), 'AllNames', lambda: [])())
        if names:
            reader.notes.append(f'Not drawn ({cls}): ' + reader.shown(names))
    def tidy(row):                              # 0.4 and not 0.4000000000000001 in the dialogs
        return {k: float(f'{v:.7g}') if isinstance(v, float) else v for k, v in row.items()}
    tables = {'buses': [{'name': b, 'vn_kv': kv.get(b, 0.0)} for b in order], 'lines': [{k: v for k, v in l.items() if k not in ('nodes', 'phases')} for l in lines],
              'transformers': rows, 'loads': loads, 'generators': generators, 'sources': sources}
    return {**{k: [tidy(r) for r in v] for k, v in tables.items()}, 'notes': reader.notes}
