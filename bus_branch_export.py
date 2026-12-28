# -*- coding: utf-8 -*-
"""Export of the diagram as a PSS/E power flow case (RAW, version 33) or a MATPOWER case (.m).

Both are made from one bus-branch model (class Model), which takes the impedances, taps and phase shifts from the matrix of
the load flow that Electrisim has solved. So another program calculates the same network, and residual() can tell whether
something at a busbar is not in the file. The counterparts are psse_import.py and matpower_import.py.
"""
import math
import re

import numpy as np

from powerfactory_export import _left_out, _num, _positions, build_network, plain, solve  # noqa: F401

SBASE = 100.0
SQ3 = math.sqrt(3.0)
NO_LIMIT = 9999.0


class Row(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def numbers(names):
    """Bus numbers: those in the names ("Bus 12", "12") when all have one and they differ, otherwise 1, 2, 3 ..."""
    found = [re.fullmatch(r'(?:bus|node|b|n)?[ _.-]*0*(\d{1,6})', str(n).strip(), re.I) for n in names]
    values = [int(m.group(1)) for m in found if m]
    if len(values) == len(names) and len(set(values)) == len(values) and values and min(values) > 0 and max(values) < 999998:
        return values
    return list(range(1, len(names) + 1))


class Model:
    """buses, branches, transformers (two or three windings), loads, shunts and generators; per unit of SBASE."""

    def __init__(self, net, names=None):
        self.net, self.names = net, names or {}
        self.base = float(net._ppc['baseMVA'])
        self.rows = np.real(net._ppc['branch'])
        self.where = net._pd2ppc_lookups['branch']
        self.notes, self.counts = [], {}
        self.buses, self.branches, self.transformers, self.loads, self.shunts, self.generators = [], [], [], [], [], []
        self.at = {}
        for step in (self._buses, self._open_ends, self._lines, self._transformers, self._transformers3w, self._impedances, self._switches, self._loads,
                     self._wards, self._shunts, self._grids, self._machines, self._compensators, self._links):
            step()
        self._types()
        self._loose_ends()

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def count(self, word, n=1):
        self.counts[word] = self.counts.get(word, 0) + n

    def label(self, row, fallback=''):
        name = str(row.get('name') or '')
        return ' '.join(str(self.names.get(name) or name or fallback).split())

    def table(self, name):
        """(position, index, row) of all elements; busbars that are missing or off switch an element off."""
        t = self.net[name] if name in self.net else ()
        for position, i in enumerate(t.index if len(t) else ()):
            yield position, i, t.loc[i]

    def _result(self, table, i, column):
        t = self.net.get(f'res_{table}')
        value = t.at[i, column] if t is not None and column in t.columns and i in t.index else math.nan
        return float(value) if value is not None and math.isfinite(value) else None

    # busbars

    def _buses(self):
        t, results = self.net.bus, self.net.res_bus
        labels = [self.label(row, f'Bus {i}') for i, row in t.iterrows()]
        for number, name, (i, row) in zip(numbers(labels), labels, t.iterrows()):
            vm, va = _num(results.vm_pu.get(i), math.nan), _num(results.va_degree.get(i), math.nan)
            alive = bool(row.in_service) and math.isfinite(vm)
            self.at[i] = Row(number=number, name=name, kv=float(row.vn_kv), vm=vm if alive else 1.0, va=va if alive else 0.0, alive=alive, type=1,
                             high=_num(row.get('max_vm_pu'), 1.1), low=_num(row.get('min_vm_pu'), 0.9))
            self.buses.append(self.at[i])
        self.count('busbars', len(self.buses))
        off = [b.name for b in self.buses if not b.alive]
        if off:
            self.note(f'Busbars without voltage are isolated in the file (type 4): {", ".join(off[:8])}{" and more" if len(off) > 8 else ""}.')

    def helper(self, name, kv, vm=1.0, va=0.0, **more):
        """A busbar that the diagram does not have."""
        bus = Row(number=max(b.number for b in self.buses) + 1, name=name, kv=kv, vm=vm, va=va, alive=True, type=1, high=1.1, low=0.9, **more)
        self.buses.append(bus)
        return bus

    def _open_ends(self):
        s = self.net.switch
        self.open = {(r.et, int(r.element), int(r.bus)) for r in s[~s.closed.astype(bool)].itertuples() if r.et != 'b'}

    def end(self, kind, i, bus, name):
        """The busbar at one end of a line or transformer; a busbar of its own behind an open switch."""
        if (kind, int(i), int(bus)) not in self.open:
            return self.at[bus]
        near = self.at[bus]
        self.note('A line or transformer that is open at one end leads to a busbar of its own in the file ("... open").')
        return self.helper(f'{name} open', near.kv, near.vm, near.va, open=True)

    # branches

    def pi(self, kind, position):
        """r, x and the shunts at both ends of a branch of the load flow, tap ratio and phase shift."""
        r = self.rows[self.where[kind][0] + position]
        scale = SBASE / self.base
        if abs(r[21]) + abs(r[22]) > 1e-9 * (abs(r[2]) + abs(r[3])):
            self.note('Impedances that differ by direction have their mean value in the file.')
        first = complex(r[23], r[4]) / 2
        second = complex(r[23] + r[24], r[4] + r[25]) / 2
        return Row(r=(r[2] + r[21] / 2) * scale, x=(r[3] + r[22] / 2) * scale, y1=first / scale, y2=second / scale, tap=r[8] or 1.0, shift=r[9])

    def branch(self, name, i, j, p, on, rate=0.0, length=0.0, zero=False):
        self.branches.append(Row(name=name, i=i, j=j, r=p.r, x=p.x, y1=p.y1, y2=p.y2, on=bool(on), rate=rate, length=length, zero=zero))

    def _lines(self):
        for k, i, row in self.table('line'):
            name, p = self.label(row, f'Line {i}'), self.pi('line', k)
            on = bool(row.in_service)
            both = all(('l', int(i), int(b)) in self.open for b in (row.from_bus, row.to_bus))
            ends = [self.at[b] if both or not on else self.end('l', i, b, name) for b in (row.from_bus, row.to_bus)]
            current = _num(row.max_i_ka, 0.0) * _num(row.get('df'), 1.0) * _num(row.parallel, 1.0)
            self.branch(name, *ends, p, on and not both, SQ3 * self.at[row.from_bus].kv * current if 0 < current < 9999 else 0.0, _num(row.length_km, 0.0))
            self.count('lines and cables')

    def _transformers(self):
        for k, i, row in self.table('trafo'):
            name, p = self.label(row, f'Transformer {i}'), self.pi('trafo', k)
            on = bool(row.in_service)
            both = all(('t', int(i), int(b)) in self.open for b in (row.hv_bus, row.lv_bus))
            hv, lv = (self.at[b] if both or not on else self.end('t', i, b, name) for b in (row.hv_bus, row.lv_bus))
            rated = _num(row.sn_mva, 0.0) * _num(row.get('parallel'), 1.0)
            self.transformers.append(Row(name=name, ends=[hv, lv], parts=[p], on=on and not both, rates=[rated * _num(row.get('df'), 1.0)], rated=[rated],
                                         kv=[_num(row.vn_hv_kv, 0.0), _num(row.vn_lv_kv, 0.0)], group=str(row.get('vector_group') or '')))
            self.count('two-winding transformers')

    def _transformers3w(self):
        n = len(self.net.trafo3w)
        for k, i, row in self.table('trafo3w'):
            name, on = self.label(row, f'Transformer {i}'), bool(row.in_service)
            parts = [self.pi('trafo3w', k + side * n) for side in range(3)]
            columns = ('hv_bus', 'mv_bus', 'lv_bus')
            ends = [self.end('t3', i, row[c], f'{name} {c[:2].upper()}') if on else self.at[row[c]] for c in columns]
            star = Row(vm=_num(self._result('trafo3w', i, 'vm_internal_pu'), 1.0), va=_num(self._result('trafo3w', i, 'va_internal_degree'), 0.0))
            rated = [_num(row[c], 0.0) for c in ('sn_hv_mva', 'sn_mv_mva', 'sn_lv_mva')]
            self.transformers.append(Row(name=name, ends=ends, parts=parts, on=on, rates=rated, rated=rated, star=star,
                                         kv=[_num(row[c], 0.0) for c in ('vn_hv_kv', 'vn_mv_kv', 'vn_lv_kv')], group=str(row.get('vector_group') or '')))
            self.count('three-winding transformers')

    def _impedances(self):
        for k, i, row in self.table('impedance'):
            self.branch(self.label(row, f'Impedance {i}'), self.at[row.from_bus], self.at[row.to_bus], self.pi('impedance', k), row.in_service, _num(row.sn_mva, 0.0))
            self.count('impedances')
        for _, i, row in self.table('tcsc'):
            x = self._result('tcsc', i, 'x_ohm')
            if x is not None:
                kv = self.at[row.from_bus].kv
                self.branch(self.label(row, f'TCSC {i}'), self.at[row.from_bus], self.at[row.to_bus], Row(r=0.0, x=x * SBASE / kv ** 2, y1=0j, y2=0j), row.in_service)
                self.note('TCSCs are reactances with their value of the load flow.')
                self.count('TCSCs')

    def _switches(self):
        for _, i, row in self.table('switch'):
            if row.et == 'b':
                z = _num(row.get('z_ohm'), 0.0) * SBASE / self.at[row.bus].kv ** 2
                self.branch(self.label(row, f'Switch {i}'), self.at[row.bus], self.at[row.element], Row(r=z, x=0.0, y1=0j, y2=0j), row.closed,
                            SQ3 * self.at[row.bus].kv * _num(row.get('in_ka'), 0.0), zero=not z)
                self.count('switches between busbars')

    # loads and sources; P and Q in MW and Mvar

    def load(self, name, bus, p, q, on, z=(0.0, 0.0), i=(0.0, 0.0)):
        """z and i: the parts of P and Q (as fractions) that go with the square of the voltage and with the voltage."""
        self.loads.append(Row(name=name, bus=self.at[bus], on=bool(on), p=p * (1 - z[0] - i[0]), q=q * (1 - z[1] - i[1]), ip=p * i[0], iq=q * i[1], zp=p * z[0], zq=q * z[1]))
        self.count('loads')

    def generator(self, name, bus, p, q, on, rated=0.0, voltage=None, limits=None, power=None, z=None):
        """voltage: the set point of a generator that holds it; without one, Q is fixed."""
        self.generators.append(Row(name=name, bus=bus if isinstance(bus, Row) else self.at[bus], on=bool(on), p=p, q=q, voltage=voltage, rated=rated if rated and rated > 0 else SBASE,
                                   qmin=limits[0] if limits else -NO_LIMIT if voltage else q, qmax=limits[1] if limits else NO_LIMIT if voltage else q,
                                   pmin=power[0] if power else min(p, 0.0), pmax=power[1] if power else max(p, rated or 0.0), z=z or (0.0, 1.0), cost=None))
        return self.generators[-1]

    def _loads(self):
        for _, i, row in self.table('load'):
            s = _num(row.get('scaling'), 1.0)
            part = [[_num(row.get(f'const_{k}_{pq}_percent', row.get(f'const_{k}_percent')), 0.0) / 100 for pq in 'pq'] for k in 'zi']
            self.load(self.label(row, f'Load {i}'), row.bus, float(row.p_mw) * s, float(row.q_mvar) * s, row.in_service, *part)
        for _, i, row in self.table('asymmetric_load'):
            s = _num(row.get('scaling'), 1.0)
            self.load(self.label(row, f'Load {i}'), row.bus, *(s * sum(_num(row[f'{pq}_{ph}_{u}'], 0.0) for ph in 'abc') for pq, u in (('p', 'mw'), ('q', 'mvar'))), row.in_service)
            self.note('Unbalanced loads and generators are balanced in the file, with their total power.')
        for _, i, row in self.table('motor'):
            p, q = self._result('motor', i, 'p_mw'), self._result('motor', i, 'q_mvar')
            self.load(self.label(row, f'Motor {i}'), row.bus, p or 0.0, q or 0.0, row.in_service)
            self.note('Motors are loads with the power of the load flow.')

    def _wards(self):
        for _, i, row in self.table('ward'):
            self._ward(row, self.label(row, f'Ward {i}'))
        for k, i, row in self.table('xward'):
            name = self.label(row, f'Extended ward {i}')
            self._ward(row, name)
            near = self.at[row.bus]
            inner = self.helper(f'{name} source', near.kv, float(row.vm_pu), _num(self._result('xward', i, 'va_internal_degree'), near.va))
            self.branch(name, near, inner, self.pi('xward', k), row.in_service)
            if row.in_service:
                self.generator(name, inner, 0.0, 0.0, True, voltage=float(row.vm_pu))
            self.note('Extended wards are a load, and a generator without active power behind their impedance.')

    def _ward(self, row, name):
        self.loads.append(Row(name=name, bus=self.at[row.bus], on=bool(row.in_service), p=float(row.ps_mw), q=float(row.qs_mvar), ip=0.0, iq=0.0, zp=float(row.pz_mw), zq=float(row.qz_mvar)))
        self.count('wards')

    def _shunts(self):
        for _, i, row in self.table('shunt'):
            bus, step = self.at[row.bus], _num(row.get('step'), 1.0)
            ratio = (bus.kv / _num(row.get('vn_kv'), bus.kv)) ** 2 if _num(row.get('vn_kv'), 0.0) > 0 else 1.0
            g, b = float(row.p_mw) * step * ratio, -float(row.q_mvar) * step * ratio
            p, q = self._result('shunt', i, 'p_mw'), self._result('shunt', i, 'q_mvar')
            if row.in_service and bus.alive and p is not None and q is not None:     # also with a table of steps
                g, b = p / bus.vm ** 2, -q / bus.vm ** 2
            self.shunts.append(Row(name=self.label(row, f'Shunt {i}'), bus=bus, on=bool(row.in_service), g=g, b=b))
            self.count('shunts')

    def _grids(self):
        for _, i, row in self.table('ext_grid'):
            p, q = self._result('ext_grid', i, 'p_mw'), self._result('ext_grid', i, 'q_mvar')
            power, rx = _num(row.get('s_sc_max_mva'), 0.0), _num(row.get('rx_max'), 0.1)
            x = 1 / math.sqrt(1 + rx * rx)
            limits = [_num(row.get(c), d) for c, d in (('min_p_mw', -NO_LIMIT), ('max_p_mw', NO_LIMIT))]
            g = self.generator(self.label(row, f'External grid {i}'), row.bus, p or 0.0, q or 0.0, row.in_service, power if 0 < power < 1e6 else 0.0, float(row.vm_pu), None, limits, (rx * x, x))
            g.cost = self._cost('ext_grid', i)
            if row.in_service:
                self.at[row.bus].type = 3
            self.count('external grids')

    def _machines(self):
        beyond = []
        for _, i, row in self.table('gen'):
            name, p, q = self.label(row, f'Generator {i}'), self._result('gen', i, 'p_mw'), self._result('gen', i, 'q_mvar')
            low, high = _num(row.get('min_q_mvar'), -NO_LIMIT), _num(row.get('max_q_mvar'), NO_LIMIT)
            x = _num(row.get('xdss_pu'), 0.0)
            g = self.generator(name, row.bus, float(row.p_mw) * _num(row.get('scaling'), 1.0) if p is None else p, q or 0.0, row.in_service, _num(row.get('sn_mva'), 0.0), float(row.vm_pu),
                               (max(low, -NO_LIMIT), min(high, NO_LIMIT)) if low <= high else None, self._power(row), (0.0, x) if 0 < x < 10 else None)
            g.cost = self._cost('gen', i)
            if row.in_service and row.get('slack') in (True, np.True_):
                self.at[row.bus].type = 3
            if row.in_service and q is not None and low <= high and not low - 1e-3 <= q <= high + 1e-3:
                beyond.append(name)
            self.count('generators')
        if beyond:
            self.note(f'Beyond their reactive power limits in Electrisim: {", ".join(beyond[:6])}{" and more" if len(beyond) > 6 else ""}. A program that keeps the limits gets other voltages.')
        for table, sign, word in (('sgen', 1.0, 'static generators'), ('storage', -1.0, 'batteries')):
            for _, i, row in self.table(table):
                s = _num(row.get('scaling'), 1.0)
                p, q = ((float(row[c]) * s if self._result(table, i, c) is None else self._result(table, i, c)) * sign for c in ('p_mw', 'q_mvar'))
                g = self.generator(self.label(row, f'{word[:-1]} {i}'.capitalize()), row.bus, p, q, row.in_service, _num(row.get('sn_mva'), 0.0), None, None, self._power(row) if sign > 0 else None)
                g.cost = self._cost(table, i) if sign > 0 else None
                self.count(word)
        for _, i, row in self.table('asymmetric_sgen'):
            s = _num(row.get('scaling'), 1.0)
            p, q = (s * sum(_num(row[f'{pq}_{ph}_{u}'], 0.0) for ph in 'abc') for pq, u in (('p', 'mw'), ('q', 'mvar')))
            self.generator(self.label(row, f'Static generator {i}'), row.bus, p, q, row.in_service, _num(row.get('sn_mva'), 0.0))
            self.note('Unbalanced loads and generators are balanced in the file, with their total power.')
            self.count('static generators')

    @staticmethod
    def _power(row):
        low, high = _num(row.get('min_p_mw'), math.nan), _num(row.get('max_p_mw'), math.nan)
        return (low, high) if math.isfinite(low) and math.isfinite(high) and low <= high else None

    def _cost(self, table, i):
        t = self.net.poly_cost if 'poly_cost' in self.net else ()
        if not len(t):
            return None
        t = t[(t.et == table) & (t.element == i)]
        return tuple(_num(t.iloc[0][c], 0.0) for c in ('cp2_eur_per_mw2', 'cp1_eur_per_mw', 'cp0_eur')) if len(t) else None

    def _compensators(self):
        for table in ('ssc', 'svc'):
            for _, i, row in self.table(table):
                q = self._result(table, i, 'q_mvar')
                self.generator(self.label(row, f'{table.upper()} {i}'), row.bus, 0.0, -(q or 0.0), row.in_service)
                self.note('STATCOMs and SVCs are generators with the reactive power of the load flow.')
                self.count('STATCOMs and SVCs')

    def _links(self):
        """AC sides of DC links, with the power of the load flow."""
        for _, i, row in self.table('dcline'):
            name = self.label(row, f'DC line {i}')
            for side in ('from', 'to'):
                p, q = self._result('dcline', i, f'p_{side}_mw'), self._result('dcline', i, f'q_{side}_mvar')
                limits = [_num(row.get(f'{k}_q_{side}_mvar'), d) for k, d in (('min', -NO_LIMIT), ('max', NO_LIMIT))]
                self.generator(f'{name} {side}', row[f'{side}_bus'], -(p or 0.0), -(q or 0.0), row.in_service, 0.0, _num(row.get(f'vm_{side}_pu'), 1.0), limits if limits[0] <= limits[1] else None)
            self.note('DC lines are a generator at each end, with the power of the load flow.')
            self.count('DC lines')
        for table in ('vsc', 'b2b_vsc'):
            for _, i, row in self.table(table):
                p, q = self._result(table, i, 'p_mw'), self._result(table, i, 'q_mvar')
                if p is None and q is None:
                    continue
                self.generator(self.label(row, f'Converter {i}'), row.bus, -(p or 0.0), -(q or 0.0), row.in_service)
                self.note('Converters of DC networks are generators with the power of the load flow; the DC network is not in the file.')
                self.count('converters')

    def _types(self):
        for g in self.generators:
            if g.on and g.voltage and g.bus.type == 1:
                g.bus.type = 2
        for b in self.buses:
            if not b.alive:
                b.type = 4
        costs = [g for g in self.generators if g.cost]
        if costs:
            for g in self.generators:
                g.cost = g.cost or (0.0, 0.0, 0.0)

    def _loose_ends(self):
        """The voltage behind an open switch: what the shunts at the end leave of the voltage at the other end."""
        def leave(i, j, p, tap=1.0, shift=0.0):
            t, y = tap * np.exp(1j * math.radians(shift)), 1 / complex(p.r, p.x)
            at = lambda b: b.vm * np.exp(1j * math.radians(b.va))                                                         # noqa: E731
            if j.get('open'):
                end, v = j, y / t * at(i) / (y + p.y2)
            elif i.get('open'):
                end, v = i, y / np.conj(t) * at(j) * tap ** 2 / (y + p.y1)
            else:
                return
            end.vm, end.va = float(abs(v)), float(math.degrees(np.angle(v)))

        for b in self.branches:
            if not b.zero:
                leave(b.i, b.j, b)
        for t in self.transformers:
            if len(t.ends) == 2:
                leave(*t.ends, t.parts[0], t.parts[0].tap, t.parts[0].shift)
            else:
                for k, (e, p) in enumerate(zip(t.ends, t.parts)):
                    leave(*((e, t.star) if k == 0 else (t.star, e)), p, p.tap, p.shift)

    # the check

    def residual(self):
        """[(MVA missing, busbar)]: what the model lacks at the voltages of the load flow, largest first."""
        index = {id(b): k for k, b in enumerate(self.buses)}
        v = np.array([b.vm * np.exp(1j * math.radians(b.va)) if b.alive else 0.0 for b in self.buses])
        s = np.zeros(len(v), dtype=complex)
        merged = list(range(len(v)))

        def top(k):
            while merged[k] != k:
                k = merged[k]
            return k

        def flow(i, j, r, x, y1, y2, tap=1.0, shift=0.0):
            y, t = 1 / complex(r, x), tap * np.exp(1j * math.radians(shift))
            s[i] -= v[i] * np.conj((y + y1) / tap ** 2 * v[i] - y / np.conj(t) * v[j])
            s[j] -= v[j] * np.conj((y + y2) * v[j] - y / t * v[i])

        for b in self.branches:
            i, j = index[id(b.i)], index[id(b.j)]
            if not b.on or not (b.i.alive and b.j.alive):
                continue
            if b.zero:
                merged[top(i)] = top(j)
            else:
                flow(i, j, b.r, b.x, b.y1, b.y2)
        for t in self.transformers:
            if not t.on or not all(e.alive for e in t.ends):
                continue
            if len(t.ends) == 2:
                p = t.parts[0]
                flow(index[id(t.ends[0])], index[id(t.ends[1])], p.r, p.x, p.y1, p.y2, p.tap, p.shift)
            else:
                star = len(v)
                v, s = np.append(v, t.star.vm * np.exp(1j * math.radians(t.star.va))), np.append(s, 0j)
                merged.append(star)
                for side, (e, p) in enumerate(zip(t.ends, t.parts)):
                    a, b = (index[id(e)], star) if side == 0 else (star, index[id(e)])
                    flow(a, b, p.r, p.x, p.y1, p.y2, p.tap, p.shift)
        s *= SBASE
        for x in self.loads:
            if x.on and x.bus.alive:
                m = x.bus.vm
                s[index[id(x.bus)]] -= complex(x.p + x.ip * m + x.zp * m * m, x.q + x.iq * m + x.zq * m * m)
        for x in self.shunts:
            if x.on and x.bus.alive:
                s[index[id(x.bus)]] -= x.bus.vm ** 2 * complex(x.g, -x.b)
        for x in self.generators:
            if x.on and x.bus.alive:
                s[index[id(x.bus)]] += complex(x.p, x.q)
        total = {}
        for k in range(len(self.buses)):
            if self.buses[k].alive:
                total[top(k)] = total.get(top(k), 0j) + s[k]
        helpers = {k for k, b in enumerate(self.buses) if b not in self.at.values()}
        return sorted(((abs(value), self.buses[k].name) for k, value in total.items() if k not in helpers), reverse=True)


# PSS/E

def _raw_number(value):
    text = f'{float(value):.9g}'
    return text if any(c in text for c in '.en') else text + '.0'


def raw(model, title, frequency):
    """The case as text of a RAW file, version 33. Names of lines and machines are comments: this version has no field for them."""
    n = _raw_number
    quoted = lambda text, width: "'" + plain(str(text)).replace("'", ' ').replace('/', '-')[:width].ljust(width) + "'"  # noqa: E731
    comment = lambda text: f' / {plain(str(text)).replace(chr(39), " ")}' if text else ''                                 # noqa: E731
    lines = [f'0, {n(SBASE)}, 33, 0, 1, {n(frequency)} / Electrisim', plain(title)[:60], 'Exported from Electrisim, https://electrisim.com']

    short = {}
    used = set()
    for b in model.buses:                       # 12 characters, different for every busbar
        name = plain(b.name).replace("'", ' ')[:12].strip() or str(b.number)
        if name.lower() in used:
            tail = f'~{b.number}'
            name = name[:12 - len(tail)] + tail
        used.add(name.lower())
        short[b.number] = name

    identifiers = {}

    def circuit(kind, *ends):
        """A different two-character identifier for every element between the same busbars."""
        key = (kind, *sorted(ends))
        k = identifiers[key] = identifiers.get(key, 0) + 1
        digits = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        return quoted(str(k) if k < 10 else digits[k // 36] + digits[k % 36] if k >= 36 else digits[k], 2)

    # PSS/E has the no-load admittance of a transformer at its first winding. That is right for iron, half of which the load
    # flow has at the other side, but not for the charging of a line in a "transformer", as in some test systems.
    far = [(t, t.parts[0].y2) for t in model.transformers if len(t.ends) == 2
           and (t.parts[0].y2.imag > 1e-6 or abs(t.parts[0].y2 * complex(t.parts[0].r, t.parts[0].x)) > 5e-5)]
    elsewhere = {id(t) for t, _ in far}

    for b in model.buses:
        lines.append(f'{b.number}, {quoted(short[b.number], 12)}, {n(b.kv)}, {b.type}, 1, 1, 1, {n(b.vm)}, {n(b.va)}, {n(b.high)}, {n(b.low)}, {n(b.high)}, {n(b.low)}{comment(b.name if plain(b.name) != short[b.number] else "")}')
    lines.append('0 / END OF BUS DATA, BEGIN LOAD DATA')
    for x in model.loads:
        k = x.bus.number
        lines.append(f'{k}, {circuit("load", k)}, {int(x.on)}, 1, 1, {n(x.p)}, {n(x.q)}, {n(x.ip)}, {n(x.iq)}, {n(x.zp)}, {n(-x.zq)}, 1, 1, 0{comment(x.name)}')
    lines.append('0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA')
    for x in model.shunts + [Row(name=f'{t.name} second side', bus=t.ends[1], on=t.on, g=y.real * SBASE, b=y.imag * SBASE) for t, y in far]:
        k = x.bus.number
        lines.append(f'{k}, {circuit("shunt", k)}, {int(x.on)}, {n(x.g)}, {n(x.b)}{comment(x.name)}')
    lines.append('0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA')
    for g in model.generators:
        k = g.bus.number
        lines.append(f'{k}, {circuit("machine", k)}, {n(g.p)}, {n(g.q)}, {n(g.qmax)}, {n(g.qmin)}, {n(g.voltage or g.bus.vm)}, 0, {n(g.rated)}, {n(g.z[0])}, {n(g.z[1])}, 0.0, 0.0, 1.0, '
                     f'{int(g.on)}, 100.0, {n(g.pmax)}, {n(g.pmin)}, 1, 1.0{comment(g.name)}')
    lines.append('0 / END OF GENERATOR DATA, BEGIN BRANCH DATA')
    for b in model.branches:
        i, j = b.i.number, b.j.number
        r, x = (0.0, 1e-4) if b.zero else (b.r, b.x)                    # up to 0.0001 PSS/E joins the busbars
        charging = 2 * min(b.y1.imag, b.y2.imag, key=abs) if b.y1.imag * b.y2.imag > 0 else 0.0
        ends = (b.y1.real, b.y1.imag - charging / 2, b.y2.real, b.y2.imag - charging / 2)
        rate = n(b.rate)
        lines.append(f'{i}, {j}, {circuit("branch", i, j)}, {n(r)}, {n(x)}, {n(charging)}, {rate}, {rate}, {rate}, {", ".join(n(e) for e in ends)}, {int(b.on)}, 1, {n(b.length)}, 1, 1.0{comment(b.name)}')
    lines.append('0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA')
    for t in model.transformers:
        ends = [e.number for e in t.ends]
        mark = f'{ends[0]}, {ends[1]}, {ends[2] if len(ends) == 3 else 0}, {circuit("branch", *ends[:2]) if len(ends) == 2 else circuit("three", *ends)}'
        # the shunts of both ends of the load flow's branch are the magnetising admittance, at the first winding
        iron = sum((p.y1 / (p.tap ** 2 if k == 0 else 1.0) + (0 if id(t) in elsewhere else p.y2) for k, p in enumerate(t.parts)), 0j)
        head = f'{mark}, 1, 1, 1, {n(iron.real)}, {n(iron.imag)}, 2, {quoted(t.name, 12)}, {int(t.on)}, 1, 1.0, 0, 1.0, 0, 1.0, 0, 1.0, {quoted(t.group, 12)}{comment(t.name if len(plain(t.name)) > 12 else "")}'
        winding = lambda ratio, kv, angle, rate: f'{n(ratio)}, {n(kv)}, {n(angle)}, {n(rate)}, {n(rate)}, {n(rate)}, 0, 0, 1.1, 0.9, 1.1, 0.9, 33, 0, 0.0, 0.0, 0.0'  # noqa: E731
        lines.append(head)
        if len(ends) == 2:
            p = t.parts[0]
            lines += [f'{n(p.r)}, {n(p.x)}, {n(t.rated[0] or SBASE)}', winding(p.tap, t.kv[0], p.shift, t.rates[0]), f'1.0, {n(t.kv[1])}']
            continue
        # The load flow has the ratios of the second and third winding at the star point; PSS/E has them at the busbars
        star = [(complex(p.r, p.x) * (p.tap ** 2 if k else 1.0), 1 / p.tap if k else p.tap, -p.shift if k else p.shift) for k, p in enumerate(t.parts)]
        pairs = [star[a][0] + star[b][0] for a, b in ((0, 1), (1, 2), (2, 0))]
        rated = [min(t.rated[a], t.rated[b]) or SBASE for a, b in ((0, 1), (1, 2), (2, 0))]
        lines.append(', '.join(f'{n(z.real)}, {n(z.imag)}, {n(s)}' for z, s in zip(pairs, rated)) + f', {n(t.star.vm)}, {n(t.star.va)}')
        lines += [winding(ratio, kv, angle, rate) for (_, ratio, angle), kv, rate in zip(star, t.kv, t.rates)]
    lines.append('0 / END OF TRANSFORMER DATA, BEGIN AREA DATA')
    sections = ('AREA', 'TWO-TERMINAL DC', 'VSC DC LINE', 'IMPEDANCE CORRECTION', 'MULTI-TERMINAL DC', 'MULTI-SECTION LINE', 'ZONE', 'INTER-AREA TRANSFER', 'OWNER', 'FACTS DEVICE',
                'SWITCHED SHUNT', 'GNE', 'INDUCTION MACHINE')
    lines += [f'0 / END OF {a} DATA, BEGIN {b} DATA' for a, b in zip(sections, sections[1:])] + [f'0 / END OF {sections[-1]} DATA', 'Q']
    return '\r\n'.join(lines) + '\r\n'


# MATPOWER

def matpower(model, title):
    """The case as text of a MATPOWER case file, version 2."""
    n = lambda value: f'{float(value):.12g}'                                                                              # noqa: E731
    buses = [Row(b, pd=0.0, qd=0.0, gs=0.0, bs=0.0, area=1) for b in model.buses]
    at = {b.number: b for b in buses}
    current = False
    for x in model.loads:
        if x.on:
            b, m = at[x.bus.number], x.bus.vm
            b.pd, b.qd, b.gs, b.bs = b.pd + x.p + x.ip * m, b.qd + x.q + x.iq * m, b.gs + x.zp, b.bs - x.zq
            current = current or bool(x.ip or x.iq)
    if current:
        model.note('MATPOWER has no constant-current loads: they have the power of the load flow.')
    for x in model.shunts:
        if x.on:
            at[x.bus.number].gs += x.g
            at[x.bus.number].bs += x.b
    rows = []

    def branch(name, i, j, r, x, y1, y2, rate, on, tap=0.0, shift=0.0):
        """y1 and y2 are the shunts at the ends; a branch of MATPOWER has only a susceptance, equal at both. The rest goes to the busbars."""
        charging = 2 * min(y1.imag, y2.imag, key=abs) if y1.imag * y2.imag > 0 else 0.0
        if on:
            for bus, y, ratio in ((i, y1 - 0.5j * charging, tap or 1.0), (j, y2 - 0.5j * charging, 1.0)):
                bus.gs += y.real * SBASE / ratio ** 2
                bus.bs += y.imag * SBASE / ratio ** 2
        rows.append((i.number, j.number, r, x, charging, rate, tap, shift, on, name))

    for b in model.branches:
        r, x = (0.0, 1e-6) if b.zero else (b.r, b.x)
        branch(b.name, at[b.i.number], at[b.j.number], r, x, b.y1, b.y2, b.rate, b.on)
    for t in model.transformers:
        if len(t.ends) == 2:
            p = t.parts[0]
            branch(t.name, at[t.ends[0].number], at[t.ends[1].number], p.r, p.x, p.y1, p.y2, t.rates[0], t.on, p.tap, p.shift)
            continue
        star = Row(number=max(at) + 1, name=f'{t.name} star', kv=t.ends[0].kv, vm=t.star.vm if t.on else 1.0, va=t.star.va if t.on else 0.0, type=1 if t.on else 4, high=1.1, low=0.9,
                   pd=0.0, qd=0.0, gs=0.0, bs=0.0, area=1)
        buses.append(star)
        at[star.number] = star
        for k, (e, p, side) in enumerate(zip(t.ends, t.parts, ('HV', 'MV', 'LV'))):
            a, b = (at[e.number], star) if k == 0 else (star, at[e.number])
            branch(f'{t.name} {side}', a, b, p.r, p.x, p.y1, p.y2, t.rates[k], t.on, p.tap, p.shift)
        model.note('Three-winding transformers are three branches to a star point in the file.')

    word = re.sub(r'\W+', '_', plain(title)).strip('_') or 'electrisim'
    word = word if word[0].isalpha() else f'case_{word}'
    text = lambda t: ' '.join(plain(str(t)).split())                                                                      # noqa: E731
    out = [f'function mpc = {word}', f'%{word.upper()}  Exported from Electrisim, https://electrisim.com', '', "mpc.version = '2';", f'mpc.baseMVA = {n(SBASE)};', '',
           '%	bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin', 'mpc.bus = [']
    out += ['	' + '	'.join([str(b.number), str(b.type), *map(n, (b.pd, b.qd, b.gs, b.bs)), '1', n(b.vm), n(b.va), n(b.kv), '1', n(b.high), n(b.low)]) + ';' for b in buses]
    out += ['];', '', '%	bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin', 'mpc.gen = [']
    out += ['	' + '	'.join([str(g.bus.number), *map(n, (g.p, g.q, g.qmax, g.qmin, g.voltage or g.bus.vm, g.rated)), str(int(g.on)), n(g.pmax), n(g.pmin)] + ['0'] * 11) + f';	% {text(g.name)}'
            for g in model.generators]
    out += ['];', '', '%	fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status	angmin	angmax', 'mpc.branch = [']
    out += ['	' + '	'.join([str(i), str(j), n(r), n(x), n(b), n(rate), n(rate), n(rate), n(tap), n(shift), str(int(on)), '-360', '360']) + f';	% {text(name)}'
            for i, j, r, x, b, rate, tap, shift, on, name in rows]
    out += ['];', '']
    if not rows:
        out[-3:] = ['mpc.branch = zeros(0, 13);', '']
    if any(g.cost for g in model.generators):
        out += ['%	2	startup	shutdown	n	c2	c1	c0', 'mpc.gencost = [', *('	2	0	0	3	' + '	'.join(map(n, g.cost)) + ';' for g in model.generators), '];', '']
    out += ['mpc.bus_name = {', *("	'" + text(b.name).replace("'", "''") + "';" for b in buses), '};', '']
    return '\n'.join(out)


# the study

FORMATS = {'psse': ('raw', raw), 'matpower': ('m', matpower)}


def export(params, in_data):
    """params: {typ, format: 'psse' or 'matpower', frequency, project}; in_data: the elements of the diagram."""
    from powerfactory_export import comparison
    kind = str(params.get('format') or 'psse')
    if kind not in FORMATS:
        raise ValueError('This export format is not known.')
    elements = {k: v for k, v in in_data.items() if isinstance(v, dict) and v is not params and v.get('typ') and k != 'network_export_params'}
    if not any(str(v['typ']).startswith('Bus') for v in elements.values()):
        raise ValueError('The diagram has no busbars, so there is nothing to export.')
    frequency = _num(params.get('frequency'), 50.0) or 50.0
    net, buses = build_network(elements, frequency)
    if not solve(net, elements, buses):
        raise ValueError('The load flow of this network has no solution, and the file is made from it. Run a Load Flow to see what is missing.')
    names = {str(v.get('name')): v.get('userFriendlyName') for v in elements.values() if v.get('userFriendlyName')}
    model = Model(net, names)
    project = plain(params.get('project') or '') or 'Electrisim'
    extension, write = FORMATS[kind]
    text = write(model, project, frequency) if kind == 'psse' else write(model, project)

    lacking = [(s, name) for s, name in model.residual() if s > 0.01]
    if lacking:
        model.notes.insert(0, 'The load flow has power at these busbars that the file does not have: ' + ', '.join(f'{name} ({s:.2f} MVA)' for s, name in lacking[:6]) + '.')
    model.notes[:0] = [str(w) for w in getattr(net, 'warnings', None) or [] if 'reference (slack)' in str(w)][:1]
    _left_out(model, elements)
    model.note('Tap positions and shunt steps are fixed at those of the load flow; controllers are not in the file.')
    if kind == 'psse':
        model.note('RAW files of version 33 have no names for lines, loads and machines; they are comments at the end of each record.')
    model.note('Zero-sequence and short-circuit data of lines and transformers, line types, time series and the diagram are not in the file.')
    label = {('bus', int(i)): f'{b.number} {b.name}' for i, b in model.at.items()}
    label.update({(t, int(i)): model.label(row, i) for t in ('line', 'trafo') for _, i, row in model.table(t)})
    check, table = comparison(net, label)
    stem = re.sub(r'[^A-Za-z0-9_-]+', '-', project).strip('-').lower() or 'electrisim'
    if kind == 'matpower':                          # the name of the file is the name of the function
        stem = re.search(r'function mpc = (\w+)', text).group(1)
    return {'text': text, 'extension': extension, 'check': check, 'check_csv': table, 'counts': model.counts, 'notes': model.notes, 'file_name': stem[:60]}
