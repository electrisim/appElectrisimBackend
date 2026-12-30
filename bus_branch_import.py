# -*- coding: utf-8 -*-
"""From a bus-branch network in per unit to pandapower: the common part of the PSS/E and MATPOWER imports.

The tables have the field names of PSS/E's RAWX format (acline.rpu, transformer.windv1, ...); matpower_import.py fills the
same fields. Every element is converted so that the power flow equations stay the same:

* a branch between busbars of one voltage is a line, any other (or one with negative values) an impedance element;
* the short-circuit voltage of a transformer is its impedance in per unit times its rating, its winding voltages are the
  taps times the busbar voltages; the magnetising admittance becomes no-load losses and current;
* the ends of a DC link become the power they exchange with the AC network.
"""
import math

import pandapower as pp

from import_common import Builder

SQ3 = math.sqrt(3.0)
NO_RATING = 99999.0
_UNSUPPORTED = {'gne': 'user-written network elements (GNE)', 'ntermdc': 'multi-terminal DC links'}


class Row(dict):
    """One record; numbers and texts with defaults."""

    def num(self, key, default=0.0):
        value = self.get(key)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else default

    def int(self, key, default=0):
        return int(self.num(key, default))

    def text(self, key):
        value = self.get(key)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return '' if value is None else str(value).strip()

    def on(self, key='stat'):
        return self.int(key, 1) != 0


class BusBranch(Builder):
    def __init__(self, program, name, f_hz, sbase, tables):
        super().__init__(program, name, f_hz)
        self.tables, self.s, self.f = tables, sbase, f_hz
        self.bus, self.kv, self.vm, self.label, self.kind = {}, {}, {}, {}, {}
        self.regions = None                         # names of the areas and zones, see region()
        self.set_at = {}                            # voltage set point of a busbar: machines at one busbar share it

    def of(self, table):
        return self.tables.get(table, [])

    def at(self, number):
        """Row of a busbar, or None when the file does not have it."""
        return self.bus.get(abs(int(number)))

    def ends(self, row, *keys):
        found = [self.at(row.num(k)) for k in keys]
        if any(f is None for f in found):
            self.list('Elements at busbars that the file does not have are left out: {names}.', '-'.join(str(row.int(k)) for k in keys))
            return None
        return found

    def between(self, row, *keys):
        """A name for a branch: its own, or those of its busbars with the circuit number."""
        if row.text('name'):
            return row.text('name')
        circuit = row.text('ckt')
        return ' - '.join(self.label[abs(row.int(k))] for k in keys) + (f' #{circuit}' if circuit not in ('', '1') else '')

    def beside(self, word, row, key, number='ibus'):
        """A name for what hangs on a busbar."""
        ident = row.text(key)
        return row.text('name') or f'{word} {self.label[abs(row.int(number))]}' + (f' #{ident}' if ident not in ('', '1') else '')

    def region(self, table, index, row, number):
        """Area and zone of a load or machine, for studies that give every area its own hourly load (site_hourly.py)."""
        if self.regions is None:
            self.regions = {'area': {a.int('iarea'): a.text('arname') for a in self.of('area')}, 'zone': {z.int('izone'): z.text('zoname') for z in self.of('zone')}}
            self.bus_rows = {b.int('ibus'): b for b in self.of('bus')}
        bus = self.bus_rows.get(abs(int(number)), {})
        found = {}
        for key in ('area', 'zone'):
            n = row.int(key) or (bus.int(key) if bus else 0)
            if n and len(self.regions[key]) > 1:        # one area for everything says nothing
                found[key] = self.regions[key].get(n) or str(n)
        if found:
            self.attribute(table, index, **found)

    # ---- busbars

    def buses(self):
        rows = self.of('bus')
        count, unknown = {}, 0
        for b in rows:
            count[b.text('name')] = count.get(b.text('name'), 0) + 1
        for b in rows:
            self.short('bus')
            number, name, kv = b.int('ibus'), b.text('name'), b.num('baskv')
            if not name:
                name = f'Bus {number}'
            elif count[name] > 1:
                name = f'{name} ({number})'
            if kv <= 0:
                kv, unknown = 1.0, unknown + 1
            geo = b.get('geo')
            index = pp.create_bus(self.net, vn_kv=kv, name=self.unique('bus', name), in_service=b.int('ide', 1) != 4, geodata=geo,
                                  min_vm_pu=b.num('nvlo') or float('nan'), max_vm_pu=b.num('nvhi') or float('nan'))
            self.bus[number], self.kv[number], self.kind[number] = index, kv, b.int('ide', 1)
            self.label[number], self.vm[number] = self.net.bus.at[index, 'name'], b.num('vm', 1.0)
        if unknown:
            self.note(f'Busbars without nominal voltage have 1 kV ({unknown}); currents in kA and ohmic values follow from it. Enter the voltages if you need them.')

    def stored_results(self):
        """The voltages in the file, unless they are only the start values of a calculation."""
        rows = [b for b in self.of('bus') if b.int('ide', 1) != 4 and b.num('vm') > 0]
        if not any(b.num('va') for b in rows) or all(b.num('vm') == 1.0 for b in rows):
            return {}
        return {self.bus[b.int('ibus')]: (b.num('vm'), b.num('va')) for b in rows}

    # ---- branches

    def switch(self, a, b, closed, name):
        pp.create_switch(self.net, a, b, et='b', closed=bool(closed), type='CB', name=self.unique('switch', name))

    def admittance(self, bus, g, b, name, on=True):
        """A shunt with g + jb in per unit of the system."""
        if g or b:
            pp.create_shunt(self.net, bus, p_mw=g * self.s, q_mvar=-b * self.s, vn_kv=float(self.net.bus.vn_kv.at[bus]), name=self.unique('shunt', name), in_service=on)

    def switching_devices(self):
        for d in self.of('sysswd'):
            ends = self.ends(d, 'ibus', 'jbus')
            if ends and ends[0] != ends[1]:
                self.switch(*ends, d.int('stat', 1) == 1, self.between(d, 'ibus', 'jbus'))

    def lines(self):
        least = self.zero_impedance
        for l in self.of('acline'):
            self.short('line', 'shunt')
            ends = self.ends(l, 'ibus', 'jbus')
            if not ends or ends[0] == ends[1]:
                continue
            i, j = abs(l.int('ibus')), abs(l.int('jbus'))
            kv, name, on = self.kv[i], self.between(l, 'ibus', 'jbus'), l.on()
            r, x, b = l.num('rpu'), l.num('xpu'), l.num('bpu')
            same = abs(kv - self.kv[j]) < 0.02 * kv
            if not r and abs(x) <= least and same:
                self.switch(*ends, on, name)
                self.list('Lines without impedance are switches: {names}.', name)
                self.admittance(ends[0], 0.0, b, f'{name} charging', on)
                continue
            if not r and not x:
                x = 1e-4
            own = [(l.num('gi'), l.num('bi')), (l.num('gj'), l.num('bj'))]
            rate = l.num('rate1')
            if not same or x <= 0 or r < 0:
                pp.create_impedance(self.net, *ends, rft_pu=r, xft_pu=x, sn_mva=self.s, gf_pu=own[0][0], bf_pu=b / 2 + own[0][1], gt_pu=own[1][0], bt_pu=b / 2 + own[1][1],
                                    name=self.unique('impedance', name), in_service=on)
                self.list('Branches between busbars of different voltage, or with a negative impedance, are impedance elements: {names}.', name)
                continue
            z, length = kv * kv / self.s, l.num('len') if l.num('len') > 0 else 1.0
            surge = math.sqrt(x / b) * z if b > 0 else 400.0
            pp.create_line_from_parameters(
                self.net, *ends, length_km=length, r_ohm_per_km=r * z / length, x_ohm_per_km=x * z / length, c_nf_per_km=b / z / (2 * math.pi * self.f) * 1e9 / length,
                max_i_ka=rate / (SQ3 * kv) if 0 < rate < 9999 else NO_RATING, name=self.unique('line', name), in_service=on, type='cs' if surge < 100 else 'ol',
                r0_ohm_per_km=3 * r * z / length, x0_ohm_per_km=3 * x * z / length, c0_nf_per_km=b / z / (2 * math.pi * self.f) * 1e9 / length,
                **({'max_loading_percent': 100.0} if 0 < rate < 9999 else {}))
            for end, (g_end, b_end) in enumerate(own):
                self.admittance(ends[end], g_end, b_end, f'{name} shunt {"ij"[end]}', on)
            if not 0 < rate < 9999:
                self.list('Lines without a rating; their loading is shown as 0 %: {names}.', name)

    # ---- transformers

    def _tap(self, t, n, kv):
        """Voltage of winding n as a multiple of the busbar voltage, from the value in the unit of CW."""
        def multiple(value):
            if t.int('cw', 1) == 2:
                return value / kv
            return value * (t.num(f'nomv{n}') or kv) / kv if t.int('cw', 1) == 3 else value
        return multiple

    def _pair(self, t, pair, kv):
        """Impedance between two windings in per unit of the system and the busbar voltages."""
        first = pair[0]
        r, x, s = t.num(f'r{pair}'), t.num(f'x{pair}'), t.num(f'sbase{pair}') or self.s
        code = t.int('cz', 1)
        if code == 1:
            return complex(r, x)
        if code == 3:                               # losses in W and |Z|
            r = r / (s * 1e6)
            x = math.sqrt(max(x * x - r * r, 0.0))
        nominal = t.num(f'nomv{first}') or kv[first]
        return complex(r, x) * self.s / s * (nominal / kv[first]) ** 2

    def _correction(self, t, n):
        """The factor of the impedance correction table for the present tap or angle."""
        table = self.corrections.get(t.int(f'tab{n}'))
        if not table:
            return 1.0
        where = t.num(f'ang{n}') if any(abs(p[0]) > 3 for p in table) else t.num(f'windv{n}', 1.0)
        if where <= table[0][0]:
            return table[0][1]
        for (a, fa), (b, fb) in zip(table, table[1:]):
            if where <= b:
                return fa + (fb - fa) * (where - a) / (b - a) if b > a else fb
        return table[-1][1]

    def _magnetising(self, t, kv):
        """g + jb in per unit of the system, at winding 1."""
        m1, m2, s = t.num('mag1'), t.num('mag2'), t.num('sbase1_2') or self.s
        if t.int('cm', 1) == 1:
            return complex(m1, m2)
        g, y = m1 / (self.s * 1e6), abs(m2) * s / self.s * (kv / (t.num('nomv1') or kv)) ** 2
        return complex(g, -math.sqrt(max(y * y - g * g, 0.0)))

    def _changer(self, t, n, kv):
        """(t of the winding, columns of the tap changer) of winding n; the voltages stay exact."""
        multiple = self._tap(t, n, kv)
        ratio, code = multiple(t.num(f'windv{n}', kv if t.int('cw', 1) == 2 else 1.0) or (kv if t.int('cw', 1) == 2 else 1.0)), abs(t.int(f'cod{n}'))
        high, low, count = t.num(f'rma{n}'), t.num(f'rmi{n}'), t.int(f'ntp{n}', 33)
        if code not in (1, 2) or count < 2 or high <= low:
            if abs(ratio - 1.0) < 1e-9:
                return ratio, {}
            # a fixed ratio is one step of a tap: the rated voltage stays that of the busbar
            return 1.0, {'tap_neutral': 0, 'tap_pos': 1, 'tap_min': 0, 'tap_max': 1, 'tap_step_percent': (ratio - 1.0) * 100.0, 'tap_step_degree': 0.0, 'tap_changer_type': 'Ratio'}
        high, low = multiple(high), multiple(low)
        step = (high - low) / (count - 1)
        position = round((ratio - 1.0) / step)
        # the present ratio is exact: through the size of the steps, or, less than half a step from the middle, through the rated voltage
        base, size = (1.0, (ratio - 1.0) / position) if position else (ratio, step)
        return base, {'tap_neutral': 0, 'tap_pos': position, 'tap_min': min(round((low - 1.0) / step), position), 'tap_max': max(round((high - 1.0) / step), position),
                      'tap_step_percent': size * 100.0, 'tap_step_degree': 0.0, 'tap_changer_type': 'Ratio'}

    @staticmethod
    def _rating(row, *keys):
        return next((row.num(k) for k in keys if 0 < row.num(k) < 9999), 0.0)

    def transformers(self):
        self.corrections = {}
        for c in self.of('impcor'):
            self.corrections.setdefault(c.int('itable'), []).append((c.num('tap'), c.num('refact', 1.0)))
        for t in self.of('transformer'):
            self.short('trafo', 'shunt')
            if t.int('kbus'):
                self._three_windings(t)
            else:
                self._two_windings(t)

    def _two_windings(self, t):
        ends = self.ends(t, 'ibus', 'jbus')
        if not ends or ends[0] == ends[1]:
            return
        i, j = abs(t.int('ibus')), abs(t.int('jbus'))
        name, on, kv = self.between(t, 'ibus', 'jbus'), t.on(), {'1': self.kv[i], '2': self.kv[j]}
        z = self._pair(t, '1_2', kv) * self._correction(t, 1)
        if abs(z) < 1e-7:
            z = complex(0.0, 1e-4)
            self.list('Transformers without impedance have 0.0001 pu: {names}.', name)
        first, tap = self._changer(t, 1, kv['1'])
        second = self._tap(t, 2, kv['2'])(t.num('windv2') or (kv['2'] if t.int('cw', 1) == 2 else 1.0))
        rated = self._rating(t, 'wdg1rate1') or t.num('sbase1_2') or self.s
        flipped = kv['2'] > kv['1'] * (1 + 1e-9)
        volts = [first * kv['1'], second * kv['2']]
        angle = t.num('ang1')
        if flipped:
            ends, volts, angle = ends[::-1], volts[::-1], -angle
        angle = self._angle(angle)
        y = self._magnetising(t, kv['1'])
        # Else it is the charging of a line in a test network. pandapower has the no-load admittance in the middle of the
        # impedance; where that makes a difference, it stays at winding 1 like in the file.
        inside = y.real >= 0 and y.imag <= 0 and abs(y * z) < 1e-4
        hours = round(angle / 30.0)
        odd = hours % 2 and abs(angle - 30.0 * hours) < 1e-3
        vk = math.copysign(abs(z), z.imag if z.imag else 1.0) * rated / self.s * 100.0
        index = pp.create_transformer_from_parameters(
            self.net, *ends, sn_mva=rated, vn_hv_kv=volts[0], vn_lv_kv=volts[1], vk_percent=vk, vkr_percent=self._part(z.real * rated / self.s * 100.0, vk),
            pfe_kw=y.real * self.s * 1e3 if inside else 0.0, i0_percent=abs(y) * self.s / rated * 100.0 if inside else 0.0, shift_degree=angle,
            vector_group=self._group('YN', 'D' if odd else 'YN', hours if odd else 6 if abs(abs(angle) - 180.0) < 1e-3 else 0), vk0_percent=abs(vk), vkr0_percent=abs(self._part(z.real * rated / self.s * 100.0, vk)),
            mag0_percent=100.0, mag0_rx=0.0, si0_hv_partial=0.5, name=self.unique('trafo', name), in_service=on,
            **({'tap_side': 'lv' if flipped else 'hv', **tap} if tap else {}), **({'max_loading_percent': 100.0} if self._rating(t, 'wdg1rate1') else {}))
        if not inside:
            self.admittance(self.bus[i], y.real, y.imag, f'{name} charging', on)
        for end, key in ((0, 'charge1'), (1, 'charge2')):   # MATPOWER: line charging of a branch with a ratio
            self.admittance(self.bus[(i, j)[end]], 0.0, t.num(key), f'{name} charging {"ij"[end]}', on)
        self._control(t, 1, index, tap, {i: 'lv' if flipped else 'hv', j: 'hv' if flipped else 'lv'}, name)

    def _control(self, t, n, index, tap, sides, name):
        if not tap or t.int(f'cod{n}') != 1:
            return
        side = sides.get(abs(t.int(f'cont{n}')))
        if side is None:
            self.list('Tap changers that control another busbar keep their present position: {names}.', name)
            return
        self.attribute('trafo', index, discrete_tap_control='true', control_side=side, vm_lower_pu=t.num(f'vmi{n}', 0.99), vm_upper_pu=t.num(f'vma{n}', 1.01))
        self.list('Automatic tap changers: the voltage band is in the transformers. Switch the controller on in the Load Flow dialog to use it: {names}.', name)

    @staticmethod
    def _star(z):
        """The impedances between the windings, changed a little where they leave nothing for one branch of the star:
        the load flow divides by it."""
        arms = {'1': (z['12'] + z['13'] - z['23']) / 2, '2': (z['12'] + z['23'] - z['13']) / 2, '3': (z['13'] + z['23'] - z['12']) / 2}
        if min(abs(a) for a in arms.values()) > 1e-6:
            return z
        arms = {n: a if abs(a) > 1e-6 else 1e-5j for n, a in arms.items()}
        return {pair: arms[pair[0]] + arms[pair[1]] for pair in z}

    def _three_windings(self, t):
        ends = self.ends(t, 'ibus', 'jbus', 'kbus')
        if not ends or len(set(ends)) < 3:
            return
        numbers = [abs(t.int(k)) for k in ('ibus', 'jbus', 'kbus')]
        kv = {str(n + 1): self.kv[b] for n, b in enumerate(numbers)}
        name, stat = self.between(t, 'ibus', 'jbus', 'kbus'), t.int('stat', 1)
        z = {'12': self._pair(t, '1_2', kv), '23': self._pair(t, '2_3', kv), '13': self._pair(t, '3_1', kv)}
        z = self._star(z)
        order = sorted('123', key=lambda n: -kv[n])         # HV, MV, LV
        side = dict(zip(order, ('hv', 'mv', 'lv')))
        volt, tap, moved = {}, {}, []
        for n in order:
            volt[n], own = self._changer(t, int(n), kv[n])
            if own and not tap:
                tap = {'tap_side': side[n], **own, 'tap_at_star_point': False}
            elif own:
                volt[n] *= 1 + own['tap_pos'] * own['tap_step_percent'] / 100.0
                if own['tap_pos']:
                    moved.append(n)
        if moved:
            self.list('Three-winding transformers have one tap changer here; the present position of the others is in the rated voltage: {names}.', name)
        base = max(t.num('sbase1_2') or self.s, 1e-3)
        rated = {n: self._rating(t, f'wdg{n}rate1') or base for n in order}
        data = {}
        for column, (a, b) in (('hv', (order[0], order[1])), ('mv', (order[1], order[2])), ('lv', (order[0], order[2]))):
            pair = z[''.join(sorted(a + b))]
            if abs(pair) < 1e-7:
                pair = complex(0.0, 1e-4)
            factor = min(rated[a], rated[b]) / self.s * 100.0
            vk = math.copysign(abs(pair), pair.imag if pair.imag else 1.0) * factor
            data.update({f'vk_{column}_percent': vk, f'vkr_{column}_percent': self._part(pair.real * factor, vk), f'vk0_{column}_percent': vk,
                         f'vkr0_{column}_percent': self._part(pair.real * factor, vk)})
        for n in order:
            data.update({f'sn_{side[n]}_mva': rated[n], f'vn_{side[n]}_kv': volt[n] * kv[n]})
        y, angle = self._magnetising(t, kv['1']), {n: t.num(f'ang{n}') for n in order}
        inside = y.real >= 0 and y.imag <= 0
        row = {n: self.bus[numbers[int(n) - 1]] for n in order}
        index = pp.create_transformer3w_from_parameters(
            self.net, *(row[n] for n in order), pfe_kw=y.real * self.s * 1e3 if inside else 0.0, i0_percent=abs(y) * self.s / rated[order[0]] * 100.0 if inside else 0.0,
            shift_mv_degree=self._angle(angle[order[0]] - angle[order[1]]), shift_lv_degree=self._angle(angle[order[0]] - angle[order[2]]), vector_group='YNynyn',
            name=self.unique('trafo3w', name), in_service=stat != 0, **data, **tap)
        if not inside:
            self.admittance(self.bus[numbers[0]], y.real, y.imag, f'{name} charging', stat != 0)
        out = {2: '2', 3: '3', 4: '1'}.get(stat)
        if out:
            pp.create_switch(self.net, row[out], index, et='t3', closed=False, type='CB', name=self.unique('switch', f'Breaker {name}'))

    # ---- loads, shunts, machines

    def loads(self):
        split = 0
        for l in self.of('load'):
            self.short('load')
            ends = self.ends(l, 'ibus')
            if not ends:
                continue
            bus, name, on = ends[0], self.beside('Load', l, 'loadid'), l.on()
            parts = {'power': (l.num('pl'), l.num('ql')), 'current': (l.num('ip'), l.num('iq')), 'impedance': (l.num('yp'), -l.num('yq'))}
            parts = {k: v for k, v in parts.items() if any(v)}
            p, q = (sum(v[n] for v in parts.values()) for n in (0, 1))
            shares = {k: (v[0] / p if p else 0.0, v[1] / q if q else 0.0) for k, v in parts.items()}
            alike = all(abs(a - b) < 1e-6 or not p or not q for a, b in shares.values()) and (p or q)
            if alike or not parts:
                share = {k: 100 * (a if p else b) for k, (a, b) in shares.items()}
                z, i = share.get('impedance', 0.0), share.get('current', 0.0)
                made = [pp.create_load(self.net, bus, p_mw=p, q_mvar=q, const_z_p_percent=z, const_i_p_percent=i, const_z_q_percent=z, const_i_q_percent=i, name=self.unique('load', name), in_service=on)]
            else:                                   # P and Q depend on the voltage in different ways
                split += 1
                made = []
                for kind, (p, q) in parts.items():
                    z, i = 100.0 * (kind == 'impedance'), 100.0 * (kind == 'current')
                    made.append(pp.create_load(self.net, bus, p_mw=p, q_mvar=q, const_z_p_percent=z, const_i_p_percent=i, const_z_q_percent=z, const_i_q_percent=i,
                                               name=self.unique('load', f'{name} (constant {kind})'), in_service=on))
            for index in made:
                self.region('load', index, l, l.int('ibus'))
            if l.int('dgenm') and (l.num('dgenp') or l.num('dgenq')):
                pp.create_sgen(self.net, bus, p_mw=l.num('dgenp'), q_mvar=l.num('dgenq'), name=self.unique('sgen', f'{name} generation'), in_service=on)
        if split:
            self.note(f'Loads whose P and Q depend on the voltage in different ways are drawn as one load per part: {split}.')

    def shunts(self):
        for s in self.of('fixshunt'):
            self.short('shunt')
            ends = self.ends(s, 'ibus')
            if ends and (s.num('gl') or s.num('bl')):
                self.admittance(ends[0], s.num('gl') / self.s, s.num('bl') / self.s, self.beside('Shunt', s, 'shntid'), s.on())
        for s in self.of('swshunt'):
            self.short('shunt')
            ends = self.ends(s, 'ibus')
            if not ends:
                continue
            blocks = [(s.int(f'n{k}'), s.num(f'b{k}')) for k in range(1, 9) if s.int(f'n{k}') and s.num(f'b{k}')]
            present, name = s.num('binit'), self.beside('Switched shunt', s, 'shntid')
            data = {'q_mvar': -present, 'step': 1, 'max_step': 1}
            if len(blocks) == 1:
                steps = present / blocks[0][1]
                if abs(steps - round(steps)) < 1e-6 and 0 <= round(steps) <= blocks[0][0]:
                    data = {'q_mvar': -blocks[0][1], 'step': round(steps), 'max_step': blocks[0][0]}
            if not data['q_mvar']:
                self.list('Switched shunts that are at 0 Mvar are left out: {names}.', name)
                continue
            pp.create_shunt(self.net, ends[0], p_mw=0.0, vn_kv=float(self.net.bus.vn_kv.at[ends[0]]), name=self.unique('shunt', name), in_service=s.on(), **data)
            if s.int('modsw'):
                self.list('Switched shunts keep their present reactive power; their controllers are not imported: {names}.', name)

    def generators(self):
        machines = {}
        for g in self.of('generator'):
            if self.ends(g, 'ibus'):
                machines.setdefault(abs(g.int('ibus')), []).append(g)
        for number, group in machines.items():
            self.short('gen', 'sgen')
            bus, kv, kind = self.bus[number], self.kv[number], self.kind[number]
            running = [g for g in group if g.on()]
            # a busbar of type 1 holds no voltage; in PSS/E neither does a machine whose limits leave nothing to choose
            fixed = kind == 1 or (self.equal_limits_fix_q and kind == 2 and running and all(g.num('qt') == g.num('qb') for g in running))
            lead = max(running or group, key=lambda g: g.num('mbase'))
            remote = abs(lead.int('ireg')) not in (0, number)
            volts = self.vm[number] if remote else lead.num('vs', 1.0) or 1.0
            for g in sorted(group, key=lambda g: g is not lead):
                name, on, s = self.beside('Generator', g, 'machid'), g.on() and kind != 4, g.num('mbase') or self.s
                low, high = g.num('qb', -9999.0), g.num('qt', 9999.0)
                limits = {'min_q_mvar': low, 'max_q_mvar': high} if low < high and max(abs(low), abs(high)) < 9998 else {}
                power = {'min_p_mw': g.num('pb'), 'max_p_mw': g.num('pt')} if g.num('pt') > g.num('pb') and g.num('pt') < 9998 else {}
                if fixed:
                    q = g.num('qt') if kind == 2 else g.num('qg')
                    index = pp.create_sgen(self.net, bus, p_mw=g.num('pg'), q_mvar=q, sn_mva=s, name=self.unique('sgen', name), in_service=on, type='WP' if g.int('wmod') else 'wye', **limits, **power)
                    self.made('sgen', index, g)
                    self.machine_region('sgen', index, g, number)
                    continue
                if remote and on:
                    self.list('Generators that control the voltage of another busbar hold the present voltage of their own: {names}.', name)
                x = g.num('zx') + g.num('xt')
                index = pp.create_gen(self.net, bus, p_mw=g.num('pg'), vm_pu=volts, sn_mva=s, name=self.unique('gen', name), in_service=on, vn_kv=kv, cos_phi=0.85,
                                      xdss_pu=x if 0 < x < 5 else 0.2, rdss_ohm=max(g.num('zr') + g.num('rt'), 0.0) * kv * kv / s, **limits, **power)
                self.made('gen', index, g)
                self.machine_region('gen', index, g, number)
                if on:
                    self.machines.append((s, 'gen', index))
                    if kind == 3 and g is lead:
                        self.reference.append(index)
            self.set_at[number] = None if fixed else volts
        for number, kind in self.kind.items():
            if kind == 3 and not any(g.on() for g in machines.get(number, [])):
                self.slack.append(pp.create_ext_grid(self.net, self.bus[number], vm_pu=self.vm[number], va_degree=0.0, name=self.unique('ext_grid', f'Grid {self.label[number]}')))
                self.list('Swing busbars without a generator have an external grid; enter its short-circuit power: {names}.', self.label[number])

    def machine_region(self, table, index, row, number):
        self.region(table, index, Row(), number)
        if row.int('wmod'):                         # PSS/E: a wind machine (1 to 3) or another converter-connected source (4)
            self.attribute(table, index, resource='wind' if row.int('wmod') < 4 else 'renewable')

    def made(self, table, index, row):
        """For readers that know more about a machine (costs in MATPOWER)."""

    def _holds(self, number, p, volts, name, on, limit=None):
        """An element that holds the voltage: as a generator, with the set point the busbar already has."""
        volts = self.set_at.get(number) or volts
        self.set_at[number] = volts
        return pp.create_gen(self.net, self.bus[number], p_mw=p, vm_pu=volts, name=self.unique('gen', name), in_service=on, **({'min_q_mvar': -limit, 'max_q_mvar': limit} if limit else {}))

    # ---- DC links and FACTS

    def _converter_q(self, d, end, number, dc_kv, current):
        """Reactive power (Mvar) of a line-commutated converter, from the equations of the three-phase bridge.

        cos(a) = (Vd / N + 3 Xc I / pi + 2 Rc I) / (3 sqrt(2) E / pi), with the firing angle (rectifier) or margin angle (inverter)
        a in its range: outside of it, the tap changer of the converter transformer brings it to its limit."""
        bridges, xc, rc = d.num(f'nb{end}', 1.0) or 1.0, d.num(f'xc{end}'), d.num(f'rc{end}')
        e = self.vm[number] * self.kv[number] * (d.num(f'tr{end}', 1.0) or 1.0) / (d.num(f'tap{end}', 1.0) or 1.0)
        needed = abs(dc_kv) / bridges + 3 * xc * current / math.pi + (2 if end == 'r' else -2) * rc * current
        lowest, highest = math.radians(d.num(f'anmn{end}')), math.radians(d.num(f'anmx{end}') or 90.0)
        ideal = 3 * math.sqrt(2.0) / math.pi * e
        angle = math.acos(needed / ideal) if 0 < needed < ideal else 0.0
        if not lowest <= angle <= highest:
            angle = min(max(angle, lowest), highest)
            e = needed / math.cos(angle) * math.pi / (3 * math.sqrt(2.0))
        end_angle = math.acos(max(min(math.cos(angle) - math.sqrt(2.0) * xc * current / e, 1.0), -1.0)) if e > 0 else angle
        overlap, power = end_angle - angle, abs(dc_kv) * current
        if overlap > 1e-6:
            tangent = (2 * overlap + math.sin(2 * angle) - math.sin(2 * end_angle)) / (math.cos(2 * angle) - math.cos(2 * end_angle))
        else:
            tangent = math.tan(angle)
        return power * tangent if 0 <= tangent < 2 else power * 0.5

    def dc_links(self):
        for d in self.of('twotermdc'):
            mode, name = d.int('mdc'), d.text('name') or 'DC link'
            ends = self.ends(d, 'ipr', 'ipi')
            if not ends:
                continue
            on, r, volts, compound, demand = mode != 0, d.num('rdc'), d.num('vschd'), d.num('rcomp'), d.num('setvl')
            if volts <= 0:
                self.list('DC links without a scheduled voltage are left out: {names}.', name)
                continue
            current = abs(demand) / 1000.0
            if mode != 2:                           # P = (V + I * factor) * I, at the rectifier (+) or the inverter (-)
                factor = r - compound if demand >= 0 else -compound
                root = volts * volts + 4 * factor * abs(demand)
                current = (math.sqrt(max(root, 0.0)) - volts) / (2 * factor) if abs(factor) > 1e-9 else abs(demand) / volts
            inverter = volts - current * compound
            rectifier = inverter + current * r
            p_in, p_out = rectifier * current, inverter * current
            pp.create_load(self.net, ends[0], p_mw=p_in, q_mvar=self._converter_q(d, 'r', d.int('ipr'), rectifier, current), name=self.unique('load', f'{name} rectifier'), in_service=on)
            pp.create_sgen(self.net, ends[1], p_mw=p_out, q_mvar=-self._converter_q(d, 'i', d.int('ipi'), inverter, current), name=self.unique('sgen', f'{name} inverter'), in_service=on)
            self.list('DC links are a load at the rectifier and a static generator at the inverter; their reactive power is calculated for the voltages in the file: {names}.', name)
        for d in self.of('vscdc'):
            ends, name = self.ends(d, 'ibus1', 'ibus2'), d.text('name') or 'VSC link'
            if not ends:
                continue
            sides = [{k: d.num(f'{k}{n}') for k in ('type', 'mode', 'dcset', 'acset', 'aloss', 'bloss', 'smax', 'pwf', 'maxq', 'minq', 'vsreg')} for n in (1, 2)]
            on = d.int('mdc', 1) != 0 and all(s['type'] for s in sides)
            power = next((n for n in (0, 1) if sides[n]['type'] == 2), 0)
            volts = abs(sides[1 - power]['dcset']) or 100.0
            given = sides[power]['dcset']           # positive: into the AC network
            current = abs(given) / volts
            losses = d.num('rdc') * current ** 2 + sum(s['aloss'] + s['bloss'] * current * 1000.0 for s in sides) / 1000.0
            for n, p in ((power, given), (1 - power, -given - losses)):
                number, side = d.int(f'ibus{n + 1}'), sides[n]
                remote = side['vsreg'] and int(side['vsreg']) != number
                if side['mode'] == 1:
                    self._holds(number, p, self.vm[number] if remote else side['acset'] or 1.0, f'{name} {self.label[number]}', on, side['smax'])
                else:
                    factor = min(max(abs(side['acset']), 0.05), 1.0)
                    q = p * math.sqrt(1 / factor ** 2 - 1) * (-1 if side['acset'] < 0 else 1)
                    pp.create_sgen(self.net, ends[n], p_mw=p, q_mvar=q, name=self.unique('sgen', f'{name} {self.label[number]}'), in_service=on)
            self.list('VSC links are generators with the power they exchange with the AC network: {names}.', name)
        for d in self.of('facts'):
            ends, name = self.ends(d, 'ibus'), d.text('name') or 'FACTS device'
            if not ends:
                continue
            if d.int('jbus'):
                self.list('NOT IMPORTED: FACTS devices with a series part: {names}.', name)
                continue
            number, limit = d.int('ibus'), d.num('shmx', 9999.0)
            remote = d.int('fcreg') not in (0, number)
            self._holds(number, 0.0, self.vm[number] if remote else d.num('vset', 1.0) or 1.0, name, d.int('mode') != 0, limit if 0 < limit < 9998 else None)
            self.list('STATCOMs are generators without active power: {names}.', name)

    def motors(self):
        for m in self.of('indmach'):
            ends = self.ends(m, 'ibus')
            if ends:
                name, p = self.beside('Motor', m, 'imid'), m.num('pset')
                pp.create_load(self.net, ends[0], p_mw=p, q_mvar=abs(p) * math.tan(math.acos(0.88)), name=self.unique('load', name), in_service=m.on())
                self.list('Induction machines are loads with a power factor of 0.88; enter their data: {names}.', name)

    def unsupported(self):
        for table, words in _UNSUPPORTED.items():
            if self.of(table):
                self.note(f'NOT IMPORTED: {words} ({", ".join(r.text("name") or str(n + 1) for n, r in enumerate(self.of(table)[:8]))}).')

    def missing(self):
        """What such files never have, in one note."""
        words = []
        if len(self.net.line):
            words += ['line lengths (every line is 1 km long and has the impedance of the whole line)'] if not any(l.num('len') > 0 for l in self.of('acline')) else []
            words.append('zero-sequence values (three times the positive-sequence impedance)')
        if len(self.net.trafo) or len(self.net.trafo3w):
            words.append('vector groups (YNyn, or with a delta winding where the angle needs one)')
        if words:
            self.note(f'Not in the file: {"; ".join(words)}. Check them before unbalanced studies.')

    zero_impedance = 1e-4
    equal_limits_fix_q = True

    def build(self):
        for step in (self.buses, self.switching_devices, self.lines, self.transformers, self.loads, self.shunts, self.generators, self.dc_links, self.motors, self.unsupported, self.missing, self.balance):
            step()
            self.join()
        net = self.finish()
        net.electrisim_results = self.stored_results()
        net.electrisim_numbers = dict(self.bus)     # number in the file -> row
        return net
