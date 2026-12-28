"""Export of an Electrisim network to DIgSILENT PowerFactory as a DGS file (ASCII, version 5.0).

DGS is PowerFactory's own exchange format: one table per class, imported with File > Import > DGS. The file is written from
the pandapower network the load flow uses, so both programs get the same data. Attribute names are those of the PowerFactory
classes (ElmTerm, ElmLne, TypTr2, ...); samples/test_powerfactory_export.py reads the file back with pandapower's PowerFactory
converter and, when it is installed, with PowSyBl, and compares the load flows.

export(params, in_data) returns {'dgs', 'check_csv', 'check', 'counts', 'notes', 'file_name'}.
"""
import json
import math
import re
import unicodedata

MAX_NAME = 40
SQ3 = math.sqrt(3.0)
# vector group: 'YNd', 'Dyn', 'YNynd' -> connection of every winding
_WINDINGS = re.compile(r'ZN|YN|Z|Y|D|zn|yn|z|y|d')
# switch types of pandapower -> usage in PowerFactory
_USAGE = {'CB': 'cbk', 'LBS': 'sdc', 'LS': 'swt', 'DS': 'dct'}


def _num(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _get(row, key, default=0.0):
    return _num(row[key], default) if key in row.index else default


def _on(row):
    return bool(row['in_service']) if 'in_service' in row.index else True


def plain(text):
    """Text for a name in PowerFactory: ASCII, without the characters it does not allow in names."""
    t = str(text if text is not None else '').translate(str.maketrans({
        'ł': 'l', 'Ł': 'L', 'ø': 'o', 'Ø': 'O', 'æ': 'ae', 'Æ': 'AE', 'ß': 'ss', 'đ': 'd', '×': 'x', '±': '+-', '–': '-', '—': '-', 'µ': 'u', 'Ω': 'Ohm', '·': '.'}))
    t = unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode()
    t = re.sub(r'[*?=",~|;\\$\r\n\t]+', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def windings(vector_group, count):
    found = [w.upper() for w in _WINDINGS.findall(str(vector_group or ''))]
    return found if len(found) == count else None


def clock(hv, other, hours):
    """Clock number that fits the windings: star with delta needs an odd one, equal kinds an even one."""
    kinds = {hv[0], other[0]}
    odd = kinds in ({'Y', 'D'}, {'Y', 'Z'})
    hours %= 12
    return hours if hours % 2 == int(odd) else 11 if odd else 0


class Dgs:
    """Tables of a DGS file. Every object gets a number; references are these numbers."""

    def __init__(self):
        self.tables, self.last, self.used = {}, 1, {}

    def name(self, cls, text, fallback):
        """A name that is unique in its class and short enough."""
        base = (plain(text) or fallback)[:MAX_NAME].strip()
        used, name, n = self.used.setdefault(cls, set()), base, 1
        while name.lower() in used:
            n += 1
            tail = f' ({n})'
            name = base[:MAX_NAME - len(tail)].strip() + tail
        used.add(name.lower())
        return name

    def add(self, cls, name, fields, fallback=None):
        """fields: {'attribute(kind)': value}; kind a = text, i = whole number, r = real number, p = reference."""
        self.last += 1
        table = self.tables.setdefault(cls, {'head': ['ID(a:40)', 'loc_name(a:40)'], 'rows': []})
        table['head'] += [k for k in fields if k not in table['head']]
        table['rows'].append({'ID(a:40)': self.last, 'loc_name(a:40)': self.name(cls, name, fallback or cls), **fields})
        return self.last

    @staticmethod
    def _cell(kind, value):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return ''
        if kind.startswith('r'):
            return f'{float(value):.10g}'
        if kind.startswith(('i', 'p')):
            return str(int(value))
        return plain(value) if isinstance(value, str) else str(value)

    def text(self):
        out = ['$$General;ID(a:40);Descr(a:40);Val(a:40)', '  1;Version;5.0', '']
        for cls in sorted(self.tables):
            t = self.tables[cls]
            out.append(f'$${cls};' + ';'.join(t['head']))
            kinds = [h[h.index('(') + 1:] for h in t['head']]
            out += ['  ' + ';'.join(self._cell(k, r.get(h)) for h, k in zip(t['head'], kinds)) for r in t['rows']]
            out.append('')
        return '\r\n'.join(out) + '\r\n'


class Export:
    def __init__(self, net, names=None, coordinates=None, project='Electrisim', solved=None):
        self.solved = solved or {}          # of the load flow: {'sgen': {row: (P, Q)}, 'gen': {row: (P, Q)}, 'vsc': {row: (P, Q)}, 'ssc': {row: Q}}
        self.net, self.names, self.where = net, names or {}, coordinates or {}
        self.dgs, self.notes, self.counts, self.types = Dgs(), [], {}, {}
        self.f = float(net.f_hz)
        self.grid = self.dgs.add('ElmNet', project, {'fold_id(p)': None, 'frnom(r)': self.f}, 'Grid')
        self.open_ends = self._open_ends()
        self.fit_clocks = self._clocks_can_change()

    # ---- helpers

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def label(self, row):
        name = str(row['name']) if 'name' in row.index and row['name'] is not None else ''
        return self.names.get(name) or name

    def rows(self, table):
        df = getattr(self.net, table, None)
        return [] if df is None or not len(df) else list(df.iterrows())

    def count(self, word, n=1):
        self.counts[word] = self.counts.get(word, 0) + n

    def type_of(self, cls, name, fields):
        """The number of a type with these data; elements with the same data share it."""
        key = (cls, tuple(sorted((k, v if isinstance(v, str) or v is None else round(float(v), 9)) for k, v in fields.items())))
        if key not in self.types:
            self.types[key] = self.dgs.add(cls, name, {'fold_id(p)': self.grid, **fields})
        return self.types[key]

    def element(self, cls, row, fields, fallback=None, name=None):
        return self.dgs.add(cls, name or self.label(row), {'fold_id(p)': self.grid, **fields}, fallback)

    def connect(self, element, buses, name, closed=None):
        """A cubicle with a circuit breaker at every busbar of the element; the order is the side of the element."""
        for side, bus in enumerate(buses):
            is_closed = True if closed is None else closed[side]
            cub = self.dgs.add('StaCubic', name, {'fold_id(p)': self.terminals[int(bus)], 'obj_bus(i)': side, 'obj_id(p)': element,
                                                  'it2p1(i)': 0, 'it2p2(i)': 1, 'it2p3(i)': 2}, 'Cubicle')
            self.dgs.add('StaSwitch', 'Switch', {'fold_id(p)': cub, 'on_off(i)': int(is_closed), 'aUsage(a:4)': 'cbk'})

    def _open_ends(self):
        """{(kind, element, bus)} of the lines and transformers that a switch in the diagram disconnects."""
        return {(str(s['et']), int(s['element']), int(s['bus'])) for _, s in self.rows('switch') if s['et'] != 'b' and not bool(s['closed'])}

    # ---- elements

    def buses(self):
        self.terminals = {}
        for i, b in self.rows('bus'):
            at = self.where.get(str(b['name'])) or [None, None]
            kv = _num(b['vn_kv'])
            self.terminals[int(i)] = self.element('ElmTerm', b, {
                'systype(i)': 0, 'iUsage(i)': 0, 'uknom(r)': kv, 'unknom(r)': kv / SQ3, 'outserv(i)': int(not _on(b)),
                'GPSlat(r)': at[0], 'GPSlon(r)': at[1]}, f'Bus {i}')
            self.count('busbars')

    def grids(self):
        for i, g in self.rows('ext_grid'):
            top = _get(g, 's_sc_max_mva', 0.0)
            low = _get(g, 's_sc_min_mva', 0.0) or top
            if not top:
                self.note(f'External grid "{self.label(g)}": no short-circuit power is entered; PowerFactory uses its default of 10000 MVA.')
            rx, rx_min = _get(g, 'rx_max', 0.1), _get(g, 'rx_min', _get(g, 'rx_max', 0.1))
            fields = {'snss(r)': top or 10000.0, 'rntxn(r)': rx, 'z2tz1(r)': 1.0, 'snssmin(r)': low or 8000.0, 'rntxnmin(r)': rx_min, 'z2tz1min(r)': 1.0}
            if _get(g, 'x0x_max', 0.0):
                fields.update({'x0tx1(r)': _get(g, 'x0x_max'), 'r0tx0(r)': _get(g, 'r0x0_max', 0.1),
                               'x0tx1min(r)': _get(g, 'x0x_min', 0.0) or _get(g, 'x0x_max'), 'r0tx0min(r)': _get(g, 'r0x0_min', _get(g, 'r0x0_max', 0.1))})
            e = self.element('ElmXnet', g, {**fields, 'bustp(a:2)': 'SL', 'usetp(r)': _get(g, 'vm_pu', 1.0), 'phiini(r)': _get(g, 'va_degree'),
                                            'outserv(i)': int(not _on(g))}, 'External grid')
            self.connect(e, [g['bus']], self.label(g))
            self.count('external grids')

    def lines(self):
        w = 2 * math.pi * self.f * 1e-3         # nF/km -> uS/km
        bus_kv = self.net.bus.vn_kv
        for i, l in self.rows('line'):
            label, kv = self.label(l), _num(bus_kv.at[l['from_bus']])
            r, x = _get(l, 'r_ohm_per_km'), _get(l, 'x_ohm_per_km')
            r0, x0 = _get(l, 'r0_ohm_per_km', None), _get(l, 'x0_ohm_per_km', None)
            c = _get(l, 'c_nf_per_km')
            if not r0 and not x0:
                self.note('Some lines have no zero-sequence impedance; the file has R0 = 3 R1 and X0 = 3 X1 for them. Check them before unbalanced studies.')
                r0, x0 = 3 * r, 3 * x
            c0 = _get(l, 'c0_nf_per_km', c)
            over = str(l['type'] if 'type' in l.index else '').lower() in ('ol', 'overhead')
            typ = self.type_of('TypLne', self._line_type_name(l, label), {
                'uline(r)': kv, 'sline(r)': _get(l, 'max_i_ka', 1.0) or 1.0, 'cohl_(i)': int(over), 'rline(r)': r, 'xline(r)': x,
                'rline0(r)': r0, 'xline0(r)': x0, 'rtemp(r)': _get(l, 'endtemp_degree', 0.0) or 80.0, 'systp(i)': 0, 'nlnph(i)': 3, 'nneutral(i)': 0,
                'frnom(r)': self.f, 'gline(r)': _get(l, 'g_us_per_km'), 'bline(r)': w * c, 'bline0(r)': w * c0})
            e = self.element('ElmLne', l, {'typ_id(p)': typ, 'dline(r)': _get(l, 'length_km', 1.0), 'fline(r)': _get(l, 'df', 1.0) or 1.0,
                                           'nlnum(i)': int(_get(l, 'parallel', 1) or 1), 'outserv(i)': int(not _on(l))}, f'Line {i}')
            ends = [l['from_bus'], l['to_bus']]
            self.connect(e, ends, label, [('l', int(i), int(b)) not in self.open_ends for b in ends])
            self.count('lines and cables')

    @staticmethod
    def _line_type_name(row, label):
        std = row['std_type'] if 'std_type' in row.index else None
        if isinstance(std, str) and std:
            return std
        # 'Array cable 12 NA2XS(FL)2Y 3x240' -> the part after the running number
        m = re.match(r'^.*?\b(?:cable|line)\b\s*\d+\s+(.+)$', str(label), re.I)
        return m.group(1) if m else f'Type of {label}'

    def _clock(self, hv, other, hours):
        new = clock(hv, other, hours)
        if new == hours % 12:
            return new
        group = hv + other.lower()
        if not self.fit_clocks:
            self.note(f'Vector group {group} has the clock number {hours % 12} in the diagram, which these windings cannot have. The file keeps it, because another number would put transformers in a loop out of phase. Correct the vector groups before unbalanced studies.')
            return hours % 12
        self.note(f'Vector group {group} has the clock number {hours % 12} in the diagram, which these windings cannot have; the file has {group}{new}. Check the clock numbers.')
        return new

    @staticmethod
    def _change(hv, other, hours):
        return clock(hv, other, round(hours)) - round(hours) if abs(hours - round(hours)) <= 1e-6 else 0

    def _clocks_can_change(self):
        """True when clock numbers that fit the windings keep the phase shift around every loop of the network."""
        edges = [(int(l['from_bus']), int(l['to_bus']), 0) for _, l in self.rows('line')] + [(int(z['from_bus']), int(z['to_bus']), 0) for _, z in self.rows('impedance')]
        edges += [(int(s['bus']), int(s['element']), 0) for _, s in self.rows('switch') if s['et'] == 'b']
        for _, t in self.rows('trafo'):
            wind = windings(t['vector_group'] if 'vector_group' in t.index else None, 2) or ['D', 'YN']
            old = _get(t, 'shift_degree') / 30.0
            edges.append((int(t['hv_bus']), int(t['lv_bus']), self._change(wind[0], wind[1], old)))
        for _, t in self.rows('trafo3w'):
            wind = windings(t['vector_group'] if 'vector_group' in t.index else None, 3) or ['YN', 'YN', 'D']
            for n, k in ((1, 'mv'), (2, 'lv')):
                old = _get(t, f'shift_{k}_degree') / 30.0
                edges.append((int(t['hv_bus']), int(t[f'{k}_bus']), self._change(wind[0], wind[n], old)))
        near = {}
        for a, b, change in edges:
            near.setdefault(a, []).append((b, change))
            near.setdefault(b, []).append((a, -change))
        change_at = {}
        for start in near:                              # the change of the angle at every busbar must not depend on the path
            if start in change_at:
                continue
            change_at[start], queue = 0, [start]
            while queue:
                a = queue.pop()
                for b, change in near[a]:
                    if b not in change_at:
                        change_at[b] = change_at[a] + change
                        queue.append(b)
                    elif (change_at[a] + change - change_at[b]) % 12:
                        return False
        return True

    def _no_load(self, row, s, label):
        """No-load current in %; at least the part the iron losses need."""
        i0, least = _get(row, 'i0_percent'), _get(row, 'pfe_kw') / (10.0 * s)
        if i0 < 0:                                  # charging of an imported branch: see transformer_charging
            return least * (1 + 1e-5)
        if i0 >= least:
            return i0
        if i0:
            self.note(f'Transformer "{label}": the no-load current of {i0:g} % is too small for its no-load losses; the file has {least:.4g} %.')
        return least * (1 + 1e-5)

    def _tap(self, row, sides, label):
        """The tap changer of a transformer, or None: side, step in % and degrees, neutral, lowest, highest and present position."""
        side = str(row['tap_side']) if 'tap_side' in row.index else 'None'
        lo, hi, n0 = _get(row, 'tap_min'), _get(row, 'tap_max'), _get(row, 'tap_neutral')
        pos, step, deg = _get(row, 'tap_pos', n0), _get(row, 'tap_step_percent'), _get(row, 'tap_step_degree')
        if side not in sides or (not step and not deg):
            return None
        lo, hi = min(lo, hi, pos, n0), max(lo, hi, pos, n0)
        if 'tap_dependency_table' in row.index and row['tap_dependency_table'] in (True, 1):
            self.note(f'{label}: the table of ratios and impedances per tap is not exported; the file has the step size.')
        return {'side': sides.index(side), 'step': step, 'deg': deg, 'neutral': round(n0), 'min': round(lo), 'max': round(hi), 'pos': round(pos)}

    def transformers(self):
        control = {int(c[0]): c for c in getattr(self.net, 'trafo_discrete_tap_controllers', None) or []}
        for i, t in self.rows('trafo'):
            label, s = self.label(t), _get(t, 'sn_mva', 1.0)
            wind = windings(t['vector_group'] if 'vector_group' in t.index else None, 2)
            if wind is None:
                wind = ['D', 'YN']
                self.note(f'Transformer "{label}": vector group not readable, Dyn is used.')
            shift = _get(t, 'shift_degree')
            hours = shift / 30.0 % 12
            if abs(hours - round(hours)) > 1e-6:
                self.note(f'Transformer "{label}": the phase shift of {shift:g} degrees is in the file as {hours:.4g} x 30 degrees.')
            else:
                hours = self._clock(wind[0], wind[1], round(hours))
            tap = self._tap(t, ['hv', 'lv'], f'Transformer "{label}"')
            kind = str(t['tap_changer_type']) if 'tap_changer_type' in t.index else 'Ratio'
            ideal = kind == 'Ideal' or bool(tap and tap['deg'] and not tap['step'])
            vk0, vkr0 = _get(t, 'vk0_percent', _get(t, 'vk_percent')), _get(t, 'vkr0_percent', _get(t, 'vkr_percent'))
            if not vk0:
                vk0, vkr0 = _get(t, 'vk_percent'), _get(t, 'vkr_percent')
                self.note('Some transformers have no zero-sequence impedance; the file has the positive-sequence value for them.')
            fields = {
                'nt2ph(i)': 3, 'strn(r)': s, 'frnom(r)': self.f, 'utrn_h(r)': _get(t, 'vn_hv_kv'), 'utrn_l(r)': _get(t, 'vn_lv_kv'),
                'uktr(r)': _get(t, 'vk_percent'), 'pcutr(r)': 10.0 * s * _get(t, 'vkr_percent'), 'uk0tr(r)': vk0, 'ur0tr(r)': vkr0,
                'tr2cn_h(a:2)': wind[0], 'tr2cn_l(a:2)': wind[1], 'nt2ag(r)': hours, 'curmg(r)': self._no_load(t, s, label), 'pfe(r)': _get(t, 'pfe_kw'),
                'zx0hl_n(r)': _get(t, 'mag0_percent') or 100.0, 'rtox0_n(r)': _get(t, 'mag0_rx'), 'itapch(i)': int(tap is not None),
                'tapchtype(i)': 0, 'tap_side(i)': 0, 'dutap(r)': 0.0, 'phitr(r)': 0.0, 'nntap0(i)': 0, 'ntpmn(i)': 0, 'ntpmx(i)': 0}
            if tap:
                symmetrical = kind == 'Symmetrical'
                if symmetrical:
                    self.note(f'Transformer "{label}": a symmetrical tap changer is exported as a ratio changer with the tap angle.')
                fields.update({'tap_side(i)': tap['side'], 'dutap(r)': 0.0 if ideal else tap['step'], 'phitr(r)': 0.0 if ideal else tap['deg'],
                               'nntap0(i)': tap['neutral'], 'ntpmn(i)': tap['min'], 'ntpmx(i)': tap['max'], 'tapchtype(i)': int(ideal)})
                if ideal:
                    fields['dphitap(r)'] = tap['deg']
            typ = self.type_of('TypTr2', f'{s:g} MVA {fields["utrn_h(r)"]:g}/{fields["utrn_l(r)"]:g} kV', fields)
            if _get(t, 'vk_percent') < 0:
                self.note('Some transformers have a negative impedance (equivalents of test networks). PowerFactory may refuse such types; use a common impedance (ElmZpu) for them.')
            ctrl = control.get(int(i))
            lo, hi = (float(ctrl[2]), float(ctrl[3])) if ctrl else (0.99, 1.01)
            e = self.element('ElmTr2', t, {
                'typ_id(p)': typ, 'ntnum(i)': int(_get(t, 'parallel', 1) or 1), 'outserv(i)': int(not _on(t)), 'nntap(i)': tap['pos'] if tap else 0,
                'ntrcn(i)': int(ctrl is not None), 'usetp(r)': (lo + hi) / 2, 'usp_low(r)': lo, 'usp_up(r)': hi,
                't2ldc(i)': int(not ctrl or str(ctrl[1]) != 'hv')}, f'Transformer {i}')
            if _get(t, 'rn_ohm') or _get(t, 'xn_ohm'):
                self.note(f'Transformer "{label}": the neutral earthing impedance ({_get(t, "rn_ohm"):g} + j{_get(t, "xn_ohm"):g} Ohm) is not in the file; enter it at the transformer in PowerFactory.')
            ends = [t['hv_bus'], t['lv_bus']]
            self.connect(e, ends, label, [('t', int(i), int(b)) not in self.open_ends for b in ends])
            self.count('transformers')

    def transformers3w(self):
        for i, t in self.rows('trafo3w'):
            label = self.label(t)
            s = {k: _get(t, f'sn_{k}_mva', 1.0) for k in ('hv', 'mv', 'lv')}
            wind = windings(t['vector_group'] if 'vector_group' in t.index else None, 3)
            if wind is None:
                wind = ['YN', 'YN', 'D']
                self.note(f'Transformer "{label}": vector group not readable, YNynd is used.')
            pair = {'h': min(s['hv'], s['mv']), 'm': min(s['mv'], s['lv']), 'l': min(s['hv'], s['lv'])}
            full = {'h': 'hv', 'm': 'mv', 'l': 'lv'}
            zero = {'h': 'hm', 'm': 'ml', 'l': 'hl'}
            fields = {'curm3(r)': self._no_load(t, s['hv'], label), 'pfe(r)': _get(t, 'pfe_kw'), 'i3loc(i)': 0, 'itapos(i)': int(not bool(_get(t, 'tap_at_star_point')))}
            hours = {'h': 0, 'm': round(_get(t, 'shift_mv_degree') / 30.0), 'l': round(_get(t, 'shift_lv_degree') / 30.0)}
            hours = {k: self._clock(wind[0], wind['hml'.index(k)], h) for k, h in hours.items()}
            for n, k in enumerate('hml'):
                vk, vkr = _get(t, f'vk_{full[k]}_percent'), _get(t, f'vkr_{full[k]}_percent')
                fields.update({
                    f'strn3_{k}(r)': s[full[k]], f'utrn3_{k}(r)': _get(t, f'vn_{full[k]}_kv'), f'uktr3_{k}(r)': vk, f'pcut3_{k}(r)': 10.0 * pair[k] * vkr,
                    f'uk0{zero[k]}(r)': _get(t, f'vk0_{full[k]}_percent', vk) or vk, f'ur0{zero[k]}(r)': _get(t, f'vkr0_{full[k]}_percent', vkr) or vkr,
                    f'tr3cn_{k}(a:2)': wind[n], f'nt3ag_{k}(r)': hours[k],
                    f'du3tp_{k}(r)': 0.0, f'ph3tr_{k}(r)': 0.0, f'n3tp0_{k}(i)': 0, f'n3tmn_{k}(i)': 0, f'n3tmx_{k}(i)': 0})
            tap = self._tap(t, ['hv', 'mv', 'lv'], f'Transformer "{label}"')
            position = {}
            if tap:
                k = 'hml'[tap['side']]
                fields.update({f'du3tp_{k}(r)': tap['step'], f'ph3tr_{k}(r)': tap['deg'], f'n3tp0_{k}(i)': tap['neutral'], f'n3tmn_{k}(i)': tap['min'], f'n3tmx_{k}(i)': tap['max']})
                position = {f'n3tap_{k}(i)': tap['pos']}
            typ = self.type_of('TypTr3', f'{s["hv"]:g} MVA {fields["utrn3_h(r)"]:g}/{fields["utrn3_m(r)"]:g}/{fields["utrn3_l(r)"]:g} kV', fields)
            e = self.element('ElmTr3', t, {'typ_id(p)': typ, 'nt3nm(i)': 1, 'outserv(i)': int(not _on(t)), 'n3tap_h(i)': 0, 'n3tap_m(i)': 0, 'n3tap_l(i)': 0, **position,
                                           'ntrcn(i)': 0}, f'Transformer 3W {i}')
            ends = [t['hv_bus'], t['mv_bus'], t['lv_bus']]
            self.connect(e, ends, label, [('t3', int(i), int(b)) not in self.open_ends for b in ends])
            self.count('three-winding transformers')

    def static_generator(self, row, p, q, s, label, bus, category=None, voltage=None, limits=None, curve=None, on=True):
        s = s if s and s > 0 else max(math.hypot(p, q), 1.0)
        fields = {'sgn(r)': s, 'cosn(r)': 1.0, 'ngnum(i)': 1, 'pgini(r)': p, 'qgini(r)': q, 'scale0(r)': 1.0, 'usetp(r)': voltage or 1.0,
                  'av_mode(a:10)': 'constv' if voltage else 'constq', 'aCategory(a:4)': category, 'outserv(i)': int(not on)}
        if curve is not None:
            fields['pQlimType(p)'] = curve
        elif limits and None not in limits:
            fields.update({'q_min(r)': limits[0] / s, 'q_max(r)': limits[1] / s})
        e = self.element('ElmGenstat', row, fields, 'Static generator', label)
        self.connect(e, [bus], label)

    def capability(self, points, label):
        """Capability curve from [{p_mw, q_min_mvar, q_max_mvar}]."""
        rows = sorted((_num(p.get('p_mw')), _num(p.get('q_min_mvar')), _num(p.get('q_max_mvar'))) for p in points if isinstance(p, dict))
        if len(rows) < 2 or not any(lo or hi for _, lo, hi in rows):
            return None
        fields = {}
        for n, key in enumerate(('cap_P', 'cap_Qmn', 'cap_Qmx')):
            fields[f'{key}:SIZEROW(i)'] = len(rows)
            fields.update({f'{key}:{j}(r)': r[n] for j, r in enumerate(rows)})
        return self.type_of('IntQlim', f'Capability {label}', fields)

    def static_generators(self, payload):
        short = []
        for i, g in self.rows('sgen'):
            label, k = self.label(g), _get(g, 'scaling', 1.0)
            data = payload.get(str(g['name'])) or {}
            curve = None
            if str(data.get('reactive_capability_curve')).lower() == 'true':
                try:
                    curve = self.capability(json.loads(data.get('q_capability_curve_json') or '[]'), label)
                except (ValueError, TypeError):
                    curve = None
            lo, hi = _get(g, 'min_q_mvar', None), _get(g, 'max_q_mvar', None)
            wind = str(data.get('typ', '')).startswith('Wind Turbine') or re.search(r'wind|turbine|\bWT', label, re.I)
            solar = re.search(r'\bPV\b|solar|photovolt', label, re.I)
            p, q = _get(g, 'p_mw') * k, _get(g, 'q_mvar') * k
            solved = self.solved.get('sgen', {}).get(int(i))
            if _on(g) and solved:
                if abs(solved[0] - p) + abs(solved[1] - q) > 1e-4:
                    self.note('Static generators have the active and reactive power of the load flow, which follows their capability curves and controllers, not the entered values.')
                p, q = solved
            self.static_generator(g, p, q, _get(g, 'sn_mva', None), label, g['bus'],
                                  'wgen' if wind else 'pv' if solar else None, None, (lo, hi) if lo is not None and hi is not None else None, curve, _on(g))
            ratio = _get(g, 'k', 0.0) or _get(g, 'lrc_pu', 0.0)
            if ratio:
                short.append(ratio)
            self.count('static generators')
        if short:
            text = f'{min(short):g}' if min(short) == max(short) else f'{min(short):g} to {max(short):g}'
            self.note(f'Short-circuit current of the static generators ({text} times the rated current): enter it on the short-circuit pages of the static generators in PowerFactory.')
        for table, sign, word in (('asymmetric_sgen', 1.0, 'static generators'),):
            for i, g in self.rows(table):
                p, q = (sum(_get(g, f'{v}_{ph}_{u}') for ph in 'abc') * _get(g, 'scaling', 1.0) for v, u in (('p', 'mw'), ('q', 'mvar')))
                self.static_generator(g, sign * p, sign * q, _get(g, 'sn_mva', None), self.label(g), g['bus'], on=_on(g))
                self.note('Asymmetric generators and loads are exported with their total power, the same in every phase.')
                self.count(word)
        for i, g in self.rows('storage'):
            k = _get(g, 'scaling', 1.0)
            self.static_generator(g, -_get(g, 'p_mw') * k, -_get(g, 'q_mvar') * k, _get(g, 'sn_mva', None), self.label(g), g['bus'], 'stg', on=_on(g))
            self.count('batteries')

    def machines(self, payload):
        for i, g in self.rows('gen'):
            label, k = self.label(g), _get(g, 'scaling', 1.0)
            data = payload.get(str(g['name'])) or {}
            p = _get(g, 'p_mw') * k
            q = self.solved.get('gen', {}).get(int(i), (0.0, 0.0))[1]
            s = _get(g, 'sn_mva', 0.0)
            if not s:
                s = max(math.ceil(math.hypot(p, q) / 0.9), 1.0)
                self.note('Some synchronous generators have no rated power in the diagram; the file has a value that fits their load flow. Enter the ratings before short-circuit and dynamic studies.')
            kv = _get(g, 'vn_kv', 0.0) or _num(self.net.bus.vn_kv.at[g['bus']])
            x2 = _get(g, 'xdss_pu', 0.0) or 0.2
            dyn = {pf: _num(data.get(key), None) for pf, key in (('xd(r)', 'dyn_xd'), ('xq(r)', 'dyn_xq'))}
            typ = self.type_of('TypSym', f'Type of {label}', {
                'sgn(r)': s, 'ugn(r)': kv, 'cosn(r)': _get(g, 'cos_phi', 0.85) or 0.85, 'xdss(r)': x2, 'xdsss(r)': x2, 'rstr(r)': _get(g, 'rdss_ohm') * s / kv ** 2,
                **{a: v for a, v in dyn.items() if v}})
            lo, hi = _get(g, 'min_q_mvar', 0.0), _get(g, 'max_q_mvar', 0.0)
            limited = hi > lo and abs(lo) < 1e5 and abs(hi) < 1e5
            e = self.element('ElmSym', g, {
                'typ_id(p)': typ, 'ngnum(i)': 1, 'i_mot(i)': 0, 'pgini(r)': p, 'qgini(r)': q, 'usetp(r)': _get(g, 'vm_pu', 1.0), 'phiini(r)': 0.0, 'av_mode(a:10)': 'constv',
                'ip_ctrl(i)': int(bool(_get(g, 'slack'))), 'iqtype(i)': 0, 'q_min(r)': lo / s if limited else -1.0, 'q_max(r)': hi / s if limited else 1.0, 'outserv(i)': int(not _on(g))}, f'Generator {i}')
            self.connect(e, [g['bus']], label)
            self.count('synchronous generators')
            self.note('Synchronous generators have their ratings, voltage set point and subtransient data; enter the other machine data and the controllers for dynamic studies in PowerFactory.')

    def compensators(self):
        for i, s in self.rows('ssc'):
            hi, lo = _get(s, 'q_max_mvar', 0.0), _get(s, 'q_min_mvar', 0.0)
            rating = max(abs(hi), abs(lo))
            held = str(s['controllable']).lower() not in ('false', '0', '0.0') if 'controllable' in s.index else True
            given = self.solved.get('ssc', {}).get(int(i))                  # a plant controller sets the reactive power
            self.static_generator(s, 0.0, given or 0.0, rating or 100.0, self.label(s), s['bus'], None, _get(s, 'set_vm_pu', 1.0) if held and given is None else None,
                                  (-abs(lo), abs(hi)) if rating else None, on=_on(s))
            self.count('STATCOMs')
            self.note('STATCOMs are static generators without active power that hold the voltage of their busbar.' if given is None
                      else f'"{self.label(s)}" is a static generator with the reactive power the plant controller gives it in the load flow.')
        for i, s in self.rows('svc'):
            held = bool(s['controllable']) if 'controllable' in s.index else True
            self.static_generator(s, 0.0, 0.0, 100.0, self.label(s), s['bus'], None, _get(s, 'set_vm_pu', 1.0) if held else None, on=_on(s))
            self.count('SVCs')
            self.note(f'SVC "{self.label(s)}" is a static generator that holds the voltage of its busbar; its rating of 100 MVA is a placeholder, and its limits must be entered.')

    def load(self, row, label, bus, p, q, on, z=(0.0, 0.0), i=(0.0, 0.0)):
        """A load with the shares of constant impedance and constant current of P and Q (per unit)."""
        zi = [round(min(max(v, 0.0), 1.0), 9) for v in (z[0], i[0], z[1], i[1])]
        # exponents 0, 1, 2: constant power, constant current, constant impedance; without a type PowerFactory takes constant impedance
        typ = self.type_of('TypLod', 'Constant power' if not any(zi) else 'Voltage-dependent load', {
            'systp(i)': 0, 'phtech(i)': 0, 'aP(r)': 1 - zi[0] - zi[1], 'bP(r)': zi[1], 'kpu0(r)': 0, 'kpu1(r)': 1, 'kpu(r)': 2,
            'aQ(r)': 1 - zi[2] - zi[3], 'bQ(r)': zi[3], 'kqu0(r)': 0, 'kqu1(r)': 1, 'kqu(r)': 2})
        e = self.element('ElmLod', row, {'typ_id(p)': typ, 'mode_inp(a:3)': 'PQ', 'plini(r)': p, 'qlini(r)': q, 'scale0(r)': 1.0, 'i_scale(i)': 0,
                                         'outserv(i)': int(not on)}, 'Load', label)
        self.connect(e, [bus], label)

    def loads(self):
        for i, l in self.rows('load'):
            k = _get(l, 'scaling', 1.0)
            both = [_get(l, f'const_{w}_percent', 0.0) for w in 'zi']
            share = [(_get(l, f'const_{w}_p_percent', both[n]) / 100, _get(l, f'const_{w}_q_percent', both[n]) / 100) for n, w in enumerate('zi')]
            self.load(l, self.label(l), l['bus'], _get(l, 'p_mw') * k, _get(l, 'q_mvar') * k, _on(l), *share)
            self.count('loads')
        for i, l in self.rows('asymmetric_load'):
            p, q = (sum(_get(l, f'{v}_{ph}_{u}') for ph in 'abc') * _get(l, 'scaling', 1.0) for v, u in (('p', 'mw'), ('q', 'mvar')))
            self.load(l, self.label(l), l['bus'], p, q, _on(l))
            self.note('Asymmetric generators and loads are exported with their total power, the same in every phase.')
            self.count('loads')
        for i, m in self.rows('motor'):
            p = _get(m, 'pn_mech_mw') / max(_get(m, 'efficiency_percent', 100.0), 1.0) * 100 * _get(m, 'loading_percent', 100.0) / 100 * _get(m, 'scaling', 1.0)
            pf = min(max(_get(m, 'cos_phi', 0.9), 0.01), 1.0)
            self.load(m, self.label(m), m['bus'], p, p * math.tan(math.acos(pf)), _on(m))
            self.count('motors')
            self.note('Motors are exported as loads with their power; replace them by asynchronous machines for short-circuit and starting studies.')
        for table in ('ward', 'xward'):
            for i, w in self.rows(table):
                label = self.label(w)
                fixed, square = (_get(w, 'ps_mw'), _get(w, 'qs_mvar')), (_get(w, 'pz_mw'), _get(w, 'qz_mvar'))
                if all(a * b >= 0 for a, b in zip(fixed, square)):                # one load with the shares of both parts
                    self.load(w, label, w['bus'], fixed[0] + square[0], fixed[1] + square[1], _on(w), [b / (a + b) if a + b else 0.0 for a, b in zip(fixed, square)])
                else:
                    self.load(w, label, w['bus'], *fixed, _on(w))
                    self.load(w, f'{label} constant Z', w['bus'], *square, _on(w), (1.0, 1.0))
                self.count('ward equivalents')
                if table == 'xward':
                    self.note(f'Extended ward "{label}": only its loads are exported, not the voltage source behind its impedance.')

    def shunts(self):
        for i, s in self.rows('shunt'):
            label, kv = self.label(s), _get(s, 'vn_kv', 0.0) or _num(self.net.bus.vn_kv.at[s['bus']])
            p, q, n, top = _get(s, 'p_mw'), _get(s, 'q_mvar'), _get(s, 'step', 1.0), _get(s, 'max_step', 1.0)
            if 'step_dependency_table' in s.index and s['step_dependency_table'] in (True, 1):
                p, q = self._shunt_step(s, p, q)
                n = top = 1
                self.note(f'"{label}": the table of the steps is not exported; the file has the reactive power of the present step.')
            elif abs(n - round(n)) > 1e-6:
                p, q, n, top = p * n, q * n, 1, 1
            size = p * p + q * q
            if not size:
                self.note(f'"{label}" has no reactive power and is left out.')
                continue
            fields = {'systp(i)': 0, 'ctech(i)': 0, 'ushnm(r)': kv, 'ncapx(i)': max(round(top), round(n), 1), 'ncapa(i)': round(n), 'outserv(i)': int(not _on(s))}
            if q >= 0:
                fields.update({'shtype(i)': 1, 'qrean(r)': q, 'rrea(r)': kv ** 2 * p / size, 'xrea(r)': kv ** 2 * q / size, 'grea(r)': q / p if p > 0 else 0.0})
            else:
                fields.update({'shtype(i)': 2, 'qcapn(r)': -q, 'bcap(r)': -q / kv ** 2 * 1e6, 'gparac(r)': p / kv ** 2 * 1e6, 'tandc(r)': p / -q})
            e = self.element('ElmShnt', s, fields, f'Shunt {i}')
            self.connect(e, [s['bus']], label)
            self.count('shunt reactors' if q >= 0 else 'capacitors and filters')
            if q < 0 and 'filter' in label.lower():
                self.note(f'"{label}" is exported as a capacitor bank of {-q:g} Mvar; enter its tuning for harmonic studies.')

    def transformer_charging(self):
        """A negative no-load current is the charging of a branch from a test network. PowerFactory has no such
        value; half of it goes into the file as a capacitor at each side."""
        for i, t in self.rows('trafo'):
            i0, pfe = _get(t, 'i0_percent'), _get(t, 'pfe_kw') / 1000.0
            q = math.sqrt(max((i0 / 100.0 * _get(t, 'sn_mva', 1.0)) ** 2 - pfe ** 2, 0.0)) * (int(_get(t, 'parallel', 1) or 1))
            if i0 >= 0 or not q:
                continue
            on = _on(t) and not any(('t', int(i), int(t[side])) in self.open_ends for side in ('hv_bus', 'lv_bus'))
            for side in ('hv', 'lv'):
                kv, name = _get(t, f'vn_{side}_kv'), f'{self.label(t)} charging {side.upper()}'
                e = self.element('ElmShnt', t, {
                    'systp(i)': 0, 'ctech(i)': 0, 'ushnm(r)': kv, 'ncapx(i)': 1, 'ncapa(i)': 1, 'outserv(i)': int(not on), 'shtype(i)': 2,
                    'qcapn(r)': q / 2, 'bcap(r)': q / 2 / kv ** 2 * 1e6, 'gparac(r)': 0.0, 'tandc(r)': 0.0}, f'Charging {i} {side}', name=name)
                self.connect(e, [t[f'{side}_bus']], name)
            self.note('Some transformers supply reactive power in the diagram (a negative no-load current, from test network data); '
                      'the file has capacitors at both sides for it.')

    def _shunt_step(self, s, p, q):
        table = self.net.get('shunt_characteristic_table')
        try:
            t = table[(table['id_characteristic'] == s['id_characteristic_table']) & (table['step'] == s['step'])]
            return float(t['p_mw'].iloc[0]), float(t['q_mvar'].iloc[0])
        except (KeyError, IndexError, TypeError):
            return p * _get(s, 'step', 1.0), q * _get(s, 'step', 1.0)

    def impedances(self):
        for i, z in self.rows('impedance'):
            r, x, back_r, back_x = _get(z, 'rft_pu'), _get(z, 'xft_pu'), _get(z, 'rtf_pu', _get(z, 'rft_pu')), _get(z, 'xtf_pu', _get(z, 'xft_pu'))
            e = self.element('ElmZpu', z, {
                'Sn(r)': _get(z, 'sn_mva', 1.0), 'r_pu(r)': r, 'x_pu(r)': x, 'r_pu_ji(r)': back_r, 'x_pu_ji(r)': back_x,
                'r0_pu(r)': _get(z, 'rft0_pu', r), 'x0_pu(r)': _get(z, 'xft0_pu', x), 'r0_pu_ji(r)': _get(z, 'rtf0_pu', back_r), 'x0_pu_ji(r)': _get(z, 'xtf0_pu', back_x),
                'gi_pu(r)': _get(z, 'gf_pu'), 'bi_pu(r)': _get(z, 'bf_pu'), 'gj_pu(r)': _get(z, 'gt_pu'), 'bj_pu(r)': _get(z, 'bt_pu'),
                'gi0_pu(r)': _get(z, 'gf0_pu'), 'bi0_pu(r)': _get(z, 'bf0_pu'), 'gj0_pu(r)': _get(z, 'gt0_pu'), 'bj0_pu(r)': _get(z, 'bt0_pu'), 'outserv(i)': int(not _on(z))}, f'Impedance {i}')
            self.connect(e, [z['from_bus'], z['to_bus']], self.label(z))
            self.count('impedances')

    def couplers(self):
        for i, s in self.rows('switch'):
            if s['et'] != 'b':
                continue
            e = self.element('ElmCoup', s, {'on_off(i)': int(bool(s['closed'])), 'aUsage(a:4)': _USAGE.get(str(s['type']), 'cbk'), 'nphase(i)': 3, 'nneutral(i)': 0}, f'Switch {i}')
            self.connect(e, [s['bus'], s['element']], self.label(s) or f'Switch {i}')
            self.count('switches between busbars')

    def links(self):
        for i, d in self.rows('dcline'):
            label, p = self.label(d), _get(d, 'p_mw')
            arrives = p * (1 - _get(d, 'loss_percent') / 100) - _get(d, 'loss_mw')
            for end, bus, power, vm in (('from', d['from_bus'], -p, _get(d, 'vm_from_pu', 1.0)), ('to', d['to_bus'], arrives, _get(d, 'vm_to_pu', 1.0))):
                self.static_generator(d, power, 0.0, abs(p) or 1.0, f'{label} {end}', bus, None, vm, on=_on(d))
            self.count('DC links')
            self.note(f'DC link "{label}" is exported as two static generators with its power at both ends.')
        self.converters()
        for table, word in (('bus_dc', 'DC busbars'), ('line_dc', 'DC cables'), ('load_dc', 'DC loads'), ('source_dc', 'DC sources'),
                            ('b2b_vsc', 'back-to-back converters'), ('bi_vsc', 'bipolar converters'), ('tcsc', 'TCSCs')):
            n = len(self.rows(table))
            if n and not (table in ('bus_dc', 'line_dc') and len(self.rows('vsc'))):
                self.note(f'NOT in the file: {n} {word}. Add them in PowerFactory; the load flows will differ until then.')

    def converters(self):
        """A converter (VSC) is what the AC network sees of it: the grid it forms, or a generator with the power of the load flow."""
        rows = self.rows('vsc')
        for i, d in rows:
            label = self.label(d)
            p, q = (self.solved.get('vsc') or {}).get(int(i), (0.0, 0.0))            # taken from the AC network
            s, vm = max(math.hypot(p, q), 1.0), _get(d, 'control_value_ac', 1.0)
            if str(d['control_mode_ac']) == 'slack':
                e = self.element('ElmXnet', d, {'snss(r)': 1.1 * s, 'rntxn(r)': 0.1, 'z2tz1(r)': 1.0, 'snssmin(r)': 1.1 * s, 'rntxnmin(r)': 0.1, 'z2tz1min(r)': 1.0,
                                                'bustp(a:2)': 'SL', 'usetp(r)': vm, 'phiini(r)': 0.0, 'outserv(i)': int(not _on(d))}, 'Converter', label)
                self.connect(e, [d['bus']], label)
                self.note(f'Converter "{label}" forms the grid at its busbar: it is an external grid in the file, with 1.1 times its power as short-circuit power. Enter the data of the manufacturer.')
            else:
                self.static_generator(d, -p, -q, s, label, d['bus'], None, vm if str(d['control_mode_ac']) == 'vm_pu' else None, on=_on(d))
            self.count('converters (VSC)')
        if len(rows):
            self.note('Converters (VSC) are in the file with the power they exchange with the AC network, so both AC sides have the load flow of Electrisim. '
                      f'The DC side is not in the file: {len(self.rows("bus_dc"))} DC busbars and {len(self.rows("line_dc"))} DC cables.')

    def run(self, payload):
        self.buses()
        for step in (self.grids, self.lines, self.transformers, self.transformers3w, lambda: self.static_generators(payload), lambda: self.machines(payload),
                     self.compensators, self.loads, self.shunts, self.transformer_charging, self.impedances, self.couplers, self.links):
            step()
        return self.dgs.text()


def solve(net, in_data, buses):
    """The load flow of the app. Returns False when it did not converge."""
    import pandapower_electrisim as el
    el.powerflow(net, 'nr', True, 'dc', False, in_data, buses)
    return bool(getattr(net, 'converged', False)) and len(net.res_bus) and bool(net.res_bus.vm_pu.notna().any())


def comparison(net, label):
    """The results to compare with PowerFactory's load flow: summary and table. label: names in the file by (table, row)."""
    vm = net.res_bus.vm_pu.dropna()
    vm = vm[[('bus', int(i)) in label for i in vm.index]]                       # without the helper busbars of the solver
    grid = net.res_ext_grid
    losses = sum(float(getattr(net, f'res_{t}').pl_mw.sum()) for t in ('line', 'trafo', 'trafo3w') if len(getattr(net, t)))
    check = {'grid_p_mw': round(float(grid.p_mw.sum()), 3), 'grid_q_mvar': round(float(grid.q_mvar.sum()), 3), 'losses_mw': round(losses, 3),
             'vm_min': round(float(vm.min()), 5), 'vm_max': round(float(vm.max()), 5)}
    rows = [['Element', 'Quantity', 'Electrisim', 'Unit'],
            ['External grids', 'P delivered to the network', check['grid_p_mw'], 'MW'], ['External grids', 'Q delivered to the network', check['grid_q_mvar'], 'Mvar'],
            ['Lines and transformers', 'P losses', check['losses_mw'], 'MW']]
    rows += [[label['bus', int(i)], 'Voltage', round(float(v), 5), 'pu'] for i, v in vm.items()]
    for table, side, word in (('line', 'from', 'P at the first end'), ('trafo', 'hv', 'P at the HV side')):
        for i, r in getattr(net, f'res_{table}').iterrows():
            name = label.get((table, int(i)))
            if name and math.isfinite(_num(r[f'p_{side}_mw'], math.nan)):
                rows.append([name, word, round(float(r[f'p_{side}_mw']), 4), 'MW'])
                rows.append([name, 'Loading', round(_num(r['loading_percent']), 2), '%'])
    return check, '\r\n'.join(';'.join(str(c) for c in r) for r in rows) + '\r\n'


def build_network(in_data, frequency):
    import pandapower_electrisim as el
    net = el.electrisim_empty_network(f_hz=frequency)
    buses = el.create_busbars(in_data, net)
    el.create_other_elements(in_data, net, None, buses)
    return net, buses


def _reference(net, elements):
    """A network without an external grid needs a reference machine; the load flow takes the same one."""
    import pandapower_electrisim as el
    el._electrisim_auto_island_slack(net, elements)


def _positions(net, solved):
    """Takes over the tap positions and shunt steps the load flow has set. Returns whether one differs."""
    moved = False
    for table, column in (('trafo', 'tap_pos'), ('trafo3w', 'tap_pos'), ('shunt', 'step')):
        for i in net[table].index.intersection(solved[table].index):
            old, new = _num(net[table].at[i, column], None), _num(solved[table].at[i, column], None)
            if new is not None and old != new:
                net[table].at[i, column] = new
                moved = True
    return moved


# elements of the diagram that become rows of the network; the others are for OpenDSS or have no electrical data
_KNOWN = ('Bus', 'External Grid', 'Generator', 'Static Generator', 'Wind Turbine', 'Asymmetric Static Generator', 'Transformer', 'Three Winding Transformer', 'Shunt Reactor', 'Capacitor',
          'Load', 'Asymmetric Load', 'Impedance', 'Ward', 'Extended Ward', 'Motor', 'Storage', 'SVC', 'SSC', 'TCSC', 'DC Bus', 'Load DC', 'Source DC', 'Switch', 'VSC', 'B2B VSC', 'DC Line', 'Line',
          'PVSystem', 'Line DC')


def _left_out(ex, elements):
    """Names the elements that the network of the load flow does not have."""
    kinds = {}
    for v in elements.values():
        kind = re.sub(r'\d+$', '', str(v['typ'])).strip()
        kinds[kind] = kinds.get(kind, 0) + 1
    for kind, n in kinds.items():
        if kind in ('ParkController', 'PlantSupervisoryController'):
            ex.note('Plant controllers are not in the file; the generators have the set points of the load flow.')
        elif kind not in _KNOWN:
            ex.note(f'NOT in the file: {n} x {kind}. The export covers the three-phase elements of the pandapower studies.')


def export(params, in_data):
    """params: {typ, frequency, project, coordinates: {bus name: [lat, lng]}}; in_data: the elements of the diagram."""
    elements = {k: v for k, v in in_data.items() if isinstance(v, dict) and v is not params and v.get('typ') and k != 'powerfactory_export_params'}
    if not any(str(v['typ']).startswith('Bus') for v in elements.values()):
        raise ValueError('The diagram has no busbars, so there is nothing to export.')
    frequency = _num(params.get('frequency'), 50.0) or 50.0
    net, buses = build_network(elements, frequency)
    _reference(net, elements)
    payload = {str(v.get('name')): v for v in elements.values()}
    names = {n: v.get('userFriendlyName') for n, v in payload.items() if v.get('userFriendlyName')}
    given = params.get('coordinates') if isinstance(params.get('coordinates'), dict) else {}
    coordinates = {str(k): [float(v[0]), float(v[1])] for k, v in given.items()
                   if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)}
    project = plain(params.get('project') or '') or 'Electrisim'
    # The load flow first: it sets the reactive power of generators with capability curves, set point modes and park controllers.
    # It runs on a network of its own, because it adds helper elements.
    solved, flows = None, {}
    try:
        solved, solved_buses = build_network(elements, frequency)
        if solve(solved, elements, solved_buses):
            flows = {t: {int(i): (float(r.p_mw), float(r.q_mvar)) for i, r in solved[f'res_{t}'].iterrows() if math.isfinite(r.p_mw) and math.isfinite(r.q_mvar)}
                     for t in ('sgen', 'gen', 'vsc') if len(solved[f'res_{t}'])}
            kinds = getattr(solved, '_electrisim_ssc_info', None) or {}
            flows['ssc'] = {int(i): -float(r.q_mvar) for i, r in solved.res_ssc.iterrows() if (kinds.get(int(i)) or {}).get('model') == 'supervised' and math.isfinite(r.q_mvar)}
        else:
            solved = None
    except Exception as err:                                                     # the file is useful without it
        print(f'PowerFactory export: the load flow failed ({err})')
        solved = None
    moved = _positions(net, solved) if solved is not None else False
    ex = Export(net, names, coordinates, project, flows)
    if moved:
        ex.note('Tap positions and steps of shunts are those of the load flow, which controls some of them.')
    text = ex.run(payload)
    _left_out(ex, elements)
    # the names in the file, by the row they come from, for the table of the load flow
    label = {}
    for table, cls in (('bus', 'ElmTerm'), ('line', 'ElmLne'), ('trafo', 'ElmTr2')):
        for (i, _), row in zip(ex.rows(table), ex.dgs.tables.get(cls, {'rows': []})['rows']):
            label[table, int(i)] = row['loc_name(a:40)']
    check, table = comparison(solved, label) if solved is not None else (None, '')
    ex.notes[:0] = [str(w) for w in getattr(net, 'warnings', None) or [] if 'reference (slack)' in str(w)][:1]
    if check is None:
        ex.note('The load flow of this network did not converge in Electrisim, so there are no values to compare with.')
    if coordinates:
        ex.note('Busbars have their coordinates; PowerFactory can draw them on a geographic diagram.')
    ex.note('The file has no single line diagram; draw it in PowerFactory with the Diagram Layout Tool.')
    stem = re.sub(r'[^A-Za-z0-9_-]+', '-', project).strip('-').lower() or 'electrisim'
    return {'dgs': text, 'check': check, 'check_csv': table, 'counts': ex.counts, 'notes': ex.notes, 'file_name': stem[:60]}
