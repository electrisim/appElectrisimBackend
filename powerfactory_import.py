# -*- coding: utf-8 -*-
"""Import of a DIgSILENT PowerFactory network from a DGS file (ASCII): the counterpart of powerfactory_export.py.

read(text) returns a pandapower network, which app.py turns into a diagram the way it does for a pandapower script, with
notes for the user in net.electrisim_import_notes. Attribute names and their meaning are those of the PowerFactory classes.

What the file has and a single line diagram for calculations does not need is simplified, and said in the notes:

* closed breakers in the cubicles are not drawn; an open one opens the end of its line or transformer;
* the internal nodes of a detailed switching bay become one busbar when closed switches connect them;
* types become the data of their elements.

samples/test_powerfactory_import.py checks every element against a pandapower network with the same data, and reads the
files powerfactory_export.py writes. When a file has load flow results of PowerFactory, report() compares them with ours.
"""
import csv
import io
import json
import math
import re

import networkx as nx
import numpy as np
import pandapower as pp
from pandapower import topology as top

SQ3 = math.sqrt(3.0)
SWITCH_TYPES = {'cbk': 'CB', 'sdc': 'LBS', 'swt': 'LS', 'dct': 'DS'}
CATEGORIES = {'wgen': 'WP', 'wind': 'WP', 'pv': 'PV', 'stg': 'BESS', 'bat': 'BESS'}
# Classes a load flow does not need, or that belong to others and are read with them
_SILENT = ('ElmNet', 'ElmZone', 'ElmArea', 'ElmSubstat', 'ElmTrfstat', 'ElmSite', 'ElmBay', 'ElmFeeder', 'ElmRoute', 'ElmBmu', 'ElmCircuit',
           'ElmOwner', 'ElmOperator', 'ElmLnesec', 'ElmTow', 'ElmCabsys', 'ElmTerm', 'ElmGndswt', 'ElmGrp')
_CONTROL = ('ElmStactrl', 'ElmSecctrl', 'ElmTapctrl', 'ElmTr2ctrl', 'ElmDsl', 'ElmComp', 'ElmPhi__pll', 'ElmQdsl', 'ElmMdm__X')
_WORDS = {'ElmTr4': 'four-winding transformers', 'ElmTrb': 'booster transformers', 'ElmVoltreg': 'step voltage regulators', 'ElmTrmult': 'multi-winding transformers',
          'ElmRec': 'rectifiers (thyristor)', 'ElmRecmono': 'rectifiers (thyristor)', 'ElmInv': 'inverters (thyristor)', 'ElmVscmono': 'converters', 'ElmDcubi': 'DC converters',
          'ElmFilter': 'harmonic filters', 'ElmNec': 'neutral earthing elements', 'ElmTcsc': 'TCSCs', 'ElmUpfc': 'UPFCs', 'ElmSssc': 'SSSCs', 'ElmIac': 'AC current sources',
          'ElmSfc': 'static frequency converters', 'ElmBattery': 'DC batteries', 'ElmSoffswt': 'soft open points', 'ElmHvdclcc': 'HVDC links (LCC)', 'ElmMdm': 'machines in the d-q model'}


class NotReadable(ValueError):
    """The text is no DGS file this can read; the message is for the user."""


class Obj:
    """One row of a table."""
    __slots__ = ('cls', 'id', 'data')

    def __init__(self, cls, ident, data):
        self.cls, self.id, self.data = cls, ident, data

    @property
    def name(self):
        return str(self.data.get('loc_name') or '').strip()

    def has(self, key):
        return self.data.get(key) not in (None, '')

    def num(self, key, default=0.0):
        value = self.data.get(key)
        return value if isinstance(value, float) and math.isfinite(value) else default

    def text(self, key, default=''):
        value = self.data.get(key)
        return default if value in (None, '') else str(value)

    def vector(self, key):
        size = int(self.num(f'{key}:SIZEROW'))
        return [self.num(f'{key}:{i}') for i in range(size)]


def _number(text):
    """A number with decimal point or comma (PowerFactory writes what the settings of the computer say)."""
    try:
        return float(text.replace(',', '.'))
    except ValueError:
        return None


def parse(text):
    """{class: [Obj]} of a DGS file."""
    text = str(text or '').lstrip('\ufeff')
    if '$$' not in text:
        if text.lstrip()[:5].lower() == '<?xml':
            raise NotReadable('This is a DGS file in XML format. In PowerFactory, export it as "ASCII File (*.dgs)" and import that.')
        raise NotReadable('This is no DGS file in text format: it has no tables that start with "$$". A PowerFactory project (.pfd) cannot be read. '
                          'In PowerFactory, choose File > Export > DGS Format, "ASCII File (*.dgs)", and import that file.')
    tables, cls, head = {}, None, []
    for cells in csv.reader(io.StringIO(text), delimiter=';', quotechar='"', skipinitialspace=False):
        if not cells or not ''.join(cells).strip():
            continue
        first = cells[0].strip()
        if first.startswith('*'):               # a comment
            continue
        if first.startswith('$$'):
            cls = first[2:].strip()
            head = []
            for cell in cells[1:]:
                m = re.match(r'\s*(.+?)\s*\((\w+)[^)]*\)\s*$', cell)
                head.append((m.group(1), m.group(2)[0]) if m else (cell.strip(), 'a'))
            tables.setdefault(cls, [])
            continue
        if cls is None:
            continue
        data = {}
        for (key, kind), cell in zip(head, cells):
            cell = cell.strip()
            if kind in 'rid':
                data[key] = _number(cell) if cell else None
            else:
                data[key] = cell or None
        ident = str(data.get('ID') or data.get('FID') or f'{cls}-{len(tables[cls])}')
        if str(data.get('OP') or '').upper() == 'D':     # a difference file: this object is deleted
            continue
        tables[cls].append(Obj(cls, ident, data))
    if not tables.get('ElmTerm'):
        raise NotReadable('The file has no busbars (table ElmTerm). Export the grid from PowerFactory with a DGS export definition that contains the network elements and their types.')
    return tables


class Groups:
    """Terminals that closed switches make one busbar."""

    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)


class Import:
    def __init__(self, text):
        self.tables = parse(text)
        self.by_id = {}
        for objects in self.tables.values():
            for o in objects:
                self.by_id[o.id] = o
                foreign = str(o.data.get('FID') or '')
                if foreign:
                    self.by_id.setdefault(foreign, o)
        nets = self.of('ElmNet')
        self.f = next((n.num('frnom') for n in nets if n.num('frnom') > 0), 50.0)
        self.net = pp.create_empty_network(name=nets[0].name if nets else '', f_hz=self.f)
        self.lists, self.notes, self.attributes, self.names = {}, [], {}, {}
        self.slack, self.reference = [], []
        self.types = {'line': {}, 'trafo': {}}      # row -> name of the type
        self.machines = []          # (rated power, table, row) of what can take over the balance

    # ---- helpers

    def of(self, *classes):
        return [o for cls in classes for o in self.tables.get(cls, [])]

    def ref(self, obj, key):
        value = obj.data.get(key)
        if value is None:
            return None
        text = str(value)
        return self.by_id.get(text) or self.by_id.get(text.lstrip('#'))

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def list(self, text, name):
        """A note with the names it is about; ``text`` has {n} for their number and {names} for them."""
        names = self.lists.setdefault(text, [])
        if name not in names:
            names.append(name)

    def unique(self, table, name):
        """Element names repeat in PowerFactory; the diagram tells its elements apart by them."""
        used = self.names.setdefault(table, set())
        base, n, new = name or table, 1, name or table
        while new in used:
            n += 1
            new = f'{base} ({n})'
        used.add(new)
        return new

    def attribute(self, table, index, **values):
        """Diagram attributes the import has no column for."""
        self.attributes.setdefault(table, {}).setdefault(int(index), {}).update({k: v for k, v in values.items() if v is not None})

    @staticmethod
    def on(obj):
        return obj.num('outserv') != 1

    # ---- the network graph

    def connections(self):
        """self.ends[object id] = {side: (terminal id, closed)}"""
        closed_at = {}
        for s in self.of('StaSwitch'):
            place = str(s.data.get('fold_id'))
            closed_at[place] = closed_at.get(place, True) and s.num('on_off', 1.0) != 0 and s.num('isclosed', 1.0) != 0
        self.ends = {}
        for c in self.of('StaCubic'):
            element, terminal = self.ref(c, 'obj_id'), self.ref(c, 'fold_id')
            if element is None or terminal is None or terminal.cls != 'ElmTerm':
                continue
            sides = self.ends.setdefault(element.id, {})
            side = int(c.num('obj_bus', len(sides)))
            while side in sides:
                side += 1
            sides[side] = (terminal.id, closed_at.get(c.id, True))
        # older files connect an element by bus1, bus2 instead of cubicles
        for objects in self.tables.values():
            for o in objects:
                if o.id in self.ends or o.cls.startswith(('Sta', 'Typ', 'Int', 'Cha')):
                    continue
                sides = {}
                for n, key in enumerate(('bus1', 'bus2', 'bus3')):
                    terminal = self.ref(o, key) if key in o.data else None
                    if terminal is not None and terminal.cls == 'ElmTerm':
                        sides[n] = (terminal.id, True)
                if sides:
                    self.ends[o.id] = sides

    def buses(self):
        terminals = {t.id: t for t in self.of('ElmTerm')}
        self.dc = {i for i, t in terminals.items() if int(t.num('systype')) == 1}
        real = {i for i, t in terminals.items() if int(t.num('iUsage')) == 0}
        groups, merged = Groups(), 0
        couplers = []
        for c in self.of('ElmCoup', 'RelFuse'):
            ends = self.ends.get(c.id, {})
            if len(ends) < 2:
                continue
            (a, a_closed), (b, b_closed) = ends.get(0, (None, 0)), ends.get(1, (None, 0))
            if a is None or b is None or a in self.dc or b in self.dc:
                continue
            closed = c.num('on_off', 1.0) != 0 and a_closed and b_closed and self.on(c)
            couplers.append((c, a, b, closed))
        for c, a, b, closed in couplers:
            if closed and not (a in real and b in real):
                groups.join(a, b)
                merged += 1
        used = {groups.find(t) for ends in self.ends.items() if self.by_id[ends[0]].cls not in ('ElmCoup', 'RelFuse') for t, _ in ends[1].values()}
        used |= {groups.find(i) for i in real}
        members = {}
        for i in terminals:
            if i not in self.dc:
                members.setdefault(groups.find(i), []).append(terminals[i])
        labels = self._labels(terminals)
        self.bus = {}
        where = self._coordinates(terminals)
        dropped = 0
        for root, group in members.items():
            if root not in used:
                dropped += len(group)
                continue
            group.sort(key=lambda t: int(t.num('iUsage')))
            t = group[0]
            kv = t.num('uknom') or t.num('unknom') * SQ3
            if kv <= 0:
                kv = next((g.num('uknom') for g in group if g.num('uknom') > 0), 0.0)
                if kv <= 0:
                    self.list('Busbars without nominal voltage, set to 1 kV: {names}.', t.name)
                    kv = 1.0
            at = next((where[g.id] for g in group if g.id in where), None)
            index = pp.create_bus(self.net, vn_kv=kv, name=self.unique('bus', labels[t.id]), type='b' if int(t.num('iUsage')) == 0 else 'n',
                                  in_service=any(self.on(g) for g in group), geodata=at)
            for g in group:
                self.bus[g.id] = index
        if merged:
            self.note(f'Closed switches of switching bays are not drawn ({merged}): they connect internal nodes, which became part of their busbars.')
        if dropped:
            self.note(f'Internal nodes behind open switches, with nothing connected, are left out ({dropped}).')
        if not self.bus:
            raise NotReadable('The file has DC busbars only; Electrisim imports the AC network.')
        if self.dc:
            self.note(f'NOT IMPORTED: the DC part of the network (DC busbars: {len(self.dc)}, with their lines).')
        for c, a, b, closed in couplers:
            if a in self.bus and b in self.bus and self.bus[a] != self.bus[b]:
                pp.create_switch(self.net, self.bus[a], self.bus[b], et='b', closed=closed, name=self.unique('switch', c.name),
                                 type=SWITCH_TYPES.get(c.text('aUsage'), 'CB'))
        if any(int(t.num('phtech')) not in (0, 1) and t.has('phtech') for t in terminals.values()):
            self.note('Some busbars do not have three phases in PowerFactory. They are imported as three-phase busbars; check unbalanced studies.')

    def _labels(self, terminals):
        """Terminals are called BB, BB1, ... in every substation: then the substation goes into the name."""
        count = {}
        for t in terminals.values():
            count[t.name] = count.get(t.name, 0) + 1

        def station(t):
            place, seen = self.ref(t, 'fold_id'), 0
            while place is not None and seen < 5:
                if place.cls in ('ElmSubstat', 'ElmTrfstat', 'ElmSite'):
                    return place.name
                place, seen = self.ref(place, 'fold_id'), seen + 1
            return ''
        return {i: f'{station(t)} {t.name}'.strip() if count[t.name] > 1 or not t.name else t.name for i, t in terminals.items()}

    def _coordinates(self, terminals):
        """{terminal: (x, y)}: from the single line diagram in the file, else from the GPS coordinates."""
        by_diagram = {}
        for g in self.of('IntGrf'):
            data = self.ref(g, 'pDataObj')
            if data is not None and data.id in terminals and g.has('rCenterX') and g.has('rCenterY'):
                by_diagram.setdefault(str(g.data.get('fold_id')), {})[data.id] = (g.num('rCenterX'), g.num('rCenterY'))
        best = max(by_diagram.values(), key=len, default={})
        if len(best) >= 2 and len(set(best.values())) >= 0.8 * len(best):
            self.where_from = 'diagram'
            return best
        self.where_from = 'gps'
        gps = {}
        for i, t in terminals.items():
            place = t
            for _ in range(4):                  # the coordinates may be those of the substation
                if place is None or (place.num('GPSlat') and place.num('GPSlon')):
                    break
                place = self.ref(place, 'fold_id')
            if place is not None and place.num('GPSlat') and place.num('GPSlon'):
                gps[i] = (place.num('GPSlon'), place.num('GPSlat'))
        return gps if len(set(gps.values())) > 1 else {}

    def places(self, obj, count):
        """Busbar and state of the breaker at every side, or None (and a note) when a side is not connected."""
        ends = self.ends.get(obj.id, {})
        found = [ends.get(side) for side in range(count)]
        if any(e is None or e[0] not in self.bus for e in found):
            if any(e is not None and e[0] in self.dc for e in found):
                return None
            self.list('Not connected in PowerFactory and left out: {names}.', f'{obj.name or obj.id}')
            return None
        return [(self.bus[t], closed) for t, closed in found]

    def open_ends(self, kind, table, index, places):
        """Open breakers at the ends of a branch; with all of them open it is out of service."""
        if not any(closed for _, closed in places):
            self.net[table].at[index, 'in_service'] = False
            return
        for bus, closed in places:
            if not closed:
                pp.create_switch(self.net, bus, index, et=kind, closed=False, type='CB', name=self.unique('switch', f'Breaker {self.net[table].at[index, "name"]}'))

    # ---- elements

    def grids(self):
        for g in self.of('ElmXnet', 'ElmVac'):
            places = self.places(g, 1)
            if not places:
                continue
            (bus, closed), = places
            on, name = self.on(g) and closed, g.name
            kind = g.text('bustp', 'SL').upper()
            if g.cls == 'ElmVac' and int(g.num('itype')) in (2, 3):
                extra = {'r_ohm': g.num('Rext'), 'x_ohm': g.num('Xext') or 1e-6, 'vm_pu': g.num('usetp', 1.0)} if int(g.num('itype')) == 3 else {}
                create, table = (pp.create_xward, 'xward') if extra else (pp.create_ward, 'ward')
                create(self.net, bus, ps_mw=g.num('Pload') - g.num('Pgen'), qs_mvar=g.num('Qload') - g.num('Qgen'), pz_mw=g.num('Pzload'),
                       qz_mvar=g.num('Qzload'), name=self.unique(table, name), in_service=on, **extra)
                continue
            if kind == 'PQ':
                pp.create_sgen(self.net, bus, p_mw=g.num('pgini'), q_mvar=g.num('qgini'), name=self.unique('sgen', name), in_service=on)
                self.list('External networks of type PQ are static generators: {names}.', name)
                continue
            if kind == 'PV':
                index = pp.create_gen(self.net, bus, p_mw=g.num('pgini'), vm_pu=g.num('usetp', 1.0), name=self.unique('gen', name), in_service=on)
                self.machines.append((g.num('snss'), 'gen', index))
                self.list('External networks of type PV are generators: {names}.', name)
                continue
            data = {}
            if g.num('snss') > 0:
                data = {'s_sc_max_mva': g.num('snss'), 'rx_max': g.num('rntxn', 0.1), 's_sc_min_mva': g.num('snssmin') or g.num('snss'),
                        'rx_min': g.num('rntxnmin', g.num('rntxn', 0.1)), 'x0x_max': g.num('x0tx1', 1.0) or 1.0, 'r0x0_max': g.num('r0tx0', 0.1),
                        'x0x_min': g.num('x0tx1min', g.num('x0tx1', 1.0)) or 1.0, 'r0x0_min': g.num('r0tx0min', g.num('r0tx0', 0.1))}
            index = pp.create_ext_grid(self.net, bus, vm_pu=g.num('usetp', 1.0) or 1.0, va_degree=g.num('phiini', g.num('phisetp')),
                                       name=self.unique('ext_grid', name), in_service=on, **{k: data[k] for k in ('s_sc_max_mva', 's_sc_min_mva', 'rx_max', 'rx_min') if k in data})
            for key in ('x0x_max', 'r0x0_max', 'x0x_min', 'r0x0_min'):
                if key in data:
                    self.net.ext_grid.at[index, key] = data[key]
            if on:
                self.slack.append(index)

    def _line_type(self, typ, name):
        """R, X, C per km of a line type in both sequences, or None."""
        if typ is None or typ.cls != 'TypLne':
            return None
        # PowerFactory keeps X and B of a type whose frequency is not that of the grid; pandapower takes C, so C follows B
        to_nf = 1e3 / (2 * math.pi * self.f)            # uS/km -> nF/km at the frequency of the grid
        ratio = (typ.num('frnom') or self.f) / self.f
        c = typ.num('bline') * to_nf or typ.num('cline') * 1000.0 * ratio
        c0 = typ.num('bline0') * to_nf or typ.num('cline0') * 1000.0 * ratio
        over = typ.text('aohl_').lower().startswith('o') or typ.num('cohl_') == 1
        return {'r': typ.num('rline'), 'x': typ.num('xline'), 'c': c, 'g': typ.num('gline'), 'r0': typ.num('rline0'), 'x0': typ.num('xline0'), 'c0': c0, 'over': over,
                'rated': typ.num('sline') or typ.num('InomAir'), 'air': typ.num('InomAir'), 'end': typ.num('rtemp') or 80.0, 'name': typ.name, 'phases': int(typ.num('nlnph', 3.0))}

    def _towers(self):
        """{line id: data} of lines on towers or in cable systems: the matrices PowerFactory calculated for each circuit."""
        found, to_nf = {}, 1e3 / (2 * math.pi * self.f)

        def circuit(typ, n):
            at = f':{n}:{n}'
            if typ is None or not typ.num('X_c1' + at):
                return None
            conductor = self.ref(typ, f'pcond_c:{n}')
            return {'r': typ.num('R_c1' + at), 'x': typ.num('X_c1' + at), 'c': typ.num('B_c1' + at) * to_nf, 'g': 0.0, 'r0': typ.num('R_c0' + at), 'x0': typ.num('X_c0' + at),
                    'c0': typ.num('B_c0' + at) * to_nf, 'over': typ.cls != 'TypCabsys', 'rated': conductor.num('sline') if conductor is not None else 0.0, 'air': 0.0, 'end': 80.0,
                    'name': typ.name, 'phases': 3}
        for tower in self.of('ElmTow', 'ElmCabsys'):
            circuits = []
            for g in range(max(int(tower.num('pGeo:SIZEROW', 1.0)), 1)):
                typ = self.ref(tower, f'pGeo:{g}') or self.ref(tower, 'typ_id')
                circuits += [circuit(typ, n) for n in range(max(int(typ.num('nlcir', 1.0)), 1))] if typ is not None else []
            for n in range(int(tower.num('plines:SIZEROW'))):
                line = self.ref(tower, f'plines:{n}')
                if line is not None and n < len(circuits) and circuits[n]:
                    found[line.id] = circuits[n]
        for l in self.of('ElmLne'):
            typ = self.ref(l, 'typ_id')
            if typ is not None and typ.cls in ('TypTow', 'TypCabsys') and l.id not in found:
                data = circuit(typ, 0)
                if data:
                    found[l.id] = data
        return found

    def lines(self):
        sections, towers = {}, self._towers()
        for s in self.of('ElmLnesec'):
            sections.setdefault(str(s.data.get('fold_id')), []).append(s)
        for l in self.of('ElmLne'):
            places = self.places(l, 2)
            if not places:
                continue
            name = l.name
            (a, _), (b, _) = places
            parts = [(s.num('dline', 1.0), self._line_type(self.ref(s, 'typ_id'), name)) for s in sections.get(l.id, [])]
            parts = [p for p in parts if p[0] > 0 and p[1]]
            length = l.num('dline', 1.0)
            if parts:                               # sections of different types: the line with the same total impedance
                length = sum(km for km, _ in parts)
                t = dict(parts[0][1])
                for key in ('r', 'x', 'c', 'g', 'r0', 'x0', 'c0'):
                    t[key] = sum(km * part[key] for km, part in parts) / length
                t['rated'] = min((part['rated'] for _, part in parts if part['rated']), default=0.0)
                if len({part['name'] for _, part in parts}) > 1:
                    t['name'] = None
                    self.list('Lines with sections of different types are one line with the same total impedance: {names}.', name)
            else:
                t = self._line_type(self.ref(l, 'typ_id'), name) or towers.get(l.id)
            if t is None and l.has('R1') and l.has('X1') and length > 0:    # calculated by PowerFactory from a tower or cable system
                t = {'r': l.num('R1') / length, 'x': l.num('X1') / length, 'c': l.num('C1') / length * 1000.0, 'g': 0.0, 'r0': l.num('R0') / length, 'x0': l.num('X0') / length,
                     'c0': l.num('C0') / length * 1000.0, 'over': True, 'rated': l.num('Inom'), 'air': 0.0, 'end': 80.0, 'name': None, 'phases': 3}
            if t is None:
                kv = float(self.net.bus.vn_kv.at[a])
                t = {'r': 0.1, 'x': 0.4 if kv > 30 else 0.35, 'c': 9.0, 'g': 0.0, 'r0': 0.3, 'x0': 1.2, 'c0': 5.0, 'over': True, 'rated': 0.0, 'air': 0.0, 'end': 80.0, 'name': None, 'phases': 3}
                self.list('ENTER THE DATA of these lines: the file has no line type for them (their impedance comes from a tower, a cable system or a missing type). '
                          'They have typical overhead line values: {names}.', name)
            if length <= 0 or (not t['r'] and not t['x']):
                if a != b:
                    pp.create_switch(self.net, a, b, et='b', closed=self.on(l) and all(c for _, c in places), name=self.unique('switch', name), type='CB')
                    self.list('Lines without length or impedance are closed switches: {names}.', name)
                continue
            if a == b:
                self.list('Lines with both ends at one busbar are left out: {names}.', name)
                continue
            rated = t['air'] if l.num('inAir') == 1 and t['air'] and not t['over'] else t['rated']
            if not rated or rated >= 99:                        # not entered, or a placeholder
                self.list('Lines without a rated current; their loading is shown as 0 %: {names}.', name)
                rated = rated or 99999.0
            if t.get('phases', 3) != 3:
                self.list('Lines that do not have three phases are three-phase lines here: {names}.', name)
            index = pp.create_line_from_parameters(
                self.net, a, b, length_km=length, r_ohm_per_km=t['r'], x_ohm_per_km=t['x'], c_nf_per_km=t['c'], g_us_per_km=t['g'], max_i_ka=rated,
                df=l.num('fline', 1.0) or 1.0, parallel=max(int(l.num('nlnum', 1.0)), 1), type='ol' if t['over'] else 'cs', name=self.unique('line', name),
                in_service=self.on(l), r0_ohm_per_km=t['r0'] or 3 * t['r'], x0_ohm_per_km=t['x0'] or 3 * t['x'], c0_nf_per_km=t['c0'] or t['c'], endtemp_degree=t['end'])
            if t['name']:
                self.types['line'][index] = t['name']
            self.open_ends('l', 'line', index, places)

    @staticmethod
    def _group(high, low, hours):
        """'YNd5' of the windings and the clock number."""
        return f'{high}{low.lower()}{int(round(hours)) % 12}'

    @staticmethod
    def _angle(degrees):
        """Between -180 and 180: 355 instead of -5 degrees misleads the start of the load flow in a loop."""
        turned = degrees % 360.0
        return turned - 360.0 if turned > 180.0 else turned

    @staticmethod
    def _part(vkr, vk):
        """The resistive part, no larger than the whole."""
        return math.copysign(min(abs(vkr), abs(vk)), vkr)

    @staticmethod
    def _measured(o, position, lowest):
        """The row of the tap table (measurement report) for the present position, or None when the transformer does not use one."""
        rows, columns = int(o.num('mTaps:SIZEROW')), int(o.num('mTaps:SIZECOL'))
        row = position - lowest
        if columns < 4 or not 0 <= row < rows or (o.has('iTaps') and o.num('iTaps') != 1):
            return None
        return [o.num(f'mTaps:{row}:{c}') for c in range(columns)]

    def transformers(self):
        for o in self.of('ElmTr2'):
            places, t, name = self.places(o, 2), self.ref(o, 'typ_id'), o.name
            if not places:
                continue
            if t is None or t.cls != 'TypTr2' or t.num('strn') <= 0:
                self.list('Transformers without a type are left out: {names}.', name)
                continue
            (hv, _), (lv, _) = places
            s, vk = t.num('strn'), t.num('uktr')
            vkr = t.num('uktrr') if t.has('uktrr') else t.num('pcutr') / 10.0 / s
            if not t.has('uktrr') and not t.has('pcutr') and t.num('xtor') > 0:
                vkr = vk / math.hypot(1.0, t.num('xtor'))
            if not vk:                                  # negative is a value: equivalents in test networks
                self.list('Transformers without short-circuit voltage have 0.1 %: {names}.', name)
                vk, vkr = 0.1, 0.0
            hours = t.num('nt2ag') or 0.0
            high, low = t.text('tr2cn_h', 'YN').upper(), t.text('tr2cn_l', 'YN').upper()
            tap = {}
            if t.num('itapch', 1.0) and (t.num('dutap') or t.num('phitr') or t.num('dphitap')):
                # an angle without a voltage step is a pure phase shifter, too
                ideal = int(t.num('tapchtype')) == 1 or not t.num('dutap')
                step, degree = (0.0, t.num('dphitap') or t.num('phitr')) if ideal else (t.num('dutap'), t.num('phitr'))
                side = int(t.num('tap_side'))
                tap = {'tap_side': 'lv' if side == 1 else 'hv', 'tap_neutral': int(t.num('nntap0')), 'tap_min': int(t.num('ntpmn')), 'tap_max': int(t.num('ntpmx')),
                       'tap_pos': int(o.num('nntap')), 'tap_step_percent': step, 'tap_step_degree': degree, 'tap_changer_type': 'Ideal' if ideal else 'Ratio'}
                if int(t.num('tapchtype')) == 2:
                    self.list('Symmetrical tap changers are ratio changers with a tap angle: {names}.', name)
                if side == 2:
                    self.list('Tap changers that control an external winding act at the HV side: {names}.', name)
            volt, extra = {'hv': t.num('utrn_h') or float(self.net.bus.vn_kv.at[hv]), 'lv': t.num('utrn_l') or float(self.net.bus.vn_kv.at[lv])}, 0.0
            table = self._measured(o, int(o.num('nntap')), int(t.num('ntpmn')))
            if table and table[0] > 0:
                # voltage, angle, uk and copper losses at this tap; measured at the tap side (iMeasLoc 0) or the other one
                side, other = ('lv', 'hv') if int(t.num('tap_side')) == 1 else ('hv', 'lv')
                angle = table[1]
                if int(o.num('iMeasLoc')) == 1:
                    volt[side], angle = volt[side] * volt[other] / table[0], -angle
                else:
                    volt[side] = table[0]
                extra = angle if side == 'hv' else -angle
                vk = table[2] or vk
                vkr = table[3] / 10.0 / s if table[3] else vkr
                tap = {}
                self.list('Transformers with a table per tap position have the ratio, angle and impedance of the present tap, and no tap changer: {names}.', name)
            elif o.num('iTaps') == 1 or t.num('itapzdep') == 1:
                self.list('The impedance does not change with the tap position here: {names}.', name)
            if int(t.num('nt2ph', 3.0)) != 3:
                self.list('Transformers that do not have three phases are three-phase transformers here: {names}.', name)
            index = pp.create_transformer_from_parameters(
                self.net, hv, lv, sn_mva=s, vn_hv_kv=volt['hv'], vn_lv_kv=volt['lv'],
                vkr_percent=self._part(vkr, vk), vk_percent=vk, pfe_kw=t.num('pfe'), i0_percent=max(t.num('curmg'), t.num('pfe') / (10.0 * s)), shift_degree=self._angle(hours * 30.0 + extra),
                vector_group=self._group(high, low, hours), vk0_percent=t.num('uk0tr') or vk, vkr0_percent=t.num('ur0tr') if t.num('uk0tr') else self._part(vkr, vk),
                mag0_percent=t.num('zx0hl_n') or 100.0, mag0_rx=t.num('rtox0_n'), si0_hv_partial=t.num('zx0hl_h', 0.5) or 0.5, parallel=max(int(o.num('ntnum', 1.0)), 1),
                df=o.num('ratfac', 1.0) or 1.0, name=self.unique('trafo', name), in_service=self.on(o), std_type=t.name or None, **tap)
            if t.name:
                self.types['trafo'][index] = t.name
            if tap and o.num('ntrcn') == 1:
                side = 'hv' if o.num('t2ldc', 1.0) == 0 else 'lv'
                target = o.num('usetp', 1.0) or 1.0
                low_v, high_v = o.num('usp_low') or target - 0.01, o.num('usp_up') or target + 0.01
                self.attribute('trafo', index, discrete_tap_control='true', control_side=side, vm_lower_pu=low_v, vm_upper_pu=high_v)
                self.list('Automatic tap changers: the voltage band is in the transformers. Switch the controller on in the Load Flow dialog to use it: {names}.', name)
            self.open_ends('t', 'trafo', index, places)

    def transformers3w(self):
        for o in self.of('ElmTr3'):
            places, t, name = self.places(o, 3), self.ref(o, 'typ_id'), o.name
            if not places:
                continue
            if t is None or t.cls != 'TypTr3' or t.num('strn3_h') <= 0:
                self.list('Transformers without a type are left out: {names}.', name)
                continue
            n = max(int(o.num('nt3nm', 1.0)), 1)            # parallel ones as one of n times the rating
            s = {k: t.num(f'strn3_{k}') or t.num('strn3_h') for k in 'hml'}
            volt = {k: t.num(f'utrn3_{k}') or float(self.net.bus.vn_kv.at[places['hml'.index(k)][0]]) for k in 'hml'}
            pair = {'h': min(s['h'], s['m']), 'm': min(s['m'], s['l']), 'l': min(s['h'], s['l'])}
            zero = {'h': 'hm', 'm': 'ml', 'l': 'hl'}
            tap, moved = {}, []
            changers = [k for k in 'hml' if (t.num(f'du3tp_{k}') or t.num(f'ph3tr_{k}')) and t.num(f'n3tmx_{k}') != t.num(f'n3tmn_{k}')]
            position = {k: int(o.num(f'n3tap_{k}')) for k in 'hml'}
            main = max(changers, key=lambda k: abs(position[k] - t.num(f'n3tp0_{k}')), default=None)
            for k in changers:
                if k == main:
                    tap = {'tap_side': {'h': 'hv', 'm': 'mv', 'l': 'lv'}[k], 'tap_neutral': int(t.num(f'n3tp0_{k}')), 'tap_min': int(t.num(f'n3tmn_{k}')),
                           'tap_max': int(t.num(f'n3tmx_{k}')), 'tap_pos': position[k], 'tap_step_percent': t.num(f'du3tp_{k}'), 'tap_step_degree': t.num(f'ph3tr_{k}'),
                           'tap_changer_type': 'Ratio' if t.num(f'du3tp_{k}') else 'Ideal',
                           'tap_at_star_point': t.has('itapos') and t.num('itapos') == 0}
                elif position[k] != t.num(f'n3tp0_{k}'):
                    volt[k] *= 1 + (position[k] - t.num(f'n3tp0_{k}')) * t.num(f'du3tp_{k}') / 100.0
                    moved.append(k)
            uk = {k: t.num(f'uktr3_{k}') for k in 'hml'}
            ur = {k: t.num(f'uktrr3_{k}') if t.has(f'uktrr3_{k}') else t.num(f'pcut3_{k}') / 10.0 / pair[k] for k in 'hml'}
            k = 'hml'[min(max(int(o.num('iMeasTap')), 0), 2)]
            table, turned = self._measured(o, position[k], int(t.num(f'n3tmn_{k}'))), {'h': 0.0, 'm': 0.0, 'l': 0.0}
            if table and len(table) >= 8 and table[0] > 0:
                volt[k], turned[k], tap = table[0], table[1], {}
                for n_col, w in enumerate('hml'):
                    uk[w] = table[2 + n_col] or uk[w]
                    ur[w] = table[5 + n_col] / 10.0 / pair[w]
                self.list('Transformers with a table per tap position have the ratio, angle and impedance of the present tap, and no tap changer: {names}.', name)
            if moved:
                self.list('Three-winding transformers have one tap changer here; the present position of the others is in the rated voltage: {names}.', name)
            hours = {k: t.num(f'nt3ag_{k}') for k in 'hml'}
            wind = {k: t.text(f'tr3cn_{k}', 'YN').upper() for k in 'hml'}
            data = {}
            for k, full in (('h', 'hv'), ('m', 'mv'), ('l', 'lv')):
                vk, vkr = uk[k], ur[k]
                if not vk:
                    self.list('Three-winding transformers with a missing short-circuit voltage have 0.1 % there: {names}.', name)
                    vk, vkr = 0.1, 0.0
                data.update({f'vk_{full}_percent': vk, f'vkr_{full}_percent': self._part(vkr, vk), f'sn_{full}_mva': s[k] * n, f'vn_{full}_kv': volt[k],
                             f'vk0_{full}_percent': t.num(f'uk0{zero[k]}') or vk, f'vkr0_{full}_percent': t.num(f'ur0{zero[k]}') if t.num(f'uk0{zero[k]}') else self._part(vkr, vk)})
            index = pp.create_transformer3w_from_parameters(
                self.net, places[0][0], places[1][0], places[2][0], pfe_kw=t.num('pfe') * n, i0_percent=max(t.num('curm3'), t.num('pfe') / (10.0 * s['h'])),
                shift_mv_degree=self._angle((hours['m'] - hours['h']) * 30.0 + turned['h'] - turned['m']),
                shift_lv_degree=self._angle((hours['l'] - hours['h']) * 30.0 + turned['h'] - turned['l']),
                vector_group=wind['h'] + wind['m'].lower() + wind['l'].lower(), name=self.unique('trafo3w', name), in_service=self.on(o), **data, **tap)
            if n > 1:
                self.list('Parallel three-winding transformers are one with the total rating: {names}.', name)
            self.open_ends('t3', 'trafo3w', index, places)

    def _power(self, o, unit=1.0, prefix='l'):
        """P and Q in MW and Mvar from the way they were entered (mode_inp)."""
        p, q, s, pf = (o.num(f'{key}{prefix}ini') * (unit if key != 'cos' else 1.0) for key in ('p', 'q', 's', 'cos'))
        has = {key: o.has(f'{key}{prefix}ini') for key in ('p', 'q', 's', 'cos')}
        sign = -1.0 if o.num('pf_recap') == 1 else 1.0
        cos = min(max(abs(pf), 1e-6), 1.0)
        sin = math.sqrt(1.0 - cos * cos)
        rules = {'PQ': lambda: (p, q), 'PC': lambda: (p, sign * abs(p) * sin / cos), 'SC': lambda: (s * cos, sign * s * sin), 'QC': lambda: (abs(q) * cos / sin if sin else 0.0, q),
                 'SP': lambda: (p, sign * math.sqrt(max(s * s - p * p, 0.0))), 'SQ': lambda: (math.sqrt(max(s * s - q * q, 0.0)), q)}
        needs = {'PQ': ('p', 'q'), 'PC': ('p', 'cos'), 'SC': ('s', 'cos'), 'QC': ('q', 'cos'), 'SP': ('s', 'p'), 'SQ': ('s', 'q')}
        # as it was entered; when the file does not say how, or a value is missing, any two of the four will do
        for mode in (o.text('mode_inp').upper(), *needs):
            if mode in needs and all(has[key] for key in needs[mode]):
                return rules[mode]()
        return p, q

    def _add_load(self, bus, p, q, name, on, scaling=1.0, shares=None):
        z_p, i_p, z_q, i_q = shares or (0.0, 0.0, 0.0, 0.0)
        if (abs(z_p - z_q) > 1e-6 and q) or (abs(i_p - i_q) > 1e-6 and q):
            self.list('Loads whose P and Q depend on the voltage in different ways have the behaviour of P for both: {names}.', name)
        return pp.create_load(self.net, bus, p_mw=p, q_mvar=q, name=self.unique('load', name), in_service=on, scaling=scaling,
                              const_z_p_percent=100 * z_p, const_i_p_percent=100 * i_p, const_z_q_percent=100 * z_p, const_i_q_percent=100 * i_p)

    def _voltage_shares(self, load):
        """Shares of constant impedance and constant current (P, then Q) of the load type; only where PowerFactory uses them."""
        t = self.ref(load, 'typ_id')
        if t is None or t.cls != 'TypLod':
            return None
        result = []
        for kind in 'pq':
            up = kind.upper()
            if not t.has(f'a{up}') and not t.has(f'b{up}'):         # one exponent only
                exponent = t.num(f'k{kind}u')
                parts = [(1.0, exponent)]
            else:
                a, b = t.num(f'a{up}'), t.num(f'b{up}')
                parts = [(a, t.num(f'k{kind}u0')), (b, t.num(f'k{kind}u1', 1.0)), (1 - a - b, t.num(f'k{kind}u', 2.0))]
            share = {0: 0.0, 1: 0.0, 2: 0.0}
            for c, e in parts:
                if abs(c) < 1e-9:
                    continue
                low = min(max(int(math.floor(e)), 0), 2)
                rest = min(max(e - low, 0.0), 1.0)
                share[low] += c * (1 - rest)
                if rest:                                            # an exponent in between: its two neighbours have the same slope
                    share[min(low + 1, 2)] += c * rest
                    self.list('Loads with an exponent between constant power, current and impedance are a mixture of these: {names}.', load.name)
            result += [share[2], share[1]]
        return result[0], result[1], result[2], result[3]

    def loads(self):
        dependent = 0
        for l in self.of('ElmLod', 'ElmLodmv', 'ElmLodlv', 'ElmLodlvp'):
            low = l.cls in ('ElmLodlv', 'ElmLodlvp')                # entered in kW
            if l.cls == 'ElmLodlvp' and l.id not in self.ends:
                parent = self.ref(l, 'fold_id')
                self.list('Partial loads of low-voltage loads or lines are not imported; check the total: {names}.', f'{parent.name if parent else ""} {l.name}'.strip())
                continue
            places = self.places(l, 1)
            if not places:
                continue
            (bus, closed), = places
            on = self.on(l) and closed
            p, q = self._power(l, 1e-3 if low else 1.0)
            shares = self._voltage_shares(l) if l.cls == 'ElmLod' else None
            dependent += bool(shares and any(shares))
            self._add_load(bus, p, q, l.name, on, l.num('scale0', 1.0), shares)
            if l.cls == 'ElmLodmv' and (l.num('pgini') or l.num('sgini')):
                pg, qg = self._power(l, 1.0, 'g')
                pp.create_sgen(self.net, bus, p_mw=pg, q_mvar=qg, name=self.unique('sgen', f'{l.name} generation'), in_service=on)
            if l.num('i_sym') == 1:
                self.list('Unbalanced loads have their total power, the same in every phase: {names}.', l.name)
        if dependent:
            self.note(f'Loads that depend on the voltage, as their types say: {dependent}. PowerFactory calculates them with constant power when "Consider Voltage Dependency of Loads" is off; '
                      'for that, set constant impedance and constant current to 0 % in the loads.')

    def _q_limits(self, o, s, t, count):
        """Mvar limits of a machine, or (None, None)."""
        curve = self.ref(o, 'pQlimType')
        if curve is not None and curve.has('cap_P:SIZEROW'):
            low, high = curve.vector('cap_Qmn'), curve.vector('cap_Qmx')
            scale = s if int(curve.num('inputmod')) == 1 else 1.0
            points = [{'p_mw': p * scale * count, 'q_min_mvar': a * scale * count, 'q_max_mvar': b * scale * count} for p, a, b in zip(curve.vector('cap_P'), low, high)]
            if len(points) >= 2:
                return min(p['q_min_mvar'] for p in points), max(p['q_max_mvar'] for p in points), points
        own_first = [t, o] if o.num('iqtype') == 1 else [o, t]
        for source in own_first:
            for low, high, scale in (('Q_min', 'Q_max', 1.0), ('q_min', 'q_max', s)):
                if source is not None and source.has(low) and source.has(high) and source.num(high) > source.num(low):
                    a, b = source.num(low) * scale * count, source.num(high) * scale * count
                    return (a, b, None) if max(abs(a), abs(b)) < 9000 else (None, None, None)
        return None, None, None

    def _holds_voltage(self, o):
        mode = o.text('av_mode').lower()
        if mode:
            return mode in ('constv', 'vdroop')
        if o.has('iv_mode'):
            return o.num('iv_mode') == 1
        return o.cls == 'ElmSym' and self.old_machines_hold_voltage

    def _generator(self, o, bus, on, p, q, s, vm, limits, table_hint=None, **more):
        low, high, points = limits
        bound = {} if low is None else {'min_q_mvar': low, 'max_q_mvar': high}
        if vm is not None:
            index = pp.create_gen(self.net, bus, p_mw=p, vm_pu=vm, sn_mva=s or float('nan'), name=self.unique('gen', o.name), in_service=on, **bound, **more)
            table = 'gen'
            if on:
                self.machines.append((s or abs(p), 'gen', index))
        else:
            index = pp.create_sgen(self.net, bus, p_mw=p, q_mvar=q, sn_mva=s or float('nan'), name=self.unique('sgen', o.name), in_service=on, type=table_hint or 'wye', **bound)
            table = 'sgen'
        if points:
            self.attribute(table, index, reactive_capability_curve='true', q_capability_curve_json=json.dumps(points))
        return table, index

    def synchronous(self):
        for o in self.of('ElmSym'):
            places, t, name = self.places(o, 1), self.ref(o, 'typ_id'), o.name
            if not places:
                continue
            (bus, closed), = places
            on, n = self.on(o) and closed, max(int(o.num('ngnum', 1.0)), 1)
            s = t.num('sgn') if t is not None else 0.0
            p, q = self._power(o, 1.0, 'g')
            k = o.num('scale0', 1.0) * n
            p, q = p * k, q * k
            if o.num('i_mot') == 1:
                p, q = -p, -q
                self.list('Synchronous motors are generators with negative power: {names}.', name)
            data = {}
            if t is not None:
                kv = t.num('ugn') or float(self.net.bus.vn_kv.at[bus])
                x2 = t.num('xdsss') or t.num('xdss')
                data = {'vn_kv': kv, 'cos_phi': t.num('cosn') or 0.85}
                if s and x2:
                    data.update(xdss_pu=x2, rdss_ohm=t.num('rstr') * kv ** 2 / s / n)
            reference = o.num('ip_ctrl') == 1 or o.text('bustp').upper() == 'SL'
            volts = o.num('usetp', 1.0) or 1.0 if self._holds_voltage(o) or reference else None
            if self.ref(o, 'c_pstac') is not None:
                self.list('Generators under a station controller hold their own voltage or reactive power instead: {names}.', name)
            table, index = self._generator(o, bus, on, p, q, s * n, volts, self._q_limits(o, s, t, n), **(data if volts is not None else {}))
            if reference and on and table == 'gen':
                self.reference.append(index)

    def static(self):
        for o in self.of('ElmGenstat', 'ElmPvsys', 'ElmSvs', 'ElmAsm'):
            places, name = self.places(o, 1), o.name
            if not places:
                continue
            (bus, closed), = places
            on, n = self.on(o) and closed, max(int(o.num('ngnum', 1.0)), 1)
            if o.cls == 'ElmAsm':
                self._asynchronous(o, bus, on, n)
                continue
            if o.cls == 'ElmSvs':
                self._generator(o, bus, on, 0.0, -o.num('qsetp'), 0.0, o.num('usetp', 1.0) or 1.0 if int(o.num('i_ctrl')) == 1 else None, (None, None, None))
                self.list('Static var compensators are generators without active power; enter their reactive power limits: {names}.', name)
                continue
            unit = 1e-3 if o.cls == 'ElmPvsys' else 1.0             # a PV system is entered in kW
            s = o.num('sgn') * unit
            p, q = self._power(o, unit, 'g')
            k = o.num('scale0', 1.0) * n
            kind = 'PV' if o.cls == 'ElmPvsys' else CATEGORIES.get(o.text('aCategory').lower())
            if kind == 'BESS':
                index = pp.create_storage(self.net, bus, p_mw=-p * k, q_mvar=-q * k, max_e_mwh=max(abs(p * k), s * n), soc_percent=50.0, min_e_mwh=0.0,
                                          sn_mva=s * n or float('nan'), name=self.unique('storage', name), in_service=on)
                self.list('Batteries have an energy of one hour at rated power; enter theirs: {names}.', name)
                continue
            reference = o.num('ip_ctrl') == 1 or o.text('bustp').upper() == 'SL'
            volts = o.num('usetp', 1.0) or 1.0 if self._holds_voltage(o) or reference else None
            table, index = self._generator(o, bus, on, p * k, q * k, s * n, volts, self._q_limits(o, s, None, n), kind)
            if table == 'gen':
                self.list('Static generators that hold their voltage are generators: {names}.', name)
                if reference and on:
                    self.reference.append(index)

    def _asynchronous(self, o, bus, on, n):
        t, name = self.ref(o, 'typ_id'), o.name
        p, q = self._power(o, 1.0, 'g')
        if o.num('i_mot') != 1 or t is None or not t.num('cosn'):
            sign = -1.0 if o.num('i_mot') == 1 else 1.0
            pp.create_sgen(self.net, bus, p_mw=sign * p * n, q_mvar=sign * q * n, name=self.unique('sgen', name), in_service=on)
            self.list('Asynchronous machines without type data, or as generators, are static generators with their entered power: {names}.', name)
            return
        rated = t.num('pgn') / 1000.0 or t.num('sgn') / 1000.0 * t.num('cosn') * (t.num('effic') or 95.0) / 100.0
        effic, cosn = t.num('effic') or 95.0, min(t.num('cosn'), 1.0)
        taken = rated / effic * 100.0
        kv = t.num('ugn') or float(self.net.bus.vn_kv.at[bus])
        pp.create_motor(self.net, bus, pn_mech_mw=rated * n, cos_phi=cosn, cos_phi_n=cosn, efficiency_percent=effic, efficiency_n_percent=effic,
                        loading_percent=p / taken * 100.0 if p and taken else 100.0, lrc_pu=t.num('aiazn') or 5.0, rx=t.num('rtox') or 0.42, vn_kv=kv,
                        name=self.unique('motor', name), in_service=on)
        self.list('Asynchronous motors have the power factor and efficiency at rated power: {names}.', name)

    def shunts(self):
        w = 2 * math.pi * self.f * 1e-6
        for o in self.of('ElmShnt'):
            places, name = self.places(o, 1), o.name
            if not places:
                continue
            (bus, closed), = places
            kv, kind = o.num('ushnm') or float(self.net.bus.vn_kv.at[bus]), int(o.num('shtype'))
            y = None                                                # admittance of one step in S
            rs, xl, b, g = o.num('rrea'), o.num('xrea'), o.num('bcap') * 1e-6, o.num('gparac') * 1e-6
            if kind == 1:
                y = 1 / complex(rs, xl) if rs or xl else complex(0.0, -(o.num('qrean') or o.num('qcapn')) / kv ** 2)
            elif kind == 2:
                y = complex(g, b or o.num('qcapn') / kv ** 2)
            elif kind == 0:
                cap = b or o.num('qcapn') / kv ** 2
                coil = complex(rs, xl) if rs or xl else complex(0.0, kv ** 2 / o.num('qrean')) if o.num('qrean') else 0j
                y = 1 / (coil + 1 / complex(g, cap)) if cap else 1 / coil if coil else None
            elif kind == 3 and b:
                coil, rp = complex(rs, xl), o.num('rpara')
                y = 1 / (1 / complex(0.0, b) + (coil * rp / (coil + rp) if rp else coil))
            elif kind == 4 and o.num('c1') and o.num('c2'):
                branch, rp = complex(rs, xl - 1 / (w * o.num('c1'))), o.num('rpara')
                y = 1 / ((branch * rp / (branch + rp) if rp else branch) + 1 / complex(0.0, w * o.num('c2')))
            if not y or not abs(y):
                self.list('Shunts without reactive power are left out: {names}.', name)
                continue
            if kind in (0, 3, 4) and b:
                self.list('Filters have their power at mains frequency; enter their tuning for harmonic studies: {names}.', name)
            power = y.conjugate() * kv ** 2
            steps = max(int(o.num('ncapx', 1.0)), 1)
            pp.create_shunt(self.net, bus, q_mvar=power.imag, p_mw=power.real, vn_kv=kv, step=int(o.num('ncapa', 1.0)), max_step=steps,
                            name=self.unique('shunt', name), in_service=self.on(o) and closed)

    def impedances(self):
        for o in self.of('ElmZpu', 'ElmSind', 'ElmScap'):
            places, name = self.places(o, 2), o.name
            if not places:
                continue
            (a, a_closed), (b, b_closed) = places
            on = self.on(o) and a_closed and b_closed
            if o.cls == 'ElmZpu':
                r, x, sn = o.num('r_pu'), o.num('x_pu'), o.num('Sn', 100.0) or 100.0
                back = {'rtf_pu': o.num('r_pu_ji', r), 'xtf_pu': o.num('x_pu_ji', x)}
                data = {'gf_pu': o.num('gi_pu'), 'bf_pu': o.num('bi_pu'), 'gt_pu': o.num('gj_pu'), 'bt_pu': o.num('bj_pu')}
                zero = {'rft0_pu': o.num('r0_pu', r), 'xft0_pu': o.num('x0_pu', x), 'rtf0_pu': o.num('r0_pu_ji', r), 'xtf0_pu': o.num('x0_pu_ji', x)}
                if o.num('ag') or o.num('nphshift'):
                    self.list('The phase shift of impedances is not imported: {names}.', name)
            else:
                sn, kv = o.num('Sn') or 100.0, float(self.net.bus.vn_kv.at[a])
                r, x = o.num('rrea'), o.num('xrea')
                if o.cls == 'ElmSind' and not r and not x and o.num('uk'):
                    x = o.num('uk') / 100.0 * (o.num('ucn') or kv) ** 2 / sn
                if o.cls == 'ElmScap':
                    admittance = complex(o.num('gcap'), o.num('bcap')) * 1e-6
                    r, x = (0.0, -abs(o.num('xcap'))) if o.num('xcap') else ((1 / admittance).real, (1 / admittance).imag) if abs(admittance) else (0.0, 0.0)
                base = kv ** 2 / sn
                r, x, back, data, zero = r / base, x / base, {}, {}, {}
            if not r and not x:
                if a != b:
                    pp.create_switch(self.net, a, b, et='b', closed=on, type='CB', name=self.unique('switch', name))
                    self.list('Lines without length or impedance are closed switches: {names}.', name)
                continue
            pp.create_impedance(self.net, a, b, rft_pu=r, xft_pu=x, sn_mva=sn, name=self.unique('impedance', name), in_service=on, **back, **data, **zero)

    def converters(self):
        """A DC link becomes the power its converters exchange with the AC network."""
        found = []
        for o in self.of('ElmVsc', 'ElmVscmono'):
            ac = [(t, closed) for t, closed in self.ends.get(o.id, {}).values() if t in self.bus]
            if not ac:
                self.list('Not connected in PowerFactory and left out: {names}.', o.name)
                continue
            found.append((o, self.bus[ac[0][0]], self.on(o) and ac[0][1]))
        if not found:
            return
        # i_acdc: 0 Vac-phi, 1 Vdc-phi, 2 PWM-phi, 3 Vdc-Q, 4 Vac-P, 5 P-Q, 6 Vdc-Vac
        by_mode = [(o, bus, on, int(o.num('i_acdc', 5.0 if o.num('psetp') else 3.0))) for o, bus, on in found]
        given = {o.id: o.num('psetp') for o, _, on, mode in by_mode if on and mode in (4, 5, 8)}
        free = [o for o, _, on, _ in by_mode if on and o.id not in given]
        rest = -sum(given.values()) / len(free) if free else 0.0
        for o, bus, on, mode in by_mode:
            # psetp is positive from AC to DC
            p = -(given.get(o.id, rest))
            volts = o.num('usetp', 1.0) or 1.0 if mode in (4, 6) else None
            self._generator(o, bus, on, p, o.num('qsetp'), o.num('Snom') or abs(o.num('P_max')), volts, (None, None, None))
        self.note('Converters (VSC) are generators with the power they exchange with the AC network; the DC side with its losses is not drawn. '
                  'Check their active power: ' + ', '.join(o.name for o, _, _ in found[:8]) + (' ...' if len(found) > 8 else '') + '.')

    def fill_coordinates(self):
        """The diagram uses coordinates only when every busbar has them: the others go next to their neighbours."""
        net = self.net
        at = {b: g for b, g in ((b, self._point(net.bus.geo.at[b])) for b in net.bus.index) if g}
        if not at:
            return
        near = {}
        for table, ends in (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus')), ('trafo3w', ('hv_bus', 'mv_bus', 'lv_bus')), ('impedance', ('from_bus', 'to_bus'))):
            for row in net[table][list(ends)].itertuples(index=False):
                for i in row:
                    near.setdefault(i, []).extend(j for j in row if j != i)
        for row in net.switch[net.switch.et == 'b'][['bus', 'element']].itertuples(index=False):
            near.setdefault(row[0], []).append(row[1])
            near.setdefault(row[1], []).append(row[0])
        if len(at) < 0.6 * len(net.bus):
            net.bus['geo'] = None
            return
        size = max(max(x for x, _ in at.values()) - min(x for x, _ in at.values()), max(y for _, y in at.values()) - min(y for _, y in at.values()), 1e-3)
        step, placed = size / max(math.sqrt(len(net.bus)), 2.0) / 3.0, 0
        for _ in range(len(net.bus)):
            missing = [b for b in net.bus.index if b not in at]
            ready = [b for b in missing if any(j in at for j in near.get(b, []))] or missing[:1]
            if not missing:
                break
            for b in ready:
                known = [at[j] for j in near.get(b, []) if j in at] or [(min(x for x, _ in at.values()), min(y for _, y in at.values()))]
                placed += 1
                turn = placed * 2.4                 # the golden angle: neighbours of one busbar go to different sides
                at[b] = (sum(x for x, _ in known) / len(known) + step * math.cos(turn), sum(y for _, y in known) / len(known) + step * math.sin(turn))
        net.bus['geo'] = [json.dumps({'type': 'Point', 'coordinates': [round(float(v), 6) for v in at[b]]}) for b in net.bus.index]
        if self.where_from == 'diagram':
            net.electrisim_layout = 'vertical'      # draw it as it is, without asking for a layout
            self.note('The busbars are where the diagram in the file has them; the other elements are arranged around them.')

    @staticmethod
    def _point(geo):
        try:
            x, y = (json.loads(geo) if isinstance(geo, str) else geo)['coordinates'][:2]
            return float(x), float(y)
        except (TypeError, ValueError, KeyError):
            return None

    def balance(self):
        """What holds the voltage angle of every island: external grids, else the reference machine, else the largest one.
        A part without any is without voltage, in PowerFactory as here."""
        net = self.net
        rated = {i: s for s, _, i in self.machines}
        fed = {int(net.ext_grid.bus.at[i]) for i in self.slack}
        machines = {}
        for i in rated:
            machines.setdefault(int(net.gen.bus.at[i]), []).append(i)
        islands = sorted(nx.connected_components(top.create_nxgraph(net, respect_switches=True)), key=len, reverse=True)
        dead = []
        for number, island in enumerate(islands):
            if island & fed:
                continue
            found = [i for b in island for i in machines.get(b, [])]
            chosen = [i for i in found if i in self.reference] or sorted(found, key=lambda i: -rated[i])[:1]
            for index in chosen[:1]:
                net.gen.at[index, 'slack'] = True
                net.gen.at[index, 'slack_weight'] = 1.0
                name, how = net.gen.at[index, 'name'], 'the reference machine in PowerFactory' if index in self.reference else 'the largest one, as in PowerFactory'
                if number == 0 and not fed:
                    self.note(f'The network has no external grid: generator "{name}" balances it, {how}.')
                else:
                    self.list('Separate parts of the network are balanced by their own generators: {names}.', name)
            if not chosen:
                dead += [b for b in island if net.bus.in_service.at[b]]
        if len(dead) == net.bus.in_service.sum():
            self.note('The network has neither an external grid nor a generator that holds the voltage. Add an External Grid before you calculate.')
            return
        for b in dead:
            net.bus.at[b, 'in_service'] = False
            self.list('WITHOUT VOLTAGE: nothing supplies these busbars; they and all that is connected are out of service: {names}.', net.bus.name.at[b])
        off = set(dead)
        for table, ends in (*(t for t in (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus')), ('trafo3w', ('hv_bus', 'mv_bus', 'lv_bus')), ('impedance', ('from_bus', 'to_bus')))),
                            *((t, ('bus',)) for t in ('load', 'sgen', 'gen', 'shunt', 'storage', 'motor', 'ward', 'xward'))):
            for index in net[table].index:
                if off and any(net[table].at[index, end] in off for end in ends):
                    net[table].at[index, 'in_service'] = False

    def leftovers(self):
        handled = {'ElmXnet', 'ElmVac', 'ElmLne', 'ElmTr2', 'ElmTr3', 'ElmLod', 'ElmLodmv', 'ElmLodlv', 'ElmLodlvp', 'ElmSym', 'ElmGenstat', 'ElmPvsys', 'ElmSvs', 'ElmAsm', 'ElmShnt',
                   'ElmZpu', 'ElmSind', 'ElmScap', 'ElmVsc', 'ElmVscmono', 'ElmCoup', *_SILENT}
        for cls, objects in self.tables.items():
            if cls.startswith('Elm') and cls not in handled and cls not in _CONTROL and objects:
                names = ', '.join(o.name for o in objects[:6]) + (' ...' if len(objects) > 6 else '')
                self.note(f'NOT IMPORTED: {_WORDS.get(cls, "elements of class " + cls)} ({names}).')
        controls = sum(len(self.tables.get(cls, [])) for cls in _CONTROL)
        if controls:
            self.note(f'Controllers (station and tap controllers, dynamic models) are not imported: {controls}.')
        if any(self.ref(c, 'fold_id') is not None and c.name in ('plini', 'qlini', 'slini', 'pgini', 'qgini', 'sgini', 'scale0', 'outserv') for c in self.of('ChaRef')):
            self.note('Some loads or generators follow a characteristic (time or scenario) in PowerFactory. They have their entered values here.')

    def run(self):
        # files of older versions have neither av_mode nor iv_mode when all machines have the default, voltage control
        self.old_machines_hold_voltage = not any(o.has('av_mode') or o.has('iv_mode') for o in self.of('ElmSym'))
        self.connections()
        self.buses()
        for step in (self.grids, self.lines, self.transformers, self.transformers3w, self.loads, self.synchronous, self.static, self.shunts, self.impedances,
                     self.converters, self.balance, self.leftovers, self.fill_coordinates):
            step()
        for table, names in self.types.items():
            if names:
                self.net[table]['std_type'] = [names.get(i) for i in self.net[table].index]
        notes = list(self.notes)
        for text, names in self.lists.items():
            shown = ', '.join(names[:8]) + (f' and {len(names) - 8} more' if len(names) > 8 else '')
            notes.append(text.format(n=len(names), names=shown))
        notes.sort(key=lambda t: not t.startswith(('NOT IMPORTED', 'ENTER', 'WITHOUT VOLTAGE')))
        net = self.net
        net.electrisim_import_notes = notes
        net.electrisim_attributes = self.attributes
        net.electrisim_results = {self.bus[t.id]: (t.num('m:u'), t.num('m:phiu')) for t in self.of('ElmTerm') if t.num('m:u') > 0 and t.id in self.bus}
        return net


def read(text):
    """The pandapower network of a DGS file. Raises NotReadable with a message for the user."""
    return Import(text).run()


def compare_results(net):
    """The load flow of the imported network against the voltages in the file: (largest difference in pu, busbar),
    None without results in the file, False when it does not converge."""
    if not net.electrisim_results:
        return None
    try:
        pp.runpp(net, init='dc', calculate_voltage_angles=True, max_iteration=30)
    except Exception:
        return False
    worst = max(((abs(float(net.res_bus.vm_pu.at[b]) - u), b) for b, (u, _) in net.electrisim_results.items() if np.isfinite(net.res_bus.vm_pu.at[b])), default=None)
    return None if worst is None else (worst[0], net.bus.name.at[worst[1]])


_COUNTED = (('bus', 'busbar'), ('line', 'line'), ('trafo', 'transformer'), ('trafo3w', 'three-winding transformer'), ('ext_grid', 'external grid'), ('gen', 'generator'),
            ('sgen', 'static generator'), ('storage', 'battery'), ('load', 'load'), ('motor', 'motor'), ('shunt', 'shunt'), ('impedance', 'impedance'), ('switch', 'switch'),
            ('ward', 'ward'), ('xward', 'extended ward'))


def report(net):
    """What the window after the import shows."""
    def words(table, word):
        n = len(net[table])
        return f'{n} {word if n == 1 else word[:-1] + "ies" if word.endswith("y") else word + ("es" if word.endswith("ch") else "s")}'
    result = {'title': f'Imported from PowerFactory{": " + net.name if net.name else ""}',
              'counts': [words(table, word) for table, word in _COUNTED if len(net[table])], 'notes': list(net.electrisim_import_notes)}
    check = compare_results(net)
    if check is False:
        result['check'] = {'ok': False, 'text': 'The file has load flow results of PowerFactory, but the load flow of the imported network does not converge. See the notes below.'}
    elif check:
        difference, bus = check
        same = difference < 0.002
        result['check'] = {'ok': bool(same), 'text': f'Compared with the load flow results in the file: the voltages {"agree" if same else "differ"}, the largest difference is '
                           + (f'{difference:.5f} pu (busbar {bus}).' if difference >= 1e-5 else 'below 0.00001 pu.') + ('' if same else ' Automatic tap changers, station controllers or the load options may be the reason; see the notes.')}
    return result
