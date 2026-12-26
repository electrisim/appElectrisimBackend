# -*- coding: utf-8 -*-
"""Import of MATPOWER cases (.m files, format version 1 and 2).

The file is a MATLAB function, but nothing of it is executed: the matrices are read as text, and the few kinds of statements that
many cases have at their end (ohm to per unit, kW to MW, a power factor for all loads) are calculated by a small evaluator that
knows numbers, columns and + - * / ^ only. Everything else is named in the notes. bus_branch_import.py builds the network.
"""
import ast
import operator
import re

import numpy as np
import pandapower as pp

from bus_branch_import import BusBranch, Row
from import_common import NotReadable

COLUMNS = {
    'bus': 'BUS_I BUS_TYPE PD QD GS BS BUS_AREA VM VA BASE_KV ZONE VMAX VMIN'.split(),
    'gen': 'GEN_BUS PG QG QMAX QMIN VG MBASE GEN_STATUS PMAX PMIN'.split(),
    'branch': 'F_BUS T_BUS BR_R BR_X BR_B RATE_A RATE_B RATE_C TAP SHIFT BR_STATUS ANGMIN ANGMAX'.split(),
    'dcline': 'F_BUS T_BUS BR_STATUS PF PT QF QT VF VT PMIN PMAX QMINF QMAXF QMINT QMAXT LOSS0 LOSS1'.split()}
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCTIONS = {'sin': np.sin, 'cos': np.cos, 'tan': np.tan, 'asin': np.arcsin, 'acos': np.arccos, 'atan': np.arctan, 'sqrt': np.sqrt, 'abs': np.abs}
_KINDS = {'WT': 'WP', 'W2': 'WP', 'PV': 'PV', 'BA': 'BESS', 'ES': 'BESS', 'WIND': 'WP', 'SOLAR': 'PV'}


def _strip_comments(text):
    """The text without comments; a % in quotes is none. "..." continues a line."""
    result = []
    for line in text.splitlines():
        quoted = False
        for i, c in enumerate(line):
            if c == "'":
                # a transpose is no quote
                quoted = not quoted if quoted or not re.search(r"[\w)\]}']$", line[:i]) else quoted
            elif c in '%#' and not quoted:
                line = line[:i]
                break
        result.append(line)
    return re.sub(r'\.\.\.[^\n]*\n', ' ', '\n'.join(result) + '\n')


def _number(text):
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        low = text.lower()
        if low in ('inf', '+inf', '-inf', 'nan'):
            return float(low)
        return float(_evaluate(text, {}, None))


def _evaluate(text, names, column):
    """The value of an arithmetic expression. ``names`` has the variables, ``column(table, rows, names)`` the matrix columns."""
    held = []

    def hold(match):
        held.append(column(match))
        return f' _c{len(held) - 1} '
    if column:
        text = _REFERENCE.sub(hold, text)
    text = re.sub(r'\bmpc\.baseMVA\b', 'baseMVA', text)
    text = text.replace('.*', '*').replace('./', '/').replace('.^', '**').replace('^', '**')

    def value(node):
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            a, b = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and np.any(np.abs(b) > 100):
                raise ValueError('power')
            return _OPERATORS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -value(node.operand) if isinstance(node.op, ast.USub) else value(node.operand)
        if isinstance(node, ast.Name) and re.fullmatch(r'_c\d+', node.id):
            return held[int(node.id[2:])]
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords:
            return _FUNCTIONS[node.func.id](value(node.args[0]))
        raise ValueError('not a plain calculation')
    if len(text) > 400:
        raise ValueError('too long')
    return value(ast.parse(text.strip(), mode='eval'))


# mpc.bus(:, [PD, QD]) or mpc.bus(1, BASE_KV)
_REFERENCE = re.compile(r'(?:\bmpc\.)?\b(bus|gen|branch)\s*\(\s*(:|\d+)\s*,\s*(\[[\w\s,]+\]|\w+)\s*\)')


def _matrix(text):
    rows = []
    for line in re.split(r'[;\n]', text):
        cells = [c for c in re.split(r'[\s,]+', line.strip()) if c]
        if cells:
            rows.append([_number(c) for c in cells])
    return rows


def _cell(text):
    return [a.replace("''", "'") for a in re.findall(r"'((?:[^']|'')*)'", text)]


def parse(text):
    """{name, baseMVA, bus, gen, branch, ... as lists of rows, skipped: [statements]}"""
    text = str(text or '').lstrip('\ufeff')
    if text.lstrip()[:6].upper() == 'MATLAB':
        raise NotReadable('This is a binary MATLAB file (.mat). Save the case in MATPOWER with savecase(\'case.m\', mpc) and import that file.')
    title = re.search(r'^\s*%+\s*(\S.*)', text, re.M)
    text = _strip_comments(text)
    head = re.search(r'\bfunction\s+(?:\[[^\]]*\]|\w+)\s*=\s*(\w+)', text)
    case = {'name': head.group(1) if head else '', 'title': title.group(1).strip() if title else '', 'skipped': []}
    names, at = {}, 0
    statement = re.compile(r"\s*(?:(?:mpc\.)?(?P<field>\w+)\s*=\s*(?P<open>[\[{])|(?P<rest>[^;\n]*)(?:;|\n|$))")
    while at < len(text):
        m = statement.match(text, at)
        if not m or m.end() == at:
            at += 1
            continue
        at = m.end()
        if m.group('open'):
            closing = ']' if m.group('open') == '[' else '}'
            end = text.find(closing, at)
            if end < 0:
                raise NotReadable(f'The matrix "{m.group("field")}" of the MATPOWER case has no end.')
            body, at = text[at:end], end + 1
            field = m.group('field')
            if closing == '}':
                case[field] = _cell(body)
            elif field in (*COLUMNS, 'gencost', 'areas'):
                try:
                    case[field] = _matrix(body)
                except (ValueError, SyntaxError) as problem:
                    raise NotReadable(f'The matrix "{field}" of the MATPOWER case has values that are no numbers.') from problem
            continue
        _statement(case, names, m.group('rest').strip())
    if not case.get('bus') or not case.get('branch') or 'baseMVA' not in names:
        raise NotReadable('This is no MATPOWER case: it needs mpc.baseMVA, mpc.bus, mpc.gen and mpc.branch.')
    case['baseMVA'] = float(names['baseMVA'])
    return case


def _statement(case, names, text):
    """One statement that is no matrix: a scalar, or a calculation with columns."""
    if not text or re.match(r"(function|return|end|define_constants|\[[\w\s,]*\]\s*=\s*(idx_\w+|deal\b)|(mpc\.)?version\s*=)", text):
        return

    def column(match):
        table, rows, keys = match.groups()
        data, index = np.array([r[:len(COLUMNS[table])] for r in case[table]], dtype=float), _indices(table, keys)
        return data[:, index] if rows == ':' else data[int(rows) - 1, index]
    target = re.match(r'(.+?)=(?!=)(.+)$', text)
    if not target:
        return
    left, right = target.group(1).strip(), target.group(2).strip()
    try:
        place = _REFERENCE.fullmatch(left)
        if place:
            table, rows, keys = place.groups()
            result, index = _evaluate(right, names, column), _indices(table, keys)
            size = len(case[table]) if rows == ':' else 1
            result = np.broadcast_to(np.asarray(result, dtype=float).reshape(-1, 1) if np.ndim(result) == 1 and rows == ':' else result, (size, len(index)))
            for n, row in enumerate(case[table] if rows == ':' else [case[table][int(rows) - 1]]):
                for k, i in enumerate(index):
                    row[i] = float(result[n][k])
            return
        name = re.fullmatch(r'(?:mpc\.)?(\w+)', left)
        if name:
            value = np.asarray(_evaluate(right, names, column), dtype=float)
            if value.size == 1:
                names[name.group(1)] = float(value.reshape(-1)[0])
                return
    except (ValueError, SyntaxError, KeyError, IndexError, TypeError, ZeroDivisionError, OverflowError):
        pass
    if left.startswith('mpc.'):
        case['skipped'].append(text)


def _indices(table, keys):
    return [COLUMNS[table].index(k) if not k.isdigit() else int(k) - 1 for k in re.findall(r'\w+', keys)]


def _rows(case, table):
    for number, values in enumerate(case.get(table) or []):
        yield number, Row({k: v for k, v in zip(COLUMNS[table], values)})


def tables(case):
    """The case with the fields of bus_branch_import.py."""
    result, labels = {k: [] for k in ('bus', 'load', 'fixshunt', 'generator', 'acline', 'transformer')}, case.get('bus_name') or []
    kv = {}
    for n, b in _rows(case, 'bus'):
        number = b.int('BUS_I')
        kv[number] = b.num('BASE_KV')
        result['bus'].append(Row(ibus=number, name=labels[n].strip() if n < len(labels) else '', baskv=b.num('BASE_KV'), ide=b.int('BUS_TYPE', 1), vm=b.num('VM', 1.0) or 1.0,
                                 va=b.num('VA'), nvhi=b.num('VMAX'), nvlo=b.num('VMIN')))
        if b.num('PD') or b.num('QD'):
            result['load'].append(Row(ibus=number, pl=b.num('PD'), ql=b.num('QD')))
        if b.num('GS') or b.num('BS'):
            result['fixshunt'].append(Row(ibus=number, gl=b.num('GS'), bl=b.num('BS')))
    many = {}
    for n, g in _rows(case, 'gen'):
        number = g.int('GEN_BUS')
        many[number] = many.get(number, 0) + 1
        limit = lambda key, none: g.num(key, none)  # noqa: E731  (Inf is not finite: no limit)
        result['generator'].append(Row(ibus=number, machid=str(many[number]), pg=g.num('PG'), qg=g.num('QG'), qt=limit('QMAX', 9999.0), qb=limit('QMIN', -9999.0), vs=g.num('VG', 1.0),
                                       mbase=g.num('MBASE') or case['baseMVA'], stat=int(g.num('GEN_STATUS', 1.0) > 0), pt=limit('PMAX', 9999.0), pb=limit('PMIN', 0.0), row=n))
    circuits = {}
    for _, b in _rows(case, 'branch'):
        i, j = b.int('F_BUS'), b.int('T_BUS')
        pair = (min(i, j), max(i, j))
        circuits[pair] = circuits.get(pair, 0) + 1
        tap, shift, charging = b.num('TAP'), b.num('SHIFT'), b.num('BR_B')
        common = {'ibus': i, 'jbus': j, 'ckt': str(circuits[pair]), 'stat': b.int('BR_STATUS', 1)}
        levels = kv.get(i, 0.0), kv.get(j, 0.0)
        alike = abs(levels[0] - levels[1]) <= 0.02 * max(levels)
        # some cases have a tap of 1.0 at every line
        if shift or tap not in (0.0, 1.0) or (not alike and charging <= 0) or (tap and charging <= 0):
            ratio = tap or 1.0
            row = Row(**common, cw=1, cz=1, cm=1, r1_2=b.num('BR_R'), x1_2=b.num('BR_X'), sbase1_2=case['baseMVA'], windv1=ratio, windv2=1.0, ang1=shift, wdg1rate1=b.num('RATE_A'))
            # a magnetising admittance; a large one stays at both ends, like the charging of a line
            if charging < 0 and abs(charging * complex(b.num('BR_R'), b.num('BR_X'))) < 1e-4:
                row['mag2'] = charging / ratio ** 2
            else:
                row.update(charge1=charging / 2 / ratio ** 2, charge2=charging / 2)
            result['transformer'].append(row)
        else:
            result['acline'].append(Row(**common, rpu=b.num('BR_R'), xpu=b.num('BR_X'), bpu=charging, rate1=b.num('RATE_A')))
    return result


class MatpowerImport(BusBranch):
    zero_impedance = 1e-6      # below it (1e-8 ohm in case16am) the admittance drowns every mismatch in rounding errors: a connection
    equal_limits_fix_q = False              # runpf lets such a generator hold its voltage

    def __init__(self, case):
        super().__init__('MATPOWER', case['name'], 50.0 if re.search(r'pegase|rte|polish|\d(sp|wp|sop|wop|op)$', case['name'], re.I) else 60.0, case['baseMVA'], tables(case))
        self.case, self.priced = case, 0

    def made(self, table, index, row):
        """The kind of a generating unit, and its cost for the optimal power flow."""
        n = row.int('row')
        for field in ('gentype', 'genfuel'):
            values = self.case.get(field) or []
            kind = _KINDS.get(values[n].strip().upper()) if n < len(values) else None
            if kind and table == 'sgen':
                self.net.sgen.at[index, 'type'] = kind
                break
        costs = self.case.get('gencost') or []
        if n >= len(costs) or len(costs[n]) < 5:
            return
        model, count, values = int(costs[n][0]), int(costs[n][3]), costs[n][4:]
        if model == 2 and 1 <= count <= 3 and len(values) >= count:
            c = [0.0] * (3 - count) + list(values[:count])
            if any(c):
                pp.create_poly_cost(self.net, index, table, cp1_eur_per_mw=c[1], cp0_eur=c[2], cp2_eur_per_mw2=c[0])
                self.priced += 1
        elif model == 1 or count > 3:
            self.list('Costs with break points or of higher order are not imported: {names}.', self.net[table].name.at[index])

    def dc_lines(self):
        for n, d in _rows(self.case, 'dcline'):
            ends = [d.int('F_BUS'), d.int('T_BUS')]
            if any(e not in self.bus for e in ends):
                continue
            name, on = f'DC line {n + 1}', d.int('BR_STATUS', 1) != 0
            for number, power, volts, end in ((ends[0], -d.num('PF'), d.num('VF', 1.0), 'from'), (ends[1], d.num('PT') or d.num('PF') * (1 - d.num('LOSS1')) - d.num('LOSS0'), d.num('VT', 1.0), 'to')):
                index = self._holds(number, power, volts, f'{name} {end}', on)
                low, high = (d.num(f'{k}{end[0].upper()}') for k in ('QMIN', 'QMAX'))
                if high > low:
                    self.net.gen.loc[index, ['min_q_mvar', 'max_q_mvar']] = low, high
            self.list('DC lines are a generator at each end, with the power they exchange with the AC network: {names}.', name)

    def dc_links(self):
        self.dc_lines()
        self.note(f'The file does not say the frequency: {self.f:g} Hz is set. It only matters for the capacitance of the lines.')
        if self.priced:
            self.note(f'Generator costs are imported for the optimal power flow: {self.priced}.')
        for text in self.case['skipped']:
            self.list('ENTER THE DATA these statements of the file change; they were not carried out: {names}.', text[:90])


def read(text):
    """The pandapower network of a MATPOWER case. Raises NotReadable with a message for the user."""
    return MatpowerImport(parse(text)).build()
