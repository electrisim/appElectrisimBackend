# -*- coding: utf-8 -*-
"""Import of PSS/E power flow cases: RAW files of versions 29 to 35 and the JSON variant RAWX.

parse(text) gives the tables with the field names of RAWX, whatever the version; bus_branch_import.py builds the network.
A record may leave out values, in the middle (,,) or at the end; they have the defaults of PSS/E.
"""
import json
import re

from bus_branch_import import BusBranch, Row
from import_common import NotReadable

_MACHINE = 'ibus machid pg qg qt qb vs ireg mbase zr zx rt xt gtap stat rmpct pt pb o1 f1 o2 f2 o3 f3 o4 f4 wmod wpf'
_RATES = ' '.join(f'rate{n}' for n in range(1, 13))
_WINDING = 'windv nomv ang {rates} cod cont {node}rma rmi vma vmi ntp tab cr cx cnxa'
_DC_END = 'ip{e} nb{e} anmx{e} anmn{e} rc{e} xc{e} ebas{e} tr{e} tap{e} tmx{e} tmn{e} stp{e} ic{e} {node}if{e} it{e} id{e} xcap{e}'
_VSC_END = 'ibus type mode dcset acset aloss bloss minloss smax imax pwf maxq minq vsreg {node}rmpct'
_TEXT = {'name', 'loadid', 'machid', 'shntid', 'ckt', 'vecgrp', 'imid', 'met', 'rmidnt', 'idr', 'idi', 'eqid', 'mname', 'loadtype', 'model', 'arname', 'zoname'}
_BLOCKS = ' '.join(f'n{k} b{k}' for k in range(1, 9))

# What follows "BEGIN" in the line between two sections, and the order for files without these words
_SECTIONS = {'AREA': 'area', 'AREA INTERCHANGE': 'area', 'ZONE': 'zone', 'BUS': 'bus', 'LOAD': 'load', 'FIXED SHUNT': 'fixshunt', 'FIXED BUS SHUNT': 'fixshunt', 'GENERATOR': 'generator', 'BRANCH': 'acline', 'NONTRANSFORMER BRANCH': 'acline',
             'SYSTEM SWITCHING DEVICE': 'sysswd', 'TRANSFORMER': 'transformer', 'TWO-TERMINAL DC': 'twotermdc', 'TWO-TERMINAL DC LINE': 'twotermdc', 'VSC DC LINE': 'vscdc',
             'VOLTAGE SOURCE CONVERTER': 'vscdc', 'IMPEDANCE CORRECTION': 'impcor', 'TRANSFORMER IMPEDANCE CORRECTION': 'impcor', 'MULTI-TERMINAL DC': 'ntermdc', 'MULTI-TERMINAL DC LINE': 'ntermdc',
             'FACTS DEVICE': 'facts', 'FACTS CONTROL DEVICE': 'facts', 'FACTS': 'facts', 'SWITCHED SHUNT': 'swshunt', 'GNE': 'gne', 'GNE DEVICE': 'gne', 'INDUCTION MACHINE': 'indmach'}
_KEYS = {'bus': ('ibus',), 'load': ('ibus', 'loadid'), 'generator': ('ibus', 'machid'), 'acline': ('ibus', 'jbus', 'ckt'), 'transformer': ('ibus', 'jbus', 'kbus', 'ckt')}
_ORDER_30 = ('bus', 'load', 'generator', 'acline', 'transformer', 'area', 'twotermdc', 'vscdc', 'swshunt', 'impcor', 'ntermdc', 'msline', 'zone', 'iatrans', 'owner', 'facts')
_ORDER_33 = ('bus', 'load', 'fixshunt', 'generator', 'acline', 'transformer', 'area', 'twotermdc', 'vscdc', 'impcor', 'ntermdc', 'msline', 'zone', 'iatrans', 'owner', 'facts',
             'swshunt', 'gne', 'indmach')
_ORDER_35 = ('system', 'bus', 'load', 'fixshunt', 'generator', 'acline', 'sysswd', *_ORDER_33[5:], 'sub')


def _fields(version):
    """{table: names of the values in one record}; a list of lists where a record has several lines."""
    v30, v33, v35 = version <= 30, 30 < version < 34, version >= 35
    node = 'node ' if v35 else ''
    winding = _WINDING.format(rates='rate1 rate2 rate3' if version < 34 else _RATES, node=node)
    ends = {e: _DC_END.format(e=e, node=f'nd{e} ' if v35 else '') for e in 'ri'}
    names = {
        'bus': 'ibus name baskv ide gl bl area zone vm va owner' if v30 else 'ibus name baskv ide area zone owner vm va nvhi nvlo evhi evlo',
        'load': 'ibus loadid stat area zone pl ql ip iq yp yq owner scale intrpt dgenp dgenq dgenm loadtype',
        'fixshunt': 'ibus shntid stat gl bl',
        'generator': _MACHINE.replace('ireg', 'ireg nreg').replace('pb ', 'pb baslod ') if v35 else _MACHINE,
        'acline': 'ibus jbus ckt rpu xpu bpu ' + (f'name {_RATES} gi bi gj bj stat met len' if version >= 34 else 'rate1 rate2 rate3 gi bi gj bj stat ' + ('len' if v30 else 'met len')),
        'sysswd': f'ibus jbus ckt xpu {_RATES} stat nstat met stype name',
        'facts': ('number ' if v30 else 'name ') + 'ibus jbus mode pdes qdes vset shmx trmx vtmn vtmx vsmx imx linx rmpct owner set1 set2 vsref fcreg ' + ('nreg ' if v35 else '') + 'mname',
        'swshunt': ('ibus shntid modsw adjm stat vswhi vswlo swreg nreg rmpct rmidnt binit ' + ' '.join(f's{k} n{k} b{k}' for k in range(1, 9))) if v35 else
                   ('ibus modsw vswhi vswlo swreg rmpct rmidnt binit ' + _BLOCKS) if version < 32 else ('ibus modsw adjm stat vswhi vswlo swreg rmpct rmidnt binit ' + _BLOCKS),
        'indmach': 'ibus imid stat sc dc area zone owner tc bc mbase ratekv pcode pset',
        'gne': 'name model nterm bus1 bus2',
        'area': 'iarea isw pdes ptol arname',
        'zone': 'izone zoname'}
    lines = {
        'transformer': ['ibus jbus kbus ckt cw cz cm mag1 mag2 nmet name stat o1 f1 o2 f2 o3 f3 o4 f4 vecgrp zcod',
                        'r1_2 x1_2 sbase1_2 r2_3 x2_3 sbase2_3 r3_1 x3_1 sbase3_1 vmstar anstar', *(_numbered(winding, n) for n in '123')],
        'twotermdc': [('number' if v30 else 'name') + ' mdc rdc setvl vschd vcmod rcomp delti met dcvmin cccitmx cccacc', ends['r'], ends['i']],
        'vscdc': ['name mdc rdc', *(_numbered(_VSC_END.format(node='nreg ' if v35 else ''), n) for n in '12')]}
    del v33
    return {k: v.split() for k, v in names.items()}, {k: [line.split() for line in v] for k, v in lines.items()}


def _numbered(names, n):
    return ' '.join(f'wdg{n}{x}' if x.startswith('rate') else f'{x}{n}' for x in names.split())


_TOKEN = re.compile(r"\s*(?:'([^']*)'|\"([^\"]*)\"|([^,'\"]*))\s*(,|$)")


def split(line):
    """(values, True when a comment follows) of one line: separated by commas or blanks, texts in quotes, "/" starts a comment."""
    quote, end = None, len(line)
    for i, c in enumerate(line):
        if quote:
            quote = None if c == quote else quote
        elif c in '\'"':
            quote = c
        elif c == '/':
            end = i
            break
    text = line[:end].strip()
    if ',' not in text:
        return [a or b or c for a, b, c in re.findall(r"'([^']*)'|\"([^\"]*)\"|(\S+)", text)], end < len(line)
    values, at = [], 0
    while at <= len(text):
        m = _TOKEN.match(text, at)
        if not m:                                   # a quote in the middle of a name: up to the next comma
            stop = text.find(',', at)
            stop = len(text) if stop < 0 else stop
            values.append(text[at:stop].strip(' \'"'))
            at = stop + 1
            continue
        a, b, c = m.group(1), m.group(2), m.group(3)
        # blanks between plain values separate them as well
        values += [a if a is not None else b] if a is not None or b is not None else c.split() or ['']
        if m.group(4) != ',':
            break
        at = m.end()
    return values, end < len(line)


def _value(name, text):
    if name in _TEXT:
        return text.strip()
    text = text.strip()
    if not text:
        return None
    try:
        return float(re.sub(r'(?<=[\d.])[dD](?=[-+\d])', 'E', text))
    except ValueError:
        return text


def _row(names, values, into=None):
    row = Row() if into is None else into
    for name, value in zip(names, values):
        value = _value(name, value)
        if value not in (None, ''):
            row[name] = value
    return row


def parse(text):
    """(case, tables): case has sbase, basfrq, rev, title."""
    text = str(text or '').lstrip('\ufeff')
    if text.lstrip()[:1] == '{':
        return _parse_rawx(text)
    lines = [l for l in text.splitlines() if not l.startswith('@!')]
    while lines and not lines[0].strip():
        lines.pop(0)
    head, _ = split(lines[0]) if lines else ([], False)
    try:
        numbers = [float(x) if x.strip() else None for x in head[:6]]
    except ValueError:
        numbers = []
    if len(lines) < 5 or len(numbers) < 2 or numbers[0] not in (0.0, 1.0) or not numbers[1]:
        raise NotReadable('This is no PSS/E power flow file in text format (RAW): its first line does not have a system base. Binary cases (.sav) cannot be read. '
                          'In PSS/E, save the case as "Power Flow Raw Data" (File > Save, or RAWD) and import that file.')
    if numbers[0] == 1.0:
        raise NotReadable('This RAW file only has changes for another case (its first value, IC, is 1). Save the whole case and import that file.')
    numbers += [None] * (6 - len(numbers))
    version = int(numbers[2] or _guess_version(lines))
    case = {'sbase': numbers[1], 'rev': version, 'basfrq': numbers[5] or 60.0, 'title': ' '.join(l.strip() for l in lines[1:3] if l.strip())}
    order = _ORDER_30 if version <= 30 else _ORDER_33 if version < 34 else _ORDER_35
    single, several = _fields(version)
    tables, position, current = {}, 0, order[0]
    i = 3
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        values, comment = split(line)
        if values and values[0] in ('Q', 'q') and len(values) == 1:
            break
        if values and values[0] == '0' and (len(values) == 1 or re.match(r'[A-Za-z]', values[1] or ' ')):
            position += 1
            named = re.search(r'\bBEGIN\s+(.+?)(?:\s+DATA\b|\s*$)', line, re.I)
            word = named.group(1).strip().upper() if named else None
            if word in _SECTIONS:
                current = _SECTIONS[word]
                position = order.index(current) if current in order else position
            elif word:                              # a section that is not needed here: areas, zones, owners, substations
                current = 'other'
            else:
                current = order[position] if position < len(order) else 'other'
            continue
        if current == 'system' and version >= 34 and values and re.fullmatch(r'\d+', values[0]) and len(values) > 5 and not any(re.match(r'GENERAL|GAUSS|RATING', l) for l in lines[3:40]):
            current, position = 'bus', 1            # a file without the system-wide section
        if current in several:
            names = several[current]
            count = len(names) if current != 'transformer' else 5 if len(values) > 2 and _value('kbus', values[2] or '0') else 4
            row = _row(names[0], values)
            for n in range(1, count):
                while i < len(lines) and not lines[i].strip():
                    i += 1
                if i < len(lines):
                    _row(names[n], split(lines[i])[0], row)
                    i += 1
            tables.setdefault(current, []).append(row)
        elif current == 'impcor':
            _correction_rows(tables, values, version)
        elif current in single:
            tables.setdefault(current, []).append(_row(single[current], values))
        elif current == 'ntermdc':
            if values and not re.fullmatch(r'[-+\d.eE]*', values[0]):       # the first line of a link has its name
                tables.setdefault(current, []).append(_row(['name'], values))
    if version <= 30:
        for b in tables.get('bus', []):             # the shunts were part of the busbars
            if b.num('gl') or b.num('bl'):
                tables.setdefault('fixshunt', []).append(Row(ibus=b['ibus'], gl=b.num('gl'), bl=b.num('bl')))
    return case, _checked(tables)


def _correction_rows(tables, values, version):
    """Impedance correction: pairs of tap and factor; from version 34 the factor is complex, and a table has several lines."""
    numbers = [_value('tap', v) if v else 0.0 for v in values]
    if any(isinstance(n, str) for n in numbers):
        return
    rows = tables.setdefault('impcor', [])
    width = 2 if version < 34 else 3
    if len(numbers) % width == 1:
        tables['_impcor'] = numbers.pop(0)
    for n in range(0, len(numbers) - width + 1, width):
        if numbers[n + 1]:
            rows.append(Row(itable=tables.get('_impcor'), tap=numbers[n], refact=numbers[n + 1]))


def _guess_version(lines):
    """Without a version in the first line: from the number of values in a branch or busbar record."""
    text = '\n'.join(lines[:60])
    if re.search(r'BEGIN BUS DATA', text, re.I):
        return 34
    values, _ = split(lines[3])
    return 30 if len(values) == 11 else 33


def _parse_rawx(text):
    try:
        network = json.loads(text)['network']
        case = Row(zip(network['caseid']['fields'], network['caseid']['data']))
        tables = {}
        for name, table in network.items():
            fields, data = table.get('fields') or [], table.get('data') or []
            if data and not isinstance(data[0], list):
                data = [data]
            tables[name] = [Row({k: v for k, v in zip(fields, record) if v not in (None, '')}) for record in data]
    except (ValueError, KeyError, TypeError, AttributeError) as problem:
        raise NotReadable('This is no PSS/E case in the RAWX format: it has no "network" with a "caseid".') from problem
    return {'sbase': case.num('sbase', 100.0) or 100.0, 'rev': case.int('rev', 35), 'basfrq': case.num('basfrq', 60.0) or 60.0,
            'title': ' '.join(case.text(k) for k in ('title1', 'title2') if case.text(k))}, _checked(tables)


def _checked(tables):
    tables.pop('_impcor', None)
    if not tables.get('bus'):
        raise NotReadable('The file has no busbars.')
    for name, keys in _KEYS.items():                # a record that comes twice: PSS/E keeps the later one
        if name in tables:
            found = {}
            for row in tables[name]:
                ends = tuple(sorted(abs(row.int(k)) for k in keys if k.endswith('bus')))
                found.pop((ends, *(row.text(k) for k in keys if not k.endswith('bus'))), None)
                found[(ends, *(row.text(k) for k in keys if not k.endswith('bus')))] = row
            tables[name] = list(found.values())
    return tables


class PsseImport(BusBranch):
    def __init__(self, case, tables):
        super().__init__('PSS/E', case['title'][:80], case['basfrq'] if 40 <= case['basfrq'] <= 70 else 60.0, case['sbase'], tables)
        threshold = next((r.num('thrshz') for r in tables.get('general', []) if r.num('thrshz') > 0), None)
        if threshold:
            self.zero_impedance = threshold


def read(text):
    """The pandapower network of a RAW or RAWX file. Raises NotReadable with a message for the user."""
    return PsseImport(*parse(text)).build()
