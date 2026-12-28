"""Network exchange: read PSS/E RAW (versions 29 to 35) and MATPOWER case files, write both.

Reading builds a pandapower network, which the import endpoint turns into a diagram. Writing uses
the bus-branch model of the solved network, so what a program reads there gives the same load flow.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandapower as pp

from .common import Result, fmt, plural

RATING_NONE_KA = 99.0
BASE_MVA = 100.0


class ImportProblem(ValueError):
    """The file cannot be read; the text is shown to the user."""


# ---------------------------------------------------------------------------------- PSS/E RAW

def _fields(line):
    """Values of one record: quoted names keep their commas, everything after an unquoted / is a comment."""
    out, cell, quoted = [], '', False
    for ch in line:
        if ch == "'":
            quoted = not quoted
        elif ch == '/' and not quoted:
            break
        elif ch == ',' and not quoted:
            out.append(cell.strip())
            cell = ''
        else:
            cell += ch
    out.append(cell.strip())
    return out


def _f(fields, k, default=0.0):
    try:
        return float(fields[k].replace('D', 'E').replace('d', 'e')) if k < len(fields) and fields[k] != '' else default
    except ValueError:
        return default


def _i(fields, k, default=0):
    return int(_f(fields, k, default))


# order of the data blocks up to the ones that are read
_SECTIONS_30 = ['bus', 'load', 'gen', 'branch', 'transformer', 'area', 'dc2', 'vscdc', 'swshunt']
_SECTIONS_33 = ['bus', 'load', 'fixshunt', 'gen', 'branch', 'transformer', 'area', 'dc2', 'vscdc', 'zcorr', 'dcmt', 'msline', 'zone', 'transfer', 'owner', 'facts', 'swshunt']
_SECTIONS_34 = ['system'] + _SECTIONS_33[:5] + ['switch'] + _SECTIONS_33[5:]
_NAMED = [('FIXED SHUNT', 'fixshunt'), ('SWITCHED SHUNT', 'swshunt'), ('SYSTEM SWITCHING', 'switch'), ('SWITCHING DEVICE', 'switch'), ('GENERATOR', 'gen'), ('TRANSFORMER', 'transformer'), ('BRANCH', 'branch'), ('LOAD', 'load')]


def _raw_sections(text):
    lines = [l for l in text.replace('\r', '').split('\n') if not l.lstrip().startswith('@!')]
    if len(lines) < 5:
        raise ImportProblem('The file is too short for a PSS/E RAW file.')
    head = _fields(lines[0])
    version = _i(head, 2, 33)
    if not 1 <= _f(head, 1, 0) <= 1e5 or not 20 <= version <= 40:
        raise ImportProblem('The first line is not the header of a PSS/E RAW file (IC, SBASE, REV, ...).')
    order = _SECTIONS_34 if version >= 34 else (_SECTIONS_33 if version >= 31 else _SECTIONS_30)
    sections, k, name = {s: [] for s in order}, 0, order[0]
    for line in lines[3:]:
        stripped = line.strip()
        if stripped.upper() == 'Q':
            break
        if re.match(r'^0\s*(/|$)', stripped):
            k += 1
            if k >= len(order):
                break
            name = order[k]
            # Files name the next block in the comment ("BEGIN LOAD DATA"): trust that over the order.
            begin = re.search(r'BEGIN\s+(.*?)\s*DATA', stripped.upper())
            if begin:
                hit = next((s for words, s in _NAMED if begin.group(1).startswith(words)), None)
                if hit in order:
                    name, k = hit, order.index(hit)
            continue
        if stripped:
            sections[name].append(stripped)
    return version, _f(head, 1, 100.0), _f(head, 5, 60.0) or 60.0, sections


def read_raw(text):
    """PSS/E RAW text -> (pandapower network, notes)."""
    version, base, f_hz, data = _raw_sections(text)
    if not data['bus']:
        raise ImportProblem('The file has no bus data.')
    net = pp.create_empty_network(sn_mva=base, f_hz=f_hz if f_hz in (50.0, 60.0) else 60.0)
    omega = 2 * math.pi * net.f_hz
    notes, bus, kv, kind, start = [], {}, {}, {}, {}
    names = {}
    for line in data['bus']:
        r = _fields(line)
        number = _i(r, 0)
        old = version <= 30
        code = _i(r, 3, 1)
        vm, va = (_f(r, 8, 1.0), _f(r, 9)) if old else (_f(r, 7, 1.0), _f(r, 8))
        volts = _f(r, 2)
        if volts <= 0:
            volts = 1.0
            notes.append(f'Bus {number} has no base voltage in the file: 1 kV used.')
        label = r[1].strip() if len(r) > 1 else ''
        label = label or f'Bus {number}'
        names[label] = names.get(label, 0) + 1
        bus[number] = pp.create_bus(net, volts, name=label if names[label] == 1 else f'{label} ({number})', in_service=code != 4)
        kv[number], kind[number], start[number] = volts, code, (vm, va)
        if old and (_f(r, 4) or _f(r, 5)):
            pp.create_shunt(net, bus[number], p_mw=_f(r, 4), q_mvar=-_f(r, 5), name=f'Shunt {number}')

    def known(number, what):
        if number not in bus:
            raise ImportProblem(f'{what} refers to bus {number}, which is not in the bus data.')
        return bus[number]
    for n, line in enumerate(data['load']):
        r = _fields(line)
        b = known(_i(r, 0), f'Load {n + 1}')
        vm = start[_i(r, 0)][0]
        p = [_f(r, 5), _f(r, 7) * vm, _f(r, 9) * vm ** 2]
        q = [_f(r, 6), _f(r, 8) * vm, -_f(r, 10) * vm ** 2]
        if any(p[1:]) or any(q[1:]):
            notes.append(f'Load at bus {_i(r, 0)}: constant-current and constant-impedance parts were taken as power at the voltage of the file.')
        pp.create_load(net, b, p_mw=sum(p), q_mvar=sum(q), name=f'Load {_i(r, 0)}-{(r[1].strip() if len(r) > 1 else "1") or 1}', in_service=_i(r, 2, 1) == 1)
    for line in data.get('fixshunt', []):
        r = _fields(line)
        pp.create_shunt(net, known(_i(r, 0), 'A fixed shunt'), p_mw=_f(r, 3), q_mvar=-_f(r, 4), name=f'Shunt {_i(r, 0)}', in_service=_i(r, 2, 1) == 1)
    slack_done = set()
    for line in data['gen']:
        r = _fields(line)
        number = _i(r, 0)
        b = known(number, 'A generator')
        on, vs = _i(r, 14, 1) == 1, _f(r, 6, 1.0) or 1.0
        rating = _f(r, 8, base) or base
        label = f"Gen {number}-{(r[1].strip() if len(r) > 1 else '1') or 1}"
        limits = dict(max_q_mvar=_f(r, 4, 9999.0), min_q_mvar=_f(r, 5, -9999.0))
        power = dict(max_p_mw=_f(r, 16, 9999.0), min_p_mw=_f(r, 17, -9999.0))
        if kind[number] == 3 and on and number not in slack_done:
            pp.create_ext_grid(net, b, vm_pu=vs, va_degree=start[number][1], name=label, s_sc_max_mva=rating / max(_f(r, 10, 1.0), 0.01), rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
            slack_done.add(number)
        elif kind[number] in (2, 3):
            pp.create_gen(net, b, p_mw=_f(r, 2), vm_pu=vs, sn_mva=rating, name=label, in_service=on, **limits, **power)
        else:
            pp.create_sgen(net, b, p_mw=_f(r, 2), q_mvar=_f(r, 3), sn_mva=rating, name=label, in_service=on)
    if not slack_done:
        raise ImportProblem('No swing bus (bus type 3) with a generator in service was found.')

    def branch_name(a, b, circuit):
        return f"{net.bus.name.at[bus[a]]} - {net.bus.name.at[bus[b]]}" + (f' ({circuit})' if circuit not in ('', '1') else '')
    for line in data['branch']:
        r = _fields(line)
        a, b = _i(r, 0), abs(_i(r, 1))
        known(a, 'A branch'), known(b, 'A branch')
        circuit = r[2].strip() if len(r) > 2 else '1'
        res, x, charge = _f(r, 3), _f(r, 4), _f(r, 5)
        if version >= 34:
            rate, shunts, on = _f(r, 7), [_f(r, k) for k in (19, 20, 21, 22)], _i(r, 23, 1) == 1
        else:
            rate, shunts, on = _f(r, 6), [_f(r, k) for k in (9, 10, 11, 12)], _i(r, 13, 1) == 1
        for number, g, s in ((a, *shunts[:2]), (b, *shunts[2:])):
            if g or s:
                pp.create_shunt(net, bus[number], p_mw=g * base, q_mvar=-s * base, name=f'Line shunt {number}', in_service=on)
        name = branch_name(a, b, circuit)
        if circuit[:1] in ('@', '*') or (abs(x) <= 1e-4 and res == 0 and charge == 0):
            pp.create_switch(net, bus[a], bus[b], 'b', closed=on, name=name)
        elif abs(kv[a] - kv[b]) > 0.02 * kv[a]:
            pp.create_impedance(net, bus[a], bus[b], rft_pu=res, xft_pu=x, sn_mva=base, name=name, in_service=on)
            for number in (a, b) if charge else ():       # an impedance has no charging of its own
                pp.create_shunt(net, bus[number], p_mw=0.0, q_mvar=-charge / 2 * base, name=f'{name} charging', in_service=on)
        else:
            z_base = kv[a] ** 2 / base
            pp.create_line_from_parameters(net, bus[a], bus[b], 1.0, r_ohm_per_km=res * z_base, x_ohm_per_km=x * z_base, c_nf_per_km=charge / z_base / omega * 1e9,
                                           max_i_ka=rate / (math.sqrt(3) * kv[a]) if rate > 0 else RATING_NONE_KA, name=name, in_service=on, type='ol')
    if data['branch']:
        notes.append('The file has no line lengths: every line is 1 km long and carries its total impedance.')

    # transformers: four records for two windings, five for three
    rows, k = data['transformer'], 0
    while k < len(rows):
        first = _fields(rows[k])
        three = _i(first, 2) != 0
        size = 5 if three else 4
        if k + size > len(rows):
            raise ImportProblem('The transformer data ends in the middle of a record.')
        r = [_fields(rows[k + n]) for n in range(size)]
        k += size
        numbers = [_i(first, n) for n in (range(3) if three else range(2))]
        for number in numbers:
            known(number, 'A transformer')
        cw, cz, cm, stat = _i(first, 4, 1), _i(first, 5, 1), _i(first, 6, 1), _i(first, 11, 1)
        circuit = first[3].strip() if len(first) > 3 else '1'
        label = (first[10].strip() if len(first) > 10 else '') or branch_name(numbers[0], numbers[1], circuit)
        windings = []
        for n, number in enumerate(numbers):
            w = r[2 + n]
            ratio, nominal = _f(w, 0, 1.0), _f(w, 1)
            nominal = nominal or kv[number]
            volts = ratio * kv[number] if cw == 1 else (ratio if cw == 2 else ratio * nominal)
            windings.append({'number': number, 'v': volts, 'nominal': nominal, 'shift': _f(w, 2), 'rate': _f(w, 3)})

        def impedance(pair, sbase, wound):
            res, x = pair
            if cz == 1:
                return complex(res, x), base
            if cz == 3:
                res = res / (sbase * 1e6)
                x = math.sqrt(max(x ** 2 - res ** 2, 0.0))
            # on the winding base: from the nominal winding voltage to the bus base voltage
            return complex(res, x) * (wound['nominal'] / kv[wound['number']]) ** 2 * base / sbase, base
        magnet = complex(_f(first, 7), _f(first, 8))
        if cm == 2:
            loss = magnet.real / 1e6 / base
            sb = _f(r[1], 2, base) or base
            magnet = complex(loss, -math.sqrt(max((magnet.imag * sb / base) ** 2 - loss ** 2, 0.0)))
        if not three:
            z, _ = impedance((_f(r[1], 0), _f(r[1], 1)), _f(r[1], 2, base) or base, windings[0])
            hv, lv = (0, 1) if kv[numbers[0]] >= kv[numbers[1]] else (1, 0)
            sn = windings[0]['rate'] or _f(r[1], 2, base) or base
            # Impedance between the ideal ratios of both windings, in p.u. on the winding voltages
            vk, vkr = 100 * abs(z) * sn / base, 100 * z.real * sn / base
            if z.imag < 0:
                pp.create_impedance(net, bus[numbers[0]], bus[numbers[1]], rft_pu=z.real, xft_pu=z.imag, sn_mva=base, name=label, in_service=stat != 0)
                notes.append(f'Transformer {label} has a negative reactance and became an impedance without its ratio.')
                continue
            shift = windings[hv]['shift'] - windings[lv]['shift']
            pp.create_transformer_from_parameters(net, bus[numbers[hv]], bus[numbers[lv]], sn_mva=sn, vn_hv_kv=windings[hv]['v'], vn_lv_kv=windings[lv]['v'], vkr_percent=vkr, vk_percent=max(vk, 1e-3),
                                                  pfe_kw=0.0, i0_percent=0.0, shift_degree=shift, name=label, in_service=stat != 0)
        else:
            z = [impedance((_f(r[1], 3 * n), _f(r[1], 3 * n + 1)), _f(r[1], 3 * n + 2, base) or base, windings[n])[0] for n in range(3)]
            star = [(z[0] + z[2] - z[1]) / 2, (z[0] + z[1] - z[2]) / 2, (z[1] + z[2] - z[0]) / 2]
            # A star branch can be zero (one winding pair is the sum of the others): keep it solvable.
            star = [value if abs(value) > 1e-4 else 1e-4j for value in star]
            top = max(range(3), key=lambda n: windings[n]['v'])
            star_kv = kv[numbers[top]]
            middle = pp.create_bus(net, star_kv, name=f'{label} star point')
            off = {0: (0, 1, 2), 1: (), 2: (1,), 3: (2,), 4: (0,)}.get(stat, ())
            for n, wound in enumerate(windings):
                sn = wound['rate'] or base
                on = n not in off
                pp.create_transformer_from_parameters(net, middle, bus[numbers[n]], sn_mva=sn, vn_hv_kv=star_kv, vn_lv_kv=wound['v'], vkr_percent=100 * star[n].real * sn / base,
                                                      vk_percent=math.copysign(100 * abs(star[n]) * sn / base, star[n].imag), pfe_kw=0.0, i0_percent=0.0, shift_degree=-wound['shift'],
                                                      name=f'{label} winding {n + 1}', in_service=on)
            notes.append(f'Three-winding transformer {label} became three two-winding transformers with a common star point.')
        if abs(magnet) > 0:
            pp.create_shunt(net, bus[numbers[0]], p_mw=magnet.real * base, q_mvar=-magnet.imag * base, name=f'{label} magnetising', in_service=stat != 0)
    for line in data.get('swshunt', []):
        r = _fields(line)
        if version >= 35:
            on, q = _i(r, 4, 1) == 1, _f(r, 11)
        elif version >= 32:
            on, q = _i(r, 3, 1) == 1, _f(r, 9)
        else:
            on, q = True, _f(r, 7)
        if q:
            pp.create_shunt(net, known(_i(r, 0), 'A switched shunt'), p_mw=0.0, q_mvar=-q, name=f'Switched shunt {_i(r, 0)}', in_service=on)
    for section, label in (('dc2', 'two-terminal DC lines'), ('vscdc', 'VSC DC lines'), ('dcmt', 'multi-terminal DC lines'), ('facts', 'FACTS devices'), ('switch', 'switching devices')):
        if data.get(section):
            notes.append(f'{plural(len(data[section]), "record")} of {label} not read.')
    return net, list(dict.fromkeys(notes))


# ---------------------------------------------------------------------------------- MATPOWER

def _matrix(text, name):
    found = re.search(r'\bmpc\.' + name + r'\s*=\s*\[(.*?)\]\s*;', text, re.S)
    if not found:
        return None
    rows = []
    for raw in re.split(r'[;\n]', found.group(1)):
        cells = raw.replace(',', ' ').split()
        if cells:
            rows.append([float(c) for c in cells])
    width = max((len(r) for r in rows), default=0)
    if any(len(r) != width for r in rows):
        raise ImportProblem(f'The rows of mpc.{name} do not all have the same number of columns.')
    return np.array(rows, float)


def read_matpower(text, f_hz=50.0):
    """MATPOWER case file (version 2) -> (pandapower network, notes)."""
    names = re.search(r'\bmpc\.bus_name\s*=\s*\{(.*?)\}\s*;', text, re.S)
    text = re.sub(r'%.*', '', text)
    base = re.search(r'\bmpc\.baseMVA\s*=\s*([\d.eE+]+)', text)
    bus, gen, branch = (_matrix(text, n) for n in ('bus', 'gen', 'branch'))
    if bus is None or gen is None or branch is None or base is None:
        raise ImportProblem('This is not a MATPOWER case file (version 2): mpc.baseMVA, mpc.bus, mpc.gen and mpc.branch are needed.')
    if bus.shape[1] < 13 or gen.shape[1] < 10 or branch.shape[1] < 11:
        raise ImportProblem('The bus, gen or branch matrix has too few columns for a MATPOWER case (version 2).')
    base = float(base.group(1))
    net = pp.create_empty_network(sn_mva=base, f_hz=f_hz)
    omega = 2 * math.pi * f_hz
    labels = re.findall(r"'([^']*)'", names.group(1)) if names else []
    index, kv, notes = {}, {}, []
    for n, r in enumerate(bus):
        number = int(r[0])
        volts = r[9] if r[9] > 0 else 1.0
        if r[9] <= 0:
            notes.append(f'Bus {number} has no base voltage in the file: 1 kV used.')
        index[number] = pp.create_bus(net, volts, name=(labels[n].strip() if n < len(labels) and labels[n].strip() else f'Bus {number}'), in_service=int(r[1]) != 4, max_vm_pu=r[11], min_vm_pu=r[12])
        kv[number] = volts
        if r[2] or r[3]:
            pp.create_load(net, index[number], p_mw=r[2], q_mvar=r[3], name=f'Load {number}')
        if r[4] or r[5]:
            pp.create_shunt(net, index[number], p_mw=r[4], q_mvar=-r[5], name=f'Shunt {number}')
    code = {int(r[0]): int(r[1]) for r in bus}
    angle = {int(r[0]): float(r[8]) for r in bus}
    slack = set()
    for n, r in enumerate(gen):
        number = int(r[0])
        if number not in index:
            raise ImportProblem(f'Generator {n + 1} refers to bus {number}, which is not in the bus matrix.')
        on, rating = r[7] > 0, r[6] if r[6] > 0 else base
        label = f'Gen {number}' + (f'-{n + 1}' if (gen[:, 0] == number).sum() > 1 else '')
        if code[number] == 3 and on and number not in slack:
            pp.create_ext_grid(net, index[number], vm_pu=r[5], va_degree=angle[number], name=label)
            slack.add(number)
        elif code[number] in (2, 3):
            pp.create_gen(net, index[number], p_mw=r[1], vm_pu=r[5], sn_mva=rating, max_q_mvar=r[3], min_q_mvar=r[4], max_p_mw=r[8], min_p_mw=r[9], name=label, in_service=bool(on))
        else:
            pp.create_sgen(net, index[number], p_mw=r[1], q_mvar=r[2], sn_mva=rating, name=label, in_service=bool(on))
    if not slack:
        raise ImportProblem('No reference bus (type 3) with a generator in service was found.')
    for r in branch:
        a, b = int(r[0]), int(r[1])
        if a not in index or b not in index:
            raise ImportProblem(f'A branch refers to bus {a if a not in index else b}, which is not in the bus matrix.')
        res, x, charge, rate, tap, shift, on = r[2], r[3], r[4], r[5], r[8], r[9], r[10] > 0
        name = f'{net.bus.name.at[index[a]]} - {net.bus.name.at[index[b]]}'
        if tap == 0 and shift == 0 and abs(kv[a] - kv[b]) <= 0.02 * kv[a]:
            z_base = kv[a] ** 2 / base
            pp.create_line_from_parameters(net, index[a], index[b], 1.0, r_ohm_per_km=res * z_base, x_ohm_per_km=x * z_base, c_nf_per_km=charge / z_base / omega * 1e9,
                                           max_i_ka=rate / (math.sqrt(3) * kv[a]) if rate > 0 else RATING_NONE_KA, name=name, in_service=bool(on), type='ol')
            continue
        tap = tap or 1.0
        sn = rate if rate > 0 else base
        # MATPOWER puts the ideal ratio at the from bus and the impedance on the to side
        hv, lv, v_hv, v_lv, turn = (a, b, kv[a] * tap, kv[b], shift) if kv[a] >= kv[b] else (b, a, kv[b], kv[a] * tap, -shift)
        z = complex(res, x)
        if x <= 0:
            pp.create_impedance(net, index[a], index[b], rft_pu=res, xft_pu=x or 1e-6, sn_mva=base, name=name, in_service=bool(on))
            notes.append(f'Transformer {name} has no positive reactance and became an impedance without its ratio.')
            continue
        pp.create_transformer_from_parameters(net, index[hv], index[lv], sn_mva=sn, vn_hv_kv=v_hv, vn_lv_kv=v_lv, vkr_percent=100 * res * sn / base, vk_percent=100 * abs(z) * sn / base,
                                              pfe_kw=0.0, i0_percent=0.0, shift_degree=turn, name=name, in_service=bool(on))
        if charge:
            for number, factor in ((a, 1 / tap ** 2), (b, 1.0)):
                pp.create_shunt(net, index[number], p_mw=0.0, q_mvar=-charge / 2 * base * factor, name=f'{name} charging', in_service=bool(on))
    notes.append('The file has no line lengths: every line is 1 km long and carries its total impedance.')
    return net, list(dict.fromkeys(notes))


# ---------------------------------------------------------------------------------- UCTE-DEF

UCTE_LEVELS = {750: '0', 380: '1', 220: '2', 150: '3', 120: '4', 110: '5', 70: '6', 27: '7', 330: '8', 500: '9'}


def read_ucte(text):
    """UCTE-DEF text, read with pandapower's converter."""
    import os
    import tempfile
    from pandapower.converter.ucte.from_ucte import from_ucte
    if '##N' not in text or '##L' not in text:
        raise ImportProblem('This is not a UCTE-DEF file: the blocks ##N and ##L are missing.')
    handle, path = tempfile.mkstemp(suffix='.uct')
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as out:
            out.write(text)
        net = from_ucte(path, slack_as_gen=False)
    except ImportProblem:
        raise
    except Exception as exc:
        raise ImportProblem(f'The UCTE file could not be read: {exc}')
    finally:
        os.unlink(path)
    if not len(net.ext_grid):
        raise ImportProblem('The file has no slack node (type 3).')
    return net, ['The file has no line lengths: every line is 1 km long and carries its total impedance.']


def write_ucte(model):
    """UCTE-DEF text of a transmission network, or None when a voltage level has no UCTE code."""
    base, bus, gen, branch, names, labels = model
    codes, level = [], []
    for n, r in enumerate(bus):
        close = min(UCTE_LEVELS, key=lambda v: abs(v - r[9]))
        if abs(close - r[9]) > 0.12 * close:
            return None
        digits, k = '', n
        for _ in range(4):
            digits = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'[k % 36] + digits
            k //= 36
        codes.append(f'XB{digits}{UCTE_LEVELS[close]}1')
        level.append(close)
    if len(bus) > 36 ** 4:
        return None

    def number_field(value, width):
        """The most digits that fit the fixed width."""
        for digits in range(width - 2, -1, -1):
            text = f'{value:.{digits}f}'
            if len(text) <= width:
                return text.rjust(width)
        return f'{value:.0f}'[:width].rjust(width)
    out = ['##C 2007.05.01', 'Written by Electrisim: bus-branch model of the solved network', '##N', '##ZXX']
    power = {}
    for g in gen:
        n = int(g[0]) - 1
        old = power.get(n, (0.0, 0.0, 0.0, 0.0))
        power[n] = (old[0] + g[1], old[1] + g[2], old[2] + g[3], old[3] + g[4])
    for n, r in enumerate(bus):
        kind = {3: '3', 2: '2'}.get(int(r[1]), '0')
        p, q, q_max, q_min = power.get(n, (0.0, 0.0, 0.0, 0.0))
        cells = [number_field(r[7] * r[9], 6) if kind != '0' else ' ' * 6, number_field(r[2], 7), number_field(r[3], 7), number_field(-p, 7), number_field(-q, 7), ' ' * 7, ' ' * 7,
                 number_field(-q_min, 7) if kind == '2' else ' ' * 7, number_field(-q_max, 7) if kind == '2' else ' ' * 7]
        out.append(f"{codes[n]} {_ascii(names[n])[:12]:<12} 0 {kind} {' '.join(cells)}".rstrip())
    lines, transformers, count, skipped = [], [], {}, False
    for r, label in zip(branch, labels):
        a, b = int(r[0]) - 1, int(r[1]) - 1
        key = (min(a, b), max(a, b))
        count[key] = count.get(key, 0) + 1
        if count[key] > 35:
            return None
        order = '123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'[count[key] - 1]
        zb = bus[b, 9] ** 2 / base
        amps = r[5] / math.sqrt(3) / bus[a, 9] * 1000 if r[5] else 99999
        name = _ascii(label)[:12]
        if r[8] or r[9] or abs(bus[a, 9] - bus[b, 9]) > 0.02 * bus[a, 9]:
            skipped = skipped or abs(r[9]) > 1e-6
            # impedance on the voltage of node 1 (the side without the tap): the to bus of our branch
            transformers.append(f"{codes[b]} {codes[a]} {order} 0 {number_field(bus[b, 9], 5)} {number_field((r[8] or 1.0) * bus[a, 9], 5)} {number_field(max(r[5], 1.0) if r[5] else 9999, 5)} {number_field(r[2] * zb, 6)} {number_field(r[3] * zb, 6)} "
                                f"{number_field(r[4] / zb * 1e6, 8)} {number_field(0.0, 6)} {number_field(min(amps, 99999), 6)} {name}")
        else:
            lines.append(f"{codes[a]} {codes[b]} {order} 0 {number_field(r[2] * zb, 6)} {number_field(r[3] * zb, 6)} {number_field(r[4] / zb * 1e6, 8)} {number_field(min(amps, 99999), 6)} {name}")
    out += ['##L'] + lines + ['##T'] + transformers + ['##R', '##E']
    return '\n'.join(out) + '\n', skipped


def read_file(name, content):
    """Network and notes from a file, by its extension (and content for .raw / .m)."""
    lower = str(name or '').lower()
    if lower.endswith('.m') or 'mpc.bus' in content:
        return read_matpower(content)
    if lower.endswith('.raw'):
        return read_raw(content)
    if lower.endswith(('.uct', '.ucte')):
        return read_ucte(content)
    raise ImportProblem('Only PSS/E RAW (.raw), MATPOWER (.m) and UCTE (.uct) files can be read here.')


# ---------------------------------------------------------------------------------- export

def bus_branch(ctx):
    """(bus, gen, branch) matrices of the solved network in MATPOWER order, consecutive bus numbers from 1, and bus names."""
    from .dcmodel import DcModel
    model = DcModel(ctx)
    net, internal = ctx.net, model.internal
    bus = np.real(internal['bus'])[:, :13].copy()
    branch = np.real(internal['branch'])
    gen = np.real(internal['gen'])
    out_branch = np.zeros((len(branch), 13))
    out_branch[:, 0], out_branch[:, 1] = model.f + 1, model.t + 1
    # The files use 100 MVA, as almost every PSS/E and MATPOWER case does; Electrisim solves on 1 MVA.
    scale = BASE_MVA / model.base_mva
    out_branch[:, 2:4], out_branch[:, 4] = branch[:, 2:4] * scale, branch[:, 4] / scale
    rate = np.zeros(len(branch))
    label = {}
    for (table, idx, _winding), row in model._row_of.items():
        df = net[table]
        if table == 'line':
            rate[row] = math.sqrt(3) * float(net.bus.vn_kv.at[df.from_bus.at[idx]] * df.max_i_ka.at[idx] * df.df.at[idx] * df.parallel.at[idx])
        elif table == 'trafo':
            rate[row] = float(df.sn_mva.at[idx] * df.parallel.at[idx])
        label[row] = ctx.name(table, idx)
    rate[rate > 9e4] = 0.0
    out_branch[:, 5] = rate
    out_branch[:, 8] = np.where((branch[:, 8] == 1) & (branch[:, 9] == 0), 0.0, branch[:, 8])
    out_branch[:, 9], out_branch[:, 10], out_branch[:, 11], out_branch[:, 12] = branch[:, 9], 1, -360, 360
    bus[:, 0] = np.arange(1, len(bus) + 1)
    voltage = np.asarray(internal['V']).ravel()
    bus[:, 7], bus[:, 8] = np.abs(voltage), np.degrees(np.angle(voltage))
    bus[:, 6], bus[:, 10] = 1, 1
    bus[:, 11] = np.where((bus[:, 11] > 1) & (bus[:, 11] < 2), bus[:, 11], 1.1)
    bus[:, 12] = np.where((bus[:, 12] > 0.1) & (bus[:, 12] < 1), bus[:, 12], 0.9)
    names = {}
    for b in net.bus.index:
        try:
            at = model.bus_pos(b)
        except Exception:
            at = None
        if at is not None:
            names.setdefault(at, ctx.name('bus', b))
    out_gen = np.zeros((len(gen), 21))
    out_gen[:, 0] = gen[:, 0].astype(int) + 1
    out_gen[:, 1], out_gen[:, 2] = gen[:, 1], gen[:, 2]
    clip = np.nan_to_num(gen[:, 3:5], nan=0.0, posinf=9999.0, neginf=-9999.0)
    out_gen[:, 3:5] = np.clip(clip, -9999, 9999)
    out_gen[:, 5], out_gen[:, 6], out_gen[:, 7] = bus[gen[:, 0].astype(int), 7], BASE_MVA, 1
    limits = np.nan_to_num(gen[:, 8:10], nan=0.0, posinf=9999.0, neginf=-9999.0)
    out_gen[:, 8:10] = np.clip(limits, -9999, 9999)
    out_gen[:, 8] = np.maximum(out_gen[:, 8], np.maximum(out_gen[:, 1], 0))
    out_gen[:, 9] = np.minimum(out_gen[:, 9], np.minimum(out_gen[:, 1], out_gen[:, 9]))
    return BASE_MVA, bus, out_gen, out_branch, [names.get(k, f'node {k + 1}') for k in range(len(bus))], [label.get(k, f'branch {k + 1}') for k in range(len(branch))]


def _ascii(text):
    import unicodedata
    plain = unicodedata.normalize('NFKD', str(text).replace('ł', 'l').replace('Ł', 'L')).encode('ascii', 'ignore').decode()
    return re.sub(r"[^A-Za-z0-9 _.()+-]", ' ', plain).strip()


def write_matpower(model, case='electrisim'):
    base, bus, gen, branch, names, _labels = model

    def block(name, matrix, integers):
        rows = '\n'.join('\t' + '\t'.join(str(int(v)) if c in integers else f'{v:.9g}' for c, v in enumerate(row)) + ';' for row in matrix)
        return f'mpc.{name} = [\n{rows}\n];\n'
    quoted = '\n'.join(f"\t'{_ascii(n)}';" for n in names)
    return (f"function mpc = {case}\n% Written by Electrisim. Bus-branch model of the solved network.\nmpc.version = '2';\nmpc.baseMVA = {base:g};\n\n"
            '% bus_i type Pd Qd Gs Bs area Vm Va baseKV zone Vmax Vmin\n' + block('bus', bus, {0, 1, 6, 10})
            + '\n% bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin ...\n' + block('gen', gen, {0, 7})
            + '\n% fbus tbus r x b rateA rateB rateC ratio angle status angmin angmax\n' + block('branch', branch, {0, 1, 10})
            + '\nmpc.bus_name = {\n' + quoted + '\n};\n')


def write_raw(model, f_hz):
    """PSS/E RAW version 33."""
    base, bus, gen, branch, names, labels = model
    out = [f"0, {base:.2f}, 33, 0, 1, {f_hz:.2f} / Written by Electrisim", 'Bus-branch model of the solved network', '']
    for r, name in zip(bus, names):
        out.append(f"{int(r[0])},'{_ascii(name)[:12]:<12}',{r[9]:.4f},{int(r[1])},1,1,1,{r[7]:.6f},{r[8]:.5f},{r[11]:.4f},{r[12]:.4f},{r[11]:.4f},{r[12]:.4f}")
    out.append('0 / END OF BUS DATA, BEGIN LOAD DATA')
    out += [f"{int(r[0])},'1 ',1,1,1,{r[2]:.6f},{r[3]:.6f},0.0,0.0,0.0,0.0,1,1,0" for r in bus if r[2] or r[3]]
    out.append('0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA')
    out += [f"{int(r[0])},'1 ',1,{r[4]:.6f},{r[5]:.6f}" for r in bus if r[4] or r[5]]
    out.append('0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA')
    count = {}
    for r in gen:
        n = count[int(r[0])] = count.get(int(r[0]), 0) + 1
        out.append(f"{int(r[0])},'{n:<2}',{r[1]:.6f},{r[2]:.6f},{r[3]:.4f},{r[4]:.4f},{r[5]:.6f},0,{r[6]:.3f},0.0,1.0,0.0,0.0,1.0,1,100.0,{r[8]:.4f},{r[9]:.4f},1,1.0")
    out.append('0 / END OF GENERATOR DATA, BEGIN BRANCH DATA')
    circuits, transformers = {}, []
    for r, label in zip(branch, labels):
        a, b = int(r[0]), int(r[1])
        key = (min(a, b), max(a, b))
        n = circuits[key] = circuits.get(key, 0) + 1
        ratio = r[8] or 1.0
        if r[8] or r[9] or abs(bus[a - 1, 9] - bus[b - 1, 9]) > 0.02 * bus[a - 1, 9]:
            transformers.append((a, b, n, r, ratio, label))
        else:
            out.append(f"{a},{b},'{n:<2}',{r[2]:.8f},{r[3]:.8f},{r[4]:.8f},{r[5]:.3f},0.0,0.0,0.0,0.0,0.0,0.0,1,1,0.0,1,1.0")
    out.append('0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA')
    shunts = []
    for a, b, n, r, ratio, label in transformers:
        out.append(f"{a},{b},0,'{n:<2}',1,1,1,0.0,0.0,2,'{_ascii(label)[:12]:<12}',1,1,1.0")
        out.append(f"{r[2]:.8f},{r[3]:.8f},{base:.2f}")
        out.append(f"{ratio:.8f},0.0,{r[9]:.5f},{r[5]:.3f},0.0,0.0,0,0,1.1,0.9,1.1,0.9,33,0,0.0,0.0,0.0")
        out.append('1.0,0.0')
        if r[4]:
            shunts += [(a, r[4] / 2 * base / ratio ** 2), (b, r[4] / 2 * base)]
    out.append('0 / END OF TRANSFORMER DATA, BEGIN AREA DATA')
    if shunts:       # charging of a transformer branch has no field in the record: fixed shunts instead
        at = out.index('0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA')
        seen = {}
        for b, q in shunts:
            seen[b] = seen.get(b, 1) + 1          # '1' is the shunt of the bus itself
            out.insert(at, f"{b},'{seen[b]:<2}',1,0.0,{q:.6f}")
    for end, begin in (('AREA', 'TWO-TERMINAL DC'), ('TWO-TERMINAL DC', 'VSC DC LINE'), ('VSC DC LINE', 'IMPEDANCE CORRECTION'), ('IMPEDANCE CORRECTION', 'MULTI-TERMINAL DC'), ('MULTI-TERMINAL DC', 'MULTI-SECTION LINE'),
                       ('MULTI-SECTION LINE', 'ZONE'), ('ZONE', 'INTER-AREA TRANSFER'), ('INTER-AREA TRANSFER', 'OWNER'), ('OWNER', 'FACTS DEVICE'), ('FACTS DEVICE', 'SWITCHED SHUNT')):
        out.append(f'0 / END OF {end} DATA, BEGIN {begin} DATA')
    out += ['0 / END OF SWITCHED SHUNT DATA', 'Q']
    return '\n'.join(out) + '\n'


def run(ctx):
    """Study "Export network": the files for download."""
    ctx.require_network('The network export')
    model = bus_branch(ctx)
    base, bus, gen, branch, _names, _labels = model
    result = Result('Export Network')
    result.verdict('good', f'{plural(len(bus), "bus", "buses")} and {plural(len(branch), "branch", "branches")} are ready to download.',
                   'PSS/E RAW version 33 and a MATPOWER case file.')
    result.tile(len(bus), 'buses')
    result.tile(len(branch), 'lines and transformer windings')
    result.tile(len(gen), 'voltage-controlled sources')
    result.tile(f'{fmt(float(bus[:, 2].sum()), 2)} MW', 'net load')
    result.file('electrisim_network.raw', write_raw(model, float(ctx.net.f_hz)))
    result.file('electrisim_network.m', write_matpower(model))
    from . import cgmes
    cim, cim_notes = cgmes.write_zip(ctx)
    result.data['files'].append({'name': 'electrisim_cgmes.zip', 'mime': 'application/zip', 'content': cim, 'base64': True})
    result.note('electrisim_cgmes.zip holds the CIM profiles EQ, SSH, TP and SV (CGMES 2.4.15).', *cim_notes)
    ucte = write_ucte(model)
    if ucte:
        result.file('electrisim_network.uct', ucte[0])
        result.note('The UCTE file leaves out the phase shift of transformers; its fixed columns round impedances to a few digits.' if ucte[1] else 'The fixed columns of the UCTE file round impedances to a few digits.')
    else:
        result.note('No UCTE file: that format knows only the voltage levels 750, 500, 380, 330, 220, 150, 120, 110, 70 and 27 kV.')
    result.note('The files hold the bus-branch model of the solved network: buses joined by closed switches are one bus, elements out of service are left out.',
                'Static generators are part of the load of their bus (as negative load), three-winding transformers are three branches with a star point.',
                'Load flow data only: no short-circuit, protection or dynamic data. Line lengths are not part of these formats.')
    return result.done()
