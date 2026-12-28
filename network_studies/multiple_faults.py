"""Several faults at once and open conductors, calculated in phase quantities.

The healthy network is known by its impedance matrices in positive, negative and zero sequence and by
the voltages before the fault. Every fault and every interrupted conductor changes the admittance
between a few phases; the voltages with all changes together follow from one linear system.
"""
from __future__ import annotations

import cmath
import math

import numpy as np

import data_center_load_loss_electrisim as dl
import pandapower_electrisim as pe

from .common import Result, StudyError, fmt, number, text_rows

A = np.array([[1, 1, 1], [1, cmath.exp(-2j * math.pi / 3), cmath.exp(2j * math.pi / 3)], [1, cmath.exp(2j * math.pi / 3), cmath.exp(-2j * math.pi / 3)]])
A_INV = np.linalg.inv(A)
SOLID = 1e7          # admittance of a dead short in p.u.


def _phases(text, line):
    found = [k for k, p in enumerate('abc') if p in text.lower()]
    if not found:
        raise StudyError(f"'{line}': write the phases as a, b, c, ab, ... or abc.")
    return found


def run(ctx):
    ctx.require_network('Multiple faults')
    net = ctx.net
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    converters = ctx.fix_converters()
    events = []
    for row in text_rows(ctx.params.get('events'), ('kind', 'element', 'phases', 'earth', 'r')):
        kind = row['kind'].lower()
        if kind in ('kind', 'type'):
            continue
        if kind.startswith('open'):
            i = ctx.find('line', row['element'])
            if i is None:
                raise StudyError(f"'{row['_line']}': there is no line called '{row['element']}'.")
            events.append({'kind': 'open', 'line': int(i), 'phases': _phases(row['phases'], row['_line'])})
        elif kind.startswith('fault'):
            b = ctx.find('bus', row['element'])
            if b is None:
                raise StudyError(f"'{row['_line']}': there is no bus called '{row['element']}'.")
            phases = _phases(row['phases'], row['_line'])
            earth = row['earth'].lower() in ('earth', 'ground', 'yes', 'e', 'g', '') if len(phases) == 1 or row['earth'] else False
            events.append({'kind': 'fault', 'bus': int(b), 'phases': phases, 'earth': earth, 'r': number(row['r'], 0.0, 0)})
        else:
            raise StudyError(f"'{row['_line']}': the first column must be fault or open.")
    if not events:
        raise StudyError('Enter the events, one per line: fault; bus; phases; earth; ohm   or   open; line; phases.')
    # Without any capacitance to earth an unearthed network has no defined zero-sequence impedance, and two
    # earth faults in it could not see each other. 10 pF/km changes nothing else.
    if len(net.line):
        if 'c0_nf_per_km' not in net.line:
            net.line['c0_nf_per_km'] = 0.0
        net.line['c0_nf_per_km'] = net.line.c0_nf_per_km.astype(float).fillna(0.0).clip(lower=0.01)
    try:
        model = dl._Network(net, 'min' if ctx.text('case') == 'min' else 'max', [])
        model.zero_sequence(ctx.in_data)
    except dl.LoadLossError as exc:
        raise StudyError(str(exc))
    sn = model.sn
    ports = []

    def port(bus):
        p = model.pos.get(int(bus))
        if p is None:
            raise StudyError(f"Bus {ctx.name('bus', bus)} is not supplied.")
        if p not in ports:
            ports.append(p)
        return ports.index(p)
    placed = []
    for ev in events:
        if ev['kind'] == 'fault':
            placed.append((ev, port(ev['bus'])))
        else:
            placed.append((ev, port(net.line.from_bus.at[ev['line']]), port(net.line.to_bus.at[ev['line']])))
    n = len(ports)

    def abc(z0, z1, z2):
        return A @ np.diag([z0, z1, z2]) @ A_INV
    z = np.zeros((3 * n, 3 * n), complex)
    for i, p in enumerate(ports):
        for k, q in enumerate(ports):
            z0 = model.z0[p, q]
            z[3 * i:3 * i + 3, 3 * k:3 * k + 3] = abc(z0 if abs(z0) < 1e19 else (1e6 if i == k else 0), model.z1[p, q], model.z2[p, q])
    before = np.concatenate([A @ np.array([0, model.v0[p], 0]) for p in ports])
    dy = np.zeros_like(z)

    def line_y(i, opened=()):
        row = net.line.loc[i]
        zb = float(net.bus.vn_kv.at[row.from_bus]) ** 2 / sn
        z1 = complex(row.r_ohm_per_km, row.x_ohm_per_km) * float(row.length_km) / float(row.parallel) / zb
        r0, x0 = (float(row[c]) if c in net.line and row[c] == row[c] and row[c] else 4 * float(row[d]) for c, d in (('r0_ohm_per_km', 'r_ohm_per_km'), ('x0_ohm_per_km', 'x_ohm_per_km')))
        phase = abc(complex(r0, x0) * float(row.length_km) / float(row.parallel) / zb, z1, z1)
        keep = [k for k in range(3) if k not in opened]
        out = np.zeros((3, 3), complex)
        if keep:
            out[np.ix_(keep, keep)] = np.linalg.inv(phase[np.ix_(keep, keep)])
        return out
    for ev, *where in placed:
        if ev['kind'] == 'open':
            change = line_y(ev['line'], ev['phases']) - line_y(ev['line'])
            a, b = (slice(3 * k, 3 * k + 3) for k in where)
            dy[a, a] += change
            dy[b, b] += change
            dy[a, b] -= change
            dy[b, a] -= change
        else:
            k, g = where[0], SOLID
            if ev['r']:
                g = float(net.bus.vn_kv.at[ev['bus']]) ** 2 / sn / ev['r']
            idx = [3 * k + p for p in ev['phases']]
            if ev['earth']:
                for i in idx:
                    dy[i, i] += g
            if len(idx) > 1:
                for x in range(len(idx)):
                    for w in range(x + 1, len(idx)):
                        i, m = idx[x], idx[w]
                        dy[i, i] += g
                        dy[m, m] += g
                        dy[i, m] -= g
                        dy[m, i] -= g
    v = np.linalg.solve(np.eye(3 * n) + z @ dy, before)
    injected = -dy @ v
    rows = []
    for ev, *where in placed:
        if ev['kind'] == 'fault':
            k = where[0]
            local = v[3 * k:3 * k + 3]
            base = sn / math.sqrt(3) / float(net.bus.vn_kv.at[ev['bus']])
            g = SOLID if not ev['r'] else float(net.bus.vn_kv.at[ev['bus']]) ** 2 / sn / ev['r']
            i_phase = np.zeros(3, complex)
            for p in ev['phases']:
                i_phase[p] = (g * local[p] if ev['earth'] else 0) + sum(g * (local[p] - local[q]) for q in ev['phases'] if q != p and len(ev['phases']) > 1)
            rows.append({'event': f"Fault at {ctx.name('bus', ev['bus'])}, phase {''.join('ABC'[p] for p in ev['phases'])}{' to earth' if ev['earth'] else ''}", 'ia': abs(i_phase[0]) * base, 'ib': abs(i_phase[1]) * base, 'ic': abs(i_phase[2]) * base,
                         'ie': abs(i_phase.sum()) * base if ev['earth'] else None, **ctx.row_ref('bus', ev['bus'])})
        else:
            a, b = where
            base = sn / math.sqrt(3) / float(net.bus.vn_kv.at[net.line.from_bus.at[ev['line']]])
            current = line_y(ev['line'], ev['phases']) @ (v[3 * a:3 * a + 3] - v[3 * b:3 * b + 3])
            rows.append({'event': f"{ctx.name('line', ev['line'])}, phase {''.join('ABC'[p] for p in ev['phases'])} open", 'ia': abs(current[0]) * base, 'ib': abs(current[1]) * base, 'ic': abs(current[2]) * base, 'ie': abs(current.sum()) * base, **ctx.row_ref('line', ev['line'])})
    buses = []
    for b, p in model.pos.items():
        coupling = np.hstack([abc(model.z0[p, q] if abs(model.z0[p, q]) < 1e19 else 0, model.z1[p, q], model.z2[p, q]) for q in ports])
        phase = A @ np.array([0, model.v0[p], 0]) + coupling @ injected
        seq = np.abs(A_INV @ phase)
        buses.append({'bus': ctx.name('bus', b), 'va': abs(phase[0]), 'vb': abs(phase[1]), 'vc': abs(phase[2]), 'v0': seq[0], 'v2': seq[2], **ctx.row_ref('bus', b)})
    buses.sort(key=lambda r: min(r['va'], r['vb'], r['vc']))
    top = max(rows, key=lambda r: max(r['ia'], r['ib'], r['ic']))
    result = Result('Several Faults and Open Conductors')
    result.note(converters)
    result.verdict('info', f"The highest current is {fmt(max(top['ia'], top['ib'], top['ic']), 3)} kA: {top['event']}.", f'{len(events)} events at the same time.')
    result.table('Currents', [('event', 'Event'), ('ia', 'Phase A (kA)', 3), ('ib', 'Phase B (kA)', 3), ('ic', 'Phase C (kA)', 3), ('ie', 'Earth or residual (kA)', 3)], rows, 'Into the fault, or through the line with the open conductor.')
    result.table('Voltages', [('bus', 'Bus'), ('va', 'A (p.u.)', 3), ('vb', 'B (p.u.)', 3), ('vc', 'C (p.u.)', 3), ('v0', 'Zero sequence', 3), ('v2', 'Negative sequence', 3)], buses, 'Phase to earth.')
    for r in buses:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"A {fmt(r['va'], 2)}  B {fmt(r['vb'], 2)}  C {fmt(r['vc'], 2)} p.u.", 'bad' if min(r['va'], r['vb'], r['vc']) < 0.5 else 'info')
    result.note('Operating point of the diagram, loads as constant impedance, no voltage factor c. Line capacitance to earth counts in the zero-sequence network only as far as it is entered (C0).')
    return result.done(currents=[[r['ia'], r['ib'], r['ic']] for r in rows], voltages={r['bus']: [r['va'], r['vb'], r['vc']] for r in buses})
