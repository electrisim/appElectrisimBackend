"""Critical clearing time of three-phase faults: classical generator model, all lines in turn."""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse.csgraph import connected_components

import data_center_load_loss_electrisim as dl
import pandapower_electrisim as pe

from .common import Result, StudyError, fmt, number, text_rows


def reduce_to(y, keep):
    drop = np.setdiff1d(np.arange(len(y)), keep)
    return y[np.ix_(keep, keep)] - y[np.ix_(keep, drop)] @ np.linalg.solve(y[np.ix_(drop, drop)], y[np.ix_(drop, keep)])


def swing(e, delta0, pm, m, y_fault, y_after, t_clear, seconds, dt=0.005):
    """Largest angle between two machines over time (rad), Runge-Kutta with the reduced matrices."""
    def acceleration(delta, y):
        v = e * np.exp(1j * delta)
        return (pm - np.real(v * np.conj(y @ v))) / m
    delta, w, spread = delta0.copy(), np.zeros_like(delta0), [np.ptp(delta0)]
    for k in range(int(seconds / dt)):
        y = y_fault if k * dt < t_clear - 1e-9 else y_after
        k1, l1 = w, acceleration(delta, y)
        k2, l2 = w + dt / 2 * l1, acceleration(delta + dt / 2 * k1, y)
        k3, l3 = w + dt / 2 * l2, acceleration(delta + dt / 2 * k2, y)
        k4, l4 = w + dt * l3, acceleration(delta + dt * k3, y)
        delta, w = delta + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), w + dt / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
        spread.append(float(np.ptp(delta)))
        if spread[-1] > 2 * math.pi:
            break
    return spread


def run(ctx):
    ctx.require_network('Critical clearing time')
    net = ctx.net
    converters = ctx.fix_converters()
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    given = {}
    for row in text_rows(ctx.params.get('machines'), ('name', 'h', 'xd1')):
        hit = next(((t, int(ctx.find(t, row['name']))) for t in ('gen', 'ext_grid') if ctx.find(t, row['name']) is not None), None)
        h, x = number(row['h']), number(row['xd1'])
        if hit is None or h is None:
            if not given and h is None:
                continue
            raise StudyError(f"Machine '{row['_line']}': write the name of a Generator or External Grid, H in s on 100 MVA and x'd in p.u. on 100 MVA.")
        given[hit] = (h, x)
    try:
        model = dl._Network(net, 'max', [])
    except dl.LoadLossError as exc:
        raise StudyError(str(exc))
    sn, base = model.sn, 100.0
    f = float(net.f_hz)
    y0 = model.passive.toarray().astype(complex)
    for table in ('load', 'sgen'):               # both as constant impedance
        for i in net[table].index[net[table].in_service.astype(bool)] if len(net[table]) else []:
            at = model.pos.get(int(net[table].bus.at[i]))
            if at is not None:
                s = complex(net[f'res_{table}'].p_mw.at[i], net[f'res_{table}'].q_mvar.at[i]) / sn * (1 if table == 'load' else -1)
                y0[at, at] += np.conj(s) / abs(model.v0[at]) ** 2
    machines = []
    for t in ('ext_grid', 'gen'):
        for i in net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else []:
            at = model.pos.get(int(net[t].bus.at[i]))
            if at is None:
                continue
            h, x = given.get((t, int(i)), (None, None))
            if t == 'gen':
                rated = float(net.gen.sn_mva.at[i]) if net.gen.sn_mva.at[i] == net.gen.sn_mva.at[i] else abs(float(net.res_gen.p_mw.at[i])) / 0.85
                h = h if h is not None else 4.0 * rated / base
                x = x if x else 0.3 * base / max(rated, 1e-3)
            else:
                sk = float(net.ext_grid.s_sc_max_mva.at[i]) if 's_sc_max_mva' in net.ext_grid and net.ext_grid.s_sc_max_mva.at[i] == net.ext_grid.s_sc_max_mva.at[i] else 1e4
                h, x = h if h is not None else 1e5, x if x else base / max(sk, 1.0)
            s = complex(net[f'res_{t}'].p_mw.at[i], net[f'res_{t}'].q_mvar.at[i]) / sn
            xs = x * sn / base
            internal = model.v0[at] + 1j * xs * np.conj(s / model.v0[at])
            machines.append({'name': ctx.name(t, i), 'at': at, 'x': xs, 'h': h * base / sn, 'e': abs(internal), 'delta': np.angle(internal), 'p': s.real, 'ref': (t, int(i)), 'mva': h})
    if len(machines) < 2:
        raise StudyError('Loss of synchronism needs at least two machines (Generators or External Grids).')
    n, g = model.n, len(machines)
    full = np.zeros((n + g, n + g), complex)
    full[:n, :n] = y0
    for k, m in enumerate(machines):
        y = 1 / (1j * m['x'])
        full[m['at'], m['at']] += y
        full[n + k, n + k] += y
        full[m['at'], n + k] -= y
        full[n + k, m['at']] -= y
    nodes = np.arange(n, n + g)
    e, delta0, pm = (np.array([m[k] for m in machines]) for k in ('e', 'delta', 'p'))
    inertia = np.array([2 * m['h'] / (2 * math.pi * f) for m in machines])
    seconds = ctx.num('seconds', 2.0, 0.5, 10)
    wanted = ctx.find('line', ctx.params.get('line_id'))
    cases = []
    for i in net.line.index[net.line.in_service.astype(bool)]:
        a, b = model.pos.get(int(net.line.from_bus.at[i])), model.pos.get(int(net.line.to_bus.at[i]))
        if a is None or b is None or a == b or (wanted is not None and int(i) != int(wanted)) or float(net.bus.vn_kv.at[net.line.from_bus.at[i]]) < ctx.num('min_kv', 60.0, 0):
            continue
        row = net.line.loc[i]
        zb = float(net.bus.vn_kv.at[row.from_bus]) ** 2 / sn
        ys = zb / (complex(row.r_ohm_per_km, row.x_ohm_per_km) * float(row.length_km)) * float(row.parallel)
        yc = 1j * 2 * math.pi * f * float(row.c_nf_per_km) * 1e-9 * float(row.length_km) * zb * float(row.parallel) / 2
        after = full.copy()
        after[a, a] -= ys + yc
        after[b, b] -= ys + yc
        after[a, b] += ys
        after[b, a] += ys
        for end, at in ((int(row.from_bus), a), (int(row.to_bus), b)):
            cases.append((int(i), end, at, after))
    if not cases:
        raise StudyError('There is no line at this voltage level.')
    if len(cases) > 160:
        raise StudyError(f'{len(cases) // 2} lines are too many for one run. Raise the lowest voltage or choose one line.')
    limit = ctx.num('clearing_ms', 100.0, 1) / 1000
    longest = ctx.num('longest_ms', 1000.0, 50, 5000) / 1000
    rows, split = [], {}
    for i, end, at, after in cases:
        faulted = full.copy()
        faulted[at, at] += 1e7
        try:
            y_fault, y_after = reduce_to(faulted, nodes), reduce_to(after, nodes)
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(y_after).all() or np.abs(y_after).max() > 1e9:
            continue

        groups, label = connected_components(np.abs(y_after) > 1e-7 * np.abs(np.diag(y_after)).max(), directed=False)
        if groups > 1:
            smallest = np.argmin(np.bincount(label))
            split[ctx.name('line', i)] = ' and '.join(m['name'] for m, group in zip(machines, label) if group == smallest)
            continue

        def stable(t):
            return max(swing(e, delta0, pm, inertia, y_fault, y_after, t, seconds)) < math.pi
        if not stable(0.0):
            rows.append({'line': ctx.name('line', i), 'at': ctx.name('bus', end), 'cct': 0.0, 'state': 'unstable even without a fault', '_tone': 'bad', '_case': (y_fault, y_after), **ctx.row_ref('line', i)})
            continue
        low, high = 0.0, longest
        if stable(high):
            low = high
        else:
            while high - low > 0.001:
                middle = (low + high) / 2
                low, high = (middle, high) if stable(middle) else (low, middle)
        rows.append({'line': ctx.name('line', i), 'at': ctx.name('bus', end), 'cct': 1000 * low, 'state': f'longer than {fmt(1000 * longest, 0)} ms' if low == longest else '', '_tone': 'bad' if low < limit else None, '_case': (y_fault, y_after), **ctx.row_ref('line', i)})
    if not rows:
        raise StudyError('No fault could be studied: switching off any of these lines separates machines from the others.')
    rows.sort(key=lambda r: r['cct'])
    worst = rows[0]
    result = Result('Critical Clearing Time')
    result.note(converters)
    result.verdict('bad' if worst['cct'] < 1000 * limit else 'good', f"The shortest critical clearing time is {fmt(worst['cct'], 0)} ms: a fault on {worst['line']} at {worst['at']}.", f"The protection clears in {fmt(1000 * limit, 0)} ms" + (': too slow for ' + str(sum(r['cct'] < 1000 * limit for r in rows)) + ' faults.' if worst['cct'] < 1000 * limit else ', which is fast enough everywhere.'))
    result.tile(f"{fmt(worst['cct'], 0)} ms", 'shortest critical clearing time')
    result.tile(len(rows), 'faults studied')
    y_fault, y_after = worst['_case']
    series = []
    for name, t in (('cleared 10 ms before the limit', max(worst['cct'] - 10, 0) / 1000), ('cleared 10 ms after the limit', (worst['cct'] + 10) / 1000)):
        spread = swing(e, delta0, pm, inertia, y_fault, y_after, t, seconds)
        series.append({'name': name, 'x': [0.005 * k for k in range(0, len(spread), 2)], 'y': [math.degrees(s) for s in spread[::2]]})
    result.chart(f"Largest angle between two machines, fault on {worst['line']}", series, 'Time (s)', 'degrees')
    result.table('Faults, most critical first', [('line', 'Line switched off'), ('at', 'Fault at'), ('cct', 'Critical clearing time (ms)', 0), ('state', '')], [{k: v for k, v in r.items() if k != '_case'} for r in rows])
    if split:
        result.note('Left out, because switching the line off separates machines from the others: ' + ', '.join(f'{line} ({machine})' for line, machine in split.items()) + '.')
    result.table('Machines', [('name', 'Machine'), ('h', 'H on 100 MVA (s)', 2), ('x', "x'd on 100 MVA (p.u.)", 4), ('angle', 'Rotor angle (deg)', 2)], [{'name': m['name'], 'h': m['mva'], 'x': m['x'] * base / sn, 'angle': math.degrees(m['delta']), **ctx.row_ref(*m['ref'])} for m in machines])
    result.note('Classical model: constant voltage behind x\'d, constant mechanical power, loads as impedances, no damping. It is a screening; confirm the critical faults with Transient Stability.',
                'Machines without data use H = 4 s and x\'d = 0.3 p.u. on their own rating; External Grids count as infinitely heavy.' if len(given) < len(machines) else '')
    return result.done(cct={f"{r['line']} at {r['at']}": r['cct'] for r in rows})
