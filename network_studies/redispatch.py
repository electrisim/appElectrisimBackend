"""Redispatch: the cheapest change of generation that removes overloads, also after any single outage.

Linear program on the linear (DC) network model with line outage factors (preventive N-1). The
result is checked with AC load flows.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog

from .common import Result, StudyError, fmt, number, text_rows
from .dcmodel import DcModel
from .n2_contingency import _rating_mva


def run(ctx):
    ctx.require_network('Redispatch')
    converters = ctx.fix_converters()
    net = ctx.net
    model = DcModel(ctx)
    share = ctx.num('max_loading_percent', 100.0, 10) / 100
    with_outages = ctx.flag('n1', True)
    up_cost, down_cost, shed_cost = ctx.num('cost_up', 100.0), ctx.num('cost_down', 20.0), ctx.num('cost_shedding', 5000.0, 0)
    typed = {}
    for row in text_rows(ctx.params.get('units'), ('name', 'up', 'down', 'pmin', 'pmax')):
        hit = next(((t, int(ctx.find(t, row['name']))) for t in ('gen', 'sgen', 'ext_grid') if ctx.find(t, row['name']) is not None), None)
        if hit is None:
            if number(row['up']) is None:
                continue
            raise StudyError(f"Unit '{row['_line']}': there is no generator called '{row['name']}'.")
        typed[hit] = {k: number(row[k]) for k in ('up', 'down', 'pmin', 'pmax')}
    units = []
    for t in ('gen', 'sgen', 'ext_grid'):
        for i in net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else []:
            at = model.bus_pos(net[t].bus.at[i])
            if at is None:
                continue
            now = float(net[f'res_{t}'].p_mw.at[i])
            own = typed.get((t, int(i)), {})
            limits = [number(net[t].at[i, c]) if c in net[t] else None for c in ('min_p_mw', 'max_p_mw')]
            rated = number(net[t].sn_mva.at[i]) if 'sn_mva' in net[t] else None
            low = own.get('pmin') if own.get('pmin') is not None else (limits[0] if limits[0] is not None and limits[0] <= now else (0.0 if t != 'ext_grid' else -1e5))
            high = own.get('pmax') if own.get('pmax') is not None else (now if t == 'sgen' else (limits[1] if limits[1] is not None and limits[1] >= now else (max(rated or 0, now) if t == 'gen' else 1e5)))
            units.append({'t': t, 'i': int(i), 'at': at, 'now': now, 'low': min(low, now), 'high': max(high, now), 'up': up_cost if own.get('up') is None else own['up'], 'down': down_cost if own.get('down') is None else own['down']})
    loads = [(int(i), model.bus_pos(net.load.bus.at[i]), float(net.res_load.p_mw.at[i])) for i in (net.load.index[net.load.in_service.astype(bool)] if len(net.load) else [])]
    loads = [l for l in loads if l[1] is not None and l[2] > 0]
    if not units:
        raise StudyError('There is no generator to redispatch.')
    # variables: up and down per unit, shedding per load
    n_u, n_l = len(units), len(loads)
    cost = np.r_[[u['up'] for u in units], [u['down'] for u in units], np.full(n_l, shed_cost)]
    bounds = [(0, u['high'] - u['now']) for u in units] + [(0, u['now'] - u['low']) for u in units] + [(0, l[2]) for l in loads]
    effect = np.column_stack([model.ptdf[:, u['at']] for u in units] + [-model.ptdf[:, u['at']] for u in units] + [model.ptdf[:, l[1]] for l in loads])
    balance = np.r_[np.ones(n_u), -np.ones(n_u), np.ones(n_l)][None, :]
    watched = [(t, int(i), model.row(t, i), _rating_mva(net, t, i) * share) for t in ('line', 'trafo') for i in net[t].index if model.row(t, i) is not None]
    rows = np.array([w[2] for w in watched])
    limit = np.array([w[3] for w in watched])
    # Reactive power takes a part of the rating: keep the present share of it free.
    q = np.zeros(len(watched))
    for n, (t, i, *_x) in enumerate(watched):
        res = net[f'res_{t}'].loc[i]
        q[n] = max(abs(res.q_from_mvar), abs(res.q_to_mvar)) if t == 'line' else max(abs(res.q_hv_mvar), abs(res.q_lv_mvar))
    limit = np.sqrt(np.maximum(limit ** 2 - np.minimum(q, 0.9 * limit) ** 2, 0))
    outages = [None] + ([w for w in watched] if with_outages else [])
    columns = {o[2]: model.lodf_column(o[2]) for o in outages if o}
    radial = [ctx.name(o[0], o[1]) for o in outages if o and columns[o[2]] is None]
    a_ub, b_ub, added = [], [], set()
    x = np.zeros(len(cost))
    first = None
    for _ in range(40):
        flow = model.flow + effect @ x
        broken = []
        for o in outages:
            after = flow if o is None else (None if columns[o[2]] is None else flow + columns[o[2]] * flow[o[2]])
            if after is None:
                continue
            excess = np.abs(after[rows]) - limit
            for n in np.nonzero(excess > 1e-4 * limit + 1e-6)[0]:
                if o is None or rows[n] != o[2]:
                    broken.append((float(excess[n] / limit[n]), o, int(n), math.copysign(1, after[rows[n]])))
        if first is None:
            first = sorted(broken, key=lambda b: -b[0])
        new = [b for b in broken if (b[1] and b[1][2], b[2], b[3]) not in added]
        if not new:
            break
        for _e, o, n, sign in sorted(new, key=lambda b: -b[0])[:60]:
            added.add((o and o[2], n, sign))
            line, base = effect[rows[n]], model.flow[rows[n]]
            if o is not None:
                line, base = line + columns[o[2]][rows[n]] * effect[o[2]], base + columns[o[2]][rows[n]] * model.flow[o[2]]
            a_ub.append(sign * line)
            b_ub.append(limit[n] - sign * base)
        out = linprog(cost, A_ub=np.array(a_ub), b_ub=np.array(b_ub), A_eq=balance, b_eq=[0.0], bounds=bounds, method='highs')
        if not out.success:
            raise StudyError('Even with load shedding no dispatch keeps the network within its ratings. The limits cannot be met with these units.')
        x = out.x
    change = x[:n_u] - x[n_u:2 * n_u]
    shed = x[2 * n_u:]
    result = Result('Redispatch')
    result.note(converters)
    where = '' if not with_outages else ', also after any single outage'
    if not first:
        result.verdict('good', f'No redispatch is needed: the network stays within its ratings{where}.')
    else:
        result.verdict('bad' if shed.sum() > 1e-3 else 'good', f'Moving {fmt(float(np.maximum(change, 0).sum()), 1)} MW removes every overload{where}, for {fmt(float(cost @ x), 0)} an hour.',
                       f'{fmt(float(shed.sum()), 1)} MW of load has to be shed as well.' if shed.sum() > 1e-3 else f'{len(first)} overloads found before the redispatch.')
        result.tile(f'{fmt(float(np.maximum(change, 0).sum()), 1)} MW', 'raised')
        result.tile(f'{fmt(float(np.maximum(-change, 0).sum()), 1)} MW', 'lowered')
        result.tile(fmt(float(cost @ x), 0), 'cost per hour')
    # AC check with the new dispatch
    worst = None
    for u, d in zip(units, change):
        if u['t'] != 'ext_grid' and abs(d) > 1e-6:
            net[u['t']].at[u['i'], 'p_mw'] = float(net[u['t']].p_mw.at[u['i']]) + d / float(net[u['t']].scaling.at[u['i']] or 1)
    for (i, _at, _p), d in zip(loads, shed):
        if d > 1e-6:
            factor = 1 - d / _p
            net.load.at[i, 'p_mw'] *= factor
            net.load.at[i, 'q_mvar'] *= factor
    for o in outages:
        if o is not None and columns[o[2]] is None:
            continue
        with ctx.out_of_service(*([(o[0], o[1])] if o else [])):
            if ctx.try_solve():
                loading = max(ctx.branch_loadings(), key=lambda b: b[2], default=None)
                if loading and (worst is None or loading[2] > worst[0]):
                    worst = (loading[2], ctx.name(*loading[:2]), o)
    if worst:
        result.tile(f'{fmt(worst[0], 1)} %', 'highest loading in the AC check')
    if first:
        result.table('New dispatch', [('name', 'Unit'), ('now', 'Now (MW)', 1), ('new', 'New (MW)', 1), ('change', 'Change (MW)', 1), ('cost', 'Cost per hour', 0)],
                     [{'name': ctx.name(u['t'], u['i']), 'now': u['now'], 'new': u['now'] + d, 'change': d, 'cost': u['up'] * max(d, 0) + u['down'] * max(-d, 0), **ctx.row_ref(u['t'], u['i'])} for u, d in zip(units, change) if abs(d) > 1e-3]
                     + [{'name': f"{ctx.name('load', i)} (shed)", 'now': p, 'new': p - d, 'change': -d, 'cost': shed_cost * d, '_tone': 'bad', **ctx.row_ref('load', i)} for (i, _at, p), d in zip(loads, shed) if d > 1e-3])
        seen = {}
        for e, o, n, _s in first:
            seen.setdefault(n, (e, o))
        result.table('Overloads before', [('element', 'Element'), ('out', 'With this out'), ('loading', 'Loading (%)', 1)],
                     [{'element': ctx.name(*watched[n][:2]), 'out': ctx.name(o[0], o[1]) if o else 'nothing', 'loading': 100 * (1 + e) * share, **ctx.row_ref(*watched[n][:2])} for n, (e, o) in seen.items()], 'The worst case of each element.')
    if radial:
        result.note('Outages that cut something off are left out: ' + ', '.join(radial[:12]) + '.')
    result.note('Static generators can only be lowered. Units without their own row use the general prices.', 'Linear model with the present reactive flows; the AC check shows what remains. Voltages are not optimised.')
    return result.done(cost=float(cost @ x), change={ctx.name(u['t'], u['i']): float(d) for u, d in zip(units, change)}, ac_loading=worst[0] if worst else None)
