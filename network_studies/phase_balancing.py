"""Phase balancing: which single-phase and asymmetric loads to move to other phases.

The search uses the currents that flow in each branch of the radial network when every load draws
its power at rated voltage; the three-phase load flow checks the result before and after.
"""
from __future__ import annotations

import itertools

import networkx as nx
import numpy as np

from .common import Result, StudyError, fmt, plural
from .unbalanced_load_flow import PHASES, prepare, solve_3ph

ROTATIONS = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]


def _summary(ctx):
    net = ctx.net
    res = net.res_bus_3ph
    vm = np.array([[float(res[f'vm_{p}_pu'].at[b]) for p in PHASES] for b in res.index])
    worst = float(np.nanmax(res.unbalance_percent)) if 'unbalance_percent' in res else float('nan')
    loss = 0.0
    for table in ('line', 'trafo'):
        df = net[f'res_{table}_3ph']
        for p in PHASES:
            column = next((c for c in (f'pl_{p}_mw', f'p_{p}_l_mw') if c in df), None)
            if column:
                loss += float(df[column].sum())
    return {'vuf': worst, 'vmin': float(np.nanmin(vm)), 'vmax': float(np.nanmax(vm)), 'loss': loss}


def run(ctx):
    ctx.require_network('Phase balancing')
    net = ctx.net
    loads = net.asymmetric_load
    if not len(loads) or not bool(loads.in_service.astype(bool).any()):
        raise StudyError('Phase balancing needs Asymmetric Loads: a normal Load is already equal in all phases.')
    notes = prepare(ctx)
    solve_3ph(ctx)
    before = _summary(ctx)
    active = [int(i) for i in loads.index if bool(loads.in_service.at[i])]
    max_moves = int(ctx.num('max_moves', 10, 1, 1000))
    any_order = ctx.text('swap', 'rotate') == 'any'
    options = list(itertools.permutations(range(3))) if any_order else ROTATIONS
    power = {i: np.array([complex(loads[f'p_{p}_mw'].at[i], loads[f'q_{p}_mvar'].at[i]) for p in PHASES]) * float(loads.scaling.at[i]) for i in active}

    graph = nx.Graph()
    for i in net.line.index[net.line.in_service.astype(bool)]:
        row = net.line.loc[i]
        opened = len(net.switch) and bool(((net.switch.et == 'l') & (net.switch.element == i) & ~net.switch.closed.astype(bool)).any())
        if not opened:
            r = float(row.r_ohm_per_km * row.length_km / row.parallel) / float(net.bus.vn_kv.at[row.from_bus]) ** 2
            graph.add_edge(int(row.from_bus), int(row.to_bus), r=max(r, 1e-6), name=('line', int(i)))
    for i in net.trafo.index[net.trafo.in_service.astype(bool)] if len(net.trafo) else []:
        row = net.trafo.loc[i]
        graph.add_edge(int(row.hv_bus), int(row.lv_bus), r=float(row.vkr_percent) / 100 / float(row.sn_mva), name=('trafo', int(i)))
    for s in net.switch.index[(net.switch.et == 'b') & net.switch.closed.astype(bool)] if len(net.switch) else []:
        graph.add_edge(int(net.switch.bus.at[s]), int(net.switch.element.at[s]), r=1e-6, name=('switch', int(s)))
    sources = [b for b in ctx.slack_buses() if b in graph]
    lengths, paths = nx.multi_source_dijkstra(graph, sources, weight='r')
    edges = {}
    route = {}
    for i in active:
        path = paths.get(int(loads.bus.at[i]), [])
        route[i] = [edges.setdefault(tuple(sorted(e)), len(edges)) for e in zip(path, path[1:])]
    r = np.zeros(len(edges))
    for (a, b), k in edges.items():
        r[k] = graph[a][b]['r']
    flow = np.zeros((len(edges), 3), complex)
    for i in active:
        flow[route[i]] += power[i]
    # The balanced load shares the branches: it does not change which move is best (the cross term is
    # the same for every assignment of a load), so it can stay out of the search.
    choice = {i: (0, 1, 2) for i in active}

    def placed(i, order):
        out = np.zeros(3, complex)
        for k, target in enumerate(order):
            out[target] = power[i][k]
        return out

    def cost(rows, values):
        return float((r[rows][:, None] * np.abs(values) ** 2).sum())

    while True:
        moved = sum(1 for order in choice.values() if order != (0, 1, 2))
        best = (0.0, None)
        for i in active:
            rows = route[i]
            if not rows or (choice[i] == (0, 1, 2) and moved >= max_moves):
                continue
            without = flow[rows] - placed(i, choice[i])
            now = cost(rows, flow[rows])
            for order in options:
                gain = now - cost(rows, without + placed(i, order))
                if order != choice[i] and gain > best[0] + 1e-15:
                    best = (gain, (i, order))
        if best[1] is None or best[0] <= 1e-9 * max(1e-12, float((r[:, None] * np.abs(flow) ** 2).sum())):
            break
        i, order = best[1]
        flow[route[i]] += placed(i, order) - placed(i, choice[i])
        choice[i] = order

    for i in active:
        if choice[i] != (0, 1, 2):
            new = placed(i, choice[i]) / float(loads.scaling.at[i] or 1.0)
            for k, p in enumerate(PHASES):
                net.asymmetric_load.at[i, f'p_{p}_mw'] = new[k].real
                net.asymmetric_load.at[i, f'q_{p}_mvar'] = new[k].imag
    solve_3ph(ctx)
    after = _summary(ctx)
    moves = [i for i in active if choice[i] != (0, 1, 2)]
    result = Result('Phase Balancing')
    if not moves:
        result.verdict('good', 'The loads are already spread as well as this method can.', f"Largest voltage unbalance: {fmt(before['vuf'], 2)} %.")
    else:
        cut = 100 * (before['loss'] - after['loss']) / before['loss'] if before['loss'] else 0
        result.verdict('good', f"Moving {plural(len(moves), 'load')} cuts the largest voltage unbalance from {fmt(before['vuf'], 2)} to {fmt(after['vuf'], 2)} %.",
                       f"Losses fall from {fmt(before['loss'] * 1000, 2)} to {fmt(after['loss'] * 1000, 2)} kW ({fmt(cut, 1)} % less).")
    result.tile(f"{fmt(before['vuf'], 2)} → {fmt(after['vuf'], 2)} %", 'largest voltage unbalance')
    result.tile(f"{fmt(before['loss'] * 1000, 2)} → {fmt(after['loss'] * 1000, 2)} kW", 'losses')
    result.tile(f"{fmt(before['vmin'], 3)} → {fmt(after['vmin'], 3)} p.u.", 'lowest phase voltage')
    rows = [{'load': ctx.name('asymmetric_load', i), 'bus': ctx.name('bus', int(loads.bus.at[i])), 'kw': 1000 * float(power[i].real.sum()),
             'move': ', '.join(f'{PHASES[k].upper()} → {PHASES[t].upper()}' for k, t in enumerate(choice[i]) if k != t and abs(power[i][k]) > 0),
             **ctx.row_ref('asymmetric_load', i)} for i in moves]
    if rows:
        result.table('Loads to reconnect', [('load', 'Load'), ('bus', 'Bus'), ('kw', 'kW', 2), ('move', 'Move')], rows)
    for row in rows:
        result.overlay({'id': row['_id'], 'name': row['_name']}, row['move'], 'good')
    total = {p: [1000 * sum(placed(i, order)[k].real for i in active for order in [chosen(i)]) for chosen in (lambda i: (0, 1, 2), lambda i: choice[i])] for k, p in enumerate(PHASES)}
    result.chart('Asymmetric load per phase', [{'name': 'Now', 'x': ['A', 'B', 'C'], 'y': [total[p][0] for p in PHASES]},
                                               {'name': 'After', 'x': ['A', 'B', 'C'], 'y': [total[p][1] for p in PHASES]}], 'Phase', 'kW', kind='bar')
    result.note('Rotation keeps the phase order, so three-phase motors keep their direction.' if not any_order else 'Any exchange is allowed. An exchange of two phases reverses three-phase motors: check them.',
                'Studied at the loads of the diagram. Use average loads: the result for one instant does not hold all day.', *notes)
    return result.done(before=before, after=after)
