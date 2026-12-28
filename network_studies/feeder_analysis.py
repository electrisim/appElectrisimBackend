"""Feeder tools: voltage profile along each feeder, load scaling to a measured value, coincident loads."""
from __future__ import annotations

import math

import networkx as nx
import pandapower as pp
import pandapower.topology

from .common import Result, StudyError, fmt, number, text_rows


def coincidence(n, g_inf):
    """Share of the summed peak loads that n customers reach at the same time (Rusck)."""
    return g_inf + (1 - g_inf) / math.sqrt(n) if n >= 1 else 1.0


def _coincident(ctx, tree, order, g_inf):
    """Load flow in which every branch carries the coincident load of the customers behind it.

    The load of a bus counts with the coincidence of the whole feeder; what a branch near the end
    carries more than that is added to it as a current of its own (voltage drop by branch).
    """
    net = ctx.net
    customers = {}
    for row in text_rows(ctx.params.get('customers'), ('load', 'number', 'kw')):
        i, count, kw = ctx.find('load', row['load']), number(row['number']), number(row['kw'])
        if i is None or not count:
            raise StudyError(f"Customers '{row['_line']}': write the name of a load, its number of customers and the peak of one customer in kW.")
        customers[int(i)] = (count, (kw or 0) / 1000)
    if not customers:
        raise StudyError('Enter the customers per load: load; number; peak of one customer in kW.')
    n_at, p_at, q_at = {}, {}, {}
    for i in net.load.index[net.load.in_service.astype(bool)]:
        b = int(net.load.bus.at[i])
        p, q = float(net.load.p_mw.at[i] * net.load.scaling.at[i]), float(net.load.q_mvar.at[i] * net.load.scaling.at[i])
        count = 0
        if int(i) in customers:
            count, peak = customers[int(i)]
            if peak:
                q, p = count * peak * (q / p if p else 0.0), count * peak
        n_at[b], p_at[b], q_at[b] = n_at.get(b, 0) + count, p_at.get(b, 0.0) + p, q_at.get(b, 0.0) + q
    behind = {}
    for b in reversed(order):
        totals = [n_at.get(b, 0), p_at.get(b, 0.0), q_at.get(b, 0.0)]
        for child in tree.successors(b):
            totals = [x + y for x, y in zip(totals, behind[child])]
        behind[b] = totals
    return behind


def run(ctx):
    ctx.require_network('Feeder analysis')
    net = ctx.net
    ctx.solve()
    vmin, vmax = ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1)
    task = ctx.text('task', 'profile')
    graph = pp.topology.create_nxgraph(net, multi=False)
    sources = [b for b in ctx.slack_buses() if b in graph]
    if not nx.is_forest(graph.subgraph(set().union(*[nx.node_connected_component(graph, s) for s in sources]))):
        meshed = True
    else:
        meshed = False
    if meshed and task != 'profile':
        raise StudyError('This needs radial feeders. The network has a loop: open it at its open point first.')
    # a feeder starts at every branch that leaves the source or the low side of a transformer
    lengths = {}
    for i in net.line.index[net.line.in_service.astype(bool)]:
        lengths[frozenset((int(net.line.from_bus.at[i]), int(net.line.to_bus.at[i])))] = (float(net.line.length_km.at[i]), int(i))
    heads = set(sources)
    for i in net.trafo.index[net.trafo.in_service.astype(bool)] if len(net.trafo) else []:
        heads.add(int(net.trafo.lv_bus.at[i]))
    tree = nx.DiGraph()
    distance = {}
    for s in sources:
        parents = dict(nx.bfs_predecessors(graph, s))
        order = [s] + [b for _a, b in nx.bfs_edges(graph, s)]
        distance[s] = 0.0
        tree.add_node(s)
        for b in order[1:]:
            if b in distance:
                continue
            a = parents[b]
            tree.add_edge(a, b)
            distance[b] = 0.0 if b in heads else distance[a] + lengths.get(frozenset((a, b)), (0.0, None))[0]
    order = list(nx.topological_sort(tree))
    result = Result('Feeder Analysis')
    voltage = {b: float(net.res_bus.vm_pu.at[b]) for b in order}
    note = 'Voltages of the load flow with the loads of the diagram.'
    if task == 'scale':
        start, target = ctx.find('line', ctx.params.get('line_id')), ctx.num('measured_kw', None, 0)
        if start is None or not target:
            raise StudyError('Choose the first line of the feeder and enter the measured power.')
        a, b = int(net.line.from_bus.at[start]), int(net.line.to_bus.at[start])
        child = b if tree.has_edge(a, b) else (a if tree.has_edge(b, a) else None)
        if child is None:
            raise StudyError('This line is not part of a supplied radial feeder.')
        inside = {child} | nx.descendants(tree, child)
        rows = net.load.index[net.load.bus.isin(inside) & net.load.in_service.astype(bool)]
        side = 'p_from_mw' if child == b else 'p_to_mw'
        if not len(rows):
            raise StudyError('There is no load behind this line.')
        first = float(net.res_line[side].at[start])
        original = net.load.scaling.copy()
        factor, low, high = 1.0, 0.0, 20.0
        for _ in range(40):
            net.load.loc[rows, 'scaling'] = original.loc[rows] * factor
            if ctx.try_solve() and float(net.res_line[side].at[start]) * 1000 < target:
                low = factor
            else:
                high = factor
            factor = (low + high) / 2
        net.load.loc[rows, 'scaling'] = original.loc[rows] * factor
        ctx.solve(message='The network does not solve with the measured power.')
        if factor > 19.9:
            raise StudyError('The measured power is more than 20 times the drawn load: check the unit (kW).')
        voltage = {b: float(net.res_bus.vm_pu.at[b]) for b in order}
        result.verdict('info', f"The loads behind {ctx.name('line', start)} have to be scaled by {fmt(factor, 4)} to give {fmt(target, 1)} kW.", f'Drawn: {fmt(1000 * first, 1)} kW, losses included.')
        result.tile(fmt(factor, 4), 'scaling factor')
        result.table('Scaled loads', [('load', 'Load'), ('before', 'Drawn (kW)', 2), ('after', 'Scaled (kW)', 2)], [{'load': ctx.name('load', i), 'before': 1000 * float(net.load.p_mw.at[i] * original.at[i]), 'after': 1000 * float(net.load.p_mw.at[i] * net.load.scaling.at[i]), **ctx.row_ref('load', i)} for i in rows])
        note = 'Voltages with the scaled loads.'
    elif task == 'coincidence':
        g_inf = ctx.num('g_infinity', 0.2, 0.01, 1)
        behind = _coincident(ctx, tree, order, g_inf)
        start = {s: float(net.res_bus.vm_pu.at[s]) for s in sources}
        voltage, branch_rows = dict(start), []
        for b in order:
            for child in tree.successors(b):
                count, p, q = behind[child]
                g = coincidence(count, g_inf) if count else 1.0
                p, q = p * g, q * g
                key = frozenset((b, child))
                vn = float(net.bus.vn_kv.at[child])
                if key in lengths:
                    line = net.line.loc[lengths[key][1]]
                    r, x = (float(v) * float(line.length_km) / float(line.parallel) for v in (line.r_ohm_per_km, line.x_ohm_per_km))
                    amps = math.hypot(p, q) / (math.sqrt(3) * vn * voltage[b])
                    voltage[child] = voltage[b] - (p * r + q * x) / (vn ** 2 * voltage[b])
                    branch_rows.append({'line': ctx.name('line', lengths[key][1]), 'n': count, 'g': g, 'kw': 1000 * p, 'amps': 1000 * amps, 'loading': 100 * amps / float(line.max_i_ka * line.df * line.parallel), **ctx.row_ref('line', lengths[key][1])})
                else:
                    trafo = next((net.trafo.loc[i] for i in (net.trafo.index if len(net.trafo) else []) if {int(net.trafo.hv_bus.at[i]), int(net.trafo.lv_bus.at[i])} == {b, child}), None)
                    voltage[child] = voltage[b]
                    if trafo is not None:
                        ratio = float(net.res_bus.vm_pu.at[child]) / float(net.res_bus.vm_pu.at[b]) if not p else None
                        ur, uk = float(trafo.vkr_percent) / 100, float(trafo.vk_percent) / 100
                        sn = float(trafo.sn_mva * trafo.parallel)
                        tap = 1 + float(trafo.tap_step_percent or 0) / 100 * (float(trafo.tap_pos) - float(trafo.tap_neutral)) if trafo.tap_pos == trafo.tap_pos and trafo.tap_neutral == trafo.tap_neutral and trafo.tap_step_percent == trafo.tap_step_percent else 1.0
                        turns = float(trafo.vn_lv_kv) / float(net.bus.vn_kv.at[trafo.lv_bus]) / (float(trafo.vn_hv_kv) / float(net.bus.vn_kv.at[trafo.hv_bus]))
                        turns = turns / tap if str(trafo.tap_side).lower() != 'lv' else turns * tap
                        voltage[child] = ratio * voltage[b] if ratio else voltage[b] * turns - (p * ur + q * math.sqrt(uk ** 2 - ur ** 2)) / sn
        branch_rows.sort(key=lambda r: -r['loading'])
        low = min(voltage, key=voltage.get)
        result.verdict('bad' if voltage[low] < vmin or (branch_rows and branch_rows[0]['loading'] > 100) else 'good', f"With coincident loads the lowest voltage is {fmt(voltage[low], 3)} p.u. at {ctx.name('bus', low)}.",
                       f"Highest loading: {fmt(branch_rows[0]['loading'], 1)} % ({branch_rows[0]['line']})." if branch_rows else '')
        result.table('Lines with coincident load', [('line', 'Line'), ('n', 'Customers behind it', 0), ('g', 'Coincidence', 3), ('kw', 'Load (kW)', 2), ('amps', 'Current (A)', 1), ('loading', 'Loading (%)', 1)], branch_rows)
        note = f'Coincidence after Rusck: {g_inf:g} + (1 - {g_inf:g}) / √n. Losses are left out of the branch loads.'
    if task == 'profile':
        low, high = min(voltage, key=voltage.get), max(voltage, key=voltage.get)
        ok = voltage[low] >= vmin and voltage[high] <= vmax
        result.verdict('good' if ok else 'bad', f"The voltage lies between {fmt(voltage[low], 3)} p.u. ({ctx.name('bus', low)}) and {fmt(voltage[high], 3)} p.u. ({ctx.name('bus', high)}).", 'All buses are in the band.' if ok else f'The band is {vmin:g} to {vmax:g} p.u.')
    if len(tree) <= 160:
        result.data['charts'].append(_schematic(ctx, tree, sources, heads, distance, voltage, lengths, vmin, vmax))
    # the longest ways from each head to an end
    series = []
    for head in heads & set(tree):
        ends = [b for b in ({head} | nx.descendants(tree, head)) if distance[b] > 0 and all(c in heads for c in tree.successors(b)) and nx.shortest_path(tree, head, b)[1] not in heads]
        for end in ends:
            way = nx.shortest_path(tree, head, end)
            if any(b in heads for b in way[1:]):
                continue
            series.append((distance[end], min(voltage[b] for b in way), {'name': f"{ctx.name('bus', head)} to {ctx.name('bus', end)}", 'x': [distance[b] for b in way], 'y': [voltage[b] for b in way]}))
    series.sort(key=lambda s: s[1])
    if series:
        result.chart('Voltage along the feeders', [s[2] for s in series[:8]], 'Distance from the start of the feeder (km)', 'Voltage (p.u.)', note='The ways with the lowest voltages.', limits=[{'value': vmin, 'label': f'{vmin:g} p.u.', 'axis': 'y'}, {'value': vmax, 'label': f'{vmax:g} p.u.', 'axis': 'y'}])
    result.table('Buses', [('bus', 'Bus'), ('vn', 'kV', 2), ('km', 'Distance (km)', 3), ('v', 'Voltage (p.u.)', 4), ('drop', 'Change from the feeder start (%)', 2)],
                 [{'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'km': distance[b], 'v': voltage[b], 'drop': 100 * (voltage[b] - voltage[next((a for a in _up(tree, b) if a in heads), b)]), '_tone': None if vmin <= voltage[b] <= vmax else 'bad', **ctx.row_ref('bus', b)} for b in sorted(order, key=lambda b: voltage[b])])
    result.note(note, 'The network is meshed: distances follow the shortest way in number of branches.' if meshed else '')
    return result.done(voltages={ctx.name('bus', b): v for b, v in voltage.items()})


def _schematic(ctx, tree, sources, heads, distance, voltage, lengths, vmin, vmax):
    """The feeders drawn straight: every branch to the right, side branches below it."""
    net = ctx.net
    lane, depth, next_lane = {}, {}, 0
    for source in sources:
        if source not in tree:
            continue
        stack = [(source, 0)]
        while stack:
            bus, level = stack.pop()
            depth[bus] = level
            above = next(iter(tree.predecessors(bus)), None)
            first = above is None or bus == next(iter(sorted(tree.successors(above), key=lambda b: -len(nx.descendants(tree, b)))))
            if above is None or not first:
                lane[bus] = next_lane
                next_lane += 1
            else:
                lane[bus] = lane[above]
            stack += [(b, level + 1) for b in sorted(tree.successors(bus), key=lambda b: len(nx.descendants(tree, b)))]
    load = net.load[net.load.in_service.astype(bool)] if len(net.load) else net.load
    nodes, at = [], {}
    for bus in depth:
        at[bus] = len(nodes)
        power = float((load.p_mw * load.scaling)[load.bus == bus].sum()) if len(load) else 0.0
        nodes.append({'x': depth[bus], 'y': lane[bus], 'name': ctx.name('bus', bus), 'info': [['Voltage', f'{fmt(voltage[bus], 4)} p.u.'], ['Distance', f'{fmt(distance[bus], 3)} km'], ['Load', f'{fmt(1000 * power, 1)} kW']], 'load': power > 0, 'head': bus in heads, 'tone': '' if vmin <= voltage[bus] <= vmax else 'bad'})
    edges = []
    for a, b in tree.edges:
        found = lengths.get(frozenset((a, b)))
        loading = float(net.res_line.loading_percent.at[found[1]]) if found and found[1] is not None and found[1] in net.res_line.index else None
        edges.append({'from': at[a], 'to': at[b], 'name': ctx.name('line', found[1]) if found and found[1] is not None else 'transformer or switch', 'info': [['Length', f'{fmt(found[0], 3)} km'], ['Loading', f'{fmt(loading, 1)} %']] if loading is not None else [], 'tone': 'bad' if loading is not None and loading > 100 else '', 'line': bool(found)})
    return {'title': 'Feeders drawn straight', 'type': 'schematic', 'note': 'Every feeder from left to right; side branches go down. Move over a point or a line for its values.', 'nodes': nodes, 'edges': edges, 'series': [], 'limits': [], 'x_label': '', 'y_label': ''}


def _up(tree, bus):
    """The bus and everything between it and its source."""
    while True:
        yield bus
        above = list(tree.predecessors(bus))
        if not above:
            return
        bus = above[0]
