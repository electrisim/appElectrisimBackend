"""Backbone of a distribution network: the main way of each feeder and the best tie to its neighbours."""
from __future__ import annotations


import networkx as nx

from .common import Result, StudyError


def run(ctx):
    ctx.require_network('Backbone calculation')
    net = ctx.net
    ctx.solve()
    opened = {}
    for s in net.switch.index[(net.switch.et == 'l') & ~net.switch.closed.astype(bool)] if len(net.switch) else []:
        opened.setdefault(int(net.switch.element.at[s]), s)
    graph, ties = nx.Graph(), []
    for i in net.line.index:
        a, b = int(net.line.from_bus.at[i]), int(net.line.to_bus.at[i])
        if not bool(net.line.in_service.at[i]) or int(i) in opened:
            ties.append((a, b, int(i)))
        else:
            graph.add_edge(a, b, line=int(i), km=float(net.line.length_km.at[i]))
    couplers = [(int(net.switch.bus.at[s]), int(net.switch.element.at[s]), int(s)) for s in (net.switch.index[net.switch.et == 'b'] if len(net.switch) else [])]
    for a, b, s in couplers:
        if bool(net.switch.closed.at[s]):
            graph.add_edge(a, b, line=None, km=0.0)
    heads = set(ctx.slack_buses())
    for i in net.trafo.index[net.trafo.in_service.astype(bool)] if len(net.trafo) else []:
        if int(net.trafo.lv_bus.at[i]) in graph:
            heads.add(int(net.trafo.lv_bus.at[i]))
    load = {}
    for i in net.load.index[net.load.in_service.astype(bool)] if len(net.load) else []:
        b = int(net.load.bus.at[i])
        load[b] = load.get(b, 0.0) + float(net.load.p_mw.at[i] * net.load.scaling.at[i])
    feeders = []
    for head in sorted(h for h in heads if h in graph):
        for first in sorted(graph.neighbors(head)):
            rest = graph.copy()
            rest.remove_nodes_from(heads - {first})
            if first not in rest:
                continue
            part = rest.subgraph(nx.node_connected_component(rest, first)).copy()
            if any(first in f['buses'] for f in feeders):
                continue
            line = graph[head][first]['line']
            feeders.append({'head': head, 'first': first, 'line': line, 'graph': part, 'buses': set(part), 'load': sum(load.get(b, 0) for b in part), 'name': ctx.name('line', line) if line is not None else ctx.name('bus', first)})
    if len(feeders) < 2:
        raise StudyError('A backbone joins two feeders. This network has fewer than two.')
    own = {b: n for n, f in enumerate(feeders) for b in f['buses']}
    criterion = ctx.text('criterion', 'load')

    def section(i):
        return float(net.line.max_i_ka.at[i] * net.line.df.at[i] * net.line.parallel.at[i])

    def way(f, end):
        path = nx.shortest_path(f['graph'], f['first'], end, weight='km')
        lines = ([f['line']] if f['line'] is not None else []) + [f['graph'][a][b]['line'] for a, b in zip(path, path[1:]) if f['graph'][a][b]['line'] is not None]
        return path, lines
    rows, best = [], {}
    links = [(a, b, 'line', i) for a, b, i in ties] + [(a, b, 'switch', s) for a, b, s in couplers if not bool(net.switch.closed.at[s])]
    for a, b, table, i in links:
        if a not in own or b not in own or own[a] == own[b]:
            continue
        f, g = feeders[own[a]], feeders[own[b]]
        (pa, la), (pb, lb) = way(f, a), way(g, b)
        lines = la + lb + ([i] if table == 'line' else [])
        weakest = min((section(k) for k in lines), default=float('inf'))
        on_way = sum(load.get(x, 0) for x in pa + pb)
        vn = float(net.bus.vn_kv.at[a])
        carry = 1.732 * vn * weakest
        km = sum(float(net.line.length_km.at[k]) for k in lines)
        value = {'load': on_way, 'section': weakest, 'length': -km}.get(criterion, on_way)
        row = {'from': f['name'], 'to': g['name'], 'tie': ctx.name(table, i), 'km': km, 'amps': 1000 * weakest, 'load': on_way, 'total': f['load'] + g['load'], 'ok': 'yes' if carry >= f['load'] + g['load'] else 'no', 'spare': carry - f['load'] - g['load'],
               '_value': value, '_lines': lines, **ctx.row_ref(table, i)}
        rows.append(row)
        for n in (own[a], own[b]):
            if n not in best or value > best[n]['_value']:
                best[n] = row
    if not rows:
        raise StudyError('No open line or switch joins two feeders. Draw the ties with an open switch, or out of service.')
    chosen = [r for r in rows if any(r is b for b in best.values())]
    alone = [f['name'] for n, f in enumerate(feeders) if n not in best]
    result = Result('Backbone of the Distribution Network')
    weak = [r for r in chosen if r['ok'] == 'no']
    result.verdict('info' if weak else 'good', f'{len(chosen)} backbones join {len(best)} of {len(feeders)} feeders.', (f"{len(weak)} of them cannot carry both feeders from one side: {', '.join(r['tie'] for r in weak[:6])}." if weak else 'Each can carry both feeders from one side.'))
    columns = [('from', 'Feeder'), ('to', 'Feeder'), ('tie', 'Tie'), ('km', 'Length (km)', 2), ('amps', 'Weakest section (A)', 0), ('load', 'Load on the way (MW)', 3), ('total', 'Load of both feeders (MW)', 3), ('ok', 'Carries both'), ('spare', 'Reserve (MVA)', 2)]
    result.table('Backbones', columns, [{k: v for k, v in r.items() if k not in ('_value', '_lines')} for r in chosen], 'The best tie of every feeder.')
    result.table('All possible ties', columns, [{k: v for k, v in r.items() if k not in ('_value', '_lines')} for r in rows if not any(r is c for c in chosen)])
    seen = set()
    for r in chosen:
        for i in r['_lines']:
            if i not in seen:
                seen.add(i)
                result.overlay(ctx.ref('line', i), 'backbone', 'good')
    if alone:
        result.note('Feeders without a tie to another one: ' + ', '.join(alone[:15]) + '.')
    result.note({'load': 'Chosen by the load along the way.', 'section': 'Chosen by the cross-section.', 'length': 'Chosen by the length.'}.get(criterion, ''), 'The reserve compares the weakest section with the load of both feeders at unity power factor. Check the voltage with Feeder Analysis.')
    return result.done(backbones=[(r['from'], r['to'], r['tie']) for r in chosen])
