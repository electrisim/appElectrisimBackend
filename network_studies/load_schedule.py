"""Load schedule: connected load, demand and coincidence per category, bus and transformer."""
from __future__ import annotations

import math

import networkx as nx
import pandapower.topology as top

from .common import Result, StudyError, fmt, number, text_rows


def below(net, table, i):
    """Buses that only this transformer supplies, or None when another way exists."""
    graph = top.create_nxgraph(net, respect_switches=True)
    row = net[table].loc[i]
    ends = [int(row[c]) for c in ('hv_bus', 'mv_bus', 'lv_bus') if c in row.index]
    for a in ends:
        for b in ends:
            if a < b and graph.has_edge(a, b):
                for key in [k for k in graph[a][b] if tuple(k)[:2] == (table, i)]:
                    graph.remove_edge(a, b, key)
    sources = {int(b) for t in ('ext_grid', 'gen') for b in (net[t].bus[net[t].in_service.astype(bool)] if len(net[t]) else [])}
    out = set()
    for low in ends[1:]:
        if low not in graph:
            continue
        part = nx.node_connected_component(graph, low)
        if part & sources or ends[0] in part:
            return None
        out |= part
    return out


def run(ctx):
    ctx.require_network('Load schedule')
    net = ctx.net
    given, coincidence = {}, {}
    for row in text_rows(ctx.params.get('demands'), ('name', 'demand', 'category')):
        i = ctx.find('load', row['name'])
        demand = number(row['demand'])
        if i is None:
            if not given and demand is None:
                continue
            raise StudyError(f"There is no load '{row['name']}'.")
        given[int(i)] = (demand if demand is not None else 100.0, row['category'] or 'General')
    for row in text_rows(ctx.params.get('coincidence'), ('category', 'factor')):
        if number(row['factor']) is not None:
            coincidence[row['category'].lower()] = number(row['factor'], 1.0, 0, 1)
    usual = ctx.num('demand_percent', 100.0, 0, 300)
    growth = ctx.num('growth_percent', 2.0, -20, 50) / 100
    items = []
    for i in net.load.index[net.load.in_service.astype(bool)] if len(net.load) else []:
        demand, category = given.get(int(i), (usual, 'General'))
        s = complex(net.load.p_mw.at[i], net.load.q_mvar.at[i]) * float(net.load.scaling.at[i])
        items.append({'name': ctx.name('load', i), 'bus': int(net.load.bus.at[i]), 'category': category, 's': s, 'demand': s * demand / 100, 'percent': demand, 'ref': ctx.row_ref('load', i), 'phases': None})
    for table in ('asymmetric_load',):
        for i in net[table].index[net[table].in_service.astype(bool)] if len(net[table]) else []:
            row = net[table].loc[i]
            phase = [complex(row[f'p_{k}_mw'], row[f'q_{k}_mvar']) for k in 'abc']
            items.append({'name': ctx.name(table, i), 'bus': int(row.bus), 'category': 'General', 's': sum(phase), 'demand': sum(phase) * usual / 100, 'percent': usual, 'ref': ctx.row_ref(table, i), 'phases': phase})
    if 'motor' in net:
        for i in net.motor.index[net.motor.in_service.astype(bool)] if len(net.motor) else []:
            m = net.motor.loc[i]
            p = float(m.pn_mech_mw) / max(float(m.efficiency_percent) / 100, 0.1) * float(m.loading_percent) / 100 * float(m.scaling)
            s = complex(p, p * math.tan(math.acos(min(1, float(m.cos_phi)))))
            items.append({'name': ctx.name('motor', i), 'bus': int(m.bus), 'category': 'Motors', 's': s, 'demand': s, 'percent': 100.0, 'ref': ctx.row_ref('motor', i), 'phases': None})
    if not items:
        raise StudyError('The diagram has no load in service.')

    def together(chosen):
        """Demand with the coincidence of every category."""
        return sum(x['demand'] * coincidence.get(x['category'].lower(), 1.0) for x in chosen)
    result = Result('Load Schedule')
    trafos = []
    for table in ('trafo', 'trafo3w'):
        for i in net[table].index[net[table].in_service.astype(bool)] if len(net[table]) else []:
            buses = below(net, table, i)
            rated = float(net[table].sn_mva.at[i]) * float(net.trafo.parallel.at[i]) if table == 'trafo' else float(net.trafo3w.sn_hv_mva.at[i])
            if buses is None:
                trafos.append({'name': ctx.name(table, i), 'rated': rated, 'state': 'other ways of supply: see Load Flow', **ctx.row_ref(table, i)})
                continue
            chosen = [x for x in items if x['bus'] in buses]
            need = abs(together(chosen))
            use = 100 * need / rated
            years = math.log(rated / need) / math.log(1 + growth) if growth > 0 and 0 < need < rated else None
            trafos.append({'name': ctx.name(table, i), 'rated': rated, 'connected': abs(sum(x['s'] for x in chosen)), 'demand': abs(sum(x['demand'] for x in chosen)), 'need': need, 'use': use, 'spare': rated - need, 'years': None if years is None or years > 100 else years, 'state': 'overloaded' if use > 100 else '', '_tone': 'bad' if use > 100 else '', **ctx.row_ref(table, i)})
    over = [t for t in trafos if t.get('_tone')]
    total = together(items)
    known = [t for t in trafos if 'use' in t]
    top_one = max(known, key=lambda t: t['use'], default=None)
    result.verdict('bad' if over else 'good', (f"{len(over)} transformers cannot carry their demand: " + ', '.join(t['name'] for t in over[:5]) + '.' if len(over) > 1 else f"{over[0]['name']} cannot carry its demand.") if over else f'The demand is {fmt(abs(total), 3)} MVA of {fmt(abs(sum(x["s"] for x in items)), 3)} MVA connected.', f"Highest use: {top_one['name']} with {fmt(top_one['use'], 0)} %." if top_one else '')
    result.tile(f"{fmt(abs(sum(x['s'] for x in items)), 3)} MVA", 'connected')
    result.tile(f'{fmt(abs(total), 3)} MVA', 'demand with coincidence')
    result.tile(fmt(total.real / abs(total), 3) if abs(total) else '–', 'power factor')
    if trafos:
        result.table('Transformers', [('name', 'Transformer'), ('rated', 'Rated (MVA)', 3), ('connected', 'Connected (MVA)', 3), ('demand', 'Demand (MVA)', 3), ('need', 'With coincidence (MVA)', 3), ('use', 'Use (%)', 1), ('spare', 'Spare (MVA)', 3), ('years', 'Full in (years)', 1), ('state', '')], sorted(trafos, key=lambda t: -t.get('use', -1)))
    groups = {}
    for x in items:
        groups.setdefault(x['category'], []).append(x)
    result.table('Categories', [('name', 'Category'), ('n', 'Loads', 0), ('s', 'Connected (MVA)', 3), ('d', 'Demand (MVA)', 3), ('k', 'Coincidence', 2), ('need', 'With coincidence (MVA)', 3)], [{'name': c, 'n': len(v), 's': abs(sum(x['s'] for x in v)), 'd': abs(sum(x['demand'] for x in v)), 'k': coincidence.get(c.lower(), 1.0), 'need': abs(together(v))} for c, v in groups.items()])
    places = {}
    for x in items:
        places.setdefault(x['bus'], []).append(x)
    unequal = any(x['phases'] for x in items)
    rows = []
    for b, v in places.items():
        kv = float(net.bus.vn_kv.at[b])
        row = {'name': ctx.name('bus', b), 'kv': kv, 'n': len(v), 's': abs(sum(x['s'] for x in v)), 'need': abs(together(v)), **ctx.row_ref('bus', b)}
        row['a'] = 1000 * row['need'] / math.sqrt(3) / kv
        if unequal:
            for k, phase in enumerate('abc'):
                row[f'p{phase}'] = 1000 * abs(sum((x['phases'][k] if x['phases'] else x['s'] / 3) for x in v))
        rows.append(row)
    result.table('Buses', [('name', 'Bus'), ('kv', 'kV', 2), ('n', 'Loads', 0), ('s', 'Connected (MVA)', 3), ('need', 'With coincidence (MVA)', 3), ('a', 'Current (A)', 0)] + ([('pa', 'L1 (kVA)', 0), ('pb', 'L2 (kVA)', 0), ('pc', 'L3 (kVA)', 0)] if unequal else []), sorted(rows, key=lambda r: -r['need']))
    result.table('Loads', [('name', 'Load'), ('category', 'Category'), ('p', 'MW', 4), ('q', 'MVAr', 4), ('percent', 'Demand factor (%)', 0), ('need', 'Demand (MVA)', 4)], [{'name': x['name'], 'category': x['category'], 'p': x['s'].real, 'q': x['s'].imag, 'percent': x['percent'], 'need': abs(x['demand']), **x['ref']} for x in items])
    result.note('Demand factor: how much of a load runs at its peak. Coincidence: how much of a category runs at the same time.', 'Losses are not included; Load Flow has them.')
    return result.done(total=abs(total), transformers={t['name']: t.get('use') for t in trafos})
