# -*- coding: utf-8 -*-
"""Cables between the offshore substations of a wind farm: none, at the array voltage or at the export voltage.

An interlink is open in normal operation. It earns its cost when an export circuit or a transformer is out of service and
part of the power reaches the shore through the neighbouring substation:

    array voltage    joins array busbars. Power of a failed export circuit or of a failed transformer goes to the neighbour,
                     through the neighbour's transformers and export cables.
    export voltage   joins export busbars. Only a failed export circuit is bridged: the own transformers stay in service, and
                     the neighbour's export cables take the power. No help when a transformer fails.

compare() sizes both kinds for the highest lifetime value (energy saved minus investment and operation) and says which is better.
"""
from __future__ import annotations

import math

import numpy as np

import owf_library as lib

SQ3 = math.sqrt(3.0)
MAX_PARALLEL = 6
MAX_DROP_PCT = 8.0          # voltage drop along the link at its full transfer
POWER_FACTOR = 0.95
NAMES = {'none': 'no interlink', 'array': 'array voltage', 'export': 'export voltage'}


def pairs(ctx, layout):
    """The links with their cable lengths: between the substations the user chose or drew a route for, otherwise the shortest tree that
    joins all substations. A link goes around exclusion zones and turbines."""
    import owf_geometry as geo
    plane, stations = ctx['plane'], layout['stations']
    exclusions = [plane.polygon(p['coords']) for p in ctx['exclusions']]
    at = [plane.xy(s['lat'], s['lng']) for s in stations]
    index = {s['id']: i for i, s in enumerate(stations)}
    drawn = {}
    for c in ctx['corridors']:
        if c['line'] and c['use'] == 'interlink':
            line = plane.polygon(c['coords'])
            a, b = (min(range(len(at)), key=lambda i: math.dist(at[i], p)) for p in (line[0], line[-1]))
            if a != b:
                drawn[frozenset((a, b))] = line
    chosen = [(index[a], index[b]) for a, b in ctx['interlink_pairs'] if a in index and b in index] or [tuple(sorted(k)) for k in drawn]
    if not chosen:
        joined = {0}
        while len(joined) < len(stations):
            i, j = min(((a, b) for a in joined for b in range(len(stations)) if b not in joined), key=lambda q: math.dist(at[q[0]], at[q[1]]))
            chosen.append((i, j))
            joined.add(j)
    turbines, out = [plane.xy(t['lat'], t['lng']) for t in ctx['turbines']], []
    for i, j in chosen:
        path = geo.route_around(at[i], at[j], [], exclusions, turbines, drawn.get(frozenset((i, j))))[0]
        out.append({'a': i, 'b': j, 'km': round(geo.length(path) / 1000.0 * (1 + ctx['length_allowance_pct'] / 100.0), 3),
                    'coords': [plane.latlng(p) for p in path]})
    return out


def saved_energy(eco, stations, links, n, circuit_mw, trafo_mw, k, hours_circuit, hours_trafo, kind, transfer_mw):
    """MWh per year that the links bring to the grid during failures of export circuits and offshore transformers.

    circuit_mw: capacity of one export circuit; trafo_mw: of one offshore transformer (k per circuit)."""
    x = eco.output
    near = {i: [] for i in range(len(stations))}
    for link in links:
        near[link['a']].append(link['b'])
        near[link['b']].append(link['a'])
    total = 0.0
    for i, s in enumerate(stations):
        own = x * s['mw']
        spare = {'cable': 0.0, 'both': 0.0}
        for j in near[i]:
            other = x * stations[j]['mw']
            cable = np.maximum(0.0, n * circuit_mw - other)
            trafo = np.maximum(0.0, n * k * trafo_mw - other)
            spare['cable'] = spare['cable'] + np.minimum(transfer_mw, cable)
            spare['both'] = spare['both'] + np.minimum(transfer_mw, np.minimum(cable, trafo))
        lost = np.maximum(0.0, own - (n - 1) * circuit_mw)
        way = spare['cable' if kind == 'export' else 'both']
        total += n * hours_circuit[i] * float((np.minimum(lost, way) * eco.weight).sum())
        if kind == 'array':
            lost = np.maximum(0.0, own - (n * k - 1) * trafo_mw)
            total += n * k * hours_trafo * float((np.minimum(lost, spare['both']) * eco.weight).sum())
    return total


def _best(ctx, layout, o, links, kind, hours_circuit, hours_trafo):
    """The link of one kind with the highest value, or a reason why there is none."""
    env, f, costs, eco = lib.env_key(ctx['env']), ctx['frequency'], ctx['costs'], ctx['eco']
    kv = o['array_kv'] if kind == 'array' else o['export_kv']
    stations, n, k = layout['stations'], o['circuits_per_station'], o['transformers_per_circuit']
    if kind == 'array':
        metal = layout['cables'][0]['material']
        cables = [{**lib.sea_cable(kv, metal, a, env, 1, 'array', f), 'kind': 'array'} for a in lib.ARRAY_SETS[int(kv)][0 if metal == 'copper' else 1]]
    else:
        cables = [lib.sea_cable(kv, m, a, env, 1, 'sea', f) for m in ctx['sea_materials'] for a in lib.SEA_SECTIONS[m]]
    trafo_mw = o['trafo_off']['sn_mva'] * POWER_FACTOR
    km, longest = sum(p['km'] for p in links), max(p['km'] for p in links)
    double = costs['double_busbar_factor'] if ctx['busbars']['offshore' if kind == 'array' else 'offshore_export'] == 'double' else 1.0
    best = None
    steepest = math.inf
    for c in cables:
        for m in range(1, MAX_PARALLEL + 1):
            transfer = m * c['max_i_ka'] * SQ3 * kv * POWER_FACTOR
            q = transfer * math.tan(math.acos(POWER_FACTOR))
            drop = 100.0 * (transfer * c['r_ohm_per_km'] + q * c['x_ohm_per_km']) * longest / m / kv ** 2
            steepest = min(steepest, drop)
            if drop > MAX_DROP_PCT:
                continue
            charging = m * 2 * math.pi * f * c['c_nf_per_km'] * 1e-9 * km * kv ** 2
            capex = m * km * lib.cable_cost(costs, c) + 2 * len(links) * m * lib.bay_cost(costs, kv) * double
            if charging > 20.0:                 # a reactor for what the busbars cannot take when the link is energised
                capex += (costs['reactor_fixed'] + costs['reactor_per_mvar'] * charging) * costs['offshore_factor']
            saved = saved_energy(eco, stations, links, n, o['circuit_capacity_mw'], trafo_mw, k, hours_circuit, hours_trafo, kind, transfer)
            value = eco.value(saved)
            cost = capex * (1 + eco.opex * eco.pv)
            row = {'kind': kind, 'kv': kv, 'cable': c['name'], 'data': c, 'parallel': m, 'transfer_mw': transfer, 'drop_pct': drop, 'charging_mvar': charging,
                   'capex': capex, 'saved_mwh': saved, 'pv_saved': value, 'pv_cost': cost, 'net': value - cost}
            if best is None or row['net'] > best['net']:
                best = row
            if saved < 1e-6 or transfer >= max(s['mw'] for s in stations):
                break
    if best is None:
        return {'kind': kind, 'kv': kv, 'reason': f'the voltage drop over {longest:.1f} km is {steepest:.0f} % or more, above the {MAX_DROP_PCT:g} % taken as the limit'}
    return best


def compare(ctx, layout, o, hours_circuit, hours_trafo):
    """Both kinds against no interlink. None with one substation. ctx['interlink']: auto, none, array or export."""
    if len(layout['stations']) < 2:
        return None
    links = layout.get('links')
    if links is None:
        links = layout['links'] = pairs(ctx, layout)
    rows = [_best(ctx, layout, o, links, kind, hours_circuit, hours_trafo) for kind in ('array', 'export')]
    if abs(o['array_kv'] - o['export_kv']) < 1:
        rows = rows[:1]
    possible = [r for r in rows if 'net' in r]
    better = max(possible, key=lambda r: r['net']) if possible else None
    wish = ctx['interlink']
    if wish == 'auto':
        chosen = better if better and better['net'] > 0 else None
    else:
        chosen = next((r for r in possible if r['kind'] == wish), None)
    out = {'links': links, 'rows': rows, 'better': better and better['kind'], 'chosen': chosen and chosen['kind'], 'wish': wish, 'design': chosen}
    out['text'] = describe(out)
    return out


def describe(result):
    km = ', '.join(f'{p["km"]:.1f} km' for p in result['links'])
    million = lambda v: f'{v / 1000:.1f} M€'
    parts = []
    for r in result['rows']:
        if 'reason' in r:
            parts.append(f'At {r["kv"]:g} kV no interlink is possible: {r["reason"]}.')
            continue
        parts.append(f'At {r["kv"]:g} kV {r["parallel"]} x {r["cable"]} carries {r["transfer_mw"]:.0f} MW, costs {million(r["pv_cost"])} with operation and saves '
                     f'{r["saved_mwh"] / 1000:.1f} GWh per year, worth {million(r["pv_saved"])}.')
    kinds = {r['kind']: r for r in result['rows']}
    if result['better']:
        b = kinds[result['better']]
        end = f'The {b["kv"]:g} kV interlink is the better one'
        end += f' and pays with {million(b["net"])}.' if b['net'] > 0 else f', but it does not pay: it costs {million(-b["net"])} more than it saves.'
        if result['chosen'] is None:
            end += ' The design has no interlink.'
        elif result['chosen'] != result['better']:
            end += f' The design has the {kinds[result["chosen"]]["kv"]:g} kV interlink you chose.'
        elif result['wish'] != 'auto':
            end += ' It is in the design because you chose it.'
        parts.append(end)
    parts.append('Not in the amounts: an interlink also supplies the auxiliaries of a substation whose only export circuit is out of service.')
    return f'Distance between the substations: {km}. ' + ' '.join(parts)


def public(result):
    """For the answer to the browser."""
    if result is None:
        return None
    keep = ('kind', 'kv', 'cable', 'parallel', 'transfer_mw', 'drop_pct', 'charging_mvar', 'capex', 'saved_mwh', 'pv_saved', 'pv_cost', 'net', 'reason')
    return {**{k: result[k] for k in ('better', 'chosen', 'wish', 'text')}, 'links': [{k: p[k] for k in ('a', 'b', 'km', 'coords')} for p in result['links']],
            'rows': [{k: r[k] for k in keep if k in r} for r in result['rows']]}
