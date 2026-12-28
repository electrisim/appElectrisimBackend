"""Cable and line sizing: the smallest standard type that carries the load, survives the fault and
keeps the voltage.

Checks per line: load current against the rating (with derating and a reserve), short-circuit
heating of the conductor (adiabatic, IEC 60949 / IEC 60364-5-54 k-factors), and the voltage at every
bus. Voltage: the line whose next size gains most volts per extra conductor area is raised first.
"""
from __future__ import annotations

import math

import networkx as nx
import pandapower as pp
import pandapower.shortcircuit as sc
import pandapower.topology

from .common import Result, StudyError, fmt, number, plural, text_rows

# k in A*sqrt(s)/mm2 between the operating and the short-circuit temperature
K_FACTOR = {('al', 'xlpe'): 94.0, ('cu', 'xlpe'): 143.0, ('al', 'pvc'): 76.0, ('cu', 'pvc'): 115.0, ('al', 'ol'): 87.0}


def _material(name):
    upper = name.upper()
    metal = 'al' if upper.startswith(('NA', 'AL')) or 'AL' in upper.split('/')[0] or '-AL' in upper else 'cu'
    insulation = 'ol' if '-AL' in upper or upper.startswith('AL') else ('xlpe' if '2X' in upper or 'XLPE' in upper else 'pvc')
    return metal, insulation


def _catalogue(types, vn_kv, cable, metal):
    """Standard types for a voltage level, small to large."""
    level = 'LV' if vn_kv <= 1 else ('MV' if vn_kv < 60 else 'HV')
    out = []
    for name, row in types.iterrows():
        if (str(row.type) == 'cs') != cable or str(row.get('voltage_rating', '')) != level:
            continue
        area = float(row.q_mm2) if row.get('q_mm2') == row.get('q_mm2') else 0.0
        if cable and level != 'LV':
            # e.g. "NA2XS2Y 1x95 RM/25 12/20 kV": Um/√3 / U; a cable for a lower voltage cannot be used
            rated = [float(part.split('/')[-1]) for part in name.split() if part.count('/') == 1 and part.replace('/', '').replace('.', '').isdigit()]
            if rated and rated[-1] < vn_kv * 0.99:
                continue
        if metal and _material(name)[0] != metal:
            continue
        out.append({'name': name, 'area': area, 'i_ka': float(row.max_i_ka), 'r': float(row.r_ohm_per_km), 'x': float(row.x_ohm_per_km), 'c': float(row.c_nf_per_km)})
    # one insulation class per catalogue: the lowest rated voltage that fits
    return _smallest(out)


def _own_catalogue(ctx):
    """Types typed in the window: name; kV; mm2; A; ohm/km; x ohm/km; nF/km; cable or line."""
    out = []
    for row in text_rows(ctx.params.get('catalogue'), ('name', 'kv', 'area', 'amps', 'r', 'x', 'c', 'kind')):
        kv, area, amps, r = (number(row[k]) for k in ('kv', 'area', 'amps', 'r'))
        if None in (kv, area, amps, r):
            if not out:
                continue
            raise StudyError(f"Cable type '{row['_line']}': write name; kV; mm²; A; ohm/km; x ohm/km; nF/km.")
        out.append({'name': row['name'], 'kv': kv, 'area': area, 'i_ka': amps / 1000, 'r': r, 'x': number(row['x'], 0.1), 'c': number(row['c'], 0.0), 'cable': not row['kind'].lower().startswith('line')})
    return out


def _smallest(out):
    ranked = {}
    for t in sorted(out, key=lambda t: (t['area'], t['i_ka'], t['name'])):
        ranked.setdefault(t['area'], t)
    return list(ranked.values())


def run(ctx):
    ctx.require_network('Cable sizing')
    net = ctx.net
    derating, reserve = ctx.num('derating', 0.8, 0.1, 1.5), ctx.num('reserve_percent', 0.0, 0, 200) / 100
    vmin = ctx.num('min_vm_pu', 0.95, 0.5, 1.0)
    clearing = ctx.num('clearing_s', 0.5, 0.01, 10)
    max_parallel = int(ctx.num('max_parallel', 3, 1, 8))
    check_sc, check_v = ctx.flag('check_short_circuit', True), ctx.flag('check_voltage', True)
    metal = {'al': 'al', 'cu': 'cu'}.get(ctx.text('conductor', 'any'))
    allow_smaller = ctx.flag('allow_smaller', True)
    chosen = [ctx.find('line', ref) for ref in (ctx.params.get('line_ids') or [])]
    lines = [int(i) for i in net.line.index[net.line.in_service.astype(bool)] if not chosen or i in chosen]
    if not lines:
        raise StudyError('There are no lines in service to size.')
    ctx.solve()
    v_before = float(net.res_bus.vm_pu.min())
    loss_before = ctx.losses_mw()

    fault_ka = {}
    if check_sc:
        try:
            if len(net.ext_grid) and 's_sc_max_mva' in net.ext_grid:
                sc.calc_sc(net, fault='3ph', case='max', ith=True, tk_s=clearing)
                fault_ka = {int(b): float(net.res_bus_sc.ith_ka.at[b]) for b in net.res_bus_sc.index if net.res_bus_sc.ith_ka.at[b] == net.res_bus_sc.ith_ka.at[b]}
        except Exception:
            fault_ka = {}
    state, skipped = {}, []
    own = _own_catalogue(ctx)
    library = pp.available_std_types(pp.create_empty_network(), 'line')
    for i in lines:
        row = net.line.loc[i]
        vn = float(net.bus.vn_kv.at[row.from_bus])
        cable = str(row.type).lower() != 'ol'
        types = _smallest([t for t in own if t['cable'] == cable and vn * 0.99 <= t['kv'] <= max(vn * 3, 1.0)]) if own else _catalogue(library, vn, cable, metal if cable else None)
        if not types:
            skipped.append(ctx.name('line', i))
            continue
        # The line sees the full fault at its supply end: the end with the larger fault current.
        ith = max(fault_ka.get(int(row.from_bus), 0.0), fault_ka.get(int(row.to_bus), 0.0))
        options = []
        for n in range(1, max_parallel + 1):
            for t in types:
                k = K_FACTOR.get(_material(t['name']), 94.0)
                # a fault in one of several parallel cables is fed through that cable alone
                options.append({**t, 'n': n, 'cap': n * t['i_ka'] * derating, 'sc_ka': k * t['area'] / math.sqrt(clearing) / 1000 if t['area'] else math.inf, 'size': n * (t['area'] or 1)})
        options.sort(key=lambda o: (o['size'], o['n']))
        # Sizes that cost more copper and carry less are never the answer.
        kept, rejected = [], []
        for o in options:
            if ith and o['sc_ka'] < ith:
                rejected.append(o)
                continue
            if not kept or o['cap'] > kept[-1]['cap']:
                kept.append(o)
        state[i] = {'options': kept, 'rejected': rejected, 'k': 0, 'ith': ith, 'old': {'name': str(row.std_type or ''), 'cap': float(row.max_i_ka * row.parallel * row.df), 'n': int(row.parallel), 'r': float(row.r_ohm_per_km / row.parallel)}, 'why': ''}
    if not state:
        raise StudyError('There is no standard type for the voltage of these lines.')
    impossible = [i for i, s in state.items() if not s['options']]
    for i in impossible:
        del state[i]

    def apply(i):
        o = state[i]['options'][state[i]['k']]
        net.line.loc[i, ['r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'max_i_ka']] = [o['r'], o['x'], o['c'], o['i_ka']]
        net.line.at[i, 'parallel'], net.line.at[i, 'df'] = o['n'], derating

    for i, s in state.items():
        if not allow_smaller:
            s['k'] = next((k for k, o in enumerate(s['options']) if o['cap'] >= s['old']['cap'] * 0.999), len(s['options']) - 1)
        apply(i)
    overloaded = set()
    # 1. current: sizes change the flows, so repeat until every line carries its own
    for _ in range(12):
        if not ctx.try_solve(enforce_q_lims=False):
            for i, s in state.items():       # too weak to solve: raise everything one size
                s['k'] = min(s['k'] + 1, len(s['options']) - 1)
                apply(i)
            continue
        changed = False
        overloaded = set()
        for i, s in state.items():
            need = float(net.res_line.i_ka.at[i]) * (1 + reserve)
            while s['options'][s['k']]['cap'] < need and s['k'] < len(s['options']) - 1:
                s['k'] += 1
                s['why'] = 'load current'
                changed = True
            if s['options'][s['k']]['cap'] < need:
                overloaded.add(i)
            apply(i)
        if not changed:
            break
    if not ctx.try_solve(enforce_q_lims=False):
        raise StudyError('The load flow does not converge even with the largest standard types. The network needs a higher voltage or shorter lines.')
    # 2. voltage: raise the line that gains most for its size
    graph = pp.topology.create_nxgraph(net, multi=False)
    routes = {}

    def route_to(bus):
        """Lines on the shortest way from an External Grid to a bus."""
        if bus not in routes:
            found = set()
            for source in ctx.slack_buses():
                try:
                    way = nx.shortest_path(graph, source, bus)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                steps_on_way = {frozenset(pair) for pair in zip(way, way[1:])}
                found = {i for i in state if frozenset((int(net.line.from_bus.at[i]), int(net.line.to_bus.at[i]))) in steps_on_way}
                break
            routes[bus] = found
        return routes[bus]
    buses = [b for b in ctx.supplied()]
    steps = 0
    while check_v and float(net.res_bus.vm_pu.loc[buses].min()) < vmin - 1e-6 and steps < 80:
        steps += 1
        low = float(net.res_bus.vm_pu.loc[buses].min())
        best = None
        # Only the lines on the way to the lowest bus can raise it (all lines when there is no such way).
        weakest = net.res_bus.vm_pu.loc[buses].astype(float).idxmin()
        open_to = [i for i in state if state[i]['k'] < len(state[i]['options']) - 1]
        on_path = [i for i in open_to if i in route_to(weakest)]
        ranked = sorted(on_path or open_to, key=lambda i: -float(net.res_line.pl_mw.at[i]))[:12]
        for i in ranked:
            s = state[i]
            old_size = s['options'][s['k']]['size']
            s['k'] += 1
            apply(i)
            if ctx.try_solve(init='results', enforce_q_lims=False):
                gain = float(net.res_bus.vm_pu.loc[buses].min()) - low
                per_area = gain / max(1.0, (s['options'][s['k']]['size'] - old_size) * float(net.line.length_km.at[i]))
                if gain > 1e-6 and (best is None or per_area > best[0]):
                    best = (per_area, i)
            s['k'] -= 1
            apply(i)
        if best is None:
            ctx.try_solve(enforce_q_lims=False)
            break
        state[best[1]]['k'] += 1
        state[best[1]]['why'] = 'voltage'
        apply(best[1])
        ctx.solve(enforce_q_lims=False)
    v_after = float(net.res_bus.vm_pu.loc[buses].min())
    rows = []
    for i, s in state.items():
        o = s['options'][s['k']]
        current = float(net.res_line.i_ka.at[i])
        old = s['old']
        heated = any(r['size'] < o['size'] and r['cap'] >= current * (1 + reserve) for r in s['rejected'])
        why = s['why'] or ('short circuit' if heated else 'smallest size')
        rows.append({'line': ctx.name('line', i), 'length': float(net.line.length_km.at[i]), 'now': (f"{old['n']} × " if old['n'] > 1 else '') + (old['name'] if old['name'] not in ('', 'None', 'nan') else f"{fmt(1000 * old['cap'], 0)} A"),
                     'best': (f"{o['n']} × " if o['n'] > 1 else '') + o['name'], 'current': 1000 * current, 'capacity': 1000 * o['cap'], 'loading': 100 * current / o['cap'],
                     'ith': s['ith'] or None, 'withstand': o['sc_ka'] if math.isfinite(o['sc_ka']) else None, 'why': why, '_tone': 'bad' if i in overloaded else None, **ctx.row_ref('line', i)})
        result_text = rows[-1]['best']
        rows[-1]['_text'] = result_text
    rows.sort(key=lambda r: -r['loading'])
    result = Result('Cable and Line Sizing')
    problems = []
    if overloaded:
        problems.append(f"{plural(len(overloaded), 'line')} cannot carry the current even with {max_parallel} parallel systems")
    if impossible:
        problems.append(f"no type withstands the short circuit at {', '.join(ctx.name('line', i) for i in impossible[:5])}")
    if check_v and v_after < vmin - 1e-6:
        problems.append(f'the lowest voltage stays at {fmt(v_after, 3)} p.u., below {vmin:g}')
    if problems:
        result.verdict('bad', 'Standard types are not enough: ' + '; '.join(problems) + '.', 'Raise the number of parallel systems, shorten the clearing time, or use a higher voltage.')
    else:
        result.verdict('good', f"{plural(len(rows), 'line')} sized. The lowest voltage is {fmt(v_after, 3)} p.u. and the highest loading {fmt(max(r['loading'] for r in rows), 1)} %.")
    result.tile(f'{fmt(v_before, 3)} → {fmt(v_after, 3)} p.u.', 'lowest voltage')
    result.tile(f'{fmt(loss_before * 1000, 1)} → {fmt(ctx.losses_mw() * 1000, 1)} kW', 'losses')
    result.table('Recommended types', [('line', 'Line'), ('length', 'km', 3), ('now', 'Now'), ('best', 'Recommended'), ('why', 'Decided by'), ('current', 'Current (A)', 1), ('capacity', 'Rating used (A)', 0),
                                       ('loading', 'Loading (%)', 1), ('ith', 'Fault current (kA)', 2), ('withstand', 'Withstand (kA)', 2)], [{k: v for k, v in r.items() if k != '_text'} for r in rows])
    for r in rows:
        result.overlay({'id': r['_id'], 'name': r['_name']}, r['_text'], 'bad' if r['_tone'] else 'info')
    if skipped:
        result.note('Not sized, because the catalogue has no type for their voltage: ' + ', '.join(skipped[:12]) + '.')
    if check_sc and not fault_ka:
        result.note('Short-circuit heating was not checked: the short circuit could not be calculated. Enter the short-circuit power of the External Grid.')
    result.note(f'Rating = catalogue value × {derating:g} (laying conditions)' + (f', with {100 * reserve:g} % reserve on the current' if reserve else '') + f'. Short circuit: thermal equivalent current for {clearing:g} s at the stronger end of the line.',
                'Types and data: the catalogue entered in the window.' if own else 'Types and data: the standard type library of pandapower. For the exact current rating of a laid cable use Cable Current Rating (IEC 60287).',
                'Protection against overload and touch voltage is not checked.')
    return result.done()
