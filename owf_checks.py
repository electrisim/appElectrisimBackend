# -*- coding: utf-8 -*-
"""Verification of a designed offshore wind farm with Electrisim's own studies.

Every check returns {'status': 'pass' | 'review' | 'fail', 'text': one sentence, ...data}. 'review' marks a result
that needs an engineer's decision or data the user has not given. The P-Q, U-Q, harmonic and fault ride-through
studies run on the equivalent plant (one turbine per array busbar), load flow and short circuit on the full network.
"""
from __future__ import annotations

import json
import math
import types

import numpy as np

import owf_library as lib
import owf_sizing as sizing
from owf_network import Plant, build

SQ3 = math.sqrt(3.0)
VOLTAGE_RANGE = (0.9, 1.1)
THERMAL_K = {'copper': 143.0, 'aluminium': 94.0,        # A s^0.5 / mm2, XLPE 90 -> 250 C (IEC 60949, adiabatic)
             'overhead': 83.0}                          # aluminium with steel core 80 -> 200 C (IEC 60865-1)
FAULT_CLEARING_S = 1.0
MAX_ROUNDS = 3
MIN_RESIDUAL_PU = 0.05


# what calculates each check; shown next to its result. OpenDSS takes no part in the design.
ENGINES = {
    'load_flow': 'pandapower: load flow of the full network',
    'pq': 'pandapower: load flows of the P-Q grid code study',
    'uq': 'pandapower: load flows of the U-Q grid code study',
    'ampacity': 'own calculation of IEC 60287 and IEC 60853-2 with the currents of pandapower load flows',
    'short_circuit': 'pandapower: IEC 60909',
    'control': 'pandapower: load flows of the full network with the Electrisim controllers',
    'energisation': 'own calculation with the distributed parameters of the cable',
    'rvc': 'pandapower: load flows before and after each event; own time-domain simulation of the transformer inrush',
    'grid_strength': 'short-circuit ratio from the minimum short-circuit power',
    'stability': 'ANDES: time-domain simulation with r.m.s. models',
    'harmonics': 'own frequency-domain calculation (nodal admittance matrix at every frequency, numpy); operating point from a pandapower load flow',
    'availability': 'own calculation of the outages, with a pandapower load flow for each',
    'dc_link': 'from the load flow and the ratings of the link',
}


def _failed(what, reason):
    return {'status': 'review', 'text': f'{what} could not be completed: {reason}'}


def _network(design, full, params=None):
    import pandapower as pp
    import pandapower_electrisim as el
    data = build(design, full=full).dict()
    if params is not None:
        data = {'0': params, **data}
    net = pp.create_empty_network(f_hz=design['frequency'])
    buses = el.create_busbars(data, net)
    el.create_other_elements(data, net, '0', buses)
    return net, data, buses


# ------------------------------------------------------------------------------- load flow and ampacity

def load_flow(ctx, layout, o):
    """Full network at full power against the equivalent plant used for the capability studies."""
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    full, eq = Plant(design, full=True), Plant(design)
    need, a, used = full.operate(1.0)
    b = eq.run(1.0, 1.0, used, need, design['q_share'])
    net = full.net
    vm = net.res_bus.vm_pu
    # the ratings of the drawn network: for the share of the charging current in this load flow
    for key, cable in list(o['cables'].items()):
        if cable is not None and key in full.worst:
            o['cables'][key] = lib.for_share(cable, full.worst[key][2])
    loading = {k: round(v, 1) for k, v in a['loading'].items() if v}
    worst = max(loading.values())
    ok = worst <= 100.0 and VOLTAGE_RANGE[0] <= vm.min() and vm.max() <= VOLTAGE_RANGE[1]
    return {'status': 'pass' if ok else 'fail',
            'text': f'Full power, Q = 0 at the connection point: {a["p"]:.1f} MW delivered, highest loading {worst:.0f} %, '
                    f'voltages {vm.min():.3f} to {vm.max():.3f} pu.',
            'p_poc_mw': a['p'], 'loading': loading, 'vm_min': float(vm.min()), 'vm_max': float(vm.max()), 'statcom_mvar': need,
            'equivalent_difference': {'p_mw': b['p'] - a['p'], 'q_mvar': b['q'] - a['q']}}


def ampacity(ctx, layout, o):
    """Rating of every cable in its soil for the load over time against its highest current at the corners of the requirement."""
    env, f, n = lib.env_key(ctx['env']), ctx['frequency'], o['n_circuits']
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    plant = Plant(design, full=True)
    limit_q = o['statcom_mvar'] * n / ctx['statcom_margin']
    top, worst_lines = {}, o.setdefault('line_worst', {})
    worst_lines.clear()

    def record():
        for key, found in plant.worst.items():
            top[key] = max(top.get(key, (0.0, 0.0, 0.0)), found)
        for name, (amps, pct) in plant.line_currents().items():         # for the table of every cable
            worst_lines[name] = max(worst_lines.get(name, (0.0, 0.0)), (amps, pct))
    corners = [c for c in ctx['requirement'] if c[0] >= 0.99] or [(1.0, 1.0, 0.0, 0.0)]
    for p, u, lo, hi in corners:
        for side, target in ((1, hi), (-1, lo)):
            for start in (0.0, side):               # as little reactive power from the turbines as does it, as in the sizing
                try:
                    plant.within(target * ctx['installed_mw'], p, u, design['q_share'], -limit_q, limit_q, start)
                except ValueError:
                    continue
                record()
                break
    rows = []

    curves = []

    def add(where, cable, exact, km, ground, factor=1.0):
        """cable: as in the network; exact: rated with all its neighbours; ground: laying conditions of the place."""
        found = top.get(where[1])
        if found is None:
            return
        _, amps, share = found
        load = 100.0 * float(lib.loading(exact, amps, share)) / factor
        rated = lib.for_share(exact, share)['max_i_ka'] * factor
        depth, rho, ambient = ground
        rows.append({'where': where[0], 'cable': cable['name'], 'steady_a': 1000 * exact['steady_i_ka'] * factor, 'rating_a': 1000 * rated,
                     'current_a': 1000 * amps, 'loading_pct': load, 'km': km, 'depth_m': depth, 'rho': rho, 'ambient_c': ambient,
                     'charging_share_pct': 100 * math.sqrt(share), 'conductor_c': ambient + (90.0 - ambient) * (load / 100.0) ** 2})
        response, load_curve = exact['response'], ctx['env']['load']
        if not load_curve.continuous:
            hours, pu, rise = load_curve.curve(response, share)
            steady = (90.0 - ambient) * (amps / (exact['steady_i_ka'] * factor)) ** 2
            curves.append({'where': where[0], 'hours': [round(h, 1) for h in hours], 'load_pu': [round(x, 3) for x in pu],
                           'conductor_c': [round(ambient + steady * r, 1) for r in rise]})
    c, e = o['cables'], ctx['env']
    seabed = e['sea_depth_m'], e['sea_rho'], e['sea_temp_c']
    ashore = e['land_depth_m'], e['land_rho'], e['land_temp_c']
    for k, cable in enumerate(layout['cables']):
        if ('array', k) in top:
            add(('Array cable', ('array', k)), cable, cable, next(r['length_km'] for r in layout['cable_totals'] if r['cable'] == k), seabed,
                ctx['array_rating_factor'])
    add(('Seabed', 'sea'), c['sea'], c['sea'], sum(x['sea_km'] for x in o['circuits']), seabed)
    if c['landfall']:
        add(('Landfall', 'landfall'), c['landfall'],
            lib.sea_cable(o['export_kv'], c['landfall']['material'], c['landfall']['area_mm2'], env, n, 'landfall', f, exact=True),
            sum(x['landfall_km'] for x in o['circuits']), (e['landfall_depth_m'], e['landfall_rho'], e['landfall_temp_c']))
    for key, where, kv, count, km in (('land', 'Land, export circuits', o['export_kv'], n, sum(x['land_km'] for x in o['circuits'])),
                                      ('grid', 'Land, grid connection', ctx['grid']['kv'], o['n_grid'], o['n_grid'] * ctx['grid_km'])):
        if lib.is_overhead(c[key]):
            if key in top:
                _, amps, share = top[key]
                rows.append(_overhead_row(where.replace('Land', 'Overhead line'), c[key], amps, share, km))
        elif c[key]:
            add((where, key), c[key], lib.land_cable(kv, c[key]['material'], c[key]['area_mm2'], env, count, f, exact=True), km, ashore)
    if not rows:
        raise ValueError('no load flow at the corners of the reactive power requirement')
    worst = max(rows, key=lambda r: r['loading_pct'])
    basis = 'its IEC 60287 rating' if ctx['env']['load'].continuous else 'its rating for the load over time'
    # one curve per place: the array cable that gets warmest stands for all of them
    warm = max((x for x in curves if x['where'] == 'Array cable'), key=lambda x: max(x['conductor_c']), default=None)
    return {'status': 'pass' if worst['loading_pct'] <= 100.5 else 'fail', 'rows': rows, 'load': ctx['env']['load'].name,
            'curves': [x for x in curves if x['where'] != 'Array cable' or x is warm],
            'text': f'Highest loading {worst["loading_pct"]:.0f} % of {basis}: {worst["where"].lower()}, {worst["cable"]}, at a corner '
                    f'of the reactive power requirement; conductor {worst["conductor_c"]:.0f} °C of {lib.OHL_THETA_C if worst.get("overhead") else 90:.0f} °C.'}


def _overhead_row(where, line, amps, share, km):
    """An overhead line in the table of the ratings: its current against the one for the reference weather."""
    load = 100.0 * amps / line['max_i_ka']
    return {'where': where, 'cable': line['name'], 'overhead': True, 'steady_a': 1000 * line['max_i_ka'], 'rating_a': 1000 * line['max_i_ka'], 'current_a': 1000 * amps, 'loading_pct': load, 'km': km,
            'depth_m': None, 'rho': None, 'ambient_c': lib.OHL_AMBIENT_C, 'charging_share_pct': 100 * math.sqrt(share),
            'conductor_c': lib.OHL_AMBIENT_C + (lib.OHL_THETA_C - lib.OHL_AMBIENT_C) * (load / 100.0) ** 2}


# ------------------------------------------------------------------------------- reactive capability

def _capability_params(ctx, data, **extra):
    names = lambda typ: [v['name'] for v in data.values() if v['typ'].startswith(typ)]
    return {'pcc_bus_name': 'owf_poc', 'ext_grid_name': 'owf_grid', 'generator_names': names('Wind Turbine'),
            'q_capability_mode': 'from_sgen_curve', 'i_trf_ctrl': True, 'limit_overloads': False, 'max_loading_percent': 100,
            'shunt_names': names('Shunt Reactor') + names('Capacitor'), 'ssc_names': names('SSC'), 'pn_mw': ctx['installed_mw'],
            'i_show_pq0': False, **extra}


CURRENT_GROUPS = (('grid', 'owf_grid_line_'), ('land', 'owf_land_'), ('landfall', 'owf_landfall_'), ('sea', 'owf_sea_'))


def _currents(res, o, cos_axis):
    """Highest current of the export cables in every load flow a capability study kept: the points along both edges of the capability and
    the hardest one of every cable. The STATCOMs are at their rating there, so this can be more than the grid code asks for."""
    points, seen = [], set()
    for level, sides in (res.get('point_loadflows') or {}).items():
        for side, rows in sides.items():
            for snap in rows.values():
                grid = (snap.get('externalgrids') or [{}])[0]
                if grid.get('p_mw') is None or not snap.get('lines'):
                    continue
                p, q = -float(grid['p_mw']), -float(grid['q_mvar'])
                key = level, side, round(p, 2), round(q, 2)
                if key in seen:
                    continue
                seen.add(key)
                amps = {}
                for group, prefix in CURRENT_GROUPS:
                    rows_ = [l for l in snap['lines'] if l['name'].startswith(prefix)]
                    if rows_:
                        top = max(rows_, key=lambda l: l['loading_percent'])
                        amps[group] = [round(max(top['i_from_ka'], top['i_to_ka']), 5), round(top['loading_percent'], 2)]
                points.append({'u_pu': float(level), 'side': 'supply' if side == 'q_max' else 'absorb', 'p_mw': round(p, 3), 'q_mvar': round(q, 3), 'i': amps})
    points.sort(key=lambda r: (r['side'], r['u_pu'], r['p_mw']) if cos_axis == 'p' else (r['side'], r['p_mw'] < 1, r['u_pu']))
    highest = {}
    for group, _prefix in CURRENT_GROUPS:
        have = [r for r in points if group in r['i']]
        if have and o['cables'].get(group):
            r = max(have, key=lambda r: r['i'][group][0])
            highest[group] = {'cable': o['cables'][group]['name'], 'i_ka': r['i'][group][0], 'loading_pct': r['i'][group][1], 'max_i_ka': o['cables'][group]['max_i_ka'], **{k: r[k] for k in ('u_pu', 'side', 'p_mw', 'q_mvar')}}
    return {'axis': cos_axis, 'points': points, 'highest': highest}


def _full_report(out, data):
    """The whole result of a capability study for its own results window, with the names of the diagram and five digits."""
    names = {v['name']: v['userFriendlyName'] for v in data.values() if isinstance(v, dict) and 'userFriendlyName' in v}

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, float):
            return float(f'{x:.6g}')
        return names.get(x, x) if isinstance(x, str) else x
    out = walk(out)
    for sides in next(iter(out.values())).get('point_loadflows', {}).values():
        for rows in sides.values():
            for snap in rows.values():          # the equivalent of the array cables is no cable to look at
                snap['lines'] = [l for l in snap.get('lines', []) if not l['name'].startswith('Equivalent array cable')]
    return out


def pq_capability(ctx, layout, o, cancelled=None):
    import grid_code_pq_electrisim as study
    import pandapower_electrisim as el
    if not ctx['pq']:
        return {'status': 'review', 'text': 'No P-Q requirement was given.'}
    pn = ctx['installed_mw']
    design = sizing.to_design(ctx, layout, o, o['q_share'])

    def run():
        net, data, _ = _network(design, False)
        el.apply_sgen_q_capability_curves(net, data, rpc_use_diagram_curves=True)
        req = {'p_mw': [p * pn for p, _, _ in ctx['pq']], 'q_req_min_mvar': [lo * pn for _, lo, _ in ctx['pq']],
               'q_req_max_mvar': [hi * pn for _, _, hi in ctx['pq']]}
        detail = ctx['checks']['detail']
        found = json.loads(study.grid_code_pq_capability(net, _capability_params(
            ctx, data, voltage_levels=[1.0], p_start_pct=0, p_step_pct=10 if detail else 25, p_end_pct=100, requirements=req), data))
        return found, data
    out, data = run()
    res = out.get('grid_code_pq_results') or out
    if res.get('error'):
        return _failed('The P-Q capability study', res['error'])
    c = res['curves'].get('1.0000') or next(iter(res['curves'].values()))
    scale = (res.get('pmax_pcc_mw') or pn) / pn
    rows = [(p, lo, hi) for p, lo, hi in ctx['pq']]
    pairs = {side: [(p, q) for p, q in zip(c[f'p_{side}_mw'], c[f'q_{side}_mvar']) if p is not None and q is not None] for side in ('max', 'min')}
    without = sorted({p for side in ('max', 'min') for p, q in zip(c['p_dispatch_mw'], c[f'q_{side}_mvar']) if q is None})
    if without:             # e.g. a converter or transformer that is too small for the power
        return {'status': 'fail', 'text': f'P-Q requirement not met: no operating point was found with {" and ".join(f"{p:.0f}" for p in without)} MW from the turbines. '
                                          'A converter, transformer or cable is too small, or the voltage is outside its limits.'}
    margins = _margins(c['p_max_mw'], c['q_max_mvar'], c['p_min_mw'], c['q_min_mvar'],
                       [p * pn * scale for p, _, _ in rows], [lo * pn for _, lo, _ in rows], [hi * pn for _, _, hi in rows])
    result = _capability_result('P-Q', margins, {
        'curve': {k: c[k] for k in ('p_max_mw', 'q_max_mvar', 'p_min_mw', 'q_min_mvar')},
        # P in per unit of the power that reaches the connection point, as in the comparison above
        'requirement': {'p_mw': [p * pn * scale for p, _, _ in rows], 'q_min_mvar': [lo * pn for _, lo, _ in rows], 'q_max_mvar': [hi * pn for _, _, hi in rows]},
        'load_flows': res.get('load_flow_count'), 'study_compliance': (res.get('compliance') or {}).get('1.0000'), 'currents': _currents(res, o, 'p')}, len(rows))
    if ctx['checks']['detail']:
        # the window of the study has the requirement by voltage, and judges it like this design does
        need = result['requirement']
        res.update({'requirements': {'1.0000': {'p_mw': need['p_mw'], 'q_req_min_mvar': need['q_min_mvar'], 'q_req_max_mvar': need['q_max_mvar']}}, 'requirements_base': 'pcc_pmax',
                    'compliance': {'1.0000': result['status'] == 'pass'}, 'grid_code_template_name': ctx['code_name'], 'grid_code_template_key': 'custom_manual'})
        result['report'] = _full_report(out, data)
    return result


def _margins(p_hi, q_hi, p_lo, q_lo, p_req, lo_req, hi_req):
    """Smallest reserve (Mvar) on both sides at the corners of the requirement and between them."""
    order_hi, order_lo = np.argsort(p_hi), np.argsort(p_lo)
    grid = np.unique(np.concatenate([p_req, np.linspace(p_req[0], p_req[-1], 21)]))
    need_hi, need_lo = np.interp(grid, p_req, hi_req), np.interp(grid, p_req, lo_req)
    have_hi = np.interp(grid, np.array(p_hi)[order_hi], np.array(q_hi)[order_hi])
    have_lo = np.interp(grid, np.array(p_lo)[order_lo], np.array(q_lo)[order_lo])
    return float((have_hi - need_hi).min()), float((need_lo - have_lo).min())


def uq_capability(ctx, layout, o, cancelled=None):
    import grid_code_vq_electrisim as study
    import pandapower_electrisim as el
    if not ctx['uq']:
        return {'status': 'review', 'text': 'No U-Q requirement was given.'}
    pn = ctx['installed_mw']
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    u = [x for x, _, _ in ctx['uq']]
    req = {'u_pu': u, 'q_req_min_mvar': [lo * pn for _, lo, _ in ctx['uq']], 'q_req_max_mvar': [hi * pn for _, _, hi in ctx['uq']]}

    def run():
        net, data, _ = _network(design, False)
        el.apply_sgen_q_capability_curves(net, data, rpc_use_diagram_curves=True)
        return json.loads(study.grid_code_vq_capability(net, _capability_params(
            ctx, data, voltage_levels=sorted(set(u)), uq_requirements=req, p_max_pct=100), data)), data
    out, data = run()
    res = out.get('grid_code_vq_results') or out
    if res.get('error'):
        return _failed('The U-Q capability study', res['error'])
    c = res['uq_curve']
    got = [(a, hi, lo) for a, hi, lo in zip(c['u_pu'], c['q_max_mvar'], c['q_min_mvar']) if hi is not None and lo is not None]
    if len(got) < len(set(u)):
        return _failed('The U-Q capability study', 'the load flow has no solution at some of the voltages')
    x, hi, lo = (np.array(v, float) for v in zip(*got))
    margin_hi = float((np.interp(u, x, hi) - req['q_req_max_mvar']).min())
    margin_lo = float((np.array(req['q_req_min_mvar']) - np.interp(u, x, lo)).min())
    result = _capability_result('U-Q', (margin_hi, margin_lo), {
        'curve': {'u_pu': x.tolist(), 'q_max_mvar': hi.tolist(), 'q_min_mvar': lo.tolist()},
        'requirement': {'u_pu': u, 'q_min_mvar': req['q_req_min_mvar'], 'q_max_mvar': req['q_req_max_mvar']},
        'load_flows': res.get('load_flow_count'), 'study_compliance': res.get('uq_compliance'), 'currents': _currents(res, o, 'u')}, len(u))
    if ctx['checks']['detail']:
        res.update({'uq_grid_code_template_name': ctx['code_name'], 'uq_grid_code_template_key': 'custom_manual'})
        result['report'] = _full_report(out, data)
    return result


def _capability_result(name, margins, data, points):
    hi, lo = margins
    ok = hi >= -0.05 and lo >= -0.05
    text = (f'{name} requirement met at all {points} points; smallest reserve {hi:.0f} Mvar on the producing and {lo:.0f} Mvar on the absorbing side.'
            if ok else f'{name} requirement missed by ' + ' and '.join(
                f'{-m:.0f} Mvar on the {side} side' for m, side in ((hi, 'producing'), (lo, 'absorbing')) if m < -0.05) + '.')
    return {'status': 'pass' if ok else 'fail', 'text': text, 'margin_max_mvar': hi, 'margin_min_mvar': lo, **data}


def raise_compensation(o, results):
    """Larger STATCOM (and shifted reactors) for what the capability studies found missing. True if changed."""
    n = o['n_circuits']
    left = [min((r[k] for r in results if k in r), default=0.0) for k in ('margin_max_mvar', 'margin_min_mvar')]
    short_hi, short_lo = (max(0.0, -x) for x in left)
    if short_hi <= 0.05 and short_lo <= 0.05:
        return False
    if not o['statcom_mvar']:                   # another reactor is enough where the other side has room
        step = 5.0 * (math.ceil(short_lo / n / 5) if short_lo > short_hi else -math.ceil(short_hi / n / 5))
        if o['reactor_on_mvar'] + step >= 0 and min(left[0] - step * n, left[1] + step * n) >= 0:
            o['reactor_on_mvar'] += step
            return True
    reactor = max(0.0, round((o['reactor_on_mvar'] + (short_lo - short_hi) / 2 / n) / 5) * 5.0)
    moved = (reactor - o['reactor_on_mvar']) * n
    o['reactor_on_mvar'] = reactor
    o['statcom_mvar'] = sizing._step(o['statcom_mvar'] + max(short_hi + moved, short_lo - moved, 0.0) / n + 1.0)
    return True


# ------------------------------------------------------------------------------- short circuit

def short_circuit(ctx, layout, o):
    import pandapower_electrisim as el
    design = sizing.to_design(ctx, layout, o, o['q_share'])

    def run(kind):
        params = {'typ': 'ShortCircuitPandaPower Parameters', 'frequency': str(ctx['frequency']), 'fault_type': kind, 'fault_location': 'max',
                  'tk_s': str(FAULT_CLEARING_S)}
        net, data, buses = _network(design, True, params)
        return json.loads(el.shortcircuit(net, params, data, Busbars=buses))
    three, one = run('3ph'), run('1ph')
    if three.get('error') or 'busbars' not in three:
        return _failed('The short-circuit study', three.get('message') or three.get('error') or 'no result')
    row3 = {b['name']: b for b in three['busbars']}
    row1 = {b['name']: b for b in one.get('busbars') or []}
    places = [('Connection point', 'owf_poc', ctx['grid']['kv']), ('Onshore substation, grid side', 'owf_onshore_hv', ctx['grid']['kv']),
              ('Onshore substation, export side', 'owf_onshore_1', o['export_kv']), ('Offshore substation, export side', 'owf_oss_1', o['export_kv']),
              ('Offshore substation, array busbar', 'owf_array_1a', o['array_kv'])]
    rows = []
    for where, name, kv in places:
        if name not in row3:
            continue
        same = [b for b in row3 if b == name or (name[-1:] in '1a' and b.startswith(name.rstrip('1a')) and b.rstrip('abcdef0123456789') == name.rstrip('1a'))]
        b = max((row3[s] for s in same), key=lambda r: r['ikss_ka'])
        ik1 = max((row1[s].get('ikss_ka') or 0.0 for s in same if s in row1), default=None)
        top = max(b['ikss_ka'], ik1 or 0.0)
        rows.append({'where': where, 'kv': kv, 'ik3_ka': b['ikss_ka'], 'ik1_ka': ik1, 'ip_ka': b.get('ip_ka'), 'ith_ka': b.get('ith_ka'),
                     'breaker_ka': lib.breaking_class(top)})
    cables, t = [], math.sqrt(FAULT_CLEARING_S)
    at = {r['where']: r for r in rows}
    export = at.get('Onshore substation, export side') or at['Connection point']
    for key, near in (('sea', export), ('landfall', export), ('land', export), ('grid', at['Connection point'])):
        c = o['cables'][key]
        if c:
            cables.append({'cable': c['name'], 'fault_ka': near['ith_ka'] or near['ik3_ka'], 'withstand_ka': THERMAL_K[c['material']] * c['area_mm2'] / 1000 / t})
    used = [layout['cables'][r['cable']] for r in layout['cable_totals']]
    small = min(used, key=lambda c: c['area_mm2'])
    array = at['Offshore substation, array busbar']
    link = o['interlink'] and o['interlink']['design']
    if link:
        near = array if link['kind'] == 'array' else at.get('Offshore substation, export side') or export
        cables.append({'cable': f'interlink {link["cable"]}', 'fault_ka': near['ith_ka'] or near['ik3_ka'],
                       'withstand_ka': link['parallel'] * THERMAL_K[link['data']['material']] * link['data']['area_mm2'] / 1000 / t})
    cables.append({'cable': small['name'], 'fault_ka': array['ith_ka'] or array['ik3_ka'], 'withstand_ka': THERMAL_K[small['material']] * small['area_mm2'] / 1000 / t})
    no_class = [r['where'] for r in rows if r['breaker_ka'] is None]
    weak = [c['cable'] for c in cables if c['fault_ka'] > c['withstand_ka']]
    aux = o['aux'] and o['aux']['trafo']
    text = 'Breaking capacity: ' + ', '.join(f'{r["breaker_ka"]:g} kA at {r["kv"]:g} kV ({r["where"].lower()})' for r in rows if r['breaker_ka']) + '.'
    if no_class:
        text += ' Above the standard breaker ratings: ' + ', '.join(no_class).lower() + '.'
    if weak:
        text += f' The conductor of {", ".join(weak)} does not withstand the fault for {FAULT_CLEARING_S:g} s.'
    if aux and array['ik1_ka'] is not None:
        text += (f' Each earthing transformer gives {aux["earth_fault_ka"]:g} kA of earth-fault current at its array busbar; the {array["ik1_ka"]:.1f} kA of IEC 60909 there '
                 'also hold the current of the converters.')
    elif array['ik1_ka'] is not None and array['ik1_ka'] < 0.1 * array['ik3_ka']:
        text += ' The array busbars have no earthing transformer: earth faults there only carry the charging current of the cables.'
    return {'status': 'fail' if no_class or weak else 'pass', 'text': text, 'rows': rows, 'cables': cables, 'duration_s': FAULT_CLEARING_S}


# ------------------------------------------------------------------------------- energisation, grid strength

def energisation(ctx, layout, o):
    """Switching one export circuit on from the shore, with its reactors: voltage step and open-end voltage."""
    c, cables = o['circuits'][0], o['cables']
    c = max(o['circuits'], key=lambda x: x['sea_km'])
    pieces = [(cables[k], c[f'{k}_km']) for k in ('land', 'landfall', 'sea') if cables[k] and c[f'{k}_km'] > 0]
    v_open, q = sizing.open_end_voltage(pieces, o['export_kv'], ctx['frequency'], 1.0, o['reactor_off_mvar'])
    net_q = q - o['reactor_on_mvar']
    q += o['reactor_off_mvar']                  # the charging of the cable itself; seen from the shore the offshore reactor has taken its part
    s_min = ctx['grid']['s_sc_min_mva']
    if o['trafo_on']:
        s_trafo = o['trafo_on']['sn_mva'] / (o['trafo_on']['vk_percent'] / 100.0)
        rise = net_q / s_trafo                          # behind the grid transformer
    else:
        rise = 0.0
    step = 100.0 * net_q / s_min
    share = 100.0 * (o['reactor_on_mvar'] + o['reactor_off_mvar']) / q if q > 0 else 0.0
    v_end = v_open * (1 + rise)
    ok = v_end <= VOLTAGE_RANGE[1]             # the voltage at the connection point is part of the rapid voltage changes
    text = f'Energising one export circuit with its reactors exchanges {net_q:+.0f} Mvar with the grid and gives {v_end:.3f} pu at the open offshore end.'
    if share > 50:
        text += (f' The reactors compensate {share:.0f} % of the charging, so the breaker current can miss its zero crossings for some cycles; '
                 'plan a closing sequence or pre-insertion resistors and check it in an EMT study.')
    return {'status': 'fail' if not ok else 'review' if share > 50 else 'pass', 'text': text, 'charging_mvar': q, 'net_mvar': net_q,
            'step_pct': step, 'v_open_end_pu': v_end, 'compensation_pct': share}


def grid_strength(ctx, layout, o):
    scr = ctx['grid']['s_sc_min_mva'] / ctx['installed_mw']
    status = 'pass' if scr >= 5 else 'review'
    word = 'strong' if scr >= 5 else 'moderate' if scr >= 3 else 'weak'
    text = f'Short-circuit ratio {scr:.1f} at the connection point at minimum short-circuit power: a {word} grid.'
    if scr < 3:
        text += ' Run the Weak Grid Connection and Grid-Forming STATCOM studies on the diagram.'
    elif scr < 5:
        text += ' Check the converter controls with the Weak Grid Connection study on the diagram.'
    return {'status': status, 'text': text, 'scr': scr}


def rapid_voltage_change(ctx, layout, o):
    import owf_voltage_change
    return owf_voltage_change.rapid_voltage_change(ctx, layout, o)


# ------------------------------------------------------------------------------- fault ride-through

def fault_ride_through(ctx, layout, o):
    try:
        import andes_electrisim as andes
        if not andes._HAS_ANDES:
            raise ImportError
    except ImportError:
        return _failed('The fault ride-through simulation', 'ANDES is not installed on this server')
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    plant = Plant(design)
    plant.operate(1.0)
    data = build(design, full=False, state=plant.state()).dict()
    t0, length = 1.0, ctx['frt']['duration_s']
    params = {'frequency': str(ctx['frequency']), 'sn_mva': '100', 'tf': '6', 'fault_enabled': True, 'fault_bus': 'owf_poc', 'fault_tf': str(t0),
              'fault_tc': str(t0 + length), 'poi_bus': 'owf_poc', 'ride_through_csv': ctx['frt']['curve'], 'max_points': '600'}
    grid = ctx['grid']
    for v in data.values():             # the weakest grid is the hard case
        if v['typ'].startswith('External Grid'):
            v['s_sc_max_mva'] = str(grid['s_sc_min_mva'])
    # the fault reactance that leaves this voltage at the connection point; converters have no stable operating point
    # behind a fault without any voltage, so the simulation keeps a small one
    residual = max(MIN_RESIDUAL_PU, ctx['frt']['residual_pu'])
    params['fault_xf'] = str(residual / (1 - residual) * 100.0 / grid['s_sc_min_mva'])
    for step in ('0.01', '0.004'):
        params['tstep'] = step
        out = json.loads(andes.run_tds({'0': {'typ': 'TransientStabilityAndes Parameters', **params}, **data}, params))
        if out.get('error') or out.get('converged'):
            break
    if out.get('error'):
        return _failed('The fault ride-through simulation', out.get('message', 'no result'))
    t = np.array(out['time'])
    series = {b['name']: np.array(b['values'], float) for b in out['bus_voltage']}
    label = {'poc': next((k for k in series if k.startswith('Connection point')), None)}
    if o.get('hvdc'):
        converters = [k for k in series if k.startswith('Onshore converter')]
        show = {'Connection point': label['poc'], 'Converter on land': converters[0] if converters else None}
    else:
        onshore = next((k for k in series if k.startswith('Onshore substation') and 'circuit 1' in k), None)
        turbine = next((k for k in series if k.startswith('Equivalent turbine 1a') and f'{ctx["turbine"]["lv_kv"]:g} kV' in k), None)
        show = {'Connection point': label['poc'], 'Onshore substation, circuit 1': onshore, 'Turbine terminals': turbine}
    v = series[label['poc']]
    after = t > t0 + length + 1.0
    recovered = bool(len(v[after])) and v[after].min() >= 0.9 and v[after].max() <= 1.1
    back = next((float(x - t0 - length) for x, y in zip(t, v) if x > t0 + length and y >= 0.9), None)
    terminals = [series[k] for k in converters] if o.get('hvdc') else [s for k, s in series.items() if k.startswith('Equivalent turbine') and f'{ctx["turbine"]["lv_kv"]:g} kV' in k]
    steady = all(s[after].min() >= 0.9 and s[after].max() <= 1.15 for s in terminals) if after.any() else False
    late = t > t0 + length + 0.04           # the first cycles after clearing are beyond a positive-sequence model
    peak = max((float(x[late].max()) for x in terminals), default=None) if late.any() else None
    first = max(float(x[t > t0 + length].max()) for x in terminals) if peak is not None else None
    ride = (out.get('ride_through') or {}).get('pass')
    ok = bool(out['converged']) and recovered and steady and ride is not False
    text = (f'Three-phase fault at the connection point for {1000 * length:.0f} ms, {100 * residual:.0f} % residual voltage, at minimum short-circuit power: '
            + (f'the voltage is back above 0.9 pu {1000 * back:.0f} ms after clearing and stays within 0.9 to 1.1 pu.' if ok and back is not None else
               'the voltages do not return to a steady state within the limits.' if out['converged'] else 'the simulation stopped before its end.')
            + (f' Highest voltage at the {"converter" if o.get("hvdc") else "turbines"} from 40 ms after clearing {peak:.2f} pu. This model gives {first:.2f} pu in the first cycles, which it cannot represent well: confirm it with an EMT study.' if peak else '')
            + ' Generic converter models (REGCA1, REECA1); repeat with the manufacturers\' models.')
    return {'status': 'pass' if ok else 'fail' if out['converged'] else 'review', 'text': text, 'time': t.tolist(), 'fault': [t0, t0 + length],
            'series': [{'name': k, 'values': series[n].tolist()} for k, n in show.items() if n], 'peak_pu': peak, 'recovery_ms': None if back is None else 1000 * back,
            'curve': ctx['frt']['curve'], 'statcoms': [{'name': s['name'], 'q_mvar': s['q_mvar']} for s in out.get('statcoms') or []],
            'warnings': (out.get('warnings') or [])[:5]}


# ------------------------------------------------------------------------------- harmonics

def _harmonic_sources(ctx, o):
    """What the harmonic study used, as [what, value], and which of it came from the user."""
    import harmonic_assessment_presets as presets
    h = ctx['harmonic']
    background = {'fraction': f'{h["background_percent_of_planning"]:g} % of the planning level at every order'}.get(h['background_type'], presets.BACKGROUND_TYPES[h['background_type']])
    entered = lambda key: 'values entered' if key in h else None
    rows = [['Background distortion at the connection point', 'values of the TSO entered' if h['background_type'] == 'values' else background],
            ['Harmonic currents of the turbines', entered('wtg_spectrum') or 'generic full-converter spectrum'],
            ['Converter model of the turbines', presets.WTG_MODELS[h['wtg_model']]['label']],
            ['Planning levels', entered('planning_levels') or 'from the chosen limits'], ['Emission limits of the wind farm', entered('emission_limits') or 'from the chosen limits'],
            ['Impedance of the grid', {'sector': 'sector between the smallest and largest short-circuit power', 'tso': 'impedance loci of the TSO', 'none': 'short-circuit power only'}[h['locus_type']]],
            ['Summation of the turbines', {'iec': 'IEC 61000-3-6 summation law', 'coherent': 'arithmetic sum', 'vector': 'vector sum'}[h['aggregation']]]]
    own = {'background': h['background_type'] in ('values', 'none'), 'turbine spectrum': 'wtg_spectrum' in h}
    if o.get('hvdc'):
        rows[1:3] = [['Harmonic currents of the converter on land', entered('statcom_spectrum') or 'generic modular multilevel converter'], ['Converter model', presets.STATCOM_MODELS[h['statcom_model']]['label']]]
        own = {'background': own['background'], 'converter spectrum': 'statcom_spectrum' in h}
        return rows, own
    if o['statcom_mvar']:
        rows[3:3] = [['Harmonic currents of the STATCOMs', entered('statcom_spectrum') or 'generic modular multilevel converter'], ['Converter model of the STATCOMs', presets.STATCOM_MODELS[h['statcom_model']]['label']]]
        own['STATCOM spectrum'] = 'statcom_spectrum' in h
    return rows, own


def _background_room(r):
    """Highest background (% of nominal voltage) at an order with which the total stays within the planning level without a filter: what the emission
    of the farm leaves (summation law of IEC 61000-3-6), divided by the amplification of the network."""
    from harmonic_assessment_requirements import summation_exponent
    if not r.get('k_max') or not r.get('planning_pct'):
        return None
    a = summation_exponent(r['order'])
    return max(0.0, r['planning_pct'] ** a - min(r['planning_pct'], r.get('owf_pct') or 0.0) ** a) ** (1 / a) / r['k_max']


def _background_words(orders, combined, before, given, data, listed):
    """Where the total distortion comes from: the grid itself, or its amplification by the cables of the wind farm."""
    kind = 'given' if given else 'assumed'
    basis = '' if given else f' ({data["background_percent_of_planning"]:g} % of the planning level at every order)' if data['background_type'] == 'fraction' else ' (a typical spectrum)'
    if before:
        text = f'The {kind} background of the grid{basis} is above the planning level at orders {listed(before)} before the wind farm is connected: this is for the TSO to settle. '
    else:
        text = f'The {kind} background of the grid{basis} is by itself within the planning level at every order. '
    more = [h for h in combined if h not in before]
    if not more:
        return text + ('With the wind farm no further order exceeds it.' if combined else 'With the wind farm every order stays within it.')
    rows = [r for r in orders if r['order'] in more and r.get('k_max')]
    top = max(rows, key=lambda r: r['k_max'], default=None)
    text += 'The capacitance of the wind farm cables forms a resonance with the inductance of the grid and amplifies what is already there'
    if top:
        text += f': up to {top["k_max"]:.1f} times, at order {top["order"]} from {top["background_pct"]:.2f} % to {top["combined_pct"]:.2f} % (planning level {top["planning_pct"]:.2f} %)'
    text += f'. With it order{"s" if len(more) > 1 else ""} {listed(more)} exceed{"" if len(more) > 1 else "s"} the planning level.'
    if data['background_type'] == 'fraction':
        from harmonic_assessment_presets import illustrative_background
        usual = [r['order'] for r in orders if r.get('k_max') and r.get('planning_pct') and _total(r, illustrative_background(r['order'])) > r['planning_pct']]
        text += ' This assumption is on the safe side: with a typical background of a high-voltage grid ' + (
            f'only order{"s" if len(usual) > 1 else ""} {listed(usual)} would exceed it.' if usual and len(usual) < len(more) else 'the same would happen.' if usual else 'no order would exceed it, and the design would need no filter.')
        text += ' Ask the TSO for measured values.'
    return text


def _total(r, background):
    """Total distortion (%) at an order for another background: the emission of the farm and the amplified background, summed as in IEC 61000-3-6."""
    from harmonic_assessment_requirements import summation_exponent
    a = summation_exponent(r['order'])
    return ((r.get('owf_pct') or 0.0) ** a + (r['k_max'] * background) ** a) ** (1 / a)


def harmonics(ctx, layout, o, cancelled=None):
    import harmonic_assessment_electrisim as study
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    params = {'typ': 'HarmonicAssessmentPandaPower Parameters', 'frequency': str(ctx['frequency']), 'study_depth': 'standard', 'mc_runs': 200,
              'requirement_set': ctx['harmonic_set'], 'grid_s_sc_max_mva': ctx['grid']['s_sc_max_mva'], 'grid_s_sc_min_mva': ctx['grid']['s_sc_min_mva'],
              'scan_step_hz': 10, **ctx['harmonic']}
    if o['direct']:
        params['filter_at_poc'] = True
    state = None
    if ctx['turbine_q'] == 'compensate' and not o.get('hvdc'):         # with the reactive power the turbines take up in normal operation
        plant = Plant(design)
        plant.operate(1.0)
        state = plant.state()
    elements = build(design, full=False, state=state).dict()
    if o.get('hvdc'):                       # the source is a modular multilevel converter: the model of the STATCOMs, with the rating of the converter
        import owf_hvdc
        elements = owf_hvdc.as_mmc(design, elements)
        params.update(owf_hvdc.harmonic_parameters())
    data = {'0': params, **elements}
    out = study.harmonic_assessment_study(data, '0')
    out = json.loads(out) if isinstance(out, str) else out
    if out.get('error') or 'summary' not in out:
        return _failed('The harmonic study', out.get('message') or out.get('error') or 'no result')
    s, orders = out['summary'], out['compliance']['orders']
    emission = [r['order'] for r in orders if r.get('emission_margin_pct') is not None and r['emission_margin_pct'] < 0]
    combined = [r['order'] for r in orders if r.get('combined_margin_pct') is not None and r['combined_margin_pct'] < 0]
    f = out.get('filter') or {}
    left = [r['order'] for r in orders if min(r.get('filter_emission_margin_pct') if r.get('filter_emission_margin_pct') is not None else 1,
                                             r.get('filter_combined_margin_pct') if r.get('filter_combined_margin_pct') is not None else 1) < 0]
    bad = sorted(set(emission + combined))
    data, own = _harmonic_sources(ctx, o)
    listed = lambda v: ', '.join(str(x) for x in v[:12]) + (' ...' if len(v) > 12 else '')
    before = [r['order'] for r in orders if r.get('planning_pct') and (r.get('background_pct') or 0) > r['planning_pct']]       # already without the wind farm
    if not bad:
        text = 'Harmonic emission and the amplified background stay within the limits at every order, without a filter.'
        near = max((r for r in orders if r.get('planning_pct') and r.get('combined_pct')), key=lambda r: r['combined_pct'] / r['planning_pct'], default=None)
        if near:
            text += f' Closest to its planning level is order {near["order"]}: {near["combined_pct"]:.2f} % of {near["planning_pct"]:.2f} %.'
    else:
        text = f'The farm\'s own emission {"exceeds its limit at orders " + listed(emission) if emission else "is within the limits"}. ' + _background_words(orders, combined, before, own['background'], ctx['harmonic'], listed)
        if f.get('total_mvar'):
            text += f' Proposed filter: {f["summary"]}' + (f', which leaves orders {listed(left)}.' if left else ', which clears every order.')
    generic = [name for name, given in own.items() if not given]
    if generic:
        text += f' Generic data: {", ".join(generic)}. Replace them with the data of the TSO and the manufacturers.'
    return {'status': 'pass' if not bad else 'review', 'text': text, 'data': data, 'own_data': not generic,
            'requirement_set': s.get('requirement_set'),
            'orders': [{'background_max_pct': _background_room(r), **{k: r.get(k) for k in ('order', 'limit_pct', 'planning_pct', 'background_pct', 'owf_pct', 'combined_pct', 'k_max', 'filter_owf_pct', 'filter_combined_pct',
                                              'status', 'filter_status')}} for r in orders],
            'fails': bad, 'fails_with_filter': left, 'filter': {'summary': f.get('summary'), 'mvar': f.get('total_mvar'), 'parts': f.get('parts'),
                                                               'elements': f.get('elements')} if f.get('total_mvar') else None,
            'thd': out['compliance'].get('thd')}


# ------------------------------------------------------------------------------- reliability

def availability(ctx, layout, o, say, stopped):
    """Design availability of the export system with the study Offshore Wind Export Availability: failure rates and repair
    times of every device, and a load flow with each of them out of service."""
    if o.get('hvdc'):
        import owf_hvdc_checks
        return owf_hvdc_checks.availability(ctx, layout, o, say, stopped)
    import export_availability_electrisim as study
    rel, w = ctx['reliability'], ctx['weather']
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    params = {'typ': 'OffshoreExportAvailability Parameters', 'frequency': str(ctx['frequency']), 'poc_bus_id': 'owf_poc', 'data_set': ctx['data_set'],
              'connection_mw': rel['connection_mw'] or '', 'cdf_basis': rel['cdf_basis'], 'sl_busbar': rel['sl_busbar'], 'sl_lv_busbar': rel['sl_lv_busbar'], 'sm_busbar': rel['sm_busbar'],
              'energy_estimate': True, 'wind_mean_ms': w['mean_ms'], 'weibull_k': w['k'], 'cut_in_ms': w['cut_in'], 'rated_ms': w['rated'],
              'cut_out_ms': w['cut_out']}
    data = {'0': params, **build(design, full=False).dict()}
    say('Reliability: outages of the export system', 'availability')
    try:
        out = json.loads(study.export_availability_study(data, '0', lambda text: say(f'Reliability: {text}'), types.SimpleNamespace(is_set=stopped)))
    except Exception as exc:                    # a stop comes as an exception too
        if stopped():
            return _failed('The availability study', 'stopped')
        return _failed('The availability study', f'{type(exc).__name__}: {exc}'[:200])
    if out.get('error'):
        return _failed('The availability study', out['error'])
    s, loss, energy = out['summary'], out['loss_check'], out.get('energy') or {}
    met = s['positive'] and loss['pass']
    text = f'Design availability of the export system {s["availability_percent"]:.2f} %'
    if energy.get('dp_expected_percent') is not None:
        text += f', {energy["dp_expected_percent"]:.2f} % of the yearly energy can be exported'
    text += f'. The largest loss after a single outage is {loss["worst_mw"]:.0f} MW ({loss["worst_case"]}). '
    text += (f'The limits of the Polish regulation for offshore wind ({s["criterion1"]["limit"]:.2f} % and {loss["limit_mw"]:.0f} MW) are '
             + ('met.' if met else 'not met; they apply to farms connected in Poland.'))
    top = sorted(out['devices'], key=lambda r: -r['fcu'])[:8]
    return {'status': 'pass' if met else 'review', 'text': text, 'report': out, 'availability_pct': s['availability_percent'],
            'partial_pct': s['partial_availability_percent'], 'criterion1': s['criterion1'], 'criterion2': s['criterion2'], 'largest_loss': loss,
            'energy_pct': energy.get('dp_expected_percent'),
            'devices': [{'device': r['device'], 'count': r['count'], 'fr': r['fr'], 'mttr': r['mttr'], 'cdf': r['cdf'], 'fcu': r['fcu']} for r in top]}


# ------------------------------------------------------------------------------- all together

NAMES = {'pq': 'P-Q capability', 'uq': 'U-Q capability', 'load_flow': 'load flow', 'ampacity': 'cable and transformer loading',
         'short_circuit': 'short circuit', 'energisation': 'energising an export circuit', 'rvc': 'rapid voltage change', 'grid_strength': 'grid strength',
         'control': 'plant control', 'stability': 'fault ride-through', 'harmonics': 'harmonics', 'dc_link': 'HVDC link', 'availability': 'export availability'}


def _short(result):
    """First sentence of a finding, for the list of steps."""
    text = result['text']
    end = text.find('. ')
    return text if end < 0 else text[:end + 1]


def filter_reactor(ctx, mvar):
    """Shunt reactor that takes up the reactive power of the harmonic filter, in steps of 5 Mvar."""
    return round(ctx['filter_compensation'] * mvar / 5) * 5.0


def _with_reactor(ctx, layout, o, first, guarded, say, stopped):
    """The harmonic study once more with the shunt reactor of the filter and the compensation that belongs to it in the network.

    They move the resonances, so the filter is sized for them; repeated until the filter stays the same. Returns the finding of the first
    study (what happens without a filter) with the filter and its effect from the last one."""
    out = first
    for _ in range(MAX_ROUNDS):
        if stopped():
            return None
        say('Harmonics: the filter again, with its shunt reactor in the network')
        given = o['filter_mvar']
        o['filter_mvar'] = 0.0                  # the study brings the filter itself
        found = guarded('The harmonic study', harmonics)
        o['filter_mvar'] = given
        new = found.get('filter')
        if not new:                             # nothing exceeds its limit any more, or the study failed: the first finding stands
            break
        later = {r['order']: r for r in found['orders']}
        out = {**first, 'filter': new, 'fails_with_filter': found['fails_with_filter'], 'thd': found['thd'],
               'orders': [{**r, **{k: later[r['order']][k] for k in ('filter_owf_pct', 'filter_combined_pct', 'filter_status') if r['order'] in later}} for r in first['orders']]}
        same = abs(new['mvar'] - given) < 0.02 * given
        o['filter_mvar'] = float(new['mvar'])
        if same:
            break
        o['filter_reactor_mvar'] = filter_reactor(ctx, o['filter_mvar'])
        if _size(ctx, layout, o, stopped) is None:
            return None
    head = first['text'].split(' Proposed filter: ')[0]
    generic = first['text'].find(' Generic data: ')
    left = out['fails_with_filter']
    out['text'] = (f'{head} Filter in the design: {out["filter"]["summary"]}, with a shunt reactor of {o["filter_reactor_mvar"]:g} Mvar for its reactive power. '
                   + ('It clears every order' if not left else f'Orders {", ".join(map(str, left[:12]))} remain above a limit')
                   + ', calculated with the reactor in service and out of service.' + (first['text'][generic:] if generic >= 0 else ''))
    return out


def _size(ctx, layout, o, stopped):
    """Reactive power again after a change: STATCOMs and reactors, or the converter of an HVDC link."""
    if o.get('hvdc'):
        import owf_hvdc
        return owf_hvdc.size_converter(ctx, layout, o, stopped)
    return sizing.size_reactive(ctx, layout, o, stopped)


def verify(ctx, layout, o, say, stopped, last=True):
    """All checks in turn. Adds the harmonic filter to the design and enlarges the STATCOMs where a study asks for it.

    last: no other option follows. Otherwise cables that are too small end the checks at once (DesignError)."""
    want, out, dc = ctx['checks'], {}, None
    if o.get('hvdc'):
        import owf_hvdc_checks as dc

    def guarded(what, call, *args):
        try:
            return call(ctx, layout, o, *args)
        except Exception as exc:                # one study must not take the design down with it
            return _failed(what, f'{type(exc).__name__}: {exc}'[:200])
    harmonic = None
    if want['harmonics']:
        say('Harmonics: distortion at the connection point and filter', 'harmonics')
        given = o['filter_mvar']
        o['filter_mvar'] = 0.0                  # the study looks for the filter itself
        harmonic = guarded('The harmonic study', harmonics)
        o['filter_mvar'] = given
        found = harmonic.get('filter')
        if ctx['fixed']:
            if found and given >= 0.99 * found['mvar']:
                harmonic['filter_added'] = True
            elif found:
                harmonic['status'] = 'review'
                harmonic['text'] += f' This design has a filter of {given:g} Mvar.' if given else ' This design has no filter.'
        elif found and ctx['filter'] == 'auto' and 2 * len(harmonic['fails_with_filter']) <= len(harmonic['fails']):
            o['filter_mvar'] = float(found['mvar'])
            o['filter_reactor_mvar'] = filter_reactor(ctx, o['filter_mvar'])
            say(f'Harmonic filter of {o["filter_mvar"]:g} Mvar added with a shunt reactor of {o["filter_reactor_mvar"]:g} Mvar: sizing the compensation again')
            if _size(ctx, layout, o, stopped) is None:
                return None
            again = _with_reactor(ctx, layout, o, harmonic, guarded, say, stopped) if o['filter_reactor_mvar'] else harmonic
            if again is None:
                return None
            harmonic = again
            harmonic['filter_added'] = True
            if not harmonic['fails_with_filter'] and harmonic.get('own_data'):
                harmonic['status'] = 'pass'
        left = harmonic.get('fails_with_filter') or []
        say.finish('harmonics', _short(harmonic) if not harmonic.get('filter_added') else
                   f'Harmonic filter of {o["filter_mvar"]:g} Mvar: ' + ('every order within the limits.' if not left else f'orders {", ".join(map(str, left[:8]))} remain above a limit.'), harmonic['status'])
    if not last and not ctx['fixed']:
        say('First check of the cable ratings, before the long studies')
        early = guarded('Cable ratings (IEC 60287)', dc.ampacity if dc else ampacity)
        if early['status'] == 'fail':
            raise sizing.DesignError(early['text'])
    for round_ in range(MAX_ROUNDS):
        results = []
        for key, name, call in (('pq', 'P-Q', pq_capability), ('uq', 'U-Q', uq_capability)):
            if stopped():
                return None
            if want[key]:
                say(f'Grid code: {name} capability at the connection point' + (f', round {round_ + 1}' if round_ else ''), key)
                out[key] = guarded(f'The {name} capability study', call)
                say.finish(key, _short(out[key]), out[key]['status'])
                results.append(out[key])
        if ctx['fixed'] or round_ == MAX_ROUNDS - 1 or not (dc.raise_converter(ctx, o, results) if dc else raise_compensation(o, results)):
            break
    sizing.price_option(ctx, layout, o)
    steps = [('load_flow', 'Load flow of the full network', load_flow), ('ampacity', 'Cable ratings (IEC 60287)', ampacity)]
    if want['short_circuit']:
        steps.append(('short_circuit', 'Short circuit (IEC 60909)', short_circuit))
    steps += [('energisation', 'Energisation of an export circuit', energisation), ('rvc', 'Rapid voltage changes by switching and outages', rapid_voltage_change), ('grid_strength', 'Strength of the grid', grid_strength)]
    if want['stability']:
        steps.append(('stability', 'Fault ride-through', fault_ride_through))
    if dc:                                  # an HVDC link: other checks for the parts that differ
        own = {'load_flow': dc.load_flow, 'ampacity': dc.ampacity, 'short_circuit': dc.short_circuit}
        steps = [(key, name, own.get(key, call)) for key, name, call in steps if key != 'energisation'] + [('dc_link', 'HVDC link and largest loss of power', dc.dc_link)]
    for key, name, call in steps:
        if stopped():
            return None
        say(name, key)
        out[key] = guarded(name, call)
        say.finish(key, _short(out[key]), out[key]['status'])
    if harmonic:
        out['harmonics'] = harmonic
    return out
