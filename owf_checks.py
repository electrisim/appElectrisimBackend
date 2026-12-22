# -*- coding: utf-8 -*-
"""Verification of a designed offshore wind farm with Electrisim's own studies.

Every check returns {'status': 'pass' | 'review' | 'fail', 'text': one sentence, ...data}. 'review' marks a result
that needs an engineer's decision or data the user has not given. The P-Q, U-Q, harmonic and fault ride-through
studies run on the equivalent plant (one turbine per array busbar), load flow and short circuit on the full network.
"""
from __future__ import annotations

import json
import math

import numpy as np

import owf_library as lib
import owf_sizing as sizing
from owf_network import Plant, build

SQ3 = math.sqrt(3.0)
VOLTAGE_RANGE = (0.9, 1.1)
THERMAL_K = {'copper': 143.0, 'aluminium': 94.0}        # A s^0.5 / mm2, XLPE 90 -> 250 C (IEC 60949, adiabatic)
FAULT_CLEARING_S = 1.0
MAX_ROUNDS = 3
MIN_RESIDUAL_PU = 0.05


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
    need, a = full.statcom_need(0.0, 1.0, 1.0, 0.0, 1.0)
    b = eq.run(1.0, 1.0, 0.0, need)
    net = full.net
    vm = net.res_bus.vm_pu
    loading = {k: round(v, 1) for k, v in a['loading'].items() if v}
    worst = max(loading.values())
    ok = worst <= 100.0 and VOLTAGE_RANGE[0] <= vm.min() and vm.max() <= VOLTAGE_RANGE[1]
    return {'status': 'pass' if ok else 'fail',
            'text': f'Full power, Q = 0 at the connection point: {a["p"]:.1f} MW delivered, highest loading {worst:.0f} %, '
                    f'voltages {vm.min():.3f} to {vm.max():.3f} pu.',
            'p_poc_mw': a['p'], 'loading': loading, 'vm_min': float(vm.min()), 'vm_max': float(vm.max()), 'statcom_mvar': need,
            'equivalent_difference': {'p_mw': b['p'] - a['p'], 'q_mvar': b['q'] - a['q']}}


def ampacity(ctx, layout, o):
    """Exact IEC 60287 rating of every cable against its highest current at the corners of the requirement."""
    env, f, n = lib.env_key(ctx['env']), ctx['frequency'], o['n_circuits']
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    plant = Plant(design, full=True)
    limit_q = o['statcom_mvar'] * n
    top = {}

    def record():
        net = plant.net
        for i, name in net.line.name.items():
            key = name.split('_')[1]
            if key == 'array':
                key = ('array', layout['sections'][int(name.rsplit('_', 1)[1]) - 1]['cable'])
            top[key] = max(top.get(key, 0.0), float(net.res_line.i_ka.at[i]))
    corners = [c for c in ctx['requirement'] if c[0] >= 0.99] or [(1.0, 1.0, 0.0, 0.0)]
    for p, u, lo, hi in corners:
        for side, target in ((1, hi), (-1, lo)):
            for part in (0.0, 0.5, 1.0):            # as little reactive power from the turbines as does it
                try:
                    need, r = plant.statcom_need(target * ctx['installed_mw'], p, u, side * part, 1.0)
                except ValueError:
                    continue
                if side * need <= limit_q * 1.001:
                    record()
                    break
    rows = []

    def add(where, cable, key, exact, km):
        i = top.get(key, 0.0)
        rows.append({'where': where, 'cable': cable['name'], 'rating_a': 1000 * exact, 'current_a': 1000 * i, 'loading_pct': 100 * i / exact, 'km': km})
    c = o['cables']
    for k, cable in enumerate(layout['cables']):
        if ('array', k) in top:
            add('Array cable', cable, ('array', k), cable['max_i_ka'] * ctx['array_rating_factor'],
                next(r['length_km'] for r in layout['cable_totals'] if r['cable'] == k))
    add('Seabed', c['sea'], 'sea', lib.sea_cable(o['export_kv'], c['sea']['material'], c['sea']['area_mm2'], env, 1, 'sea', f)['max_i_ka'],
        sum(x['sea_km'] for x in o['circuits']))
    if c['landfall']:
        add('Landfall', c['landfall'], 'landfall', lib.sea_cable(o['export_kv'], c['landfall']['material'], c['landfall']['area_mm2'], env, n, 'landfall',
                                                                 f, exact=True)['max_i_ka'], sum(x['landfall_km'] for x in o['circuits']))
    for key, where, kv, count, km in (('land', 'Land, export circuits', o['export_kv'], n, sum(x['land_km'] for x in o['circuits'])),
                                      ('grid', 'Land, grid connection', ctx['grid']['kv'], o['n_grid'], o['n_grid'] * ctx['grid_km'])):
        if c[key]:
            add(where, c[key], key, lib.land_cable(kv, c[key]['material'], c[key]['area_mm2'], env, count, f, exact=True)['max_i_ka'], km)
    worst = max(rows, key=lambda r: r['loading_pct'])
    return {'status': 'pass' if worst['loading_pct'] <= 100.5 else 'fail', 'rows': rows,
            'text': f'Highest loading {worst["loading_pct"]:.0f} % of the IEC 60287 rating: {worst["where"].lower()}, {worst["cable"]}, at a corner '
                    'of the reactive power requirement.'}


# ------------------------------------------------------------------------------- reactive capability

def _capability_params(ctx, data, **extra):
    names = lambda typ: [v['name'] for v in data.values() if v['typ'].startswith(typ)]
    return {'pcc_bus_name': 'owf_poc', 'ext_grid_name': 'owf_grid', 'generator_names': names('Static Generator'),
            'q_capability_mode': 'from_sgen_curve', 'i_trf_ctrl': True, 'limit_overloads': False, 'max_loading_percent': 100,
            'shunt_names': names('Shunt Reactor') + names('Capacitor'), 'ssc_names': names('SSC'), 'pn_mw': ctx['installed_mw'],
            'i_show_pq0': False, **extra}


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
        return json.loads(study.grid_code_pq_capability(net, _capability_params(
            ctx, data, voltage_levels=[1.0], p_start_pct=0, p_step_pct=25, p_end_pct=100, requirements=req), data))
    out = run()
    res = out.get('grid_code_pq_results') or out
    if res.get('error'):
        return _failed('The P-Q capability study', res['error'])
    c = res['curves'].get('1.0000') or next(iter(res['curves'].values()))
    scale = (res.get('pmax_pcc_mw') or pn) / pn
    rows = [(p, lo, hi) for p, lo, hi in ctx['pq']]
    margins = _margins(c['p_max_mw'], c['q_max_mvar'], c['p_min_mw'], c['q_min_mvar'],
                       [p * pn * scale for p, _, _ in rows], [lo * pn for _, lo, _ in rows], [hi * pn for _, _, hi in rows])
    return _capability_result('P-Q', margins, {
        'curve': {k: c[k] for k in ('p_max_mw', 'q_max_mvar', 'p_min_mw', 'q_min_mvar')},
        'requirement': {'p_mw': [p * pn for p, _, _ in rows], 'q_min_mvar': [lo * pn for _, lo, _ in rows], 'q_max_mvar': [hi * pn for _, _, hi in rows]},
        'load_flows': res.get('load_flow_count'), 'study_compliance': (res.get('compliance') or {}).get('1.0000')}, len(rows))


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
            ctx, data, voltage_levels=sorted(set(u)), uq_requirements=req, p_max_pct=100), data))
    out = run()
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
    return _capability_result('U-Q', (margin_hi, margin_lo), {
        'curve': {'u_pu': x.tolist(), 'q_max_mvar': hi.tolist(), 'q_min_mvar': lo.tolist()},
        'requirement': {'u_pu': u, 'q_min_mvar': req['q_req_min_mvar'], 'q_max_mvar': req['q_req_max_mvar']},
        'load_flows': res.get('load_flow_count'), 'study_compliance': res.get('uq_compliance')}, len(u))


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
    short_hi = max([0.0] + [-r['margin_max_mvar'] for r in results if 'margin_max_mvar' in r])
    short_lo = max([0.0] + [-r['margin_min_mvar'] for r in results if 'margin_min_mvar' in r])
    if short_hi <= 0.05 and short_lo <= 0.05:
        return False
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
    cables.append({'cable': small['name'], 'fault_ka': array['ith_ka'] or array['ik3_ka'], 'withstand_ka': THERMAL_K[small['material']] * small['area_mm2'] / 1000 / t})
    no_class = [r['where'] for r in rows if r['breaker_ka'] is None]
    weak = [c['cable'] for c in cables if c['fault_ka'] > c['withstand_ka']]
    text = 'Breaking capacity: ' + ', '.join(f'{r["breaker_ka"]:g} kA at {r["kv"]:g} kV ({r["where"].lower()})' for r in rows if r['breaker_ka']) + '.'
    if no_class:
        text += ' Above the standard breaker ratings: ' + ', '.join(no_class).lower() + '.'
    if weak:
        text += f' The conductor of {", ".join(weak)} does not withstand the fault for {FAULT_CLEARING_S:g} s.'
    return {'status': 'fail' if no_class or weak else 'pass', 'text': text, 'rows': rows, 'cables': cables, 'duration_s': FAULT_CLEARING_S}


# ------------------------------------------------------------------------------- energisation, grid strength

def energisation(ctx, layout, o):
    """Switching one export circuit on from the shore, with its reactors: voltage step and open-end voltage."""
    c, cables = o['circuits'][0], o['cables']
    c = max(o['circuits'], key=lambda x: x['sea_km'])
    pieces = [(cables[k], c[f'{k}_km']) for k in ('land', 'landfall', 'sea') if cables[k] and c[f'{k}_km'] > 0]
    v_open, q = sizing.open_end_voltage(pieces, o['export_kv'], ctx['frequency'], 1.0, o['reactor_off_mvar'])
    net_q = q - o['reactor_on_mvar']
    s_min = ctx['grid']['s_sc_min_mva']
    if o['trafo_on']:
        s_trafo = o['trafo_on']['sn_mva'] / (o['trafo_on']['vk_percent'] / 100.0)
        rise = net_q / s_trafo                          # behind the grid transformer
    else:
        rise = 0.0
    step = 100.0 * net_q / s_min
    share = 100.0 * (o['reactor_on_mvar'] + o['reactor_off_mvar']) / q if q > 0 else 0.0
    v_end = v_open * (1 + rise)
    ok = abs(step) <= ctx['step_limit_pct'] and v_end <= VOLTAGE_RANGE[1]
    text = (f'Energising one export circuit with its reactors exchanges {net_q:+.0f} Mvar with the grid: a step of {step:+.2f} % at the connection point '
            f'at minimum short-circuit power (limit {ctx["step_limit_pct"]:g} %), {v_end:.3f} pu at the open offshore end.')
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
    need, _ = plant.statcom_need(0.0, 1.0, 1.0, 0.0, 1.0)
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
    onshore = next((k for k in series if k.startswith('Onshore substation') and 'circuit 1' in k), None)
    turbine = next((k for k in series if k.startswith('Equivalent turbine 1a') and f'{ctx["turbine"]["lv_kv"]:g} kV' in k), None)
    show = {'Connection point': label['poc'], 'Onshore substation, circuit 1': onshore, 'Turbine terminals': turbine}
    v = series[label['poc']]
    after = t > t0 + length + 1.0
    recovered = bool(len(v[after])) and v[after].min() >= 0.9 and v[after].max() <= 1.1
    back = next((float(x - t0 - length) for x, y in zip(t, v) if x > t0 + length and y >= 0.9), None)
    terminals = [s for k, s in series.items() if k.startswith('Equivalent turbine') and f'{ctx["turbine"]["lv_kv"]:g} kV' in k]
    steady = all(s[after].min() >= 0.9 and s[after].max() <= 1.15 for s in terminals) if after.any() else False
    late = t > t0 + length + 0.04           # the first cycles after clearing are beyond a positive-sequence model
    peak = max((float(x[late].max()) for x in terminals), default=None) if late.any() else None
    first = max(float(x[t > t0 + length].max()) for x in terminals) if peak is not None else None
    ride = (out.get('ride_through') or {}).get('pass')
    ok = bool(out['converged']) and recovered and steady and ride is not False
    text = (f'Three-phase fault at the connection point for {1000 * length:.0f} ms, {100 * residual:.0f} % residual voltage, at minimum short-circuit power: '
            + (f'the voltage is back above 0.9 pu {1000 * back:.0f} ms after clearing and stays within 0.9 to 1.1 pu.' if ok and back is not None else
               'the voltages do not return to a steady state within the limits.' if out['converged'] else 'the simulation stopped before its end.')
            + (f' Highest voltage at the turbines from 40 ms after clearing {peak:.2f} pu. This model gives {first:.2f} pu in the first cycles, which it cannot represent well: confirm it with an EMT study.' if peak else '')
            + ' Generic converter models (REGCA1, REECA1); repeat with the manufacturers\' models.')
    return {'status': 'pass' if ok else 'fail' if out['converged'] else 'review', 'text': text, 'time': t.tolist(), 'fault': [t0, t0 + length],
            'series': [{'name': k, 'values': series[n].tolist()} for k, n in show.items() if n], 'peak_pu': peak, 'recovery_ms': None if back is None else 1000 * back,
            'curve': ctx['frt']['curve'], 'statcoms': [{'name': s['name'], 'q_mvar': s['q_mvar']} for s in out.get('statcoms') or []],
            'warnings': (out.get('warnings') or [])[:5]}


# ------------------------------------------------------------------------------- harmonics

def harmonics(ctx, layout, o, cancelled=None):
    import harmonic_assessment_electrisim as study
    design = sizing.to_design(ctx, layout, o, o['q_share'])
    params = {'typ': 'HarmonicAssessmentPandaPower Parameters', 'frequency': str(ctx['frequency']), 'study_depth': 'standard', 'mc_runs': 200,
              'requirement_set': ctx['harmonic_set'], 'grid_s_sc_max_mva': ctx['grid']['s_sc_max_mva'], 'grid_s_sc_min_mva': ctx['grid']['s_sc_min_mva'],
              'scan_step_hz': 10}
    if o['direct']:
        params['filter_at_poc'] = True
    data = {'0': params, **build(design, full=False).dict()}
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
    listed = lambda v: ', '.join(str(x) for x in v[:12]) + (' ...' if len(v) > 12 else '')
    if not bad:
        text = 'Harmonic emission and the amplified background stay within the limits at every order.'
    else:
        text = (f'The farm\'s own emission {"exceeds its limit at orders " + listed(emission) if emission else "is within the limits"}; with the assumed '
                f'background distortion {"orders " + listed(combined) + " exceed the planning level" if combined else "every order is within the planning level"}.')
        if f.get('total_mvar'):
            text += f' Proposed filter: {f["summary"]}' + (f', which leaves orders {listed(left)}.' if left else ', which clears every order.')
    return {'status': 'pass' if not bad else 'review', 'text': text + ' Generic turbine spectrum and background; use the TSO\'s and the manufacturer\'s data.',
            'requirement_set': s.get('requirement_set'),
            'orders': [{k: r.get(k) for k in ('order', 'limit_pct', 'planning_pct', 'owf_pct', 'combined_pct', 'k_max', 'filter_owf_pct', 'filter_combined_pct',
                                              'status', 'filter_status')} for r in orders],
            'fails': bad, 'fails_with_filter': left, 'filter': {'summary': f.get('summary'), 'mvar': f.get('total_mvar'), 'parts': f.get('parts'),
                                                               'elements': f.get('elements')} if f.get('total_mvar') else None,
            'thd': out['compliance'].get('thd')}


# ------------------------------------------------------------------------------- all together

NAMES = {'pq': 'P-Q capability', 'uq': 'U-Q capability', 'load_flow': 'load flow', 'ampacity': 'cable and transformer loading',
         'short_circuit': 'short circuit', 'energisation': 'energising an export circuit', 'grid_strength': 'grid strength',
         'stability': 'fault ride-through', 'harmonics': 'harmonics'}


def verify(ctx, layout, o, say, stopped, last=True):
    """All checks in turn. Adds the harmonic filter to the design and enlarges the STATCOMs where a study asks for it.

    last: no other option follows. Otherwise cables that are too small end the checks at once (DesignError)."""
    want, out = ctx['checks'], {}

    def guarded(what, call, *args):
        try:
            return call(ctx, layout, o, *args)
        except Exception as exc:                # one study must not take the design down with it
            return _failed(what, f'{type(exc).__name__}: {exc}'[:200])
    harmonic = None
    if want['harmonics']:
        say('Harmonics: distortion at the connection point and filter')
        harmonic = guarded('The harmonic study', harmonics)
        found = harmonic.get('filter')
        if found and ctx['filter'] == 'auto' and 2 * len(harmonic['fails_with_filter']) <= len(harmonic['fails']):
            o['filter_mvar'] = float(found['mvar'])
            o['reactor_on_mvar'] += o['filter_mvar'] / o['n_circuits']         # start of the sizing: the reactors take the filter up
            say(f'Harmonic filter {o["filter_mvar"]:g} Mvar added: sizing the compensation again')
            if sizing.size_reactive(ctx, layout, o, stopped) is None:
                return None
            harmonic['filter_added'] = True
    if not last:
        say('Cable ratings (IEC 60287)')
        early = guarded('Cable ratings (IEC 60287)', ampacity)
        if early['status'] == 'fail':
            raise sizing.DesignError(early['text'])
    for round_ in range(MAX_ROUNDS):
        results = []
        for key, name, call in (('pq', 'P-Q', pq_capability), ('uq', 'U-Q', uq_capability)):
            if stopped():
                return None
            if want[key]:
                say(f'Grid code: {name} capability at the connection point' + (f', round {round_ + 1}' if round_ else ''))
                out[key] = guarded(f'The {name} capability study', call)
                results.append(out[key])
        if round_ == MAX_ROUNDS - 1 or not raise_compensation(o, results):
            break
    sizing.price_option(ctx, layout, o)
    steps = [('load_flow', 'Load flow of the full network', load_flow), ('ampacity', 'Cable ratings (IEC 60287)', ampacity)]
    if want['short_circuit']:
        steps.append(('short_circuit', 'Short circuit (IEC 60909)', short_circuit))
    steps += [('energisation', 'Energisation of an export circuit', energisation), ('grid_strength', 'Strength of the grid', grid_strength)]
    if want['stability']:
        steps.append(('stability', 'Fault ride-through', fault_ride_through))
    for key, name, call in steps:
        if stopped():
            return None
        say(name)
        out[key] = guarded(name, call)
    if harmonic:
        out['harmonics'] = harmonic
    return out
