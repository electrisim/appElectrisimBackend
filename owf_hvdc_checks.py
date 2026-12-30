# -*- coding: utf-8 -*-
"""Checks of a design with HVDC export that differ from those with AC cables; owf_checks.verify() calls them. Grid code capability,
harmonics, fault ride-through and grid strength are the same studies as with AC, on the part between the converter on land and the grid."""
from __future__ import annotations

import json
import math

import owf_hvdc as hvdc
import owf_library as lib
import owf_sizing as sizing
from owf_network import Plant

SQ3 = math.sqrt(3.0)
VOLTAGE_RANGE = (0.9, 1.1)


def load_flow(ctx, layout, o):
    plant = hvdc.HvdcPlant(sizing.to_design(ctx, layout, o))
    need, a = plant.statcom_need(0.0, 1.0, 1.0, 0.0, 1.0)
    b = Plant(sizing.to_design(ctx, layout, o)).run(1.0, 1.0, 0.0, need)
    net = plant.net
    vm, dc = net.res_bus.vm_pu, net.res_bus_dc.vm_pu
    loading = {k: round(v, 1) for k, v in a['loading'].items() if v}
    worst = max(loading.values())
    ok = worst <= 100.0 and VOLTAGE_RANGE[0] <= vm.min() and vm.max() <= VOLTAGE_RANGE[1] and dc.max() <= 1.05
    return {'status': 'pass' if ok else 'fail',
            'text': f'Full power, Q = 0 at the connection point: {a["p"]:.1f} MW delivered, highest loading {worst:.0f} %, voltages {vm.min():.3f} to {vm.max():.3f} pu; '
                    f'DC voltage at the platform {dc.max():.3f} pu.',
            'p_poc_mw': a['p'], 'loading': loading, 'vm_min': float(vm.min()), 'vm_max': float(vm.max()), 'statcom_mvar': need, 'vm_dc_pu': float(dc.max()),
            'equivalent_difference': {'p_mw': b['p'] - a['p'], 'q_mvar': b['q'] - a['q']}}


def ampacity(ctx, layout, o):
    """Array cables and DC cables at full output, the grid cables at the corners of the reactive power requirement."""
    design, env, e = sizing.to_design(ctx, layout, o), lib.env_key(ctx['env']), ctx['env']
    full, eq = hvdc.HvdcPlant(design), Plant(design)
    full.statcom_need(0.0, 1.0, 1.0, 0.0, 1.0)
    full.loading()
    worst_lines = o.setdefault('line_worst', {})
    worst_lines.clear()
    worst_lines.update(full.line_currents())
    rows, curves, c = [], [], o['cables']

    def add(where, cable, amps, rating, share, km, ground, hot):
        load, (depth, rho, ambient) = 100.0 * amps / rating, ground
        rows.append({'where': where, 'cable': cable['name'], 'steady_a': 1000 * cable['steady_i_ka'], 'rating_a': 1000 * rating, 'current_a': 1000 * amps, 'loading_pct': load, 'km': km,
                     'depth_m': depth, 'rho': rho, 'ambient_c': ambient, 'charging_share_pct': 100 * math.sqrt(share), 'conductor_c': ambient + (hot - ambient) * (load / 100.0) ** 2})
    for k, cable in enumerate(layout['cables']):
        found = full.worst.get(('array', k))
        if found:
            _, amps, share = found
            factor = ctx['array_rating_factor']
            load = float(lib.loading(cable, amps, share)) / factor
            add('Array cable', cable, amps, amps / load if load else cable['max_i_ka'] * factor, share, next(r['length_km'] for r in layout['cable_totals'] if r['cable'] == k),
                (e['sea_depth_m'], e['sea_rho'], e['sea_temp_c']), 90.0)
    for key, where in (('sea', 'Seabed, DC cables'), ('landfall', 'Landfall, DC cables'), ('land', 'Land, DC cables')):
        cable = c[key]
        if cable:
            amps = max(worst_lines[n][0] for n in worst_lines if n.startswith(f'owf_{key}_'))
            add(where, cable, amps, cable['max_i_ka'], 0.0, sum(x[f'{key}_km'] for x in o['circuits']) * o['hvdc']['cables'] / o['hvdc']['poles'], (cable['depth_m'], cable['rho'], cable['ambient_c']), cable['theta_c'])
    if c['grid']:
        top = (0.0, 0.0, 0.0)
        for p, u, lo, hi in [x for x in ctx['requirement'] if x[0] >= 0.99] or [(1.0, 1.0, 0.0, 0.0)]:
            for target in (hi, lo):
                try:
                    eq.statcom_need(target * ctx['installed_mw'], p, u, 0.0, 1.0)
                except ValueError:
                    continue
                eq.loading()
                top = max(top, eq.worst.get('grid', top))
                for name, value in eq.line_currents().items():
                    worst_lines[name] = max(worst_lines.get(name, (0.0, 0.0)), value)
        import owf_checks
        overhead = lib.is_overhead(c['grid'])
        exact = lib.land_cable(ctx['grid']['kv'], c['grid']['material'], c['grid']['area_mm2'], env, o['n_grid'], ctx['frequency'], exact=True)
        load = float(lib.loading(exact, top[1], top[2]))
        if load and overhead:
            rows.append(owf_checks._overhead_row('Overhead line, grid connection', c['grid'], top[1], top[2], o['n_grid'] * ctx['grid_km']))
        elif load:
            add('Land, grid connection', exact, top[1], top[1] / load, top[2], o['n_grid'] * ctx['grid_km'], (e['land_depth_m'], e['land_rho'], e['land_temp_c']), 90.0)
    worst = max(rows, key=lambda r: r['loading_pct'])
    return {'status': 'pass' if worst['loading_pct'] <= 100.5 else 'fail', 'rows': rows, 'load': ctx['env']['load'].name, 'curves': curves,
            'text': f'Highest loading {worst["loading_pct"]:.0f} % of its rating: {worst["where"][0].lower() + worst["where"][1:]}, {worst["cable"]}; conductor {worst["conductor_c"]:.0f} °C. '
                    f'The DC cables are rated for continuous full load, at most {hvdc.THETA_MAX:g} °C and {hvdc.INSULATION_DROP_K:g} K across the insulation.'}


def short_circuit(ctx, layout, o):
    """On land IEC 60909 with the converter as a current source. The offshore grid is fed by converters only: the sum of their currents."""
    import owf_checks
    import pandapower_electrisim as el
    design = sizing.to_design(ctx, layout, o)

    def run(kind):
        params = {'typ': 'ShortCircuitPandaPower Parameters', 'frequency': str(ctx['frequency']), 'fault_type': kind, 'fault_location': 'max', 'tk_s': str(owf_checks.FAULT_CLEARING_S)}
        net, data, buses = owf_checks._network(design, False, params)
        return json.loads(el.shortcircuit(net, params, data, Busbars=buses))
    three, one = run('3ph'), run('1ph')
    if three.get('error') or 'busbars' not in three:
        return owf_checks._failed('The short-circuit study', three.get('message') or three.get('error') or 'no result')
    row3, row1 = {b['name']: b for b in three['busbars']}, {b['name']: b for b in one.get('busbars') or []}
    rows = []

    def add(where, kv, ik3, ik1, ip, ith):
        rows.append({'where': where, 'kv': kv, 'ik3_ka': ik3, 'ik1_ka': ik1, 'ip_ka': ip, 'ith_ka': ith, 'breaker_ka': lib.breaking_class(max(ik3, ik1 or 0.0))})
    for where, name, kv in (('Connection point', 'owf_poc', ctx['grid']['kv']), ('Onshore substation, grid side', 'owf_onshore_hv', ctx['grid']['kv']), ('Onshore converter, AC side', 'owf_onshore_1', o['export_kv'])):
        if name in row3:
            b = row3[name]
            add(where, kv, b['ikss_ka'], (row1.get(name) or {}).get('ikss_ka'), b.get('ip_ka'), b.get('ith_ka'))
    tb, kv = ctx['turbine'], o['array_kv']
    pole = max(o['circuits'], key=lambda c: c['mw'])
    section = max(pole['sections'], key=lambda s: s['mw'])
    turbines = tb['ik_pu'] * tb['sn_mva'] * section['n_turbines']
    # the converter through the transformer of this busbar, and the turbines of the other busbars of the pole
    others = tb['ik_pu'] * tb['sn_mva'] * (sum(s['n_turbines'] for s in pole['sections']) - section['n_turbines'])
    ik = (turbines + others + hvdc.FAULT_PU * o['hvdc']['converter_mw'] / 0.95) / (SQ3 * kv)
    aux = o['aux'] and o['aux']['trafo']
    earth = aux['earth_fault_ka'] * o['transformers_per_circuit'] if aux else None
    add('Converter platform, array busbar', kv, ik, earth, ik * math.sqrt(2) * 1.1, ik)
    used = [layout['cables'][r['cable']] for r in layout['cable_totals']]
    small, t = min(used, key=lambda c: c['area_mm2']), math.sqrt(owf_checks.FAULT_CLEARING_S)
    k = owf_checks.THERMAL_K
    cables = [{'cable': small['name'], 'fault_ka': ik, 'withstand_ka': k[small['material']] * small['area_mm2'] / 1000 / t}]
    if o['cables']['grid']:
        g, near = o['cables']['grid'], rows[0]
        cables.insert(0, {'cable': g['name'], 'fault_ka': near['ith_ka'] or near['ik3_ka'], 'withstand_ka': k[g['material']] * g['area_mm2'] / 1000 / t})
    none, weak = [r['where'] for r in rows if r['breaker_ka'] is None], [c['cable'] for c in cables if c['fault_ka'] > c['withstand_ka']]
    text = 'Breaking capacity: ' + ', '.join(f'{r["breaker_ka"]:g} kA at {r["kv"]:g} kV ({r["where"][0].lower() + r["where"][1:]})' for r in rows if r['breaker_ka']) + '.'
    if none:
        text += ' Above the standard breaker ratings: ' + ', '.join(none).lower() + '.'
    if weak:
        text += f' The conductor of {", ".join(weak)} does not withstand the fault for {owf_checks.FAULT_CLEARING_S:g} s.'
    text += (f' The grid of the wind farm is fed by converters only: {ik:.1f} kA, limited to about {hvdc.FAULT_PU:g} times their rated current, so its protection cannot rely on high fault currents. '
             'DC faults are cleared by the AC circuit breakers.')
    return {'status': 'fail' if none or weak else 'pass', 'text': text, 'rows': rows, 'cables': cables, 'duration_s': owf_checks.FAULT_CLEARING_S}


def dc_link(ctx, layout, o):
    """What the design loses when a pole, a cable or a converter fails, and the main data of the link."""
    h, own = o['hvdc'], ctx['hvdc']['max_loss_mw']
    lost, whole = max(c['mw'] for c in o['circuits']), max(s['mw'] for s in layout['stations'])
    ok = own is not None and lost <= own * 1.001
    text = (f'{h["links"]} x {h["link"]}, {h["converter_mw"] * h["poles"]:.0f} MW, {1000 * h["current_ka"]:.0f} A. One outage of a converter or a cable takes {lost:.0f} MW out of service'
            + (f'; the other pole goes on with {whole - lost:.0f} MW' if h['poles'] > 1 else '') + '.')
    if own is None:
        text += ' Ask the TSO for the largest loss of power its system permits after one outage, and enter it under "Export cables".'
    elif ok:
        text += f' That is within the permitted {own:g} MW.'
    text += ' A DC chopper on land takes up the power of the wind farm while the grid voltage is low.'
    return {'status': 'pass' if ok else 'review', 'text': text, 'largest_loss_mw': lost, 'limit_mw': own}


def availability(ctx, layout, o, say, stopped):
    """Hours without the devices of the links and what they cost in energy. The failure data are averages of published surveys."""
    say('Reliability: outages of the HVDC links', 'availability')
    eco, rows, lost = ctx['eco'], {}, 0.0
    for r in o['outages']['rows']:
        mw = sum(c['mw'] for c in o['circuits'] if c['oss'] == r['station'])
        rest = mw - max(c['mw'] for c in o['circuits'] if c['oss'] == r['station'])
        energy = r['hours'] / 8760.0 * eco.lost_energy(mw, rest)
        lost += energy
        x = rows.setdefault(r['key'], {'device': r['device'], 'count': 0.0, 'fr': r['rate'], 'mttr': r['days'], 'cdf': (mw - rest) / ctx['installed_mw'], 'fcu': 0.0, 'mwh': 0.0, 'source': r['source']})
        x['count'] += r['count']
        x['mwh'] += energy
        x['fcu'] += 100 * r['hours'] / 8760.0 * (mw - rest) / ctx['installed_mw']
    total, gross = sum(x['fcu'] for x in rows.values()), 8760 * eco.capacity_factor * ctx['installed_mw']
    devices = sorted(rows.values(), key=lambda x: -x['fcu'])
    text = (f'The HVDC links carry the full power {100 - total:.2f} % of the time; {100 * lost / gross:.2f} % of the yearly energy is lost by their outages. '
            f'Most of it comes from the {devices[0]["device"][0].lower() + devices[0]["device"][1:] if not devices[0]["device"].startswith("DC") else devices[0]["device"].split(",")[0]}. Failure data: published averages ({", ".join(dict.fromkeys(x["source"] for x in devices))}), '
            'without planned maintenance.')
    return {'status': 'pass', 'text': text, 'availability_pct': 100 - total, 'energy_pct': 100 - 100 * lost / gross, 'devices': devices}


def raise_converter(ctx, o, results):
    """A larger converter for what the capability studies found missing. True if changed."""
    short = max([0.0] + [-r[k] for r in results for k in ('margin_max_mvar', 'margin_min_mvar') if k in r])
    if short <= 0.05:
        return False
    h, need = o['hvdc'], max((abs(r['need']) for r in o['need']), default=0.0) / o['n_circuits']
    q = need + short / o['n_circuits'] + 2.0
    h['converter_mva'] = max(h['converter_mva'] + hvdc.CONVERTER_STEP, math.ceil(max(math.hypot(h['converter_mw'], q), q / hvdc.Q_LIMIT_PU) / hvdc.CONVERTER_STEP) * hvdc.CONVERTER_STEP)
    o['trafo_on'] = lib.transformer('converter', h['converter_mva'], ctx['grid']['kv'], o['export_kv'])
    return True


def voltage_events(ctx, layout, o, event, switched, engine):
    """Rapid voltage changes of an HVDC design: filter, and the loss of a pole, of a link and of the whole wind farm at full power."""
    n, mw = o['n_circuits'], o['circuits']
    if o['filter_mvar']:
        both, bay = o['filter_reactor_mvar'] > 0, ('owf_filter', 'owf_filter_reactor')
        event('filter', f'Switching the harmonic filter of {o["filter_mvar"]:g} Mvar' + (f' together with its shunt reactor of {o["filter_reactor_mvar"]:g} Mvar' if both else ', which has no shunt reactor'),
              'switching', lambda: switched(bay, True, 0.0))
        if both:
            event('filter_reactor', 'Loss of the shunt reactor of the filter while the filter stays in service', 'outage', lambda: switched(('owf_filter_reactor',), False, 0.0))
    big = max(range(n), key=lambda i: mw[i]['mw'])
    if n > 1:
        what = 'a pole of an HVDC link' if o['hvdc']['poles'] > 1 else 'an HVDC link'
        event('circuit', f'Trip of {what} at full power ({mw[big]["mw"]:.0f} MW)', 'outage', lambda: switched((f'owf_trafo_onshore_{big + 1}',), False, 1.0, lost=big))
    event('farm', f'Trip of {"the HVDC link" if n == 1 else "all HVDC links"} at full power ({ctx["installed_mw"]:g} MW)', 'outage',
          lambda: switched(tuple(f'owf_trafo_onshore_{i + 1}' for i in range(n)), False, 1.0, lost='all'))


