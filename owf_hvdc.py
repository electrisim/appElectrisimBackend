# -*- coding: utf-8 -*-
"""HVDC export for the offshore wind farm design: converter platform, DC cables, onshore converter.

The turbines are connected to the converter platform directly at the array voltage. One link per platform:

    320     symmetrical monopole, +-320 kV, two cables, up to 1400 MW (as Sofia, 1.4 GW)
    525     bipole with metallic return, +-525 kV, two cables and a return cable, up to 2000 MW (as the 2 GW programme of TenneT).
            Each pole is a link of its own here: after a failure of one the other goes on

A pole is a "circuit" of the design, so the strings, the transformers and the tables work as with AC. The converter at sea forms the
grid of the wind farm; the one on land holds the DC voltage and gives the reactive power at the connection point, so there are no
STATCOMs and no reactors for cable charging. The DC link separates the wind farm from the grid: the studies at the connection point
run on the onshore part, with the converter as the source.

Failure data: Ofgem / GHD 2016 (converters on land, from CIGRE surveys; converter transformers; submarine cables), CIGRE 2015 as quoted by
MacIver, University of Strathclyde 2015 (converter at sea), Ofgem / SKM 2012 (land cables). Losses: 0.9 to 1 % of a converter station
at full power (MacIver 2015, table 3.10), of which the transformer is modelled on its own. Costs are placeholders like all others.
"""
from __future__ import annotations

import functools
import math

import numpy as np

import cable_ampacity_iec60287 as amp
import owf_library as lib
import owf_sizing as sizing
from owf_network import Plant, build

SQ3 = math.sqrt(3.0)
LINKS = {
    320: {'name': '±320 kV symmetrical monopole', 'poles': 1, 'cables': 2, 'returns': 0, 'pole_kv': 640.0, 'loop': 2.0, 'ac_kv': 330.0, 'max_mw': 1400.0, 'insulation_mm': 16.0},
    525: {'name': '±525 kV bipole with metallic return', 'poles': 2, 'cables': 2, 'returns': 1, 'pole_kv': 525.0, 'loop': 1.0, 'ac_kv': 290.0, 'max_mw': 2000.0, 'insulation_mm': 26.0},
}
SECTIONS = {'copper': (800, 1000, 1200, 1400, 1600, 1800, 2000, 2500, 3000), 'aluminium': (1000, 1200, 1400, 1600, 1800, 2000, 2500, 3000)}
THETA_MAX = 70.0            # extruded DC cables
INSULATION_DROP_K = 15.0    # largest temperature difference across the insulation
IDLE_SHARE = 0.25           # of the converter losses at full power, at no load
REACTOR_PU = 0.10
Q_LIMIT_PU = 0.5            # reactive power of a converter over its rating
FAULT_PU = 1.1
CONVERTER_STEP = 10.0
# failures per year (cables: per km) and days to repair
RELIABILITY = {
    'converter_on': ('Converter station on land', 2.0, 13.8 / 24, 'Ofgem / GHD 2016'), 'converter_off': ('Converter platform', 0.5, 168.0 / 24, 'CIGRE 2015'),
    'transformer': ('Converter transformer', 0.004, 32.25, 'Ofgem / GHD 2016'), 'sea': ('DC submarine cables, per km', 0.00048, 65.0, 'Ofgem / GHD 2016'),
    'land': ('DC land cables, per km', 0.00088, 20.0, 'Ofgem / SKM 2012'),
}


# ------------------------------------------------------------------------------------------------- cables

def cable_name(dc_kv, material, area):
    return f"±{dc_kv:g} kV DC 1x{area:g} mm² {'Cu' if material == 'copper' else 'Al'}"


def _study(dc_kv, material, area):
    r20, dc = lib._conductor(material, area)
    d_cs = dc + 4.0
    di = d_cs + 2 * LINKS[dc_kv]['insulation_mm']
    d_is = di + 3.0
    d_wb = d_is + 1.6
    t = round(0.03 * d_wb + 0.8, 1)
    d_sheath = d_wb + 2 * t
    d_pe = d_sheath + 6.0
    return {'theta_max': THETA_MAX, 'dc': True, 'delta_theta_ins_max': INSULATION_DROP_K}, {
        'name': cable_name(dc_kv, material, area), 'cores': 1, 'conductor': {'material': material, 'R0': r20 / 1000.0, 'd_mm': dc},
        'layers': [
            {'name': 'conductor screen', 'd_out': d_cs, 'rho': 2.5}, {'name': 'XLPE insulation', 'd_out': di, 'rho': 3.5, 'insulation': True},
            {'name': 'insulation screen', 'd_out': d_is, 'rho': 2.5}, {'name': 'water blocking tape', 'd_out': d_wb, 'rho': 12.0},
            {'type': 'tube_sheath', 'name': 'lead sheath', 'material': 'lead', 't': t, 'd_out': d_sheath}, {'name': 'PE sheath', 'd_out': d_pe, 'rho': 2.5}]}, d_pe


@functools.lru_cache(maxsize=2048)
def dc_cable(dc_kv, material, area, env, where='sea', links=1):
    """One pole cable, rated for continuous full load next to the other pole: at sea both in one trench and touching, at the landfall in a
    duct each, on land 0.4 m apart. env: see owf_library.env_key."""
    e = dict(env)
    study, cable, d_pe = _study(dc_kv, material, area)
    outer = d_pe
    if where != 'land':
        n = int(0.95 * math.pi * (d_pe + 6.0) / 5.0)
        outer = d_pe + 19.0
        cable['layers'] += [{'name': 'bedding', 'd_out': d_pe + 1.0, 'rho': 6.0},
                            {'type': 'armour_wires', 'name': 'steel wire armour', 'material': 'steel', 'n': n, 'd_wire': 5.0, 'd_out': d_pe + 11.0},
                            {'name': 'PP yarn serving', 'd_out': outer, 'rho': 6.0}]
    study['cable'] = cable
    if where == 'landfall':
        inner, rho, ambient, depth = 1.45 * outer, e['landfall_rho'], e['landfall_temp_c'], e['landfall_depth_m']
        study['installation'] = {'type': 'ducts', 'formation': 'single', 'depth_mm': depth * 1000.0, 'rho_soil': rho, 'theta_ambient': ambient,
                                 'U': 1.87, 'V': 0.312, 'Y': 0.0037, 'rho_duct': 3.5, 'duct_inner_mm': inner, 'duct_outer_mm': 1.2 * inner, 'duct_filling': 'filled', 'rho_fill': rho}
        near = [e['landfall_spacing_m'] * k for k in lib._neighbours(2 * links)]
    else:
        sea = where == 'sea'
        rho, ambient, depth = (e['sea_rho'], e['sea_temp_c'], e['sea_depth_m']) if sea else (e['land_rho'], e['land_temp_c'], e['land_depth_m'])
        study['installation'] = {'type': 'buried', 'formation': 'bipole', 'spacing_mm': outer if sea else 400.0, 'depth_mm': depth * 1000.0, 'rho_soil': rho, 'theta_ambient': ambient}
        near = [] if sea else [e['land_circuit_spacing_m'] * k + d for k in lib._neighbours(links) for d in (-0.2, 0.2)]
    result = amp.rate_cable(study)
    hot = max(result['cables'], key=lambda c: c['theta_conductor'])
    amps, r = result['current_A'], hot['R_ac']
    if near:                        # the losses of the others through the soil, as in owf_library._with_neighbours
        mutual = rho / (2 * math.pi) * sum(math.log(math.hypot(x, 2 * depth) / abs(x)) for x in near)
        rise = hot['theta_conductor'] - ambient
        amps = math.sqrt(rise / (rise / amps ** 2 + r * mutual))
    i = math.floor(amps) / 1000.0
    return {'name': cable_name(dc_kv, material, area), 'kind': 'dc', 'kv': dc_kv, 'material': material, 'area_mm2': area, 'where': where, 'steady_i_ka': i, 'max_i_ka': i,
            'loss_factor': 1.0, 'reactive_share': 0.0, 'r_ohm_per_km': r * 1000.0, 'x_ohm_per_km': 0.0, 'c_nf_per_km': 0.0, 'g_us_per_km': 0.0,
            'r0_ohm_per_km': r * 1000.0, 'x0_ohm_per_km': 0.0, 'c0_nf_per_km': 0.0, 'depth_m': depth, 'rho': rho, 'ambient_c': ambient, 'theta_c': hot['theta_conductor'],
            'type': 'cs', 'endtemp_degree': 160}


def cable_cost(costs, cable):
    """k EUR per km of one cable, at sea and at the landfall without the laying of the bundle."""
    metal = 'cu' if cable['material'] == 'copper' else 'al'
    place = 'land' if cable['where'] == 'land' else 'sea'
    return costs[f'dc_{place}_base_{cable["kv"]:g}'] + costs[f'dc_{place}_per_mm2_{metal}'] * cable['area_mm2']


def _set_cost(costs, link, cable):
    """All cables of a link, k EUR per km with the laying in one trench."""
    n = link['cables'] + link['returns'] * costs['dc_return_factor']
    return n * cable_cost(costs, cable) + costs['land_install' if cable['where'] == 'land' else 'sea_install']


# ------------------------------------------------------------------------------------------------- options

def platforms_needed(ctx, dc_kv):
    """Every turbine is connected to one platform, so each takes a whole number of them."""
    return max(1, math.ceil(len(ctx['turbines']) / max(1, math.floor(limit_mw(ctx, dc_kv) / ctx['turbine']['p_mw'] + 1e-6))))


def limit_mw(ctx, dc_kv):
    """Most power of one link: its technical limit, the user's one, and the largest permitted loss of power after one outage."""
    link, own = LINKS[dc_kv], ctx['hvdc']
    return min([link['max_mw']] + ([own['max_link_mw']] if own['max_link_mw'] else []) + ([own['max_loss_mw'] * link['poles']] if own['max_loss_mw'] else []))


def options(ctx, layouts):
    """All HVDC options, cheapest first, with the same keys as owf_sizing.options()."""
    out, rejected = [], {}
    for layout in layouts:
        for dc_kv in ctx['hvdc']['voltages']:
            link, top, station = LINKS[dc_kv], limit_mw(ctx, dc_kv), max(s['mw'] for s in layout['stations'])
            if len(layout['stations']) != platforms_needed(ctx, dc_kv) and not ctx.get('hvdc_given') and not ctx['fixed']:
                continue                    # laid out for the other voltage, which needs another number of platforms
            if station > top * 1.001:
                rejected[f'±{dc_kv} kV HVDC: a platform would have {station:.0f} MW, more than the {top:.0f} MW of one link'] = 1
                continue
            fewest = max(1, math.ceil(station / link['poles'] / 0.95 / sizing.MAX_TRAFO_MVA))
            for k in (fewest, fewest + 1):
                splits = [sizing.split_strings(layout, s['id'], link['poles'], k) for s in layout['stations']]
                if any(s is None for s in splits):
                    rejected[f'±{dc_kv} kV HVDC: fewer strings than transformer busbars'] = 1
                    continue
                amps = max(sum(sec['mw'] for sec in pole) for s in splits for pole in s) / link['pole_kv'] * 1.01
                pools = {place: _fitting(ctx, link, dc_kv, place, km, metals, amps, len(layout['stations'])) for place, km, metals in _places(ctx, layout)}
                pick = next(iter(sizing.cheapest_sets({p: [c for _, c in rows] for p, rows in pools.items()}, ctx['export_sections'],
                                                      {p: (lambda c, price={id(c): x for x, c in rows}: price[id(c)]) for p, rows in pools.items()})), None)
                if pick is None:
                    rejected[f'±{dc_kv} kV HVDC: no cable carries {1000 * amps:.0f} A'] = 1
                    continue
                out.append(_option(ctx, layout, dc_kv, k, splits, pick))
    out.sort(key=lambda o: o['lcc'])
    return out, rejected


def _places(ctx, layout):
    rows = [('sea', max(s['sea_km'] for s in layout['stations']), ctx['sea_materials'])]
    if ctx['has_landfall']:
        rows.append(('landfall', ctx['landfall_km'], ctx['landfall_materials']))
    if ctx['land_km'] > 0:
        rows.append(('land', ctx['land_km'], ctx['land_materials']))
    return rows


def _fitting(ctx, link, dc_kv, place, km, metals, amps, links):
    """[(lifetime cost, cable)] of the cables that carry the current at one place."""
    eco, env = ctx['eco'], lib.env_key(ctx['env'])
    square = float((eco.output ** 2 * eco.weight).sum())
    pool = [dc_cable(dc_kv, m, a, env, place, links) for m in metals for a in SECTIONS[m]]
    fits = [c for c in pool if c['max_i_ka'] * ctx['loading_limit'] >= amps]
    return [(km * _set_cost(ctx['costs'], link, c) * (1 + eco.opex * eco.pv) + eco.value(8760 * square * link['poles'] * link['loop'] * amps ** 2 * c['r_ohm_per_km'] * km), c) for c in fits]


def _cheapest(*args):
    return min(_fitting(*args), key=lambda r: r[0], default=(0, None))[1]


def converter_losses(ctx, mw, output):
    """MW of one converter of `mw` at the output (per unit), without its transformer."""
    return ctx['hvdc']['loss_pct'] / 100.0 * mw * (IDLE_SHARE + (1 - IDLE_SHARE) * np.asarray(output) ** 2)


def _option(ctx, layout, dc_kv, k, splits, cables, fixed=None):
    link, grid, eco, stations = LINKS[dc_kv], ctx['grid'], ctx['eco'], layout['stations']
    levels = sizing.POWER_LEVELS
    sea_km, fall_km = {s['id']: s['sea_km'] for s in stations}, ctx['landfall_km'] if ctx['has_landfall'] else 0.0
    circuits = [{'oss': i, 'link': i + 1, 'pole': p + 1, 'sea_km': sea_km[s['id']], 'landfall_km': fall_km, 'land_km': ctx['land_km'], 'mw': sum(x['mw'] for x in pole), 'sections': pole}
                for i, s in enumerate(stations) for p, pole in enumerate(splits[i])]
    worst, n = max(c['mw'] for c in circuits), len(circuits)
    amps = worst / link['pole_kv'] * 1.01
    # the converter on land: what the P-Q requirement asks for; size_converter() finds it with load flows
    mva = fixed['converter_mva'] if fixed else lib.standard_mva(worst * sizing.corner_factor(ctx['requirement']) * 1.05)
    on = lib.transformer('converter', fixed['trafo_on_mva'] if fixed else mva, grid['kv'], link['ac_kv'])
    section = max(x['mw'] for c in circuits for x in c['sections'])
    off = lib.transformer('offshore', fixed['trafo_off_mva'] if fixed else lib.standard_mva(section / 0.95), link['ac_kv'], layout['kv'])
    loss = {'array': layout['totals']['losses_mw'] * levels ** 2, 'converters': sum(2 * converter_losses(ctx, c['mw'], levels) for c in circuits)}
    heat = np.array([lib.resistance_factor(min(1.0, p), 15.0, THETA_MAX) for p in levels])
    loss['export'] = sum(link['loop'] * (c['mw'] * levels / link['pole_kv']) ** 2 * sum(cables[p]['r_ohm_per_km'] * c[f'{p}_km'] for p in cables) for c in circuits) * heat
    trafo = lambda t, units, mw: units * (t['pfe_kw'] / 1000.0 + t['vkr_percent'] / 100.0 * t['sn_mva'] * (levels * mw / 0.98 / t['sn_mva']) ** 2)
    pn = ctx['installed_mw']
    loss['transformers'] = trafo(off, n * k, pn / (n * k)) + trafo(on, n, pn / n)
    loss['turbine_transformers'] = trafo(ctx['trafo_wt'], len(ctx['turbines']), ctx['turbine']['p_mw'])
    grid_cable, n_grid, ens_grid = sizing._grid_cables(ctx, fixed) if ctx['grid_km'] > 0.05 else (None, 0, 0.0)
    if grid_cable:
        loss['grid'] = n_grid * 3 * (pn / 0.95 / n_grid / (SQ3 * grid['kv'])) ** 2 * grid_cable['r_ohm_per_km'] * ctx['grid_km'] * levels ** 2
    o = {'hvdc': {'dc_kv': dc_kv, 'link': link['name'], 'links': len(stations), 'poles': link['poles'], 'cables': link['cables'], 'returns': link['returns'], 'pole_kv': link['pole_kv'],
                  'loop': link['loop'], 'converter_mva': mva, 'converter_mw': worst, 'current_ka': worst / link['pole_kv'], 'loss_pct': ctx['hvdc']['loss_pct']},
         'layout': layout['index'], 'array_kv': layout['kv'], 'stations': len(stations), 'export_kv': link['ac_kv'], 'direct': False, 'circuits_per_station': link['poles'], 'n_circuits': n,
         'transformers_per_circuit': k, 'circuits': circuits, 'cables': {'sea': cables['sea'], 'landfall': cables.get('landfall'), 'land': cables.get('land'), 'grid': grid_cable}, 'n_grid': n_grid,
         'trafo_off': off, 'trafo_on': on, 'reactor_off_mvar': 0.0, 'reactor_on_mvar': 0.0, 'statcom_mvar': 0.0, 'q_share': 0.0, 'interlink': None, 'aux': None, 'spare': False,
         'loading_pct': 100 * amps / 1.01 / min(c['max_i_ka'] for c in cables.values()), 'charging_mvar': 0.0, 'circuit_capacity_mw': worst,
         'filter_mvar': fixed['filter_mvar'] if fixed else 0.0, 'filter_reactor_mvar': fixed['filter_reactor_mvar'] if fixed else 0.0}
    if ctx['aux']['mode'] != 'none':
        o['aux'] = {'load_mw': ctx['aux']['load_mw'], 'trafo': lib.earthing_transformer(layout['kv'], ctx['aux']['load_mw'], ctx['aux']['earth_fault_ka'])}
        loss['auxiliary'] = len(stations) * ctx['aux']['load_mw'] * np.ones(5)
    o['outages'] = outages(ctx, o)
    # after an outage of a pole the other one carries its rating
    ens = ens_grid
    for i, s in enumerate(stations):
        poles = [c['mw'] for c in circuits if c['oss'] == i]
        for r in o['outages']['rows']:
            if r['station'] == i:
                ens += r['hours'] / 8760.0 * eco.lost_energy(s['mw'], sum(poles) - max(poles))
    o['ens_mwh'] = ens
    o['loss_mw'] = {key: [float(x) for x in np.broadcast_to(v, 5)] for key, v in loss.items()}
    o['loss_mwh'] = {key: eco.energy(levels, np.broadcast_to(v, 5)) for key, v in loss.items()}
    price(ctx, layout, o)
    return o


def outages(ctx, o):
    """Hours per year without a pole, for each device: the rows of the reliability table."""
    rows = []
    for i in range(o['stations']):
        c = next(x for x in o['circuits'] if x['oss'] == i)
        n = o['hvdc']['poles']
        for key, count in (('converter_on', n), ('converter_off', n), ('transformer', n * (1 + o['transformers_per_circuit'])), ('sea', n * (c['sea_km'] + c['landfall_km'])), ('land', n * c['land_km'])):
            name, rate, days, source = RELIABILITY[key]
            if count:
                rows.append({'key': key, 'device': name, 'station': i, 'count': count, 'rate': rate, 'days': days, 'source': source, 'hours': count * rate * days * 24})
    return {'rows': rows, 'pole_hours': sum(r['hours'] for r in rows) / max(1, o['n_circuits'])}


def price(ctx, layout, o):
    """Investment by group and lifetime cost, k EUR; the keys of owf_sizing.price_option()."""
    costs, eco, grid, h = ctx['costs'], ctx['eco'], ctx['grid'], o['hvdc']
    link, n, nk, cable = LINKS[h['dc_kv']], o['n_circuits'], o['n_circuits'] * o['transformers_per_circuit'], o['cables']
    first = [c for c in o['circuits'] if c['pole'] == 1]                                # one per link: the cables lie together
    trafo = lambda t: costs['trafo_fixed'] + costs['trafo_per_mva'] * t['sn_mva']
    capex = {'array_cables': sum(r['length_km'] * lib.cable_cost(costs, layout['cables'][r['cable']]) for r in layout['cable_totals']),
             'submarine_cables': sum(c['sea_km'] for c in first) * _set_cost(costs, link, cable['sea'])}
    if cable['landfall']:
        capex['landfall'] = sum(c['landfall_km'] for c in first) * _set_cost(costs, link, cable['landfall']) + len(first) * (link['cables'] + link['returns']) * costs['landfall_per_circuit']
    if cable['land']:
        capex['land_cables'] = sum(c['land_km'] for c in first) * _set_cost(costs, link, cable['land'])
    if cable['grid']:
        capex['grid_line' if lib.is_overhead(cable['grid']) else 'grid_cables'] = o['n_grid'] * ctx['grid_km'] * lib.cable_cost(costs, cable['grid'])
    mw = [c['mw'] for c in o['circuits']]
    capex['converters_offshore'] = costs['dc_converter_off_per_mw'] * sum(mw)
    capex['converters_onshore'] = costs['dc_converter_on_per_mw'] * n * h['converter_mva']
    capex['offshore_transformers'] = nk * trafo(o['trafo_off']) * costs['offshore_factor']
    capex['onshore_transformers'] = n * trafo(o['trafo_on'])
    if o['aux']:
        capex['auxiliary_transformers'] = nk * costs['aux_trafo'] * costs['offshore_factor']
    if o['filter_mvar']:
        capex['harmonic_filter'] = costs['filter_fixed'] + costs['filter_per_mvar'] * o['filter_mvar']
    if o['filter_reactor_mvar']:
        capex['filter_reactor'] = costs['reactor_fixed'] + costs['reactor_per_mvar'] * o['filter_reactor_mvar']
    ids = {s['id'] for s in layout['stations']}
    bays_a = sum(1 for s in layout['sections'] if not s['normally_open'] and s['to'] in ids) + nk * (2 if o['aux'] else 1)
    bays_g = n + 2 * o['n_grid'] + (1 if o['filter_mvar'] else 0) + (1 if o['filter_reactor_mvar'] else 0)
    o['bays'] = {'export': nk, 'grid': bays_g, 'array': bays_a}        # export: between the platform transformers and the converter
    twice = lambda place: costs['double_busbar_factor'] if ctx['busbars'][place] == 'double' else 1.0
    capex['switchgear'] = nk * lib.bay_cost(costs, o['export_kv']) + bays_g * lib.bay_cost(costs, grid['kv']) * twice('onshore') + bays_a * lib.bay_cost(costs, o['array_kv']) * twice('offshore')
    capex['offshore_platforms'] = sum(costs['dc_platform_fixed'] + costs['dc_platform_per_mw'] * s['mw'] for s in layout['stations'])
    capex['onshore_substation'] = costs['onshore_station_fixed'] + costs['onshore_station_per_mw'] * ctx['installed_mw']
    o['capex'], o['capex_total'] = capex, sum(capex.values())
    o['loss_mwh']['compensation'] = 8760.0 * sizing.REACTOR_LOSS * o['filter_reactor_mvar']
    o['loss_mwh_total'] = sum(o['loss_mwh'].values())
    o['pv_losses'], o['pv_ens'] = eco.value(o['loss_mwh_total']), eco.value(o['ens_mwh'])
    o['pv_opex'] = o['capex_total'] * eco.opex * eco.pv
    o['lcc'] = o['capex_total'] + o['pv_losses'] + o['pv_ens'] + o['pv_opex']


def fixed_option(ctx, layout, fixed):
    """The option of a given HVDC design, with its equipment as it is."""
    link = LINKS[fixed['dc_kv']]
    splits = [sizing.split_strings(layout, s['id'], link['poles'], fixed['transformers_per_circuit']) for s in layout['stations']]
    if any(s is None for s in splits):
        raise sizing.DesignError('There are fewer array cable strings than transformer busbars on a platform. Choose fewer transformers.')
    env = lib.env_key(ctx['env'])
    cables = {}
    for place, _km, _metals in _places(ctx, layout):
        material, area = fixed[place]
        if area not in SECTIONS[material]:
            raise sizing.DesignError(f'There is no DC cable with {area} mm² {material}.')
        cables[place] = dc_cable(fixed['dc_kv'], material, area, env, place, len(layout['stations']))
    return _option(ctx, layout, fixed['dc_kv'], fixed['transformers_per_circuit'], splits, cables, fixed)


# ------------------------------------------------------------------------------------------------- network

def converter_curve(mva, mw):
    """P-Q capability of the converter on land: its rating, and at most Q_LIMIT_PU of it as reactive power."""
    rows = []
    for x in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        q = min(Q_LIMIT_PU * mva, math.sqrt(max(0.0, mva ** 2 - (x * mw) ** 2)))
        rows.append({'p_mw': round(x * mw, 4), 'q_min_mvar': -round(q, 4), 'q_max_mvar': round(q, 4)})
    return rows


def delivered_mw(ctx, o):
    """Power of the largest pole at the AC side of the converter on land, at full output."""
    losses = sum(o['loss_mw'][k][-1] for k in ('array', 'converters', 'export', 'turbine_transformers')) + (o['loss_mw'].get('auxiliary') or [0.0])[-1]
    return o['hvdc']['converter_mw'] * (1 - losses / ctx['installed_mw'])


def to_design(ctx, layout, o):
    """The dictionary for owf_network.build(). 'converter' stands for the turbines in the equivalent network at the connection point."""
    h, mw = o['hvdc'], delivered_mw(ctx, o)
    s, base = h['converter_mva'], o['export_kv'] ** 2 / o['hvdc']['converter_mva']
    loss = h['loss_pct'] / 100.0
    return {'frequency': ctx['frequency'], 'aux': o['aux'], 'interlink': None, 'busbars': ctx['busbars'], 'grid': ctx['grid'], 'grid_km': ctx['grid_km'],
            'turbine': {**ctx['turbine'], 'wind': ctx['weather'], 'q_curve': sizing.plant_q_curve(ctx['turbine']), 'q_curve_full': ctx['turbine']['q_curve']}, 'turbines': ctx['turbines'], 'trafo_wt': ctx['trafo_wt'], 'layout': layout, 'q_share': 1.0,
            'hvdc': {**h, 'r_ohm': (1 - IDLE_SHARE) * loss * h['converter_mw'] / s * (s / h['converter_mw']) ** 2 * base, 'x_ohm': REACTOR_PU * base, 'idle_mw': IDLE_SHARE * loss * h['converter_mw']},
            'converter': {'p_mw': mw, 'sn_mva': s, 'lv_kv': o['export_kv'], 'ik_pu': FAULT_PU, 'wind': ctx['weather'], 'q_curve': converter_curve(s, mw)},
            **{k: o[k] for k in ('array_kv', 'export_kv', 'direct', 'circuits', 'cables', 'n_grid', 'trafo_off', 'trafo_on', 'reactor_off_mvar', 'reactor_on_mvar', 'statcom_mvar', 'filter_mvar', 'filter_reactor_mvar')}}


def as_mmc(design, elements):
    """The equivalent network with the converters on land as MMC voltage source converters, for the harmonic study. Their active power does not
    matter there. The study wants a generator as well: one of 1 MVA stays, which harmonic_parameters() makes silent."""
    mva, kv, out = design['hvdc']['converter_mva'], design['export_kv'], {}
    x = REACTOR_PU * kv ** 2 / mva
    for k, e in elements.items():
        if e['typ'].startswith('Wind Turbine'):
            out[f'{k}00'] = {**e, 'name': f'{e["name"]}_p', 'id': f'{e["id"]}_p', 'userFriendlyName': 'Active power', 'p_mw': '1', 'sn_mva': '1', 'max_p_mw': '1', 'reactive_capability_curve': 'false'}
            e = {'typ': 'SSC0', 'name': e['name'], 'id': e['id'], 'userFriendlyName': e['userFriendlyName'], 'bus': e['bus'], 'r_ohm': f'{x / 30:.6g}', 'x_ohm': f'{x:.6g}', 'set_vm_pu': '1',
                 'vm_internal_pu': '1', 'va_internal_degree': '0', 'controllable': 'true', 'q_max_mvar': f'{mva:g}', 'q_min_mvar': f'{-mva:g}', 'in_service': 'true'}
        out[k] = e
    return out


def harmonic_parameters():
    return {'wtg_model': 'ideal', 'wtg_spectrum': '\n'.join(f'{h};0.0001' for h in range(2, 51))}


class HvdcPlant(Plant):
    """The full network with converters and DC cables. The reactive power of the converters on land is an injection, as that of STATCOMs."""

    def __init__(self, design):
        super().__init__(design, full=True)

    def _runpp(self):
        """The start from a DC load flow does not work with converters; a flat start does."""
        kw = dict(calculate_voltage_angles=False, trafo_model='pi', max_iteration=30)
        if self.solved:
            try:
                self.pp.runpp(self.net, init='results', **kw)
                return
            except self.pp.LoadflowNotConverged:
                self.solved = False
        self.pp.runpp(self.net, init='flat', **kw)
        self.solved = True

    def loading(self):
        out = super().loading()
        rows = self.net.res_line_dc.loading_percent
        for i, name in self.net.line_dc.name.items():
            piece = name.split('_')[1]
            for k in ('export', piece):
                out[k] = max(out[k], float(rows.at[i]))
        s = np.hypot(self.net.res_vsc.p_mw, self.net.res_vsc.q_mvar)
        on = [n.startswith('owf_vsc_onshore') for n in self.net.vsc.name]
        q = float(self.net.sgen.q_mvar.loc[self.statcoms].abs().max())
        out['converter'] = 100 * float(np.hypot(s[on].max(), q)) / self.design['hvdc']['converter_mva'] if any(on) else 0.0
        return out

    def losses(self):
        out = super().losses()
        net = self.net
        for i, name in net.line_dc.name.items():
            key = name.split('_')[1]
            out[key] = out.get(key, 0.0) + float(net.res_line_dc.pl_mw.at[i])
        for i, name in net.vsc.name.items():
            key = 'converter_on' if 'onshore' in name else 'converter_off'
            out[key] = out.get(key, 0.0) + float(net.res_vsc.p_mw.at[i] + net.res_vsc.p_dc_mw.at[i])
        return out

    def line_currents(self):
        out, net = super().line_currents(), self.net
        out.update({name: (float(net.res_line_dc.i_ka.at[i]), float(net.res_line_dc.loading_percent.at[i])) for i, name in net.line_dc.name.items()})
        return out

    def along_export(self, circuit):
        """The current is the same along the whole cable: there is no charging current."""
        net, at, points, pieces = self.net, 0.0, [], []
        names = {n: i for i, n in net.line_dc.name.items()}
        for kind in ('land', 'landfall', 'sea'):
            i = names.get(f'owf_{kind}_{circuit + 1}')
            if i is None:
                continue
            km, amps = float(net.line_dc.length_km.at[i]), float(net.res_line_dc.i_ka.at[i])
            points += [(at, amps), (at + km, amps)]
            at += km
            pieces.append((kind, km, float(net.line_dc.max_i_ka.at[i])))
        return points, pieces


def size_converter(ctx, layout, o, cancelled=lambda: False):
    """Rating of the converter on land and of its transformer for the P-Q and U-Q requirement. Changes the option."""
    n, mw = o['n_circuits'], delivered_mw(ctx, o)
    for _ in range(3):
        if cancelled():
            return None
        plant, top, rows = Plant(to_design(ctx, layout, o)), 0.0, []
        for p, u, lo, hi in ctx['requirement']:
            for side, target in ((1, hi), (-1, lo)):
                try:
                    need, r = plant.statcom_need(target * ctx['installed_mw'], max(p, 0.01), u, 0.0, 1.0)
                except ValueError:
                    continue
                s = math.hypot(mw * p, need / n)
                rows.append({'p': p, 'u': u, 'side': side, 'q_req': target * ctx['installed_mw'], 'need': need, 'mva': s})
                top = max(top, s, abs(need) / n / Q_LIMIT_PU)
        if not rows:
            raise sizing.DesignError('The load flow has no solution at a corner of the reactive power requirement. Check the short-circuit power and the voltages of the requirement.')
        mva = math.ceil(max(top, mw) * ctx['statcom_margin'] / CONVERTER_STEP - 1e-6) * CONVERTER_STEP
        changed = abs(mva - o['hvdc']['converter_mva']) > 0.5
        o['hvdc']['converter_mva'], o['need'] = mva, rows
        o['trafo_on'] = lib.transformer('converter', mva, ctx['grid']['kv'], o['export_kv'])
        if not changed:
            break
    price(ctx, layout, o)
    return o


# ------------------------------------------------------------------------------------------------- tables

def count(ctx, stations):
    """The links the power of the wind farm needs, for the voltages that need this number of platforms."""
    out, env = [], lib.env_key(ctx['env'])
    for dc_kv in ctx['hvdc']['voltages']:
        if platforms_needed(ctx, dc_kv) != len(stations):
            continue
        link, mw = LINKS[dc_kv], ctx['installed_mw'] / len(stations)
        amps = mw / link['poles'] / link['pole_kv']
        layout = {'stations': stations}
        places = []
        for place, km, metals in _places(ctx, layout):
            for metal in metals:
                c = _cheapest(ctx, link, dc_kv, place, km, [metal], amps, len(stations))
                places.append({'place': place, 'km': km, 'material': metal, 'cable': c and c['name'], 'rating_a': c and 1000 * c['max_i_ka'], 'loading_pct': c and 100 * amps / c['max_i_ka']})
        out.append({'dc_kv': dc_kv, 'link': link['name'], 'links': len(stations), 'link_mw': mw, 'limit_mw': limit_mw(ctx, dc_kv), 'cables': link['cables'], 'returns': link['returns'], 'current_a': 1000 * amps,
                    'outage_mw': mw / link['poles'], 'places': places, 'text': f'±{dc_kv} kV HVDC: {len(stations)} link(s) of {mw:.0f} MW, {link["cables"]} DC cables' + (' and a return cable' if link['returns'] else '') + ' each'})
    return out


def conductors(ctx, layout, o):
    """Copper against aluminium for every DC cable, as in owf_sizing.conductors()."""
    h, eco, out = o['hvdc'], ctx['eco'], []
    link, amps, square = LINKS[h['dc_kv']], h['current_ka'] * 1.01, float((eco.output ** 2 * eco.weight).sum())
    names = {'sea': 'Submarine cable', 'landfall': 'Landfall cable', 'land': 'Land cable'}
    for place, km, metals in _places(ctx, layout):
        rows = []
        for metal in metals:
            c = _cheapest(ctx, link, h['dc_kv'], place, km, [metal], amps, h['links'])
            if c:
                cost = km * _set_cost(ctx['costs'], link, c) * (1 + eco.opex * eco.pv) + eco.value(8760 * square * link['poles'] * link['loop'] * amps ** 2 * c['r_ohm_per_km'] * km)
                rows.append({'material': metal, 'cable': c['name'], 'cost': h['links'] * cost})
        if len(rows) > 1:
            low = min(r['cost'] for r in rows)
            out.append({'key': place, 'name': names[place], 'rows': [{**r, 'cost': r['cost'] - low, 'chosen': r['cost'] == low} for r in sorted(rows, key=lambda r: r['cost'])]})
    return out


def quantities(ctx, layout, o):
    h, c, n, kv_g = o['hvdc'], o['cables'], o['n_circuits'], ctx['grid']['kv']
    first = [x for x in o['circuits'] if x['pole'] == 1]
    km = lambda key: sum(x[f'{key}_km'] for x in first)
    rows = [['Converter platform', 'Platform with converter station', o['stations'], 'pcs'],
            ['Converter platform', f"Converter {h['converter_mw']:.0f} MW, {h['link']}", n, 'pcs'],
            ['Converter platform', f"Converter transformer {o['trafo_off']['sn_mva']:g} MVA {o['export_kv']:g}/{o['array_kv']:g} kV", n * o['transformers_per_circuit'], 'pcs']]
    if o['aux']:
        t = o['aux']['trafo']
        rows.append(['Converter platform', f"Earthing and auxiliary transformer {t['sn_mva']:g} MVA {t['vn_hv_kv']:g}/{t['vn_lv_kv']:g} kV, {t['connection']}", n * o['transformers_per_circuit'], 'pcs'])
    rows.append(['Converter platform', f"GIS bay {o['array_kv']:g} kV", o['bays']['array'], 'pcs'])
    for key, name in (('sea', 'Submarine cable'), ('landfall', 'Landfall cable'), ('land', 'Land cable')):
        if c[key]:
            rows.append(['Export cables', f'{name} {c[key]["name"]}' + (' in drilled ducts' if key == 'landfall' else ''), round(h['cables'] * km(key), 2), 'km'])
            if h['returns']:
                rows.append(['Export cables', f'{name}, metallic return', round(h['returns'] * km(key), 2), 'km'])
    rows += [['Onshore substation', f"Converter {h['converter_mva']:g} MVA, {h['link']}, with DC chopper", n, 'pcs'],
             ['Onshore substation', f"Converter transformer {o['trafo_on']['sn_mva']:g} MVA {kv_g:g}/{o['export_kv']:g} kV", n, 'pcs']]
    if o['filter_mvar']:
        rows.append(['Onshore substation', f"Harmonic filter {o['filter_mvar']:g} Mvar {kv_g:g} kV", 1, 'pcs'])
    if o['filter_reactor_mvar']:
        rows.append(['Onshore substation', f"Shunt reactor of the harmonic filter {o['filter_reactor_mvar']:g} Mvar {kv_g:g} kV", 1, 'pcs'])
    rows += [['Switchgear', f"Bay {o['export_kv']:g} kV (platform transformers, converter side)", o['bays']['export'], 'pcs'], ['Switchgear', f'Bay {kv_g:g} kV', o['bays']['grid'], 'pcs']]
    if c['grid']:
        rows.append(['Grid connection', f"{'Circuit of the' if lib.is_overhead(c['grid']) else 'Land cable circuit'} {c['grid']['name']}", round(o['n_grid'] * ctx['grid_km'], 2), 'km'])
    return rows


def assumptions(ctx, o):
    h = o['hvdc']
    return [
        'Unit costs are planning values at the price level of 2025, set from public sources. Those of converters and converter platforms doubled in recent years: the values lie between the audited costs of Dogger Bank A and the present '
        'contracts for 2 GW links. They rank the options and give the order of the investment; replace them with quotations before using the amounts.',
        f'HVDC: {h["link"]}. The turbines are connected to the converter platform at {o["array_kv"]:g} kV, without a separate offshore substation.',
        f'DC cables: IEC 60287, continuous full load, at most {THETA_MAX:g} °C at the conductor and {INSULATION_DROP_K:g} K across the insulation, typical dimensions for extruded cables. The two poles lie in one trench at sea and 0.4 m apart on land.',
        f'Converters: {h["loss_pct"]:g} % losses at full power without the transformer, {100 * IDLE_SHARE:.0f} % of them at no load; reactive power up to {100 * Q_LIMIT_PU:.0f} % of the rating; fault current {FAULT_PU:g} times the rated one. '
        'They are generic: replace them with the data of the manufacturer.',
        'The studies at the connection point (P-Q, U-Q, harmonics, fault ride-through, rapid voltage change) are made for the onshore part, because the DC link separates the wind farm from the grid.',
        'Failure data: Ofgem / GHD 2016 (converter on land, converter transformers, submarine cables), CIGRE 2015 (converter platform), Ofgem / SKM 2012 (land cables). '
        + ('After a failure of one pole the other one goes on through the metallic return.' if h['poles'] > 1 else 'A failure of the link takes its whole power out of service.'),
        'Not covered: DC faults and overvoltages, control interaction, the start of the offshore grid, protection settings, and the grid behind the connection point.',
    ] + ([f'Every array busbar has an earthing and auxiliary transformer (zigzag winding with neutral, {o["aux"]["trafo"]["earth_fault_ka"]:g} kA earth-fault current).'] if o['aux'] else [])


CURVE_KM = (25.0, 75.0, 125.0, 175.0, 225.0, 275.0)


def comparison(ctx, layouts, ac, dc):
    """AC against HVDC: the parts of the lifetime cost, and how the cost of both grows with the length at sea (first estimate of the
    options, before the load flows). Returns {'rows', 'curve', 'break_even_km', 'text'}."""
    row = lambda o, tech, name: {'technology': tech, 'name': name, **{k: o[k] for k in ('capex_total', 'pv_losses', 'pv_ens', 'pv_opex', 'lcc')}, 'losses_mwh': o['loss_mwh_total'], 'ens_mwh': o['ens_mwh'],
                                 'capex': o['capex'], 'outage_mw': max(c['mw'] for c in o['circuits'])}
    rows = [row(ac, 'ac', f'{ac["n_circuits"]} x {ac["export_kv"]:g} kV AC'), row(dc, 'hvdc', f'{dc["hvdc"]["links"]} x ±{dc["hvdc"]["dc_kv"]} kV HVDC')]
    now = {'ac': max(s['sea_km'] for s in layouts[ac['layout']]['stations']), 'hvdc': max(s['sea_km'] for s in layouts[dc['layout']]['stations'])}
    points = []

    def at(km):
        out = {'km': km}
        for tech, o, make in (('ac', ac, sizing.options), ('hvdc', dc, options)):
            layout = layouts[o['layout']]
            moved = {**layout, 'stations': [{**s, 'sea_km': km} for s in layout['stations']]}
            table = {**ctx, 'circuit_table': {}, 'trafo_factors': ctx['trafo_factors'][:1], 'hvdc_given': True}
            found, _ = make(table, [moved])
            out[tech] = min((x['lcc'] for x in found), default=None)
        return out
    cheaper = min(rows, key=lambda r: r['lcc'])
    other = max(rows, key=lambda r: r['lcc'])
    here, there = now[cheaper['technology']], now[other['technology']]       # the platforms need not stand at the same place
    for km in sorted({*CURVE_KM, round(here, 1)}):
        points.append(at(km))
        last = points[-1]
        # on until HVDC is cheaper, or AC no longer possible, and past the length of this wind farm
        if km > max(here, 70.0) and (last['ac'] is None or last['hvdc'] is None or last['ac'] > last['hvdc']):
            break
    gap = [(p['km'], None if p['ac'] is None or p['hvdc'] is None else p['ac'] - p['hvdc']) for p in points]
    cross = None
    for (a, x), (b, y) in zip(gap[:-1], gap[1:]):
        if x is not None and x < 0 and (y is None or y >= 0):
            cross = b if y is None else a + (b - a) * -x / (y - x)
            break
    if cross is None and gap and gap[0][1] is not None and gap[0][1] >= 0:
        cross = 0.0
    length = f'here it is {here:.0f} km' + (f' ({there:.0f} km for {"HVDC" if other["technology"] == "hvdc" else "AC"}, whose platform stands elsewhere)' if abs(there - here) > 0.1 * here else '')
    text = (f'{cheaper["name"]} costs {cheaper["lcc"] / 1000:,.0f} M EUR over the lifetime, {other["name"]} {other["lcc"] / 1000:,.0f} M EUR ({100 * (other["lcc"] / cheaper["lcc"] - 1):.0f} % more). '
            + (f'With these unit costs HVDC becomes cheaper from about {cross:.0f} km at sea; {length}.' if cross else f'With these unit costs AC stays cheaper at every length compared, up to {points[-1]["km"]:.0f} km.' if cross is None else
               'With these unit costs HVDC is cheaper at every length compared.'))
    return {'rows': rows, 'curve': points, 'break_even_km': cross, 'sea_km': here, 'text': text}
