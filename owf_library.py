# -*- coding: utf-8 -*-
"""Equipment library of the offshore wind farm design (owf_design_electrisim.py).

Cables are described by one construction from which everything follows: the current rating per
IEC 60287 (cable_ampacity_iec60287, checked against CIGRE TB 880) for the burial conditions of the
project, raised for the varying load of a wind farm (cable_dynamic_rating: CIGRE TB 610, IEC 60853-2),
and R, X and C of the network model. The dimensions are typical values for the voltage class;
the TB 880 example of a 220 kV 3x1000 mm2 export cable is reproduced within a few per cent. A project
replaces them with the manufacturer's datasheet.

Costs are planning placeholders of Electrisim without a published source. They only have to rank the
alternatives; the user edits them in the window and should replace them with quotations.
"""
from __future__ import annotations

import functools
import math

import cable_ampacity_iec60287 as amp
import cable_dynamic_rating as dyn

EPS0 = 8.8541878128e-12
MU0_2PI = 2e-7          # mu0 / (2 pi)
SQ3 = math.sqrt(3.0)

# insulation thickness [mm] per nominal voltage, typical for XLPE submarine and land cables
INSULATION_MM = {33: 8.0, 66: 9.5, 110: 15.0, 132: 16.5, 150: 18.0, 220: 23.0, 275: 25.0, 400: 27.0}
SEA_SECTIONS = {'copper': (500, 630, 800, 1000, 1200, 1400, 1600, 1800, 2000),
                'aluminium': (800, 1000, 1200, 1400, 1600, 1800, 2000, 2500)}
LANDFALL_SECTIONS = {'copper': SEA_SECTIONS['copper'] + (2500,), 'aluminium': SEA_SECTIONS['aluminium']}
LAND_SECTIONS = {'copper': (630, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2500),
                 'aluminium': (800, 1000, 1200, 1400, 1600, 1800, 2000, 2500)}
ARRAY_SETS = {33: ((240, 400, 630), (300, 500, 800)),
              66: ((240, 500, 800), (300, 630, 1000)),
              132: ((240, 500, 800), (300, 630, 1000))}
# share of the losses at full power that comes from the charging current, until the cable's own current is known
REACTIVE_SHARE = {'array': 0.02, 'sea': 0.1, 'landfall': 0.1, 'land': 0.1}
BREAKING_KA = (16.0, 20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0)

# seabed / landfall (HDD) / land trench; the user edits them
ENVIRONMENT = {
    'sea_depth_m': 1.5, 'sea_rho': 0.7, 'sea_temp_c': 15.0,
    'landfall_depth_m': 5.0, 'landfall_rho': 0.7, 'landfall_temp_c': 15.0, 'landfall_spacing_m': 10.0,
    'land_depth_m': 1.3, 'land_rho': 1.0, 'land_temp_c': 20.0, 'land_circuit_spacing_m': 5.0,
}

COSTS = {
    # k EUR per km, linear in the conductor section [mm2]
    'array_base': 110.0, 'array_per_mm2_al': 0.22, 'array_per_mm2_cu': 0.45, 'array_install': 220.0,
    'array_132_factor': 1.35,
    'sea_base_132': 400.0, 'sea_base_220': 550.0, 'sea_base_275': 680.0,
    'sea_per_mm2_al': 0.20, 'sea_per_mm2_cu': 0.42, 'sea_install': 500.0, 'landfall_per_circuit': 3500.0,
    'land_base_132': 180.0, 'land_base_220': 260.0, 'land_base_275': 310.0, 'land_base_400': 420.0,
    'land_per_mm2_al': 0.15, 'land_per_mm2_cu': 0.38, 'land_install': 700.0,
    # k EUR: fixed + per MVA / Mvar
    'trafo_fixed': 1000.0, 'trafo_per_mva': 12.0, 'offshore_factor': 1.3,
    'reactor_fixed': 800.0, 'reactor_per_mvar': 18.0,
    'statcom_fixed': 5000.0, 'statcom_per_mvar': 75.0,
    'filter_fixed': 1000.0, 'filter_per_mvar': 25.0,
    'bay_66': 400.0, 'bay_132': 900.0, 'bay_220': 1500.0, 'bay_275': 1900.0, 'bay_400': 2600.0,
    'platform_fixed': 45000.0, 'platform_per_mw': 110.0,
    # HVDC: per cable (the laying of the bundle as for one AC cable), converters without transformers, platform
    'dc_sea_base_320': 300.0, 'dc_sea_base_525': 420.0, 'dc_sea_per_mm2_al': 0.07, 'dc_sea_per_mm2_cu': 0.15,
    'dc_land_base_320': 200.0, 'dc_land_base_525': 280.0, 'dc_land_per_mm2_al': 0.05, 'dc_land_per_mm2_cu': 0.13, 'dc_return_factor': 0.5,
    'dc_converter_on_per_mw': 110.0, 'dc_converter_off_per_mw': 150.0, 'dc_platform_fixed': 100000.0, 'dc_platform_per_mw': 150.0,
    'aux_trafo': 450.0, 'double_busbar_factor': 1.25,
    'onshore_station_fixed': 15000.0, 'onshore_station_per_mw': 20.0,
}


def voltage_class(kv, table):
    """The entry of a table keyed by nominal voltages that is closest to kv."""
    return min(table, key=lambda k: abs(k - kv))


def insulation_mm(kv):
    """Insulation thickness: the typical value of a nominal voltage, between two of them on the line that joins them."""
    known = sorted(INSULATION_MM)
    if kv in INSULATION_MM:
        return INSULATION_MM[kv]
    if kv <= known[0] or kv >= known[-1]:
        return INSULATION_MM[voltage_class(kv, INSULATION_MM)]
    a, b = max(k for k in known if k < kv), min(k for k in known if k > kv)
    return INSULATION_MM[a] + (INSULATION_MM[b] - INSULATION_MM[a]) * (kv - a) / (b - a)


def _conductor(material, area):
    r20 = amp.IEC60228_CLASS2[material].get(int(area))
    if r20 is None:
        rho = amp.MATERIALS['copper' if material == 'copper' else 'aluminium_conductor'][0]
        r20 = rho / (area * 1e-6) * 1000.0
    return r20, math.sqrt(4.0 * area / (math.pi * 0.88))       # stranded, longitudinally water-blocked


def sea_cable_study(kv, material, area, f=50.0, dynamic=None):
    """Three-core submarine cable as a study of cable_ampacity_iec60287 (without the installation)."""
    r20, dc = _conductor(material, area)
    d_cs = dc + 3.4
    di = d_cs + 2 * insulation_mm(kv)
    d_is = di + 2.8
    d_wb = d_is + 1.4
    layers = [
        {'name': 'conductor screen', 'd_out': d_cs, 'rho': 2.5},
        {'name': 'XLPE insulation', 'd_out': di, 'rho': 3.5, 'insulation': True},
        {'name': 'insulation screen', 'd_out': d_is, 'rho': 2.5},
        {'name': 'water blocking tape', 'd_out': d_wb, 'rho': 12.0},
    ]
    if kv < 100:        # array cable: aluminium laminate, no lead
        t_sheath, d_sheath, sheath = 0.2, d_wb + 0.4, 'aluminium'
        layers.append({'type': 'foil', 'name': 'aluminium laminate', 'material': 'aluminium', 't': 0.2, 'd_out': d_sheath})
        d_core = d_sheath + 4.0
    else:
        t_sheath = round(0.03 * d_wb + 0.8, 1)
        d_sheath, sheath = d_wb + 2 * t_sheath, 'lead'
        layers.append({'type': 'tube_sheath', 'name': 'lead sheath', 'material': 'lead', 't': t_sheath, 'd_out': d_sheath})
        d_core = d_sheath + 5.2
    layers.append({'name': 'PE sheath', 'd_out': d_core, 'rho': 2.5 if kv >= 100 else 3.5})
    d_ass = 2.155 * d_core
    d_ua = d_ass + 1.5
    dw = 5.0
    n_wires = int(0.96 * math.pi * (d_ua + dw) / dw)
    layers += [
        {'type': 'core_assembly'},
        {'type': 'sl_filler', 'name': 'fillers and binder', 'rho': 6.0, 'D_under_armour': d_ua, 'D_assembly': d_ass,
         'D_core': d_core},
        {'type': 'armour_wires', 'name': 'stainless steel wire armour', 'material': 'stainless_steel', 'magnetic': False,
         'n': n_wires, 'd_wire': dw, 'd_out': d_ua + 2 * dw},
        {'name': 'PP yarn serving', 'd_out': d_ua + 2 * dw + 8.0, 'rho': 6.0},
    ]
    cable = {
        'name': cable_name('sea', kv, material, area), 'cores': 3,
        'conductor': {'material': material, 'R0': r20 / 1000.0, 'd_mm': dc, 'ks': 1.0, 'kp': 1.0, 's_mm': d_core},
        'layup': {'lay_length_mm': 26.3 * d_core, 'core_diameter_mm': d_core, 'apply_to_resistance': True},
        'dielectric': {'eps': 2.5, 'tan_delta': 0.001, 'Di_mm': di, 'dc_screen_mm': d_cs},
        'layers': layers,
    }
    geometry = {'dc': dc, 'dcs': d_cs, 'di': di, 's': d_core, 'd_sheath': d_sheath, 't_sheath': t_sheath,
                'sheath': sheath, 'De': d_ua + 2 * dw + 8.0}
    return {'frequency_hz': f, 'voltage_kv': kv, 'theta_max': 90.0, 'cable': cable}, geometry


def cable_name(kind, kv, material, area):
    metal = 'Cu' if material == 'copper' else 'Al'
    return f"{kv:g} kV {'3x' if kind in ('sea', 'array') else '3x1x'}{area:g} mm² {metal}"


def _electrical(kv, geometry, r_ac, lam, f):
    """R, X, C per km of the network model; the sheath carries the whole zero-sequence return current."""
    w = 2 * math.pi * f
    gmr = 0.7788 * geometry['dc'] / 2
    r_eff = r_ac * (1.0 + lam)
    c = 2 * math.pi * EPS0 * 2.5 / math.log(geometry['di'] / geometry['dcs'])
    rho, alpha = amp.MATERIALS['lead' if geometry['sheath'] == 'lead' else 'aluminium']
    d_mean = geometry['d_sheath'] - geometry['t_sheath']
    r_sheath = rho * (1 + alpha * 55.0) / (math.pi * d_mean * geometry['t_sheath'] * 1e-6)
    return {
        'r_ohm_per_km': r_eff * 1000.0,
        'x_ohm_per_km': w * MU0_2PI * math.log(geometry['s_gmd'] / gmr) * 1000.0,
        'c_nf_per_km': c * 1e12, 'g_us_per_km': 0.0,
        'r0_ohm_per_km': (r_ac + r_sheath) * 1000.0,
        'x0_ohm_per_km': w * MU0_2PI * math.log(d_mean / 2 / gmr) * 1000.0,
        'c0_nf_per_km': c * 1e12,
    }


def _finish(kind, kv, material, area, result, geometry, f, study, env, near=()):
    hot = max(result['cables'], key=lambda c: c['theta_conductor'])
    lam = hot['lambda1'] + hot['lambda2']
    out = {'name': cable_name(kind, kv, material, area), 'kind': kind, 'kv': kv, 'material': material, 'area_mm2': area,
           'steady_i_ka': math.floor(result['current_A']) / 1000.0, 'lambda': lam, 'wd_w_per_m': 3 * hot['Wd'],
           'type': 'cs', 'endtemp_degree': 250}
    out.update(_electrical(kv, geometry, hot['R_ac'], lam, f))
    out['response'] = dyn.Response(study, hot['lambda1'], hot['lambda2'], near)
    return _dynamic(out, env, 'array' if kv < 100 else 'sea')


def _dynamic(cable, env, kind):
    cable['loss_factor'] = dict(env)['load'].loss_factor(cable['response'])
    return for_share(cable, REACTIVE_SHARE[kind])


def for_share(cable, share):
    """The cable with its rating for the load over time when `share` of the losses at full power comes from charging."""
    amps = dyn.rating(cable['steady_i_ka'], cable['loss_factor'], min(1.0, max(0.0, share)))
    return {**cable, 'reactive_share': share, 'max_i_ka': math.floor(1000 * amps) / 1000.0}


def loading(cable, i_ka, share):
    """Loading (per unit) with the current i_ka, `share` of its square from charging: the highest conductor temperature
    of the load event over the permitted one, as a current."""
    return dyn.equivalent_current(i_ka, share, cable['loss_factor']) / cable['steady_i_ka']


def _neighbours(circuits):
    """Positions of the other circuits, in spacings, seen from the one in the middle."""
    middle = (circuits - 1) // 2
    return [k - middle for k in range(circuits) if k != middle]


def _with_neighbours(one, offsets_m, depth_m, rho, rise, cores, study, env, near=()):
    """Rating of a cable next to equally loaded ones, from its rating alone: each neighbour adds its losses times
    rho / 2 pi ln(D'/D) (IEC 60287-2-1). Within 1 % of the full calculation (exact=True), which costs a second for
    the many cables compared here."""
    mutual = rho / (2 * math.pi) * sum(math.log(math.hypot(x, 2 * depth_m) / abs(x)) for x in offsets_m)
    wd = one['wd_w_per_m'] / 3                      # of one core
    r = one['r_ohm_per_km'] / 1000.0                # conductor and sheath losses
    budget = rise - wd * cores * 1.2
    own = budget / (one['steady_i_ka'] * 1000) ** 2
    amps = math.sqrt(max(0.0, budget - cores * wd * mutual) / (own + cores * r * mutual))
    first = one['response']
    out = {**one, 'steady_i_ka': math.floor(amps) / 1000.0,
           'response': dyn.Response(study, *first.lambdas, [*near, *offsets_m])}
    return _dynamic(out, env, 'sea')


@functools.lru_cache(maxsize=4096)
def sea_cable(kv, material, area, env, circuits=1, where='sea', f=50.0, exact=False):
    """Rated submarine cable; env: tuple(sorted(dict.items())) of the burial conditions."""
    e = dict(env)
    study, geometry = sea_cable_study(kv, material, area, f)
    if where == 'landfall':
        if circuits > 1 and not exact:
            one = sea_cable(kv, material, area, env, 1, 'landfall', f)
            offsets = [e['landfall_spacing_m'] * k for k in _neighbours(circuits)]
            return _with_neighbours(one, offsets, e['landfall_depth_m'], e['landfall_rho'], 90.0 - e['landfall_temp_c'], 3,
                                    one['study'], env)
        d_in = 1.45 * geometry['De']
        study['installation'] = {
            'type': 'ducts', 'formation': 'single', 'depth_mm': e['landfall_depth_m'] * 1000.0, 'rho_soil': e['landfall_rho'],
            'theta_ambient': e['landfall_temp_c'], 'U': 1.87, 'V': 0.312, 'Y': 0.0037, 'rho_duct': 3.5,
            'duct_inner_mm': d_in, 'duct_outer_mm': 1.2 * d_in, 'duct_filling': 'filled', 'rho_fill': e['landfall_rho'],
        }
        if circuits > 1:
            study['installation'].update(circuits=circuits, circuit_spacing_mm=e['landfall_spacing_m'] * 1000.0)
    else:       # laid far apart (repair spacing), so one cable does not heat the next one
        study['installation'] = {'type': 'buried', 'formation': 'single', 'depth_mm': e['sea_depth_m'] * 1000.0,
                                 'rho_soil': e['sea_rho'], 'theta_ambient': e['sea_temp_c']}
    geometry['s_gmd'] = geometry['s']
    near = [e['landfall_spacing_m'] * k for k in _neighbours(circuits)] if where == 'landfall' else []
    out = _finish('array' if kv < 100 and where == 'array' else 'sea', kv, material, area, amp.rate_cable(study), geometry, f, study, env, near)
    out['where'], out['study'] = where, study
    return out


@functools.lru_cache(maxsize=4096)
def land_cable(kv, material, area, env, circuits=1, f=50.0, exact=False):
    """Rated circuit of three single-core cables in a trench: flat, 0.4 m apart, cross-bonded."""
    e = dict(env)
    if circuits > 1 and not exact:
        one = land_cable(kv, material, area, env, 1, f)
        offsets = [e['land_circuit_spacing_m'] * k + d for k in _neighbours(circuits) for d in (-0.4, 0.0, 0.4)]
        return _with_neighbours(one, offsets, e['land_depth_m'], e['land_rho'], 90.0 - e['land_temp_c'], 1, one['study'], env, (-0.4, 0.4))
    r20, dc = _conductor(material, area)
    t_ins = insulation_mm(kv)
    t_sheath = 1.2
    study, _ = amp.build_single_core_study({
        'voltage_kv': kv, 'frequency_hz': f, 'area_mm2': area, 'conductor_material': material, 'd_conductor_mm': dc,
        'r20_ohm_per_km': r20, 'conductor_construction': 'milliken' if material == 'copper' and area >= 1200 else 'round_stranded',
        't_insulation_mm': t_ins, 'screen_type': 'aluminium_sheath', 't_sheath_mm': t_sheath, 't_oversheath_mm': 4.5,
        'installation_type': 'buried', 'formation': 'flat', 'touching': False, 'spacing_mm': 400.0, 'bonding': 'cross_bonded',
        'transposed': True, 'depth_mm': e['land_depth_m'] * 1000.0, 'rho_soil': e['land_rho'], 'theta_ambient': e['land_temp_c'],
        'circuits': circuits, 'circuit_spacing_mm': e['land_circuit_spacing_m'] * 1000.0,
    })
    di = study['cable']['dielectric']['Di_mm']
    d_sheath = next(l['d_out'] for l in study['cable']['layers'] if l.get('type') == 'sheath')
    geometry = {'dc': dc, 'dcs': study['cable']['dielectric']['dc_screen_mm'], 'di': di, 's_gmd': 400.0 * 2 ** (1 / 3),
                'd_sheath': d_sheath, 't_sheath': t_sheath, 'sheath': 'aluminium'}
    near = [-0.4, 0.4] + [e['land_circuit_spacing_m'] * k + d for k in _neighbours(circuits) for d in (-0.4, 0.0, 0.4)]
    out = _finish('land', kv, material, area, amp.rate_cable(study), geometry, f, study, env, near)
    out['where'], out['study'] = 'land', study
    return out


def env_key(env):
    """The laying conditions and the load over time (env['load'], a cable_dynamic_rating.Load) as a key for the caches."""
    return tuple(sorted((k, float(env[k])) for k in ENVIRONMENT)) + (('load', env.get('load') or dyn.CONTINUOUS),)


def resistance_factor(load_pu, theta_amb=15.0, theta_max=90.0):
    """R at the temperature reached with load_pu of the rated current, over R at the maximum temperature."""
    a = 0.00393
    theta = theta_amb + (theta_max - theta_amb) * load_pu ** 2
    return (1 + a * (theta - 20.0)) / (1 + a * (theta_max - 20.0))


# ---------------------------------------------------------------------------------------- transformers

def transformer(kind, sn, kv_hv, kv_lv):
    """Data of a two-winding transformer. kind: 'offshore', 'onshore', 'converter' (HVDC on land,
    delta on the side of the converter) or 'turbine'."""
    if kind == 'turbine':
        return {'sn_mva': sn, 'vn_hv_kv': kv_hv, 'vn_lv_kv': kv_lv, 'vk_percent': 9.0, 'vkr_percent': 0.7,
                'pfe_kw': 0.8 * sn, 'i0_percent': 0.1, 'vector_group': 'Dyn', 'tap_step_percent': 2.5, 'tap_range': 2}
    grid = kind in ('onshore', 'converter')
    return {'sn_mva': sn, 'vn_hv_kv': kv_hv, 'vn_lv_kv': kv_lv, 'vk_percent': 14.0 if grid else 15.0, 'vkr_percent': 0.25,
            'pfe_kw': 0.4 * sn, 'i0_percent': 0.06, 'vector_group': 'YNyn' if kind == 'onshore' else 'YNd',
            'tap_step_percent': 1.25, 'tap_range': 12}


AUX_MVA = (0.25, 0.4, 0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0)
AUX_KV = 0.4


def earthing_transformer(kv, load_mw, earth_fault_ka):
    """Combined earthing and auxiliary transformer of an array busbar: zigzag winding with neutral on the array side (the main
    transformers have a delta there), and a 0.4 kV winding for the auxiliaries of the platform.

    Its zero-sequence impedance sets the earth-fault current of the busbar. In the network model the zigzag winding is a star
    with the same zero-sequence impedance (vector group YNd)."""
    need = load_mw / 0.9
    sn = next((s for s in AUX_MVA if s >= need), math.ceil(need))
    x0 = SQ3 * kv / earth_fault_ka                      # ohm per phase: 3 I0 = sqrt(3) U / X0
    return {'sn_mva': sn, 'vn_hv_kv': kv, 'vn_lv_kv': AUX_KV, 'vk_percent': 6.0, 'vkr_percent': 1.0, 'pfe_kw': 2.0 * sn, 'i0_percent': 0.5,
            'vector_group': 'YNd', 'connection': 'ZNyn', 'vk0_percent': 100.0 * x0 * sn / kv ** 2, 'vkr0_percent': 10.0 * x0 * sn / kv ** 2,
            'tap_step_percent': 2.5, 'tap_range': 2, 'earth_fault_ka': earth_fault_ka}


def standard_mva(s):
    """The next size upwards in steps of 10 MVA (5 below 100 MVA)."""
    step = 5.0 if s < 100 else 10.0
    return math.ceil(s / step - 1e-9) * step


def breaking_class(ik_ka):
    """The standard short-circuit breaking current with 10 % reserve, or None above the standard series."""
    return next((k for k in BREAKING_KA if k >= 1.1 * ik_ka), None)


def _per_class(costs, prefix, kv):
    table = {int(k[len(prefix):]): v for k, v in costs.items() if k.startswith(prefix) and k[len(prefix):].isdigit()}
    known = sorted(table)
    if kv in table or kv <= known[0] or kv >= known[-1]:
        return table[voltage_class(kv, table)]
    a, b = max(k for k in known if k < kv), min(k for k in known if k > kv)
    return table[a] + (table[b] - table[a]) * (kv - a) / (b - a)


def cable_cost(costs, cable):
    """k EUR per km and circuit, supply and installation."""
    metal = 'cu' if cable['material'] == 'copper' else 'al'
    if cable['kind'] == 'array':
        supply = costs['array_base'] + costs[f'array_per_mm2_{metal}'] * cable['area_mm2']
        return supply * (costs['array_132_factor'] if cable['kv'] > 100 else 1.0) + costs['array_install']
    kind = cable['kind']
    return _per_class(costs, f'{kind}_base_', cable['kv']) + costs[f'{kind}_per_mm2_{metal}'] * cable['area_mm2'] + \
        costs[f'{kind}_install']


def bay_cost(costs, kv):
    return _per_class(costs, 'bay_', kv)
