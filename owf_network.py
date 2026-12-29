# -*- coding: utf-8 -*-
"""The electrical network of a designed offshore wind farm, and load flows on it.

build() writes the design as an ordinary Electrisim payload, so every study of Electrisim runs on it and the
frontend draws the diagram from the same data. Two versions:

    full        every turbine, its transformer and every array cable section
    equivalent  one turbine, one transformer and one cable per array busbar with the same power, losses and
                charging; used where a study needs hundreds of load flows

One export circuit is a block: array busbar(s) - offshore transformer(s) - submarine cable - landfall -
land cable - grid transformer. The blocks meet at the onshore grid-voltage busbar. With an export voltage equal
to the grid voltage there is no grid transformer and the circuits end at the connection point.
"""
from __future__ import annotations

import json
import math

import numpy as np

import owf_library as lib

SQ3 = math.sqrt(3.0)
MIN_GRID_KM = 0.05          # below this the onshore substation is the connection point
STATCOM_X = 0.10
STATCOM_KV, STATCOM_VK = 33.0, 12.0
TURBINE_Q_MODEL = ((0.0, 1.10), (1 / 6, 1.08), (1 / 3, 1.03), (0.5, 0.97), (2 / 3, 0.85), (5 / 6, 0.70), (1.0, 0.43))


def default_q_curve(p_mw):
    """Generic P-Q capability of a full-converter turbine; replace it with the manufacturer's."""
    return [{'p_mw': round(p * p_mw, 4), 'q_min_mvar': -round(q * p_mw, 4), 'q_max_mvar': round(q * p_mw, 4)}
            for p, q in TURBINE_Q_MODEL]


def _s(value):
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, float):
        return f'{value:.10g}'
    return str(value)


class Payload:
    """Elements in the order the backend expects, with a drawing hint for each."""

    def __init__(self, frequency):
        self.items, self.hints = [], {}
        self.frequency = frequency

    def add(self, typ, name, label, role, hint=None, **fields):
        if name in self.hints:
            raise ValueError(f'Two elements are called {name}.')
        self.items.append({'typ': typ, 'name': name, 'id': name, 'userFriendlyName': label,
                           **{k: _s(v) for k, v in fields.items()}})
        self.hints[name] = {'role': role, **(hint or {})}
        return name

    def bus(self, name, label, kv, role, **hint):
        return self.add('Bus0', name, label, role, hint, vn_kv=kv, min_vm_pu=0.9, max_vm_pu=1.1)

    def dc_bus(self, name, label, kv, role, **hint):
        return self.add('DC Bus0', name, label, role, hint, vn_kv=kv, in_service=True)

    def line(self, name, label, a, b, km, cable, role, parallel=1, closed=True, **hint):
        keys = ('r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'g_us_per_km', 'max_i_ka', 'r0_ohm_per_km', 'x0_ohm_per_km',
                'c0_nf_per_km')
        return self.add('Line0', name, label, role, hint, busFrom=a, busTo=b, length_km=round(km, 4), parallel=parallel,
                        df=1, in_service=closed, type=cable.get('type', 'cs'), endtemp_degree=cable.get('endtemp_degree', 250), max_loading_percent=100,
                        **{k: float(f'{cable[k]:.6g}') for k in keys})

    def trafo(self, name, label, hv, lv, data, role, control=None, tap=0, **hint):
        n = data['tap_range']
        band = data['tap_step_percent'] / 100.0
        return self.add('Transformer0', name, label, role, hint, hv_bus=hv, lv_bus=lv, sn_mva=round(data['sn_mva'], 4),
                        vn_hv_kv=data['vn_hv_kv'], vn_lv_kv=data['vn_lv_kv'], vkr_percent=data['vkr_percent'],
                        vk_percent=data['vk_percent'], pfe_kw=round(data['pfe_kw'], 3), i0_percent=data['i0_percent'],
                        vector_group=data['vector_group'], vk0_percent=float(f"{data.get('vk0_percent', data['vk_percent']):.6g}"),
                        vkr0_percent=float(f"{data.get('vkr0_percent', data['vkr_percent']):.6g}"), mag0_percent=100, si0_hv_partial=0.9, parallel=1,
                        shift_degree=0, tap_side='hv', tap_pos=tap, tap_neutral=0, tap_min=-n, tap_max=n,
                        tap_step_percent=data['tap_step_percent'], tap_step_degree=0, tap_changer_type='Ratio',
                        in_service=True, discrete_tap_control=control is not None, control_side='lv',
                        vm_lower_pu=round((control or 1.0) - band, 4), vm_upper_pu=round((control or 1.0) + band, 4),
                        oltc=control is not None)

    def reactor(self, name, label, bus, mvar, kv, role, **hint):
        return self.add('Shunt Reactor0', name, label, role, hint, bus=bus, p_mw=round(0.002 * mvar, 4), q_mvar=mvar, vn_kv=kv,
                        step=1, max_step=1, in_service=True, step_dependency_table=False, discrete_shunt_control=False)

    def dict(self):
        """Numbered from 1; parameters of a study go in front as '0'."""
        order = {'Ext': 0, 'Win': 1, 'Sta': 1, 'Sto': 1, 'Bus': 2, 'DC ': 2, 'Tra': 3, 'Shu': 4, 'Cap': 5, 'SSC': 6, 'VSC': 6, 'Loa': 7, 'Lin': 8, 'Swi': 9, 'Par': 10, 'Pla': 10}
        rows = sorted(self.items, key=lambda e: order[e['typ'][:3]])
        return {str(i): dict(e) for i, e in enumerate(rows, 1)}


# Generic full-converter turbine for the fault ride-through check (WECC type 4B, no drive train): reactive current of
# 2 pu per pu of voltage deviation outside +-10 %, active current reduced below 0.9 pu and zero below 0.4 pu.
TURBINE_DYNAMICS = dict(
    dyn_plant_kind='IBR', dyn_reg_Lvplsw=1, dyn_reg_Lvpl1=1.22, dyn_reg_Brkpt=0.9, dyn_reg_Zerox=0.4, dyn_ree_Vdip=0.85, dyn_ree_Vup=1.15,
    dyn_ree_Kqv=2, dyn_ree_Iqh1=1, dyn_ree_Iql1=-1, dyn_ree_dbd1=-0.1, dyn_ree_dbd2=0.1)
STATCOM_DYNAMICS = dict(dyn_statcom_deadband_percent=15, dyn_statcom_kvp=4, dyn_statcom_kvi=40)


def power_curve(turbine, p_mw):
    """Power over wind speed: cubic between cut-in and rated speed."""
    a, b, c = (turbine.get('wind') or {}).get('cut_in', 3.0), (turbine.get('wind') or {}).get('rated', 11.0), (turbine.get('wind') or {}).get('cut_out', 25.0)
    speeds = [a + (b - a) * i / 8 for i in range(9)]
    rows = [(0.0, 0.0)] + [(v, p_mw * (v ** 3 - a ** 3) / (b ** 3 - a ** 3)) for v in speeds[:-1]] + [(b, p_mw), (c, p_mw), (c + 0.1, 0.0)]
    return b, [{'v_ms': round(v, 3), 'p_mw': round(p, 5)} for v, p in rows]


def turbine_fields(turbine, count, q_share, p_mw=None, q_per_mw=0.0):
    """Fields of a Wind Turbine element that stands for `count` turbines at rated wind speed. q_per_mw: their reactive power set point."""
    p, sn = round(count * turbine['p_mw'] if p_mw is None else p_mw, 5), round(count * turbine['sn_mva'], 5)
    speed, power = power_curve(turbine, p)
    limits = [(row['p_mw'] * count / sn, row['q_min_mvar'] * count * q_share / sn, row['q_max_mvar'] * count * q_share / sn) for row in turbine['q_curve']]
    table = lambda k: json.dumps([[round(r[k], 9) for r in limits]] * 3)
    ik = turbine['ik_pu'] * sn / (SQ3 * turbine['lv_kv'])
    curve = [{k: round(v * count * (1.0 if k == 'p_mw' else q_share), 5) for k, v in row.items()} for row in turbine['q_curve']]
    return dict(
        p_mw=p, wind_speed_ms=speed, wind_power_curve_json=json.dumps(power), wind_curve_approx='linear', q_mvar=round(q_per_mw * p, 5), sn_mva=sn, scaling=1,
        ikss_3ph_ka=float(f'{ik:.6g}'), ikss_2ph_ka=float(f'{ik:.6g}'), ikss_1ph_ka=float(f'{ik:.6g}'), sc_ref_vn_kv=turbine['lv_kv'], r2_pu=0, x2_pu=0,
        q_cap_u_json='[0.9, 1.0, 1.1]', q_cap_p_json=json.dumps([round(r[0], 9) for r in limits]), q_cap_qmin_json=table(1), q_cap_qmax_json=table(2),
        q_cap_voltage_dependent=False, q_cap_input_model='mw_mvar', q_cap_scale_min_percent=100, q_cap_scale_max_percent=100, q_setpoint_mode='manual', max_p_mw=p,
        type='wye', k=turbine['ik_pu'], rx=0.1, generator_type='current_source', lrc_pu=1, max_ik_ka=0, kappa=1.5,
        current_source=True, reactive_capability_curve=True, curve_style='straightLineYValues',
        q_capability_curve_json=json.dumps(curve), in_service=True, spectrum='defaultgen', **TURBINE_DYNAMICS)


def collector_equivalent(section, layout, kv):
    """R, X (ohm) and C (nF) that give the losses and the charging of the section's strings."""
    i_total = section['mw'] / (SQ3 * kv)
    r = x = c = 0.0
    for s in layout['sections']:
        if s['string'] in section['strings']:
            cable = layout['cables'][s['cable']]
            share = (s['load_mw'] / (SQ3 * kv) / i_total) ** 2 if i_total else 0.0
            r += share * cable['r_ohm_per_km'] * s['length_km']
            x += share * cable['x_ohm_per_km'] * s['length_km']
            c += cable['c_nf_per_km'] * s['length_km']
    return r, x, c


def statcom_bays(d):
    """Do the STATCOMs stand behind their own transformers? Where several of them share a busbar only one of them could hold its voltage."""
    return d['direct'] or shared_busbar(d, 'onshore') and len(d['circuits']) > 1


def _statcom_bay(pl, n, bus, kv, mvar, hint):
    """Busbar and transformer of a STATCOM at the connection point, where the grid already holds the voltage."""
    low = pl.bus(f'owf_statcom_bus_{n}', f'STATCOM {n} {STATCOM_KV:g} kV', STATCOM_KV, 'statcom_bus', **hint)
    pl.trafo(f'owf_statcom_trafo_{n}', f'STATCOM transformer {n} {mvar:g} MVA', bus, low, {
        'sn_mva': mvar, 'vn_hv_kv': kv, 'vn_lv_kv': STATCOM_KV, 'vk_percent': STATCOM_VK, 'vkr_percent': 0.3, 'pfe_kw': 0.5 * mvar,
        'i0_percent': 0.06, 'vector_group': 'YNd', 'tap_step_percent': 1.25, 'tap_range': 0}, 'statcom_trafo', **hint)
    return low


def shared_busbar(d, place):
    """Have all export circuits of a substation one busbar at the export voltage? place: 'onshore' or 'offshore'. Otherwise every circuit has its own."""
    return not d.get('hvdc') and not (place == 'onshore' and d['direct']) and (d.get('busbars') or {}).get(f'{place}_export', 'block') != 'block'


def export_busbars(d, ci):
    """Names of the export busbars of a circuit, onshore and offshore. A shared one has the name of its first circuit."""
    first = next(i for i, c in enumerate(d['circuits']) if c['oss'] == d['circuits'][ci]['oss'])
    return ('owf_poc' if d['direct'] else f'owf_onshore_{1 if shared_busbar(d, "onshore") else ci + 1}',
            f'owf_oss_{(first if shared_busbar(d, "offshore") else ci) + 1}')


def build(design, full=True, statcoms=True, state=None, drawing=False):
    """Payload object of the design. state: {'taps': {name: pos}, 'vm': {bus: pu}} of a solved load flow.

    drawing: as the diagram shows it, with both busbars of a double busbar and their coupler, and with the whole reactive capability of
    the turbines instead of the part the design uses. Electrically it is the same network."""
    if drawing:
        design = {**design, 'q_share': 1.0, 'turbine': {**design['turbine'], 'q_curve': design['turbine'].get('q_curve_full') or design['turbine']['q_curve']}}
    d, grid, tb = design, design['grid'], design['turbine']
    taps, vm = (state or {}).get('taps', {}), (state or {}).get('vm', {})
    pl = Payload(d['frequency'])
    kv_a, kv_e, kv_g = d['array_kv'], d['export_kv'], grid['kv']
    poc = pl.bus('owf_poc', f'Connection point {kv_g:g} kV', kv_g, 'poc_bus')
    pl.add('External Grid0', 'owf_grid', 'TSO grid', 'grid', bus=poc, vm_pu=1, va_degree=0, s_sc_max_mva=grid['s_sc_max_mva'],
           s_sc_min_mva=grid['s_sc_min_mva'], rx_max=grid['rx'], rx_min=grid['rx'], r0x0_max=grid['rx'], x0x_max=grid['x0x'],
           r0x0_min=grid['rx'], x0x_min=grid['x0x'], in_service=True)
    station = poc
    if not d['direct'] and d['grid_km'] > MIN_GRID_KM:
        station = pl.bus('owf_onshore_hv', f'Onshore substation {kv_g:g} kV', kv_g, 'onshore_hv_bus')
        for i in range(d['n_grid']):
            pl.line(f'owf_grid_line_{i + 1}', f'Grid connection {"line" if lib.is_overhead(d["cables"]["grid"]) else "cable"} {i + 1} {d["cables"]["grid"]["name"]}', poc, station, d['grid_km'],
                    d['cables']['grid'], 'grid_line', index=i)
    if d.get('filter_mvar'):
        pl.add('Capacitor0', 'owf_filter', f'Harmonic filter {d["filter_mvar"]:g} Mvar', 'filter', bus=station, q_mvar=d['filter_mvar'],
               loss_factor=0.003, vn_kv=kv_g, step=1, max_step=1, in_service=True)
    if d.get('filter_reactor_mvar'):          # takes up the capacitive reactive power of the filter, switched with it
        pl.reactor('owf_filter_reactor', f'Shunt reactor of the harmonic filter {d["filter_reactor_mvar"]:g} Mvar', station, d['filter_reactor_mvar'], kv_g, 'filter_reactor')
    section_bus, joined = {}, shared_busbar(d, 'onshore')
    for ci, c in enumerate(d['circuits']):
        n, h = ci + 1, {'circuit': ci, 'oss': c['oss']}
        near_name, far_name = export_busbars(d, ci)
        if d['direct']:
            shore = station
        else:
            shore = near_name
            if shore not in pl.hints:
                pl.bus(shore, f'Onshore substation {kv_e:g} kV' + ('' if joined else f', circuit {n}'), kv_e, 'onshore_lv_bus', **h)
            if d.get('hvdc'):
                pl.items[-1]['userFriendlyName'] = f'Onshore converter {_pole(d, c)} {kv_e:g} kV'
            name = f'owf_trafo_onshore_{n}'
            pl.trafo(name, f'Grid transformer {n} {d["trafo_on"]["sn_mva"]:g} MVA {kv_g:g}/{kv_e:g} kV', station, shore, d['trafo_on'],
                     'onshore_trafo', control=1.0, tap=taps.get(name, 0), **h)
        if d['reactor_on_mvar']:
            pl.reactor(f'owf_reactor_onshore_{n}', f'Shunt reactor onshore {n} {d["reactor_on_mvar"]:g} Mvar', shore,
                       d['reactor_on_mvar'], kv_e, 'reactor_on', **h)
        if d['statcom_mvar'] and statcoms:
            q = d['statcom_mvar']
            x = STATCOM_X * kv_e ** 2 / q
            at, kv_s, v = shore, kv_e, vm.get(shore, 1.0)
            if statcom_bays(d):
                v = (1.0 if d['direct'] else v) + STATCOM_VK / 100.0 * (state or {}).get('q_statcom', 0.0) / q
                at, kv_s = _statcom_bay(pl, n, shore, kv_g if d['direct'] else kv_e, q, h), STATCOM_KV
                x = STATCOM_X * kv_s ** 2 / q
            pl.add('SSC0', f'owf_statcom_{n}', f'STATCOM {n} ±{q:g} Mvar', 'statcom', h, bus=at, r_ohm=round(x / 30, 5), x_ohm=round(x, 5),
                   set_vm_pu=round(v, 5), vm_internal_pu=1, va_internal_degree=0, controllable=True, q_max_mvar=q,
                   q_min_mvar=-q, in_service=True, dyn_statcom_enabled=True, **STATCOM_DYNAMICS)
        if d.get('hvdc') and not full:          # seen from the grid the converter on land is the source
            cv = d['converter']
            pl.add('Wind Turbine', f'owf_eq_wt_{n}', f'Onshore converter {_pole(d, c)}', 'wt', h, bus=shore, **turbine_fields(cv, 1, d['q_share'], cv['p_mw'] * c['mw'] / d['hvdc']['converter_mw']))
            continue
        if d.get('hvdc'):
            far = _hvdc_link(pl, d, c, n, shore, h, state)
        else:
            far = far_name
            if far not in pl.hints:
                pl.bus(far, f'Offshore substation {c["oss"] + 1} {kv_e:g} kV' + ('' if shared_busbar(d, 'offshore') else f', circuit {n}'), kv_e, 'export_bus', **h)
        # from the shore to the sea; a piece without length is left out
        pieces = [] if d.get('hvdc') else [(k, km) for k, km in (('land', c['land_km']), ('landfall', c['landfall_km']), ('sea', c['sea_km'])) if km > 0.001]
        words = {'land': 'Onshore', 'landfall': 'Landfall', 'sea': 'Offshore'}
        at = shore
        for j, (kind, km) in enumerate(pieces):
            if j == len(pieces) - 1:
                to = far
            else:
                to = pl.bus(f'owf_{"joint" if kind == "land" else "landfall_end"}_{n}',
                            f'{"Transition joint" if kind == "land" else "End of landfall"} {kv_e:g} kV, circuit {n}', kv_e, 'joint_bus',
                            piece=kind, **h)
            pl.line(f'owf_{kind}_{n}', f'{words[kind]} export {"line" if lib.is_overhead(d["cables"][kind]) else "cable"} {n} {d["cables"][kind]["name"]}', at, to, km, d['cables'][kind],
                    f'{kind}_line', **h)
            at = to
        if d['reactor_off_mvar']:
            pl.reactor(f'owf_reactor_offshore_{n}', f'Shunt reactor offshore {n} {d["reactor_off_mvar"]:g} Mvar', far, d['reactor_off_mvar'],
                       kv_e, 'reactor_off', **h)
        for si, sec in enumerate(c['sections']):
            tag, hs = f'{n}{"abcdef"[si]}', {**h, 'section': si}
            lv = section_bus[ci, si] = pl.bus(f'owf_array_{tag}', f'Array busbar {tag} {kv_a:g} kV', kv_a, 'array_bus', **hs)
            name = f'owf_trafo_offshore_{tag}'
            pl.trafo(name, f'Offshore transformer {tag} {d["trafo_off"]["sn_mva"]:g} MVA {kv_e:g}/{kv_a:g} kV', far, lv, d['trafo_off'],
                     'offshore_trafo', control=1.0, tap=taps.get(name, 0), **hs)
            if full and d.get('aux'):
                _auxiliaries(pl, d, tag, lv, hs)
            if full:
                continue
            m = sec['n_turbines']
            hv = pl.bus(f'owf_eq_{tag}', f'Equivalent turbine {tag} {kv_a:g} kV', kv_a, 'wt_hv', **hs)
            low = pl.bus(f'owf_eq_lv_{tag}', f'Equivalent turbine {tag} {tb["lv_kv"]:g} kV', tb['lv_kv'], 'wt_lv', **hs)
            r, x, cap = collector_equivalent(sec, d['layout'], kv_a)
            pl.line(f'owf_collector_{tag}', f'Equivalent array cable {tag}', lv, hv, 1.0,
                    {'r_ohm_per_km': max(r, 1e-4), 'x_ohm_per_km': max(x, 1e-4), 'c_nf_per_km': cap, 'g_us_per_km': 0.0,
                     'max_i_ka': 10.0, 'r0_ohm_per_km': 3 * max(r, 1e-4), 'x0_ohm_per_km': max(x, 1e-4), 'c0_nf_per_km': cap}, 'array_line', **hs)
            t = {**d['trafo_wt'], 'sn_mva': m * d['trafo_wt']['sn_mva'], 'pfe_kw': m * d['trafo_wt']['pfe_kw']}
            pl.trafo(f'owf_eq_trafo_{tag}', f'Equivalent turbine transformer {tag}', hv, low, t, 'wt_trafo', **hs)
            pl.add('Wind Turbine', f'owf_eq_wt_{tag}', f'Equivalent wind turbine {tag}', 'wt', hs, bus=low,
                   **turbine_fields(tb, m, d['q_share'], sec['mw'], (state or {}).get('q_per_mw', 0.0)))
    if full:
        _farm(pl, d, section_bus, (state or {}).get('q_per_mw', 0.0))
        _interlinks(pl, d, section_bus)
        if drawing:
            _double_busbars(pl, d, station)
    return pl


def _pole(d, c):
    """Name of an HVDC link, with its pole if it has two."""
    return f'{c["link"]}' + (f', pole {c["pole"]}' if d['hvdc']['poles'] > 1 else '')


def _hvdc_link(pl, d, c, n, shore, hint, state):
    """Converter on land, DC cables and converter at sea of one pole. Returns the AC busbar of the converter at sea.

    The one on land holds the DC voltage and gives a set reactive power, the one at sea forms the grid of the wind farm."""
    x, name, kv = d['hvdc'], _pole(d, c), d['export_kv']
    what = f'{x["pole_kv"]:g} kV DC, link {name}'
    here = pl.dc_bus(f'owf_dc_onshore_{n}', f'Onshore {what}', x['pole_kv'], 'dc_bus', place='onshore', **hint)
    fields = dict(r_ohm=round(x['r_ohm'], 5), x_ohm=round(x['x_ohm'], 4), r_dc_ohm=0.01, pl_dc_mw=round(x['idle_mw'], 4), in_service=True)
    pl.add('VSC0', f'owf_vsc_onshore_{n}', f'Onshore converter {name}, {x["converter_mva"]:g} MVA', 'vsc_on', hint, bus=shore, bus_dc=here, control_mode_ac='q_mvar',
           control_value_ac=round(-(state or {}).get('q_statcom', 0.0), 3), control_mode_dc='vm_pu', control_value_dc=1, **fields)
    pieces = [(k, c[f'{k}_km']) for k in ('land', 'landfall', 'sea') if c[f'{k}_km'] > 0.001]
    words = {'land': 'Onshore', 'landfall': 'Landfall', 'sea': 'Offshore'}
    at = here
    for j, (kind, km) in enumerate(pieces):
        if j == len(pieces) - 1:
            to = pl.dc_bus(f'owf_dc_offshore_{n}', f'Offshore {what}', x['pole_kv'], 'dc_bus', place='offshore', **hint)
        else:
            to = pl.dc_bus(f'owf_dc_{"joint" if kind == "land" else "landfall_end"}_{n}', f'{"Transition joint" if kind == "land" else "End of landfall"} {what}', x['pole_kv'], 'dc_bus', place='joint', piece=kind, **hint)
        cable = d['cables'][kind]
        # go and return of a monopole in one element; the return cable of a bipole carries no current in normal operation
        pl.line(f'owf_{kind}_{n}', f'{words[kind]} DC cables {name}, {cable["name"]}', at, to, km, {**cable, 'r_ohm_per_km': x['loop'] * cable['r_ohm_per_km']}, f'{kind}_line', **hint)
        at = to
    far = pl.bus(f'owf_oss_{n}', f'Offshore converter {name} {kv:g} kV', kv, 'export_bus', **hint)
    pl.add('VSC0', f'owf_vsc_offshore_{n}', f'Offshore converter {name}', 'vsc_off', hint, bus=far, bus_dc=at, control_mode_ac='slack', control_value_ac=1,
           control_mode_dc='p_mw', control_value_dc=0, **fields)
    return far


def _auxiliaries(pl, d, tag, busbar, hint):
    """Earthing and auxiliary transformer of an array busbar with its share of the platform's own demand."""
    t, share = d['aux']['trafo'], d['aux']['load_mw'] / max(1, sum(len(c['sections']) for c in d['circuits'] if c['oss'] == hint['oss']))
    low = pl.bus(f'owf_aux_bus_{tag}', f'Auxiliary busbar {tag} {t["vn_lv_kv"]:g} kV', t['vn_lv_kv'], 'aux_bus', **hint)
    pl.trafo(f'owf_aux_trafo_{tag}', f'Earthing and auxiliary transformer {tag} {t["sn_mva"]:g} MVA {t["vn_hv_kv"]:g}/{t["vn_lv_kv"]:g} kV {t["connection"]}', busbar, low, t,
             'aux_trafo', **hint)
    pl.add('Load0', f'owf_aux_load_{tag}', f'Auxiliaries {tag}', 'aux_load', hint, bus=low, p_mw=round(share, 5), q_mvar=round(share * math.tan(math.acos(0.9)), 5),
           const_z_percent=0, const_i_percent=0, sn_mva=0, scaling=1, type='wye', in_service=True, spectrum='defaultload')


def _interlinks(pl, d, section_bus):
    """The cables between the offshore substations, open in normal operation."""
    link = d.get('interlink')
    if not link:
        return
    first = {}
    for i, c in enumerate(d['circuits']):
        first.setdefault(c['oss'], section_bus[i, 0] if link['kind'] == 'array' else export_busbars(d, i)[1])
    for i, p in enumerate(link['links'], 1):
        pl.line(f'owf_interlink_{i}', f'Interlink OSS {p["a"] + 1} - OSS {p["b"] + 1}, {link["parallel"]} x {link["cable"]["name"]}, normally open', first[p['a']], first[p['b']],
                p['km'], link['cable'], 'interlink', parallel=link['parallel'], closed=False, index=i - 1)


def _double_busbars(pl, d, station):
    """Splits the busbars that are double into busbar A and B with a closed coupler; the bays are shared between them."""
    wanted = d.get('busbars') or {}
    ends = ('bus', 'busFrom', 'busTo', 'hv_bus', 'lv_bus')
    kinds = {'array_bus': wanted.get('offshore') == 'double', 'onshore_hv_bus': wanted.get('onshore') == 'double',
             'poc_bus': wanted.get('onshore') == 'double' and station == 'owf_poc',
             'onshore_lv_bus': shared_busbar(d, 'onshore') and wanted['onshore_export'] == 'double',
             'export_bus': shared_busbar(d, 'offshore') and wanted['offshore_export'] == 'double'}
    for item in [x for x in pl.items if x['typ'].startswith('Bus') and kinds.get(pl.hints[x['name']]['role'])]:
        a, hint = item['name'], pl.hints[item['name']]
        kv, label = float(item['vn_kv']), item['userFriendlyName']
        words = label.rsplit(f' {kv:g} kV', 1)
        named = lambda x: f'{words[0]} {x} {kv:g} kV{words[1]}' if len(words) == 2 else f'{label} {x}'
        item['userFriendlyName'] = named('A')
        b = pl.bus(f'{a}_b', named('B'), kv, 'second_bus', **{**{k: v for k, v in hint.items() if k != 'role'}, 'first': a})
        turn = {}
        for x in pl.items:
            role = pl.hints[x['name']]['role']
            if role in ('grid', 'second_bus', 'filter', 'filter_reactor'):
                continue
            for end in ends:
                if x.get(end) == a:
                    # every second bay of a kind; a single one stays on A, the auxiliaries go to B
                    turn[role] = turn.get(role, 1 if role == 'aux_trafo' else 0) + 1
                    if turn[role] % 2 == 0:
                        x[end] = b
        pl.add('Switch0', f'{a}_coupler', f'Bus coupler {words[0][0].lower() + words[0][1:]}', 'coupler', {k: v for k, v in hint.items() if k != 'role'}, bus=a, element=b, et='b', type='CB',
               closed=True, z_ohm=0)


def _farm(pl, d, section_bus, q_per_mw=0.0):
    tb, kv = d['turbine'], d['array_kv']
    where = {}
    for ci, c in enumerate(d['circuits']):
        for si, sec in enumerate(c['sections']):
            for s in sec['strings']:
                where[s] = (ci, si)
    bus_of, layout = {}, d['layout']
    of_turbine = {}
    for s in layout['strings']:
        for t in s['turbines']:
            of_turbine[t] = s['string']
    for i, t in enumerate(d['turbines'], 1):
        ci, si = where[of_turbine[t['id']]]
        h = {'circuit': ci, 'section': si, 'oss': d['circuits'][ci]['oss'], 'string': of_turbine[t['id']], 'turbine': t['id']}
        hv = bus_of[t['id']] = pl.bus(f'owf_wt_hv_{i}', f'{t["name"]} {kv:g} kV', kv, 'wt_hv', **h)
        lv = pl.bus(f'owf_wt_lv_{i}', f'{t["name"]} {tb["lv_kv"]:g} kV', tb['lv_kv'], 'wt_lv', **h)
        pl.trafo(f'owf_wt_trafo_{i}', f'{t["name"]} transformer', hv, lv, d['trafo_wt'], 'wt_trafo', **h)
        pl.add('Wind Turbine', f'owf_wt_{i}', t['name'], 'wt', h, bus=lv, **turbine_fields(tb, 1, d['q_share'], t['p_mw'], q_per_mw))
    for i, s in enumerate(layout['sections'], 1):
        if s['normally_open']:
            continue
        cable = layout['cables'][s['cable']]
        ci, si = where[s['string']]
        end = section_bus[ci, si]
        pl.line(f'owf_array_cable_{i}', f'Array cable {i} {cable["name"]}', bus_of.get(s['to'], end), bus_of.get(s['from'], end),
                s['length_km'], cable, 'array_line', circuit=ci, section=si, string=s['string'], index=i - 1)


# ------------------------------------------------------------------------------------------ load flows

def _trafo_key(name):
    return 'statcom' if 'statcom' in name else 'aux' if 'aux' in name else 'trafo_on' if 'onshore' in name else 'trafo_off' if 'offshore' in name else 'trafo_wt'


class Plant:
    """A built network with the turbines, the STATCOMs, the grid voltage and the taps under control.

    STATCOMs are injections of a set reactive power here, so their need can be read off."""

    def __init__(self, design, full=False):
        import pandapower as pp
        import pandapower_electrisim as el
        self.pp, self.design, self.full = pp, design, full
        data = build(design, full=full, statcoms=False).dict()
        self.net = net = pp.create_empty_network(f_hz=design['frequency'])
        buses = el.create_busbars(data, net)
        el.create_other_elements(data, net, None, buses)
        self.bus = {k: int(v) for k, v in buses.items() if str(k).startswith('owf_')}
        self.turbines = np.array(net.sgen.index)
        self.rated = net.sgen.p_mw.to_numpy(float).copy()
        self.unit = design['converter'] if design.get('hvdc') and not full else design['turbine']        # what one source of the network stands for
        self.curve = np.array([[r['p_mw'], r['q_min_mvar'], r['q_max_mvar']] for r in self.unit['q_curve']], float)
        shore = [self.bus[export_busbars(design, i)[0]] for i in range(len(design['circuits']))]
        self.statcoms = np.array([pp.create_sgen(net, b, 0.0, 0.0, name=f'statcom_{i + 1}') for i, b in enumerate(shore)])
        self.controlled = [i for i, n in net.trafo.name.items() if n.startswith(('owf_trafo_onshore', 'owf_trafo_offshore'))]
        self.poc = int(net.ext_grid.bus.iloc[0])
        self.solved, self.guess = False, {}

    def q_limits(self, output, share=1.0):
        """Reactive capability of every turbine at the given output (per unit)."""
        p_rated = self.unit['p_mw']
        x = output * p_rated
        scale = self.rated / p_rated
        lo, hi = (np.interp(x, self.curve[:, 0], self.curve[:, k]) for k in (1, 2))
        return lo * scale * share, hi * scale * share

    def run(self, output=1.0, u=1.0, q_turbine=0.0, q_statcom=0.0, share=1.0, move_taps=True):
        """output: turbines' power per unit; q_turbine: -1..1 of their capability (times share);
        q_statcom: total injection at the onshore busbars (Mvar). Returns the values at the connection point."""
        net = self.net
        lo, hi = self.q_limits(output, share)
        net.sgen.loc[self.turbines, 'p_mw'] = self.rated * output
        net.sgen.loc[self.turbines, 'q_mvar'] = hi * q_turbine if q_turbine >= 0 else -lo * q_turbine
        net.sgen.loc[self.statcoms, 'q_mvar'] = q_statcom / len(self.statcoms)
        net.ext_grid['vm_pu'] = u
        fresh, last = False, {}
        for step in range(10):
            self._runpp()
            if not 0.75 < net.res_bus.vm_pu.min() or net.res_bus.vm_pu.max() > 1.3:
                self.solved = False             # the solution at the wrong side of the voltage collapse
                if not fresh and net.trafo.loc[self.controlled, 'tap_pos'].any():
                    fresh = True                # taps left from another case can cause it
                    net.trafo.loc[self.controlled, 'tap_pos'] = 0
                    last.clear()
                    continue
                raise self.pp.LoadflowNotConverged('voltages far outside the operating range')
            if not move_taps or not self._move_taps(last):
                break
        g = net.res_ext_grid
        return {'p': -float(g.p_mw.sum()), 'q': -float(g.q_mvar.sum()), 'loading': self.loading()}

    def _runpp(self):
        kw = dict(calculate_voltage_angles=False, trafo_model='pi', max_iteration=30)
        try:
            self.pp.runpp(self.net, init='results' if self.solved else 'dc', **kw)
        except Exception:
            self.solved = False             # the taps of the last case may not suit this one
            self.net.trafo.loc[self.controlled, 'tap_pos'] = 0
            self.pp.runpp(self.net, init='flat', **kw)
        self.solved = True

    def _move_taps(self, last):
        """The tap changers towards 1 pu at the lower voltage of their transformers. True if one moved. As in operation the transformers on land act
        first: what they will correct is left to them, or both would correct the same error and swing back and forth. last: {transformer: its
        last move}; back in the other direction it goes at most half as far, so that every tap changer comes to rest."""
        net, moved, ahead = self.net, False, {}
        for i in sorted(self.controlled, key=lambda i: 'onshore' not in net.trafo.name.at[i]):
            t = net.trafo.loc[i]
            circuit, onshore = ''.join(filter(str.isdigit, t['name'].rsplit('_', 1)[1])), 'onshore' in t['name']
            dv = float(net.res_bus.vm_pu.at[t.lv_bus]) - 1.0 + (0.0 if onshore or self.design.get('hvdc') else ahead.get(circuit, 0.0))
            step = t.tap_step_percent / 100.0
            if math.isnan(dv) or abs(dv) <= 0.65 * step:            # nan: switched off
                continue
            move = round(dv / step) or math.copysign(1, dv)
            if move * last.get(i, 0) < 0:
                move = math.copysign(min(abs(move), abs(last[i]) // 2), move)
            new = min(max(t.tap_pos + move, t.tap_min), t.tap_max)
            if new != t.tap_pos:
                net.trafo.at[i, 'tap_pos'] = new
                moved, last[i] = True, new - t.tap_pos
                if onshore:
                    ahead[circuit] = -(new - t.tap_pos) * step          # the voltage of the whole circuit changes by this
        return moved

    def loading(self):
        """Highest loading (%) of the export cables, the array cables and the transformers."""
        net = self.net
        lines, trafos = net.res_line.loading_percent, net.res_trafo.loading_percent
        self.worst = {}
        out = {'export': 0.0, 'sea': 0.0, 'landfall': 0.0, 'land': 0.0, 'statcom': 0.0, 'array': 0.0, 'grid': 0.0, 'trafo_off': 0.0, 'trafo_on': 0.0, 'trafo_wt': 0.0}
        for i, name in net.line.name.items():
            if name.startswith('owf_interlink'):
                continue
            key = 'array' if name.startswith('owf_array') else 'grid' if name.startswith('owf_grid') else 'export'
            if not name.startswith('owf_collector'):
                piece = name.split('_')[1] if key == 'export' else key
                cable = self.cable_of(name)
                value = float(lines.at[i])
                if cable is not None:
                    value, amps, share = self.cable_loading(i, cable)
                    tag = (piece, self.design['layout']['sections'][int(name.rsplit('_', 1)[1]) - 1]['cable']) if key == 'array' else piece
                    if value > self.worst.get(tag, (0.0,))[0]:
                        self.worst[tag] = value, amps, share
                for k in {key, piece}:
                    out[k] = max(out[k], value)
        for i, name in net.trafo.name.items():
            key = _trafo_key(name)
            out[key] = max(out.get(key, 0.0), float(trafos.at[i]))
        return out

    def cable_of(self, name):
        d, parts = self.design, name.split('_')
        if name.startswith('owf_array_cable'):
            return d['layout']['cables'][d['layout']['sections'][int(parts[-1]) - 1]['cable']]
        return d['cables'].get(parts[1]) if parts[1] in ('sea', 'landfall', 'land', 'grid') else None

    def cable_loading(self, i, cable):
        """(loading in %, current in kA, share of the reactive current squared) at the end of a cable that gets hotter with
        the load over time: the active current follows the wind, the reactive one is taken as constant."""
        r, best = self.net.res_line, (0.0, 0.0, 0.0)
        for end in ('from', 'to'):
            p, q, amps = (float(r.at[i, f'{k}_{end}_{u}']) for k, u in (('p', 'mw'), ('q', 'mvar'), ('i', 'ka')))
            share = q * q / (p * p + q * q) if p or q else 0.0
            value = 100.0 * float(lib.loading(cable, amps, share))
            if value > best[0]:
                best = value, amps, share
        return best

    def statcom_need(self, q_target, output, u, q_turbine, share):
        """Injection at the onshore busbars that gives q_target at the connection point."""
        ra = None
        for a in (self.guess.get(q_turbine > 0, 0.0), 0.0, q_target, 0.5 * sum(self.guess.values()), -100.0, 100.0, -300.0, 300.0):
            try:
                ra = self.run(output, u, q_turbine, a, share)
                break
            except self.pp.LoadflowNotConverged:
                continue
        if ra is None:
            raise ValueError(f'The load flow has no solution at {100 * output:.0f} % output and {u:g} pu grid voltage.')
        b = a + q_target - ra['q']
        if abs(b - a) < 0.3:
            return a, ra
        b, rb = self._towards(a, b, output, u, q_turbine, share)
        for _ in range(6):
            if abs(rb['q'] - q_target) < 0.3 or abs(rb['q'] - ra['q']) < 1e-6:
                break
            nxt = b + (q_target - rb['q']) * (b - a) / (rb['q'] - ra['q'])
            a, ra = b, rb
            b, rb = self._towards(a, nxt, output, u, q_turbine, share)
        if abs(rb['q'] - q_target) > 3.0:
            raise ValueError(f'{q_target:.0f} Mvar cannot be reached at {100 * output:.0f} % output and {u:g} pu grid voltage.')
        self.guess[q_turbine > 0] = b
        return b, rb

    def _towards(self, a, b, output, u, q_turbine, share):
        """Load flow with the injection b, or as far from a towards b as there is a solution."""
        for _ in range(6):
            try:
                return b, self.run(output, u, q_turbine, b, share)
            except self.pp.LoadflowNotConverged:
                b = (a + b) / 2
        raise ValueError(f'The load flow has no solution at {100 * output:.0f} % output and {u:g} pu grid voltage.')

    def operate(self, output, u=1.0, q_target=0.0):
        """Normal operation with this reactive power at the connection point: the turbines at power factor 1 and the STATCOMs for the rest.
        Where the turbines compensate the export cables they take over as much of it as they can; in every other design they help
        only where the STATCOMs do not have enough. Returns the injection at the onshore busbars, the values of the load flow and
        the used part of the turbines' capability (-1 to 1)."""
        d, share = self.design, self.design['q_share']
        have = 0.0 if d.get('turbine_q') == 'compensate' else d['statcom_mvar'] * len(self.statcoms) / (1 + STATCOM_VK / 100.0 if statcom_bays(d) else 1.0)
        return self.within(q_target, output, u, 0.0 if d.get('hvdc') else share, -have, have)

    def within(self, q_target, output, u, share, low, high, start=0.0):
        """Load flow with q_target at the connection point and an injection at the onshore busbars between low and high: the turbines at power
        factor 1 if that does it, otherwise with as little reactive power as brings the injection there, at most `share` of their capability.
        Returns the injection, the values and the used part of that share (-1 to 1). start: the first try, where there is no solution at 0."""
        need, r = self.statcom_need(q_target, output, u, start, share)
        if low - 1.0 <= need <= high + 1.0 and not start or not share:
            return need, r, start
        goal, used = high if need > high else low, start
        lo, hi = self.q_limits(output, share)
        room = float(np.sum(hi)) if need > goal else -float(np.sum(lo))
        if room < 1.0:
            return need, r, used
        for _ in range(5):
            new = min(1.0, max(-1.0, used + (need - goal) / room))          # what the turbines give arrives at the shore almost completely
            if abs(new - used) < 0.002:
                break
            used = new
            need, r = self.statcom_need(q_target, output, u, used, share)
        return need, r, used

    def losses(self):
        """MW per group of equipment in the solved load flow."""
        net, out = self.net, {}
        for i, name in net.line.name.items():
            if name.startswith('owf_interlink'):
                continue
            key = name.split('_')[1]
            key = {'collector': 'array'}.get(key, key)
            out[key] = out.get(key, 0.0) + float(net.res_line.pl_mw.at[i])
        for i, name in net.trafo.name.items():
            key = _trafo_key(name)
            out[key] = out.get(key, 0.0) + float(net.res_trafo.pl_mw.at[i])
        if len(net.load):
            out['auxiliary'] = float(net.res_load.p_mw.sum())
        out['shunts'] = float(net.res_shunt.p_mw.sum()) if len(net.shunt) else 0.0
        return out

    def line_currents(self):
        """{cable: (highest current of its ends in kA, loading in % of max_i_ka)} in the solved load flow."""
        r, net = self.net.res_line, self.net
        return {name: (float(max(r.i_from_ka.at[i], r.i_to_ka.at[i])), float(r.loading_percent.at[i])) for i, name in net.line.name.items()}

    def along_export(self, circuit, reactive=False):
        """Current along an export cable from the shore to the sea: [(km, kA)] and the pieces [(name, km, max_i_ka)].
        reactive: also the reactive part of the current, [(km, kA, kA)]."""
        point = lambda km, v, i: (km, abs(i), abs(np.imag(v * np.conj(i))) / abs(v)) if reactive else (km, abs(i))
        net, d = self.net, self.design
        names = {n: i for i, n in net.line.name.items()}
        w, points, pieces, at = 2 * math.pi * d['frequency'], [], [], 0.0
        v = i_ph = None
        for kind in ('land', 'landfall', 'sea'):
            i = names.get(f'owf_{kind}_{circuit + 1}')
            if i is None:
                continue
            row, r = net.line.loc[i], net.res_line.loc[i]
            if v is None:
                v = float(r.vm_from_pu) * d['export_kv'] / SQ3 + 0j
                i_ph = np.conj((float(r.p_from_mw) + 1j * float(r.q_from_mvar)) / (3 * v))
            n = max(6, int(math.ceil(row.length_km / 2.0)))
            z = (row.r_ohm_per_km + 1j * row.x_ohm_per_km) * row.length_km / n
            y = 1j * w * row.c_nf_per_km * 1e-9 * row.length_km / n
            points.append(point(at, v, i_ph))
            for step in range(n):
                i_ph = i_ph - v * y / 2
                v = v - i_ph * z
                i_ph = i_ph - v * y / 2
                points.append(point(at + row.length_km * (step + 1) / n, v, i_ph))
            at += float(row.length_km)
            pieces.append((kind, float(row.length_km), float(row.max_i_ka)))
        return points, pieces

    def offshore_q(self):
        """[(MW, Mvar)] that come from the turbines of every export circuit into its offshore busbar in the solved load flow."""
        net = self.net
        rows = [[i for i, name in net.trafo.name.items() if name.startswith(f'owf_trafo_offshore_{n + 1}') and name[len(f'owf_trafo_offshore_{n + 1}'):].isalpha()] for n in range(len(self.design['circuits']))]
        return [(-float(net.res_trafo.p_hv_mw.loc[r].sum()), -float(net.res_trafo.q_hv_mvar.loc[r].sum())) for r in rows]

    def state(self):
        net = self.net
        return {'q_statcom': float(net.sgen.q_mvar.loc[self.statcoms].mean()), 'q_per_mw': float(net.sgen.q_mvar.loc[self.turbines].sum() / self.rated.sum()),
                'taps': {n: int(net.trafo.tap_pos.at[i]) for i, n in net.trafo.name.items()},
                'vm': {n: float(net.res_bus.vm_pu.at[b]) for n, b in self.bus.items()}}
