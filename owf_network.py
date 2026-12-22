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

    def line(self, name, label, a, b, km, cable, role, parallel=1, **hint):
        keys = ('r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'g_us_per_km', 'max_i_ka', 'r0_ohm_per_km', 'x0_ohm_per_km',
                'c0_nf_per_km')
        return self.add('Line0', name, label, role, hint, busFrom=a, busTo=b, length_km=round(km, 4), parallel=parallel,
                        df=1, in_service=True, type='cs', endtemp_degree=250, max_loading_percent=100,
                        **{k: float(f'{cable[k]:.6g}') for k in keys})

    def trafo(self, name, label, hv, lv, data, role, control=None, tap=0, **hint):
        n = data['tap_range']
        band = data['tap_step_percent'] / 100.0
        return self.add('Transformer0', name, label, role, hint, hv_bus=hv, lv_bus=lv, sn_mva=round(data['sn_mva'], 4),
                        vn_hv_kv=data['vn_hv_kv'], vn_lv_kv=data['vn_lv_kv'], vkr_percent=data['vkr_percent'],
                        vk_percent=data['vk_percent'], pfe_kw=round(data['pfe_kw'], 3), i0_percent=data['i0_percent'],
                        vector_group=data['vector_group'], vk0_percent=data['vk_percent'],
                        vkr0_percent=data['vkr_percent'], mag0_percent=100, si0_hv_partial=0.9, parallel=1,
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
        order = {'Ext': 0, 'Sta': 1, 'Bus': 2, 'Tra': 3, 'Shu': 4, 'Cap': 5, 'SSC': 6, 'Lin': 7}
        rows = sorted(self.items, key=lambda e: order[e['typ'][:3]])
        return {str(i): dict(e) for i, e in enumerate(rows, 1)}


# Generic full-converter turbine for the fault ride-through check (WECC type 4B, no drive train): reactive current of
# 2 pu per pu of voltage deviation outside +-10 %, active current reduced below 0.9 pu and zero below 0.4 pu.
TURBINE_DYNAMICS = dict(
    dyn_plant_kind='IBR', dyn_reg_Lvplsw=1, dyn_reg_Lvpl1=1.22, dyn_reg_Brkpt=0.9, dyn_reg_Zerox=0.4, dyn_ree_Vdip=0.85, dyn_ree_Vup=1.15,
    dyn_ree_Kqv=2, dyn_ree_Iqh1=1, dyn_ree_Iql1=-1, dyn_ree_dbd1=-0.1, dyn_ree_dbd2=0.1)
STATCOM_DYNAMICS = dict(dyn_statcom_deadband_percent=15, dyn_statcom_kvp=4, dyn_statcom_kvi=40)


def turbine_fields(turbine, count, q_share, p_mw=None):
    curve = [{k: round(v * count * (1.0 if k == 'p_mw' else q_share), 5) for k, v in row.items()} for row in turbine['q_curve']]
    return dict(
        p_mw=round(count * turbine['p_mw'] if p_mw is None else p_mw, 5), q_mvar=0, sn_mva=round(count * turbine['sn_mva'], 5), scaling=1,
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


def _statcom_bay(pl, n, bus, kv, mvar, hint):
    """Busbar and transformer of a STATCOM at the connection point, where the grid already holds the voltage."""
    low = pl.bus(f'owf_statcom_bus_{n}', f'STATCOM {n} {STATCOM_KV:g} kV', STATCOM_KV, 'statcom_bus', **hint)
    pl.trafo(f'owf_statcom_trafo_{n}', f'STATCOM transformer {n} {mvar:g} MVA', bus, low, {
        'sn_mva': mvar, 'vn_hv_kv': kv, 'vn_lv_kv': STATCOM_KV, 'vk_percent': STATCOM_VK, 'vkr_percent': 0.3, 'pfe_kw': 0.5 * mvar,
        'i0_percent': 0.06, 'vector_group': 'YNd', 'tap_step_percent': 1.25, 'tap_range': 0}, 'statcom_trafo', **hint)
    return low


def build(design, full=True, statcoms=True, state=None):
    """Payload object of the design. state: {'taps': {name: pos}, 'vm': {bus: pu}} of a solved load flow."""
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
            pl.line(f'owf_grid_line_{i + 1}', f'Grid connection cable {i + 1} {d["cables"]["grid"]["name"]}', poc, station, d['grid_km'],
                    d['cables']['grid'], 'grid_line', index=i)
    if d.get('filter_mvar'):
        pl.add('Capacitor0', 'owf_filter', f'Harmonic filter {d["filter_mvar"]:g} Mvar', 'filter', bus=station, q_mvar=d['filter_mvar'],
               loss_factor=0.003, vn_kv=kv_g, step=1, max_step=1, in_service=True)
    section_bus = {}
    for ci, c in enumerate(d['circuits']):
        n, h = ci + 1, {'circuit': ci, 'oss': c['oss']}
        if d['direct']:
            shore = station
        else:
            shore = pl.bus(f'owf_onshore_{n}', f'Onshore substation {kv_e:g} kV, circuit {n}', kv_e, 'onshore_lv_bus', **h)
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
            if d['direct']:
                v = 1.0 + STATCOM_VK / 100.0 * (state or {}).get('q_statcom', 0.0) / q
                at, kv_s = _statcom_bay(pl, n, shore, kv_g, q, h), STATCOM_KV
                x = STATCOM_X * kv_s ** 2 / q
            pl.add('SSC0', f'owf_statcom_{n}', f'STATCOM {n} ±{q:g} Mvar', 'statcom', h, bus=at, r_ohm=round(x / 30, 5), x_ohm=round(x, 5),
                   set_vm_pu=round(v, 5), vm_internal_pu=1, va_internal_degree=0, controllable=True, q_max_mvar=q,
                   q_min_mvar=-q, in_service=True, dyn_statcom_enabled=True, **STATCOM_DYNAMICS)
        far = pl.bus(f'owf_oss_{n}', f'Offshore substation {c["oss"] + 1} {kv_e:g} kV, circuit {n}', kv_e, 'export_bus', **h)
        # from the shore to the sea; a piece without length is left out
        pieces = [(k, km) for k, km in (('land', c['land_km']), ('landfall', c['landfall_km']), ('sea', c['sea_km'])) if km > 0.001]
        words = {'land': 'Onshore', 'landfall': 'Landfall', 'sea': 'Offshore'}
        at = shore
        for j, (kind, km) in enumerate(pieces):
            if j == len(pieces) - 1:
                to = far
            else:
                to = pl.bus(f'owf_{"joint" if kind == "land" else "landfall_end"}_{n}',
                            f'{"Transition joint" if kind == "land" else "End of landfall"} {kv_e:g} kV, circuit {n}', kv_e, 'joint_bus',
                            piece=kind, **h)
            pl.line(f'owf_{kind}_{n}', f'{words[kind]} export cable {n} {d["cables"][kind]["name"]}', at, to, km, d['cables'][kind],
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
            pl.add('Static Generator', f'owf_eq_wt_{tag}', f'Equivalent wind turbine {tag}', 'wt', hs, bus=low,
                   **turbine_fields(tb, m, d['q_share'], sec['mw']))
    if full:
        _farm(pl, d, section_bus)
    return pl


def _farm(pl, d, section_bus):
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
        pl.add('Static Generator', f'owf_wt_{i}', t['name'], 'wt', h, bus=lv, **turbine_fields(tb, 1, d['q_share'], t['p_mw']))
    for i, s in enumerate(layout['sections'], 1):
        if s['normally_open']:
            continue
        cable = layout['cables'][s['cable']]
        ci, si = where[s['string']]
        end = section_bus[ci, si]
        pl.line(f'owf_array_cable_{i}', f'Array cable {i} {cable["name"]}', bus_of.get(s['to'], end), bus_of.get(s['from'], end),
                s['length_km'], cable, 'array_line', circuit=ci, section=si, string=s['string'], index=i - 1)


# ------------------------------------------------------------------------------------------ load flows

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
        self.curve = np.array([[r['p_mw'], r['q_min_mvar'], r['q_max_mvar']] for r in design['turbine']['q_curve']], float)
        shore = [self.bus['owf_poc' if design['direct'] else f'owf_onshore_{i + 1}'] for i in range(len(design['circuits']))]
        self.statcoms = np.array([pp.create_sgen(net, b, 0.0, 0.0, name=f'statcom_{i + 1}') for i, b in enumerate(shore)])
        self.controlled = [i for i, n in net.trafo.name.items() if n.startswith(('owf_trafo_onshore', 'owf_trafo_offshore'))]
        self.poc = int(net.ext_grid.bus.iloc[0])
        self.solved, self.guess = False, {}

    def q_limits(self, output, share=1.0):
        """Reactive capability of every turbine at the given output (per unit)."""
        p_rated = self.design['turbine']['p_mw']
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
        fresh = False
        for step in range(8):
            self._runpp()
            if not 0.75 < net.res_bus.vm_pu.min() or net.res_bus.vm_pu.max() > 1.3:
                self.solved = False             # the solution at the wrong side of the voltage collapse
                if not fresh and net.trafo.loc[self.controlled, 'tap_pos'].any():
                    fresh = True                # taps left from another case can cause it
                    net.trafo.loc[self.controlled, 'tap_pos'] = 0
                    continue
                raise self.pp.LoadflowNotConverged('voltages far outside the operating range')
            if not move_taps or not self._move_taps():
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

    def _move_taps(self):
        net, moved = self.net, False
        for i in self.controlled:
            t = net.trafo.loc[i]
            dv = float(net.res_bus.vm_pu.at[t.lv_bus]) - 1.0
            step = t.tap_step_percent / 100.0
            if abs(dv) <= 0.65 * step:
                continue
            new = min(max(t.tap_pos + (round(dv / step) or math.copysign(1, dv)), t.tap_min), t.tap_max)
            if new != t.tap_pos:
                net.trafo.at[i, 'tap_pos'] = new
                moved = True
        return moved

    def loading(self):
        """Highest loading (%) of the export cables, the array cables and the transformers."""
        net = self.net
        lines, trafos = net.res_line.loading_percent, net.res_trafo.loading_percent
        out = {'export': 0.0, 'sea': 0.0, 'landfall': 0.0, 'land': 0.0, 'statcom': 0.0, 'array': 0.0, 'grid': 0.0, 'trafo_off': 0.0, 'trafo_on': 0.0, 'trafo_wt': 0.0}
        for i, name in net.line.name.items():
            key = 'array' if name.startswith('owf_array') else 'grid' if name.startswith('owf_grid') else 'export'
            if not name.startswith('owf_collector'):
                out[key] = max(out[key], float(lines.at[i]))
                if key == 'export':
                    piece = name.split('_')[1]
                    out[piece] = max(out[piece], float(lines.at[i]))
        for i, name in net.trafo.name.items():
            key = 'statcom' if 'statcom' in name else 'trafo_on' if 'onshore' in name else 'trafo_off' if 'offshore' in name else 'trafo_wt'
            out[key] = max(out[key], float(trafos.at[i]))
        return out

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

    def losses(self):
        """MW per group of equipment in the solved load flow."""
        net, out = self.net, {}
        for i, name in net.line.name.items():
            key = name.split('_')[1]
            key = {'collector': 'array'}.get(key, key)
            out[key] = out.get(key, 0.0) + float(net.res_line.pl_mw.at[i])
        for i, name in net.trafo.name.items():
            key = 'statcom' if 'statcom' in name else 'trafo_on' if 'onshore' in name else 'trafo_off' if 'offshore' in name else 'trafo_wt'
            out[key] = out.get(key, 0.0) + float(net.res_trafo.pl_mw.at[i])
        out['shunts'] = float(net.res_shunt.p_mw.sum()) if len(net.shunt) else 0.0
        return out

    def state(self):
        net = self.net
        return {'q_statcom': float(net.sgen.q_mvar.loc[self.statcoms].mean()),
                'taps': {n: int(net.trafo.tap_pos.at[i]) for i, n in net.trafo.name.items()},
                'vm': {n: float(net.res_bus.vm_pu.at[b]) for n, b in self.bus.items()}}
