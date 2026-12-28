"""PowerFactory export (powerfactory_export.py): the DGS file is read back with pandapower's PowerFactory converter, which knows the
attribute names of PowerFactory, and the network must give the same data, load flow and short-circuit currents.
PowerFactory itself is not needed. When PowSyBl (pypowsybl) is installed, it reads the file as well.

Run: python samples/test_powerfactory_export.py
"""
import contextlib
import io
import inspect
import json
import logging
import math
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import pandapower as pp
import pandapower.shortcircuit as sc
import pandapower.converter.powerfactory.pp_import_functions as reader

import powerfactory_export as pfx

failed = 0


def ok(name, value, detail=''):
    global failed
    if not value:
        failed += 1
        print(f'FAIL {name}' + (f': {detail}' if detail != '' else ''))


def near(name, a, b, tol):
    ok(name, abs(a - b) <= tol, f'expected {b}, got {a}')


# ---------------------------------------------------------------------------------- PowerFactory objects made from a DGS file

# attributes every PowerFactory object of these classes has, with PowerFactory's value when the file does not set them
DEFAULTS = {
    '*': {'desc': [], 'for_name': '', 'chr_name': '', 'sernum': '', 'pQlimType': None, 'cpSite': None, 'outserv': 0, 'iTaps': 0},
    'ElmTerm': {'GPSlat': 0.0, 'GPSlon': 0.0}, 'ElmNet': {'fold_id': None}, 'ElmLne': {'inAir': 0, 'Top': 20.0}, 'TypLne': {'InomAir': 0.0, 'qurs': 0.0, 'alpha': 0.00403},
    'ElmTr2': {'ratfac': 1.0, 'nntap2': 0, 'i_cont': 0}, 'TypTr2': {'itapch2': 0, 'itapzdep': 0, 'itrdr': 0.5, 'itrdl': 0.5, 'zx0hl_h': 0.5, 'tap_side': 0},
    'ElmTr3': {f'ratfac_{k}': 1.0 for k in 'hml'},
    'TypTr3': {**{f'du3tp_{k}': 0.0 for k in 'hml'}, **{f'ph3tr_{k}': 0.0 for k in 'hml'}, **{f'n3tp0_{k}': 0 for k in 'hml'},
               **{f'n3tmn_{k}': 0 for k in 'hml'}, **{f'n3tmx_{k}': 0 for k in 'hml'}, 'itapzdep': 0},
    'ElmGenstat': {'c_pstac': None, 'pQlimType': None, 'ip_ctrl': 0, 'aCategory': '', 'ddroop': 0.0, 'Pmin_uc': 0.0, 'Pmax_uc': 9999.0, 'iqtype': 0}, 'ElmSym': {'c_pstac': None, 'pQlimType': None, 'Pmin_uc': 0.0, 'Pmax_uc': 9999.0, 'aCategory': ''},
    'ElmXnet': {'pgini': 0.0, 'qgini': 0.0}, 'ElmShnt': {'rrea': 0.0, 'xrea': 0.0, 'bcap': 0.0, 'gparac': 0.0, 'rpara': 0.0},
    'StaSwitch': {'isclosed': 1, 'cDisplayName': ''}, 'ElmLod': {'i_sym': 0},
}


class PfObject:
    """One object of the file with the few methods of PowerFactory's Python interface the converter calls."""

    def __init__(self, cls, data, world):
        self._cls, self._data, self._world = cls, data, world

    def _value(self, name):
        cls, data = self._cls, self._data
        w = 2 * math.pi * data.get('frnom', 50.0)
        derived = {
            ('TypLne', 'cline'): lambda: data['bline'] / w, ('TypLne', 'cline0'): lambda: data['bline0'] / w,
            ('TypTr2', 'uktrr'): lambda: data['pcutr'] / 10.0 / data['strn'],
            ('TypTr2', 'vecgrp'): lambda: data['tr2cn_h'] + data['tr2cn_l'].lower() + str(data['nt2ag'])[:1],
            ('TypTr3', 'vecgrp'): lambda: data['tr3cn_h'] + data['tr3cn_m'].lower() + '0' + data['tr3cn_l'].lower() + '0',
            ('TypTr3', 'uktrr3_h'): lambda: data['pcut3_h'] / 10.0 / min(data['strn3_h'], data['strn3_m']),
            ('TypTr3', 'uktrr3_m'): lambda: data['pcut3_m'] / 10.0 / min(data['strn3_m'], data['strn3_l']),
            ('TypTr3', 'uktrr3_l'): lambda: data['pcut3_l'] / 10.0 / min(data['strn3_h'], data['strn3_l']),
            ('ElmSym', 'cQ_min'): lambda: data['q_min'] * self.typ_id.sgn, ('ElmSym', 'cQ_max'): lambda: data['q_max'] * self.typ_id.sgn,
            ('ElmGenstat', 'cQ_min'): lambda: data['q_min'] * data['sgn'] if data.get('q_min') is not None else -9999.0,
            ('ElmGenstat', 'cQ_max'): lambda: data['q_max'] * data['sgn'] if data.get('q_max') is not None else 9999.0,
            ('ElmShnt', 'Qact'): lambda: 0.0, ('TypLod', 'cP'): lambda: 1 - data['aP'] - data['bP'], ('TypLod', 'cQ'): lambda: 1 - data['aQ'] - data['bQ'],
        }.get((cls, name))
        if name in ('cap_P', 'cap_Qmn', 'cap_Qmx'):
            return [data[f'{name}:{i}'] for i in range(data[f'{name}:SIZEROW'])]
        if data.get(name) is not None:
            return data[name]
        if derived:
            return derived()
        for c in (cls, '*'):
            if name in DEFAULTS.get(c, {}):
                return DEFAULTS[c][name]
        raise AttributeError(f'{cls} has no {name}')

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        if name in ('Grid', 'cpGrid'):
            return self._world['grid']
        return self._value(name)

    def HasAttribute(self, name):
        try:
            self.GetAttribute(name)
            return True
        except AttributeError:
            return False

    def GetAttribute(self, name):
        name = name[2:] if name[:2] == 'e:' else name
        return self.typ_id._value(name[2:]) if name[:2] == 't:' else self._value(name)

    GetAttributeUnit = staticmethod(lambda name: 'MW')
    HasResults = staticmethod(lambda *a: False)

    def GetClassName(self):
        return self._cls

    def GetCubicle(self, side):
        return self._world['cubicles'].get((id(self), side))

    def GetNode(self, side):
        cub = self.GetCubicle(side)
        return cub.fold_id if cub else None

    def GetContents(self, pattern):
        return [s for s in self._world['classes'].get('StaSwitch', []) if s.fold_id is self]


def read_dgs(text):
    """All objects of a DGS file by class, with references resolved."""
    classes, by_id, head, cls = {}, {}, None, None
    assert text.isascii() and '\r\n' in text
    for line in text.split('\r\n'):
        if line.startswith('$$'):
            cls, *head = line[2:].split(';')
            head = [(h[:h.rindex('(')], h[h.rindex('(') + 1]) for h in head]
        elif line.strip():
            cells = line[2:].split(';')
            assert len(cells) == len(head), f'{cls}: {len(cells)} cells, {len(head)} columns: {line}'
            data = {k: None if c == '' else float(c) if t == 'r' else int(c) if t in 'ip' else c for (k, t), c in zip(head, cells)}
            if cls != 'General':
                o = PfObject(cls, data, None)
                classes.setdefault(cls, []).append(o)
                assert int(data['ID']) not in by_id, 'two objects with one number'
                by_id[int(data['ID'])] = o
                data['_refs'] = [k for k, t in head if t == 'p']
    world = {'classes': classes, 'cubicles': {}, 'grid': classes['ElmNet'][0]}
    for o in by_id.values():
        o._world = world
        for k in o._data.pop('_refs'):
            if o._data[k] is not None:
                o._data[k] = by_id[o._data[k]]                                          # a missing number is an error of the file
    for c in classes['StaCubic']:
        world['cubicles'][id(c.obj_id), c.obj_bus] = c
    for name, objects in classes.items():
        names = [o.loc_name for o in objects]
        assert all(len(n) <= 40 for n in names), name
        if name != 'StaSwitch' and name != 'StaCubic':
            assert len(set(names)) == len(names), f'{name}: names are not unique'
    return classes


def call(function, *args, **newer):
    """pandapower 3.3 added arguments to its converter: they are given where the installed version has them."""
    known = inspect.signature(function).parameters
    return function(*args, **{k: v for k, v in newer.items() if k in known})


def to_pandapower(classes):
    """The network pandapower's converter makes of the objects. It always has 50 Hz, with the capacitances scaled to it."""
    net = pp.create_empty_network(f_hz=50)
    for d in ('line_dict', 'trafo_dict', 'trafo3w_dict', 'impedance_dict', 'switch_dict', 'bus_dict', 'grf_map'):
        setattr(reader, d, {})
    dict_net = {'global_parameters': {'global_generation_scaling': 1.0, 'global_load_scaling': 1.0}}
    for table in ('switch', 'sgen', 'gen', 'load', 'ext_grid', 'trafo3w', 'line', 'trafo', 'bus'):
        net[f'res_{table}'] = net[f'res_{table}'].astype(object)
    get = classes.get
    for o in get('ElmTerm', []):
        call(reader.create_pp_bus, net, o, 'GPS', False, export_pf_ZoneArea=False)
    for o in get('ElmXnet', []):
        call(reader.create_ext_net, net, o, False, False, multiplier=1.0, is_definite_ext_grid=False)
    for o in get('ElmLne', []):
        (a, b), _ = reader.get_connection_nodes(net, o, 2)
        lid = reader.create_line_normal(net, o, a, b, o.loc_name, o.nlnum, False, True)
        net.line.at[lid, 'g_us_per_km'] = o.typ_id.gline                # the converter leaves it out; the name is that of PowSyBl's samples
        reader.create_connection_switches(net, o, 2, 'l', (a, b), (lid, lid))
    for o in get('ElmTr2', []):
        reader.create_trafo(net, o, export_controller=False)
    for o in get('ElmTr3', []):
        reader.create_trafo3w(net, o)
    for o in get('ElmGenstat', []):
        reader.create_sgen_genstat(net, o, False, 'pgini', dict_net, False, False)
    for o in get('ElmSym', []):
        reader.create_sgen_sym(net, o, False, 'pgini', dict_net, False)
    for o in get('ElmLod', []):
        reader.create_pp_load(net, o, 'plini', dict_net, False)
    for o in get('ElmShnt', []):
        reader.create_pp_shunt(net, o)
    for o in get('ElmZpu', []):
        reader.create_zpu(net, o)
    for o in get('ElmCoup', []):
        reader.create_coup(net, o)
    return net


def solve(net):
    pp.runpp(net, calculate_voltage_angles=True, enforce_q_lims=False, init='dc')
    return net.res_bus.vm_pu


# --------------------------------------------------------------------------------------------------- cases

def every_element():
    """A network with every kind of element, off-nominal taps, open ends and voltage-dependent loads."""
    net = pp.create_empty_network(f_hz=60)
    bus = {k: pp.create_bus(net, kv, name=k) for k, kv in (('Grid 220 kV', 220), ('Łódź 110 kV', 110), ('MV; "A"', 20), ('MV B', 20), ('Tertiary', 10), ('Far', 110),
                                                         ('Zed', 110), ('Coupled', 20), ('Gen', 15), ('PV bus', 20))}
    b = list(bus.values())
    pp.create_ext_grid(net, b[0], vm_pu=1.02, va_degree=3, name='Grid', s_sc_max_mva=5000, s_sc_min_mva=2000, rx_max=0.08, rx_min=0.1, x0x_max=1.3, r0x0_max=0.2, x0x_min=1.5, r0x0_min=0.25)
    pp.create_transformer3w_from_parameters(net, b[0], b[1], b[4], 220, 115, 10.5, 100, 100, 30, 10.5, 6.5, 17.5, 0.3, 0.25, 0.4, 40, 0.1, shift_mv_degree=0, shift_lv_degree=330,
                                            tap_side='hv', tap_step_percent=1.25, tap_pos=3, tap_neutral=0, tap_min=-8, tap_max=8, tap_changer_type='Ratio', name='T3', vector_group='YNynd',
                                            vk0_hv_percent=10, vk0_mv_percent=6, vk0_lv_percent=17, vkr0_hv_percent=0.3, vkr0_mv_percent=0.2, vkr0_lv_percent=0.4)
    line = dict(r_ohm_per_km=0.06, x_ohm_per_km=0.18, c_nf_per_km=160, max_i_ka=0.6, r0_ohm_per_km=0.2, x0_ohm_per_km=0.12, c0_nf_per_km=130, g_us_per_km=0.5, endtemp_degree=90)
    pp.create_line_from_parameters(net, b[1], b[5], 25, name='Cable line 1 3x1x800', parallel=2, df=0.9, **line)
    pp.create_line_from_parameters(net, b[1], b[5], 26, name='Cable line 2 3x1x800', **line)
    pp.create_line_from_parameters(net, b[5], b[1], 27, name='Spare', in_service=True, **line)
    pp.create_switch(net, b[5], 2, et='l', closed=False)
    two = dict(sn_mva=40, vn_hv_kv=112, vn_lv_kv=21, vk_percent=11, vkr_percent=0.45, pfe_kw=25, i0_percent=0.08, vector_group='YNd', shift_degree=330, tap_neutral=1, tap_min=-9, tap_max=9,
               tap_step_percent=1.5, tap_step_degree=0, tap_changer_type='Ratio', vk0_percent=10, vkr0_percent=0.4, mag0_percent=90, mag0_rx=0.3, si0_hv_partial=0.5)
    pp.create_transformer_from_parameters(net, b[1], b[2], name='T2 hv tap', tap_side='hv', tap_pos=-3, parallel=2, **two)
    pp.create_transformer_from_parameters(net, b[5], b[3], name='T2 lv tap', tap_side='lv', tap_pos=4, **two)
    pp.create_transformer_from_parameters(net, b[5], b[8], sn_mva=30, vn_hv_kv=110, vn_lv_kv=15, vk_percent=12, vkr_percent=0.4, pfe_kw=20, i0_percent=0.1, name='Gen trafo', vector_group='YNd',
                                          shift_degree=150, vk0_percent=11, vkr0_percent=0.4, mag0_percent=100, mag0_rx=0, si0_hv_partial=0.5)
    pp.create_gen(net, b[8], p_mw=18, vm_pu=1.03, sn_mva=25, name='G1', min_q_mvar=-8, max_q_mvar=12, xdss_pu=0.18, rdss_ohm=0.05, cos_phi=0.8, vn_kv=15)
    pp.create_sgen(net, b[9], p_mw=10, q_mvar=-2, sn_mva=12, scaling=0.8, name='PV plant', k=1.2)
    pp.create_storage(net, b[2], p_mw=-4, max_e_mwh=10, q_mvar=1, sn_mva=5, name='BESS')
    pp.create_load(net, b[2], p_mw=20, q_mvar=6, name='Load 1', scaling=0.9)
    pp.create_load(net, b[3], p_mw=12, q_mvar=3, name='Load 1', const_z_p_percent=40, const_i_p_percent=20, const_z_q_percent=40, const_i_q_percent=20)
    pp.create_load(net, b[4], p_mw=5, q_mvar=1, name='Off', in_service=False)
    pp.create_shunt(net, b[1], q_mvar=15, p_mw=0.05, vn_kv=115, name='Reactor', step=2, max_step=3)
    pp.create_shunt(net, b[2], q_mvar=-6, p_mw=0.02, vn_kv=20, name='Capacitor', step=1, max_step=2)
    pp.create_impedance(net, b[5], b[6], 0.002, 0.03, 100, name='Reactor in series', rtf_pu=0.003, xtf_pu=0.032, rft0_pu=0.004, xft0_pu=0.05, rtf0_pu=0.004, xtf0_pu=0.05)
    pp.create_load(net, b[6], p_mw=8, q_mvar=2, name='Load Z')
    pp.create_switch(net, b[2], b[7], et='b', closed=True, type='LBS', name='Coupler')
    pp.create_load(net, b[7], p_mw=3, q_mvar=1, name='Load C')
    pp.create_line_from_parameters(net, b[7], b[9], 3, name='To PV', type='ol', **{**line, 'c_nf_per_km': 9, 'g_us_per_km': 0})
    pp.create_motor(net, b[7], pn_mech_mw=1.0, cos_phi=0.85, efficiency_percent=95, loading_percent=80, name='Pump')
    # on a busbar of its own: pandapower averages the voltage dependence of several loads at one busbar
    pp.create_ward(net, b[4], 1.0, 0.3, 0.5, 0.2, name='Ward')
    return net


def elements():
    net = every_element()
    ex = pfx.Export(net, project='Test')
    text = ex.run({})
    classes = read_dgs(text)
    back = to_pandapower(classes)
    want, got = solve(net), solve(back)
    for i in net.bus.index:
        near(f'voltage of {net.bus.name.at[i]}', got.at[i], want.at[i], 2e-6)
    near('P of the grid', back.res_ext_grid.p_mw.iloc[0], net.res_ext_grid.p_mw.iloc[0], 1e-3)
    near('Q of the grid', back.res_ext_grid.q_mvar.iloc[0], net.res_ext_grid.q_mvar.iloc[0], 1e-3)
    near('generator Q', back.res_gen.q_mvar.iloc[0], net.res_gen.q_mvar.iloc[0], 1e-3)
    near('generator limits', back.gen.max_q_mvar.iloc[0], 12, 1e-6)
    for i in net.trafo.index:
        near('transformer loading', back.res_trafo.loading_percent.at[i], net.res_trafo.loading_percent.at[i], 1e-3)
        for c in ('vk0_percent', 'vkr0_percent', 'mag0_percent', 'mag0_rx', 'shift_degree', 'parallel'):
            near(f'transformer {c}', back.trafo[c].at[i], net.trafo[c].at[i], 1e-9)
    near('tap of the three-winding transformer', back.trafo3w.tap_pos.at[0], 3, 0)
    near('line loading with derating and parallel circuits', back.res_line.loading_percent.at[0], net.res_line.loading_percent.at[0], 1e-3)
    ok('the open end of a line stays open', not back.switch[(back.switch.et == 'l') & (back.switch.element == 2)].closed.all())
    ok('lines with the same data share a type', len(classes['TypLne']) == 2, len(classes['TypLne']))
    ok('type named after the cable', classes['TypLne'][0].loc_name == '3x1x800', classes['TypLne'][0].loc_name)
    ok('names: ASCII, unique, no separators', [o.loc_name for o in classes['ElmTerm'][1:3]] == ['Lodz 110 kV', 'MV A'] and 'Load 1 (2)' in [o.loc_name for o in classes['ElmLod']])
    ok('every load has a type', all(o.HasAttribute('typ_id') for o in classes['ElmLod']))
    ok('notes on what is simplified', any('Motors' in n for n in ex.notes))

    # short circuit: positive and zero sequence of grid, lines and transformers
    for n in (net, back):
        for t in ('gen', 'sgen', 'storage', 'motor', 'load', 'ward', 'shunt'):
            n[t].drop(n[t].index, inplace=True)
        n.line['endtemp_degree'] = 90.0
        drop = list(n.trafo3w.index)
        n.trafo3w.drop(drop, inplace=True)                      # its zero sequence needs a vector group per pair; tested in the data below
        pp.create_ext_grid(n, 1, s_sc_max_mva=3000, s_sc_min_mva=1000, rx_max=0.1, rx_min=0.1, x0x_max=1.0, r0x0_max=0.1)
        if len(n.impedance):
            n.impedance.drop(n.impedance.index, inplace=True)
    for fault in ('3ph', '1ph'):
        ik = []
        for n in (net, back):
            sc.calc_sc(n, fault=fault, case='max', bus=[0, 1, 2, 5])
            ik.append(n.res_bus_sc.ikss_ka)
        for i in ik[0].index:
            near(f'{fault} current at {net.bus.name.at[i]}', ik[1].at[i], ik[0].at[i], 1e-4 * ik[0].at[i])
    t3, want3 = classes['TypTr3'][0], {'uk0hm': 10, 'uk0ml': 6, 'uk0hl': 17, 'ur0hm': 0.3, 'nt3ag_l': 11, 'nt3ag_m': 0}
    ok('zero sequence and clock of the three-winding transformer', all(abs(getattr(t3, k) - v) < 1e-9 for k, v in want3.items()))


def study():
    """The way of the app: payload in, file, comparison values and notes out. STATCOM, capability curves, coordinates."""
    f = {'in_service': True}
    data = {
        '1': dict(typ='Bus0', name='b1', id='b1', vn_kv=220, userFriendlyName='Connection point'), '2': dict(typ='Bus1', name='b2', id='b2', vn_kv=66, userFriendlyName='Array busbar'),
        '3': dict(typ='Bus2', name='b3', id='b3', vn_kv=66, userFriendlyName='Turbine ŁÓDŹ 1'),
        '4': dict(typ='External Grid0', name='g', id='g', bus='b1', vm_pu=1.0, va_degree=0, s_sc_max_mva=8000, s_sc_min_mva=4000, rx_max=0.1, rx_min=0.1, r0x0_max=0.1, x0x_max=1.0, userFriendlyName='TSO grid', **f),
        '5': dict(typ='Transformer0', name='t', id='t', hv_bus='b1', lv_bus='b2', sn_mva=200, vn_hv_kv=220, vn_lv_kv=66, vk_percent=12, vkr_percent=0.3, pfe_kw=80, i0_percent=0.05, vector_group='YNd',
                  vk0_percent=11, vkr0_percent=0.3, tap_side='hv', tap_neutral=0, tap_min=-9, tap_max=9, tap_step_percent=1.25, tap_pos=-2, tap_step_degree=0, parallel=1, discrete_tap_control=True,
                  vm_lower_pu=0.98, vm_upper_pu=1.02, control_side='lv', userFriendlyName='Transformer 200 MVA', **f),
        '6': dict(typ='Static Generator', name='w', id='w', bus='b3', p_mw=90, q_mvar=5, sn_mva=100, scaling=1, type='wye', k=1.1, rx=0.1, generator_type='current_source', lrc_pu=1, max_ik_ka=0, kappa=1.5,
                  current_source=True, reactive_capability_curve=True, curve_style='straightLineYValues', userFriendlyName='Wind farm',
                  q_capability_curve_json=json.dumps([dict(p_mw=0, q_min_mvar=-30, q_max_mvar=30), dict(p_mw=100, q_min_mvar=-25, q_max_mvar=33)]), **f),
        '7': dict(typ='SSC0', name='s', id='s', bus='b2', r_ohm=0.5, x_ohm=15, set_vm_pu=1.01, vm_internal_pu=1, va_internal_degree=0, controllable=True, q_max_mvar=60, q_min_mvar=-50, userFriendlyName='STATCOM', **f),
        '8': dict(typ='Shunt Reactor0', name='r', id='r', bus='b2', p_mw=0.03, q_mvar=20, vn_kv=66, step=1, max_step=1, userFriendlyName='Shunt reactor', **f),
        '9': dict(typ='Capacitor0', name='c', id='c', bus='b2', q_mvar=-10, loss_factor=0.003, vn_kv=66, step=1, max_step=1, userFriendlyName='Harmonic filter', **f),
        '10': dict(typ='Line0', name='l', id='l', busFrom='b2', busTo='b3', length_km=12, parallel=2, df=1, r_ohm_per_km=0.05, x_ohm_per_km=0.12, c_nf_per_km=300, g_us_per_km=0, r0_ohm_per_km=0.15,
                   x0_ohm_per_km=0.1, c0_nf_per_km=300, max_i_ka=0.8, type='cs', endtemp_degree=90, userFriendlyName='Array cable 1 3x800', **f),
    }
    with contextlib.redirect_stdout(io.StringIO()):
        out = pfx.export({'typ': 'PowerFactoryExport', 'frequency': '50', 'project': 'Bałtyk 90 MW', 'coordinates': {'b3': [54.9, 17.1], 'b1': 'x'}}, data)
    ok('the filter has a capacitive power', any('capacitor bank' in n for n in out['notes']))
    ok('file name', out['file_name'] == 'baltyk-90-mw', out['file_name'])
    classes = read_dgs(out['dgs'])
    g = {o.loc_name: o for o in classes['ElmGenstat']}
    ok('STATCOM holds the voltage', g['STATCOM'].av_mode == 'constv' and g['STATCOM'].usetp == 1.01 and abs(g['STATCOM'].q_max * g['STATCOM'].sgn - 60) < 1e-6 and abs(g['STATCOM'].q_min * g['STATCOM'].sgn + 50) < 1e-6)
    ok('capability curve', g['Wind farm'].pQlimType.cap_P == [0, 100] and g['Wind farm'].pQlimType.cap_Qmx == [30, 33] and g['Wind farm'].aCategory == 'wgen')
    tr, typ = classes['ElmTr2'][0], classes['TypTr2'][0]
    ok('star-delta gets an odd clock number', typ.nt2ag == 11 and any('clock' in n for n in out['notes']))
    ok('voltage control of the transformer', tr.ntrcn == 1 and tr.usp_low == 0.98 and tr.usp_up == 1.02 and tr.t2ldc == 1)
    where = {o.loc_name: (o._data['GPSlat'], o._data['GPSlon']) for o in classes['ElmTerm']}
    ok('coordinates', where['Turbine LODZ 1'] == (54.9, 17.1) and where['Connection point'] == (None, None), where)
    back = to_pandapower(classes)
    solve(back)
    near('P of the grid', back.res_ext_grid.p_mw.iloc[0], out['check']['grid_p_mw'], 2e-3)
    near('Q of the grid', back.res_ext_grid.q_mvar.iloc[0], out['check']['grid_q_mvar'], 0.02)
    near('highest voltage', back.res_bus.vm_pu.max(), out['check']['vm_max'], 2e-5)
    rows = [r.split(';') for r in out['check_csv'].strip().split('\r\n')]
    ok('comparison table', all(len(r) == 4 for r in rows) and ['Turbine LODZ 1', 'Voltage'] in [r[:2] for r in rows])
    ok('names of the table are those of the file', {r[0] for r in rows if r[1] == 'Loading'} == {'Array cable 1 3x800', 'Transformer 200 MVA'})
    try:
        pfx.export({'frequency': 50}, {'1': data['4']})
        ok('a diagram without busbars is refused', False)
    except ValueError as err:
        ok('a diagram without busbars is refused', 'no busbars' in str(err))
    powsybl(out)


def operating_point():
    """What the load flow decides goes into the file: reactive power, steps, the reference machine; loops keep their phase shift."""
    # a transformer in parallel with one of the same group may get a proper clock number; one in a loop with a line may not
    for loop in (False, True):
        net = pp.create_empty_network()
        b = [pp.create_bus(net, kv, name=f'B{i}') for i, kv in enumerate((110, 20, 110))]
        pp.create_ext_grid(net, b[0], name='G', s_sc_max_mva=1000, rx_max=0.1)
        t = dict(sn_mva=40, vn_hv_kv=110, vn_lv_kv=20, vk_percent=11, vkr_percent=0.4, pfe_kw=20, i0_percent=-0.1, vector_group='Dyn', shift_degree=0, vk0_percent=0, vkr0_percent=0)
        for hv in (b[0], b[0], b[2]):
            pp.create_transformer_from_parameters(net, hv, b[1], name='T', **t)
        pp.create_line_from_parameters(net, b[0], b[2], 10, 0.1, 0.3, 10, 0.5, name='L')
        if loop:                                        # a second way from 110 kV to 20 kV without a phase shift
            pp.create_impedance(net, b[2], b[1], 0.01, 0.1, 100, name='Z')
        pp.create_load(net, b[1], 10, 2, name='Load')
        ex = pfx.Export(net)
        classes = read_dgs(ex.run({}))
        ok(f'clock number with loop={loop}', {o.nt2ag for o in classes['TypTr2']} == ({0} if loop else {11}), [o.nt2ag for o in classes['TypTr2']])
        back = to_pandapower(classes)
        near(f'voltage with loop={loop}', solve(back).at[1], solve(net).at[1], 1e-6)
        # pandapower_fixes: a negative no-load current supplies reactive power, here sqrt(0.04^2 - 0.02^2) Mvar each
        ok('charging is a capacitor at each side, zero sequence is there', classes['TypTr2'][0].uk0tr == 11
           and 0 < classes['TypTr2'][0].curmg < 0.0501 and len(classes['ElmShnt']) == 6)
        near('charging', sum(c.qcapn for c in classes['ElmShnt']), 3 * (0.04 ** 2 - 0.02 ** 2) ** 0.5, 1e-6)
    f = {'in_service': True}
    # an island: the largest machine is the reference, as in the load flow; a generator without a rating gets one
    data = {
        '1': dict(typ='Bus0', name='b1', id='b1', vn_kv=20, userFriendlyName='A'), '2': dict(typ='Bus1', name='b2', id='b2', vn_kv=20, userFriendlyName='B'),
        '3': dict(typ='Generator', name='g1', id='g1', bus='b1', p_mw=5, vm_pu=1.0, sn_mva=0, scaling=1, vn_kv=20, xdss_pu=0.2, rdss_ohm=0.01, cos_phi=0.85, pg_percent=0, power_station_trafo=0, userFriendlyName='Small', **f),
        '4': dict(typ='Generator', name='g2', id='g2', bus='b2', p_mw=9, vm_pu=1.0, sn_mva=20, scaling=1, vn_kv=20, xdss_pu=0.2, rdss_ohm=0.01, cos_phi=0.85, pg_percent=0, power_station_trafo=0, userFriendlyName='Large', **f),
        '5': dict(typ='Line0', name='l', id='l', busFrom='b1', busTo='b2', length_km=2, parallel=1, df=1, r_ohm_per_km=0.1, x_ohm_per_km=0.3, c_nf_per_km=10, g_us_per_km=0, r0_ohm_per_km=0.3, x0_ohm_per_km=0.9,
                  c0_nf_per_km=10, max_i_ka=0.5, type='ol', userFriendlyName='Line', **f),
        '6': dict(typ='Load0', name='d', id='d', bus='b2', p_mw=12, q_mvar=4, const_z_percent=0, const_i_percent=0, sn_mva=0, scaling=1, type='wye', userFriendlyName='Load', **f),
        '7': dict(typ='PVSystem1ph', name='x', id='x', bus='b2', userFriendlyName='Other'),
    }
    with contextlib.redirect_stdout(io.StringIO()):
        out = pfx.export({'frequency': 50}, data)
    g = {o.loc_name: o for o in read_dgs(out['dgs'])['ElmSym']}
    ok('reference machine of an island', (g['Small'].ip_ctrl, g['Large'].ip_ctrl) == (0, 1) and any('reference' in n for n in out['notes']))
    ok('a generator without a rating gets one that fits', 5 <= g['Small'].typ_id.sgn < 12, g['Small'].typ_id.sgn)
    ok('elements that are left out are named', any('PVSystem1ph' in n for n in out['notes']), out['notes'])
    # a reactor whose step follows the power of a line: the file has the step of the load flow
    net = pp.create_empty_network()
    solved = pp.create_empty_network()
    for n, step in ((net, 1), (solved, 0)):
        pp.create_shunt(n, pp.create_bus(n, 220), 100, step=step, max_step=1)
    ok('steps of the load flow', pfx._positions(net, solved) and net.shunt.step.at[0] == 0)


def hvdc_link():
    """An offshore grid behind an HVDC link: the converters are in the file as the AC networks see them."""
    on = {'in_service': 'true'}
    data = {str(i): e for i, e in enumerate([
        dict(typ='Bus0', name='sea', id='sea', vn_kv=66, userFriendlyName='Platform'), dict(typ='Bus1', name='shore', id='shore', vn_kv=400, userFriendlyName='Shore'),
        dict(typ='DC Bus0', name='dc1', id='dc1', vn_kv=640, userFriendlyName='DC sea', **on), dict(typ='DC Bus1', name='dc2', id='dc2', vn_kv=640, userFriendlyName='DC shore', **on),
        dict(typ='External Grid0', name='grid', id='grid', bus='shore', vm_pu=1.0, va_degree=0, s_sc_max_mva=20000, s_sc_min_mva=8000, rx_max=0.1, rx_min=0.1, x0x_max=1, r0x0_max=0.1, userFriendlyName='Grid', **on),
        dict(typ='Static Generator0', name='farm', id='farm', bus='sea', p_mw=500, q_mvar=0, sn_mva=550, scaling=1, type='WT', k=1.1, rx=0.1, generator_type='current_source', lrc_pu=0, max_ik_ka=0, kappa=1.5, current_source='true', userFriendlyName='Farm', **on),
        dict(typ='VSC0', name='c1', id='c1', bus='sea', bus_dc='dc1', control_mode_ac='slack', control_value_ac=1.01, control_mode_dc='p_mw', control_value_dc=0, r_ohm=0.03, x_ohm=0.8, r_dc_ohm=0.01, pl_dc_mw=1, userFriendlyName='Sea converter', **on),
        dict(typ='VSC1', name='c2', id='c2', bus='shore', bus_dc='dc2', control_mode_ac='q_mvar', control_value_ac=-50, control_mode_dc='vm_pu', control_value_dc=1, r_ohm=1, x_ohm=30, r_dc_ohm=0.01, pl_dc_mw=1, userFriendlyName='Shore converter', **on),
        dict(typ='Line0', name='cable', id='cable', busFrom='dc1', busTo='dc2', length_km=100, parallel=1, df=1, r_ohm_per_km=0.02, x_ohm_per_km=0, c_nf_per_km=0, max_i_ka=1.5, userFriendlyName='DC cable', **on)])}
    with contextlib.redirect_stdout(io.StringIO()):
        out = pfx.export({'frequency': 50}, data)
    back = to_pandapower(read_dgs(out['dgs']))
    solve(back)
    delivered = -back.res_ext_grid.p_mw[back.ext_grid.name == 'Grid'].sum()
    ok('HVDC: power arrives on land less the losses of the link', 480 < delivered < 499, delivered)
    near('HVDC: power of the grid as in Electrisim', -delivered, out['check']['grid_p_mw'], 1e-3)
    ok('HVDC: the converter at sea forms the grid', list(back.ext_grid.vm_pu[back.ext_grid.name == 'Sea converter']) == [1.01], back.ext_grid)
    ok('HVDC: notes', any('DC side is not in the file: 2 DC busbars and 1 DC cables' in n for n in out['notes']) and not any(n.startswith('NOT in the file') for n in out['notes']), out['notes'])


def powsybl(out):
    """The same file read by PowSyBl (its release skips external grids, so the grid is a generator in a copy)."""
    try:
        import pypowsybl as pw
    except ImportError:
        print('PowSyBl is not installed: the second reader is skipped')
        return
    import tempfile
    text = out['dgs']
    i = text.index('$$ElmXnet')
    j = text.index('$$', i + 2)
    head, row = text[i:j].strip().split('\r\n')[:2]
    c = dict(zip(head.split(';')[1:], row.strip().split(';')))
    grid = f"$$ElmSym;ID(a:40);loc_name(a:40);fold_id(p);ngnum(i);pgini(r);qgini(r);usetp(r);av_mode(a:10);ip_ctrl(i)\r\n  {c['ID(a:40)']};GRID;{c['fold_id(p)']};1;0;0;{c['usetp(r)']};constv;1\r\n\r\n"
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'net.dgs')
        with open(path, 'w', newline='') as f:
            f.write(text[:i] + grid + text[j:])
        net = pw.network.load(path)
    r = pw.loadflow.run_ac(net, pw.loadflow.Parameters(distributed_slack=False, use_reactive_limits=False, read_slack_bus=True,
                                                    provider_parameters={'newtonRaphsonConvEpsPerEq': '1e-9'}))[0]
    ok('PowSyBl: converged', r.status.name == 'CONVERGED')
    near('PowSyBl: P of the grid', r.slack_bus_results[0].active_power_mismatch, out['check']['grid_p_mw'], 0.05)
    b = net.get_bus_breaker_view_buses()
    v = b.v_mag / b.voltage_level_id.map(net.get_voltage_levels().nominal_v)
    near('PowSyBl: highest voltage', v.max(), out['check']['vm_max'], 3e-4)


def endpoint():
    """The server passes the reason of a failed export on to the user."""
    try:
        import app
    except ImportError as exc:
        print(f'The server cannot be started here ({exc}): its error message is not checked')
        return
    import gzip
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        answer = app.app.test_client().post('/', json={'powerfactory_export_params': {'typ': 'PowerFactoryExport'}})
    text = answer.data if answer.data[:2] != b'\x1f\x8b' else gzip.decompress(answer.data)
    message = json.loads(text).get('error', '')
    ok('a failed export gives its reason', answer.status_code == 200 and message and 'traceback' not in message, f'{answer.status_code} {message}')


if __name__ == '__main__':
    logging.disable(logging.WARNING)
    warnings.simplefilter('ignore')
    for case in (elements, study, operating_point, hvdc_link, endpoint):
        case()
    print('PowerFactory export: ' + (f'{failed} failed' if failed else 'all checks passed'))
    sys.exit(1 if failed else 0)
