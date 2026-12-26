# -*- coding: utf-8 -*-
"""Export as PSS/E RAW and MATPOWER case (bus_branch_export.py): read back, both give the voltages of the load flow, and the
self-check notices what a file lacks. (Compared with PowSyBl, ANDES and PYPOWER during development.)

Run:  python samples/test_network_file_exports.py
"""
import contextlib
import gzip
import io
import json
import os
import re
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
warnings.filterwarnings('ignore')

import app as application  # noqa: E402
import numpy as np  # noqa: E402
import pandapower as pp  # noqa: E402
import pandapower.networks as nw  # noqa: E402

import bus_branch_export as ex  # noqa: E402
import matpower_import as mp  # noqa: E402
import psse_import as px  # noqa: E402


def check(name, condition, detail=''):
    assert condition, f'{name}: {detail}'
    print(f'  ok  {name}')


def solve(net):
    with contextlib.redirect_stdout(io.StringIO()):
        pp.runpp(net, calculate_voltage_angles=True, init='dc', max_iteration=30)
    return net


def everything():
    """One of each kind, with the awkward cases: taps on both sides, open ends, a coupler, parts of loads that go with the voltage."""
    net = pp.create_empty_network()
    main, second, a, b, lv, end, dead = (pp.create_bus(net, kv, name=name) for kv, name in (
        (110, 'Main'), (110, 'Second'), (20, 'MV A'), (20, 'MV B'), (10, 'LV'), (20, "O'Hara 50% / north"), (20, 'Dead')))
    pp.create_ext_grid(net, main, 1.02, 5., s_sc_max_mva=2000, rx_max=.1, name='Grid')
    pp.create_switch(net, main, second, 'b', name='Coupler')
    pp.create_line_from_parameters(net, main, second, 10, .1, .4, 9, .6, g_us_per_km=.2, name='Loop')
    pp.create_transformer_from_parameters(net, second, a, 40, 110, 21, .4, 12, 30, .2, shift_degree=150, tap_side='hv', tap_neutral=0, tap_min=-9, tap_max=9, tap_step_percent=1.5, tap_pos=3,
                                          tap_changer_type='Ratio', vector_group='YNd5', name='T1')
    pp.create_transformer3w_from_parameters(net, second, b, lv, 110, 20, 10, 60, 40, 30, 11, 9, 7, .35, .3, .25, 35, .15, shift_mv_degree=30, shift_lv_degree=0, tap_side='mv', tap_neutral=0,
                                            tap_min=-5, tap_max=5, tap_step_percent=2, tap_pos=-2, tap_changer_type='Ratio', name='T2')
    pp.create_line_from_parameters(net, a, end, 8, .2, .35, 250, .3, df=.9, parallel=2, name='Cable 1')
    open_cable = pp.create_line_from_parameters(net, b, end, 6, .2, .35, 250, .3, name='Cable 2')
    pp.create_switch(net, end, open_cable, 'l', closed=False)
    pp.create_load(net, end, 5, 2, const_z_p_percent=30, const_i_p_percent=20, const_z_q_percent=50, const_i_q_percent=10, name='Town', scaling=.9)
    pp.create_load(net, end, 1, .3, name='Farm')
    pp.create_load(net, lv, 3, 1, in_service=False, name='Off')
    pp.create_sgen(net, b, 4, .5, name='PV')
    pp.create_storage(net, lv, 2, 5, q_mvar=-.4, name='Battery')
    pp.create_gen(net, lv, 6, 1.01, min_q_mvar=-9, max_q_mvar=9, sn_mva=8, name='G')
    pp.create_shunt(net, a, -3, .02, step=2, name='Bank', vn_kv=21)
    pp.create_ward(net, a, 1, .5, .7, -.2, name='Ward')
    pp.create_xward(net, b, 1, .2, .3, .1, .1, 2.5, 1.0, name='Neighbour')
    pp.create_impedance(net, a, b, .02, .25, 20, name='Reactor')
    pp.create_motor(net, lv, .5, .85, efficiency_percent=95, name='Pump')
    spare = pp.create_transformer_from_parameters(net, second, a, 25, 110, 20, .4, 10, 20, .2, name='Spare')
    pp.create_switch(net, a, spare, 't', closed=False)
    pp.create_dcline(net, a, b, 1.5, 1., .02, 1.0, 1.0, min_q_from_mvar=-3, max_q_from_mvar=3, min_q_to_mvar=-3, max_q_to_mvar=3, name='Link')
    pp.create_poly_cost(net, 0, 'gen', cp1_eur_per_mw=20, cp2_eur_per_mw2=.1, cp0_eur=5)
    assert dead == 6
    return net


def worst(model, back):
    """Largest difference of the voltages in pu and of the angles in degrees, by the number of the busbar."""
    at = back.electrisim_numbers
    pairs = [(b, at[b.number]) for b in model.at.values() if b.alive]
    first, other = pairs[0]
    turn = back.res_bus.va_degree[other] - first.va
    return (max(abs(back.res_bus.vm_pu[k] - b.vm) for b, k in pairs), max(abs((back.res_bus.va_degree[k] - b.va - turn + 180) % 360 - 180) for b, k in pairs))


print('Read back')
for name, net, limit in (('one of everything', everything(), 1e-6), ('example_multivoltage', nw.example_multivoltage(), 1e-6), ('CIGRE MV with DER', nw.create_cigre_network_mv(with_der='all'), 1e-8),
                         ('case118', nw.case118(), 1e-8), ('case145, line charging in transformers', nw.case145(), 1e-8)):
    model = ex.Model(solve(net))
    lacking = model.residual()[0]
    check(f'{name}: the model is in balance at every busbar', lacking[0] < 1e-3, lacking)
    for kind, text, reader in (('RAW', ex.raw(model, name, net.f_hz), px), ('MATPOWER', ex.matpower(model, name), mp)):
        difference = worst(model, solve(reader.read(text)))
        check(f'{name}: {kind}', difference[0] < limit and difference[1] < 0.01, difference)

print('The files')
model = ex.Model(solve(everything()), {'Town': 'Town & Co'})
raw, case = ex.raw(model, 'Test / 1', 50.0), ex.matpower(model, '118 test')
check('RAW: version 33, all sections, Windows line ends', raw.startswith('0, 100.0, 33, 0, 1, 50.0') and raw.count('END OF') == 19 and raw.endswith('Q\r\n') and '\n' not in raw.replace('\r\n', ''), raw.count('END OF'))
check('RAW: names keep quotes and slashes out of the fields', "'O Hara 50% -'" in raw and "/ O Hara 50% / north" in raw)
check('RAW: the reactive part that goes with the square of the voltage is negative for an inductive load', re.search(r"^6, '1 ', 1, 1, 1, 2\.25, 0\.72, 0\.9, 0\.18, 1\.35, -0\.9,.*Town & Co", raw, re.M), raw)
check('RAW: the coupler is a branch that PSS/E treats as a connection', re.search(r"^1, 2, '\w ', 0\.0, 0\.0001, .*Coupler", raw, re.M))
check('MATPOWER: a valid function name, costs, names', case.startswith('function mpc = case_118_test\n') and '2	0	0	3	0.1	20	5;' in case and "'O''Hara 50% / north';" in case)
check('MATPOWER: constant current is said to become power', any('constant-current' in n for n in model.notes))
check('numbers in names are kept', ex.numbers(['Bus 7', 'Bus 12', '3']) == [7, 12, 3] and ex.numbers(['Bus 1', 'Bus 1']) == [1, 2] and ex.numbers(['A', '5']) == [1, 2])
model.loads.pop(0)
check('the self-check finds a load that is missing', model.residual()[0][0] > 4 and "O'Hara" in model.residual()[0][1], model.residual()[:2])

print('Through the route')
rows = {
    '1': dict(typ='Bus0', name='mxCell_1', id='b1', vn_kv='110', userFriendlyName='Bus 10'), '2': dict(typ='Bus1', name='mxCell_2', id='b2', vn_kv='110', userFriendlyName='Bus 20'),
    '3': dict(typ='External Grid0', name='mxCell_3', id='eg', bus='mxCell_1', vm_pu='1', va_degree='0', s_sc_max_mva='1000', s_sc_min_mva='800', rx_max='0.1', rx_min='0.1', r0x0_max='0.1', x0x_max='1'),
    '4': dict(typ='Line0', name='mxCell_4', id='l', busFrom='mxCell_1', busTo='mxCell_2', length_km='10', parallel='1', df='1', r_ohm_per_km='0.1', x_ohm_per_km='0.4', c_nf_per_km='9', g_us_per_km='0',
              r0_ohm_per_km='0.3', x0_ohm_per_km='1.2', c0_nf_per_km='9', endtemp_degree='80', max_i_ka='0.6', type='ol', userFriendlyName='Line North'),
    '5': dict(typ='Load0', name='mxCell_5', id='ld', bus='mxCell_2', p_mw='20', q_mvar='5', const_z_percent='0', const_i_percent='0', sn_mva='0', scaling='1', type='wye', userFriendlyName='Load'),
}


def post(**params):
    with contextlib.redirect_stdout(io.StringIO()):
        data = {**rows, 'network_export_params': dict(typ='NetworkExport', frequency=60, project='My grid', **params)}
        return json.loads(gzip.decompress(application.app.test_client().post('/', json=data).data))


answer = post(format='psse')
check('PSS/E', answer['extension'] == 'raw' and "\r\n10, 'Bus 10" in answer['text'] and '/ Line North' in answer['text'] and answer['file_name'] == 'my-grid', answer.get('error'))
check('values to compare', answer['check']['grid_p_mw'] > 20 and '20 Bus 20;Voltage' in answer['check_csv'], answer['check'])
answer = post(format='matpower')
check('MATPOWER: file and function have one name', answer['extension'] == 'm' and answer['file_name'] == 'My_grid' and answer['text'].startswith('function mpc = My_grid'), answer.get('error'))
check('an unknown format', 'not known' in post(format='x')['error'])
rows['5']['p_mw'] = '90000'
check('without a solution there is no file', 'no solution' in post(format='psse')['error'])
print('test_network_file_exports OK')
