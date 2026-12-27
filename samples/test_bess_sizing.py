# -*- coding: utf-8 -*-
"""Battery Sizing for Busbar Requirements (bess_sizing_study.py): the battery and the busbar chosen in the dialog count, the
answer is not limited to the rating of the battery, and the power is measured at the POC.

Run:  python samples/test_bess_sizing.py
"""
import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import app as application  # noqa: E402
import pandapower as pp  # noqa: E402

import bess_sizing_study  # noqa: E402


def check(name, condition, detail=''):
    assert condition, f'{name}: {detail}'
    print(f'  ok  {name}')


def plant(coupler=False, windings=2):
    """Grid - 30 km line - POC (with a load) - transformer - MV busbar with PV and two batteries."""
    net = pp.create_empty_network()
    grid, poc, mv = (pp.create_bus(net, kv, name=name, id=f'cell-{name}') for kv, name in ((110., 'Grid'), (110., 'POC'), (20., 'MV')))
    pp.create_ext_grid(net, grid, name='grid')
    end = grid
    if coupler:                                     # the POC is one of two busbars that a closed coupler joins
        end = pp.create_bus(net, 110., name='Line bay', id='cell-Bay')
        pp.create_switch(net, end, poc, et='b', closed=True)
        pp.create_line_from_parameters(net, grid, end, 30, .1, .4, 9, .6, name='line')
    else:
        pp.create_line_from_parameters(net, grid, poc, 30, .1, .4, 9, .6, name='line')
    if windings == 2:
        pp.create_transformer_from_parameters(net, poc, mv, 63, 110, 20, .3, 12, 30, .1, name='trafo')
    else:
        lv = pp.create_bus(net, 10., name='LV', id='cell-LV')
        pp.create_transformer3w_from_parameters(net, poc, mv, lv, 110, 20, 10, 63, 40, 30, 12, 10, 8, .3, .3, .3, 30, .1, name='trafo')
    pp.create_sgen(net, mv, 12., name='pv')
    pp.create_load(net, poc, 4., 1., name='local')
    first = pp.create_storage(net, mv, 1., max_e_mwh=10, sn_mva=30., name='mxCell_7', id='cell-B1')
    pp.create_storage(net, mv, 0., max_e_mwh=10, sn_mva=5., name='mxCell_8', id='cell-B2', scaling=0.5)
    net.user_friendly_names = {'mxCell_7': 'Battery 1', 'mxCell_8': 'Battery 2'}
    assert first == 0
    return net


def size(net, storage='cell-B1', poc='cell-Grid', p=20., q=2., **more):
    with contextlib.redirect_stdout(io.StringIO()):
        return json.loads(bess_sizing_study.bess_sizing(net, dict(storageId=storage, pocBusbarId=poc, targetP=p, targetQ=q, **more)))


def solved(net, answer, index):
    """The load flow with the battery at the answer, on its own."""
    net.storage.loc[index, ['p_mw', 'q_mvar', 'scaling']] = answer['bess_p_mw'], answer['bess_q_mvar'], 1.0
    pp.runpp(net, calculate_voltage_angles=True)
    return net


print('Where the power is measured')
a = size(plant())
net = solved(plant(), a, 0)
check('at the grid: positive is delivered to the grid, and the battery discharges', a['converged'] and a['bess_p_mw'] < 0
      and abs(-net.res_ext_grid.p_mw.at[0] - 20) < 2e-3 and abs(-net.res_ext_grid.q_mvar.at[0] - 2) < 2e-3, a)
check('what flows without the battery is told', abs(a['without_p_mw'] - 7.9) < 0.3, a)
b = size(plant(), poc='cell-POC')
net = solved(plant(), b, 0)
check('at the POC: what goes into the line, after the local load and before the line losses',
      b['converged'] and abs(net.res_line.p_to_mw.at[0] - 20) < 2e-3 and abs(net.res_line.q_to_mvar.at[0] - 2) < 2e-3, (b, net.res_line.p_to_mw.at[0]))
check('so it needs less power than at the end of the line', abs(b['bess_p_mw']) < abs(a['bess_p_mw']) - 0.05, (a['bess_p_mw'], b['bess_p_mw']))
c = size(plant(coupler=True), poc='cell-POC')
check('a closed coupler makes one busbar of two', c['converged'] and abs(c['bess_p_mw'] - b['bess_p_mw']) < 2e-3 and abs(c['bess_q_mvar'] - b['bess_q_mvar']) < 2e-3, (b, c))
d = size(plant(windings=3), poc='cell-POC')
net = solved(plant(windings=3), d, 0)
check('behind a three-winding transformer', d['converged'] and abs(net.res_line.p_to_mw.at[0] - 20) < 2e-3, d)
e = size(plant(windings=3), poc='cell-MV', p=15., q=0.)
net = solved(plant(windings=3), e, 0)
check('a POC on its medium-voltage side', e['converged'] and abs(net.res_trafo3w.p_mv_mw.at[0] - 15) < 2e-3, e)

print('Which battery, and is it large enough')
f = size(plant(), storage='cell-B2')
net = solved(plant(), f, 1)
check('the second battery is sized when it is selected', f['converged'] and f['storage_name'] == 'Battery 2' and abs(-net.res_ext_grid.p_mw.at[0] - 20) < 2e-3, f)
check('its rating is too small, and the needed power is told all the same', f['bess_s_mva'] > 12 and f['rated_mva'] == 5.0 and f['rating_enough'] is False, f)
check('the rating of the first is enough', a['rating_enough'] is True and a['rated_mva'] == 30.0)
g = size(plant(), maxIterations=3)
check('too few steps: not reached, and nothing is said about the rating', not g['converged'] and g['iterations'] == 3 and g['rating_enough'] is None, g)

print('Why there is no answer')
net = plant()
pp.create_storage(net, 0, 0., max_e_mwh=1, sn_mva=3., name='mxCell_9', id='cell-B3')
check('a battery on the grid side of the POC', 'grid side of the POC' in size(net, storage='cell-B3', poc='cell-POC')['error'])
check('a battery that is gone', 'not in the network' in size(plant(), storage='cell-B9')['error'])
net = plant()
net.line.in_service = False
check('a POC without a connection to the grid', 'not connected to an External Grid' in size(net, poc='cell-POC')['error'])
check('a target that the network cannot carry', 'no solution' in size(plant(), p=5000.)['error'])
net = plant()
net.ext_grid.drop(net.ext_grid.index, inplace=True)
check('no External Grid', 'no External Grid' in size(net)['error'])

print('Through the route')
rows = {
    '1': dict(typ='Bus0', name='mxCell_1', id='b1', vn_kv='110', userFriendlyName='Grid'), '2': dict(typ='Bus1', name='mxCell_2', id='b2', vn_kv='110', userFriendlyName='POC'),
    '3': dict(typ='External Grid0', name='mxCell_3', id='eg', bus='mxCell_1', vm_pu='1', va_degree='0', s_sc_max_mva='1000', s_sc_min_mva='800', rx_max='0.1', rx_min='0.1', r0x0_max='0.1', x0x_max='1'),
    '4': dict(typ='Line0', name='mxCell_4', id='l', busFrom='mxCell_1', busTo='mxCell_2', length_km='10', parallel='1', df='1', r_ohm_per_km='0.1', x_ohm_per_km='0.4', c_nf_per_km='9', g_us_per_km='0',
              r0_ohm_per_km='0.3', x0_ohm_per_km='1.2', c0_nf_per_km='9', endtemp_degree='80', max_i_ka='0.6', type='ol'),
    **{str(5 + k): dict(typ=f'Storage{k}', name=f'mxCell_{5 + k}', id=f's{k}', bus='mxCell_2', p_mw='0', q_mvar='0', sn_mva=str(4 + 20 * k), max_e_mwh='10', min_e_mwh='0', soc_percent='50',
                       scaling='1', type='', controllable='false', userFriendlyName=f'Battery {k}') for k in (0, 1)},
}
params = dict(typ='BessSizingPandaPower', storageId='s1', pocBusbarId='b2', tolerance=0.001, maxIterations=50, kpP=0.5, kpQ=0.5, frequency=50, algorithm='nr')


def post(**more):
    with contextlib.redirect_stdout(io.StringIO()):
        return json.loads(application.app.test_client().post('/', json={**rows, 'bess_sizing_params': {**params, **more}}).data)


one = post(calculationMode='single', targetP=10, targetQ=1)
check('one target', one['converged'] and one['storage_name'] == 'Battery 1' and one['poc_name'] == 'POC' and abs(one['bess_p_mw'] + 10) < 2e-3 and one['rating_enough'] is True, one)
many = post(calculationMode='multiple', scenarios=[dict(name='Day', p=10, q=0), dict(name='Night', p=-30, q=0)])['scenarios']
check('several: charging at night, more than the rating', [s['rating_enough'] for s in many] == [True, False] and abs(many[1]['bess_p_mw'] - 30) < 2e-3, many)
print('test_bess_sizing OK')
