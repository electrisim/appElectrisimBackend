# -*- coding: utf-8 -*-
"""Site study over 8,760 hours (network_studies/site_hourly.py): the flows are those of pandapower's DC load flow run hour by hour,
the room for the site is exact, own tables are read, and areas and wind machines of a PSS/E case reach the study."""
import contextlib
import copy
import io
import json
import os
import sys

import numpy as np

from network_study_helpers import ok, rows, run_all, study

import pandapower as pp
import pandapower.networks as nw

import psse_import
from network_studies import site_hourly
from network_studies.common import Context
from network_studies.hourly_profiles import HOURS, own_table, typical, when


def case():
    """IEEE 118 buses with ratings, a phase shifter, wind and sun."""
    net = nw.case118()
    pp.runpp(net)
    net.line['max_i_ka'] = np.maximum(net.res_line.i_ka * 1.35, 0.15)
    net.trafo.loc[net.trafo.index[0], 'shift_degree'] = 4.0
    for table in ('bus', 'line', 'trafo', 'load', 'gen', 'sgen', 'ext_grid'):
        net[table]['name'] = np.array([f'{table}{i}' for i in net[table].index], dtype=object)
    pp.create_sgen(net, 20, 60.0, name='Wind North', max_p_mw=250.0)
    pp.create_sgen(net, 60, 40.0, name='Solar South', max_p_mw=200.0)
    return net


def calculate(net, params, in_data=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return site_hourly.calculate(Context(net, {'wind_names': 'wind', 'solar_names': 'solar', **params}, in_data or {}))


def hour_in_pandapower(net, year, h, site):
    """The same hour, element by element, in pandapower."""
    one = copy.deepcopy(net)
    column = year.with_site[:, h] if site else year.without[:, h]
    wind, sun, down, up, extra = column[-5:]
    load = column[1]
    base = copy.deepcopy(net)
    pp.rundcpp(base)
    one.load['p_mw'] = one.load.p_mw * load
    for table in ('gen', 'sgen'):
        for i in one[table].index:
            name, p = one[table].at[i, 'name'], float(base[f'res_{table}'].p_mw.at[i])
            top = max(p, float(one[table].max_p_mw.at[i])) if np.isfinite(one[table].max_p_mw.at[i]) else p
            one[table].at[i, 'p_mw'] = top * wind if name.startswith('Wind') else top * sun if name.startswith('Solar') else p * down + (top - p) * up if p > 0 else p
    pp.create_sgen(one, year.bus, extra)
    pp.rundcpp(one)
    return one


def test_flows_equal_pandapower():
    net = case()
    year = calculate(net, {'bus_id': ['bus52'], 'site_load_mw': 120, 'site_generation_mw': 50, 'lowest_kv': 0})
    for h in (0, 1234, 4567, int(np.argmax(year.demand)), int(np.argmin(year.demand)), 8759):
        for site in (False, True):
            one = hour_in_pandapower(net, year, h, site)
            factors = year.with_site if site else year.without
            flow = year.parts @ factors[:, h] + year.fixed_flow
            for k, (table, i, winding) in year.network.element.items():
                if table in ('line', 'trafo'):
                    there = float(one[f'res_{table}'].at[i, 'p_from_mw' if table == 'line' else 'p_hv_mw'])
                    assert abs(there - flow[k]) < 1e-6 * max(1, abs(there)) + 1e-6, (h, site, table, i, there, flow[k])


def test_balance():
    year = calculate(case(), {'bus_id': ['bus52'], 'site_load_mw': 120})
    for factors in (year.without, year.with_site):
        total = np.array([c.sum() for c in year.columns]) @ factors
        assert np.abs(total).max() < 1e-6, np.abs(total).max()


def test_room_is_exact():
    """The site at exactly its room loads the limiting branch to 100 % and nothing it affects beyond."""
    net = case()
    year = calculate(net, {'bus_id': ['bus52'], 'site_load_mw': 1, 'lowest_kv': 0, 'site_load_shape': 'constant'})
    room, row = year.room[-1]
    regime = lambda x: (x[0] < 1, x[2] > 0)  # noqa: E731
    checked = 0
    for h in range(0, HOURS, 97):
        used, down, up, _ = site_hourly.dispatch(year.demand[[h]] + room[h], year.wind_mw * year.wind[[h]], year.solar_mw * year.solar[[h]], year.low, year.high)
        if regime((used[0], 0, up[0])) != (year.used0[h] < 1, year.without[-2, h] > 0) or room[h] <= 0:
            continue                                # the balance changes hands on the way: then it is an estimate
        if used[0] < 1:
            continue
        column = year.without[:, h].copy()
        column[-5:] = year.wind[h] * used[0], year.solar[h] * used[0], down[0], up[0], -room[h]
        loading = np.abs(year.parts @ column + year.fixed_flow) / year.limit
        assert abs(loading[row[h]] - 1) < 1e-6, (h, loading[row[h]])
        assert loading[year.near].max() < 1 + 1e-6 or (np.abs(year.parts @ year.without[:, h] + year.fixed_flow) / year.limit)[year.near].max() > 1 - 1e-9
        checked += 1
    assert checked > 20, checked


def test_result():
    result = ok(study('site_hourly', case(), bus_id='bus52', site_load_mw=400, lowest_kv=0, wind_names='sgen0', solar_names='sgen1'))
    assert result['limited_hours'] > 0 and result['verdict']['tone'] == 'bad' and result['hours'] == HOURS
    assert result['charts'][0]['type'] == 'heatmap' and len(result['charts'][0]['z']) == 24 and len(result['charts'][0]['z'][0]) == 365
    assert len(result['files'][0]['content'].splitlines()) == HOURS + 1
    months = rows(result, 'Months')
    assert len(months) == 12 and sum(m['hours'] for m in months) == result['limited_hours']
    small = ok(study('site_hourly', case(), bus_id='bus52', site_load_mw=0.5, lowest_kv=0))
    assert small['firm_mw'] < 400
    assert 'Choose the bus' in study('site_hourly', case(), site_load_mw=1)['error']
    assert 'load or the generation' in study('site_hourly', case(), bus_id='bus52')['error']


def test_shapes():
    shapes = typical()
    assert all(len(v) == HOURS and v.min() >= 0 and v.max() <= 1 for v in shapes.values())
    assert 0.5 < shapes['load'].mean() < 0.7 and 0.3 < shapes['wind'].mean() < 0.45 and 0.2 < shapes['solar'].mean() < 0.33, {k: v.mean() for k, v in shapes.items()}
    assert when(0) == '1 Jan 00:00' and when(HOURS - 1) == '31 Dec 23:00' and when(24 * 59) == '1 Mar 00:00'
    assert np.array_equal(shapes['wind'], typical()['wind'])


def test_own_table():
    text = 'Hour Ending;Load;Load:Coast;wind\n' + '\n'.join(f'x{h};{50000 + h};{h % 24};0.5' for h in range(8784))
    table = own_table(text)
    assert set(table) == {'load', 'load:coast', 'wind'} and len(table['load']) == HOURS and table['load'][24 * 59] == 50000 + 24 * 60
    for wrong, words in (('load\n1\n2', 'has 2 rows'), ('load\n' + '\n'.join(['1'] * 8000 + ['x'] * 760), 'no number in 760 rows')):
        try:
            own_table(wrong)
        except Exception as problem:
            assert words in str(problem), problem
        else:
            raise AssertionError(wrong[:20])


RAW = """0, 100.0, 34, 0, 1, 60.0 / test
Area test

1,'NORTH', 345.0,3,1,1,1,1.0,0.0,1.1,0.9,1.1,0.9
2,'COAST', 345.0,1,2,1,1,1.0,0.0,1.1,0.9,1.1,0.9
3,'WEST', 345.0,2,1,1,1,1.0,0.0,1.1,0.9,1.1,0.9
0 / END OF BUS DATA, BEGIN LOAD DATA
1,'1',1,1,1,100.0,20.0
2,'1',1,2,1,300.0,50.0
0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA
0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA
1,'1',300.0,0,200,-200,1.0,0,600,0,0.2,0,0,1,1,100,500,0
3,'1',100.0,0,50,-50,1.0,0,250,0,0.2,0,0,1,1,100,240,0,1,1,0,1,0,1,0,1,1,1.0
0 / END OF GENERATOR DATA, BEGIN BRANCH DATA
1,2,'1',0.001,0.02,0.1,'A',400,400,400
2,3,'1',0.001,0.03,0.1,'B',300,300,300
1,3,'1',0.001,0.02,0.1,'C',300,300,300
0 / END OF BRANCH DATA, BEGIN SYSTEM SWITCHING DEVICE DATA
0 / END OF SYSTEM SWITCHING DEVICE DATA, BEGIN TRANSFORMER DATA
0 / END OF TRANSFORMER DATA, BEGIN AREA DATA
1,1,0,10,'NORTH ZONE'
2,0,0,10,'COAST ZONE'
0 / END OF AREA DATA, BEGIN TWO-TERMINAL DC DATA
0 / END OF TWO-TERMINAL DC DATA, BEGIN VSC DC LINE DATA
Q
"""


def test_areas_of_a_psse_case():
    net = psse_import.read(RAW)
    data = net.electrisim_attributes
    assert [data['load'][i]['area'] for i in net.load.index] == ['NORTH ZONE', 'COAST ZONE'], data
    wind = [i for i in net.gen.index if data['gen'].get(i, {}).get('resource') == 'wind']
    assert len(wind) == 1 and net.gen.p_mw.at[wind[0]] == 100
    details = {f'{t}{i}': {'name': net[t].at[i, 'name'], **values} for t, found in data.items() for i, values in found.items()}
    table = 'load,load:coast zone,wind\n' + '\n'.join(f'1,{1 if h < 100 else 0.5},0.5' for h in range(HOURS))
    year = calculate(net, {'bus_id': [net.bus.name.iloc[1]], 'site_load_mw': 50, 'hourly_table': table}, details)
    assert year.load_names == ['load', 'load:coast zone'] and abs(year.wind_mw - 240) < 1e-9
    assert abs(year.demand[0] - 400) < 1e-6 and abs(year.demand[200] - 250) < 1e-6, year.demand[[0, 200]]
    generated = year.wind_mw * 0.5 + year.low * year.without[-3, 0] + year.high * year.without[-2, 0]
    assert abs(generated - 400) < 1e-6, generated


if __name__ == '__main__':
    run_all(globals())
    print('test_site_hourly OK')
