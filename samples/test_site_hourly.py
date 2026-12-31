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

from network_study_helpers import grid, line, ok, rows, run_all, study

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


def pandapower_state(net, year, h, site):
    """The network with the power of every load and generator in this hour."""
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
    return one


def hour_in_pandapower(net, year, h, site):
    """The same hour, element by element, in pandapower."""
    one = pandapower_state(net, year, h, site)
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


def outage_case():
    """case() with what outages treat in their own way: two circuits in one line, three-winding transformers with and
    without a load on the third winding, a radial line."""
    net = case()
    net.line.loc[net.line.index[30], 'parallel'] = 2
    for n, (hv, mv) in enumerate(((48, 53), (78, 98))):
        lv = pp.create_bus(net, 20.0, name=f'tertiary{n}')
        pp.create_transformer3w_from_parameters(net, hv, mv, lv, vn_hv_kv=net.bus.vn_kv.at[hv], vn_mv_kv=net.bus.vn_kv.at[mv], vn_lv_kv=20.0, sn_hv_mva=150, sn_mv_mva=150, sn_lv_mva=50, vk_hv_percent=10,
                                                vk_mv_percent=11, vk_lv_percent=12, vkr_hv_percent=0.3, vkr_mv_percent=0.3, vkr_lv_percent=0.3, pfe_kw=0, i0_percent=0, name=f'three{n}')
        if n:
            pp.create_load(net, lv, 15.0, name='tertiary load')
    end = pp.create_bus(net, net.bus.vn_kv.at[10], name='end')
    pp.create_line_from_parameters(net, 10, end, 5, r_ohm_per_km=0.06, x_ohm_per_km=0.4, c_nf_per_km=0, max_i_ka=0.6, name='radial')
    pp.create_load(net, end, 12.0, name='end load')
    return net


def without_element(net, table, i):
    one = copy.deepcopy(net)
    if table in ('line', 'trafo') and one[table].parallel.at[i] > 1:
        one[table].loc[i, 'parallel'] -= 1
    else:
        one[table].loc[i, 'in_service'] = False
    return one


def outages_one_by_one(**params):
    """Every outage calculated anew with the element really taken out, all branches in all hours: the same worst loadings, hours
    over the limit and room for the site as the study finds."""
    net = outage_case()
    year = calculate(net, {'bus_id': ['bus52'], 'lowest_kv': 0, 'n_1': True, 'cutoff_percent': 5, **params})
    found, sign = year.outage, -1 if 'site_load_mw' in params else 1
    columns = np.column_stack(year.columns)
    position = {year.network.element[int(k)]: row for row, k in enumerate(year.watched)}
    room, worst = year.room[sign][0].copy(), np.zeros(HOURS)
    top0, top1 = np.zeros(len(year.watched)), np.zeros(len(year.watched))
    over0, over1 = (np.zeros((len(year.watched), HOURS), bool) for _ in range(2))
    split = set()
    for o, (table, i, branches, circuits) in enumerate(found.outages):
        if o in found.split:
            split.add((table, i))
            continue
        one = site_hourly.DcNetwork(without_element(net, table, i))
        # The rest keeps its place: buses without supply would move the rows
        place = [one.at(b) for b in net.bus.index]
        rows_ = np.zeros((one.n, columns.shape[1]))
        for b in net.bus.index:
            if place[b] is not None and year.network.at(b) is not None:
                rows_[place[b]] = columns[year.network.at(b)]
        assert np.allclose(rows_.sum(axis=0), columns.sum(axis=0)), (table, i, 'splits the network')
        one.use(one.part[one.at(year.bus)])
        parts, fixed = one.flows(rows_), site_hourly._phase_shifters(one)
        limits = site_hourly.ratings(one) * params.get('outage_limit_percent', 100) / 100
        low, high = (parts[:, -1] - parts[:, c] / size for c, size in ((-3, year.low), (-2, year.high)))
        surplus = parts[:, -1] - (parts[:, -5] + parts[:, -4]) / (year.wind_mw + year.solar_mw)
        keep = [k for k, e in one.element.items() if e in position and max(abs(low[k]), abs(high[k])) >= 0.05]
        keep = [k for k in keep if one.element[k][:2] != (table, i) or circuits > 1]
        at = [position[one.element[k]] for k in keep]
        flow0, flow1 = (parts[keep] @ x + fixed[keep][:, None] for x in (year.without, year.with_site))
        limit = limits[keep][:, None]
        load0, load1 = np.abs(flow0) / limit, np.abs(flow1) / limit
        top0[at], top1[at] = np.maximum(top0[at], load0.max(axis=1)), np.maximum(top1[at], load1.max(axis=1))
        over0[at] |= load0 > 1 + 1e-6
        over1[at] |= load1 > 1 + 1e-6
        worst = np.maximum(worst, load1.max(axis=0))
        hour = np.where(year.used0 < 1, 2, np.where(year.without[-2] > 0, 1, 0))
        effect = sign * np.stack([low, high, surplus])[hour][:, keep].T
        with np.errstate(divide='ignore', invalid='ignore'):
            space = np.where(np.abs(effect) >= 0.05, (np.sign(effect) * limit - flow0) / effect, np.inf)
        if year.only_new:
            space = np.where(load0 > 1, np.inf, space)
        room = np.minimum(room, np.clip(space.min(axis=0), 0, None))
    assert ('trafo3w', 0) not in split and ('trafo3w', 1) in split and ('line', net.line.index[-1]) in split and 5 < len(split) < 25, split
    for name, mine, theirs in (('worst', worst, found.worst), ('room', room, found.room), ('top0', top0, found.top0), ('top1', top1, found.top1)):
        assert np.abs(mine - theirs).max() < 1e-6 * max(1, np.abs(mine[np.isfinite(mine)]).max()), (name, params, np.abs(mine - theirs).max())
    assert np.array_equal(over0.sum(axis=1), found.hours_over0) and np.array_equal(over1.sum(axis=1), found.hours_over1)
    assert (found.room < year.room[sign][0] - 1).sum() > 500 and found.calculated < 0.9 * found.pairs * HOURS, (found.calculated, found.pairs * HOURS)


def test_outages_equal_every_single_network():
    outages_one_by_one(site_load_mw=90)


def test_outages_of_a_wind_site():
    outages_one_by_one(site_generation_mw=150, site_generation_shape='wind', only_new=True, limit_percent=90, outage_limit_percent=115, lowest_kv=100)


def test_named_outage_is_the_one():
    """The outage and the branch the study names for an hour, set out of service in pandapower for this hour."""
    net = outage_case()
    year = calculate(net, {'bus_id': ['bus52'], 'site_load_mw': 90, 'lowest_kv': 0, 'n_1': True})
    found = year.outage
    for h in (int(np.argmax(found.worst)), 100, 5000):
        row, o = divmod(int(found.worst_id[h]), len(found.outages))
        table, i, winding = year.network.element[int(year.watched[row])]
        one = pandapower_state(net, year, h, True)
        one = without_element(one, *found.outages[o][:2])
        pp.rundcpp(one)
        flow = float(one[f'res_{table}'].at[i, 'p_from_mw' if table == 'line' else ('p_hv_mw', 'p_mv_mw', 'p_lv_mw')[winding]])
        assert abs(abs(flow) / found.limit[row] - found.worst[h]) < 1e-6, (h, table, i, flow, found.worst[h])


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


def test_result_with_outages():
    net = case()
    net.line['max_i_ka'] *= 3.5
    net.trafo['sn_mva'] *= 3.5
    params = dict(bus_id='bus52', site_load_mw=100, lowest_kv=0, wind_names='sgen0', solar_names='sgen1')
    plain, result = (ok(study('site_hourly', net, **params, **more)) for more in ({}, {'n_1': True}))
    assert 0 < result['limited_hours'] < HOURS and result['limited_hours'] > plain['limited_hours'] == result['limited_hours_all_in_service'] and result['firm_mw'] < plain['firm_mw']
    assert 'any one line or transformer' in result['verdict']['text'] and [c['type'] for c in result['charts'][:2]] == ['heatmap'] * 2
    limits, loaded = rows(result, 'Outages that limit the site'), rows(result, 'Lines and transformers after an outage')
    assert sum(r['hours'] for r in limits) <= result['limited_hours'] and len(loaded) > 5 and all(r['top1'] >= 0 and r['outage'] != r['name'] for r in loaded)
    head, first = (line.split(',') for line in result['files'][0]['content'].splitlines()[:2])
    old = plain['files'][0]['content'].splitlines()
    assert len(head) == len(first) == 17 and old[0].split(',') == head[:10] and old[1].split(',') == first[:10], (head, first)
    text = ' '.join(plain['notes'])
    assert 'outages (N-1) are not part' in text and 'one at a time (N-1)' in ' '.join(result['notes'])


def test_loading_is_a_share_of_the_rating():
    """A lower limit does not change the loading, only what counts as too much."""
    full, less = (ok(study('site_hourly', case(), bus_id='bus52', site_load_mw=100, lowest_kv=0, limit_percent=limit)) for limit in (100, 50))
    tops = [{r['name']: r['top1'] for r in rows(result, 'Lines and transformers the site affects')} for result in (full, less)]
    both = set(tops[0]) & set(tops[1])
    assert len(both) > 5 and all(abs(tops[0][n] - tops[1][n]) < 1e-9 for n in both)


def test_site_on_one_line():
    net = case()
    bus = pp.create_bus(net, net.bus.vn_kv.at[52], name='site')
    pp.create_line_from_parameters(net, 52, bus, 5, r_ohm_per_km=0.06, x_ohm_per_km=0.4, c_nf_per_km=0, max_i_ka=3.0, name='only line')
    net.line['max_i_ka'] *= 20
    net.trafo['sn_mva'] *= 20
    result = ok(study('site_hourly', net, bus_id=f'bus{bus}', site_load_mw=5, lowest_kv=0, n_1=True))
    assert result['limited_hours'] == 0 and result['verdict']['tone'] == 'warn' and f'line{net.line.index[-1]} cuts the site off' in result['verdict']['detail'], result['verdict']


def test_small_radial_and_ring_networks():
    """A feeder: the only line to the grid cuts the site off, also when most buses are on the side of the site."""
    for buses, ring in ((2, False), (4, False), (4, True)):
        net = pp.create_empty_network()
        b = [pp.create_bus(net, 110.0) for _ in range(buses)]
        grid(net, b[0])
        for one, other in list(zip(b, b[1:])) + ([(b[-1], b[0])] if ring else []):
            line(net, one, other, 10)
        pp.create_load(net, b[-1], 20)
        for site in ({'site_load_mw': 30}, {'site_load_mw': 0, 'site_generation_mw': 30}):
            verdict = ok(study('site_hourly', net, bus_id='bus1', lowest_kv=0, n_1=True, **site))['verdict']
            if ring:
                assert verdict['tone'] == 'good' and 'any one line' in verdict['text'], verdict
            else:
                assert verdict['tone'] == 'warn' and 'line0 cuts the site off' in verdict['detail'] and 'any one line' not in verdict['text'] + verdict['detail'], verdict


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
