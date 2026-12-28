"""Network studies of the distribution group, compared with published results and direct load flows.

- Open points and capacitors: 33-bus feeder of Baran and Wu (losses 202.7 kW as drawn; 139.55 kW with
  lines 7, 9, 14, 32 and 37 open).
- Reliability: feeder with four sections and four laterals, solved by hand below.

Run with ``python samples/test_network_studies_distribution.py``.
"""
from __future__ import annotations

import copy

from network_study_helpers import grid, ok, rows, run_all, study

import pandapower as pp
import pandapower.networks as nw


def test_open_points_of_the_33_bus_feeder():
    result = ok(study('tie_open_point', nw.case33bw(), candidates='all'))
    assert result['open_lines'] == ['line6', 'line8', 'line13', 'line31', 'line36'], result['open_lines']
    assert abs(result['losses_kw'][0] - 202.7) < 0.1 and abs(result['losses_kw'][1] - 139.55) < 0.1, result['losses_kw']


def test_open_points_need_a_ring():
    net = nw.case33bw()
    pp.drop_lines(net, net.line.index[~net.line.in_service])
    assert 'no open point' in study('tie_open_point', net)['error']


def test_capacitors_of_the_33_bus_feeder():
    net = nw.case33bw()
    result = ok(study('capacitor_placement', net, bank_kvar=150, max_banks=12, max_places=3, cost_per_kvar=1, cost_per_place=0, price_mwh=100, loss_hours=8760))
    # published three-place solutions lie between 132 and 139 kW
    assert 131 < result['losses_kw'][1] < 139, result['losses_kw']
    for name, kvar in result['banks'].items():
        pp.create_shunt(net, int(name[3:]), q_mvar=-kvar / 1000)
    pp.runpp(net)
    assert abs(1000 * net.res_line.pl_mw.sum() - result['losses_kw'][1]) < 0.01
    dear = ok(study('capacitor_placement', nw.case33bw(), cost_per_kvar=5000))
    assert 'No capacitor pays' in dear['verdict']['text']


def feeder(stage):
    """0: one breaker at the start. 1: breakers on the laterals. 2: + disconnectors in the main line. 3: + second supply."""
    net = pp.create_empty_network()
    data = dict(r_ohm_per_km=0.01, x_ohm_per_km=0.01, c_nf_per_km=0, max_i_ka=9, type='ol')
    source = pp.create_bus(net, 11)
    grid(net, source)
    previous, rates, customers = source, [], []
    for n, (main, lateral, count, mw) in enumerate(zip((2, 1, 3, 2), (1, 3, 2, 1), (1000, 800, 700, 500), (5, 4, 3, 2))):
        joint, end = pp.create_bus(net, 11), pp.create_bus(net, 11)
        m = pp.create_line_from_parameters(net, previous, joint, main, **data)
        k = pp.create_line_from_parameters(net, joint, end, lateral, **data)
        if n == 0:
            pp.create_switch(net, source, m, 'l', type='CB')
        elif stage >= 2:
            pp.create_switch(net, previous, m, 'l', type='LBS')
        if stage >= 1:
            pp.create_switch(net, joint, k, 'l', type='CB')
        pp.create_load(net, end, mw)
        rates += [f'line{m}; {0.1 * main}; 4', f'line{k}; {0.2 * lateral}; 2']
        customers.append(f'load{n}; {count}')
        previous = joint
    if stage >= 3:
        other = pp.create_bus(net, 11)
        grid(net, other)
        tie = pp.create_line_from_parameters(net, previous, other, 0.001, **data)
        pp.create_switch(net, previous, tie, 'l', closed=False, type='LBS')
        pp.create_switch(net, other, tie, 'l', type='CB')
        rates.append(f'line{tie}; 0; 4')
    return net, dict(element_rates='\n'.join(rates), customers='\n'.join(customers), switching_h=0.5, protection='drawn', check_backfeed=False, trafo_rate=0)


def test_reliability_of_a_feeder():
    """Main line 0.8 faults/a (4 h), laterals 1.4 faults/a (2 h).

    Stage 0: everybody sees 2.2 faults and 0.8*4 + 1.4*2 = 6.0 h; energy 14 MW * 6 h = 84 MWh.
    Stage 1: the own lateral only: SAIFI = 0.8 + (1000*0.2 + 800*0.6 + 700*0.4 + 500*0.2)/3000 = 1.1533.
    """
    expected = [(2.2, 6.0, 84.0), (1.1533, 3.9067, 54.8), (1.1533, 2.5767, 35.2), (1.1533, 1.795, 25.05)]
    for stage, (saifi, saidi, ens) in enumerate(expected):
        net, params = feeder(stage)
        index = ok(study('reliability', net, **params))['indices']
        assert abs(index['saifi'] - saifi) < 1e-3 and abs(index['saidi'] - saidi) < 1e-3 and abs(index['ens_mwh'] - ens) < 1e-2, (stage, index)


def test_backfeed_is_refused_when_the_tie_line_is_too_small():
    net, params = feeder(3)
    net.line.at[net.line.index[-1], 'max_i_ka'] = 0.01
    index = ok(study('reliability', net, **{**params, 'check_backfeed': True}))
    assert abs(index['indices']['saidi'] - 2.5767) < 1e-3, index['indices']
    assert any('could not be supplied over the tie' in n for n in index['notes'])


def test_breakers_assumed_when_none_is_drawn():
    """A 110 kV ring keeps every load supplied after one line fault; the same ring at 20 kV trips as one feeder."""
    for kv, expected in ((110, 0.0), (20, None)):
        net = pp.create_empty_network()
        b = [pp.create_bus(net, kv) for _ in range(3)]
        grid(net, b[0])
        for x, y in ((0, 1), (1, 2), (2, 0)):
            pp.create_line_from_parameters(net, b[x], b[y], 10, 0.1, 0.3, 0, 1, type='ol')
        pp.create_load(net, b[1], 1), pp.create_load(net, b[2], 1)
        index = ok(study('reliability', net, line_rate=5))['indices']
        assert index['saifi'] == 0 if expected == 0.0 else abs(index['saifi'] - 3 * 0.5) < 1e-9, (kv, index)


def test_hosting_capacity_ends_at_the_limit():
    net = nw.case33bw()
    result = ok(study('hosting_capacity', net, bus_ids=['bus17'], max_change_percent=3))
    mw = rows(result, 'Capacity')[0]['mw']
    pp.runpp(net)
    before = net.res_bus.vm_pu.copy()
    pp.create_sgen(net, 17, mw)
    pp.runpp(net)
    change = 100 * (net.res_bus.vm_pu - before).abs().max()
    assert 2.9 < change <= 3.0, change
    near_grid = pp.create_empty_network()
    a, b = pp.create_bus(near_grid, 20), pp.create_bus(near_grid, 20)
    grid(near_grid, a), pp.create_switch(near_grid, a, b, 'b')
    assert rows(ok(study('hosting_capacity', near_grid)), 'Capacity')[0]['limit'].startswith('no limit')


def test_phase_balancing_of_three_loads_on_one_phase():
    net = nw.create_cigre_network_lv()
    net.load.drop(net.load.index, inplace=True)
    for _ in range(3):
        pp.create_asymmetric_load(net, 18, p_a_mw=0.01, p_b_mw=0, p_c_mw=0)
    result = ok(study('phase_balancing', net))
    assert result['before']['vuf'] > 0.5 and result['after']['vuf'] < 0.01, (result['before'], result['after'])
    assert len(rows(result, 'Loads to reconnect')) == 2
    assert 'needs Asymmetric Loads' in study('phase_balancing', nw.case33bw())['error']


def test_taps_bring_the_voltage_into_the_band():
    net = nw.mv_oberrhein()
    result = ok(study('tap_optimisation', net, low_load=20, min_vm_pu=0.96, max_vm_pu=1.04))
    assert result['verdict']['tone'] == 'good', result['verdict']
    for r in rows(result, 'Taps'):
        net.trafo.at[int(r['trafo'][5:]), 'tap_pos'] = r['after']
    for load, gen in ((1.0, 0.0), (0.2, 1.0)):
        case = copy.deepcopy(net)
        case.load['scaling'] *= load
        case.sgen['scaling'] *= gen
        pp.runpp(case)
        vm = case.res_bus.vm_pu.drop(case.ext_grid.bus)
        assert vm.min() > 0.9599 and vm.max() < 1.0401, (vm.min(), vm.max())


def test_cable_sizing_meets_its_limits():
    net = nw.create_cigre_network_mv()
    result = ok(study('cable_sizing', net, min_vm_pu=0.95, derating=0.8))
    table = rows(result, 'Recommended')
    assert result['verdict']['tone'] == 'good', result['verdict']
    for r in table:
        assert r['loading'] <= 100.0 and r['ith'] is None or r['withstand'] >= r['ith'], r
        i = int(r['line'][4:])
        count, _, name = r['best'].rpartition(' × ')
        kind = net.std_types['line'].get(name) or pp.create_empty_network().std_types['line'][name]
        for column in ('r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'max_i_ka'):
            net.line.at[i, column] = kind[column]
        net.line.at[i, 'parallel'] = int(count or 1)
    pp.runpp(net)
    assert net.res_bus.vm_pu.min() >= 0.95 - 1e-6


if __name__ == '__main__':
    run_all(dict(globals()))
