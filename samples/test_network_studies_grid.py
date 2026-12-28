"""Loop flows, backbone, reactive optimisation, dispatch, frequency, critical clearing time, line rating.

Run with ``python samples/test_network_studies_grid.py``.
"""
from __future__ import annotations

import math

from network_study_helpers import grid, line, ok, run_all, study

import pandapower as pp
import pandapower.networks as nw

from network_studies import frequency_response, line_rating, unit_commitment


def ring(kv=110, load=(0, 30, 60), **data):
    net = pp.create_empty_network()
    b = [pp.create_bus(net, kv) for _ in range(3)]
    grid(net, b[0])
    for x, y in ((0, 1), (1, 2), (2, 0)):
        line(net, b[x], b[y], 10, r_ohm_per_km=1e-6, **data)
    for k, p in enumerate(load):
        if p:
            pp.create_load(net, b[k], p)
    return net


def test_loop_flow_in_a_triangle():
    """Area A = buses 0 and 1, supply at 0, load at 1. One third of it takes the way over bus 2 (area B)."""
    net = ring(load=(0, 30, 0))
    pp.create_load(net, 2, 1e-6)
    result = ok(study('loop_flows', net, areas='A; bus0; bus1\nB; bus2'))
    split = result['split']
    assert abs(split['line0']['internal'] - 20) < 0.01 and abs(split['line1']['loop'] - 10) < 0.01 and abs(split['line2']['loop'] - 10) < 0.01, split
    full = ok(study('loop_flows', nw.case39(), areas='West; ' + '; '.join(f'bus{b}' for b in range(0, 20)) + '\nEast; ' + '; '.join(f'bus{b}' for b in range(20, 39))))
    for parts in full['split'].values():
        assert abs(parts['internal'] + parts['trade'] + parts['transit'] + parts['loop'] - parts['flow']) < 1e-6


def test_backbone_joins_two_feeders():
    net = pp.create_empty_network()
    b = [pp.create_bus(net, 20) for _ in range(6)]
    grid(net, b[0])
    for x, y in ((0, 1), (1, 2), (0, 3), (3, 4), (1, 5)):
        line(net, b[x], b[y], 1, max_i_ka=0.3)
    line(net, b[2], b[4], 1, in_service=False, max_i_ka=0.3)
    line(net, b[5], b[3], 1, in_service=False, max_i_ka=0.1)
    for x, p in ((1, 1), (2, 3), (3, 1), (4, 2), (5, 0.5)):
        pp.create_load(net, b[x], p)
    result = ok(study('backbone', net))
    assert [t for *_x, t in result['backbones']] == ['line5'], result['backbones']


def test_reactive_optimisation_beats_the_start_and_keeps_limits():
    net = nw.case30()
    net.gen['vm_pu'] = 1.0
    result = ok(study('reactive_optimisation', net, min_vm_pu=0.95, max_vm_pu=1.1, max_loading_percent=130))
    assert result['losses'][1] < result['losses'][0] and not result['after']['outside'], result['verdict']
    # two buses: the generator voltage goes to the top of the band, where the losses are lowest
    small = pp.create_empty_network()
    a, b = pp.create_bus(small, 110), pp.create_bus(small, 110)
    grid(small, a, vm_pu=1.05), line(small, a, b, 60), pp.create_load(small, b, 40, 15), pp.create_gen(small, b, 0, vm_pu=0.98)
    best = ok(study('reactive_optimisation', small, max_vm_pu=1.05))
    assert best['losses'][1] < best['losses'][0]


def test_probabilistic_dispatch_of_one_unit():
    """One unit at 40 per MWh and a load of 100 MW with 10 %: mean cost 4000, standard deviation 400."""
    net = pp.create_empty_network()
    a = pp.create_bus(net, 110)
    pp.create_ext_grid(net, a), pp.create_load(net, a, 100)
    b = pp.create_bus(net, 110)
    line(net, a, b, 1)
    result = ok(study('probabilistic_dispatch', net, units='ext_grid0; 0; 1000; 40', samples=512))
    assert abs(result['mean_cost'] - 4000) < 40 and abs(result['std_cost'] - 400) < 25, result['mean_cost']


def test_lines_that_feed_machines_alone_are_left_out():
    """Line 16-19 of the 39-bus network is the only link of two generators."""
    import pandapower.networks as nw
    net = nw.case39()
    net.ext_grid[['s_sc_max_mva', 'rx_max']] = 20000.0, 0.1
    out = ok(study('critical_clearing', net, min_kv=0, seconds=1, longest_ms=300))
    assert min(out['cct'].values()) > 20 and any('separates' in n and 'gen' in n for n in out['notes']), (min(out['cct'].items(), key=lambda c: c[1]), out['notes'])


def test_frequency_after_a_loss():
    """RoCoF = f P / 2 E; steady state = P / (sum of droop gains + load damping)."""
    units = 'U1; 1000; 5; 5; 500; 0.2; 0.5\nU2; 1000; 5; 5; 500; 0.2; 0.5'
    result = ok(study('frequency_response', pp.create_empty_network(), demand_mw=1500, lost_mw=100, units=units, load_damping=2, deadband_mhz=0, seconds=60))
    assert abs(result['rocof'] + 50 * 100 / 2 / 10000) < 1e-9
    gain = 2 * 1000 / (0.05 * 50) + 0.02 * 1500
    assert abs(result['final'] - (50 - 100 / gain)) < 1e-3 and result['nadir'] < result['final'], result
    shed = ok(study('frequency_response', pp.create_empty_network(), demand_mw=1500, lost_mw=600, units='U1; 1000; 4; 5; 100', relays='49.0; 0.1; 10\n48.8; 0.1; 10\n48.6; 0.1; 10\n2 Hz/s; 0.2; 5'))
    assert shed['shed'] >= 300 and shed['nadir'] < 49, shed
    back = ok(study('frequency_response', pp.create_empty_network(), demand_mw=1500, lost_mw=100, units=units, secondary_mw=150, secondary_time=60, secondary_delay=5, seconds=600, deadband_mhz=0))
    assert abs(back['final'] - 50) < 0.005, back['final']
    assert callable(frequency_response.simulate)


def test_critical_clearing_time_of_the_nine_bus_system():
    """Anderson and Fouad's system: fault at bus 7, line 5-7 cleared. Published: stable at 0.162 s, unstable at 0.163 s."""
    net = pp.create_empty_network(f_hz=60)
    kv = [230.0] * 9
    b = [pp.create_bus(net, kv[k]) for k in range(9)]                       # everything on one voltage, per unit on 100 MVA
    zb = 230 ** 2 / 100
    grid(net, b[0], vm_pu=1.04, s_sc_max_mva=1e4)
    pp.create_gen(net, b[1], 163, vm_pu=1.025, sn_mva=192), pp.create_gen(net, b[2], 85, vm_pu=1.025, sn_mva=128)
    omega = 2 * math.pi * 60
    for x, y, r, xx, c in ((1, 4, 0, .0576, 0), (2, 7, 0, .0625, 0), (3, 9, 0, .0586, 0), (4, 5, .01, .085, .176), (4, 6, .017, .092, .158), (5, 7, .032, .161, .306), (6, 9, .039, .17, .358), (7, 8, .0085, .072, .149), (8, 9, .0119, .1008, .209)):
        pp.create_line_from_parameters(net, b[x - 1], b[y - 1], 1, r * zb, xx * zb, c / zb / omega * 1e9, 5, type='ol')
    for x, p, q in ((5, 125, 50), (6, 90, 30), (8, 100, 35)):
        pp.create_load(net, b[x - 1], p, q)
    result = ok(study('critical_clearing', net, frequency=60, machines='ext_grid0; 23.64; 0.0608\ngen0; 6.4; 0.1198\ngen1; 3.01; 0.1813', line_id='line5'))
    cct = result['cct']['line5 at bus6']
    assert 158 <= cct <= 168, result['cct']


def test_rating_of_a_drake_conductor():
    """795 kcmil Drake: 40 C air, 100 C conductor, 0.61 m/s across, full sun, 0.5/0.5: about 990 to 1030 A."""
    value = line_rating.ampacity(40, 100, 0.61, 90, 0.02814, 9.390e-5, 0.5, 0.5, 1015)
    assert 980 < value < 1040, value
    assert line_rating.ampacity(20, 100, 0.61, 90, 0.02814, 9.39e-5, 0.5, 0.5, 1015) > 1.1 * value > line_rating.ampacity(40, 100, 0, 90, 0.02814, 9.39e-5, 0.5, 0.5, 1015)
    result = ok(study('line_rating', nw.case9(), air_c=0, wind_ms=3))
    assert all(f > 1.5 for f in result['factors'].values()), result['factors']


def test_factors_after_an_outage():
    net = nw.case39()
    result = ok(study('sensitivity', net, mode='bus', bus_ids=['bus10'], line_id='line2'))
    net.line.at[2, 'in_service'] = False
    pp.rundcpp(net)
    before = net.res_line.p_from_mw.copy()
    pp.create_sgen(net, 10, 1.0)
    pp.rundcpp(net)
    for i in net.line.index:
        if f'line{i}' in result['otdf']:
            assert abs(result['otdf'][f'line{i}'] - (net.res_line.p_from_mw.at[i] - before.at[i])) < 1e-3, i


def test_own_outage_groups_and_actions():
    net = ring(load=(0, 30, 60), max_i_ka=0.4)
    result = ok(study('contingency_cases', net, outages='groups', groups='line0; line2\nline0', actions='load1; off'))
    states = result['states']
    assert states['line0 + line2'][0] == 'broken' and states['line0'][0] == 'solved' and 'load1 off' in states['line0'][1], states
    day = ok(study('contingency_cases', ring(load=(0, 30, 60), max_i_ka=0.4), outages='sweep', load_profile='0.2 1'))
    assert day['critical'][0] == 0 and day['critical'][1] == 2, day['critical']


def test_hydro_energy_limit_and_n1_commitment():
    units = [dict(pmin=0, pmax=100, cost=5, noload=0, start=0, up=1, down=1, ramp=math.inf, always=False, energy=100.0), dict(pmin=0, pmax=200, cost=50, noload=0, start=0, up=1, down=1, ramp=math.inf, always=False)]
    _o, power, *_x, cost = unit_commitment.solve(units, [80.0, 80.0], [0.0, 0.0], 0.0)
    assert abs(power[0].sum() - 100) < 1e-6 and abs(cost - (500 + 3000)) < 1e-3
    net = ring(load=(0, 0, 90), max_i_ka=0.4)                 # one line carries 76 MVA: N-1 leaves 76 MW from the cheap side
    pp.create_gen(net, 2, 0, max_p_mw=100, min_p_mw=0)
    typed = dict(hours=1, load_profile='1', units='ext_grid0; 0; 500; 10\ngen0; 0; 100; 100', reserve_percent=0)
    free, safe = (ok(study('unit_commitment', net, n1=flag, **typed))['cost'] for flag in ('false', 'true'))
    limit = math.sqrt(3) * 110 * 0.4
    assert abs(free - 900) < 1 and abs(safe - (10 * limit + 100 * (90 - limit))) < 5, (free, safe, limit)


def test_recurring_outages():
    net = ring(load=(0, 10, 10))
    result = ok(study('outage_planning', net, n1='false', outages='line0; 2027-03-01; 2027-03-01; check; weekly x 3'))
    assert [p['from'][:10] for p in result['periods']] == ['2027-03-01', '2027-03-08', '2027-03-15']


def test_rei_equivalent():
    full = nw.case39()
    keep = [f'bus{b}' for b in (15, 16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35)]
    result = ok(study('network_reduction', full, bus_ids=keep, equivalent='rei'))
    assert not any('does not converge here' in n for n in result['notes']), result['notes']
    assert result['max_difference_percent'] < 0.05, result['max_difference_percent']


if __name__ == '__main__':
    run_all(dict(globals()))
