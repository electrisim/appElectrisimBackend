"""Multiple faults, arc energy method, differential protection, rule sets, filters, second failures, 3-phase estimation.

Run with ``python samples/test_network_studies_protection.py``.
"""
from __future__ import annotations

import copy
import math

from network_study_helpers import grid, line, ok, rows, run_all, study

import numpy as np
import pandapower as pp
import pandapower.networks as nw
import pandapower.shortcircuit as sc

from network_studies import harmonic_filter
from test_network_studies_advanced import two_bus
from test_network_studies_distribution import feeder


def test_one_event_matches_the_sequence_formulas():
    net = two_bus(load=10)
    for event, kind in (('fault; bus1; a; earth', '1ph'), ('fault; bus1; bc', '2ph'), ('fault; bus1; abc', '3ph'), ('fault; bus1; bc; earth', '2phg')):
        several = ok(study('multiple_faults', net, events=event))['currents'][0]
        single = ok(study('complete_short_circuit', net, fault=kind, bus_ids=['bus1']))['ik_ka']['bus1']
        assert abs(max(several) - single) < 2e-3 * single, (event, several, single)


def test_two_single_phase_faults_in_an_unearthed_network():
    """Unearthed: one earth fault carries nothing, earth faults of two phases at two places a cross-country fault."""
    net = pp.create_empty_network()
    a, b, c = pp.create_bus(net, 110), pp.create_bus(net, 20), pp.create_bus(net, 20)
    grid(net, a)
    pp.create_transformer_from_parameters(net, a, b, 40, 110, 20, 0.5, 12, 20, 0.05, vector_group='YNd', shift_degree=30, vk0_percent=12, vkr0_percent=0.5, mag0_percent=100, mag0_rx=0, si0_hv_partial=0.9)
    line(net, b, c, 5, r_ohm_per_km=0.2, x_ohm_per_km=0.35)
    pp.create_load(net, c, 1)
    one = ok(study('multiple_faults', net, events='fault; bus1; a; earth'))['currents'][0]
    two = ok(study('multiple_faults', net, events='fault; bus1; a; earth\nfault; bus2; b; earth'))['currents']
    assert max(one) < 0.05 and max(two[0]) > 2 and abs(max(two[0]) - max(two[1])) < 0.02 * max(two[0]), (one, two)


def test_open_conductor_stops_the_current_of_that_phase():
    result = ok(study('multiple_faults', two_bus(load=30), events='open; line0; a'))
    ia, ib, ic = result['currents'][0]
    assert ia < 1e-9 and ib > 0.05 and ic > 0.05 and result['voltages']['bus1'][0] < result['voltages']['bus1'][1], result['currents']


def test_load_infeed_raises_the_fault_current():
    net = two_bus(load=50)
    without, with_motors = (ok(study('complete_short_circuit', net, load_infeed=k, bus_ids=['bus1']))['ik_ka']['bus1'] for k in (0, 1))
    assert 0.8 * 50 < (with_motors - without) * math.sqrt(3) * 110 < 1.05 * 50, (without, with_motors)


def test_dc_by_the_resistive_method():
    result = ok(study('dc_short_circuit', voltage=125, method='ieee', sources='battery; B; 5; 0; 20\nrectifier; C; 1; 0; 27; 6; 100'))
    assert abs(result['ik_a'] - (1.05 * 125 / 0.025 + 1.5 * 27e3 / 135)) < 0.5, result['ik_a']


def test_arc_energy():
    net = pp.create_empty_network()
    a = pp.create_bus(net, 0.4)
    grid(net, a, s_sc_max_mva=20, s_sc_min_mva=15, rx_max=0.2, rx_min=0.2)
    b = pp.create_bus(net, 0.4)
    line(net, a, b, 0.01)
    result = ok(study('arc_flash_dguv', net, bus_ids=['bus0'], clearing_s=0.1, distance_mm=300))
    assert abs(result['energy']['bus0'] - 0.29 / 0.2 ** 0.17 * 20 * 0.1 * 1000) < 1, result['energy']


def test_differential_protection_is_stable_and_sensitive():
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110), pp.create_bus(net, 20)
    grid(net, a)
    pp.create_transformer_from_parameters(net, a, b, 40, 110, 20, 0.5, 12, 20, 0.1, tap_side='hv', tap_neutral=0, tap_min=-9, tap_max=9, tap_step_percent=1.5, tap_pos=0)
    pp.create_load(net, b, 20)
    result = ok(study('differential_protection', net))
    pickup, slope1, slope2, high, remark = result['settings']['trafo0']
    assert remark == 'ok' and slope1 >= 100 * (0.10 + 0.02 + 0.135 + 0.05) and 0.2 <= pickup < 0.6 and high >= 8, result['settings']


def test_connection_rules():
    net = two_bus(load=1, km=5)
    sk = ok(study('connection_request', net, bus_id='bus1', s_mva=5))['sk_mva']
    dach = ok(study('connection_request', net, bus_id='bus1', s_mva=5, rules='dach', harmonics='5; 3', single_phase_mva=1, converter_mva=5, ripple_hz=216.7))
    amps = 5000 / (math.sqrt(3) * 110)
    assert abs(rows(dach, 'Harmonic currents')[0]['limit'] - 0.015 * math.sqrt(sk / 5) * amps) < 1e-9
    assert abs(dach['checks']['Voltage unbalance'][0] - 100 / sk) < 1e-9 and 'Loss of the ripple control signal' in dach['checks']
    notch = dach['checks']['Commutation notch'][0]
    assert abs(notch - 100 * (5 / sk) / (5 / sk + 0.04)) < 1e-9


def test_double_tuned_filter():
    """It must behave like two single-tuned filters side by side."""
    w = 2 * math.pi * 50
    p = harmonic_filter.double_tuned(4, 20, w, 5, 7, 1e9)
    for h in (1, 3, 4.5, 6, 8, 11, 20):
        single = []
        for n in (5, 7):
            xc = 20 ** 2 / 2 * n ** 2 / (n ** 2 - 1)
            single.append(1j * h * xc / n ** 2 - 1j * xc / h)
        both = single[0] * single[1] / (single[0] + single[1])
        assert abs(harmonic_filter.double_impedance(p, h * w) - both) < 1e-6 * abs(both), h
    assert abs(harmonic_filter.double_impedance(p, 5 * w)) < 1e-3
    result = ok(study('harmonic_filter', filter='double', voltage_kv=20, q_mvar=4, tuning_order=4.9, second_order=6.9, harmonics='5; 20\n7; 15'))
    assert result['thd'][1] < result['thd'][0] and abs(result['reactive'] - 4) < 0.01


def test_own_cable_types_are_used():
    net = nw.create_cigre_network_mv()
    types = '\n'.join(f'Own {a}; 20; {a}; {i}; {r}; 0.12; 200' for a, i, r in ((150, 319, 0.206), (240, 417, 0.125), (400, 535, 0.0778)))
    result = ok(study('cable_sizing', net, catalogue=types, min_vm_pu=0.95))
    assert all('Own' in r['best'] for r in rows(result, 'Recommended'))


def test_measured_series():
    net = two_bus(load=10)
    values = [8 + 4 * k / 99 for k in range(100)]
    stats = ok(study('probabilistic_load_flow', net, samples=400, method='random', renewables='constant', series='load0\n' + '\n'.join(map(str, values))))
    low = copy.deepcopy(net)
    low.load['p_mw'] = 10.0
    pp.runpp(low)
    assert abs(stats['stats']['mean_vm']['bus1'] - low.res_bus.vm_pu.at[1]) < 2e-5


def test_second_failures_and_stuck_breakers():
    """Two lines in parallel, 1 failure a year and 10 h each: 1*1*20/8760 events of 5 h."""
    net = two_bus(load=1, km=10)
    line(net, 0, 1, 10)
    params = dict(protection='every', element_rates='line0; 1; 10\nline1; 1; 10')
    first = ok(study('reliability', net, **params))['indices']
    both = ok(study('reliability', net, second_failures='true', **params))['indices']
    assert first['saifi'] == 0 and abs(both['saifi'] - 20 / 8760) < 1e-9 and abs(both['saidi'] - 20 / 8760 * 5) < 1e-9, both
    net, params = feeder(1)
    plain, stuck = (ok(study('reliability', net, **{**params, 'breaker_failure_percent': p}))['indices']['saifi'] for p in (0, 10))
    assert abs(stuck - plain - 0.1 * (1.4 - (1000 * .2 + 800 * .6 + 700 * .4 + 500 * .2) / 3000)) < 1e-9, (plain, stuck)


def test_recloser_places():
    net, params = feeder(0)
    result = ok(study('reliability', net, **{**params, 'task': 'reclosers', 'remote_count': 2}))
    assert result['saifi'][0] > result['saifi'][1] >= result['saifi'][2] and abs(result['saifi'][0] - 2.2) < 1e-9, result['saifi']


def test_unbalanced_state_estimation():
    net = nw.create_cigre_network_lv()
    keep = [b for b in net.bus.index if 2 <= b <= 18]
    small = pp.select_subnet(net, keep)
    pp.create_ext_grid(small, 2, s_sc_max_mva=100, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
    for column, factor in (('r0_ohm_per_km', 'r_ohm_per_km'), ('x0_ohm_per_km', 'x_ohm_per_km')):
        small.line[column] = 4 * small.line[factor]
    small.line['c0_nf_per_km'] = small.line.c_nf_per_km
    pp.create_asymmetric_load(small, 18, 0.02, 0.005, 0.0)
    result = ok(study('state_estimation', small, phases='unbalanced'))
    assert result['verdict']['tone'] == 'good' and result['removed'] == 1, result['verdict']
    from network_studies.common import Context
    from network_studies.unbalanced_load_flow import prepare
    reference = copy.deepcopy(small)
    prepare(Context(reference, {}, {}))
    pp.runpp_3ph(reference, max_iteration=100)
    for n, b in enumerate(small.bus.index):
        found = result['voltages'].get(f'bus{b}')
        if found:
            assert max(abs(found[k] - reference.res_bus_3ph[f'vm_{p}_pu'].at[b]) for k, p in enumerate('abc')) < 0.006, (b, found)
    assert np is not None and sc is not None and n > 3


if __name__ == '__main__':
    run_all(dict(globals()))
