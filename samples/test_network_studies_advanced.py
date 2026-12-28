"""Operating-point short circuit, IEC 61363, stability with outages, probabilistic load flow, generation
adequacy and redispatch against closed formulas and published values.

Run with ``python samples/test_network_studies_advanced.py``.
"""
from __future__ import annotations

import math

from network_study_helpers import grid, line, ok, run_all, study

import pandapower as pp
import pandapower.networks as nw
import pandapower.shortcircuit as sc


def two_bus(load=0.0, km=30, **data):
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110), pp.create_bus(net, 110)
    grid(net, a)
    line(net, a, b, km, **data)
    pp.create_load(net, b, load)
    return net


def test_operating_point_fault_without_load_is_iec_without_c():
    """No load, 1.0 p.u.: E / Z. IEC 60909 uses c E / Z, and the grid impedance itself holds the same c."""
    net = two_bus()
    result = ok(study('complete_short_circuit', net))
    sc.calc_sc(net, case='max', ip=False)
    for b in (0, 1):
        assert abs(result['ik_ka'][f'bus{b}'] - net.res_bus_sc.ikss_ka.at[b] / 1.1) < 1e-4, (b, result['ik_ka'], net.res_bus_sc)
    one = ok(study('complete_short_circuit', net, fault='1ph', bus_ids=['bus1']))
    zg = 1.1 * 110 ** 2 / 3000 * complex(0.1, 1) / math.sqrt(1.01)
    z1, z0 = zg + 30 * complex(0.06, 0.4), complex(0.1, 1) * zg.imag + 30 * complex(0.2, 1.2)
    assert abs(one['ik_ka']['bus1'] - math.sqrt(3) * 110 / abs(2 * z1 + z0)) < 2e-3, (one['ik_ka'], math.sqrt(3) * 110 / abs(2 * z1 + z0))
    two = ok(study('complete_short_circuit', net, fault='2ph', bus_ids=['bus1']))
    three = ok(study('complete_short_circuit', net, bus_ids=['bus1']))
    assert abs(two['ik_ka']['bus1'] / three['ik_ka']['bus1'] - math.sqrt(3) / 2) < 1e-6


def test_converter_support_raises_the_fault_current():
    net = two_bus(load=20)
    pp.create_sgen(net, 1, 50, sn_mva=60, k=1.2)
    without = ok(study('complete_short_circuit', net, k_factor=0, bus_ids=['bus1']))['ik_ka']['bus1']
    support = ok(study('complete_short_circuit', net, k_factor=2, i_max=1.0, bus_ids=['bus1']))['ik_ka']['bus1']
    assert 0 < support - without <= 2 * 60 / (math.sqrt(3) * 110), (without, support)


def test_iec61363_generator():
    """1000 kVA, 690 V, no load, no cable: I" = U / (sqrt(3) Z"), and the decay ends at U / (sqrt(3) Zd)."""
    result = ok(study('iec61363', voltage=690, frequency=60, preload_percent=0, duration_ms=1500, sources='generator; G1; 1000; 15; 22; 200; 1; 25; 250; 0.8'))
    zb = 690 ** 2 / 1e6
    source = result['sources'][0]
    assert abs(source['ikdd'] - 690 / math.sqrt(3) / (zb * math.hypot(0.01, 0.15))) < 0.5
    assert abs(source['ikd'] - 690 / math.sqrt(3) / (zb * math.hypot(0.01, 2.0))) < 0.5
    assert abs(source['t2'] - 0.025 * (0.01 ** 2 + 0.15 ** 2) * 0.22 / ((0.01 ** 2 + 0.15 * 0.22) * 0.15)) < 1e-9
    half = 0.5 / 60
    ikd1 = 690 / math.sqrt(3) / (zb * math.hypot(0.01, 0.22))
    assert source['ikdd'] < result['ip_a'] < math.sqrt(2) * 2 * source['ikdd'] and ikd1 < source['ikdd'] and half > 0
    motor = ok(study('iec61363', sources='generator; G; 1000; 15\nmotor; M; 200'))
    assert motor['ip_a'] > ok(study('iec61363', sources='generator; G; 1000; 15'))['ip_a']


def test_stability_margin_after_an_outage():
    """Two equal lossless lines: with one out the maximum power halves, V^2 / (2 X) at unity power factor."""
    net = two_bus(load=20, km=100, r_ohm_per_km=1e-6)
    line(net, 0, 1, 100, r_ohm_per_km=1e-6)
    result = ok(study('pv_contingency', net))
    assert abs(result['intact_mw'] - 110 ** 2 / (2 * 20)) < 0.01 * 110 ** 2 / 40, result['intact_mw']
    for value in result['limits'].values():
        assert abs(value - 110 ** 2 / (2 * 40)) < 0.01 * 110 ** 2 / 80 + 0.2, result['limits']


def test_probabilistic_load_flow_matches_the_linear_theory():
    """One load P with standard deviation s over a line: V falls by R P / U^2, so sigma(V) = R s P / U^2."""
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 20), pp.create_bus(net, 20)
    grid(net, a)
    line(net, a, b, 5, r_ohm_per_km=0.2, x_ohm_per_km=0.1, max_i_ka=0.3)
    pp.create_load(net, b, 4.0)
    for method in ('quasi', 'random'):
        stats = ok(study('probabilistic_load_flow', net, samples=512, method=method, load_sigma_percent=10, renewables='constant'))['stats']
        assert abs(stats['std_vm']['bus1'] - 1.0 * 0.4 / 400) < 0.08 * 0.001, (method, stats)
        assert abs(stats['mean_vm']['bus1'] - (1 - 1.0 * 4 / 400)) < 5e-4


RTS_WEEKS = [86.2, 90.0, 87.8, 83.4, 88.0, 84.1, 83.2, 80.6, 74.0, 73.7, 71.5, 72.7, 70.4, 75.0, 72.1, 80.0, 75.4, 83.7, 87.0, 88.0, 85.6, 81.1, 90.0, 88.7, 89.6, 86.1,
             75.5, 81.6, 80.1, 88.0, 72.2, 77.6, 80.0, 72.9, 72.6, 70.5, 78.0, 69.5, 72.4, 72.4, 74.3, 74.4, 80.0, 88.1, 88.5, 90.9, 94.0, 89.0, 94.2, 97.0, 100.0, 95.2]
RTS_DAYS = [93, 100, 98, 96, 94, 77, 75]


def test_adequacy_of_the_ieee_reliability_test_system():
    """32 units, 3405 MW, peak 2850 MW: the published loss of load expectation is 1.369 days a year."""
    units = '\n'.join(('U12; 12; 2; 5', 'U20; 20; 10; 4', 'U50; 50; 1; 6', 'U76; 76; 2; 4', 'U100; 100; 4; 3', 'U155; 155; 4; 4', 'U197; 197; 5; 3', 'U350; 350; 8; 1', 'U400; 400; 12; 2'))
    peaks = ' '.join(str(w * d / 100) for w in RTS_WEEKS for d in RTS_DAYS)
    result = ok(study('generation_adequacy', pp.create_empty_network(), units=units, peak_mw=2850, load_values=peaks))
    assert abs(result['lole'] - 1.369) < 0.005, result['lole']


def test_adequacy_of_two_units_by_hand():
    """2 x 100 MW with 10 % outage rate, load 150 MW: P(loss) = 1 - 0.81 = 0.19, energy 0.18*50 + 0.01*150."""
    result = ok(study('generation_adequacy', pp.create_empty_network(), units='A; 100; 10; 2', peak_mw=150, load_values='1 1'))
    assert abs(result['lole'] - 0.38) < 1e-9 and abs(result['eens'] - 2 * 10.5) < 1e-6, result


def test_redispatch_relieves_a_line_at_the_right_cost():
    """150 MW over a 100 MVA line: 50 MW move to the expensive side, up 80 and down 10 per MWh."""
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110), pp.create_bus(net, 110)
    pp.create_ext_grid(net, a)
    pp.create_gen(net, b, 0, max_p_mw=200, min_p_mw=0)
    pp.create_line_from_parameters(net, a, b, 1, 1e-4, 0.1, 0, 100 / (math.sqrt(3) * 110))
    pp.create_load(net, b, 150)
    result = ok(study('redispatch', net, n1='false', units='gen0; 80; 0\next_grid0; 0; 10'))
    assert abs(result['change']['gen0'] - 50) < 0.5 and abs(result['cost'] - 50 * 90) < 50, result['change']
    assert result['ac_loading'] < 100.5
    quiet = ok(study('redispatch', two_bus(load=5)))
    assert 'No redispatch' in quiet['verdict']['text']


def test_redispatch_holds_after_outages():
    net = nw.case39()
    result = ok(study('redispatch', net, max_loading_percent=100))
    assert result['cost'] > 0 and result['ac_loading'] < 106, (result['cost'], result['ac_loading'])


if __name__ == '__main__':
    run_all(dict(globals()))
