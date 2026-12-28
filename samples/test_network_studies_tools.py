"""Planning and equipment tools of the network studies against standard values and direct calculations.

Run with ``python samples/test_network_studies_tools.py``.
"""
from __future__ import annotations

import copy
import math

from network_study_helpers import grid, line, ok, rows, run_all, study

import numpy as np
import pandapower as pp
import pandapower.networks as nw

import script_guard
from network_studies import exchange, harmonic_filter, motor_identification, unit_commitment
from network_studies.common import Context
from test_network_studies_distribution import feeder


def test_motor_from_a_known_circuit():
    """Data sheet values calculated from a circuit must lead back to a circuit with the same behaviour."""
    true = np.array([0.012, 0.085, 3.2, 0.014, 0.16, 0.08, 0.07])
    slip = 0.012
    i, t, power = motor_identification.performance(true, slip)
    scale = 1 / abs(i)                                      # base: rated apparent power
    cos_phi, torque = float(power / abs(i)), float(t * scale)
    i1, t1, _ = motor_identification.performance(true, 1.0)
    curve = motor_identification.performance(true, np.linspace(slip, 1, 400))[1]
    eta = torque * (1 - slip)  / cos_phi
    result = ok(study('motor_identification', voltage_kv=6, p_kw=500, cos_phi=cos_phi, efficiency_percent=100 * eta, pole_pairs=2, speed_rpm=1500 * (1 - slip), i_start=float(abs(i1) * scale),
                      t_start=float(t1 / t), t_max=float(curve.max() / t)))
    assert result['worst_percent'] < 1.0, result['worst_percent']
    assert 'synchronous speed' in study('motor_identification', speed_rpm=1600)['error']


def test_flickermeter_standard_points():
    """IEC 61000-4-15: these rectangular voltage changes must give Pst = 1 within 5 % (230 V, 50 Hz)."""
    for per_minute, change in ((2, 2.211), (7, 1.459), (39, 0.906), (110, 0.725), (1620, 0.402)):
        value = ok(study('flickermeter', source='steps', changes_per_minute=per_minute, change_percent=change))['pst']
        assert abs(value - 1) < 0.05, (per_minute, value)


def test_flickermeter_reads_a_recording():
    t = np.arange(0, 60, 1 / 100)
    text = '\n'.join(f'{a:.3f}; {230 * (1 + 0.00362 * math.copysign(1, math.sin(math.pi * 110 / 60 * a + 1e-6))):.5f}' for a in t)
    assert abs(ok(study('flickermeter', source='rms', samples=text))['pst'] - 1) < 0.08
    assert 'at least 200 pairs' in study('flickermeter', source='rms', samples='0; 230')['error']


def test_single_tuned_filter():
    result = ok(study('harmonic_filter', voltage_kv=20, q_mvar=2, tuning_order=5, quality=60, sk_mva=250, harmonics='5; 20\n7; 10'))
    w = 2 * math.pi * 50
    l, c = result['l_mh'] / 1000, result['c_uf'] / 1e6
    assert abs(1 / math.sqrt(l * c) / w - 5) < 1e-9                                   # tuned
    assert abs(20 ** 2 / (1 / (w * c) - w * l) - 2) < 1e-9                            # reactive power
    assert abs(result['r_ohm'] - 5 * w * l / 60) < 1e-9 and result['thd'][1] < 0.6 * result['thd'][0]
    z = harmonic_filter.filter_impedance('single', result['r_ohm'], l, c, 0, 5 * w)
    assert abs(z - result['r_ohm']) < 1e-9


def test_transformer_factors_by_hand():
    """Fundamental 100 %, fifth 20 %: FHL = (1 + 25*0.04) / 1.04, K = 1 + 25*0.04."""
    result = ok(study('transformer_harmonics', harmonics='5; 20', eddy_percent=10, eddy_share=0.1, exponent=1.7))
    assert abs(result['fhl'] - 2 / 1.04) < 1e-9 and abs(result['k_factor'] - 2.0) < 1e-9
    assert abs(result['imax_pu'] - math.sqrt(1.1 / (1 + 0.1 * 2 / 1.04))) < 1e-9
    assert abs(result['k_european'] - math.sqrt(1 + 0.1 / 1.1 * (1 / 1.04) * 5 ** 1.7 * 0.04)) < 1e-9


def lv_feeder():
    net = pp.create_empty_network()
    a, b, c = (pp.create_bus(net, 0.4) for _ in range(3))
    grid(net, a)
    for x, y in ((a, b), (b, c)):
        pp.create_line_from_parameters(net, x, y, 0.1, 0.2, 0.08, 0, 0.3, type='cs')
    pp.create_load(net, b, 0.02), pp.create_load(net, c, 0.01)
    return net


def test_feeder_scaling_and_coincidence():
    net = lv_feeder()
    result = ok(study('feeder_analysis', net, task='scale', line_id='line0', measured_kw=24))
    factor = float(result['tiles'][0]['value'])
    net2 = copy.deepcopy(net)
    net2.load['scaling'] = factor
    pp.runpp(net2)
    assert abs(1000 * net2.res_line.p_from_mw.at[0] - 24) < 0.01
    # 20 and 10 customers of 5 kW: 30 behind the first line, 10 behind the second
    result = ok(study('feeder_analysis', net, task='coincidence', g_infinity=0.2, customers='load0; 20; 5\nload1; 10; 5'))
    table = {r['line']: r for r in rows(result, 'Lines with coincident')}
    g30, g10 = 0.2 + 0.8 / math.sqrt(30), 0.2 + 0.8 / math.sqrt(10)
    assert abs(table['line0']['kw'] - 150 * g30) < 1e-6 and abs(table['line1']['kw'] - 50 * g10) < 1e-6
    v1 = 1 - 0.150 * g30 * 0.02 / 0.16
    assert abs(result['voltages']['bus1'] - v1) < 1e-9
    profile = ok(study('feeder_analysis', nw.create_cigre_network_lv()))
    assert profile['charts'] and profile['verdict']['tone'] in ('good', 'bad')


def test_outage_plan_finds_the_overlap():
    """Two lines of a ring may be out one after the other, not together."""
    net = pp.create_empty_network()
    b = [pp.create_bus(net, 110) for _ in range(3)]
    grid(net, b[0])
    for x, y in ((0, 1), (1, 2), (2, 0)):
        line(net, b[x], b[y], 10)
    pp.create_load(net, b[1], 10), pp.create_load(net, b[2], 10)
    bad = ok(study('outage_planning', net, n1='false', outages='line0; 2027-03-01; 2027-03-05\nline2; 2027-03-04; 2027-03-08'))
    assert [p['state'] for p in bad['periods']] == ['fine', 'not possible', 'fine'] and bad['periods'][1]['from'] == '2027-03-04 00:00', bad['periods']
    good = ok(study('outage_planning', net, outages='line0; 01.03.2027; 03.03.2027\nline2; 04.03.2027; 08.03.2027'))
    assert [p['state'] for p in good['periods']] == ['at risk', 'at risk'], good['periods']


def test_investment_by_hand():
    """10 000 saves 100 MWh * 20 a year for 10 years at 5 %: present value of the saving 7.7217 * 2000."""
    result = ok(study('investment_comparison', interest_percent=5, years=10, price_mwh=20, price_ens_mwh=0, variants='Now; 0; 0; 200\nNew cable; 10000; 0; 100; 0; 10'))
    annuity = (1 - 1.05 ** -10) / 0.05
    assert abs(result['totals']['Now'] - 4000 * annuity) < 1e-6 and abs(result['totals']['New cable'] - (10000 + 2000 * annuity)) < 1e-6
    assert 'New cable is the cheapest' in result['verdict']['text']


def test_energy_yield_of_one_turbine():
    """Without network losses the energy is the integral of the power curve over the Weibull distribution."""
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110), pp.create_bus(net, 110)
    grid(net, a), line(net, a, b, 10)
    pp.create_sgen(net, b, 10.0)
    result = ok(study('energy_yield', net, mean_wind=8, weibull_k=2, wake_percent=0, availability_percent=100))
    from network_studies.probabilistic_load_flow import wind_power
    v = np.linspace(0, 40, 40001)
    scale = 8 / math.gamma(1.5)
    exact = 8760 * 10 * np.sum(wind_power(v) * 2 / scale * (v / scale) * np.exp(-(v / scale) ** 2)) * 0.001
    assert abs(result['gross_mwh'] - exact) < 0.005 * exact, (result['gross_mwh'], exact)
    assert 0 < result['loss_mwh'] < 0.002 * exact
    sun = ok(study('energy_yield', net, resource='solar', full_load_hours=1000, availability_percent=100))
    assert abs(sun['gross_mwh'] - 10000) < 60


def test_restoration_plan_of_the_test_feeder():
    net, params = feeder(3)
    result = ok(study('reliability', net, **{**params, 'task': 'restoration', 'fault_id': 'line2'}))
    assert result['waiting'] == ['load1'], result['waiting']       # its joint has no switch towards the fault
    actions = [a for a, _s in result['steps']]
    assert actions[0] == 'Trips by itself' and any('other side' in a for a in actions) and any('isolate' in a for a in actions), result['steps']
    net, params = feeder(2)            # without the second supply the end of the feeder waits
    waiting = ok(study('reliability', net, **{**params, 'task': 'restoration', 'fault_id': 'line2'}))['waiting']
    assert waiting == ['load1', 'load2', 'load3'], waiting


def test_remote_switches_lower_saidi():
    net, params = feeder(3)
    full = ok(study('reliability', net, **{**params, 'task': 'remote', 'remote_count': 10, 'remote_h': 0.01}))
    assert full['saidi'][0] > full['saidi'][-1] and all(a >= b for a, b in zip(full['saidi'], full['saidi'][1:]))
    # nothing chosen: the same SAIDI as the indices give with manual switching
    index = ok(study('reliability', net, **params))['indices']['saidi']
    assert abs(full['saidi'][0] - index) < 1e-6, (full['saidi'][0], index)


def test_battery_and_regulator_repair_a_weak_feeder():
    net = pp.create_empty_network()
    b = [pp.create_bus(net, 0.4) for _ in range(4)]
    grid(net, b[0])
    for x, y in zip(b, b[1:]):
        pp.create_line_from_parameters(net, x, y, 0.15, 0.32, 0.08, 0, 0.2, type='cs')
    for x in b[1:]:
        pp.create_load(net, x, 0.03)
    before = ok(study('capacitor_placement', net, equipment='regulator', min_vm_pu=0.95))
    assert before['left'] == 0, before['verdict']
    battery = ok(study('capacitor_placement', net, equipment='storage', min_vm_pu=0.95))
    assert battery['mw'] > 0 and battery['place'] in ('bus2', 'bus3'), battery['verdict']
    pp.create_sgen(net, int(battery['place'][3:]), battery['mw'])
    pp.runpp(net)
    assert net.res_bus.vm_pu.min() >= 0.95 - 1e-4


def test_tap_sensitivity():
    net = nw.mv_oberrhein()
    result = ok(study('sensitivity', net, mode='tap'))
    row = next(r for r in rows(result, 'Effect of one tap') if r['trafo'] == 'trafo114')
    pp.runpp(net)
    before = net.res_bus.vm_pu.copy()
    net.trafo.at[114, 'tap_pos'] += 1
    pp.runpp(net)
    assert abs(100 * (net.res_bus.vm_pu - before).at[net.trafo.lv_bus.at[114]] - row['lv']) < 1e-4


def test_battery_in_the_unit_commitment():
    """Cheap in hour 1, dear in hour 2: it charges with its full 20 MW and gives back 81 % of that."""
    units = [dict(pmin=0, pmax=100, cost=10, noload=0, start=0, up=1, down=1, ramp=math.inf, always=True), dict(pmin=0, pmax=100, cost=100, noload=0, start=0, up=1, down=1, ramp=math.inf, always=False)]
    battery = [dict(mw=20, mwh=40, eta=0.81, start=0.0)]
    _o, power, _on, _c, missing, cost, stored = unit_commitment.solve(units, [50.0, 120.0], [0.0, 0.0], 0.0, batteries=battery)
    assert sum(missing) < 1e-9 and abs(stored[0, 0] + 20) < 1e-6 and abs(stored[0, 1] - 16.2) < 1e-6, stored
    assert abs(cost - (10 * (70 + 100) + 100 * (20 - 16.2))) < 0.1, cost


def test_other_equivalents():
    full = nw.case39()
    keep = [f'bus{b}' for b in (15, 16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35)]
    for kind in ('ward', 'xward', 'load'):
        result = ok(study('network_reduction', full, bus_ids=keep, equivalent=kind))
        assert result['max_difference_percent'] < 0.01, (kind, result['max_difference_percent'])
        net = script_guard.run_script(result['files'][0]['content'])['net']
        pp.runpp(net, calculate_voltage_angles=True)
    # strength of the removed part: a grid of 3000 MVA behind 30 km of line
    small = pp.create_empty_network()
    b = [pp.create_bus(small, 110) for _ in range(3)]
    grid(small, b[0]), line(small, b[0], b[1], 30), line(small, b[1], b[2], 10), pp.create_load(small, b[2], 1)
    table = rows(ok(study('network_reduction', small, bus_ids=['bus1', 'bus2'])), 'Short-circuit equivalent')
    z = 1.1 * 110 ** 2 / 3000 * complex(0.1, 1) / math.sqrt(1.01) + 30 * complex(0.06, 0.4)
    assert abs(table[0]['sk'] - 110 ** 2 / abs(z)) < 0.01, table


def test_dc_arc_flash():
    """Arc current from U = I R + (20 + 0.534 G) I^0.12, energy of a point source in the open."""
    result = ok(study('dc_short_circuit', voltage=250, case='max', sources='battery; B; 5; 20; 8', arc_gap_mm=25, arc_distance_mm=455, arc_time_ms=500))
    arc, ip = result['arc_flash'], result['ip_a']
    drop = (20 + 0.534 * 25) * arc['i_arc'] ** 0.12
    assert abs(250 - arc['i_arc'] * 250 / ip - drop) < 0.01
    energy = drop * arc['i_arc'] * 0.5 / (4 * math.pi * 45.5 ** 2) / 4.184
    assert abs(arc['energy'] - energy) < 1e-6 and arc['energy'] < arc['bound']
    box = ok(study('dc_short_circuit', voltage=250, sources='battery; B; 5; 20; 8', arc_gap_mm=25, arc_distance_mm=455, arc_time_ms=500, arc_enclosure='lv_switchgear'))
    assert box['arc_flash']['energy'] > arc['energy']


def test_ucte_file_read_by_pandapower():
    net = nw.case9()
    model = exchange.bus_branch(Context(net, {}, {}))
    model[1][:, 9] = 380.0                       # 345 kV has no UCTE code: same per-unit network on 380 kV
    text, _skipped = exchange.write_ucte(model)
    again, _notes = exchange.read_file('x.uct', text)
    pp.runpp(again, calculate_voltage_angles=True)
    assert np.abs(np.sort(again.res_bus.vm_pu.to_numpy()) - np.sort(model[1][:, 7])).max() < 2e-3
    assert exchange.write_ucte(exchange.bus_branch(Context(nw.create_cigre_network_mv(), {}, {}))) is None


if __name__ == '__main__':
    run_all(dict(globals()))
