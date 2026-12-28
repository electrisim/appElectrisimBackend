"""Network reduction, unit commitment, line constants, PSS/E and MATPOWER files.

Run with ``python samples/test_network_studies_operation.py``.
"""
from __future__ import annotations

import itertools
import math

from network_study_helpers import ok, run_all, study

import numpy as np
import pandapower as pp
import pandapower.networks as nw

import script_guard
from network_studies import exchange, unit_commitment
from network_studies.common import Context


def test_reduced_network_gives_the_same_voltages():
    full = nw.case39()
    pp.runpp(full, calculate_voltage_angles=True)
    for keep in ((15, 16, 17, 18, 19, 20, 21, 22, 23, 32, 33, 34, 35), (0, 1, 2, 24, 25, 26, 27, 28, 29, 37, 36, 38, 30, 8), (3, 13)):
        result = ok(study('network_reduction', full, bus_ids=[f'bus{b}' for b in keep]))
        assert result['max_difference_percent'] < 1e-4, (keep, result['max_difference_percent'])
        net = script_guard.run_script(result['files'][0]['content'])['net']
        pp.runpp(net, calculate_voltage_angles=True)
        for b in net.bus.index:
            assert abs(net.res_bus.vm_pu.at[b] - full.res_bus.vm_pu.at[int(net.bus.name.at[b][3:])]) < 1e-6
    assert 'nothing to reduce' in study('network_reduction', full, bus_ids=[f'bus{b}' for b in range(39)])['error']


def test_unit_commitment_against_every_combination():
    """Three units, four hours: the program must find the cheapest of all 4096 on/off patterns."""
    units = [dict(pmin=30, pmax=100, cost=20, noload=100, start=500, up=1, down=1, ramp=math.inf, always=False),
             dict(pmin=20, pmax=80, cost=35, noload=50, start=200, up=1, down=1, ramp=math.inf, always=False),
             dict(pmin=5, pmax=50, cost=70, noload=10, start=20, up=1, down=1, ramp=math.inf, always=False)]
    load, reserve = [60.0, 170.0, 200.0, 90.0], 0.1

    def dispatch(on, demand):
        """Merit order for a given set of running units; None when it does not fit."""
        running = [u for u, state in zip(units, on) if state]
        if sum(u['pmin'] for u in running) > demand or sum(u['pmax'] for u in running) < demand * (1 + reserve):
            return None
        rest, cost = demand - sum(u['pmin'] for u in running), sum(u['pmin'] * u['cost'] + u['noload'] for u in running)
        for u in sorted(running, key=lambda u: u['cost']):
            step = min(rest, u['pmax'] - u['pmin'])
            cost, rest = cost + step * u['cost'], rest - step
        return cost
    states = list(itertools.product((0, 1), repeat=3))
    best = {s: dispatch(s, load[0]) for s in states}
    best = {s: c for s, c in best.items() if c is not None}
    for demand in load[1:]:
        new = {}
        for s in states:
            cost = dispatch(s, demand)
            if cost is None:
                continue
            new[s] = cost + min(c + sum(u['start'] for u, a, b in zip(units, p, s) if b and not a) for p, c in best.items())
        best = new
    _out, _p, _on, _c, unserved, cost = unit_commitment.solve(units, load, [0.0] * 4, reserve)
    assert sum(unserved) < 1e-6 and abs(cost - min(best.values())) < 1e-3 * cost, (cost, min(best.values()))


def test_unit_commitment_respects_a_line():
    """The cheap source sits behind a line of 100 MVA: the rest must come from the expensive unit."""
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110), pp.create_bus(net, 110)
    pp.create_ext_grid(net, a)
    pp.create_gen(net, b, 10, max_p_mw=200, min_p_mw=0)
    pp.create_line_from_parameters(net, a, b, 10, 0.001, 0.4, 0, 100 / (math.sqrt(3) * 110))
    pp.create_load(net, b, 150)
    typed = 'ext_grid0; 0; 500; 20\ngen0; 0; 200; 60'
    free = ok(study('unit_commitment', net, hours=2, load_profile='1 1', units=typed, network=False, reserve_percent=0))
    tied = ok(study('unit_commitment', net, hours=2, load_profile='1 1', units=typed, network=True, reserve_percent=0))
    assert abs(free['cost'] - 2 * 150 * 20) < 1e-3
    assert abs(tied['cost'] - 2 * (100 * 20 + 50 * 60)) < 1.0, tied['cost']


def test_minimum_up_time():
    units = [dict(pmin=0, pmax=100, cost=10, noload=0, start=0, up=1, down=1, ramp=math.inf, always=True),
             dict(pmin=10, pmax=100, cost=50, noload=0, start=0, up=3, down=1, ramp=math.inf, always=False)]
    # one peak in hour 4: the second unit is needed there and must then run for three hours
    _o, _p, on, *_ = unit_commitment.solve(units, [80.0, 80.0, 80.0, 120.0, 80.0, 80.0, 80.0], [0.0] * 7, 0.0)
    hours = [h for h, state in enumerate(on[1]) if state]
    assert len(hours) == 3 and 3 in hours and hours[-1] - hours[0] == 2, on


def test_line_constants_of_a_four_wire_line():
    """Kersting, Distribution System Modeling and Analysis, example 4.1: phase impedances in ohm per mile."""
    foot, mile = 0.3048, 1.609344
    result = ok(study('line_constants', frequency=60, earth_resistivity=100, voltage_kv=12.47, diameter_mm=0.721 * 25.4, r_ohm_km=0.306 / mile, gmr_mm=0.0244 * 304.8,
                      earth_diameter_mm=0.563 * 25.4, earth_r_ohm_km=0.592 / mile, earth_gmr_mm=0.00814 * 304.8,
                      conductors=f'A; 0; {29 * foot}\nB; {2.5 * foot}; {29 * foot}\nC; {7 * foot}; {29 * foot}\nN; {4 * foot}; {25 * foot}'))
    z = np.array([[complex(*v) for v in row] for row in result['z_phase']]) * mile
    expected = {(0, 0): 0.4576 + 1.0780j, (0, 1): 0.1560 + 0.5017j, (0, 2): 0.1535 + 0.3849j, (1, 1): 0.4666 + 1.0482j, (1, 2): 0.1580 + 0.4236j, (2, 2): 0.4615 + 1.0651j}
    for (i, k), value in expected.items():
        assert abs(z[i, k] - value) < 0.004 * abs(value), (i, k, z[i, k], value)
    # positive sequence without earth wire: w u0/2pi ln(GMD/GMR) and 2 pi e0 / ln(GMD/r), high above ground
    high = ok(study('line_constants', frequency=50, voltage_kv=110, diameter_mm=20, r_ohm_km=0.1, gmr_mm=8, conductors='A; 0; 300\nB; 5; 300\nC; 10; 300'))['circuits'][0]
    gmd = (5 * 5 * 10) ** (1 / 3)
    assert abs(high['x1'] - 0.0628318 * math.log(gmd / 0.008)) < 1e-4 and abs(high['c1'] - 55.6325 / math.log(gmd / 0.010)) < 0.1, high
    assert 'three (one circuit) or six' in study('line_constants', conductors='A; 0; 10')['error']


def _loss(net):
    pp.runpp(net, calculate_voltage_angles=True, init='dc', max_iteration=30)
    return net.res_bus.vm_pu.to_numpy()


def test_files_written_and_read_again():
    for net in (nw.case39(), nw.example_multivoltage(), nw.create_cigre_network_mv(with_der='pv_wind')):
        model = exchange.bus_branch(Context(net, {}, {}))
        for name, text in (('x.raw', exchange.write_raw(model, net.f_hz)), ('x.m', exchange.write_matpower(model))):
            again, _notes = exchange.read_file(name, text)
            assert np.abs(_loss(again) - model[1][:, 7]).max() < 1e-4, name


RAW = """0, 100.00, 33, 0, 1, 50.00 / example with a 3-winding transformer
two lines of title
second title line
1,'GRID        ',220.0,3,1,1,1,1.0,0.0
2,'MV, SIDE A  ',110.0,1,1,1,1,1.0,0.0
3,'LV          ',20.0,1,1,1,1,1.0,0.0
0 / END OF BUS DATA, BEGIN LOAD DATA
2,'1 ',1,1,1,50.0,10.0,0,0,0,0,1,1
3,'1 ',1,1,1,20.0,5.0,0,0,0,0,1,1
0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA
0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA
1,'1 ',0,0,999,-999,1.02,0,100,0,0.2,0,0,1,1,100,999,-999,1,1
0 / END OF GENERATOR DATA, BEGIN BRANCH DATA
0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA
1,2,3,'1 ',1,1,1,0.0,0.0,2,'T3W         ',1,1,1
0.002,0.10,100.0,0.003,0.08,100.0,0.004,0.20,100.0,1.0,0.0
1.0,0.0,0.0,100.0
1.0,0.0,0.0,100.0
1.0,0.0,0.0,50.0
0 / END OF TRANSFORMER DATA, BEGIN AREA DATA
Q
"""


def test_three_winding_transformer_of_a_raw_file():
    net, _notes = exchange.read_raw(RAW)
    assert net.bus.name.at[1] == 'MV, SIDE A'
    vm = _loss(net)
    # the same star circuit solved here directly: S = V conj(I), Gauss iteration
    z12, z23, z31 = 0.002 + 0.1j, 0.003 + 0.08j, 0.004 + 0.2j
    z1, z2, z3 = (z12 + z31 - z23) / 2, (z12 + z23 - z31) / 2, (z23 + z31 - z12) / 2
    v2 = v3 = 1 + 0j
    for _ in range(200):
        i2, i3 = np.conj((0.5 + 0.1j) / v2), np.conj((0.2 + 0.05j) / v3)
        star = 1.02 - z1 * (i2 + i3)
        v2, v3 = star - z2 * i2, star - z3 * i3
    assert abs(vm[1] - abs(v2)) < 1e-6 and abs(vm[2] - abs(v3)) < 1e-6, (vm, abs(v2), abs(v3))


def test_unreadable_files_say_why():
    for name, text, words in (('x.raw', 'hello', 'too short'), ('x.m', 'a = 1', 'not a MATPOWER case'), ('x.xyz', 'a', 'Only PSS/E')):
        try:
            exchange.read_file(name, text)
        except exchange.ImportProblem as problem:
            assert words in str(problem), problem
        else:
            raise AssertionError(name)


if __name__ == '__main__':
    run_all(dict(globals()))
