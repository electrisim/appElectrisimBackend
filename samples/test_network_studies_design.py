"""Grounding grid, cable pulling, sag and tension, fields, cable temperature over time.

The grid is checked against the worked example of IEEE 80 (70 m x 70 m, 400 ohm m, 1908 A).
Run with ``python samples/test_network_studies_design.py``.
"""
from __future__ import annotations

import math

from network_study_helpers import ok, rows, run_all, study

import numpy as np

from network_studies import cable_pulling, cable_transient, ground_grid, line_fields, sag_tension


def test_formulas_of_ieee_80():
    grid = ground_grid.Grid(70, 70, 11, 11, 0.5, 0.01, 0, 7.5, 0.016)
    out = ground_grid.ieee80(grid, 400, 1908)
    assert abs(out['r'] - 2.78) < 0.01 and abs(out['km'] - 0.89) < 0.01 and abs(out['ki'] - 2.272) < 0.01 and abs(out['mesh'] - 1002.1) < 8, out
    touch, step, cs = ground_grid.tolerable(400, 2500, 0.102, 0.5, 70)
    assert abs(cs - 0.74) < 0.01 and abs(touch - 838.2) < 4 and abs(step - 2686.6) < 15, (touch, step, cs)
    rods = ground_grid.ieee80(ground_grid.Grid(70, 70, 11, 11, 0.5, 0.01, 20, 7.5, 0.016), 400, 1908)
    assert abs(rods['r'] - 2.75) < 0.01 and abs(rods['mesh'] - 747.4) < 12 and abs(rods['step'] - 548.9) < 12, rods


def test_field_calculation():
    # one rod: R = rho / (2 pi L) (ln(8 L / d) - 1)
    ends = np.array([[[0, 0, 3.0 * k / 40], [0, 0, 3.0 * (k + 1) / 40]] for k in range(40)])
    middle = ends.mean(1)

    def rod(rho1, rho2, layer):
        p = ground_grid.potential(middle, ends, 0.008 * np.eye(40), rho1, rho2, layer)
        return 1 / np.linalg.solve((p + p.T) / 2, np.ones(40)).sum()
    closed = 100 / (2 * math.pi * 3) * (math.log(8 * 3 / 0.016) - 1)
    assert abs(rod(100, 100, 0) - closed) < 0.03 * closed, (rod(100, 100, 0), closed)
    # two layers: nearly the same soil, a boundary far away, and in between
    assert abs(rod(100, 100.01, 1.0) - rod(100, 100, 0)) < 0.01 and abs(rod(100, 500, 200) - rod(100, 100, 0)) < 0.3
    assert rod(100, 10, 1.0) < rod(100, 100, 0) < rod(100, 1000, 1.0) and rod(100, 10, 1.0) > rod(10, 10, 0)
    # the voltage is continuous across the boundary, from pieces above and below it
    at = np.array([[2.0, 0, 1.0 - 1e-6], [2.0, 0, 1.0 + 1e-6]])
    v = ground_grid.potential(at, ends, 0.0, 100, 400, 1.0)
    assert np.abs(v[0] - v[1]).max() < 2e-3 * v.max(), np.abs(v[0] - v[1]).max() / v.max()
    r, _ends, _share = ground_grid.solve(ground_grid.Grid(70, 70, 11, 11, 0.5, 0.01, 0, 7.5, 0.016), 400)
    assert abs(r - 2.7) < 0.12, r


def test_ground_grid_study():
    params = dict(rho=400, length_m=70, width_m=70, depth_m=0.5, diameter_mm=10, conductors_x=11, conductors_y=11, rods=0, fault_ka=3.18, split_percent=60, x_r=0, fault_s=0.5, weight=70, surface_m=0.102)
    plain = ok(study('ground_grid', **params))
    assert plain['verdict']['tone'] == 'bad' and abs(plain['touch'] - 1002) < 200, (plain['touch'], plain['verdict'])
    designed = ok(study('ground_grid', **{**params, 'task': 'design', 'rod_length_m': 7.5}))
    assert designed['verdict']['tone'] == 'good' and designed['touch'] <= designed['tolerable'][0], designed['verdict']
    assert designed['charts'][0]['type'] == 'heatmap' and len(designed['charts'][0]['z']) == len(designed['charts'][0]['y'])


def test_pulling_through_a_horizontal_bend():
    """T2 = T1 cosh(mu a) + sqrt(T1^2 + (W R)^2) sinh(mu a)."""
    sections = cable_pulling.route('straight; 100; 0\nbend; 10; 90; horizontal')
    steps = cable_pulling.pull(sections, 50.0, 0.3, 0.0, 1.0)
    first = 50 * 100 * 0.3
    angle = 0.3 * math.pi / 2
    second = first * math.cosh(angle) + math.sqrt(first ** 2 + 500 ** 2) * math.sinh(angle)
    assert abs(steps[0]['tension'] - first) < 1e-6 and abs(steps[1]['tension'] - second) < 1e-3 * second
    # uphill the weight itself has to be lifted; without friction only the height counts
    up = cable_pulling.pull(cable_pulling.route('bend; 20; 30; up\nstraight; 100; 30\nbend; 20; 30; down'), 50.0, 1e-9, 0.0, 1.0)
    assert abs(up[-1]['tension'] - 50 * (100 * 0.5 + 2 * 20 * (1 - math.cos(math.pi / 6)))) < 1, up[-1]
    out = ok(study('cable_pulling', route='straight; 100; 0\nbend; 10; 90; horizontal\nstraight; 10; 0', cable_mm=45, duct_mm=150, cables=3))
    assert out['best'] == 'from end to start' or out['tension']['from start to end'] > 0
    assert out['tension']['from start to end'] > out['tension']['from end to start'] and out['best'] == 'from end to start', out['tension']


def test_change_of_state():
    span, area, e, alpha = 300.0, 281.0, 77.0, 18.9e-6
    w1 = 0.976 * 9.81
    h1 = 15000.0
    assert abs(sag_tension.tension_in((15, w1), (15, w1, h1), span, area, e, alpha) - h1) < 0.1
    for t2, w2 in ((80, w1), (-20, w1), (-5, 3 * w1)):
        h2 = sag_tension.tension_in((t2, w2), (15, w1, h1), span, area, e, alpha)
        ea = e * 1e3 * area
        # the parabola gives the well-known cubic equation
        left = h2 + ea * alpha * (t2 - 15) - ea * w2 ** 2 * span ** 2 / (24 * h2 ** 2)
        assert abs(left - (h1 - ea * w1 ** 2 * span ** 2 / (24 * h1 ** 2))) < 0.012 * h2, (t2, h2, left)
    out = ok(study('sag_tension', spans='280 320 300'))
    assert abs(out['ruling'] - math.sqrt((280 ** 3 + 320 ** 3 + 300 ** 3) / 900)) < 1e-9 and out['states']['Hot'][1] > out['states']['Cold'][1]


def test_fields():
    one = line_fields.magnetic(np.array([[0.0, 1.0]]), [(0.0, 11.0, 1000.0)])[0]
    assert abs(one - 0.2 * 1000 / 10) < 1e-9
    a = np.exp(2j * math.pi / 3)
    wires = [(-0.2, -1.0, 500.0), (0.0, -1.0, 500 * a ** 2), (0.2, -1.0, 500 * a)]
    near, far = line_fields.magnetic(np.array([[20.0, 1.0], [40.0, 1.0]]), wires)
    assert abs(near / far - 4) < 0.15                       # balanced currents fall with the square of the distance
    e = line_fields.electric(np.array([[0.0, 0.0]]), [(0.0, 10.0, 0.0125, 100.0)])[0]
    assert abs(e - 2 * 100 / math.log(20 / 0.0125) / 10) < 1e-9
    out = ok(study('line_fields', conductors='L1; -4; 12; a\nL2; 0; 12; b\nL3; 4; 12; c\nE; 0; 18; earth', current_a=600, voltage_kv=110))
    assert 1 < out['b_max'] < 15 and 0.3 < out['e_max'] < 3, (out['b_max'], out['e_max'])


def test_cable_over_time():
    flat = ok(study('cable_transient', profile=' '.join(['1'] * 24), overload_h=400, preload_percent=100, emergency_c=90))
    assert abs(flat['cyclic'] - 1) < 0.02 and abs(flat['overload'] - 600) < 40, (flat['cyclic'], flat['overload'])
    day = ok(study('cable_transient'))
    assert 1.05 < day['cyclic'] < 1.4 and day['overload'] > 700, (day['cyclic'], day['overload'])
    table = rows(day, 'Overload')
    assert all(r['p50'] > r['p70'] > r['p100'] for r in table) and table[0]['p70'] > table[-1]['p70']
    own, soil = cable_transient.attainment([1e5], 1.0, 0.07, 0.5e-6, 1.0)
    assert own[0] > 0.999 and soil[0] > 0.97


if __name__ == '__main__':
    run_all(dict(globals()))
