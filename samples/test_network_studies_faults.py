"""Network studies of the short circuit, protection and power quality group.

Run with ``python samples/test_network_studies_faults.py``.
"""
from __future__ import annotations

import math

from network_study_helpers import grid, line, ok, rows, run_all, study

import pandapower as pp
import pandapower.shortcircuit as sc
from scipy.integrate import solve_ivp


def radial(kv=110, lengths=(40, 30), load=0.001):
    net = pp.create_empty_network()
    buses = [pp.create_bus(net, kv) for _ in range(len(lengths) + 1)]
    grid(net, buses[0])
    for n, km in enumerate(lengths):
        line(net, buses[n], buses[n + 1], km)
    pp.create_load(net, buses[-1], load)
    return net


def test_distance_relay_sees_the_line_impedance():
    result = ok(study('distance_protection', radial()))
    row = next(r for r in rows(result, 'Settings') if r['line'] == 'line0' and r['at'] == 'bus0')
    z = abs(complex(0.06, 0.4))
    assert abs(row['seen'] - 70 * z) < 1e-2, row
    assert abs(row['z1'] - 0.85 * 40 * z) < 1e-9 and abs(row['z3'] - 1.2 * 70 * z) < 1e-9
    assert 40 * z * 1.2 <= row['z2'] <= 40 * z + 0.9 * 0.85 * 30 * z


def test_infeed_makes_the_relay_underreach():
    net = radial()
    extra = pp.create_bus(net, 110)
    grid(net, extra, s_sc_max_mva=2000)
    line(net, extra, 1, 5)
    result = ok(study('distance_protection', net))
    row = next(r for r in rows(result, 'Settings') if r['line'] == 'line0' and r['at'] == 'bus0')
    assert row['seen'] > 1.5 * 70 * abs(complex(0.06, 0.4)) and 'does not reach' in row['remarks'], row


def test_sags_of_a_radial_line():
    """Three-phase faults only: the voltage at the first bus is Z_line / (Z_grid + Z_line)."""
    net = radial(lengths=(50,))
    result = ok(study('voltage_sag', net, bus_ids='bus0', single_phase_percent=0, points_per_line=20, line_rate=10, bus_rate=0))
    row = rows(result, 'Sags per year')[0]
    zg = 1.1 * 110 ** 2 / 3000
    source = complex(0.1, 1) / math.sqrt(1.01) * zg
    exact = sum(10 / 100 * 50 / 20 for k in range(20) if abs(complex(0.06, 0.4) * 50 * (k + 0.5) / 20 / (source + complex(0.06, 0.4) * 50 * (k + 0.5) / 20)) < 0.7)
    assert abs(row['s70'] - exact) < 1e-6 and abs(row['s90'] - 5.0) < 1e-6, (row, exact)


def test_dc_capacitor_and_battery():
    # discharge of 50 mF through 18 mohm and 20 uH, against a numerical solution of the circuit
    cap = ok(study('dc_short_circuit', voltage=220, sources='capacitor; C; 8; 20; 50; 10'))
    r, l, c, u = 0.018, 20e-6, 50e-3, 231.0
    circuit = solve_ivp(lambda t, y: [(y[1] - r * y[0]) / l, -y[0] / c], (0, 0.01), [0, u], max_step=2e-6, rtol=1e-9)
    assert abs(cap['ip_a'] - circuit.y[0].max()) < 1.0, cap['ip_a']
    # battery: ip = 1.05 U / (0.9 Ri + R), Ik = 0.95 * 1.05 U / (Ri + R)
    battery = ok(study('dc_short_circuit', voltage=220, sources='battery; B; 5; 20; 20'))
    assert abs(battery['ip_a'] - 231 / 0.023) < 1 and abs(battery['ik_a'] - 0.95 * 231 / 0.025) < 1, battery


def test_dc_sources_share_the_common_branch():
    """Two equal batteries behind a common resistance must give the same steady state as one circuit."""
    two = ok(study('dc_short_circuit', voltage=220, common_r_mohm=10, sources='battery; B1; 5; 20; 20\nbattery; B2; 5; 20; 20'))
    exact = 0.95 * 231 / (0.025 / 2 + 0.010)
    assert abs(two['ik_a'] - exact) < 0.005 * exact, (two['ik_a'], exact)
    assert 'first column must be' in study('dc_short_circuit', sources='wind; x')['error']


def test_connection_request_uses_the_minimum_short_circuit_power():
    net = radial(kv=20, lengths=(5,), load=1.0)
    result = ok(study('connection_request', net, bus_id='bus1', s_mva=2, units=2, inrush_factor=1.5, flicker_coefficient=10, harmonics='5; 3\n7; 2'))
    sc.calc_sc(net, case='min', ip=False)
    sk = math.sqrt(3) * 20 * net.res_bus_sc.ikss_ka.at[1]
    assert abs(result['sk_mva'] - sk) < 1e-6
    value, limit, _ = result['checks']['Voltage change when one unit switches']
    assert abs(value - 100 * 1.5 * 1 / sk) < 1e-9 and limit == 2.0
    value, _, _ = result['checks']['Long-term flicker Plt, running']
    assert abs(value - 10 * 1 * math.sqrt(2) / sk) < 1e-9
    fifth = rows(result, 'Harmonic currents')[0]
    assert abs(fifth['limit'] - 0.029 * sk) < 1e-9 and abs(fifth['amps'] - 0.03 * 2000 / (math.sqrt(3) * 20)) < 1e-9
    large = ok(study('connection_request', net, bus_id='bus1', s_mva=60))
    assert large['verdict']['tone'] == 'bad'


if __name__ == '__main__':
    run_all(dict(globals()))
