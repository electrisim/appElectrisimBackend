#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for Data Center Load Loss. The dips are checked against OpenDSS, an independent program:
the same network, the same fault, solved there as a circuit with a Fault element."""
from __future__ import annotations

import cmath
import json
import math
import os
import sys
import warnings

import numpy as np
import pandapower as pp

warnings.filterwarnings('ignore', category=FutureWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import data_center_load_loss_electrisim as dcl

F_HZ = 60.0
LINES = [('A', 'B', 22.0), ('B', 'C', 9.0), ('A', 'C', 31.0), ('C', 'D', 14.0)]


def network():
    """230 kV ring with a radial spur, a generator and a 230/34.5 kV YNd1 transformer."""
    net = pp.create_empty_network(sn_mva=100, f_hz=F_HZ)
    bus = {n: pp.create_bus(net, vn_kv=230.0, name=n) for n in 'ABCD'}
    bus['M'] = pp.create_bus(net, vn_kv=34.5, name='M')
    pp.create_ext_grid(net, bus['A'], vm_pu=1.02, s_sc_max_mva=9000, s_sc_min_mva=6000, rx_max=0.08, rx_min=0.08,
                       x0x_max=1.4, r0x0_max=0.12, x0x_min=1.4, r0x0_min=0.12, name='Grid')
    for i, (f, t, km) in enumerate(LINES):
        pp.create_line_from_parameters(net, bus[f], bus[t], km, 0.05, 0.4, 9.0, 2.0, name=f'L_{f}{t}',
                                       r0_ohm_per_km=0.2, x0_ohm_per_km=1.2, c0_nf_per_km=5.0, endtemp_degree=80)
    pp.create_gen(net, bus['B'], p_mw=200, vm_pu=1.02, sn_mva=300, vn_kv=230.0, xdss_pu=0.2, rdss_ohm=1.8,
                  cos_phi=0.85, name='Gen')
    pp.create_transformer_from_parameters(net, bus['D'], bus['M'], 250, 230, 34.5, 0.4, 12.0, 0.0, 0.0,
                                          shift_degree=30, vector_group='YNd', vk0_percent=12.0, vkr0_percent=0.4,
                                          mag0_percent=100, mag0_rx=0, si0_hv_partial=0.9, name='T')
    pp.create_load(net, bus['C'], 300, 60, name='DC_C')
    pp.create_load(net, bus['M'], 150, 30, name='DC_M')
    return net, bus


def params(**extra):
    return {'load_ids': 'DC_C,DC_M', 'curve': 'itic', 'fault_type': 'both',
            'fault_places': 'both', **extra}


def study(net, **extra):
    out = json.loads(dcl.load_loss_study(net, params(**extra)))
    assert 'error' not in out, out.get('error')
    return out


def opendss_dip(net, bus, faulted, x, fault_type):
    """Phase-to-ground voltages (p.u.) at C and M from OpenDSS, fault on a line at x or at a bus."""
    import opendssdirect as dss
    run = dss.Text.Command

    def emf(name, bus_name, z, p, q):
        vn = 230.0
        v = net.res_bus.vm_pu.at[bus[bus_name]] * cmath.exp(1j * math.radians(net.res_bus.va_degree.at[bus[bus_name]]))
        e = v + (z / (vn ** 2 / 100.0)) * ((p + 1j * q) / 100.0 / v).conjugate()
        return f'pu={abs(e):.9f} angle={math.degrees(cmath.phase(e)):.9f}'

    zg = 1.1 * 230.0 ** 2 / 9000.0
    xg = zg / math.sqrt(1 + 0.08 ** 2)
    zg = complex(0.08 * xg, xg)
    x0 = 1.4 * xg
    p, q = net.res_ext_grid.p_mw.iloc[0], net.res_ext_grid.q_mvar.iloc[0]
    run('Clear')
    run(f'New Circuit.t basekv=230 bus1=A phases=3 basefreq=60 {emf("g", "A", zg, p, q)} '
        f'Z1=[{zg.real}, {zg.imag}] Z0=[{0.12 * x0}, {x0}]')
    zgen = complex(1.8, 0.2 * 230.0 ** 2 / 300)
    p, q = net.res_gen.p_mw.iloc[0], net.res_gen.q_mvar.iloc[0]
    run(f'New Vsource.gen basekv=230 bus1=B phases=3 {emf("s", "B", zgen, p, q)} '
        f'Z1=[{zgen.real}, {zgen.imag}] Z0=[0, 1e9]')
    imp = 'r1=0.05 x1=0.4 c1=9 r0=0.2 x0=1.2 c0=5 units=km'
    for f, t, km in LINES:
        if (f, t) == faulted:
            run(f'New Line.{f}{t}1 bus1={f} bus2=F length={km * x} {imp}')
            run(f'New Line.{f}{t}2 bus1=F bus2={t} length={km * (1 - x)} {imp}')
        else:
            run(f'New Line.{f}{t} bus1={f} bus2={t} length={km} {imp}')
    # YNd1: 34.5 kV side lags by 30 degrees, the OpenDSS wye-delta default
    run('New Transformer.T phases=3 windings=2 buses=(D.1.2.3.0, M) conns=(wye, delta) kvs=(230, 34.5) '
        'kvas=(250000, 250000) %rs=(0.2, 0.2) xhl=11.99333 %noloadloss=0 %imag=0')
    # constant impedances with the power they drew before the fault, without an earth (sites connect
    # through delta windings): delta-connected, three times the wye impedance
    for name, b, kv, p, q in (('C', 'C', 230.0, 300, 60), ('M', 'M', 34.5, 150, 30)):
        kvr = kv * net.res_bus.vm_pu.at[bus[b]]
        z = kvr ** 2 / complex(p, -q)
        run(f'New Reactor.L{name} bus1={b} phases=3 conn=delta r={3 * z.real} x={3 * z.imag}')
    place = 'F' if isinstance(faulted, tuple) else faulted
    if fault_type == '3ph':
        run(f'New Fault.f bus1={place}.1.2.3 bus2={place}.0.0.0 phases=3 r=1e-6')
    else:
        run(f'New Fault.f bus1={place}.1 phases=1 r=1e-6')
    run('Set voltagebases=[230, 34.5]')
    run('Calcvoltagebases')
    run('Set algorithm=normal')
    run('Set maxiterations=100')
    run('Set tolerance=1e-9')
    run('Solve mode=snapshot')
    assert dss.Solution.Converged()
    out = {}
    for b in 'CM':
        dss.Circuit.SetActiveBus(b)
        out[b] = np.array(dss.Bus.puVmagAngle()[0::2])[:3]
    return out


def test_dips_match_opendss():
    net, bus = network()
    out = study(net, points_per_line=5, sc_case='max')
    names = [l['name'] for l in out['loads']]
    assert names == ['DC_C', 'DC_M']
    worst = 0.0
    checked = 0
    for row in out['faults']:
        if row['kind'] == 'line':
            f, t = row['label'][2], row['label'][3]
            dss = opendss_dip(net, bus, (f, t), row['x_percent'] / 100.0, row['type'])
        elif row['label'] == 'M':
            continue  # own MV bus; the zero sequence of a delta side has no fault current
        else:
            dss = opendss_dip(net, bus, row['label'], None, row['type'])
        for v, b in zip(row['v'], 'CM'):
            worst = max(worst, abs(v - dss[b].min()))
            checked += 1
            if '-v' in sys.argv:
                print(row['label'], row['x_percent'], row['type'], b, v, dss[b].round(4))
    print(f'  {checked} dips compared with OpenDSS, largest difference {worst:.4f} p.u.')
    assert checked >= 80
    assert worst < 0.001, worst


def test_line_ends_equal_bus_faults():
    net, bus = network()
    notes = []
    m = dcl._Network(net, 'max', notes)
    m.zero_sequence({})
    k = np.array([m.pos[bus['C']], m.pos[bus['M']]])
    a, b = m.pos[bus['A']], m.pos[bus['B']]
    for kind in ('3ph', '1ph'):
        at_bus = m.dip({'at': [(a, 1.0)], 'vn_kv': 230.0, 'z1_line': 0, 'z0_line': 0}, k, kind, 0.0, 'min_phase')
        at_end = m.dip({'at': [(a, 1.0), (b, 0.0)], 'vn_kv': 230.0, 'z1_line': 0, 'z0_line': 0}, k, kind, 0.0, 'min_phase')
        assert np.allclose(at_bus, at_end, atol=1e-12)


def test_curves():
    itic = dcl.CURVES['itic']['bands']
    assert dcl.allowed_seconds(itic, 0.95) == math.inf
    assert dcl.allowed_seconds(itic, 0.9) == math.inf
    assert dcl.allowed_seconds(itic, 0.85) == 10.0
    assert dcl.allowed_seconds(itic, 0.75) == 0.5
    assert dcl.allowed_seconds(itic, 0.30) == 0.02
    pjm = dcl.CURVES['pjm']['bands']
    # NERC incident review, 10 July 2024: 0.25-0.40 p.u. for 42-66 ms. Every proposed curve asks a site to stay.
    for name in ('pjm', 'ercot', 'miso_spp'):
        assert dcl.allowed_seconds(dcl.CURVES[name]['bands'], 0.25) >= 0.066
    assert dcl.allowed_seconds(itic, 0.40) < 0.042
    assert dcl.allowed_seconds(pjm, 0.5) == 0.5 and dcl.allowed_seconds(pjm, 0.499) == 0.25
    assert dcl.parse_custom_curve('0.5, 0.25\n0.9 2') == [(0.9, 2.0), (0.5, 0.25)]
    for bad in ('', 'abc', '0.9, 1\n0.5, 2', '1.4, 1', '0.9,1\n0.9,2'):
        try:
            dcl.parse_custom_curve(bad)
        except dcl.LoadLossError:
            continue
        raise AssertionError(f'accepted {bad!r}')


def test_counter_beats_the_curve():
    """Sites on the PJM curve ride through every dip; three dips in a minute send them away anyway."""
    net, _bus = network()
    once = study(net, curve='pjm', dips_per_fault=1, counter_limit=3)
    assert once['summary']['max_lost_mw'] == 0 and once['summary']['max_ups_mw'] > 0
    thrice = study(network()[0], curve='pjm', dips_per_fault=3, counter_limit=3)
    assert thrice['summary']['max_lost_mw'] > 0
    assert {w for r in thrice['faults'] for w in r['why']} <= {'ok', 'counter', 'isolated', 'ups', 'high_voltage'}
    off = study(network()[0], curve='pjm', dips_per_fault=3, counter_limit=0)
    assert off['summary']['max_lost_mw'] == 0
    pjm = next(c for c in thrice['comparison'] if c['key'] == 'pjm')
    assert pjm['counter_off']['max_mw'] == 0 and pjm['counter_on']['max_mw'] == thrice['summary']['max_lost_mw']


def test_isolated_is_not_counted_as_ride_through():
    net, _bus = network()
    out = study(net)
    spur = [r for r in out['faults'] if r['label'] == 'L_CD']
    assert spur and all(r['why'][1] == 'isolated' and r['isolated_mw'] == 150 for r in spur)
    ring = [r for r in out['faults'] if r['label'] in ('L_AB', 'L_BC', 'L_AC')]
    assert all('isolated' not in r['why'] for r in ring)


def test_high_voltage_second_stage():
    """A capacitor bank holds the voltage; once the first site has gone it lifts the other site above its limit."""
    def with_capacitor():
        net, bus = network()
        pp.create_shunt(net, bus['C'], q_mvar=-420, p_mw=0, name='Cap')
        net.gen['in_service'] = False
        return net

    curve = {'curve': 'custom', 'custom_curve': '0.9, 0.5; 0.2, 0.01'}
    base = study(with_capacitor(), high_voltage_pu=1.5, **curve)
    assert base['summary']['max_second_mw'] == 0
    one_left = [r for r in base['faults'] if r['why'][0] == 'curve' and r['why'][1] in ('ok', 'ups')]
    assert one_left
    before = base['loads'][1]['v_before']
    after = min(r['max_vm_after'] for r in one_left)
    assert after > before + 0.03
    limit = round((before + after) / 2, 3)
    low = study(with_capacitor(), high_voltage_pu=limit, **curve)
    assert low['summary']['max_second_mw'] == 150
    row = next(r for r in low['faults'] if r['second_mw'] > 0)
    assert row['why'][1] == 'high_voltage' and row['lost_mw'] == row['first_mw'] + row['second_mw'] == 450
    # a site above the limit before the fault is not blamed on the loss
    above = study(with_capacitor(), high_voltage_pu=1.0, **curve)
    if before > 1.0:
        assert above['summary']['max_second_mw'] == 0 and any('already before' in n for n in above['notes'])


def test_messages():
    net, _bus = network()
    assert 'None of the chosen' in json.loads(dcl.load_loss_study(net, params(load_ids='x')))['error']
    # an empty minimum level uses the maximum one, for single-phase faults too (they ended in "nan value")
    full = study(network()[0], sc_case='min')
    net.ext_grid['s_sc_max_mva'] = 6000.0
    net.ext_grid['s_sc_min_mva'] = 0.0
    out = study(net, sc_case='min')
    assert out['summary'] == full['summary'], (out['summary'], full['summary'])
    assert any('no minimum short-circuit power' in n for n in out['notes']), out['notes']
    net.ext_grid['s_sc_max_mva'] = 0.0
    net.ext_grid['s_sc_min_mva'] = 0.0
    assert 'short-circuit power' in json.loads(dcl.load_loss_study(net, params()))['error']


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_') and callable(test):
            test()
            print(f'{name}: OK')
