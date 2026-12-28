"""Load schedule, load shedding, switching sequence, emissions, energy balance, LV circuits, lightning, railway.

Run with ``python samples/test_network_studies_site.py``.
"""
from __future__ import annotations

import math

from network_study_helpers import grid, line, ok, rows, run_all, study

import pandapower as pp
import pandapower.networks as nw

from network_studies import arc_flash_open_air, dc_traction, lightning_risk, lv_circuits
from test_network_studies_advanced import two_bus


def plant():
    """110/20 kV transformer with two feeders."""
    net = pp.create_empty_network()
    a, b, c, d = (pp.create_bus(net, v) for v in (110, 20, 20, 20))
    grid(net, a)
    pp.create_transformer_from_parameters(net, a, b, 10, 110, 20, 0.5, 10, 10, 0.1)
    line(net, b, c, 2)
    line(net, b, d, 3)
    pp.create_load(net, c, 4, 1)
    pp.create_load(net, d, 5, 2)
    return net


def test_load_schedule():
    out = ok(study('load_schedule', plant(), demands='load0; 50; Pumps\nload1; 80; Light', coincidence='Pumps; 0.5\nLight; 1'))
    need = abs(complex(4, 1) * .5 * .5 + complex(5, 2) * .8)
    assert abs(out['total'] - need) < 1e-9 and abs(out['transformers']['trafo0'] - 100 * need / 10) < 1e-9, out['transformers']
    assert ok(study('load_schedule', nw.create_cigre_network_lv()))['verdict']


def test_shedding_covers_the_missing_power():
    net = pp.create_empty_network()
    b = pp.create_bus(net, 20)
    c = pp.create_bus(net, 20)
    line(net, b, c, 1)
    pp.create_gen(net, b, 6, vm_pu=1.0, slack=True, sn_mva=10, max_p_mw=8.0)
    pp.create_gen(net, c, 5, vm_pu=1.0, sn_mva=8, max_p_mw=6.0)
    for p in (1, 2, 3, 5):
        pp.create_load(net, c, p)
    out = ok(study('load_shedding', net, priorities='load0; 1\nload1; 2\nload2; 3\nload3; 0', margin_percent=0))
    # generator 0 gives 6 MW, generator 1 has 1 MW of reserve: 5 MW are missing
    short, shed = out['plan']['gen0']
    assert abs(short - 5) < 0.05 and abs(shed - 6) < 1e-6 or abs(shed - 5) < 1e-6, out['plan']
    assert out['lowest']['gen0'] < 50 and rows(out, 'When')[0]['loads'].count('load3') == 0
    # with an External Grid that stays nothing has to go
    big = plant()
    pp.create_gen(big, 1, 3, vm_pu=1.0, sn_mva=5)
    assert ok(study('load_shedding', big))['plan']['gen0'][1] == 0


def test_switching_steps():
    net = plant()
    line(net, 2, 3, 1)
    pp.create_switch(net, 2, 2, 'l', closed=False, type='LBS', name='tie')
    pp.create_switch(net, 1, 0, 'l', closed=True, type='DS', name='ds')
    pp.create_switch(net, 1, 1, 'l', closed=True, type='CB', name='cb')
    out = ok(study('switching_sequence', net, steps='open; cb\nearth; bus3'))
    assert not out['errors'] and 'load1' in out['steps'][0]['note'], out['steps']
    # breaking load with a disconnector, earthing a live bus, switching voltage onto an earthed bus
    out = ok(study('switching_sequence', net, steps='open; ds\nearth; bus3\nopen; cb\nearth; bus3\nclose; cb'))
    assert out['errors'] == [1, 2, 5] and 'disconnector' in out['steps'][0]['error'] and 'LIVE' in out['steps'][1]['error'] and 'EARTHED' in out['steps'][4]['error'], [s['error'] for s in out['steps']]
    # first close the tie, then nobody loses supply
    out = ok(study('switching_sequence', net, steps='close; tie\nopen; cb', max_loading_percent=130))
    assert not out['errors'] and 'loop' in out['steps'][0]['note'] and 'without' not in out['steps'][1]['note'], out['steps']


def test_emissions():
    net = plant()
    pp.create_sgen(net, 2, 2)
    out = ok(study('emissions', net, grid_factor=400, load_hours=5000, loss_hours=3000, green_hours=1500, sf6_kg=100, leak_percent=1, gwp=24300, equipment='Transformer; 40; 40'))
    pp.runpp(net)
    losses = (net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()) * 3000
    assert abs(out['supply'] - (9 * 5000 + losses - 3000) * 0.4) < 2 and abs(out['sf6'] - 24.3) < 1e-9 and abs(out['equipment'] - 1) < 1e-9, out


def test_energy_balance_finds_the_missing_energy():
    net = plant()
    hours = 720
    billed = 'load0; 2880\nload1; 3600'
    pp.runpp(net)
    technical = (net.res_trafo.pl_mw.sum() + net.res_line.pl_mw.sum()) * hours
    fine = ok(study('energy_balance', net, hours=hours, form_factor=1, energies=f'trafo0; {6480 + technical}\n{billed}'))
    assert abs(fine['rest']['trafo0']) < 0.01 and fine['verdict']['tone'] == 'good', fine['rest']
    theft = ok(study('energy_balance', net, hours=hours, form_factor=1, energies=f'trafo0; {6480 + technical + 500}\n{billed}'))
    assert abs(theft['rest']['trafo0'] - 100 * 500 / (6980 + technical)) < 0.01 and theft['verdict']['tone'] == 'bad'


def test_open_air_arc_agrees_with_the_published_clearing_times():
    """29 CFR 1910.269: 4 cal/cm2 at 15 kV after 46.5, 18.0, 10.0 and 6.5 cycles of 60 Hz for 5, 10, 15 and 20 kA."""
    for amps, cycles in ((5, 46.5), (10, 18.0), (15, 10.0), (20, 6.5)):
        assert abs(arc_flash_open_air.energy_rate(amps, 51, 381) * cycles / 60 - 4) < 0.3, amps
    assert ok(study('arc_flash_open_air', two_bus(load=1), clearing_s=0.1))['energy']['bus0'] > 0


def test_lv_circuits():
    params = dict(ik3_ka=10, ik1_ka=9, circuits='Socket; B16; 12; 20; 2.5; 2.5; 24; 30; final, 1\nLong; C16; 12; 120; 1.5; 1.5; 18; 0; final, 1')
    socket, long = ok(study('lv_circuits', **params))['circuits']
    loop = 0.95 * 230.94 / 9000 + math.hypot(2 * 0.0225 * 20 / 2.5, 2 * 0.08e-3 * 20)
    assert abs(socket['ik'] - 0.95 * 230.94 / loop) < 0.1 and socket['state'] == 'fine' and socket['need'] == 80, socket
    assert 'switched off' in long['state'] and 0 < long['longest'] < 120
    tt = ok(study('lv_circuits', **params, system='TT', earth_ohm=50))['circuits']
    assert tt[0]['how'].startswith('RCD') and tt[1]['how'] == 'no'
    net = nw.create_cigre_network_lv()
    net.line['endtemp_degree'] = 80
    assert ok(study('lv_circuits', two_bus(load=1), **params))['circuits']
    # the protective conductor: a class 3 breaker is content with 1.5 mm2, a slow fuse on a long circuit needs more
    assert socket['pe_min'] < 1.5 and lv_circuits.let_through('gG', 100, 5000) < lv_circuits.let_through('gG', 100, 620)


def test_lightning():
    p = {'ng': 4.0, 'l': 20, 'w': 15, 'h': 6, 'cd': 1.0, 'ce': 1.0, 'ct': 1.0, 'fire': 0.01, 'floor': 1e-3, 'use': 0.1, 'panic': 1.0, 'fire_protection': 1.0, 'hours': 8760, 'uw': 1.5, 'pta': 1.0, 'lo': 0.0, 'wiring': 1.0, 'lines': [(1000.0, True)]}
    parts, nd, area = lightning_risk.risks(p, 'none', 'none')
    area_by_hand = 20 * 15 + 6 * 6 * 35 + math.pi * 18 ** 2
    assert abs(area - area_by_hand) < 1e-9 and abs(nd - 4e-6 * area_by_hand) < 1e-12
    assert abs(parts['RB: fire, strike to the building'] - nd * 1e-3) < 1e-12 and abs(parts['RV: fire, strike to a line'] - 4 * 40 * 1000 * 0.5e-6 * 1e-3) < 1e-12
    out = ok(study('lightning_risk', use='hospital', panic='average', fire='high', fire_protection='none', length_m=100, width_m=50, height_m=20, place='isolated'))
    assert out['verdict']['tone'] == 'bad' and out['risk'] > 1e-5 and (out['best'] is None or out['best'][0] != 'none')


def test_railway():
    # one train between two substations: a divider that can be solved by hand
    subs = [{'name': 'A', 'km': 0.0, 'volts': 1600.0, 'ohm': 0.02, 'inverter': False}, {'name': 'B', 'km': 4.0, 'volts': 1600.0, 'ohm': 0.02, 'inverter': False}]
    u, i, _v = dc_traction.solve(subs, [(2.0, 1.5e6)], 0.04, 0.015, 1000, 1800)
    r = (0.02 + 2 * 0.055) / 2
    expected = (1600 + math.sqrt(1600 ** 2 - 4 * r * 1.5e6)) / 2
    assert abs(u[0] - expected) < 0.5 and abs(i[0] - i[1]) < 1e-6 and abs(i.sum() * u[0] - 1.5e6) < 3e3, (u, expected, i)
    # a braking train without anybody to use the energy: the rectifiers block and the voltage stays below its limit
    u, i, _v = dc_traction.solve(subs, [(2.0, -1.5e6)], 0.04, 0.015, 1000, 1800)
    assert abs(i).max() < 1 and 1600 < u[0] <= 1800.5, (u, i)
    out = ok(study('dc_traction', substations='West; 0; 1620; 20\nMiddle; 6; 1620; 20\nEast; 12; 1620; 20', stops='0 2 4.5 7 9.5 12'))
    assert out['verdict']['tone'] == 'good' and 9 < out['trip_min'] < 25 and out['energy'][0] > 0, (out['verdict'], out['trip_min'], out['energy'])
    weak = ok(study('dc_traction', substations='West; 0; 1620; 100', stops='0 3 6 9 12 15 18', power_mw=4, headway_s=180))
    assert weak['verdict']['tone'] == 'bad'


def test_day_of_an_unbalanced_network_and_the_straight_drawing():
    net = nw.create_cigre_network_lv()
    small = pp.select_subnet(net, [b for b in net.bus.index if 2 <= b <= 18])
    pp.create_ext_grid(small, 2, s_sc_max_mva=100, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
    pp.create_asymmetric_load(small, 18, 0.02, 0.005, 0.0)
    out = ok(study('unbalanced_load_flow', small, day='true'))
    assert len(rows(out, 'Hours')) == 24 and len({round(r['low'], 6) for r in rows(out, 'Hours')}) > 5
    drawn = ok(study('feeder_analysis', plant()))['charts'][0]
    assert drawn['type'] == 'schematic' and len(drawn['nodes']) == 4 and len(drawn['edges']) == 3 and len({(n['x'], n['y']) for n in drawn['nodes']}) == 4


if __name__ == '__main__':
    run_all(dict(globals()))
