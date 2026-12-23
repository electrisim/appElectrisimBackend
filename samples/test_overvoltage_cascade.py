#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for Overvoltage Cascade. Every steady state of a chain is checked against OpenDSS, an independent
program: the same network with the same elements in service, solved there from scratch."""
from __future__ import annotations

import json
import os
import sys
import warnings

import pandapower as pp

warnings.filterwarnings('ignore', category=FutureWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import overvoltage_cascade_electrisim as oc

BUSES = ('Grid', 'Centre', 'North', 'West', 'South', 'Coast')
LINES = [('Grid', 'Centre', 250, 2), ('Grid', 'North', 225, 1), ('North', 'West', 160, 1), ('Centre', 'West', 175, 1),
         ('Centre', 'South', 200, 1), ('West', 'South', 160, 1), ('South', 'Coast', 125, 1), ('Centre', 'Coast', 190, 1)]
PLANTS = {'PV Coast': ('Coast', 350), 'PV South': ('South', 450), 'Solar thermal': ('South', 300), 'PV West': ('West', 500),
          'Wind North': ('North', 400), 'Wind Centre': ('Centre', 400)}
LOADS = {'Centre': 600, 'South': 250, 'North': 200}
REACTORS = {'R Centre': ('Centre', 150, True), 'R West': ('West', 150, False), 'R South': ('South', 150, False), 'R Coast': ('Coast', 100, False)}
Q_PER_P = -0.2


def network():
    """A 400 kV export region: long lines, plants with fixed power factor that absorb reactive power."""
    net = pp.create_empty_network(sn_mva=100, f_hz=50)
    b = {n: pp.create_bus(net, vn_kv=400.0, name=n) for n in BUSES}
    pp.create_ext_grid(net, b['Grid'], vm_pu=1.054, s_sc_max_mva=12000, s_sc_min_mva=12000, rx_max=.1, rx_min=.1, name='Grid')
    for f, t, km, par in LINES:
        pp.create_line_from_parameters(net, b[f], b[t], km, 0.028, 0.30, 12.0, 2.4, parallel=par, name=f'{f} - {t}')
    for n, (bus, p) in PLANTS.items():
        pp.create_sgen(net, b[bus], p, Q_PER_P * p, name=n)
    for bus, p in LOADS.items():
        pp.create_load(net, b[bus], p, 0.1 * p, name=f'Load {bus}')
    for n, (bus, q, on) in REACTORS.items():
        pp.create_shunt(net, b[bus], q, name=n, in_service=on)
    return net


def study(**params):
    out = json.loads(oc.overvoltage_cascade_study(params.pop('net', None) or network(), {'events': 'unit', **params}))
    assert 'error' not in out, out.get('error')
    return out


def opendss(plants, reactors, q=None):
    """Bus voltages in p.u. with these plants and reactors in service (q: reactive power per plant in Mvar)."""
    import opendssdirect as dss
    run = dss.Text.Command
    run('Clear')
    run('Set DefaultBaseFrequency=50')      # else line and reactor data are read as 60 Hz values
    run('New Circuit.c basekv=400 bus1=Grid pu=1.054 phases=3 basefreq=50 Z1=[1e-6, 1e-5] Z0=[1e-6, 1e-5]')
    for i, (f, t, km, par) in enumerate(LINES):
        for k in range(par):
            run(f'New Line.l{i}_{k} bus1={f} bus2={t} length={km} units=km r1=0.028 x1=0.30 c1=12 r0=0.1 x0=0.9 c0=8')
    for i, (bus, p) in enumerate(LOADS.items()):
        run(f'New Load.d{i} bus1={bus} phases=3 kv=400 kw={p * 1000} kvar={p * 100} model=1 vminpu=0.5 vmaxpu=2')
    for i, n in enumerate(plants):
        bus, p = PLANTS[n]
        run(f'New Generator.g{i} bus1={bus} phases=3 kv=400 kw={p * 1000} kvar={(Q_PER_P * p if q is None else q[n]) * 1000} '
            'model=1 vminpu=0.5 vmaxpu=2')
    for i, n in enumerate(reactors):
        bus, mvar, _ = REACTORS[n]
        run(f'New Reactor.r{i} bus1={bus} phases=3 kv=400 kvar={mvar * 1000}')
    for cmd in ('Set voltagebases=[400]', 'Calcvoltagebases', 'Set tolerance=1e-10', 'Set maxiterations=500', 'Solve mode=snapshot'):
        run(cmd)
    assert dss.Solution.Converged()
    run('Set DefaultBaseFrequency=60')
    out = {}
    for n in BUSES:
        dss.Circuit.SetActiveBus(n)
        out[n] = dss.Bus.puVmagAngle()[0]
    return out


def follow(out, event):
    """(plants, reactors) in service after each step of an event, and the voltages the study gives there."""
    names = [u['name'] for u in out['units']]
    plants, reactors = list(PLANTS), [n for n, r in REACTORS.items() if r[2]]
    for step in event['steps']:
        for a in step['actions']:
            if a['what'] in ('event', 'trip'):
                plants.remove(a['name'])
            elif a['what'] == 'reactor':
                reactors.append(a['name'])
        yield list(plants), list(reactors), dict(zip(names, step['v']))


def test_chain_matches_opendss():
    worst, states = 0.0, 0
    for extra in ({}, {'reactors_auto': 'true'}):
        out = study(**extra)
        for event in out['events']:
            for plants, reactors, volts in follow(out, event):
                dss = opendss(plants, reactors)
                for name, v in volts.items():
                    worst = max(worst, abs(v - dss[PLANTS[name][0]]))
                states += 1
    print(f'  {states} steady states compared with OpenDSS, largest difference {worst:.5f} p.u.')
    assert states > 20 and worst < 2e-4, worst


def test_the_smallest_plant_takes_the_others():
    out = study()
    assert out['summary']['generation_mw'] == 2400
    e = next(e for e in out['events'] if e['name'] == 'Solar thermal')
    assert e['tripped_mw'] == 2100 and e['trips'] == 5 and e['solved']
    assert [s['t'] for s in e['steps']] == [0, 1, 2]
    assert all(b['vmax'] > a['vmax'] for a, b in zip(e['steps'], e['steps'][1:]))
    # each trip happens above the setting, and nobody who stays is above it at the end
    names = [u['name'] for u in out['units']]
    for before, now in zip(e['steps'], e['steps'][1:]):
        assert all(before['v'][names.index(a['name'])] > 1.10 for a in now['actions'])


def test_measures():
    c = {r['key']: r for r in study()['comparison']}
    assert c['run']['max_tripped_mw'] == 2100 and c['voltage']['max_tripped_mw'] == 0
    assert 0 < c['reactors']['max_tripped_mw'] < 2100 and c['setting']['max_tripped_mw'] == 0
    # reactors that are quicker than the relays stop it; plants that are at their reactive limit already do not
    assert {r['key']: r for r in study(reactor_delay_s=0.5)['comparison']}['reactors']['max_tripped_mw'] == 0
    assert study(q_mode='voltage', q_range_percent=20)['summary']['max_tripped_mw'] == 2100
    assert study(trip_pu=1.13)['summary']['max_tripped_mw'] == 0


def test_measures_start_from_the_state_before_the_event():
    """One relay at 1.09 p.u. makes every first event a cascade. The comparison with voltage control, made after
    those runs, must equal a run with voltage control of its own."""
    own = json.dumps({'PV West': {'trip_pu': 1.09}})
    out = study(units=own)
    assert out['summary']['events_with_cascade'] == 6
    compared = next(c for c in out['comparison'] if c['key'] == 'voltage')
    alone = study(units=own, q_mode='voltage')['summary']
    assert compared['max_tripped_mw'] == alone['max_tripped_mw'] == 0
    fixed = next(c for c in study(units=own, q_mode='voltage')['comparison'] if c['key'] == 'fixed')
    assert fixed['max_tripped_mw'] == out['summary']['max_tripped_mw'] and fixed['events_with_cascade'] == 6


def test_voltage_control_keeps_q_within_limits():
    net = network()
    grid = oc._Grid(net)
    base = grid.solve(False)
    units = oc._units(net, {}, 1.10, 1.0)
    held, moved = oc._voltage_controlled(net, units, 0.33, base)
    g2 = oc._Grid(held)
    g2.q_lims = True
    assert abs(g2.solve(False) - base).max() < 1e-6      # the same operating point before the event
    i = next(i for i, u in enumerate(moved) if u['name'] == 'PV South')
    held.gen.at[moved[i]['index'], 'in_service'] = False
    v = g2.solve()
    q = {u['name']: held.res_gen.q_mvar.at[u['index']] for j, u in enumerate(moved) if j != i}
    for j, u in enumerate(moved):
        if j == i:
            continue
        assert abs(q[u['name']]) <= 0.33 * u['p'] + 1e-3
        if abs(q[u['name']]) < 0.33 * u['p'] - 1e-3:
            assert abs(v.at[u['bus']] - base.at[u['bus']]) < 1e-6
    dss = opendss([n for n in PLANTS if n != 'PV South'], ['R Centre'], q)
    assert max(abs(v.at[net.bus.index[net.bus.name == n][0]] - dss[n]) for n in BUSES) < 2e-4


def test_voltage_control_at_chosen_plants():
    def run(*names, **p):
        return study(q_mode='chosen', units=json.dumps({n: {'holds_v': True} for n in names}), **p)
    def chains(out):
        return {e['name']: (e['tripped_mw'], e['vmax'], [s['t'] for s in e['steps']]) for e in out['events']}
    nobody, everybody = run(), run(*PLANTS)
    assert chains(nobody) == chains(study()) and any('No plant is marked' in n for n in nobody['notes'])
    assert chains(everybody) == chains(study(q_mode='voltage'))
    some = run('PV South', 'PV West')
    assert [u['name'] for u in some['units'] if u['holds_v']] == ['PV South', 'PV West']
    assert {c['key'] for c in some['comparison']} >= {'run', 'voltage', 'fixed'}
    # after the loss of PV Coast the two plants absorb more, within their limits: check the state with OpenDSS
    net = network()
    grid = oc._Grid(net)
    base = grid.solve(False)
    units = oc._units(net, {n: {'holds_v': True} for n in ('PV South', 'PV West')}, 1.10, 1.0)
    held, moved = oc._voltage_controlled(net, units, 0.33, base, True)
    assert sorted(u['name'] for u in moved if u['table'] == 'gen') == ['PV South', 'PV West']
    held.sgen.loc[held.sgen.name == 'PV Coast', 'in_service'] = False
    g = oc._Grid(held)
    g.q_lims = True
    v = g.solve(False)
    q = {n: Q_PER_P * p for n, (_, p) in PLANTS.items()}
    q.update({u['name']: held.res_gen.q_mvar.at[u['index']] for u in moved if u['table'] == 'gen'})
    assert q['PV South'] < -0.2 * 450 - 1 and q['PV South'] >= -0.33 * 450 - 1e-3
    dss = opendss([n for n in PLANTS if n != 'PV Coast'], ['R Centre'], q)
    assert max(abs(v.at[net.bus.index[net.bus.name == n][0]] - dss[n]) for n in BUSES) < 2e-4


def test_a_comparison_changes_only_its_measure():
    """A drawn Generator runs without Q limits, so it has none in the comparison with voltage control either."""
    net = network()
    g = pp.create_gen(net, net.bus.index[net.bus.name == 'North'][0], 100, vm_pu=1.05, min_q_mvar=-1, max_q_mvar=1, name='Hydro')
    grid = oc._Grid(net)
    base = grid.solve(False)
    assert abs(net.res_gen.q_mvar.at[g]) > 1.5      # beyond the drawn limits
    held, _ = oc._voltage_controlled(net, oc._units(net, {}, 1.10, 1.0), 0.33, base)
    g2 = oc._Grid(held)
    g2.q_lims = True
    assert abs(g2.solve(False) - base).max() < 1e-6


def test_a_comparison_without_a_solution_keeps_the_run():
    original = oc._voltage_controlled

    def broken(*args):
        work, moved = original(*args)
        work.line['x_ohm_per_km'] *= 50
        return work, moved
    oc._voltage_controlled = broken
    try:
        out = study()
    finally:
        oc._voltage_controlled = original
    assert out['summary'] == study()['summary'] and 'voltage' not in {c['key'] for c in out['comparison']}
    assert any(n.startswith('Not compared: All plants control the voltage') for n in out['notes'])
    assert not any('too large' in n for n in out['notes'])


def test_delays_and_own_settings():
    fast = study(units=json.dumps({'PV West': {'delay_s': 0.2}, 'Wind North': {'can_trip': False}, 'PV Coast': {'trip_pu': 1.2}}))
    e = next(e for e in fast['events'] if e['name'] == 'Solar thermal')
    when = {a['name']: s['t'] for s in e['steps'] for a in s['actions']}
    assert when['PV West'] == 0.2 and when['PV South'] == 1.0
    assert 'Wind North' not in when and 'PV Coast' not in when
    assert next(u for u in fast['units'] if u['name'] == 'PV Coast')['trip_pu'] == 1.2


def test_a_voltage_that_falls_back_resets_the_delay():
    """The reactor at South switches in at 0.5 s and brings the voltage down before the relays end their 1 s."""
    net = network()
    for n in ('R West', 'R Coast'):
        net.shunt = net.shunt[net.shunt.name != n]
    out = study(net=net, reactors_auto='true', reactor_delay_s=0.5, delay_s=1.0)
    e = next(e for e in out['events'] if e['name'] == 'Solar thermal')
    assert e['trips'] == 0 and [a['what'] for s in e['steps'] for a in s['actions']] == ['event', 'reactor']


def test_first_events_and_cut_off():
    net = network()
    b = pp.create_bus(net, 400.0, name='Far')
    pp.create_line_from_parameters(net, net.bus.index[net.bus.name == 'North'][0], b, 20, 0.028, 0.30, 12.0, 2.4, name='Spur')
    pp.create_sgen(net, b, 50, -10, name='Far wind')
    out = study(net=net, events='line,load')
    assert {e['kind'] for e in out['events']} == {'line', 'load'}
    spur = next(e for e in out['events'] if e['name'] == 'Spur')
    assert spur['first_mw'] == 50 and any(a['what'] == 'cut_off' for a in spur['steps'][0]['actions'])
    assert next(e for e in out['events'] if e['name'] == 'Grid - Centre')['text'].startswith('Loss of one circuit of line')
    assert next(e for e in out['events'] if e['name'] == 'Load North')['text'] == 'Loss of Load North'


def test_a_line_loss_without_a_solution():
    """Fixed power factor cuts both ways: without the line Grid - North the voltage collapses (the load flow solves
    only up to 98.5 % of the generation, and OpenDSS finds no solution either). Voltage control prevents it."""
    lost = next(e for e in study(events='line')['events'] if e['name'] == 'Grid - North')
    assert not lost['solved'] and lost['vmax'] is None and lost['trips'] == 0
    held = study(events='line', q_mode='voltage', q_range_percent=30)
    assert held['summary']['no_solution'] == 0 and next(c for c in held['comparison'] if c['key'] == 'fixed')['no_solution'] == 1


def test_the_network_is_left_as_it_was():
    net = network()
    before = net.sgen.in_service.copy(), net.shunt.in_service.copy(), net.line.parallel.copy()
    study(net=net, events='unit,line', reactors_auto='true')
    assert (net.sgen.in_service == before[0]).all() and (net.shunt.in_service == before[1]).all() and (net.line.parallel == before[2]).all()


def test_names_from_the_diagram():
    net = network()
    net.shunt['name'] = [f'mxCell_{i}' for i in net.shunt.index]
    west, south = (net.shunt.index[net.shunt.bus == net.bus.index[net.bus.name == b][0]][0] for b in ('West', 'South'))
    drawn = {'0': {'typ': 'Shunt Reactor0', 'name': f'mxCell_{west}', 'userFriendlyName': 'Reactor 7'},
             '1': {'typ': 'Shunt Reactor1', 'name': f'mxCell_{south}', 'userFriendlyName': ''}}
    out = json.loads(oc.overvoltage_cascade_study(net, {'events': 'unit', 'reactors_auto': 'true', 'reactor_pu': 1.08}, drawn))
    names = {a['name'] for e in out['events'] for s in e['steps'] for a in s['actions'] if a['what'] == 'reactor'}
    assert {'Reactor 7', 'Reactor at South', 'Reactor at Coast'} >= names and 'Reactor 7' in names, names


def test_messages():
    def error(net=None, **p):
        return json.loads(oc.overvoltage_cascade_study(net or network(), {'events': 'unit', **p}))['error']
    assert 'already above' in error(trip_pu=1.05)
    assert 'first event' in error(events='nothing')
    net = network()
    net.sgen['in_service'] = False
    assert 'No generating unit' in error(net)


if __name__ == '__main__':
    only = sys.argv[1:]
    for name, test in list(globals().items()):
        if name.startswith('test_') and callable(test) and (not only or name in only):
            test()
            print(f'{name}: OK')
