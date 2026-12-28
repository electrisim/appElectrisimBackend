"""Electromagnetic transients study: network model against pandapower, events, ATP-EMTP file.

    python samples/test_emt_transients.py
"""
import contextlib
import io
import json
import math
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')

import pandapower as pp  # noqa: E402
import pandapower.shortcircuit as sc  # noqa: E402

import emt_solver as emt  # noqa: E402
import emt_transients_electrisim as study  # noqa: E402
import pandapower_electrisim as pe  # noqa: E402
from atp_reader import read_atp  # noqa: E402

TURN = np.exp(2j * math.pi / 3)


def fixture(name, f_hz=50):
    with open(os.path.join(HERE, 'fixtures', f'{name}.json')) as fh:
        data = json.load(fh)
    key = [x for x in data if 'Parameters' in str(data[x].get('typ'))]
    with contextlib.redirect_stdout(io.StringIO()):
        net = pp.create_empty_network(f_hz=f_hz)
        buses = pe.create_busbars(data, net)
        pe.create_other_elements(data, net, key[0] if key else None, buses)
    return net, data


def grid(vn=110.0, s_sc=3000.0, rx=0.1, x0x=2.0, r0x0=0.2, vm=1.0):
    net = pp.create_empty_network(f_hz=50)
    b = pp.create_bus(net, vn, name='Grid')
    pp.create_ext_grid(net, b, vm_pu=vm, s_sc_max_mva=s_sc, rx_max=rx, x0x_max=x0x, r0x0_max=r0x0, s_sc_min_mva=s_sc,
                       rx_min=rx, name='EG')
    return net, b


def add_trafo(net, hv, lv, group, clock, sn=40.0, vk=12.0, vkr=0.5, **more):
    i = pp.create_transformer_from_parameters(
        net, hv, lv, sn, float(net.bus.vn_kv.at[hv]), float(net.bus.vn_kv.at[lv]), vkr, vk, 20.0, 0.1,
        shift_degree=30.0 * clock, vector_group=group, vk0_percent=vk, vkr0_percent=vkr, mag0_percent=100.0,
        mag0_rx=0.0, si0_hv_partial=0.9, name=f'T{len(net.trafo) + 1}', **more)
    return i


def add_line(net, a, b, km, name, **over):
    d = dict(r_ohm_per_km=0.12, x_ohm_per_km=0.39, c_nf_per_km=9.0, max_i_ka=0.6, r0_ohm_per_km=0.3, x0_ohm_per_km=1.2,
             c0_nf_per_km=5.5, endtemp_degree=80.0, type='ol')
    d.update(over)
    return pp.create_line_from_parameters(net, a, b, km, name=name, **d)


def run(net, events, **params):
    out = study.run_study(net, {'events': events, **params}, {})
    return out


def test_clock_numbers():
    """Low-voltage phasors of every usual vector group: angle, magnitude and phase sequence."""
    count = 0
    for hv_kind, lv_kind in (('D', 'yn'), ('YN', 'd'), ('Y', 'd'), ('YN', 'yn'), ('D', 'd'), ('Y', 'yn')):
        for clock in range(12):
            odd = (hv_kind == 'D') != (lv_kind == 'd')
            if odd != bool(clock % 2):
                continue
            net, a = grid()
            b = pp.create_bus(net, 20.0, name='LV')
            add_trafo(net, a, b, hv_kind + lv_kind, clock)
            pp.create_load(net, b, 25.0, 8.0, name='L')
            network = study.EmtNetwork(net, {'dt': 2e-5}, [], [], {}, {})
            sim = emt.Simulation(network.circuit, 2e-5, 1e-3)
            x = sim.steady_state()
            v = np.array([x[sim.node[n]] for n in network.bus[b]])
            want = net.res_bus.vm_pu.at[b] * np.exp(1j * math.radians(net.res_bus.va_degree.at[b]))
            v = v / (20e3 * math.sqrt(2 / 3))
            for i in range(3):
                assert abs(v[i] - want * TURN ** -i) < 2e-3, (hv_kind + lv_kind, clock, i, v, want)
            count += 1
    print(f'  ok  {count} vector groups agree with the load flow within 0.002 p.u.')


def test_load_flow_of_real_projects():
    for name, limit in (('study_multivoltage', 1e-3), ('industrial_plant_6kV_motors', 1e-3),
                        ('study_offshore_wind_900mw', 5e-3)):
        net, data = fixture(name)
        with contextlib.redirect_stdout(io.StringIO()):
            out = study.run_study(net, {'events': [{'kind': 'fault', 'target': net.bus.name.iloc[0], 't_ms': 1}],
                                        't_end_ms': 2}, data)
        diff = out['load_flow_check']['max_difference_pu']
        assert diff < limit, (name, diff)
        print(f'  ok  {name}: {out["nodes"]} nodes, voltages before the event within {diff:.1e} p.u. of the load flow')


def test_fault_currents_against_iec_60909():
    """Steady symmetrical fault current against pandapower: grid, line and transformers, 3ph and 1ph."""
    def build():
        net, a = grid()
        b = pp.create_bus(net, 110.0, name='Line end')
        c = pp.create_bus(net, 20.0, name='MV')
        add_line(net, a, b, 40.0, 'L1', c_nf_per_km=0.0, c0_nf_per_km=0.0)
        add_trafo(net, b, c, 'Dyn', 11)
        return net, (b, c)

    for fault, kind in (('3ph', 'abcg'), ('1ph', 'ag')):
        net, targets = build()
        for i in net.trafo.index:  # without the K_T of IEC 60909 the impedances are the ones of the data
            x_t = math.sqrt(net.trafo.vk_percent.at[i] ** 2 - net.trafo.vkr_percent.at[i] ** 2) / 100
            k_t = 0.95 * 1.1 / (1 + 0.6 * x_t)
            for col in ('vk_percent', 'vkr_percent', 'vk0_percent', 'vkr0_percent'):
                net.trafo.at[i, col] /= k_t
        sc.calc_sc(net, fault=fault, case='max')
        want = {b: net.res_bus_sc.ikss_ka.at[b] / 1.1 for b in targets}
        for b in targets:
            net, _ = build()
            out = run(net, [{'kind': 'fault', 'target': net.bus.name.at[b], 'fault_type': kind, 't_ms': 20}],
                      t_end_ms=800, dt_us=50)
            got = out['faults'][0]['rms_ka']
            assert abs(got / want[b] - 1) < 0.012, (fault, b, got, want[b])
            print(f'  ok  {fault} at {net.bus.name.at[b]}: {got:.3f} kA, IEC 60909 with c = 1: {want[b]:.3f} kA')


def test_peak_current_and_point_on_wave():
    """Fault at voltage zero: peak factor of IEC 60909, kappa = 1.02 + 0.98 exp(-3 R/X)."""
    net, a = grid(rx=0.07)
    out = run(net, [{'kind': 'fault', 'target': 'Grid', 'fault_type': 'abcg', 't_ms': 20, 'wave': 'zero'}], t_end_ms=700,
              dt_us=20)
    row = out['faults'][0]
    kappa = row['peak_ka'] / math.sqrt(2) / row['rms_ka']
    want = 1.02 + 0.98 * math.exp(-3 * 0.07)
    assert abs(kappa / want - 1) < 0.015, (kappa, want)
    v = next(p for p in out['plots'] if p['title'] == 'Grid')['channels'][0]['y' if 'y' in out['plots'][0]['channels'][0]
                                                                          else 'hi']
    print(f'  ok  peak factor {kappa:.3f}, IEC 60909 gives {want:.3f} ({len(v)} samples)')
    peak = run(grid(rx=0.07)[0], [{'kind': 'fault', 'target': 'Grid', 'fault_type': 'ag', 't_ms': 20, 'wave': 'peak'}],
               t_end_ms=100, dt_us=20)['faults'][0]
    assert peak['peak_ka'] < 1.15 * math.sqrt(2) * row['rms_ka'] * 3 / 2.6, peak


def test_line_energisation():
    """Open line switched on at the peak: steady end voltage after Ferranti, first peak near 2 p.u."""
    net, a = grid(vn=400.0, s_sc=30000.0, x0x=1.0, r0x0=0.1)
    b = pp.create_bus(net, 400.0, name='Far')
    add_line(net, a, b, 200.0, 'L1', r_ohm_per_km=0.1, x_ohm_per_km=0.3, c_nf_per_km=12.0, r0_ohm_per_km=0.2,
             x0_ohm_per_km=0.9, c0_nf_per_km=7.0)
    event = {'kind': 'close', 'target': 'L1', 'side': 'from', 't_ms': 20, 'wave': 'peak'}
    pp.create_load(net, b, 1.0, 0.0, name='tiny')
    out = run(net, [event], t_end_ms=300, dt_us=10)
    assert out['wave_lines'] == 1 and out['load_flow_check'] is None
    # the far breaker stays open: the end of the line has the voltage, the busbar behind it has none
    far = next(r for r in out['buses'] if r['bus'] == 'Far')
    assert far['before_pu'] < 1e-3 and far['peak_pu'] < 1e-3, 'the far busbar must stay without voltage'
    open_end = next(r for r in out['buses'] if r['bus'].startswith('Open end of L1'))
    assert 1.7 < open_end['peak_pu'] < 3.0 and any(p['title'] == open_end['bus'] for p in out['plots']), open_end
    # switching it off again must not turn the far breaker into one that starts closed
    off = run(net, [event, {'kind': 'open', 'target': 'L1', 'side': 'both', 't_ms': 60}], t_end_ms=100, dt_us=20)
    far = next(r for r in off['buses'] if r['bus'] == 'Far')
    assert far['peak_pu'] < 1e-3 and len(off['breakers']) == 3, (far, off['breakers'])
    # the same line without a load, both breakers closing together, shows the open end
    out = run(net, [dict(event, side='both')], t_end_ms=500, dt_us=10, monitor_buses=['Far'])
    far = next(r for r in out['buses'] if r['bus'] == 'Far')
    assert 1.7 < far['peak_pu'] < 3.0, far
    w = 2 * math.pi * 50
    ferranti = 1 / abs(np.cosh(200 * np.sqrt(complex(0.1, 0.3) * 1j * w * 12e-9)))
    plot = next(p for p in out['plots'] if p['title'] == 'Far')
    c = plot['channels'][0]
    end = max(np.abs(c.get('hi', c.get('y'))[-900:]))
    near = max(np.abs(next(p for p in out['plots'] if p['title'] == 'Grid')['channels'][0]['hi'][-900:]))
    assert abs(end / near / ferranti - 1) < 0.005, (end, near, ferranti)
    print(f'  ok  energisation peak {far["peak_pu"]:.2f} p.u., Ferranti ratio {end / near:.4f} against '
          f'{ferranti:.4f}')


def test_breaker_opening_and_reclosing():
    net, a = grid()
    b = pp.create_bus(net, 110.0, name='Far')
    add_line(net, a, b, 30.0, 'L1')
    pp.create_load(net, b, 40.0, 10.0, name='Load')
    out = run(net, [{'kind': 'fault', 'target': 'L1', 'position_percent': 60, 'fault_type': 'ag', 't_ms': 20, 'duration_ms': 150},
                    {'kind': 'open', 'target': 'L1', 'side': 'from', 't_ms': 80},
                    {'kind': 'close', 'target': 'L1', 'side': 'from', 't_ms': 300}],
              t_end_ms=400, dt_us=20, stray_nf=5)
    rows = {r['phase']: r for r in out['breakers']}
    for r in rows.values():
        assert 80 <= r['opened_ms'] < 101 and abs(r['closed_ms'] - 300) < 0.05, r
        assert r['recovery_kv'] > 50
    assert rows['A']['peak_ka'] > 3 * rows['B']['peak_ka']
    assert out['faults'][0]['cleared_ms'] is not None
    print('  ok  fault, trip at the current zeros and reclosing')


def test_converters_leave_when_they_lose_the_grid():
    net, a = grid()
    b = pp.create_bus(net, 110.0, name='Park')
    add_line(net, a, b, 30.0, 'L1')
    pp.create_sgen(net, b, 40.0, 0.0, name='PV')
    pp.create_load(net, b, 8.0, 2.0, name='Load')
    out = run(net, [{'kind': 'open', 'target': 'L1', 'side': 'both', 't_ms': 40}], t_end_ms=100, dt_us=10, stray_nf=5)
    park = next(r for r in out['buses'] if r['bus'] == 'Park')
    assert out['load_flow_check']['max_difference_pu'] < 1e-3, 'the stand-in circuit must not change the state before'
    assert park['peak_pu'] < 2.0 and any('their own breakers' in n for n in out['notes']), (park, out['notes'])
    print(f"  ok  the island stays below {park['peak_pu']:.2f} p.u.")


def test_transformer_inrush():
    net, a = grid()
    b = pp.create_bus(net, 20.0, name='MV')
    add_trafo(net, a, b, 'YNd', 11)
    event = [{'kind': 'close', 'target': 'T1', 'side': 'hv', 't_ms': 20, 'wave': 'zero'}]
    out = run(net, event, t_end_ms=200, dt_us=20, saturation=True, residual_flux_percent=70)
    rated = 40 / math.sqrt(3) / 110 * math.sqrt(2)
    inrush = max(r['peak_ka'] for r in out['breakers']) / rated
    assert 2 < inrush < 14, inrush
    other = run(net, event, t_end_ms=200, dt_us=20, saturation=True, residual_flux_percent=-70)
    assert max(r['peak_ka'] for r in other['breakers']) / rated < 0.6 * inrush, 'residual flux against the swing'
    linear = run(net, event, t_end_ms=200, dt_us=20)
    assert max(r['peak_ka'] for r in linear['breakers']) / rated < 0.1
    assert any('residual flux' in n for n in out['notes'])
    print(f'  ok  inrush {inrush:.1f} times rated current with saturation, none without')


def test_lightning_and_arrester():
    net, a = grid()
    b = pp.create_bus(net, 110.0, name='Station')
    add_line(net, a, b, 5.0, 'L1')
    pp.create_load(net, b, 10.0, 2.0, name='Load')
    stroke = [{'kind': 'lightning', 'target': 'L1', 'position_percent': 50, 'phase': 'B', 't_ms': 0.005, 'peak_ka': 10}]
    free = run(net, stroke, stray_nf=2)
    held = run(net, stroke, stray_nf=2, arresters=[{'bus': 'Station', 'residual_kv': 260}])
    top = {n: next(r for r in o['buses'] if r['bus'] == 'Station')['peak_kv'] for n, o in (('free', free), ('held', held))}
    assert top['free'] > 800 and 200 < top['held'] < 290, top
    row = next(r for r in held['arresters'] if r['phase'] == 'B')
    assert row['peak_ka'] > 1 and row['energy_kj'] > 1, row
    print(f"  ok  {top['free']:.0f} kV at the station without arresters, {top['held']:.0f} kV with them")


def test_atp_numbers():
    """Every number fits its field, keeps its value and does not touch its neighbour."""
    from atp_export import number
    rng = np.random.default_rng(1)
    for width, limit in ((6, 6e-3), (8, 6e-3), (10, 6e-5), (12, 6e-7), (16, 6e-11), (25, 1.1e-11)):
        for value in np.concatenate([10.0 ** rng.uniform(-9, 9, 300), -10.0 ** rng.uniform(-4, 6, 300)]):
            text = number(value, width)
            assert len(text) == width and '.' in text and (width <= 6 or text[0] == ' '), (value, width, text)
            if width > 6 or 1e-3 < value < 1e4:
                assert abs(float(text) / value - 1) < limit * (10 if value < 0 else 1), (value, width, text)
    assert number(2e-5, 8).strip() in ('2.E-5', '.00002') and number(1e8, 16).strip() == '1.E8'
    assert number(50, 10).strip() == '50.' and number(0, 6) == '   0.0'
    print('  ok  numbers fit their columns')


def test_atp_file_gives_the_same_waves():
    """Read the ATP cards back by their columns, simulate that circuit and compare with the study."""
    net, data = fixture('study_multivoltage')
    lines = [str(n) for n in net.line.name]
    cases = [(net, data, [{'kind': 'fault', 'target': lines[0], 'position_percent': 30, 'fault_type': 'bcg', 'r_ohm': 2, 't_ms': 5,
                           'duration_ms': 20}, {'kind': 'open', 'target': lines[0], 'side': 'both', 't_ms': 15}],
              {'t_end_ms': 40, 'dt_us': 10, 'stray_nf': 3, 'saturation': True})]
    n2, a = grid()
    b, c = pp.create_bus(n2, 110.0, name='Station'), pp.create_bus(n2, 20.0, name='MV')
    d = pp.create_bus(n2, 10.0, name='Tertiary')
    add_line(n2, a, b, 25.0, 'L1')
    pp.create_transformer3w_from_parameters(
        n2, b, c, d, 110, 20, 10, 63, 40, 25, 10.5, 6.5, 17.0, 0.4, 0.3, 0.5, 30, 0.1, shift_mv_degree=0, shift_lv_degree=330,
        vector_group='YNynd', name='T3', vk0_hv_percent=9.0, vk0_mv_percent=6.0, vk0_lv_percent=15.0, vkr0_hv_percent=0.4,
        vkr0_mv_percent=0.3, vkr0_lv_percent=0.5)
    pp.create_load(n2, c, 20, 5, name='Load')
    pp.create_sgen(n2, c, 8, 1, name='PV')
    pp.create_shunt(n2, c, -5.0, name='Cap')
    cases.append((n2, {}, [{'kind': 'lightning', 'target': 'Station', 'phase': 'A', 't_ms': 0.01, 'peak_ka': 8}],
                  {'stray_nf': 1, 'arresters': [{'bus': 'Station'}], 't_end_ms': 0.15}))
    cases.append((n2, {}, [{'kind': 'close', 'target': 'Cap', 't_ms': 10, 'wave': 'peak', 'spread_ms': 2}],
                  {'t_end_ms': 40, 'dt_us': 5, 'monitor_elements': ['T3']}))
    for net, data, events, params in cases:
        with contextlib.redirect_stdout(io.StringIO()):
            out = study.run_study(net, {'events': events, **params}, data)
        text = out['atp']['text']
        circuit, dt, t_end, outputs = read_atp(text)
        sim = emt.Simulation(circuit, dt, t_end)
        assert abs(dt * 1e6 / out['dt_us'] - 1) < 1e-6 and sim.steps == out['steps'], (dt, sim.steps, out['steps'])
        plots = [(p, ch) for p in out['plots'] for ch in p['channels'] if ch['atp']['kind'] == 'v']
        got = sim.run([sim.voltage_of(ch['atp']['nodes'][0]) for _p, ch in plots])
        worst = 0.0
        for j, (p, ch) in enumerate(plots):
            assert ch['atp']['nodes'][0] in outputs
            key = 'y' if 'y' in ch else 'hi'
            size = out['time']['samples_per_point']
            y = got['waves'][:, j].astype(float) / 1000.0
            again = {key: y if key == 'y' else [y[i:i + size].max() for i in range(0, len(y), size)]}
            worst = max(worst, float(np.max(np.abs(np.array(ch[key]) - np.array(again[key])))) / p['base'])
        assert worst < 3e-3, worst
        print(f"  ok  {out['events'][0][:60]}…: {text.count(chr(10))} cards, waves within {worst:.1e} p.u.")


def test_messages():
    net, a = grid()
    b = pp.create_bus(net, 110.0, name='Far')
    add_line(net, a, b, 30.0, 'L1')
    pp.create_load(net, b, 10, 1, name='Load')
    for events, params, words in (
            ([], {}, 'at least one event'),
            ([{'kind': 'fault', 'target': 'nowhere'}], {}, 'choose the busbar or line'),
            ([{'kind': 'fault', 'target': 'Far', 't_ms': 50}], {'t_end_ms': 20}, 'before the first event'),
            ([{'kind': 'fault', 'target': 'Far'}], {'dt_us': 0.001}, 'too many'),
            ([{'kind': 'fault', 'target': 'Far', 'r_ohm': 'abc'}], {}, 'not a number'),
            ([{'kind': 'fault', 'target': 'Far'}], {'arresters': [{'bus': 'Far', 'residual_kv': 90}]}, 'too low')):
        answer = json.loads(study.emt_study(net, {'events': events, **params}, {}))
        assert words in answer.get('error', ''), (words, answer.get('error'))
    net.ext_grid['s_sc_max_mva'] = net.ext_grid['s_sc_min_mva'] = 0.0
    answer = json.loads(study.emt_study(net, {'events': [{'kind': 'fault', 'target': 'Far'}]}, {}))
    assert 'no short-circuit power' in answer['error'], answer
    print('  ok  wrong input gives a message')


def test_request_through_the_app():
    """The whole way of a study: the diagram as the browser sends it, over the Flask route."""
    import app
    with open(os.path.join(HERE, 'fixtures', 'study_multivoltage.json')) as fh:
        data = json.load(fh)
    key = next(x for x in data if 'Parameters' in str(data[x].get('typ')))
    bus = next(v for v in data.values() if str(v.get('typ')).startswith('Bus'))
    data[key] = {'typ': 'TransientAnalysisPandaPower Parameters', 'frequency': '50', 'user_email': 'test', 't_end_ms': '60',
                 'dt_us': '', 'events': [{'kind': 'fault', 'target': bus['name'], 'fault_type': 'ag', 't_ms': '20'}],
                 'monitor_buses': [bus['name']]}
    with contextlib.redirect_stdout(io.StringIO()):
        answer = app.app.test_client().post('/', json=data, headers={'Accept-Encoding': 'gzip'})
    import gzip
    body = json.loads(gzip.decompress(answer.data))
    assert answer.status_code == 200 and body['study'] == 'transient_analysis', body
    assert body['atp']['text'].startswith('BEGIN NEW DATA CASE') and body['plots'][0]['channels'][0]
    print(f"  ok  {len(answer.data) // 1024} kB answer with {len(body['plots'])} charts and the ATP file")


if __name__ == '__main__':
    only = sys.argv[1:]
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)
             and (not only or any(o in k for o in only))]
    for name, fn in tests:
        print(name)
        fn()
    print(f'{len(tests)} electromagnetic transients tests passed')
