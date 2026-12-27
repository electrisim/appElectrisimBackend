"""Transient analysis on two time scales: the EMT waveforms and the ANDES stability study must agree where
both describe the same thing, the positive sequence at power frequency.

    python samples/test_transient_analysis.py [part of a test name]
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

import pandapower_electrisim as pe  # noqa: E402
import transient_analysis_electrisim as study  # noqa: E402

F = 60.0


def bus(n, name, kv, label):
    return {'typ': f'Bus{n}', 'name': name, 'id': name, 'vn_kv': str(kv), 'userFriendlyName': label, 'in_service': 'true'}


def line(n, a, b, km):
    return {'typ': f'Line{n}', 'name': f'ln{n}', 'id': f'ln{n}', 'userFriendlyName': f'Line {n}', 'busFrom': a, 'busTo': b,
            'length_km': str(km), 'r_ohm_per_km': '0.03', 'x_ohm_per_km': '0.32', 'c_nf_per_km': '11.5', 'g_us_per_km': '0',
            'r0_ohm_per_km': '0.2', 'x0_ohm_per_km': '1.0', 'c0_nf_per_km': '7', 'max_i_ka': '2', 'type': 'ol',
            'parallel': '1', 'df': '1', 'in_service': 'true', 'endtemp_degree': '80'}


def machine_network():
    """300 MVA machine, step-up transformer, two 400 kV lines to a strong grid, a load on the way."""
    return {
        'b1': bus(0, 'grid', 400, 'Grid'), 'b2': bus(1, 'plant', 400, 'Plant 400 kV'), 'b3': bus(2, 'gen', 18, 'Generator 18 kV'),
        'l1': line(1, 'plant', 'grid', 80), 'l2': line(2, 'plant', 'grid', 80),
        't': {'typ': 'Transformer0', 'name': 'tr', 'id': 'tr', 'hv_bus': 'plant', 'lv_bus': 'gen', 'sn_mva': '320',
              'vn_hv_kv': '400', 'vn_lv_kv': '18', 'vk_percent': '12', 'vkr_percent': '0.3', 'pfe_kw': '0', 'i0_percent': '0',
              'vector_group': 'YNd1', 'shift_degree': '0', 'tap_pos': '0', 'tap_neutral': '0', 'tap_max': '0', 'tap_min': '0',
              'tap_step_percent': '0', 'tap_side': 'hv', 'parallel': '1', 'in_service': 'true', 'userFriendlyName': 'Step-up'},
        'g': {'typ': 'Generator0', 'name': 'g1', 'id': 'g1', 'bus': 'gen', 'userFriendlyName': 'G1', 'p_mw': '220', 'vm_pu': '1.02',
              'sn_mva': '300', 'scaling': '1', 'slack': 'false', 'vn_kv': '18', 'xdss_pu': '0.22', 'rdss_ohm': '0.001',
              'cos_phi': '0.85', 'pg_percent': '0', 'power_station_trafo': '0', 'dyn_machine_model': 'GENROU', 'dyn_M': '9', 'dyn_xd': '1.8', 'dyn_xq': '1.7', 'dyn_xd1': '0.32',
              'dyn_xq1': '0.55', 'dyn_xd2': '0.22', 'dyn_Td10': '6', 'dyn_Tq10': '0.8', 'dyn_exciter_model': 'EXDC2',
              'dyn_governor_model': 'TGOV1', 'dyn_pss_model': 'NONE', 'in_service': 'true'},
        'ld': {'typ': 'Load0', 'name': 'ld', 'id': 'ld', 'bus': 'plant', 'p_mw': '60', 'q_mvar': '15', 'const_z_percent': '0',
               'const_i_percent': '0', 'sn_mva': '0', 'scaling': '1', 'type': 'wye', 'in_service': 'true', 'userFriendlyName': 'Load'},
        'eg': {'typ': 'External Grid0', 'name': 'eg', 'id': 'eg', 'bus': 'grid', 'vm_pu': '1', 'va_degree': '0',
               's_sc_max_mva': '12000', 's_sc_min_mva': '8000', 'rx_max': '0.1', 'rx_min': '0.1', 'x0x_max': '1.2', 'r0x0_max': '0.2',
               'in_service': 'true', 'userFriendlyName': 'EG'},
    }


def run(data, events, key='p', **params):
    data = {key: {'typ': 'TransientAnalysisPandaPower Parameters', 'frequency': str(int(F)), 'events': events, 'mode': 'both',
                  **params}, **data}

    def build():
        net = pp.create_empty_network(f_hz=F)
        pe.create_other_elements(data, net, key, pe.create_busbars(data, net))
        return net

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        out = json.loads(study.transient_analysis(data, key, build))
    assert 'error' not in out or params.get('expect_error'), out.get('error')
    return out


def positive(out, plot):
    """Positive-sequence r.m.s. over a sliding cycle: (time at the middle of the cycle in ms, value)."""
    dt = out['time']['dt_ms']
    y = np.array([c['y'] for c in plot['channels']], float)
    n = int(round(1000 / F / dt))
    t = np.arange(y.shape[1]) * dt
    a = np.exp(2j * math.pi / 3)
    u = (y[0] + a * y[1] + a ** 2 * y[2]) / 3 * np.exp(-2j * math.pi * F * t / 1000)
    return t[n - 1:] - n * dt / 2 + out['time']['start_ms'], np.abs(np.convolve(u, np.ones(n) / n, 'valid')) * math.sqrt(2)


def gap(out, title, windows):
    """Largest difference of the voltage between EMT and ANDES in p.u. within the windows (ms)."""
    plot = next(p for p in out['plots'] if p['title'] == title)
    t, v = positive(out, plot)
    v = v * math.sqrt(2) / plot['base']
    s = plot['stability']
    other = np.interp(t, s['t_ms'], s['v_pu'])
    inside = np.zeros(len(t), bool)
    for a, b in windows:
        inside |= (t > a) & (t < b)
    assert inside.sum() > 50
    return float(np.abs(v - other)[inside].max())


CASE = {'t_end_ms': 700, 'dt_us': 100, 'tf_s': 5, 'monitor_buses': ['gen', 'plant'], 'stray_nf': 0}


def test_three_phase_fault():
    fault = [{'kind': 'fault', 'target': 'plant', 'fault_type': 'abcg', 't_ms': 100, 'duration_ms': 120}]
    both = run(machine_network(), fault, **CASE)
    parts = [(20, 85), (125, 205), (260, 690)]
    near = gap(both, 'Generator 18 kV', parts)
    assert near < 0.03, near
    s = both['stability']['summary']
    assert s['in_step'] and s['machines'] == 2 and s['spread_max_deg'] > s['spread_before_deg'] + 5, s
    alone = run(machine_network(), fault, **{**CASE, 'mode': 'fast'})
    title = 'Generator 18 kV'
    plot = next(p for p in alone['plots'] if p['title'] == title)
    plot['stability'] = next(p for p in both['plots'] if p['title'] == title)['stability']
    far = gap(alone, title, parts)
    assert far > 3 * near, (near, far)
    print(f'  ok  balanced fault: voltage at the machine within {near:.3f} p.u. of ANDES ({far:.3f} without the coupling)')


def test_unbalanced_faults():
    for kind in ('ag', 'bc', 'bcg'):
        out = run(machine_network(), [{'kind': 'fault', 'target': 'plant', 'fault_type': kind, 't_ms': 100, 'duration_ms': 120}],
                  **CASE)
        near = max(gap(out, name, [(20, 85), (125, 205), (270, 690)]) for name in ('Generator 18 kV', 'Plant 400 kV'))
        assert near < 0.03, (kind, near)
        print(f'  ok  fault {kind}: positive-sequence voltage within {near:.3f} p.u. of ANDES')


def test_line_fault_and_trip():
    events = [{'kind': 'fault', 'target': 'ln1', 'position_percent': 30, 'fault_type': 'abcg', 't_ms': 100},
              {'kind': 'open', 'target': 'ln1', 'side': 'both', 't_ms': 200}]
    out = run(machine_network(), events, **CASE)
    near = gap(out, 'Plant 400 kV', [(20, 85), (125, 185), (260, 690)])
    assert near < 0.03, near
    before = out['stability']['summary']
    # only the end at the plant opens: the fault stays connected to the grid
    out = run(machine_network(), [events[0], {**events[1], 'side': 'from'}], **{**CASE, 't_end_ms': 400})
    one = gap(out, 'Plant 400 kV', [(125, 185), (260, 390)])
    assert one < 0.04, one
    # ANDES used to end at zero voltage at the plant here and to report a loss of synchronism
    assert out['stability']['summary']['in_step'], out['stability']['summary']
    print(f'  ok  fault at 30 % of a line, both ends or one end tripped: within {near:.3f} and {one:.3f} p.u.; '
          f"rotor angle up to {before['spread_max_deg']:.0f} degrees")


def test_line_fault_with_the_keys_of_the_editor():
    # the editor numbers the elements ("0", "1", ...); the divided line adds elements with text keys
    data = {str(i): el for i, el in enumerate(machine_network().values(), start=1)}
    events = [{'kind': 'fault', 'target': 'ln1', 'position_percent': 50, 'fault_type': 'abcg', 't_ms': 100},
              {'kind': 'open', 'target': 'ln1', 'side': 'both', 't_ms': 200}]
    numbered = run(data, events, key='0', mode='slow', tf_s=2)['stability']
    assert not numbered.get('error') and numbered['summary']['in_step'], numbered.get('error') or numbered['summary']
    named = run(machine_network(), events, mode='slow', tf_s=2)['stability']
    a, b = (s['summary']['spread_max_deg'] for s in (numbered, named))
    assert abs(a - b) < 0.01, (a, b)
    out = run(data, [{**events[0], 'fault_type': 'ag'}, events[1]], key='0', t_end_ms=300, dt_us=100, tf_s=2)
    assert not out['stability'].get('error') and out['plots'], out['stability'].get('error')
    print(f'  ok  fault along a line with numbered elements: rotor angle up to {a:.0f} degrees, as with named ones')


def test_generator_trip():
    out = run(machine_network(), [{'kind': 'open', 'target': 'g1', 't_ms': 100}], **CASE)
    near = gap(out, 'Plant 400 kV', [(20, 85), (150, 690)])
    volts = next(s for s in out['stability']['bus_voltage'] if s['name'] == 'Generator 18 kV')['values']
    assert near < 0.01 and volts[0] - volts[-1] > 0.01, (near, volts[0], volts[-1])
    trip = run(machine_network(), [{'kind': 'open', 'target': 'g1', 't_ms': 20}], mode='fast', stray_nf=5, t_end_ms=60, dt_us=2)
    peak = max(r['recovery_kv'] for r in trip['breakers']) / (18 * math.sqrt(2 / 3))
    assert 0.2 < peak < 3, f'recovery voltage {peak:.1f} p.u.: an artificial spike'
    print(f'  ok  generator trip: within {near:.3f} p.u., recovery voltage of its breaker {peak:.2f} p.u.')


def test_converter_follows_its_control():
    data = machine_network()
    data['pv'] = {'typ': 'Static Generator0', 'name': 'pv', 'id': 'pv', 'bus': 'plant', 'userFriendlyName': 'PV park', 'p_mw': '150',
                  'q_mvar': '0', 'sn_mva': '180', 'scaling': '1', 'type': 'wye', 'in_service': 'true', 'dyn_plant_kind': 'IBR', 'k': '1.2', 'rx': '0.1',
                  'generator_type': 'current_source', 'lrc_pu': '0', 'max_ik_ka': '0', 'current_source': 'true',
                  'dyn_Sn': '180'}
    out = run(data, [{'kind': 'fault', 'target': 'ln1', 'position_percent': 90, 'fault_type': 'abcg', 't_ms': 100, 'x_ohm': 20,
                      'duration_ms': 150}], **{**CASE, 't_end_ms': 450})
    assert any('PV park' in n and 'follow' in n for n in out['notes']), out['notes']
    near = gap(out, 'Plant 400 kV', [(20, 85), (130, 230), (290, 440)])
    assert near < 0.04, near
    print(f'  ok  converter with a dynamic model: within {near:.3f} p.u.')


def test_events_outside_the_stability_study():
    data = machine_network()
    out = run(data, [{'kind': 'lightning', 'target': 'ln1', 't_ms': 0.005}])
    assert out['mode'] == 'both' and out['plots'] and 'does not run' in out['stability']['error']
    assert any('Only the waveforms' in n for n in out['notes'])
    out = run(data, [{'kind': 'close', 'target': 'ln1', 'side': 'from', 't_ms': 20}], t_end_ms=60, dt_us=50)
    assert 'not there at the start' in out['stability']['error'], out['stability']
    out = run(data, [{'kind': 'lightning', 'target': 'ln1', 't_ms': 0.005}], mode='slow', expect_error=True)
    assert 'none of the events' in out['error'], out
    del data['g']
    out = run(data, [{'kind': 'fault', 'target': 'plant', 't_ms': 20}], t_end_ms=60, dt_us=50)
    assert 'synchronous Generator' in out['stability']['error'] and out['faults'], out['stability']
    print('  ok  what ANDES cannot take leaves the waveforms alone and says why')


def test_slow_only_and_late_start():
    fault = [{'kind': 'fault', 'target': 'plant', 'fault_type': 'ag', 't_ms': 1000, 'duration_ms': 100}]
    out = run(machine_network(), fault, mode='slow', tf_s=4)
    r = out['stability']
    assert out['mode'] == 'slow' and 'plots' not in out and r['time'][-1] > 3.9 and r['summary']['in_step'], out.keys()
    out = run(machine_network(), fault, tf_s=4, dt_us=50)
    assert 975 < out['time']['start_ms'] < 1000 and out['steps'] < 5000, out['time']
    assert 1000 <= out['faults'][0]['peak_ms'] < 1030 and out['t_end_ms'] > 1190, out['faults'][0]
    print('  ok  stability alone, and waveforms that begin just before a late event')


if __name__ == '__main__':
    only = sys.argv[1:]
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)
             and (not only or any(o in k for o in only))]
    for name, fn in tests:
        print(name)
        fn()
    print(f'{len(tests)} transient analysis tests passed')
