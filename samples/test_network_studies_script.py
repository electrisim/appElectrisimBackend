"""Scripts, the neural network for load flows, and parameter identification.

Run with ``python samples/test_network_studies_script.py``.
"""
from __future__ import annotations

import copy
import time

from network_study_helpers import ok, run_all, study

import numpy as np
import pandapower as pp
import pandapower.networks as nw

from network_studies.parameter_identification import response
from test_network_studies_advanced import two_bus


def script(text, net=None):
    return study('script', two_bus(load=10) if net is None else net, script=text)


def test_scripts_calculate():
    out = ok(script('''
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

names = {}
for i, name in enumerate(['a', 'b', 'c']):
    names[name] = [k ** 2 for k in range(5) if k % 2 == i % 2]
total = 0
k = 0
while True:
    k += 1
    if k == 3:
        continue
    if k > 5:
        break
    total += k
show(fib(10), names['b'], total, f"{2 / 3:.3f}", 'yes' if 1 < 2 <= 2 else 'no')
show(sorted([3, 1, 2], key=lambda v: -v), ' | '.join(['x', 'y']), max(names['a']), sum(names['a']), -2 // 3)
'''))
    assert out['log'] == ['55 [1, 9] 12 0.667 yes', '[3, 2, 1] x | y 16 20 -1'], out['log']


def test_scripts_work_on_the_network():
    net = two_bus(load=10)
    out = ok(script('''
levels, volts = [], []
for p in range(10, 60, 10):
    change('load', 'load0', 'p_mw', p)
    load_flow()
    levels.append(p)
    volts.append(voltage('bus1'))
table('Voltage', [[a, b] for a, b in zip(levels, volts)], ['MW', 'p.u.'])
chart('Voltage', levels, volts, 'MW', 'p.u.')
reset()
show(get('load', 'load0', 'p_mw'), get('line', 'line0', 'to_bus'), short_circuit('bus1') > 1)
mark('bus', 'bus1', f"{volts[-1]:.3f}")
curve = study('sensitivity', mode='bus', bus_ids='bus1')
show(curve['title'])
''', net))
    pp.runpp(net)
    assert abs(out['tables'][1]['rows'][0]['c1'] - net.res_bus.vm_pu.at[1]) < 1e-9 and len(out['charts']) == 1 and len(out['overlay']) == 1
    assert out['log'][0] == '10 bus1 True' and net.load.p_mw.at[0] == 10, out['log']


def test_scripts_cannot_leave_the_sandbox_or_hang():
    tries = {
        'import os': "'import' is not available", '().__class__': 'Attribute', "open('x')": "'open' is not known", "eval('1')": "'eval' is not known", "'{0.__class__}'.format(1)": '.format', 'show.__globals__': 'Attribute', '__import__("os")': 'not known',
        'while True:\n    pass': 'endless loop', '[0] * 10 ** 9': 'too long', "'a' * 10 ** 9": 'too long', 'x = 9 ** 9 ** 9': '', 'x = 3\nwhile True:\n    x = x * x': 'too large', 'a = [1]\nwhile True:\n    a = [a, a]': 'too long',
        'a = [1]\nwhile True:\n    b = []\n    b.append(a)\n    b.append(a)\n    a = b': 'too long', 'def f():\n    return f()\nf()': 'too often', 'range(10 ** 12)': 'too long', "f'{1:999999999d}'": 'format', 'a = []\na.append(a)\nshow(a == [a])': 'too long',
        "study('script', script='x')": 'no study', 'class A:\n    pass': 'not available', 'with 1:\n    pass': 'not available', 'x = lambda: 1\nx.a = 2': 'to change the network', 'sum([[1], [2]], [])': 'numbers', '1 / 0': 'zero', "voltage('nowhere')": "no bus 'nowhere'", 'show(': 'not valid', "{}['a']": 'dictionary',
        "global x": 'not available', "try:\n    pass\nexcept:\n    pass": 'not available', "x = 'a'.join(['b' * 20000] * 5000)": 'too long', "('a' * 20000).replace('a', 'b' * 20000)": 'too long', "change('bus', 'bus1', 'vn_kv', 'x')": 'number', "load_flow.x()": 'not available here',
    }
    for text, words in tries.items():
        start = time.monotonic()
        out = script(text)
        assert 'error' in out and words in out['error'], (text, out.get('error'), out.get('verdict'))
        assert out['error'].startswith('Line '), (text, out['error'])
        assert time.monotonic() - start < 12, (text, time.monotonic() - start)


def test_key_figures():
    net = two_bus(load=10)
    figures = ok(study('key_figures', net))['figures']
    pp.runpp(net)
    assert abs(figures['losses'] - net.res_line.pl_mw.sum()) < 1e-6 and figures['vmin_at'] == 'bus1' and figures['ik_max_at'] == 'bus0', figures


def test_key_figures_with_generators_without_short_circuit_data():
    net = nw.case9()
    net.ext_grid[['s_sc_max_mva', 'rx_max']] = 5000.0, 0.1
    figures = ok(study('key_figures', net))['figures']
    assert figures['solved'] and figures['ik_max'] > figures['ik_min'] > 0, figures


def test_neural_network_follows_the_load_flow():
    out = ok(study('neural_load_flow', nw.create_cigre_network_mv(with_der='pv_wind'), training=350, cases=5000, epochs=150))
    assert out['max_error'][0] < 0.004 and out['mean_error'][0] < 0.0005 and out['mean_error'][0] <= out['mean_error'][1] * 1.02, (out['max_error'], out['mean_error'])
    for c in out['checked']:
        assert abs(c['net'] - c['real']) < (0.006 if 'p.u.' in c['unit'] else 4), c


def test_line_data_from_measurements():
    net = two_bus(load=30)
    net.line['r_ohm_per_km'], net.line['x_ohm_per_km'] = 0.12, 0.39
    points, measured = [], []
    for case, p, q in (('low', 10, 2), ('high', 60, 25), ('q', 5, 30)):
        points += [f'{case}; load0; p_mw; {p}', f'{case}; load0; q_mvar; {q}']
        work = copy.deepcopy(net)
        work.load['p_mw'], work.load['q_mvar'] = float(p), float(q)
        pp.runpp(work)
        measured += [f'{case}; bus1; vm_pu; {work.res_bus.vm_pu.at[1]:.7f}', f'{case}; line0; p_from_mw; {work.res_line.p_from_mw.at[0]:.6f}', f'{case}; line0; q_from_mvar; {work.res_line.q_from_mvar.at[0]:.6f}']
    wrong = copy.deepcopy(net)
    wrong.line['r_ohm_per_km'], wrong.line['x_ohm_per_km'] = 0.05, 0.2
    text = dict(unknown='line0; r_ohm_per_km; 0.01; 1\nline0; x_ohm_per_km; 0.05; 1', operating_points='\n'.join(points), measurements='\n'.join(measured))
    found = ok(study('parameter_identification', wrong, **text))['values']
    assert abs(found['line0.r_ohm_per_km'] - 0.12) < 1e-3 and abs(found['line0.x_ohm_per_km'] - 0.39) < 1e-3, found
    # one voltage alone cannot tell r from x
    text['measurements'] = '\n'.join(measured[:1] * 2)
    assert ok(study('parameter_identification', wrong, **text))['loose']


def test_step_response():
    t = np.linspace(0, 4, 200)
    noise = np.random.default_rng(3).normal(0, 0.004, len(t))
    y = 1.0 + 0.05 * response('second', t - 0.5, [1.8, 6.0, 0.35, 0.08]) * (t >= 0.5) + 0.05 * noise
    out = ok(study('step_identification', None, recording='\n'.join(f'{a}; {b}' for a, b in zip(t, y)), step_size=0.05, step_time=0.5))
    assert out['order'] == 'second' and np.allclose(out['constants'], [1.8, 6.0, 0.35, 0.08], rtol=0.03), out['constants']
    y = 20 * response('first', t, [2.0, 0.7, 0.2])
    out = ok(study('step_identification', None, recording='\n'.join(f'{a}; {b}' for a, b in zip(t, y)), step_size=20))
    assert out['order'] == 'first' and np.allclose(out['constants'], [2.0, 0.7, 0.2], rtol=0.01), out['constants']


if __name__ == '__main__':
    run_all(dict(globals()))
