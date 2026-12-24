# -*- coding: utf-8 -*-
"""Import of single-phase OpenDSS networks (opendss_single_phase.py): nothing is lost, and the load flow of the imported
elements finds the voltages OpenDSS finds for the file.

Before, only the first branch at every pole was drawn, and centre-tapped transformers were left out.

Run:  python samples/test_import_opendss_single_phase.py
"""
import contextlib
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app  # noqa: E402
import opendssdirect as dss  # noqa: E402

CLIENT = app.app.test_client()
with open(os.path.join(ROOT, 'samples', 'fixtures', 'import_opendss_single_phase.dss'), encoding='utf-8') as f:
    TEXT = f.read()


def imported(text):
    with contextlib.redirect_stdout(io.StringIO()):
        answer = CLIENT.post('/import-opendss', json={'content': text})
    assert answer.status_code == 200, answer.get_data(as_text=True)[:300]
    model = json.loads(answer.get_data(as_text=True))['_object']
    return json.loads(model['meta']['_object']), json.loads(model['network_1ph']['_object'])


def node_voltages(text):
    dss.Text.Command('Clear')
    for line in text.splitlines():
        if line.strip() and not line.startswith('!'):
            dss.Text.Command(line)
    assert dss.Solution.Converged()
    found = {}
    for bus in dss.Circuit.AllBusNames():
        dss.Circuit.SetActiveBus(bus)
        v = dss.Bus.Voltages()
        found[bus] = {n: abs(complex(v[2 * i], v[2 * i + 1])) / 1000.0 for i, n in enumerate(dss.Bus.Nodes())}
    return found


def study(network):
    """The request of the editor for these elements."""
    data = {'0': {'typ': 'PowerFlowOpenDss Parameters', 'frequency': '60', 'mode': 'Snapshot', 'algorithm': 'Normal', 'loadmodel': 'Powerflow', 'maxIterations': '100',
                  'tolerance': '0.000001', 'controlmode': 'Static', 'exportCommands': False, 'loadVoltageRange': 'opendss', 'user_email': 'test@example.com'}}
    ident = {b['name']: f'mxCell_{i}' for i, b in enumerate(network['buses'])}
    add = lambda kind, row, **more: data.__setitem__(str(len(data)), {'typ': kind, 'name': f'mxCell_{100 + len(data)}', 'id': f'c{len(data)}', 'userFriendlyName': row['name'], **more})  # noqa: E731
    for i, b in enumerate(network['buses']):
        data[str(len(data))] = {'typ': f'Bus{i}', 'name': ident[b['name']], 'id': f'b{i}', 'vn_kv': str(b['vn_kv']), 'userFriendlyName': b['name']}
    for s in network['sources']:
        add('Source 1ph', s, bus=ident[s['bus']], **{k: s[k] for k in ('vm_pu', 'va_degree', 's_sc_max_mva', 'phase', 'conn', 'in_service')})
    for l in network['lines']:
        add('Line 1ph', l, busFrom=ident[l['from']], busTo=ident[l['to']], r_ohm_per_km=l['r'], x_ohm_per_km=l['x'], c_nf_per_km=l['c'], rm_ohm_per_km=l['rm'], xm_ohm_per_km=l['xm'],
            length_km=l['length_km'], phase=l['phase'], conn='wye', in_service=l['in_service'])
    for t in network['transformers']:
        add('Transformer 1ph', t, busFrom=ident[t['hv']], busTo=ident[t['lv']], **{k: v for k, v in t.items() if k not in ('name', 'hv', 'lv')})
    for kind, rows in (('Load 1ph', network['loads']), ('Generator 1ph', network['generators'])):
        for x in rows:
            add(kind, x, bus=ident[x['bus']], model=1, **{k: v for k, v in x.items() if k not in ('name', 'bus')})
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        answer = json.loads(CLIENT.post('/', json=data).data)
    assert not answer.get('error'), answer
    names = {v: k for k, v in ident.items()}
    return {names[b['name']]: b for b in answer['busbars']}, answer.get('warnings') or []


meta, network = imported(TEXT)
assert meta['import_mode'] == 'opendss_1ph'
count = {k: len(v) for k, v in network.items()}
assert count == {'buses': 9, 'lines': 5, 'transformers': 3, 'loads': 6, 'generators': 1, 'sources': 1}, count
lines = {l['name']: l for l in network['lines']}
assert lines['main2']['length_km'] == 1.609344 and abs(lines['main2']['r'] * 1.609344 - 0.4) < 1e-6, 'a line in miles'
assert abs(lines['branch']['length_km'] - 0.9144) < 1e-9 and abs(lines['branch']['r'] * 0.9144 - 0.75) < 1e-5, 'a line in feet'
assert (lines['drop1']['length_km'], lines['drop1']['r'], lines['drop1']['rm'], lines['drop1']['xm']) == (0.04, 1.2, 0.3, 0.25), lines['drop1']
t1, t2, t3 = network['transformers']
assert t1['center_tap'] and t1['vn_lv_kv'] == 0.24 and t1['phase'] == 2 and not t3['center_tap'] and t2['tap_pos'] == -3, network['transformers']
loads = {l['name']: l for l in network['loads']}
assert [(loads[n]['phase'], loads[n]['conn']) for n in ('h1light', 'h1kitchen', 'h1ac')] == [(1, 'wye'), (2, 'wye'), (1, 'delta')], loads
assert loads['pump']['phase'] == 2, 'behind a transformer from phase 2 to node 1'
assert network['sources'][0]['va_degree'] == -120.0

expected = node_voltages(TEXT)
result, warnings = study(network)
assert not warnings, warnings
worst = 0.0
for bus, nodes in expected.items():
    found = result[bus].get('v_ph_kv')
    pairs = zip(found, (nodes[1], nodes[2])) if found else [(result[bus]['vm_pu'] * next(b['vn_kv'] for b in network['buses'] if b['name'] == bus), nodes.get(2, nodes.get(1)))]
    worst = max(worst, *(abs(a / b - 1) for a, b in pairs))
assert worst < 1e-4, worst

# what is no single-phase network is imported as before
three = 'Clear\nNew Circuit.x basekv=20 bus1=a\nNew Line.l bus1=a bus2=b r1=0.1 x1=0.1 length=1 units=km\nNew Load.d bus1=b kv=20 kw=100\nSet voltagebases=[20]\nCalcv\nSolve'
meta, network = imported(three)
assert meta['import_mode'] == 'standard' and network is None, meta
# neither is a phase-to-phase lateral of a three-phase one
lateral = three.replace('New Load.d', 'New Line.two phases=2 bus1=b.1.2 bus2=c.1.2 length=1 units=km\nNew Load.d')
assert imported(lateral)[0]['import_mode'] == 'standard'
print(f'test_import_opendss_single_phase OK: 9 busbars, largest difference to OpenDSS {100 * worst:.4f} %')
