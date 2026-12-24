# -*- coding: utf-8 -*-
"""The pandapower script of a load flow, run on its own, gives the voltages of the study.

Scaled and voltage-dependent loads, shunts with steps and a rated voltage of their own, values the diagram does
not have (they were written as ``nan``, which is no Python word), and the iterations the study needed.
"""
import contextlib
import copy
import io
import json
import os
import sys
import warnings

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app  # noqa: E402

FIXTURES = os.path.join(ROOT, 'samples', 'fixtures')
PARAMS = {'typ': 'PowerFlowPandaPower Parameters', 'frequency': '50', 'algorithm': 'nr', 'calculate_voltage_angles': 'auto',
          'initialization': 'auto', 'exportPython': True, 'enforce_q_lims': False, 'ext_grid_model': 'ideal',
          'max_iteration': '100', 'tolerance_mva': '1e-6', 'user_email': 't@e.com'}


def elements(name):
    with open(os.path.join(FIXTURES, name), encoding='utf-8') as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if 'Parameters' not in str(v.get('typ', ''))}


def round_trip(network):
    payload = {'0': dict(PARAMS), **copy.deepcopy(network)}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        study = json.loads(app.app.test_client().post('/', json=payload).get_data(as_text=True))
        assert not study.get('error'), study
        namespace = {}
        exec(compile(study['pandapower_python'], 'export.py', 'exec'), namespace)
    own = {b['name']: b['vm_pu'] for b in study['busbars'] if b['vm_pu']}
    net = namespace['net']
    script = dict(zip(net.bus['name'], net.res_bus.vm_pu))
    worst = max(abs(own[name] - script[name]) for name in own)
    assert worst < 1e-6, f'{worst:.2e} p.u. apart'
    return study['pandapower_python'], len(own)


def test_multivoltage():
    script, n = round_trip(elements('study_multivoltage.json'))
    assert '=nan' not in script
    print(f'multivoltage: {n} buses alike')


def test_loads_and_shunts():
    network = elements('study_time_series_basic.json')
    load = next(v for v in network.values() if str(v['typ']).startswith('Load'))
    load.update(scaling='0.6', const_z_percent='40', const_i_percent='25')
    network['s1'] = {'typ': 'Shunt Reactor0', 'name': 'shunt_steps', 'id': 'shunt_steps', 'bus': load['bus'], 'q_mvar': '0.4',
                     'p_mw': '0', 'vn_kv': '21', 'step': '3', 'max_step': '4', 'in_service': 'true'}
    network['s2'] = {'typ': 'Shunt Reactor1', 'name': 'shunt_table', 'id': 'shunt_table', 'bus': load['bus'], 'q_mvar': '1',
                     'p_mw': '0', 'vn_kv': '20', 'step': '2', 'max_step': '3', 'in_service': 'true',
                     'step_dependency_table': 'true', 'shunt_characteristic_table_json': json.dumps(
                         [{'step': 1, 'q_mvar': 0.5, 'p_mw': 0}, {'step': 2, 'q_mvar': 0.8, 'p_mw': 0},
                          {'step': 3, 'q_mvar': 1.7, 'p_mw': 0}])}
    script, n = round_trip(network)
    assert 'scaling=0.6' in script and 'const_z_p_percent=40.0' in script, script[:3000]
    print(f'scaled, voltage-dependent loads and stepped shunts: {n} buses alike')


if __name__ == '__main__':
    test_multivoltage()
    test_loads_and_shunts()
    print('test_loadflow_python_export OK')
