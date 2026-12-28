"""Every network study through POST / with the payload of a real diagram: names, ids and JSON.

Run with ``python samples/test_network_studies_endpoint.py ``.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import warnings

warnings.filterwarnings("ignore")
from network_study_helpers import ROOT, run_all

import app  # noqa: E402
import network_studies  # noqa: E402

CLIENT = app.app.test_client()


def fixture(name):
    with open(os.path.join(ROOT, 'samples', 'fixtures', name + '.json'), encoding='utf-8') as handle:
        data = json.load(handle)
    data = data.get('payload') or data
    elements = {k: v for k, v in data.items() if isinstance(v, dict) and 'Parameters' not in str(v.get('typ', ''))}
    kv = {e['name']: float(e['vn_kv']) for e in elements.values() if e['typ'].startswith('Bus')}
    for e in elements.values():
        if e['typ'].startswith('Transformer') and 'busFrom' in e:      # a payload of the OpenDSS study
            e['hv_bus'], e['lv_bus'] = sorted((e['busFrom'], e['busTo']), key=lambda b: -kv[b])
        if e.get('bus') in kv:
            e.setdefault('vn_kv', str(kv[e['bus']]))
            e.setdefault('loss_factor', '0')
    return elements


CASE14, PLANT, MULTI = fixture('opendss_lf_case14'), fixture('industrial_plant_6kV_motors'), fixture('study_multivoltage')


def post(elements, key, **params):
    payload = {'0': {'typ': 'NetworkStudyPandaPower Parameters', 'study': key, 'frequency': '50', 'user_email': 't@e.com', **params}}
    payload.update({str(n + 1): copy.deepcopy(e) for n, e in enumerate(elements.values())})
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = CLIENT.post('/', json=payload)
    text = response.get_data(as_text=True)
    assert response.status_code == 200, (key, response.status_code, text[:300])
    return json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f'{key}: {c} in the JSON')))


def buses(elements):
    return [e for e in elements.values() if e['typ'].startswith('Bus')]


def check(result, elements, key):
    """The parts the results window draws, and references that exist in the diagram."""
    assert not result.get('error'), (key, result.get('error'))
    assert result['study'] == key and result['verdict']['text'], key
    ids = {str(e.get('id')) for e in elements.values()} | {str(e.get('name')) for e in elements.values()}
    for table in result['tables']:
        keys = [c['key'] for c in table['columns']]
        assert keys and len(set(keys)) == len(keys), (key, table['title'])
        for row in table['rows']:
            assert set(keys) & set(row), (key, table['title'], row)
            if row.get('_id') or row.get('_name'):
                assert row.get('_id') in ids or row.get('_name') in ids, (key, table['title'], row)
            assert not any('mxCell_' in str(row.get(k)) for k in keys), (key, table['title'], row)
    for chart in result['charts']:
        for series in chart['series']:
            assert len(series['x']) == len(series['y']) and series['x'], (key, chart['title'])
    for item in result['overlay']:
        assert item['id'] in ids or item['name'] in ids, (key, item)


def test_studies_of_the_14_bus_diagram():
    b = [e['id'] for e in buses(CASE14)]
    for key, params in {
        'sensitivity': dict(mode='all'), 'n2_contingency': dict(max_ac='20'), 'transfer_capacity': dict(source_ids=[b[1]], sink_ids=[b[12]], n1='false', min_vm_pu='0.8', max_vm_pu='1.2'),
        'state_estimation': {}, 'qv_curves': dict(bus_ids=[b[13]], step='0.03'), 'hosting_capacity': dict(bus_ids=b[9:12]), 'reliability': {}, 'capacitor_placement': dict(max_banks='2', bank_kvar='5000'),
        'network_reduction': dict(bus_ids=b[5:]), 'unit_commitment': dict(hours='3'), 'grid_export': {},
    }.items():
        check(post(CASE14, key, **params), CASE14, key)


def test_studies_of_the_industrial_plant():
    b = {e['userFriendlyName']: e['id'] for e in buses(PLANT)}
    last = list(b.values())[-1]
    for key, params in {
        'voltage_sag': {}, 'distance_protection': dict(min_kv='1'), 'connection_request': dict(bus_id=last, s_mva='0.5', harmonics='5;3'), 'cable_sizing': dict(min_vm_pu='0.9'),
        'tap_optimisation': dict(min_vm_pu='0.9', max_vm_pu='1.1'), 'reliability': dict(protection='every'),
    }.items():
        result = post(PLANT, key, **params)
        if result.get('error') and key in ('tap_optimisation',):
            assert 'tap range' in result['error'], result
            continue
        check(result, PLANT, key)


def test_studies_of_a_network_from_380_kv_to_0_4_kv():
    """Three-winding transformer, extended wards, low voltage, a grid without minimum short-circuit power."""
    b = [e['id'] for e in buses(MULTI)]
    for key, params in {'sensitivity': dict(mode='all', bus_ids=b[-6:]), 'state_estimation': {}, 'connection_request': dict(bus_id=b[-1], s_mva='0.01'), 'tie_open_point': {}}.items():
        check(post(MULTI, key, **params), MULTI, key)


def test_sags_next_to_a_statcom():
    wind = fixture('study_offshore_wind_statcom')
    check(post(wind, 'voltage_sag', points_per_line='1', bus_ids=buses(wind)[0]['id']), wind, 'voltage_sag')


def test_three_phase_study_on_a_feeder():
    feeder = fixture('study_time_series_basic')
    result = post(feeder, 'unbalanced_load_flow')
    check(result, feeder, 'unbalanced_load_flow')
    bus = buses(feeder)[-1]
    single = {'typ': 'Asymmetric Load0', 'name': 'mxCell_x', 'id': 'x', 'bus': bus['name'], 'userFriendlyName': 'Heater', 'p_a_mw': '0.3', 'p_b_mw': '0', 'p_c_mw': '0', 'q_a_mvar': '0',
              'q_b_mvar': '0', 'q_c_mvar': '0', 'sn_mva': '0', 'scaling': '1', 'type': 'wye', 'in_service': 'true'}
    again = {**single, 'name': 'mxCell_y', 'id': 'y', 'userFriendlyName': 'Oven', 'typ': 'Asymmetric Load1'}
    extended = {**feeder, 'a': single, 'b': again}
    check(post(extended, 'unbalanced_load_flow'), extended, 'unbalanced_load_flow')
    check(post(extended, 'phase_balancing'), extended, 'phase_balancing')


def test_studies_without_a_network_and_errors():
    check(post({}, 'dc_short_circuit', sources='battery;B;5;20;20'), {}, 'dc_short_circuit')
    check(post({}, 'line_constants', conductors='A;0;20\nB;4;20\nC;8;20'), {}, 'line_constants')
    assert 'Unknown network study' in post({}, 'no_such_study')['error']
    assert 'no buses' in post({}, 'reliability')['error']
    no_grid = {k: e for k, e in CASE14.items() if not e['typ'].startswith('External Grid')}
    assert 'External Grid' in post(no_grid, 'hosting_capacity')['error']
    assert 'no open point' in post(CASE14, 'tie_open_point')['error']


def test_every_study_is_registered_with_a_module():
    import importlib
    for key, (module, _needs) in network_studies.STUDIES.items():
        assert callable(importlib.import_module(f'network_studies.{module}').run), key


def test_import_endpoint():
    from network_studies import exchange
    from network_studies.common import Context
    import pandapower.networks as nw
    net = nw.case9()
    text = exchange.write_raw(exchange.bus_branch(Context(net, {}, {})), 50)
    response = CLIENT.post('/import-grid-file', json={'content': text, 'fileName': 'case9.RAW'})
    model = json.loads(response.get_data(as_text=True))
    assert response.status_code == 200 and model['import_notes'], model
    assert len(model['bus']['data'] if isinstance(model.get('bus'), dict) and 'data' in model['bus'] else model.get('bus', model.get('_object', {}).get('bus'))) , list(model)[:5]
    bad = CLIENT.post('/import-grid-file', json={'content': 'x', 'fileName': 'a.raw'})
    assert bad.status_code == 400 and 'too short' in bad.get_json()['error']


if __name__ == '__main__':
    run_all(dict(globals()))
