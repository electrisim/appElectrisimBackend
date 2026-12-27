# -*- coding: utf-8 -*-
"""OpenDSS load flow: every element of the diagram counts, and the exported script gives the same result.

Compared with pandapower on one 20 kV network: parallel lines and transformers (counted once before), scaled
loads and generators, an asymmetric load, wards and an impedance (left out without a word before), an asymmetric
generator (only phase A counted), an island whose reference generator is the source.
The script is run in OpenDSS on its own: elements that are switched off were switched on in it.

Run with ``python samples/test_opendss_elements.py``.
"""
import contextlib
import copy
import io
import json
import math
import os
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402
import opendssdirect as dss  # noqa: E402

OPENDSS = {'typ': 'PowerFlowOpenDss Parameters', 'frequency': '50', 'mode': 'Snapshot', 'algorithm': 'Normal',
           'loadmodel': 'Powerflow', 'maxIterations': '100', 'tolerance': '0.000001', 'controlmode': 'Static',
           'exportCommands': True, 'user_email': 't@e.com'}
PANDAPOWER = {'typ': 'PowerFlowPandaPower Parameters', 'frequency': '50', 'algorithm': 'nr', 'initialization': 'auto',
              'calculate_voltage_angles': 'auto', 'ext_grid_model': 'sk_max', 'max_iteration': '100', 'tolerance_mva': '1e-6',
              'exportPython': False, 'user_email': 't@e.com'}

SHORT_CIRCUIT = {'typ': 'ShortCircuitOpenDss Parameters', 'frequency': '50', 'fault_type': '3ph', 'user_email': 't@e.com'}


def element(typ, name, **values):
    return {'typ': typ, 'name': name, 'id': name, 'userFriendlyName': name, 'in_service': 'true', **values}


def network(line_parallel='1', transformer_parallel='1'):
    line = dict(r_ohm_per_km='0.2', x_ohm_per_km='0.12', c_nf_per_km='250', r0_ohm_per_km='0.8', x0_ohm_per_km='0.4',
                c0_nf_per_km='250', g_us_per_km='0', max_i_ka='0.3', df='1', type='cs')
    return {
        'a': element('Bus0', 'a', vn_kv='110'), 'b': element('Bus1', 'b', vn_kv='20'), 'c': element('Bus2', 'c', vn_kv='20'),
        'd': element('Bus3', 'd', vn_kv='20'),
        'g': element('External Grid0', 'g', bus='a', vm_pu='1.02', va_degree='0', s_sc_max_mva='3000', s_sc_min_mva='3000',
                     rx_max='0.1', rx_min='0.1', r0x0_max='0.1', x0x_max='1'),
        't': element('Transformer0', 't', busFrom='a', busTo='b', hv_bus='a', lv_bus='b', sn_mva='16', vk_percent='10', vkr_percent='0.5',
                     vn_hv_kv='110', vn_lv_kv='20', pfe_kw='15', i0_percent='0.1', shift_degree='0', vector_group='YNyn0',
                     tap_side='hv', tap_pos='0', tap_neutral='0', tap_min='-9', tap_max='9', tap_step_percent='1.5',
                     tap_step_degree='0', vk0_percent='10', vkr0_percent='0.5', mag0_percent='100', mag0_rx='0',
                     si0_hv_partial='0.9', parallel=transformer_parallel),
        'l1': element('Line0', 'l1', busFrom='b', busTo='c', length_km='8', parallel=line_parallel, **line),
        'l2': element('Line1', 'l2', busFrom='c', busTo='d', length_km='3', parallel='1', **line),
        'ld': element('Load0', 'ld', bus='c', p_mw='6', q_mvar='2', const_z_percent='0', const_i_percent='0', sn_mva='0',
                      scaling='1', type='wye'),
    }


def run(parameters, elements):
    payload = {'0': dict(parameters), **copy.deepcopy(elements)}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        answer = json.loads(app.app.test_client().post('/', json=payload).get_data(as_text=True))
    assert not answer.get('error'), answer.get('error')
    return answer


def both(name, elements, tolerance=2e-4, **options):
    """The voltages of both engines, and those of the exported script."""
    study, reference = run({**OPENDSS, **options}, elements), run(PANDAPOWER, elements)
    expected = {b['name']: b['vm_pu'] for b in reference['busbars']}
    found = {b['name']: b['vm_pu'] for b in study['busbars']}
    worst = max(abs(found[n] - v) for n, v in expected.items())
    assert worst < tolerance, (name, worst, found, expected)
    script = study['opendss_commands']
    for command in (script if isinstance(script, str) else '\n'.join(script)).split('\n'):
        if command.strip() and not command.startswith('!'):
            dss.Text.Command(command)
    replay = 0.0
    for n, v in found.items():
        dss.Circuit.SetActiveBus(n)
        volts = dss.Bus.SeqVoltages()[1] / 1000
        replay = max(replay, abs(volts / (float(elements[n]['vn_kv']) / math.sqrt(3)) - v))
    assert replay < 5e-6, (name, 'script', replay)
    print(f'{name}: {worst:.1e} pu from pandapower, script {replay:.1e} pu')
    return study


def loading(answer, table, name):
    return next(e['loading_percent'] for e in answer[table] if e['name'] == name)


def main():
    both('base', network())
    net = network(line_parallel='2', transformer_parallel='2')
    study = both('parallel systems', net)
    reference = run(PANDAPOWER, net)
    for table, name in (('lines', 'l1'), ('transformers', 't')):
        a, b = loading(study, table, name), loading(reference, table, name)
        assert abs(a - b) < 0.1, (name, a, b)

    # The fault current behind parallel cables: as with the same cables drawn one by one (it was up to 40 % too low)
    drawn = network()
    drawn['l1b'] = dict(drawn['l1'], name='l1b', id='l1b')
    faults = [{b['name']: b['ikss_ka'] for b in run(SHORT_CIRCUIT, n)['busbars']} for n in (network(line_parallel='2'), drawn, network())]
    assert abs(faults[0]['c'] - faults[1]['c']) < 1e-3 and faults[0]['c'] > 1.1 * faults[2]['c'], faults

    net = network()
    net['ld']['scaling'] = '0.5'
    net['sg'] = element('Static Generator0', 'sg', bus='d', p_mw='4', q_mvar='1', sn_mva='5', scaling='0.25', type='wye',
                        k='1.2', rx='0.1', generator_type='current_source', lrc_pu='0', max_ik_ka='0', kappa='0',
                        current_source='true')
    both('scaling', net)

    net = network()
    net['al'] = element('Asymmetric Load0', 'al', bus='d', p_a_mw='1', p_b_mw='1', p_c_mw='1', q_a_mvar='0.3',
                        q_b_mvar='0.3', q_c_mvar='0.3', sn_mva='0', scaling='1', type='wye')
    study = both('asymmetric load', net)
    assert abs(next(x['p_mw'] for x in study['loads'] if x['name'] == 'al') - 3.0) < 1e-3
    net['al'].update(p_a_mw='2.5', p_b_mw='0.3', p_c_mw='0.2')
    assert abs(next(x['p_mw'] for x in run(OPENDSS, net)['loads'] if x['name'] == 'al') - 3.0) < 1e-3

    net = network()
    net['ag'] = element('Asymmetric Static Generator0', 'ag', bus='d', p_a_mw='1', p_b_mw='1', p_c_mw='1', q_a_mvar='0',
                        q_b_mvar='0', q_c_mvar='0', sn_mva='4', scaling='1', type='wye', k='1.2', rx='0.1')
    both('asymmetric generator', net)

    net = network()
    net['w'] = element('Ward0', 'w', bus='d', ps_mw='1.2', qs_mvar='0.4', pz_mw='0.8', qz_mvar='0.3')
    both('ward', net)
    net['w'] = element('Extended Ward0', 'w', bus='d', ps_mw='1.2', qs_mvar='0.4', pz_mw='0.8', qz_mvar='0.3', r_ohm='0.2',
                       x_ohm='6', vm_pu='1.01')
    both('extended ward', net)

    net = network()
    del net['l2']
    net['z'] = element('Impedance0', 'z', busFrom='c', busTo='d', rft_pu='0.05', xft_pu='0.1', sn_mva='20')
    net['ld2'] = dict(net['ld'], name='ld2', id='ld2', bus='d', p_mw='2', q_mvar='0.5')
    both('impedance', net)

    net = network(line_parallel='2')
    net['ld2'] = dict(net['ld'], name='ld2', id='ld2', p_mw='5', in_service='false')
    net['l3'] = dict(net['l1'], name='l3', id='l3', in_service='false')
    both('switched off', net)

    net = network()
    del net['g']
    net['g1'] = element('Generator0', 'g1', bus='b', p_mw='1', vm_pu='1.01', sn_mva='10', vn_kv='20', slack='true',
                        xdss_pu='0.2', rdss_ohm='0.01', cos_phi='0.8', pg_percent='0', power_station_trafo='0', scaling='1',
                        q_mvar='0', min_q_mvar='-10', max_q_mvar='10')
    study = both('island', net)
    assert any('No external grid' in w for w in study['warnings']), study['warnings']

    # Loads at a low voltage: OpenDSS's own rule, or constant power as in pandapower
    net = network()
    net['ld'].update(p_mw='17', q_mvar='9')
    own = run(OPENDSS, net)
    assert next(x['p_mw'] for x in own['loads']) < 16.5 and any('Constant power as set' in w for w in own['warnings'])
    both('low voltage, constant power', net, loadVoltageRange='constant')
    for name, z, i in (('impedance', '100', '0'), ('mixed', '30', '20')):
        net['ld'].update(const_z_percent=z, const_i_percent=i)
        both(f'low voltage, {name} load', net)

    net = network()
    net['ld'].update(p_mw='12', q_mvar='6')
    net['ssc'] = element('SSC', 'ssc', bus='d', r_ohm='0', x_ohm='2', set_vm_pu='1.0', vm_internal_pu='1',
                         va_internal_degree='0', controllable='true', q_max_mvar='50', q_min_mvar='-50')
    study = both('STATCOM', net)
    assert abs(next(b['vm_pu'] for b in study['busbars'] if b['name'] == 'd') - 1.0) < 1e-4
    net['ssc'].update(q_max_mvar='2', q_min_mvar='-2')
    study = run(OPENDSS, net)
    assert abs(next(g['q_mvar'] for g in study['generators'] if g['name'] == 'ssc') - 2.0) < 1e-3, study['generators']

    net = network()
    net['t'].update(i0_percent='-3', pfe_kw='0')
    # OpenDSS has it at the low-voltage side, pandapower in the middle: 0.0015 pu; the wrong sign would be 0.003
    both('charging of an imported transformer', net, tolerance=1.7e-3)

    # A ring of two transformers, one of them shifting by 2 degrees: 0 is nearer than the 30 of a Dyn
    net = network()
    net['t'].update(vector_group='Dyn')
    net['t2'] = dict(net['t'], name='t2', id='t2', busTo='c', lv_bus='c', shift_degree='2')
    study = run(OPENDSS, net)
    assert max(abs(x['p_hv_mw']) for x in study['transformers']) < 20, study['transformers']
    assert any('phase shift of 2 degrees' in w for w in study['warnings']), study['warnings']

    net = network()
    net['pc'] = element('ParkController', 'pc')
    assert any("Park Controller 'pc'" in w for w in run(OPENDSS, net)['warnings'])
    print('test_opendss_elements OK')


if __name__ == '__main__':
    main()
