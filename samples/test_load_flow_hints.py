# -*- coding: utf-8 -*-
"""load_flow_hints: a load flow that does not solve says what the network can carry; a busbar with nothing on it
does not stop the calculation.

Run with ``python samples/test_load_flow_hints.py``.
"""
import copy
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location('elements', os.path.join(HERE, 'test_opendss_elements.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import app  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402

LOAD_FLOW = {**base.PANDAPOWER, 'ext_grid_model': 'ideal'}


def solve(elements, parameters=LOAD_FLOW):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        answer = app.app.test_client().post('/', json={'0': dict(parameters), **copy.deepcopy(elements)})
    return json.loads(answer.get_data(as_text=True))


def main():
    # 6000 instead of 6 MW
    net = base.network()
    net['ld'].update(p_mw='6000', q_mvar='2000')
    answer = solve(net)
    hint = answer['diagnostic']['hint']
    assert 'cannot carry the entered load' in hint['title'], hint
    share = float(hint['text'].split('about ')[1].split(' %')[0])
    assert 0.2 < share < 1.5, hint['text']                  # a 16 MVA transformer and an 8 km cable carry some 40 MW
    assert hint['elements'][0]['ref']['id'] == 'ld' and '6000 MW' in hint['elements'][0]['text'], hint['elements']
    assert any(e['ref']['id'] == 't' and 'loaded to' in e['text'] for e in hint['elements']), hint['elements']
    assert answer['message'].startswith(hint['title'])

    # Generation
    net = base.network()
    net['sg'] = base.element('Static Generator0', 'sg', bus='d', p_mw='5000', q_mvar='0', sn_mva='5', scaling='1', type='wye',
                             k='1.2', rx='0.1', generator_type='current_source', lrc_pu='0', max_ik_ka='0', kappa='0', current_source='true')
    hint = solve(net)['diagnostic']['hint']
    assert 'entered generation' in hint['title'] and hint['elements'][0]['ref']['id'] == 'sg', hint

    # The data of a line
    net = base.network()
    net['l1']['length_km'] = '80000'
    hint = solve(net)['diagnostic']['hint']
    assert 'even without load' in hint['title'] and hint['elements'][0]['ref']['id'] == 'l1' and '80000 km' in hint['elements'][0]['text'], hint

    # A busbar with nothing on it is left out, with a word; one with a load is still an error
    net = base.network()
    expected = {b['name']: b['vm_pu'] for b in solve(net)['busbars']}
    net['e'] = base.element('Bus4', 'e', vn_kv='20')
    answer = solve(net)
    assert not answer.get('error'), answer
    assert {b['name']: b['vm_pu'] for b in answer['busbars'] if b['name'] != 'e'} == expected
    assert any("'e'" in w and 'left out' in w for w in answer['warnings']), answer['warnings']
    net['le'] = dict(net['ld'], name='le', id='le', bus='e')
    answer = solve(net)
    assert answer.get('error') and 'hint' not in answer['diagnostic'] and 'Isolated buses' in answer['exception'], answer
    # ... unless all that is on it is out of service (a part without supply in an imported network)
    net['le']['in_service'] = 'false'
    answer = solve(net)
    assert not answer.get('error') and {b['name']: b['vm_pu'] for b in answer['busbars'] if b['name'] != 'e'} == expected, answer
    print('test_load_flow_hints OK')


if __name__ == '__main__':
    main()
