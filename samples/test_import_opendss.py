# -*- coding: utf-8 -*-
"""Import of an OpenDSS file: a pandapower network made of the imported tables has the voltages OpenDSS finds.

The file has what went wrong or missing: windings with taps, a 30 degree lead and a lag, a three-winding
transformer, lines in miles and kft, a capacitor, a shunt reactor, a generator, constant impedance and constant
current loads, and no frequency (60 Hz then, also after a 50 Hz study in the same process).

The import of a pandapower script is checked for what its tables have no column for.
"""
import json
import math
import os
import sys
import warnings

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app  # noqa: E402  (first: it sets the threads of the matrix library)
import opendssdirect as dss  # noqa: E402
import pandapower as pp  # noqa: E402

CLIENT = app.app.test_client()
FILE = os.path.join(ROOT, 'samples', 'fixtures', 'import_opendss.dss')


def tables(route, content):
    answer = CLIENT.post(route, json={'content': content})
    assert answer.status_code == 200, answer.get_data(as_text=True)[:400]
    model = json.loads(answer.get_data(as_text=True))['_object']
    parsed = {k: json.loads(v['_object']) for k, v in model.items()}
    return {k: v['data'] if isinstance(v, dict) and 'data' in v else v for k, v in parsed.items()}


def clock(group):
    digits = ''.join(c for c in group if c.isdigit())
    return int(digits) if digits else 0


def network(t):
    side = t['electrisim_import_sidecar']
    net = pp.create_empty_network(f_hz=side['f_hz'])
    for name, vn, _type, _on in t['bus']:
        pp.create_bus(net, vn, name=name)
    for r in t['line']:
        pp.create_line_from_parameters(net, r[2], r[3], r[4], r[5], r[6], r[7], r[9], in_service=r[13])
    for r, (_name, extra) in zip(t['trafo'], side['rows']['trafo']):
        pp.create_transformer_from_parameters(
            net, r[2], r[3], sn_mva=r[4], vn_hv_kv=r[5], vn_lv_kv=r[6], vk_percent=r[7], vkr_percent=r[8], pfe_kw=r[9],
            i0_percent=r[10], shift_degree=r[11] + 30 * clock(extra['vector_group']), tap_side=r[12], tap_neutral=r[13],
            tap_min=r[14], tap_max=r[15], tap_step_percent=r[16], tap_pos=r[18], tap_changer_type='Ratio')
    for r, (_name, extra) in zip(t['trafo3w'], side['rows']['trafo3w']):
        pp.create_transformer3w_from_parameters(
            net, r[2], r[3], r[4], r[8], r[9], r[10], r[5], r[6], r[7], r[11], r[12], r[13], r[14], r[15], r[16], r[17],
            r[18], shift_mv_degree=r[19], shift_lv_degree=extra['shift_lv_degree'])
    for bus, _name, q, p, vn, step, _max, on in t['shunt']:
        pp.create_shunt(net, bus, q, p, vn_kv=vn, step=step, in_service=on)
    for r in t['load']:
        pp.create_load(net, r[1], r[2], r[3], const_z_p_percent=r[4], const_z_q_percent=r[4],
                       const_i_p_percent=r[5], const_i_q_percent=r[5])
    for r in t['sgen']:
        pp.create_sgen(net, r[1], r[2], r[3], in_service=r[6])
    name, bus, pu, angle, _w, _on, s_max, _s_min, rx = t['ext_grid'][0][:9]
    behind = pp.create_bus(net, net.bus.vn_kv.at[bus])
    pp.create_ext_grid(net, behind, vm_pu=pu, va_degree=angle)
    x = 1.0 / math.sqrt(1 + rx ** 2)          # on s_max, the short-circuit power of the source
    pp.create_impedance(net, behind, bus, rx * x, x, s_max)
    return net


def test_opendss_network():
    dss.Text.Command('Set DefaultBaseFrequency=50')      # what a 50 Hz study leaves behind
    text = open(FILE, encoding='utf-8').read()
    t = tables('/import-opendss', text)
    side = t['electrisim_import_sidecar']
    assert side['f_hz'] == 60.0, side['f_hz']
    groups = dict((name, extra['vector_group']) for name, extra in side['rows']['trafo'])
    assert groups == {'zz_big': 'YNd1', 'aa_small': 'Dyn11'}, groups
    assert side['rows']['trafo3w'][0][1]['vector_group'] == 'YNyn0d1'
    line = {r[0]: r for r in t['line']}
    assert abs(line['miles'][4] - 5 * 1.609344) < 1e-9 and abs(line['miles'][9] - 0.3) < 1e-9, line['miles']
    assert abs(line['kft'][14] * line['kft'][4] - 0.1 * 12) < 1e-9, 'zero-sequence resistance in ohm'

    net = network(t)
    pp.runpp(net, calculate_voltage_angles=True, tolerance_mva=1e-8)
    dss.Text.Command('Clear')
    dss.Text.Command('Set DefaultBaseFrequency=60')
    dss.Text.Command(f'Redirect "{FILE}"')
    for i, (name, vn, _type, _on) in enumerate(t['bus']):
        dss.Circuit.SetActiveBus(name)
        kv, angle = dss.Bus.SeqVoltages()[1] * math.sqrt(3) / 1000, dss.Bus.VMagAngle()[1]
        off = (net.res_bus.va_degree.at[i] - angle + 180) % 360 - 180
        assert abs(net.res_bus.vm_pu.at[i] * vn / kv - 1) < 1e-3 and abs(off) < 0.05, (
            name, net.res_bus.vm_pu.at[i] * vn, kv, net.res_bus.va_degree.at[i], angle)
    print(f"OpenDSS import: {len(t['bus'])} buses as in OpenDSS")


def test_opendss_notes():
    text = open(FILE, encoding='utf-8').read().replace('MVAsc3=5000 MVAsc1=5000', 'MVAsc3=200 MVAsc1=200')
    text = text.replace('Set voltagebases', 'New Load.one bus1=lv.1 phases=1 kv=0.277 kw=20 pf=0.95\nSet voltagebases')
    notes = tables('/import-opendss', text)['electrisim_import_sidecar']['notes']
    assert any('200 MVA' in n and 'External Grid Model' in n for n in notes), notes
    assert any('one' in n and 'three-phase' in n for n in notes), notes
    print('OpenDSS import: what the diagram cannot show is listed')


def test_opendss_capacitance_and_ground():
    text = '''Clear
New Circuit.c basekv=20 bus1=a MVAsc3=100000 MVAsc1=100000
New Line.l bus1=a bus2=b r1=0.1 x1=0.3 c1=0 r0=0.1 x0=0.3 c0=0 length=1 units=km
New Capacitor.uf bus1=b phases=3 kv=20 cuf=15
Set voltagebases=[20]
Calcvoltagebases
Solve
'''
    shunt = tables('/import-opendss', text)['shunt'][0]
    expected = 2 * math.pi * 60 * 15e-6 * 20e3 ** 2 / 1e6
    assert abs(-shunt[2] * (20 / shunt[4]) ** 2 - expected) < 0.01 * expected, (shunt, expected)
    print('OpenDSS import: a capacitor in microfarad')


def test_pandapower_rows():
    code = '''
import pandapower as pp
net = pp.create_empty_network(f_hz=60)
a = pp.create_bus(net, 20, name='A', min_vm_pu=0.94, max_vm_pu=1.06)
b = pp.create_bus(net, 20, name='B')
pp.create_ext_grid(net, a, max_p_mw=50, min_p_mw=-50)
pp.create_line_from_parameters(net, a, b, 1, 0.1, 0.1, 10, 0.4, max_loading_percent=80)
pp.create_load(net, b, 1.0, 0.2, name='same')
pp.create_load(net, b, 2.0, 0.4, name='same', in_service=False)
pp.create_sgen(net, b, 3.0, name='S', scaling=0.0)
pp.create_gen(net, b, 1.0, name='G', min_q_mvar=-2, max_q_mvar=3, max_p_mw=9, min_p_mw=0)
pp.create_poly_cost(net, 0, 'gen', cp1_eur_per_mw=12.5, cp2_eur_per_mw2=0.01)
'''
    side = tables('/import-pandapower', code)['electrisim_import_sidecar']
    rows = side['rows']
    assert side['f_hz'] == 60
    assert rows['bus'][0] == ['A', {'min_vm_pu': 0.94, 'max_vm_pu': 1.06}], rows['bus']
    assert rows['line'][0][1]['max_loading_percent'] == 80
    assert [extra.get('in_service') for _, extra in rows['load']] == [None, 'false'], rows['load']
    assert rows['sgen'] == [['S', {'scaling': 0}]] or rows['sgen'][0][1]['scaling'] == 0, rows['sgen']
    gen = rows['gen'][0][1]
    assert (gen['min_q_mvar'], gen['max_q_mvar'], gen['max_p_mw']) == (-2, 3, 9), gen
    assert gen['opf_marginal_cost_eur_per_mwh'] == 12.5 and gen['opf_cp2_eur_per_mw2'] == 0.01, gen
    assert rows['ext_grid'][0][1]['max_p_mw'] == 50
    print('pandapower import: limits, costs, frequency, elements switched off')


if __name__ == '__main__':
    test_opendss_network()
    test_opendss_notes()
    test_opendss_capacitance_and_ground()
    test_pandapower_rows()
    print('test_import_opendss OK')
