# -*- coding: utf-8 -*-
"""Import of PowerFactory networks (DGS): powerfactory_import.py, network_coordinates.py and the route.

The small files below are written the way PowerFactory writes them; every expected value is a formula of the
PowerFactory documentation or a pandapower network with the same data.

Run:  python samples/test_powerfactory_import.py
"""
import contextlib
import io
import json
import math
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
warnings.filterwarnings('ignore')

import numpy as np
import pandapower as pp
import pandapower.networks as nw

import app as application
import import_common
import network_coordinates
import powerfactory_export as px
import powerfactory_import as pf


def check(name, condition, detail=''):
    assert condition, f'{name}: {detail}'
    print(f'  ok  {name}')


def near(a, b, tolerance=1e-6):
    return abs(a - b) <= tolerance


TEXT = {'loc_name', 'FID', 'OP', 'fold_id', 'obj_id', 'typ_id', 'pDataObj', 'bustp', 'av_mode', 'mode_inp', 'tr2cn_h', 'tr2cn_l', 'aCategory', 'aUsage', 'aohl_', 'pQlimType'}


def dgs(tables, comma=False):
    """The text of a DGS file; every table a list of dicts."""
    lines = ['* a comment; with a semicolon', '$$General;ID(a:40);Descr(a:40);Val(a:40)', '1;Version;7.0', '']
    for cls, rows in tables.items():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        lines.append(';'.join([f'$${cls}', *(f'{k}({"a:40" if k in TEXT or k == "ID" else "r"})' for k in keys)]))
        for r in rows:
            cells = [r.get(k, '') for k in keys]
            lines.append(';'.join(str(c).replace('.', ',') if comma and isinstance(c, float) else f'"{c}"' if ';' in str(c) else str(c) for c in cells))
        lines.append('')
    return '\n'.join(lines)


class Net:
    """A network in PowerFactory's tables: elements are connected by cubicles in the terminals."""

    def __init__(self):
        self.t, self.n = {'ElmNet': [{'ID': 1, 'loc_name': 'Test grid', 'frnom': 50.0}]}, 1

    def add(self, cls, **data):
        self.n += 1
        self.t.setdefault(cls, []).append({'ID': self.n, **data})
        return self.n

    def bus(self, name, kv, **data):
        return self.add('ElmTerm', loc_name=name, uknom=kv, iUsage=data.pop('iUsage', 0), **data)

    def connect(self, element, *buses, open_at=()):
        for side, b in enumerate(buses):
            cubicle = self.add('StaCubic', loc_name=f'Cub_{side}', fold_id=b, obj_id=element, obj_bus=side)
            self.add('StaSwitch', loc_name='Switch', fold_id=cubicle, on_off=0 if side in open_at else 1)
        return element

    def put(self, cls, *buses, open_at=(), **data):
        return self.connect(self.add(cls, **data), *buses, open_at=open_at)

    def line_type(self, **data):
        return self.add('TypLne', **{'loc_name': 'NA2XS2Y', 'uline': 20.0, 'sline': 0.3, 'rline': 0.2, 'xline': 0.12, 'bline': 75.0, 'rline0': 0.8, 'xline0': 0.4, 'bline0': 70.0, **data})

    def text(self, **options):
        return dgs(self.t, **options)

    def read(self, **options):
        return pf.read(self.text(**options))


def solve(net):
    pp.runpp(net, init='dc', calculate_voltage_angles=True, max_iteration=30)
    return net


def at(net, name, column='vm_pu'):
    return float(net.res_bus[column].at[net.bus.index[net.bus.name == name][0]])


def feeder():
    g = Net()
    a, b = g.bus('A', 20.0), g.bus('B', 20.0)
    g.put('ElmXnet', a, loc_name='Grid', bustp='SL', usetp=1.02, phiini=0.0, snss=500.0, rntxn=0.1)
    return g, a, b


print('Lines and loads')
g, a, b = feeder()
g.put('ElmLne', a, b, loc_name='Cable; west', typ_id=g.line_type(), dline=4.5, nlnum=2, fline=1.0)
g.put('ElmLod', b, loc_name='Town', mode_inp='PC', plini=6.0, coslini=0.9, pf_recap=0, scale0=1.0)
g.put('ElmLodlv', b, loc_name='House', mode_inp='SC', slini=400.0, coslini=0.8, scale0=0.5)
g.put('ElmPvsys', b, loc_name='Roof', mode_inp='PC', pgini=250.0, cosgini=1.0, sgn=300.0, ngnum=2)
net = solve(g.read())
own = pp.create_empty_network()
x, y = pp.create_bus(own, 20.0), pp.create_bus(own, 20.0)
pp.create_ext_grid(own, x, vm_pu=1.02)
pp.create_line_from_parameters(own, x, y, 4.5, 0.2, 0.12, 75.0 / (2 * math.pi * 50) * 1e3, 0.3, parallel=2)
pp.create_load(own, y, 6.0 + 0.4 * 0.8 * 0.5 - 0.5, 6.0 * math.tan(math.acos(0.9)) + 0.4 * 0.6 * 0.5)
solve(own)
check('two cables, loads in MW and kW, PV in kW', near(at(net, 'B'), own.res_bus.vm_pu.at[y], 1e-9), (at(net, 'B'), own.res_bus.vm_pu.at[y]))
check('names with a semicolon and the type stay', net.line.name.at[0] == 'Cable; west' and net.line.std_type.at[0] == 'NA2XS2Y', net.line.name.tolist())
check('PV says what it is', net.sgen.type.tolist() == ['PV'] and near(net.sgen.sn_mva.at[0], 0.6), net.sgen)
comma = solve(g.read(comma=True))
check('decimal commas give the same network', near(at(comma, 'B'), at(net, 'B'), 1e-12))
check('nothing to note about it', net.electrisim_import_notes == [], net.electrisim_import_notes)
check('short circuit power of the grid', near(net.ext_grid.s_sc_max_mva.at[0], 500.0) and near(net.ext_grid.rx_max.at[0], 0.1))

print('Open breakers')
g, a, b = feeder()
typ = g.line_type()
g.put('ElmLne', a, b, loc_name='L1', typ_id=typ, dline=5.0)
g.put('ElmLne', a, b, loc_name='L2', typ_id=typ, dline=5.0, open_at=(1,))
g.put('ElmLne', a, b, loc_name='L3', typ_id=typ, dline=5.0, open_at=(0, 1))
g.put('ElmLod', b, loc_name='on', mode_inp='PQ', plini=3.0, qlini=1.0)
g.put('ElmLod', b, loc_name='off', mode_inp='PQ', plini=3.0, qlini=1.0, open_at=(0,))
net = solve(g.read())
check('a line open at one end is charged only', near(net.res_line.p_from_mw.at[1], 0.0, 1e-3) and net.res_line.q_from_mvar.at[1] < -0.1, net.res_line)
check('open at both ends: out of service', net.line.in_service.tolist() == [True, True, False])
check('a load behind an open breaker is off', net.load.in_service.tolist() == [True, False])

print('Switching bays')
g = Net()
bb1, bb2 = g.bus('BB1', 110.0), g.bus('BB2', 110.0)
inner, spare = g.bus('Bay node', 110.0, iUsage=1), g.bus('Spare node', 110.0, iUsage=1)
far = g.bus('Far', 110.0)
g.put('ElmCoup', bb1, inner, loc_name='Disc 1', on_off=1, aUsage='dct')
g.put('ElmCoup', bb2, inner, loc_name='Disc 2', on_off=0, aUsage='dct')
g.put('ElmCoup', bb2, spare, loc_name='Disc 3', on_off=0, aUsage='dct')
g.put('ElmCoup', bb1, bb2, loc_name='Bus coupler', on_off=1, aUsage='cbk')
g.put('ElmXnet', bb2, loc_name='Grid', bustp='SL', usetp=1.0)
g.put('ElmLne', inner, far, loc_name='OHL', typ_id=g.line_type(aohl_='ohl', sline=0.8), dline=20.0)
g.put('ElmLod', far, loc_name='Load', plini=20.0, qlini=5.0)
net = solve(g.read())
check('internal nodes join their busbar', sorted(net.bus.name) == ['BB1', 'BB2', 'Far'], net.bus.name.tolist())
check('the line starts at the busbar its closed disconnector leads to', net.bus.name.at[net.line.from_bus.at[0]] == 'BB1' and net.line.type.at[0] == 'ol')
check('the coupler of two busbars stays a switch', net.switch[['name', 'closed', 'type']].values.tolist() == [['Bus coupler', True, 'CB']] or net.switch.name.tolist()[-1] == 'Bus coupler', net.switch)
check('the user hears about it', any('switching bays' in n for n in net.electrisim_import_notes) and any('left out (1)' in n for n in net.electrisim_import_notes), net.electrisim_import_notes)

print('Transformers')


def transformer(typ=None, **element):
    g = Net()
    hv, lv = g.bus('HV', 110.0), g.bus('LV', 20.0)
    g.put('ElmXnet', hv, loc_name='Grid', bustp='SL', usetp=1.0)
    t = g.add('TypTr2', **{'loc_name': '40 MVA', 'strn': 40.0, 'utrn_h': 110.0, 'utrn_l': 21.0, 'uktr': 12.0, 'pcutr': 160.0, 'pfe': 20.0, 'curmg': 0.05, 'nt2ag': 5.0, 'tr2cn_h': 'YN', 'tr2cn_l': 'D', **(typ or {})})
    g.put('ElmTr2', hv, lv, loc_name='T1', typ_id=t, ntnum=1, **element)
    g.put('ElmLod', lv, loc_name='Load', plini=24.0, qlini=9.0)
    return g


def reference(**more):
    n = pp.create_empty_network()
    h, l = pp.create_bus(n, 110.0), pp.create_bus(n, 20.0)
    pp.create_ext_grid(n, h)
    pp.create_transformer_from_parameters(n, h, l, **{'sn_mva': 40.0, 'vn_hv_kv': 110.0, 'vn_lv_kv': 21.0, 'vk_percent': 12.0, 'vkr_percent': 0.4, 'pfe_kw': 20.0, 'i0_percent': 0.05, 'shift_degree': 150.0, **more})
    pp.create_load(n, l, 24.0, 9.0)
    solve(n)
    return float(n.res_bus.vm_pu.at[l]), float(n.res_bus.va_degree.at[l])


def same(g, expected):
    n = solve(g.read())
    return near(at(n, 'LV'), expected[0], 1e-8) and near(at(n, 'LV', 'va_degree'), expected[1], 1e-6), (at(n, 'LV'), at(n, 'LV', 'va_degree'), expected)


check('type data and clock number', *same(transformer(), reference()))
ratio = {'dutap': 1.5, 'phitr': 0.0, 'nntap0': 0, 'ntpmn': -9, 'ntpmx': 9, 'tap_side': 0, 'itapch': 1}
check('ratio tap changer', *same(transformer(ratio, nntap=-4), reference(vn_hv_kv=110.0 * (1 - 4 * 0.015))))
shifter = {**ratio, 'dutap': 0.0, 'phitr': 1.5, 'nt2ag': 0.0}
net = solve(transformer(shifter, nntap=4).read())
check('a tap with an angle and no voltage step is a pure phase shifter', net.trafo.tap_changer_type.at[0] == 'Ideal' and near(at(net, 'LV'), reference(shift_degree=0.0)[0], 1e-8)
      and near(at(net, 'LV', 'va_degree') - reference(shift_degree=0.0)[1], -6.0, 1e-6), (net.trafo.T, at(net, 'LV', 'va_degree')))
table = {'mTaps:SIZEROW': 3, 'mTaps:SIZECOL': 5}
for i, row in enumerate(((104.0, 0.0, 11.0, 150.0, 0.0), (110.0, 0.0, 12.0, 160.0, 0.0), (116.0, 2.0, 13.0, 180.0, 0.0))):
    table.update({f'mTaps:{i}:{j}': v for j, v in enumerate(row)})
check('a table per tap position: ratio, angle and impedance of the present tap',
      *same(transformer({**ratio, 'ntpmn': -1, 'ntpmx': 1}, nntap=1, iTaps=1, **table), reference(vn_hv_kv=116.0, vk_percent=13.0, vkr_percent=0.45, shift_degree=152.0)))
net = transformer(ratio, nntap=0, ntrcn=1, t2ldc=1, usetp=1.02, usp_low=1.0, usp_up=1.04).read()
check('the voltage band of an automatic tap changer', net.electrisim_attributes['trafo'][0] == {'discrete_tap_control': 'true', 'control_side': 'lv', 'vm_lower_pu': 1.0, 'vm_upper_pu': 1.04}, net.electrisim_attributes)

print('Machines')
g, a, b = feeder()
g.put('ElmLne', a, b, loc_name='L', typ_id=g.line_type(), dline=3.0)
sym = g.add('TypSym', loc_name='G type', sgn=25.0, ugn=20.0, cosn=0.8, xdsss=0.2, rstr=0.004)
g.put('ElmSym', b, loc_name='G1', typ_id=sym, pgini=10.0, qgini=2.0, usetp=1.01, av_mode='constv', ngnum=1, Q_min=-5.0, Q_max=8.0)
g.put('ElmSym', b, loc_name='G2', typ_id=sym, pgini=5.0, qgini=1.0, usetp=1.01, av_mode='constq', ngnum=2)
g.put('ElmGenstat', b, loc_name='Wind', pgini=4.0, qgini=-1.0, sgn=5.0, av_mode='constq', aCategory='wgen')
g.put('ElmGenstat', b, loc_name='Battery', pgini=2.0, qgini=0.0, sgn=2.5, av_mode='constq', aCategory='stg')
asm = g.add('TypAsm', loc_name='M type', pgn=400.0, ugn=20.0, cosn=0.88, effic=95.0, aiazn=6.0)
g.put('ElmAsm', b, loc_name='Pump', typ_id=asm, i_mot=1, pgini=0.4, ngnum=1)
net = solve(g.read())
check('constant voltage: a generator with its limits', net.gen[['name', 'p_mw', 'vm_pu', 'min_q_mvar', 'max_q_mvar', 'sn_mva']].values.tolist() == [['G1', 10.0, 1.01, -5.0, 8.0, 25.0]], net.gen)
check('constant reactive power: static generators', net.sgen.name.tolist() == ['G2', 'Wind'] and net.sgen.p_mw.tolist() == [10.0, 4.0] and net.sgen.q_mvar.tolist() == [2.0, -1.0], net.sgen)
check('a battery discharges with a negative load sign', near(net.storage.p_mw.at[0], -2.0) and near(net.storage.sn_mva.at[0], 2.5), net.storage)
check('the motor takes the power it has in PowerFactory', near(net.res_motor.p_mw.at[0], 0.4, 1e-9) and near(net.motor.lrc_pu.at[0], 6.0), net.res_motor)

print('Who balances the network')
g = Net()
a, b, c, d = g.bus('A', 20.0), g.bus('B', 20.0), g.bus('C', 20.0), g.bus('Dead', 20.0)
typ, sym = g.line_type(), g.add('TypSym', loc_name='t', sgn=25.0, ugn=20.0, cosn=0.8, xdsss=0.2)
g.put('ElmLne', a, b, loc_name='L', typ_id=typ, dline=3.0)
g.put('ElmSym', a, loc_name='Small', typ_id=sym, pgini=3.0, usetp=1.0, av_mode='constv')
g.put('ElmSym', b, loc_name='Large', typ_id=sym, pgini=3.0, usetp=1.0, av_mode='constv', ngnum=3)
g.put('ElmSym', c, loc_name='Island', typ_id=sym, pgini=1.0, usetp=1.0, av_mode='constv')
for bus in (b, c, d):
    g.put('ElmLod', bus, loc_name='Load', plini=2.0, qlini=0.5)
net = g.read()
check('the largest generator of every part', net.gen.name[net.gen.slack].tolist() == ['Large', 'Island'], net.gen)
check('busbars without any supply are out of service, with their loads', net.bus.name[~net.bus.in_service].tolist() == ['Dead'] and net.load.in_service.tolist() == [True, True, False], net.load)
check('and named first in the notes', net.electrisim_import_notes[0].startswith('WITHOUT VOLTAGE') and 'Dead' in net.electrisim_import_notes[0], net.electrisim_import_notes)
check('equal names are told apart', net.load.name.tolist() == ['Load', 'Load (2)', 'Load (3)'])
solve(net)
g.t['ElmSym'][0]['ip_ctrl'] = 1
check('the reference machine goes first', g.read().gen.name[g.read().gen.slack].tolist() == ['Small', 'Island'])

print('Shunts, impedances, missing data')
g, a, b = feeder()
g.put('ElmLne', a, b, loc_name='No type', dline=2.0)
g.put('ElmLne', a, b, loc_name='Zero', typ_id=g.line_type(rline=0.0, xline=0.0), dline=1.0)
g.put('ElmShnt', b, loc_name='Cap', shtype=2, qcapn=1.5, ushnm=20.0, ncapa=2, ncapx=3)
g.put('ElmShnt', b, loc_name='Reactor', shtype=1, qrean=2.0, ushnm=20.0, ncapa=1, ncapx=1)
g.put('ElmSind', a, b, loc_name='Choke', rrea=0.1, xrea=0.4, Sn=10.0)
g.put('ElmTr4', a, b, loc_name='Four')
net = g.read()
check('capacitor and reactor', np.allclose(net.shunt.q_mvar, [-1.5, 2.0]) and net.shunt.step.tolist() == [2, 1] and net.shunt.max_step.tolist() == [3, 1], net.shunt)
check('series reactor in ohm', near(net.impedance.xft_pu.at[0], 0.4 / (400.0 / 10.0)) and near(net.impedance.rft_pu.at[0], 0.1 / 40.0), net.impedance)
check('a line without impedance is a closed switch', net.switch.name.tolist() == ['Zero'] and len(net.line) == 1, net.switch)
notes = net.electrisim_import_notes
check('missing data and what is not imported come first', notes[0].startswith('NOT IMPORTED: four-winding') and notes[1].startswith('ENTER THE DATA') and 'No type' in notes[1], notes)

print('Results in the file')
g, a, b = feeder()
g.put('ElmLne', a, b, loc_name='L', typ_id=g.line_type(), dline=5.0)
g.put('ElmLod', b, loc_name='Load', plini=5.0, qlini=1.0)
u = at(solve(g.read()), 'B')
g.t['ElmTerm'][0].update({'m:u': 1.02, 'm:phiu': 0.0})
g.t['ElmTerm'][1].update({'m:u': u, 'm:phiu': 0.0})
report = import_common.report(g.read())
check('the same voltages', report['check']['ok'] and 'agree' in report['check']['text'], report)
check('what was imported', report['counts'] == ['2 busbars', '1 line', '1 external grid', '1 load'] and report['title'].endswith('Test grid'), report)
g.t['ElmTerm'][1]['m:u'] = u - 0.03
report = import_common.report(g.read())
check('other voltages, with the busbar', not report['check']['ok'] and '(busbar B)' in report['check']['text'], report)

print('Diagram')
g, a, b = feeder()
far = g.bus('Far', 20.0)
typ = g.line_type()
g.put('ElmLne', a, b, loc_name='L1', typ_id=typ, dline=1.0)
g.put('ElmLne', b, far, loc_name='L2', typ_id=typ, dline=1.0)
for element, px_, py_ in ((a, 100.0, 200.0), (b, 100.0, 100.0)):
    g.add('IntGrf', loc_name='G', fold_id='diagram', pDataObj=element, rCenterX=px_, rCenterY=py_)
net = g.read()
place = [json.loads(v)['coordinates'] for v in net.bus.geo]
check('busbars stand where the diagram has them; one that is missing next to its neighbour', place[:2] == [[100.0, 200.0], [100.0, 100.0]] and 0 < math.dist(place[2], place[1]) < 100, place)
check('no question for the layout then', net.electrisim_layout == 'vertical')

print('Files that cannot be read')
for text, part in (('<?xml version="1.0"?><dgs/>', 'XML format'), ('hello', 'File > Export > DGS'), ('$$ElmNet;ID(a:40);loc_name(a:40)\n1;x', 'no busbars'), ('', 'no DGS file')):
    try:
        pf.read(text)
        raise AssertionError('was read')
    except pf.NotReadable as error:
        check(f'says why: {part}', part in str(error), error)

print('There and back: what Electrisim exports')
for case in (nw.case9, nw.case39, nw.case118, nw.create_cigre_network_mv, nw.example_multivoltage):
    net = case()
    net.bus['name'] = [f'Bus {i}' for i in net.bus.index]
    solve(net)
    with contextlib.redirect_stdout(io.StringIO()):
        text = px.Export(net, {}).run({})
    back = solve(pf.read(text))
    if case is nw.case118:
        # pandapower takes the charging of four branches (a negative no-load current) for consumption; the file has it right
        check('case118: the published voltages of busbars 68 and 81', near(at(back, 'Bus 67'), 1.003, 6e-4) and near(at(back, 'Bus 80'), 0.997, 6e-4), (at(back, 'Bus 67'), at(back, 'Bus 80')))
        continue
    worst = max(abs(at(back, f'Bus {i}') - net.res_bus.vm_pu.at[i]) for i in net.bus.index if f'Bus {i}' in set(back.bus.name) and np.isfinite(net.res_bus.vm_pu.at[i]))
    # the exporter writes wards and extended wards of the multivoltage example as their nearest PowerFactory elements
    check(f'{case.__name__}: {len(net.bus)} busbars, largest difference {worst:.1e} pu', worst < (2e-3 if case is nw.example_multivoltage else 1e-6), worst)

print('Coordinates for a large network')
net = nw.case1354pegase()
net.bus['geo'] = None
start = time.time()
check('get computed', network_coordinates.fill_large(net))
took = time.time() - start
xy = np.array([json.loads(v)['coordinates'] for v in net.bus.geo])
distance = network_coordinates.cKDTree(xy).query(xy, k=2)[0][:, 1]
links = network_coordinates._links(net)
long = np.linalg.norm(xy[links[:, 0]] - xy[links[:, 1]], axis=1)
check(f'in {took:.1f} s, no two busbars at one place', took < 15 and distance.min() > 0.3 * np.median(distance), distance.min())
check('neighbours are neighbours, on a page of normal shape', np.median(long) < 0.06 * np.ptp(xy[:, 0]) and 0.25 < np.ptp(xy[:, 1]) / np.ptp(xy[:, 0]) < 4, (np.median(long), np.ptp(xy, axis=0)))
small = nw.case9()
small.bus['geo'] = None
check('a small one is drawn in rows by the editor instead', not network_coordinates.fill_large(small))
own = nw.case1354pegase()
own.bus['geo'] = [json.dumps({'type': 'Point', 'coordinates': [i, i % 7]}) for i in range(len(own.bus))]
check('coordinates of the file stay', not network_coordinates.fill_large(own))

print('The route')
client = application.app.test_client()
with contextlib.redirect_stdout(io.StringIO()):
    answer = client.post('/import-powerfactory', json={'content': transformer(shifter, nntap=4).text(comma=True)})
model = answer.get_json()['_object']
rows = json.loads(model['electrisim_import_sidecar']['_object'])['rows']
check('sends the network, the report and what the columns lack', answer.status_code == 200 and model['electrisim_import_report']['counts'][0] == '2 busbars'
      and rows['trafo'][0][1]['tap_changer_type'] == 'Ideal', (answer.status_code, rows))
answer = client.post('/import-powerfactory', json={'content': 'nonsense'})
check('explains a wrong file', answer.status_code == 400 and 'DGS' in answer.get_json()['error'], answer.get_json())
print('test_powerfactory_import OK')
