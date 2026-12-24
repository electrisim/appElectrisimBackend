# -*- coding: utf-8 -*-
"""Import of PSS/E (RAW, RAWX), MATPOWER (.m) and pandapower (.json) files: psse_import.py, matpower_import.py,
pandapower_json_import.py and the converter they share, bus_branch_import.py.

The reference is the bus admittance matrix written out from the documentation of the formats: the load flow of the imported network
must satisfy it. So the test does not repeat the conversion, it checks its result.

Run:  python samples/test_network_file_imports.py
"""
import cmath
import contextlib
import io
import json
import math
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
warnings.filterwarnings('ignore')

import app as application  # noqa: E402  (first: it sets the threads of the matrix library)
import numpy as np  # noqa: E402
import pandapower as pp  # noqa: E402
import pandapower.networks as nw  # noqa: E402

import import_common  # noqa: E402
import matpower_import as mp  # noqa: E402
import pandapower_json_import as pj  # noqa: E402
import psse_import as px  # noqa: E402


def check(name, condition, detail=''):
    assert condition, f'{name}: {detail}'
    print(f'  ok  {name}')


def solve(net, **options):
    pp.runpp(net, init='dc', calculate_voltage_angles=True, max_iteration=40, tolerance_mva=1e-9, **options)
    return net


def voltages(net):
    """{number in the file: complex voltage in pu}"""
    return {n: cmath.rect(net.res_bus.vm_pu.at[b], math.radians(net.res_bus.va_degree.at[b])) for n, b in net.electrisim_numbers.items() if np.isfinite(net.res_bus.vm_pu.at[b])}


class Grid:
    """The admittance matrix of the reference, in per unit."""

    def __init__(self, *numbers):
        self.at = {n: i for i, n in enumerate(numbers)}
        self.y = np.zeros((len(numbers), len(numbers)), dtype=complex)

    def branch(self, i, j, z, b=0.0, t1=1.0, t2=1.0, angle=0.0, on_line=(0.0, 0.0)):
        """Series z between two ideal transformers t1 (with the angle) and t2, b in halves at the ends of a line."""
        a, c, y, turn = self.at[i], self.at[j], 1 / z, cmath.rect(1.0, math.radians(angle))
        self.y[a, a] += y / t1 ** 2 + 1j * b / 2 / t1 ** 2 + on_line[0]
        self.y[c, c] += y / t2 ** 2 + 1j * b / 2 / t2 ** 2 + on_line[1]
        self.y[a, c] -= y / (t1 * t2) * turn
        self.y[c, a] -= y / (t1 * t2) / turn

    def shunt(self, i, y):
        self.y[self.at[i], self.at[i]] += y

    def injections(self, v, base):
        u = np.array([v[n] for n in self.at])
        return dict(zip(self.at, u * np.conj(self.y @ u) * base))


def balanced(name, net, grid, injected, base=100.0, tolerance=1e-4, but=()):
    """Every busbar (except ``but``, whose power is free) gets what its loads and machines give."""
    found = grid.injections(voltages(net), base)
    worst = max((abs(complex(found[n]) - complex(injected.get(n, 0.0))), n) for n in grid.at if n not in but)
    check(name, worst[0] < tolerance, (worst, found))


HEAD = '0,   100.00, {rev}, 0, 1, 60.00     / PSS(R)E-{rev}\nTEST CASE\nSECOND LINE\n'
END = '0 / END OF {} DATA, BEGIN {} DATA\n'

print('PSS/E: version 33')
RAW33 = HEAD.format(rev=33) + """    1,'GRID/A      ', 230.0000,3,   1,   1,   1,1.02000,   0.0000
    2,'STATION     ', 230.0000,1,   1,   1,   1,1.00000,   0.0000
    3,'STATION     ',  34.5000,1,   1,   1,   1,1.00000,   0.0000
    4,'            ',  13.8000,2,   1,   1,   1,1.00000,   0.0000
    5,'ISLAND      ',  34.5000,4,   1,   1,   1,1.00000,   0.0000
""" + END.format('BUS', 'LOAD') + """    2,'1 ',1,   1,   1,    30.000,    10.000,     0.000,     0.000,     0.000,     0.000,   1,1,0
    3,'1 ',1,   1,   1,    20.000,     5.000,     8.000,     2.000,     4.000,    -6.000,   1,1,0
    3,'2 ',0,   1,   1,    99.000,    99.000
    5,'1 ',1,   1,   1,     7.000,     1.000
""" + END.format('LOAD', 'FIXED SHUNT') + """    2,'1 ',1,     0.500,    15.000
""" + END.format('FIXED SHUNT', 'GENERATOR') + """    1,'1 ',     0.000,     0.000,   999.000,  -999.000,1.02000,     0,   200.000, 0.01000, 0.20000, 0.00000, 0.00000,1.00000,1,  100.0,   300.000,     0.000
    4,'1 ',    25.000,     0.000,    20.000,   -10.000,1.01000,     0,    40.000, 0.00000, 0.25000, 0.00000, 0.00000,1.00000,1,  100.0,    40.000,     5.000,   1,1.0000,   0,1.0000,   0,1.0000,   0,1.0000,1, 1.0000
    4,'2 ',     9.000,     0.000,     5.000,    -5.000,1.01000,     0,    10.000, 0.00000, 0.25000, 0.00000, 0.00000,1.00000,0
""" + END.format('GENERATOR', 'BRANCH') + """    1,    2,'1 ', 0.01000, 0.08000,0.05000, 150.00,   0.00,   0.00,  0.00000,  0.00000,  0.00100,  0.00200,1,1,  12.50
    1,   -2,'2 ', 0.01000, 0.08000,0.05000,   0.00,   0.00,   0.00,  0.00000,  0.00000,  0.00000,  0.00000,1,1,   0.00
    1,    2,'3 ', 0.01000, 0.08000,0.05000,   0.00,   0.00,   0.00,  0.00000,  0.00000,  0.00000,  0.00000,0
""" + END.format('BRANCH', 'TRANSFORMER') + """    2,    3,    0,'1 ',1,2,1,  0.00000,  0.00000,2,'T/1 #2      ',1,   1,1.0000
 0.00500, 0.10000,  50.00
0.98750, 230.000, -30.000,    60.00,    0.00,    0.00, 1,     3, 1.10000, 0.90000, 1.02000, 1.00000, 33, 0, 0.00000, 0.00000
1.01000, 34.500
    4,    3,    0,'1 ',2,3,1,  0.00000,  0.00000,2,'            ',1,   1,1.0000
 160000.0, 0.08000,  40.00
13.5000, 13.800,   0.000,     0.00,    0.00,    0.00, 0,     0, 1.10000, 0.90000, 1.10000, 0.90000, 33, 0, 0.00000, 0.00000
34.5000, 34.500
""" + END.format('TRANSFORMER', 'AREA') + END.format('AREA', 'TWO-TERMINAL DC') + END.format('TWO-TERMINAL DC', 'VSC DC LINE') + END.format('VSC DC LINE', 'IMPEDANCE CORRECTION') \
    + END.format('IMPEDANCE CORRECTION', 'MULTI-TERMINAL DC') + END.format('MULTI-TERMINAL DC', 'MULTI-SECTION LINE') + END.format('MULTI-SECTION LINE', 'ZONE') + END.format('ZONE', 'INTER-AREA TRANSFER') \
    + END.format('INTER-AREA TRANSFER', 'OWNER') + END.format('OWNER', 'FACTS DEVICE') + END.format('FACTS DEVICE', 'SWITCHED SHUNT') + """    3,1,0,1,1.00000,0.99000,    0,100.0,'        ',   10.00, 3,   5.00
""" + '0 / END OF SWITCHED SHUNT DATA\nQ\n'
net = solve(px.read(RAW33))
grid = Grid(1, 2, 3, 4)
grid.branch(1, 2, 0.01 + 0.08j, 0.05, on_line=(0, 0.001 + 0.002j))
grid.branch(1, 2, 0.01 + 0.08j, 0.05)
grid.branch(2, 3, (0.005 + 0.1j) * 100 / 50, t1=0.9875, t2=1.01, angle=-30.0)
r = 160000.0 / 40e6
grid.branch(4, 3, complex(r, math.sqrt(0.08 ** 2 - r ** 2)) * 100 / 40, t1=13.5 / 13.8, t2=1.0)
grid.shunt(2, 0.005 + 0.15j)
grid.shunt(3, 0.10j)
u = abs(voltages(net)[3])
balanced('admittances, taps, angles, loads with constant current and impedance', net, grid, {2: -30 - 10j, 3: -(20 + 5j) - (8 + 2j) * u - (4 + 6j) * u ** 2, 4: 25 + 1j * net.res_gen.q_mvar.at[1]}, but=(1,))
check('names: the number tells equal ones apart, blank ones get it', net.bus.name.tolist() == ['GRID/A', 'STATION (2)', 'STATION (3)', 'Bus 4', 'ISLAND'], net.bus.name.tolist())
check('a line with its length, rating and own shunt', net.line.length_km.tolist() == [12.5, 1.0, 1.0] and abs(net.line.max_i_ka.at[0] - 150 / math.sqrt(3) / 230) < 1e-9 and net.line.in_service.tolist() == [True, True, False])
check('the tap position and the voltage band of its controller', net.trafo.tap_pos.at[0] == -2 and net.electrisim_attributes['trafo'][0] == {
    'discrete_tap_control': 'true', 'control_side': 'lv', 'vm_lower_pu': 1.0, 'vm_upper_pu': 1.02}, (net.trafo.T, net.electrisim_attributes))
check('the higher voltage is HV, also when it is winding 2', net.trafo.vn_hv_kv.tolist() == [230.0, 34.5] and net.trafo.tap_side.tolist() == ['hv', 'lv'])
check('an angle of 30 degrees is a delta winding', net.trafo.vector_group.at[0] == 'YNd11' and net.trafo.vector_group.at[1] == 'YNyn0', net.trafo.vector_group.tolist())
check('machines: limits, reactance, the reference', net.gen.slack.tolist() == [True, False, False] and net.gen.xdss_pu.at[1] == 0.25 and net.gen[['min_q_mvar', 'max_q_mvar']].values.tolist()[1] == [-10.0, 20.0] and not net.gen.in_service.at[2])
check('steps of a switched shunt', net.shunt[['q_mvar', 'step', 'max_step']].values.tolist()[-1] == [-5.0, 2, 3], net.shunt)
check('what stands at an isolated busbar is out of service', not net.load.in_service.at[net.load.index[net.load.name == 'Load ISLAND'][0]])
check('no comparison with start values', net.electrisim_results == {})

print('PSS/E: other versions')
v = voltages(net)
blanks = RAW33.replace(',', ' ').replace("'            '", "' '")
other = voltages(solve(px.read(RAW33.replace("'GRID/A      '", '"GRID/A"').replace(', 0.08000', ',8.0D-2').replace('\n', '\r\n'))))
check('double quotes, exponents with D, Windows line ends', all(abs(other[n] - v[n]) < 1e-9 for n in v))
raw30 = HEAD.format(rev=30) + "1,'A',230.0,3,0.0,0.0,1,1,1.0,0.0,1\n2,'B',230.0,1,2.0,12.0,1,1,1.0,0.0,1\n0 /\n2,'1',1,1,1,40.0,10.0\n0 /\n1,'1',0,0,999,-999,1.0,0,100.0\n0 /\n1,2,'1',0.01,0.05,0.02\n0 /\n0 /\n0 /\nQ\n"
net = solve(px.read(raw30))
grid = Grid(1, 2)
grid.branch(1, 2, 0.01 + 0.05j, 0.02)
grid.shunt(2, 0.02 + 0.12j)
balanced('version 30: shunts in the busbar records, sections without names, values left out', net, grid, {2: -40 - 10j}, but=(1,))
raw35 = HEAD.format(rev=35) + "GENERAL, THRSHZ=0.0001, PQBRAK=0.7\nRATING, 1, \"RATE1 \", \"SET 1\"\n0 / END OF SYSTEM-WIDE DATA, BEGIN BUS DATA\n@!   I,'NAME        ', BASKV, IDE\n1,'A',230.0,3,1,1,1,1.0,0.0,1.1,0.9,1.1,0.9\n2,'B',230.0,1,1,1,1,1.0,0.0,1.1,0.9,1.1,0.9\n3,'C',230.0,1,1,1,1,1.0,0.0,1.1,0.9,1.1,0.9\n" \
    + END.format('BUS', 'LOAD') + "3,'1',1,1,1,40.0,10.0,0,0,0,0,1,1,0,5.0,1.0,1,'x'\n" + END.format('LOAD', 'FIXED SHUNT') + END.format('FIXED SHUNT', 'GENERATOR') + "1,'1',0,0,999,-999,1.0,0,0,100.0\n" \
    + END.format('GENERATOR', 'BRANCH') + "1,2,'1',0.01,0.05,0.02,'Line One',100.0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,3.0\n" + END.format('BRANCH', 'SYSTEM SWITCHING DEVICE') \
    + "2,3,'1',0.0001,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,2,'Coupler'\n" + END.format('SYSTEM SWITCHING DEVICE', 'TRANSFORMER') + END.format('TRANSFORMER', 'AREA') + 'Q\n'
net = solve(px.read(raw35))
grid = Grid(1, 2)
grid.branch(1, 2, 0.01 + 0.05j, 0.02)
balanced('version 35: names and twelve ratings of lines, switches, generation in a load', net, grid, {2: -35 - 9j}, but=(1,))
check('... and their names', net.line.name.at[0] == 'Line One' and net.switch.name.at[0] == 'Coupler' and abs(net.line.max_i_ka.at[0] - 100 / math.sqrt(3) / 230) < 1e-9)
rawx = {'network': {'caseid': {'fields': ['ic', 'sbase', 'rev', 'basfrq', 'title1'], 'data': [0, 100.0, 35, 50.0, 'JSON case']},
                    'bus': {'fields': ['ibus', 'name', 'baskv', 'ide', 'vm', 'va'], 'data': [[1, 'A', 110.0, 3, 1.0, 0.0], [2, 'B', 110.0, 1, None, None]]},
                    'load': {'fields': ['ibus', 'loadid', 'stat', 'pl', 'ql'], 'data': [[2, '1', 1, 40.0, 10.0]]},
                    'generator': {'fields': ['ibus', 'machid', 'pg', 'vs', 'mbase'], 'data': [[1, '1', 0.0, 1.0, 100.0]]},
                    'acline': {'fields': ['ibus', 'jbus', 'ckt', 'rpu', 'xpu', 'bpu'], 'data': [[1, 2, '1', 0.01, 0.05, 0.02]]}}}
net = solve(px.read(json.dumps(rawx)))
grid = Grid(1, 2)
grid.branch(1, 2, 0.01 + 0.05j, 0.02)
balanced('RAWX (JSON)', net, grid, {2: -40 - 10j}, but=(1,))
check('its frequency and title', net.f_hz == 50.0 and import_common.report(net)['title'] == 'Imported from PSS/E: JSON case')

print('PSS/E: three windings, DC links')
three = HEAD.format(rev=33) + "1,'H',230.0,3,1,1,1,1.0,0.0\n2,'M',115.0,1,1,1,1,1.0,0.0\n3,'L',13.8,1,1,1,1,1.0,0.0\n" + END.format('BUS', 'LOAD') + "2,'1',1,1,1,60.0,20.0\n3,'1',1,1,1,10.0,4.0\n" \
    + END.format('LOAD', 'FIXED SHUNT') + END.format('FIXED SHUNT', 'GENERATOR') + "1,'1',0,0,999,-999,1.0,0,100.0\n" + END.format('GENERATOR', 'BRANCH') + END.format('BRANCH', 'TRANSFORMER') \
    + "3,1,2,'1',1,2,1,0,0,2,'T3',1\n0.004,0.15,40.0,0.003,0.10,100.0,0.005,0.12,40.0,1.0,0.0\n1.02,13.8,30.0,40\n0.975,230.0,0.0,100\n1.01,115.0,0.0,100\n" + END.format('TRANSFORMER', 'AREA') + 'Q\n'
net = solve(px.read(three))
z31, z12, z23 = (0.004 + 0.15j) * 2.5, (0.003 + 0.10j), (0.005 + 0.12j) * 2.5       # 3-1, 1-2, 2-3 with the numbers of the busbars
star = {1: (z31 + z12 - z23) / 2, 2: (z12 + z23 - z31) / 2, 3: (z31 + z23 - z12) / 2}
grid = Grid(1, 2, 3, 0)
for number, ratio, angle in ((1, 0.975, 0.0), (2, 1.01, 0.0), (3, 1.02, 30.0)):
    grid.branch(number, 0, star[number], t1=ratio, angle=angle)
v = voltages(net)
row = -grid.y[3, :3] @ np.array([v[1], v[2], v[3]]) / grid.y[3, 3]
v0 = {**v, 0: row}
found = grid.injections(v0, 100.0)
check('a three-winding transformer whose first winding is the lowest voltage', abs(found[2] + 60 + 20j) < 1e-4 and abs(found[3] + 10 + 4j) < 1e-4, found)
dc = raw30.replace('30,', '33,', 1).replace("3,0.0,0.0,1,1,1.0,0.0,1", "3,1,1,1,1.0,0.0").replace("1,2.0,12.0,1,1,1.0,0.0,1", "1,1,1,1,1.0,0.0")
dc = HEAD.format(rev=33) + "1,'A',345.0,3,1,1,1,1.0,0.0\n2,'B',345.0,1,1,1,1,1.0,0.0\n" + END.format('BUS', 'LOAD') + END.format('LOAD', 'FIXED SHUNT') + END.format('FIXED SHUNT', 'GENERATOR') + "1,'1',0,0,999,-999,1.0,0,100.0\n" \
    + END.format('GENERATOR', 'BRANCH') + "1,2,'1',0.001,0.01,0.0\n" + END.format('BRANCH', 'TRANSFORMER') + END.format('TRANSFORMER', 'AREA') + END.format('AREA', 'TWO-TERMINAL DC') \
    + "'LINK',1,10.0,500.0,500.0,0.0,0.0,0.1,'I',0.0,20,1.0\n1,2,20.0,10.0,0.0,6.0,345.0,0.6,1.0,1.5,0.5,0.01,0,0,0,'1',0\n2,2,22.0,18.0,0.0,6.0,345.0,0.6,1.0,1.5,0.5,0.01,0,0,0,'1',0\n" + END.format('TWO-TERMINAL DC', 'VSC DC LINE') + 'Q\n'
net = px.read(dc)
current = (math.sqrt(500 ** 2 + 4 * 10 * 500) - 500) / 20
check('a DC link: 500 MW at the rectifier, less the losses of the line at the inverter', abs(net.load.p_mw.at[0] - 500) < 1e-6 and abs(net.sgen.p_mw.at[0] - (500 - 10 * current ** 2)) < 1e-6, (net.load, net.sgen))
check('both converters take reactive power', 0.3 < net.load.q_mvar.at[0] / 500 < 0.8 and 0.3 < -net.sgen.q_mvar.at[0] / 490 < 0.8, (net.load.q_mvar.at[0], net.sgen.q_mvar.at[0]))

print('PSS/E: files that cannot be read')
for text, part in (('hello', 'no PSS/E'), ('1, 100.0, 33\na\nb\nc\nd\n', 'changes'), ('{"network": 1}', 'RAWX'), (HEAD.format(rev=33) + '0 /\n0 /\n0 /\nQ', 'no busbars')):
    try:
        px.read(text)
        raise AssertionError('was read')
    except import_common.NotReadable as error:
        check(f'says why: {part}', part in str(error), error)

print('MATPOWER')
TINY = """function mpc = case_tiny
mpc.version = '2';
mpc.baseMVA = 10;
mpc.bus = [
	1	3	0	0	0	0	1	1	0	12.66	1	1	1;
	2	1	0	0	0	0	1	1	0	12.66	1	1.1	0.9;
	3	1	2	1.6	0	0	1	1	0	12.66	1	1.1	0.9;
];
mpc.gen = [ 1 0 0 10 -10 1 100 1 10 0 ];
mpc.branch = [
	1	2	0	6e-10	0	0	0	0	0	0	1	-360	360;
	2	3	0.0075	0.01	0	0	0	0	0	0	1	-360	360;
];
"""
CASE = """function mpc = case_test
%CASE_TEST  Four busbars, 50% of it nonsense
mpc.version = '2';
mpc.baseMVA = 10;   % MVA
%	bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
mpc.bus = [ %% loads in kW
	1	3	0	0	0	0	1	1	0	20	1	1.05	0.95;
	2	1	900	300	0	1.5	1	1	0	20	1	1.05	0.95;
	3	1	-400	0	0.1	0	1	1	0	0.4*1	1	1.05	0.95
	4, 2, 500, 100, 0, 0, 1, 1, 0, 20, 1, 1.05, 0.95;
];
mpc.gen = [
	1	0	0	Inf	-Inf	1.01	100	1	10	0;
	4	0.8	0	0	0	1.0	100	1	2	0 0 0 ...
	0 0;
	4	0.8	0	1	-1	1.0	100	0	2	0;
];
mpc.branch = [
	1	2	0.8	0.4	0.02	5	0	0	0	0	1	-360	360;
	1	2	0.8	0.4	0.02	5	0	0	1	0	1	-360	360;
	2	3	0.4	2.4	0	1	0	0	0.975	0	1	-360	360;
	2	4	0.8	0.8	0.01	0	0	0	1.0	-5	1	-360	360;
	1	4	0.4	0.4	0	0	0	0	0	0	0	-360	360;
];
mpc.gencost = [ 2 0 0 3 0.1 20 5; 2 0 0 2 30 0 0; 1 0 0 2 0 0 1 10 ];
mpc.bus_name = { 'Main';
	'50% point'; 'Farm''s'; 'Main' };
Vbase = mpc.bus(1, BASE_KV) * 1e3;      %% in Volts
Sbase = mpc.baseMVA * 1e6;              %% in VA
mpc.branch(:, [BR_R BR_X]) = mpc.branch(:, [BR_R BR_X]) / (Vbase^2 / Sbase);
mpc.bus(:, [PD, QD]) = mpc.bus(:, [PD, QD]) / 1e3;
mpc.gen(k, QMIN) = system('rm -rf /');
"""
net = solve(mp.read(CASE))
z = 20 ** 2 / 10
grid = Grid(1, 2, 3, 4)
for _ in range(2):
    grid.branch(1, 2, (0.8 + 0.4j) / z, 0.02)
grid.branch(2, 3, (0.4 + 2.4j) / z, t1=0.975)
grid.branch(2, 4, (0.8 + 0.8j) / z, 0.01, angle=-5.0)
grid.shunt(2, 0.15j)
grid.shunt(3, 0.01)
balanced('matrices, taps, a phase shift, and the conversions at the end of the file', net, grid, {2: -0.9 - 0.3j, 3: 0.4, 4: 0.3 + 1j * (net.res_gen.q_mvar.at[1] - 0.1)}, base=10.0, tolerance=1e-6, but=(1,))
check('a tap of 1 is a line, any other a transformer', len(net.line) == 3 and len(net.trafo) == 2)
tiny = solve(mp.read(TINY))
check('a line of 1e-8 ohm is a connection: no solver converges with such an admittance', len(tiny.switch) == 1 and len(tiny.line) == 1 and tiny.res_bus.vm_pu.iloc[2] < 1.0, tiny.line)
check('names with a % and a quote', net.bus.name.tolist() == ['Main (1)', '50% point', "Farm's", 'Main (4)'], net.bus.name.tolist())
check('equal limits do not stop a generator from holding its voltage, as in runpf', len(net.gen) == 3 and abs(net.res_bus.vm_pu.at[3] - 1.0) < 1e-9)
check('costs', net.poly_cost[['element', 'cp2_eur_per_mw2', 'cp1_eur_per_mw', 'cp0_eur']].values.tolist() == [[0, 0.1, 20.0, 5.0], [1, 0.0, 30.0, 0.0]], net.poly_cost)
check('other statements are named, not carried out', any('system(' in n and n.startswith('ENTER') for n in net.electrisim_import_notes), net.electrisim_import_notes)
for text in ("mpc.baseMVA = __import__('os').getcwd();", 'mpc.bus(:, PD) = mpc.bus(:, PD) * 9^9^9^9;', "mpc.bus(:, PD) = (lambda: 0)();", 'mpc.bus(:, PD) = mpc.bus(:, PD).real;'):
    case = mp.parse(CASE.replace("mpc.gen(k, QMIN) = system('rm -rf /');", text))
    check(f'no code: {text[:44]}', case['skipped'] and case['baseMVA'] == 10.0 and case['bus'][1][2] == 0.9, case['skipped'])
for text, part in (('x = 1;', 'no MATPOWER case'), ('mpc.baseMVA = 1;\nmpc.bus = [1 2', 'has no end'), ('MATLAB 5.0 MAT-file', 'binary'), (CASE.replace('0.4*1', 'abc'), 'no numbers')):
    try:
        mp.read(text)
        raise AssertionError('was read')
    except import_common.NotReadable as error:
        check(f'says why: {part}', part in str(error), error)

print('pandapower JSON')
for case in (nw.example_multivoltage, nw.create_cigre_network_mv, nw.case118):
    net = case()
    solve(net)
    back = pj.read(pp.to_json(net))
    solve(back)
    check(f'{case.__name__}: the same results', np.allclose(back.res_bus.vm_pu, net.res_bus.vm_pu, atol=1e-9, equal_nan=True) and import_common.report(back)['check']['ok'])
text = pp.to_json(nw.case9())
evil = json.loads(text)
evil['_object']['controller'] = {'_module': 'subprocess', '_class': 'Popen', '_object': ['touch', '/tmp/electrisim-was-here']}
evil['_object']['bus2'] = {'_module': 'os', '_class': 'system', '_object': 'touch /tmp/electrisim-was-here'}
pj.read(json.dumps(evil))
check('objects of other classes are not created', not os.path.exists('/tmp/electrisim-was-here'))
check('a network is told from other JSON files', pj.is_network(text) and not pj.is_network('{"a": 1}'))

print('Diagram data')
net = nw.create_empty_network() if hasattr(nw, 'create_empty_network') else pp.create_empty_network()
a, b = pp.create_bus(net, 110.0), pp.create_bus(net, 20.0)
pp.create_ext_grid(net, a)
pp.create_impedance(net, a, b, 0.01, 0.1, 100.0, name='Z1', gf_pu=0.001, bf_pu=0.02, gt_pu=0.0, bt_pu=0.03)
pp.create_load(net, b, 20.0, 5.0)
solve(net)
before = net.res_bus.vm_pu.copy()
import_common.shunts_of_impedances(net)
solve(net)
check('the shunt part of an impedance becomes shunts, with the same result', np.allclose(before, net.res_bus.vm_pu, atol=1e-10) and net.shunt.name.tolist() == ['Z1 shunt i', 'Z1 shunt j'], net.shunt)
client = application.app.test_client()
for kind, text in (('psse', RAW33), ('matpower', CASE), ('pandapower-json', pp.to_json(nw.case9()))):
    with contextlib.redirect_stdout(io.StringIO()):
        answer = client.post('/import-network', json={'content': text, 'format': kind})
    model = answer.get_json()['_object']
    check(f'route: {kind}', answer.status_code == 200 and model['electrisim_import_report']['counts'][0].endswith('busbars'), answer.get_data()[:200])
with contextlib.redirect_stdout(io.StringIO()):
    answers = [client.post('/import-network', json=p) for p in ({'content': 'x', 'format': 'psse'}, {'content': 'x', 'format': 'os'}, {'content': '', 'format': 'psse'})]
check('route: explains what is wrong', [x.status_code for x in answers] == [400] * 3 and 'PSS/E' in answers[0].get_json()['error'] and 'Unknown' in answers[1].get_json()['error'])
print('test_network_file_imports OK')
