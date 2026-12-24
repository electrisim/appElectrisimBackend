# -*- coding: utf-8 -*-
"""RegControl, CapControl and StorageController in the OpenDSS load flow, and its Daily mode.

Run with ``python samples/test_opendss_controls.py``.
"""
import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location('elements', os.path.join(HERE, 'test_opendss_elements.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import app  # noqa: E402
import opendss_day  # noqa: E402

CAPACITOR = base.element('Capacitor0', 'cp', bus='c', q_mvar='-3', vn_kv='20', step='1', max_step='1', p_mw='0', loss_factor='0')
STORAGE = base.element('Storage0', 'st', bus='c', p_mw='0', q_mvar='0', sn_mva='2', soc_percent='60', min_e_mwh='0', max_e_mwh='8',
                       scaling='1', type='')


def solve(extra, mode='Snapshot', **parameters):
    elements = {**base.network(), **extra}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        answer = app.app.test_client().post(
            '/', json={'0': {**base.OPENDSS, 'mode': mode, **parameters}, **copy.deepcopy(elements)})
    answer = json.loads(answer.get_data(as_text=True))
    assert not answer.get('error'), answer.get('error')
    return answer


def voltage(answer, bus):
    return next(b['vm_pu'] for b in answer['busbars'] if b['name'] == bus)


def day(answer, table, field, name=None):
    return [row[field] for row in answer['time_series'][table] if name in (None, row['name'])]


def main():
    plain = solve({})
    assert not plain.get('warnings'), plain['warnings']

    # ---- a tap changer moves in a snapshot (it waited for a delay that never ended), PT ratio from the voltage
    def reg(**k):
        return {'rc': base.element('RegControl', 'rc', transformer='t', winding='2', band='2', delaying='15', **k)}
    answer = solve(reg(vreg='123.6', ptratio=''))
    assert abs(voltage(answer, 'b') - 1.03) < 0.01, voltage(answer, 'b')
    assert not answer.get('warnings'), answer['warnings']
    assert 'set ControlMode=Static' in answer['opendss_commands']
    preset = solve(reg(vreg='123.6', ptratio='60'))         # the preset of older diagrams, meant for 12.47 kV
    assert abs(voltage(preset, 'b') - voltage(answer, 'b')) < 1e-6 and 'does not suit' in preset['warnings'][0], preset['warnings']
    own = solve(reg(vreg='123.6', ptratio='70'))            # a ratio of one's own is used, with a word
    assert voltage(own, 'b') < 0.95 and 'means 0.75 pu' in own['warnings'][0], own['warnings']
    assert 'no effect' in str(solve(reg(vreg='123.6', ptratio=''), controlmode='Time')['warnings']) or 'do nothing' in str(
        solve(reg(vreg='123.6', ptratio=''), controlmode='Time')['warnings'])
    lost = solve({'rc': base.element('RegControl', 'rc', transformer='T9', vreg='120')})
    assert "no transformer 'T9'" in lost['warnings'][0], lost['warnings']

    # ---- a capacitor control: without an element to watch, OpenDSS crashed the whole process
    def cap(**k):
        return {'cp': dict(CAPACITOR), 'cc': base.element('CapControl', 'cc', capacitor='cp', delay='15', **k)}
    q = voltage(solve({'cp': dict(CAPACITOR)}), 'c')
    assert q > voltage(plain, 'c') + 0.01
    on = solve(cap(type='Voltage', on_setting='118', off_setting='123', ptratio=''))        # 117.2 V without it
    assert abs(voltage(on, 'c') - q) < 1e-6 and not on.get('warnings'), on.get('warnings')
    off = solve(cap(type='Voltage', on_setting='105', off_setting='115', ptratio=''))
    assert abs(voltage(off, 'c') - voltage(plain, 'c')) < 1e-6
    kvar = solve(cap(type='kvar', on_setting='1000', off_setting='-2500'))
    assert abs(voltage(kvar, 'c') - q) < 1e-6 and 'Element=Line.l1 Terminal=1' in kvar['opendss_commands']
    near = solve(cap(type='kvar', on_setting='1000', off_setting='-1000'))                  # 3000 kvar in a band of 2000
    assert any('less than the 3000 kvar' in w for w in near['warnings']) and any('to and fro' in w for w in near['warnings']), near['warnings']

    # ---- a storage controller limits the power of the transformer at the grid
    def shave(**k):
        return {'st': dict(STORAGE), 'sc': base.element('StorageController', 'sc', element='st', **{'mode': 'PeakShave', 'kwtarget': '5000', **k})}
    grid = solve(shave())['externalgrids'][0]['p_mw']
    assert abs(grid - 5.0) < 0.12 < plain['externalgrids'][0]['p_mw'] - 5.0, grid

    off = {**shave(), 'st': dict(STORAGE, in_service='false')}      # crashed OpenDSS
    assert any('no storage' in w for w in solve(off)['warnings'])

    # ---- Daily: 24 different hours
    answer = solve({}, 'Daily')
    load = day(answer, 'loads', 'p_mw')
    assert len(load) == 24 and all(abs(p - 6 * m) < 0.01 for p, m in zip(load, opendss_day.LOAD_DAYS['household'])), load
    assert len(answer['time_series']['busbars']) == 24 * len(plain['busbars'])
    peak = opendss_day.LOAD_DAYS['household'].index(1.0)
    assert abs(day(answer, 'busbars', 'vm_pu', 'c')[peak] - voltage(plain, 'c')) < 1e-4
    for line in plain['lines']:
        assert abs(day(answer, 'lines', 'loading_percent', line['name'])[peak] - line['loading_percent']) < 0.05, line
    assert abs(day(answer, 'transformers', 'loading_percent')[peak] - plain['transformers'][0]['loading_percent']) < 0.5
    assert max(day(solve({}, 'Daily', dayLoadProfile='industry'), 'loads', 'p_mw')[8:11]) > 5.9

    answer = solve(shave(kwtarget='4000', pct_reserve='30', charge_hour='1'), 'Daily')
    grid, charge = day(answer, 'externalgrids', 'p_mw'), day(answer, 'storages', 'soc_percent')
    assert max(charge) > 95 and min(charge) >= 29.9, charge
    assert grid[17] < 4.15 and grid[18] < 4.15, grid
    taps = day(solve(reg(vreg='120', ptratio=''), 'Daily'), 'tap_changers', 'tap')
    assert len(taps) == 24 and taps[0] != 0, taps

    sun = base.element('Static Generator0', 'pv', bus='c', p_mw='4', q_mvar='0', sn_mva='4', scaling='1', type='wye', k='1.2', rx='0.1',
                       generator_type='current_source', lrc_pu='0', max_ik_ka='0', kappa='0', current_source='true')
    produced = day(solve({'pv': {**sun, 'userFriendlyName': 'PV field'}}, 'Daily'), 'sgens', 'p_mw')
    assert abs(max(produced) - 4) < 0.05 and abs(produced[0]) < 0.01, produced
    steady = day(solve({'pv': {**sun, 'userFriendlyName': 'CHP'}}, 'Daily'), 'sgens', 'p_mw')
    assert min(steady) > 3.9, steady
    assert 'load shapes' in solve({}, 'Yearly')['warnings'][0]
    assert math.isfinite(sum(produced))

    # Units out of service with an inverter control, and a circuit without solution: both crashed OpenDSS
    solve({'st': dict(STORAGE, in_service='false', inv_control_mode='VOLTVAR')}, 'Daily')
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        broken = base.network()
        broken['l1']['length_km'] = '0'
        answer = app.app.test_client().post('/', json={'0': {**base.OPENDSS, 'mode': 'M1'}, **broken})
    assert 'did not converge' in str(json.loads(answer.get_data(as_text=True)))

    # Short circuit: the controllers change nothing, and the StorageController crashed OpenDSS
    def fault(extra):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = app.app.test_client().post('/', json={'0': dict(base.SHORT_CIRCUIT), **base.network(), **copy.deepcopy(extra)})
        return {b['name']: b['ikss_ka'] for b in json.loads(result.get_data(as_text=True))['busbars']}
    controlled = {**shave(), **cap(type='Voltage'), **reg(vreg='120', ptratio='')}
    assert fault(controlled) == fault({key: controlled[key] for key in ('st', 'cp')}) != {}
    assert fault({'st': dict(STORAGE, soc_percent='0')}) == fault({'st': dict(STORAGE)})      # an empty storage did, too

    # ---- Monte Carlo: names of the diagram, the mode, how often limits are violated
    bus = {'c': dict(base.network()['c'], userFriendlyName='Feeder end')}
    statistics = solve(bus, 'M1', monteCarloNumber='60', monteCarloRandom='Uniform')['monte_carlo']
    assert statistics['mode'] == 'M1' and statistics['summary']['converged_count'] == 60, statistics['summary']
    row = next(b for b in statistics['bus_stats'] if b['name'] == 'Feeder end')
    assert row['vmin'] < row['p50'] < row['vmax'] and row['pct_below'] == row['pct_above'] == 0, row
    assert all(0 <= line['pct_overloaded'] <= 100 for line in statistics['line_stats'])
    print('test_opendss_controls OK')


if __name__ == '__main__':
    main()
