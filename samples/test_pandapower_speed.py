# -*- coding: utf-8 -*-
"""pandapower_speed builds the same tables and solves the same load flows as pandapower, and is faster.

Every element of every network is created by both, on the same table, and the tables are compared after
each call: values, dtypes, types of the cells, column order and index.
"""
import contextlib
import io
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')

import numpy as np
import pandapower as pp
import pandas as pd
import pandapower.networks as nw

import pandapower_speed as fast
import pandapower_electrisim as pp_el  # installs the fast path


def element_calls():
    """Creates each kind of element twice or more, with and without optional values, and odd values."""
    net = pp.create_empty_network()
    b = [pp.create_bus(net, 110, name=f'b{i}', **({'zone': 'z'} if i == 2 else {})) for i in range(3)]
    b += [pp.create_bus(net, 20, min_vm_pu=0.9, max_vm_pu=1.1, geodata=(i, 1)) for i in range(4)]
    pp.create_bus(net, 0.4, index=40, in_service=False, custom_text='x', custom_flag=True, custom_number=3)
    pp.create_ext_grid(net, b[0], s_sc_max_mva=1000, rx_max=0.1)
    pp.create_ext_grid(net, b[1], vm_pu=1.02, in_service=False, controllable=True)
    for i in range(3):
        pp.create_line_from_parameters(net, b[3], b[4], 1.5, 0.1, 0.2, 10, 0.3, name=None if i else 'L',
                                       **({'max_loading_percent': 80, 'r0_ohm_per_km': 0.3, 'x0_ohm_per_km': 0.4,
                                           'c0_nf_per_km': 5} if i == 1 else {}))
        pp.create_line(net, b[3], b[5], 2, 'NAYY 4x150 SE', parallel=2, df=0.9, alpha=0.004 if i else None)
        pp.create_transformer_from_parameters(
            net, b[0], b[3], 40, 110, 20, 0.3, 12, 20, 0.1, shift_degree=150 if i else 0,
            **({'tap_side': 'hv', 'tap_neutral': 0, 'tap_max': 9, 'tap_min': -9, 'tap_step_percent': 1.25,
                'tap_pos': -2, 'tap_changer_type': 'Ratio', 'vector_group': 'Dyn', 'vk0_percent': 11.0,
                'vkr0_percent': 0.3, 'mag0_percent': 100.0, 'mag0_rx': 0.1, 'si0_hv_partial': 0.9} if i else {}))
        pp.create_transformer(net, b[1], b[4], '40 MVA 110/20 kV', tap_pos=i, max_loading_percent=100)
        pp.create_transformer3w(net, b[0], b[3], b[4], '63/25/38 MVA 110/20/10 kV')
        pp.create_load(net, b[4], 1 + i, 0.2, name='ä' if i else None, controllable=bool(i))
        pp.create_sgen(net, b[5], 1.0, sn_mva=1.1 if i else np.nan, type='wye', k=1.2, max_p_mw=2 if i else np.nan)
        pp.create_gen(net, b[2], 5, vm_pu=1.0, max_q_mvar=2.0 if i else np.nan, controllable=True if i == 2 else None)
        pp.create_shunt(net, b[4], q_mvar=0.5, step=i, max_step=3)
        pp.create_shunt_as_capacitor(net, b[4], q_mvar=0.5, loss_factor=0.01)
        pp.create_shunt(net, b[4], q_mvar=0.5, step=1.0, max_step=2.0, step_dependency_table=True,
                        id_characteristic_table=i if i else None)
        pp.create_storage(net, b[5], 0.5, 2, soc_percent=50 if i else np.nan)
        pp.create_switch(net, b[3], b[4], et='b', closed=bool(i), type='CB')
        pp.create_motor(net, b[4], 0.1, 0.9, scaling=1.0, vn_kv=20 if i else np.nan)
        pp.create_ward(net, b[4], 1, 1, 0, 0)
        pp.create_xward(net, b[4], 1, 1, 0, 0, 0.1, 0.1, 1.0, slack_weight=1 if i else 0)
        pp.create_impedance(net, b[3], b[4], 0.01, 0.02, 10, rtf_pu=0.02 if i else None)
        pp.create_asymmetric_load(net, b[4], 0.1, 0.1, 0.1)
        pp.create_asymmetric_sgen(net, b[4], 0.1, 0.1, 0.1)
        pp.create_svc(net, b[4], 1, -10, 1.0, 100)
        pp.create_tcsc(net, b[3], b[4], 1, -10, 5, 100)
        pp.create_ssc(net, b[4], 0.1, 0.5)
        pp.create_dcline(net, b[3], b[4], 1, 1, 0.1, 1, 1)
        pp.create_poly_cost(net, i, 'gen', 1.0)
        pp.create_pwl_cost(net, i, 'load', [[0, 20, 1], [20, 30, 2]])
        pp.create_measurement(net, 'v', 'bus', 1.0, 0.01, b[3 + i])
    return net


def networks():
    yield 'elements', element_calls
    for name in ('example_multivoltage', 'example_simple', 'create_cigre_network_hv', 'panda_four_load_branch'):
        yield name, getattr(nw, name)


def fixture_payloads():
    folder = os.path.join(ROOT, 'samples', 'fixtures')
    for name in sorted(os.listdir(folder)):
        if name.startswith(('study_', 'industrial', 'eig_')):
            with open(os.path.join(folder, name), encoding='utf-8') as f:
                payload = json.load(f)
            yield name, payload


def build(payload):
    net = pp.create_empty_network(f_hz=50)
    buses = pp_el.create_busbars(payload, net)
    try:
        pp_el.create_other_elements(payload, net, None, buses)
    except ValueError as e:
        # A fixture may hold a network the study refuses; the tables up to there count all the same
        print(e)
    return net


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def test_same_tables():
    assert fast.install(verify=True), 'not installed: check the versions in _supported()'
    fast.counts.update(fast=0, original=0)
    done = 0
    for name, create in networks():
        net = quiet(create)
        done += sum(len(net[t]) for t in ('bus', 'line', 'trafo', 'load', 'sgen', 'gen'))
    for name, payload in fixture_payloads():
        net = quiet(build, payload)
        assert len(net.bus) > 0, name
        done += sum(len(net[t]) for t in ('bus', 'line', 'trafo', 'load', 'sgen', 'gen'))
    share = fast.counts['fast'] / sum(fast.counts.values())
    assert share > 0.9, f'only {share:.0%} of the rows took the fast path: {fast.counts}'
    print(f'same tables for {done} elements, {share:.1%} on the fast path')


def use_pandapower():
    """pandapower's own functions again, until the next fast.install()."""
    originals = {name: fast._original[name] for name in ('_set_entries', '_set_value_if_not_nan')}
    import pandapower.create as package
    import importlib
    import pkgutil
    for m in pkgutil.iter_modules(package.__path__):
        module = importlib.import_module(f'pandapower.create.{m.name}')
        for name, function in originals.items():
            if hasattr(module, name):
                setattr(module, name, function)


def test_same_networks():
    """Whole networks: the fast path leaves some columns as they will be once an element is complete."""
    cases = [(name, create, ()) for name, create in networks()] + [(name, build, (payload,)) for name, payload in fixture_payloads()]
    for name, create, arguments in cases:
        fast.install()
        quick = quiet(create, *arguments)
        use_pandapower()
        reference = quiet(create, *arguments)
        for table, expected in reference.items():
            if isinstance(expected, pd.DataFrame):
                pd.testing.assert_frame_equal(quick[table], expected, check_exact=True, obj=f'{name}: {table}')
    fast.install()
    print(f'same networks: {len(cases)}')


def test_same_start_voltage():
    """init="auto" starts from the same voltage: pandapower's own function sees the same options."""
    from pandapower import run
    fast.install()
    original = fast._original['_init_runpp_options']

    def start(net, function, **kwargs):
        run._init_runpp_options = function
        try:
            pp.runpp(net, lightsim2grid=False, **kwargs)
        except pp.LoadflowNotConverged:
            return net._options['init_vm_pu'], net._options['init_va_degree'], np.array([])
        finally:
            run._init_runpp_options = fast._fast_init_runpp_options
        return net._options['init_vm_pu'], net._options['init_va_degree'], net.res_bus.vm_pu.to_numpy(copy=True)

    nets = [nw.case9(), nw.example_multivoltage(), nw.example_simple()]
    nets[0].gen.loc[0, 'in_service'] = False
    nets[0].gen['vm_pu'] = [1.013, 1.027]
    for net in nets:
        for kwargs in ({}, {'calculate_voltage_angles': True}, {'init': 'dc'}, {'init': 'flat'},
                       {'init_vm_pu': 1.01}):
            a, b = start(net, original, **kwargs), start(net, fast._fast_init_runpp_options, **kwargs)
            assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2], equal_nan=True), (kwargs, a[:2], b[:2])
        net.user_pf_options = {'init': 'flat'}
        a, b = start(net, original), start(net, fast._fast_init_runpp_options)
        assert a[0] == b[0] == 'flat', (a[0], b[0])
        net.user_pf_options = {}
    print('same start voltage and results')


def test_faster():
    payload = dict(fixture_payloads())['study_offshore_wind_900mw.json']
    assert fast.install()
    quiet(build, payload)

    def best(function):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            quiet(function, payload)
            times.append(time.perf_counter() - start)
        return min(times)

    quick = best(build)
    use_pandapower()
    slow = best(build)
    fast.install()
    print(f'900 MW wind farm: {slow * 1000:.0f} ms with pandapower, {quick * 1000:.0f} ms with the fast path')
    assert quick < slow, (quick, slow)


if __name__ == '__main__':
    test_same_tables()
    test_same_networks()
    test_same_start_voltage()
    test_faster()
    print('test_pandapower_speed OK')
