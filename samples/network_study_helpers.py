"""Shared by the network study tests: run a study on a pandapower network or through the endpoint."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandapower as pp  # noqa: E402

import network_studies  # noqa: E402

NAMED = ('bus', 'line', 'trafo', 'trafo3w', 'load', 'gen', 'sgen', 'ext_grid', 'asymmetric_load')


def study(key, net=None, **params):
    """Result dict; elements are called bus0, line3, ... after their index."""
    if net is not None:
        net = copy.deepcopy(net)
        for table in NAMED:
            if len(net[table]):
                net[table]['name'] = [f'{table}{i}' for i in net[table].index]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return json.loads(network_studies.run_study(key, net, params))


def ok(result):
    assert not result.get('error'), result.get('error')
    return result


def rows(result, title):
    return next(t['rows'] for t in result['tables'] if t['title'].startswith(title))


def line(net, a, b, km, **data):
    return pp.create_line_from_parameters(net, a, b, km, **{**dict(r_ohm_per_km=0.06, x_ohm_per_km=0.4, c_nf_per_km=0, max_i_ka=0.6, type='ol', r0_ohm_per_km=0.2,
                                                                   x0_ohm_per_km=1.2, c0_nf_per_km=0, endtemp_degree=80), **data})


def grid(net, bus, **data):
    return pp.create_ext_grid(net, bus, **{**dict(s_sc_max_mva=3000, s_sc_min_mva=2000, rx_max=0.1, rx_min=0.1, x0x_max=1.0, r0x0_max=0.1), **data})


def run_all(namespace):
    for name, test in list(namespace.items()):
        if name.startswith('test_') and callable(test):
            test()
            print(f'{name}: ok')
