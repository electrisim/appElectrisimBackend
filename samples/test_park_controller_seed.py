# -*- coding: utf-8 -*-
"""Park Controller with a Q(P) characteristic, and with its target at a busbar behind a cable.

The controller reads the active power from a load flow without controllers. Where that load flow had no solution (often with STATCOMs), the
set point silently became 0 Mvar. And its target at a busbar was cut to what the machines can give, without the cable in between.
"""
import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandapower as pp
import pandapower_electrisim as el

FAILED = []


def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + (f'   {detail}' if detail else ''))
    if not ok:
        FAILED.append(name)


def network(q_limit=30.0):
    net = pp.create_empty_network()
    grid, sea, park = (pp.create_bus(net, kv, name=name) for kv, name in ((220, 'grid'), (220, 'sea'), (33, 'park')))
    pp.create_ext_grid(net, grid, 1.0, s_sc_max_mva=5000, rx_max=0.1)
    pp.create_line_from_parameters(net, grid, sea, 40, 0.03, 0.12, 180, 1.0, name='cable')
    pp.create_transformer_from_parameters(net, sea, park, 250, 220, 33, 0.3, 12, 100, 0.05, name='trafo')
    for i in range(2):
        pp.create_sgen(net, park, 90, 0, sn_mva=100, name=f'wt{i + 1}', min_q_mvar=-q_limit, max_q_mvar=q_limit)
    return net


def solve(net, **park):
    data = {'0': {'typ': 'ParkController', 'name': 'park', 'enabled': 'true', 'control_mode': 'Reactive Power Control', 'control_q_at': 'sea', 'distribution_method': 'According to Rated Power',
                  'use_q_capability': 'true', 'machines_json': json.dumps([{'id': '', 'name': f'wt{i + 1}', 'connected': True, 'q_percent': 50} for i in range(2)]), **park}}
    with contextlib.redirect_stdout(io.StringIO()):
        n = el._electrisim_attach_park_controllers(net, data)
        pp.runpp(net, run_control=True)
    assert n == 1
    return -float(net.res_trafo.q_hv_mvar.sum()), float(net.res_sgen.q_mvar.sum())


curve = json.dumps([{'p_mw': 0, 'q_mvar': 10}, {'p_mw': 200, 'q_mvar': -30}])
q, _ = solve(network(), q_control_type='Q(P)', qp_characteristic_json=curve)
want = -26.0
check('Q(P): the busbar follows the characteristic', abs(q - want) < 0.3, f'{q:.2f} Mvar')

# the load flow without controllers fails: its solution on a copy gives the same set point
original, calls = el.electrisim_runpp, []


def first_fails(net, **kwargs):
    calls.append(1)
    if len(calls) == 1:
        for table in ('res_bus', 'res_line', 'res_trafo'):
            net[table] = net[table].iloc[0:0]
        raise pp.LoadflowNotConverged('no solution')
    return original(net, **kwargs)


el.electrisim_runpp = first_fails
q2, _ = solve(network(), q_control_type='Q(P)', qp_characteristic_json=curve)
check('Q(P): also when the first load flow has no solution', abs(q2 - q) < 0.05 and len(calls) > 1, f'{q2:.2f} Mvar')


def always_fails(net, **kwargs):
    raise pp.LoadflowNotConverged('no solution')


el.electrisim_runpp = always_fails
q3, _ = solve(network(), q_control_type='Q(P)', qp_characteristic_json=curve)
check('Q(P): without any solution the power of the machines counts', abs(q3 - want) < 0.5, f'{q3:.2f} Mvar')
el.electrisim_runpp = original

# at 20 Mvar per machine the transformer (about 20 Mvar) lies between the machines and the target
_, machines = solve(network(), q_control_type='Const. Q', q_set_mvar=-70)
q4, machines = solve(network(), q_control_type='Const. Q', q_set_mvar=-70)
check('target at a busbar is not cut to the range of the machines', abs(q4 + 70) < 0.05 and -60 <= machines < -40, f'{q4:.2f} Mvar at the busbar, {machines:.1f} Mvar from the machines')
q5, machines = solve(network(), q_control_type='Const. Q', q_set_mvar=80)
check('the machines stay inside their limits', abs(machines - 60) < 0.5 and q5 < 60, f'{q5:.2f} Mvar at the busbar, {machines:.1f} Mvar from the machines')

print(f'\n{len(FAILED)} failed')
sys.exit(1 if FAILED else 0)
