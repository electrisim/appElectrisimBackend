# -*- coding: utf-8 -*-
"""pandapower_fixes: transformer charging (a negative no-load current) supplies reactive power.

The IEEE 118-bus case has 206 Mvar of it. The published solution gives buses 68, 81 and 86 as 1.003, 0.997 and
0.987 pu; pandapower alone gives 0.997, 0.983 and 0.983. An exact model of the source data, with half the charging
as a capacitor at each end, confirms every bus.

Run with ``python samples/test_pandapower_fixes.py``.
"""
import copy
import os
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandapower as pp  # noqa: E402
import pandapower.networks as nw  # noqa: E402

import pandapower_electrisim  # noqa: E402,F401  (applies the corrections)

PUBLISHED = {68: 1.003, 81: 0.997, 86: 0.987}


def main():
    net = nw.case118()
    exact = copy.deepcopy(net)
    charging = -exact.trafo.i0_percent / 100 * exact.trafo.sn_mva
    exact.trafo['i0_percent'] = 0.0
    for i in exact.trafo.index[charging > 0]:
        for side, kv in (('hv_bus', 'vn_hv_kv'), ('lv_bus', 'vn_lv_kv')):
            pp.create_shunt(exact, exact.trafo.at[i, side], q_mvar=-charging[i] / 2, vn_kv=exact.trafo.at[i, kv])
    pp.runpp(net)
    pp.runpp(exact)
    worst = abs(net.res_bus.vm_pu - exact.res_bus.vm_pu.loc[net.bus.index]).max()
    assert worst < 1e-4, worst
    for bus, vm in PUBLISHED.items():
        assert abs(net.res_bus.vm_pu[bus - 1] - vm) < 6e-4, (bus, net.res_bus.vm_pu[bus - 1])

    # An ordinary transformer is not touched
    plain = pp.create_empty_network()
    a, b = pp.create_bus(plain, 110), pp.create_bus(plain, 20)
    pp.create_ext_grid(plain, a)
    pp.create_transformer_from_parameters(plain, a, b, 40, 110, 20, 0.5, 12, 20, 1.0)
    pp.runpp(plain)
    assert 0.39 < plain.res_trafo.q_hv_mvar[0] < 0.41, plain.res_trafo.q_hv_mvar[0]
    # Voltage-dependent loads: every load behaves as entered, whatever else is connected to the busbar
    def busbar(loads, generation=0.0, second=False):
        n = pp.create_empty_network()
        grid, bus = pp.create_bus(n, 20.0), pp.create_bus(n, 20.0)
        pp.create_ext_grid(n, grid, vm_pu=1.05)
        pp.create_line_from_parameters(n, grid, bus, 1, 0.5, 1.0, 0, 1)
        other = pp.create_bus(n, 20.0)
        pp.create_switch(n, bus, other, et='b', closed=True)            # two busbars that the load flow makes one
        for k, (p, q, current, impedance) in enumerate(loads):
            pp.create_load(n, other if second and k else bus, p, q, const_i_p_percent=current, const_i_q_percent=current, const_z_p_percent=impedance, const_z_q_percent=impedance)
        if generation:
            pp.create_sgen(n, bus, generation, 0.0)
        pp.runpp(n, tolerance_mva=1e-10, max_iteration=30)
        u = n.res_bus.vm_pu[bus]
        wanted = [sum((s[k] * (1 - (s[2] + s[3]) / 100 + s[2] / 100 * u + s[3] / 100 * u * u)) for s in loads) for k in (0, 1)]
        return -n.res_line.p_to_mw[0] - wanted[0] + generation, -n.res_line.q_to_mvar[0] - wanted[1]
    mixed = [(20, 5, 0, 0), (8, 2, 100, 0), (4, 6, 0, 100)]
    for loads, more in (([(8, 2, 0, 100)], {}), (mixed, {}), (mixed, {'generation': 11.0}), (mixed, {'second': True}), ([(10, 3, 50, 25)], {'generation': 10.0}), ([(10, 0, 0, 100), (-10, 0, 0, 0)], {})):
        missing = busbar(loads, **more)
        assert max(map(abs, missing)) < 1e-5, (loads, more, missing)

    print(f'IEEE 118 as published, {worst:.1e} pu from the source data; test_pandapower_fixes OK')


if __name__ == '__main__':
    main()
