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
    print(f'IEEE 118 as published, {worst:.1e} pu from the source data; test_pandapower_fixes OK')


if __name__ == '__main__':
    main()
