# -*- coding: utf-8 -*-
"""Compiles the solvers before a worker takes its first request.

pandapower's Newton-Raphson and short-circuit code is compiled by numba when it is first called, in every
process anew. The first study after a deploy or a worker restart therefore took three to four seconds longer
than the ones after it. ``run()`` solves a small network of every branch type once; gunicorn.conf.py calls it
when a worker starts. A failure is only logged: the solvers then compile on the first request, as before.
"""
import contextlib
import io
import time


def _network(pp):
    net = pp.create_empty_network()
    hv, mv, lv, end = (pp.create_bus(net, kv) for kv in (110, 20, 10, 20))
    pp.create_ext_grid(net, hv, s_sc_max_mva=1000, rx_max=0.1, s_sc_min_mva=800, rx_min=0.1,
                       x0x_max=1.0, r0x0_max=0.1, x0x_min=1.0, r0x0_min=0.1)
    pp.create_transformer3w(net, hv, mv, lv, '63/25/38 MVA 110/20/10 kV')
    pp.create_line_from_parameters(net, mv, end, 5, 0.2, 0.3, 200, 0.3, r0_ohm_per_km=0.8, x0_ohm_per_km=1.2,
                                   c0_nf_per_km=100, endtemp_degree=80)
    pp.create_load(net, end, 3, 1)
    pp.create_load(net, lv, 2, 0.5)
    pp.create_gen(net, end, 1, vm_pu=1.0, min_q_mvar=-0.5, max_q_mvar=0.5, vn_kv=20, xdss_pu=0.2, rdss_ohm=0.1,
                  cos_phi=0.8, sn_mva=2)
    return net


def run():
    """Returns the seconds it took, or None when it failed."""
    start = time.perf_counter()
    try:
        import pandapower as pp
        import pandapower.shortcircuit as sc
        import pandapower_electrisim  # noqa: F401  its patches of pandapower belong to what is compiled

        with contextlib.redirect_stdout(io.StringIO()):
            net = _network(pp)
            # Plain networks are solved by lightsim2grid, all others (shunt controllers, wards, STATCOMs) by
            # pandapower's own Newton-Raphson, whose Jacobian has one version with generators and one without
            pp.runpp(net, calculate_voltage_angles=True)
            pp.runpp(net, lightsim2grid=False, calculate_voltage_angles=True)
            pp.runpp(net, lightsim2grid=False, enforce_q_lims=True, init='dc')
            net.gen.drop(net.gen.index, inplace=True)
            pp.runpp(net, lightsim2grid=False, calculate_voltage_angles=True)
            for case in ('max', 'min'):
                sc.calc_sc(net, case=case, fault='3ph', ip=True, ith=True, branch_results=True)
    except Exception as e:
        print(f'warm-up skipped: {type(e).__name__}: {e}')
        return None
    return time.perf_counter() - start
