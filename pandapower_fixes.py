# -*- coding: utf-8 -*-
"""Corrections of pandapower results. Importing this module applies them to every study.

Sign of the no-load current. pandapower's converter writes the charging of a branch that comes from
MATPOWER data as a transformer with a negative ``i0_percent``, but the power flow squares the value
(up to and including pandapower 3.5.6): the 206 Mvar of charging in the IEEE 118-bus case are then
consumed instead of supplied, and bus 81 comes out at 0.983 pu. With the sign it is the published
0.997 pu, and all buses agree with the source data to 0.0001 pu.

Voltage-dependent loads. With several loads at a busbar, pandapower (3.3.2) takes the plain average of their constant-impedance and
constant-current shares, whatever their power, and applies it to all that is connected there, generation included. A load
of 20 MW with constant power and one of 4 MW with constant impedance then behave like 24 MW with 50 % impedance.

Options of the optimal power flow. ``runopp`` takes ``trafo_model`` and ``trafo_loading`` without a word, but always calculates with
"t" and "current".

Short circuit with DC lines. ``calc_sc`` turns them into generators without short-circuit data and stops with "'DataFrame' object has
no attribute 'vn_kv'". A DC line does not feed a fault with synchronous current, so it is left out.
"""
import numpy as np
import pandapower.build_branch
import pandapower.build_bus
import pandapower.pd2ppc
import pandapower.powerflow
import pandapower.run
import pandapower.shortcircuit
import pandapower.timeseries.ts_runpp


def respect_no_load_current_sign(build_branch):
    """A negative i0_percent supplies reactive power."""
    original = build_branch._calc_y_from_dataframe
    if getattr(original, 'respects_sign', False):
        return

    def calc_y(mode, trafo_df, *args, **kwargs):
        g_pu, b_pu = original(mode, trafo_df, *args, **kwargs)
        i0 = np.asarray(build_branch.get_trafo_values(trafo_df, 'i0_percent'), dtype=float)
        return g_pu, np.where(i0 < 0, -b_pu, b_pu)

    calc_y.respects_sign = True
    build_branch._calc_y_from_dataframe = calc_y


respect_no_load_current_sign(pandapower.build_branch)


def weight_load_shares(build_bus, *users):
    """Shares of constant impedance and current at a busbar: the power of these loads over the power of the busbar."""
    original = build_bus._calc_pq_elements_and_add_on_ppc
    if getattr(original, 'weighted', False):
        return

    def calc_pq(net, ppc, sequence=None):
        original(net, ppc, sequence=sequence)
        loads = net['load']
        if not net['_options']['voltage_depend_loads'] or not len(loads):
            return
        factor = net['_is_elements']['load'].astype(float) * loads['scaling'].to_numpy(dtype=float)
        rows = net['_pd2ppc_lookups']['bus'][loads['bus'].to_numpy()]
        bus = ppc['bus']
        for power, total, targets in (('p_mw', build_bus.PD, ((build_bus.CID_P, 'const_i_p_percent'), (build_bus.CZD_P, 'const_z_p_percent'))),
                                      ('q_mvar', build_bus.QD, ((build_bus.CID_Q, 'const_i_q_percent'), (build_bus.CZD_Q, 'const_z_q_percent')))):
            dependent = {}
            for column, share in targets:
                amount = np.nan_to_num(loads[power].to_numpy(dtype=float) * factor * np.nan_to_num(loads[share].to_numpy(dtype=float)) / 100.0)
                dependent[column] = np.bincount(rows, weights=amount, minlength=len(bus))
            # generation can cancel the loads: the shares need something to be a share of
            nothing = (np.abs(bus[:, total].real) < 1e-6) & np.any([np.abs(d) > 1e-9 for d in dependent.values()], axis=0)
            bus[nothing, total] = 1e-6
            here = bus[:, total].real
            for column, amount in dependent.items():
                bus[:, column] = np.divide(amount, here, out=np.zeros(len(bus)), where=np.abs(here) > 1e-12)

    calc_pq.weighted = True
    for module in (build_bus, *users):
        module._calc_pq_elements_and_add_on_ppc = calc_pq


weight_load_shares(pandapower.build_bus, pandapower.pd2ppc, pandapower.powerflow, pandapower.timeseries.ts_runpp)


def use_transformer_options_in_opf(run):
    """trafo_model ("t", "pi") and trafo_loading ("current", "power") of runopp and rundcopp count."""
    original = run._optimal_powerflow
    if getattr(original, 'uses_options', False):
        return

    def optimal_powerflow(net, verbose, suppress_warnings, **kwargs):
        for option, allowed in (('trafo_model', ('t', 'pi')), ('trafo_loading', ('current', 'power'))):
            value = kwargs.pop(option, None)
            if value in allowed:
                net['_options'][option] = value
        return original(net, verbose, suppress_warnings, **kwargs)

    optimal_powerflow.uses_options = True
    run._optimal_powerflow = optimal_powerflow


use_transformer_options_in_opf(pandapower.run)


def leave_dc_lines_out_of_short_circuit(shortcircuit):
    original = shortcircuit.calc_sc
    if getattr(original, 'without_dc_lines', False):
        return

    def calc_sc(net, *args, **kwargs):
        lines = net['dcline']
        if not len(lines):
            return original(net, *args, **kwargs)
        net['dcline'] = lines.iloc[:0]
        try:
            return original(net, *args, **kwargs)
        finally:
            net['dcline'] = lines

    calc_sc.without_dc_lines = True
    shortcircuit.calc_sc = calc_sc


leave_dc_lines_out_of_short_circuit(pandapower.shortcircuit)
