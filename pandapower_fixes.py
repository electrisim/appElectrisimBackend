# -*- coding: utf-8 -*-
"""Corrections of pandapower results. Importing this module applies them to every study.

Sign of the no-load current. pandapower's converter writes the charging of a branch that comes from
MATPOWER data as a transformer with a negative ``i0_percent``, but the power flow squares the value
(up to and including pandapower 3.5.6): the 206 Mvar of charging in the IEEE 118-bus case are then
consumed instead of supplied, and bus 81 comes out at 0.983 pu. With the sign it is the published
0.997 pu, and all buses agree with the source data to 0.0001 pu.
"""
import numpy as np
import pandapower.build_branch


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
