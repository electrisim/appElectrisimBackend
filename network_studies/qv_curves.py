"""Q-V curves and modal analysis of the voltage stability of a bus.

A source without active power holds the bus at a voltage that is lowered step by step; the reactive
power it must give is the curve. Its lowest point is the reactive margin of the bus. The modal
analysis takes the smallest eigenvalues of the reduced Q-V Jacobian and shows which buses take part.
"""
from __future__ import annotations

import numpy as np
import pandapower as pp
from pandapower.pypower.dSbus_dV import dSbus_dV
from scipy.sparse import hstack, vstack as sparse_vstack
from scipy.sparse.linalg import splu

from .common import Result, StudyError, fmt
from .dcmodel import DcModel


def _curve(ctx, bus, v_top, v_low, step):
    """[(V, Q injected at the bus)] from high to low voltage, as far as the load flow solves."""
    net = ctx.net
    others = [g for g in net.gen.index if net.gen.bus.at[g] == bus and bool(net.gen.in_service.at[g])]
    if others:
        return None
    gen = pp.create_gen(net, bus, p_mw=0.0, vm_pu=1.0, name='__electrisim_qv__')
    points = []
    try:
        start = float(net.res_bus.vm_pu.at[bus])
        for direction, stop in ((step, v_top), (-step, v_low)):
            v, first = start, True
            while (v <= stop + 1e-9) if direction > 0 else (v >= stop - 1e-9):
                net.gen.at[gen, 'vm_pu'] = v
                if not ctx.try_solve(init='auto' if first else 'results', enforce_q_lims=False):
                    if not ctx.try_solve(init='flat', enforce_q_lims=False):
                        break
                first = False
                points.append((v, float(net.res_gen.q_mvar.at[gen])))
                v += direction
    finally:
        net.gen.drop(gen, inplace=True)
        if gen in net.res_gen.index:
            net.res_gen.drop(gen, inplace=True)
    return sorted(dict(points).items())


def _modes(ctx, count=3):
    """Smallest eigenvalues of J_R = J_QV - J_QT * J_PT^-1 * J_PV with the participation of each bus."""
    model = DcModel(ctx)
    internal = model.internal
    pv, pq = np.asarray(internal['pv'], int), np.asarray(internal['pq'], int)
    if not len(pq):
        return []
    # Built here from the admittance matrix: the solver keeps none when it had nothing to iterate.
    ds_dvm, ds_dva = dSbus_dV(internal['Ybus'].tocsr(), np.asarray(internal['V']).ravel())[:2]
    pvpq, n = np.r_[pv, pq], len(pv) + len(pq)
    jac = sparse_vstack([hstack([ds_dva[pvpq][:, pvpq].real, ds_dvm[pvpq][:, pq].real]), hstack([ds_dva[pq][:, pvpq].imag, ds_dvm[pq][:, pq].imag])]).tocsc()
    j_pt, j_pv, j_qt, j_qv = jac[:n, :n], jac[:n, n:], jac[n:, :n], jac[n:, n:]
    reduced = j_qv.toarray() - j_qt @ splu(j_pt.tocsc()).solve(j_pv.toarray())
    values, right = np.linalg.eig(reduced)
    left = np.linalg.inv(right)
    label = {}
    for b in ctx.supplied():
        label.setdefault(model.bus_pos(b), b)
    out = []
    for k in np.argsort(values.real)[:count]:
        share = np.real(right[:, k] * left[k, :])
        top = np.argsort(-np.abs(share))[:8]
        out.append((float(values[k].real) * model.base_mva, [(label.get(int(pq[m])), float(share[m])) for m in top]))
    return out


def run(ctx):
    ctx.require_network('Q-V curves')
    converters = ctx.fix_converters()
    net = ctx.net
    ctx.solve()
    supplied, slack = ctx.supplied(), ctx.slack_buses()
    held = {int(b) for b in net.gen.bus[net.gen.in_service.astype(bool)]} if len(net.gen) else set()
    modes = _modes(ctx)
    buses = ctx.buses_from('bus_ids')
    if not buses:
        # the buses that take part in the weakest mode are where the margin is smallest
        ranked = [b for _, members in modes for b, _ in members if b is not None]
        buses = list(dict.fromkeys(b for b in ranked if b not in held and b not in slack))[:5] or \
            [b for b in supplied if b not in slack and b not in held][:5]
    bad = [ctx.name('bus', b) for b in buses if b in slack or b in held or b not in supplied]
    buses = [b for b in buses if b not in slack and b not in held and b in supplied][:12]
    if not buses:
        raise StudyError('Choose a supplied bus without a generator or External Grid: those hold the voltage, so they have no Q-V curve.')
    v_low, v_top = ctx.num('v_low', 0.5, 0.2, 0.95), ctx.num('v_top', 1.15, 1.0, 1.4)
    step = ctx.num('step', 0.01, 0.002, 0.05)
    result = Result('Q-V Curves and Modal Analysis')
    result.note(converters)
    rows, series, unsolved = [], [], []
    for b in buses:
        ctx.solve()
        v0 = float(net.res_bus.vm_pu.at[b])
        curve = _curve(ctx, b, v_top, v_low, step)
        if not curve or len(curve) < 3:
            unsolved.append(ctx.name('bus', b))
            continue
        vs, qs = [p[0] for p in curve], [p[1] for p in curve]
        low = int(np.argmin(qs))
        at_end = low == 0
        rows.append({'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'v0': v0, 'margin': -qs[low], 'v_crit': vs[low],
                     'gap': 100 * (v0 - vs[low]), 'reached': 'no, larger than shown' if at_end else 'yes',
                     '_tone': 'bad' if qs[low] >= 0 else None, **ctx.row_ref('bus', b)})
        series.append({'name': ctx.name('bus', b), 'x': vs, 'y': qs})
        result.overlay(ctx.ref('bus', b), f"Q margin {fmt(-qs[low], 1)} MVAr", 'bad' if qs[low] >= 0 else 'info')
    if not rows:
        raise StudyError(f"The Q-V curves could not be solved for {', '.join(unsolved)}. The network is at its limit there, or a converter controls the same bus.")
    if unsolved:
        result.note('No curve could be solved for ' + ', '.join(unsolved) + '.')
    rows.sort(key=lambda r: r['margin'])
    worst = rows[0]
    result.verdict('bad' if worst['margin'] <= 0 else 'info',
                   f"{worst['bus']} has the smallest reactive margin: {fmt(worst['margin'], 1)} MVAr.",
                   f"Taking more than that out of the bus collapses its voltage, at {fmt(worst['v_crit'], 2)} p.u.")
    result.tile(f"{fmt(worst['margin'], 1)} MVAr", f"smallest margin ({worst['bus']})")
    result.tile(f"{fmt(worst['v_crit'], 2)} p.u.", 'critical voltage there')
    if modes:
        result.tile(fmt(modes[0][0], 1), 'smallest eigenvalue (MVAr per p.u.)')
    result.chart('Reactive power needed to hold the bus at a voltage', series, 'Voltage (p.u.)', 'Q injected at the bus (MVAr)',
                 note='Stable on the right of the lowest point. The depth below zero is the margin.', limits=[{'value': 0, 'label': '', 'axis': 'y'}])
    result.table('Reactive margin per bus', [('bus', 'Bus'), ('vn', 'kV', 2), ('v0', 'Voltage now (p.u.)', 3), ('margin', 'Margin (MVAr)', 1),
                                             ('v_crit', 'Critical voltage (p.u.)', 3), ('gap', 'Voltage reserve (%)', 1), ('reached', 'Lowest point reached')], rows)
    if modes:
        members = [{'mode': n + 1, 'eigenvalue': value, 'bus': ctx.name('bus', b), 'share': share, **ctx.row_ref('bus', b)}
                   for n, (value, group) in enumerate(modes) for b, share in group if b is not None]
        result.table('Weakest voltage modes and the buses in them', [('mode', 'Mode', 0), ('eigenvalue', 'Eigenvalue (MVAr/p.u.)', 1), ('bus', 'Bus'),
                                                                    ('share', 'Participation', 3)], members,
                     'A small eigenvalue: little reactive power moves the voltage a lot. Zero or negative: unstable. Support belongs at the buses with a large share.')
    if bad:
        result.note('No curve for ' + ', '.join(bad) + ': a generator or External Grid holds the voltage there, or the bus is not supplied.')
    result.note('Loads with constant power unless the diagram says otherwise; taps stay as drawn; reactive limits of the other generators are not applied while a curve is traced.')
    return result.done()
