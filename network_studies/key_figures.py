"""The figures that tell variants of a network apart: voltages, loading, losses, short-circuit currents."""
from __future__ import annotations

import copy

import pandapower.shortcircuit as sc

import pandapower_electrisim as pe

from .common import Context, Result, fmt, plural


def run(ctx):
    ctx.require_network('Comparison of variants')
    low, high, limit = ctx.num('min_vm_pu', 0.95), ctx.num('max_vm_pu', 1.05), ctx.num('max_loading_percent', 100.0)
    net = ctx.net
    figures = {'buses': int(len(net.bus)), 'lines': int(len(net.line)), 'transformers': int(len(net.trafo) + len(net.trafo3w))}
    result = Result('Key Figures')
    short = Context(copy.deepcopy(net), {}, ctx.in_data)
    if ctx.try_solve():
        vm = net.res_bus.vm_pu.dropna()
        loadings = ctx.branch_loadings()
        top = max(loadings, key=lambda b: b[2], default=None)
        figures.update(solved=True, vmin=float(vm.min()), vmin_at=ctx.name('bus', vm.idxmin()), vmax=float(vm.max()), vmax_at=ctx.name('bus', vm.idxmax()), loading=top[2] if top else None, loading_at=ctx.name(top[0], top[1]) if top else '',
                       losses=ctx.losses_mw(), grid=float(net.res_ext_grid.p_mw.sum()), violations=int(((vm < low) | (vm > high)).sum()) + sum(b[2] > limit for b in loadings), unsupplied=int(net.bus.in_service.astype(bool).sum()) - len(vm))
        result.verdict('good' if not figures['violations'] else 'bad', f"{plural(figures['violations'], 'violation')} of the limits, losses {fmt(figures['losses'], 4)} MW.")
    else:
        figures.update(solved=False)
        result.verdict('bad', 'The load flow does not converge.')
    try:
        short.fix_converters()
        short.short_circuit_defaults()
        pe.ensure_gen_short_circuit_data(short.net, ctx.in_data)
        sc.calc_sc(short.net, fault='3ph', case='max', ip=False, ith=False)
        ik = short.net.res_bus_sc.ikss_ka.dropna()
        figures.update(ik_max=float(ik.max()), ik_max_at=ctx.name('bus', ik.idxmax()), ik_min=float(ik.min()), ik_min_at=ctx.name('bus', ik.idxmin()))
    except Exception:
        result.note('Short-circuit currents: not calculated, because the External Grid or a generator has no short-circuit data.')
    return result.done(figures=figures)
