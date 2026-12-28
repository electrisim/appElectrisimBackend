"""Hosting capacity: the most generation (or load) each bus can take before a limit is met."""
from __future__ import annotations

import math

import pandapower as pp

from .common import Result, StudyError, fmt, plural

MAX_BUSES = 200
NO_LIMIT = 'no limit found up to this power'


def run(ctx):
    ctx.require_network('Hosting capacity')
    net = ctx.net
    kind = 'load' if ctx.text('kind', 'generation') == 'load' else 'generation'
    together = ctx.text('mode', 'each') == 'together'
    pf = ctx.num('power_factor', 1.0, 0.5, 1.0)
    vmin, vmax = ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1)
    change_limit = ctx.num('max_change_percent', 3.0, 0.1, 20)
    load_max = ctx.num('max_loading_percent', 100.0)
    ctx.solve()
    slack = ctx.slack_buses()
    supplied = ctx.supplied()
    buses = ctx.buses_from('bus_ids') or [b for b in supplied if b not in slack]
    buses = [b for b in buses if b in supplied and b not in slack]
    if not buses:
        raise StudyError('There is no supplied bus to study apart from the External Grid bus.')
    if len(buses) > MAX_BUSES:
        raise StudyError(f'{len(buses)} buses are too many for one run. Select up to {MAX_BUSES} buses on the diagram and start the study again.')
    v0 = net.res_bus.vm_pu.copy()
    load0 = {(t, i): value for t, i, value in ctx.branch_loadings()}
    broken0 = {b for b in supplied if not vmin <= float(v0.at[b]) <= vmax}
    over0 = {k for k, value in load0.items() if value > load_max}
    tan = math.tan(math.acos(pf))
    table = 'sgen' if kind == 'generation' else 'load'
    create = pp.create_sgen if kind == 'generation' else pp.create_load
    # Generation at a power factor below 1 absorbs reactive power, which keeps the voltage down.
    q_sign = -1.0 if kind == 'generation' else 1.0
    probes = {b: create(net, b, p_mw=0.0, name=f'__hosting_{b}__') for b in buses}

    def set_power(mw_per_bus, active):
        net[table].loc[list(probes.values()), ['p_mw', 'q_mvar']] = 0.0
        rows = [probes[b] for b in active]
        net[table].loc[rows, 'p_mw'] = mw_per_bus
        net[table].loc[rows, 'q_mvar'] = q_sign * mw_per_bus * tan

    def broken(active):
        """First limit met at the present power, or None. Limits broken before the study count only when they get worse."""
        if not ctx.try_solve(init='results') and not ctx.try_solve():
            return 'no load flow solution', None
        vm = net.res_bus.vm_pu
        hits = []
        for b in supplied:
            v, change = float(vm.at[b]), 100 * (float(vm.at[b]) - float(v0.at[b]))
            if abs(change) > change_limit:
                hits.append((abs(change) / change_limit, f'voltage change of {change_limit:g} %', ('bus', b)))
            worse = b not in broken0 or (v > vmax and change > 0.01) or (v < vmin and change < -0.01)
            if v > vmax and worse:
                hits.append(((v - 1) / max(vmax - 1, 1e-3), f'voltage above {vmax:g} p.u.', ('bus', b)))
            elif v < vmin and worse:
                hits.append(((1 - v) / max(1 - vmin, 1e-3), f'voltage below {vmin:g} p.u.', ('bus', b)))
        for t, i, value in ctx.branch_loadings():
            if value > load_max and ((t, i) not in over0 or value > load0[(t, i)] + 0.05):
                hits.append((value / load_max, f'loading of {load_max:g} %', (t, i)))
        return max(hits, key=lambda h: h[0])[1:] if hits else None

    # Next to the External Grid nothing in the diagram limits the power: stop the search there.
    ceiling = max(100.0, 20 * float((net.load.p_mw * net.load.scaling).sum()) if len(net.load) else 0.0)

    def search(active):
        top = max(1e-4, 0.001 * float(net.bus.vn_kv.at[active[0]]) ** 1.5)
        good, bad, reason = 0.0, None, None
        while top <= ceiling:
            set_power(top, active)
            reason = broken(active)
            if reason:
                bad = top
                break
            good, top = top, top * 2
        if bad is None:
            return good, (NO_LIMIT, None)
        while bad - good > 0.01 * bad:
            middle = (good + bad) / 2
            set_power(middle, active)
            hit = broken(active)
            if hit:
                bad, reason = middle, hit
            else:
                good = middle
        return good, reason

    rows = []
    if together:
        each, reason = search(buses)
        total = each * len(buses)
        rows = [{'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'mw': each, 'limit': reason[0],
                 'at': ctx.name(*reason[1]) if reason[1] else '', **ctx.row_ref('bus', b)} for b in buses]
    else:
        for b in buses:
            mw, reason = search([b])
            set_power(0.0, [b])
            ctx.try_solve()
            rows.append({'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'mw': mw, 'limit': reason[0],
                         'at': ctx.name(*reason[1]) if reason[1] else '', '_tone': 'bad' if mw <= 0 else None, **ctx.row_ref('bus', b)})
        rows.sort(key=lambda r: -r['mw'])
    result = Result('Hosting Capacity')

    def power(mw):
        return f'{fmt(mw * 1000, 0)} kW' if mw < 1 else f'{fmt(mw, 2)} MW'
    if together:
        result.verdict('info', f'The {len(buses)} buses can take {power(total)} of {kind} together, {power(each)} each.',
                       f"Limited by {reason[0]}{' at ' + ctx.name(*reason[1]) if reason[1] else ''}.")
        result.tile(power(total), f'{kind} in total')
    else:
        limited = [r for r in rows if r['limit'] != NO_LIMIT] or rows
        best, least = limited[0], limited[-1]
        result.verdict('info', f"{best['bus']} can take the most {kind}: {power(best['mw'])}. {least['bus']} takes the least: {power(least['mw'])}.",
                       'Each bus is studied on its own: the values cannot be added up.')
        result.tile(power(best['mw']), f"largest ({best['bus']})")
        result.tile(power(sorted(r['mw'] for r in limited)[len(limited) // 2]), 'median')
        result.tile(power(least['mw']), f"smallest ({least['bus']})")
        shown = limited[:40]
        result.chart(f'Hosting capacity for {kind} per bus', [{'name': 'MW', 'x': [r['bus'] for r in shown], 'y': [r['mw'] for r in shown]}], '', 'MW', kind='bar',
                     note='The 40 largest.' if len(limited) > 40 else '')
    for r in rows:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"{power(r['mw'])}")
    result.table('Capacity and what limits it', [('bus', 'Bus'), ('vn', 'kV', 2), ('mw', 'Capacity (MW)', 3), ('limit', 'Limited by'), ('at', 'at')], rows)
    if broken0 or over0:
        result.note(f"The network already breaks a limit at {plural(len(broken0), 'bus', 'buses')} and {plural(len(over0), 'branch', 'branches')}; those count only where the new {kind} makes them worse.")
    result.note(f'Limits: voltage {vmin:g} to {vmax:g} p.u., voltage change {change_limit:g} %, loading {load_max:g} %, power factor {pf:g}'
                + (' (absorbing reactive power).' if kind == 'generation' and pf < 1 else '.'),
                'Studied at the loads and generation of the diagram. For generation the case with the lowest load is usually the critical one, for load the highest.')
    return result.done()
