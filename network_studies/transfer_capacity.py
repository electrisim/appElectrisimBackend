"""Transfer capacity between two areas: how many more MW can go from one group of buses to another.

Generation is added at the exporting buses and load at the importing ones (or generation reduced),
until a limit is met in the intact network or after one outage. AC load flow throughout.
"""
from __future__ import annotations

import pandapower as pp

from .common import Result, StudyError, fmt
from .n2_contingency import _rating_mva, check_state


def run(ctx):
    ctx.require_network('Transfer capacity')
    net = ctx.net
    source, sink = ctx.buses_from('source_ids'), ctx.buses_from('sink_ids')
    if not source or not sink:
        raise StudyError('Enter at least one exporting and one importing bus.')
    if set(source) & set(sink):
        raise StudyError('A bus cannot be in both areas: ' + ', '.join(ctx.name('bus', b) for b in set(source) & set(sink)) + '.')
    vmin, vmax = ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1)
    load_max = ctx.num('max_loading_percent', 100.0)
    with_outages = ctx.flag('n1', True)
    ctx.solve()
    supplied = set(ctx.supplied())
    dark = [ctx.name('bus', b) for b in source + sink if b not in supplied]
    if dark:
        raise StudyError('These buses are not supplied: ' + ', '.join(dark) + '.')
    base_dead = {int(b) for b in net.bus.index if b not in supplied}
    base = check_state(ctx, vmin, vmax, load_max, base_dead)
    branches = [(t, int(i)) for t in ('line', 'trafo', 'trafo3w') for i in (net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else [])]

    def _binding(state, outage):
        where = f"with {ctx.name(*outage)} out" if outage else 'in the intact network'
        if state is None:
            return f'no load flow solution {where}'
        if state['overload']:
            return f"{ctx.name(*state['loaded'])} at {fmt(state['loading'], 1)} % {where}"
        if state['undervoltage']:
            return f"{ctx.name('bus', state['vmin_bus'])} at {fmt(state['vmin'], 3)} p.u. {where}"
        return f"{ctx.name('bus', state['vmax_bus'])} at {fmt(state['vmax'], 3)} p.u. {where}"

    # An outage that breaks a limit without any transfer says nothing about the transfer: left out and named.
    outages, ignored, islanding = [], [], []
    if with_outages:
        for element in branches:
            with ctx.out_of_service(element):
                state = check_state(ctx, vmin, vmax, load_max, base_dead) if ctx.try_solve() else None
            if state is None or state['overload'] or state['undervoltage'] or state['overvoltage']:
                ignored.append(ctx.name(*element))
            elif state['dead']:
                islanding.append(ctx.name(*element))
            else:
                outages.append(element)
    if base['overload'] or base['undervoltage'] or base['overvoltage']:
        raise StudyError('The network breaks a limit before any power is transferred: ' + _binding(base, None) + '.')

    up = [pp.create_sgen(net, b, p_mw=0.0, name=f'__transfer_{b}__') for b in source]
    down = [pp.create_load(net, b, p_mw=0.0, name=f'__transfer_{b}__') for b in sink]

    def check(mw, cases):
        net.sgen.loc[up, 'p_mw'] = mw / len(up)
        net.load.loc[down, 'p_mw'] = mw / len(down)
        for outage in cases:
            with ctx.out_of_service(*([outage] if outage else [])):
                state = check_state(ctx, vmin, vmax, load_max, base_dead) if ctx.try_solve() else None
            if state is None or state['overload'] or state['undervoltage'] or state['overvoltage']:
                return outage, state
        return None

    # No more can leave the exporting buses than their branches carry, whatever the load of the diagram is.
    def outlet(group):
        total = 0.0
        for t, i in branches:
            if t == 'trafo3w':
                ends, rating = {int(net[t].at[i, c]) for c in ('hv_bus', 'mv_bus', 'lv_bus')}, float(net[t].sn_hv_mva.at[i])
            else:
                ends, rating = {int(net[t].at[i, c]) for c in (('from_bus', 'to_bus') if t == 'line' else ('hv_bus', 'lv_bus'))}, _rating_mva(net, t, i)
            total += rating * load_max / 100 if ends & set(group) else 0.0
        return total
    base_load = float((net.load.p_mw * net.load.scaling).sum()) if len(net.load) else 0.0
    top = ctx.num('max_transfer_mw') or min(1e5, max(10.0, 1.2 * min(outlet(source), outlet(sink)) + base_load))

    def search(cases):
        good, bad, reason = 0.0, None, None
        step = top / 32
        while bad is None:
            trial = min(good + step, top)
            hit = check(trial, cases)
            if hit is None:
                good = trial
                step *= 2
                if good >= top:
                    return good, None
            else:
                bad, reason = trial, hit
                cases = [hit[0]] + [c for c in cases if c != hit[0]]
        while bad - good > max(0.002 * bad, 0.01):
            middle = (good + bad) / 2
            hit = check(middle, cases)
            if hit is None:
                good = middle
            else:
                bad, reason = middle, hit
                cases = [hit[0]] + [c for c in cases if c != hit[0]]
        return good, reason

    n0, why0 = search([None])
    n1, why1 = search([None] + outages) if with_outages else (n0, why0)
    result = Result('Transfer Capacity')
    a, b = (', '.join(ctx.name('bus', x) for x in group[:4]) + (' …' if len(group) > 4 else '') for group in (source, sink))
    reason = 'the largest transfer searched' if why1 is None else _binding(why1[1], why1[0])
    result.verdict('info', f'{fmt(n1, 1)} MW more can go from {a} to {b}.', f'Limited by {reason}.')
    result.tile(f'{fmt(n1, 1)} MW', 'with one element out (N-1)' if with_outages else 'intact network')
    if with_outages:
        result.tile(f'{fmt(n0, 1)} MW', 'intact network (N-0)')
        margin = ctx.num('margin_percent', 5.0, 0, 50)
        result.tile(f'{fmt(n1 * (1 - margin / 100), 1)} MW', f'after a reliability margin of {margin:g} %')
    rows = [{'case': 'Intact network (N-0)', 'mw': n0, 'limit': 'search limit' if why0 is None else _binding(why0[1], why0[0])}]
    # the transfer each outage allows on its own, for the ones that bind first
    if with_outages:
        ranked = []
        check(n1, [None])
        for outage in outages:
            with ctx.out_of_service(outage):
                state = check_state(ctx, vmin, vmax, load_max, base_dead) if ctx.try_solve() else None
            ranked.append((-(state['loading'] if state else 999.0), outage))
        for _, outage in sorted(ranked, key=lambda r: r[0])[:10]:
            mw, why = search([outage])
            rows.append({'case': f'{ctx.name(*outage)} out', 'mw': mw, 'limit': 'search limit' if why is None else _binding(why[1], why[0]), **ctx.row_ref(*outage)})
        rows.sort(key=lambda r: r['mw'])
    result.table('Transfer each case allows', [('case', 'Case'), ('mw', 'Extra transfer (MW)', 1), ('limit', 'Limited by')], rows,
                 'The ten outages with the highest loading at the limit.' if with_outages else '')
    if ignored:
        result.note('Left out, because these outages break a limit without any extra transfer: ' + ', '.join(ignored[:15]) + '.')
    if islanding:
        result.note('Left out, because these outages cut buses off: ' + ', '.join(islanding[:15]) + '.')
    result.note('The extra power is generated at the exporting buses at unity power factor in equal shares and consumed at the importing buses in equal shares. '
                'The External Grid only covers the change of losses.',
                f'Limits: voltage {vmin:g} to {vmax:g} p.u., loading {load_max:g} %. Dynamic stability is not checked.')
    return result.done()
