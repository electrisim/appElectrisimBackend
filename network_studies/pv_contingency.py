"""Voltage stability margin after an outage: which line or transformer outage leaves the least room for load growth."""
from __future__ import annotations

import voltage_stability_electrisim as vs

from .common import Result, StudyError, fmt

MAX_OUTAGES = 80


def run(ctx):
    ctx.require_network('Voltage stability with outages')
    net = ctx.net
    if not len(net.load) or float((net.load.p_mw * net.load.scaling)[net.load.in_service.astype(bool)].sum()) <= 0:
        raise StudyError('There is no load to raise.')
    ctx.solve()
    supplied = len(ctx.supplied())
    grower = vs._Grower(net, 'all_loads', None, 1.0)
    base = grower.base_mw

    def tip(start_high):
        """Largest total load (MW) that solves, to 0.5 %."""
        grower.has_solution = False
        if not grower.solve(base):
            return None
        low, high = base, start_high
        while grower.solve(high):
            low, high = high, high * 1.5
            if high > 100 * base:
                return low
        while high - low > 0.005 * base:
            middle = (low + high) / 2
            grower.has_solution = False
            if grower.solve(middle):
                low = middle
            else:
                high = middle
        return low
    intact = tip(2 * base)
    grower.apply(base)
    branches = [(t, int(i)) for t in ('line', 'trafo', 'trafo3w') for i in (net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else [])]
    left_out = 0
    if len(branches) > MAX_OUTAGES:       # the loaded ones matter most
        ctx.solve()
        load = {(t, i): v for t, i, v in ctx.branch_loadings()}
        left_out = len(branches) - MAX_OUTAGES
        branches = sorted(branches, key=lambda b: -load.get(b, 0))[:MAX_OUTAGES]
    rows, cut = [], []
    for element in branches:
        with ctx.out_of_service(element):
            grower.apply(base)
            if ctx.try_solve() and len(ctx.supplied()) < supplied:
                cut.append(ctx.name(*element))
                continue
            value = tip(intact)
        rows.append({'kind': ctx.BRANCH_LABEL[element[0]], 'out': ctx.name(*element), 'tip': value, 'margin': None if value is None else 100 * (value / base - 1),
                     'lost': None if value is None else intact - value, 'state': 'no solution at the present load' if value is None else '', '_tone': 'bad' if value is None else None, **ctx.row_ref(*element)})
    grower.apply(base)
    rows.sort(key=lambda r: -1 if r['tip'] is None else r['tip'])
    result = Result('Voltage Stability Margin with Outages')
    if rows and rows[0]['tip'] is None:
        result.verdict('bad', f"With {rows[0]['out']} out the network has no solution at the present load.", f'Intact, the load can grow to {fmt(intact, 1)} MW.')
    elif rows:
        worst = rows[0]
        result.verdict('info', f"The outage of {worst['out']} limits the load to {fmt(worst['tip'], 1)} MW, {fmt(worst['margin'], 1)} % above today.", f'The intact network collapses at {fmt(intact, 1)} MW.')
        result.tile(f"{fmt(worst['tip'], 1)} MW", f"collapse with {worst['out']} out")
    else:
        result.verdict('info', 'Every outage cuts something off, so there is no margin after an outage to compare.')
    result.tile(f'{fmt(base, 1)} MW', 'load now')
    result.tile(f'{fmt(intact, 1)} MW', 'collapse, intact network')
    if rows:
        result.table('Largest total load after each outage', [('kind', 'Type'), ('out', 'Switched off'), ('tip', 'Collapse at (MW)', 1), ('margin', 'Above today (%)', 1), ('lost', 'Less than intact (MW)', 1), ('state', '')], rows)
    if cut:
        result.note('Left out, because the outage cuts buses off: ' + ', '.join(cut[:15]) + '.')
    if left_out:
        result.note(f'The {MAX_OUTAGES} most loaded elements were studied, {left_out} others were not.')
    result.note('All loads grow together at constant power factor; the External Grid supplies the growth.')
    return result.done(intact_mw=intact, limits={r['out']: r['tip'] for r in rows})
