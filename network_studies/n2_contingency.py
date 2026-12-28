"""N-2 contingency analysis: every pair of lines, transformers and generators out at the same time.

All pairs are screened with the linear model (LODF for double outages); the worst are then solved
with an AC load flow, which decides the result.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .common import Result, StudyError, plural
from .dcmodel import DcModel


def _rating_mva(net, table, i):
    if table == 'line':
        line = net.line.loc[i]
        return math.sqrt(3) * net.bus.vn_kv.at[line.from_bus] * line.max_i_ka * line.df * line.parallel
    if table == 'trafo3w':
        return float(net.trafo3w.sn_hv_mva.at[i])
    trafo = net.trafo.loc[i]
    return trafo.sn_mva * trafo.parallel * (trafo.df if 'df' in trafo else 1.0)


def check_state(ctx, vmin, vmax, load_max, base_dead):
    """Violations after a solved load flow: worst loading, worst voltage and the load that lost its supply."""
    net = ctx.net
    out = {'loading': 0.0, 'loaded': None, 'vmin': 9.0, 'vmin_bus': None, 'vmax': 0.0, 'vmax_bus': None, 'lost_mw': 0.0, 'dead': 0}
    for table, i, loading in ctx.branch_loadings():
        if loading > out['loading']:
            out['loading'], out['loaded'] = loading, (table, i)
    vm = net.res_bus.vm_pu
    for b in net.bus.index[net.bus.in_service.astype(bool)]:
        v = vm.at[b]
        if math.isnan(v):
            if b not in base_dead:
                out['dead'] += 1
            continue
        if v < out['vmin']:
            out['vmin'], out['vmin_bus'] = float(v), int(b)
        if v > out['vmax']:
            out['vmax'], out['vmax_bus'] = float(v), int(b)
    if out['dead'] and len(net.load):
        cut = net.load.bus.isin([b for b in net.bus.index if math.isnan(vm.at[b]) and b not in base_dead])
        rows = net.load[cut & net.load.in_service.astype(bool)]
        out['lost_mw'] = float((rows.p_mw * rows.scaling).sum())
    out['overload'] = out['loading'] > load_max
    out['undervoltage'] = out['vmin'] < vmin
    out['overvoltage'] = out['vmax'] > vmax
    return out


def run(ctx):
    ctx.require_network('N-2 contingency analysis')
    converters = ctx.fix_converters()
    net = ctx.net
    check_voltage, check_loading = ctx.flag('voltage_limits', True), ctx.flag('thermal_limits', True)
    vmin, vmax = (ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1)) if check_voltage else (0.0, math.inf)
    load_max = ctx.num('max_loading_percent', 100.0) if check_loading else math.inf
    limit = int(ctx.num('max_ac', 200, 10, 600))
    kinds = {'line': ('line',), 'transformer': ('trafo', 'trafo3w'), 'generator': ('gen',)}.get(ctx.text('element_type', 'all'), ('line', 'trafo', 'trafo3w', 'gen'))
    model = DcModel(ctx)
    base_dead = {int(b) for b in net.bus.index if math.isnan(net.res_bus.vm_pu.at[b])}
    monitored = [(t, int(i), model.row(t, i), _rating_mva(net, t, i)) for t in ('line', 'trafo', 'trafo3w') for i in net[t].index
                 if model.row(t, i) is not None]
    # (table, index, rows of the linear model that go off, generation that goes off). Two windings of a
    # three-winding transformer are enough: the third then hangs on an empty star point.
    outages = []
    for t, i, k, _ in monitored:
        if t in kinds:
            outages.append((t, i, (k,) if t != 'trafo3w' else tuple(r for r in (k, model.row(t, i, 1)) if r is not None), ()))
    if 'gen' in kinds and len(net.gen):
        slack = ctx.slack_buses()
        for i in net.gen.index[net.gen.in_service.astype(bool)]:
            at = model.bus_pos(net.gen.bus.at[i])
            if at is not None and int(net.gen.bus.at[i]) not in slack:
                outages.append(('gen', int(i), (), ((at, float(net.res_gen.p_mw.at[i])),)))
    if len(outages) < 2:
        raise StudyError('Outages of two elements need at least two of the chosen type in service.')
    if len(outages) > 250:
        raise StudyError(f'{len(outages)} elements give more than 31,000 pairs. Choose lines, transformers or generators only.')
    rows_of = np.array([k for _, _, k, _ in monitored])
    rating = np.array([max(r, 1e-6) for *_, r in monitored])
    # reactive power and voltage: the AC loading of today scaled by the change of active power
    ac_loading = np.array([float(net[f'res_{t}'].loading_percent.at[i]) for t, i, *_ in monitored])
    base_flow = np.abs(model.flow[rows_of])

    # Single outages first. A branch that cuts something off on its own does so in every pair: it is
    # an N-1 finding, so it is named in the notes and its pairs are left out.
    single = {}
    for t, i, *_x in outages:
        with ctx.out_of_service((t, i)):
            single[(t, i)] = check_state(ctx, vmin, vmax, load_max, base_dead) if ctx.try_solve() else None
    alone_dead = [e for e, state in single.items() if state is None or state['dead']]
    candidates = [o for o in outages if o[:2] not in alone_dead]

    pairs = []
    for (t1, i1, k1, g1), (t2, i2, k2, g2) in itertools.combinations(candidates, 2):
        flow = model.flows_after(k1 + k2, g1 + g2)
        if flow is None:
            pairs.append((math.inf, (t1, i1), (t2, i2)))
            continue
        estimate = ac_loading + 100.0 * (np.abs(flow[rows_of]) - base_flow) / rating
        for n, (t, i, *_x) in enumerate(monitored):
            if (t, i) in ((t1, i1), (t2, i2)):
                estimate[n] = 0.0
        pairs.append((float(estimate.max()), (t1, i1), (t2, i2)))
    # Pairs that split the network come first, then the highest estimated loading.
    pairs.sort(key=lambda p: -p[0])
    chosen = pairs[:limit]

    cases = []
    for estimate, a, b in chosen:
        with ctx.out_of_service(a, b):
            state = check_state(ctx, vmin, vmax, load_max, base_dead) if ctx.try_solve() else None
        names = f'{ctx.name(*a)} + {ctx.name(*b)}'
        case = {'pair': names, **ctx.row_ref(*a)}
        if state is None:
            cases.append({**case, 'outcome': 'No solution (collapse)', 'score': 1e6, '_tone': 'bad'})
            continue
        problems = []
        if state['dead']:
            problems.append(f"{plural(state['dead'], 'bus', 'buses')} without supply")
        if state['overload']:
            problems.append('overload')
        if state['undervoltage']:
            problems.append('low voltage')
        if state['overvoltage']:
            problems.append('high voltage')
        cases.append({**case, 'outcome': ', '.join(problems) or 'within limits', 'loading': state['loading'],
                      'loaded': ctx.name(*state['loaded']) if state['loaded'] else '',
                      'vmin': state['vmin'], 'vmin_bus': ctx.name('bus', state['vmin_bus']) if state['vmin_bus'] is not None else '',
                      'lost_mw': state['lost_mw'],
                      'score': state['lost_mw'] * 10 + (max(0, state['loading'] - load_max) if check_loading else 0) + 1000 * max(0, vmin - state['vmin']),
                      '_tone': 'bad' if problems else 'good'})
    cases.sort(key=lambda c: -c['score'])
    bad = [c for c in cases if c['_tone'] == 'bad']
    result = Result('N-2 Contingency Analysis')
    result.note(converters)
    if not pairs:
        result.verdict('bad', 'Every single outage already cuts something off, so there is no N-1 security to build on.')
        result.note('Elements: ' + ', '.join(ctx.name(*e) for e in alone_dead[:20]) + '.')
        return result.done()
    left = len(pairs) - len(chosen)
    unchecked = [p for p in pairs[limit:] if p[0] > load_max]
    if bad:
        result.verdict('bad', f"{len(bad)} of {len(chosen)} pairs checked break a limit or cut off load.", f"Worst: {bad[0]['pair']} ({bad[0]['outcome']}).")
    else:
        result.verdict('good', f'All {len(chosen)} pairs checked stay within the limits.')
    result.tile(f'{len(pairs):,}', 'pairs screened')
    result.tile(len(chosen), 'pairs solved with an AC load flow')
    result.tile(sum(1 for c in bad if c.get('lost_mw')), 'pairs that cut off load')
    result.tile(sum(1 for c in cases if c['outcome'].startswith('No solution')), 'pairs without a solution')
    result.table('Pairs, worst first', [('pair', 'Switched off together'), ('outcome', 'Outcome'), ('lost_mw', 'Load lost (MW)', 2),
                                        ('loading', 'Highest loading (%)', 1), ('loaded', 'at'), ('vmin', 'Lowest voltage (p.u.)', 3),
                                        ('vmin_bus', 'at')], [{k: v for k, v in c.items() if k != 'score'} for c in cases])
    if alone_dead:
        names = [ctx.name(*e) for e in alone_dead]
        result.note('Left out of the pairs, because each of these cuts something off (or has no load flow solution) on its own: ' + ', '.join(names[:15]) + (' and more' if len(names) > 15 else '') + '.')
    alone = [ctx.name(*e) for e, s in single.items() if s and not s['dead'] and (s['overload'] or s['undervoltage'] or s['overvoltage'])]
    if alone:
        result.note('These single outages already break a limit: ' + ', '.join(alone[:15]) + (' and more' if len(alone) > 15 else '') + '.')
    if left > 0:
        result.note(f'{left:,} pairs were screened with the linear model only' + (
            f', and {len(unchecked)} of them look overloaded there. Raise the number of AC load flows to check them.' if unchecked
            else ' and none of them looks overloaded there.'))
    limits = ([f'voltage {vmin:g} to {vmax:g} p.u.'] if check_voltage else []) + ([f'loading {load_max:g} %'] if check_loading else [])
    result.note(f"Limits: {', '.join(limits) or 'none checked, only lost supply counts'}. No operator action, tap change or load transfer between the two outages.")
    return result.done()
