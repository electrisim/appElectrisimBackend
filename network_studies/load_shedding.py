"""Fast load shedding: which loads have to go for every source that can be lost, by priority, and what the frequency does."""
from __future__ import annotations

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows
from .frequency_response import simulate


def run(ctx):
    ctx.require_network('Load shedding')
    net = ctx.net
    ctx.solve()
    f0 = ctx.num('frequency', 50.0)
    priority, machines = {}, {}
    for row in text_rows(ctx.params.get('priorities'), ('name', 'priority')):
        i, p = ctx.find('load', row['name']), number(row['priority'])
        if i is None or p is None:
            if not priority and p is None:
                continue
            raise StudyError(f"'{row['_line']}': write load; priority (1 = goes first, 0 = never).")
        priority[int(i)] = p
    for row in text_rows(ctx.params.get('machines'), ('name', 'h', 'top')):
        i = ctx.find('gen', row['name'])
        if i is None:
            if not machines and number(row['h']) is None:
                continue
            raise StudyError(f"There is no generator '{row['name']}'.")
        machines[int(i)] = (number(row['h'], 4.0, 0.01), number(row['top']))
    sources = []
    for i in net.ext_grid.index[net.ext_grid.in_service.astype(bool)]:
        sources.append({'table': 'ext_grid', 'i': i, 'name': ctx.name('ext_grid', i), 'p': float(net.res_ext_grid.p_mw.at[i]), 'top': np.inf, 'h': np.inf})
    for i in net.gen.index[net.gen.in_service.astype(bool)] if len(net.gen) else []:
        p = float(net.res_gen.p_mw.at[i])
        h, top = machines.get(int(i), (4.0, None))
        drawn = net.gen.max_p_mw.at[i] if 'max_p_mw' in net.gen else np.nan
        rated = float(net.gen.sn_mva.at[i]) if net.gen.sn_mva.at[i] == net.gen.sn_mva.at[i] else abs(p) / 0.85
        sources.append({'table': 'gen', 'i': i, 'name': ctx.name('gen', i), 'p': p, 'top': top if top is not None else float(drawn) if drawn == drawn else max(p, 0.9 * rated), 'h': h * rated})
    green = float(net.res_sgen.p_mw.sum()) if len(net.sgen) else 0.0
    if len(sources) < 2:
        raise StudyError('With one source only there is nothing left to supply the loads when it fails.')
    loads = []
    for i in net.load.index[net.load.in_service.astype(bool)]:
        p = float(net.res_load.p_mw.at[i])
        rank = priority.get(int(i), ctx.num('usual_priority', 5.0, 0))
        if p > 0:
            loads.append({'i': i, 'name': ctx.name('load', i), 'p': p, 'rank': rank})
    demand = sum(x['p'] for x in loads)
    losses = ctx.losses_mw()
    margin = ctx.num('margin_percent', 5.0, 0, 50) / 100
    reaction = ctx.num('reaction_ms', 200.0, 1, 5000) / 1000
    floor = ctx.num('min_frequency', 0.96 * f0, 0.8 * f0, f0)
    order = sorted((x for x in loads if x['rank'] > 0), key=lambda x: (x['rank'], -x['p']))
    rows, curves = [], []
    for s in sources:
        left = [o for o in sources if o is not s]
        reserve = sum(o['top'] - o['p'] for o in left)
        # an External Grid that stays takes any missing power
        short = max(0.0, s['p'] - reserve) if np.isfinite(reserve) else 0.0
        wanted = short + (margin * demand if short > 0 else 0)
        chosen, gone = [], 0.0
        for x in order:
            if gone >= wanted - 1e-9:
                break
            chosen.append(x)
            gone += x['p']
        # leave out what turned out to be unnecessary, starting with the most important load
        for x in sorted(chosen, key=lambda x: (-x['rank'], x['p'])):
            if gone - x['p'] >= wanted - 1e-9:
                chosen.remove(x)
                gone -= x['p']
        enough = gone >= short - 1e-9
        lowest = None
        inertia = sum(o['h'] for o in left)
        if np.isfinite(inertia) and s['p'] > 0 and inertia > 0:
            units = [((o['h'] / 4.0) / (0.05 * f0), max(0.0, o['top'] - o['p']), 0.2, 0.5) for o in left]
            stage = [{'f': f0 + 1, 'delay': reaction, 'share': gone / demand, 'rocof': 0}] if gone else []
            t, f, *_rest = simulate(f0, demand, s['p'], inertia, 2.0, units, stage, {'mw': 0, 'delay': 0, 'gain': 0, 'deadband': 0.01}, 20.0)
            lowest = float(f.min())
            curves.append({'name': f"{s['name']} lost", 'x': t[::20].tolist(), 'y': f[::20].tolist()})
        state = 'nothing to shed' if short <= 0 else 'enough' if enough else 'not enough load may be shed'
        if lowest is not None and lowest < floor:
            state = 'frequency too low'
        rows.append({'name': s['name'], 'p': s['p'], 'reserve': reserve if np.isfinite(reserve) else None, 'short': short, 'shed': gone, 'loads': ', '.join(x['name'] for x in chosen) or 'none', 'lowest': lowest, 'state': state, '_tone': 'bad' if state in ('not enough load may be shed', 'frequency too low') else '', **ctx.row_ref(s['table'], s['i'])})
    bad = [r for r in rows if r['_tone']]
    result = Result('Load Shedding Table')
    active = [r for r in rows if r['shed'] > 0]
    result.verdict('bad' if bad else 'good', (f"The plan fails for the loss of {', '.join(r['name'] for r in bad[:4])}: {bad[0]['state']}.") if bad else (f"Shedding is needed for {len(active)} of {len(rows)} sources; the listed loads are enough." if active else 'No source is so large that loads have to go when it fails.'))
    result.tile(f'{fmt(demand, 2)} MW', 'load now')
    result.tile(f"{fmt(max(r['shed'] for r in rows), 2)} MW", 'most load shed at once')
    result.table('When this source is lost, switch off', [('name', 'Source lost'), ('p', 'It supplied (MW)', 2), ('reserve', 'Reserve of the others (MW)', 2), ('short', 'Missing (MW)', 2), ('loads', 'Switch off'), ('shed', 'Shed (MW)', 2), ('lowest', 'Lowest frequency (Hz)', 2), ('state', 'Result')], rows)
    if curves:
        result.chart('Frequency after each loss', curves[:8], 'Time (s)', 'Hz', limits=[{'axis': 'y', 'value': floor, 'label': 'lowest allowed'}])
    result.table('Order of the loads', [('name', 'Load'), ('rank', 'Priority', 0), ('p', 'MW', 3)], [{'name': x['name'], 'rank': x['rank'], 'p': x['p'], **ctx.row_ref('load', x['i'])} for x in sorted(loads, key=lambda x: (x['rank'] <= 0, x['rank'], -x['p']))])
    result.note(f'The table holds for the operating point of the diagram ({fmt(losses, 3)} MW losses, {fmt(green, 2)} MW from static generators, which are taken to stay). Make a new one for every other operating point.', f'{fmt(100 * margin, 0)} % of the load is shed on top as a margin. The system acts {fmt(1000 * reaction, 0)} ms after the loss.', 'Generators without data: inertia H = 4 s, droop 5 %.')
    return result.done(plan={r['name']: [r['short'], r['shed']] for r in rows}, lowest={r['name']: r['lowest'] for r in rows})
