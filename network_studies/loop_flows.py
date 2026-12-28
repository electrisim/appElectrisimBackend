"""Flow decomposition: which part of each line flow comes from trade inside an area, between areas, or in a loop.

Every area covers its own load first. What it has too much is exported, in proportion, to the areas
that have too little. Each of these exchanges is sent through the linear network model on its own;
the parts of a line add up to its flow.
"""
from __future__ import annotations

import numpy as np

from .common import Result, StudyError, fmt
from .dcmodel import DcModel


def _areas(ctx):
    """bus -> area name from the text box: one line per area, "area; bus; bus; ..."."""
    out = {}
    for raw in str(ctx.params.get('areas') or '').splitlines():
        cells = [c.strip() for c in raw.split(';') if c.strip()]
        if len(cells) < 2 or cells[0].startswith('#'):
            continue
        for ref in cells[1:]:
            b = ctx.find('bus', ref)
            if b is None:
                raise StudyError(f"Area '{cells[0]}': there is no bus '{ref}'.")
            if int(b) in out:
                raise StudyError(f"Bus '{ref}' is in two areas.")
            out[int(b)] = cells[0]
    if len(set(out.values())) < 2:
        raise StudyError('Enter at least two areas, one per line: area; bus; bus; ...')
    return out


def run(ctx):
    ctx.require_network('Loop flows')
    area_of = _areas(ctx)
    converters = ctx.fix_converters()
    net = ctx.net
    model = DcModel(ctx)
    gen, load = np.zeros(model.n_bus), np.zeros(model.n_bus)
    for t, column, into in (('gen', 'p_mw', gen), ('sgen', 'p_mw', gen), ('ext_grid', 'p_mw', gen), ('load', 'p_mw', load)):
        for i in net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else []:
            at = model.bus_pos(net[t].bus.at[i])
            if at is None:
                continue
            p = float(net[f'res_{t}'][column].at[i])
            target = into if p >= 0 else (load if into is gen else gen)
            target[at] += abs(p)
    position = {b: model.bus_pos(b) for b in area_of if model.bus_pos(b) is not None}
    areas = sorted(set(area_of.values()))
    member = {a: sorted({p for b, p in position.items() if area_of[b] == a}) for a in areas}
    outside = sorted(set(range(model.n_bus)) - set(position.values()))
    if outside and (gen[outside].sum() + load[outside].sum()) > 1e-6:
        member['other buses'] = outside
        areas.append('other buses')
    # losses: scale the generation of the linear model to the load
    gen *= load.sum() / gen.sum() if gen.sum() else 1.0
    total_g, total_l = {a: gen[member[a]].sum() for a in areas}, {a: load[member[a]].sum() for a in areas}
    exchanges = {}
    for a in areas:
        inside = min(total_g[a], total_l[a])
        if inside > 0:
            exchanges[(a, a)] = inside
    surplus = {a: max(total_g[a] - total_l[a], 0) for a in areas}
    lack = {a: max(total_l[a] - total_g[a], 0) for a in areas}
    traded = sum(surplus.values())
    for a in areas:
        for b in areas:
            if surplus[a] > 1e-9 and lack[b] > 1e-9:
                exchanges[(a, b)] = surplus[a] * lack[b] / traded
    parts = {}
    for (a, b), mw in exchanges.items():
        injection = np.zeros(model.n_bus)
        injection[member[a]] += gen[member[a]] / total_g[a] * mw
        injection[member[b]] -= load[member[b]] / total_l[b] * mw
        parts[(a, b)] = model.ptdf @ injection
    place = {p: a for a in areas for p in member[a]}
    rows = []
    for t in ('line', 'trafo'):
        for i in net[t].index:
            k = model.row(t, i)
            if k is None:
                continue
            home = {place.get(int(model.f[k])), place.get(int(model.t[k]))}
            total = sum(p[k] for p in parts.values())
            sign = 1 if total >= 0 else -1
            split = {'internal': 0.0, 'trade': 0.0, 'transit': 0.0, 'loop': 0.0}
            for (a, b), p in parts.items():
                if a == b:
                    kind = 'internal' if a in home and len(home) == 1 else 'loop'
                else:
                    kind = 'trade' if a in home or b in home else 'transit'
                split[kind] += sign * p[k]
            rows.append({'kind': ctx.BRANCH_LABEL[t], 'element': ctx.name(t, i), 'area': ' / '.join(sorted(str(h) for h in home)), 'flow': abs(total), **split, '_border': len(home) > 1, **ctx.row_ref(t, i)})
    rows.sort(key=lambda r: -abs(r['loop']))
    result = Result('Loop Flows')
    result.note(converters)
    top = rows[0]
    result.verdict('info', f"{top['element']} carries the largest loop flow: {fmt(top['loop'], 1)} of {fmt(top['flow'], 1)} MW.", 'A loop flow comes from supply inside one area that runs through another one.')
    for a in areas:
        result.tile(f'{fmt(total_g[a] - total_l[a], 1)} MW', f'net position of {a}')
    columns = [('kind', 'Type'), ('element', 'Element'), ('area', 'Area'), ('flow', 'Flow (MW)', 2), ('internal', 'Own area (MW)', 2), ('trade', 'Import and export (MW)', 2), ('transit', 'Transit (MW)', 2), ('loop', 'Loop flow (MW)', 2)]
    result.table('Where each flow comes from', columns, [{k: v for k, v in r.items() if k != '_border'} for r in rows], 'Negative: this part runs against the flow and relieves the element.')
    border = [r for r in rows if r['_border']]
    if border:
        result.table('Lines between the areas', columns[1:], [{k: v for k, v in r.items() if k != '_border'} for r in border])
    result.table('Exchanges', [('a', 'From'), ('b', 'To'), ('mw', 'MW', 2)], [{'a': a, 'b': b, 'mw': mw} for (a, b), mw in exchanges.items() if a != b])
    result.note('Linear model without losses. An area with too much generation exports to all areas that lack it, in proportion to what they lack.')
    return result.done(split={r['element']: {k: r[k] for k in ('flow', 'internal', 'trade', 'transit', 'loop')} for r in rows})
