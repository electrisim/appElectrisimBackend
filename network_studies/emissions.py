"""Greenhouse gas emissions of a network in a year: generation, losses, SF6 and equipment."""
from __future__ import annotations

from .common import Result, StudyError, fmt, number, text_rows


def run(ctx):
    ctx.require_network('Emissions')
    net = ctx.net
    ctx.solve()
    grid, own, green = ctx.num('grid_factor', 250.0, 0), ctx.num('gen_factor', 500.0, 0), ctx.num('green_factor', 0.0, 0)
    hours, loss_hours = ctx.num('load_hours', 5000, 1, 8760), ctx.num('loss_hours', 3000, 0, 8760)
    green_hours = ctx.num('green_hours', 1500, 0, 8760)
    given = {}
    for row in text_rows(ctx.params.get('factors'), ('name', 'factor', 'hours')):
        factor = number(row['factor'])
        if factor is None:
            continue
        hit = next(((t, int(ctx.find(t, row['name']))) for t in ('ext_grid', 'gen', 'sgen') if len(net[t]) and ctx.find(t, row['name']) is not None), None)
        if hit is None:
            raise StudyError(f"There is no source '{row['name']}'.")
        given[hit] = (factor, number(row['hours']))
    rows, energy, total = [], 0.0, 0.0
    for table, usual, full in (('gen', own, hours), ('sgen', green, green_hours)):
        for i in net[table].index[net[table].in_service.astype(bool)] if len(net[table]) else []:
            factor, own_hours = given.get((table, int(i)), (usual, None))
            p = float(net[f'res_{table}'].p_mw.at[i])
            mwh = max(p, 0) * (own_hours or full)
            rows.append({'name': ctx.name(table, i), 'mw': p, 'mwh': mwh, 'factor': factor, 't': mwh * factor / 1000, **ctx.row_ref(table, i)})
    demand = float(net.res_load.p_mw.sum()) * hours if len(net.load) else 0.0
    losses = ctx.losses_mw() * loss_hours
    produced = sum(r['mwh'] for r in rows)
    # the External Grids cover what is left over the year
    grids = [i for i in net.ext_grid.index[net.ext_grid.in_service.astype(bool)]]
    need = demand + losses - produced
    weights = [max(float(net.res_ext_grid.p_mw.at[i]), 1e-9) for i in grids]
    for i, w in zip(grids, weights):
        factor, _h = given.get(('ext_grid', int(i)), (grid, None))
        mwh = need * w / sum(weights)
        rows.append({'name': ctx.name('ext_grid', i), 'mw': float(net.res_ext_grid.p_mw.at[i]), 'mwh': mwh, 'factor': factor, 't': max(mwh, 0) * factor / 1000, **ctx.row_ref('ext_grid', i)})
    energy = sum(max(r['mwh'], 0) for r in rows)
    supply = sum(r['t'] for r in rows)
    mean = 1000 * supply / energy if energy else 0.0
    sf6 = ctx.num('sf6_kg', 0.0, 0) * ctx.num('leak_percent', 0.5, 0, 100) / 100 * ctx.num('gwp', 24300, 1) / 1000
    built, parts = 0.0, []
    for row in text_rows(ctx.params.get('equipment'), ('name', 'tonnes', 'years')):
        tonnes, years = number(row['tonnes']), number(row['years'], 40.0, 1)
        if tonnes is None:
            continue
        built += tonnes / years
        parts.append({'name': row['name'], 'tonnes': tonnes, 'years': years, 't': tonnes / years})
    from_losses = losses * mean / 1000
    total = supply + sf6 + built
    result = Result('Greenhouse Gas Emissions')
    result.verdict('info', f'The network causes {fmt(total, 0)} t CO₂e a year, {fmt(1000 * total / demand, 0) if demand else "–"} g per kWh used.', f'{fmt(from_losses, 0)} t of it come from the network losses ({fmt(losses, 0)} MWh).')
    result.tile(f'{fmt(total, 0)} t', 'CO₂e a year')
    result.tile(f'{fmt(mean, 0)} g/kWh', 'mean factor of the supply')
    result.tile(f'{fmt(from_losses + sf6 + built, 0)} t', 'from the network itself: losses, SF₆, equipment')
    price = ctx.num('price_t', 80.0, 0)
    result.tile(fmt(total * price, 0), f'cost at {price:g} per tonne')
    result.chart('Where the emissions come from', [{'name': 't CO₂e a year', 'x': ['Supply of the loads', 'Network losses', 'SF₆ leakage', 'Making the equipment'], 'y': [supply - from_losses, from_losses, sf6, built]}], '', 't CO₂e a year', kind='bar')
    result.table('Sources', [('name', 'Source'), ('mw', 'Power now (MW)', 3), ('mwh', 'Energy (MWh a year)', 0), ('factor', 'g CO₂e/kWh', 0), ('t', 't CO₂e a year', 0)], rows)
    if parts:
        result.table('Equipment', [('name', 'What'), ('tonnes', 't CO₂e when made', 1), ('years', 'Life (years)', 0), ('t', 't a year', 2)], parts)
    result.note(f'Energy: load flow of the diagram times {hours:g} full-load hours of the loads, {loss_hours:g} hours of full losses and {green_hours:g} full-load hours of the static generators.', 'Enter the emission factors of your country and supplier; the defaults are only a starting point.', 'More energy goes back to the grid than comes from it: exported energy is not credited.' if need < 0 else '')
    return result.done(total=total, losses=from_losses, sf6=sf6, equipment=built, supply=supply, mean=mean)
