"""Where capacitors pay off: bank after bank goes to the bus that saves most money, as long as it pays."""
from __future__ import annotations

import pandapower as pp

from .common import Result, StudyError, fmt


def run(ctx):
    kind = ctx.text('equipment', 'capacitor')
    if kind != 'capacitor':
        from . import equipment_placement
        return equipment_placement.run(ctx, kind)
    ctx.require_network('Capacitor placement')
    net = ctx.net
    step = ctx.num('bank_kvar', 150.0, 1) / 1000.0
    max_banks = int(ctx.num('max_banks', 10, 1, 60))
    max_places = int(ctx.num('max_places', 3, 1, 20))
    price, hours = ctx.num('price_mwh', 80.0, 0), ctx.num('loss_hours', 4000.0, 0, 8760)
    cost = ctx.num('cost_per_kvar', 15.0, 0)
    fixed = ctx.num('cost_per_place', 1000.0, 0)
    years, rate = ctx.num('lifetime', 15.0, 1, 50), ctx.num('interest_percent', 5.0, 0, 30) / 100
    vmax, vmin = ctx.num('max_vm_pu', 1.05), ctx.num('min_vm_pu', 0.95)
    annuity = rate / (1 - (1 + rate) ** -years) if rate > 0 else 1 / years
    ctx.solve()
    slack = ctx.slack_buses()
    held = set(net.gen.bus[net.gen.in_service.astype(bool)]) if len(net.gen) else set()
    buses = [b for b in (ctx.buses_from('bus_ids') or ctx.supplied()) if b not in slack and b not in held and b in ctx.supplied()]
    if not buses:
        raise StudyError('There is no bus where a capacitor would help: the External Grid and the generators hold the voltage everywhere.')
    v0 = net.res_bus.vm_pu.copy()
    v_top = max(vmax, float(v0.max()))
    loss0 = ctx.losses_mw()
    units = {}

    def solve(banks):
        for b, count in banks.items():
            if b not in units:
                units[b] = pp.create_shunt(net, b, q_mvar=0.0, p_mw=0.0, name=f'__cap_{b}__')
            net.shunt.at[units[b], 'q_mvar'] = -step * count
        for b, s in units.items():
            if b not in banks:
                net.shunt.at[s, 'q_mvar'] = 0.0
        if not ctx.try_solve(init='results') and not ctx.try_solve():
            return None
        return ctx.losses_mw(), float(net.res_bus.vm_pu.max()), float(net.res_bus.vm_pu.min())

    def money(banks):
        """Net saving per year, or None when the voltage limit is broken."""
        state = solve(banks)
        if state is None or state[1] > v_top + 1e-6:
            return None
        invest = sum(count * step * 1000 * cost + fixed for count in banks.values())
        return (loss0 - state[0]) * hours * price - invest * annuity

    # shortlist: the buses where one bank saves most
    if len(buses) > 40:
        first = [(money({b: 1}) or -1e18, b) for b in buses[:400]]
        buses = [b for _, b in sorted(first, reverse=True)[:40]]
    best, best_money, history = {}, 0.0, []
    # A single bank may not carry the fixed cost of its place: look a few banks ahead at a new place.
    while sum(best.values()) < max_banks:
        options = []
        room = max_banks - sum(best.values())
        for b in buses:
            if b not in best and len(best) >= max_places:
                continue
            for extra in ((1,) if b in best else tuple(n for n in (1, 2, 4) if n <= room)):
                trial = {**best, b: best.get(b, 0) + extra}
                value = money(trial)
                if value is not None:
                    options.append((value, -extra, b, trial))
        if not options:
            break
        value, _, b, trial = max(options, key=lambda o: o[:3])
        if value <= best_money + 1e-6:
            break
        best, best_money = trial, value
        history.append((sum(best.values()), best_money))
    # move single banks and whole places while that helps
    improved = bool(best)
    rounds = 0
    while improved and rounds < 12:
        improved, rounds = False, rounds + 1
        trials = []
        for b in list(best):
            fewer = {k: v for k, v in best.items() if k != b}
            if best[b] > 1:
                trials.append({**fewer, b: best[b] - 1})
            for other in buses:
                if other == b:
                    continue
                trials.append({**fewer, other: fewer.get(other, 0) + best[b]})
                if best[b] > 1 and (other in best or len(best) < max_places):
                    trials.append({**fewer, b: best[b] - 1, other: fewer.get(other, 0) + 1})
        for trial in trials:
            value = money(trial)
            if value is not None and value > best_money + 1e-6:
                best, best_money, improved = trial, value, True
    result = Result('Capacitor Placement')
    after = solve(best)
    invest = sum(count * step * 1000 * cost + fixed for count in best.values())
    if not best:
        result.verdict('info', 'No capacitor pays for itself in this network.', f'Losses: {fmt(loss0 * 1000, 1)} kW. A bank of {fmt(step * 1000, 0)} kvar saves less than it costs at every bus.')
    else:
        result.verdict('good', f"{fmt(sum(best.values()) * step * 1000, 0)} kvar at {', '.join(ctx.name('bus', b) for b in best)} saves {fmt(best_money, 0)} a year after its cost.",
                       f'Losses fall from {fmt(loss0 * 1000, 1)} to {fmt(after[0] * 1000, 1)} kW, the investment is {fmt(invest, 0)}.')
        gross = (loss0 - after[0]) * hours * price
        result.tile(f'{fmt((loss0 - after[0]) * 1000, 1)} kW', 'lower losses')
        result.tile(fmt(gross, 0), 'saved per year on losses')
        result.tile(f'{fmt(invest / gross, 1)} years' if gross > 0 else '—', 'simple payback')
        result.tile(f'{fmt(float(v0.min()), 3)} → {fmt(after[2], 3)} p.u.', 'lowest voltage')
    rows = [{'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'banks': count, 'kvar': count * step * 1000, 'v0': float(v0.at[b]),
             'v1': float(net.res_bus.vm_pu.at[b]), 'invest': count * step * 1000 * cost + fixed, **ctx.row_ref('bus', b)} for b, count in sorted(best.items(), key=lambda kv: -kv[1])]
    if rows:
        result.table('Capacitors', [('bus', 'Bus'), ('vn', 'kV', 2), ('banks', 'Banks', 0), ('kvar', 'kvar', 0), ('v0', 'Voltage before (p.u.)', 4), ('v1', 'Voltage after (p.u.)', 4), ('invest', 'Investment', 0)], rows)
        for r in rows:
            result.overlay({'id': r['_id'], 'name': r['_name']}, f"+ {fmt(r['kvar'], 0)} kvar", 'good')
        if len(history) > 1:
            result.chart('Net saving per year as banks are added', [{'name': 'Net saving', 'x': [h[0] for h in history], 'y': [h[1] for h in history]}], 'Number of banks', 'per year')
        if after[2] < vmin:
            result.note(f'The lowest voltage is still below {vmin:g} p.u.: capacitors alone do not solve that here.')
    result.note(f'Losses valued at {price:g} per MWh for {hours:g} full-loss hours a year; investment spread over {years:g} years at {100 * rate:g} %.',
                'Fixed capacitors at the loads of the diagram. At low load they raise the voltage: check that case too, and check resonance with Harmonic Analysis.')
    return result.done(losses_kw=[loss0 * 1000, after[0] * 1000 if after else None], banks={ctx.name('bus', b): c * step * 1000 for b, c in best.items()})
