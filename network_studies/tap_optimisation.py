"""Tap positions of transformers that keep the voltage in its band at high and at low load.

One fixed tap per transformer has to suit both cases. Coordinate search: each transformer in turn
tries its neighbouring taps, until nothing improves.
"""
from __future__ import annotations

import math

from .common import Result, StudyError, fmt, plural


def run(ctx):
    ctx.require_network('Tap optimisation')
    net = ctx.net
    vmin, vmax = ctx.num('min_vm_pu', 0.95), ctx.num('max_vm_pu', 1.05)
    target = ctx.num('target_pu', 1.0, 0.8, 1.2)
    cases = [('High load', ctx.num('high_load', 100.0, 0) / 100, ctx.num('high_gen', 0.0, 0) / 100),
             ('Low load', ctx.num('low_load', 25.0, 0) / 100, ctx.num('low_gen', 100.0, 0) / 100)]
    losses_first = ctx.text('goal', 'voltage') == 'losses'
    taps = []
    for i in net.trafo.index[net.trafo.in_service.astype(bool)] if len(net.trafo) else []:
        row = net.trafo.loc[i]
        low, high, step = float(row.tap_min), float(row.tap_max), float(row.tap_step_percent)
        if math.isfinite(low) and math.isfinite(high) and high > low and math.isfinite(step) and step > 0:
            if not math.isfinite(float(row.tap_pos)):
                neutral = float(row.tap_neutral)
                net.trafo.at[i, 'tap_pos'] = neutral if math.isfinite(neutral) else round((low + high) / 2)
            taps.append(int(i))
    if not taps:
        raise StudyError('No two-winding transformer has a tap range. Open the transformer and enter Tap Min, Tap Max and Tap Step Percent.')
    selected = [ctx.find('trafo', ref) for ref in (ctx.params.get('trafo_ids') or [])]
    taps = [i for i in taps if not selected or i in selected]
    ctx.solve()
    slack = ctx.slack_buses()
    voltage_kv = ctx.num('max_kv', None)
    buses = [b for b in ctx.supplied() if b not in slack and (voltage_kv is None or net.bus.vn_kv.at[b] <= voltage_kv)]
    if not buses:
        raise StudyError('No bus is left to check at this voltage level.')
    base = {t: net[t].scaling.copy() for t in ('load', 'sgen', 'asymmetric_load', 'asymmetric_sgen') if len(net[t])}

    def evaluate():
        """(penalty, [per case: min V, max V, losses, voltages])."""
        penalty, out = 0.0, []
        for name, load, gen in cases:
            for t, scaling in base.items():
                net[t]['scaling'] = scaling * (gen if 'sgen' in t else load)
            if not ctx.try_solve(init='results') and not ctx.try_solve():
                return math.inf, None
            vm = net.res_bus.vm_pu.loc[buses].astype(float)
            loss = ctx.losses_mw()
            outside = float((vmin - vm).clip(lower=0).sum() + (vm - vmax).clip(lower=0).sum())
            penalty += 1000 * outside + (loss / scale if losses_first else float(((vm - target) ** 2).mean()) * 1000)
            out.append({'vmin': float(vm.min()), 'vmax': float(vm.max()), 'loss': loss, 'vm': vm, 'outside': int(((vm < vmin) | (vm > vmax)).sum())})
        return penalty, out

    scale = max(ctx.losses_mw(), 1e-6)
    start = {i: int(round(float(net.trafo.tap_pos.at[i]))) for i in taps}
    best, before = evaluate()
    if before is None:
        raise StudyError('The load flow does not converge at high or low load with the present taps.')
    solves, improved, rounds = 0, True, 0
    # transformers close to the grid first: they move the voltage of everything behind them
    order = sorted(taps, key=lambda i: -float(net.bus.vn_kv.at[net.trafo.hv_bus.at[i]]))
    after = before
    while improved and rounds < 15 and solves < 1500:
        improved, rounds = False, rounds + 1
        for i in order:
            low, high = int(net.trafo.tap_min.at[i]), int(net.trafo.tap_max.at[i])
            for direction in (1, -1):
                while True:
                    now = int(round(float(net.trafo.tap_pos.at[i])))
                    trial = now + direction
                    if not low <= trial <= high:
                        break
                    net.trafo.at[i, 'tap_pos'] = trial
                    solves += 2
                    value, state = evaluate()
                    if value < best - 1e-7:
                        best, after, improved = value, state, True
                    else:
                        net.trafo.at[i, 'tap_pos'] = now
                        break
    for t, scaling in base.items():
        net[t]['scaling'] = scaling
    moved = [i for i in taps if int(net.trafo.tap_pos.at[i]) != start[i]]
    outside_before, outside = (sum(c['outside'] for c in state) for state in (before, after))
    result = Result('Tap Optimisation')
    text = f"{plural(len(moved), 'transformer')} should move {'its' if len(moved) == 1 else 'their'} tap." if moved else 'The taps are already the best ones.'
    result.verdict('good' if outside == 0 else 'bad', text,
                   'All voltages stay in the band at high and at low load.' if outside == 0 else
                   f'{outside} bus voltages stay outside the band (before: {outside_before}): fixed taps alone are not enough. Consider an on-load tap changer or a stronger line.')
    for k, (name, *_x) in enumerate(cases):
        result.tile(f"{fmt(after[k]['vmin'], 3)} to {fmt(after[k]['vmax'], 3)} p.u.", f"{name.lower()} (before: {fmt(before[k]['vmin'], 3)} to {fmt(before[k]['vmax'], 3)})")
    result.tile(f'{outside_before} → {outside}', 'voltages outside the band')
    rows = [{'trafo': ctx.name('trafo', i), 'before': start[i], 'after': int(net.trafo.tap_pos.at[i]), 'range': f"{int(net.trafo.tap_min.at[i])} to {int(net.trafo.tap_max.at[i])}",
             'side': str(net.trafo.tap_side.at[i]).upper(), 'step': float(net.trafo.tap_step_percent.at[i]), '_tone': 'good' if i in moved else None, **ctx.row_ref('trafo', i)} for i in order]
    result.table('Taps', [('trafo', 'Transformer'), ('before', 'Now', 0), ('after', 'Best', 0), ('range', 'Range'), ('side', 'Tap side'), ('step', 'Step (%)', 2)], rows)
    for r in rows:
        if r['before'] != r['after']:
            result.overlay({'id': r['_id'], 'name': r['_name']}, f"tap {r['before']} → {r['after']}", 'good')
    result.table('Bus voltages', [('bus', 'Bus'), ('vn', 'kV', 2), ('h0', 'High load, now', 4), ('h1', 'High load, best taps', 4), ('l0', 'Low load, now', 4), ('l1', 'Low load, best taps', 4)],
                 [{'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'h0': float(before[0]['vm'].at[b]), 'h1': float(after[0]['vm'].at[b]),
                   'l0': float(before[1]['vm'].at[b]), 'l1': float(after[1]['vm'].at[b]),
                   '_tone': 'bad' if not all(vmin <= float(s['vm'].at[b]) <= vmax for s in after) else None, **ctx.row_ref('bus', b)} for b in buses], 'In p.u.')
    result.note(*[f'{name}: loads at {100 * load:g} %, static generators at {100 * gen:g} % of the diagram values.' for name, load, gen in cases],
                f'Goal: voltages between {vmin:g} and {vmax:g} p.u., then ' + ('the lowest losses.' if losses_first else f'as close to {target:g} p.u. as possible.'))
    return result.done()
