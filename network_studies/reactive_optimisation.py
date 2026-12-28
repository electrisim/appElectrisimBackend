"""Reactive power optimisation with discrete steps: voltage set points, transformer taps and shunt steps."""
from __future__ import annotations

import math

from .common import Result, StudyError, fmt


def run(ctx):
    ctx.require_network('Reactive power optimisation')
    net = ctx.net
    vmin, vmax, load_max = ctx.num('min_vm_pu', 0.95), ctx.num('max_vm_pu', 1.05), ctx.num('max_loading_percent', 100.0)
    reserve = ctx.text('goal', 'losses') == 'reserve'
    step_v = ctx.num('voltage_step', 0.005, 0.001, 0.05)
    use = {k: ctx.flag(k, True) for k in ('use_generators', 'use_taps', 'use_shunts')}
    ctx.solve()
    slack = ctx.slack_buses()
    controls = []          # table, index, column, step, low, high
    if use['use_generators']:
        seen = set()
        for t in ('gen', 'ext_grid'):
            for i in net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else []:
                if t == 'ext_grid' and not ctx.flag('move_grid_voltage', False) or int(net[t].bus.at[i]) in seen:
                    continue
                seen.add(int(net[t].bus.at[i]))
                controls.append((t, i, 'vm_pu', step_v, vmin, vmax))
    if use['use_taps'] and len(net.trafo):
        for i in net.trafo.index[net.trafo.in_service.astype(bool)]:
            row = net.trafo.loc[i]
            if all(math.isfinite(float(row[c])) for c in ('tap_min', 'tap_max', 'tap_step_percent')) and row.tap_max > row.tap_min and row.tap_step_percent:
                if not math.isfinite(float(row.tap_pos)):
                    net.trafo.at[i, 'tap_pos'] = float(row.tap_neutral) if math.isfinite(float(row.tap_neutral)) else 0
                controls.append(('trafo', i, 'tap_pos', 1, float(row.tap_min), float(row.tap_max)))
    if use['use_shunts'] and len(net.shunt):
        for i in net.shunt.index[net.shunt.in_service.astype(bool)]:
            top = float(net.shunt.max_step.at[i]) if 'max_step' in net.shunt and net.shunt.max_step.at[i] == net.shunt.max_step.at[i] else 1.0
            controls.append(('shunt', i, 'step', 1, 0, max(1.0, top)))
    if not controls:
        raise StudyError('There is nothing to adjust: no generator voltage, transformer tap or shunt step.')
    limits = {i: (float(net.gen.min_q_mvar.at[i]), float(net.gen.max_q_mvar.at[i])) for i in net.gen.index if 'min_q_mvar' in net.gen and net.gen.min_q_mvar.at[i] == net.gen.min_q_mvar.at[i] and net.gen.max_q_mvar.at[i] == net.gen.max_q_mvar.at[i]} if len(net.gen) else {}

    def state():
        if not ctx.try_solve(init='results', enforce_q_lims=False) and not ctx.try_solve(enforce_q_lims=False):
            return math.inf, None
        vm = net.res_bus.vm_pu.drop(list(slack), errors='ignore').dropna()
        loading = max((x[2] for x in ctx.branch_loadings()), default=0.0)
        q_over = sum(max(0.0, low - float(net.res_gen.q_mvar.at[i]), float(net.res_gen.q_mvar.at[i]) - high) for i, (low, high) in limits.items())
        outside = float((vmin - vm).clip(lower=0).sum() + (vm - vmax).clip(lower=0).sum())
        loss = ctx.losses_mw()
        used = sum(abs(float(net.res_gen.q_mvar.at[i])) for i in net.gen.index if bool(net.gen.in_service.at[i])) if len(net.gen) else 0.0
        goal = used * 0.01 + loss * 0.1 if reserve else loss
        return goal + 1e3 * outside + 10 * max(0, loading - load_max) + 10 * q_over, {'loss': loss, 'vmin': float(vm.min()), 'vmax': float(vm.max()), 'loading': loading, 'q': used, 'outside': int(((vm < vmin - 1e-9) | (vm > vmax + 1e-9)).sum()), 'q_over': q_over}
    start = [float(net[t].at[i, c]) for t, i, c, *_x in controls]
    best, before = state()
    if before is None:
        raise StudyError('The load flow of the network as drawn does not converge.')
    after, solves, improved = before, 0, True
    while improved and solves < 2500:
        improved = False
        for t, i, column, step, low, high in controls:
            for sign in (1, -1):
                size = step * (4 if column == 'vm_pu' else 1)
                while size >= step - 1e-12:
                    now = float(net[t].at[i, column])
                    trial = min(high, max(low, now + sign * size)) if low <= now <= high else min(high, max(low, now))
                    if abs(trial - now) < 1e-9:
                        break
                    net[t].at[i, column] = int(round(trial)) if column != 'vm_pu' else trial
                    solves += 1
                    value, found = state()
                    if value < best - 1e-7 * max(1, abs(best)):
                        best, after, improved = value, found, True
                    else:
                        net[t].at[i, column] = int(round(now)) if column != 'vm_pu' else now
                        size /= 2
                        if column != 'vm_pu':
                            break
    result = Result('Reactive Power Optimisation')
    rows = []
    for (t, i, column, *_x), old in zip(controls, start):
        new = float(net[t].at[i, column])
        rows.append({'kind': ctx.BRANCH_LABEL[t], 'element': ctx.name(t, i), 'what': {'vm_pu': 'voltage (p.u.)', 'tap_pos': 'tap', 'step': 'steps on'}[column], 'old': old, 'new': new, '_tone': 'good' if abs(new - old) > 1e-9 else None, **ctx.row_ref(t, i)})
    moved = [r for r in rows if r['_tone']]
    bad = after['outside'] or after['loading'] > load_max or after['q_over'] > 1e-3
    result.verdict('bad' if bad else 'good', f"{len(moved)} changes lower the losses from {fmt(before['loss'], 4)} to {fmt(after['loss'], 4)} MW." if after['loss'] < before['loss'] - 1e-9 else (f"{len(moved)} changes bring the network closer to its limits, at {fmt(after['loss'], 4)} MW of losses." if moved else 'The present settings are already the best ones.'),
                   'Some limits stay broken.' if bad else 'All voltages, loadings and reactive limits are kept.')
    for value, label in ((f"{fmt(before['loss'], 4)} → {fmt(after['loss'], 4)} MW", 'losses'), (f"{fmt(before['vmin'], 3)} to {fmt(before['vmax'], 3)} → {fmt(after['vmin'], 3)} to {fmt(after['vmax'], 3)}", 'voltages (p.u.)'), (f"{fmt(before['q'], 1)} → {fmt(after['q'], 1)} MVAr", 'reactive power of the generators')):
        result.tile(value, label)
    result.table('Settings', [('kind', 'Type'), ('element', 'Element'), ('what', 'Setting'), ('old', 'Now', 4), ('new', 'Best', 4)], sorted(rows, key=lambda r: r['_tone'] is None))
    for r in moved:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"{r['what'].split(' ')[0]} {fmt(r['old'], 3)} → {fmt(r['new'], 3)}", 'good')
    result.note('Goal: ' + ('as little reactive power from the generators as possible (reserve).' if reserve else 'the lowest losses.'), f'One setting after another, {solves} load flows. In large networks a slightly better combination can exist.')
    return result.done(losses=[before['loss'], after['loss']], after=after)
