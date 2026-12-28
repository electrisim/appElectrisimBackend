"""Where to put a battery or a line voltage regulator so that a feeder stays within its limits over the day."""
from __future__ import annotations

import math

import numpy as np
import pandapower as pp

from .common import Result, fmt
from .unit_commitment import LOAD_SHAPE, SOLAR, _profile


def _state(ctx, vmin, vmax, load_max, skip):
    """(voltage below the band, above it, overload) as one number each; None without a solution."""
    if not ctx.try_solve(init='results', enforce_q_lims=False) and not ctx.try_solve(enforce_q_lims=False):
        return None
    vm = ctx.net.res_bus.vm_pu.drop(skip, errors='ignore').dropna()
    return max(0.0, vmin - float(vm.min())), max(0.0, float(vm.max()) - vmax), max(0.0, max((x[2] for x in ctx.branch_loadings()), default=0.0) - load_max)


def run(ctx, kind):
    ctx.require_network('Equipment placement')
    net = ctx.net
    vmin, vmax, load_max = ctx.num('min_vm_pu', 0.95), ctx.num('max_vm_pu', 1.05), ctx.num('max_loading_percent', 100.0)
    load_day = _profile(ctx.params.get('load_profile'), LOAD_SHAPE, 24, 'load profile')
    sun = _profile(ctx.params.get('renewable_profile'), SOLAR if ctx.text('renewable', 'constant') == 'solar' else [1.0], 24, 'renewable profile')
    ctx.solve()
    slack = list(ctx.slack_buses())
    base = {t: net[t].scaling.copy() for t in ('load', 'sgen') if len(net[t])}

    def hour(h):
        for t, scaling in base.items():
            net[t]['scaling'] = scaling * (load_day[h] if t == 'load' else sun[h])
    broken = {}
    for h in range(24):
        hour(h)
        state = _state(ctx, vmin, vmax, load_max, slack)
        if state is None or max(state) > 1e-6:
            broken[h] = state
    title = 'Battery Placement' if kind == 'storage' else 'Voltage Regulator Placement'
    result = Result(title)
    if not broken:
        result.verdict('good', 'The network stays within its limits in every hour: nothing has to be placed.')
        return result.done(place=None)
    hour(max(broken, key=lambda h: math.inf if broken[h] is None else broken[h][0] + broken[h][1] + broken[h][2] / 100))
    ctx.try_solve()
    vm = net.res_bus.vm_pu
    typed = ctx.buses_from('bus_ids')
    buses = [b for b in (typed or sorted(ctx.supplied(), key=lambda b: -abs(float(vm.at[b]) - 1))) if b not in slack][:12]
    return (_battery if kind == 'storage' else _regulator)(ctx, result, buses, broken, hour, (vmin, vmax, load_max, slack), typed)


def _battery(ctx, result, buses, broken, hour, limits, _typed):
    net = ctx.net
    eta = math.sqrt(ctx.num('efficiency_percent', 90.0, 30, 100) / 100)
    cost_kw, cost_kwh, fixed = ctx.num('cost_per_kw', 250.0, 0), ctx.num('cost_per_kwh', 300.0, 0), ctx.num('cost_per_place', 10000.0, 0)
    top = ctx.num('max_mw', 0.0, 0) or 2 * float((net.load.p_mw * net.load.scaling).sum() + 0.01)
    unit = pp.create_sgen(net, buses[0], 0.0, name='__battery__')

    def fine(h, p):
        hour(h)
        net.sgen.at[unit, 'scaling'] = 1.0
        net.sgen.at[unit, 'p_mw'] = p
        state = _state(ctx, *limits)
        return state is not None and max(state) <= 1e-6
    options, tried = [], []
    for b in buses:
        net.sgen.at[unit, 'bus'] = b
        need = {}
        for h, state in broken.items():
            # low voltage or overload by load: discharge; high voltage: charge. Try the likely sign first.
            signs = (-1, 1) if state is not None and state[1] > 0 else (1, -1)
            found = None
            for sign in signs:
                power = next((p for p in (top / 64, top / 32, top / 16, top / 8, top / 4, top / 2, top) if fine(h, sign * p)), None)
                if power is None:
                    continue
                low, high = power / 2 if power > top / 64 else 0.0, power
                for _ in range(6):
                    middle = (low + high) / 2
                    low, high = (low, middle) if fine(h, sign * middle) else (middle, high)
                found = sign * high
                break
            if found is None:
                need = None
                break
            need[h] = found
        if need is None:
            tried.append(ctx.name('bus', b))
            continue
        # energy: charge as slowly as possible in the hours without a problem
        out = sum(p for p in need.values() if p > 0) / eta
        taken = -sum(p for p in need.values() if p < 0) * eta
        free = [h for h in range(24) if h not in need]
        rest = (out - taken) / eta if out > taken else (taken - out) * eta
        level = rest / len(free) if free else math.inf
        steady = all(fine(h, (-1 if out > taken else 1) * level) for h in free) if free and rest > 1e-9 else rest <= 1e-9
        day = [need.get(h, (-1 if out > taken else 1) * level if rest > 1e-9 else 0.0) for h in range(24)]
        energy = np.cumsum([-p / eta if p > 0 else -p * eta for p in day])
        size = float(max(energy.max(), 0) - min(energy.min(), 0))
        power = max(abs(p) for p in day)
        options.append({'bus': b, 'mw': power, 'mwh': size, 'cost': power * 1000 * cost_kw + size * 1000 * cost_kwh + fixed, 'steady': steady, 'day': day})
    net.sgen.drop(unit, inplace=True)
    if not options:
        result.verdict('bad', f'No battery up to {fmt(top, 2)} MW at one of these buses keeps the network within its limits.', 'Tried: ' + ', '.join(tried) + '.')
        return result.done(place=None)
    options.sort(key=lambda o: (not o['steady'], o['cost']))
    best = options[0]
    name = ctx.name('bus', best['bus'])
    result.verdict('good' if best['steady'] else 'bad', f"A battery of {fmt(best['mw'] * 1000, 0)} kW and {fmt(best['mwh'] * 1000, 0)} kWh at {name} solves all {len(broken)} hours with a problem, for {fmt(best['cost'], 0)}.",
                   '' if best['steady'] else 'It cannot be recharged in the other hours without breaking a limit: a stronger line is needed as well.')
    result.tile(f"{fmt(best['mw'] * 1000, 0)} kW / {fmt(best['mwh'] * 1000, 0)} kWh", 'smallest battery at this bus')
    result.tile(fmt(best['cost'], 0), 'investment')
    result.chart(f'Battery at {name}', [{'name': 'Output', 'x': list(range(1, 25)), 'y': [1000 * p for p in best['day']]}], 'Hour', 'kW (positive: discharging)', kind='step')
    result.table('Places compared', [('bus', 'Bus'), ('kw', 'kW', 0), ('kwh', 'kWh', 0), ('cost', 'Investment', 0), ('ok', 'Can be recharged')],
                 [{'bus': ctx.name('bus', o['bus']), 'kw': 1000 * o['mw'], 'kwh': 1000 * o['mwh'], 'cost': o['cost'], 'ok': 'yes' if o['steady'] else 'no', **ctx.row_ref('bus', o['bus'])} for o in options])
    result.overlay(ctx.ref('bus', best['bus']), f"battery {fmt(best['mw'] * 1000, 0)} kW / {fmt(best['mwh'] * 1000, 0)} kWh", 'good')
    if tried:
        result.note('Not enough at: ' + ', '.join(tried) + '.')
    result.note('Battery at unity power factor, one full day, as full at the end as at the start. Add a reserve for ageing and forecast errors.')
    return result.done(place=name, mw=best['mw'], mwh=best['mwh'])


def _regulator(ctx, result, buses, broken, hour, limits, typed):
    """Series voltage regulator of +/- 10 % in 32 steps at the start of a line, holding the voltage behind it."""
    net = ctx.net
    target, cost = ctx.num('target_pu', 1.0, 0.9, 1.1), ctx.num('cost_per_place', 30000.0, 0)
    lines = [int(i) for i in net.line.index[net.line.in_service.astype(bool)] if not typed or int(net.line.from_bus.at[i]) in typed or int(net.line.to_bus.at[i]) in typed]
    ctx.solve()
    lines = sorted(lines, key=lambda i: -abs(float(net.res_line.p_from_mw.at[i])))[:40]
    rows = []
    for i in lines:
        side = 'from_bus' if float(net.res_line.p_from_mw.at[i]) >= 0 else 'to_bus'
        bus = int(net.line.at[i, side])
        vn = float(net.bus.vn_kv.at[bus])
        new = pp.create_bus(net, vn, name='__regulated__')
        rating = 1.5 * math.sqrt(3) * vn * float(net.line.max_i_ka.at[i])
        unit = pp.create_transformer_from_parameters(net, bus, new, rating, vn, vn, vkr_percent=0.05, vk_percent=0.5, pfe_kw=0, i0_percent=0, tap_side='hv', tap_neutral=0, tap_min=-16, tap_max=16, tap_step_percent=0.625, tap_pos=0, tap_changer_type='Ratio')
        net.line.at[i, side] = new
        remaining, positions = 0, []
        for h in range(24):
            hour(h)
            net.trafo.at[unit, 'tap_pos'] = 0
            if _state(ctx, *limits) is None:
                remaining += 1
                continue
            v = float(net.res_bus.vm_pu.at[new])
            tap = int(np.clip(round((v / target - 1) / 0.00625), -16, 16))
            net.trafo.at[unit, 'tap_pos'] = tap
            state = _state(ctx, *limits)
            positions.append(tap)
            remaining += state is None or max(state) > 1e-6
        net.line.at[i, side] = bus
        net.trafo.drop(unit, inplace=True)
        net.bus.drop(new, inplace=True)
        rows.append({'line': ctx.name('line', i), 'at': ctx.name('bus', bus), 'left': remaining, 'taps': f'{min(positions, default=0)} to {max(positions, default=0)}', '_tone': 'good' if not remaining else None, **ctx.row_ref('line', i)})
    rows.sort(key=lambda r: r['left'])
    best = rows[0]
    if best['left']:
        result.verdict('bad', f"One regulator is not enough: the best place, {best['line']} at {best['at']}, leaves {best['left']} of {len(broken)} hours with a problem.", 'Consider a second regulator, a battery or a stronger line.')
    else:
        result.verdict('good', f"A voltage regulator at the start of {best['line']} (at {best['at']}) solves all {len(broken)} hours with a problem.", f'Investment: {fmt(cost, 0)}.')
    result.tile(f"{len(broken)} → {best['left']}", 'hours outside the limits')
    result.table('Places compared', [('line', 'At the start of line'), ('at', 'Bus'), ('left', 'Hours outside the limits', 0), ('taps', 'Tap positions used')], rows)
    result.overlay({'id': best['_id'], 'name': best['_name']}, 'voltage regulator', 'good')
    result.note(f'Series regulator of ±10 % in 32 steps that holds {target:g} p.u. behind it, one position per hour.')
    return result.done(place=best['line'], left=best['left'])
