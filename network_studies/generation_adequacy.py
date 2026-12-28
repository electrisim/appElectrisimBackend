"""Generation adequacy: how often the power plants cannot cover the load (LOLE, LOLP, EENS).

The distribution of the capacity on outage comes from the forced outage rates by convolution, which
is exact. It is compared with every hour of the load; renewables lower the load by their output. The
capacity credit is the extra load that brings the loss of load back to the value without them.
"""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, number, plural, text_rows
from .unit_commitment import LOAD_SHAPE, SOLAR


def outage_table(units, step=1.0):
    """P(capacity on outage >= k * step) for k = 0, 1, ... Units: (MW, forced outage rate)."""
    total = int(round(sum(mw for mw, _ in units) / step))
    p = np.zeros(total + 1)
    p[0], top = 1.0, 0
    for mw, rate in units:
        k = int(round(mw / step))
        top += k
        new = p * (1 - rate)
        new[k:] += rate * p[:total + 1 - k]
        p = new
    return np.clip(np.cumsum(p[::-1])[::-1], 0, 1)


def loss_of_load(cumulative, capacity, load, step=1.0):
    """(probability per hour, expected energy not supplied per hour in MWh) for every load value."""
    load = np.asarray(load, float)
    margin = capacity - load
    k = np.floor(margin / step + 1e-9).astype(int) + 1          # first outage larger than the margin
    size = len(cumulative)
    inside = k < size
    first = np.clip(k, 0, size - 1)
    probability = np.where(k <= 0, 1.0, np.where(inside, cumulative[first], 0.0))
    # E[max(0, outage - margin)] = P(first) * (first - margin) + step * (P(first + 1) + P(first + 2) + ...)
    beyond = np.r_[np.cumsum(cumulative[::-1])[::-1], 0.0, 0.0] * step
    energy = np.where(inside, probability * (first * step - margin) + beyond[first + 1], 0.0)
    return probability, np.maximum(energy, 0.0)


def yearly(shape_day, weekend, season):
    """8760 values from a day shape, a weekend factor and a seasonal swing (highest in January)."""
    hours = np.arange(8760)
    day = np.array(shape_day)[hours % 24]
    week = np.where((hours // 24) % 7 >= 5, weekend, 1.0)
    year = 1 - season * (1 - np.cos(2 * np.pi * (hours / 8760 - 0.04))) / 2
    out = day * week * year
    return out / out.max()


def run(ctx):
    net = ctx.net
    units, names = [], []
    for row in text_rows(ctx.params.get('units'), ('name', 'mw', 'rate', 'count')):
        mw, rate, count = number(row['mw']), number(row['rate']), number(row['count']) or 1
        if mw is None or rate is None:
            if not units:
                continue
            raise StudyError(f"Unit '{row['_line']}': write the name, the power in MW and the forced outage rate in %.")
        if not 0 <= rate < 100:
            raise StudyError(f"Unit '{row['_line']}': the forced outage rate must be between 0 and 100 %.")
        units += [(mw, rate / 100)] * int(count)
        names.append({'name': row['name'], 'mw': mw, 'rate': rate, 'count': int(count)})
    if not units:
        raise StudyError('Enter the power plants, one per line: name; MW; forced outage rate in %; number of equal units.')
    if len(units) > 2000 or sum(u[0] for u in units) > 2e6:
        raise StudyError('That is too much capacity for a 1 MW outage table. Group the units.')
    drawn = float((net.load.p_mw * net.load.scaling)[net.load.in_service.astype(bool)].sum()) if net is not None and len(net.load) else 0.0
    peak = ctx.num('peak_mw', None, 0) or drawn
    if peak <= 0:
        raise StudyError('Enter the peak load: the diagram has no load.')
    step = 1.0 if sum(u[0] for u in units) >= 200 else 0.01
    typed = [number(v) for v in str(ctx.params.get('load_values') or '').replace(';', ' ').replace(',', ' ').split()]
    if any(v is None for v in typed):
        raise StudyError('The load values must be numbers separated by spaces.')
    if typed:
        load = np.array(typed) / max(typed) * peak
        period = 'the entered periods'
    else:
        load = yearly(LOAD_SHAPE, ctx.num('weekend_percent', 80.0, 10, 100) / 100, ctx.num('season_percent', 25.0, 0, 90) / 100) * peak
        period = 'the year'
    capacity = sum(u[0] for u in units)
    table = outage_table(units, step)

    def totals(values):
        p, e = loss_of_load(table, capacity, values, step)
        return float(p.sum()), float(e.sum())
    renewable, kind = ctx.num('renewable_mw', 0.0, 0), ctx.text('renewable', 'wind')
    lole0, eens0 = totals(load)
    net_load, credit = load, None
    if renewable > 0:
        if kind == 'solar':
            hours = np.arange(len(load))
            output = np.array(SOLAR)[hours % 24] * (0.65 - 0.35 * np.cos(2 * np.pi * hours / 8760))
        else:
            from .probabilistic_load_flow import wind_power
            rng, x, speed = np.random.default_rng(3), 0.0, []
            for e in rng.standard_normal(len(load)):       # wind changes slowly from hour to hour
                x = 0.95 * x + math.sqrt(1 - 0.95 ** 2) * e
                speed.append(x)
            from scipy.stats import norm
            u = norm.cdf(speed)
            output = wind_power(ctx.num('mean_wind', 7.5, 1, 20) / math.gamma(1.5) * np.sqrt(-np.log(np.clip(1 - u, 1e-12, 1))))
        net_load = load - renewable * output
        low, high = 0.0, renewable
        for _ in range(30):
            middle = (low + high) / 2
            if totals(net_load + middle)[0] < lole0:
                low = middle
            else:
                high = middle
        credit = (low + high) / 2
    lole, eens = totals(net_load)
    target = ctx.num('target_h', 3.0, 0)
    unit = 'h' if not typed else 'periods'
    result = Result('Generation Adequacy')
    ok = lole <= target
    result.verdict('good' if ok else 'bad', f'The load cannot be covered in {fmt(lole, 3)} {unit} of {period} on average' + (f", {'within' if ok else 'above'} the target of {target:g}." if target else '.'),
                   f'Expected energy not supplied: {fmt(eens, 2)} MWh.')
    result.tile(f'{fmt(lole, 3)} {unit}', 'loss of load expectation (LOLE)')
    result.tile(f'{fmt(100 * lole / len(load), 4)} %', 'loss of load probability (LOLP)')
    result.tile(f'{fmt(eens, 2)} MWh', 'expected energy not supplied (EENS)')
    result.tile(f'{fmt(100 * (capacity / peak - 1), 1)} %', 'installed reserve margin')
    if credit is not None:
        result.tile(f'{fmt(credit, 1)} MW', f'capacity credit of {fmt(renewable, 0)} MW {kind} ({fmt(100 * credit / renewable, 1)} %)')
    scan = [f * peak for f in np.arange(0.8, 1.2001, 0.02)]
    result.chart('Loss of load against the peak load', [{'name': 'LOLE', 'x': scan, 'y': [totals(net_load + load * (s / peak - 1))[0] for s in scan]}], 'Peak load (MW)', f'LOLE ({unit})', limits=[{'value': target, 'label': f'target {target:g}', 'axis': 'y'}] if target else None)
    span = min(len(table) - 1, int(capacity * 0.6 / step))
    pick = np.unique(np.linspace(1, max(span, 2), 200).astype(int))
    pick = pick[pick < len(table)]
    result.table('Power plants', [('name', 'Unit'), ('mw', 'MW', 1), ('rate', 'Forced outage rate (%)', 2), ('count', 'Number', 0)], names)
    result.table('Capacity on outage', [('mw', 'At least (MW)', 0), ('p', 'Probability (%)', 5)], [{'mw': float(k * step), 'p': 100 * float(table[k])} for k in pick[::max(1, len(pick) // 25)] if table[k] > 1e-9])
    result.note(f'{plural(len(units), "unit")}, failures independent of each other. The network is not limiting.', '' if typed else 'Load over the year from a typical day, weekend and season.',
                'The wind and sun series are synthetic. For a decision use measured series of the site.' if renewable > 0 else '')
    return result.done(lole=lole, eens=eens, credit=credit)
