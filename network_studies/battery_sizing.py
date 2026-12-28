"""Stationary battery: capacity from a duty cycle (section method of IEEE 485 / 1115), charger, and the voltage over the discharge."""
from __future__ import annotations

import numpy as np

from .common import Result, StudyError, fmt, number, plural, text_rows

TYPES = {'lead': {'cells': 2.0, 'full': 2.25, 'end': 1.75, 'open': 2.08, 'exponent': 0.8, 'offset': 0.5, 'kelvin': 1.0},
         'nicd': {'cells': 1.2, 'full': 1.45, 'end': 1.0, 'open': 1.30, 'exponent': 0.92, 'offset': 0.22, 'kelvin': 0.6}}


def capacity_hours(hours, data, table=None):
    """Kt: rated ampere hours needed for each ampere that flows for ``hours``."""
    if table:
        return float(np.interp(hours, [t for t, _k in table], [k for _t, k in table]))
    rated, a, t0 = 8.0, data['exponent'], data['offset']
    return rated * ((hours + t0) / (rated + t0)) ** a if hours <= rated else hours


def sections(periods, factor):
    """Ampere hours each section needs. ``periods``: [(A, hours)]; ``factor``: hours -> Kt."""
    out = []
    for s in range(1, len(periods) + 1):
        total, before = 0.0, 0.0
        for p in range(s):
            total += (periods[p][0] - before) * factor(sum(h for _a, h in periods[p:s]))
            before = periods[p][0]
        out.append(total)
    return out


def discharge(periods, capacity, cells, data, factor, resistance, steps=30):
    """[(hours, volts)]. A share of the battery is used up at the rate its own current allows."""
    hours = np.logspace(-3, 1.7, 400)
    need = np.array([factor(h) for h in hours])            # Ah per A
    used, at, points = 0.0, 0.0, []
    for amps, length in periods:
        lasting = float(np.interp(capacity / max(amps, 1e-9), need, hours)) if amps > 0 else np.inf
        for k in range(steps + 1):
            share = min(used + length * k / steps / lasting, 1.2)
            top = data['open'] - 0.10 * min(amps / capacity, 1.2)              # sudden drop with the current
            cell = data['end'] + (top - data['end']) * (1 - min(share, 1) ** 1.6) - max(0, share - 1) * 1.5
            points.append((at + length * k / steps, cells * cell - amps * resistance))
        used += length / lasting
        at += length
    return points, used


def run(ctx):
    kind = ctx.text('type', 'lead')
    data = dict(TYPES.get(kind, TYPES['lead']))
    voltage, high, low = ctx.num('voltage', 110.0, 1), ctx.num('max_percent', 112.5, 100, 150) / 100, ctx.num('min_percent', 87.5, 50, 100) / 100
    periods, extra = [], None
    for row in text_rows(ctx.params.get('duty'), ('amps', 'minutes', 'note')):
        amps, minutes = number(row['amps']), number(row['minutes'])
        random = row['amps'].lower().startswith('random')
        if random:
            pair = [number(v) for v in row['_line'].split(';')[1:3]]
            if None in pair or len(pair) < 2:
                raise StudyError(f"'{row['_line']}': write random; A; minutes.")
            extra = (pair[0], pair[1] / 60)
            continue
        if amps is None or minutes is None or amps < 0 or minutes <= 0:
            if not periods:
                continue
            raise StudyError(f"'{row['_line']}': write A; minutes; what it feeds.")
        periods.append((amps, minutes / 60))
    if not periods:
        raise StudyError('Enter the duty cycle, one period per line: A; minutes.')
    table = []
    for row in text_rows(ctx.params.get('factors'), ('minutes', 'k')):
        if number(row['minutes']) is not None and number(row['k']) is not None:
            table.append((number(row['minutes']) / 60, number(row['k'])))
    table.sort()
    if table and len(table) < 3:
        raise StudyError('Enter at least three capacity factors of the cell: minutes; Kt.')

    def factor(hours):
        return capacity_hours(hours, data, table)
    cells = int(ctx.num('cells', None, 1) or np.floor(voltage * high / data['full'] + 1e-9))
    end = voltage * low / cells
    sizes = sections(periods, factor)
    random = extra[0] * factor(extra[1]) if extra else 0.0
    governing = int(np.argmax(sizes))
    net = max(sizes) + random
    cold = ctx.num('temperature', 20.0, -20, 50)
    warm = 1 / max(0.3, 1 - ctx.num('kelvin_percent', data['kelvin'], 0, 5) / 100 * (25 - cold)) if cold < 25 else 1.0
    margin, age = 1 + ctx.num('margin_percent', 10.0, 0, 200) / 100, ctx.num('aging', 1.25, 1, 2)
    wanted = net * warm * margin * age
    step = ctx.num('size_step', 25.0, 1)
    size = ctx.num('capacity_ah', None, 1) or float(np.ceil(wanted / step) * step)
    amp_hours = sum(a * h for a, h in periods) + (extra[0] * extra[1] if extra else 0)
    recharge = ctx.num('recharge_h', 10.0, 0.5, 100)
    steady = ctx.num('steady_a', 0.0, 0)
    charger = steady + 1.1 * amp_hours / recharge
    # at the end of its life and at the lowest temperature
    left = size / (age * warm)
    resistance = ctx.num('cable_mohm', 0.0, 0) / 1000
    points, used = discharge(periods, left, cells, data, factor, resistance)
    lowest = min(v for _t, v in points)
    enough = size >= wanted - 1e-9 and lowest >= voltage * low - 0.5
    result = Result('Battery Sizing')
    if enough:
        result.verdict('good', f'{fmt(size, 0)} Ah with {cells} cells are enough: {fmt(wanted, 0)} Ah are needed.', f'Period {governing + 1} decides. The charger needs {fmt(charger, 0)} A.')
    else:
        result.verdict('bad', f'{fmt(size, 0)} Ah are not enough: {fmt(wanted, 0)} Ah are needed.' if size < wanted else f'The voltage falls to {fmt(lowest, 1)} V, below {fmt(voltage * low, 1)} V.', f'Period {governing + 1} decides.')
    result.tile(f'{fmt(size, 0)} Ah', 'battery (8 h or 5 h rating of the cell)')
    result.tile(str(cells), f'cells, down to {fmt(end, 2)} V each')
    result.tile(f'{fmt(charger, 0)} A', f'charger ({plural(int(recharge) if recharge == int(recharge) else recharge, "hour")} to recharge)')
    result.tile(f'{fmt(lowest, 1)} V', 'lowest voltage, old and cold battery')
    result.chart('Voltage during the duty cycle', [{'name': 'battery at the load', 'x': [60 * t for t, _v in points], 'y': [v for _t, v in points]}], 'Minutes', 'V', limits=[{'axis': 'y', 'value': voltage * low, 'label': 'lowest allowed'}])
    at = 0.0
    rows = []
    for k, ((a, h), s) in enumerate(zip(periods, sizes)):
        at += h
        rows.append({'n': k + 1, 'a': a, 'm': 60 * h, 'end': 60 * at, 'ah': s, 'mark': 'decides' if k == governing else ''})
    result.table('Sections', [('n', 'Up to period', 0), ('a', 'Current (A)', 1), ('m', 'Minutes', 1), ('end', 'Ends at (min)', 1), ('ah', 'Capacity needed (Ah)', 1), ('mark', '')], rows)
    result.table('From the calculated to the chosen size', [('what', 'Step'), ('value', 'Value', 2)], [{'what': 'Largest section (Ah)', 'value': max(sizes)}, {'what': 'Random load (Ah)', 'value': random}, {'what': f'Factor for {cold:g} °C', 'value': warm}, {'what': 'Design margin', 'value': margin}, {'what': 'Ageing factor', 'value': age}, {'what': 'Needed (Ah)', 'value': wanted}, {'what': 'Chosen (Ah)', 'value': size}])
    result.note('Section method: every rise of the current counts from its start to the end of the section, every fall is taken back.', 'Capacity factors Kt: ' + ('typed in.' if table else 'a general curve for this kind of cell. Enter the factors from the data sheet of the cell for the final choice.'),
                'The voltage curve follows from the same factors; it shows the trend, not the exact curve of a product.', '' if end >= data['end'] - 0.005 else f'Down to {fmt(end, 2)} V per cell is lower than the usual {data["end"]:g} V.')
    return result.done(needed=wanted, size=size, cells=cells, sections=sizes, lowest=lowest, charger=charger, used=used)
