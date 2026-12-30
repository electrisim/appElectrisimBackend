"""A year of hourly factors: typical shapes for load, wind, sun and a site, or the user's own table.

The typical shapes are made from formulas with a fixed random seed, so a study gives the same result every time. They have
the pattern of a hot-summer system (load peak on summer afternoons, wind strongest on spring nights), not measured values.
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np

from .common import StudyError, number

HOURS = 8760
MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
MONTH_OF_HOUR = np.repeat(np.arange(12), [24 * d for d in _DAYS])
MONTH_START = np.concatenate([[0], np.cumsum(_DAYS)[:-1]])


def when(hour):
    """'14 Aug 17:00' for the hour that starts then."""
    month = int(MONTH_OF_HOUR[hour])
    return f'{hour // 24 - int(MONTH_START[month]) + 1} {MONTHS[month]} {hour % 24:02d}:00'


def _noise(rng, hours, memory, size):
    """Random deviations that change slowly: each hour keeps the share ``memory`` of the one before."""
    steps = rng.normal(0.0, size * math.sqrt(1 - memory * memory), hours)
    out = np.empty(hours)
    last = 0.0
    for h in range(hours):
        last = memory * last + steps[h]
        out[h] = last
    return out


def typical():
    """{'load', 'wind', 'solar'}: 8,760 values; load in p.u. of its yearly peak, the others of the rated power."""
    rng = np.random.default_rng(8760)
    h = np.arange(HOURS)
    day, clock = h // 24, h % 24
    heat = 0.5 - 0.5 * np.cos(2 * np.pi * (day - 25) / 365)             # 0 in late January, 1 in late July
    heat = np.clip(heat + _noise(rng, HOURS, 0.985, 0.08), 0, 1.15)
    cold = np.clip(np.cos(2 * np.pi * (day - 20) / 365), 0, 1) * np.clip(1 + _noise(rng, HOURS, 0.985, 0.6), 0, 2.2)
    afternoon = np.exp(-(((clock - 17 + 12) % 24 - 12) / 4.5) ** 2)
    morning = np.exp(-(((clock - 7 + 12) % 24 - 12) / 2.2) ** 2)
    evening = np.exp(-(((clock - 20 + 12) % 24 - 12) / 2.5) ** 2)
    work = np.where(day % 7 < 5, 1.0, 0.94)
    load = (0.40 + 0.05 * np.sin(np.pi * np.clip((clock - 5) / 18, 0, 1)) + heat ** 1.6 * (0.17 + 0.32 * afternoon) + cold * (0.07 + 0.06 * morning + 0.05 * evening)) * work
    load /= load.max()

    windy = 0.36 + 0.09 * np.cos(2 * np.pi * (day - 95) / 365) + 0.09 * np.cos(2 * np.pi * (clock - 1) / 24)
    wind = np.clip(windy + _noise(rng, HOURS, 0.97, 0.23), 0.01, 0.97)

    latitude, tilt = math.radians(31.0), np.radians(23.45) * np.sin(2 * np.pi * (day + 284 + 1) / 365)
    height = np.sin(latitude) * np.sin(tilt) + np.cos(latitude) * np.cos(tilt) * np.cos(2 * np.pi * (clock - 12.5) / 24)
    clear = np.clip(height, 0, None) ** 0.6                             # single-axis trackers: a flat top
    solar = np.clip(1.02 * clear * np.clip(0.86 + _noise(rng, HOURS, 0.95, 0.22), 0.1, 1.0), 0, 0.98)
    return {'load': load, 'wind': wind, 'solar': solar}


def site_shape(kind, load):
    """A site's load in p.u. of its peak."""
    h = np.arange(HOURS)
    if kind == 'data_center':
        cooling = np.interp(load, [load.min(), 1.0], [0.0, 1.0])
        return 0.90 + 0.10 * cooling
    if kind == 'system':
        return load
    if kind == 'day_shift':
        return np.where((h // 24 % 7 < 5) & (h % 24 >= 7) & (h % 24 < 18), 1.0, 0.25)
    return np.ones(HOURS)


def own_table(text):
    """{column: 8,760 values} of a pasted or loaded table with one header line; {} when there is none.

    A leap year's 8,784 rows lose 29 February. Columns that are not numbers (date, hour) are ignored.
    """
    lines = [line for line in str(text or '').lstrip('\ufeff').splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if not lines:
        return {}
    separator = max(';\t,', key=lines[0].count)
    table = list(csv.reader(io.StringIO('\n'.join(lines)), delimiter=separator))
    head, body = [c.strip() for c in table[0]], table[1:]
    if len(body) not in (HOURS, HOURS + 24):
        raise StudyError(f'The table of hourly values has {len(body):,} rows below its header. It needs one per hour of a year: 8,760, or 8,784 in a leap year.')
    out = {}
    for k, name in enumerate(head):
        cells = [number(row[k] if k < len(row) else None) for row in body]
        missing = sum(c is None for c in cells)
        if not name or missing > len(cells) / 2:
            continue
        if missing:
            first = next(i for i, c in enumerate(cells) if c is None)
            raise StudyError(f"The column '{name}' of the hourly table has no number in {missing} rows, the first in row {first + 2}.")
        values = np.array(cells, dtype=float)
        if len(values) > HOURS:
            leap = 24 * (31 + 28)
            values = np.concatenate([values[:leap], values[leap + 24:]])
        out[name.lower()] = values
    if not out:
        raise StudyError('The table of hourly values has no column with numbers.')
    return out
