"""Thermal loading and ageing of an oil-filled transformer over a load cycle (exponential equations of IEC 60076-7)."""
from __future__ import annotations

import math

import numpy as np

from .cable_transient import DAY
from .common import Result, StudyError, fmt, number

# oil exponent x, winding exponent y, k11, k21, k22, oil and winding time constant (min), top oil rise, hot spot rise over oil (K)
COOLING = {'distribution': (0.8, 1.6, 1.0, 1.0, 2.0, 180.0, 4.0, 60.0, 23.0), 'onan': (0.8, 1.3, 0.5, 2.0, 2.0, 210.0, 10.0, 52.0, 26.0), 'onaf': (0.8, 1.3, 0.5, 2.0, 2.0, 150.0, 7.0, 52.0, 26.0), 'of': (1.0, 1.3, 1.0, 1.3, 1.0, 90.0, 7.0, 56.0, 22.0), 'od': (1.0, 2.0, 1.0, 1.0, 1.0, 90.0, 7.0, 49.0, 29.0)}


def temperatures(load, ambient, minutes, data, ratio):
    """Top oil and hot spot over time (after enough days), one value per minute step of the load."""
    x, y, k11, k21, k22, to, tw, d_oil, d_hot = data
    oil = d_oil * ((1 + ratio * float((load ** 2).mean())) / (1 + ratio)) ** x
    fast, slow = k21 * d_hot * float((load ** y).mean()), (k21 - 1) * d_hot * float((load ** y).mean())
    out = None
    for _day in range(8):
        o, h = np.empty(len(load)), np.empty(len(load))
        for k, (p, a) in enumerate(zip(load, ambient)):
            oil += minutes / (k11 * to) * (d_oil * ((1 + ratio * p * p) / (1 + ratio)) ** x - oil)
            fast += minutes / (k22 * tw) * (k21 * d_hot * p ** y - fast)
            slow += minutes / (to / k22) * ((k21 - 1) * d_hot * p ** y - slow)
            o[k], h[k] = a + oil, a + oil + fast - slow
        if out is not None and abs(o[-1] - out[0][-1]) < 0.01:
            out = o, h
            break
        out = o, h
    return out


def ageing(hot, upgraded):
    """Ageing rate, 1 = normal (98 degC, or 110 degC for thermally upgraded paper)."""
    return np.exp(15000 / 383 - 15000 / (hot + 273)) if upgraded else 2 ** ((hot - 98) / 6)


def _series(text, name, default, count):
    raw = str(text or '').replace(';', ' ').replace(',', ' ').split()
    values = [number(v) for v in raw]
    if any(v is None for v in values):
        raise StudyError(f'{name}: write numbers separated by spaces.')
    return np.array(values or default, float) if len(values) != 1 else np.full(count, values[0])


def run(ctx):
    data = list(COOLING.get(ctx.text('cooling', 'distribution'), COOLING['distribution']))
    for k, key in ((5, 'oil_min'), (6, 'winding_min'), (7, 'oil_rise'), (8, 'hot_rise')):
        data[k] = ctx.num(key, data[k], 0.1) or data[k]
    ratio = ctx.num('loss_ratio', 8.0, 0.1, 100)
    peak = ctx.num('peak_percent', 100.0, 1, 400) / 100
    day = _series(ctx.params.get('profile'), 'Load per hour', DAY, 24)
    if len(day) < 2 or day.min() < 0 or day.max() <= 0:
        raise StudyError('Enter the load of the day: at least two numbers, 1 = the highest load.')
    air = _series(ctx.params.get('ambient'), 'Air temperature', [20 + 5 * math.sin(math.pi * (h - 9) / 12) for h in range(24)], 24)
    clock = np.arange(1440)
    minute = 1.0
    shape = np.interp(clock, (np.arange(len(day)) + 0.5) * 1440 / len(day), day / day.max(), period=1440)
    ambient = np.interp(clock, (np.arange(len(air)) + 0.5) * 1440 / len(air), air, period=1440)
    upgraded = ctx.flag('upgraded', False)
    limit_hot, limit_oil = ctx.num('limit_hot', 120.0, 60, 200), ctx.num('limit_oil', 105.0, 50, 150)

    def state(factor):
        oil, hot = temperatures(shape * factor, ambient, minute, data, ratio)
        return oil, hot, float(ageing(hot, upgraded).mean())
    oil, hot, rate = state(peak)

    def most(test):
        low, high = 0.1, 3.0
        while high - low > 2e-3:
            middle = (low + high) / 2
            low, high = (middle, high) if test(*state(middle)) else (low, middle)
        return low
    normal = most(lambda o, h, r: r <= 1 and h.max() <= limit_hot and o.max() <= limit_oil)
    thermal = most(lambda o, h, r: h.max() <= limit_hot and o.max() <= limit_oil)
    life = 180000 if upgraded else ctx.num('life_h', 180000, 1000)
    bad = hot.max() > limit_hot or oil.max() > limit_oil
    result = Result('Transformer Loading and Ageing')
    result.verdict('bad' if bad or rate > 1 else 'good', (f'Too hot: the hot spot reaches {fmt(hot.max(), 0)} °C and the oil {fmt(oil.max(), 0)} °C.' if bad else f'The hot spot reaches {fmt(hot.max(), 0)} °C, {limit_hot:g} °C are allowed.') + f' The insulation ages {fmt(rate, 2)} times as fast as normal.',
                   f'With this daily load the transformer can carry {fmt(100 * normal, 0)} % at the peak without losing life, and {fmt(100 * thermal, 0)} % within the temperature limits.')
    result.tile(f'{fmt(hot.max(), 0)} °C', 'hot spot')
    result.tile(f'{fmt(oil.max(), 0)} °C', 'top oil')
    result.tile(fmt(rate, 2), 'ageing rate (1 = normal)')
    result.tile(f'{fmt(100 * normal, 0)} %', 'peak load with normal ageing')
    hours = (clock[::15] / 60).tolist()
    result.chart('Temperatures over the day', [{'name': 'hot spot', 'x': hours, 'y': hot[::15].tolist()}, {'name': 'top oil', 'x': hours, 'y': oil[::15].tolist()}, {'name': 'air', 'x': hours, 'y': ambient[::15].tolist()}], 'Hour', '°C', limits=[{'axis': 'y', 'value': limit_hot, 'label': 'hot spot limit'}] if hot.max() > 0.6 * limit_hot else None)
    table = []
    for factor in (0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
        o, h, r = state(factor)
        table.append({'p': 100 * factor, 'hot': h.max(), 'oil': o.max(), 'rate': r, 'years': min(life / 8760 / max(r, 1e-9), 200), '_tone': 'bad' if h.max() > limit_hot or o.max() > limit_oil else ''})
    result.table('Peak load and ageing', [('p', 'Peak load (%)', 0), ('hot', 'Hot spot (°C)', 0), ('oil', 'Top oil (°C)', 0), ('rate', 'Ageing rate', 2), ('years', 'Life at this rate (years, 200 at most)', 0)], table)
    result.note(f'Exponential equations of IEC 60076-7 with the usual constants for this cooling: rated top oil rise {data[7]:g} K, hot spot {data[8]:g} K above the oil. The heat-run test report gives the real ones.', 'Bushings, tap changer and cable connections may set a lower limit.', f'Normal life {life:g} h. Moisture and oxygen in the oil shorten it.')
    return result.done(hot=float(hot.max()), oil=float(oil.max()), rate=rate, normal=normal, thermal=thermal)
