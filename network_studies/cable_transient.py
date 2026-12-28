"""Temperature of a buried cable over time: daily load cycle and overload for some hours (method of IEC 60853)."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import expi

from .common import Result, StudyError, fmt, number

DAY = [0.55, 0.5, 0.48, 0.47, 0.48, 0.55, 0.68, 0.8, 0.88, 0.92, 0.95, 0.97, 0.96, 0.94, 0.92, 0.92, 0.95, 1.0, 1.0, 0.97, 0.92, 0.84, 0.72, 0.62]


def attainment(hours, depth, diameter, diffusivity, tau_h):
    """Share of the final rise after ``hours``: (cable itself, soil around it)."""
    t = np.maximum(np.asarray(hours, float), 1e-9) * 3600
    soil = (-expi(-diameter ** 2 / (16 * t * diffusivity)) + expi(-depth ** 2 / (t * diffusivity))) / (2 * math.log(4 * depth / diameter))
    return 1 - np.exp(-np.asarray(hours, float) / tau_h), np.clip(soil, 0, 1)


def run(ctx):
    rated, hot, ambient = ctx.num('rated_a', 600.0, 1), ctx.num('max_c', 90.0, 30, 200), ctx.num('ambient_c', 15.0, -20, 50)
    emergency = ctx.num('emergency_c', 105.0, 30, 300)
    depth, diameter = ctx.num('depth_m', 1.0, 0.1, 50), ctx.num('cable_mm', 70.0, 5) / 1000
    rho, group = ctx.num('soil_rho', 1.0, 0.1, 10), ctx.text('group', 'three') == 'three'
    share = ctx.num('soil_percent', 60.0, 1, 99) / 100
    tau, alpha = ctx.num('cable_h', 1.5, 0.01, 100), {'copper': 0.00393, 'aluminium': 0.00403}.get(ctx.text('conductor', 'copper'), 0.00393)
    diffusivity = ctx.num('diffusivity', None, 0.01, 5)
    diffusivity = (diffusivity or 0.468 / rho ** 0.8) * 1e-6
    if hot <= ambient:
        raise StudyError('The highest conductor temperature must be above the soil temperature.')
    size = diameter * (2.15 if group else 1)
    text = str(ctx.params.get('profile') or '').replace(';', ' ').replace(',', ' ').split()
    day = [number(v) for v in text] or DAY
    if any(v is None or v < 0 for v in day) or not 2 <= len(day) <= 96:
        raise StudyError('Enter the load of the day as 2 to 96 numbers (1 = the highest load).')
    width = 24 / len(day)
    load = np.array(day) / max(day)
    rise = hot - ambient

    def response(hours):
        own, soil = attainment(hours, depth, size, diffusivity, tau)
        return (1 - share) * own + share * soil

    def follow(currents, start_flat=None, step=width):
        """Conductor temperature at the end of every step for currents in A, after a long time at ``start_flat``."""
        n = len(currents)
        unit = response(np.arange(1, n + 1) * step)
        unit = np.diff(np.r_[0, unit])
        base = (start_flat or 0) / rated
        heat, out = np.zeros(n), np.zeros(n)
        for k in range(n):
            before = out[k - 1] if k else rise * base ** 2
            heat[k] = (currents[k] / rated) ** 2 * (1 + alpha * (before + ambient - 20)) / (1 + alpha * (hot - 20))
            out[k] = rise * (base ** 2 + float(((heat[:k + 1] - base ** 2) * unit[:k + 1][::-1]).sum()))
        return out + ambient
    # the same day for ten days: what the soil keeps from earlier shows up in the last one
    loss = float((load ** 2).mean())

    def peak(factor):
        flat = math.sqrt(loss) * factor * rated
        return float(follow(np.tile(load, 6) * factor * rated, flat)[-len(day):].max())
    low, high = 0.5, 3.0
    while high - low > 1e-3:
        middle = (low + high) / 2
        low, high = (middle, high) if peak(middle) <= hot else (low, middle)
    cyclic = low
    hours = ctx.num('overload_h', 6.0, 0.1, 500)
    before = ctx.num('preload_percent', 70.0, 0, 100) / 100 * rated
    steps = 60
    low, high = rated * 0.5, rated * 6
    while high - low > 0.5:
        middle = (low + high) / 2
        low, high = (middle, high) if follow(np.full(steps, middle), before, hours / steps)[-1] <= emergency else (low, middle)
    overload = low
    result = Result('Cable Rating over Time')
    result.verdict('info', f'With this daily load the cable carries {fmt(cyclic * rated, 0)} A at the peak, {fmt(100 * (cyclic - 1), 0)} % more than with constant load.', f'After {fmt(100 * before / rated, 0)} % load it can carry {fmt(overload, 0)} A for {hours:g} hours up to {emergency:g} °C.')
    result.tile(fmt(cyclic, 3), 'cyclic rating factor M')
    result.tile(f'{fmt(overload, 0)} A', f'for {hours:g} h after {fmt(100 * before / rated, 0)} % load')
    result.tile(fmt(loss, 3), 'loss factor of the day')
    course = follow(np.tile(load, 6) * cyclic * rated, math.sqrt(loss) * cyclic * rated)[-len(day):]
    clock = [width * (k + 1) for k in range(len(day))]
    result.chart('Conductor temperature over the day at the cyclic rating', [{'name': 'conductor', 'x': clock, 'y': course.tolist()}], 'Hour', '°C', limits=[{'axis': 'y', 'value': hot, 'label': 'allowed'}])
    spans = [0.5, 1, 2, 4, 6, 12, 24, 72, 168]
    table = []
    for h in spans:
        row = {'h': h}
        for name, share_before in (('p50', .5), ('p70', .7), ('p100', 1.0)):
            low, high = rated * 0.5, rated * 8
            while high - low > 1:
                middle = (low + high) / 2
                low, high = (middle, high) if follow(np.full(40, middle), share_before * rated, h / 40)[-1] <= emergency else (low, middle)
            row[name] = low
        table.append(row)
    result.table(f'Overload up to {emergency:g} °C (A)', [('h', 'Hours', 1), ('p50', 'after 50 % load', 0), ('p70', 'after 70 % load', 0), ('p100', 'after 100 % load', 0)], table)
    result.note(f'Continuous rating {rated:g} A at {hot:g} °C, for example from Cable Current Rating (IEC 60287).', f'{fmt(100 * share, 0)} % of the temperature rise is taken to lie in the soil and the rest in the cable (time constant {tau:g} h). Diffusivity of the soil {fmt(diffusivity * 1e6, 2)}·10⁻⁶ m²/s.', 'The resistance of the conductor follows its temperature. Drying of the soil is not included.')
    return result.done(cyclic=cyclic, overload=overload, loss_factor=loss)
