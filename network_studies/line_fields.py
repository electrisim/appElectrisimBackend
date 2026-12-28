"""Magnetic and electric field near overhead lines and underground cables."""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows

ANGLE = {'a': 0.0, 'b': -120.0, 'c': 120.0, 'l1': 0.0, 'l2': -120.0, 'l3': 120.0}


def magnetic(points, wires):
    """RMS flux density (uT) at the points from (x, y, complex current A)."""
    out = np.zeros((len(points), 2), complex)
    for x, y, i in wires:
        dx, dy = points[:, 0] - x, points[:, 1] - y
        r2 = np.maximum(dx ** 2 + dy ** 2, 1e-6)
        out[:, 0] += -0.2 * i * dy / r2
        out[:, 1] += 0.2 * i * dx / r2
    return np.sqrt((np.abs(out) ** 2).sum(1))


def electric(points, wires):
    """RMS field strength (kV/m) from (x, y > 0, radius m, complex phase voltage kV); the earth is a mirror."""
    n = len(wires)
    p = np.array([[math.log(2 * wires[i][1] / wires[i][2]) if i == k else math.log(math.hypot(wires[i][0] - wires[k][0], wires[i][1] + wires[k][1]) / math.hypot(wires[i][0] - wires[k][0], wires[i][1] - wires[k][1])) for k in range(n)] for i in range(n)])
    charge = np.linalg.solve(p, np.array([w[3] for w in wires]))          # in units of 2 pi eps0
    out = np.zeros((len(points), 2), complex)
    for (x, y, _r, _u), q in zip(wires, charge):
        for at, sign in ((y, 1), (-y, -1)):
            dx, dy = points[:, 0] - x, points[:, 1] - at
            r2 = np.maximum(dx ** 2 + dy ** 2, 1e-6)
            out[:, 0] += sign * q * dx / r2
            out[:, 1] += sign * q * dy / r2
    return np.sqrt((np.abs(out) ** 2).sum(1))


def run(ctx):
    current, kv = ctx.num('current_a', 500.0, 0), ctx.num('voltage_kv', 0.0, 0)
    radius = ctx.num('diameter_mm', 25.0, 0.1) / 2000
    conductors = []
    for row in text_rows(ctx.params.get('conductors'), ('name', 'x', 'y', 'phase', 'current')):
        x, y = number(row['x']), number(row['y'])
        if x is None or y is None:
            if not conductors:
                continue
            raise StudyError(f"'{row['_line']}': write name; x (m); height (m, below ground negative); phase a, b, c or angle; current (A, empty: as above).")
        phase = row['phase'].lower()
        angle = ANGLE.get(phase, number(phase))
        earth = angle is None
        amps = number(row['current'], 0.0 if earth else current)
        conductors.append({'name': row['name'], 'x': x, 'y': y, 'angle': angle or 0.0, 'amps': amps, 'earth': earth})
    if not conductors:
        raise StudyError('Enter the conductors, one per line.')
    height, width = ctx.num('height_m', 1.0, 0, 50), ctx.num('width_m', 40.0, 1, 1000)
    x = np.linspace(-width, width, 401) + float(np.mean([c['x'] for c in conductors]))
    points = np.c_[x, np.full(len(x), height)]
    b = magnetic(points, [(c['x'], c['y'], c['amps'] * np.exp(1j * math.radians(c['angle']))) for c in conductors])
    above = [c for c in conductors if c['y'] > 0]
    e = electric(points, [(c['x'], c['y'], radius, 0 if c['earth'] else kv / math.sqrt(3) * np.exp(1j * math.radians(c['angle']))) for c in above]) if above and kv else None
    limit_b, limit_e = ctx.num('limit_ut', 100.0, 0.001), ctx.num('limit_kv_m', 5.0, 0.001)
    top = float(b.max())
    beyond = np.abs(x - np.mean([c['x'] for c in conductors]))[b > limit_b]
    bad = top > limit_b or (e is not None and float(e.max()) > limit_e)
    result = Result('Magnetic and Electric Field')
    text = f'Highest flux density {fmt(top, 2)} µT at {height:g} m above ground, {limit_b:g} µT allowed.'
    result.verdict('bad' if bad else 'good', text + ('' if e is None else f' Highest field strength {fmt(float(e.max()), 2)} kV/m of {limit_e:g} kV/m.'), f'The limit is kept from {fmt(float(beyond.max()), 1)} m away from the middle.' if len(beyond) else '')
    result.tile(f'{fmt(top, 2)} µT', 'highest flux density')
    if e is not None:
        result.tile(f'{fmt(float(e.max()), 2)} kV/m', 'highest field strength')
    result.chart(f'Flux density {height:g} m above ground', [{'name': 'flux density', 'x': x.tolist(), 'y': b.tolist()}], 'Distance (m)', 'µT (RMS)', limits=[{'axis': 'y', 'value': limit_b, 'label': 'limit'}] if top > 0.3 * limit_b else None)
    if e is not None:
        result.chart(f'Electric field {height:g} m above ground', [{'name': 'field strength', 'x': x.tolist(), 'y': e.tolist()}], 'Distance (m)', 'kV/m (RMS)', limits=[{'axis': 'y', 'value': limit_e, 'label': 'limit'}] if float(e.max()) > 0.3 * limit_e else None)
    middle = float(np.mean([c['x'] for c in conductors]))
    result.table('Values at a distance', [('d', 'Distance from the middle (m)', 0), ('b', 'Flux density (µT)', 3)] + ([('e', 'Field strength (kV/m)', 3)] if e is not None else []), [{'d': d, 'b': float(np.interp(middle + d, x, b)), **({'e': float(np.interp(middle + d, x, e))} if e is not None else {})} for d in (0, 1, 2, 5, 10, 15, 20, 30, 50, 100) if d <= width])
    result.note('Long, straight, parallel conductors; no shielding by screens, steel ducts or buildings. Enter the current of a cable screen as a conductor of its own.', 'Limits differ between countries and between the public and workers: enter the ones that apply to you. 100 µT and 5 kV/m (50 Hz) were the reference values for the public in the 1998 ICNIRP guideline; 200 µT in the one of 2010.')
    return result.done(b_max=top, e_max=None if e is None else float(e.max()))
