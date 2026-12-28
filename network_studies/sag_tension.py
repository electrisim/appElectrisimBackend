"""Sag and tension of an overhead line in any weather: change of state of a catenary over the ruling span."""
from __future__ import annotations

import math

from scipy.optimize import brentq

from .common import Result, StudyError, fmt, number, text_rows

G = 9.81


def loads(mass, diameter, wind, ice):
    """Weight with ice, wind force and their sum in N/m. Wind in Pa, ice thickness in mm (density 900 kg/m3)."""
    d = diameter + 2 * ice
    down = mass * G + 900 * G * math.pi / 4 * (d ** 2 - diameter ** 2) * 1e-6
    across = wind * d * 1e-3
    return down, across, math.hypot(down, across)


def length(h, w, span):
    """Length of the catenary with horizontal tension h."""
    return 2 * h / w * math.sinh(w * span / (2 * h))


def sag(h, w, span):
    return h / w * (math.cosh(w * span / (2 * h)) - 1)


def tension_in(state, reference, span, area, e_modulus, alpha):
    """Horizontal tension (N) at (temperature, load N/m) from a known (temperature, load, tension)."""
    t2, w2 = state
    t1, w1, h1 = reference
    ea = e_modulus * 1e3 * area
    # length without any tension at the reference temperature
    free = length(h1, w1, span) / (1 + h1 / ea)

    def gap(h):
        return length(h, w2, span) - free * (1 + alpha * (t2 - t1) + h / ea)
    low, high = w2 * span / 20, 1e7
    if gap(low) < 0:
        return low
    return brentq(gap, low, high, xtol=1e-3)


def run(ctx):
    mass, diameter, area = ctx.num('mass_kg_m', 0.976, 0.001), ctx.num('diameter_mm', 21.8, 1), ctx.num('area_mm2', 281.0, 1)
    e_modulus, alpha, strength = ctx.num('e_gpa', 77.0, 1), ctx.num('alpha', 18.9, 0.1) * 1e-6, ctx.num('strength_kn', 85.0, 0.1) * 1000
    spans = [number(v) for v in str(ctx.params.get('spans') or '300').replace(';', ' ').replace(',', ' ').split()]
    spans = [s for s in spans if s]
    if not spans or min(spans) <= 5:
        raise StudyError('Enter the spans in metres, separated by spaces.')
    ruling = math.sqrt(sum(s ** 3 for s in spans) / sum(spans))
    height, clearance = ctx.num('height_m', 18.0, 0), ctx.num('clearance_m', 7.0, 0)
    t0 = ctx.num('string_c', 15.0, -60, 60)
    typed = ctx.num('string_kn', None, 0.01)
    h0 = typed * 1000 if typed else strength * ctx.num('string_percent', 18.0, 1, 60) / 100
    bare = loads(mass, diameter, 0, 0)[2]
    reference = (t0, bare, h0)
    creep = ctx.num('creep_k', 0.0, 0, 60)         # creep lengthens the conductor as if it were warmer
    cases = []
    for row in text_rows(ctx.params.get('cases') or 'Hot; 80; 0; 0\nEveryday; 15; 0; 0\nCold; -20; 0; 0\nIce; -5; 0; 15\nWind; 15; 500; 0\nIce and wind; -5; 200; 10', ('name', 't', 'wind', 'ice')):
        t, wind, ice = number(row['t']), number(row['wind'], 0.0, 0), number(row['ice'], 0.0, 0)
        if t is None:
            if not cases:
                continue
            raise StudyError(f"'{row['_line']}': write name; temperature; wind pressure (Pa); ice (mm).")
        cases.append((row['name'], t, wind, ice))
    longest = max(spans)
    rows = []
    for name, t, wind, ice in cases:
        down, across, total = loads(mass, diameter, wind, ice)
        h = tension_in((t + creep, total), reference, ruling, area, e_modulus, alpha)
        slope = sag(h, total, longest)
        top = h + total * slope
        vertical = slope * down / total
        rows.append({'name': name, 't': t, 'wind': wind, 'ice': ice, 'h': h / 1000, 'top': top / 1000, 'percent': 100 * top / strength, 'sag': vertical, 'swing': math.degrees(math.atan2(across, down)), 'ground': height - vertical if height else None, '_h': h, '_w': down})
    most = ctx.num('max_percent', 40.0, 1, 100)
    low = min(rows, key=lambda r: r['ground'] if height else -r['sag'])
    strong = max(rows, key=lambda r: r['percent'])
    problems = []
    if height and low['ground'] < clearance:
        problems.append(f"the conductor comes down to {fmt(low['ground'], 2)} m ({low['name']}), {clearance:g} m are needed")
    if strong['percent'] > most:
        problems.append(f"the tension reaches {fmt(strong['percent'], 1)} % of the strength ({strong['name']}), {most:g} % are allowed")
    for r in rows:
        r['_tone'] = 'bad' if (height and r['ground'] < clearance) or r['percent'] > most else ''
    result = Result('Sag and Tension')
    result.verdict('bad' if problems else 'good', ('Not all limits are kept: ' + '; '.join(problems) + '.') if problems else f"All limits are kept. Largest sag {fmt(max(r['sag'] for r in rows), 2)} m, highest tension {fmt(strong['percent'], 1)} % of the strength.")
    result.tile(f'{fmt(ruling, 1)} m', 'ruling span')
    if height:
        result.tile(f"{fmt(low['ground'], 2)} m", f"smallest height above ground ({low['name']})")
    result.tile(f"{fmt(strong['top'], 1)} kN", f"highest tension ({strong['name']})")
    series = []
    for r in rows[:8]:
        x = [longest * k / 60 for k in range(61)]
        ends = r['_h'] / r['_w'] * math.cosh(r['_w'] * longest / (2 * r['_h']))
        series.append({'name': r['name'], 'x': x, 'y': [height - (ends - r['_h'] / r['_w'] * math.cosh(r['_w'] * (v - longest / 2) / r['_h'])) * r['sag'] / max(sag(r['_h'], r['_w'], longest), 1e-9) for v in x]})
    result.chart(f'Conductor in the longest span ({longest:g} m)', series, 'm', 'Height (m)', limits=[{'axis': 'y', 'value': clearance, 'label': 'needed clearance'}] if height else None)
    result.table('States', [('name', 'State'), ('t', '°C', 0), ('wind', 'Wind (Pa)', 0), ('ice', 'Ice (mm)', 0), ('h', 'Horizontal tension (kN)', 2), ('top', 'At the support (kN)', 2), ('percent', '% of strength', 1), ('sag', 'Vertical sag (m)', 2), ('swing', 'Swing (deg)', 1), ('ground', 'Height above ground (m)', 2)], [{k: v for k, v in r.items() if k[:2] not in ('_h', '_w')} for r in rows])
    temperatures = list(range(-20, 45, 5))
    table = []
    for t in temperatures:
        h = tension_in((t, bare), (t0, bare, h0), ruling, area, e_modulus, alpha)
        table.append({'t': t, 'h': h / 1000, **{f's{k}': sag(h, bare, s) for k, s in enumerate(spans[:12])}})
    result.table('Stringing table (new conductor, no wind)', [('t', '°C', 0), ('h', 'Tension (kN)', 2)] + [(f's{k}', f'Sag of {s:g} m (m)', 2) for k, s in enumerate(spans[:12])], table)
    result.note('Every span of a section between two tension towers has the horizontal tension of the ruling span. Supports at equal height.', 'The conductor stretches elastically with one modulus; long-term creep enters as a rise of temperature.', 'Which loads count together is set by your national line standard.')
    return result.done(states={r['name']: [r['h'], r['sag']] for r in rows}, ruling=ruling)
