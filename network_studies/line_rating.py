"""Weather-dependent rating of overhead lines: steady-state heat balance of the conductor (method of IEEE 738)."""
from __future__ import annotations

import math

from .common import Result, StudyError, fmt


def ampacity(t_air, t_cond, wind, angle_deg, diameter, r_tc, emissivity, absorptivity, sun, altitude=0.0):
    """Current in A. Diameter in m, resistance at the conductor temperature in ohm/m, wind in m/s, sun in W/m2."""
    film = (t_air + t_cond) / 2
    density = (1.293 - 1.525e-4 * altitude + 6.379e-9 * altitude ** 2) / (1 + 0.00367 * film)
    viscosity = 1.458e-6 * (film + 273) ** 1.5 / (film + 383.4)
    conductivity = 2.424e-2 + 7.477e-5 * film - 4.407e-9 * film ** 2
    dt = t_cond - t_air
    if dt <= 0:
        return 0.0
    reynolds = diameter * density * wind / viscosity
    angle = math.radians(angle_deg)
    k_angle = 1.194 - math.cos(angle) + 0.194 * math.cos(2 * angle) + 0.368 * math.sin(2 * angle)
    forced = max(1.01 + 1.35 * reynolds ** 0.52, 0.754 * reynolds ** 0.6) * k_angle * conductivity * dt
    still = 3.645 * density ** 0.5 * diameter ** 0.75 * dt ** 1.25
    radiated = 17.8 * diameter * emissivity * (((t_cond + 273) / 100) ** 4 - ((t_air + 273) / 100) ** 4)
    gained = absorptivity * sun * diameter
    heat = max(forced, still) + radiated - gained
    return math.sqrt(heat / r_tc) if heat > 0 else 0.0


def run(ctx):
    ctx.require_network('Weather-dependent line rating')
    net = ctx.net
    ctx.solve()
    air, wind, angle, sun = ctx.num('air_c', 25.0, -50, 60), ctx.num('wind_ms', 0.6, 0, 40), ctx.num('wind_angle', 90.0, 0, 90), ctx.num('sun_w', 1000.0, 0, 1400)
    hot, eps, alpha, altitude = ctx.num('conductor_c', 80.0, 30, 250), ctx.num('emissivity', 0.5, 0.1, 1), ctx.num('absorptivity', 0.5, 0.1, 1), ctx.num('altitude_m', 0.0, 0, 5000)
    diameter = ctx.num('diameter_mm', 0.0, 0)
    base = dict(t_air=ctx.num('rated_air_c', 35.0, -50, 60), wind=ctx.num('rated_wind_ms', 0.6, 0, 40), sun=ctx.num('rated_sun_w', 900.0, 0, 1400))
    chosen = ctx.elements_from('line_ids', 'line')
    rows = []
    for i in net.line.index[net.line.in_service.astype(bool)]:
        row = net.line.loc[i]
        if str(row.type).lower() == 'cs' or (chosen and i not in chosen):
            continue
        r20 = float(row.r_ohm_per_km) / 1000
        if r20 <= 0:
            continue
        # without an entered diameter: from the resistance, aluminium stranded with 75 % fill
        d = diameter / 1000 if diameter else math.sqrt(0.0287e-6 / r20 / 0.75 * 4 / math.pi)
        r_hot = r20 * (1 + 0.00403 * (hot - 20))
        rated = ampacity(base['t_air'], hot, base['wind'], 90, d, r_hot, eps, alpha, base['sun'], altitude)
        now = ampacity(air, hot, wind, angle, d, r_hot, eps, alpha, sun, altitude)
        if rated <= 0:
            continue
        factor = now / rated
        amps = float(net.res_line.i_ka.at[i]) * 1000
        limit = 1000 * float(row.max_i_ka * row.df * row.parallel)
        rows.append({'line': ctx.name('line', i), 'd': 1000 * d, 'amps': amps, 'limit': limit, 'new': limit * factor, 'factor': factor, 'before': 100 * amps / limit, 'after': 100 * amps / (limit * factor) if factor else None, '_tone': 'bad' if not factor or amps > limit * factor else None, **ctx.row_ref('line', i)})
    if not rows:
        raise StudyError('There is no overhead line in service. Set the type of the lines to "ol".')
    rows.sort(key=lambda r: -(r['after'] or 1e9))
    over = [r for r in rows if r['_tone']]
    result = Result('Weather-Dependent Line Rating')
    change = 100 * (rows[0]['factor'] - 1)
    result.verdict('bad' if over else 'good', f"In this weather the lines carry {fmt(abs(change), 1)} % {'more' if change >= 0 else 'less'} than their rating.", f"{len(over)} lines are overloaded, first {over[0]['line']}." if over else f"Highest loading: {fmt(rows[0]['after'], 1)} % ({rows[0]['line']}).")
    winds = [0.25 * k for k in range(0, 41)]
    d = rows[0]['d'] / 1000
    r_hot = 0.0287e-6 / (0.75 * math.pi / 4 * d ** 2) * (1 + 0.00403 * (hot - 20))
    result.chart(f"Rating of {rows[0]['line']} against the wind", [{'name': f'{t:g} °C', 'x': winds, 'y': [rows[0]['limit'] * ampacity(t, hot, w, angle, d, r_hot, eps, alpha, sun, altitude) / max(1e-9, ampacity(base['t_air'], hot, base['wind'], 90, d, r_hot, eps, alpha, base['sun'], altitude)) for w in winds]} for t in (air - 15, air, air + 15) if t < hot], 'Wind speed (m/s)', 'A', note='At three air temperatures.')
    result.table('Lines', [('line', 'Line'), ('d', 'Diameter (mm)', 1), ('limit', 'Rating in the diagram (A)', 0), ('factor', 'Weather factor', 3), ('new', 'Rating now (A)', 0), ('amps', 'Current (A)', 0), ('before', 'Loading before (%)', 1), ('after', 'Loading now (%)', 1)], rows)
    for r in rows:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"{fmt(r['new'], 0)} A in this weather", 'bad' if r['_tone'] else 'info')
    result.note(f"The rating in the diagram is taken to belong to {base['t_air']:g} °C, {base['wind']:g} m/s and {base['sun']:g} W/m². Conductor at most {hot:g} °C.", '' if diameter else 'No diameter entered: estimated from the resistance of each line.', 'Steady state. Sag and the weather along the whole line are not checked.')
    return result.done(factors={r['line']: r['factor'] for r in rows})
