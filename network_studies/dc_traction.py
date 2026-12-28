"""DC railway supply: runs trains along the line, then solves the contact line with substations, trains and rail return."""
from __future__ import annotations

import numpy as np

from .common import Result, StudyError, fmt, number, plural, text_rows

LIMITS = {600: (400, 720), 750: (500, 900), 1500: (1000, 1800), 3000: (2000, 3600)}


def train_run(stops, dwell, train, dt=1.0):
    """One trip over the stops (km). Returns arrays of position (km), speed (m/s) and electric power (MW, negative: braking)."""
    mass, vmax, acc, brake, p_max, aux, eta, regen = train
    inertia = mass * 1.08
    where, speed, power = [], [], []
    direction = 1 if stops[-1] > stops[0] else -1
    v = 0.0
    for k, target in enumerate(stops):
        if k == 0:
            where += [target] * int(dwell / dt)
            speed += [0.0] * int(dwell / dt)
            power += [aux] * int(dwell / dt)
            continue
        x, goal = stops[k - 1] * 1000, target * 1000
        for _ in range(20000):
            left = abs(goal - x)
            drag = mass * 9.81e-3 * (1.5 + 0.0006 * (3.6 * v) ** 2)              # kN: 1.5 N/kN and a part that grows with the square of the speed
            if v * v / (2 * brake) >= left - v * dt:
                force = -min(brake, v * v / (2 * max(left, 0.5))) * inertia
            elif v < vmax / 3.6 - 0.05:
                force = min(acc * inertia + drag, p_max * 1000 / max(v, 1.0)) - drag
            else:
                force = 0.0
            pull = force + drag
            new = max(0.0, v + force / inertia * dt)
            x += direction * min((v + new) / 2 * dt, left)
            mean = (v + new) / 2
            if pull > 0:
                electric = pull * mean / 1000 / eta
            else:
                electric = pull * mean / 1000 * eta * regen
            v = new
            where.append(x / 1000)
            speed.append(v)
            power.append(electric + aux)
            if left <= max(0.6, v * dt) and v < 1.5 or left < 0.05:
                break
        v = 0.0
        where[-1] = target
        if k < len(stops) - 1:
            where += [target] * int(dwell / dt)
            speed += [0.0] * int(dwell / dt)
            power += [aux] * int(dwell / dt)
    return np.array(where), np.array(speed), np.array(power)


def solve(substations, trains, r_line, r_rail, low, high):
    """Voltages at the trains (V), currents of the substations (A). ``trains``: [(km, W)]; rail and contact line in series."""
    places = sorted({s['km'] for s in substations} | {t[0] for t in trains})
    at = {km: k for k, km in enumerate(places)}
    n = len(places)
    y0 = np.zeros((n, n))
    for a, b in zip(places[:-1], places[1:]):
        g = 1 / max((r_line + r_rail) * (b - a), 1e-6)
        i, k = at[a], at[b]
        y0[i, i] += g
        y0[k, k] += g
        y0[i, k] -= g
        y0[k, i] -= g
    v = np.full(n, max(s['volts'] for s in substations) * 1.0)

    def drawn(watts, u):
        """Current of a train and its slope over the voltage."""
        def amps(x):
            x = max(x, 1.0)
            if watts >= 0:
                # below the lowest voltage a train takes less and less current
                return watts / max(x, low) * min(1.0, max(0.0, (x - 0.5 * low) / (0.5 * low)))
            # near the highest voltage a braking train sends less back; its resistors take the rest and would
            # even draw current above that voltage
            return watts / max(x, low) * min(1.0, max(-1.0, (high - x) / (0.05 * high)))
        return amps(u), (amps(u + 0.5) - amps(u - 0.5))
    for turn in range(200):
        balance, slope = y0 @ v + 1e-6 * v, y0 + 1e-6 * np.eye(n)
        for s in substations:
            k = at[s['km']]
            if s['inverter'] or v[k] <= s['volts']:             # a rectifier does not take power back
                balance[k] += (v[k] - s['volts']) / s['ohm']
                slope[k, k] += 1 / s['ohm']
        for km, watts in trains:
            k = at[km]
            i, di = drawn(watts, v[k])
            balance[k] += i
            slope[k, k] += di
        step = np.linalg.solve(slope, -balance)
        size = np.abs(step).max()
        # ever smaller steps: the limits of the trains are sharp bends
        reach = 0.08 * high * max(0.02, 0.97 ** turn)
        v = np.clip(v + step * min(1.0, reach / max(size, 1e-9)), 0.0, 1.5 * high)
        if size < 1e-3:
            break
    amps = np.array([(s['volts'] - v[at[s['km']]]) / s['ohm'] if s['inverter'] or v[at[s['km']]] <= s['volts'] else 0.0 for s in substations])
    return np.array([v[at[t[0]]] for t in trains]), amps, v


def run(ctx):
    nominal = int(ctx.num('nominal_v', 1500))
    low, high = LIMITS.get(nominal, (0.67 * nominal, 1.2 * nominal))
    substations = []
    for row in text_rows(ctx.params.get('substations'), ('name', 'km', 'volts', 'mohm', 'inverter')):
        km, volts, mohm = number(row['km']), number(row['volts']), number(row['mohm'])
        if km is None:
            if not substations:
                continue
            raise StudyError(f"'{row['_line']}': write name; km; no-load voltage; internal resistance (mΩ); yes if it can feed back.")
        substations.append({'name': row['name'], 'km': km, 'volts': volts or 1.08 * nominal, 'ohm': (mohm or 20) / 1000, 'inverter': row['inverter'].lower() in ('yes', 'true', '1')})
    if not substations:
        raise StudyError('Enter the substations, one per line.')
    stops = sorted(v for v in (number(x) for x in str(ctx.params.get('stops') or '').replace(';', ' ').replace(',', ' ').split()) if v is not None)
    if len(stops) < 2:
        raise StudyError('Enter the stations in km, at least two.')
    train = (ctx.num('mass_t', 200.0, 1), ctx.num('vmax_kmh', 100.0, 5, 400), ctx.num('acceleration', 0.9, 0.05, 3), ctx.num('braking', 0.9, 0.05, 3), ctx.num('power_mw', 2.4, 0.01), ctx.num('auxiliary_kw', 150.0, 0) / 1000, ctx.num('efficiency_percent', 87.0, 10, 100) / 100, ctx.num('regeneration_percent', 90.0, 0, 100) / 100)
    dwell, headway = ctx.num('dwell_s', 30.0, 0, 600), int(ctx.num('headway_s', 300, 30, 7200))
    r_line, r_rail = ctx.num('line_mohm_km', 40.0, 0.1) / 1000, ctx.num('rail_mohm_km', 15.0, 0) / 1000
    there = train_run(stops, dwell, train)
    back = train_run(stops[::-1], dwell, train)
    offset = int(ctx.num('offset_s', headway / 2, 0, 7200))
    every = max(1, int(headway // 300) + 1)
    moments = np.arange(0, headway, every)
    volts_low, volts_high, amps, worst = [], [], [], None
    profile = {}
    for m in moments:
        trains = []
        for (x, _v, p), shift in ((there, 0), (back, offset)):
            k = (m + shift) % headway
            while k < len(x):
                trains.append((round(float(x[k]), 4), 1e6 * float(p[k])))
                k += headway
        u, i, _all = solve(substations, trains, r_line, r_rail, low, high)
        amps.append(i)
        volts_low.append(float(u.min()) if len(u) else nominal)
        volts_high.append(float(u.max()) if len(u) else nominal)
        for (km, _w), value in zip(trains, u):
            slot = round(km * 4) / 4
            profile[slot] = min(profile.get(slot, 1e9), float(value))
        if len(u) and (worst is None or u.min() < worst[0]):
            worst = (float(u.min()), trains[int(np.argmin(u))][0], int(m))
    amps = np.array(amps)
    minimum = min(volts_low)
    energy = [float(np.clip(p, 0, None).sum()) / 3600 for _x, _v, p in (there, back)]
    braked = [float(-np.clip(p, None, 0).sum()) / 3600 for _x, _v, p in (there, back)]
    supplied = sum(float((s['volts'] * a).mean()) for s, a in zip(substations, np.clip(amps, 0, None).T)) / 1e6
    ok = minimum >= low and max(volts_high) <= high
    result = Result('DC Railway Supply')
    result.verdict('good' if ok else 'bad', f'The voltage at the trains stays between {fmt(minimum, 0)} and {fmt(max(volts_high), 0)} V; {low:g} to {high:g} V are allowed.' if ok else f'The voltage at a train falls to {fmt(minimum, 0)} V at km {fmt(worst[1], 2)}, below {low:g} V.' if minimum < low else f'The voltage rises to {fmt(max(volts_high), 0)} V, above {high:g} V.', '' if ok else 'Another substation, a longer interval between trains, a parallel feeder or less internal resistance help.')
    trip = len(there[0]) / 60
    result.tile(f'{fmt(minimum, 0)} V', 'lowest voltage at a train')
    result.tile(f'{fmt(trip, 1)} min', 'time for one trip')
    result.tile(f'{fmt(1000 * sum(energy) / 2 / (stops[-1] - stops[0]), 1)} kWh/km', 'energy taken by a train')
    result.tile(f'{fmt(supplied, 2)} MW', 'mean power of all substations')
    places = sorted(profile)
    result.chart('Lowest voltage along the line', [{'name': 'at the trains', 'x': places, 'y': [profile[p] for p in places]}], 'km', 'V', limits=[{'axis': 'y', 'value': low, 'label': 'lowest allowed'}])
    result.chart('Speed of one trip', [{'name': 'speed', 'x': there[0][::2].tolist(), 'y': (3.6 * there[1][::2]).tolist()}], 'km', 'km/h')
    result.chart('Power of one trip', [{'name': 'train', 'x': [k / 60 for k in range(0, len(there[2]), 2)], 'y': there[2][::2].tolist()}], 'Minutes', 'MW')
    result.table('Substations', [('name', 'Substation'), ('km', 'km', 2), ('mean', 'Mean current (A)', 0), ('rms', 'RMS current (A)', 0), ('peak', 'Peak current (A)', 0), ('power', 'Mean power (MW)', 2)], [{'name': s['name'], 'km': s['km'], 'mean': float(a.mean()), 'rms': float(np.sqrt((a ** 2).mean())), 'peak': float(a.max()), 'power': float((s['volts'] * a).mean()) / 1e6} for s, a in zip(substations, amps.T)])
    result.note(f'{plural(len(moments), "moment")} of one interval of {headway} s, trains in both directions, the other direction shifted by {offset} s.', f'A braking train could return {fmt(1000 * sum(braked) / 2, 0)} kWh a trip; it returns only what other trains can use at up to {high:g} V.', 'Level track and the usual running resistance; both tracks share one contact line system. Rail potential, stray currents and AC railways are not included.')
    return result.done(minimum=minimum, trip_min=trip, energy=energy, peak=[float(a.max()) for a in amps.T], supplied=supplied)
