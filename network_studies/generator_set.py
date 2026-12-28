"""Generator set taking load in steps: start-up, frequency and voltage dips, recovery (classes of ISO 8528-5)."""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows

# class: frequency dip %, voltage dip %, frequency recovery s, voltage recovery s
CLASSES = {'G1': (15.0, 25.0, 10.0, 10.0), 'G2': (10.0, 20.0, 5.0, 6.0), 'G3': (7.0, 15.0, 3.0, 4.0)}


def simulate(steps, rating, data, f, seconds, dt=0.002):
    """Per unit speed and voltage. ``steps``: [(s, kW, kvar, start kVA, start power factor, run-up s)]."""
    n = int(seconds / dt) + 1
    t = np.arange(n) * dt
    speed, volts, power, demand = np.ones(n), np.ones(n), np.zeros(n), np.zeros(n)
    w, valve, torque, integral, held, boost = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    limit = data['limit']
    for k in range(1, n):
        p = q = 0.0
        for at, kw, kvar, start, factor, run_up in steps:
            if t[k] < at:
                continue
            since = t[k] - at
            if start and since < run_up:
                # a motor is an impedance until it is close to its speed
                left = 1 - 0.8 * max(0, since / run_up - 0.8) / 0.2
                p += start * factor * left * volts[k - 1] ** 2
                q += start * math.sqrt(1 - factor ** 2) * left * volts[k - 1] ** 2
            else:
                p += kw
                q += kvar
        p, q = p / rating, q / rating
        # voltage behind the transient reactance; the regulator restores the flux with its own time constant
        inner = 1 + held
        x = data['xd1']
        inside = max(inner ** 4 - 4 * inner ** 2 * q * x - 4 * (p * x) ** 2, 0.0)
        level = math.sqrt(max((inner ** 2 - 2 * q * x + math.sqrt(inside)) / 2, 0.04))
        held = min(max(held + dt / data['t_avr'] * data['k_avr'] * (1 - level), -0.3), data['ceiling'])
        error = 1 - w
        integral = min(max(integral + dt * error * data['ki'], 0.0), 1.1)
        valve += dt / data['t_gov'] * (min(max(error * data['kp'] + integral, 0.0), 1.1) - valve)
        # a turbocharged engine gives only a part of its power at once; the rest comes as the turbine spins up
        boost += dt / 2.0 * (torque - boost)
        torque += dt / data['t_eng'] * (min(valve, limit + max(0.0, boost)) - torque)
        w += dt / (2 * data['h']) * (torque * data['engine'] - p) / max(w, 0.3)
        w = min(max(w, 0.3), 1.3)
        speed[k], volts[k], power[k], demand[k] = w, level, torque * data['engine'], p
    return t, speed, volts, power, demand


def run(ctx):
    rating, f = ctx.num('s_kva', 1000.0, 1), ctx.num('frequency', 50.0)
    engine = ctx.num('p_kw', None, 1) or 0.8 * rating
    data = {'xd1': ctx.num('xd1_percent', 18.0, 1, 100) / 100, 'h': ctx.num('h_s', 0.8, 0.05, 10), 't_avr': 0.25, 'k_avr': 1.6, 'ceiling': ctx.num('ceiling', 0.8, 0.05, 3), 'kp': 9.0, 'ki': 8.0, 't_gov': ctx.num('governor_s', 0.1, 0.01, 2), 't_eng': ctx.num('engine_s', 0.15, 0.02, 5), 'limit': ctx.num('first_step_percent', 70.0, 5, 110) / 100, 'engine': engine / rating}
    ready = ctx.num('start_s', 10.0, 0, 300)
    steps, names = [], []
    for row in text_rows(ctx.params.get('steps'), ('t', 'kw', 'pf', 'multiple', 'run_up', 'name')):
        at, kw = number(row['t']), number(row['kw'])
        if at is None or kw is None:
            if not steps:
                continue
            raise StudyError(f"'{row['_line']}': write seconds; kW; power factor; starting current / rated (motors); run-up time; name.")
        pf = number(row['pf'], 0.85, 0.05, 1)
        multiple, run_up = number(row['multiple'], 0.0, 0), number(row['run_up'], 4.0, 0.1)
        kva = kw / pf
        steps.append((at, kw, kva * math.sqrt(1 - pf ** 2), kva * multiple, 0.25, run_up))
        names.append(row['name'] or f'step at {at:g} s')
    if not steps:
        raise StudyError('Enter the load steps, one per line.')
    seconds = max(s[0] + (s[5] if s[3] else 0) for s in steps) + 12
    if seconds > 400:
        raise StudyError('The load steps can last up to 400 seconds.')
    t, speed, volts, power, demand = simulate(steps, rating, data, f, seconds)
    grade = ctx.text('grade', 'G2')
    allowed = CLASSES.get(grade, CLASSES['G2'])
    rows = []
    order = sorted(range(len(steps)), key=lambda k: steps[k][0])
    for n, k in enumerate(order):
        a, b = steps[k][0], steps[order[n + 1]][0] if n + 1 < len(order) else seconds
        part = (t >= a) & (t < b)
        if not part.any():
            continue
        df, dv = 100 * (1 - speed[part].min()), 100 * (1 - volts[part].min())
        tf = next((x for x, s in zip(t[part][::-1], speed[part][::-1]) if abs(s - 1) > 0.02), a) - a
        tv = next((x for x, s in zip(t[part][::-1], volts[part][::-1]) if abs(s - 1) > 0.03), a) - a
        ok = df <= allowed[0] and dv <= allowed[1] and tf <= allowed[2] + (steps[k][5] if steps[k][3] else 0) and tv <= allowed[3] + (steps[k][5] if steps[k][3] else 0)
        rows.append({'name': names[k], 'at': a, 'kw': steps[k][1], 'start': steps[k][3] or None, 'df': df, 'dv': dv, 'tf': tf, 'tv': tv, 'ok': 'yes' if ok else 'no', '_tone': '' if ok else 'bad'})
    total = sum(s[1] for s in steps)
    size = 100 * total / engine
    failed = [r for r in rows if r['_tone']]
    good = not failed and size <= 100
    result = Result('Generator Set: Load Steps')
    result.verdict('good' if good else 'bad', f'The set keeps class {grade} in every step.' if good else (f'The load of {fmt(total, 0)} kW is more than the engine gives ({fmt(engine, 0)} kW).' if size > 100 else f"Class {grade} is not kept in: {', '.join(r['name'] for r in failed[:4])}."), f'{fmt(size, 0)} % of the engine power is used at the end.' + ('' if good else ' Smaller steps, a soft starter for the largest motor, or a larger set help.'))
    result.tile(f"{fmt(max(r['df'] for r in rows), 1)} %", 'deepest frequency dip')
    result.tile(f"{fmt(max(r['dv'] for r in rows), 1)} %", 'deepest voltage dip')
    result.tile(f'{fmt(ready + rows[-1]["at"] + max(rows[-1]["tf"], rows[-1]["tv"]), 0)} s', 'from the start signal to full supply')
    keep = slice(0, None, max(1, len(t) // 1200))
    result.chart('Frequency', [{'name': 'frequency', 'x': t[keep].tolist(), 'y': (f * speed[keep]).tolist()}], 'Seconds after the set is ready', 'Hz', limits=[{'axis': 'y', 'value': f * (1 - allowed[0] / 100), 'label': f'lowest for {grade}'}])
    result.chart('Voltage', [{'name': 'voltage', 'x': t[keep].tolist(), 'y': (100 * volts[keep]).tolist()}], 'Seconds after the set is ready', '%', limits=[{'axis': 'y', 'value': 100 - allowed[1], 'label': f'lowest for {grade}'}])
    result.chart('Power', [{'name': 'load', 'x': t[keep].tolist(), 'y': (rating * demand[keep]).tolist()}, {'name': 'engine', 'x': t[keep].tolist(), 'y': (rating * power[keep]).tolist()}], 'Seconds after the set is ready', 'kW')
    result.table('Load steps', [('name', 'Step'), ('at', 'At (s)', 1), ('kw', 'kW', 0), ('start', 'Starting kVA', 0), ('df', 'Frequency dip (%)', 1), ('dv', 'Voltage dip (%)', 1), ('tf', 'Frequency back in ±2 % after (s)', 1), ('tv', 'Voltage back in ±3 % after (s)', 1), ('ok', f'Class {grade}')], rows)
    result.note(f'The set is ready {ready:g} s after the start signal.', f'Limits of class {grade}: frequency −{allowed[0]:g} %, voltage −{allowed[1]:g} %, back within {allowed[2]:g} s and {allowed[3]:g} s; the run-up time of a motor is added.', 'Simple models of engine, governor and voltage regulator with typical constants: good for choosing the order and size of the steps. The manufacturer confirms the first load step.')
    return result.done(steps=rows, loading=size)
