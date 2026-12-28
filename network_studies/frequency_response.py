"""System frequency after a sudden loss of generation: inertia, primary and secondary control, load shedding relays."""
from __future__ import annotations

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows


def simulate(f0, demand, lost, inertia_mws, damping, units, stages, secondary, seconds, dt=0.005):
    """Returns (t, frequency, primary MW, secondary MW, shed MW, relay log). ``units``: (MW per Hz, reserve MW, T governor, T turbine)."""
    n = int(seconds / dt) + 1
    t = np.linspace(0, seconds, n)
    f, primary, second, shed_line = np.full(n, f0), np.zeros(n), np.zeros(n), np.zeros(n)
    gain = np.array([u[0] for u in units]) if units else np.zeros(0)
    top = np.array([u[1] for u in units]) if units else np.zeros(0)
    t1, t2 = (np.array([max(u[k], 0.02) for u in units]) if units else np.zeros(0) for k in (2, 3))
    valve, power = np.zeros(len(gain)), np.zeros(len(gain))
    timer, fired, shed, agc, log = [0.0] * len(stages), [False] * len(stages), 0.0, 0.0, []
    speed = f0
    for k in range(1, n):
        deviation = speed - f0
        band = secondary.get('deadband', 0.0)
        felt = 0.0 if abs(deviation) <= band else deviation - np.sign(deviation) * band
        valve += dt / t1 * (np.clip(-gain * felt, -top, top) - valve)
        power += dt / t2 * (valve - power)
        if secondary['mw'] > 0 and t[k] > secondary['delay']:
            agc = np.clip(agc + dt * (-deviation) * secondary['gain'], -secondary['mw'], secondary['mw'])
        load_effect = damping / 100 * (demand - shed) * deviation
        balance = -lost + power.sum() + agc + shed - load_effect
        speed += dt * f0 * balance / (2 * inertia_mws)
        rocof = f0 * balance / (2 * inertia_mws)
        for s, stage in enumerate(stages):
            if fired[s]:
                continue
            reached = speed <= stage['f'] if stage['f'] else rocof <= -stage['rocof']
            timer[s] = timer[s] + dt if reached else 0.0
            if timer[s] >= stage['delay']:
                fired[s] = True
                shed += stage['share'] * demand
                log.append((t[k], stage, stage['share'] * demand))
        f[k], primary[k], second[k], shed_line[k] = speed, power.sum(), agc, shed
        if speed < 0.8 * f0:
            f[k:], primary[k:], second[k:], shed_line[k:] = speed, power.sum(), agc, shed
            break
    return t, f, primary, second, shed_line, log


def run(ctx):
    f0 = ctx.num('frequency', 50.0)
    net = ctx.net
    drawn = float((net.load.p_mw * net.load.scaling)[net.load.in_service.astype(bool)].sum()) if net is not None and len(net.load) else 0.0
    demand = ctx.num('demand_mw', None, 0) or drawn
    if demand <= 0:
        raise StudyError('Enter the load of the system: the diagram has none.')
    units, energy, rows = [], 0.0, []
    for row in text_rows(ctx.params.get('units'), ('name', 'mva', 'h', 'droop', 'reserve', 'tg', 'tt')):
        mva = number(row['mva'])
        if mva is None:
            if not rows:
                continue
            raise StudyError(f"Unit '{row['_line']}': write the name, MVA, H (s), droop (%), reserve (MW).")
        h, droop, reserve = number(row['h'], 0.0, 0), number(row['droop'], 0.0, 0), number(row['reserve'], 0.0, 0)
        energy += mva * h
        if droop and reserve:
            units.append((mva / (droop / 100 * f0), reserve, number(row['tg'], 0.2, 0), number(row['tt'], 0.5, 0)))
        rows.append({'name': row['name'], 'mva': mva, 'h': h, 'droop': droop or None, 'reserve': reserve})
    if energy <= 0:
        raise StudyError('Enter the units that stay connected, with their inertia constant H.')
    lost = ctx.num('lost_mw', None, 0)
    if not lost:
        raise StudyError('Enter the generation that is lost.')
    stages = []
    for row in text_rows(ctx.params.get('relays'), ('at', 'delay', 'share')):
        text = row['at'].lower().replace('hz/s', '').strip()
        value, delay, share = number(text), number(row['delay'], 0.1, 0), number(row['share'])
        if value is None or share is None:
            if not stages:
                continue
            raise StudyError(f"Relay '{row['_line']}': write the frequency in Hz (or the rate in Hz/s), the delay in s and the load it sheds in %.")
        rate = 'hz/s' in row['at'].lower()
        stages.append({'f': None if rate else value, 'rocof': abs(value) if rate else None, 'delay': delay, 'share': share / 100, 'name': f'{abs(value):g} Hz/s' if rate else f'{value:g} Hz'})
    secondary = {'mw': ctx.num('secondary_mw', 0.0, 0), 'gain': ctx.num('secondary_mw', 0.0, 0) / (0.2 * max(ctx.num('secondary_time', 300.0, 5), 5)), 'delay': ctx.num('secondary_delay', 30.0, 0), 'deadband': ctx.num('deadband_mhz', 10.0, 0) / 1000}
    seconds = ctx.num('seconds', 60.0, 5, 1800)
    t, f, primary, second, shed, log = simulate(f0, demand, lost, energy, ctx.num('load_damping', 2.0, 0, 10) , units, stages, secondary, seconds)
    limit = ctx.num('min_frequency', 0.98 * f0, 0.8 * f0, f0)
    low = int(np.argmin(f))
    rocof = -f0 * lost / (2 * energy)
    result = Result('Frequency Response')
    ok = f[low] >= limit
    result.verdict('good' if ok else 'bad', f'After losing {fmt(lost, 0)} MW the frequency falls to {fmt(float(f[low]), 3)} Hz after {fmt(float(t[low]), 2)} s' + (f", {'above' if ok else 'below'} the limit of {fmt(limit, 2)} Hz."), f'{fmt(float(shed[-1]), 1)} MW of load are shed by {len(log)} relay stages.' if log else 'No relay sheds load.')
    for value, label in ((f'{fmt(rocof, 3)} Hz/s', 'initial rate of change'), (f'{fmt(float(f[low]), 3)} Hz', 'lowest frequency'), (f'{fmt(float(f[-1]), 3)} Hz', f'after {fmt(seconds, 0)} s'), (f'{fmt(energy / 1000, 2)} GWs', 'kinetic energy left')):
        result.tile(value, label)
    pick = np.unique(np.linspace(0, len(t) - 1, 900).astype(int))
    result.chart('Frequency', [{'name': 'Frequency', 'x': t[pick].tolist(), 'y': f[pick].tolist()}], 'Time (s)', 'Hz', limits=[{'value': limit, 'label': f'{limit:g} Hz', 'axis': 'y'}])
    result.chart('What covers the missing power', [{'name': 'Primary control', 'x': t[pick].tolist(), 'y': primary[pick].tolist()}, {'name': 'Secondary control', 'x': t[pick].tolist(), 'y': second[pick].tolist()}, {'name': 'Load shed', 'x': t[pick].tolist(), 'y': shed[pick].tolist()}], 'Time (s)', 'MW')
    result.table('Units that stay connected', [('name', 'Unit'), ('mva', 'MVA', 0), ('h', 'H (s)', 2), ('droop', 'Droop (%)', 1), ('reserve', 'Reserve (MW)', 1)], rows)
    if stages:
        done = {id(s): when for when, s, _mw in log}
        result.table('Load shedding relays', [('name', 'Stage'), ('delay', 'Delay (s)', 2), ('share', 'Load (%)', 1), ('when', 'Trips after (s)', 2)], [{'name': s['name'], 'delay': s['delay'], 'share': 100 * s['share'], 'when': done.get(id(s))} for s in stages])
    result.note('One frequency for the whole system, governor and turbine as two time constants. Swings between generators and voltages are not part of it: use Transient Stability for those.')
    return result.done(rocof=rocof, nadir=float(f[low]), final=float(f[-1]), shed=float(shed[-1]))
