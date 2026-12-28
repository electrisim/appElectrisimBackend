"""Inrush current of a transformer: flux over time with saturation, remanence and the grid impedance."""
from __future__ import annotations

import math

import numpy as np

from .common import Result, fmt


def simulate(knee, l_air, l_grid, resistance, remanence, angle, f, seconds, phases, connection, step=5e-5):
    """Time, line currents (p.u. of the rated peak) and busbar voltage. Flux in p.u. of its rated peak, one winding per phase.

    Below the knee no current flows; above it the winding is an air-core reactor in series with the grid.
    """
    w = 2 * math.pi * f
    n = int(seconds / step)
    t = np.arange(n + 1) * step
    shift = np.radians([0.0, -120.0, 120.0])[:phases]
    flux = np.asarray(remanence, float)[:phases].copy()

    def amps(total):
        over = np.abs(total) - knee
        return np.where(over <= 0, 0.0, np.sign(total) * over / (l_air + l_grid))
    i, bus = np.empty((n + 1, phases)), np.empty((n + 1, phases))
    now = i[0] = amps(flux)
    bus[0] = np.sin(angle + shift)
    for k in range(n):
        u0, u1 = np.sin(w * t[k] + angle + shift), np.sin(w * t[k + 1] + angle + shift)
        push = (u0 + u1) / 2
        after = amps(flux + step * w * (push - resistance * now))
        flux = flux + step * w * (push - resistance * (now + after) / 2)
        before, now = now, amps(flux)
        i[k + 1] = now
        bus[k + 1] = u1 - l_grid * (now - before) / (step * w)
    line = i if connection == 'star' or phases == 1 else (i - np.roll(i, 1, axis=1)) / math.sqrt(3)
    return t, line, bus


def run(ctx):
    kva, kv, f = ctx.num('s_kva', 1000.0, 1), ctx.num('voltage_kv', 20.0, 0.1), ctx.num('frequency', 50.0)
    uk, copper = ctx.num('uk_percent', 6.0, 0.5, 40) / 100, ctx.num('losses_percent', 1.0, 0, 10) / 100
    sk = ctx.num('sk_mva', 200.0, 0.01)
    rx = ctx.num('grid_rx', 0.1, 0, 10)
    knee = ctx.num('knee_pu', 1.2, 1.0, 2)
    air = ctx.num('air_core_percent', None, 0.5) or 100 * uk * 2.5
    remanence = ctx.num('remanence_percent', 70.0, 0, 90) / 100
    base = kva / 1000 / sk
    l_grid, r_grid = base / math.sqrt(1 + rx ** 2), base * rx / math.sqrt(1 + rx ** 2)
    phases = 1 if ctx.text('phases', 'three') == 'one' else 3
    connection = ctx.text('winding', 'delta')
    seconds = ctx.num('seconds', 1.0, 0.1, 20)
    angle = math.radians(ctx.num('angle', 0.0, -360, 360))
    if angle == 0.0 and ctx.text('moment', 'worst') == 'best':
        angle = math.pi / 2
    rem = [remanence, -remanence / 2, -remanence / 2] if phases == 3 else [remanence]
    if ctx.text('moment', 'worst') == 'best':
        rem = [0.0] * phases
    t, line, bus = simulate(knee, air / 100, l_grid, r_grid + copper / 2, rem, angle, f, seconds, phases, connection)
    rated = kva / (math.sqrt(3) * kv) if phases == 3 else kva / kv
    worst = int(np.argmax(np.abs(line).max(0)))
    peak = float(np.abs(line[:, worst]).max())                      # in peaks of the rated current (same as multiples of the RMS value)
    if peak < 1e-6:
        result = Result('Transformer Inrush')
        result.verdict('good', 'No inrush: the core does not saturate at this moment of switching.')
        return result.done(peak=0.0, second=0.0)
    cycle = int(round(1 / f / (t[1] - t[0])))
    count = (len(t) - 1) // cycle
    wave = line[1:count * cycle + 1, worst].reshape(count, cycle)
    spectrum = np.abs(np.fft.rfft(wave, axis=1)) * 2 / cycle
    peaks, rms = np.abs(wave).max(1), np.sqrt((wave ** 2).mean(1)) * math.sqrt(2)
    second = 100 * spectrum[:, 2] / np.maximum(spectrum[:, 1], 1e-12)
    at = (np.arange(count) + 0.5) / f
    settled = next((float(at[k]) for k in range(count) if peaks[k] < 0.5 * peaks[0]), None)
    fundamental = np.abs(np.fft.fft(bus[1:count * cycle + 1].reshape(count, cycle, phases), axis=1)[:, 1]) * 2 / cycle
    dip = 100 * (1 - float(fundamental[0].min()))
    i2t = float((line[:, worst] ** 2).sum() * (t[1] - t[0])) * 2 * (rated / 1000) ** 2
    result = Result('Transformer Inrush')
    pickup = ctx.num('pickup', None, 0)
    delay = ctx.num('delay_s', 0.1, 0, 10)
    at_delay = float(np.interp(delay, at, rms))
    trips = pickup is not None and at_delay > pickup
    text = f'The first peak reaches {fmt(peak, 1)} times the rated current peak ({fmt(peak * rated * math.sqrt(2), 0)} A).'
    if pickup is None:
        result.verdict('info', text, f'After {delay:g} s the RMS value is still {fmt(at_delay, 1)} times the rated current.')
    else:
        result.verdict('bad' if trips else 'good', text + (f' The relay trips: after {delay:g} s the current is {fmt(at_delay, 1)} times rated, it picks up at {pickup:g}.' if trips else f' The relay does not trip: after {delay:g} s the current is {fmt(at_delay, 1)} times rated.'))
    result.tile(f'{fmt(peak, 1)} × rated', 'highest peak')
    result.tile(f'{fmt(second[0], 0)} %', '2nd harmonic in the first cycle')
    result.tile(f'{fmt(dip, 1)} %', 'voltage dip at the busbar, first cycle')
    result.tile('longer than shown' if settled is None else f'{fmt(settled, 2)} s', 'until the peaks are halved')
    shown = min(len(t), int(0.12 / (t[1] - t[0])))
    pick = slice(0, shown, 8)
    result.chart('Current in the first cycles', [{'name': n, 'x': (1000 * t[pick]).tolist(), 'y': line[pick, k].tolist()} for k, n in enumerate(('L1', 'L2', 'L3')[:phases])], 'ms', '× rated peak')
    result.chart('Decay', [{'name': 'peak of each cycle', 'x': at.tolist(), 'y': peaks.tolist()}, {'name': 'RMS × √2', 'x': at.tolist(), 'y': rms.tolist()}], 'Time (s)', '× rated peak', limits=[{'axis': 'y', 'value': pickup, 'label': 'relay pickup'}] if pickup else None)
    result.table('For the protection', [('what', 'Quantity'), ('value', 'Value', 2), ('unit', 'Unit')], [{'what': 'Rated current', 'value': rated, 'unit': 'A'}, {'what': 'First peak', 'value': peak * rated * math.sqrt(2) / 1000, 'unit': 'kA'}, {'what': 'RMS value of the first cycle', 'value': float(rms[0]) * rated / 1000, 'unit': 'kA'}, {'what': f'RMS value after {delay:g} s', 'value': at_delay * rated / 1000, 'unit': 'kA'},
                 {'what': 'I²t of the time shown', 'value': i2t, 'unit': 'kA²s'}, {'what': 'Smallest share of the 2nd harmonic in the first 5 cycles', 'value': float(second[:5].min()), 'unit': '%'}])
    result.note(f'Saturation from {knee:g} p.u. flux, reactance of the saturated winding {fmt(air, 1)} %, remanence {fmt(100 * remanence, 0)} % in the phase that is switched at voltage zero.' if ctx.text('moment', 'worst') != 'best' else 'Switched at the peak of the voltage without remanence.', 'Each limb is treated on its own; the coupling through the core and delta windings lowers the real current a little.', 'The harmonic restraint of a differential relay is usually set to 15 to 20 % of the 2nd harmonic.')
    return result.done(peak=peak, second=float(second[0]), dip=dip, rated=rated, after_delay=at_delay)
