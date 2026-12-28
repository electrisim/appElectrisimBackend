"""Current transformer: is it large enough, and when does it saturate (IEC 61869-2, IEEE C37.110)."""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt


def waveform(primary, burden, knee, f, seconds, exponent=22, step=5e-5, remanence=0.0):
    """Secondary current for a primary current already divided by the ratio. ``knee`` = RMS volts at 10 A exciting current."""
    w = 2 * math.pi * f
    top = math.sqrt(2) * knee / w                          # flux linkage at the saturation voltage
    scale = 10 * math.sqrt(2) / top ** exponent
    flux = remanence * top
    out = np.empty(len(primary))
    for k, ip in enumerate(primary):
        # implicit step: flux(k+1) = flux + dt * burden * (ip - ie(flux(k+1)))
        x = flux
        for _ in range(30):
            ie = scale * math.copysign(abs(x) ** exponent, x)
            slope = scale * exponent * abs(x) ** (exponent - 1)
            move = (x - flux - step * burden * (ip - ie)) / (1 + step * burden * slope)
            x -= max(-0.1 * top, min(0.1 * top, move))
            if abs(move) < 1e-9 * top:
                break
        flux = x
        out[k] = ip - scale * math.copysign(abs(x) ** exponent, x)
    return out


def run(ctx):
    primary, secondary, f = ctx.num('primary_a', 600.0, 1), ctx.num('secondary_a', 1.0, 0.1, 10), ctx.num('frequency', 50.0)
    r_ct, burden = ctx.num('rct_ohm', 3.0, 0), ctx.num('burden_ohm', 2.0, 0)
    fault, xr = ctx.num('fault_ka', 20.0, 0.001) * 1000, ctx.num('x_r', 15.0, 0)
    kind = ctx.text('ct_class', 'P')
    va, alf = ctx.num('rated_va', 10.0, 0), ctx.num('alf', 20.0, 1, 100)
    rated_burden = va / secondary ** 2
    if kind == 'P':
        voltage = alf * secondary * (r_ct + rated_burden)
        label = f'5P{alf:g}, {va:g} VA'
    elif kind == 'C':
        c = ctx.num('c_voltage', 200.0, 1)
        voltage = c + 20 * secondary * r_ct
        label = f'C{c:g}'
    else:
        voltage = ctx.num('knee_v', 200.0, 1) * 1.25              # knee point to the end of the curve
        label = f'class PX, knee point {voltage / 1.25:g} V'
    ts = fault * secondary / primary
    total = r_ct + burden
    if total <= 0:
        raise StudyError('The resistance of the secondary circuit cannot be zero.')
    tp = xr / (2 * math.pi * f)
    needed_time = ctx.num('time_ms', 20.0, 1, 1000) / 1000
    w = 2 * math.pi * f
    # transient factor up to the time the relay needs, with an offset current and a long secondary time constant
    k_td = 1 + w * tp * (1 - math.exp(-needed_time / tp)) if tp > 0 else 1.0
    k_td_full = 1 + w * tp
    multiple = fault / primary
    actual = voltage / (secondary * total)                          # the real accuracy limit factor with this burden
    needed = multiple * secondary * total * k_td
    seconds = max(0.12, 6 * needed_time)
    step = 1 / f / 400
    t = np.arange(int(seconds / step) + 1) * step
    phi = math.atan(xr)
    offset = ctx.num('offset_percent', 100.0, 0, 100) / 100
    ideal = math.sqrt(2) * ts * (np.sin(w * t - math.pi / 2 * offset) + offset * np.exp(-t / tp) * math.sin(math.pi / 2 * offset)) if tp > 0 else math.sqrt(2) * ts * np.sin(w * t)
    remanence = ctx.num('remanence_percent', 0.0, 0, 90) / 100
    real = waveform(ideal, total, voltage, f, seconds, step=step, remanence=remanence)
    error = np.abs(real - ideal) > 0.1 * math.sqrt(2) * ts
    start = float(t[np.argmax(error)]) if error.any() else None
    good_static, good = actual >= multiple, start is None or start >= needed_time
    result = Result('Current Transformer')
    if good and good_static:
        result.verdict('good', f'The {label} current transformer is large enough.', 'It does not saturate in this fault.' if start is None else f'It saturates after {fmt(1000 * start, 0)} ms; the relay needs {fmt(1000 * needed_time, 0)} ms.')
    elif not good_static:
        result.verdict('bad', f'The {label} current transformer is too small even without a DC part: it measures up to {fmt(actual, 1)} times its rated current, the fault is {fmt(multiple, 1)} times.')
    else:
        result.verdict('bad', f'The {label} current transformer saturates after {fmt(1000 * start, 1)} ms, before the relay has decided ({fmt(1000 * needed_time, 0)} ms).', 'A higher rated burden or accuracy limit, a larger ratio, thicker leads or a relay with a lower burden help.')
    result.tile(fmt(actual, 1), 'accuracy limit factor with this burden')
    result.tile(fmt(multiple, 1), 'fault / rated current')
    result.tile('no saturation' if start is None else f'{fmt(1000 * start, 1)} ms', 'time to saturation')
    keep = slice(0, None, 2)
    result.chart('Secondary current', [{'name': 'ideal', 'x': (1000 * t[keep]).tolist(), 'y': ideal[keep].tolist(), 'bold': True}, {'name': 'real', 'x': (1000 * t[keep]).tolist(), 'y': real[keep].tolist()}], 'ms', 'A')
    result.table('Check', [('what', 'Quantity'), ('value', 'Value', 1), ('unit', 'Unit')], [{'what': 'Voltage the core can deliver', 'value': voltage, 'unit': 'V'}, {'what': 'Voltage needed, symmetrical fault', 'value': multiple * secondary * total, 'unit': 'V', '_tone': 'bad' if multiple * secondary * total > voltage else ''},
                 {'what': f'Voltage needed for {1000 * needed_time:g} ms with DC part', 'value': needed, 'unit': 'V', '_tone': 'bad' if needed > voltage else ''}, {'what': 'Voltage needed never to saturate', 'value': multiple * secondary * total * k_td_full, 'unit': 'V'}, {'what': 'Transient factor for that time', 'value': k_td, 'unit': ''}, {'what': 'Smallest rated burden with this accuracy limit', 'value': max(0.0, (needed / (alf * secondary) - r_ct) * secondary ** 2) if kind == 'P' else None, 'unit': 'VA'}])
    result.note('Burden: relay and leads (both ways for a single-phase fault), at operating temperature.', f'The fault current starts with {fmt(100 * offset, 0)} % DC offset, time constant {fmt(1000 * tp, 0)} ms (X/R = {xr:g}, angle {fmt(math.degrees(phi), 0)}°). Remanence {fmt(100 * remanence, 0)} %.', 'The core follows a power curve through its saturation voltage, as in the method of the IEEE Power System Relaying Committee.')
    return result.done(actual=actual, needed=needed, voltage=voltage, saturation_s=start, k_td=k_td)
