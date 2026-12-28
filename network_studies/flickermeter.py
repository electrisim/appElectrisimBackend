"""Flickermeter after IEC 61000-4-15: short-term flicker Pst from a recorded or simulated voltage."""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from .common import Result, StudyError, fmt, number

# lamp-eye weighting filter: gain, damping and corner frequencies of the standard for the 230 V and 120 V lamp
WEIGHTING = {'230': (1.74802, 4.05981, 9.15494, 2.27979, 1.22535, 21.9), '120': (1.6357, 4.167375, 9.077169, 2.939902, 1.394468, 17.31512)}


def _filters(rate, lamp, f):
    k, lam, w1, w2, w3, w4 = WEIGHTING[lamp]
    lam, w1, w2, w3, w4 = (2 * math.pi * v for v in (lam, w1, w2, w3, w4))
    numerator = np.polymul([k * w1, 0], [1 / w2, 1])
    denominator = np.polymul([1, 2 * lam, w1 ** 2], np.polymul([1 / w3, 1], [1 / w4, 1]))
    weighting = signal.tf2sos(*signal.bilinear(numerator, denominator, rate))
    corner = 35.0 if f < 55 else 42.0
    return [signal.butter(1, 0.05, 'highpass', fs=rate, output='sos'), signal.butter(6, corner, 'lowpass', fs=rate, output='sos'), weighting]


def sensation(envelope, rate, lamp, f):
    """Instantaneous flicker sensation from the squared, normalised voltage envelope."""
    x = envelope ** 2 - 1
    for sos in _filters(rate, lamp, f):
        x = signal.sosfilt(sos, x)
    x = x ** 2
    return signal.sosfilt(signal.butter(1, 1 / (2 * math.pi * 0.3), 'lowpass', fs=rate, output='sos'), x)


def _scale(rate, lamp, f):
    """The scale that gives 1 for a sinusoidal change of 0.25 % (230 V) or 0.321 % (120 V) at 8.8 Hz."""
    t = np.arange(0, 60, 1 / rate)
    depth = 0.250 if lamp == '230' else 0.321
    return 1 / sensation(1 + depth / 200 * np.sin(2 * math.pi * 8.8 * t), rate, lamp, f)[int(40 * rate):].max()


def pst(envelope, rate, lamp='230', f=50.0, settle=20.0):
    p = sensation(envelope, rate, lamp, f)[int(settle * rate):] * _scale(rate, lamp, f)

    def level(*shares):
        return float(np.mean([np.percentile(p, 100 - s) for s in shares]))
    return math.sqrt(0.0314 * level(0.1) + 0.0525 * level(0.7, 1, 1.5) + 0.0657 * level(2.2, 3, 4) + 0.28 * level(6, 8, 10, 13, 17) + 0.08 * level(30, 50, 80)), p


def run(ctx):
    f, lamp = ctx.num('frequency', 50.0), '120' if ctx.text('lamp', '230') == '120' else '230'
    limit = ctx.num('limit_pst', 1.0, 0.05, 10)
    source = ctx.text('source', 'steps')
    if source == 'steps':
        change, rate_min = ctx.num('change_percent', 1.0, 0.01, 50), ctx.num('changes_per_minute', 10.0, 0.1, 2400)
        rate, seconds = 400.0, 620.0
        t = np.arange(0, seconds, 1 / rate)
        envelope = 1 + change / 200 * np.sign(np.sin(math.pi * rate_min / 60 * t + 1e-9))
        what = f'Rectangular changes of {change:g} %, {rate_min:g} a minute'
    else:
        times, values = [], []
        for raw in str(ctx.params.get('samples') or '').splitlines():
            cells = [number(c) for c in raw.replace(';', ' ').replace('\t', ' ').split()] if ';' in raw or '\t' in raw else [number(c) for c in raw.replace(',', ' ').split()]
            if len(cells) >= 2 and cells[0] is not None and cells[1] is not None:
                times.append(cells[0])
                values.append(cells[1])
        if len(times) < 200:
            raise StudyError('Load a file or paste the samples: time in s and voltage, one pair per line (at least 200 pairs).')
        t0, v0 = np.array(times), np.array(values)
        if np.any(np.diff(t0) <= 0):
            raise StudyError('The times must rise from line to line.')
        sampling = 1 / float(np.median(np.diff(t0)))
        if source == 'instantaneous':
            if sampling < 16 * f:
                raise StudyError(f'An instantaneous voltage needs at least {16 * f:g} samples a second, this file has {fmt(sampling, 0)}.')
            rate = float(round(sampling))
            t = np.arange(t0[0], t0[-1], 1 / rate)
            v = np.interp(t, t0, v0)
            # envelope: RMS over a sliding half period
            n = max(2, int(round(rate / f / 2)))
            envelope = np.sqrt(np.convolve(v ** 2, np.ones(n) / n, 'same'))[n:-n]
            if rate > 800:
                step = int(rate // 400)
                envelope, rate = envelope[::step], rate / step
        else:
            if sampling < 20:
                raise StudyError(f'RMS values need at least 20 samples a second (better 100), this file has {fmt(sampling, 1)}.')
            rate = 400.0
            envelope = np.interp(np.arange(t0[0], t0[-1], 1 / rate), t0, v0)
        if len(envelope) / rate < 30:
            raise StudyError('The recording must be at least 30 seconds long.')
        # slow voltage changes are not flicker: normalise by the mean of the last minute
        window = int(min(60 * rate, len(envelope)))
        mean = np.convolve(np.pad(envelope, (window - 1, 0), 'edge'), np.ones(window) / window, 'valid')
        envelope = envelope / mean
        what = f'{fmt(len(envelope) / rate, 0)} s of {"instantaneous" if source == "instantaneous" else "RMS"} values'
    settle = min(20.0, len(envelope) / rate / 4)
    value, p = pst(envelope, rate, lamp, f, settle)
    result = Result('Flickermeter (IEC 61000-4-15)')
    result.verdict('good' if value <= limit else 'bad', f"Pst = {fmt(value, 3)}, {'within' if value <= limit else 'above'} the limit of {limit:g}.", what + '.')
    result.tile(fmt(value, 3), 'short-term flicker Pst')
    result.tile(fmt(float(p.max()), 2), 'highest instantaneous sensation')
    result.tile(f'{fmt(100 * (envelope[int(settle * rate):].max() - envelope[int(settle * rate):].min()), 2)} %', 'largest change of the RMS voltage')
    pick = np.linspace(0, len(p) - 1, min(len(p), 900)).astype(int)
    result.chart('Instantaneous flicker sensation', [{'name': 'Pinst', 'x': (pick / rate).tolist(), 'y': p[pick].tolist()}], 'Time (s)', 'Pinst', note='1 is the threshold at which half of the observers notice the flicker.')
    result.note(f'Weighting filter for the {lamp} V lamp. The first {fmt(settle, 0)} s settle the filters and are left out.', 'Pst belongs to an interval of 10 minutes. Plt is the cubic mean of 12 values in a row.' if len(envelope) / rate < 590 or source != 'steps' else '',
                'The recording is shorter than 10 minutes, so the value holds only for a disturbance that goes on in the same way.' if source != 'steps' and len(envelope) / rate < 590 else '')
    return result.done(pst=value)
