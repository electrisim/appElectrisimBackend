"""Short circuit in the electrical installation of ships and offshore units (IEC 61363-1).

The current of every generator and motor is followed over time: AC part with its subtransient and
transient decay, DC part, and the upper envelope. This matters where generators are close to the
fault and the current falls within the first cycles.
"""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows


def generator(u, f, s_kva, xdd, xd1, xd, ra, tdd, td1, cos_phi, rc, xc, load):
    """RMS and DC current over time (A). Reactances and ra in p.u. of the machine, cable in ohm, times in s."""
    w, zb = 2 * math.pi * f, u ** 2 / (s_kva * 1e3)
    i0 = load * s_kva * 1e3 / (math.sqrt(3) * u)
    sin_phi, v = math.sqrt(1 - cos_phi ** 2), u / math.sqrt(3)
    r, x2, x1, xs = ra * zb, xdd * zb, xd1 * zb, xd * zb

    def emf(x):
        return math.hypot(v * cos_phi + r * i0, v * sin_phi + x * i0)
    ikdd = emf(x2) / math.hypot(r + rc, x2 + xc)
    ikd1 = emf(x1) / math.hypot(r + rc, x1 + xc)
    ikd = emf(xs) / math.hypot(r + rc, xs + xc)
    rt = r + rc
    # impedance between machine and fault makes both decays slower
    t2 = tdd * (rt ** 2 + (x2 + xc) ** 2) * x1 / ((rt ** 2 + (x2 + xc) * (x1 + xc)) * x2)
    t1 = td1 * (rt ** 2 + (x1 + xc) ** 2) / (rt ** 2 + (x1 + xc) * (xs + xc)) * (xs / x1)
    tdc = (x2 + xc) / (w * rt)
    return {'ikdd': ikdd, 'ikd1': ikd1, 'ikd': ikd, 't2': t2, 't1': t1, 'tdc': tdc,
            'ac': lambda t: (ikdd - ikd1) * np.exp(-t / t2) + (ikd1 - ikd) * np.exp(-t / t1) + ikd,
            'dc': lambda t: math.sqrt(2) * (ikdd - i0 * sin_phi) * np.exp(-t / tdc)}


def motor(u, f, p_kw, cos_phi, eta, i_start, rs, rr, rc, xc):
    w = 2 * math.pi * f
    s = p_kw * 1e3 / (cos_phi * eta)
    ir, zb = s / (math.sqrt(3) * u), u ** 2 / s
    r_s, r_r = rs * zb, rr * zb
    x = math.sqrt(max((zb / i_start) ** 2 - (r_s + r_r) ** 2, (0.2 * zb / i_start) ** 2))
    v, sin_phi = u / math.sqrt(3), math.sqrt(1 - cos_phi ** 2)
    e = math.hypot(v * cos_phi - r_s * ir, v * sin_phi - x * ir)
    ik = e / math.hypot(r_s + rc, x + xc)
    t2, tdc = (x + xc) / (w * r_r), (x + xc) / (w * (r_s + rc))
    return {'ikdd': ik, 'ikd1': 0.0, 'ikd': 0.0, 't2': t2, 't1': None, 'tdc': tdc, 'ac': lambda t: ik * np.exp(-t / t2),
            'dc': lambda t: math.sqrt(2) * (ik + ir * sin_phi) * np.exp(-t / tdc)}


def run(ctx):
    u, f = ctx.num('voltage', 690.0, 1), ctx.num('frequency', 60.0)
    load = ctx.num('preload_percent', 100.0, 0, 120) / 100
    sources = []
    for row in text_rows(ctx.params.get('sources'), ('kind', 'name') + tuple('abcdefghij')):
        kind = row['kind'].lower()
        given = [number(row[k]) for k in 'abcdefghij']
        if kind.startswith('gen'):
            if not given[0] or not given[1]:
                raise StudyError(f"Source '{row['_line']}': enter at least the rating (kVA) and x\"d (%).")
            s, xdd = given[0], given[1] / 100
            pick = [xdd, given[2] / 100 if given[2] else 1.45 * xdd, (given[3] or 200) / 100, (given[4] if given[4] is not None else 1.0) / 100,
                    (given[5] or 25) / 1000, (given[6] or 250) / 1000, given[7] or 0.8, (given[8] or 0) / 1000, (given[9] or 0) / 1000]
            if not pick[0] < pick[1] < pick[2]:
                raise StudyError(f"Source '{row['_line']}': x\"d must be below x'd, and x'd below xd.")
            item = generator(u, f, s, *pick, load)
        elif kind.startswith('mot'):
            if not given[0]:
                raise StudyError(f"Source '{row['_line']}': enter the rated power in kW.")
            item = motor(u, f, given[0], given[1] or 0.86, given[2] or 0.94, given[3] or 6.0, (given[4] or 2.0) / 100, (given[5] or 2.0) / 100, (given[6] or 0) / 1000, (given[7] or 0) / 1000)
        elif kind in ('type', 'kind'):
            continue
        else:
            raise StudyError(f"Source '{row['_line']}': the first column must be generator or motor.")
        sources.append({**item, 'name': row['name'] or row['kind'], 'kind': 'generator' if kind.startswith('gen') else 'motor'})
    if not sources:
        raise StudyError('Enter at least one generator.')
    half = 0.5 / f
    end = ctx.num('duration_ms', 200.0, 20, 2000) / 1000
    t = np.unique(np.r_[np.linspace(0, end, 400), half])
    ac, dc = sum(s['ac'](t) for s in sources), sum(s['dc'](t) for s in sources)
    envelope = math.sqrt(2) * ac + dc

    def at(when, curve):
        return float(np.interp(when, t, curve))
    ip = at(half, envelope)
    opening = ctx.num('breaking_ms', 50.0, 5, 1000) / 1000
    ib, idc = at(min(opening, end), ac), at(min(opening, end), dc)
    result = Result('Short Circuit on Ships and Offshore Units (IEC 61363)')
    making, breaking = ctx.num('making_ka', None, 0), ctx.num('breaking_ka', None, 0)
    broken = [text for ok, text in ((not making or ip / 1000 <= making, 'the peak is above the making capacity'), (not breaking or ib / 1000 <= breaking, 'the AC current at opening is above the breaking capacity')) if not ok]
    if making or breaking:
        result.verdict('bad' if broken else 'good', ('The breaker is too small: ' + ' and '.join(broken) + '.') if broken else 'The breaker can make and break this current.', f'Peak {fmt(ip / 1000, 2)} kA, {fmt(ib / 1000, 2)} kA at {fmt(opening * 1000, 0)} ms.')
    else:
        result.verdict('info', f'The peak current is {fmt(ip / 1000, 2)} kA in the first half cycle.', f'At {fmt(opening * 1000, 0)} ms the AC part is down to {fmt(ib / 1000, 2)} kA.')
    for value, label in ((float(ac[0]), 'initial AC current Iac(0)'), (at(half, ac), 'AC current at T/2'), (ip, 'peak current ip at T/2'), (ib, f'AC current at {fmt(opening * 1000, 0)} ms'), (idc, f'DC part at {fmt(opening * 1000, 0)} ms')):
        result.tile(f'{fmt(value / 1000, 2)} kA', label)
    ms = [1000 * float(x) for x in t]
    result.chart('Current over time', [{'name': 'Upper envelope', 'x': ms, 'y': (envelope / 1000).tolist(), 'bold': True}, {'name': 'AC part (RMS)', 'x': ms, 'y': (ac / 1000).tolist()}, {'name': 'DC part', 'x': ms, 'y': (dc / 1000).tolist()}], 'Time (ms)', 'kA')
    result.table('Sources', [('name', 'Source'), ('kind', 'Type'), ('i2', 'Subtransient I" (kA)', 3), ('i1', "Transient I' (kA)", 3), ('ik', 'Steady Ik (kA)', 3), ('half', 'AC at T/2 (kA)', 3), ('ip', 'Peak (kA)', 3), ('t2', 'T" (ms)', 1), ('tdc', 'Tdc (ms)', 1)],
                 [{'name': s['name'], 'kind': s['kind'], 'i2': s['ikdd'] / 1000, 'i1': s['ikd1'] / 1000 or None, 'ik': s['ikd'] / 1000 or None, 'half': float(s['ac'](np.array(half))) / 1000,
                   'ip': float(math.sqrt(2) * s['ac'](np.array(half)) + s['dc'](np.array(half))) / 1000, 't2': 1000 * s['t2'], 'tdc': 1000 * s['tdc']} for s in sources])
    result.note(f'Generators carry {100 * load:g} % of their rating before the fault. The excitation is constant: a compound excitation holds a higher steady current.',
                'Sources add up arithmetically at the fault, which is on the safe side.', 'Converter drives and shore supply are not sources here: add a generator row with their short-circuit data.')
    return result.done(ip_a=ip, iac0_a=float(ac[0]), sources=[{k: s[k] for k in ('name', 'ikdd', 'ikd1', 'ikd', 't2', 'tdc')} for s in sources])
