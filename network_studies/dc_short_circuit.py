"""Short-circuit currents in DC auxiliary systems (method of IEC 61660-1).

Batteries, rectifiers in three-phase bridge connection, smoothing capacitors and DC motors feed a
fault through their own branch and a common branch. Each source is calculated alone with both
branches; a factor for the shared resistance corrects it before the currents are added.
"""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows

KINDS = {'battery': 'battery', 'bat': 'battery', 'rectifier': 'rectifier', 'charger': 'rectifier', 'capacitor': 'capacitor', 'cap': 'capacitor', 'motor': 'motor'}


def _need(row, key, label):
    value = number(row[key])
    if value is None or value <= 0:
        raise StudyError(f"Source '{row['_line']}': enter {label}.")
    return value


def shape(t, ip, ik, tp, rise, decay):
    """Standard approximation: exponential rise to the peak at tp, then exponential decay to the steady state."""
    t = np.asarray(t, float)
    up = ip * (1 - np.exp(-t / rise)) / (1 - math.exp(-tp / rise))
    down = ik + (ip - ik) * np.exp(-(t - tp) / decay)
    return np.where(t <= tp, up, down)


def battery(un, r_ohm, r_br, l_br, charged):
    e = (1.05 if charged else 0.9) * un
    resistance = 0.9 * r_ohm + r_br
    ip = e / resistance
    ik = 0.95 * e / (resistance + 0.1 * r_ohm)
    tau = max(l_br / resistance, 1e-6)
    chemical = 0.030          # time constant of the battery itself
    tp = math.log(chemical / tau) / (1 / tau - 1 / chemical) if abs(tau - chemical) > 1e-6 else chemical
    return {'ip': ip, 'ik': ik, 'tp': tp, 'wave': lambda t: shape(t, ip, ik, tp, tau, 0.100), 'ri': None}


def rectifier(un_ac, sk_mva, sr_kva, uk, ur, u_lv, r_br, l_br, f):
    """Three-phase bridge behind a transformer and an AC grid; everything referred to the DC side winding."""
    c = 1.1
    w = 2 * math.pi * f
    z_grid = c * u_lv ** 2 / (sk_mva * 1e6)
    x_grid, r_grid = 0.995 * z_grid, 0.0995 * z_grid
    z_t, r_t = uk / 100 * u_lv ** 2 / (sr_kva * 1e3), ur / 100 * u_lv ** 2 / (sr_kva * 1e3)
    rn, xn = r_grid + r_t, x_grid + math.sqrt(max(z_t ** 2 - r_t ** 2, 0))
    ln = xn / w
    ratio = rn / xn
    factor = math.sqrt((1 + ratio ** 2) / (1 + ratio ** 2 * (1 + 2 / 3 * r_br / rn) ** 2))
    ik = factor * 3 * math.sqrt(2) / math.pi * c * u_lv / (math.sqrt(3) * math.hypot(rn, xn))
    phi = math.atan(1 / (ratio * (1 + 2 / 3 * r_br / rn)))
    kappa = 1 + 2 / math.pi * math.exp(-(math.pi / 3 + phi) / math.tan(phi)) * math.sin(phi) * (math.pi / 2 - math.atan(l_br / ln))
    ip = kappa * ik
    share = l_br / ln
    tp = (3 * kappa + 6 + (4 * (share - 1) if share > 1 else 0)) * 1e-3
    rise = (2 + (kappa - 0.9) * (2.5 + 9 * share)) * 1e-3 if kappa >= 1.05 else (0.7 + (7 - ratio * (1 + 2 / 3 * share)) * (0.1 + 0.2 * share)) * 1e-3
    decay = 2e-3 / (ratio * (0.6 + 0.9 * r_br / rn))
    scale = 50.0 / f
    return {'ip': ip, 'ik': ik, 'tp': tp * scale, 'wave': lambda t: shape(t, ip, ik, tp * scale, max(rise, 1e-4) * scale, decay * scale), 'ri': 'ik', 'kappa': kappa}


def capacitor(un, c_farad, r, l_br):
    """Exact discharge of a series R-L-C circuit."""
    l_br = max(l_br, 1e-9)
    delta, w0 = r / (2 * l_br), 1 / math.sqrt(l_br * c_farad)

    def wave(t):
        t = np.asarray(t, float)
        if abs(delta - w0) < 1e-6 * w0:
            return un / l_br * t * np.exp(-delta * t)
        if delta > w0:
            s = math.sqrt(delta ** 2 - w0 ** 2)
            return un / (2 * l_br * s) * (np.exp((s - delta) * t) - np.exp(-(s + delta) * t))
        s = math.sqrt(w0 ** 2 - delta ** 2)
        return un / (l_br * s) * np.exp(-delta * t) * np.sin(s * t)
    if delta > w0 * (1 + 1e-6):
        s = math.sqrt(delta ** 2 - w0 ** 2)
        tp = math.log((delta + s) / (delta - s)) / (2 * s) if delta > s else 1 / delta
    elif delta < w0 * (1 - 1e-6):
        s = math.sqrt(w0 ** 2 - delta ** 2)
        tp = math.atan2(s, delta) / s
    else:
        tp = 1 / delta
    return {'ip': float(wave(tp)), 'ik': 0.0, 'tp': tp, 'wave': wave, 'ri': 'ip'}


def motor(un, i_rated, r_m, r_total, l_total, run_down):
    ip = (un - i_rated * r_m) / r_total
    tau = max(l_total / r_total, 1e-6)
    tp = 3 * tau
    return {'ip': ip, 'ik': 0.0, 'tp': tp, 'wave': lambda t: shape(t, ip, 0.0, tp, tau, run_down), 'ri': 'ip'}


ENCLOSURES = {'open': None, 'panelboard': (100.0, 0.127), 'lv_switchgear': (400.0, 0.312), 'mv_switchgear': (950.0, 0.416)}


def arc(un, r_system, gap_mm):
    """(arc current, arc resistance) in a DC circuit: Stokes and Oppenlander, U_arc = (20 + 0.534 G) I^0.12. None: the arc goes out."""
    def drop(i):
        return (20 + 0.534 * gap_mm) * i ** 0.12
    i = 0.7 * un / r_system
    for _ in range(300):
        new = (un - drop(i)) / r_system
        if new <= 1:
            return None
        if abs(new - i) < 1e-6 * i:
            return new, drop(new) / new
        i = 0.5 * (i + new)
    return i, drop(i) / i


def incident_energy(power_w, seconds, distance_mm, enclosure):
    """J/cm2 at the working distance: point source in the open, focused by a box."""
    energy = power_w * seconds
    if ENCLOSURES.get(enclosure) is None:
        return energy / (4 * math.pi * distance_mm ** 2) * 100
    a, k = ENCLOSURES[enclosure]
    return k * energy / (a ** 2 + distance_mm ** 2) * 100


def _arc_flash(ctx, result, un, i_bolted, gap):
    distance, clearing = ctx.num('arc_distance_mm', 450.0, 50), ctx.num('arc_time_ms', 200.0, 1, 10000) / 1000
    enclosure = ctx.text('arc_enclosure', 'open')
    seconds = min(clearing, 2.0)
    solved = arc(un, un / i_bolted, gap)
    if solved is None:
        result.note(f'Arc flash: with a gap of {gap:g} mm the voltage cannot hold an arc.')
        return
    i_arc, r_arc = solved
    energy = incident_energy(i_arc ** 2 * r_arc, seconds, distance, enclosure) / 4.184
    # the simple upper bound: maximum power transfer, half of the voltage across the arc
    bound = 0.01 * un * 0.5 * i_bolted / 1000 * seconds / (distance / 1000) ** 2 / 10 * (1 if ENCLOSURES.get(enclosure) is None else 3)
    limit = 1.2
    if ENCLOSURES.get(enclosure) is None:
        boundary = distance * math.sqrt(energy / limit)
    else:
        a, _k = ENCLOSURES[enclosure]
        boundary = math.sqrt(max((a ** 2 + distance ** 2) * energy / limit - a ** 2, 0.0))
    result.tile(f'{fmt(energy, 2)} cal/cm²', f'arc flash energy at {distance:g} mm')
    result.tile(f'{fmt(boundary, 0)} mm', 'arc flash boundary (1.2 cal/cm²)')
    category = next((n for top, n in ((1.2, 'below 1.2: no arc-rated clothing needed'), (4, '1'), (8, '2'), (25, '3'), (40, '4')) if energy <= top), 'above 40: do not work on it energised')
    result.table('Arc flash', [('name', 'Quantity'), ('value', 'Value', 3), ('unit', 'Unit')],
                 [{'name': 'Arc current', 'value': i_arc / 1000, 'unit': 'kA'}, {'name': 'Arc voltage', 'value': i_arc * r_arc, 'unit': 'V'}, {'name': 'Arc power', 'value': i_arc ** 2 * r_arc / 1e6, 'unit': 'MW'}, {'name': 'Arc duration', 'value': 1000 * seconds, 'unit': 'ms'},
                  {'name': 'Incident energy', 'value': energy, 'unit': 'cal/cm²'}, {'name': 'Upper bound (maximum power method)', 'value': bound, 'unit': 'cal/cm²'}, {'name': 'Clothing category by energy', 'value': category, 'unit': ''}])
    result.note('Arc flash: arc voltage after Stokes and Oppenlander with the peak fault current held over the whole time, energy from a point source, focused by the box. '
                'DC arc flash has no formula in IEEE 1584: treat the result as an estimate.')
    result.data['arc_flash'] = {'i_arc': i_arc, 'energy': energy, 'boundary': boundary, 'bound': bound}


def run(ctx):
    un = ctx.num('voltage', 220.0, 1)
    f = ctx.num('frequency', 50.0)
    ry, ly = ctx.num('common_r_mohm', 0.0, 0) / 1e3, ctx.num('common_l_uh', 0.0, 0) / 1e6
    charged = ctx.text('case', 'max') == 'max'
    t_fault = ctx.num('duration_ms', 200.0, 1, 10000) / 1000
    sources = []
    for row in text_rows(ctx.params.get('sources'), ('kind', 'name', 'r', 'l', 'a', 'b', 'c', 'd', 'e')):
        kind = KINDS.get(row['kind'].lower())
        if kind is None:
            if row['kind'].lower() in ('type', 'kind'):
                continue
            raise StudyError(f"Source '{row['_line']}': the first column must be battery, rectifier, capacitor or motor.")
        r_line, l_line = (number(row['r'], 0.0, 0)) / 1e3, (number(row['l'], 0.0, 0)) / 1e6
        r_br, l_br = r_line + ry, l_line + ly
        if kind == 'battery':
            r_b = _need(row, 'a', 'the internal resistance of the battery in milliohm') / 1e3
            s = battery(un, r_b, r_br, l_br, charged)
            s['inner'] = r_b + r_line
        elif kind == 'rectifier':
            sr, uk = _need(row, 'a', 'the transformer rating in kVA'), _need(row, 'b', 'uk of the transformer in %')
            u_lv = number(row['c']) or un / 1.35
            sk = number(row['d']) or 100.0
            ur = number(row['e']) if number(row['e']) is not None else 0.3 * uk
            if ur <= 0 or ur >= uk:
                raise StudyError(f"Source '{row['_line']}': ur of the transformer must be above 0 and below uk.")
            s = rectifier(un, sk, sr, uk, ur, u_lv, r_br, l_br, f)
            s['inner'] = un / s['ik'] - ry if un / s['ik'] > ry else un / s['ik']
            s['rated'] = 1.35 * u_lv and sr * 1e3 / (1.35 * u_lv)
        elif kind == 'capacitor':
            c = _need(row, 'a', 'the capacitance in millifarad') / 1e3
            r_total = number(row['b'], 0.0, 0) / 1e3 + r_br
            if r_total <= 0:
                raise StudyError(f"Source '{row['_line']}': the capacitor needs a resistance (its own or the cable) above zero.")
            s = capacitor(un * (1.05 if charged else 1.0), c, r_total, l_br)
            s['inner'] = un / s['ip'] - ry if un / s['ip'] > ry else un / s['ip']
        else:
            i_r, r_m = _need(row, 'a', 'the rated current of the motor in A'), _need(row, 'b', 'the armature resistance in milliohm') / 1e3
            l_m, run_down = number(row['c'], 500.0, 0) / 1e6, (number(row['d']) or 500.0) / 1e3
            if i_r * r_m >= un:
                raise StudyError(f"Source '{row['_line']}': the armature resistance is too large for this current and voltage.")
            s = motor(un, i_r, r_m, r_m + r_br, l_m + l_br, run_down)
            s['inner'] = r_m + r_line
        sources.append({**s, 'kind': kind, 'name': row['name'] or kind.capitalize()})
    if not sources:
        raise StudyError('Enter at least one source: battery, rectifier, capacitor or motor.')
    for s in sources:
        others = [1 / o['inner'] for o in sources if o is not s]
        if ry > 0 and others:
            r_res = 1 / sum(others)
            s['share'] = r_res * (s['inner'] + ry) / (r_res * s['inner'] + s['inner'] * ry + r_res * ry)
        else:
            s['share'] = 1.0
    simple = ctx.text('method', 'iec') == 'ieee'
    if simple:
        # resistive method of the American practice: battery E / R, charger at its current limit, no build-up
        limit = ctx.num('charger_limit', 1.5, 1, 20)
        for s in sources:
            s['share'] = 1.0
            if s['kind'] == 'battery':
                total = s['inner'] + ry
                s['ip'] = s['ik'] = un * (1.05 if charged else 0.9) / total
            elif s['kind'] == 'rectifier':
                s['ip'] = s['ik'] = limit * s['rated']
            elif s['kind'] == 'capacitor':
                s['ip'] = s['ik'] = 0.0
            s['wave'] = (lambda level: lambda t: np.full(np.shape(t), level))(s['ip'] if s['kind'] != 'motor' else 0.0) if s['kind'] != 'motor' else s['wave']
            s['tp'] = 0.0 if s['kind'] != 'motor' else s['tp']
    end = max(t_fault, 0.05)
    t = np.unique(np.concatenate([np.linspace(0, min(end, 0.03), 1500), np.linspace(0, end, 1500), [s['tp'] for s in sources if s['tp'] < end]]))
    waves = [s['share'] * s['wave'](t) for s in sources]
    total = np.sum(waves, axis=0)
    peak = int(np.argmax(total))
    ip, tp = float(total[peak]), float(t[peak])
    ik = sum(s['share'] * s['ik'] for s in sources)
    inside = t <= t_fault
    joule = float(np.trapezoid(total[inside] ** 2, t[inside]) if hasattr(np, 'trapezoid') else np.trapz(total[inside] ** 2, t[inside]))
    at_end = float(np.interp(t_fault, t, total))
    result = Result('DC Short Circuit (IEEE 946)' if simple else 'DC Short Circuit (IEC 61660)')
    if simple:
        result.note('American practice (IEEE 946): battery voltage over the total resistance, chargers at their current limit, capacitors left out, no build-up time.')
    breaking = ctx.num('breaking_ka', None)
    if breaking:
        ok = ip / 1000 <= breaking
        result.verdict('good' if ok else 'bad', f"The peak of {fmt(ip / 1000, 2)} kA is {'within' if ok else 'above'} the breaking capacity of {breaking:g} kA.", f'Peak after {fmt(1000 * tp, 2)} ms, steady state {fmt(ik / 1000, 2)} kA.')
    else:
        result.verdict('info', f'The fault current peaks at {fmt(ip / 1000, 2)} kA after {fmt(1000 * tp, 2)} ms.', f'Steady state: {fmt(ik / 1000, 2)} kA.')
    result.tile(f'{fmt(ip / 1000, 2)} kA', 'peak current ip')
    result.tile(f'{fmt(1000 * tp, 2)} ms', 'time to peak')
    result.tile(f'{fmt(ik / 1000, 2)} kA', 'quasi steady-state current Ik')
    result.tile(f'{fmt(math.sqrt(joule / t_fault) / 1000, 2)} kA', f'thermal equivalent for {fmt(1000 * t_fault, 0)} ms')
    step = max(1, len(t) // 500)
    keep = sorted(set(range(0, len(t), step)) | {peak})
    series = [{'name': 'Total', 'x': [1000 * float(t[n]) for n in keep], 'y': [float(total[n]) / 1000 for n in keep], 'bold': True}]
    if len(sources) > 1:
        series += [{'name': s['name'], 'x': [1000 * float(t[n]) for n in keep], 'y': [float(w[n]) / 1000 for n in keep]} for s, w in zip(sources, waves)]
    result.chart('Fault current', series, 'Time (ms)', 'kA')
    result.table('Sources', [('name', 'Source'), ('kind', 'Type'), ('ip0', 'Peak alone (kA)', 3), ('ik0', 'Steady state alone (kA)', 3), ('tp', 'Time to peak (ms)', 2), ('share', 'Factor for the common branch', 3), ('ip', 'Peak in the fault (kA)', 3), ('ik', 'Steady state in the fault (kA)', 3)],
                 [{'name': s['name'], 'kind': s['kind'], 'ip0': s['ip'] / 1000, 'ik0': s['ik'] / 1000, 'tp': 1000 * s['tp'], 'share': s['share'], 'ip': s['share'] * s['ip'] / 1000, 'ik': s['share'] * s['ik'] / 1000} for s in sources])
    gap = ctx.num('arc_gap_mm', None, 0)
    if gap:
        _arc_flash(ctx, result, un, max(ip, 1.0), gap)
    result.note(f"{'Highest' if charged else 'Lowest'} current: battery at {'1.05' if charged else '0.9'} times the rated voltage. Current at the end of {fmt(1000 * t_fault, 0)} ms: {fmt(at_end / 1000, 2)} kA. Joule integral: {fmt(joule / 1e6, 3)} MA²s.",
                'The rise of the battery current comes from its R-L circuit and a 30 ms battery time constant; the capacitor current is the exact R-L-C discharge; the standard reads both from diagrams.',
                'Motors run down after the fault, so their current fades to zero. Converters with current limiting (switched-mode chargers, DC/DC) are not rectifiers in this sense: use their limited current.')
    return result.done(ip_a=ip, ik_a=ik, tp_s=tp, sources=[{'name': s['name'], 'ip_a': s['ip'], 'ik_a': s['ik'], 'tp_s': s['tp'], 'share': s['share']} for s in sources])
