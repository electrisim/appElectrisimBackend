"""Find element parameters from measurements, or the constants of a controller from a recorded step."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from .common import Result, StudyError, fmt, number, plural, text_rows

TABLES = ('line', 'trafo', 'trafo3w', 'load', 'gen', 'sgen', 'ext_grid', 'shunt', 'impedance', 'storage', 'ward', 'xward', 'bus')
QUANTITY = {'vm_pu': ('bus',), 'va_degree': ('bus',), 'loading_percent': ('line', 'trafo', 'trafo3w'), 'i_ka': ('line',), 'p_from_mw': ('line', 'impedance'), 'q_from_mvar': ('line', 'impedance'), 'p_to_mw': ('line', 'impedance'), 'q_to_mvar': ('line', 'impedance'), 'pl_mw': ('line', 'trafo', 'trafo3w'), 'p_hv_mw': ('trafo', 'trafo3w'), 'q_hv_mvar': ('trafo', 'trafo3w'),
            'p_lv_mw': ('trafo', 'trafo3w'), 'q_lv_mvar': ('trafo', 'trafo3w'), 'i_hv_ka': ('trafo', 'trafo3w'), 'i_lv_ka': ('trafo', 'trafo3w'), 'p_mw': ('ext_grid', 'gen', 'sgen', 'load'), 'q_mvar': ('ext_grid', 'gen', 'sgen', 'load')}
SD = {'vm_pu': 0.003, 'va_degree': 0.1, 'loading_percent': 1.0}


def _find(ctx, tables, name):
    for table in tables:
        if table in ctx.net and len(ctx.net[table]):
            i = ctx.find(table, name)
            if i is not None:
                return table, i
    return None


def run(ctx):
    return _step(ctx) if ctx.text('study') == 'step_identification' else _network(ctx)


def _network(ctx):
    if ctx.net is None:
        raise StudyError('Draw the network first.')
    ctx.require_network('Parameter identification')
    net = ctx.net
    unknown = []
    for row in text_rows(ctx.params.get('unknown'), ('element', 'column', 'low', 'high')):
        at = _find(ctx, TABLES, row['element'])
        if at is None:
            raise StudyError(f"There is no element '{row['element']}'.")
        table, i = at
        if row['column'] not in net[table].columns or net[table][row['column']].dtype.kind not in 'fiu':
            names = [c for c in net[table].columns if net[table][c].dtype.kind == 'f']
            raise StudyError(f"'{row['element']}' has no number called '{row['column']}'. Possible: {', '.join(names[:30])}.")
        now = float(net[table].at[i, row['column']])
        low, high = number(row['low']), number(row['high'])
        if low is None or high is None:
            low, high = sorted((0.1 * now, 5 * now)) if now else (0.0, 1.0)
        if not low < high:
            raise StudyError(f"The limits of {row['column']} of '{row['element']}' are the wrong way round.")
        net[table][row['column']] = net[table][row['column']].astype(float)
        unknown.append({'table': table, 'idx': i, 'column': row['column'], 'low': low, 'high': high, 'now': now})
    if not unknown:
        raise StudyError('Name at least one parameter to find: element; column; lower limit; upper limit.')
    if len(unknown) > 12:
        raise StudyError('At most 12 parameters can be found in one run.')
    cases = {}
    for row in text_rows(ctx.params.get('operating_points'), ('case', 'element', 'column', 'value')):
        at, value = _find(ctx, TABLES, row['element']), number(row['value'])
        if at is None or row['column'] not in net[at[0]].columns or value is None:
            raise StudyError(f"Operating point '{row['_line']}': write case; element; column; value.")
        cases.setdefault(row['case'], []).append((*at, row['column'], value))
        net[at[0]][row['column']] = net[at[0]][row['column']].astype(float) if net[at[0]][row['column']].dtype.kind in 'iu' else net[at[0]][row['column']]
    measured = []
    for row in text_rows(ctx.params.get('measurements'), ('case', 'element', 'quantity', 'value', 'sd')):
        quantity, value = row['quantity'].lower(), number(row['value'])
        at = _find(ctx, QUANTITY.get(quantity, ()), row['element'])
        if quantity not in QUANTITY:
            raise StudyError(f"'{row['quantity']}' is not a known quantity. Possible: {', '.join(QUANTITY)}.")
        if at is None or value is None:
            raise StudyError(f"Measurement '{row['_line']}': write case; element; quantity; value.")
        measured.append({'case': row['case'], 'table': at[0], 'idx': at[1], 'quantity': quantity, 'value': value, 'sd': number(row['sd'], None, 1e-9) or SD.get(quantity, max(0.01 * abs(value), 1e-4))})
    if len(measured) < len(unknown):
        raise StudyError(f'{plural(len(measured), "measurement")} cannot fix {plural(len(unknown), "parameter")}.')
    names = list(dict.fromkeys(m['case'] for m in measured))
    if len(names) > 60:
        raise StudyError('At most 60 operating points can be used in one run.')
    base = {(t, i, c): net[t].at[i, c] for rows in cases.values() for t, i, c, _v in rows}

    def simulate(values):
        for u, value in zip(unknown, values):
            net[u['table']].at[u['idx'], u['column']] = float(value)
        out = np.full(len(measured), np.nan)
        for case in names:
            for (t, i, c), value in base.items():
                net[t].at[i, c] = value
            for t, i, c, value in cases.get(case, []):
                net[t].at[i, c] = value
            if ctx.try_solve(max_plans=1):
                for k, m in enumerate(measured):
                    if m['case'] == case:
                        out[k] = float(net[f"res_{m['table']}"].at[m['idx'], m['quantity']])
        return out
    low, high = np.array([u['low'] for u in unknown]), np.array([u['high'] for u in unknown])
    target, sd = np.array([m['value'] for m in measured]), np.array([m['sd'] for m in measured])

    def residual(p):
        return np.nan_to_num((simulate(low + p * (high - low)) - target) / sd, nan=1e3, posinf=1e3, neginf=-1e3)
    first = np.clip((np.array([u['now'] for u in unknown]) - low) / (high - low), 0.02, 0.98)
    rng = np.random.default_rng(1)
    best = None
    for start in [first, np.full(len(unknown), 0.5)] + [rng.random(len(unknown)) for _ in range(2)]:
        found = least_squares(residual, start, bounds=(0, 1), diff_step=1e-4, x_scale=1.0, max_nfev=40)
        if best is None or found.cost < best.cost:
            best = found
        if best.cost < 2 * len(measured):
            break
    before = residual(first)
    values = low + best.x * (high - low)
    model = simulate(values)
    _u, singular, vt = np.linalg.svd(best.jac, full_matrices=False)
    weak = singular < 1e-3 * max(singular.max(), 1e-12)
    spread = np.sqrt(np.sum((vt.T / np.maximum(singular, 1e-12)) ** 2, axis=1)) * (high - low)
    loose = [unknown[k] for k in range(len(unknown)) if singular.max() < 1e-9 or np.any(np.abs(vt[weak][:, k]) > 0.3)]
    edge = [u for u, x in zip(unknown, best.x) if x < 1e-3 or x > 1 - 1e-3]
    worst = float(np.max(np.abs((model - target) / sd)))
    result = Result('Parameter Identification')

    def label(u):
        return f"{u['column']} of {ctx.name(u['table'], u['idx'])}"
    if loose:
        result.verdict('warn', 'The measurements do not fix every parameter: ' + ', '.join(label(u) for u in loose) + ' can take many values.', 'Add measurements at other places or at another load.')
    elif worst > 4:
        result.verdict('bad', f'No values inside the limits explain the measurements: the largest difference is {fmt(worst, 1)} standard deviations.')
    else:
        result.verdict('good', f'{plural(len(unknown), "parameter")} found; the model now follows all {plural(len(measured), "measurement")}.', 'At a limit: ' + ', '.join(label(u) for u in edge) + '.' if edge else '')
    result.tile(fmt(float(np.sqrt(np.mean(((model - target) / sd) ** 2))), 2), 'mean difference (standard deviations)')
    result.tile(fmt(float(np.sqrt(np.mean(before ** 2))), 2), 'before, with the drawn values')
    result.table('Parameters', [('element', 'Element'), ('column', 'Parameter'), ('now', 'Drawn', 5), ('value', 'Found', 5), ('sd', '± standard error', 5), ('low', 'Lower limit', 4), ('high', 'Upper limit', 4)],
                 [{'element': ctx.name(u['table'], u['idx']), 'column': u['column'], 'now': u['now'], 'value': float(v), 'sd': None if u in loose else float(s), 'low': u['low'], 'high': u['high'], '_tone': 'warn' if u in loose or u in edge else '', **ctx.row_ref(u['table'], u['idx'])} for u, v, s in zip(unknown, values, spread)])
    result.table('Measured against calculated', [('case', 'Case'), ('element', 'Element'), ('quantity', 'Quantity'), ('value', 'Measured', 4), ('model', 'Calculated', 4), ('ratio', 'Difference / std. dev.', 2)],
                 [{'case': m['case'], 'element': ctx.name(m['table'], m['idx']), 'quantity': m['quantity'], 'value': m['value'], 'model': None if math.isnan(c) else float(c), 'ratio': None if math.isnan(c) else abs(float(c) - m['value']) / m['sd'], **ctx.row_ref(m['table'], m['idx'])} for m, c in zip(measured, model)])
    result.note('Least squares over all operating points at once; the drawn network gives the start values.', 'The diagram is not changed. Enter the found values in the dialogs of the elements.')
    return result.done(values={f"{ctx.name(u['table'], u['idx'])}.{u['column']}": float(v) for u, v in zip(unknown, values)}, loose=[label(u) for u in loose])


def response(kind, t, p):
    """Unit step response at the times ``t`` (s) of K, T, delay or K, natural frequency, damping, delay."""
    s = np.maximum(t - p[-1], 0)
    if kind == 'first':
        return p[0] * (1 - np.exp(-s / p[1]))
    w, d = p[1], p[2]
    if abs(d - 1) < 1e-4:
        return p[0] * (1 - np.exp(-w * s) * (1 + w * s))
    if d < 1:
        r = math.sqrt(1 - d * d)
        return p[0] * (1 - np.exp(-d * w * s) * (np.cos(w * r * s) + d / r * np.sin(w * r * s)))
    r = math.sqrt(d * d - 1)
    a, b = w * (d - r), w * (d + r)
    return p[0] * (1 - (b * np.exp(-a * s) - a * np.exp(-b * s)) / (b - a))


def _step(ctx):
    rows = [(number(r['t']), number(r['y'])) for r in text_rows(ctx.params.get('recording'), ('t', 'y'))]
    rows = sorted((r for r in rows if None not in r), key=lambda r: r[0])
    if len(rows) < 8:
        raise StudyError('Give at least 8 points of the recording: time in seconds; value.')
    t, y = (np.array(c, float) for c in zip(*rows))
    size, at = ctx.num('step_size', 1.0), ctx.num('step_time', 0.0)
    if not size:
        raise StudyError('The size of the step cannot be zero.')
    before = y[t <= at]
    offset = float(before.mean()) if len(before) else float(y[0])
    x, z = t - at, (y - offset) / size
    span = float(x.max())
    if span <= 0:
        raise StudyError('The recording ends before the step.')
    gain = float(np.mean(z[-max(3, len(z) // 10):])) or 1.0
    fits = {}
    for kind in ('first', 'second'):
        best = None
        starts = [[gain, span / k, 0.0] for k in (3, 10, 40)] if kind == 'first' else [[gain, 2 * math.pi * k / span, d, 0.0] for k in (1, 3, 8, 20) for d in (0.2, 0.8)]
        bound = 20 * abs(gain) + 1e-9
        limits = ([-bound, span / 1e5, 0], [bound, 100 * span, span / 2]) if kind == 'first' else ([-bound, 1e-3 / span, 0.001, 0], [bound, 1e4 / span, 20, span / 2])
        for start in starts:
            found = least_squares(lambda p: response(kind, x, p) - z, start, bounds=limits, x_scale=np.maximum(np.abs(start), 1e-3 * np.array(limits[1])), max_nfev=400)
            if best is None or found.cost < best.cost:
                best = found
        rest = float(np.sqrt(np.mean(best.fun ** 2)))
        fits[kind] = (best.x, rest, 100 * (1 - rest / max(float(z.std()), 1e-12)), len(z) * math.log(max(rest, 1e-12) ** 2) + 2 * len(best.x))
    choice = ctx.text('order', 'auto')
    kind = choice if choice in fits else min(fits, key=lambda k: fits[k][3])
    p, _rest, fit, _aic = fits[kind]
    result = Result('Parameter Identification: Step Response')
    rows = [('Gain K', p[0], ''), ('Time constant T', p[1], 's'), ('Dead time', p[2], 's')] if kind == 'first' else [('Gain K', p[0], ''), ('Natural frequency', p[1], 'rad/s'), ('Damping', p[2], ''), ('Dead time', p[3], 's')]
    result.verdict('good' if fit > 90 else 'warn', f'A {kind}-order model follows the recording with a fit of {fmt(fit, 1)} %.', '' if fit > 90 else 'The recording has more dynamics or noise than this model can show.')
    for name, value, unit in rows:
        result.tile(f'{fmt(value, 4)} {unit}'.strip(), name)
    fine = np.linspace(float(t.min()), float(t.max()), 400)
    result.chart('Recording and model', [{'name': 'recording', 'x': t.tolist(), 'y': y.tolist()}, {'name': 'model', 'x': fine.tolist(), 'y': (offset + size * np.where(fine >= at, response(kind, fine - at, p), 0)).tolist()}], 'Time (s)', '')
    result.table('Both models', [('kind', 'Model'), ('fit', 'Fit (%)', 2), ('p', 'Constants')], [{'kind': k + ' order', 'fit': f[2], 'p': ', '.join(fmt(v, 4) for v in f[0])} for k, f in fits.items()])
    formula = 'K e^(-s Td) / (1 + s T)' if kind == 'first' else 'K wn² e^(-s Td) / (s² + 2 d wn s + wn²)'
    result.note(f'Model: {formula}.', '100 % is a perfect fit, 0 % is no better than the mean value.')
    return result.done(order=kind, constants=[float(v) for v in p], fit=fit)
