"""State estimation (weighted least squares) with a check of the measurements for gross errors.

Measurements come from the text box (one per line) or, to try the study, from a load flow with
random noise and one wrong meter.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandapower as pp
from scipy.stats import chi2

from .common import Result, StudyError, fmt, number, plural, text_rows

TYPES = {'v': 'v', 'u': 'v', 'p': 'p', 'q': 'q', 'i': 'i'}
UNIT = {'v': 'p.u.', 'p': 'MW', 'q': 'MVAr', 'i': 'kA'}
SIDES = {'line': {'from': 'from', 'to': 'to', '': 'from'}, 'trafo': {'hv': 'hv', 'lv': 'lv', '': 'hv'},
         'trafo3w': {'hv': 'hv', 'mv': 'mv', 'lv': 'lv', '': 'hv'}, 'bus': {'': None}}
# Bus powers are entered as generation minus load; pandapower measures them as consumption.
BUS_SIGN = -1.0


def _measurements(ctx):
    """[{type, table, idx, side, value, sd}] from the text box."""
    out = []
    for row in text_rows(ctx.params.get('measurements'), ('type', 'element', 'side', 'value', 'sd')):
        kind = TYPES.get(row['type'].lower())
        if kind is None:
            if not out and row['type'].lower() in ('type', 'quantity'):
                continue       # a header line
            raise StudyError(f"Measurement '{row['_line']}': the first column must be V, P, Q or I.")
        table = idx = None
        for candidate in (('bus',) if kind == 'v' else ('line', 'trafo', 'trafo3w', 'bus')):
            idx = ctx.find(candidate, row['element'])
            if idx is not None:
                table = candidate
                break
        if table is None:
            raise StudyError(f"Measurement '{row['_line']}': there is no {'bus' if kind == 'v' else 'element'} called '{row['element']}'.")
        if kind == 'i' and table == 'bus':
            raise StudyError(f"Measurement '{row['_line']}': a current is measured in a line or transformer, not at a bus.")
        side = SIDES[table].get(row['side'].lower(), 'wrong') if table != 'bus' else None
        if side == 'wrong':
            raise StudyError(f"Measurement '{row['_line']}': the side must be {' or '.join(s for s in SIDES[table] if s)}.")
        value = number(row['value'])
        if value is None:
            raise StudyError(f"Measurement '{row['_line']}': the value is missing.")
        sd = number(row['sd']) or (0.004 if kind == 'v' else max(0.02 * abs(value), 0.01))
        out.append({'type': kind, 'table': table, 'idx': int(idx), 'side': side, 'value': value, 'sd': abs(sd)})
    return out


def _value(net, m):
    t, i, side, kind = m['table'], m['idx'], m['side'], m['type']
    if t == 'bus':
        if kind == 'v':
            return float(net.res_bus.vm_pu.at[i])
        # Shunts belong to the network model, so a bus measurement counts generators and loads only.
        column = {'p': 'p_mw', 'q': 'q_mvar'}[kind]
        shunts = float(net.res_shunt[column][net.shunt.bus == i].sum()) if len(net.shunt) else 0.0
        return shunts - float(net.res_bus[column].at[i])
    column = {'p': f'p_{side}_mw', 'q': f'q_{side}_mvar', 'i': f'i_{side}_ka'}[kind]
    return float(net[f'res_{t}'][column].at[i])


def _simulated(ctx):
    net = ctx.net
    ctx.solve()
    rng = np.random.default_rng(int(ctx.num('seed', 1)))
    out = []
    for b in ctx.supplied():
        out.append({'type': 'v', 'table': 'bus', 'idx': b, 'side': None, 'sd': 0.004})
        out += [{'type': k, 'table': 'bus', 'idx': b, 'side': None} for k in 'pq']
    for t, side in (('line', 'from'), ('trafo', 'hv')):
        for i in net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else []:
            out += [{'type': k, 'table': t, 'idx': int(i), 'side': side} for k in 'pq']
    out = [m for m in out if math.isfinite(_value(net, m))]
    scale = max([abs(_value(net, m)) for m in out if m['type'] == 'p'] or [1.0])
    for m in out:
        true = _value(net, m)
        m['sd'] = m.get('sd') or max(0.01 * abs(true), 0.002 * scale)
        m['value'] = true + float(rng.normal(0, m['sd']))
    if ctx.flag('gross_error', True):
        flows = [m for m in out if m['type'] == 'p' and m['table'] != 'bus'] or [m for m in out if m['type'] == 'p']
        wrong = max(flows, key=lambda m: abs(m['value']))
        wrong['value'] *= -1.0     # a meter connected the wrong way round
        wrong['planted'] = True
    return out


def _as_wards(ctx, net):
    """pandapower's estimator has no extended wards: their load flow power is taken as a ward of the same bus."""
    if len(net.xward):
        ctx.solve()
        for i in net.xward.index[net.xward.in_service.astype(bool)]:
            pp.create_ward(net, int(net.xward.bus.at[i]), ps_mw=float(ctx.net.res_xward.p_mw.at[i]), qs_mvar=float(ctx.net.res_xward.q_mvar.at[i]), pz_mw=0.0, qz_mvar=0.0)
        net.xward.drop(net.xward.index, inplace=True)


def _estimate(ctx, measurements):
    from pandapower.estimation import estimate
    net = copy.deepcopy(ctx.net)
    _as_wards(ctx, net)
    if 'measurement' in net and len(net.measurement):
        net.measurement.drop(net.measurement.index, inplace=True)
    for m in measurements:
        sign = BUS_SIGN if m['table'] == 'bus' and m['type'] in 'pq' else 1.0
        pp.create_measurement(net, m['type'], m['table'], sign * m['value'], m['sd'], m['idx'], side=m['side'])
    try:
        outcome = estimate(net, algorithm='wls', init='flat', tolerance=1e-6, maximum_iterations=50)
        ok = outcome['success'] if isinstance(outcome, dict) else bool(outcome)
    except Exception as exc:
        text = str(exc)
        if 'observ' in text.lower() or 'singular' in text.lower() or 'measurements' in text.lower():
            raise StudyError(f'There are not enough measurements to determine the state of the network ({len(measurements)} given). '
                             'Measure the voltage at one bus at least, and P and Q in enough lines or buses to reach every bus.')
        raise StudyError(f'The state estimation failed: {exc}')
    if not ok:
        raise StudyError('The state estimation does not converge. Check the values and units (MW, MVAr, p.u., kA) and the sign of the measurements.')
    return net


def _estimated(net, m):
    t, i, side, kind = m['table'], m['idx'], m['side'], m['type']
    if t == 'bus':
        frame = net.res_bus_est
        if kind == 'v':
            return float(frame.vm_pu.at[i])
        column = {'p': 'p_mw', 'q': 'q_mvar'}[kind]
        rows = net.shunt[(net.shunt.bus == i) & net.shunt.in_service.astype(bool)]
        scale = (float(frame.vm_pu.at[i]) * float(net.bus.vn_kv.at[i]) / rows.vn_kv.astype(float)) ** 2
        return float((rows[column] * rows.step * scale).sum()) - float(frame[column].at[i])
    column = {'p': f'p_{side}_mw', 'q': f'q_{side}_mvar', 'i': f'i_{side}_ka'}[kind]
    return float(net[f'res_{t}_est'][column].at[i])


def run(ctx):
    ctx.require_network('State estimation')
    if ctx.text('phases', 'balanced') == 'unbalanced':
        from . import state_estimation_3ph
        return state_estimation_3ph.run(ctx)
    simulated = ctx.text('source', 'simulate') == 'simulate'
    measurements = _simulated(ctx) if simulated else _measurements(ctx)
    if not measurements:
        raise StudyError('Enter the measurements, one per line: quantity; element; side; value; standard deviation.')
    if not any(m['type'] == 'v' for m in measurements):
        raise StudyError('At least one voltage measurement is needed.')
    states = 2 * len([b for b in ctx.net.bus.index if bool(ctx.net.bus.at[b, 'in_service'])]) - 1
    threshold = ctx.num('threshold', 4.0, 2, 10)
    removed, used = [], list(measurements)
    net = _estimate(ctx, used)
    first_cost = None
    while True:
        for m in used:
            m['estimate'] = _estimated(net, m)
            m['score'] = abs(m['value'] - m['estimate']) / m['sd']
        cost = sum(m['score'] ** 2 for m in used)
        freedom = max(1, len(used) - states)
        limit = float(chi2.ppf(0.99, freedom))
        first_cost = (cost, limit) if first_cost is None else first_cost
        # Remove one meter at a time: a gross error also raises the residuals of its neighbours.
        if not ctx.flag('remove_bad', True) or cost <= limit or len(removed) >= 10 or len(used) <= states:
            break
        candidates = sorted((m for m in used if m['score'] > threshold), key=lambda m: -m['score'])[:4]
        best = None
        for m in candidates:
            trial = [x for x in used if x is not m]
            try:
                attempt = _estimate(ctx, trial)
            except StudyError:
                continue
            total = sum(((x['value'] - _estimated(attempt, x)) / x['sd']) ** 2 for x in trial)
            if best is None or total < best[0]:
                best = (total, m, attempt, trial)
        if best is None or best[0] >= cost - 9:
            break
        _, m, net, used = best
        removed.append(m)
    for m in removed:
        m['estimate'] = _estimated(net, m)

    result = Result('State Estimation')
    good = cost <= limit
    if removed:
        names = ', '.join(f"{m['type'].upper()} {ctx.name(m['table'], m['idx'])}" for m in removed)
        result.verdict('good' if good else 'bad', f"{plural(len(removed), 'measurement')} did not fit and {'was' if len(removed) == 1 else 'were'} left out: {names}.",
                       'The other measurements agree with the network model.' if good else 'The other measurements still do not agree with the network model. Check switch positions and line data too.')
    else:
        result.verdict('good' if good else 'bad', 'All measurements agree with the network model.' if good else 'The measurements do not agree with the network model, and no single one explains it.',
                       '' if good else 'Check switch positions, line data and the standard deviations.')
    result.tile(len(measurements), 'measurements')
    result.tile(fmt(len(measurements) / states, 2), 'redundancy (measurements per unknown)')
    result.tile(f'{fmt(cost, 1)} / {fmt(limit, 1)}', 'weighted error / limit (chi-square, 99 %)')
    rows = []
    for m in measurements:
        out = m in removed
        rows.append({'quantity': m['type'].upper(), 'element': ctx.name(m['table'], m['idx']), 'side': m['side'] or '', 'unit': UNIT[m['type']], 'value': m['value'],
                     'estimate': m['estimate'], 'diff': m['value'] - m['estimate'], 'sd': m['sd'], 'ratio': abs(m['value'] - m['estimate']) / m['sd'],
                     'state': 'left out' if out else 'used', '_tone': 'bad' if out else None, **ctx.row_ref(m['table'], m['idx'])})
    rows.sort(key=lambda r: -r['ratio'])
    result.table('Measurements against the estimate', [('quantity', 'Quantity'), ('element', 'Element'), ('side', 'Side'), ('unit', 'Unit'), ('value', 'Measured', 4), ('estimate', 'Estimated', 4),
                                                       ('diff', 'Difference', 4), ('sd', 'Std. deviation', 4), ('ratio', 'Difference / std. dev.', 2), ('state', 'Status')], rows)
    buses = [{'bus': ctx.name('bus', b), 'vn': float(ctx.net.bus.vn_kv.at[b]), 'vm': float(net.res_bus_est.vm_pu.at[b]), 'va': float(net.res_bus_est.va_degree.at[b]),
              'p': -float(net.res_bus_est.p_mw.at[b]), 'q': -float(net.res_bus_est.q_mvar.at[b]), **ctx.row_ref('bus', b)}
             for b in net.res_bus_est.index if math.isfinite(float(net.res_bus_est.vm_pu.at[b]))]
    result.table('Estimated state', [('bus', 'Bus'), ('vn', 'kV', 2), ('vm', 'Voltage (p.u.)', 4), ('va', 'Angle (deg)', 3), ('p', 'P injected (MW)', 3), ('q', 'Q injected (MVAr)', 3)], buses)
    for r in buses:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"{fmt(r['vm'], 4)} p.u. (estimated)")
    if simulated:
        planted = next((m for m in measurements if m.get('planted')), None)
        result.note('Trial run: the measurements are the load flow results with random noise' + (
            f", and the P meter of {ctx.name(planted['table'], planted['idx'])} was given the wrong sign on purpose." if planted else '.'))
    result.note('P and Q of a bus are generation minus load, without capacitors and reactors. P and Q of a line are positive into the line at the measured side.')
    return result.done()
