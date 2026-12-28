"""Equivalent circuit of an induction motor from its data sheet (double-cage model, least squares)."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from .common import Result, StudyError, fmt


def performance(p, slip):
    """Current (complex, p.u.), torque and input power of the double-cage circuit at 1 p.u. voltage.

    p = rs, xs, xm, r1, x1, r2, x2; base: rated apparent input power. Torque in p.u. of that base.
    """
    rs, xs, xm, r1, x1, r2, x2 = p
    slip = np.maximum(np.asarray(slip, float), 1e-6)
    y1, y2 = 1 / (r1 / slip + 1j * x1), 1 / (r2 / slip + 1j * x2)
    zp = 1 / (1 / (1j * xm) + y1 + y2)
    current = 1 / (rs + 1j * xs + zp)
    inner = np.abs(current * zp) ** 2
    return current, inner * (np.abs(y1) ** 2 * r1 / slip + np.abs(y2) ** 2 * r2 / slip), current.real


def identify(cos_phi, eta, slip, i_start, t_start, t_max):
    """Fit in p.u. of the rated input power. Torques are given relative to the rated torque."""
    rated_torque = cos_phi * eta / (1 - slip)
    reactive = math.sqrt(1 - cos_phi ** 2)
    slips = np.r_[np.linspace(slip * 1.2, 1, 160)]

    def quantities(logs):
        p = np.exp(logs)
        i, t, power = performance(p, slip)
        i1, t1, _ = performance(p, 1.0)
        _, curve, _ = performance(p, slips)
        return np.array([float(t) / rated_torque, float(power) / cos_phi, float(-i.imag) / reactive if reactive > 1e-3 else 1.0, float(abs(i1)) / i_start, float(t1) / rated_torque / t_start, float(curve.max()) / rated_torque / t_max])

    def residual(logs):
        # the weak second term keeps the badly determined parameters near usual values
        return np.r_[quantities(logs) - 1, 0.003 * (logs - np.log(usual))]
    usual = np.array([0.02, 0.09, 3.0, max(slip, 0.003), 0.18, 0.09, 0.08])
    best = None
    for scale in (1.0, 0.6, 1.7):
        start = np.log(usual * np.array([1, scale, 1, 1, scale, 1 / scale, scale]))
        fit = least_squares(residual, start, bounds=(np.log(usual / 60), np.log(usual * 60)), max_nfev=400)
        if best is None or fit.cost < best.cost:
            best = fit
    return np.exp(best.x), quantities(best.x)


def run(ctx):
    u, power, f = ctx.num('voltage_kv', 6.0, 0.05), ctx.num('p_kw', 500.0, 0.1), ctx.num('frequency', 50.0)
    cos_phi, eta = ctx.num('cos_phi', 0.88, 0.3, 0.99), ctx.num('efficiency_percent', 95.0, 30, 99.9) / 100
    poles, speed = int(ctx.num('pole_pairs', 2, 1, 30)), ctx.num('speed_rpm', 1485.0, 1)
    sync = 60 * f / poles
    slip = 1 - speed / sync
    if not 0 < slip < 0.3:
        raise StudyError(f'With {poles} pole pairs at {f:g} Hz the synchronous speed is {fmt(sync, 0)} rpm: the rated speed must be a little below it.')
    i_start, t_start, t_max = ctx.num('i_start', 6.0, 1.5, 15), ctx.num('t_start', 1.2, 0.05, 6), ctx.num('t_max', 2.3, 1.05, 8)
    if t_max < t_start:
        raise StudyError('The breakdown torque cannot be below the starting torque.')
    p, q = identify(cos_phi, eta, slip, i_start, t_start, t_max)
    s_in = power / (cos_phi * eta) / 1000                     # MVA
    zb = u ** 2 / s_in
    current = s_in / (math.sqrt(3) * u)                       # kA
    names = ('Rs', 'Xs', 'Xm', 'Rr1', 'Xr1', 'Rr2', 'Xr2')
    text = ('Stator resistance', 'Stator leakage reactance', 'Magnetising reactance', 'Rotor resistance, running cage', 'Rotor reactance, running cage', 'Rotor resistance, starting cage', 'Rotor reactance, starting cage')
    errors = [100 * (v - 1) for v in q]
    worst = max(abs(e) for e in errors)
    result = Result('Motor Parameter Identification')
    result.verdict('good' if worst < 5 else 'bad', f'The circuit reproduces the data sheet within {fmt(worst, 2)} %.' if worst < 5 else f'The data sheet values do not fit one double-cage motor: the largest difference is {fmt(worst, 1)} %.',
                   '' if worst < 5 else 'Check the starting torque, the breakdown torque and the starting current: one of them contradicts the others.')
    result.tile(f'{fmt(1000 * current, 1)} A', 'rated current')
    result.tile(f'{fmt(9550 * power / speed, 0)} Nm', 'rated torque')
    result.tile(f'{fmt(100 * slip, 2)} %', 'rated slip')
    rpm = np.r_[np.linspace(0, 0.9 * sync, 120), np.linspace(0.9 * sync, 0.9999 * sync, 120)]
    i, t, _ = performance(p, 1 - rpm / sync)
    rated_torque = cos_phi * eta / (1 - slip)
    result.chart('Torque and current against speed', [{'name': 'Torque / rated torque', 'x': rpm.tolist(), 'y': (t / rated_torque).tolist()}, {'name': 'Current / rated current', 'x': rpm.tolist(), 'y': np.abs(i).tolist()}], 'Speed (rpm)', 'multiple of the rated value')
    result.table('Equivalent circuit', [('name', 'Symbol'), ('what', 'Parameter'), ('pu', 'p.u.', 5), ('ohm', 'Ohm', 4)], [{'name': n, 'what': w, 'pu': float(v), 'ohm': float(v) * zb} for n, w, v in zip(names, text, p)],
                 f'Base: rated apparent input power {fmt(1000 * s_in, 1)} kVA and {u:g} kV. Rotor values referred to the stator.')
    result.table('Data sheet against the circuit', [('name', 'Quantity'), ('sheet', 'Data sheet', 3), ('model', 'Circuit', 3), ('error', 'Difference (%)', 2)],
                 [{'name': n, 'sheet': s, 'model': s * v, 'error': e} for n, s, v, e in zip(('Rated torque (p.u.)', 'Rated power factor (active current)', 'Rated reactive current (p.u.)', 'Starting current / rated', 'Starting torque / rated', 'Breakdown torque / rated'),
                                                                                             (1.0, cos_phi, math.sqrt(1 - cos_phi ** 2), i_start, t_start, t_max), q, errors)])
    result.note('Iron and friction losses are not separated: they count as stator losses.', 'Use the values in the Motor element for Motor Starting and Transient Stability.')
    return result.done(parameters=dict(zip(names, map(float, p))), worst_percent=worst)
