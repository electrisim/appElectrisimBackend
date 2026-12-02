"""Grid-forming STATCOM sizing: converter rating and supercapacitor bank.

A STATCOM alone has no energy store, so it can only exchange reactive power. To behave as a
grid-forming unit (voltage source, synthetic inertia, damping of power oscillations, short
frequency support in an island) it has to deliver and absorb active power for seconds. That
energy comes from supercapacitors on its DC side. This study answers two questions:

1. How much active power and energy do the grid-forming duties need?
2. Which converter rating and which supercapacitor bank deliver it at end of life?

Duties (each can be switched off):

- synthetic inertia   P = -2 H S (f/f0) (df/dt) / f0, energy H S (1 - (f1/f0)^2)
- phase jump          P = V^2 sin(d_theta) / (X_coupling + X_grid), decaying with tau
- oscillation damping P = A sin(2 pi f_osc t)
- frequency support   droop with deadband, limited to a share of the plant power, for a
                      bridging time (FSM / LFSM while the turbines take over)
- fault ride-through  reactive current through a voltage dip, dIq = k dU (k-factor) on the
                      rated current of the facility or of the STATCOM; checked against the
                      short-time current of the converter (no stored energy needed)

The facility is the generating plant (Static Generators) or a load, such as a data centre (a
Load with the computational load model switched on).

What comes from the diagram: the STATCOM rating and coupling reactance, the plant rated power,
the reactive power the STATCOM carries in the solved load flow (with the park controller, plant
supervisory controller, reactor steps and tap changers), and the short-circuit power of the
grid at the STATCOM bus and at the connection point (turbines excluded).

The bank is sized by simulating an under-frequency event (discharge) and an over-frequency
event (charge) with end-of-life capacitance and resistance, and taking the smallest number of
parallel strings that keeps the bank voltage and the cell current inside their limits.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math

import numpy as np

DT = 0.005
PRE_S = 0.5
RECOVERY_S = 5.0
CHART_POINTS = 500
MAX_STRINGS = 2_000_000


class _StudyError(Exception):
    pass


def _num(value, default):
    try:
        out = float(str(value).replace(',', '.'))
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _flag(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None or value == '':
        return default
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def _r(value, digits=3):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


# --------------------------------------------------------------------------- duties

def read_duties(params, plant_mw, statcom_mva, f0):
    """Duty settings as numbers. ``plant_mw`` and ``statcom_mva`` are the bases."""
    p = params or {}
    base_kind = str(p.get('inertia_base', 'plant')).strip().lower()
    inertia_base = statcom_mva if base_kind.startswith('statcom') else plant_mw
    f_min = min(_num(p.get('f_min_hz'), f0 * 0.95), f0 - 0.01)
    f_max = max(_num(p.get('f_max_hz'), f0 * 1.03), f0 + 0.01)
    return {
        'f0': f0,
        'rocof': max(_num(p.get('rocof_hz_s'), 2.0), 0.01),
        'f_min': f_min,
        'f_max': f_max,
        'inertia': _flag(p.get('duty_inertia'), True),
        'h_s': max(_num(p.get('inertia_h_s'), 3.0), 0.0),
        'inertia_base_kind': 'statcom' if base_kind.startswith('statcom') else 'plant',
        'inertia_base_mva': inertia_base,
        'phase_jump': _flag(p.get('duty_phase_jump'), True),
        'phase_deg': min(max(_num(p.get('phase_jump_deg'), 10.0), 0.0), 90.0),
        'phase_tau': max(_num(p.get('phase_jump_tau_s'), 0.2), 0.01),
        'damping': _flag(p.get('duty_damping'), True),
        'damping_mw': max(_num(p.get('damping_percent'), 5.0), 0.0) / 100.0 * statcom_mva,
        'damping_hz': max(_num(p.get('damping_freq_hz'), 0.5), 0.01),
        'support': _flag(p.get('duty_frequency_support'), False),
        'droop': max(_num(p.get('droop_percent'), 5.0), 0.1) / 100.0,
        'deadband_hz': max(_num(p.get('deadband_mhz'), 20.0), 0.0) / 1000.0,
        'support_cap_mw': max(_num(p.get('support_range_percent'), 5.0), 0.0) / 100.0 * plant_mw,
        'support_time': max(_num(p.get('support_time_s'), 15.0), 0.0),
        'activation_hz': max(_num(p.get('activation_threshold_hz'), 0.0), 0.0),
        'activation_delay': max(_num(p.get('activation_delay_s'), 0.0), 0.0),
        'plant_mw': plant_mw,
    }


def event_profile(d, direction, phase_jump_mw):
    """Active power the STATCOM must deliver (+) or absorb (-) through a frequency event.

    ``direction`` is +1 for the under-frequency event (frequency falls, the STATCOM injects) and
    -1 for the over-frequency event. Returns arrays ``t``, ``f`` and one array per duty.
    """
    f0 = d['f0']
    f_end = d['f_min'] if direction > 0 else d['f_max']
    span = abs(f_end - f0)
    fall = span / d['rocof']
    t_fall_end = PRE_S + fall

    # when the frequency support starts: deviation beyond the threshold (or the deadband), plus the delay
    trigger = max(d['activation_hz'], d['deadband_hz'])
    t_act = None
    if d['support'] and span > trigger:
        t_act = PRE_S + trigger / d['rocof'] + d['activation_delay']
    hold = 2.0
    if t_act is not None:
        hold = max(hold, t_act + d['support_time'] + 1.0 - t_fall_end)
    t_hold_end = t_fall_end + hold
    t_end = t_hold_end + RECOVERY_S + 1.0

    t = np.arange(0.0, t_end + DT / 2, DT)
    f = np.full_like(t, f0)
    falling = (t >= PRE_S) & (t < t_fall_end)
    f[falling] = f0 - direction * d['rocof'] * (t[falling] - PRE_S)
    f[(t >= t_fall_end) & (t < t_hold_end)] = f_end
    rec = (t >= t_hold_end) & (t < t_hold_end + RECOVERY_S)
    f[rec] = f_end + (f0 - f_end) * (t[rec] - t_hold_end) / RECOVERY_S
    dfdt = np.gradient(f, DT)

    zero = np.zeros_like(t)
    after = t >= PRE_S
    p_inertia = -2.0 * d['h_s'] * d['inertia_base_mva'] * (f / f0) * dfdt / f0 if d['inertia'] else zero
    p_phase = zero.copy()
    if d['phase_jump'] and phase_jump_mw > 0:
        p_phase[after] = direction * phase_jump_mw * np.exp(-(t[after] - PRE_S) / d['phase_tau'])
    p_damp = zero.copy()
    if d['damping'] and d['damping_mw'] > 0:
        active = after & (t < t_hold_end)
        p_damp[active] = direction * d['damping_mw'] * np.sin(2 * math.pi * d['damping_hz'] * (t[active] - PRE_S))
    p_support = zero.copy()
    if t_act is not None and d['support_time'] > 0:
        deviation = np.maximum(np.abs(f - f0) - d['deadband_hz'], 0.0)
        wanted = np.minimum(deviation / f0 / d['droop'] * d['plant_mw'], d['support_cap_mw'])
        window = np.clip((t - t_act) / 0.2, 0.0, 1.0) * np.clip((t_act + d['support_time'] + 1.0 - t), 0.0, 1.0)
        p_support = direction * wanted * window
    total = p_inertia + p_phase + p_damp + p_support
    return {'t': t, 'f': f, 'p_inertia': p_inertia, 'p_phase': p_phase, 'p_damping': p_damp,
            'p_support': p_support, 'p_total': total}


def phase_jump_power(rating_mva, xc_pu, xg_pu, deg, v_pu=1.0, q_pu=0.0):
    """Active power right after a grid phase jump of ``deg`` (MW) and the internal voltage it is based on.

    A grid-forming unit is a voltage E behind its coupling reactance Xc; the grid is a source Vg behind Xg.
    Before the jump the unit carries reactive power only (q_pu of its rating, + = into the grid) at the bus
    voltage v_pu, so E = V + Xc·Q/V and Vg = V − Xg·Q/V. Right after the jump P = E·Vg·sin(Δθ)/(Xc + Xg):
    a STATCOM that supplies reactive power draws more than at 1 p.u. The result never counts less than
    with E = Vg = 1 p.u., because the reactive operating point can move before the event."""
    v = v_pu if v_pu and 0.5 < v_pu < 1.5 else 1.0
    q = q_pu or 0.0
    x = xc_pu + xg_pu
    if x <= 0:
        return 0.0, 1.0
    unit = rating_mva * math.sin(math.radians(deg)) / x
    e_int = v + xc_pu * q / v
    v_grid = v - xg_pu * q / v
    p = unit * e_int * v_grid
    return (p, e_int) if p > unit else (unit, 1.0)


def duty_table(d, phase_jump_mw, phase_note=None):
    """Peak power and energy of each duty on its own (closed-form, for the results table)."""
    f0 = d['f0']
    rows = []
    if d['inertia']:
        k = d['h_s'] * d['inertia_base_mva']
        rows.append({
            'key': 'inertia', 'label': 'Synthetic inertia',
            'peak_mw': 2.0 * k * d['rocof'] / f0 * d['f_max'] / f0,
            'energy_discharge_mj': k * (1.0 - (d['f_min'] / f0) ** 2),
            'energy_charge_mj': k * ((d['f_max'] / f0) ** 2 - 1.0),
            'basis': (f"H = {d['h_s']:g} s on {d['inertia_base_mva']:.0f} MVA "
                      f"({'plant rated power' if d['inertia_base_kind'] == 'plant' else 'STATCOM rating'}), "
                      f"RoCoF {d['rocof']:g} Hz/s, {d['f_min']:g} to {d['f_max']:g} Hz")})
    if d['phase_jump']:
        e = phase_jump_mw * d['phase_tau']
        rows.append({
            'key': 'phase_jump', 'label': 'Phase jump (voltage source behaviour)',
            'peak_mw': phase_jump_mw, 'energy_discharge_mj': e, 'energy_charge_mj': e,
            'basis': f"{d['phase_deg']:g}° step, decaying with {d['phase_tau']:g} s"
                     + (f"; {phase_note}" if phase_note else '')})
    if d['damping']:
        e = d['damping_mw'] / (math.pi * d['damping_hz'])
        rows.append({
            'key': 'damping', 'label': 'Power oscillation damping',
            'peak_mw': d['damping_mw'], 'energy_discharge_mj': e, 'energy_charge_mj': e,
            'basis': f"±{d['damping_mw']:.1f} MW at {d['damping_hz']:g} Hz (energy of one half cycle)"})
    if d['support']:
        def _power(f_end):
            dev = max(abs(f_end - f0) - d['deadband_hz'], 0.0)
            if abs(f_end - f0) <= max(d['activation_hz'], d['deadband_hz']):
                return 0.0
            return min(dev / f0 / d['droop'] * d['plant_mw'], d['support_cap_mw'])
        p_dn, p_up = _power(d['f_min']), _power(d['f_max'])
        rows.append({
            'key': 'support', 'label': 'Frequency support (FSM / LFSM bridging)',
            'peak_mw': max(p_dn, p_up),
            'energy_discharge_mj': p_dn * d['support_time'], 'energy_charge_mj': p_up * d['support_time'],
            'basis': (f"droop {d['droop'] * 100:g} %, deadband {d['deadband_hz'] * 1000:g} mHz, limited to "
                      f"{d['support_cap_mw']:.1f} MW for {d['support_time']:g} s")})
    return rows


# --------------------------------------------------------------------------- fault ride-through

def read_frt(params):
    """Settings of the fault ride-through duty (reactive current during a voltage dip)."""
    p = params or {}
    characteristic = str(p.get('frt_characteristic', 'step')).strip().lower()
    return {
        'enabled': _flag(p.get('duty_frt'), False),
        'k': max(_num(p.get('frt_k_factor'), 2.0), 0.0),
        'deadband': min(max(_num(p.get('frt_deadband_percent'), 10.0), 0.0), 50.0) / 100.0,
        'characteristic': 'continuous' if characteristic.startswith('cont') else 'step',
        'retained': min(max(_num(p.get('frt_retained_pu'), 0.0), 0.0), 1.0),
        'iq_max': max(_num(p.get('frt_iq_max_pu'), 1.0), 0.0),
        'base_kind': 'statcom' if str(p.get('frt_base', 'facility')).strip().lower().startswith('statcom') else 'facility',
        'share': min(max(_num(p.get('frt_statcom_share_percent'), 100.0), 0.0), 100.0) / 100.0,
    }


def frt_requirement(frt, facility_mva, statcom_mva, q_pre_mvar, overload, vn_kv):
    """Reactive current the STATCOM must carry through the deepest dip, and the rating it needs.

    The additional reactive current is ``k * dU`` (step characteristic: the whole dip once it leaves
    the deadband) or ``k * (dU - deadband)`` (continuous), in p.u. of the rated current of the base,
    limited to ``iq_max``. It comes on top of the reactive current before the dip. Currents are given
    as MVA at rated voltage (sqrt(3) * Un * I), the unit of the converter rating.
    """
    base_mva = statcom_mva if frt['base_kind'] == 'statcom' else facility_mva
    du = max(1.0 - frt['retained'], 0.0)
    if du <= frt['deadband'] + 1e-12:
        d_iq = 0.0
    elif frt['characteristic'] == 'continuous':
        d_iq = frt['k'] * (du - frt['deadband'])
    else:
        d_iq = frt['k'] * du
    limited = d_iq > frt['iq_max'] + 1e-12
    d_iq = min(d_iq, frt['iq_max'])
    share_mva = base_mva * frt['share']
    d_iq_mva = d_iq * share_mva
    iq_pre = float(q_pre_mvar or 0.0)
    capped = False
    if d_iq > 0:
        iq_total = iq_pre + d_iq_mva
        if iq_total > frt['iq_max'] * share_mva:
            iq_total, capped = frt['iq_max'] * share_mva, True
    else:
        iq_total = abs(iq_pre)
    iq_total = max(iq_total, 0.0)
    required = iq_total / overload
    available = statcom_mva * overload
    # The deepest dip the installed converter covers: where the current it needs reaches what it gives.
    deepest = min(frt['k'] * (1.0 - frt['deadband'] if frt['characteristic'] == 'continuous' else 1.0), frt['iq_max'])
    total_deepest = min(iq_pre + deepest * share_mva, frt['iq_max'] * share_mva) if deepest > 0 else abs(iq_pre)
    if abs(iq_pre) > available:
        covers = None                          # not even the current before the dip fits
    elif share_mva <= 0 or frt['k'] <= 0 or total_deepest <= available:
        covers = 0.0
    else:
        du_max = (available - iq_pre) / (frt['k'] * share_mva)
        if frt['characteristic'] == 'continuous':
            du_max += frt['deadband']
        if du_max <= frt['deadband'] + 1e-12:
            covers = 1.0 - frt['deadband']     # only dips inside the deadband
        else:
            covers = max(1.0 - du_max, 0.0)
    return {
        'enabled': True,
        'k_factor': frt['k'], 'deadband_percent': frt['deadband'] * 100, 'characteristic': frt['characteristic'],
        'retained_pu': frt['retained'], 'delta_u_pu': _r(du, 4), 'iq_max_pu': frt['iq_max'],
        'base_kind': frt['base_kind'], 'base_mva': _r(base_mva, 2), 'statcom_share_percent': frt['share'] * 100,
        'delta_iq_pu': _r(d_iq, 4), 'delta_iq_limited': limited, 'delta_iq_mva': _r(d_iq_mva, 2),
        'iq_pre_mva': _r(iq_pre, 2), 'iq_total_mva': _r(iq_total, 2), 'iq_total_capped': capped,
        'iq_total_ka': _r(iq_total / (math.sqrt(3) * vn_kv), 3) if vn_kv > 0 else None,
        'q_in_dip_mvar': _r(iq_total * frt['retained'], 2),
        'available_mva': _r(available, 2), 'required_rating_mva': _r(required, 2),
        'covers_down_to_pu': _r(covers, 3),
        'rating_ok': required <= statcom_mva * 1.0005,
    }


# --------------------------------------------------------------------------- supercapacitor bank

def read_bank(params):
    p = params or {}
    v_max = max(_num(p.get('bank_vmax_v'), 1500.0), 10.0)
    v_min_pct = min(max(_num(p.get('bank_vmin_percent'), 50.0), 5.0), 95.0)
    return {
        'cell_f': max(_num(p.get('cell_capacitance_f'), 3000.0), 1e-3),
        'cell_v': max(_num(p.get('cell_voltage_v'), 2.7), 0.1),
        'cell_esr_ohm': max(_num(p.get('cell_esr_mohm'), 0.29), 0.0) / 1000.0,
        'cell_imax_a': max(_num(p.get('cell_max_current_a'), 1900.0), 1.0),
        'v_max': v_max,
        'v_min': v_max * v_min_pct / 100.0,
        'eol_c': min(max(_num(p.get('eol_capacitance_percent'), 80.0), 10.0), 100.0) / 100.0,
        'eol_esr': max(_num(p.get('eol_esr_percent'), 200.0), 100.0) / 100.0,
        'eta': min(max(_num(p.get('efficiency_percent'), 97.0), 50.0), 100.0) / 100.0,
        'margin': max(_num(p.get('design_margin_percent'), 10.0), 0.0) / 100.0,
    }


def simulate_bank(p_ac_mw, c_f, r_ohm, v0, eta):
    """Bank voltage for an AC power profile (MW, + = discharge). Returns None when it cannot follow.

    ``c_f`` and ``r_ohm`` describe the whole bank (capacitance behind a series resistance).
    Returns ``(v_terminal, i_total, e_stored_mj)``.
    """
    n = len(p_ac_mw)
    v_t = np.empty(n)
    cur = np.empty(n)
    stored = np.empty(n)
    vc = v0
    for k in range(n):
        p = p_ac_mw[k] * 1e6
        p_dc = p / eta if p >= 0 else p * eta
        if r_ohm > 0:
            disc = vc * vc - 4.0 * r_ohm * p_dc
            if disc < 0 or vc <= 0:
                return None
            i = (vc - math.sqrt(disc)) / (2.0 * r_ohm)
        else:
            if vc <= 0:
                return None
            i = p_dc / vc
        v_t[k] = vc - i * r_ohm
        cur[k] = i
        stored[k] = 0.5 * c_f * vc * vc / 1e6
        vc -= i * DT / c_f
    return v_t, cur, stored


def size_bank(bank, profiles):
    """Smallest bank (parallel strings) that carries both events at end of life.

    ``profiles`` maps ``'under'`` / ``'over'`` to the AC power arrays.
    """
    n_series = int(math.ceil(bank['v_max'] / bank['cell_v'] - 1e-9))
    p_under, p_over = profiles['under'], profiles['over']
    # net AC energy drawn / returned, as a first guess of the split of the voltage window
    e_dis = max(float(np.max(np.cumsum(p_under) * DT)), 0.0) / bank['eta']
    e_chg = max(float(np.max(np.cumsum(-p_over) * DT)), 0.0) * bank['eta']
    e_total = e_dis + e_chg
    if e_total <= 0:
        raise _StudyError('No duty asks for active power, so there is nothing to size. Switch on at least '
                          'one duty with a value above zero.')
    win = bank['v_max'] ** 2 - bank['v_min'] ** 2
    c_string_eol = bank['cell_f'] / n_series * bank['eol_c']
    r_string_eol = bank['cell_esr_ohm'] * n_series * bank['eol_esr']
    n_par = max(1, int(math.floor(2.0 * e_total * 1e6 / win / c_string_eol)))
    peak_w = max(float(np.max(np.abs(p_under))), float(np.max(np.abs(p_over)))) * 1e6
    n_par = max(n_par, int(peak_w / bank['v_max'] / bank['cell_imax_a']))

    def attempt(n):
        c, r = c_string_eol * n, r_string_eol / n
        lo_ok = hi_ok = None
        # rest voltage: lowest that survives the discharge, highest that survives the charge
        a, b = bank['v_min'], bank['v_max']
        for _ in range(14):
            mid = 0.5 * (a + b)
            sim = simulate_bank(p_under, c, r, mid, bank['eta'])
            good = sim is not None and float(sim[0].min()) >= bank['v_min'] and \
                float(np.abs(sim[1]).max()) / n <= bank['cell_imax_a']
            if good:
                lo_ok, b = mid, mid
            else:
                a = mid
        if lo_ok is None:
            return None
        a, b = bank['v_min'], bank['v_max']
        for _ in range(14):
            mid = 0.5 * (a + b)
            sim = simulate_bank(p_over, c, r, mid, bank['eta'])
            good = sim is not None and float(sim[0].max()) <= bank['v_max'] and \
                float(np.abs(sim[1]).max()) / n <= bank['cell_imax_a']
            if good:
                hi_ok, a = mid, mid
            else:
                b = mid
        if hi_ok is None or hi_ok < lo_ok:
            return None
        return lo_ok, hi_ok

    found = None
    while n_par <= MAX_STRINGS:
        found = attempt(n_par)
        if found:
            break
        n_par = max(n_par + 1, int(math.ceil(n_par * 1.02)))
    if not found:
        raise _StudyError('No supercapacitor bank of a sensible size can carry these duties. Check the duty '
                          'values, the bank voltage window and the cell data.')
    n_min = n_par
    n_final = int(math.ceil(n_min * (1.0 + bank['margin'])))
    lo, hi = attempt(n_final) or found
    v_rest = 0.5 * (lo + hi)
    return {'n_series': n_series, 'n_parallel_min': n_min, 'n_parallel': n_final, 'v_rest': v_rest,
            'v_rest_low': lo, 'v_rest_high': hi,
            'c_eol_f': c_string_eol * n_final, 'r_eol_ohm': r_string_eol / n_final,
            'c_bol_f': bank['cell_f'] / n_series * n_final,
            'r_bol_ohm': bank['cell_esr_ohm'] * n_series / n_final}


def _downsample(arr, idx):
    return [round(float(v), 4) for v in np.asarray(arr)[idx]]


def sizing_core(params, plant_mw, statcom_mva, phase_jump_mw, f0=50.0, phase_note=None):
    """Duties, event simulation and bank design. No network needed (used by the tests)."""
    d = read_duties(params, plant_mw, statcom_mva, f0)
    bank = read_bank(params)
    if not d['phase_jump']:
        phase_jump_mw = 0.0
    events = {'under': event_profile(d, +1, phase_jump_mw), 'over': event_profile(d, -1, phase_jump_mw)}
    if max(float(np.max(np.abs(ev['p_total']))) for ev in events.values()) < 1e-6:
        # no duty asks for active power: a plain STATCOM (reactive power only) is enough
        return {'duties_settings': d, 'storage_needed': False, 'duties': [],
                'requirement': {'peak_mw': 0.0, 'energy_discharge_mj': 0.0, 'energy_charge_mj': 0.0},
                'bank': None, 'events': {}}
    design = size_bank(bank, {k: v['p_total'] for k, v in events.items()})

    out_events = {}
    peak_mw = 0.0
    peak_cell_a = 0.0
    peak_loss_mw = 0.0
    energy = {}
    for key, ev in events.items():
        sim = simulate_bank(ev['p_total'], design['c_eol_f'], design['r_eol_ohm'], design['v_rest'], bank['eta'])
        v_t, cur, stored = sim
        n = len(ev['t'])
        idx = np.unique(np.linspace(0, n - 1, min(n, CHART_POINTS)).astype(int))
        # keep the sharp peaks visible after thinning
        idx = np.unique(np.concatenate([idx, [int(np.argmax(np.abs(ev['p_total']))), int(np.argmin(v_t)), int(np.argmax(v_t))]]))
        cum = np.cumsum(ev['p_total']) * DT
        energy[key] = float(np.max(cum if key == 'under' else -cum))
        peak_mw = max(peak_mw, float(np.max(np.abs(ev['p_total']))))
        peak_cell_a = max(peak_cell_a, float(np.max(np.abs(cur))) / design['n_parallel'])
        peak_loss_mw = max(peak_loss_mw, float(np.max(cur ** 2)) * design['r_eol_ohm'] / 1e6)
        out_events[key] = {
            't': _downsample(ev['t'], idx), 'f': _downsample(ev['f'], idx),
            'p_total': _downsample(ev['p_total'], idx), 'p_inertia': _downsample(ev['p_inertia'], idx),
            'p_phase': _downsample(ev['p_phase'], idx), 'p_damping': _downsample(ev['p_damping'], idx),
            'p_support': _downsample(ev['p_support'], idx),
            'v_bank': _downsample(v_t, idx), 'e_stored_mj': _downsample(stored, idx),
            'peak_mw': _r(float(np.max(np.abs(ev['p_total'])))),
            'v_low': _r(float(v_t.min()), 1), 'v_high': _r(float(v_t.max()), 1),
        }

    cells = design['n_series'] * design['n_parallel']
    win = bank['v_max'] ** 2 - bank['v_min'] ** 2
    return {
        'duties_settings': d,
        'storage_needed': True,
        'duties': [{**row, 'peak_mw': _r(row['peak_mw']), 'energy_discharge_mj': _r(row['energy_discharge_mj']),
                    'energy_charge_mj': _r(row['energy_charge_mj'])} for row in duty_table(d, phase_jump_mw, phase_note)],
        'requirement': {'peak_mw': _r(peak_mw), 'energy_discharge_mj': _r(energy['under']),
                        'energy_charge_mj': _r(energy['over'])},
        'bank': {
            'cells_series': design['n_series'], 'strings': design['n_parallel'],
            'strings_without_margin': design['n_parallel_min'], 'cells_total': cells,
            'cell_capacitance_f': bank['cell_f'], 'cell_voltage_v': bank['cell_v'],
            'cell_esr_mohm': bank['cell_esr_ohm'] * 1000, 'cell_max_current_a': bank['cell_imax_a'],
            'v_max': _r(bank['v_max'], 1), 'v_min': _r(bank['v_min'], 1), 'v_rest': _r(design['v_rest'], 1),
            'v_rest_low': _r(design['v_rest_low'], 1), 'v_rest_high': _r(design['v_rest_high'], 1),
            'capacitance_new_f': _r(design['c_bol_f'], 2), 'capacitance_eol_f': _r(design['c_eol_f'], 2),
            'esr_new_mohm': _r(design['r_bol_ohm'] * 1000, 4), 'esr_eol_mohm': _r(design['r_eol_ohm'] * 1000, 4),
            'energy_rated_mj': _r(0.5 * design['c_bol_f'] * (design['n_series'] * bank['cell_v']) ** 2 / 1e6),
            'energy_usable_new_mj': _r(0.5 * design['c_bol_f'] * win / 1e6),
            'energy_usable_eol_mj': _r(0.5 * design['c_eol_f'] * win / 1e6),
            'peak_cell_current_a': _r(peak_cell_a, 1),
            'peak_bank_current_ka': _r(peak_cell_a * design['n_parallel'] / 1000, 3),
            'peak_loss_mw': _r(peak_loss_mw),
            'efficiency_percent': bank['eta'] * 100, 'eol_capacitance_percent': bank['eol_c'] * 100,
            'eol_esr_percent': bank['eol_esr'] * 100, 'design_margin_percent': bank['margin'] * 100,
        },
        'events': out_events,
    }


# --------------------------------------------------------------------------- network

def _friendly_map(in_data):
    return {str(e.get('name')): str(e.get('userFriendlyName') or e.get('name'))
            for e in in_data.values() if isinstance(e, dict) and e.get('name')}


def _build_net(in_data, x, f0):
    import pandapower as pp
    import pandapower_electrisim as pe
    with contextlib.redirect_stdout(io.StringIO()):
        net = pp.create_empty_network(f_hz=f0)
        busbars = pe.create_busbars(in_data, net)
        pe.create_other_elements(in_data, net, x, busbars)
    return net


def _find_statcom(net, ref):
    if not len(net.ssc):
        return None
    ref = str(ref or '').strip()
    if ref:
        for column in ('id', 'name'):
            if column in net.ssc.columns:
                hit = net.ssc.index[net.ssc[column].astype(str) == ref]
                if len(hit):
                    return int(hit[0])
    active = net.ssc.index[net.ssc.in_service.astype(bool)]
    return int(active[0] if len(active) else net.ssc.index[0])


def _statcom_rating(net, idx):
    """Rating of STATCOM ``idx`` from its Q max / Q min (0 when neither is set)."""
    rating = 0.0
    for col in ('q_max_mvar', 'q_min_mvar'):
        if col in net.ssc.columns:
            rating = max(rating, abs(_num(net.ssc.at[idx, col], 0.0)))
    return rating


def facility_label(facility):
    """'plant' for generation, 'facility' for a load such as a data centre."""
    return 'plant' if (facility or {}).get('kind') != 'load' else 'facility'


def _statcom_share(net, ssc_idx):
    """The part of the plant STATCOM ``ssc_idx`` serves when several STATCOMs are in service.

    The plant is split by rating; in equal parts when a STATCOM has no rating. None when the
    STATCOM is the only one in service (or is itself out of service).
    """
    if not len(net.ssc):
        return None
    active = [int(i) for i in net.ssc.index[net.ssc.in_service.astype(bool)]]
    if int(ssc_idx) not in active or len(active) < 2:
        return None
    ratings = {i: _statcom_rating(net, i) for i in active}
    basis = 'rating'
    if any(r <= 0 for r in ratings.values()):
        ratings, basis = {i: 1.0 for i in active}, 'equal'
    return {'fraction': ratings[int(ssc_idx)] / sum(ratings.values()), 'indices': active, 'basis': basis}


def _diagram_loads(in_data):
    """Balanced loads of the diagram as dicts (the computational-load flag is not in pandapower)."""
    out = []
    for key, el in (in_data or {}).items():
        if not isinstance(el, dict):
            continue
        typ = str(el.get('typ') or '')
        if not typ.startswith('Load') or typ.startswith('Load DC') or 'Asymmetric' in typ or 'Parameters' in typ:
            continue
        scaling = _num(el.get('scaling'), 1.0)
        p = _num(el.get('p_mw'), 0.0) * scaling
        q = _num(el.get('q_mvar'), 0.0) * scaling
        sn = _num(el.get('sn_mva'), 0.0)
        out.append({
            'refs': {str(el.get(k)) for k in ('id', 'name', 'userFriendlyName') if el.get(k) not in (None, '')},
            'name': str(el.get('userFriendlyName') or el.get('name') or key),
            'p_mw': p, 's_mva': sn if sn > 0 else math.hypot(p, q),
            'in_service': _flag(el.get('in_service'), True),
            'computational': _flag(el.get('dc_computational_enabled'), False),
        })
    return out


def _facility(in_data, net, ref):
    """The facility the STATCOM serves: the generating plant, or a load such as a data centre.

    ``ref`` empty / ``generation``: the Static Generators in service; if there are none, the loads
    with the computational (data-centre) load model. Anything else names one load (id or name).
    """
    ref = str(ref or '').strip()
    loads = _diagram_loads(in_data)
    if ref and ref.lower() not in ('generation', 'auto'):
        hit = next((ld for ld in loads if ref in ld['refs']), None)
        if hit is None:
            raise _StudyError(f"The load '{ref}' chosen as the facility is not on the diagram any more. "
                              'Choose the facility again in this dialog.')
        return {'kind': 'load', 'name': hit['name'], 'p_mw': hit['p_mw'], 's_mva': hit['s_mva'], 'units': 1}
    if len(net.sgen):
        active = net.sgen[net.sgen.in_service.astype(bool)]
        if len(active):
            scaling = active['scaling'] if 'scaling' in active.columns else 1.0
            s_mva = float(active['sn_mva'].fillna(0).sum()) if 'sn_mva' in active.columns else 0.0
            return {'kind': 'generation', 'name': 'Static Generators in service',
                    'p_mw': float((active['p_mw'] * scaling).sum()), 's_mva': s_mva, 'units': int(len(active))}
    centres = [ld for ld in loads if ld['computational'] and ld['in_service']]
    if centres:
        return {'kind': 'load', 'name': ', '.join(ld['name'] for ld in centres),
                'p_mw': sum(ld['p_mw'] for ld in centres), 's_mva': sum(ld['s_mva'] for ld in centres),
                'units': len(centres)}
    return {'kind': 'generation', 'name': 'Static Generators in service', 'p_mw': 0.0, 's_mva': 0.0, 'units': 0}


def _grid_strength(net, buses):
    """Short-circuit power of the grid at ``buses`` (max and min case), converters excluded."""
    import pandapower.shortcircuit as sc
    import pandapower_electrisim as pe
    out = {int(b): {} for b in buses}
    warnings = []
    for case in ('max', 'min'):
        work = copy.deepcopy(net)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                pe._drop_dc_grid_for_sc(work)
                for table in ('sgen', 'storage'):
                    if table in work and len(work[table]):
                        work[table]['in_service'] = False
                if case == 'min':
                    if pe.sc_min_case_missing_grid_power(work):
                        warnings.append('The External Grid has no minimum short-circuit power, so the weakest-grid '
                                        'values are missing. Enter S"k min in the External Grid.')
                        continue
                    pe.ensure_line_endtemp_for_min_case(work)
                pe.ensure_gen_short_circuit_data(work, None)
                sc.calc_sc(work, fault='3ph', case=case, bus=[int(b) for b in buses], ip=False, ith=False,
                           check_connectivity=True, branch_results=False)
            for b in buses:
                row = work.res_bus_sc.loc[int(b)]
                vn = float(net.bus.at[int(b), 'vn_kv'])
                ikss = float(row['ikss_ka'])
                if not (ikss > 0):
                    continue
                skss = float(row['skss_mw']) if 'skss_mw' in row and math.isfinite(float(row['skss_mw'])) \
                    else math.sqrt(3) * vn * ikss
                rk = float(row['rk_ohm']) if 'rk_ohm' in row else float('nan')
                xk = float(row['xk_ohm']) if 'xk_ohm' in row else float('nan')
                if not (math.isfinite(xk) and xk > 0):
                    z = vn / (math.sqrt(3) * ikss)
                    rk, xk = 0.0, z
                out[int(b)][case] = {'sk_mva': skss, 'ik_ka': ikss, 'r_ohm': rk, 'x_ohm': xk}
        except Exception as exc:  # the sizing still runs without the grid strength
            warnings.append(f'The {"maximum" if case == "max" else "minimum"} short-circuit power of the grid '
                            f'could not be calculated ({exc}).')
    return out, warnings


def _operating_point(in_data, x, params, f0):
    import harmonic_operating_point as hop
    network = dict(in_data)
    lf = dict(params)
    lf['typ'] = 'PowerFlowPandaPower Parameters'
    lf.setdefault('algorithm', 'nr')
    lf.setdefault('calculate_voltage_angles', 'auto')
    lf.setdefault('initialization', 'auto')
    network[x] = lf
    return hop.controlled_operating_point(network, f0)


def _checklist(kind, ctx):
    """Requirement items of the chosen Grid Code set, each with what this design gives."""
    d = ctx['d']
    rows = []
    inertia_txt = (f"H = {d['h_s']:g} s on {d['inertia_base_mva']:.0f} MVA: up to {ctx['inertia_peak']:.1f} MW "
                   f"at {d['rocof']:g} Hz/s, {ctx['inertia_e']:.0f} MJ down to {d['f_min']:g} Hz") if d['inertia'] else None
    damping_txt = f"±{d['damping_mw']:.1f} MW at {d['damping_hz']:g} Hz" if d['damping'] else None
    conv = 'ok' if ctx['rating_ok'] else 'check'
    off = 'Duty switched off in this study'
    agreed = ('The TSO requirements leave the values to be agreed with the Operator at the design stage; '
              'the numbers used here are your assumptions.')
    if kind == 'pse_grid_forming':
        rows.append({'item': 'Plant inertia', 'requirement': 'Offshore wind farm: synthetic inertia',
                     'result': inertia_txt or off, 'status': conv if d['inertia'] else 'check'})
        rows.append({'item': 'Plant damping', 'requirement': 'Offshore wind farm: damping of oscillations',
                     'result': damping_txt or off, 'status': conv if d['damping'] else 'check'})
        q_txt = ('the reactive power kept free' if ctx.get('phase_q_txt', '').startswith('kept')
                 else 'the reactive power of the load flow')
        e_txt = (f" (internal voltage {ctx['phase_e']:.2f} p.u. with {q_txt})"
                 if ctx.get('phase_e', 1.0) > 1.0 else '')
        vs = (f"Coupling reactance {ctx['x_pu']:.2f} p.u.; a {d['phase_deg']:g}° phase jump draws "
              f"{ctx['phase_mw']:.1f} MW at once{e_txt}") if d['phase_jump'] else off
        rows.append({'item': 'Voltage source', 'requirement': 'STATCOM in grid-forming mode: behaves as a voltage source',
                     'result': vs, 'status': conv if d['phase_jump'] else 'check'})
        rows.append({'item': 'STATCOM inertia', 'requirement': 'STATCOM in grid-forming mode: synthetic inertia',
                     'result': inertia_txt or off, 'status': conv if d['inertia'] else 'check'})
        rows.append({'item': 'STATCOM damping', 'requirement': 'STATCOM in grid-forming mode: damping of oscillations',
                     'result': damping_txt or off, 'status': conv if d['damping'] else 'check'})
        rows.append({'item': 'Agreement', 'requirement': 'Detailed scope, control and activation of grid forming',
                     'result': agreed, 'status': 'info'})
    elif kind == 'pse_island':
        # These conditions put FSM / LFSM and island operation on the plant (turbines and park
        # controller). They ask for no grid forming, no synthetic inertia and no stored energy.
        extra = ''
        if d['support'] and ctx['storage']:
            extra = (f" Added by you: the STATCOM bridges up to {d['support_cap_mw']:.1f} MW "
                     f"for {d['support_time']:g} s.")
        rows.append({'item': 'FSM', 'requirement': 'FSM capability as in NC RfG',
                     'result': 'Turbines and park controller.' + extra, 'status': 'plant'})
        rows.append({'item': 'Island operation', 'requirement': 'Island operation as in NC RfG',
                     'result': ('Asked for in islands that keep inertia and short-circuit power from synchronous '
                                'machines; it may not be kept where the plant is the only source. No grid forming is asked for.'),
                     'status': 'plant'})
        rows.append({'item': 'Voltage control', 'requirement': 'Voltage and reactive power control in island operation',
                     'result': (f"STATCOM and turbines, reactive power only: {ctx['q_reserved']:.0f} Mvar "
                                f"of the {ctx['rating']:.0f} MVA STATCOM in use"), 'status': conv})
        db_ok = d['deadband_hz'] <= 0.020 + 1e-9
        rows.append({'item': 'Frequency control', 'requirement': 'FSM, LFSM-O and LFSM-U in island operation, deadband not above 20 mHz',
                     'result': ('Turbines and park controller, from synchronisation power to maximum power. '
                                f"Deadband entered here: {d['deadband_hz'] * 1000:g} mHz" +
                                ('' if db_ok else ' (above 20 mHz)') + '.' + extra),
                     'status': 'plant' if db_ok else 'check'})
        th_ok = 0.5 - 1e-9 <= d['activation_hz'] <= 1.0 + 1e-9 and abs(d['activation_delay'] - 1.0) < 1e-6
        rows.append({'item': 'Island detection', 'requirement': 'Automatic island mode at a frequency deviation of ±0.5 to ±1.0 Hz, 1 s delay',
                     'result': (f"Setting of the plant controller. Entered here: ±{d['activation_hz']:g} Hz, "
                                f"delay {d['activation_delay']:g} s."),
                     'status': 'plant' if th_ok else 'check'})
        rows.append({'item': 'Black start', 'requirement': 'Black start',
                     'result': 'Not required', 'status': 'info'})
        sk = ctx.get('pcc_sk_min')
        rows.append({'item': 'Grid data', 'requirement': 'Minimum short-circuit power and inertia needed to start generation, to be given to the TSO',
                     'result': ((f"Model: S\"k min at the connection point {sk:,.0f} MVA. " if sk else '') +
                                'The turbine supplier states the minimum the turbines need.'),
                     'status': 'info'})
        rows.append({'item': 'Energy storage', 'requirement': 'Supercapacitors on the STATCOM',
                     'result': ('Not asked for by the 1st set of requirements.' if not ctx['storage'] else
                                'Not asked for by the 1st set of requirements; the bank below covers only the duties you switched on.'),
                     'status': 'info'})

    frt = ctx.get('frt') or {}
    if frt.get('enabled'):
        base = 'the STATCOM rating' if frt['base_kind'] == 'statcom' else 'the facility rated power'
        formula = 'k·ΔU' if frt['characteristic'] == 'step' else 'k·(ΔU − deadband)'
        share = '' if frt['statcom_share_percent'] >= 99.95 else f", {frt['statcom_share_percent']:g} % of it from the STATCOM"
        rows.append({'item': 'Reactive current',
                     'requirement': (f"Additional reactive current in a voltage dip, ΔIq = {formula} outside a "
                                     f"±{frt['deadband_percent']:g} % deadband, up to {frt['iq_max_pu']:g} p.u."),
                     'result': (f"Dip to {frt['retained_pu']:g} p.u. (ΔU = {frt['delta_u_pu']:g} p.u.), k = {frt['k_factor']:g}: "
                                f"ΔIq = {frt['delta_iq_pu']:g} p.u. of {base} ({frt['base_mva']:,.0f} MVA) = "
                                f"{frt['delta_iq_mva']:,.0f} MVA at rated voltage{share}"
                                + (' (limited)' if frt['delta_iq_limited'] else '') + '.'),
                     'status': 'ok' if frt['rating_ok'] else 'check'})
        rows.append({'item': 'Converter current',
                     'requirement': 'Converter current through the dip within its short-time current capability',
                     'result': (f"{frt['iq_pre_mva']:,.0f} MVA before the dip + ΔIq"
                                + (f", limited to {frt['iq_max_pu']:g} p.u.," if frt['iq_total_capped'] else '')
                                + f" = {frt['iq_total_mva']:,.0f} MVA"
                                + (f" ({frt['iq_total_ka']:g} kA)" if frt.get('iq_total_ka') is not None else '')
                                + f"; the converter gives {frt['available_mva']:,.0f} MVA ({ctx['overload']:g} p.u. of "
                                f"{ctx['rating']:,.0f} MVA)."),
                     'status': 'ok' if frt['rating_ok'] else 'check'})
    elif kind == 'data_centre_frt':
        rows.append({'item': 'Reactive current', 'requirement': 'Additional reactive current in a voltage dip (k-factor)',
                     'result': 'Duty switched off in this study', 'status': 'check'})
    if kind == 'data_centre_frt':
        fac = ctx.get('facility') or {}
        rows.append({'item': 'Load ride-through',
                     'requirement': 'The facility stays connected and keeps drawing its power through the dip (load ride-through)',
                     'result': ((f"Facility: {fac.get('name')}. " if fac.get('kind') == 'load' else '') +
                                'Not decided by this sizing. Run Transient Stability (ANDES) with a fault at the connection '
                                'point: it simulates this STATCOM, the UPS transfer and walk-in of the computational loads '
                                'and the ride-through curve.'),
                     'status': 'info'})
        rows.append({'item': 'Energy storage', 'requirement': 'Supercapacitors on the STATCOM',
                     'result': ('Not needed for reactive current.' if not ctx['storage'] else
                                'The bank below covers the grid-forming duties you switched on.'),
                     'status': 'info'})
    return rows


def _study(in_data, x, _internals=None):
    import pandapower_electrisim as pe
    import voltage_stability_electrisim as vs

    params = in_data[x]
    f0 = 60.0 if abs(_num(params.get('frequency'), 50.0) - 60.0) < 1 else 50.0
    net = _build_net(in_data, x, f0)
    not_ready = pe.network_not_ready_message(net, 'Grid-forming STATCOM sizing')
    if not_ready:
        raise _StudyError(not_ready)
    friendly = _friendly_map(in_data)
    warnings = []

    ssc_idx = _find_statcom(net, params.get('statcom_id'))
    if ssc_idx is None:
        raise _StudyError('Grid-forming STATCOM sizing needs a STATCOM on the diagram. Add a STATCOM (SSC), '
                          'connect it to a bus and try again.')
    ssc = net.ssc.loc[ssc_idx]
    ssc_bus = int(ssc['bus'])
    ssc_name = str(ssc['name'])
    vn = float(net.bus.at[ssc_bus, 'vn_kv'])
    rating_model = 0.0
    for col in ('q_max_mvar', 'q_min_mvar'):
        if col in net.ssc.columns:
            rating_model = max(rating_model, abs(_num(ssc[col], 0.0)))
    rating = _num(params.get('statcom_rating_mva'), 0.0)
    if rating <= 0:
        rating = rating_model
    if rating <= 0:
        raise _StudyError('The STATCOM has no reactive power rating. Enter Q max / Q min in the STATCOM, or type '
                          'the STATCOM rating in this dialog.')

    plant_mw = _num(params.get('plant_mw'), 0.0)
    plant_typed = plant_mw > 0
    facility = _facility(in_data, net, params.get('facility_id'))
    plant_units = facility['units']
    plant_mva = facility['s_mva']
    model_mw = facility['p_mw']
    if plant_mw <= 0:
        plant_mw = model_mw
    if plant_mw <= 0:
        if facility['kind'] == 'load':
            raise _StudyError(f"The load '{facility['name']}' chosen as the facility has no active power. "
                              'Enter its power in the Load, or type the facility rated power in this dialog.')
        raise _StudyError('The diagram has no Static Generators in service and no data-centre load (a Load with '
                          'the computational load model switched on), so the facility rated power is unknown. '
                          'Choose the facility in this dialog or type its rated power.')
    facility_mva = max(plant_mva, plant_mw)
    # Several STATCOMs share the plant: size this one for its part, unless a power was typed.
    plant_total_mw = plant_mw
    share = None if plant_typed else _statcom_share(net, ssc_idx)
    if share:
        plant_mw = plant_total_mw * share['fraction']
        facility_mva = facility_mva * share['fraction']

    # reactive power the STATCOM carries in the solved model
    q_operating = None
    ssc_vm = None
    op_summary = {}
    try:
        op = _operating_point(in_data, x, params, f0)
        if op.get('ok'):
            q_operating = op['sscs'].get(ssc_name, {}).get('q_inject_mvar')
            ssc_vm = op['sscs'].get(ssc_name, {}).get('vm_pu')
            op_summary = op.get('summary') or {}
            for w in op.get('warnings') or []:
                warnings.append(str(w))
        else:
            warnings.append(f"The load flow of the model did not solve ({op.get('error')}); the reactive power "
                            'of the STATCOM in normal operation is unknown.')
    except Exception as exc:
        warnings.append(f'The load flow of the model could not be run ({exc}).')

    q_mode = str(params.get('q_reserve_mode', 'load_flow')).strip().lower()
    if q_mode == 'full':
        # the reactive power range of the STATCOM in the model (its Q max / Q min): a converter rated above it
        # in this dialog keeps that range for voltage control and has the rest of its current for active power
        q_reserved = min(rating_model, rating) if rating_model > 0 else rating
    elif q_mode == 'percent':
        q_reserved = min(max(_num(params.get('q_reserve_percent'), 50.0), 0.0), 100.0) / 100.0 * rating
    else:
        q_reserved = min(abs(q_operating), rating) if q_operating is not None else 0.0
        if q_operating is None:
            warnings.append('No reactive power is reserved in the converter check because the load flow gave none.')
    overload = max(_num(params.get('overload_pu'), 1.0), 0.1)

    # grid strength, turbines excluded
    pcc_bus = vs._resolve_bus(net, params.get('pcc_bus_id'))
    if pcc_bus is None and len(net.ext_grid):
        pcc_bus = int(net.ext_grid.bus.iloc[0])
    buses = [ssc_bus] + ([pcc_bus] if pcc_bus is not None and pcc_bus != ssc_bus else [])
    strength, sc_warnings = _grid_strength(net, buses)
    warnings.extend(sc_warnings)

    x_c = abs(_num(ssc.get('x_ohm'), 0.0))
    z_base = vn * vn / rating
    if x_c <= 0:
        x_c = 0.15 * z_base
        warnings.append('The STATCOM has no coupling reactance; 0.15 p.u. on its rating is used for the phase jump.')
    x_grid = strength.get(ssc_bus, {}).get('max', {}).get('x_ohm')
    if x_grid is None:
        x_grid = 0.0
        warnings.append('The grid reactance is unknown, so the phase-jump power counts the coupling reactance only.')
    phase_deg = min(max(_num(params.get('phase_jump_deg'), 10.0), 0.0), 90.0)
    # a STATCOM that supplies reactive power has an internal voltage above 1 p.u. and draws more in the jump.
    # By default at the reactive power of the load flow (the EMT test starts from the same operating point);
    # with reactive power kept free for voltage control, the jump may come while the STATCOM gives all of it.
    q_phase, q_phase_txt = q_operating, 'in the load flow'
    if q_mode in ('full', 'percent') and (q_operating is None or q_reserved > q_operating):
        q_phase, q_phase_txt = q_reserved, 'kept free for reactive power'
    phase_mw, phase_e = phase_jump_power(rating, x_c / z_base, x_grid / z_base, phase_deg, ssc_vm,
                                         (q_phase / rating) if q_phase is not None else 0.0)
    phase_e = round(phase_e, 2)  # as printed: the notes and the results dialog show the same two decimals
    phase_note = (f"internal voltage {phase_e:.2f} p.u. with {q_phase:,.0f} Mvar {q_phase_txt}"
                  if phase_e > 1.0 and q_phase is not None else None)

    core = sizing_core(params, plant_mw, rating, phase_mw, f0, phase_note)
    d = core.pop('duties_settings')
    peak = core['requirement']['peak_mw']
    required_events = math.hypot(peak, q_reserved) / overload
    limit = rating * overload
    headroom = math.sqrt(max(limit * limit - q_reserved * q_reserved, 0.0))
    events_ok = required_events <= rating * 1.0005

    # fault ride-through: reactive current through the deepest dip, on top of the current before it
    frt_settings = read_frt(params)
    frt = {'enabled': False}
    if frt_settings['enabled']:
        frt = frt_requirement(frt_settings, facility_mva, rating, q_operating if q_operating is not None else 0.0,
                              overload, vn)
        if q_operating is None:
            warnings.append('The reactive current before the dip is unknown (no load flow), so the fault ride-through '
                            'check starts from zero.')
    required_rating = max(required_events, frt.get('required_rating_mva') or 0.0)
    rating_ok = events_ok and frt.get('rating_ok', True)
    if core['storage_needed'] and q_mode not in ('full', 'percent') and q_operating is not None and abs(q_operating) >= 0.98 * rating:
        warnings.append(f'In the load flow of this model the STATCOM is at its reactive limit ({abs(q_operating):.0f} Mvar), '
                        'so nothing is left for active power. Check the voltage set point and the plant controller, '
                        'or choose a share of the rating to keep for reactive power.')

    def _bus_strength(bus):
        if bus is None:
            return None
        s = strength.get(int(bus), {})
        name = str(net.bus.at[int(bus), 'name'])
        out = {'bus': friendly.get(name, name), 'vn_kv': float(net.bus.at[int(bus), 'vn_kv'])}
        for case in ('max', 'min'):
            if case in s:
                out[f'sk_{case}_mva'] = _r(s[case]['sk_mva'], 1)
                out[f'x_{case}_ohm'] = _r(s[case]['x_ohm'], 3)
        return out

    grid_statcom = _bus_strength(ssc_bus)
    grid_pcc = _bus_strength(pcc_bus)
    for g, base in ((grid_statcom, rating), (grid_pcc, plant_total_mw)):
        if g:
            for case in ('max', 'min'):
                if g.get(f'sk_{case}_mva'):
                    g[f'scr_{case}'] = _r(g[f'sk_{case}_mva'] / base, 2)

    for g, what in ((grid_statcom, 'the STATCOM bus'), (grid_pcc, 'the connection point')):
        if g and g.get('scr_min') is not None and g['scr_min'] < 1.5:
            warnings.append(f"With the minimum short-circuit power of the External Grid the short-circuit ratio at {what} "
                            f"is only {g['scr_min']:g}. Check S\"k min in the External Grid; it may be a placeholder.")
            break
    kinetic = d['h_s'] * d['inertia_base_mva'] if d['inertia'] else 0.0
    inertia_row = next((r for r in core['duties'] if r['key'] == 'inertia'), None)
    kind = str(params.get('requirement_set', 'custom')).strip().lower()
    checklist = _checklist(kind, {
        'd': d, 'rating_ok': events_ok, 'rating': rating, 'q_reserved': q_reserved, 'x_pu': x_c / z_base,
        'phase_mw': phase_mw, 'phase_e': phase_e, 'phase_q_txt': q_phase_txt, 'kinetic': kinetic,
        'inertia_peak': inertia_row['peak_mw'] if inertia_row else 0.0,
        'inertia_e': inertia_row['energy_discharge_mj'] if inertia_row else 0.0,
        'pcc_sk_min': (grid_pcc or {}).get('sk_min_mva'), 'storage': core['storage_needed'],
        'frt': frt, 'overload': overload, 'facility': facility,
    })

    notes = [
        'The bank is sized at end of life (reduced capacitance, increased resistance) by simulating an '
        'under-frequency event (discharge) and an over-frequency event (charge) with all switched-on duties acting together.',
        'The grid short-circuit power is calculated with the turbines out of service: it is the strength the '
        'grid-forming STATCOM sees from the transmission system.',
        'The converter check adds the peak active power to the reserved reactive power as apparent power.',
        'This is a pre-design. The final rating follows from EMT studies with the manufacturer models and from '
        'the values agreed with the transmission system operator.',
    ]
    if not core['storage_needed']:
        notes = [
            'No duty that needs active power is switched on, so the STATCOM needs no energy store. '
            'The converter is checked for reactive power only.',
            'Switch on a duty in the dialog to see what a supercapacitor bank for it would look like.',
        ]
    if frt['enabled']:
        notes.append(
            'Fault ride-through: reactive current needs no stored energy. The converter must carry the reactive current '
            'before the dip plus k·ΔU through the dip, within its short-time current capability. The dip is the retained '
            'voltage you entered; the reactive power in the dip is that current times the retained voltage.')
        notes.append(
            'Whether the facility itself rides through (UPS transfer, IT load lost) is simulated by Transient Stability '
            '(ANDES), which includes this STATCOM and the computational loads.')
    share_out = None
    if share:
        share_names = [friendly.get(str(net.ssc.at[i, 'name']), str(net.ssc.at[i, 'name'])) for i in share['indices']]
        share_out = {
            'statcoms': len(share['indices']), 'names': share_names, 'basis': share['basis'],
            'percent': _r(share['fraction'] * 100.0, 2), 'p_total_mw': _r(plant_total_mw, 2),
        }
        how = 'by rating' if share['basis'] == 'rating' else 'in equal parts (a STATCOM has no rating)'
        notes.insert(0, (
            f"{len(share['indices'])} STATCOMs are in service, so '{friendly.get(ssc_name, ssc_name)}' is sized for "
            f"its part of the {facility_label(facility)}, split {how}: {plant_mw:,.0f} MW of {plant_total_mw:,.0f} MW "
            f"({share['fraction'] * 100.0:.4g} %). The short-circuit ratio at the connection point uses the whole "
            f"{facility_label(facility)}. Size each STATCOM in turn, or type the facility rated power to size for "
            'another value.'))
    if _internals is not None:
        # what the time-domain test (grid_forming_emt_electrisim) builds its model from
        _internals.update({
            'ssc_bus': ssc_bus, 'ssc_name': ssc_name, 'vn_kv': vn, 'rating_mva': rating,
            'r_coupling_ohm': abs(_num(ssc.get('r_ohm'), 0.0)), 'x_coupling_ohm': x_c,
            'q_operating_mvar': q_operating, 'vm_pu': ssc_vm, 'strength': strength.get(ssc_bus, {}),
            'plant_mw': plant_mw, 'duties': d, 'overload_pu': overload, 'q_reserved_mvar': q_reserved,
            'phase_jump_mw': phase_mw, 'friendly': friendly,
        })
    return {
        'study': 'grid_forming_statcom_sizing',
        'requirement_set': kind,
        'frequency_hz': f0,
        'statcom': {
            'name': friendly.get(ssc_name, ssc_name),
            'bus': friendly.get(str(net.bus.at[ssc_bus, 'name']), str(net.bus.at[ssc_bus, 'name'])),
            'vn_kv': vn, 'rating_mva': _r(rating, 2), 'rating_from_model_mva': _r(rating_model, 2),
            'q_operating_mvar': _r(q_operating, 2), 'q_reserved_mvar': _r(q_reserved, 2),
            'q_reserve_mode': q_mode if q_mode in ('full', 'percent') else 'load_flow',
            'overload_pu': overload, 'p_headroom_mw': _r(headroom, 2),
            'required_rating_mva': _r(required_rating, 1), 'rating_ok': rating_ok,
            'required_rating_events_mva': _r(required_events, 1), 'rating_ok_events': events_ok,
            'x_coupling_ohm': _r(x_c, 3), 'x_coupling_pu': _r(x_c / z_base, 3),
            'phase_jump_mw': _r(phase_mw, 2) if d['phase_jump'] else None,
            'phase_jump_e_pu': _r(phase_e, 2) if d['phase_jump'] else None,
            'phase_jump_q_mvar': _r(q_phase, 2) if d['phase_jump'] and q_phase is not None else None,
        },
        'plant': {'p_mw': _r(plant_mw, 2), 'p_model_mw': _r(model_mw, 2), 's_mva': _r(plant_mva, 2), 'units': plant_units,
                  'kind': facility['kind'], 'name': facility['name'], 'base_mva': _r(facility_mva, 2),
                  'share': share_out},
        'frt': frt,
        'inertia': {
            'enabled': d['inertia'], 'h_s': d['h_s'], 'base_mva': _r(d['inertia_base_mva'], 2),
            'kinetic_energy_mws': _r(kinetic, 1),
            'h_on_plant_s': _r(kinetic / plant_mw, 3), 'h_on_statcom_s': _r(kinetic / rating, 3),
        },
        'grid': {'statcom_bus': grid_statcom, 'connection_point': grid_pcc},
        'operating_point': op_summary,
        'checklist': checklist,
        'warnings': warnings[:8],
        'notes': notes,
        **core,
    }


def grid_forming_statcom_study(in_data, x):
    """Run the sizing and return the result as a JSON string."""
    try:
        return json.dumps(_study(in_data, x), allow_nan=False, separators=(',', ':'))
    except _StudyError as exc:
        return json.dumps({'error': str(exc)})
    except Exception as exc:  # unexpected: still answer with a readable message
        return json.dumps({'error': f'Grid-forming STATCOM sizing failed: {exc}'})
