"""Grid-forming STATCOM EMT test: the STATCOM and its supercapacitors in the time domain.

The sizing study (grid_forming_statcom_electrisim) gives the converter rating and the
supercapacitor bank from closed-form duties. This study checks that design in the time domain,
the way grid-forming specifications test a unit: the STATCOM against a Thevenin equivalent of the
grid, with grid events applied at the source.

Events (each can be switched off):

- phase jump of the grid voltage         -> voltage-source behaviour (power within the first cycle)
- RoCoF ramp, hold and recovery          -> synthetic inertia, bank discharge and charge
- grid frequency oscillation             -> damping (power in phase opposition to the frequency)
- balanced voltage dip                   -> fault ride-through, current limit, staying in step
- the sizing's design events             -> phase jump + RoCoF + oscillation together, bank at end of life

Control types:

- grid forming (virtual synchronous machine): swing equation with inertia H, damping against the
  PLL frequency, oscillation damping (POD) on the grid frequency, voltage control on the internal
  voltage, a virtual admittance whose current reference is limited to the converter current and
  followed by a current controller, supercapacitor bank behind a DC/DC stage that holds the DC link;
- grid following: SRF-PLL, current control in the PLL frame, voltage control with slope,
  k-factor reactive current in dips, DC-link voltage control and no storage.

Model: balanced three-phase, average-value converter. The RL dynamics of the coupling impedance
and of the grid equivalent are solved exactly (zero-order hold) in a frame turning at the nominal
frequency. A balanced RL circuit transforms exactly into this frame, so the dq current is the
EMT current; the phase currents are rebuilt from it. The grid equivalent is the IEC 60909
impedance at the STATCOM bus with the turbines out of service, and the source voltage is set so
that the load flow operating point is the starting point. Cable capacitance and network
resonances are not part of this one-impedance equivalent.
"""
from __future__ import annotations

import cmath
import json
import math
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

import grid_forming_statcom_electrisim as sizing

DT_FAST = 1e-4          # phase jump, voltage dip
DT_SLOW = 2e-4          # RoCoF, oscillation, design events
T_PRE = 0.3             # steady state before the event
CHART_POINTS = 1400
ABC_EVERY = 4           # phase waveforms: one point every 4 steps (50 per cycle at 50 Hz, fast step)
H_DC = 0.02             # DC-link energy at rated voltage [s on the converter rating]
TAU_DCDC = 0.005        # the DC/DC stage follows the converter power with this time constant [s]
MIN_H = 0.5             # a grid-forming unit always has some inertia [s on its rating]
ID_RESERVE = 0.1        # grid following: active current kept for the DC-link control in a dip [p.u. of the limit]
P_DC_MAX = 0.1          # grid following: limit of the DC-link control output, so the DC link recharges gently [p.u.]


class _EmtError(Exception):
    pass


_num = sizing._num
_flag = sizing._flag
_r = sizing._r


# --------------------------------------------------------------------------- grid events

def grid_event(ev, f0, dt):
    """Frequency, angle and magnitude of the grid source, step by step.

    Returns ``t``, ``f`` (Hz), ``theta`` (rad, against a source turning at f0), ``mag`` (p.u. of
    the pre-event source voltage) and the event start ``te``.
    """
    kind = ev['kind']
    te = T_PRE
    ramp = 0.0
    if kind == 'phase_jump':
        t_end = te + ev.get('after_s', 2.0)
    elif kind in ('rocof', 'design'):
        ramp = abs(ev['f_end'] - f0) / ev['rocof']
        t_end = te + ramp + ev['hold_s'] + ev['recovery_s'] + 1.0
    elif kind == 'oscillation':
        t_end = te + ev['cycles'] / ev['f_osc'] + 1.0
    elif kind == 'dip':
        t_end = te + ev['duration_s'] + ev.get('after_s', 1.5)
    elif kind == 'none':
        t_end = te + ev.get('after_s', 1.0)
    else:
        raise _EmtError(f'Unknown event {kind}.')
    n = int(round(t_end / dt)) + 1
    t = np.arange(n) * dt
    f = np.full(n, float(f0))
    jump = np.zeros(n)
    mag = np.ones(n)
    after = t >= te - 1e-12
    if kind == 'phase_jump':
        jump[after] = math.radians(ev['deg'])
    if kind in ('rocof', 'design'):
        direction = -1.0 if ev['f_end'] < f0 else 1.0
        t1 = te + ramp
        t2 = t1 + ev['hold_s']
        t3 = t2 + ev['recovery_s']
        m = (t >= te) & (t < t1)
        f[m] = f0 + direction * ev['rocof'] * (t[m] - te)
        f[(t >= t1) & (t < t2)] = ev['f_end']
        m = (t >= t2) & (t < t3)
        f[m] = ev['f_end'] + (f0 - ev['f_end']) * (t[m] - t2) / ev['recovery_s']
        if kind == 'design':
            # grid angle steps back when the frequency falls (the STATCOM delivers), forward when it rises
            jump[after] = direction * math.radians(ev.get('phase_deg', 0.0))
            if ev.get('osc_df', 0.0) > 0 and ev.get('osc_hz', 0.0) > 0:
                m = (t >= te) & (t < t2)
                f[m] += ev['osc_df'] * np.sin(2 * math.pi * ev['osc_hz'] * (t[m] - te))
    if kind == 'oscillation':
        t1 = te + ev['cycles'] / ev['f_osc']
        m = (t >= te) & (t < t1)
        f[m] = f0 + ev['df'] * np.sin(2 * math.pi * ev['f_osc'] * (t[m] - te))
    if kind == 'dip':
        mag[(t >= te) & (t < te + ev['duration_s'])] = ev['retained']
    theta = np.empty(n)
    theta[0] = 0.0
    theta[1:] = np.cumsum(2 * math.pi * (f[:-1] - f0) * dt)
    theta += jump
    return t, f, theta, mag, te


# --------------------------------------------------------------------------- operating point

def operating_point(c):
    """Current, converter voltage and grid source voltage before the event (p.u.).

    The bus voltage is the reference (angle 0). The STATCOM takes its losses from the grid, so the
    converter terminals exchange no active power in steady state.
    """
    v0, q0 = c['v0'], c['q0']
    p0 = 0.0
    for _ in range(4):
        p0 = -c['rc'] * (p0 * p0 + q0 * q0) / (v0 * v0)
    i0 = complex(p0, -q0) / v0
    zc = complex(c['rc'], c['xc'])
    zg = complex(c['rg'], c['xg'])
    ec0 = v0 + zc * i0
    eth = v0 - zg * i0
    return {'p0': p0, 'i0': i0, 'ec0': ec0, 'eth': eth}


TAU_WF = 0.02           # filter of the PLL frequency that the damping acts against [s]


def gfm_tuning(c):
    """Synchronising coefficient, virtual inertia, damping and swing frequency of the grid-forming unit.

    The damping acts against the filtered PLL frequency. In a frequency ramp that filter lags by
    TAU_WF, so the damping adds D*TAU_WF/2 of inertia. The swing equation gets the rest, so that the
    inertia seen by the grid in a RoCoF event is the H asked for.
    """
    op = operating_point(c)
    xt = c['xc'] + c['xg']
    ks = abs(op['ec0']) * abs(op['eth']) * math.cos(cmath.phase(op['ec0']) - cmath.phase(op['eth'])) / xt
    ks = max(ks, 0.05)
    wb = 2 * math.pi * c['f0']
    zeta = c.get('zeta', 0.7)
    h_target = max(c['h'], 1e-3)

    def damping(hv):
        return 4 * zeta * math.sqrt(ks * wb * hv / 2)

    lo, hi = 0.0, h_target
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid + damping(mid) * TAU_WF / 2 > h_target:
            hi = mid
        else:
            lo = mid
    hv = max(0.5 * (lo + hi), 0.1 * h_target)
    d_sync = damping(hv)
    wn = math.sqrt(ks * wb / (2 * hv))
    return {'ks': ks, 'wn': wn, 'swing_hz': wn / (2 * math.pi), 'd_sync': d_sync, 'h_virtual': hv,
            'h_effective': hv + d_sync * TAU_WF / 2, 'e0': abs(op['ec0']), 'i0': abs(op['i0'])}


# --------------------------------------------------------------------------- the two controls

def _network(c, dt):
    f0 = c['f0']
    wb = 2 * math.pi * f0
    zc = complex(c['rc'], c['xc'])
    zg = complex(c['rg'], c['xg'])
    zt = zc + zg
    xt = c['xc'] + c['xg']
    rt = c['rc'] + c['rg']
    a = cmath.exp(complex(-rt * wb * dt / xt, -wb * dt))
    b = (1 - a) / zt
    return wb, zc, zg, zt, a, b, c['xg'] / xt


def _alloc(n, names):
    return {k: np.zeros(n) for k in names}


def run_gfm(c, ev, dt):
    """Virtual synchronous machine with supercapacitors. Returns full-resolution arrays.

    The swing equation sets the angle and the voltage control the magnitude of an internal voltage.
    A virtual admittance (the coupling impedance) turns it into a current reference, which is limited
    to the converter current and followed by a fast current controller. The swing equation sees the
    power of the unlimited reference, so the angle does not run away while the current is limited.
    """
    f0 = c['f0']
    t, fg, theta, mag, te = grid_event(ev, f0, dt)
    n = len(t)
    wb, zc, zg, zt, a, b, kx = _network(c, dt)
    op = operating_point(c)
    tun = gfm_tuning(c)
    i = op['i0']
    eg_arr = (op['eth'] * mag * np.exp(1j * theta)).tolist()
    xc, rc = c['xc'], c['rc']
    zv = complex(rc, xc)
    alpha = 2 * math.pi * c['cc_hz']
    kp_c, ki_c = alpha * xc / wb, alpha * rc
    xi = rc * op['i0']
    vf = complex(c['v0'], 0.0)

    E = abs(op['ec0'])
    delta = cmath.phase(op['ec0'])
    dw = 0.0
    th_p = 0.0
    xp = 0.0
    wn_p = 2 * math.pi * c['pll_hz']
    kp_p, ki_p = 2 * 0.707 * wn_p, wn_p * wn_p
    xp_max = 2 * math.pi * 5.0
    dwp_f = 0.0
    w_slow = 0.0
    frozen = False
    pu_f = 0.0
    q0 = c['q0']
    q_f = q0
    vm_f = c['v0']
    vset = c['v0']
    slope = c['slope']
    h2 = 2 * tun['h_virtual']
    ds = tun['d_sync']
    k_e = (c['xc'] + c['xg']) / (c['tv_gfm'] * (c['xg'] + slope))
    imax = c['i_max']
    kpod, tw, tl, pod_max = c['pod_gain'], c['pod_tw'], c['pod_tl'], c['pod_pmax']
    zw = 0.0
    ypod = 0.0
    p_soc = 0.0
    soc_db = c['soc_db_hz'] / f0
    bank = c['bank']
    s_w = c['s_mva'] * 1e6
    vc = bank['v0']
    cap, res, eta = bank['c_f'], bank['r_ohm'], bank['eta']
    e_rest = 0.5 * cap * bank['v0'] ** 2
    soc_tau, soc_pmax = c['soc_tau'], c['soc_pmax']
    p_dcdc = 0.0
    w_dc = H_DC
    dt_tp, dt_tq, dt_tv, dt_tvf, dt_tw = dt / 0.01, dt / 0.02, dt / 0.005, dt / 0.001, dt / TAU_WF

    out = _alloc(n, ('p', 'q', 'pc', 'i', 'v', 'f_unit', 'f_pll', 'vb', 'icell', 'lim', 'id', 'iq', 'p_pod',
                     'vdc'))
    ia_re = np.zeros(n)
    ia_im = np.zeros(n)
    unstable_at = None
    for k in range(n):
        eg = eg_arr[k]
        # internal voltage -> virtual admittance -> current reference, limited to the converter current
        iu = (cmath.rect(E, delta) - vf) / zv
        mag_u = abs(iu)
        if mag_u > imax:
            iref = iu * (imax / mag_u)
            limiting = 1.0
        else:
            iref = iu
            limiting = 0.0
        err = iref - i
        xi += ki_c * err * dt
        ec = vf + 1j * xc * i + kp_c * err + xi
        # network
        i = a * i + b * (ec - eg)
        v = eg + zg * i + kx * (ec - eg - zt * i)
        ic = i.conjugate()
        s = v * ic
        pc = (ec * ic).real
        vm = abs(v)
        im = abs(i)
        if not (im < 50.0) or vm != vm:
            unstable_at = float(t[k])
            break
        vf += (v - vf) * dt_tvf
        q_f += (s.imag - q_f) * dt_tq
        vm_f += (vm - vm_f) * dt_tv
        # power of the unlimited reference (what the swing equation answers to)
        pu = (vf * iu.conjugate()).real + rc * mag_u * mag_u
        pu_f += (pu - pu_f) * dt_tp
        # PLL on the bus voltage: reference for the damping. In a deep dip it holds the frequency it
        # had before the dip and turns on at that frequency.
        frozen = vm < 0.5 or (frozen and vm < 0.6)
        if frozen:
            wp = w_slow
            xp = w_slow
        else:
            vp = v * cmath.rect(1.0, -th_p)
            perr = math.atan2(vp.imag, vp.real)
            xp = min(max(xp + ki_p * perr * dt, -xp_max), xp_max)
            wp = min(max(kp_p * perr + xp, -xp_max), xp_max)
            w_slow += (wp - w_slow) * dt / 0.1
        th_p += wp * dt
        dwp_f += (wp / wb - dwp_f) * dt_tw
        # oscillation damping on the grid frequency: washout, lag, limited to its power
        zw += (dwp_f - zw) * dt / tw
        ypod += ((dwp_f - zw) - ypod) * dt / tl
        p_pod = min(max(-kpod * ypod, -pod_max), pod_max)
        # state-of-charge recovery once the frequency is back inside the deadband
        if abs(dwp_f) < soc_db:
            target = -(e_rest - 0.5 * cap * vc * vc) / (s_w * soc_tau)
            target = max(-soc_pmax, min(soc_pmax, target))
        else:
            target = 0.0
        p_soc += (target - p_soc) * dt
        # swing equation
        dw += (p_soc + p_pod - pu_f - ds * (dw - dwp_f)) / h2 * dt
        delta += wb * dw * dt
        # voltage control on the internal voltage, frozen in a dip
        if vm_f > 0.85:
            E += k_e * (vset - vm_f - slope * (q_f - q0)) * dt
            E = min(max(E, 0.3), 2.0)
        # supercapacitor bank behind the DC/DC stage; the DC link takes the fast part of the power
        p_dcdc += (pc - p_dcdc) * dt / TAU_DCDC
        w_dc += (p_dcdc - pc) * dt
        p_dc = (p_dcdc / eta if p_dcdc >= 0 else p_dcdc * eta) * s_w
        if res > 0:
            disc = vc * vc - 4.0 * res * p_dc
            ib = (vc - math.sqrt(disc)) / (2.0 * res) if disc > 0 else vc / (2.0 * res)
        else:
            ib = p_dc / vc if vc > 0 else 0.0
        vb = vc - ib * res
        vc -= ib * dt / cap
        # records
        out['p'][k] = s.real
        out['q'][k] = s.imag
        out['pc'][k] = pc
        out['i'][k] = im
        out['v'][k] = vm
        out['f_unit'][k] = f0 * (1.0 + dw)
        out['f_pll'][k] = f0 + wp / (2 * math.pi)
        out['vb'][k] = vb
        out['icell'][k] = ib / bank['strings']
        out['lim'][k] = limiting
        out['p_pod'][k] = p_pod
        out['vdc'][k] = math.sqrt(max(w_dc, 0.0) / H_DC)
        ip = i * cmath.rect(1.0, -th_p)
        out['id'][k] = ip.real
        out['iq'][k] = -ip.imag
        ia_re[k] = i.real
        ia_im[k] = i.imag
    if unstable_at is not None:
        for key in out:
            out[key] = out[key][:k]
        t, fg = t[:k], fg[:k]
        ia_re, ia_im = ia_re[:k], ia_im[:k]
    out.update({'t': t, 'f_grid': fg, 'te': te, 'i_cplx': ia_re + 1j * ia_im, 'unstable_at': unstable_at,
                'tuning': tun, 'd_sync': ds})
    return out


def run_gfl(c, ev, dt):
    """Grid-following STATCOM (PLL, current control, voltage control, no storage)."""
    f0 = c['f0']
    t, fg, theta, mag, te = grid_event(ev, f0, dt)
    n = len(t)
    wb, zc, zg, zt, a, b, kx = _network(c, dt)
    op = operating_point(c)
    i = op['i0']
    eg_arr = (op['eth'] * mag * np.exp(1j * theta)).tolist()
    xc, rc = c['xc'], c['rc']
    wn_p = 2 * math.pi * c['pll_hz']
    kp_p, ki_p = 2 * 0.707 * wn_p, wn_p * wn_p
    xp_max = 2 * math.pi * 5.0
    alpha = 2 * math.pi * c['cc_hz']
    kp_c, ki_c = alpha * xc / wb, alpha * rc
    th_p = 0.0
    xp = 0.0
    vf = complex(c['v0'], 0.0)
    vm_f = c['v0']
    q0 = c['q0']
    q_f = q0
    vset = c['v0']
    slope = c['slope']
    k_v = 1.0 / (c['tv_gfl'] * (c['xg'] + slope))
    ir = q0 / c['v0']
    xi = rc * op['i0']
    w0 = H_DC
    w = w0
    kp_dc, ki_dc = 50.0, 625.0
    xdc = op['i0'].real * c['v0']       # DC-link control output: active power at the bus [p.u.]
    imax = c['i_max']
    frt_k, frt_db = c['frt_k'], c['frt_db']
    dt_tq, dt_tv, dt_tvf = dt / 0.02, dt / 0.005, dt / 0.001

    out = _alloc(n, ('p', 'q', 'pc', 'i', 'v', 'f_unit', 'f_pll', 'vdc', 'lim', 'id', 'iq'))
    ia_re = np.zeros(n)
    ia_im = np.zeros(n)
    unstable_at = None
    frozen = False
    w_slow = 0.0
    id_keep_max = ID_RESERVE * imax
    for k in range(n):
        eg = eg_arr[k]
        # outer loops: DC link (active current) and voltage / fault ride-through (reactive current)
        we = w - w0
        # the DC-link control asks for a power; the current is that power over the measured voltage,
        # so the current needed at low voltage is not carried over when the voltage comes back
        p_dc = kp_dc * we + xdc
        p_dc_sat = min(max(p_dc, -P_DC_MAX), P_DC_MAX)
        id_unl = p_dc_sat / max(abs(vf), 0.2)
        du = vset - vm_f
        if du > frt_db:
            ir_ref = ir + frt_k * du
            limiting_v = 1.0
        else:
            ir += k_v * (du - slope * (q_f - q0)) * dt
            ir = min(max(ir, -imax), imax)
            ir_ref = ir
            limiting_v = 0.0
        lim = limiting_v
        # current limit: the DC-link control keeps priority for a small active current and the rest is
        # reactive. In a deep dip that current does not cover the losses, so the DC link sags a little
        # and recharges after the dip at the limited power of its control.
        id_keep = min(abs(id_unl), id_keep_max)
        ir_max = math.sqrt(max(imax * imax - id_keep * id_keep, 0.0))
        if abs(ir_ref) > ir_max:
            ir_ref = math.copysign(ir_max, ir_ref)
            lim = 1.0
        id_max = math.sqrt(max(imax * imax - ir_ref * ir_ref, 0.0))
        id_ref = id_unl
        if abs(id_ref) > id_max:
            id_ref = math.copysign(id_max, id_ref)
            lim = 1.0
        # anti-windup: the DC-link integrator only moves while the active current is free, or back
        # towards it, so no stored command is released as an active power surge when the limit opens
        if (abs(id_unl) <= id_max and p_dc == p_dc_sat) or (we * id_unl) < 0.0:
            xdc = min(max(xdc + ki_dc * we * dt, -P_DC_MAX), P_DC_MAX)
        # current control in the PLL frame, with voltage feedforward and decoupling
        rot = cmath.rect(1.0, -th_p)
        ip = i * rot
        err = complex(id_ref, -ir_ref) - ip
        xi += ki_c * err * dt
        up = vf * rot + 1j * xc * ip + kp_c * err + xi
        ec = up * cmath.rect(1.0, th_p)
        # network
        i = a * i + b * (ec - eg)
        v = eg + zg * i + kx * (ec - eg - zt * i)
        ic = i.conjugate()
        s = v * ic
        pc = (ec * ic).real
        vm = abs(v)
        im = abs(i)
        if not (im < 50.0) or vm != vm:
            unstable_at = float(t[k])
            break
        vf += (v - vf) * dt_tvf
        vm_f += (vm - vm_f) * dt_tv
        q_f += (s.imag - q_f) * dt_tq
        # PLL: in a deep dip the voltage angle is not measurable, so it keeps turning at the frequency
        # it had before the dip (as real controls do) and locks again when the voltage returns
        frozen = vm < 0.5 or (frozen and vm < 0.6)
        if frozen:
            wp = w_slow
            xp = w_slow
        else:
            vp = v * cmath.rect(1.0, -th_p)
            perr = math.atan2(vp.imag, vp.real)
            xp = min(max(xp + ki_p * perr * dt, -xp_max), xp_max)
            wp = min(max(kp_p * perr + xp, -xp_max), xp_max)
            w_slow += (wp - w_slow) * dt / 0.1
        th_p += wp * dt
        w -= pc * dt
        out['p'][k] = s.real
        out['q'][k] = s.imag
        out['pc'][k] = pc
        out['i'][k] = im
        out['v'][k] = vm
        out['f_unit'][k] = f0 + wp / (2 * math.pi)
        out['f_pll'][k] = f0 + wp / (2 * math.pi)
        out['vdc'][k] = math.sqrt(max(w, 0.0) / w0)
        out['lim'][k] = lim
        out['id'][k] = (i * cmath.rect(1.0, -th_p)).real
        out['iq'][k] = -(i * cmath.rect(1.0, -th_p)).imag
        ia_re[k] = i.real
        ia_im[k] = i.imag
    if unstable_at is not None:
        for key in out:
            out[key] = out[key][:k]
        t, fg = t[:k], fg[:k]
        ia_re, ia_im = ia_re[:k], ia_im[:k]
    out.update({'t': t, 'f_grid': fg, 'te': te, 'i_cplx': ia_re + 1j * ia_im, 'unstable_at': unstable_at})
    return out


# --------------------------------------------------------------------------- metrics

def _window(t, a, b):
    return (t >= a) & (t < b)


def _mean(arr, m):
    return float(np.mean(arr[m])) if np.any(m) else 0.0


def quasi_static_phase_jump(c, deg):
    """Active power right after a grid phase jump, before the unit moves (p.u.)."""
    op = operating_point(c)
    zc = complex(c['rc'], c['xc'])
    zg = complex(c['rg'], c['xg'])
    eg = op['eth'] * cmath.rect(1.0, math.radians(deg))
    i = (op['ec0'] - eg) / (zc + zg)
    v = eg + zg * i
    return (v * i.conjugate()).real - op['p0']


def metrics(kind, res, c, ev):
    """Numbers that answer the requirement for one event and one control."""
    t = res['t']
    te = res['te']
    s = c['s_mva']
    f0 = c['f0']
    p = res['p'] * s
    pre = _window(t, te - 0.05, te)
    p_pre = _mean(p, pre)
    dp = p - p_pre
    out = {'unstable_at_s': res['unstable_at'], 'p_pre_mw': _r(p_pre, 2),
           'q_pre_mvar': _r(_mean(res['q'] * s, pre), 2), 'v_pre_pu': _r(_mean(res['v'], pre), 4)}
    post = t >= te
    out['i_peak_pu'] = _r(float(np.max(res['i'][post])) if np.any(post) else 0.0, 3)
    out['limited_s'] = _r(float(np.sum(res['lim'][post])) * (t[1] - t[0]) if len(t) > 1 else 0.0, 3)
    if 'vb' in res:
        vb = res['vb']
        bank = c['bank']
        out['bank_v_low'] = _r(float(np.min(vb)), 1)
        out['bank_v_high'] = _r(float(np.max(vb)), 1)
        out['bank_window_ok'] = bool(np.min(vb) >= bank['v_min'] - 0.5 and np.max(vb) <= bank['v_max'] + 0.5)
        out['cell_current_peak_a'] = _r(float(np.max(np.abs(res['icell']))), 1)
        out['cell_current_ok'] = bool(np.max(np.abs(res['icell'])) <= bank['i_cell_max'] * 1.0005)
        outside = np.nonzero((vb < bank['v_min'] - 0.5) | (vb > bank['v_max'] + 0.5))[0]
        out['bank_out_at_s'] = _r(float(t[outside[0]]), 3) if len(outside) else None
        cum = np.cumsum(res['pc'] * s) * (t[1] - t[0])    # converter side (the DC link evens out the rest)
        out['energy_delivered_mj'] = _r(float(np.max(cum)), 2)
        out['energy_absorbed_mj'] = _r(float(max(-np.min(cum), 0.0)), 2)
    if 'vdc' in res and len(res['vdc']):
        out['vdc_low_pu'] = _r(float(np.min(res['vdc'])), 3)
        out['vdc_high_pu'] = _r(float(np.max(res['vdc'])), 3)
    if res['unstable_at'] is not None:
        out['stable'] = False
        return out

    if kind == 'phase_jump':
        sign = -1.0 if ev['deg'] > 0 else 1.0   # grid angle back: the unit delivers
        win = _window(t, te, te + 0.5)
        k = int(np.argmax(sign * dp[win]))
        out['p_peak_mw'] = _r(float(dp[win][k]), 2)
        out['t_peak_ms'] = _r(float(t[win][k] - te) * 1000, 1)
        out['p_first_cycle_mw'] = _r(_mean(dp, _window(t, te + 0.001, te + 0.001 + 1.0 / f0)), 2)
        out['p_quasi_static_mw'] = _r(quasi_static_phase_jump(c, ev['deg']) * s, 2)
        # the sizing's value: internal voltage from the reactive power before the jump, as in the sizing
        out['p_sizing_mw'] = _r(sign * sizing.phase_jump_power(s, c['xc'], c['xg'], abs(ev['deg']),
                                                               c['v0'], c['q0'])[0], 2)
        out['energy_mj'] = _r(float(np.sum(dp[post]) * (t[1] - t[0])), 2)
        # back in step: frequency of the unit and bus voltage settled at the end
        tail = t >= t[-1] - 0.2
        out['f_dev_end_hz'] = _r(float(np.max(np.abs(res['f_unit'][tail] - f0))), 4)
        out['stable'] = bool(out['f_dev_end_hz'] < 0.1)
    elif kind in ('rocof', 'design'):
        ramp = abs(ev['f_end'] - f0) / ev['rocof']
        sign = 1.0 if ev['f_end'] < f0 else -1.0
        win = _window(t, te + 0.5 * ramp, te + ramp)
        out['p_ramp_mw'] = _r(_mean(dp, win), 2)
        p_pod = _mean(res['p_pod'] * s, win) if 'p_pod' in res else 0.0
        out['p_pod_ramp_mw'] = _r(p_pod, 2)
        out['p_inertia_ramp_mw'] = _r(_mean(dp, win) - p_pod, 2)
        out['p_expected_mw'] = _r(sign * 2 * c['h'] * s * ev['rocof'] / f0, 2) if res.get('tuning') else 0.0
        win_all = _window(t, te, te + ramp + ev['hold_s'])
        out['p_peak_mw'] = _r(float(np.max(sign * dp[win_all])) * sign, 2) if np.any(win_all) else None
        out['f_track_hz'] = _r(float(np.max(np.abs(res['f_unit'][win] - res['f_grid'][win]))), 4) if np.any(win) else None
        out['limited_in_ramp_s'] = _r(float(np.sum(res['lim'][win])) * (t[1] - t[0]), 3)
        tail = t >= t[-1] - 0.3
        out['f_dev_end_hz'] = _r(float(np.max(np.abs(res['f_unit'][tail] - res['f_grid'][tail]))), 4)
        out['stable'] = bool(out['f_dev_end_hz'] < 0.1)
        out['p_dev_max_mw'] = _r(float(np.max(np.abs(dp[post]))), 2)
    elif kind == 'oscillation':
        w = 2 * math.pi * ev['f_osc']
        fit = _window(t, te + max(ev['cycles'] - 3, 1) / ev['f_osc'], te + ev['cycles'] / ev['f_osc'])
        tau = t[fit] - te
        basis = np.column_stack([np.ones(len(tau)), np.sin(w * tau), np.cos(w * tau)])
        coef, *_ = np.linalg.lstsq(basis, p[fit], rcond=None)
        c1, c2 = float(coef[1]), float(coef[2])
        df = ev['df']
        out['damping_power_mw'] = _r(-c1, 2)                     # in phase opposition to the frequency
        out['d_equivalent_mw_per_hz'] = _r(-c1 / df, 1)
        out['h_equivalent_s'] = _r(-c2 * f0 / (2 * s * w * df), 2)
        out['p_amplitude_mw'] = _r(math.hypot(c1, c2), 2)
        out['stable'] = True
    elif kind == 'dip':
        dur = ev['duration_s']
        during = _window(t, te + 0.03, te + dur)
        out['v_dip_pu'] = _r(_mean(res['v'], during), 3)
        out['q_dip_mvar'] = _r(_mean(res['q'] * s, during), 1)
        out['iq_dip_pu'] = _r(_mean(res['iq'], during), 3)
        out['i_dip_pu'] = _r(_mean(res['i'], during), 3)
        first = _window(t, te, te + dur)
        out['i_peak_dip_pu'] = _r(float(np.max(res['i'][first])) if np.any(first) else 0.0, 3)
        after = t >= te + dur
        v_after = res['v'][after]
        rec = np.nonzero(v_after >= 0.9)[0]
        out['v_recovery_ms'] = _r(float(t[after][rec[0]] - (te + dur)) * 1000, 1) if len(rec) else None
        tail = t >= t[-1] - 0.2
        out['f_dev_end_hz'] = _r(float(np.max(np.abs(res['f_unit'][tail] - f0))), 4)
        out['v_end_pu'] = _r(_mean(res['v'], tail), 4)
        out['f_dev_max_hz'] = _r(float(np.max(np.abs(res['f_unit'][after] - f0))), 3) if np.any(after) else None
        out['stable'] = bool(out['f_dev_end_hz'] < 0.1 and abs(out['v_end_pu'] - out['v_pre_pu']) < 0.05)
    return out


# --------------------------------------------------------------------------- charts

def _chart_index(n, extra):
    step = max(1, int(math.ceil(n / CHART_POINTS)))
    idx = np.arange(0, n, step)
    idx = np.unique(np.concatenate([idx, np.asarray([i for i in extra if 0 <= i < n], dtype=int), [n - 1]]))
    return idx


def _series(res, c):
    s = c['s_mva']
    n = len(res['t'])
    if n == 0:
        return {}
    extra = [int(np.argmax(res['p'])), int(np.argmin(res['p'])), int(np.argmax(res['i'])), int(np.argmin(res['v']))]
    if 'vb' in res:
        extra += [int(np.argmin(res['vb'])), int(np.argmax(res['vb']))]
    idx = _chart_index(n, extra)

    def pick(arr, scale=1.0, digits=4):
        return [round(float(v) * scale, digits) for v in np.asarray(arr)[idx]]
    out = {'t': pick(res['t']), 'p_mw': pick(res['p'], s, 3), 'q_mvar': pick(res['q'], s, 3),
           'i_pu': pick(res['i']), 'v_pu': pick(res['v']), 'f_unit_hz': pick(res['f_unit']),
           'f_grid_hz': pick(res['f_grid'])}
    if 'vb' in res:
        out['v_bank_v'] = pick(res['vb'], 1.0, 2)
    if 'vdc' in res:
        out['v_dc_pu'] = pick(res['vdc'])
    return out


def _abc(res, c, a, b):
    """Phase currents [kA] and bus voltages are rebuilt from the dq current in a short window."""
    t = res['t']
    m = np.nonzero((t >= a) & (t <= b))[0]
    if not len(m):
        return None
    dt = float(t[1] - t[0]) if len(t) > 1 else DT_FAST
    m = m[::max(1, int(round(ABC_EVERY * DT_FAST / dt)))]    # about 50 points per cycle whatever the step
    wb = 2 * math.pi * c['f0']
    i_base = c['s_mva'] / (math.sqrt(3) * c['vn_kv'])
    peak = math.sqrt(2) * i_base
    ph = res['i_cplx'][m] * np.exp(1j * wb * t[m])
    shift = cmath.rect(1.0, -2 * math.pi / 3)
    rnd = lambda arr: [round(float(v), 4) for v in arr]   # noqa: E731
    return {'t': rnd(t[m]), 'ia_ka': rnd((ph * 1).real * peak), 'ib_ka': rnd((ph * shift).real * peak),
            'ic_ka': rnd((ph * shift * shift).real * peak), 'i_limit_ka': _r(peak * c['i_max'], 4)}


# --------------------------------------------------------------------------- case from the model

def _events_from_params(p, d, f0):
    """Events to run, from the dialog values and the duties of the sizing."""
    evs = []
    deg = min(max(_num(p.get('phase_jump_deg'), d['phase_deg'] or 10.0), 1.0), 60.0)
    if _flag(p.get('ev_phase_jump'), True):
        evs.append({'key': 'phase_jump', 'kind': 'phase_jump', 'deg': -deg, 'after_s': 2.0,
                    'label': f'Phase jump {deg:g}°', 'dt': DT_FAST})
    rocof = max(_num(p.get('rocof_hz_s'), d['rocof']), 0.05)
    f_min = min(_num(p.get('f_min_hz'), d['f_min']), f0 - 0.05)
    f_max = max(_num(p.get('f_max_hz'), d['f_max']), f0 + 0.05)
    hold = max(_num(p.get('hold_s'), 2.0), 0.2)
    if _flag(p.get('ev_rocof'), True):
        evs.append({'key': 'rocof_down', 'kind': 'rocof', 'rocof': rocof, 'f_end': f_min, 'hold_s': hold,
                    'recovery_s': 5.0, 'label': f'RoCoF −{rocof:g} Hz/s to {f_min:g} Hz', 'dt': DT_SLOW})
        evs.append({'key': 'rocof_up', 'kind': 'rocof', 'rocof': rocof, 'f_end': f_max, 'hold_s': hold,
                    'recovery_s': 5.0, 'label': f'RoCoF +{rocof:g} Hz/s to {f_max:g} Hz', 'dt': DT_SLOW})
    f_osc = min(max(_num(p.get('osc_hz'), d['damping_hz']), 0.05), 5.0)
    osc_df = min(max(_num(p.get('osc_df_hz'), 0.05), 0.001), 1.0)
    if _flag(p.get('ev_oscillation'), True):
        cycles = int(min(max(math.ceil(6.0 * max(f_osc, 0.5)), 5), 30))
        evs.append({'key': 'oscillation', 'kind': 'oscillation', 'f_osc': f_osc, 'df': osc_df, 'cycles': cycles,
                    'label': f'Oscillation {f_osc:g} Hz, ±{osc_df * 1000:g} mHz', 'dt': DT_SLOW})
    if _flag(p.get('ev_dip'), True):
        ret = min(max(_num(p.get('dip_retained_pu'), 0.2), 0.0), 0.95)
        dur = min(max(_num(p.get('dip_duration_ms'), 150.0), 10.0), 3000.0) / 1000.0
        evs.append({'key': 'dip', 'kind': 'dip', 'retained': ret, 'duration_s': dur, 'after_s': 1.5,
                    'label': f'Voltage dip to {ret:g} p.u. for {dur * 1000:g} ms', 'dt': DT_FAST})
    if _flag(p.get('ev_design'), True):
        osc = d['damping_hz'] if d['damping'] else 0.0
        for key, f_end, word in (('design_down', d['f_min'], 'falls'), ('design_up', d['f_max'], 'rises')):
            evs.append({'key': key, 'kind': 'design', 'rocof': d['rocof'], 'f_end': f_end, 'hold_s': 2.0,
                        'recovery_s': 5.0, 'phase_deg': d['phase_deg'] if d['phase_jump'] else 0.0,
                        'osc_hz': osc, 'osc_df': osc_df if osc > 0 else 0.0,
                        'label': f'Sizing check: frequency {word} (all duties together)', 'dt': DT_SLOW,
                        'needs_bank': True})
    return evs


def _bank_case(bank):
    return {
        'c_f': float(bank['capacitance_eol_f']), 'r_ohm': float(bank['esr_eol_mohm']) / 1000.0,
        'v0': float(bank['v_rest']), 'v_min': float(bank['v_min']), 'v_max': float(bank['v_max']),
        'strings': int(bank['strings']), 'i_cell_max': float(bank['cell_max_current_a']),
        'eta': float(bank['efficiency_percent']) / 100.0,
    }


def build_case(p, sized, internals, f0):
    """Per-unit model of the STATCOM and the grid equivalent, and the control settings."""
    warnings = []
    vn = float(internals['vn_kv'])
    rating_model = float(internals['rating_mva'])
    rating = rating_model
    mode = str(p.get('rating_mode', 'model')).strip().lower()
    if mode == 'sizing':
        rating = max(rating_model, float(sized['statcom'].get('required_rating_mva') or 0.0))
    elif mode == 'value':
        rating = max(_num(p.get('rating_mva'), rating_model), 1.0)
    z_model = vn * vn / rating_model
    z_base = vn * vn / rating
    # the coupling keeps its per-unit value on a larger converter
    xc = internals['x_coupling_ohm'] / z_model
    rc = internals['r_coupling_ohm'] / z_model
    if rc <= 0:
        rc = xc / 50.0

    strength = internals.get('strength') or {}
    case = str(p.get('grid_case', 'max')).strip().lower()
    if case == 'scr':
        scr = max(_num(p.get('scr_value'), 3.0), 0.2)
        xr = max(_num(p.get('xr_value'), 10.0), 0.5)
        zg = 1.0 / scr
        xg = zg * xr / math.hypot(1.0, xr)
        rg = xg / xr
        grid = {'case': 'scr', 'sk_mva': _r(scr * rating, 1), 'scr': _r(scr, 3)}
    else:
        row = strength.get(case)
        if row is None:
            if case == 'min':
                raise _EmtError('The minimum short-circuit power of the grid is not known (enter S"k min in the '
                                'External Grid), so the weakest grid cannot be tested. Choose the strongest grid or '
                                'enter a short-circuit ratio.')
            raise _EmtError('The short-circuit power of the grid at the STATCOM bus could not be calculated, so '
                            'there is no grid equivalent. Enter a short-circuit ratio in this dialog.')
        xg = float(row['x_ohm']) / z_base
        rg = max(float(row['r_ohm']), 0.0) / z_base
        grid = {'case': case, 'sk_mva': _r(row['sk_mva'], 1), 'scr': _r(row['sk_mva'] / rating, 3)}
    xg = max(xg, 1e-4)
    if rg <= 0:
        rg = xg / 20.0
    grid.update({'x_pu': _r(xg, 4), 'r_pu': _r(rg, 4), 'xr': _r(xg / rg, 2)})
    if grid['scr'] is not None and grid['scr'] < 1.5:
        warnings.append(f"The grid seen by the STATCOM is very weak (short-circuit ratio {grid['scr']:g} on "
                        f"{rating:.0f} MVA). Check S\"k min in the External Grid; it may be a placeholder.")

    q_mode = str(p.get('q0_mode', 'load_flow')).strip().lower()
    q_lf = internals.get('q_operating_mvar')
    if q_mode == 'value' or q_lf is None:
        q0_mvar = _num(p.get('q0_mvar'), 0.0)
        if q_mode != 'value':
            warnings.append('The load flow gave no reactive power for the STATCOM, so the test starts from 0 Mvar.')
    else:
        q0_mvar = float(q_lf)
    v0 = internals.get('vm_pu') or 1.0
    i_max = max(_num(p.get('current_limit_pu'), internals.get('overload_pu') or 1.0), 0.2)
    q0 = q0_mvar / rating
    if abs(q0) / v0 >= 0.98 * i_max:
        warnings.append(f'Before the event the STATCOM already carries {q0_mvar:.0f} Mvar, at its current limit. '
                        'It has no current left for active power, so the current limiter cuts every grid-forming '
                        'response. Choose a lower reactive power before the event or a larger converter.')
        q0 = math.copysign(0.95 * i_max * v0, q0) if q0 else 0.0

    d = internals['duties']
    h_base = d['inertia_base_mva']
    h_sizing = d['h_s'] * h_base / rating if d['inertia'] else 0.0
    h = _num(p.get('h_override_s'), 0.0)
    if h <= 0:
        h = h_sizing
    if h < MIN_H:
        h = MIN_H
    osc_df = min(max(_num(p.get('osc_df_hz'), 0.05), 0.001), 1.0)
    pod_droop = _num(p.get('pod_droop_percent'), 0.0)
    if pod_droop > 0:
        pod_gain = 100.0 / pod_droop
    elif d['damping'] and d['damping_mw'] > 0:
        # reaches the damping duty of the sizing at the test oscillation
        pod_gain = (d['damping_mw'] / rating) / (osc_df / f0)
    else:
        pod_gain = 0.0
    pod_pmax = (d['damping_mw'] / rating) if d['damping'] and d['damping_mw'] > 0 else 0.05
    return {
        'f0': f0, 's_mva': rating, 's_model_mva': rating_model, 'vn_kv': vn,
        'rc': rc, 'xc': xc, 'rg': rg, 'xg': xg, 'v0': float(v0), 'q0': q0, 'i_max': i_max,
        'h': h, 'h_sizing': h_sizing, 'zeta': 0.7, 'pod_gain': pod_gain, 'pod_pmax': pod_pmax, 'pod_tw': 3.0, 'pod_tl': 0.05,
        'slope': 0.03, 'tv_gfm': 0.3, 'tv_gfl': 0.1,
        'pll_hz': min(max(_num(p.get('pll_hz'), 15.0), 1.0), 60.0), 'cc_hz': 200.0,
        'frt_k': max(_num(p.get('frt_k_factor'), 2.0), 0.0), 'frt_db': 0.1,
        'soc_tau': 20.0, 'soc_pmax': 0.02, 'soc_db_hz': 0.02,
        'bank': _bank_case(sized['bank']) if sized.get('bank') else None,
    }, grid, warnings


# --------------------------------------------------------------------------- checklist

def _fmt(v, digits=0, unit=''):
    """As the results dialog prints a number of the output (toLocaleString): from its shortest decimal form,
    halves away from zero, so the check texts and the tables give the same digits."""
    if v is None:
        return '—'
    if abs(v) < 0.5 * 10 ** -digits:
        v = 0.0
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{q:,.{digits}f}{(' ' + unit) if unit else ''}"


def _mhz(hz):
    return 'below 1 mHz' if hz is None or hz < 0.001 else f'{hz * 1000:.0f} mHz'



def _recovery_text(ms):
    if ms is None:
        return 'the bus stays below 0.9 p.u. after the dip'
    if ms < 1.0:
        return 'the bus is back above 0.9 p.u. as soon as the grid voltage returns'
    return f'the bus is back above 0.9 p.u. {ms:.0f} ms after the grid voltage returns'


def _checks(kind, events, c, primary):
    """Requirement items with what the time-domain test shows, per control."""
    by = {e['key']: e for e in events}
    rows = []

    def m(key, mode):
        ev = by.get(key)
        return (ev or {}).get('modes', {}).get(mode, {}).get('metrics')

    gfm_on = 'gfm' in (events[0]['modes'] if events else {})
    gfl_on = 'gfl' in (events[0]['modes'] if events else {})
    if kind == 'pse_grid_forming' or primary == 'gfm':
        pj_g, pj_l = m('phase_jump', 'gfm'), m('phase_jump', 'gfl')
        if pj_g or pj_l:
            ok = bool(pj_g and pj_g.get('stable') and pj_g.get('p_quasi_static_mw') and
                      pj_g['p_first_cycle_mw'] >= 0.6 * pj_g['p_quasi_static_mw'])
            rows.append({
                'item': 'Voltage source', 'requirement': 'STATCOM in grid-forming mode: behaves as a voltage source',
                'gfm': (f"Phase jump {by['phase_jump']['deg'] * -1:g}°: {_fmt(pj_g['p_first_cycle_mw'], 1)} MW in the first "
                        f"cycle, peak {_fmt(pj_g['p_peak_mw'], 1)} MW after {_fmt(pj_g['t_peak_ms'], 0)} ms "
                        f"(instant value {_fmt(pj_g['p_quasi_static_mw'], 1)} MW)") if pj_g else None,
                'gfl': (f"{_fmt(pj_l['p_first_cycle_mw'], 1)} MW in the first cycle: it follows the new angle with its PLL"
                        if pj_l else None),
                'status': 'ok' if ok else ('check' if gfm_on else 'info')})
        for key, label, verb in (('rocof_down', 'falls', 'Delivers'), ('rocof_up', 'rises', 'Absorbs')):
            rg, rl = m(key, 'gfm'), m(key, 'gfl')
            if not (rg or rl):
                continue
            ev = by[key]
            ok = bool(rg and rg.get('stable') and rg.get('p_expected_mw') and
                      abs(rg['p_inertia_ramp_mw']) >= 0.9 * abs(rg['p_expected_mw']) and rg.get('bank_window_ok', True))
            text = None
            if rg:
                text = (f"{verb} {_fmt(abs(rg['p_inertia_ramp_mw']), 1)} MW of inertia power while the frequency "
                        f"{label} at {ev['rocof']:g} Hz/s (2·H·S·RoCoF/f0 = {_fmt(abs(rg['p_expected_mw']), 1)} MW)")
                if abs(rg.get('p_pod_ramp_mw') or 0.0) >= 0.05:
                    text += f", plus {_fmt(abs(rg['p_pod_ramp_mw']), 1)} MW from the oscillation damping"
                if rg.get('limited_in_ramp_s'):
                    text += f"; current limit active for {rg['limited_in_ramp_s']:g} s"
                if 'bank_v_low' in rg:
                    text += f"; bank {_fmt(rg['bank_v_low'])} to {_fmt(rg['bank_v_high'])} V"
            rows.append({'item': 'Inertia', 'requirement': f'Synthetic inertia (frequency {label})',
                         'gfm': text,
                         'gfl': f"{_fmt(rl['p_ramp_mw'], 1)} MW: no inertia without stored energy" if rl else None,
                         'status': 'ok' if ok else ('check' if gfm_on else 'info')})
        og, ol = m('oscillation', 'gfm'), m('oscillation', 'gfl')
        if og or ol:
            ev = by['oscillation']
            ok = bool(og and og['d_equivalent_mw_per_hz'] is not None and og['d_equivalent_mw_per_hz'] > 0)
            rows.append({
                'item': 'Damping', 'requirement': 'Damping of oscillations',
                'gfm': (f"±{_fmt(og['damping_power_mw'], 1)} MW against a ±{ev['df'] * 1000:g} mHz oscillation at "
                        f"{ev['f_osc']:g} Hz: damping {_fmt(og['d_equivalent_mw_per_hz'], 0)} MW/Hz") if og else None,
                'gfl': (f"damping {_fmt(ol['d_equivalent_mw_per_hz'], 0)} MW/Hz" if ol else None),
                'status': 'ok' if ok else ('check' if gfm_on else 'info')})
    if kind == 'pse_island' or primary == 'gfl':
        dl = m('dip', 'gfl')
        if dl:
            rows.append({
                'item': 'Voltage control', 'requirement': 'Voltage and reactive power control (also in island operation)',
                'gfm': None,
                'gfl': (f"Dip to {by['dip']['retained']:g} p.u. at the grid source: {_fmt(dl['q_dip_mvar'], 0)} Mvar "
                        f"({_fmt(dl['iq_dip_pu'], 2)} p.u. reactive current) in the dip; "
                        + _recovery_text(dl.get('v_recovery_ms'))),
                'status': 'ok' if dl.get('stable') else 'check'})
        rl = [m(k, 'gfl') for k in ('rocof_down', 'rocof_up')]
        if any(rl):
            worst = max((x.get('f_track_hz') or 0.0) for x in rl if x)
            stable = all(x.get('stable') for x in rl if x)
            rows.append({
                'item': 'Frequency control', 'requirement': 'FSM, LFSM-O, LFSM-U and automatic island mode (frequency deviations)',
                'gfm': None,
                'gfl': (f"The STATCOM stays in step while the frequency moves (PLL error {_mhz(worst)}); "
                        'the active power response is the turbines and the park controller'),
                'status': 'plant' if stable else 'check'})
        pj = m('phase_jump', 'gfl')
        if pj:
            rows.append({
                'item': 'Ride-through', 'requirement': 'Stays connected through a grid phase jump',
                'gfm': None,
                'gfl': (f"{_fmt(pj['p_peak_mw'], 1)} MW for a few milliseconds, then back in step "
                        f"(frequency error at the end {_mhz(pj['f_dev_end_hz'])})"),
                'status': 'ok' if pj.get('stable') else 'check'})
    if kind == 'pse_grid_forming':
        rows.append({'item': 'Agreement', 'requirement': 'Tests and values agreed with the Operator at the design stage',
                     'gfm': ('The phase jump, RoCoF, oscillation and dip of this test and the inertia constant are your '
                             'assumptions until the Operator agrees them.'),
                     'gfl': None, 'status': 'info'})
    dg = m('dip', 'gfm')
    if dg:
        ok = bool(dg.get('stable') and dg['i_dip_pu'] <= c['i_max'] * 1.1)
        rows.append({
            'item': 'FRT', 'requirement': 'Fault ride-through within the converter current limit',
            'gfm': (f"{_fmt(dg['q_dip_mvar'], 0)} Mvar in the dip, current {_fmt(dg['i_dip_pu'], 2)} p.u. "
                    f"(limit {c['i_max']:.2f} p.u.), peak {_fmt(dg['i_peak_dip_pu'], 2)} p.u.; "
                    + ('stays in step' if dg.get('stable') else 'does not settle after the dip')),
            'gfl': (lambda dl: f"{_fmt(dl['q_dip_mvar'], 0)} Mvar, current {_fmt(dl['i_dip_pu'], 2)} p.u."
                    if dl else None)(m('dip', 'gfl')),
            'status': 'ok' if ok else 'check'})
    des = [m(k, 'gfm') for k in ('design_down', 'design_up')]
    if any(des):
        lows = [x['bank_v_low'] for x in des if x and x.get('bank_v_low') is not None]
        highs = [x['bank_v_high'] for x in des if x and x.get('bank_v_high') is not None]
        cur = [x['cell_current_peak_a'] for x in des if x and x.get('cell_current_peak_a') is not None]
        ok = all(x.get('bank_window_ok') and x.get('cell_current_ok') and x.get('stable') for x in des if x)
        bank = c['bank'] or {}
        rows.append({
            'item': 'Bank', 'requirement': 'Supercapacitors at end of life carry all duties together',
            'gfm': (f"Bank between {_fmt(min(lows) if lows else None)} and {_fmt(max(highs) if highs else None)} V "
                    f"(window {_fmt(bank.get('v_min'))} to {_fmt(bank.get('v_max'))} V), cell current up to "
                    f"{_fmt(max(cur) if cur else None)} A (limit {_fmt(bank.get('i_cell_max'))} A)"),
            'gfl': None, 'status': 'ok' if ok else 'check'})
    if gfl_on and not gfm_on:
        devs = [x for x in (m(k, 'gfl') for k in by) if x and x.get('p_dev_max_mw') is not None]
        if devs:
            worst = max(x['p_dev_max_mw'] for x in devs)
            rows.append({'item': 'Energy storage', 'requirement': 'Supercapacitors on the STATCOM',
                         'gfm': None,
                         'gfl': ('Not needed: the active power stays at zero in the frequency events '
                                 f"(at most {max(worst, 0.1):.1f} MW, which the DC link covers)"),
                         'status': 'info'})
    return rows


# --------------------------------------------------------------------------- study

def _step_text(dt):
    return f'{dt * 1e6:.1f} µs' if dt < 1e-4 else f'{dt * 1e3:.2f} ms'


def _small_signal_block(ss, linear, warnings):
    """Modes of the linearised STATCOM per control and the time steps they ask for."""
    out = {}
    for mode, lin in linear.items():
        label = 'Grid forming' if mode == 'gfm' else 'Grid following'
        if lin.get('error'):
            out[mode] = {'error': lin['error']}
            continue
        entry = ss.brief(lin)
        entry['modes'] = ss.mode_rows(lin, 6)
        met = True
        for key, base in (('fast', DT_FAST), ('slow', DT_SLOW)):
            step, ok = ss.euler_step(lin['modes'], base)
            entry[f'dt_{key}_s'] = step
            met = met and ok
        entry['step_met'] = met
        lim = ss.step_limiting_mode(lin['modes'], DT_FAST)
        if lim is not None and entry['dt_fast_s'] < DT_FAST:
            entry['step_mode'] = {'f_hz': _r(lim['f_hz'], 1), 'zeta_percent': _r(100 * lim['zeta'], 1),
                                  'text': ss.mode_text(lim)}
        out[mode] = entry
        if not lin['stable']:
            u = entry.get('unstable_mode') or {}
            where = f" at {u['f_hz']:g} Hz" if u.get('f_hz') else ''
            warnings.append(f"{label}: the linearised model of the STATCOM on this grid has an unstable mode{where} "
                            f"({u.get('text') or 'controls'}). The time-domain test shows how it develops; the "
                            'controls need retuning for this grid.')
        elif not met:
            warnings.append(f"{label}: a fast control mode is so lightly damped that even a step of "
                            f"{_step_text(min(entry['dt_fast_s'], entry['dt_slow_s']))} does not keep its damping; "
                            'read fast oscillations in the results with care.')
    return out


def _study(in_data, x):
    params = in_data[x]
    f0 = 60.0 if abs(_num(params.get('frequency'), 50.0) - 60.0) < 1 else 50.0
    try:
        sizing_params = json.loads(params.get('sizing_json') or '{}')
    except (TypeError, ValueError):
        sizing_params = {}
    if not isinstance(sizing_params, dict):
        sizing_params = {}
    sizing_params = dict(sizing_params)
    for key in ('frequency', 'algorithm', 'calculate_voltage_angles', 'initialization', 'enforce_q_lims',
                'max_iteration', 'tolerance_mva', 'run_control', 'run_control_trafo2w', 'run_control_trafo3w',
                'run_control_shunt', 'statcom_id', 'requirement_set', 'pcc_bus_id', 'user_email'):
        if key in params and params[key] not in (None, ''):
            sizing_params[key] = params[key]
    sizing_params['typ'] = 'GridFormingStatcomSizing Parameters'
    data = dict(in_data)
    data[x] = sizing_params
    internals = {}
    try:
        sized = sizing._study(data, x, internals)
    except sizing._StudyError as exc:
        raise _EmtError(str(exc)) from exc

    kind = str(params.get('requirement_set', 'custom')).strip().lower()
    control = str(params.get('control', 'auto')).strip().lower()
    has_bank = bool(sized.get('bank'))
    if control == 'gfm' and not has_bank:
        raise _EmtError('Grid forming needs the supercapacitor bank of the sizing, and with these sizing settings no '
                        'duty asks for active power, so there is no bank. Switch on a grid-forming duty in the sizing '
                        'settings, or test the STATCOM as grid following.')
    primary = control if control in ('gfm', 'gfl') else ('gfm' if has_bank else 'gfl')
    modes = [primary]
    if _flag(params.get('compare'), True):
        other = 'gfl' if primary == 'gfm' else 'gfm'
        if other == 'gfl' or has_bank:
            modes.append(other)

    case, grid, warnings = build_case(params, sized, internals, f0)
    tun = gfm_tuning(case)

    # small-signal check of the STATCOM on this grid (TB 928): eigenvalues of the linearised model at the
    # operating point. They also set the time step: the network is solved exactly but the controls are
    # integrated explicitly, so a lightly damped fast control mode needs a smaller step than the default.
    import small_signal_tb928_electrisim as ss
    linear = {}
    for mode in modes:
        if mode == 'gfm' and not has_bank:
            continue
        try:
            linear[mode] = ss.statcom_case_modes(case, mode)
        except Exception as exc:  # noqa: BLE001 - the time-domain test still runs with its usual step
            linear[mode] = {'error': str(exc)}
    d = internals['duties']
    events = _events_from_params(params, d, f0)
    if not has_bank:
        events = [e for e in events if not e.get('needs_bank')]
    if not events:
        raise _EmtError('No event is switched on. Switch on at least one event.')

    out_events = []
    for ev in events:
        entry = {'key': ev['key'], 'kind': ev['kind'], 'label': ev['label'], 'modes': {}}
        for key in ('deg', 'rocof', 'f_end', 'hold_s', 'f_osc', 'df', 'cycles', 'retained', 'duration_s'):
            if key in ev:
                entry[key] = ev[key]
        for mode in modes:
            if mode == 'gfm' and not has_bank:
                continue
            if ev.get('needs_bank') and mode != 'gfm':
                continue
            dt = ev['dt']
            if (linear.get(mode) or {}).get('modes'):
                dt = ss.euler_step(linear[mode]['modes'], ev['dt'])[0]
            res = run_gfm(case, ev, dt) if mode == 'gfm' else run_gfl(case, ev, dt)
            met = metrics(ev['kind'], res, case, ev)
            block = {'metrics': met, 'series': _series(res, case), 'dt_s': dt}
            if ev['kind'] in ('phase_jump', 'dip'):
                te = res['te']
                span = 0.3 if ev['kind'] == 'phase_jump' else ev['duration_s'] + 0.2
                block['abc'] = _abc(res, case, te - 0.04, te + span)
            entry['modes'][mode] = block
            if res['unstable_at'] is not None:
                warnings.append(f"{'Grid forming' if mode == 'gfm' else 'Grid following'}: the simulation of "
                                f"'{ev['label']}' became unstable at {res['unstable_at']:.3f} s.")
        out_events.append(entry)

    checks = _checks(kind, out_events, case, primary)
    small_signal = _small_signal_block(ss, linear, warnings)
    friendly = internals.get('friendly') or {}
    bus_name = str(sized['statcom'].get('bus'))
    ran = modes if has_bank else ['gfl']
    notes = [
        'Balanced three-phase EMT model with an average-value converter: the RL dynamics of the coupling impedance '
        'and of the grid equivalent are solved exactly in a frame turning at the nominal frequency, the phase '
        'currents are rebuilt from it. Cable capacitance and network resonances are not part of the equivalent.',
        'The grid equivalent is the IEC 60909 impedance at the STATCOM bus with the turbines out of service; the '
        'source voltage is set so that the load flow is the starting point. Events act at the grid source.',
    ]
    if 'gfm' in ran:
        notes.append('Grid forming: virtual synchronous machine (inertia, damping against the PLL frequency, '
                     'oscillation damping on the grid frequency). The current limit is a virtual admittance whose '
                     'current reference is limited to the converter current, followed by a current controller. The '
                     'bank is at end of life (capacitance and resistance of the sizing) behind a DC/DC stage that '
                     'holds the DC link.')
    elif _flag(params.get('compare'), True):
        notes.append('Grid forming is not part of this test: with these sizing settings no duty needs active power, '
                     'so there is no supercapacitor bank, and a grid-forming STATCOM needs stored energy.')
    if 'gfl' in ran:
        notes.append('Grid following: PLL, current control in the PLL frame, voltage control with 3 % slope, '
                     'k-factor reactive current in dips, DC-link control without storage.')
    steps = [f"{'grid forming' if mode == 'gfm' else 'grid following'} {_step_text(b['dt_fast_s'])} "
             f"(phase jump, dip) and {_step_text(b['dt_slow_s'])} (frequency events)"
             for mode, b in small_signal.items() if b.get('dt_fast_s')]
    if steps:
        notes.append('Small-signal check (CIGRE TB 928): the eigenvalues of the linearised STATCOM model on this grid '
                     'give the frequency and damping of its modes. They also set the time step, because the controls '
                     'are integrated explicitly and a lightly damped fast control mode needs a smaller step: '
                     + '; '.join(steps) + '.')
    notes.append('This is a pre-design check of the sizing. Final compliance needs the manufacturer EMT model in the '
                 'full network and the tests agreed with the transmission system operator.')
    return {
        'study': 'grid_forming_statcom_emt',
        'requirement_set': kind,
        'frequency_hz': f0,
        'primary': primary,
        'modes': modes if has_bank else ['gfl'],
        'statcom': {
            'name': sized['statcom'].get('name'), 'bus': bus_name, 'vn_kv': case['vn_kv'],
            'rating_mva': _r(case['s_mva'], 2), 'rating_model_mva': _r(case['s_model_mva'], 2),
            'required_rating_mva': sized['statcom'].get('required_rating_mva'),
            'rating_diagram_mva': sized['statcom'].get('rating_from_model_mva'),
            'i_max_pu': case['i_max'], 'q0_mvar': _r(case['q0'] * case['s_mva'], 2), 'v0_pu': _r(case['v0'], 4),
            'x_coupling_pu': _r(case['xc'], 4), 'r_coupling_pu': _r(case['rc'], 4),
        },
        'grid': grid,
        'control': {
            'gfm': {'h_s': _r(case['h'], 3), 'h_sizing_s': _r(case['h_sizing'], 3),
                    'h_virtual_s': _r(tun['h_virtual'], 3),
                    'h_plant_s': _r(case['h'] * case['s_mva'] / internals['plant_mw'], 3) if internals.get('plant_mw') else None,
                    'd_sync_pu': _r(tun['d_sync'], 1), 'swing_hz': _r(tun['swing_hz'], 3),
                    'pod_gain_pu': _r(case['pod_gain'], 2),
                    'pod_droop_percent': _r(100.0 / case['pod_gain'], 3) if case['pod_gain'] > 0 else None,
                    'pod_limit_mw': _r(case['pod_pmax'] * case['s_mva'], 2) if case['pod_gain'] > 0 else None,
                    'current_control_hz': case['cc_hz']} if has_bank else None,
            'gfl': {'pll_hz': case['pll_hz'], 'current_control_hz': case['cc_hz'], 'frt_k': case['frt_k'],
                    'frt_deadband_percent': case['frt_db'] * 100, 'v_slope_percent': case['slope'] * 100},
        },
        'bank': case['bank'],
        'plant_mw': internals.get('plant_mw'),
        'sizing': {
            'storage_needed': sized.get('storage_needed'), 'requirement': sized.get('requirement'),
            'bank': sized.get('bank'), 'rating_ok': sized['statcom'].get('rating_ok'),
            'required_rating_mva': sized['statcom'].get('required_rating_mva'),
            'phase_jump_mw': sized['statcom'].get('phase_jump_mw'),
            'q_reserved_mvar': sized['statcom'].get('q_reserved_mvar'),
        },
        'events': out_events,
        'small_signal': small_signal,
        'checks': checks,
        'warnings': (warnings + list(sized.get('warnings') or []))[:10],
        'notes': notes,
    }


def grid_forming_emt_study(in_data, x):
    """Run the time-domain test and return the result as a JSON string."""
    try:
        return json.dumps(_study(in_data, x), allow_nan=False, separators=(',', ':'))
    except (_EmtError, sizing._StudyError) as exc:
        return json.dumps({'error': str(exc)})
    except Exception as exc:  # unexpected: still answer with a readable message
        return json.dumps({'error': f'Grid-forming STATCOM EMT test failed: {exc}'})
