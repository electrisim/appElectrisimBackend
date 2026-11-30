"""Small-signal stability screening of a converter-based plant on a weak grid, after CIGRE TB 928.

CIGRE TB 928 (WG C4.49, 2024), "Multi-frequency stability of converter-based modern power systems",
starts with SCR screening and continues with small-signal analysis of the plant and its controls before
time-domain and EMT simulation. This module is that small-signal step for the low-frequency range:

- the plant is aggregated per MV collector bus. The impedance a collector's turbines see together is the
  rating-weighted sum of the impedance matrix over its turbines; for radial strings that is the WECC
  collector equivalent (sum of Z_i (n_i / N)^2 plus the unit transformers in parallel);
- the grid is a source behind the fault level at the connection point, swept from strong to very weak;
  the network between the connection point and the converters is the IEC 60909 impedance matrix reduced
  to the converter buses, used as resistances and inductances (no line charging, no shunt compensation);
- grid-following units (the turbines, a grid-following STATCOM) have an L filter, a PLL, current
  control with voltage feedforward and decoupling, a DC-link control and a reactive power or voltage
  control; the grid-forming STATCOM is the virtual synchronous machine of the Grid-Forming STATCOM EMT
  Test (swing equation damped against the PLL frequency, voltage control, virtual admittance, current
  control), with the same gains;
- the eigenvalues of the linearised model give the frequency and damping of every mode, and the
  participation factors the controls that take part in it.

The aggregated model does not represent the harmonic range (TB 928 advises against aggregation above
about 500 Hz), so only modes up to 300 Hz are reported.
"""
from __future__ import annotations

import cmath
import math

import numpy as np

S_BASE = 100.0          # system base of the network [MVA]
TAU_FF = 0.001          # voltage feedforward filter of the current control [s]
TAU_V = 0.005           # voltage magnitude measurement [s]
TAU_Q = 0.02            # reactive power measurement [s]
TAU_P = 0.01            # power measurement of the grid-forming swing equation [s]
TAU_WF = 0.02           # filter of the PLL frequency the grid-forming damping acts against [s]
H_DC = 0.02             # DC-link energy at rated voltage [s on the converter rating]
KP_DC, KI_DC = 50.0, 625.0   # DC-link control: power per energy error, as in the EMT test
F_MAX_HZ = 300.0        # highest mode frequency reported
F_OSC_HZ = 0.05         # below this a mode is not counted as oscillatory
SCR_SWEEP_MIN = 0.5
Q_LIMIT_PU = 0.5        # turbines: reactive power used to hold their terminals at 1.0 p.u. [p.u. on rating]
Q_LIMIT_STATCOM_PU = 1.0  # STATCOM: reactive power used to hold its bus voltage [p.u. on rating]

GROUP_TEXT = {
    'network': 'network currents', 'pll': 'PLL', 'current': 'current control', 'dc': 'DC-link control',
    'q': 'reactive power control', 'v': 'voltage control', 'swing': 'swing equation (virtual inertia)',
    'pod': 'oscillation damping',
}


class NoEquilibrium(Exception):
    pass


def _pi_pll(hz):
    wn = 2 * math.pi * hz
    return 2 * 0.707 * wn, wn * wn


# =========================================================================== units
class Unit:
    """One converter at a network port, controls in per unit of its own rating.

    role: 'turbines' (grid following, DC link fed by the turbine) or 'statcom'.
    kind: 'gfl' or 'gfm' (grid forming, STATCOM only).
    """

    def __init__(self, name, role, kind, s_mva, zf, f0, p_mw=0.0, q_mode='q', pll_hz=15.0, cc_hz=200.0,
                 tq_s=0.1, tv_s=0.1, slope=0.03, xg_design=0.3, h_s=2.0, zeta=0.7, tv_gfm=0.3,
                 pod_gain=0.0, pod_tw=3.0, pod_tl=0.05, v_hold=1.0, q_target=0.0):
        self.name, self.role, self.kind = name, role, kind
        self.s = float(s_mva)
        self.zf = complex(zf)
        self.f0 = f0
        self.w0 = 2 * math.pi * f0
        self.p_set = float(p_mw) / self.s          # power the converter delivers [p.u.]
        self.q_mode = q_mode if role == 'turbines' else 'v'
        self.pll_hz, self.cc_hz = pll_hz, cc_hz
        self.kp_p, self.ki_p = _pi_pll(pll_hz)
        alpha = 2 * math.pi * cc_hz
        self.kp_c, self.ki_c = alpha * self.zf.imag / self.w0, alpha * self.zf.real
        self.k_q = 1.0 / max(tq_s, 1e-3)
        self.slope = slope
        self.xg_design = max(xg_design, 1e-3)
        self.k_v = 1.0 / (max(tv_s, 1e-3) * (self.xg_design + slope))
        self.h_s, self.zeta, self.tv_gfm = h_s, zeta, tv_gfm
        self.pod_gain, self.pod_tw, self.pod_tl = pod_gain, pod_tw, pod_tl
        self.v_hold = v_hold                      # turbines: terminal voltage held by Q at the operating point
        self.q_target = float(q_target)           # STATCOM: reactive power at the operating point [p.u.]
        self.q_set = 0.0                          # reactive power at the operating point [p.u.]
        self.vset = 1.0
        self.q0 = 0.0
        self.idx = {}

    def state_names(self):
        if self.kind == 'gfm':
            names = ['delta', 'dw', 'E', 'vf_re', 'vf_im', 'xcc_re', 'xcc_im', 'p_f', 'q_f', 'vm_f', 'theta', 'x_pll',
                     'dwp_f']
            if self.pod_gain > 0:
                names += ['zw', 'ypod']
            return names
        names = ['theta', 'x_pll', 'xcc_re', 'xcc_im', 'vff_re', 'vff_im', 'w_dc', 'x_dc', 'q_f', 'i_r']
        if self.q_mode == 'v':
            names.append('vm_f')
        return names

    def group(self, state):
        if state in ('i_re', 'i_im'):
            return 'network'
        if self.kind == 'gfm':
            if state in ('delta', 'dw', 'p_f'):
                return 'swing'
            if state in ('E', 'vm_f', 'q_f'):
                return 'v'
            if state in ('vf_re', 'vf_im', 'xcc_re', 'xcc_im'):
                return 'current'
            if state in ('zw', 'ypod'):
                return 'pod'
            return 'pll'
        if state in ('theta', 'x_pll'):
            return 'pll'
        if state in ('xcc_re', 'xcc_im', 'vff_re', 'vff_im'):
            return 'current'
        if state in ('w_dc', 'x_dc'):
            return 'dc'
        return 'v' if self.q_mode == 'v' else 'q'

    # ---------------------------------------------------------------- grid forming tuning (as the EMT test)
    def tune_gfm(self, v0, q0, xg, rg):
        rc, xc = self.zf.real, self.zf.imag
        p0 = 0.0
        for _ in range(4):
            p0 = -rc * (p0 * p0 + q0 * q0) / (v0 * v0)
        i0 = complex(p0, -q0) / v0
        ec0 = v0 + self.zf * i0
        eth = v0 - complex(rg, xg) * i0
        xt = xc + xg
        ks = max(abs(ec0) * abs(eth) * math.cos(cmath.phase(ec0) - cmath.phase(eth)) / xt, 0.05)
        wb = self.w0
        h_target = max(self.h_s, 1e-3)

        def damping(hv):
            return 4 * self.zeta * math.sqrt(ks * wb * hv / 2)

        lo, hi = 0.0, h_target
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if mid + damping(mid) * TAU_WF / 2 > h_target:
                hi = mid
            else:
                lo = mid
        hv = max(0.5 * (lo + hi), 0.1 * h_target)
        self.h_virtual = hv
        self.d_sync = damping(hv)
        self.k_e = (xc + xg) / (self.tv_gfm * (xg + self.slope))
        self.swing_hz = math.sqrt(ks * wb / (2 * hv)) / (2 * math.pi)

    # ---------------------------------------------------------------- converter voltage from the states
    def vconv(self, x, i_own):
        ix = self.idx
        if self.kind == 'gfm':
            vf = complex(x[ix['vf_re']], x[ix['vf_im']])
            iu = (cmath.rect(x[ix['E']], x[ix['delta']]) - vf) / self.zf
            err = iu - i_own
            return vf + 1j * self.zf.imag * i_own + self.kp_c * err + complex(x[ix['xcc_re']], x[ix['xcc_im']])
        th = x[ix['theta']]
        rot = cmath.rect(1.0, -th)
        ip = i_own * rot
        vff = complex(x[ix['vff_re']], x[ix['vff_im']])
        p_dc = KP_DC * x[ix['w_dc']] + x[ix['x_dc']]
        id_ref = p_dc / max(abs(vff), 0.2)
        err = complex(id_ref, -x[ix['i_r']]) - ip
        up = vff * rot + 1j * self.zf.imag * ip + self.kp_c * err + complex(x[ix['xcc_re']], x[ix['xcc_im']])
        return up * cmath.rect(1.0, th)

    # ---------------------------------------------------------------- control derivatives
    def deriv(self, x, dx, i_own, v, vc):
        ix = self.idx
        s = v * i_own.conjugate()
        vm = abs(v)
        if self.kind == 'gfm':
            vf = complex(x[ix['vf_re']], x[ix['vf_im']])
            iu = (cmath.rect(x[ix['E']], x[ix['delta']]) - vf) / self.zf
            err = iu - i_own
            dx[ix['xcc_re']], dx[ix['xcc_im']] = (self.ki_c * err).real, (self.ki_c * err).imag
            dvf = (v - vf) / TAU_FF
            dx[ix['vf_re']], dx[ix['vf_im']] = dvf.real, dvf.imag
            dx[ix['q_f']] = (s.imag - x[ix['q_f']]) / TAU_Q
            dx[ix['vm_f']] = (vm - x[ix['vm_f']]) / TAU_V
            pu = (vf * iu.conjugate()).real + self.zf.real * abs(iu) ** 2
            dx[ix['p_f']] = (pu - x[ix['p_f']]) / TAU_P
            vp = v * cmath.rect(1.0, -x[ix['theta']])
            perr = math.atan2(vp.imag, vp.real)
            wp = self.kp_p * perr + x[ix['x_pll']]
            dx[ix['theta']] = wp
            dx[ix['x_pll']] = self.ki_p * perr
            dx[ix['dwp_f']] = (wp / self.w0 - x[ix['dwp_f']]) / TAU_WF
            p_pod = 0.0
            if self.pod_gain > 0:
                dx[ix['zw']] = (x[ix['dwp_f']] - x[ix['zw']]) / self.pod_tw
                dx[ix['ypod']] = ((x[ix['dwp_f']] - x[ix['zw']]) - x[ix['ypod']]) / self.pod_tl
                p_pod = -self.pod_gain * x[ix['ypod']]
            dw = x[ix['dw']]
            dx[ix['dw']] = (p_pod - x[ix['p_f']] - self.d_sync * (dw - x[ix['dwp_f']])) / (2 * self.h_virtual)
            dx[ix['delta']] = self.w0 * dw
            dx[ix['E']] = self.k_e * (self.vset - x[ix['vm_f']] - self.slope * (x[ix['q_f']] - self.q0))
            return
        th = x[ix['theta']]
        rot = cmath.rect(1.0, -th)
        vp = v * rot
        perr = math.atan2(vp.imag, vp.real)
        dx[ix['theta']] = self.kp_p * perr + x[ix['x_pll']]
        dx[ix['x_pll']] = self.ki_p * perr
        ip = i_own * rot
        vff = complex(x[ix['vff_re']], x[ix['vff_im']])
        p_dc = KP_DC * x[ix['w_dc']] + x[ix['x_dc']]
        id_ref = p_dc / max(abs(vff), 0.2)
        err = complex(id_ref, -x[ix['i_r']]) - ip
        dx[ix['xcc_re']], dx[ix['xcc_im']] = (self.ki_c * err).real, (self.ki_c * err).imag
        dvff = (v - vff) / TAU_FF
        dx[ix['vff_re']], dx[ix['vff_im']] = dvff.real, dvff.imag
        pc = (vc * i_own.conjugate()).real
        p_in = self.p_set if self.role == 'turbines' else 0.0
        dx[ix['w_dc']] = p_in - pc      # energy of the DC link [p.u. of rating x s], as the EMT test
        dx[ix['x_dc']] = KI_DC * x[ix['w_dc']]
        dx[ix['q_f']] = (s.imag - x[ix['q_f']]) / TAU_Q
        if self.q_mode == 'v':
            dx[ix['vm_f']] = (vm - x[ix['vm_f']]) / TAU_V
            dx[ix['i_r']] = self.k_v * (self.vset - x[ix['vm_f']] - self.slope * (x[ix['q_f']] - self.q0))
        else:
            dx[ix['i_r']] = self.k_q * (self.q_set - x[ix['q_f']])

    # ---------------------------------------------------------------- states at an operating point
    def init_states(self, x, i_own, v):
        ix = self.idx
        vc = v + self.zf * i_own
        s = v * i_own.conjugate()
        self.q0 = s.imag
        self.vset = abs(v)
        if self.kind == 'gfm':
            e_int = v + self.zf * i_own
            x[ix['delta']] = cmath.phase(e_int)
            x[ix['E']] = abs(e_int)
            x[ix['dw']] = 0.0
            x[ix['vf_re']], x[ix['vf_im']] = v.real, v.imag
            xcc = vc - v - 1j * self.zf.imag * i_own
            x[ix['xcc_re']], x[ix['xcc_im']] = xcc.real, xcc.imag
            iu = i_own
            x[ix['p_f']] = (v * iu.conjugate()).real + self.zf.real * abs(iu) ** 2
            x[ix['q_f']] = s.imag
            x[ix['vm_f']] = abs(v)
            x[ix['theta']] = cmath.phase(v)
            x[ix['x_pll']] = 0.0
            x[ix['dwp_f']] = 0.0
            if self.pod_gain > 0:
                x[ix['zw']] = x[ix['ypod']] = 0.0
            return
        th = cmath.phase(v)
        rot = cmath.rect(1.0, -th)
        ip = i_own * rot
        x[ix['theta']] = th
        x[ix['x_pll']] = 0.0
        x[ix['vff_re']], x[ix['vff_im']] = v.real, v.imag
        x[ix['w_dc']] = 0.0
        x[ix['x_dc']] = ip.real * abs(v)
        x[ix['i_r']] = -ip.imag
        xcc = (vc - v) * rot - 1j * self.zf.imag * ip
        x[ix['xcc_re']], x[ix['xcc_im']] = xcc.real, xcc.imag
        x[ix['q_f']] = s.imag
        if self.q_mode == 'v':
            x[ix['vm_f']] = abs(v)
        self.q_set = s.imag
        if self.role == 'turbines':
            # the turbine delivers what the converter sends to the grid in steady state
            self.p_set = (vc * i_own.conjugate()).real


# =========================================================================== network model
class Model:
    """Converters at the ports of an RL network fed from a grid source (system p.u. on S_BASE)."""

    def __init__(self, units, zb, zg, f0):
        self.units = list(units)
        self.m = len(self.units)
        self.f0 = f0
        self.w0 = 2 * math.pi * f0
        self.zb = np.asarray(zb, dtype=complex).reshape(self.m, self.m)
        self.a = np.array([S_BASE / u.s for u in self.units])
        self.rf = np.diag([u.zf.real * a for u, a in zip(self.units, self.a)])
        self.lf = np.diag([u.zf.imag * a / self.w0 for u, a in zip(self.units, self.a)])
        names, groups, owner = [], [], []
        n = 0
        self.i_idx = []
        for k, u in enumerate(self.units):
            self.i_idx.append((n, n + 1))
            sn = ['i_re', 'i_im'] + u.state_names()
            u.idx = {}
            for j, st in enumerate(sn):
                if j >= 2:
                    u.idx[st] = n + j
                names.append(st)
                groups.append(u.group(st))
                owner.append(k)
            n += len(sn)
        self.n = n
        self.names, self.groups, self.owner = names, groups, owner
        self.set_grid(zg)
        self.e = 1.0 + 0j

    def set_grid(self, zg):
        self.zg = complex(zg)
        z = self.zb + self.zg * np.ones((self.m, self.m))
        self.r = z.real
        self.l = z.imag / self.w0
        mm = self.l + self.lf
        self.minv = np.linalg.inv(mm)
        self.mm = mm
        self.rt = self.r + self.rf

    def currents(self, x):
        return np.array([complex(x[a], x[b]) for a, b in self.i_idx])

    def f(self, x, e=None):
        e = self.e if e is None else e
        i = self.currents(x)
        vc = np.array([u.vconv(x, i[k] * self.a[k]) for k, u in enumerate(self.units)])
        rhs = vc - e - self.rt @ i - 1j * self.w0 * (self.mm @ i)
        di = self.minv @ rhs
        v = e + self.r @ i + self.l @ (di + 1j * self.w0 * i)
        dx = np.zeros(self.n)
        for k, u in enumerate(self.units):
            a, b = self.i_idx[k]
            dx[a], dx[b] = di[k].real, di[k].imag
            u.deriv(x, dx, i[k] * self.a[k], v[k], vc[k])
        return dx

    def voltages(self, x, e=None):
        e = self.e if e is None else e
        i = self.currents(x)
        vc = np.array([u.vconv(x, i[k] * self.a[k]) for k, u in enumerate(self.units)])
        di = self.minv @ (vc - e - self.rt @ i - 1j * self.w0 * (self.mm @ i))
        return e + self.r @ i + self.l @ (di + 1j * self.w0 * i), i

    # ---------------------------------------------------------------- operating point
    def phasor_point(self, e=1.0):
        """Load flow of the ports behind the grid source e: the turbines at their power holding their
        terminals at v_hold with reactive power (within Q_LIMIT_PU, else at the limit); a STATCOM holds its
        bus at v_hold within Q_LIMIT_STATCOM_PU, or keeps q_target when it has no v_hold. Every converter
        takes its filter losses from the grid."""
        m = self.m
        e = complex(e)
        z = self.zb + self.zg * np.ones((m, m))
        y = np.linalg.inv(z)
        hold = [bool(u.v_hold) for u in self.units]
        q_fix = [None] * m

        def mismatch(xv):
            v = xv[:m] + 1j * xv[m:]
            i = y @ (v - e)
            s = v * np.conj(i)
            out = np.empty(2 * m)
            for k, u in enumerate(self.units):
                i_own = i[k] * self.a[k]
                s_own = s[k] * self.a[k]
                loss = u.zf.real * abs(i_own) ** 2
                out[k] = s_own.real - ((u.p_set - loss) if u.role == 'turbines' else -loss)
                if hold[k] and q_fix[k] is None:
                    out[m + k] = abs(v[k]) - u.v_hold
                else:
                    q_spec = q_fix[k] if q_fix[k] is not None else (0.0 if u.role == 'turbines' else u.q_target)
                    out[m + k] = s_own.imag - q_spec
            return out, v, i, s

        def q_limit(k):
            return Q_LIMIT_PU if self.units[k].role == 'turbines' else Q_LIMIT_STATCOM_PU

        def solve(xv):
            for _it in range(40):
                fx, v, i, s = mismatch(xv)
                if np.max(np.abs(fx)) < 1e-11:
                    return xv, v, i, s
                jac = np.empty((2 * m, 2 * m))
                for j in range(2 * m):
                    xp = xv.copy()
                    xp[j] += 1e-7
                    jac[:, j] = (mismatch(xp)[0] - fx) / 1e-7
                try:
                    xv = xv - np.linalg.solve(jac, fx)
                except np.linalg.LinAlgError:
                    return None
                vv = np.abs(xv[:m] + 1j * xv[m:])
                if not np.all(np.isfinite(xv)) or np.min(vv) < 0.4 or np.max(vv) > 2.0:
                    return None
            return None

        flat = np.concatenate([np.full(m, e.real), np.full(m, e.imag)])
        xv = flat
        for _round in range(2 * m + 2):
            sol = solve(xv)
            if sol is None:
                # a unit that holds its voltage may not have the reactive power for it: the one with the least
                # reactive power goes to its capacitive limit, and the load flow starts again
                cands = [k for k in range(m) if hold[k] and q_fix[k] is None]
                if not cands:
                    raise NoEquilibrium('no load flow solution for the plant at this output')
                k = min(cands, key=lambda kk: self.units[kk].s * q_limit(kk))
                q_fix[k] = q_limit(k)
                xv = flat
                continue
            xv, v, i, s = sol
            changed = False
            for k in range(m):
                if hold[k] and q_fix[k] is None:
                    q_own = (s[k] * self.a[k]).imag
                    if abs(q_own) > q_limit(k):
                        q_fix[k] = math.copysign(q_limit(k), q_own)
                        changed = True
            if not changed:
                break
        else:
            raise NoEquilibrium('no load flow solution for the plant at this output')
        if np.min(np.abs(v)) < 0.7:
            raise NoEquilibrium('the voltage collapses at this output (beyond the nose of the P-V curve)')
        return v, i, e

    def equilibrium(self, e=1.0, tol=1e-9):
        v, i, e = self.phasor_point(e)
        self.e = complex(e)
        x = np.zeros(self.n)
        for k, u in enumerate(self.units):
            a, b = self.i_idx[k]
            x[a], x[b] = i[k].real, i[k].imag
            u.init_states(x, i[k] * self.a[k], v[k])
        for _ in range(12):
            fx = self.f(x)
            if np.max(np.abs(fx)) < tol:
                return x
            jac = self.jacobian(x, central=False, f0=fx)
            try:
                step = np.linalg.solve(jac, fx)
            except np.linalg.LinAlgError as exc:
                raise NoEquilibrium('singular model at the operating point') from exc
            x = x - step
            if not np.all(np.isfinite(x)):
                raise NoEquilibrium('no operating point')
        if np.max(np.abs(self.f(x))) < 1e-6:
            return x
        raise NoEquilibrium('no operating point of the controls')

    def jacobian(self, x, central=True, f0=None):
        n = self.n
        jac = np.empty((n, n))
        if not central and f0 is None:
            f0 = self.f(x)
        for j in range(n):
            h = 1e-6 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            if central:
                xm = x.copy()
                xm[j] -= h
                jac[:, j] = (self.f(xp) - self.f(xm)) / (2 * h)
            else:
                jac[:, j] = (self.f(xp) - f0) / h
        return jac


# =========================================================================== modes
def modes(model, x):
    """Eigenvalues with frequency, damping and participation, least damped first."""
    jac = model.jacobian(x)
    lam, vec = np.linalg.eig(jac)
    try:
        left = np.linalg.inv(vec)
    except np.linalg.LinAlgError:
        left = np.linalg.pinv(vec)
    part = np.abs(vec * left.T)
    out = []
    for k, ev in enumerate(lam):
        if ev.imag < -1e-9:
            continue     # one of each complex pair
        f = abs(ev.imag) / (2 * math.pi)
        mag = abs(ev)
        zeta = -ev.real / mag if mag > 0 else 1.0
        p = part[:, k]
        tot = p.sum()
        p = p / tot if tot > 0 else p
        groups = {}
        for s, w in enumerate(p):
            key = (model.owner[s], model.groups[s])
            groups[key] = groups.get(key, 0.0) + float(w)
        top = sorted(groups.items(), key=lambda t: -t[1])[:3]
        out.append({
            'real': float(ev.real), 'imag': float(ev.imag), 'f_hz': f, 'zeta': zeta,
            'oscillatory': f >= F_OSC_HZ, 'stable': ev.real < 0,
            'participation': [{'unit': model.units[o].name, 'group': g, 'share': w} for (o, g), w in top if w >= 0.05],
        })
    out.sort(key=lambda md: (md['zeta'] if md['oscillatory'] else (1.0 if md['real'] < 0 else -1.0)))
    return out


def summary(model, x):
    ms = modes(model, x)
    unstable = [md for md in ms if md['real'] > 1e-7]
    osc = [md for md in ms if md['oscillatory'] and md['f_hz'] <= F_MAX_HZ]
    worst = min(osc, key=lambda md: md['zeta']) if osc else None
    return {
        'stable': not unstable,
        'min_zeta': worst['zeta'] if worst else None,
        'worst': worst,
        'unstable': unstable,
        'max_real': max(md['real'] for md in ms) if ms else None,
        'modes': ms,
    }


def assess(model, e=1.0):
    try:
        x = model.equilibrium(e)
    except NoEquilibrium as exc:
        return {'stable': False, 'equilibrium': False, 'why': str(exc), 'min_zeta': None, 'worst': None,
                'unstable': [], 'modes': [], 'max_real': None}
    out = summary(model, x)
    out['equilibrium'] = True
    out['x'] = x
    return out


# =========================================================================== time domain
def simulate(model, x0, t_end, dt=5e-5, e_of_t=None, record_every=10):
    """RK4 integration of the nonlinear model (for the check of the linearisation)."""
    x = np.array(x0, dtype=float)
    n_steps = int(round(t_end / dt))
    ts, xs = [0.0], [x.copy()]
    for k in range(n_steps):
        t = k * dt
        e1 = e_of_t(t) if e_of_t else None
        e2 = e_of_t(t + dt / 2) if e_of_t else None
        e3 = e_of_t(t + dt) if e_of_t else None
        k1 = model.f(x, e1)
        k2 = model.f(x + dt / 2 * k1, e2)
        k3 = model.f(x + dt / 2 * k2, e2)
        k4 = model.f(x + dt * k3, e3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(x)):
            break
        if (k + 1) % record_every == 0:
            ts.append((k + 1) * dt)
            xs.append(x.copy())
    return np.array(ts), np.array(xs)


# =========================================================================== report helpers
def _r(value, digits=3):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def least_damping_percent(sm):
    """Least damping ratio [%] of one assessment for the sweeps: the oscillatory modes up to F_MAX_HZ and every
    growing mode (a growing non-oscillatory mode counts as -100 %), so an unstable point never shows positive."""
    z = [md['zeta'] for md in sm.get('unstable') or []]
    if sm.get('min_zeta') is not None:
        z.append(sm['min_zeta'])
    return _r(100 * min(z), 2) if z else None


def mode_text(md):
    """The controls that take part in a mode, in words."""
    return '; '.join(f"{p['unit']}: {GROUP_TEXT.get(p['group'], p['group'])}" for p in md.get('participation') or [])


def mode_rows(sm, limit=8):
    """Unstable modes and oscillatory modes up to F_MAX_HZ, least damped first (for JSON)."""
    rows = []
    for md in sm.get('modes') or []:
        unstable = md['real'] > 1e-7
        if not (unstable or (md['oscillatory'] and md['f_hz'] <= F_MAX_HZ)):
            continue
        rows.append({'f_hz': _r(md['f_hz'], 2), 'zeta_percent': _r(100 * md['zeta'], 1), 'real': _r(md['real'], 2),
                     'stable': not unstable, 'text': mode_text(md)})
        if len(rows) >= limit:
            break
    return rows


def brief(sm):
    """Stability, least damped mode and the most unstable mode of one assessment (for JSON)."""
    w = sm.get('worst')
    out = {'stable': bool(sm.get('stable')), 'equilibrium': bool(sm.get('equilibrium', True)),
           'min_zeta_percent': _r(100 * sm['min_zeta'], 1) if sm.get('min_zeta') is not None else None,
           'worst': ({'f_hz': _r(w['f_hz'], 2), 'zeta_percent': _r(100 * w['zeta'], 1), 'text': mode_text(w)}
                     if w else None)}
    unstable = sm.get('unstable') or []
    if unstable:
        u = max(unstable, key=lambda md: md['real'])
        out['unstable_mode'] = {'f_hz': _r(u['f_hz'], 2), 'real': _r(u['real'], 2),
                                'zeta_percent': _r(100 * u['zeta'], 1), 'text': mode_text(u),
                                'above_range': u['f_hz'] > F_MAX_HZ}
    if sm.get('why'):
        out['why'] = sm['why']
    return out


# =========================================================================== the STATCOM of the EMT test
def _emt_source(c):
    """Grid source of the EMT test's operating point: bus at v0 and angle 0, the STATCOM at q0 taking its
    coupling losses from the grid (as the operating point of the EMT test)."""
    v0, q0 = c['v0'], c['q0']
    p0 = 0.0
    for _ in range(4):
        p0 = -c['rc'] * (p0 * p0 + q0 * q0) / (v0 * v0)
    i0 = complex(p0, -q0) / v0
    return v0 - complex(c['rg'], c['xg']) * i0


def statcom_case_model(c, kind):
    """The STATCOM of the Grid-Forming STATCOM EMT Test as a linear model: one converter behind the grid
    equivalent with the same controls and gains (``c`` is the EMT case, p.u. of the STATCOM rating)."""
    s = float(c['s_mva'])
    u = Unit('STATCOM', 'statcom', kind, s, complex(c['rc'], c['xc']), c['f0'], pll_hz=c['pll_hz'],
             cc_hz=c['cc_hz'], tv_s=c['tv_gfl'], slope=c['slope'], xg_design=c['xg'], h_s=c['h'],
             zeta=c.get('zeta', 0.7), tv_gfm=c['tv_gfm'], pod_gain=c.get('pod_gain', 0.0),
             pod_tw=c.get('pod_tw', 3.0), pod_tl=c.get('pod_tl', 0.05), v_hold=None, q_target=c['q0'])
    if kind == 'gfm':
        u.tune_gfm(c['v0'], c['q0'], c['xg'], c['rg'])
    model = Model([u], [[0.0]], complex(c['rg'], c['xg']) * S_BASE / s, c['f0'])
    return model, model.equilibrium(_emt_source(c))


def statcom_case_modes(c, kind):
    """Modes of the EMT test's STATCOM at its operating point (summary with every eigenvalue)."""
    model, x = statcom_case_model(c, kind)
    out = summary(model, x)
    out['equilibrium'] = True
    return out


def euler_step(modes_or_eigs, dt, keep=0.25, halvings=3):
    """Largest of dt, dt/2, dt/4, ... (at most ``halvings`` times) at which forward-Euler integration keeps
    at least ``keep`` of the damping of every stable mode: |1 + lambda dt| <= exp(keep Re(lambda) dt).

    The EMT test solves the RL network exactly but integrates the controls explicitly, so a lightly damped
    fast control mode (current control with voltage feedforward on a weak grid) loses damping with a large
    step and can turn unstable although the continuous system is stable. Returns (step, met)."""
    lams = []
    for ev in modes_or_eigs:
        lam = complex(ev['real'], ev['imag']) if isinstance(ev, dict) else complex(ev)
        if lam.real < 0:
            lams.append(lam)
    for k in range(halvings + 1):
        if all(abs(1 + lam * dt) <= math.exp(keep * lam.real * dt) for lam in lams):
            return dt, True
        if k < halvings:
            dt /= 2.0
    return dt, False


def step_limiting_mode(modes, dt, keep=0.25):
    """The stable mode that loses most damping with forward-Euler integration at dt (None if none loses
    more than allowed)."""
    worst, worst_ratio = None, 1.0
    for md in modes:
        lam = complex(md['real'], md['imag'])
        if lam.real >= 0:
            continue
        ratio = abs(1 + lam * dt) / math.exp(keep * lam.real * dt)
        if ratio > worst_ratio:
            worst, worst_ratio = md, ratio
    return worst


# =========================================================================== plant screening (weak grid study)
TURBINE_FILTER_PU = complex(0.003, 0.15)     # converter filter of the turbines [p.u. of their rating]
STATCOM_COUPLING_PU = complex(0.003, 0.15)   # STATCOM coupling when the diagram gives none
SCR_POINTS = 18
SCR_TUNE_MIN = 1.0       # the controls are tuned for the screening SCR, not for a weaker grid than this


def _statcom_list(statcom):
    """One STATCOM (dict), several (list) or none, as a list."""
    if statcom is None:
        return []
    return list(statcom) if isinstance(statcom, (list, tuple)) else [statcom]


def statcom_ports(statcom):
    """The STATCOMs as ports: those on the same bus share one, with their ratings added and their coupling
    impedances in parallel (p.u. of the summed rating). Two ports on one bus would make the port matrix
    singular; converters of one kind on one bus swing together, so the aggregate keeps the modes the network
    sees (the WECC rule for identical units on one bus)."""
    ports, at = [], {}
    for st in _statcom_list(statcom):
        if st['bus'] in at:
            ports[at[st['bus']]].append(st)
        else:
            at[st['bus']] = len(ports)
            ports.append([st])
    out = []
    for members in ports:
        if len(members) == 1:
            out.append(members[0])
            continue
        s = sum(float(m['s_mva']) for m in members)
        y = sum(float(m['s_mva']) / complex(m['zc']) for m in members if complex(m['zc']) != 0)
        names = [m['name'] for m in members]
        out.append(dict(members[0], name=', '.join(names[:-1]) + ' and ' + names[-1], s_mva=s,
                        zc=s / y if y else members[0]['zc'], members=len(members)))
    return out


def port_impedances(z, pos, base, poc, groups, statcom=None):
    """Impedances of the ports (system p.u.) split as Z = Zb + Zg 1 1': Zb behind the connection point and
    Zg = Z(poc, poc) the grid, which every port reaches through the connection point.

    A port of several turbines takes the rating-weighted impedances of their buses (w' Z w): for radial
    strings that is the WECC collector equivalent seen by those turbines together. ``statcom`` is one
    STATCOM or a list of them; each is a port of its own after the turbine ports (merge the STATCOMs that
    share a bus first, see ``statcom_ports``)."""
    k = S_BASE / base
    n = z.shape[0]
    rows = []
    for g in groups:
        w = np.zeros(n)
        tot = sum(wt for _b, wt in g['members']) or 1.0
        for b, wt in g['members']:
            w[pos[b]] += wt / tot
        rows.append(w)
    for st in _statcom_list(statcom):
        w = np.zeros(n)
        w[pos[st['bus']]] = 1.0
        rows.append(w)
    wm = np.array(rows)
    ip = pos[poc]
    zp = (wm @ z @ wm.T) * k
    zpo = (wm @ z[:, ip]) * k
    zop = (z[ip, :] @ wm.T) * k
    zoo = complex(z[ip, ip]) * k
    zb = zp - zpo[:, None] - zop[None, :] + zoo
    return zb, zoo


class PlantScreening:
    """TB 928 small-signal screening of a plant: the plant alone, with a grid-following STATCOM and with a
    grid-forming STATCOM, over the strength of the grid at the connection point.

    groups: [{'name', 'members': [(bus, rating)], 's_mva', 'p_mw'}] one per MV collector bus.
    statcom: {'name', 'bus', 's_mva', 'zc'}, a list of them (several STATCOMs, all grid following or all grid
    forming together) or None. A STATCOM rating given to the rating sweep is the total, split by rating.
    The grid keeps its X/R and is scaled from the SCR of the case (scr_case) to the swept SCR.
    """

    def __init__(self, z, pos, base, poc, scr_case, groups, statcom, f0, q_mode='q', pll_hz=15.0, cc_hz=200.0,
                 h_gfm=2.0, target_zeta=0.05, scr_check=None):
        self.f0 = f0
        self.groups = list(groups)
        self.statcoms = _statcom_list(statcom)          # as given: the count, the labels and the total
        self.statcom = self.statcoms[0] if self.statcoms else None
        self.statcom_mva = sum(float(st['s_mva']) for st in self.statcoms)
        self.ports = statcom_ports(self.statcoms)        # one per bus: what the model is built from
        self.q_mode = q_mode
        self.pll_hz, self.cc_hz, self.h_gfm = pll_hz, cc_hz, h_gfm
        self.target = target_zeta
        self.zb_all, self.zg_case = port_impedances(z, pos, base, poc, self.groups, self.ports)
        self.scr_case = float(scr_case)
        self.scr_check = float(scr_check) if scr_check else self.scr_case
        self.scr_tune = max(self.scr_check, SCR_TUNE_MIN)   # the controls are tuned for this grid
        self.ng = len(self.groups)
        self.p_mw = sum(g['p_mw'] for g in self.groups)
        self._cache = {}

    def zg(self, scr):
        return self.zg_case * self.scr_case / scr

    def _thevenin(self, k, scr, s_mva):
        """Network and grid seen from port k alone, p.u. of s_mva (for the tuning of the controls)."""
        return (self.zb_all[k, k] + self.zg(scr)) * s_mva / S_BASE

    def units(self, config, statcom_mva=None):
        out = []
        for k, g in enumerate(self.groups):
            zt = self._thevenin(k, self.scr_tune, g['s_mva'])
            out.append(Unit(g['name'], 'turbines', 'gfl', g['s_mva'], TURBINE_FILTER_PU, self.f0, p_mw=g['p_mw'],
                            q_mode=self.q_mode, pll_hz=self.pll_hz, cc_hz=self.cc_hz, xg_design=zt.imag,
                            v_hold=1.0))
        if config in ('gfl', 'gfm') and self.statcoms:
            if len(self.ports) == 1:
                sizes = [float(statcom_mva or self.ports[0]['s_mva'])]
            else:
                sizes = [float(st['s_mva']) * (float(statcom_mva) / self.statcom_mva if statcom_mva else 1.0)
                         for st in self.ports]
            for j, (st, s) in enumerate(zip(self.ports, sizes)):
                zt = self._thevenin(self.ng + j, self.scr_tune, s)
                u = Unit(st['name'], 'statcom', config, s, st['zc'], self.f0, pll_hz=15.0,
                         cc_hz=200.0, xg_design=zt.imag, h_s=self.h_gfm, v_hold=1.0, q_target=0.0)
                if config == 'gfm':
                    u.tune_gfm(1.0, 0.0, zt.imag, max(zt.real, 0.0))
                out.append(u)
        return out

    def model(self, config, scr, statcom_mva=None):
        units = self.units(config, statcom_mva)
        m = len(units)
        return Model(units, self.zb_all[:m, :m], self.zg(scr), self.f0)

    def assess(self, config, scr, statcom_mva=None):
        key = (config, round(float(scr), 6), None if statcom_mva is None else round(float(statcom_mva), 6))
        if key not in self._cache:
            sm = assess(self.model(config, scr, statcom_mva))
            sm.pop('x', None)
            self._cache[key] = sm
        return self._cache[key]

    # ---------------------------------------------------------------- tests on one assessment
    @staticmethod
    def stable(sm):
        return bool(sm.get('stable'))

    def damped(self, sm):
        return bool(sm.get('stable')) and (sm.get('min_zeta') is None or sm['min_zeta'] >= self.target)

    # ---------------------------------------------------------------- SCR sweep
    def sweep_points(self):
        hi = max(3.0 * self.scr_case, 6.0)
        pts = [float(v) for v in np.geomspace(SCR_SWEEP_MIN, hi, SCR_POINTS)] + [self.scr_case, self.scr_check]
        return sorted(set(round(v, 4) for v in pts))

    def _edge(self, config, lo, hi, ok_at_hi, test, iters=6):
        """SCR between lo and hi where the test changes (bisection on a log scale), on the side where it holds."""
        for _ in range(iters):
            mid = math.sqrt(lo * hi)
            if test(self.assess(config, mid)) == ok_at_hi:
                hi = mid
            else:
                lo = mid
        return hi if ok_at_hi else lo

    def _limits(self, config, grid, flags, test):
        """Edges of the SCR range where the test holds around the screening SCR, or the SCR it needs."""
        ic = grid.index(round(self.scr_check, 4))
        if flags[ic]:
            j = ic
            while j > 0 and flags[j - 1]:
                j -= 1
            low = self._edge(config, grid[j - 1], grid[j], True, test) if j > 0 else None
            j2 = ic
            while j2 < len(grid) - 1 and flags[j2 + 1]:
                j2 += 1
            high = self._edge(config, grid[j2], grid[j2 + 1], False, test) if j2 < len(grid) - 1 else None
            return {'holds': True, 'scr_low': _r(low, 3), 'below_sweep': j == 0, 'scr_high': _r(high, 3)}
        j = ic
        while j < len(grid) - 1 and not flags[j]:
            j += 1
        needed = self._edge(config, grid[j - 1], grid[j], True, test) if flags[j] and j > ic else None
        return {'holds': False, 'scr_needed': _r(needed, 3)}

    def run(self):
        grid = self.sweep_points()
        configs = [('none', 'Plant alone')]
        if len(self.statcoms) > 1:
            configs += [('gfl', 'Grid-following STATCOMs'), ('gfm', 'Grid-forming STATCOMs')]
        elif self.statcom is not None:
            configs += [('gfl', 'Grid-following STATCOM'), ('gfm', 'Grid-forming STATCOM')]
        out = {'scr': [_r(v, 3) for v in grid], 'scr_case': _r(self.scr_case, 3), 'scr_check': _r(self.scr_check, 3),
               'target_zeta_percent': _r(100 * self.target, 1), 'configs': []}
        for key, label in configs:
            sweep = [self.assess(key, s) for s in grid]
            at = self.assess(key, self.scr_check)
            st_flags = [self.stable(sm) for sm in sweep]
            dm_flags = [self.damped(sm) for sm in sweep]
            out['configs'].append({
                'key': key, 'label': label, 'at_check': brief(at), 'modes': mode_rows(at),
                'stable': st_flags,
                'equilibrium': [bool(sm.get('equilibrium', True)) for sm in sweep],
                'min_zeta_percent': [least_damping_percent(sm) for sm in sweep],
                'stability': self._limits(key, grid, st_flags, self.stable),
                'damping': self._limits(key, grid, dm_flags, self.damped),
            })
        out['gfm_rating'] = self.rating_sweep() if self.statcoms else None
        return out

    # ---------------------------------------------------------------- grid-forming STATCOM rating
    def rating_sweep(self, points=12):
        """Smallest grid-forming STATCOM (at the STATCOM bus, H on its own rating) that keeps the plant stable
        and that reaches the damping target at the screening SCR. With several STATCOMs the rating is their
        total, split by their ratings in the diagram."""
        p = max(self.p_mw, 1.0)
        ratings = sorted(set([round(float(v), 2) for v in np.geomspace(0.02 * p, p, points)] +
                             [round(float(self.statcom_mva), 2)]))
        res = [self.assess('gfm', self.scr_check, r) for r in ratings]

        def smallest(test):
            flags = [test(sm) for sm in res]
            k = len(flags)
            while k > 0 and flags[k - 1]:
                k -= 1
            if k == len(flags):
                return None, False
            if k == 0:
                return ratings[0], True
            lo, hi = ratings[k - 1], ratings[k]
            for _ in range(6):
                mid = math.sqrt(lo * hi)
                if test(self.assess('gfm', self.scr_check, mid)):
                    hi = mid
                else:
                    lo = mid
            return hi, False

        st_from, st_low = smallest(self.stable)
        dm_from, dm_low = smallest(self.damped)
        return {'scr': _r(self.scr_check, 3), 'h_s': _r(self.h_gfm, 2), 'ratings_mva': [_r(v, 2) for v in ratings],
                'stable': [self.stable(sm) for sm in res],
                'min_zeta_percent': [least_damping_percent(sm) for sm in res],
                'stable_from_mva': _r(st_from, 1), 'stable_below_sweep': st_low,
                'target_from_mva': _r(dm_from, 1), 'target_below_sweep': dm_low,
                'diagram_mva': _r(self.statcom_mva, 1), 'plant_mw': _r(self.p_mw, 1),
                'statcoms': len(self.statcoms)}
