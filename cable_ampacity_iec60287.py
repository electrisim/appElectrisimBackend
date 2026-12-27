"""Steady-state current rating of power cables per IEC 60287 (100 % load factor), following the
interpretation and guidance points of CIGRE Technical Brochure 880 (2022), "Power cable rating
examples for calculation tool verification".

Covered (IEC 60287-1-1 / 60287-2-1 clause numbers in brackets):
  * conductor AC resistance, skin and proximity effect, sector shaped conductors, the 1.5 factor for
    armoured or pipe-type cables (2.1)
  * dielectric losses for circular and belted (sector) insulation (2.2)
  * sheath / screen losses: circulating current losses for trefoil, flat (untransposed / transposed),
    both-ends bonding, single-point bonding, balanced and unbalanced cross bonding (2.3.1 - 2.3.6.2),
    eddy current losses with the TB 880 F factor (2.3.6.1, GP31), wire screens, foils, laminated
    and corrugated sheaths (GP30), combined screens (copper wires in parallel with a foil / lead sheath),
    three-core SL cables with the core lay-up factor (GP23 / GP44), belted cables with a common sheath
    and steel tape armour (2.3.8 / 2.3.9), pipe-type cables (2.3.5, 2.4.3)
  * armour losses: three-core cables with steel wire armour (2.4.2.3), steel tape armour (2.4.2.4),
    single-core cables with magnetic wire armour where sheath and armour are bonded together
    (2.4.2.1 / 2.4.2.2 method of TB 880 case 6), non-magnetic armour
  * thermal resistances of concentric layers (4.1), SL cable fillers with the geometric factor G (4.1.3.2),
    belted cables (4.1.2.2), the 1.07 / 1.6 factors for wire screens and touching trefoil (4.2.4.3)
  * external thermal resistance: isolated buried cable (exact or 2u form), touching trefoil (4.2.4.3.2),
    groups of cables by superposition with unequal losses (4.2.3.3), ducts and pipes (4.2.7.2) including
    duct banks / backfill (4.2.7.3, 4.2.7.4), cables in free air with solar radiation (4.2.1.1),
    unfilled troughs (4.2.6), daily load factor of the Neher-McGrath method (TB 880 case 3)
  * HVDC cables with the temperature drop limit across the insulation (TB 880 case 7)

The solver works on a general radial thermal network: the cable is an ordered list of thermal layers and
metallic (loss generating) layers from the conductor outwards. For a given current the losses and all
temperatures (conductor, every metallic layer, cable surface, duct medium, air) are iterated to a fixed
point; the rating is the current at which the hottest conductor reaches its maximum temperature
(guidance point 5: temperature and current converged far below 0.001 K / 0.001 A). At the fixed point
the result is identical to the closed-form IEC 60287-1-1 equation (1.4.1.1) with all temperature
dependent quantities iterated, which is also reported as a cross check.

Units of the JSON input: lengths in mm, resistances in ohm/m, resistivities in ohm.m, thermal
resistivities in K.m/W, temperatures in degC, voltage in kV (phase to phase).
"""
from __future__ import annotations

import copy
import json
import math

PI = math.pi

# IEC 60287-1-1 Table 1: electrical resistivity at 20 degC (ohm.m) and temperature coefficient (1/K)
MATERIALS = {
    'copper': (1.7241e-8, 3.93e-3),
    'aluminium': (2.84e-8, 4.03e-3),
    'aluminium_conductor': (2.8264e-8, 4.03e-3),
    'lead': (21.4e-8, 4.0e-3),
    'steel': (13.8e-8, 4.5e-3),
    'bronze': (3.5e-8, 3.0e-3),
    'stainless_steel': (70e-8, 0.0),
}

# IEC 60287-2-1 Table 2 (free air): Z, E, g for the arrangements used in TB 880
AIR_CONSTANTS = {
    'single': (0.21, 3.94, 0.60),
    'trefoil_touching': (0.96, 1.25, 0.20),
    'flat_touching': (0.62, 1.95, 0.25),
}


class AmpacityError(ValueError):
    """Invalid input or a calculation that cannot be carried out."""


# ----------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------

def _num(d, key, default=None, required=False, positive=False):
    v = d.get(key, default) if isinstance(d, dict) else default
    if v is None or v == '':
        if required:
            raise AmpacityError(f"Missing value '{key}'")
        return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise AmpacityError(f"Value '{key}' must be a number (got {v!r})")
    if not math.isfinite(v):
        raise AmpacityError(f"Value '{key}' must be finite")
    if positive and v <= 0:
        raise AmpacityError(f"Value '{key}' must be positive (got {v})")
    return v


def _bool(v, default=False):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    return str(v).strip().lower() in ('1', 'true', 'yes', 'on')


def _material(spec, default):
    """rho20, alpha for a metallic part from 'material' or explicit 'rho20' / 'alpha'."""
    name = str(spec.get('material', default) or default).lower().replace(' ', '_').replace('-', '_')
    if name == 'aluminum':
        name = 'aluminium'
    base = MATERIALS.get(name, MATERIALS.get(default))
    rho = _num(spec, 'rho20', base[0])
    alpha = _num(spec, 'alpha', base[1])
    return rho, alpha


def ys_skin(xs2):
    """Skin effect factor ys from xs^2 (IEC 60287-1-1 2.1.2)."""
    xs = math.sqrt(max(xs2, 0.0))
    if xs <= 2.8:
        return xs ** 4 / (192.0 + 0.8 * xs ** 4)
    if xs <= 3.8:
        return -0.136 - 0.0177 * xs + 0.0563 * xs ** 2
    return 0.354 * xs - 0.733


def yp_proximity(xp2, dc, s):
    """Proximity effect factor yp (IEC 60287-1-1 2.1.4.1), dc and s in the same unit."""
    xp4 = xp2 * xp2
    fx = xp4 / (192.0 + 0.8 * xp4)
    r = (dc / s) ** 2
    return fx * r * (0.312 * r + 1.18 / (fx + 0.27))


def f_factor(M, N):
    """TB 880 GP31 / IEC 60287-1-1 2.3.6.1 factor F applied to eddy losses of solidly bonded sheaths."""
    return (4 * M * M * N * N + (M + N) ** 2) / (4 * (M * M + 1) * (N * N + 1))


def eddy_lambda0_deltas(m, d, s, position):
    """lambda0, Delta1, Delta2 of IEC 60287-1-1 2.3.6.1 (d and s in the same unit)."""
    r = d / (2.0 * s)
    mm = m * m / (1.0 + m * m)
    if position in ('trefoil', 'single'):
        lam0 = 3.0 * mm * r * r
        d1 = (1.14 * m ** 2.45 + 0.33) * r ** (0.92 * m + 1.66)
        d2 = 0.0
    elif position == 'middle':
        lam0 = 6.0 * mm * r * r
        d1 = 0.86 * m ** 3.08 * r ** (1.4 * m + 0.7)
        d2 = 0.0
    elif position == 'outer_leading':
        lam0 = 1.5 * mm * r * r
        d1 = 4.7 * m ** 0.7 * r ** (0.16 * m + 2.0)
        d2 = 21.0 * m ** 3.3 * r ** (1.47 * m + 5.06)
    elif position == 'outer_lagging':
        lam0 = 1.5 * mm * r * r
        d1 = -0.74 * (m + 2.0) * m ** 0.5 / (2.0 + (m - 0.3) ** 2) * r ** (m + 1.0)
        d2 = 0.92 * m ** 3.7 * r ** (m + 2.0)
    else:  # transposed flat: IEC uses the formulae of the outer cables averaged; use middle as safe value
        lam0 = 6.0 * mm * r * r
        d1 = 0.86 * m ** 3.08 * r ** (1.4 * m + 0.7)
        d2 = 0.0
    return lam0, d1, d2


def geometric_factor_G_sl(X):
    """Geometric factor G for the fillers of SL / three-core cables (IEC 60287-2-1 4.1.3.2, TB GP45)."""
    if X <= 0.03:
        return 2 * PI * (0.00022619 + 2.11429 * X - 20.4762 * X * X)
    if X <= 0.15:
        return 2 * PI * (0.0142108 + 1.17533 * X - 4.49737 * X * X + 10.6352 * X ** 3)
    raise AmpacityError(f'Geometric factor G: X = {X:.4f} is outside the range of IEC 60287-2-1 (X <= 0.15)')


def duct_bank_rb(x, y):
    """Equivalent radius of a rectangular duct bank / backfill (IEC 60287-2-1 4.2.7.3), x < y, same unit."""
    a, b = min(x, y), max(x, y)
    ln_rb = 0.5 * (a / b) * (4.0 / PI - a / b) * math.log(1.0 + (b * b) / (a * a)) + math.log(a / 2.0)
    return math.exp(ln_rb)


def armour_k_ac(t_mm):
    """Ratio AC/DC resistance of steel armour wires: 1.2 at 2 mm, 1.4 at 5 mm, linear (TB 880 GP34)."""
    return (t_mm + 16.0) / 15.0


def round_rating(I):
    """TB 880 guidance point 2: round down to 1 A below 200 A, 5 A up to 500 A, 10 A above."""
    if I < 200:
        step = 1
    elif I < 500:
        step = 5
    else:
        step = 10
    return math.floor(I / step + 1e-9) * step


# ----------------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------------

class _Model:
    """Cable construction, installation and options parsed from the study dictionary."""

    def __init__(self, study):
        if not isinstance(study, dict):
            raise AmpacityError('Study must be an object')
        self.study = study
        opt = study.get('options') or {}
        self.opt = opt
        self.dc = _bool(study.get('dc'), False)
        self.freq = _num(study, 'frequency_hz', 50.0, positive=True)
        self.omega = 2 * PI * self.freq
        u_kv = _num(study, 'voltage_kv', None)
        u0_kv = _num(study, 'u0_kv', None)
        if u0_kv is None:
            u0_kv = (u_kv / math.sqrt(3.0)) if u_kv is not None else 0.0
        self.U0 = u0_kv * 1000.0
        self.theta_max = _num(study, 'theta_max', 90.0)
        self.theta_amb = _num(study.get('installation') or {}, 'theta_ambient', None)
        if self.theta_amb is None:
            self.theta_amb = _num(study, 'theta_ambient', 20.0)
        self.dtheta_ins_max = _num(study, 'delta_theta_ins_max', None)
        self.include_eddy = _bool(opt.get('include_eddy'), True)
        self.apply_F = _bool(opt.get('apply_F'), True)
        self.F_basis = str(opt.get('F_basis', 'group'))
        self._parse_cable(study.get('cable') or {})
        self._parse_installation(study.get('installation') or {})

    # ------------------------------------------------------------------ cable
    def _parse_cable(self, cab):
        self.n = int(_num(cab, 'cores', 1))
        if self.n not in (1, 3):
            raise AmpacityError('cable.cores must be 1 or 3')
        c = cab.get('conductor') or {}
        self.cond_mat = str(c.get('material', 'copper')).lower()
        mat_key = 'aluminium_conductor' if self.cond_mat.startswith('alu') else 'copper'
        rho_c, alpha_c = MATERIALS[mat_key]
        self.alpha20 = _num(c, 'alpha20', alpha_c)
        self.dc_mm = _num(c, 'd_mm', None, required=True, positive=True)
        R0 = _num(c, 'R0', None)
        if R0 is None:
            area = _num(c, 'area_mm2', None, required=True, positive=True)
            R0 = rho_c / (area * 1e-6)
        self.R0 = R0
        self.ks = _num(c, 'ks', 1.0)
        self.kp = _num(c, 'kp', 1.0)
        self.shape = str(c.get('shape', 'round')).lower()
        self.dx_mm = _num(c, 'dx_mm', self.dc_mm)          # equivalent circular diameter of sector conductor
        self.t_between_mm = _num(c, 't_between_mm', None)   # insulation between sector conductors
        self.s_prox_core_mm = _num(c, 's_mm', None)         # axial spacing inside a three-core cable
        self.factor_15 = c.get('ys_yp_factor')              # None -> automatic
        lay = cab.get('layup') or None
        self.f_layup = 1.0
        self.layup_on_R = False
        if lay and self.n == 3:
            L_lay = _num(lay, 'lay_length_mm', None)
            Dcore = _num(lay, 'core_diameter_mm', None)
            if L_lay and Dcore:
                self.f_layup = math.sqrt(1.0 + (PI * 1.29 * Dcore / L_lay) ** 2)
            self.f_layup = _num(lay, 'factor', self.f_layup)
            self.layup_on_R = _bool(lay.get('apply_to_resistance'), False)
        # dielectric
        de = cab.get('dielectric') or {}
        self.eps = _num(de, 'eps', 2.5)
        self.tan_delta = _num(de, 'tan_delta', 0.001)
        self.diel_formula = str(de.get('formula', 'circular'))
        self.Di_mm = _num(de, 'Di_mm', None)
        self.dcs_mm = _num(de, 'dc_screen_mm', self.dc_mm)
        self.belted = de if self.diel_formula == 'belted_sector' else None
        self.C_override = _num(de, 'C', None)
        self.t1_factor = _num(cab, 't1_factor', 1.0)
        self.t3_factor = _num(cab, 't3_factor', 1.0)
        self._parse_layers(cab.get('layers') or [])

    def _parse_layers(self, layers):
        if not layers:
            raise AmpacityError('cable.layers is empty')
        els = []
        cur = self.dc_mm
        per_core = True
        idx_layers = list(layers)
        for i, L in enumerate(idx_layers):
            t = str(L.get('type', 'thermal')).lower()
            name = L.get('name') or t
            if t == 'core_assembly':
                per_core = False
                d_ass = _num(L, 'd_out', None)
                if d_ass:
                    cur = d_ass
                continue
            if t in ('thermal', 'layer'):
                d_in = _num(L, 'd_in', cur, positive=True)
                d_out = _num(L, 'd_out', None, required=True, positive=True)
                # GP30: the last layer below a corrugated sheath ends at the mean internal diameter
                nxt = idx_layers[i + 1] if i + 1 < len(idx_layers) else None
                if nxt and str(nxt.get('type', '')).lower() == 'corrugated_sheath' and _bool(L.get('auto_corrugation', True), True):
                    dit = _num(nxt, 'Dit', None, required=True)
                    doc = _num(nxt, 'Doc', None, required=True)
                    ts = _num(nxt, 't', None, required=True)
                    d_out = (dit + doc) / 2.0 - ts
                if d_out < d_in - 1e-9:
                    raise AmpacityError(f"Layer '{name}': outer diameter {d_out} mm is smaller than inner {d_in} mm")
                T = _num(L, 'T', None)
                rho = _num(L, 'rho', None)
                if T is None:
                    if rho is None:
                        raise AmpacityError(f"Layer '{name}': give 'rho' (K.m/W) or 'T'")
                    T = rho / (2 * PI) * math.log(d_out / d_in)
                els.append({'kind': 'thermal', 'name': name, 'T': T, 'per_core': per_core,
                            'insulation': _bool(L.get('insulation'), False), 'd_in': d_in, 'd_out': d_out})
                cur = d_out
            elif t == 'sl_filler':
                rho = _num(L, 'rho', 6.0)
                Darm = _num(L, 'D_under_armour', None, required=True)
                Dass = _num(L, 'D_assembly', None, required=True)
                Dcore = _num(L, 'D_core', cur)
                X = (Darm - Dass) / 2.0 / Dcore
                G = geometric_factor_G_sl(X)
                T = rho / (6 * PI) * G
                els.append({'kind': 'thermal', 'name': name, 'T': T, 'per_core': False, 'insulation': False,
                            'd_in': Dass, 'd_out': Darm, 'G': G, 'X': X})
                cur = Darm
            elif t == 'belted_insulation':
                rho = _num(L, 'rho', 6.0)
                dx = _num(L, 'dx', self.dx_mm)
                t1 = _num(L, 't_between', None, required=True)
                da = _num(L, 'da', None, required=True)
                r1 = _num(L, 'r1', None, required=True)
                F2 = 1.0 + 3.0 * t1 / (2 * PI * (dx + t1) - t1)
                G = 3.0 * F2 * math.log(da / (2.0 * r1))
                T = rho / (2 * PI) * G
                els.append({'kind': 'thermal', 'name': name, 'T': T, 'per_core': True, 'insulation': True,
                            'd_in': cur, 'd_out': da, 'G': G})
                cur = da
            elif t == 'pipe_space':
                U = _num(L, 'U', None, required=True)
                V = _num(L, 'V', 0.0)
                Y = _num(L, 'Y', 0.0)
                De = _num(L, 'De_mm', None, required=True)
                d_out = _num(L, 'd_out', cur)
                els.append({'kind': 'thermal', 'name': name, 'T': None, 'uvy': (U, V, Y, De), 'per_core': per_core,
                            'insulation': False, 'd_in': cur, 'd_out': d_out})
                cur = d_out
            else:
                el = self._parse_metal(t, L, cur, per_core)
                els.append(el)
                cur = el['d_thermal_out']
        self.elements = els
        self.De_mm = cur
        metal_idx = [k for k, e in enumerate(els) if e['kind'] == 'metal']
        self.metal_idx = metal_idx
        first_m = metal_idx[0] if metal_idx else len(els)
        last_m = metal_idx[-1] if metal_idx else len(els)
        for k, e in enumerate(els):
            if e['kind'] != 'thermal':
                continue
            region = 1 if k < first_m else (3 if k > last_m else 2)
            e['region'] = region
            e['wd_half'] = k < first_m
            fac = 1.0
            if region == 1:
                fac *= self.t1_factor
            if region == 3:
                fac *= self.t3_factor
            if self.n == 3 and e['per_core'] and self.f_layup != 1.0 and 'G' not in e:
                fac /= self.f_layup  # GP44: thermal resistances per metre of core -> per metre of cable
            e['fac'] = fac
        self.armour_magnetic = any(e['kind'] == 'metal' and e['role'] == 'armour' and e.get('magnetic')
                                   for e in els)
        self.has_pipe = any(e['kind'] == 'metal' and e['role'] == 'pipe' for e in els)
        # single-core non magnetic armour works electrically in parallel with the sheath (IEC 2.4.1)
        if self.n == 1:
            for e in els:
                if e['kind'] == 'metal' and e['role'] == 'armour' and not e.get('magnetic'):
                    e['role'] = 'sheath'
        sheaths = [e for e in els if e['kind'] == 'metal' and e['role'] == 'sheath']
        self.sheath_common = bool(sheaths) and not sheaths[0]['per_core'] and self.n == 3
        if self.diel_formula != 'belted_sector' and self.Di_mm is None:
            ins = [e for e in els if e['kind'] == 'thermal' and e['insulation']]
            if ins:
                self.Di_mm = ins[-1]['d_out']
        # wire screen coverage (IEC 60287-2-1 4.2.4.3.3)
        self.wire_cover = None
        wires = [e for e in sheaths if e['type'] == 'wire_screen']
        tubes = [e for e in sheaths if e['type'] in ('tube', 'corrugated', 'foil')]
        if wires and not tubes:
            self.wire_cover = max(e.get('coverage', 0.0) for e in wires)

    def _parse_metal(self, t, L, cur, per_core):
        name = L.get('name') or t
        el = {'kind': 'metal', 'name': name, 'type': t, 'per_core': per_core, 'group': L.get('group', 'sheath'),
              'eddy': False}
        f_core = self.f_layup if (self.n == 3 and per_core) else 1.0
        if t in ('tube_sheath', 'sheath', 'tube', 'foil'):
            rho, alpha = _material(L, 'aluminium' if t != 'tube_sheath' else 'lead')
            ts = _num(L, 't', None, required=True, positive=True)
            Ds = _num(L, 'd_out', None, required=True, positive=True)
            area = PI * ts * (Ds - ts) * _num(L, 'overlap_factor', 1.0)
            el.update(type='foil' if t == 'foil' else 'tube', role='sheath', rho20=rho, alpha=alpha,
                      Rs0=rho / (area * 1e-6) * f_core, ts=ts, Ds_gs=Ds, d_mean=_num(L, 'd_mean_mm', Ds - ts),
                      d_thermal_out=Ds, eddy=True)
        elif t == 'corrugated_sheath':
            rho, alpha = _material(L, 'aluminium')
            ts = _num(L, 't', None, required=True, positive=True)
            Dit = _num(L, 'Dit', None, required=True)
            Doc = _num(L, 'Doc', None, required=True)
            H = _num(L, 'wave_height', None)
            Lp = _num(L, 'pitch', None)
            Fcor = _num(L, 'Fcor', None)
            if Fcor is None:
                if H and Lp:
                    a = 0.25 * Lp * Lp + H * H
                    Fcor = a / (Lp * H) * math.asin(Lp * H / a)
                else:
                    Fcor = 1.0
            area = PI * (Dit + Doc) / 2.0 * ts
            Dsm = (Dit + Doc) / 2.0 + ts
            el.update(type='corrugated', role='sheath', rho20=rho, alpha=alpha, Rs0=rho / (area * 1e-6) * Fcor * f_core,
                      ts=ts, Ds_gs=Dsm, d_mean=_num(L, 'd_mean_mm', (Dit + Doc) / 2.0), d_thermal_out=Dsm,
                      eddy=True, Fcor=Fcor)
        elif t == 'wire_screen':
            rho, alpha = _material(L, 'copper')
            nw = _num(L, 'n', None, required=True, positive=True)
            dw = _num(L, 'd_wire', None, required=True, positive=True)
            D_out = _num(L, 'd_out', cur + 2 * dw)
            Dm = D_out - dw
            lay = _num(L, 'lay_length', None)
            LF = _num(L, 'lay_factor', math.sqrt(1.0 + (PI * Dm / lay) ** 2) if lay else 1.0)
            area = nw * PI * dw * dw / 4.0
            cover = nw * dw * LF / (PI * Dm)
            el.update(role='sheath', rho20=rho, alpha=alpha, Rs0=rho / (area * 1e-6) * LF * f_core,
                      d_mean=_num(L, 'd_mean_mm', Dm), d_thermal_out=D_out, coverage=cover, lay_factor=LF)
        elif t == 'helical':  # tapes or skid wires laid with a long lay, no eddy losses (TB GP42 / GP43)
            rho, alpha = _material(L, 'stainless_steel')
            nn = _num(L, 'n', 1.0)
            area = _num(L, 'area_mm2', None)
            if area is None:
                if L.get('shape') == 'D':
                    area = PI / 2.0 * _num(L, 'height', None, required=True) * _num(L, 'width', None, required=True) / 2.0
                else:
                    area = _num(L, 'thickness', None, required=True) * _num(L, 'width', None, required=True)
            lay = _num(L, 'lay_length', None)
            Dlay = _num(L, 'D_lay', None)
            LF = math.sqrt(1.0 + (PI * Dlay / lay) ** 2) if (lay and Dlay) else 1.0
            D_out = _num(L, 'd_out', cur)
            el.update(role='sheath', rho20=rho, alpha=alpha, Rs0=rho / (area * 1e-6) * LF / nn * f_core,
                      d_mean=_num(L, 'd_mean_mm', D_out), d_thermal_out=D_out, lay_factor=LF)
        elif t in ('armour_wires', 'armour'):
            rho, alpha = _material(L, 'steel')
            nw = _num(L, 'n', None, required=True, positive=True)
            shape = str(L.get('wire_shape', 'round'))
            if shape == 'flat':
                tw = _num(L, 'thickness', None, required=True)
                ww = _num(L, 'width', None, required=True)
                area = nw * tw * ww
                t_k = tw
                df = math.sqrt(4.0 * tw * ww / PI)
                radial = tw
            else:
                dw = _num(L, 'd_wire', None, required=True)
                area = nw * PI * dw * dw / 4.0
                t_k = dw
                df = dw
                radial = dw
            D_out = _num(L, 'd_out', cur + 2 * radial)
            dA = _num(L, 'dA_mm', D_out - radial)
            lay = _num(L, 'lay_length', None)
            lf_in = _num(L, 'lay_factor', None)
            if lf_in is not None:
                LF = lf_in
                lay = PI * dA / math.sqrt(LF * LF - 1.0) if LF > 1 else None
            else:
                LF = math.sqrt(1.0 + (PI * dA / lay) ** 2) if lay else 1.0
            magnetic = _bool(L.get('magnetic'), rho > 5e-8 and alpha > 1e-3)
            k_ac = _num(L, 'k_ac', armour_k_ac(t_k) if magnetic else 1.0)
            el.update(role='armour', rho20=rho, alpha=alpha, magnetic=magnetic, Rs0=k_ac * rho / (area * 1e-6) * LF,
                      Rdc0=rho / (area * 1e-6) * LF, k_ac=k_ac, dA=dA, df=df, n_w=nw, lay=lay, lay_factor=LF,
                      mu_e=_num(L, 'mu_e', 400.0), gamma=math.radians(_num(L, 'gamma_deg', 45.0)),
                      mu_t=_num(L, 'mu_t', None), coverage_ge_90=_bool(L.get('coverage_ge_90'), True),
                      c_mm=_num(L, 'c_mm', None), d_mean=dA, d_thermal_out=D_out)
        elif t == 'armour_tape':
            rho, alpha = _material(L, 'steel')
            N = _num(L, 'n_tapes', 2.0)
            tA = _num(L, 'thickness', None, required=True)
            wA = _num(L, 'width', None, required=True)
            gap = _num(L, 'gap', 0.0)
            Db = _num(L, 'D_under', cur)
            D_out = _num(L, 'd_out', Db + 2 * N * tA)
            dA = _num(L, 'dA_mm', Db + N * tA)
            A = wA / (wA + gap) * PI * tA * N * (Db + N * tA)
            delta = A / (PI * dA)
            el.update(role='armour', rho20=rho, alpha=alpha, magnetic=True, tape=True, dA=dA, delta=delta,
                      mu=_num(L, 'mu', 300.0), d_mean=dA, d_thermal_out=D_out, Rs0=None)
        elif t == 'pipe':
            D_in = _num(L, 'D_inner', None, required=True)
            D_out = _num(L, 'd_out', None, required=True)
            el.update(role='pipe', D_inner=D_in, Dsw=_num(L, 'D_core', None, required=True),
                      config=str(L.get('configuration', 'cradle')), d_thermal_out=D_out, d_mean=D_in, Rs0=None)
        else:
            raise AmpacityError(f"Unknown layer type '{t}'")
        return el

    # ------------------------------------------------------------------ installation
    def _parse_installation(self, ins):
        self.inst = ins
        self.inst_type = str(ins.get('type', 'buried')).lower()
        self.formation = str(ins.get('formation', 'single' if self.n == 3 else 'trefoil')).lower()
        self.touching = _bool(ins.get('touching'), False)
        De = self.De_mm
        s = _num(ins, 'spacing_mm', None)
        if s is None:
            s = De if self.formation != 'single' else None
        if self.touching and self.formation in ('trefoil', 'flat'):
            s = De
        self.s_mm = s
        self.transposed = _bool(ins.get('transposed'), False)
        self.bonding = str(ins.get('bonding', 'both_ends')).lower()
        self.xb_p = _num(ins, 'xb_p', 1.0)
        self.xb_q = _num(ins, 'xb_q', 1.0)
        L = _num(ins, 'depth_mm', 1000.0)
        self.L_mm = L
        n_cab = {'single': 1, 'trefoil': 3, 'flat': 3, 'bipole': 2}.get(self.formation)
        if n_cab is None:
            raise AmpacityError(f"Unknown formation '{self.formation}'")
        if self.n == 3 and self.formation != 'single':
            raise AmpacityError('A three-core cable is rated as a single (isolated) cable')
        pos = ins.get('positions_mm')
        cables = []
        if pos:
            for k, p in enumerate(pos):
                cables.append({'x': float(p[0]) / 1000.0, 'y': -abs(float(p[1])) / 1000.0})
        elif self.formation == 'single':
            cables.append({'x': 0.0, 'y': -L / 1000.0})
        elif self.formation == 'trefoil':
            h = s * math.sqrt(3.0) / 2.0
            cables = [{'x': 0.0, 'y': (-L + 2.0 * h / 3.0) / 1000.0},
                      {'x': s / 2000.0, 'y': (-L - h / 3.0) / 1000.0},
                      {'x': -s / 2000.0, 'y': (-L - h / 3.0) / 1000.0}]
        elif self.formation == 'flat':
            cables = [{'x': -s / 1000.0, 'y': -L / 1000.0}, {'x': 0.0, 'y': -L / 1000.0},
                      {'x': s / 1000.0, 'y': -L / 1000.0}]
        elif self.formation == 'bipole':
            cables = [{'x': -s / 2000.0, 'y': -L / 1000.0}, {'x': s / 2000.0, 'y': -L / 1000.0}]
        if self.formation == 'flat':
            roles = ['outer_leading', 'middle', 'outer_lagging']
            if self.transposed:
                roles = ['transposed'] * 3
        elif self.formation == 'trefoil':
            roles = ['trefoil'] * 3
        else:
            roles = ['single'] * len(cables)
        for k, cb in enumerate(cables):
            cb['role'] = roles[k] if k < len(roles) else 'single'
            cb['label'] = {'outer_leading': 'outer (leading phase)', 'middle': 'middle',
                           'outer_lagging': 'outer (lagging phase)'}.get(cb['role'], f'cable {k + 1}')
        if self.formation == 'trefoil':
            for k, cb in enumerate(cables):
                cb['label'] = ['top', 'bottom right', 'bottom left'][k]
        if self.formation == 'bipole':
            cables[0]['label'], cables[1]['label'] = 'pole +', 'pole -'
        # parallel circuits (IEC 60287-2-1 4.2.3: groups): the circuit above is repeated side by side
        self.n_circuits = int(_num(ins, 'circuits', 1.0))
        if self.n_circuits < 1 or self.n_circuits > 12:
            raise AmpacityError('circuits must be between 1 and 12')
        self.circuit_spacing_mm = None
        self.group_factor = None
        if self.n_circuits > 1 and self.inst_type in ('air', 'trough'):
            # IEC 60287-2-2 (groups in free air) is empirical; the reduction factor of the arrangement is entered
            # by the user (IEC 60287-2-2 or IEC 60364-5-52 tables) and applied to the rating of one circuit
            if pos:
                raise AmpacityError('Give either positions_mm of every cable or circuits, not both')
            gf = _num(ins, 'group_factor', None)
            if gf is None:
                raise AmpacityError('Parallel circuits in free air or in a trough: give the group reduction factor of '
                                    'the arrangement (group_factor, from IEC 60287-2-2 or IEC 60364-5-52)')
            if not 0 < gf <= 1:
                raise AmpacityError(f'The group reduction factor must be above 0 and at most 1 (got {gf:g})')
            self.group_factor = gf
            self.circuit_spacing_mm = _num(ins, 'circuit_spacing_mm', None)
            for cb in cables:
                cb['circuit'] = 1
        elif self.n_circuits > 1:
            if pos:
                raise AmpacityError('Give either positions_mm of every cable or circuits, not both')
            cs = _num(ins, 'circuit_spacing_mm', None, required=True, positive=True)
            xs = [c['x'] * 1000.0 for c in cables]
            d_outer = _num(ins, 'duct_outer_mm', De) if self.inst_type == 'ducts' else De
            width = max(xs) - min(xs) + d_outer
            if cs < width - 1e-6:
                raise AmpacityError(f'The axial distance between the circuits ({cs:g} mm) must be at least the width '
                                    f'of one circuit ({width:.1f} mm)')
            self.circuit_spacing_mm = cs
            base = cables
            cables = []
            for j in range(self.n_circuits):
                dx = (j - (self.n_circuits - 1) / 2.0) * cs / 1000.0
                for cb in base:
                    c2 = dict(cb, x=cb['x'] + dx, circuit=j + 1)
                    c2['label'] = f"circuit {j + 1} {cb['label']}"
                    cables.append(c2)
        else:
            for cb in cables:
                cb['circuit'] = 1
        self.cables = cables
        self.rho_soil = _num(ins, 'rho_soil', 1.0)
        self.t4_self = ins.get('t4_self')
        self.t4_method = str(ins.get('t4_method', 'auto'))
        if self.t4_method == 'auto':
            if self.inst_type == 'buried' and self.formation == 'trefoil' and self.touching:
                self.t4_method = 'iec_trefoil_touching'
            elif self.inst_type == 'ducts' and self.formation == 'trefoil' and self.touching:
                self.t4_method = 'iec_trefoil_touching_ducts'
            else:
                self.t4_method = 'superposition'
        # TB 880 / IEC 60287-2-1 4.2.4.3.2-3: touching trefoil, buried -> T3 x 1.6 and, for wire screens
        # with less than 50 % cover, T1 x 1.07
        self.auto_factors = []
        if self.inst_type == 'buried' and self.t4_method == 'iec_trefoil_touching' and _bool(ins.get('auto_trefoil_factors'), True):
            if 't3_factor' not in (self.study.get('cable') or {}):
                self._scale_region(3, 1.6)
                self.auto_factors.append('T3 x 1.6 (touching trefoil, IEC 60287-2-1 4.2.4.3.2)')
            if self.wire_cover is not None and self.wire_cover < 0.5 and 't1_factor' not in (self.study.get('cable') or {}):
                self._scale_region(1, 1.07)
                self.auto_factors.append(f'T1 x 1.07 (wire screen cover {self.wire_cover * 100:.1f} % < 50 %, 4.2.4.3.3)')

    def _scale_region(self, region, f):
        for e in self.elements:
            if e['kind'] == 'thermal' and e.get('region') == region:
                e['fac'] *= f


# ----------------------------------------------------------------------------------------------------
# losses
# ----------------------------------------------------------------------------------------------------

def _conductor_R(m, theta_c, s_mm):
    Rdc = m.R0 * (1.0 + m.alpha20 * (theta_c - 20.0))
    if m.dc:
        return Rdc, Rdc, 0.0, 0.0
    xs2 = 8 * PI * m.freq / Rdc * 1e-7 * m.ks
    xp2 = 8 * PI * m.freq / Rdc * 1e-7 * m.kp
    ys = ys_skin(xs2)
    if m.n == 3:
        if m.shape == 'sector':
            s_core = m.s_prox_core_mm or (m.dx_mm + (m.t_between_mm or 0.0))
            yp = yp_proximity(xp2, m.dx_mm, s_core) * 2.0 / 3.0
        else:
            s_core = m.s_prox_core_mm
            if not s_core:
                raise AmpacityError('Three-core cable: give conductor.s_mm (axial spacing of the cores)')
            yp = yp_proximity(xp2, m.dc_mm, s_core)
    else:
        yp = yp_proximity(xp2, m.dc_mm, s_mm) if s_mm else 0.0
    fac = m.factor_15
    if fac is None:
        fac = 1.5 if (m.armour_magnetic or m.has_pipe) else 1.0
    R = Rdc * (1.0 + float(fac) * (ys + yp))
    if m.layup_on_R:
        R *= m.f_layup
    return R, Rdc, ys, yp


def _capacitance(m):
    if m.C_override:
        return m.C_override
    if m.belted is not None:
        b = m.belted
        dx = _num(b, 'dx', m.dx_mm)
        da = _num(b, 'da', None, required=True)
        r1 = _num(b, 'r1', None, required=True)
        t1 = _num(b, 't_between', None, required=True)
        c = _num(b, 'c', 0.55 * r1 + 0.29 * t1)
        ra = da / 2.0
        arg = math.sqrt(3 * c * c * (ra * ra - c * c) ** 3 / ((dx / 2.0) ** 2 * (ra ** 6 - c ** 6)))
        return m.eps / (18.0 * math.log(arg)) * 1e-9
    if not m.Di_mm:
        raise AmpacityError('Dielectric: give dielectric.Di_mm (diameter over the insulation)')
    C = m.eps / (18.0 * math.log(m.Di_mm / m.dcs_mm)) * 1e-9
    return C * m.f_layup


def _sheath_geometry(m, cab):
    """arrangement, spacing (mm) and position used for sheath losses of one cable."""
    if m.n == 3:
        s = m.s_prox_core_mm or (m.dx_mm + (m.t_between_mm or 0.0))
        return 'trefoil', s, 'trefoil'
    if m.formation == 'flat':
        return ('flat_transposed' if m.transposed else 'flat'), m.s_mm, cab['role']
    if m.formation == 'trefoil':
        return 'trefoil', m.s_mm, 'trefoil'
    return 'single', m.s_mm, 'single'


def _lambda_circ(Rs, R, X, arrangement, position, Xm):
    if arrangement in ('trefoil', 'single', 'pipe_cradle'):
        return Rs / R / (1.0 + (Rs / X) ** 2)
    if arrangement == 'flat_transposed':
        return Rs / R / (1.0 + (Rs / X) ** 2)
    P = X + Xm
    Q = X - Xm / 3.0
    if position == 'middle':
        return Rs / R * Q * Q / (Rs * Rs + Q * Q)
    sign = 1.0 if position == 'outer_lagging' else -1.0
    return Rs / R * (0.75 * P * P / (Rs * Rs + P * P) + 0.25 * Q * Q / (Rs * Rs + Q * Q)
                     + sign * 2 * Rs * P * Q * Xm / (math.sqrt(3.0) * (Rs * Rs + P * P) * (Rs * Rs + Q * Q)))


def _losses(m, I, cab, temps):
    """All loss factors of one cable at the given temperatures. Returns a dict."""
    om = m.omega
    arr, s_mm, position = _sheath_geometry(m, cab)
    s_prox = s_mm if m.n == 1 else None
    if m.n == 1 and m.formation == 'single':
        s_prox = None
    R, Rdc, ys, yp = _conductor_R(m, temps['cond'], s_prox)
    out = {'R': R, 'Rdc': Rdc, 'ys': ys, 'yp': yp, 'lam': {}, 'detail': {}}
    if m.dc:
        out['Wd'] = 0.0
        out['C'] = 0.0
        for k in m.metal_idx:
            out['lam'][k] = 0.0
        return out
    C = _capacitance(m)
    out['C'] = C
    out['Wd'] = om * C * m.U0 ** 2 * m.tan_delta
    els = m.elements
    lam = {k: 0.0 for k in m.metal_idx}
    det = out['detail']
    sheath_k = [k for k in m.metal_idx if els[k]['role'] == 'sheath']
    armour_k = [k for k in m.metal_idx if els[k]['role'] == 'armour']
    pipe_k = [k for k in m.metal_idx if els[k]['role'] == 'pipe']
    Rs_layer = {}
    for k in sheath_k + armour_k:
        e = els[k]
        if e.get('Rs0') is not None:
            Rs_layer[k] = e['Rs0'] * (1.0 + e['alpha'] * (temps['metal'][k] - 20.0))
    single_core_mag_armour = (m.n == 1 and any(els[k].get('magnetic') and not els[k].get('tape') for k in armour_k))
    lam1_circ_total = 0.0
    Rs_group = None
    X = None
    Xm = 2 * om * 1e-7 * math.log(2.0)
    if sheath_k and not m.sheath_common:
        Rs_group = 1.0 / sum(1.0 / Rs_layer[k] for k in sheath_k)
        d_group = math.sqrt(sum(els[k]['d_mean'] ** 2 for k in sheath_k) / len(sheath_k))
        d_group = _num(m.opt, 'd_group_mm', d_group)
        if m.has_pipe:
            arr_x = 'pipe_cradle'
            X = 2 * om * 1e-7 * math.log(2.3 * s_mm / d_group)
        elif arr == 'flat_transposed':
            arr_x = arr
            X = 2 * om * 1e-7 * math.log(2.0 * 2.0 ** (1.0 / 3.0) * s_mm / d_group)
        elif arr == 'single':
            arr_x = arr
            X = None
        else:
            arr_x = arr
            X = 2 * om * 1e-7 * math.log(2.0 * s_mm / d_group)
        if X is not None:
            X *= m.f_layup if m.n == 3 else 1.0
        det.update(Rs=Rs_group, X=X, d_mean=d_group)
        if single_core_mag_armour:
            # sheath and magnetic armour bonded together at both ends (TB 880 case 6, IEC 60287-1-1 2.4.2)
            ka = [k for k in armour_k if els[k].get('magnetic')][0]
            a = els[ka]
            RA = Rs_layer[ka]
            Re = RA * Rs_group / (RA + Rs_group)
            s2 = s_mm * (2.0 ** (1.0 / 3.0) if m.formation == 'flat' else 1.0)
            Hs = 2e-7 * math.log(2.0 * s2 / d_group)
            p = a['lay']
            beta = math.atan(PI * a['dA'] / p)
            mu_t = a['mu_t'] if a['mu_t'] is not None else (10.0 if a['coverage_ge_90'] else 1.0)
            base = PI * a['mu_e'] * (a['n_w'] * a['df'] ** 2 / (p * a['dA'])) * 1e-7 * math.sin(beta)
            H1 = base * math.cos(a['gamma'])
            H2 = base * math.sin(a['gamma'])
            H3 = 0.4 * (mu_t * math.cos(beta) ** 2 - 1.0) * (a['df'] / a['dA']) * 1e-6
            B1 = om * (Hs + H1 + H3)
            B2 = om * H2
            ratio = Re * (B2 * B2 + B1 * B1 + Re * B2) / ((Re + B2) ** 2 + B1 * B1)
            lam_sa = ratio / R / 2.0 if m.bonding in ('both_ends', 'solid') else 0.0
            lam1_circ_total = lam_sa
            lam[ka] += lam_sa
            det.update(RA=RA, Re=Re, Hs=Hs, H1=H1, H2=H2, H3=H3, B1=B1, B2=B2, lam_sheath_armour=lam_sa)
        else:
            if m.bonding in ('both_ends', 'solid', 'cross_bonded_unbalanced') and X is not None:
                lc = _lambda_circ(Rs_group, R, X, arr_x, position, Xm)
                if m.bonding == 'cross_bonded_unbalanced':
                    p_, q_ = m.xb_p, m.xb_q
                    msu = (p_ * p_ + q_ * q_ + 1 - p_ - p_ * q_ - q_) / (p_ + q_ + 1) ** 2
                    lc *= msu
                    det['msu'] = msu
                if m.armour_magnetic or m.has_pipe:
                    lc *= 1.5  # IEC 60287-1-1 2.3.10 / 2.3.5
                lam1_circ_total = lc
        det['lam1_circ'] = lam1_circ_total
        # distribute circulating losses over the parallel layers (by current share, TB case 1)
        lump = _bool(m.opt.get('lump_sheath_losses'), False)
        for k in sheath_k:
            share = Rs_group / Rs_layer[k]
            if lump:
                lam[sheath_k[0]] += lam1_circ_total * share
            else:
                lam[k] += lam1_circ_total * share
        # eddy currents in tubular layers
        det['eddy'] = []
        if m.include_eddy and arr != 'single':
            for k in sheath_k:
                e = els[k]
                if not e['eddy']:
                    continue
                Rse = Rs_layer[k]
                mm = om / Rse * 1e-7
                pos = 'trefoil' if arr in ('trefoil', 'pipe_cradle') else position
                lam0, d1, d2 = eddy_lambda0_deltas(mm, e['d_mean'], s_mm, pos)
                rho_t = e['rho20'] * (1.0 + e['alpha'] * (temps['metal'][k] - 20.0))
                beta1 = math.sqrt(4 * PI * om / (1e7 * rho_t))
                gs = 1.0 + (e['ts'] / e['Ds_gs']) ** 1.74 * (beta1 * e['Ds_gs'] * 1e-3 - 1.6)
                le = Rse / R * (gs * lam0 * (1.0 + d1 + d2) + (beta1 * e['ts']) ** 4 / 12e12)
                F = 1.0
                if m.apply_F and m.bonding in ('both_ends', 'solid'):
                    if m.F_basis == 'eddy_layer':
                        RsF = Rse
                        XF = 2 * om * 1e-7 * math.log(2.0 * s_mm / e['d_mean']) * (m.f_layup if m.n == 3 else 1.0)
                    else:
                        RsF, XF = Rs_group, X
                    if arr in ('flat', 'flat_transposed') and not m.has_pipe:
                        Mv, Nv = RsF / (XF + Xm), RsF / (XF - Xm / 3.0)
                    else:
                        Mv = Nv = RsF / XF
                    F = f_factor(Mv, Nv)
                target = sheath_k[0] if lump else k
                lam[target] += F * le
                det['eddy'].append({'layer': e['name'], 'lam1_eddy': le, 'F': F, 'm': mm, 'lambda0': lam0,
                                    'delta1': d1, 'delta2': d2, 'gs': gs, 'beta1': beta1})
    elif sheath_k and m.sheath_common:
        # three-core cable with a common sheath (belted): eddy losses only (IEC 2.3.8)
        k0 = sheath_k[0]
        e = els[k0]
        Rs = 1.0 / sum(1.0 / Rs_layer[k] for k in sheath_k)
        d = e['d_mean']
        q = Rs * 1e7 / om
        if m.shape == 'sector':
            r1 = _num(m.belted or {}, 'r1', None) or _num(m.opt, 'r1', None, required=True)
            t1 = m.t_between_mm or 0.0
            le = 0.94 * Rs / R * ((2 * r1 + t1) / d) ** 2 / (1.0 + q * q)
        else:
            c = _num(m.opt, 'c_mm', None, required=True)
            if Rs <= 100e-6:
                le = 3 * Rs / R * ((2 * c / d) ** 2 / (1 + q * q) + (2 * c / d) ** 4 / (1 + 4 * q * q))
            else:
                le = 3.2 * om * om / (R * Rs) * (2 * c / d) ** 2 * 1e-14
        fA = 1.0
        tapes = [els[k] for k in armour_k if els[k].get('tape')]
        if tapes:
            a = tapes[0]
            fA = (1.0 + (d / a['dA']) ** 2 / (1.0 + a['dA'] / (a['mu'] * a['delta']))) ** 2
        lam[k0] += fA * le if m.include_eddy else 0.0
        det.update(Rs=Rs, lam1_eddy=le, fA=fA, d_mean=d)
    # armour of three-core cables
    for k in armour_k:
        e = els[k]
        if m.n == 1:
            continue
        if e.get('tape'):
            s_core = m.s_prox_core_mm or (m.dx_mm + (m.t_between_mm or 0.0))
            kk = 1.0 / (1.0 + e['dA'] / (e['mu'] * e['delta']))
            l_h = s_core ** 2 * kk * kk * 1e-7 / (R * e['dA'] * e['delta'])
            l_e = 2.25 * s_core ** 2 * kk * kk * e['delta'] * 1e-8 / (R * e['dA'])
            lam[k] += l_h + l_e
            det.update(armour_hysteresis=l_h, armour_eddy=l_e, armour_k=kk)
        elif e.get('magnetic'):
            RA = Rs_layer[k]
            c = e['c_mm']
            if c is None:
                raise AmpacityError(f"Armour '{e['name']}': give c_mm (distance conductor axis - cable centre)")
            l2 = 1.23 * RA / R * (2 * c / e['dA']) ** 2 / ((2.77 * RA * 1e6 / om) ** 2 + 1.0)
            if sheath_k and not m.sheath_common and Rs_group:
                red = 1.0 - R / Rs_group * lam1_circ_total
                l2 *= max(red, 0.0)  # GP37
            lam[k] += l2
            det.update(RA=RA)
        # non-magnetic armour of three-core cables: neglected (TB GP26 / GP36)
    for k in pipe_k:
        e = els[k]
        if e['config'] != 'cradle':
            raise AmpacityError('Pipe-type cable: only the cradled configuration is implemented')
        lam[k] += (0.00438 * e['Dsw'] + 0.00226 * e['D_inner']) / R * 1e-5
    out['lam'] = lam
    return out


# ----------------------------------------------------------------------------------------------------
# thermal network and external thermal resistance
# ----------------------------------------------------------------------------------------------------

def _uvy_T(U, V, Y, De_mm, theta_m):
    return U / (1.0 + 0.1 * (V + Y * theta_m) * De_mm)


def _internal(m, I, loss, theta_surf):
    """Walk inwards from the cable surface: heat flow through every layer and node temperatures."""
    els = m.elements
    Wc = I * I * loss['R']
    Wd = loss['Wd']
    lam = loss['lam']
    lam_in = 0.0
    heats = [0.0] * len(els)
    for k, e in enumerate(els):
        if e['kind'] == 'metal':
            lam_in += lam.get(k, 0.0)
            continue
        mult = 1.0 if e['per_core'] else float(m.n)
        heats[k] = mult * (Wc * (1.0 + lam_in) + (0.5 if e['wd_half'] else 1.0) * Wd)
    theta = theta_surf
    metal_t = {}
    Ts = [0.0] * len(els)
    for k in range(len(els) - 1, -1, -1):
        e = els[k]
        if e['kind'] == 'metal':
            metal_t[k] = theta
            continue
        if e.get('uvy'):
            U, V, Y, De = e['uvy']
            T = _uvy_T(U, V, Y, De, theta)
            for _ in range(60):
                Tn = _uvy_T(U, V, Y, De, theta + 0.5 * heats[k] * T)
                if abs(Tn - T) < 1e-14:
                    break
                T = Tn
            T *= e['fac']
        else:
            T = e['T'] * e['fac']
        Ts[k] = T
        theta += heats[k] * T
    W_joule = m.n * Wc * (1.0 + sum(lam.values()))
    W_diel = m.n * Wd
    ins_drop = sum(heats[k] * Ts[k] for k, e in enumerate(els) if e['kind'] == 'thermal' and e['insulation']
                   and m.dc)
    if not m.dc:
        ins_drop = sum(Wc * Ts[k] for k, e in enumerate(els) if e['kind'] == 'thermal' and e['insulation'])
    return {'theta_c': theta, 'metal': metal_t, 'heats': heats, 'T': Ts, 'Wc': Wc, 'Wd': Wd,
            'W_joule': W_joule, 'W_diel': W_diel, 'W_tot': W_joule + W_diel, 'dtheta_ins': ins_drop}


def _mutual_rise(m, W, p, rho, other_circuits_only=False):
    """Temperature rise at cable p from the losses W[k] of the other cables (images in the ground surface)."""
    cp = m.cables[p]
    mut = 0.0
    for k, ck in enumerate(m.cables):
        if k == p or (other_circuits_only and ck.get('circuit') == cp.get('circuit')):
            continue
        dx = cp['x'] - ck['x']
        d = math.hypot(dx, cp['y'] - ck['y'])
        dp = math.hypot(dx, cp['y'] + ck['y'])
        mut += W[k] * rho / (2 * PI) * math.log(dp / d)
    return mut


def _external(m, Wj, Wdd, state):
    """Surface temperature of every cable for total joule losses Wj[p] and dielectric losses Wdd[p]."""
    ins = m.inst
    typ = m.inst_type
    ncab = len(m.cables)
    De = m.De_mm
    th_a = m.theta_amb
    out = [0.0] * ncab
    info = [dict() for _ in range(ncab)]
    W = [Wj[p] + Wdd[p] for p in range(ncab)]
    if typ in ('air', 'trough'):
        Z, E, g = AIR_CONSTANTS.get(str(ins.get('air_arrangement', 'trefoil_touching' if m.formation == 'trefoil'
                                               else ('flat_touching' if m.formation == 'flat' else 'single'))),
                                    (None, None, None))
        Z = _num(ins, 'Z', Z)
        E = _num(ins, 'E', E)
        g = _num(ins, 'g', g)
        if Z is None:
            raise AmpacityError('Free air: give Z, E and g (IEC 60287-2-1 Table 2)')
        Des = _num(ins, 'De_star_mm', De) / 1000.0
        h = Z / Des ** g + E
        solar = _bool(ins.get('solar'), False)
        sigma = _num(ins, 'sigma', 0.4)
        H = _num(ins, 'H', 1000.0) if solar else 0.0
        th_amb = th_a
        if typ == 'trough':
            p_per = _num(ins, 'trough_perimeter_m', None, required=True)
            d_tr = sum(W) / (3.0 * p_per)
            th_amb = th_a + d_tr
            for p in range(ncab):
                info[p]['delta_theta_trough'] = d_tr
        for p in range(ncab):
            q = (W[p] + sigma * Des * H) / (PI * Des * h)
            dts = q ** 0.8 if q > 0 else 0.0
            out[p] = th_amb + dts
            T4 = 1.0 / (PI * Des * h * dts ** 0.25) if dts > 0 else float('inf')
            info[p].update(h=h, delta_theta_s=dts, T4=T4, solar_rise=sigma * Des * H * T4)
        return out, info
    rho = m.rho_soil
    if typ == 'ducts':
        filling = str(ins.get('duct_filling', 'air')).lower()
        if filling not in ('air', 'filled'):
            raise AmpacityError("duct_filling must be 'air' or 'filled'")
        rho_fill = _num(ins, 'rho_fill', None, required=filling == 'filled', positive=True)
        U = _num(ins, 'U', None, required=filling == 'air')
        V = _num(ins, 'V', 0.0)
        Y = _num(ins, 'Y', 0.0)
        Dd = _num(ins, 'duct_inner_mm', None, required=True)
        if Dd <= De:
            raise AmpacityError(f'The duct inner diameter ({Dd:g} mm) must be larger than the cable ({De:.1f} mm)')
        Do = _num(ins, 'duct_outer_mm', None, required=True)
        rho_d = _num(ins, 'rho_duct', 6.0)
        De_T4p = _num(ins, 'De_mm', De)
        rho_med = _num(ins, 'rho_medium', rho)  # concrete of a duct bank
        T4pp = rho_d / (2 * PI) * math.log(Do / Dd)
        Dref = Do
    else:
        rho_med = rho
        Dref = De
        T4pp = 0.0
    # ---- T4''' (or T4) of the surrounding medium, with mutual heating
    rise = [0.0] * ncab
    lf = _num(ins, 'load_factor', None)
    if typ == 'buried' and lf is not None:
        if ncab != 1:
            raise AmpacityError('Load factor (Neher-McGrath) is implemented for a single cable / pipe')
        rho_b = _num(ins, 'rho_backfill', rho)
        alpha_soil = 6.71e4 / (rho * 100.0) ** 0.8
        Dx = 1.02 * math.sqrt(alpha_soil * 24.0)
        mu = 0.3 * lf + 0.7 * lf * lf
        L = m.L_mm
        g2 = math.log((2 * L + math.sqrt(4 * L * L - Dx * Dx)) / Dx)
        T4 = rho_b / (2 * PI) * (math.log(Dx / De) + mu * g2)
        T4d = rho_b / (2 * PI) * (math.log(Dx / De) + g2)
        T4c = T4cd = 0.0
        bf = ins.get('backfill')
        if bf:
            Db = 2 * duct_bank_rb(_num(bf, 'x_mm', None, required=True), _num(bf, 'y_mm', None, required=True))
            Lb = _num(bf, 'depth_mm', None, required=True)
            Gb = math.log((2 * Lb + math.sqrt(4 * Lb * Lb - Db * Db)) / Db)
            Nc = _num(bf, 'N', 1.0)
            T4c = mu * (rho - rho_b) / (2 * PI) * Nc * Gb
            T4cd = (rho - rho_b) / (2 * PI) * Nc * Gb
            info[0].update(Db=Db, Gb=Gb, T4c=T4c, T4c_d=T4cd)
        rise[0] = Wj[0] * (T4 + T4c) + Wdd[0] * (T4d + T4cd)
        info[0].update(T4_ac=T4, T4_d=T4d, mu=mu, Dx=Dx)
    elif m.t4_method in ('iec_trefoil_touching', 'iec_trefoil_touching_ducts'):
        u = 2 * m.L_mm / Dref
        if m.t4_method == 'iec_trefoil_touching':
            lnu = math.log(u + math.sqrt(u * u - 1.0)) if m.t4_self == 'exact' else math.log(2 * u)
            T4 = 1.5 / PI * rho_med * (lnu - 0.630)
        else:
            T4 = rho_med / (2 * PI) * (math.log(2 * u) + 2 * math.log(u))
        for p in range(ncab):
            # the formula holds the three cables of the circuit; cables of the other circuits add by superposition
            mut = _mutual_rise(m, W, p, rho_med, other_circuits_only=True)
            rise[p] = W[p] * T4 + mut
            info[p]['T4_ext'] = T4
            if m.n_circuits > 1:
                info[p]['mutual_rise_other_circuits'] = mut
    else:
        for p in range(ncab):
            cp = m.cables[p]
            Lp = -cp['y'] * 1000.0
            u = 2 * Lp / Dref
            self_t = math.log(2 * u) if m.t4_self in ('approx', '2u') else math.log(u + math.sqrt(u * u - 1.0))
            T4self = rho_med / (2 * PI) * self_t
            r = W[p] * T4self
            mut = _mutual_rise(m, W, p, rho_med)
            rise[p] = r + mut
            info[p].update(T4_self=T4self, mutual_rise=mut)
    bank = ins.get('duct_bank') if typ == 'ducts' else ins.get('backfill') if lf is None else None
    if bank:
        rho_e = _num(bank, 'rho_native', None, required=True)
        rb = duct_bank_rb(_num(bank, 'x_mm', None, required=True), _num(bank, 'y_mm', None, required=True))
        LG = _num(bank, 'depth_mm', None, required=True)
        u = LG / rb
        Nb = _num(bank, 'N', ncab)
        corr = Nb * (rho_e - rho_med) / (2 * PI) * math.log(u + math.sqrt(u * u - 1.0))
        for p in range(ncab):
            rise[p] += W[p] * corr
            info[p].update(rb=rb, bank_correction=corr)
    for p in range(ncab):
        th_o = th_a + rise[p]
        if typ == 'ducts' and filling == 'filled':
            # duct filled with bentonite, grout or water: the filling is a thermal layer around the cable,
            # taken concentric (conservative for a cable lying on the bottom of the duct; water by conduction only)
            T4p = rho_fill / (2 * PI) * math.log(Dd / De)
            th_di = th_o + W[p] * T4pp
            out[p] = th_di + W[p] * T4p
            info[p].update(T4_prime=T4p, T4_dduct=T4pp, theta_duct_outer=th_o, duct_filling='filled')
        elif typ == 'ducts':
            th_di = th_o + W[p] * T4pp
            tm_prev = state.get(('T4p', p))
            T4p = tm_prev if tm_prev else _uvy_T(U, V, Y, De_T4p, th_di)
            for _ in range(80):
                theta_m = th_di + 0.5 * W[p] * T4p
                T4n = _uvy_T(U, V, Y, De_T4p, theta_m)
                if abs(T4n - T4p) < 1e-15:
                    T4p = T4n
                    break
                T4p = T4n
            state[('T4p', p)] = T4p
            out[p] = th_di + W[p] * T4p
            info[p].update(T4_prime=T4p, T4_dduct=T4pp, theta_m=th_di + 0.5 * W[p] * T4p, theta_duct_outer=th_o)
        else:
            out[p] = th_o
    return out, info


# ----------------------------------------------------------------------------------------------------
# solver
# ----------------------------------------------------------------------------------------------------

def _evaluate(m, I, guess=None):
    ncab = len(m.cables)
    temps = []
    for p in range(ncab):
        if guess and p < len(guess):
            temps.append(copy.deepcopy(guess[p]))
        else:
            temps.append({'cond': m.theta_max,
                          'metal': {k: m.theta_max - 10.0 - 5.0 * j for j, k in enumerate(m.metal_idx)}})
    state = {}
    res = None
    for it in range(400):
        losses = [_losses(m, I, m.cables[p], temps[p]) for p in range(ncab)]
        Wj, Wdd = [], []
        for p in range(ncab):
            lo = losses[p]
            Wc = I * I * lo['R']
            Wj.append(m.n * Wc * (1.0 + sum(lo['lam'].values())))
            Wdd.append(m.n * lo['Wd'])
        surf, info = _external(m, Wj, Wdd, state)
        nets = [_internal(m, I, losses[p], surf[p]) for p in range(ncab)]
        delta = 0.0
        new = []
        for p in range(ncab):
            nt = {'cond': nets[p]['theta_c'], 'metal': dict(nets[p]['metal'])}
            delta = max(delta, abs(nt['cond'] - temps[p]['cond']))
            for k in m.metal_idx:
                delta = max(delta, abs(nt['metal'][k] - temps[p]['metal'][k]))
            new.append(nt)
        temps = new
        res = {'losses': losses, 'nets': nets, 'surf': surf, 'ext': info, 'temps': temps, 'iterations': it + 1}
        if delta < 1e-11:
            break
    return res


def _solve(m, target_fn, target):
    """Find I >= 0 with target_fn(evaluate(I)) == target (monotonic increasing in I)."""
    cache = {'guess': None}

    def g(I):
        r = _evaluate(m, I, cache['guess'])
        cache['guess'] = r['temps']
        return target_fn(r) - target, r

    g0, r0 = g(0.0)
    if g0 >= 0:
        raise AmpacityError('The limit is already reached without current (dielectric losses / ambient too high)')
    def bracket(I):
        """g(I), or None when the conductor heats up without end: far above the rating of a small cable every degree adds
        more losses than the ground carries away."""
        try:
            value, _ = g(I)
        except (OverflowError, ZeroDivisionError, ValueError):
            value = math.nan
        if math.isfinite(value) and abs(value) < 1e5:
            return value
        cache['guess'] = r0['temps']
        return None

    lo, glo = 0.0, g0
    hi = 500.0
    ghi = bracket(hi)
    for _ in range(200):
        if ghi is not None and ghi >= 0:
            break
        if ghi is None:
            hi = (lo + hi) / 2.0        # runaway: the rating lies below
        else:
            lo, glo = hi, ghi
            hi *= 2.0
            if hi > 1e6:
                raise AmpacityError('No convergence: rating above 1 MA')
        ghi = bracket(hi)
    else:
        raise AmpacityError('No convergence: check the resistance of the conductor and the losses of the screen')
    # Illinois false position on x = I^2 (temperature rise is almost linear in I^2)
    xlo, xhi = lo * lo, hi * hi
    side = 0
    r = None
    for _ in range(200):
        x = (xlo * ghi - xhi * glo) / (ghi - glo)
        I = math.sqrt(max(x, 0.0))
        gx, r = g(I)
        if abs(gx) < 1e-10 or abs(xhi - xlo) < 1e-14 * max(1.0, xhi):
            return I, r
        if gx > 0:
            xhi, ghi = x, gx
            if side == 1:
                glo /= 2.0
            side = 1
        else:
            xlo, glo = x, gx
            if side == -1:
                ghi /= 2.0
            side = -1
    return math.sqrt(max(x, 0.0)), r


def _region_sums(m, net):
    """IEC equivalent T1, T2, T3 (per IEC 60287-1-1 equation, T2 and T3 multiplied by n in the formula)."""
    T = {1: 0.0, 2: 0.0, 3: 0.0}
    for k, e in enumerate(m.elements):
        if e['kind'] != 'thermal':
            continue
        mult = 1.0 if e['per_core'] else float(m.n)
        if e['region'] == 1:
            T[1] += net['T'][k] * mult
        else:
            T[e['region']] += net['T'][k] * mult / m.n
    return T


def rate_cable(study):
    """Rate a cable circuit. Returns a JSON-serialisable dictionary."""
    m = _Model(study)
    limits = []
    I_th, r_th = _solve(m, lambda r: max(n['theta_c'] for n in r['nets']), m.theta_max)
    limits.append(('conductor temperature', I_th, r_th))
    if m.dc and m.dtheta_ins_max:
        I_f, r_f = _solve(m, lambda r: max(n['dtheta_ins'] for n in r['nets']), m.dtheta_ins_max)
        limits.append(('temperature drop across the insulation', I_f, r_f))
    name, I, r = min(limits, key=lambda t: t[1])
    if m.group_factor:
        # one circuit is solved on its own; the group reduction factor entered for the arrangement in air gives
        # the rating of each circuit of the group. Temperatures and losses reported are those of the circuit alone.
        I_alone = I
        limits = [(n_, i_ * m.group_factor, r_) for n_, i_, r_ in limits]
        I = I_alone * m.group_factor
        res = _report(m, I, r, name, limits)
        res['current_single_circuit_A'] = I_alone
        res['group_factor'] = m.group_factor
        res['notes'] = [f'{m.n_circuits} parallel circuits in air: rating of one circuit alone '
                               f'{I_alone:.1f} A x group reduction factor {m.group_factor:g} (entered) = {I:.1f} A. '
                               'The temperatures and losses shown are those of one circuit alone at its own rating.']
        return res
    return _report(m, I, r, name, limits)


def _report(m, I, r, limit_name, limits):
    cables = []
    els = m.elements
    hot = max(range(len(m.cables)), key=lambda p: r['nets'][p]['theta_c'])
    for p, cb in enumerate(m.cables):
        lo = r['losses'][p]
        net = r['nets'][p]
        Ts = _region_sums(m, net)
        lam_sheath = sum(v for k, v in lo['lam'].items() if els[k]['role'] == 'sheath')
        lam_arm = sum(v for k, v in lo['lam'].items() if els[k]['role'] in ('armour', 'pipe'))
        W_tot = net['W_tot']
        T4_eff = (r['surf'][p] - m.theta_amb) / W_tot if W_tot > 0 else None
        layers = []
        for k, e in enumerate(els):
            if e['kind'] == 'metal':
                layers.append({'name': e['name'], 'type': e['type'], 'role': e['role'],
                               'temperature': r['temps'][p]['metal'][k], 'lambda': lo['lam'].get(k, 0.0),
                               'loss_W_per_m': lo['lam'].get(k, 0.0) * net['Wc']})
            else:
                layers.append({'name': e['name'], 'type': 'thermal', 'T': net['T'][k], 'region': e['region'],
                               'per_core': e['per_core']})
        # closed-form IEC 60287-1-1 1.4.1.1 cross check with the converged quantities of this cable
        n = m.n
        R = lo['R']
        dth = net['theta_c'] - m.theta_amb
        T1, T2, T3 = Ts[1], Ts[2], Ts[3]
        cables.append({
            'label': cb['label'], 'role': cb['role'], 'circuit': cb.get('circuit', 1), 'x_m': cb['x'], 'y_m': cb['y'],
            'theta_conductor': net['theta_c'], 'theta_surface': r['surf'][p],
            'R_ac': R, 'R_dc': lo['Rdc'], 'ys': lo['ys'], 'yp': lo['yp'], 'C': lo.get('C'),
            'Wc': net['Wc'], 'Wd': net['Wd'], 'lambda1': lam_sheath, 'lambda2': lam_arm,
            'W_sheath': lam_sheath * net['Wc'], 'W_armour': lam_arm * net['Wc'], 'W_total_cable': W_tot,
            'T1': T1, 'T2': T2, 'T3': T3, 'T4_effective': T4_eff,
            'delta_theta_insulation': net['dtheta_ins'],
            'sheath_detail': lo['detail'], 'external': r['ext'][p], 'layers': layers,
        })
    hc = cables[hot]
    res = {
        'current_A': I,
        'current_rounded_A': round_rating(I),
        'limited_by': limit_name,
        'limits': [{'criterion': n_, 'current_A': i_} for n_, i_, _ in limits],
        'hottest_cable': hc['label'],
        'theta_max': m.theta_max, 'theta_ambient': m.theta_amb,
        'cores': m.n, 'layup_factor': m.f_layup, 'dc': m.dc,
        'auto_factors': m.auto_factors,
        'wire_screen_cover': m.wire_cover,
        'iterations_last_evaluation': r['iterations'],
        'cables': cables,
        'De_mm': m.De_mm,
        'circuits': m.n_circuits,
        'circuit_spacing_mm': m.circuit_spacing_mm,
        # parallel circuits share the load equally (same cables, lengths and bonding): current per phase
        'current_per_phase_total_A': I * m.n_circuits,
    }
    if m.U0:
        if m.dc:
            if m.formation == 'bipole':
                res['capacity_MW'] = 2.0 * m.U0 * I * m.n_circuits / 1e6
        else:
            res['capacity_MVA'] = 3.0 * m.U0 * I * m.n_circuits / 1e6
    return res


# ----------------------------------------------------------------------------------------------------
# single-core cable builder: the cable and its installation from catalogue dimensions (Electrisim dialog)
# ----------------------------------------------------------------------------------------------------

# IEC 60228 class 2 (stranded) conductors: maximum DC resistance at 20 degC [ohm/km]
IEC60228_CLASS2 = {
    'copper': {25: 0.727, 35: 0.524, 50: 0.387, 70: 0.268, 95: 0.193, 120: 0.153, 150: 0.124, 185: 0.0991,
               240: 0.0754, 300: 0.0601, 400: 0.0470, 500: 0.0366, 630: 0.0283, 800: 0.0221, 1000: 0.0176,
               1200: 0.0151, 1400: 0.0129, 1600: 0.0113, 1800: 0.0101, 2000: 0.0090, 2500: 0.0072},
    'aluminium': {25: 1.20, 35: 0.868, 50: 0.641, 70: 0.443, 95: 0.320, 120: 0.253, 150: 0.206, 185: 0.164,
                  240: 0.125, 300: 0.100, 400: 0.0778, 500: 0.0605, 630: 0.0469, 800: 0.0367, 1000: 0.0291,
                  1200: 0.0247, 1400: 0.0212, 1600: 0.0186, 1800: 0.0165, 2000: 0.0149, 2500: 0.0127},
}

# IEC 60287-1-1 Table 2: skin and proximity effect factors ks, kp
CONDUCTOR_CONSTRUCTIONS = {
    'round_stranded': (1.0, 1.0),
    'round_solid': (1.0, 1.0),
    'milliken': (0.435, 0.37),
}

# insulation: thermal resistivity [K.m/W] (IEC 60287-2-1 Table 1), relative permittivity and tan delta
# (IEC 60287-1-1 Table 3)
INSULATIONS = {
    'xlpe': (3.5, 2.5, 0.001),
    'epr': (5.0, 3.0, 0.005),
}

SERVINGS = {'pe': 3.5, 'hdpe': 3.5, 'pvc': 5.0}

# IEC 60287-2-1 Table 4: constants U, V, Y of the air space in a duct, and the duct wall resistivity
DUCTS = {
    'pe': (1.87, 0.312, 0.0037, 3.5),
    'pvc': (1.87, 0.312, 0.0037, 6.0),
    'earthenware': (1.87, 0.28, 0.0036, 1.2),
    'metallic': (5.2, 1.4, 0.011, 0.0),
}


def build_single_core_study(p):
    """Study of a circuit of three single-core cables (or one cable) from flat dialog values.

    Returns (study, notes): the layered model rate_cable takes, and the assumptions made to build it.
    Distances in mm, resistances in ohm/km.
    """
    notes = []

    def val(key, default=None, required=False, positive=False):
        return _num(p, key, default, required=required, positive=positive)

    def choice(key, default, allowed):
        v = str(p.get(key) or default).strip().lower()
        if v not in allowed:
            raise AmpacityError(f"'{key}' must be one of {', '.join(sorted(allowed))} (got {v!r})")
        return v

    mat = choice('conductor_material', 'copper', {'copper', 'aluminium'})
    area = val('area_mm2', required=True, positive=True)
    dc = val('d_conductor_mm', None, positive=True)
    if dc is None:
        dc = math.sqrt(4.0 * area / (PI * 0.92))
        notes.append(f'Conductor diameter estimated as {dc:.1f} mm (compacted stranding, fill factor 0.92); '
                     'use the datasheet value for a final rating.')
    r20 = val('r20_ohm_per_km', None, positive=True)
    if r20 is None:
        table = IEC60228_CLASS2[mat]
        if int(area) in table and abs(area - int(area)) < 1e-9:
            r20 = table[int(area)]
            notes.append(f'R20 = {r20} ohm/km, IEC 60228 class 2 maximum for {area:g} mm2 {mat}.')
        else:
            rho = MATERIALS['copper' if mat == 'copper' else 'aluminium_conductor'][0]
            r20 = rho / (area * 1e-6) * 1000.0
            notes.append(f'R20 = {r20:.5g} ohm/km from the resistivity and the area ({area:g} mm2 is not an '
                         'IEC 60228 size).')
    constr = choice('conductor_construction', 'round_stranded', set(CONDUCTOR_CONSTRUCTIONS))
    ks0, kp0 = CONDUCTOR_CONSTRUCTIONS[constr]
    ks = val('ks', ks0)
    kp = val('kp', kp0)

    ins = choice('insulation', 'xlpe', set(INSULATIONS))
    rho_i, eps0, tan0 = INSULATIONS[ins]
    t_cs = val('t_conductor_screen_mm', 1.5)
    t_ins = val('t_insulation_mm', required=True, positive=True)
    t_is = val('t_insulation_screen_mm', 1.0)
    t_bed = val('t_bedding_mm', 1.0)
    d_cs = dc + 2 * t_cs
    Di = d_cs + 2 * t_ins
    d_is = Di + 2 * t_is
    layers = []
    if t_cs > 0:
        layers.append({'name': 'conductor screen', 'd_out': d_cs, 'rho': 2.5})
    layers.append({'name': f'{ins.upper()} insulation', 'd_out': Di, 'rho': rho_i, 'insulation': True})
    if t_is > 0:
        layers.append({'name': 'insulation screen', 'd_out': d_is, 'rho': 2.5})
    cur = d_is
    if t_bed > 0:
        cur += 2 * t_bed
        layers.append({'name': 'water blocking tape', 'd_out': cur, 'rho': 12.0})

    screen = choice('screen_type', 'aluminium_sheath',
                    {'aluminium_sheath', 'lead_sheath', 'copper_wires', 'copper_wires_al_foil'})
    if screen in ('aluminium_sheath', 'lead_sheath'):
        ts = val('t_sheath_mm', required=True, positive=True)
        cur += 2 * ts
        material = 'aluminium' if screen == 'aluminium_sheath' else 'lead'
        layers.append({'type': 'sheath', 'name': f'{material} sheath', 'material': material, 't': ts, 'd_out': cur})
    else:
        nw = val('n_wires', required=True, positive=True)
        dw = val('d_wire_mm', required=True, positive=True)
        lay = val('wire_lay_length_mm', None, positive=True)
        cur += 2 * dw
        wl = {'type': 'wire_screen', 'name': 'copper wire screen', 'material': 'copper', 'n': nw, 'd_wire': dw,
              'd_out': cur}
        if lay:
            wl['lay_length'] = lay
        layers.append(wl)
        if screen == 'copper_wires_al_foil':
            tf = val('t_foil_mm', 0.2, positive=True)
            t_tape = val('t_tape_over_wires_mm', 0.3)
            if t_tape > 0:
                cur += 2 * t_tape
                layers.append({'name': 'water blocking tape', 'd_out': cur, 'rho': 12.0})
            cur += 2 * tf
            layers.append({'type': 'foil', 'name': 'aluminium laminated foil', 'material': 'aluminium', 't': tf,
                           'd_out': cur})
    serving = choice('oversheath_material', 'pe', set(SERVINGS))
    t_os = val('t_oversheath_mm', required=True, positive=True)
    cur += 2 * t_os
    layers.append({'name': f'{serving.upper()} oversheath', 'd_out': cur, 'rho': SERVINGS[serving]})

    cable = {
        'name': f"{val('voltage_kv', 0):g} kV {area:g} mm2 {'Cu' if mat == 'copper' else 'Al'} {ins.upper()}",
        'cores': 1,
        'conductor': {'material': mat, 'R0': r20 / 1000.0, 'd_mm': dc, 'ks': ks, 'kp': kp},
        'dielectric': {'eps': val('eps', eps0), 'tan_delta': val('tan_delta', tan0), 'Di_mm': Di, 'dc_screen_mm': d_cs},
        'layers': layers,
    }
    De = cur

    itype = choice('installation_type', 'buried', {'buried', 'ducts', 'hdd', 'air'})
    formation = choice('formation', 'trefoil', {'trefoil', 'flat', 'single'})
    touching = _bool(p.get('touching'), True)
    hdd = itype == 'hdd'
    if hdd:
        # landfall: each cable pulled through its own horizontal directional drilling (HDD) duct, deep, the bores
        # metres apart; rated at the deepest point of the bores, where the cables are hottest
        if formation == 'trefoil':
            raise AmpacityError('Landfall (HDD): each cable has its own bore, so choose flat (bores side by side) '
                                'or one cable')
        itype = 'ducts'
        touching = False
        notes.append('Landfall (HDD): rated at the depth given, which should be the deepest point of the bores. '
                     'The ducts are taken parallel at that depth over a length long enough for the heat flow to be '
                     'two-dimensional.')
    inst = {'type': itype, 'formation': formation, 'theta_ambient': val('theta_ambient', 20.0)}
    bonding = choice('bonding', 'both_ends', {'both_ends', 'single_point', 'cross_bonded'})
    inst['bonding'] = bonding
    if formation == 'flat' and _bool(p.get('transposed'), False):
        inst['transposed'] = True
    spacing = val('spacing_mm', None, positive=True)
    if itype in ('buried', 'ducts'):
        inst['depth_mm'] = val('depth_mm', 1000.0, positive=True)
        inst['rho_soil'] = val('rho_soil', 1.0, positive=True)
    if itype == 'ducts':
        dmat = choice('duct_material', 'pe', set(DUCTS))
        U, V, Y, rho_d = DUCTS[dmat]
        d_in = val('duct_inner_mm', required=True, positive=True)
        d_out = val('duct_outer_mm', required=True, positive=True)
        if d_in <= De:
            raise AmpacityError(f'The duct inner diameter ({d_in:g} mm) must be larger than the cable ({De:.1f} mm)')
        if d_out <= d_in:
            raise AmpacityError('The duct outer diameter must be larger than its inner diameter')
        inst.update(U=U, V=V, Y=Y, duct_inner_mm=d_in, duct_outer_mm=d_out, rho_duct=val('rho_duct', rho_d))
        filling = choice('duct_filling', 'filled' if hdd else 'air', {'air', 'filled'})
        if filling == 'filled':
            inst.update(duct_filling='filled', rho_fill=val('rho_fill', required=True, positive=True))
            notes.append(f"Ducts filled (bentonite, grout or water) with a thermal resistivity of {inst['rho_fill']:g} K.m/W, "
                         'taken as a layer concentric with the cable (conservative); water counts by conduction only.')
        if formation != 'single':
            if touching:
                spacing = d_out
                if formation == 'trefoil':
                    inst['t4_method'] = 'iec_trefoil_touching_ducts'
            elif spacing is None or spacing < d_out:
                raise AmpacityError('Give the axial spacing of the ducts (at least their outer diameter)'
                                    + (': for HDD bores typically several metres' if hdd else ''))
            inst['spacing_mm'] = spacing
    elif formation != 'single':
        if touching:
            inst['touching'] = True
        else:
            if spacing is None or spacing < De:
                raise AmpacityError(f'Give the axial spacing of the cables (at least their diameter, {De:.1f} mm)')
            inst['spacing_mm'] = spacing
    n_circ = int(val('circuits', 1.0) or 1)
    if n_circ > 1 and itype == 'air':
        inst['circuits'] = n_circ
        gf = val('group_factor', None)
        if gf is None:
            raise AmpacityError('Parallel circuits in free air: give the group reduction factor of the arrangement '
                                '(IEC 60287-2-2 or IEC 60364-5-52)')
        inst['group_factor'] = gf
    elif n_circ > 1:
        inst['circuits'] = n_circ
        inst['circuit_spacing_mm'] = val('circuit_spacing_mm', required=True, positive=True)
        notes.append(f'{n_circ} parallel circuits, {inst["circuit_spacing_mm"]:g} mm between their axes. The sheath '
                     'losses of each circuit are those of the circuit alone (IEC 60287-1-1); the circuits heat each '
                     'other through the soil. The load is assumed to share equally between the circuits.')
    if itype == 'air':
        if formation != 'single' and not touching:
            notes.append('Free air: the IEC 60287-2-1 constants Z, E, g of touching cables are used; cables spaced '
                         'by more than 0.75 De are better rated as single cables.')
        inst['solar'] = _bool(p.get('solar'), False)
        if inst['solar']:
            inst['H'] = val('solar_intensity_w_m2', 1000.0)
            inst['sigma'] = val('solar_absorption', 0.4)
    study = {
        'frequency_hz': val('frequency_hz', 50.0, positive=True),
        'voltage_kv': val('voltage_kv', required=True, positive=True),
        'theta_max': val('theta_max', 90.0, positive=True),
        'cable': cable,
        'installation': inst,
        'options': {'include_eddy': _bool(p.get('include_eddy'), True)},
    }
    return study, notes


def cable_ampacity_study(params):
    """Entry point for the Flask route (payload key 'cable_ampacity_params', typ 'CableAmpacityIEC60287').

    params['mode'] == 'rate' (default): params['study'] is the study (cable, installation, options).
    params['mode'] == 'tb880_verification': rate every CIGRE TB 880 worked example and compare.
    params['mode'] == 'tb880_case': params['case_id'] -> the study of one TB 880 example and its rating.
    params['mode'] == 'builder': params['cable_inputs'] -> single-core cable circuit from catalogue dimensions.
    params['mode'] == 'model': the study of params['case_id'] (TB 880) or of params['cable_inputs'], not rated.
    """
    try:
        if isinstance(params, str):
            params = json.loads(params)
        if not isinstance(params, dict):
            raise AmpacityError('Missing cable_ampacity_params')
        mode = params.get('mode', 'rate')
        if mode == 'tb880_verification':
            import cable_ampacity_tb880_cases as tb
            out = tb.run_verification()
        elif mode == 'tb880_case':
            import cable_ampacity_tb880_cases as tb
            cid = str(params.get('case_id', ''))
            if cid not in tb.case_ids():
                raise AmpacityError(f"Unknown TB 880 case '{cid}'")
            study = tb.get_case_study(cid)
            out = {'study': study, 'result': rate_cable(study), 'verification': tb.run_case(cid)}
        elif mode == 'model':
            # the layered model of a TB 880 example or of the datasheet form, not rated (construction editor)
            if params.get('case_id') is not None:
                import cable_ampacity_tb880_cases as tb
                cid = str(params.get('case_id'))
                if cid not in tb.case_ids():
                    raise AmpacityError(f"Unknown TB 880 case '{cid}'")
                out = {'study': tb.get_case_study(cid), 'notes': []}
            else:
                study, notes = build_single_core_study(params.get('cable_inputs') or {})
                out = {'study': study, 'notes': notes}
        elif mode == 'builder':
            study, notes = build_single_core_study(params.get('cable_inputs') or {})
            out = rate_cable(study)
            out['study'] = study
            out['notes'] = notes + out.get('notes', [])
        else:
            study = params.get('study')
            if isinstance(study, str):
                try:
                    study = json.loads(study)
                except ValueError as exc:
                    raise AmpacityError(f'The study is not valid JSON: {exc}')
            if not isinstance(study, dict):
                raise AmpacityError('Missing study (cable, installation, options)')
            out = rate_cable(study)
            out['study'] = study
        return json.dumps(out, allow_nan=False, default=str)
    except AmpacityError as exc:
        return json.dumps({'error': str(exc)})
    except ValueError as exc:
        return json.dumps({'error': f'Cable ampacity (IEC 60287): {exc}'})
    except Exception as exc:  # noqa: BLE001
        return json.dumps({'error': f'Cable ampacity (IEC 60287) failed: {exc}'})


def tb880_case_catalogue():
    """List of (id, title) of the TB 880 worked examples."""
    import cable_ampacity_tb880_cases as tb
    return [{'id': c[0], 'title': c[1], 'reference': c[2]} for c in tb.CASES]
