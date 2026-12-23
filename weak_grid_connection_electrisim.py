"""Weak grid connection of a wind power plant, following CIGRE TB 671.

CIGRE Technical Brochure 671 "Connection of wind farms to weak AC networks" (WG B4.62, 2016)
measures how strong the grid is where a wind power plant connects and turns the answer into
a study plan. This module runs its steps on the diagram:

1. Fault levels at the connection point, the MV collector buses and every turbine terminal,
   with the converter-based units left out (6.2.2, Fig. 7-16), for the system intact and for
   each credible outage that keeps the plant connected (6.2.3).
2. Short-circuit ratios (6.2): SCR at the connection point (6.1); ESCR with the Wind Plant
   Interaction Factor at the MV collector buses and at every turbine terminal (6.18 to 6.24);
   the composite SCR of the tied MV buses (CSCR, 6.27 to 6.30); with nearby plants, the ESCR
   and the WSCR (6.31) at the connection points. Weak and very weak by 6.2.6.
3. X/R ratio and grid impedance angle (6.3, 7.1.2).
4. Voltage sensitivity (6.4, Appendix B): lambda and mu, voltage rise and fall at 100 % and
   50 % output, the power at voltage collapse, the power factor of least voltage sensitivity
   and P-V curves, at the connection point and at the turbine terminals.
5. Available fault level and the largest plant the connection can host (6.6, 7.1.3).
6. Rate of change of frequency after the loss of the largest infeed (6.5, 7.1.5).
7. A synchronous condenser that lifts the weakest index above the thresholds (7.3.3).
8. The dynamic planning study flowchart (Fig. 7-16) and the studies to run next (7.2, 7.4).

It adds the weighted short-circuit ratio of the NERC Reliability Guideline "Integrating Inverter-Based
Resources into Low Short Circuit Strength Systems" (2017): WSCR = sum(S"k_i * P_i) / (sum P_i)^2 over
the converter-based plants that interact, with S"k_i the fault level at plant i without converter
contribution. It is given with the active power (WSCR-MW) and with the converter ratings, STATCOMs
and SVCs included (WSCR-MVA), at the connection points and over the MV collector buses, with the
largest output of this plant that keeps WSCR-MW at a reference level (1.5 by default, the level
ERCOT confirmed with EMT studies for its Panhandle region).

All indices come from one bus impedance matrix per network state, built like the IEC 60909
short-circuit calculation of pandapower, so a fault level here equals what the Short Circuit
study reports. Only the rows and columns of the buses of interest are solved.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math

import numpy as np

POC_WEAK, POC_VERY_WEAK = 5.0, 3.0      # TB 671 6.2.6, Fig. 7-16
MV_WEAK, MV_VERY_WEAK = 4.0, 2.0        # TB 671 6.2.6
XR_WEAK, ANGLE_WEAK_DEG = 3.0, 70.0     # TB 671 6.3, 7.1.2
ROCOF_WEAK, ROCOF_VERY_WEAK = 1.0, 2.0  # TB 671 6.5.2
WSCR_REFERENCE = 1.5                    # NERC 2017: the WSCR ERCOT confirmed with EMT studies (Panhandle)
MAX_OUTAGES = 60
MAX_NEARBY = 3
PV_Q_FRACTIONS = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)
PV_POINTS = 70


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


# =========================================================================== voltage sensitivity
# Single equivalent generator behind R + jX to an infinite bus (TB 671 Fig. 6.19). All
# quantities in per unit on the plant rating, infinite-bus voltage 1 p.u.

def rx_from_scr(scr, x_over_r):
    """Grid R and X in p.u. on the plant rating from SCR and X/R."""
    z = 1.0 / scr
    k = max(float(x_over_r), 1e-9)
    r = z / math.sqrt(1.0 + k * k)
    return r, k * r


def lambda_mu(r, x, p, q):
    """TB 671 (6.33): lambda = R P + X Q, mu = X P - R Q (V_inf = 1 p.u.)."""
    return r * p + x * q, x * p - r * q


def voltage_ratio(lam, mu, upper=True):
    """TB 671 (6.33): V / V_inf on the stable (upper) or unstable branch, None past collapse."""
    disc = 1.0 + 4.0 * (lam - mu * mu)
    if disc < 0:
        return None
    rho2 = 0.5 * (1.0 + 2.0 * lam + (1.0 if upper else -1.0) * math.sqrt(disc))
    return math.sqrt(rho2) if rho2 > 0 else None


def p_max_fixed_q(r, x, q):
    """TB 671 (6.35): active power at voltage collapse for a fixed reactive power q."""
    if x <= 0:
        return None
    if 1.0 + 4.0 * x * q < 0:
        return None
    z = math.hypot(r, x)
    return (z / x * math.sqrt(1.0 + 4.0 * x * q) + r / x * (1.0 + 2.0 * x * q)) / (2.0 * x)


def p_max_fixed_pf(r, x, tan_phi):
    """Active power at voltage collapse when Q = tan_phi * P (Appendix B: 1 + 4(lambda - mu^2) = 0)."""
    a = r + x * tan_phi
    b = x - r * tan_phi
    if abs(b) < 1e-12:
        return None if a >= 0 else -1.0 / (4.0 * a)
    return (a + math.sqrt(a * a + b * b)) / (2.0 * b * b)


def optimal_power_factor(r, x):
    """Power factor that makes lambda zero (Q/P = -R/X, absorbing): least voltage rise with P."""
    z = math.hypot(r, x)
    return x / z if z > 0 else 1.0


def sensitivity_rows(r, x, pf, levels=(1.0, 0.5)):
    """Table B.1 of TB 671: voltage rise and fall at the given outputs and power factor.

    The output is a share of the rated apparent power, so at 100 % and pf 0.95 the plant gives
    0.95 p.u. active power and 0.31 p.u. reactive power.
    """
    pf = min(max(pf, 0.05), 1.0)
    sin_phi = math.sqrt(max(1.0 - pf * pf, 0.0))
    rows = []
    for level in levels:
        for sign, mode in ((1.0, 'export'), (-1.0, 'import')):
            if pf >= 0.99999 and sign < 0:
                continue
            p = level * pf
            q = sign * level * sin_phi
            lam, mu = lambda_mu(r, x, p, q)
            exact = voltage_ratio(lam, mu, True)
            rows.append({
                'output_percent': round(level * 100), 'pf': round(pf, 3),
                'mode': 'unity' if pf >= 0.99999 else mode,
                'p_pu': _r(p, 4), 'q_pu': _r(q, 4),
                'lambda': _r(lam, 4), 'mu': _r(mu, 4),
                'v_linear': _r(1.0 + lam, 4), 'v_quadratic': _r(1.0 + lam - mu * mu / 2.0, 4),
                'v_exact': _r(exact, 4),
                'collapsed': exact is None,
            })
    return rows


def pv_curves(r, x, q_fractions=PV_Q_FRACTIONS, points=PV_POINTS):
    """P-V curves for fixed reactive power (TB 671 Fig. 6.20). P and Q in p.u. of the rating."""
    curves = []
    for qf in q_fractions:
        pmax = p_max_fixed_q(r, x, qf)
        if pmax is None or pmax <= 0:
            continue
        ps, upper, lower = [], [], []
        for i in range(points + 1):
            s = i / points
            p = pmax * (1.0 - (1.0 - s) ** 2)  # denser near the tip
            lam, mu = lambda_mu(r, x, p, qf)
            vu = voltage_ratio(lam, mu, True)
            vl = voltage_ratio(lam, mu, False)
            if vu is None:
                lam, mu = lambda_mu(r, x, pmax * (1 - 1e-9), qf)
                vu = vl = voltage_ratio(lam, mu, True)
            ps.append(_r(p, 5))
            upper.append(_r(vu, 5))
            lower.append(_r(vl, 5) if vl is not None else None)
        curves.append({'q_pu': qf, 'p_max_pu': _r(pmax, 4), 'p_pu': ps, 'v_upper': upper, 'v_lower': lower})
    return curves


def sensitivity_block(r, x, pf):
    """Everything TB 671 6.4 and Appendix B derive from one equivalent impedance."""
    z = math.hypot(r, x)
    tan_phi = math.sqrt(max(1.0 / (pf * pf) - 1.0, 0.0)) if 0 < pf < 1 else 0.0
    opt_pf = optimal_power_factor(r, x)
    p_opt = 1.0 * opt_pf
    q_opt = -1.0 * math.sqrt(max(1.0 - opt_pf * opt_pf, 0.0))
    lam_o, mu_o = lambda_mu(r, x, p_opt, q_opt)
    return {
        'r_pu': _r(r, 5), 'x_pu': _r(x, 5), 'z_pu': _r(z, 5),
        'scr': _r(1.0 / z, 3) if z > 0 else None,
        'x_over_r': _r(x / r, 2) if r > 0 else None,
        'rows': sensitivity_rows(r, x, pf),
        'p_max_unity_pu': _r(p_max_fixed_pf(r, x, 0.0), 4),
        'p_max_export_pu': _r(p_max_fixed_pf(r, x, tan_phi), 4),
        'p_max_import_pu': _r(p_max_fixed_pf(r, x, -tan_phi), 4),
        'optimal_pf': _r(opt_pf, 4),
        'v_at_optimal_pf': _r(voltage_ratio(lam_o, mu_o, True), 4),
        'pv_curves': pv_curves(r, x),
    }


# =========================================================================== frequency
def rocof_hz_s(delta_p_mw, k_sys_mws, k_lost_mws, f0):
    """TB 671 (6.45): initial RoCoF after losing delta_p with k_lost of inertia."""
    k = k_sys_mws - k_lost_mws
    if k <= 0:
        return None
    return delta_p_mw * f0 / (2.0 * k)


def inertia_needed_mws(delta_p_mw, rocof_limit, k_lost_mws, f0):
    """System kinetic energy that keeps the initial RoCoF at ``rocof_limit``."""
    if rocof_limit <= 0:
        return None
    return delta_p_mw * f0 / (2.0 * rocof_limit) + k_lost_mws


def classify_rocof(value):
    if value is None:
        return None
    if value > ROCOF_VERY_WEAK:
        return 'very_weak'
    if value >= ROCOF_WEAK:
        return 'weak'
    return 'strong'


# =========================================================================== classification
def classify(value, weak, very_weak):
    if value is None:
        return None
    if value < very_weak:
        return 'very_weak'
    if value < weak:
        return 'weak'
    return 'strong'


_RANK = {None: -1, 'strong': 0, 'weak': 1, 'very_weak': 2}


def _worst(*cats):
    best = None
    for c in cats:
        if _RANK.get(c, -1) > _RANK.get(best, -1):
            best = c
    return best


# =========================================================================== network
def _friendly(net, name):
    names = getattr(net, 'user_friendly_names', None) or {}
    return str(names.get(str(name), name))


def _bus_label(net, b):
    return _friendly(net, net.bus.at[int(b), 'name']).strip() or f'Bus {int(b)}'


def _bus_cell(net, b):
    if 'id' in net.bus.columns:
        v = net.bus.at[int(b), 'id']
        return str(v) if v is not None and str(v) not in ('', 'nan', 'None') else None
    return None


def _build_net(in_data, x, f0):
    import pandapower as pp
    import pandapower_electrisim as pe
    with contextlib.redirect_stdout(io.StringIO()):
        net = pp.create_empty_network(f_hz=f0)
        busbars = pe.create_busbars(in_data, net)
        pe.create_other_elements(in_data, net, x, busbars)
    return net


def _grid_target(net, params):
    """Index of the External Grid that the dialog values apply to (the chosen one, else the first in service)."""
    if not len(net.ext_grid):
        return None
    active = net.ext_grid.index[net.ext_grid.in_service.astype(bool)]
    if not len(active):
        return None
    ref = str(params.get('ext_grid_id') or '').strip()
    if ref and 'id' in net.ext_grid.columns:
        hit = net.ext_grid.index[net.ext_grid['id'].astype(str) == ref]
        if len(hit):
            return int(hit[0])
    return int(active[0])


def _apply_grid_override(net, params, warnings):
    """Use the grid fault levels typed in the dialog (the TSO data for the connection point)."""
    target = _grid_target(net, params)
    if target is None:
        return None
    active = net.ext_grid.index[net.ext_grid.in_service.astype(bool)]
    changed = []
    for key, col in (('sk_max_mva', 's_sc_max_mva'), ('sk_min_mva', 's_sc_min_mva'),
                     ('rx_max', 'rx_max'), ('rx_min', 'rx_min')):
        v = _num(params.get(key), None)
        if v is None:
            continue
        if col.startswith('s_sc') and v <= 0:
            continue
        if col.startswith('rx') and v < 0:
            continue
        if col not in net.ext_grid.columns:
            net.ext_grid[col] = np.nan
        net.ext_grid.at[target, col] = v
        changed.append(col)
    if changed and len(active) > 1:
        warnings.append(f'The grid fault levels from the dialog were applied to the External Grid '
                        f'"{_friendly(net, net.ext_grid.at[target, "name"])}" only; the other External Grids keep their own.')
    row = net.ext_grid.loc[target]
    return {
        'name': _friendly(net, row['name']),
        'bus': _bus_label(net, row['bus']),
        'sk_max_mva': _r(_num(row.get('s_sc_max_mva'), None), 1),
        'sk_min_mva': _r(_num(row.get('s_sc_min_mva'), None), 1),
        'rx_max': _r(_num(row.get('rx_max'), None), 3),
        'rx_min': _r(_num(row.get('rx_min'), None), 3),
        'sk_n1_mva': _r(_num(params.get('sk_n1_mva'), None), 1) if (_num(params.get('sk_n1_mva'), 0) or 0) > 0 else None,
        'from_dialog': bool(changed),
    }


def _prepare_sc(net, case):
    """Copy of the network for the fault levels of TB 671: converter-based units left out."""
    import pandapower_electrisim as pe
    work = copy.deepcopy(net)
    with contextlib.redirect_stdout(io.StringIO()):
        pe._drop_dc_grid_for_sc(work)
        for table in ('sgen', 'storage', 'asymmetric_sgen'):
            if table in work and len(work[table]):
                work[table]['in_service'] = False
        if case == 'min':
            pe.ensure_line_endtemp_for_min_case(work)
        pe.ensure_gen_short_circuit_data(work, None)
    return work


def _ybus(work, case):
    """IEC 60909 bus admittance matrix of pandapower (sources as shunts) and the bus lookup."""
    from pandapower.auxiliary import _add_ppc_options
    from pandapower.shortcircuit.calc_sc import _add_sc_options
    from pandapower.shortcircuit.ppc_conversion import _init_ppc, _create_k_updated_ppci
    from pandapower.shortcircuit.impedance import _calc_ybus
    from pandapower.pypower.idx_bus import BASE_KV
    from pandapower.pypower.idx_bus_sc import C_MAX, C_MIN

    work._options = {}
    _add_ppc_options(work, calculate_voltage_angles=False, trafo_model='pi', check_connectivity=True, mode='sc',
                     switch_rx_ratio=2, init_vm_pu=1.0, init_va_degree=0, enforce_q_lims=False, recycle=None)
    _add_sc_options(work, fault='3ph', case=case, lv_tol_percent=10, tk_s=1.0, topology='auto',
                    r_fault_ohm=0.0, x_fault_ohm=0.0, kappa=False, ip=False, ith=False, branch_results=False,
                    kappa_method='C', return_all_currents=False, inverse_y=True, use_pre_fault_voltage=False)
    with contextlib.redirect_stdout(io.StringIO()):
        _ppc, ppci = _init_ppc(work)
        n = ppci['bus'].shape[0]
        ppci2 = _create_k_updated_ppci(work, ppci, ppci_bus=np.arange(n))[1]
        _calc_ybus(ppci2)
    lookup = np.asarray(work._pd2ppc_lookups['bus'])
    c = ppci2['bus'][:, C_MAX if case == 'max' else C_MIN].real
    return ppci2['internal']['Ybus'], lookup, c, float(ppci2['baseMVA']), ppci2['bus'][:, BASE_KV].real


class _State:
    """Reduced impedance matrix of one network state on the buses of interest."""

    def __init__(self, work, case, buses):
        from scipy.sparse.linalg import splu
        y, lookup, c, base, kv = _ybus(work, case)
        n = y.shape[0]
        self.base = base
        self.case = case
        self.pos = {}
        idx = []
        for b in buses:
            b = int(b)
            i = int(lookup[b]) if 0 <= b < len(lookup) else -1
            if i < 0 or i >= n:
                continue
            if i not in idx:
                idx.append(i)
            self.pos[b] = idx.index(i)
        if not idx:
            raise _StudyError('None of the buses of interest is connected to a source.')
        rhs = np.zeros((n, len(idx)), dtype=complex)
        rhs[idx, np.arange(len(idx))] = 1.0
        cols = splu(y.tocsc()).solve(rhs)
        self.z = cols[idx, :]
        self.c = c[idx]
        self.kv = kv[idx]

    def has(self, bus):
        return int(bus) in self.pos


def _sk(z, c, base, i):
    zz = abs(z[i, i])
    return c[i] * base / zz if zz > 0 else None


def _composite(z, c, base, positions):
    """Fault level of buses tied with zero impedance (TB 671 6.2.5, method 2)."""
    positions = sorted(set(positions))
    if not positions:
        return None, None
    sub = z[np.ix_(positions, positions)]
    try:
        ones = np.ones(len(positions))
        z_th = 1.0 / (ones @ np.linalg.solve(sub, ones))
    except np.linalg.LinAlgError:
        return None, None
    cmean = float(np.mean(c[positions]))
    return (cmean * base / abs(z_th) if abs(z_th) > 0 else None), z_th


def _escr(z, c, base, i, injections):
    """TB 671 (6.24): ESCR_i = c / sum_j |Z_ij| P_j (P in MW on the matrix base)."""
    den = sum(abs(z[i, j]) * p for j, p in injections)
    return c[i] * base / den if den > 0 else None


def nerc_wscr(groups):
    """NERC / ERCOT weighted SCR: sum(S_i * P_i) / (sum P_i)^2 (S"k in MVA, P in MW or MVA)."""
    groups = [(sk, p) for sk, p in groups if p and p > 0]
    total = sum(p for _sk, p in groups)
    if total <= 0 or any(sk is None for sk, _p in groups):
        return None
    return sum(sk * p for sk, p in groups) / (total * total)


def p_max_for_wscr(sk_own, others, limit):
    """Largest output of one plant that keeps the WSCR at the limit, the others at their output.

    limit * (p + B)^2 <= S_own * p + A, with A = sum(S_i P_i) and B = sum(P_i) of the others.
    """
    if sk_own is None or limit is None or limit <= 0 or any(sk is None for sk, _p in others):
        return None
    a = sum(sk * p for sk, p in others)
    b = sum(p for _sk, p in others)
    qb = 2.0 * limit * b - sk_own
    qc = limit * b * b - a
    disc = qb * qb - 4.0 * limit * qc
    if disc < 0:
        return 0.0
    return max((-qb + math.sqrt(disc)) / (2.0 * limit), 0.0)


def _with_sources(z, positions, admittances):
    """Reduced matrix after adding shunt sources (Woodbury on the buses of interest)."""
    if not positions:
        return z
    k = list(positions)
    m = np.diag([1.0 / y for y in admittances]) + z[np.ix_(k, k)]
    return z - z[:, k] @ np.linalg.solve(m, z[k, :])


def _extend(z, c, kv, positions, z_branch):
    """Add fictitious buses behind a branch from existing buses (nearby plants' MV side)."""
    if not positions:
        return z, c, kv
    n = z.shape[0]
    k = len(positions)
    out = np.zeros((n + k, n + k), dtype=complex)
    out[:n, :n] = z
    for a, p in enumerate(positions):
        out[n + a, :n] = z[p, :]
        out[:n, n + a] = z[:, p]
        for b, q in enumerate(positions):
            out[n + a, n + b] = z[p, q]
        out[n + a, n + a] += z_branch[a]
    return out, np.concatenate([c, c[list(positions)]]), np.concatenate([kv, kv[list(positions)]])


# =========================================================================== plant topology
def _resolve_bus(net, ref):
    import voltage_stability_electrisim as vs
    return vs._resolve_bus(net, ref)


def _default_poc(net, in_data):
    for el in in_data.values():
        if isinstance(el, dict) and str(el.get('typ') or '').startswith('PlantSupervisoryController') \
                and _flag(el.get('enabled'), True):
            b = _resolve_bus(net, el.get('control_bus'))
            if b is not None:
                return b, 'the control bus of the Plant Supervisory Controller'
    if len(net.ext_grid):
        active = net.ext_grid[net.ext_grid.in_service.astype(bool)]
        if len(active):
            return int(active.bus.iloc[0]), 'the External Grid bus'
    return None, None


def _graph(work):
    import pandapower.topology as top
    return top.create_nxgraph(work, respect_switches=True, include_out_of_service=False)


def _units(net, params):
    units = net.sgen[net.sgen.in_service.astype(bool)] if len(net.sgen) else net.sgen
    if not len(units):
        raise _StudyError('The diagram has no Static Generators or Wind Turbines in service, so there is no plant '
                          'to assess. Add the turbines of the wind power plant and try again.')
    base_kind = 'mva' if str(params.get('scr_base', 'mw')).strip().lower().startswith('mva') else 'mw'
    rows = []
    for idx, row in units.iterrows():
        p = abs(_num(row.get('p_mw'), 0.0))
        s = abs(_num(row.get('sn_mva'), 0.0))
        rating = (s if s > 0 else p) if base_kind == 'mva' else (p if p > 0 else s)
        rows.append({'index': int(idx), 'bus': int(row['bus']), 'rating': rating,
                     'p_mw': p if p > 0 else s, 's_mva': s if s > 0 else p,
                     'name': _friendly(net, row['name']),
                     'cell_id': str(row['id']) if 'id' in units.columns and str(row.get('id')) not in ('', 'nan', 'None') else None})
    total = sum(r['rating'] for r in rows)
    override = _num(params.get('plant_mw'), 0.0)
    if total <= 0 and override <= 0:
        raise _StudyError('The Static Generators have no rated power. Enter the plant rated power in the dialog.')
    if total <= 0:
        for r in rows:
            r['rating'] = r['p_mw'] = r['s_mva'] = override / len(rows)
    elif override > 0:
        for r in rows:
            for key in ('rating', 'p_mw', 's_mva'):
                r[key] *= override / total
    return rows, base_kind


def _reactive_devices(net, notes, names=None):
    """STATCOMs and SVCs in service: converter capacity without active power (WSCR-MVA of NERC)."""
    out = []
    if 'ssc' in net and len(net.ssc):
        for _idx, row in net.ssc.iterrows():
            if not bool(row.get('in_service', True)):
                continue
            mva = max(abs(_num(row.get('q_max_mvar'), 0.0)), abs(_num(row.get('q_min_mvar'), 0.0)))
            name = (names or {}).get(str(row.get('name'))) or _friendly(net, row.get('name'))
            if mva <= 0:
                notes.append(f'The STATCOM {name} has no Q max or Q min, so WSCR-MVA leaves it out.')
                continue
            out.append({'kind': 'STATCOM', 'bus': int(row['bus']), 'mva': mva, 'name': name, 'index': _idx})
    if 'svc' in net and len(net.svc):
        for _idx, row in net.svc.iterrows():
            if not bool(row.get('in_service', True)):
                continue
            vn = float(net.bus.at[int(row['bus']), 'vn_kv'])
            x_cap = abs(_num(row.get('x_cvar_ohm'), 0.0))
            mva = vn * vn / x_cap if x_cap > 0 else 0.0
            if mva > 0:
                name = (names or {}).get(str(row.get('name'))) or _friendly(net, row.get('name'))
                out.append({'kind': 'SVC', 'bus': int(row['bus']), 'mva': mva, 'name': name})
    return out


def _collectors(net, graph, poc, units, mv_override):
    """MV collector bus of each unit: the bus before the step-up that follows the unit transformer."""
    import networkx as nx
    paths = nx.single_source_shortest_path(graph, poc)
    vn = net.bus.vn_kv
    out_units, lost = [], []
    for u in units:
        path = paths.get(u['bus'])
        if path is None:
            lost.append(u)
            continue
        rev = list(reversed(path))  # unit ... poc
        steps = [i for i in range(len(rev) - 1) if abs(float(vn.at[rev[i]]) - float(vn.at[rev[i + 1]])) > 1e-6]
        if mv_override is not None:
            coll = mv_override
        elif float(vn.at[rev[0]]) < 1.0 and steps and steps[0] == 0:
            coll = rev[steps[1]] if len(steps) > 1 else poc   # LV unit: skip its unit transformer
        else:
            coll = rev[steps[0]] if steps else poc
        out_units.append(dict(u, collector=int(coll)))
    return out_units, lost


def _internal_buses(graph, collectors, unit_buses, poc):
    """Buses of the collector system: the MV collector buses and everything behind them."""
    import networkx as nx
    g = graph.copy()
    g.remove_nodes_from([b for b in collectors if b != poc] + ([poc] if poc in collectors else []))
    internal = set(b for b in collectors)
    for comp in nx.connected_components(g):
        if comp & set(unit_buses):
            internal |= comp
    if poc in internal and poc not in collectors:
        internal.discard(poc)
    return internal


def _nearby(net, params, warnings):
    out = []
    for k in range(1, MAX_NEARBY + 1):
        ref = str(params.get(f'nearby_{k}_bus') or '').strip()
        mw = _num(params.get(f'nearby_{k}_mw'), 0.0)
        if not ref or mw <= 0:
            continue
        b = _resolve_bus(net, ref)
        if b is None:
            warnings.append(f'Nearby plant {k}: its bus was not found in the diagram, so it is left out.')
            continue
        out.append({
            'key': k, 'bus': int(b), 'mw': mw,
            'mscr': max(_num(params.get(f'nearby_{k}_mscr'), 3.0), 0.1),
            'x_percent': max(_num(params.get(f'nearby_{k}_x_percent'), 15.0), 0.1),
            'label': f'Nearby plant {k} at {_bus_label(net, b)}',
        })
    return out


# =========================================================================== indices of one state
class _Ctx:
    """Everything that stays the same between network states."""

    def __init__(self, net, poc, units, collectors, nearby, plant_mw, sc_bus, devices=None,
                 wscr_limit=WSCR_REFERENCE):
        self.net = net
        self.poc = poc
        self.units = units
        self.collectors = collectors
        self.coll_p = {b: sum(u['rating'] for u in units if u['collector'] == b) for b in collectors}
        self.coll_pmw = {b: sum(u.get('p_mw', u['rating']) for u in units if u['collector'] == b) for b in collectors}
        self.plant_p_mw = sum(u.get('p_mw', u['rating']) for u in units)
        self.plant_s_mva = sum(u.get('s_mva', u['rating']) for u in units)
        self.nearby = nearby
        self.plant_mw = plant_mw
        self.sc_bus = sc_bus
        self.devices = list(devices or [])
        self.wscr_limit = wscr_limit
        buses = [poc] + list(collectors) + [u['bus'] for u in units] + [n['bus'] for n in nearby] + \
            [d['bus'] for d in self.devices]
        if sc_bus is not None:
            buses.append(sc_bus)
        seen = []
        for b in buses:
            if int(b) not in seen:
                seen.append(int(b))
        self.buses = seen


def _extended(ctx, st):
    """State matrix with the nearby plants' MV side appended (TB 671 Table 6.2 set-up)."""
    positions = [st.pos[n['bus']] for n in ctx.nearby]
    z_branch = [1j * (n['x_percent'] / 100.0) * st.base / n['mw'] for n in ctx.nearby]
    z, c, kv = _extend(st.z, st.c, st.kv, positions, z_branch)
    near_mv = list(range(st.z.shape[0], st.z.shape[0] + len(ctx.nearby)))
    return z, c, kv, near_mv


def _indices(ctx, st, z=None, c=None, kv=None, near_mv=None, detail=False):
    """All short-circuit ratios of one network state (optionally with added sources)."""
    if z is None:
        z, c, kv, near_mv = _extended(ctx, st)
    base = st.base
    net = ctx.net
    p_tot = ctx.plant_mw
    pos = st.pos
    out = {}

    # connection point
    ip = pos[ctx.poc]
    sk_poc = _sk(z, c, base, ip)
    zp = z[ip, ip]
    vn_poc = float(net.bus.at[ctx.poc, 'vn_kv'])
    zb_ohm = vn_poc * vn_poc / base
    out['poc'] = {
        'sk_mva': sk_poc, 'scr': sk_poc / p_tot if sk_poc else None,
        'r_ohm': zp.real * zb_ohm, 'x_ohm': zp.imag * zb_ohm,
        'x_over_r': zp.imag / zp.real if zp.real > 1e-12 else None,
        'angle_deg': math.degrees(math.atan2(zp.imag, zp.real)),
        'z_plant_pu': zp * p_tot / base,
    }

    # MV collector level: plant collector buses with their share, nearby plants' MV side
    mv_inj = [(pos[b], ctx.coll_p[b]) for b in ctx.collectors] + \
             [(near_mv[a], n['mw']) for a, n in enumerate(ctx.nearby)]
    mv_rows = []
    for b in ctx.collectors:
        i = pos[b]
        sk = _sk(z, c, base, i)
        mv_rows.append({
            'bus': b, 'sk_mva': sk, 'p_mw': ctx.coll_p[b],
            'scr_section': sk / ctx.coll_p[b] if sk and ctx.coll_p[b] > 0 else None,
            'escr': _escr(z, c, base, i, mv_inj),
        })
    sk_comp, _zc = _composite(z, c, base, [pos[b] for b in ctx.collectors] + list(near_mv))
    p_all = p_tot + sum(n['mw'] for n in ctx.nearby)
    escr_mv = [r['escr'] for r in mv_rows if r['escr'] is not None]
    out['mv'] = {
        'buses': mv_rows, 'composite_sk_mva': sk_comp,
        'cscr': sk_comp / p_all if sk_comp else None,
        'escr_min': min(escr_mv) if escr_mv else None,
    }
    mv_vals = [v for v in (out['mv']['cscr'], out['mv']['escr_min']) if v is not None]
    out['mv']['index'] = min(mv_vals) if mv_vals else None

    # turbine terminals: every unit shares the grid with all the others (and the nearby plants)
    u_inj = [(pos[u['bus']], u['rating']) for u in ctx.units] + \
            [(near_mv[a], n['mw']) for a, n in enumerate(ctx.nearby)]
    escrs = []
    for u in ctx.units:
        i = pos[u['bus']]
        escrs.append(_escr(z, c, base, i, u_inj))
    upos = [pos[u['bus']] for u in ctx.units]
    w = np.array([u['rating'] for u in ctx.units]) / p_tot
    z_uu = z[np.ix_(upos, upos)]
    z_agg = complex(w @ z_uu @ w)
    c_u = float(np.mean(c[upos]))
    valid = [e for e in escrs if e is not None]
    imin = int(np.argmin([e if e is not None else np.inf for e in escrs])) if valid else None
    out['wtg'] = {
        'scr_aggregate': c_u * base / (abs(z_agg) * p_tot) if abs(z_agg) > 0 else None,
        'escr_min': min(valid) if valid else None,
        'escr_mean': float(np.mean(valid)) if valid else None,
        'weakest_unit': imin,
        'z_agg_plant_pu': z_agg * p_tot / base,
    }
    if detail:
        out['wtg']['escr'] = escrs
        out['wtg']['sk'] = [_sk(z, c, base, pos[u['bus']]) for u in ctx.units]
        out['wtg']['wpif_sum'] = [
            (sum(abs(z[pos[u['bus']], j]) * p for j, p in u_inj) / abs(z[pos[u['bus']], pos[u['bus']]])
             - u['rating']) if abs(z[pos[u['bus']], pos[u['bus']]]) > 0 else None
            for u in ctx.units]

    # several plants: ESCR of each at its connection point and the WSCR (TB 671 6.2.5)
    if ctx.nearby:
        poc_inj = [(ip, p_tot)] + [(pos[n['bus']], n['mw']) for n in ctx.nearby]
        escr_poc = _escr(z, c, base, ip, poc_inj)
        plants = [{'label': 'This plant (connection point)', 'mw': p_tot, 'sk_mva': sk_poc,
                   'scr': sk_poc / p_tot if sk_poc else None, 'escr_poc': escr_poc,
                   'escr_mv': out['mv']['escr_min']}]
        for a, n in enumerate(ctx.nearby):
            i = pos[n['bus']]
            sk = _sk(z, c, base, i)
            plants.append({'label': n['label'], 'mw': n['mw'], 'sk_mva': sk,
                           'scr': sk / n['mw'] if sk else None,
                           'escr_poc': _escr(z, c, base, i, poc_inj),
                           'escr_mv': _escr(z, c, base, near_mv[a], mv_inj)})
        s_list = [p['sk_mva'] or 0.0 for p in plants]
        p_list = [p['mw'] for p in plants]
        wscr = sum(s * p for s, p in zip(s_list, p_list)) / (sum(p_list) ** 2)
        out['multi'] = {'plants': plants, 'wscr': wscr, 'escr_poc': escr_poc}
        poc_vals = [v for v in (escr_poc, wscr, out['poc']['scr']) if v is not None]
        out['poc']['index'] = min(poc_vals) if poc_vals else None
    else:
        out['multi'] = None
        out['poc']['index'] = out['poc']['scr']

    # NERC (2017) weighted SCR of the converter-based plants that interact, by MW and by MVA
    near_sk = [_sk(z, c, base, pos[n['bus']]) for n in ctx.nearby]
    g_mw = [(sk_poc, ctx.plant_p_mw)] + [(sk, n['mw']) for sk, n in zip(near_sk, ctx.nearby)]
    g_mva = [(sk_poc, ctx.plant_s_mva)] + [(sk, n.get('mva') or n['mw']) for sk, n in zip(near_sk, ctx.nearby)]
    dev_sk = [(_sk(z, c, base, pos[d['bus']]) if d['bus'] in pos else None) for d in ctx.devices]
    g_mva += [(sk, d['mva']) for sk, d in zip(dev_sk, ctx.devices) if sk is not None]
    g_mv = [(r['sk_mva'], ctx.coll_pmw.get(r['bus'], 0.0)) for r in mv_rows] + \
           [(_sk(z, c, base, near_mv[a]), n['mw']) for a, n in enumerate(ctx.nearby)]
    out['nerc'] = {
        'wscr_mw': nerc_wscr(g_mw), 'wscr_mva': nerc_wscr(g_mva), 'wscr_mv': nerc_wscr(g_mv),
        'p_max_mw': p_max_for_wscr(sk_poc, g_mw[1:], ctx.wscr_limit),
        'near_sk': near_sk, 'dev_sk': dev_sk,
    }
    return out


def _case_summary(ctx, label, kind, case, ind):
    net = ctx.net
    poc = ind['poc']
    mv = ind['mv']
    wtg = ind['wtg']
    row = {
        'label': label, 'kind': kind, 'case': case,
        'poc_sk_mva': _r(poc['sk_mva'], 1), 'poc_scr': _r(poc['scr'], 2), 'poc_index': _r(poc['index'], 2),
        'x_over_r': _r(poc['x_over_r'], 2), 'angle_deg': _r(poc['angle_deg'], 1),
        'mv_composite_sk_mva': _r(mv['composite_sk_mva'], 1), 'cscr': _r(mv['cscr'], 2),
        'mv_escr_min': _r(mv['escr_min'], 2), 'mv_index': _r(mv['index'], 2),
        'mv_buses': [{'bus': _bus_label(net, r['bus']), 'sk_mva': _r(r['sk_mva'], 1), 'p_mw': _r(r['p_mw'], 1),
                      'scr_section': _r(r['scr_section'], 2), 'escr': _r(r['escr'], 2)} for r in mv['buses']],
        'wtg_scr_aggregate': _r(wtg['scr_aggregate'], 2), 'wtg_escr_min': _r(wtg['escr_min'], 2),
        'wtg_escr_mean': _r(wtg['escr_mean'], 2),
        'poc_category': classify(poc['index'], POC_WEAK, POC_VERY_WEAK),
        'mv_category': classify(mv['index'], MV_WEAK, MV_VERY_WEAK),
    }
    if ind['multi']:
        row['wscr'] = _r(ind['multi']['wscr'], 2)
        row['escr_poc'] = _r(ind['multi']['escr_poc'], 2)
        row['plants'] = [{k: (_r(v, 2) if isinstance(v, float) else v) for k, v in p.items()} for p in ind['multi']['plants']]
    nerc = ind.get('nerc') or {}
    row['nerc_wscr_mw'] = _r(nerc.get('wscr_mw'), 2)
    row['nerc_wscr_mva'] = _r(nerc.get('wscr_mva'), 2)
    row['nerc_wscr_mv'] = _r(nerc.get('wscr_mv'), 2)
    row['nerc_p_max_mw'] = _r(nerc.get('p_max_mw'), 1)
    row['category'] = _worst(row['poc_category'], row['mv_category'])
    return row


# =========================================================================== outages
def _outage_candidates(work, internal, poc):
    """Credible outages on the grid side and in the export system (not inside the collector system)."""
    out = []
    for table in ('line', 'trafo', 'trafo3w', 'impedance'):
        if table not in work or not len(work[table]):
            continue
        df = work[table]
        cols = {'line': ('from_bus', 'to_bus'), 'trafo': ('hv_bus', 'lv_bus'),
                'trafo3w': ('hv_bus', 'mv_bus', 'lv_bus'), 'impedance': ('from_bus', 'to_bus')}[table]
        for idx, row in df.iterrows():
            if not bool(row.get('in_service', True)):
                continue
            buses = {int(row[cname]) for cname in cols}
            if buses <= internal:
                continue
            par = int(_num(row.get('parallel'), 1)) if 'parallel' in df.columns else 1
            out.append((table, int(idx), par))
    if 'gen' in work and len(work.gen):
        for idx, row in work.gen.iterrows():
            if bool(row.get('in_service', True)):
                out.append(('gen', int(idx), 1))
    if len(work.ext_grid) and int(work.ext_grid.in_service.astype(bool).sum()) > 1:
        for idx, row in work.ext_grid.iterrows():
            if bool(row.get('in_service', True)):
                out.append(('ext_grid', int(idx), 1))
    return out


def _element_label(net, table, idx):
    kind = {'line': 'Line', 'trafo': 'Transformer', 'trafo3w': 'Three-winding transformer',
            'impedance': 'Impedance', 'gen': 'Generator', 'ext_grid': 'External Grid'}[table]
    name = _friendly(net, net[table].at[idx, 'name'])
    if not name or name in ('nan', 'None'):
        name = f'{kind} {idx}'
    if table in ('line', 'impedance'):
        a, b = net[table].at[idx, 'from_bus'], net[table].at[idx, 'to_bus']
        return f'{kind} "{name}" ({_bus_label(net, a)} – {_bus_label(net, b)})'
    if table == 'trafo':
        return f'{kind} "{name}" ({_bus_label(net, net.trafo.at[idx, "hv_bus"])} – {_bus_label(net, net.trafo.at[idx, "lv_bus"])})'
    return f'{kind} "{name}"'


def _connected(graph, work, poc, collectors):
    import networkx as nx
    sources = set()
    for table in ('ext_grid', 'gen'):
        if table in work and len(work[table]):
            df = work[table]
            sources |= {int(b) for b in df.bus[df.in_service.astype(bool)]}
    if poc not in graph:
        return False
    comp = nx.node_connected_component(graph, poc)
    return bool(comp & sources) and all(b in comp for b in collectors)


_ELEMENT_BUSES = {'line': ('from_bus', 'to_bus'), 'trafo': ('hv_bus', 'lv_bus'),
                  'trafo3w': ('hv_bus', 'mv_bus', 'lv_bus'), 'impedance': ('from_bus', 'to_bus'),
                  'gen': ('bus',), 'ext_grid': ('bus',)}


def _run_outages(ctx, work, graph, internal, warnings):
    """Outage cases that keep the plant connected; radial elements and dead ends are listed apart."""
    import networkx as nx
    cands = _outage_candidates(work, internal, ctx.poc)
    radial, states = [], []
    stubs = 0
    reach = nx.node_connected_component(graph, ctx.poc)
    sources = set()
    for table in ('ext_grid', 'gen'):
        if table in work and len(work[table]):
            df = work[table]
            sources |= {int(b) for b in df.bus[df.in_service.astype(bool)]}
    cands = [c for c in cands if {int(work[c[0]].at[c[1], col]) for col in _ELEMENT_BUSES[c[0]]} & reach]
    if len(cands) > MAX_OUTAGES:
        warnings.append(f'{len(cands)} outages are possible; the first {MAX_OUTAGES} are calculated.')
        cands = cands[:MAX_OUTAGES]
    for table, idx, par in cands:
        label = _element_label(ctx.net, table, idx)
        g = graph
        one_circuit = table in ('line', 'trafo') and par >= 2
        if one_circuit:
            label = f'One circuit of {label}'
            work[table].at[idx, 'parallel'] = par - 1
        else:
            work[table].at[idx, 'in_service'] = False
            if table in ('line', 'trafo', 'trafo3w', 'impedance'):
                g = graph.copy()
                g.remove_edges_from([e for e in g.edges(keys=True) if e[2][0] == table and int(e[2][1]) == idx])
        try:
            if not _connected(g, work, ctx.poc, ctx.collectors):
                radial.append(label)
                continue
            if g is not graph:
                # a dead end (auxiliary supply, a feeder with no source) does not change the fault level
                cut_off = reach - nx.node_connected_component(g, ctx.poc)
                if cut_off and not (cut_off & sources):
                    stubs += 1
                    continue
            try:
                st = _State(work, 'min', ctx.buses)
                if not all(st.has(b) for b in ctx.buses):
                    radial.append(label)
                    continue
                states.append((label, st))
            except Exception as exc:  # noqa: BLE001 - one bad outage must not stop the study
                warnings.append(f'Outage of {label} could not be calculated ({exc}).')
        finally:
            if one_circuit:
                work[table].at[idx, 'parallel'] = par
            else:
                work[table].at[idx, 'in_service'] = True
    return states, radial, len(cands), stubs


def _grid_n1_state(ctx, work, params, warnings):
    """Grid-side N-1 from the TSO data: the External Grid at the minimum fault level it keeps after the worst
    credible outage in the grid. The outages in the model (export system, nearby grid) stay at the intact value."""
    sk = _num(params.get('sk_n1_mva'), None)
    if sk is None or sk <= 0:
        return None
    target = _grid_target(work, params)
    if target is None:
        return None
    if 's_sc_min_mva' not in work.ext_grid.columns:
        work.ext_grid['s_sc_min_mva'] = np.nan
    old = work.ext_grid.at[target, 's_sc_min_mva']
    intact = _num(old, None)
    if intact is not None and sk > intact:
        warnings.append(f'The N-1 minimum short-circuit power ({sk:,.0f} MVA) is above the intact minimum '
                        f'({intact:,.0f} MVA); check the TSO data.')
    work.ext_grid.at[target, 's_sc_min_mva'] = sk
    try:
        st = _State(work, 'min', ctx.buses)
        if not all(st.has(b) for b in ctx.buses):
            return None
        return (f'grid side, S"k min {sk:,.0f} MVA (N-1 from the TSO)', st)
    except Exception as exc:  # noqa: BLE001 - the intact cases still stand
        warnings.append(f'The grid N-1 case could not be calculated ({exc}).')
        return None
    finally:
        work.ext_grid.at[target, 's_sc_min_mva'] = old


# =========================================================================== fault level allocation
def _allocation(ctx, st, plant_mscr):
    """Available fault level (TB 671 6.6): NSG as sources behind their effective impedance."""
    z, c, base = st.z, st.c, st.base
    nsg = [{'label': 'This plant (proposed)', 'bus': ctx.poc, 's': ctx.plant_mw, 'mscr': plant_mscr, 'new': True}] + \
          [{'label': n['label'] + ' (existing)', 'bus': n['bus'], 's': n['mw'], 'mscr': n['mscr'], 'new': False}
           for n in ctx.nearby]

    def adm(item, s):
        i = st.pos[item['bus']]
        s_eff = item['mscr'] * s
        if s_eff <= 0:
            return None
        ang = np.angle(z[i, i])
        mag = c[i] * base / s_eff
        return 1.0 / (mag * np.exp(1j * ang))

    def levels(with_new, s_new):
        pos, ys = [], []
        for item in nsg:
            if item['new'] and not with_new:
                continue
            y = adm(item, s_new if item['new'] else item['s'])
            if y is None:
                continue
            pos.append(st.pos[item['bus']])
            ys.append(y)
        # several plants on one bus: add their admittances
        merged = {}
        for p, y in zip(pos, ys):
            merged[p] = merged.get(p, 0) + y
        z2 = _with_sources(z, list(merged), list(merged.values()))
        return z2

    sg = {it['label']: _sk(z, c, base, st.pos[it['bus']]) for it in nsg}

    def table(with_new, s_new):
        z2 = levels(with_new, s_new)
        rows = []
        for it in nsg:
            i = st.pos[it['bus']]
            s_sg = sg[it['label']]
            s_all = _sk(z2, c, base, i)
            diff = (s_all - s_sg) if (s_all is not None and s_sg is not None) else None
            rating = (s_new if with_new else None) if it['new'] else it['s']
            rows.append({'label': it['label'], 'bus': _bus_label(ctx.net, it['bus']),
                         'rating_mva': _r(rating, 1), 'mscr': it['mscr'],
                         'sg_mva': _r(s_sg, 1), 'sg_nsg_mva': _r(s_all, 1), 'reduction_mva': _r(diff, 1),
                         'afl_mva': _r(s_sg - diff if diff is not None else None, 1)})
        return rows

    before = table(False, 0.0)
    after = table(True, ctx.plant_mw)

    def min_afl(s_new):
        rows = table(True, s_new)
        vals = [r['afl_mva'] for r in rows if r['afl_mva'] is not None]
        return min(vals) if vals else None, rows

    # the largest plant (same technology) before the fault level runs out at one connection point
    lo, hi = 0.0, max((sg[nsg[0]['label']] or 0.0) / max(plant_mscr, 0.1) * 1.5, 1.0)
    f_lo, _ = min_afl(lo)
    max_cap, limiting = None, None
    if f_lo is not None and f_lo > 0:
        for _ in range(60):
            f_hi, _rows = min_afl(hi)
            if f_hi is not None and f_hi <= 0:
                break
            hi *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            f_mid, _rows = min_afl(mid)
            if f_mid is not None and f_mid > 0:
                lo = mid
            else:
                hi = mid
        max_cap = lo
        _f, rows = min_afl(max_cap)
        limiting = min(rows, key=lambda r: r['afl_mva'] if r['afl_mva'] is not None else 1e18)['label']
    elif f_lo is not None:
        max_cap = 0.0
        limiting = min(before, key=lambda r: r['afl_mva'] if r['afl_mva'] is not None else 1e18)['label']
    afl_poc_after = after[0]['afl_mva']
    return {
        'plant_mscr': plant_mscr, 'before': before, 'after': after,
        'max_capacity_mva': _r(max_cap, 1), 'limiting': limiting,
        'margin_mva': _r(afl_poc_after, 1),
        'ok': (min([r['afl_mva'] for r in after if r['afl_mva'] is not None] or [0]) >= 0),
    }


# =========================================================================== synchronous condenser
def _sc_sizing(ctx, states, params, wtg_min, base_states_ext):
    """Smallest synchronous condenser that lifts every index above the thresholds (TB 671 7.3.3)."""
    xd = max(_num(params.get('sync_xd_pu'), 0.15), 0.01)
    xt = max(_num(params.get('sync_xt_pu'), 0.10), 0.0)
    h = max(_num(params.get('sync_h_s'), 1.5), 0.0)
    bus = ctx.sc_bus
    if bus is None:
        return None
    targets = [('very_weak', POC_VERY_WEAK, MV_VERY_WEAK), ('weak', POC_WEAK, MV_WEAK)]

    def indices_with(st, ext, s_mva):
        z, c, kv, near_mv = ext
        if s_mva > 0:
            i = st.pos[bus]
            ang_z = 1j * (xd + xt) * st.base / s_mva
            z = _with_sources(z, [i], [1.0 / ang_z])
        return _indices(ctx, st, z, c, kv, near_mv)

    def worst(s_mva):
        poc, mv, wtg = math.inf, math.inf, math.inf
        for (st, ext) in zip(states, base_states_ext):
            ind = indices_with(st, ext, s_mva)
            poc = min(poc, ind['poc']['index'] or 0.0)
            mv = min(mv, ind['mv']['index'] or 0.0)
            wtg = min(wtg, ind['wtg']['escr_min'] or 0.0)
        return poc, mv, wtg

    p = ctx.plant_mw
    now = worst(0.0)
    hi_cap = 20.0 * p
    at_cap = worst(hi_cap)

    def need(check):
        if check(now):
            return 0.0
        if not check(at_cap):
            return None
        lo, hi = 0.0, hi_cap
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if check(worst(mid)):
                hi = mid
            else:
                lo = mid
        return hi

    out = []
    for name, poc_t, mv_t in targets:
        per = {
            'poc': need(lambda v: v[0] >= poc_t),
            'mv': need(lambda v: v[1] >= mv_t),
            'wtg': need(lambda v: v[2] >= wtg_min),
        }
        vals = list(per.values())
        total = None if any(v is None for v in vals) else max(vals)
        after = worst(total) if total else now
        out.append({
            'target': name, 'poc_target': poc_t, 'mv_target': mv_t, 'wtg_target': wtg_min,
            'required_mva': _r(total, 1),
            'by_criterion': {k: _r(v, 1) for k, v in per.items()},
            'reachable': total is not None,
            'after': {'poc': _r(after[0], 2), 'mv': _r(after[1], 2), 'wtg': _r(after[2], 2)},
            'inertia_mws': _r(total * h, 0) if total else None,
        })
    return {
        'bus': _bus_label(ctx.net, bus), 'xd_pu': xd, 'xt_pu': xt, 'h_s': h,
        'now': {'poc': _r(now[0], 2), 'mv': _r(now[1], 2), 'wtg': _r(now[2], 2)},
        'targets': out,
    }


# =========================================================================== study plan
STUDIES = {
    'short_circuit': ('Short Circuit', 'shortCircuitCalculation'),
    'pq': ('Grid Code P-Q', 'gridCodePqCalculation'),
    'vq': ('Grid Code U-Q', 'gridCodeVqCalculation'),
    'pv': ('Voltage Stability Margin (P-V Curves)', 'voltageStabilityPandaPower'),
    'contingency': ('Contingency Analysis', 'contingencyAnalysisPandaPower'),
    'transient': ('Transient Stability', 'transientStabilityAndes'),
    'eigen': ('Eigenvalue Analysis', 'eigenvalueAnalysisAndes'),
    'harmonic': ('Harmonic Analysis', 'harmonicAnanalysis'),
    'gfm': ('Grid-Forming STATCOM Sizing', 'gridFormingStatcomSizing'),
}


def _study_plan(category, flags):
    def item(key, why, priority, study=None, tb='', ref=None):
        title, action = STUDIES.get(study, (None, None)) if study else (None, None)
        return {'key': key, 'why': why, 'priority': priority, 'study': title, 'action': action, 'tb': tb,
                'ref': ref or (f'TB 671 {tb}' if tb else 'TB 671')}

    weak = category in ('weak', 'very_weak')
    very = category == 'very_weak'
    plan = []
    if very:
        plan.append(item('models', 'Very weak connection: consult the model provider and the turbine manufacturer, use '
                         'manufacturer-specific models, check the RMS models against EMT models before any '
                         'connection study, tune the controls with the manufacturer and examine mitigation.',
                         'required', None, '7.4, Fig. 7-16'))
    elif weak:
        plan.append(item('models', 'Weak connection: consult the model provider and the turbine manufacturer and use '
                         'detailed (not generic) RMS models for the stability studies.',
                         'required', None, '7.4, Fig. 7-16'))
    else:
        plan.append(item('models', 'Strong connection: generic models are acceptable for the stability studies.',
                         'info', None, 'Fig. 7-16'))
    plan.append(item('fault_ride_through', 'Fault ride-through and fault recovery with the plant controls; weak grids '
                     'give slow voltage recovery and, at very low SCR, loss of synchronism of the converter PLL.',
                     'required' if weak else 'recommended', 'transient', '5.3, 5.4, 7.2.4'))
    ss = flags.get('ss') or {}
    ss_bad = ss.get('status') in ('unstable', 'low_damping', 'no_operating_point')
    ss_why = 'Control interaction and oscillatory modes of the converters, the plant controller and nearby plants ' \
             '(gain and phase margin fall with the SCR).'
    if ss.get('sentence'):
        ss_why += ' Screening: ' + ss['sentence']
    plan.append(item('small_signal', ss_why,
                     'required' if (very or ss_bad) else ('recommended' if weak else 'optional'), 'eigen', '5.5, 7.1.7',
                     ref='TB 671 5.5, 7.1.7; TB 928' if ss else None))
    plan.append(item('voltage_control', 'Reactive power capability and voltage control at the connection point; '
                     'in a weak grid the voltage moves strongly with P and Q.',
                     'required', 'pq', '7.2.2'))
    plan.append(item('voltage_control_vq', 'Reactive power over the voltage range (U-Q).', 'recommended', 'vq', '7.2.2'))
    plan.append(item('voltage_stability', 'Transfer limit and voltage stability margin with P-V curves; collapse can '
                     'occur inside the normal voltage band in a compensated weak grid.',
                     'required' if flags.get('pmax_low') else ('recommended' if weak else 'optional'), 'pv', '6.4, 7.1.4'))
    plan.append(item('outages', 'Credible outages: thermal and voltage limits with elements out of service.',
                     'recommended', 'contingency', '6.2.3'))
    plan.append(item('harmonics', 'Harmonics and resonances (long AC cables and shunt reactors move the resonance '
                     'towards low orders). Harmonic stability of the converters needs the detailed network and the '
                     'converter impedances over frequency: aggregated plant models are not valid above about 500 Hz.',
                     'recommended', 'harmonic', 'Fig. 7-16', ref='TB 671 Fig. 7-16; TB 928'))
    plan.append(item('fault_levels', 'Fault levels with the converter contribution for protection settings.',
                     'recommended', 'short_circuit', '6.2.2'))
    if flags.get('rocof_weak') or flags.get('mitigation') or ss.get('gfm_helps'):
        why = ('Grid-forming support (synthetic inertia, voltage source behaviour) from a STATCOM with energy '
               'storage, as an alternative or addition to a synchronous condenser.')
        if ss.get('gfm_sentence'):
            why += ' ' + ss['gfm_sentence']
        plan.append(item('grid_forming', why, 'recommended', 'gfm', '7.3.2 to 7.3.4',
                         ref='TB 671 7.3.2 to 7.3.4; TB 928' if ss.get('gfm_helps') else None))
    wscr_low = flags.get('wscr_low')
    emt_why = ('Temporary overvoltages, sub-synchronous interaction and device interaction need EMT '
               'simulation with the manufacturer models.' if weak else
               'Temporary overvoltages and sub-synchronous interaction as needed (EMT).')
    if ss_bad:
        emt_why = ('The small-signal screening finds a poorly damped or unstable control mode: confirm it with EMT '
                   'models of the manufacturer. ' + emt_why)
    if wscr_low:
        emt_why = (f"The weighted SCR is below {flags.get('wscr_limit', WSCR_REFERENCE):g}: NERC and ERCOT use "
                   'detailed EMT models of the plants there, as RMS models may not show the controls '
                   'interacting. ' + emt_why)
    refs = ['TB 671 4.6, Fig. 7-16'] + (['NERC 2017'] if wscr_low else []) + (['TB 928'] if ss_bad else [])
    plan.append(item('emt', emt_why, 'required' if (very or wscr_low or ss_bad) else 'optional', None,
                     '4.6, Fig. 7-16', ref='; '.join(refs) if len(refs) > 1 else None))
    return plan


SS_CONFIG_TEXT = {'none': 'the plant alone', 'gfl': 'the plant with a grid-following STATCOM',
                  'gfm': 'the plant with a grid-forming STATCOM'}


def _ss_status(cfg, target_percent):
    a = cfg['at_check']
    if not a.get('equilibrium', True):
        return 'no_operating_point'
    if not a.get('stable'):
        return 'unstable'
    if a.get('min_zeta_percent') is not None and a['min_zeta_percent'] < target_percent:
        return 'low_damping'
    return 'ok'


SS_CONFIG_TEXT_PLURAL = {'gfl': 'the plant with grid-following STATCOMs',
                         'gfm': 'the plant with grid-forming STATCOMs'}


def _hz(value):
    """A mode frequency with one decimal as the results dialog prints it: from the value of the output (two
    decimals), halves rounded up, so the sentence and the table give the same number."""
    from decimal import Decimal, ROUND_HALF_UP
    return f"{Decimal(repr(round(float(value), 2))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):f}"


def _ss_sentence(cfg, scr, target_percent, f_max, several=False):
    a = cfg['at_check']
    who = (SS_CONFIG_TEXT_PLURAL.get(cfg['key']) if several else None) or SS_CONFIG_TEXT.get(cfg['key'], cfg['key'])
    w = a.get('worst')
    if cfg['status'] == 'no_operating_point':
        return f"At SCR {scr:.2f} {who} has no operating point at full output ({a.get('why') or 'no load flow solution'})."
    if cfg['status'] == 'unstable':
        u = a.get('unstable_mode') or {}
        kind = f"a mode at {_hz(u['f_hz'])} Hz" if u.get('f_hz') and u['f_hz'] >= 0.05 else 'a non-oscillatory mode'
        text = f"At SCR {scr:.2f} {who} is unstable: {kind} grows ({u.get('text') or 'controls'})."
        if u.get('above_range'):
            text += ' It lies above the range of the aggregated model, so check it with the detailed network.'
        need = (cfg.get('stability') or {}).get('scr_needed')
        if need:
            text += f' It needs an SCR of {need:.2f} or more.'
        return text
    if w is None:
        return f"At SCR {scr:.2f} {who} is stable and has no oscillatory mode up to {f_max:g} Hz."
    if cfg['status'] == 'low_damping':
        return (f"At SCR {scr:.2f} {who} is stable, but its least damped mode, {_hz(w['f_hz'])} Hz ({w['text']}), has "
                f"{w['zeta_percent']:.1f} % damping, below the {target_percent:g} % target.")
    return (f"At SCR {scr:.2f} {who} is stable; the least damped mode is {_hz(w['f_hz'])} Hz at "
            f"{w['zeta_percent']:.1f} % damping ({w['text']}).")


def _small_signal(ctx, st, ind_min, params, f0, scr_low):
    """TB 928 small-signal screening of the plant (system intact, minimum fault level, grid scaled over SCR)."""
    import small_signal_tb928_electrisim as ss
    net = ctx.net
    groups = []
    for b in ctx.collectors:
        us = [u for u in ctx.units if u['collector'] == b]
        members = [(u['bus'], u.get('s_mva') or u['rating']) for u in us]
        s = sum(m[1] for m in members)
        p = sum(min(u.get('p_mw', u['rating']), u.get('s_mva') or u['rating']) for u in us)
        if s <= 0:
            continue
        groups.append({'name': f'Turbines at {_bus_label(net, b)}', 'bus': b, 'members': members, 's_mva': s,
                       'p_mw': p, 'units': len(us)})
    if not groups:
        raise _StudyError('the turbines have no rating')
    plant_p = sum(g['p_mw'] for g in groups)

    ss_mva = _num(params.get('ss_statcom_mva'), 0.0)
    stat = [d for d in ctx.devices if d['kind'] == 'STATCOM' and d['bus'] in st.pos]

    def _coupling(d, s_mva):
        # the coupling reactance of the STATCOM in the model, in ohms, on the rating used here: a rating typed in
        # the dialog is a larger (or smaller) converter with the same reactance, as in the sizing and the EMT test
        idx = d.get('index')
        if idx is not None and 'ssc' in net and idx in net.ssc.index:
            row = net.ssc.loc[idx]
            vn = float(net.bus.at[d['bus'], 'vn_kv'])
            z_base = vn * vn / s_mva
            x_c = abs(_num(row.get('x_ohm'), 0.0))
            r_c = abs(_num(row.get('r_ohm'), 0.0))
            if x_c > 0:
                return complex(r_c if r_c > 0 else x_c / 50.0, x_c) / z_base
        return None

    if len(stat) > 1:
        # Every STATCOM is a port of its own; a rating typed in the dialog is their total, split by rating.
        total = sum(d['mva'] for d in stat)
        statcoms, seen = [], {}
        for d in stat:
            name = d['name']
            seen[name] = seen.get(name, 0) + 1
            if seen[name] > 1:
                name = f'{name} ({seen[name]})'
            s_unit = ss_mva * d['mva'] / total if ss_mva > 0 else d['mva']
            statcoms.append({'name': name, 'bus': d['bus'], 's_mva': s_unit,
                             'zc': _coupling(d, s_unit) or ss.STATCOM_COUPLING_PU, 'assumed': False})
    elif stat:
        d = max(stat, key=lambda it: it['mva'])
        s_unit = ss_mva if ss_mva > 0 else d['mva']
        statcoms = [{'name': d['name'], 'bus': d['bus'], 's_mva': s_unit,
                     'zc': _coupling(d, s_unit) or ss.STATCOM_COUPLING_PU, 'assumed': False}]
    else:
        statcoms = [{'name': 'STATCOM (assumed)', 'bus': ctx.poc, 's_mva': ss_mva if ss_mva > 0 else 0.2 * plant_p,
                     'zc': ss.STATCOM_COUPLING_PU, 'assumed': True}]
    statcom = statcoms[0]
    n_stat = len(statcoms)
    stat_mva = sum(s['s_mva'] for s in statcoms)

    q_mode = 'v' if str(params.get('ss_q_mode') or 'q').strip().lower().startswith('v') else 'q'
    pll_hz = min(max(_num(params.get('ss_pll_hz'), 15.0), 1.0), 60.0)
    target_percent = min(max(_num(params.get('ss_target_zeta_percent'), 5.0), 0.5), 30.0)
    h_gfm = min(max(_num(params.get('ss_gfm_h_s'), 2.0), 0.5), 20.0)
    scr_case = ind_min['poc']['scr']
    if not scr_case:
        raise _StudyError('the fault level at the connection point is not known')
    scr_user = _num(params.get('ss_scr'), 0.0)
    scr_check = scr_user if scr_user > 0 else (scr_low if scr_low else scr_case)
    scr_check = max(scr_check, 0.2)

    sc = ss.PlantScreening(st.z, st.pos, st.base, ctx.poc, scr_case, groups, statcom if n_stat == 1 else statcoms, f0,
                           q_mode=q_mode, pll_hz=pll_hz, h_gfm=h_gfm, target_zeta=target_percent / 100.0,
                           scr_check=scr_check)
    res = sc.run()
    for cfg in res['configs']:
        cfg['status'] = _ss_status(cfg, target_percent)
        cfg['sentence'] = _ss_sentence(cfg, scr_check, target_percent, ss.F_MAX_HZ, several=n_stat > 1)
    by = {cfg['key']: cfg for cfg in res['configs']}
    plant = by['none']['status']
    gfm = by.get('gfm')
    rating = res.get('gfm_rating') or {}
    gfm_helps = plant != 'ok' and gfm is not None and gfm['status'] == 'ok'
    gfm_sentence = None
    in_all = '' if n_stat == 1 else ' in all'
    if gfm is not None and plant != 'ok':
        if gfm['status'] == 'ok':
            who = 'a grid-forming STATCOM' if n_stat == 1 else f'{n_stat} grid-forming STATCOMs'
            does = 'stabilises' if n_stat == 1 else 'stabilise'
            gfm_sentence = (f"In the small-signal screening {who} of {stat_mva:.0f} MVA{in_all} "
                            f"{does} the plant at SCR {scr_check:.2f}")
            parts = []
            for key, low, what in (('stable_from_mva', 'stable_below_sweep', 'keeps it stable'),
                                   ('target_from_mva', 'target_below_sweep',
                                    f"reaches the {target_percent:g} % damping target")):
                if rating.get(key) is not None:
                    parts.append(f"even {rating[key]:.0f} MVA{in_all} {what}" if rating.get(low)
                                 else f"{rating[key]:.0f} MVA{in_all} or more {what}")
            if parts:
                gfm_sentence += '; ' + ' and '.join(parts)
            gfm_sentence += '.'
        elif rating.get('stable_from_mva') is not None:
            who = 'A grid-forming STATCOM' if n_stat == 1 else f'{n_stat} grid-forming STATCOMs'
            gfm_sentence = (f"{who} of {rating['stable_from_mva']:.0f} MVA{in_all} or more keep"
                            f"{'s' if n_stat == 1 else ''} the plant stable at SCR {scr_check:.2f}.")
            gfm_helps = True
    vn_st = float(net.bus.at[statcom['bus'], 'vn_kv'])

    def _join(words):
        words = list(dict.fromkeys(words))
        return words[0] if len(words) == 1 else ', '.join(words[:-1]) + ' and ' + words[-1]

    units_out = [{'name': s['name'], 'bus': _bus_label(net, s['bus']), 's_mva': _r(s['s_mva'], 1),
                  'r_coupling_pu': _r(s['zc'].real, 4), 'x_coupling_pu': _r(s['zc'].imag, 4)} for s in statcoms]
    res.update({
        'status': plant,
        'sentence': by['none']['sentence'],
        'gfm_helps': gfm_helps,
        'gfm_sentence': gfm_sentence,
        'scr_check_source': 'dialog' if scr_user > 0 else ('lowest' if scr_low and abs(scr_low - scr_case) > 0.01 * scr_case + 0.005
                                                           else 'intact'),
        'groups': [{'name': g['name'], 'bus': _bus_label(net, g['bus']), 'units': g['units'],
                    's_mva': _r(g['s_mva'], 1), 'p_mw': _r(g['p_mw'], 1)} for g in groups],
        'statcom': {'name': _join([u['name'] for u in units_out]), 'bus': _join([u['bus'] for u in units_out]),
                    'vn_kv': vn_st, 's_mva': _r(stat_mva, 1), 'assumed': statcom['assumed'],
                    'r_coupling_pu': _r(statcom['zc'].real, 4), 'x_coupling_pu': _r(statcom['zc'].imag, 4),
                    'h_s': h_gfm, 'count': n_stat, 'units': units_out},
        'control': {'q_mode': q_mode, 'pll_hz': pll_hz, 'current_control_hz': sc.cc_hz,
                    'filter_r_pu': ss.TURBINE_FILTER_PU.real, 'filter_x_pu': ss.TURBINE_FILTER_PU.imag,
                    'q_limit_pu': ss.Q_LIMIT_PU},
        'f_max_hz': ss.F_MAX_HZ,
        'x_over_r': _r(sc.zg_case.imag / sc.zg_case.real, 2) if sc.zg_case.real > 1e-12 else None,
    })
    return res


# =========================================================================== study
def _study(in_data, x):
    import pandapower_electrisim as pe

    params = in_data[x]
    f0 = 60.0 if abs(_num(params.get('frequency'), 50.0) - 60.0) < 1 else 50.0
    warnings, notes = [], []
    net = _build_net(in_data, x, f0)
    not_ready = pe.network_not_ready_message(net, 'Weak grid connection (TB 671)', needs='source')
    if not_ready:
        raise _StudyError(not_ready)
    if not len(net.ext_grid) and not len(net.gen):
        raise _StudyError('Weak grid connection (TB 671) needs an External Grid or a synchronous Generator: the fault '
                          'level of the grid comes from them.')
    grid_info = _apply_grid_override(net, params, warnings)
    for case in ('min', 'max'):
        without = pe.sc_case_missing_grid_power(net, case)
        if without:
            names = {str(e.get('name')): e.get('userFriendlyName') for e in in_data.values() if isinstance(e, dict)}
            raise _StudyError(pe.missing_grid_power_message(
                [str(names.get(n) or n) for n in without], case, 'The weak grid study',
                way_out=', or type it in this dialog' if len(net.ext_grid) == 1 else ''))

    units, base_kind = _units(net, params)

    # connection point
    poc = _resolve_bus(net, params.get('poc_bus_id'))
    poc_source = 'chosen in the dialog'
    if poc is None:
        poc, poc_source = _default_poc(net, in_data)
    if poc is None:
        raise _StudyError('Choose the connection point (bus) of the plant in the dialog.')

    # WECC power flow equivalent of the collector system (optional)
    wecc = None
    agg_mode = str(params.get('aggregation') or '').strip().lower()
    if agg_mode in ('collector', 'feeder'):
        import wecc_aggregation_electrisim as wa
        try:
            agg = wa.aggregate(net, poc, mode=agg_mode, f0=f0)
        except wa.AggregationError as exc:
            warnings.append(f'The WECC equivalent of the collector system could not be built ({exc}), so the study '
                            'uses the detailed model.')
        except Exception as exc:  # noqa: BLE001 - the detailed model still works
            warnings.append(f'The WECC equivalent of the collector system failed ({exc}), so the study uses the '
                            'detailed model.')
        else:
            net = agg['net']
            wecc = agg['summary']
            units, base_kind = _units(net, params)

    work_min = _prepare_sc(net, 'min')
    work_max = _prepare_sc(net, 'max')
    graph = _graph(work_min)
    mv_override = _resolve_bus(net, params.get('mv_bus_id')) if str(params.get('mv_bus_id') or '').strip() else None
    units, lost = _collectors(net, graph, poc, units, mv_override)
    if lost:
        warnings.append(f'{len(lost)} generating unit(s) are not connected to the connection point and are left out.')
    if not units:
        raise _StudyError('No Static Generator or Wind Turbine is connected to the chosen connection point. '
                          'Check the connection point and the switches.')
    plant_mw = sum(u['rating'] for u in units)
    collectors = []
    for u in units:
        if u['collector'] not in collectors:
            collectors.append(u['collector'])
    internal = _internal_buses(graph, collectors, [u['bus'] for u in units], poc)
    nearby = _nearby(net, params, warnings)
    nerc_notes = []
    names = {str(e.get('name')): str(e.get('userFriendlyName') or e.get('name'))
             for e in in_data.values() if isinstance(e, dict) and e.get('name')}
    devices = _reactive_devices(net, nerc_notes, names)
    try:
        import networkx as nx
        reach = nx.node_connected_component(graph, poc)
        devices = [d for d in devices if d['bus'] in reach]   # only what shares the grid with the plant
    except Exception:  # noqa: BLE001
        devices = []
    wscr_limit = max(_num(params.get('wscr_limit'), WSCR_REFERENCE), 0.1)

    sc_where = str(params.get('sync_location') or 'mv').strip()
    if sc_where == 'poc':
        sc_bus = poc
    elif sc_where == 'mv':
        sc_bus = max(collectors, key=lambda b: sum(u['rating'] for u in units if u['collector'] == b))
    else:
        sc_bus = _resolve_bus(net, sc_where)
        if sc_bus is None:
            sc_bus = collectors[0]
    ctx = _Ctx(net, poc, units, collectors, nearby, plant_mw, sc_bus, devices, wscr_limit)

    # intact system
    st_min = _State(work_min, 'min', ctx.buses)
    st_max = _State(work_max, 'max', ctx.buses)
    missing = [b for b in ctx.buses if not st_min.has(b)]
    if missing:
        raise _StudyError('Some buses of the plant are not supplied from the grid (' +
                          ', '.join(_bus_label(net, b) for b in missing[:4]) + '). Check the switches and the connection point.')
    ind_min = _indices(ctx, st_min, detail=True)
    ind_max = _indices(ctx, st_max)
    cases = [_case_summary(ctx, 'System intact, minimum fault level', 'intact', 'min', ind_min),
             _case_summary(ctx, 'System intact, maximum fault level', 'intact', 'max', ind_max)]

    # outages
    outages_enabled = _flag(params.get('outages'), True)
    outage_states, radial, n_cands, n_stubs = [], [], 0, 0
    if outages_enabled:
        outage_states, radial, n_cands, n_stubs = _run_outages(ctx, work_min, graph, internal, warnings)
    grid_n1 = _grid_n1_state(ctx, work_min, params, warnings)
    if grid_n1 is not None:
        outage_states.insert(0, grid_n1)    # first, so the outage rows and states keep the same order
        n_cands += 1
    for label, st in outage_states:
        cases.append(_case_summary(ctx, f'Outage: {label}', 'outage', 'min', _indices(ctx, st)))

    # classification: weakest of the intact minimum and the outage cases (TB 671 6.2.6)
    governing_cases = [c for c in cases if c['case'] == 'min']

    def lowest(key):
        vals = [(c[key], c['label']) for c in governing_cases if c.get(key) is not None]
        return min(vals) if vals else (None, None)

    poc_low, poc_case = lowest('poc_index')
    mv_low, mv_case = lowest('mv_index')
    wtg_low, wtg_case = lowest('wtg_escr_min')
    poc_cat = classify(poc_low, POC_WEAK, POC_VERY_WEAK)
    mv_cat = classify(mv_low, MV_WEAK, MV_VERY_WEAK)
    category = _worst(poc_cat, mv_cat)
    wtg_min = max(_num(params.get('wtg_min_scr'), 2.0), 0.1)
    xr = ind_min['poc']['x_over_r']
    angle = ind_min['poc']['angle_deg']
    xr_weak = (xr is not None and xr < XR_WEAK) or angle < ANGLE_WEAK_DEG
    governing = None
    cands_g = []
    if poc_low is not None:
        cands_g.append(('connection point', poc_low / POC_WEAK, poc_low, poc_case,
                        'ESCR / WSCR at the connection point' if nearby else 'SCR at the connection point'))
    if mv_low is not None:
        cands_g.append(('MV collector', mv_low / MV_WEAK, mv_low, mv_case, 'SCR at the MV collector (ESCR and CSCR)'))
    if cands_g:
        g = min(cands_g, key=lambda t: t[1])
        governing = {'level': g[0], 'value': _r(g[2], 2), 'case': g[3], 'index': g[4]}

    # turbines (intact, minimum)
    turbines = []
    for k, u in enumerate(units):
        e = ind_min['wtg']['escr'][k]
        turbines.append({
            'name': u['name'], 'cell_id': u['cell_id'], 'bus': _bus_label(net, u['bus']),
            'collector': _bus_label(net, u['collector']), 'rating_mw': _r(u['rating'], 2),
            'sk_mva': _r(ind_min['wtg']['sk'][k], 1),
            'scr_alone': _r(ind_min['wtg']['sk'][k] / u['rating'] if ind_min['wtg']['sk'][k] and u['rating'] > 0 else None, 2),
            'shared_mw': _r(ind_min['wtg']['wpif_sum'][k], 1),
            'escr': _r(e, 2), 'ok': e is not None and e >= wtg_min,
        })

    # voltage sensitivity at the connection point and at the turbine terminals (intact, minimum)
    pf = min(max(_num(params.get('power_factor'), 0.95), 0.5), 1.0)
    zp = ind_min['poc']['z_plant_pu']
    za = ind_min['wtg']['z_agg_plant_pu']
    vs_poc = sensitivity_block(max(zp.real, 0.0), max(zp.imag, 1e-9), pf)
    vs_wtg = sensitivity_block(max(za.real, 0.0), max(za.imag, 1e-9), pf)
    pmax_low = any(v is not None and v < 1.0 for v in (vs_poc['p_max_export_pu'], vs_wtg['p_max_import_pu'],
                                                         vs_wtg['p_max_unity_pu'], vs_poc['p_max_unity_pu']))

    # fault level allocation (TB 671 6.6) on the lowest minimum fault level at the connection point: the
    # intact minimum or a credible outage, as the classification
    plant_mscr = max(_num(params.get('plant_mscr'), 3.0), 0.1)
    alloc_case, alloc_state = 'System intact, minimum fault level', st_min
    alloc_sk = _sk(st_min.z, st_min.c, st_min.base, st_min.pos[ctx.poc])
    for label, st in outage_states:
        if not all(st.has(b) for b in ctx.buses):
            continue
        sk = _sk(st.z, st.c, st.base, st.pos[ctx.poc])
        if sk is not None and (alloc_sk is None or sk < alloc_sk - 1e-6):
            alloc_case, alloc_state, alloc_sk = f'Outage: {label}', st, sk
    allocation = _allocation(ctx, alloc_state, plant_mscr)
    allocation['case'] = alloc_case

    # RoCoF (TB 671 6.5)
    k_sys = _num(params.get('inertia_mws'), None)
    dp = _num(params.get('infeed_loss_mw'), None)
    if dp is None or dp <= 0:
        dp = plant_mw
    k_lost = max(_num(params.get('inertia_lost_mws'), 0.0), 0.0)
    withstand = max(_num(params.get('rocof_withstand_hz_s'), 2.0), 0.01)
    rocof = rocof_hz_s(dp, k_sys, k_lost, f0) if k_sys and k_sys > 0 else None
    rocof_block = {
        'f0': f0, 'delta_p_mw': _r(dp, 1), 'k_sys_mws': _r(k_sys, 0) if k_sys else None, 'k_lost_mws': _r(k_lost, 0),
        'rocof_hz_s': _r(rocof, 3), 'category': classify_rocof(rocof), 'withstand_hz_s': withstand,
        'withstand_ok': (rocof <= withstand) if rocof is not None else None,
        'k_needed_weak_mws': _r(inertia_needed_mws(dp, ROCOF_WEAK, k_lost, f0), 0),
        'k_needed_very_weak_mws': _r(inertia_needed_mws(dp, ROCOF_VERY_WEAK, k_lost, f0), 0),
        'k_needed_withstand_mws': _r(inertia_needed_mws(dp, withstand, k_lost, f0), 0),
    }

    # synchronous condenser (TB 671 7.3.3): intact minimum and the outages that set the lowest indices
    all_states = [st_min]
    outage_rows = [c for c in cases if c['kind'] == 'outage']
    for key in ('poc_index', 'mv_index', 'wtg_escr_min'):
        rows = [(r[key], k) for k, r in enumerate(outage_rows) if r.get(key) is not None]
        if rows:
            st = outage_states[min(rows)[1]][1]
            if st not in all_states:
                all_states.append(st)
    sizing = None
    try:
        sizing = _sc_sizing(ctx, all_states, params, wtg_min, [_extended(ctx, s) for s in all_states])
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'The synchronous condenser could not be sized ({exc}).')

    # NERC weighted SCR: lowest of the intact minimum and the outages
    def lowest_nerc(key):
        vals = [(cs[key], cs['label']) for cs in governing_cases if cs.get(key) is not None]
        return min(vals) if vals else (None, None)

    w_mw, w_mw_case = lowest_nerc('nerc_wscr_mw')
    w_mva, w_mva_case = lowest_nerc('nerc_wscr_mva')
    w_mv, w_mv_case = lowest_nerc('nerc_wscr_mv')
    p_cap, p_cap_case = lowest_nerc('nerc_p_max_mw')
    n_min = ind_min['nerc']
    groups = [{'label': 'This plant', 'kind': 'plant', 'bus': _bus_label(net, poc), 'sk_mva': _r(ind_min['poc']['sk_mva'], 1),
               'p_mw': _r(ctx.plant_p_mw, 1), 's_mva': _r(ctx.plant_s_mva, 1)}]
    groups += [{'label': n['label'], 'kind': 'nearby', 'bus': _bus_label(net, n['bus']), 'sk_mva': _r(sk, 1),
                'p_mw': _r(n['mw'], 1), 's_mva': _r(n.get('mva') or n['mw'], 1)}
               for n, sk in zip(nearby, n_min['near_sk'])]
    groups += [{'label': d['name'] if d['kind'].lower() in d['name'].lower() else f"{d['kind']} {d['name']}",
                'kind': d['kind'].lower(), 'bus': _bus_label(net, d['bus']),
                'sk_mva': _r(sk, 1), 'p_mw': 0.0, 's_mva': _r(d['mva'], 1)}
               for d, sk in zip(devices, n_min['dev_sk'])]
    mv_groups = [{'bus': _bus_label(net, b), 'sk_mva': _r(r['sk_mva'], 1), 'p_mw': _r(ctx.coll_pmw[b], 1)}
                 for b, r in zip(collectors, ind_min['mv']['buses'])]
    wscr_low = any(v is not None and v < wscr_limit for v in (w_mw, w_mva))
    nerc_block = {
        'limit': wscr_limit, 'limit_is_reference': abs(wscr_limit - WSCR_REFERENCE) < 1e-9,
        'intact': {'wscr_mw': _r(n_min['wscr_mw'], 2), 'wscr_mva': _r(n_min['wscr_mva'], 2),
                   'wscr_mv': _r(n_min['wscr_mv'], 2), 'p_max_mw': _r(n_min['p_max_mw'], 1)},
        'lowest_mw': _r(w_mw, 2), 'lowest_mw_case': w_mw_case,
        'lowest_mva': _r(w_mva, 2), 'lowest_mva_case': w_mva_case,
        'lowest_mv': _r(w_mv, 2), 'lowest_mv_case': w_mv_case,
        'p_max_mw': _r(p_cap, 1), 'p_max_case': p_cap_case, 'p_mw': _r(ctx.plant_p_mw, 1),
        'ok': not wscr_low, 'groups': groups, 'mv_groups': mv_groups,
        'devices': len(devices), 'nearby': len(nearby),
    }

    # small-signal screening after TB 928 (intact, minimum fault level, grid scaled over the SCR)
    small_signal = None
    if _flag(params.get('small_signal'), True):
        try:
            small_signal = _small_signal(ctx, st_min, ind_min, params, f0, poc_low)
        except _StudyError as exc:
            warnings.append(f'The small-signal screening (TB 928) was skipped: {exc}.')
        except Exception as exc:  # noqa: BLE001 - the screening indices still stand
            warnings.append(f'The small-signal screening (TB 928) failed ({exc}).')

    flags = {'pmax_low': pmax_low, 'rocof_weak': rocof_block['category'] in ('weak', 'very_weak'),
             'mitigation': category == 'very_weak' or (wtg_low is not None and wtg_low < wtg_min),
             'wscr_low': wscr_low, 'wscr_limit': wscr_limit,
             'ss': ({k: small_signal.get(k) for k in ('status', 'sentence', 'gfm_helps', 'gfm_sentence')}
                    if small_signal else None)}
    plan = _study_plan(category, flags)

    # warnings
    if grid_info and grid_info.get('sk_min_mva') and grid_info['sk_min_mva'] < 1.5 * plant_mw:
        warnings.insert(0, f'The minimum short-circuit power of the External Grid is {grid_info["sk_min_mva"]:,.0f} MVA, '
                        f'{grid_info["sk_min_mva"] / plant_mw:.2f} times the plant rating. If that is a placeholder, enter '
                        'the minimum fault level the TSO gives for the connection point in the dialog: TB 671 '
                        'classifies the connection with the weakest credible grid.')
    if wtg_low is not None and wtg_low < wtg_min:
        warnings.append(f'The lowest ESCR at a turbine terminal is {wtg_low:.2f}, below the {wtg_min:g} you entered as '
                        'the minimum of the turbines. Ask the manufacturer for the minimum SCR at the turbine terminal; a '
                        'change of control strategy or extra equipment (synchronous condenser) may be needed (TB 671 6.2.4).')
    if xr_weak:
        warnings.append(f'X/R at the connection point is {xr:.1f} (angle {angle:.0f}°): below 3 or 70° indicates a weak '
                        'network (TB 671 6.3); expect a larger voltage rise with active power and phase-angle jumps at faults.')
    if wscr_low:
        low_txt = ', '.join(t for t in (
            f'WSCR-MW {w_mw:.2f}' if w_mw is not None and w_mw < wscr_limit else '',
            f'WSCR-MVA {w_mva:.2f}' if w_mva is not None and w_mva < wscr_limit else '') if t)
        cap = (f' At most {p_cap:,.0f} MW from this plant keeps WSCR-MW at {wscr_limit:g}; curtailment does not change '
               'WSCR-MVA, which counts the converters that stay connected.') if p_cap is not None else ''
        warnings.append(f'{low_txt} below {wscr_limit:g} (NERC weighted SCR). ERCOT confirmed 1.5 with EMT studies for '
                        'its Panhandle region; below it NERC and ERCOT use detailed EMT models of the plants.' + cap)
    if allocation and not allocation['ok']:
        warnings.append('The available fault level is used up: the connection cannot keep the minimum SCR of every '
                        'converter-based plant (TB 671 6.6). See the fault level allocation.')
    if small_signal and small_signal['status'] != 'ok':
        warnings.append('Small-signal screening (TB 928): ' + small_signal['sentence'] +
                        (' ' + small_signal['gfm_sentence'] if small_signal.get('gfm_sentence') else ''))

    notes = [
        'Fault levels are calculated as in IEC 60909 with the turbines and other converter-based units out of '
        'service (TB 671 6.2.2, Fig. 7-16), so S"k here equals the Short Circuit study with them switched off.',
        'Minimum fault level: the External Grid minimum and line end temperature; the classification uses the system '
        'intact minimum and every outage that keeps the plant connected (TB 671 6.2.3, 6.2.6).',
        'ESCR at a bus = S"k / (P own + sum of WPIF x P of every other unit), with WPIF = |Zij| / |Zii| (TB 671 6.18 '
        'to 6.24); at the turbine terminals each unit shares the grid with all the others.',
        'CSCR: the MV collector buses tied with zero impedance (TB 671 6.27 to 6.30). The SCR base is the plant rated '
        + ('apparent power (MVA).' if base_kind == 'mva' else 'active power (MW).'),
        'Voltage sensitivity uses the minimum-case grid impedance with the pre-connection voltage at 1.0 p.u.; line '
        'charging and shunt reactors are not in this equivalent (TB 671 6.4, Appendix B).',
        'WSCR (NERC 2017) = sum(S"k_i x P_i) / (sum P_i)^2 over this plant and the nearby plants, S"k without the '
        'converters. WSCR-MW uses the active power; WSCR-MVA the converter ratings with STATCOMs and SVCs, which '
        'curtailment does not remove. Over the MV collector buses each bus counts the units behind it. Like CSCR, WSCR '
        'assumes the plants are strongly coupled (one virtual connection point).',
        'The WSCR reference of 1.5 is the level ERCOT confirmed with EMT studies for its Panhandle region; the right '
        'level depends on the equipment and the network, so the manufacturer and the TSO set the limit for a project.',
        'These are screening indices. They decide the depth of the dynamic studies, not the final connection.',
    ] + nerc_notes
    if nearby:
        notes.append('Nearby plants count with their MW as MVA in WSCR-MVA.')
    if small_signal:
        notes.append('Small-signal screening after CIGRE TB 928: the turbines of each MV collector bus are one converter '
                     'behind the rating-weighted impedance of their buses, with a generic grid-following control (PLL, '
                     'current control with voltage feedforward, DC-link control and '
                     + ('voltage' if small_signal['control']['q_mode'] == 'v' else 'reactive power') +
                     ' control); the STATCOM has the controls of the Grid-Forming STATCOM EMT Test. The network is the '
                     'minimum-case IEC 60909 impedance matrix as resistances and inductances (no cable charging or '
                     'shunt compensation); the grid keeps its X/R and is scaled over the SCR. Eigenvalues give the '
                     'frequency and damping of each mode, participation factors the controls in it.')
        notes.append('Generic controls stand in for the manufacturer controls, so the critical SCR shows the trend and '
                     'the margin, not the final value. TB 928 asks for the manufacturer models, in EMT where needed, '
                     'for the final assessment. TB 928 also notes that a low SCR challenges grid-following and a high '
                     'SCR grid-forming converters, so the sweep covers both ends.')
        notes.append(f"The aggregated model is valid for the low-frequency range: modes up to "
                     f"{small_signal['f_max_hz']:g} Hz are reported. Above about 500 Hz plant aggregation is not valid "
                     '(TB 928), so harmonic stability needs the detailed network and the converter impedances.')
    if wecc is not None:
        notes.append('Collector system: the WECC power flow equivalent (WECC Wind Power Plant Power Flow Modeling Guide), '
                     + ('one per MV collector bus' if agg_mode == 'collector' else 'one per feeder') +
                     '. The cables become one branch with Z = sum(Z_i x (n_i / N)^2) and B = sum(B_i), the unit '
                     'transformers one transformer of N times the rating at the same per-unit impedance, the turbines '
                     'one generator. It keeps the collector losses and the voltage of the average turbine; the indices '
                     'at the turbine terminals are those of that average turbine, while the detailed model shows the '
                     'weakest one.')
        wecc['indices'] = _wecc_indices(in_data, x, params, cases[0])

    poc_vn = float(net.bus.at[poc, 'vn_kv'])
    return {
        'study': 'weak_grid_connection_tb671',
        'frequency_hz': f0,
        'plant': {
            'p_rated_mw': _r(plant_mw, 2), 'units': len(units), 'base': base_kind,
            'aggregation': agg_mode if wecc is not None else None,
            'units_detailed': wecc['units_detailed'] if wecc is not None else len(units),
            'poc': {'bus': _bus_label(net, poc), 'cell_id': _bus_cell(net, poc), 'vn_kv': poc_vn, 'source': poc_source},
            'collectors': [{'bus': _bus_label(net, b), 'cell_id': _bus_cell(net, b), 'vn_kv': float(net.bus.at[b, 'vn_kv']),
                            'p_mw': _r(ctx.coll_p[b], 2), 'units': sum(1 for u in units if u['collector'] == b)}
                           for b in collectors],
            'nearby': [{'label': n['label'], 'mw': n['mw'], 'mscr': n['mscr'], 'x_percent': n['x_percent']} for n in nearby],
        },
        'grid': grid_info,
        'cases': cases,
        'outages': {'enabled': outages_enabled, 'considered': n_cands, 'calculated': len(outage_states),
                    'radial': radial, 'dead_ends': n_stubs},
        'classification': {
            'category': category, 'poc_category': poc_cat, 'mv_category': mv_cat,
            'poc_lowest': _r(poc_low, 2), 'poc_case': poc_case, 'mv_lowest': _r(mv_low, 2), 'mv_case': mv_case,
            'wtg_lowest': _r(wtg_low, 2), 'wtg_case': wtg_case, 'wtg_min': wtg_min,
            'wtg_ok': wtg_low is None or wtg_low >= wtg_min,
            'x_over_r': _r(xr, 2), 'angle_deg': _r(angle, 1), 'xr_weak': xr_weak, 'governing': governing,
            'thresholds': {'poc_weak': POC_WEAK, 'poc_very_weak': POC_VERY_WEAK, 'mv_weak': MV_WEAK,
                           'mv_very_weak': MV_VERY_WEAK, 'xr_weak': XR_WEAK, 'angle_weak_deg': ANGLE_WEAK_DEG},
            'branch': {'strong': 'generic', 'weak': 'rms', 'very_weak': 'emt'}.get(category),
        },
        'turbines': turbines,
        'voltage_sensitivity': {'power_factor': pf, 'poc': vs_poc, 'wtg': vs_wtg, 'p_base_mw': _r(plant_mw, 2)},
        'allocation': allocation,
        'nerc': nerc_block,
        'rocof': rocof_block,
        'synchronous_condenser': sizing,
        'study_plan': plan,
        'wecc': wecc,
        'small_signal': small_signal,
        'warnings': warnings[:10],
        'notes': notes,
    }


WECC_INDEX_ROWS = (
    ('poc_scr', 'SCR at the connection point'),
    ('mv_index', 'Lowest index at the MV collector (ESCR, CSCR)'),
    ('wtg_escr_min', 'Lowest ESCR at the turbine terminals'),
    ('wtg_scr_aggregate', 'Aggregate SCR at the turbine terminals'),
    ('nerc_wscr_mw', 'WSCR-MW (NERC)'),
    ('nerc_wscr_mva', 'WSCR-MVA (NERC)'),
    ('nerc_wscr_mv', 'WSCR-MW over the MV collector buses'),
)


def _wecc_indices(in_data, x, params, eq_intact):
    """Screening indices of the detailed model next to those of the WECC equivalent (system intact, minimum)."""
    data = dict(in_data)
    data[x] = dict(params, aggregation='', outages=False, small_signal=False)
    try:
        det = _study(data, x)
    except Exception as exc:  # noqa: BLE001 - the comparison is extra information
        return {'error': f'The detailed model could not be assessed for the comparison ({exc}).'}
    d = det['cases'][0]
    rows = [{'key': k, 'label': label, 'detailed': d.get(k), 'equivalent': eq_intact.get(k)}
            for k, label in WECC_INDEX_ROWS]
    return {'rows': rows, 'detailed_category': d.get('category'), 'equivalent_category': eq_intact.get('category'),
            'detailed_units': len(det.get('turbines') or [])}


def _json_default(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if math.isfinite(float(value)) else None
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def weak_grid_connection_study(in_data, x):
    """Run the TB 671 assessment and return the result as a JSON string."""
    try:
        return json.dumps(_study(in_data, x), allow_nan=False, separators=(',', ':'), default=_json_default)
    except _StudyError as exc:
        return json.dumps({'error': str(exc)})
    except Exception as exc:  # noqa: BLE001 - always answer with a readable message
        return json.dumps({'error': f'Weak grid connection (TB 671) failed: {exc}'})
