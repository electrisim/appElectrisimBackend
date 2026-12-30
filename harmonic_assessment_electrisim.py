"""Harmonic performance, resonance and harmonic stability assessment of a converter-based plant.

The study follows a scope of work for an offshore wind farm (OWF) from the turbine converter
terminals to the Point of Connection (PoC), with the frequency-domain methods of CIGRE TB 766
("Network modelling for harmonic studies") and CIGRE TB 928 ("Multi-frequency stability of
converter-based modern power systems"):

1. operating point: the Electrisim load flow with the plant controllers gives the base case; every
   scenario (production level, number of turbines, Q import/export, export circuit out, reactors,
   STATCOM, partial energisation) is a load flow from it;
2. frequency-dependent model (``harmonic_fd_model``): distributed cables with skin effect,
   Electra 167 transformers with tap and vector-group shift, reactors, converter Norton admittances;
3. frequency scans: driving-point impedances at the observation points for the grid open, at the
   maximum and minimum short-circuit power and over the grid impedance locus, coarse step with local
   refinement around every resonance (resolution check); positive and negative sequence;
4. resonance mode analysis at the critical resonances: buses, capacitive and inductive equipment,
   damping, converters that feed the oscillation;
5. harmonic load flow by superposition: turbine and STATCOM Norton sources, background voltage
   behind the grid impedance; coherent, IEC 61000-3-6 summation and phase-angle vector summation,
   and a Monte Carlo aggregation (CP95);
6. compliance at the PoC (emission against the allocation, background amplification, combined
   distortion against the planning level) and internal levels at the OWF busbars and turbine
   terminals;
7. equipment stress (cables, transformers, reactors, STATCOM, converters, filters);
8. sensitivity of the resonances and margins to the passive data, the converter models and the
   source data;
9. harmonic stability screening: converter and plant passivity, positive-net-damping at the
   converter terminals and the PoC, the grid locus check, SCR;
10. mitigation: when the limits are exceeded a damped filter is sized (C-type or second-order
    high-pass, at the onshore busbars), and verified in all scenarios, grid cases and tolerances.

The registers of the scope of work (requirements, data and gaps, study basis, hold points,
acceptance criteria, deliverables, conclusions with the suitability of the study for each project
stage) are produced with the results. Generic converter data and assumed TSO data are labelled as
such: such a study supports concept selection and preliminary design, not procurement or final
compliance.
"""
from __future__ import annotations

import contextlib
import copy
import datetime
import hashlib
import io
import json
import math
import re
import time

import numpy as np

import harmonic_assessment_presets as presets
import harmonic_assessment_requirements as req
import harmonic_fd_model as fd
import harmonic_operating_point as hop

STUDY_VERSION = '1.0.0'
STUDY_TITLE = 'Harmonic Performance, Resonance and Harmonic Stability Assessment'
S_BASE = fd.S_BASE
SQ3 = math.sqrt(3.0)
CHARACTERISTIC = tuple(h for k in range(1, 18) for h in (6 * k - 1, 6 * k + 1))
LOW_MARGIN = 10.0          # % margin below which a pass is flagged as a low margin


class HarmonicAssessmentCancelled(Exception):
    pass


class StudyError(Exception):
    pass


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------

def _num(value, default=None):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _flag(value, default=False):
    if value is None:
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ('true', '1', 'yes', 'on'):
        return True
    if text in ('false', '0', 'no', 'off'):
        return False
    return default


def _r(value, digits=3):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, digits)


def _sig(value, n=4):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if v == 0:
        return 0.0
    return round(v, max(0, n - 1 - int(math.floor(math.log10(abs(v))))))


def _sig_list(values, n=4):
    return [_sig(v, n) for v in values]


def _json_default(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, complex):
        return [_sig(value.real), _sig(value.imag)]
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def _clean(obj):
    """Replace NaN/inf by None everywhere (the response is strict JSON)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _bands(f, mask):
    """Contiguous frequency bands where mask is true: [[f_from, f_to], ...]."""
    out, start = [], None
    for k, v in enumerate(mask):
        if v and start is None:
            start = f[k]
        if not v and start is not None:
            out.append([float(start), float(f[k - 1])])
            start = None
    if start is not None:
        out.append([float(start), float(f[-1])])
    return out


def _kmat(suu, d):
    """K = (I + D S)^-1 D of the Woodbury update, D = diag(d); suu (..., k, k), d (..., k)."""
    k = d.shape[-1]
    eye = np.eye(k)
    dd = d[..., :, None] * eye
    return np.linalg.solve(eye + dd @ suu, dd)


class _Ctl:
    """Progress messages and cancellation."""

    def __init__(self, progress, cancel):
        self.progress = progress
        self.cancel = cancel
        self.t0 = time.time()

    def check(self):
        if self.cancel is not None and getattr(self.cancel, 'is_set', lambda: False)():
            raise HarmonicAssessmentCancelled('Stopped by user')

    def __call__(self, message):
        self.check()
        if self.progress:
            self.progress(message)


# ----------------------------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------------------------

def _settings(params, f1):
    p = params or {}
    s = {'f1': f1, 'input_warnings': []}
    s['requirement_set'], rs = presets.requirement_set(p.get('requirement_set'))
    s['rs'] = rs
    s['max_order'] = int(min(max(_num(p.get('max_order'), rs['max_order']), 25), 100))
    s['scan_max_hz'] = float(min(max(_num(p.get('scan_max_hz'), 3000.0), 10 * f1), 5000.0))
    s['scan_step_hz'] = float(min(max(_num(p.get('scan_step_hz'), f1 / 10.0), 0.5), f1 / 5.0))
    s['fine_step_hz'] = 1.0
    s['refine_step_hz'] = float(min(max(_num(p.get('refine_step_hz'), 0.25), 0.05), 1.0))
    s['s_sc_max'] = _num(p.get('grid_s_sc_max_mva'))
    s['s_sc_min'] = _num(p.get('grid_s_sc_min_mva'))
    s['rx_max'] = _num(p.get('grid_rx_max'))
    s['rx_min'] = _num(p.get('grid_rx_min'))
    locus = str(p.get('locus_type') or 'sector').strip().lower()
    locus = 'tso' if locus == 'polygons' else locus
    s['locus'] = locus if locus in presets.LOCUS_TYPES else 'sector'
    s['locus_angle_max'] = float(min(max(_num(p.get('locus_angle_max_deg'), 80.0), 0.0), 89.9))
    s['locus_angle_min'] = float(min(max(_num(p.get('locus_angle_min_deg'), -80.0), -89.9), 0.0))
    s['locus_shapes'] = []
    if s['locus'] == 'sector_bands':
        s['locus_bands_text'] = str(p.get('locus_bands') or '').strip() or presets.EXAMPLE_LOCUS_BANDS
        s['locus_shapes'], errs = presets.parse_loci(s['locus_bands_text'], f1)
        s['locus_shapes'] = [sh for sh in s['locus_shapes'] if sh['kind'] == 'sector']
        s['input_warnings'] += errs
    elif s['locus'] == 'tso':
        shapes, errs = presets.parse_loci(p.get('tso_loci_text'), f1)
        shapes += presets.shapes_from_polygon_list(p.get('tso_loci') if isinstance(p.get('tso_loci'), list) else [])
        s['locus_shapes'] = shapes
        s['input_warnings'] += errs
    s['planning_levels'] = req.parse_order_values(p.get('planning_levels'))
    s['planning_thd'] = _num(p.get('planning_thd_pct'))
    if s['planning_thd'] is not None and s['planning_thd'] <= 0:
        s['planning_thd'] = None
    s['emission_thd'] = _num(p.get('emission_thd_pct'))
    if s['emission_thd'] is not None and s['emission_thd'] <= 0:
        s['emission_thd'] = None
    s['planning_margin'] = float(min(max(_num(p.get('planning_margin_pct'),
                                              100.0 * rs['emission'].get('margin', 0.10)), 0.0), 90.0)) / 100.0
    s['background_fraction'] = float(min(max(_num(p.get('background_percent_of_planning'), 50.0), 0.0), 100.0)) / 100.0
    s['background_values'] = req.parse_order_values(p.get('background_values'))
    bg = str(p.get('background_type') or '').strip().lower()
    if bg not in presets.BACKGROUND_TYPES:
        bg = 'values' if s['background_values'] else 'fraction'
    if bg == 'values' and not s['background_values']:
        s['input_warnings'].append('Background "TSO values" was selected without values: '
                                   f"{s['background_fraction'] * 100:.0f} % of the planning levels is used.")
        bg = 'fraction'
    s['background_type'] = bg
    s['emission_limits'] = req.parse_order_values(p.get('emission_limits'))
    s['s_t_mva'] = _num(p.get('allocation_s_t_mva'))
    agg = str(p.get('aggregation') or 'iec').strip().lower()
    s['aggregation'] = agg if agg in ('iec', 'coherent', 'vector') else 'iec'
    s['mc_runs'] = int(min(max(_num(p.get('mc_runs'), 2000), 200), 20000))
    s['wtg_spectrum'] = req.parse_order_values(p.get('wtg_spectrum'))
    s['statcom_spectrum'] = req.parse_order_values(p.get('statcom_spectrum'))
    s['statcom_mode'] = 'gfm' if str(p.get('statcom_mode') or '').strip().lower() == 'gfm' else 'gfl'
    wm = str(p.get('wtg_model') or 'tb928_gfl').strip().lower()
    s['wtg_model'] = wm if wm in presets.WTG_MODELS else 'tb928_gfl'
    sm = str(p.get('statcom_model') or '').strip().lower()
    if sm not in presets.STATCOM_MODELS:
        sm = 'mmc_gfm' if s['statcom_mode'] == 'gfm' else 'mmc_gfl'
    s['statcom_model'] = sm
    s['statcom_mode'] = presets.STATCOM_MODELS[sm]['fd'] if sm in ('mmc_gfl', 'mmc_gfm', 'mmc_gfl_slow') else s['statcom_mode']
    s['wtg_table'] = s['statcom_table'] = None
    for kind in ('wtg', 'statcom'):
        if s[kind + '_model'] != 'table':
            continue
        tab, errs = presets.parse_admittance_table(p.get(kind + '_admittance_table'), p.get(kind + '_table_form'),
                                                   p.get(kind + '_table_unit'))
        name = 'turbine' if kind == 'wtg' else 'STATCOM'
        s['input_warnings'] += [f'{name} admittance table: {e}' for e in errs]
        if tab is None:
            default = 'tb928_gfl' if kind == 'wtg' else 'mmc_gfl'
            s['input_warnings'].append(f'No usable {name} admittance table: the generic model '
                                       f"({presets.WTG_MODELS[default]['label'] if kind == 'wtg' else presets.STATCOM_MODELS[default]['label']}) "
                                       'is used.')
            s[kind + '_model'] = default
        else:
            s[kind + '_table'] = tab
    s['design_filter'] = _flag(p.get('design_filter'), True)
    depth = str(p.get('study_depth') or 'comprehensive').strip().lower()
    s['depth'] = depth if depth in ('standard', 'comprehensive') else 'comprehensive'
    s['tso_name'] = str(p.get('tso_name') or 'TSO').strip()[:40] or 'TSO'
    s['input_revision'] = str(p.get('input_revision') or '').strip()[:80]
    s['seed'] = int(_num(p.get('mc_seed'), 20261203) or 20261203)
    return s


# ----------------------------------------------------------------------------------------------
# load flow and scenarios
# ----------------------------------------------------------------------------------------------

def _base_load_flow(in_data, x, f1):
    network = dict(in_data)
    lf = dict(in_data[x])
    lf['typ'] = 'PowerFlowPandaPower Parameters'
    lf.setdefault('frequency', str(f1))
    lf.setdefault('algorithm', 'nr')
    lf.setdefault('calculate_voltage_angles', 'auto')
    lf.setdefault('initialization', 'auto')
    network[x] = lf
    return hop.run_controlled_load_flow(network, f1)


def _static_copy(net):
    """The solved network without its controllers: turbine Q, reactor steps, taps and the STATCOM
    voltage held at the base-case values, so every scenario is a plain load flow from it."""
    base = copy.deepcopy(net)
    try:
        base.controller = base.controller.iloc[0:0]
    except Exception:  # noqa: BLE001
        pass
    if len(base.sgen) and len(getattr(net, 'res_sgen', [])):
        idx = [i for i in net.res_sgen.index if i in base.sgen.index]
        base.sgen.loc[idx, 'q_mvar'] = net.res_sgen.loc[idx, 'q_mvar'].fillna(0.0).values
    ssc = getattr(base, 'ssc', None)
    if ssc is not None and len(ssc) and len(getattr(net, 'res_ssc', [])):
        for i in ssc.index:
            if i in net.res_ssc.index:
                vm = _num(net.res_ssc.loc[i, 'vm_pu'])
                if vm and 0.8 < vm < 1.2:
                    base.ssc.loc[i, 'set_vm_pu'] = vm
    return base


def _run_pf(n):
    import pandapower as pp
    for kw in ({'init': 'results'}, {'init': 'dc'}, {'init': 'flat'}):
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                pp.runpp(n, algorithm='nr', max_iteration=60, **kw)
            return True
        except Exception:  # noqa: BLE001 - try the next start
            continue
    return False


def _feasible_voltage(n):
    """Load-flow voltages within 0.90-1.10 pu at every energised bus."""
    try:
        vm = n.res_bus.vm_pu[n.bus.in_service & n.res_bus.vm_pu.notna()]
        return not len(vm) or (vm.min() >= 0.90 and vm.max() <= 1.10)
    except Exception:  # noqa: BLE001 - no check possible: accept
        return True


def _feasible(n):
    """Load-flow result within 0.90-1.10 pu at every energised bus and the STATCOMs within their rating."""
    try:
        vm = n.res_bus.vm_pu[n.bus.in_service & n.res_bus.vm_pu.notna()]
        if len(vm) and (vm.min() < 0.90 or vm.max() > 1.10):
            return False
        ssc = getattr(n, 'ssc', None)
        if ssc is not None and len(ssc):
            for i in ssc.index[ssc.in_service.astype(bool)]:
                q_rated = max(abs(_num(ssc.at[i, 'q_max_mvar'], 0.0) or 0.0), abs(_num(ssc.at[i, 'q_min_mvar'], 0.0) or 0.0))
                if q_rated > 0 and abs(_num(n.res_ssc.at[i, 'q_mvar'], 0.0)) > 1.02 * q_rated:
                    return False
    except Exception:  # noqa: BLE001 - no check possible: accept
        return True
    return True


def _statcom_loadings(n):
    """Reactive power of each in-service STATCOM as a fraction of its rating."""
    out = []
    ssc = getattr(n, 'ssc', None)
    if ssc is None or not len(ssc):
        return out
    try:
        for i in ssc.index[ssc.in_service.astype(bool)]:
            q_rated = max(abs(_num(ssc.at[i, 'q_max_mvar'], 0.0) or 0.0), abs(_num(ssc.at[i, 'q_min_mvar'], 0.0) or 0.0))
            if q_rated > 0:
                out.append(abs(_num(n.res_ssc.at[i, 'q_mvar'], 0.0)) / q_rated)
    except Exception:  # noqa: BLE001 - no result: no check
        return []
    return out


def _statcom_loading(n):
    """Highest STATCOM reactive power as a fraction of its rating (0 without STATCOMs)."""
    return max(_statcom_loadings(n), default=0.0)


def _statcom_excess(n):
    """Sum of the STATCOM loadings beyond 102 % of the rating."""
    return sum(max(0.0, x - 1.02) for x in _statcom_loadings(n))


def _dispatch_reactors(n, ok):
    """Without the plant controller, add shunt-reactor steps one at a time (the step that relieves the
    most loaded STATCOM best) while a STATCOM absorbs more than its rating. Returns the net, the
    load-flow flag and the list of reactor names switched."""
    added = []
    for _ in range(6):
        if not ok or _statcom_excess(n) <= 0.0:
            break
        best = None
        for i in n.shunt.index:
            step, top = int(_num(n.shunt.at[i, 'step'], 0) or 0), int(_num(n.shunt.at[i, 'max_step'], 1) or 1)
            if step >= top or _num(n.shunt.at[i, 'q_mvar'], 0.0) <= 0:
                continue
            c = copy.deepcopy(n)
            c.shunt.loc[i, 'step'] = step + 1
            c.shunt.loc[i, 'in_service'] = True
            if _run_pf(c) and _feasible_voltage(c):
                load = (_statcom_excess(c), _statcom_loading(c))
                if best is None or load < best[0]:
                    best = (load, i, c)
        if best is None or best[0][0] >= _statcom_excess(n):
            break
        n = best[2]
        added.append(str(n.shunt.at[best[1], 'name'] or best[1]))
    return n, ok, added


def _run_scenario(base, sd):
    """Scenario load flow. The scenarios have no plant controller: the turbine reactive-power
    scenarios scale the turbine Q back (100, 75, 50, 25 % of the target) until the voltages stay
    within 0.90-1.10 pu and the STATCOMs within their rating (factor in ``sd['q_factor']``), and
    the scenarios that do not set the compensation themselves add shunt-reactor steps while a
    STATCOM absorbs more than its rating (``sd['reactors_added']``)."""
    if sd.get('q_per_wtg') is None:
        n = _apply_scenario(base, sd)
        ok = _run_pf(n)
    else:
        target = sd['q_per_wtg']
        for fac in (1.0, 0.75, 0.5, 0.25):
            n = _apply_scenario(base, dict(sd, q_per_wtg={i: q * fac for i, q in target.items()}))
            ok = _run_pf(n)
            if ok and _feasible(n):
                sd['q_factor'] = fac
                break
        else:
            sd['q_factor'] = 0.0
            n = _apply_scenario(base, dict(sd, q_per_wtg=None))
            ok = _run_pf(n)
    if not (sd.get('shunt_step') or sd.get('shunt_out') or sd.get('ssc_out')):
        n, ok, added = _dispatch_reactors(n, ok)
        if added:
            sd['reactors_added'] = added
    if ok:
        sd['statcom_loading'] = _statcom_loading(n)
    return n, ok


def _apply_scenario(base, sd):
    n = copy.deepcopy(base)
    if len(n.sgen):
        rated = sd['_p_rated']
        for i in n.sgen.index:
            n.sgen.loc[i, 'p_mw'] = rated.get(i, _num(n.sgen.loc[i, 'p_mw'], 0.0)) * sd.get('p_level', 1.0)
            if sd.get('q_per_wtg') is not None:
                n.sgen.loc[i, 'q_mvar'] = sd['q_per_wtg'].get(i, 0.0)
        if sd.get('wtg_out'):
            n.sgen.loc[[i for i in sd['wtg_out'] if i in n.sgen.index], 'in_service'] = False
    if sd.get('lines_out'):
        n.line.loc[[i for i in sd['lines_out'] if i in n.line.index], 'in_service'] = False
    if sd.get('trafo_out'):
        n.trafo.loc[[i for i in sd['trafo_out'] if i in n.trafo.index], 'in_service'] = False
    if sd.get('trafo3w_out') and len(getattr(n, 'trafo3w', [])):
        n.trafo3w.loc[[i for i in sd['trafo3w_out'] if i in n.trafo3w.index], 'in_service'] = False
    for i, step in (sd.get('shunt_step') or {}).items():
        if i in n.shunt.index:
            n.shunt.loc[i, 'step'] = step
            n.shunt.loc[i, 'in_service'] = step > 0
    if sd.get('shunt_out'):
        n.shunt.loc[[i for i in sd['shunt_out'] if i in n.shunt.index], 'in_service'] = False
    if sd.get('ssc_out') and len(getattr(n, 'ssc', [])):
        n.ssc.loc[[i for i in sd['ssc_out'] if i in n.ssc.index], 'in_service'] = False
    return n


# ----------------------------------------------------------------------------------------------
# topology: circuits, strings, observation points
# ----------------------------------------------------------------------------------------------

def _adjacency(m):
    adj = [set() for _ in range(m.n)]
    for ln in m.lines:
        adj[ln['f']].add(ln['t'])
        adj[ln['t']].add(ln['f'])
    for t in m.trafos:
        adj[t['hv']].add(t['lv'])
        adj[t['lv']].add(t['hv'])
    return adj


def _topology(m, net):
    p = m.poc
    poc_kv = m.nodes[p]['vn_kv']
    adj = _adjacency(m)
    hv = {i for i, nd in enumerate(m.nodes) if nd['key'][0] == 'bus' and nd['vn_kv'] >= 0.98 * poc_kv}
    wtg_nodes = {c['node'] for c in m.converters if c['kind'] == 'wtg'}
    seen, comps = set(hv), []
    for s in range(m.n):
        if s in seen:
            continue
        comp, stack = set(), [s]
        seen.add(s)
        while stack:
            a = stack.pop()
            comp.add(a)
            for b in adj[a]:
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        comps.append(comp)
    circuits = [c for c in comps if c & wtg_nodes] or [c for c in comps if len(c) > 1]
    _, coll_kv, _ = m._levels()
    dist = m.cable_distance_from_poc()

    def group_of(t):
        return t['group']

    out = []
    for k, comp in enumerate(sorted(circuits, key=lambda c: min(c))):
        legs = [t for t in m.trafos if t['hv'] in comp or t['lv'] in comp]
        grid_groups, off_groups = [], []
        for t in legs:
            g = group_of(t)
            if t['hv'] in hv and g not in grid_groups:
                grid_groups.append(g)
        for t in legs:
            g = group_of(t)
            if g in grid_groups or g in off_groups:
                continue
            bus_side = t['lv'] if t['leg'] in (None, 'mv', 'lv') else t['hv']
            if coll_kv and abs(m.nodes[bus_side]['vn_kv'] - coll_kv) <= 0.05 * coll_kv and bus_side not in wtg_nodes:
                if not any(x['lv'] in wtg_nodes for x in m.trafos if x['group'] == g):
                    off_groups.append(g)
        # onshore secondary busbars: bus side of the grid transformer legs that are not at the PoC level
        sec = []
        for g in grid_groups:
            for t in m.trafos:
                if t['group'] != g:
                    continue
                node = t['lv']
                if m.nodes[node]['key'][0] == 'bus' and node not in hv and m.nodes[node]['vn_kv'] > 30.0:
                    sec.append(node)
        sec = sorted(set(sec), key=lambda i: -m.nodes[i]['vn_kv'])
        # offshore HV busbar (hv side of the offshore transformers) and collection busbars
        off_hv, coll = [], []
        for g in off_groups:
            for t in m.trafos:
                if t['group'] != g:
                    continue
                if t['leg'] == 'hv' or (t['leg'] is None):
                    off_hv.append(t['hv'])
                if t['leg'] in ('mv', 'lv') or t['leg'] is None:
                    coll.append(t['lv'])
        off_hv = sorted(set(off_hv))
        coll = sorted(set(n for n in coll if coll_kv and abs(m.nodes[n]['vn_kv'] - coll_kv) <= 0.05 * coll_kv))
        # array strings: one per array cable leaving a collection busbar
        strings = []
        for b in coll:
            for ln in m.lines:
                if b not in (ln['f'], ln['t']):
                    continue
                start = ln['t'] if ln['f'] == b else ln['f']
                if abs(m.nodes[start]['vn_kv'] - m.nodes[b]['vn_kv']) > 0.05 * m.nodes[b]['vn_kv']:
                    continue
                reach, stack = {start}, [start]
                while stack:
                    a = stack.pop()
                    for c in adj[a]:
                        if c != b and c not in reach and c not in off_hv:
                            reach.add(c)
                            stack.append(c)
                wt = [c for c in m.converters if c['kind'] == 'wtg' and c['node'] in reach]
                if wt:
                    strings.append({'busbar': b, 'first_line': ln['index'], 'first_line_label': ln['label'],
                                    'wtg_sgen': [c['index'] for c in wt], 'nodes': reach})
        statcoms = [c for c in m.converters if c['kind'] == 'statcom' and c['node'] in comp]
        shunts = [s for s in m.shunts if s['node'] in comp]
        out.append({'id': k + 1, 'nodes': comp, 'grid_groups': grid_groups, 'offshore_groups': off_groups,
                    'onshore_busbars': sec, 'offshore_busbars': off_hv, 'collection_busbars': coll,
                    'strings': strings, 'statcoms': statcoms, 'shunts': shunts,
                    'wtg_sgen': [c['index'] for c in m.converters if c['kind'] == 'wtg' and c['node'] in comp]})
    # onshore PoC-level busbar of the plant (hv side of the grid transformers), if it is not the PoC
    onshore_hv = None
    cand = {}
    for t in m.trafos:
        if t['hv'] in hv and t['hv'] != p:
            cand[t['hv']] = cand.get(t['hv'], 0) + 1
    if cand:
        onshore_hv = max(cand, key=cand.get)
    dmax = max([d for d in dist if math.isfinite(d)] or [1.0])
    return {'poc': p, 'poc_kv': poc_kv, 'hv_nodes': hv, 'circuits': out, 'onshore_hv': onshore_hv,
            'distance': dist, 'd_max': dmax, 'coll_kv': coll_kv}


def _observation_points(m, topo):
    """Observation points of the frequency scans and harmonic load flow (by node key)."""
    pts = []

    def add(node, role, circuit=None):
        if node is None:
            return
        key = m.nodes[node]['key']
        if any(pt['key'] == key for pt in pts):
            return
        pts.append({'key': key, 'role': role, 'circuit': circuit, 'label': m.nodes[node]['label'],
                    'vn_kv': m.nodes[node]['vn_kv']})

    add(topo['poc'], 'PoC')
    add(topo['onshore_hv'], f"onshore {topo['poc_kv']:g} kV busbar")
    for c in topo['circuits']:
        for b in c['onshore_busbars'][:1]:
            add(b, f"onshore {m.nodes[b]['vn_kv']:g} kV busbar", c['id'])
        for b in c['offshore_busbars'][:1]:
            add(b, f"offshore {m.nodes[b]['vn_kv']:g} kV busbar", c['id'])
        for b in c['collection_busbars'][:2]:
            add(b, f"collection {m.nodes[b]['vn_kv']:g} kV busbar", c['id'])
        for st in c['statcoms']:
            add(st['node'], 'STATCOM terminal', c['id'])
    wt = [c for c in m.converters if c['kind'] == 'wtg']
    if wt:
        dist = topo['distance']
        near = min(wt, key=lambda c: dist[c['node']])
        far = max(wt, key=lambda c: dist[c['node']])
        add(near['node'], 'WTG terminal (nearest)')
        add(far['node'], 'WTG terminal (most remote)')
    return pts


def _filter_locations(m, topo):
    """Candidate filter connection points: the plant's onshore PoC-level busbar and the onshore
    export-voltage busbars (one filter branch per circuit)."""
    locs = []
    hv = topo['onshore_hv'] if topo['onshore_hv'] is not None else topo['poc']
    locs.append({'id': 'hv', 'label': f"{m.nodes[hv]['label']} ({topo['poc_kv']:g} kV)", 'keys': [m.nodes[hv]['key']],
                 'vn_kv': m.nodes[hv]['vn_kv']})
    sec = [c['onshore_busbars'][0] for c in topo['circuits'] if c['onshore_busbars']]
    if sec:
        kv = m.nodes[sec[0]]['vn_kv']
        locs.append({'id': 'mv', 'label': f'onshore {kv:g} kV busbars (one branch per circuit)',
                     'keys': [m.nodes[b]['key'] for b in sec], 'vn_kv': kv})
    return locs


# ----------------------------------------------------------------------------------------------
# scenario matrix
# ----------------------------------------------------------------------------------------------

def _scenarios(base, m0, topo, depth):
    sg = base.sgen
    p_rated = {i: abs(_num(sg.loc[i, 'p_mw'], 0.0)) for i in sg.index if _flag(sg.loc[i, 'in_service'], True)}
    sn = {i: _num(sg.loc[i, 'sn_mva'], 0.0) or p_rated.get(i, 0.0) / 0.9 for i in sg.index}
    wtg_all = [c['index'] for c in m0.converters if c['kind'] == 'wtg']
    shunts = list(base.shunt.index)
    reactors = [i for i in shunts if _num(base.shunt.loc[i, 'q_mvar'], 0.0) > 0]
    defs = []

    def sd(sid, name, group, **kw):
        d = {'id': sid, 'name': name, 'group': group, '_p_rated': p_rated, 'p_level': 1.0}
        d.update(kw)
        defs.append(d)

    sd('S01', 'Rated power, all turbines, intact network', 'production')
    if depth == 'comprehensive':
        sd('S02', '75 % power, all turbines', 'production', p_level=0.75)
        sd('S03', '50 % power, all turbines', 'production', p_level=0.5)
    sd('S04', '25 % power, all turbines', 'production', p_level=0.25)
    if depth == 'comprehensive':
        sd('S05', '10 % power (minimum stable), all turbines', 'production', p_level=0.10)
    sd('S06', 'Energised at zero power, all turbines connected', 'production', p_level=0.0)
    if depth == 'comprehensive':
        q_exp = {i: 0.33 * p_rated.get(i, 0.0) for i in sg.index}
        sd('S07', 'Rated power, reactive power export (cos phi 0.95 overexcited)', 'production', q_per_wtg=q_exp)
        sd('S08', 'Rated power, reactive power import (cos phi 0.95 underexcited)', 'production',
           q_per_wtg={i: -v for i, v in q_exp.items()})
    # half the turbines at full power (converters of every second turbine disconnected)
    order = sorted(wtg_all)
    if len(order) >= 4:
        sd('S09', f'{len(order) - len(order) // 2} of {len(order)} turbines at rated power (others stopped)',
           'turbine number', wtg_out=order[1::2])
    strings = [s for c in topo['circuits'] for s in c['strings']]
    if len(strings) >= 2:
        out_str = strings[1::2]
        sd('S10', f'{len(strings) - len(out_str)} of {len(strings)} array strings in service, rated power',
           'topology', lines_out=[s['first_line'] for s in out_str],
           wtg_out=[w for s in out_str for w in s['wtg_sgen']])
    if len(topo['circuits']) >= 2:
        c = topo['circuits'][-1]
        sd('S11', f"Export circuit {c['id']} out of service (N-1), rated power on circuit {topo['circuits'][0]['id']}",
           'contingency', trafo_out=[g[1] for g in c['grid_groups'] if g[0] == 'trafo'],
           trafo3w_out=[g[1] for g in c['grid_groups'] if g[0] == 'trafo3w'], wtg_out=c['wtg_sgen'])
    if reactors:
        steps = {}
        changed = False
        for i in reactors:
            mx = _num(base.shunt.loc[i, 'max_step'], 1.0) or 1.0
            st = _num(base.shunt.loc[i, 'step'], 1.0)
            if not _flag(base.shunt.loc[i, 'in_service'], True) or st < mx:
                changed = True
            steps[i] = int(mx)
        if changed:
            sd('S12', 'All shunt reactors in service at their maximum step', 'compensation', shunt_step=steps)
        if depth == 'comprehensive':
            sd('S13', 'All shunt reactors out of service', 'compensation', shunt_out=reactors)
    ssc = getattr(base, 'ssc', None)
    if ssc is not None and len(ssc):
        sd('S14', 'STATCOMs out of service', 'compensation', ssc_out=list(ssc.index))
    if strings:
        sd('S15', 'Partial energisation: export system and offshore transformers energised, array strings open',
           'energisation', p_level=0.0, lines_out=[s['first_line'] for s in strings], wtg_out=wtg_all)
    return defs, p_rated, sn


# ----------------------------------------------------------------------------------------------
# grid cases and impedance loci
# ----------------------------------------------------------------------------------------------

def _z_sc(h, s_sc, rx, vn):
    """Short-circuit equivalent R + jhX at orders h, in pu at the PoC."""
    z1 = vn ** 2 / s_sc
    x = z1 / math.sqrt(1.0 + rx ** 2)
    r = rx * x
    return (r + 1j * np.asarray(h, dtype=float) * x) / (vn ** 2 / S_BASE)


def _ranges(orders):
    """[2, 3, 4, 7, 9, 10] -> '2-4, 7, 9-10'."""
    out, run = [], []
    for h in sorted(int(v) for v in orders):
        if run and h == run[-1] + 1:
            run.append(h)
            continue
        if run:
            out.append(f'{run[0]}-{run[-1]}' if len(run) > 1 else str(run[0]))
        run = [h]
    if run:
        out.append(f'{run[0]}-{run[-1]}' if len(run) > 1 else str(run[0]))
    return ', '.join(out)


def _sector(h, vn, s_max, s_min, a_lo, a_hi, n_arc=36, n_rad=16):
    """Perimeter (closed, ordered) of the generic sector locus, pu, shape (len(h), G)."""
    h = np.atleast_1d(np.asarray(h, dtype=float))
    zb = vn ** 2 / S_BASE
    zlo = h * vn ** 2 / s_max / zb
    zhi = h * vn ** 2 / s_min / zb
    ang = np.radians(np.linspace(a_lo, a_hi, n_arc))
    t = np.linspace(0.0, 1.0, n_rad)[1:-1]
    mags = zlo[:, None] * (zhi / zlo)[:, None] ** t[None, :]
    arc_lo = zlo[:, None] * np.exp(1j * ang)[None, :]
    arc_hi = zhi[:, None] * np.exp(1j * ang)[None, :]
    rad_hi = mags * np.exp(1j * math.radians(a_hi))
    rad_lo = mags * np.exp(1j * math.radians(a_lo))
    return np.concatenate([arc_lo, rad_hi, arc_hi[:, ::-1], rad_lo[:, ::-1]], axis=1)


class _Grid:
    """Grid cases: maximum and minimum short-circuit power, and the impedance locus."""

    def __init__(self, s, vn, sc_max, sc_min, rx_max, rx_min, warnings=None):
        self.s = s
        self.vn = vn
        self.sc_max, self.sc_min = sc_max, sc_min
        self.rx_max, self.rx_min = rx_max, rx_min
        self.cases = [{'id': 'G1', 'name': f'Maximum short-circuit power ({sc_max:,.0f} MVA, R/X {rx_max:g})',
                       'kind': 'sc'},
                      {'id': 'G2', 'name': f'Minimum short-circuit power ({sc_min:,.0f} MVA, R/X {rx_min:g})',
                       'kind': 'sc'}]
        self.locus = s['locus']
        self.shapes = list(s.get('locus_shapes') or [])
        self.uncovered = []
        self._cache = {}
        if self.locus in ('sector_bands', 'tso') and not self.shapes:
            if warnings is not None:
                warnings.append('No valid impedance locus was entered: the generic sector is used.')
            self.locus = 'sector'
        sector_txt = (f"|Z| from h x {vn ** 2 / sc_max:.2f} ohm to h x {vn ** 2 / sc_min:.2f} ohm, angle "
                      f"{s['locus_angle_min']:g} to +{s['locus_angle_max']:g} deg")
        if self.shapes:
            orders = range(2, s['max_order'] + 1)
            self.uncovered = [h for h in orders if not any(presets.covers(sh, h) for sh in self.shapes)]
            if self.uncovered and warnings is not None:
                warnings.append(f"The impedance loci do not cover order(s) {_ranges(self.uncovered)}: the generic "
                                f"sector ({sector_txt}) is used there.")
        if self.locus == 'sector':
            self.cases.append({'id': 'G3', 'kind': 'locus',
                               'name': f'Impedance locus: generic sector, {sector_txt} (worst point per order)'})
        elif self.locus == 'sector_bands':
            self.cases.append({'id': 'G3', 'kind': 'locus',
                               'name': ('Impedance locus: sectors per order band (illustrative), |Z| from the '
                                        f'short-circuit range; {presets.describe_bands(self.shapes)} (worst point '
                                        'per order)')})
        elif self.locus == 'tso':
            self.cases.append({'id': 'G3', 'kind': 'locus',
                               'name': ('Impedance loci entered as TSO data: '
                                        f'{presets.describe_shapes(self.shapes)} (worst point per order)')})
        # compliance is assessed over the impedance locus where there is one (no single short-circuit
        # equivalent for compliance); the equivalents R + jhX (R constant: no load damping) then identify
        # the resonances and give an upper bound of the amplification (informative)
        self.has_locus = self.locus != 'none'
        for c in self.cases:
            c['compliance'] = c['kind'] == 'locus' or not self.has_locus
            c['role'] = ('compliance' if c['compliance'] else
                         'resonance identification; upper bound of the amplification (informative)')
        self.compliance_cases = [c for c in self.cases if c['compliance']]

    def locus_pack(self):
        """The locus as entered, in ohm at the PoC, for the charts of the results: the shapes per order
        band, the generic sector used where no shape applies, and the short-circuit range."""
        s = self.s
        shapes = []
        for sh in (self.shapes if self.locus in ('sector_bands', 'tso') else []):
            d = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in sh.items() if k != 'points'}
            if 'points' in sh:
                d['points'] = [[float(a), float(b)] for a, b in sh['points']]
            shapes.append(d)
        return {'type': self.locus, 'vn_kv': float(self.vn), 'f1_hz': float(s['f1']),
                'sc_max_mva': float(self.sc_max), 'sc_min_mva': float(self.sc_min),
                'rx_max': float(self.rx_max), 'rx_min': float(self.rx_min),
                'z_sc_at_sc_max_ohm': float(self.vn ** 2 / self.sc_max),
                'z_sc_at_sc_min_ohm': float(self.vn ** 2 / self.sc_min),
                'generic_sector_deg': [float(s['locus_angle_min']), float(s['locus_angle_max'])],
                'shapes': shapes, 'uncovered_orders': [int(h) for h in self.uncovered],
                'description': next((c['name'] for c in self.cases if c['kind'] == 'locus'), 'none')}

    def y_sc(self, case_id, h):
        if case_id == 'G1':
            return 1.0 / _z_sc(h, self.sc_max, self.rx_max, self.vn)
        return 1.0 / _z_sc(h, self.sc_min, self.rx_min, self.vn)

    def locus_perimeters(self, h, coarse=False):
        """Closed, ordered perimeters (pu) of the locus shapes at one order h (several for loci per band)."""
        s = self.s
        n_arc, n_rad = (12, 6) if coarse else (36, 16)
        if self.locus == 'sector' or not self.shapes:
            return [_sector([h], self.vn, self.sc_max, self.sc_min, s['locus_angle_min'], s['locus_angle_max'],
                            n_arc, n_rad)[0]]
        zb = self.vn ** 2 / S_BASE
        z_hi_sc, z_lo_sc = self.vn ** 2 / self.sc_min, self.vn ** 2 / self.sc_max
        out = [presets.shape_perimeter(sh, h, z_lo_sc, z_hi_sc, n_arc) / zb
               for sh in self.shapes if presets.covers(sh, h)]
        if not out:
            out = [_sector([h], self.vn, self.sc_max, self.sc_min, s['locus_angle_min'], s['locus_angle_max'],
                           n_arc, n_rad)[0]]
        return out

    def locus_z(self, h, coarse=False):
        """Perimeter impedances (pu) of the locus, shape (H, G). The worst point of every PoC quantity
        lies on the perimeter (maximum-modulus principle), so the interior is not sampled. ``coarse``
        uses fewer points (filter search)."""
        if not self.has_locus:
            return None
        s = self.s
        h = np.atleast_1d(np.asarray(h, dtype=float))
        if self.locus == 'sector':
            n_arc, n_rad = (12, 6) if coarse else (36, 16)
            return _sector(h, self.vn, self.sc_max, self.sc_min, s['locus_angle_min'], s['locus_angle_max'],
                           n_arc, n_rad)
        key = (h.tobytes(), coarse)
        if key not in self._cache:
            rows = [np.concatenate(self.locus_perimeters(float(hh), coarse)) for hh in h]
            g = max(len(r) for r in rows)
            out = np.empty((len(rows), g), complex)
            for k, r in enumerate(rows):
                out[k] = np.resize(r, g)
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = out
        return self._cache[key]

    def locus_y(self, h, coarse=False):
        z = self.locus_z(h, coarse)
        return None if z is None else 1.0 / z


# ----------------------------------------------------------------------------------------------
# solutions: one per distinct frequency-domain model
# ----------------------------------------------------------------------------------------------

class _Solution:
    """Impedance data of one network model: columns of Z0 = Y0^-1 (grid open, no filter) at the
    harmonic orders for the sources, the PoC and the filter nodes, and the reduced impedance matrix
    of the observation set over the scan frequencies."""

    def __init__(self, model, s, orders, obs_keys, filter_keys, scan_f, ctl, negative=True, neg_f=None):
        self.model = model
        self.f1 = s['f1']
        self.key_idx = {nd['key']: i for i, nd in enumerate(model.nodes)}
        self.p = model.poc
        self.orders = np.asarray(orders, dtype=int)
        self.seq = np.array([fd.sequence_of_order(h, 'positive') for h in self.orders])
        self.fnodes = [self.key_idx[k] for k in filter_keys if k in self.key_idx]
        self.obs = {k: self.key_idx[k] for k in obs_keys if k in self.key_idx}
        self.src = list(range(len(model.converters)))
        self.src_nodes = [c['node'] for c in model.converters]
        cols = []
        for nd in self.src_nodes + [self.p] + self.fnodes:
            if nd not in cols:
                cols.append(nd)
        self.cols = cols
        self.col_of = {nd: j for j, nd in enumerate(cols)}
        self.src_cols = np.array([self.col_of[nd] for nd in self.src_nodes], dtype=int)
        n = model.n
        X = np.empty((len(self.orders), n, len(cols)), np.complex64)
        fh = self.orders * self.f1
        for sq in (1, -1):
            sel = np.where(self.seq == sq)[0]
            if len(sel):
                Y = model.build_Y(fh[sel], seq=sq)
                X[sel] = fd.solve_columns(Y, cols)
        self.X = X
        ctl.check()
        rset = []
        for nd in [self.p] + list(self.obs.values()) + self.fnodes:
            if nd not in rset:
                rset.append(nd)
        self.rset = rset
        self.r_of = {nd: j for j, nd in enumerate(rset)}
        self.f = np.asarray(scan_f, dtype=float)
        self.Zr = self._scan(self.f, 1)
        ctl.check()
        # the negative-sequence scan stays on the coarse grid (stability screening only)
        self.f_neg = np.asarray(scan_f if neg_f is None else neg_f, dtype=float) if negative else None
        self.Zr_neg = self._scan(self.f_neg, -1) if negative else None
        self.refined = False
        self._ops = None
        self._cache = {}

    def freqs(self, seq=1):
        return self.f if seq > 0 else self.f_neg

    def _scan(self, f, seq, chunk=96):
        out = np.empty((len(f), len(self.rset), len(self.rset)), complex)
        for a in range(0, len(f), chunk):
            Y = self.model.build_Y(f[a:a + chunk], seq=seq)
            Xc = fd.solve_columns(Y, self.rset, chunk=chunk)
            out[a:a + chunk] = Xc[:, self.rset, :]
        return out

    def add_frequencies(self, f_new):
        """Refine the positive-sequence scan with extra frequencies."""
        f_new = np.setdiff1d(np.round(np.asarray(f_new, dtype=float), 6), np.round(self.f, 6))
        if not len(f_new):
            return 0
        z = self._scan(f_new, 1)
        f = np.concatenate([self.f, f_new])
        order = np.argsort(f)
        self.Zr = np.concatenate([self.Zr, z])[order]
        self.f = f[order]
        return len(f_new)

    # ----- element operators at the harmonic orders ---------------------------------------------
    def ops(self):
        if self._ops is None:
            m = self.model
            fh = self.orders * self.f1
            ys, yh = m.line_admittances(fh) if m.lines else (np.zeros((len(fh), 0)), np.zeros((len(fh), 0)))
            yt = m.trafo_series(fh) if m.trafos else np.zeros((len(fh), 0))
            ym = m.trafo_magnetising(fh) if (m.trafos and m.opts['magnetising']) else np.zeros_like(yt)
            sgn = np.where(self.seq > 0, 1.0, -1.0)
            shift = np.array([math.radians(t['shift']) for t in m.trafos]) if m.trafos else np.zeros(0)
            ratio = np.array([t['ratio'] for t in m.trafos]) if m.trafos else np.zeros(0)
            tc = ratio[None, :] * np.exp(1j * shift[None, :] * sgn[:, None])
            ysh = m.shunt_admittance(fh) if m.shunts else np.zeros((len(fh), 0))
            yc = np.zeros((len(fh), len(m.converters)), complex)
            if m.converters:
                for sq in (1, -1):
                    sel = np.where(self.seq == sq)[0]
                    if len(sel):
                        yc[sel] = m.converter_admittances(fh[sel], sq)
            self._ops = {'ys': ys, 'yh': yh, 'yt': yt, 'ym': ym, 'tc': tc, 'ysh': ysh, 'yc': yc}
        return self._ops

    # ----- impedance with grid and filters ------------------------------------------------------
    def update_nodes(self, filt_nodes):
        return [self.p, *filt_nodes]            # a filter at the PoC is a second admittance at the same node

    def Z_full(self, yg, yf=None, filt_nodes=()):
        """Z (H, n, C) with the grid admittance yg (H,) at the PoC and filter admittances yf (H, k)."""
        U = self.update_nodes(filt_nodes)
        cu = [self.col_of[u] for u in U]
        X = self.X.astype(complex)
        d = yg[:, None] if yf is None else np.concatenate([yg[:, None], yf], axis=1)
        K = _kmat(X[:, U][:, :, cu], d)
        return X - X[:, :, cu] @ K @ X[:, U, :]

    def scan_Z(self, yg, yf=None, filt_nodes=(), seq=1):
        """Reduced Z (F, r, r) over the scan frequencies of the sequence (``freqs(seq)``) with the grid
        admittance yg (F,) (None = open) and filter admittances yf (F, k) at filt_nodes."""
        Zr = self.Zr if seq > 0 else self.Zr_neg
        nf = len(self.freqs(seq))
        nodes, d = [], []
        if yg is not None:
            nodes.append(self.p)
            d.append(np.broadcast_to(np.asarray(yg, complex), (nf,)))
        if yf is not None:
            for k, nd in enumerate(filt_nodes):
                nodes.append(nd)
                d.append(yf[:, k])
        if not nodes:
            return Zr
        up = [self.r_of[n] for n in nodes]
        dd = np.stack(d, axis=1)
        K = _kmat(Zr[:, up][:, :, up], dd)
        return Zr - Zr[:, :, up] @ K @ Zr[:, up, :]


# ----------------------------------------------------------------------------------------------
# sources
# ----------------------------------------------------------------------------------------------

def _source_spectrum(s, kind, orders):
    """Emission (% of rated current) per order of a turbine or STATCOM: entered values, else generic."""
    entered = s['wtg_spectrum'] if kind == 'wtg' else s['statcom_spectrum']
    generic = req.generic_wtg_emission if kind == 'wtg' else req.generic_statcom_emission
    return np.array([(entered or {}).get(int(h), generic(h)) for h in orders], dtype=float)


def _source_currents(sol, s, orders):
    """Norton source currents (pu, system base) per order and source, shape (H, S); cached per solution."""
    key = ('I', tuple(int(h) for h in orders))
    if key not in sol._cache:
        conv = sol.model.converters
        is_wtg = np.array([c['kind'] == 'wtg' for c in conv], dtype=bool)
        sn = np.array([c['sn_mva'] for c in conv], dtype=float)
        pct = np.where(is_wtg[None, :], _source_spectrum(s, 'wtg', orders)[:, None],
                       _source_spectrum(s, 'statcom', orders)[:, None])
        sol._cache[key] = pct / 100.0 * sn[None, :] / S_BASE
    return sol._cache[key]


def _angles(sol, n):
    """Fundamental voltage angle (rad) at each source terminal, from the scenario load flow (cached)."""
    key = ('delta', id(n))
    if key in sol._cache:
        return sol._cache[key]
    out = np.zeros(len(sol.src))
    res = getattr(n, 'res_bus', None)
    for j, c in enumerate(sol.model.converters):
        try:
            if c['kind'] == 'wtg':
                bus = int(n.sgen.at[c['index'], 'bus'])
            else:
                bus = int(n.ssc.at[c['index'], 'bus'])
            out[j] = math.radians(_num(res.at[bus, 'va_degree'], 0.0))
        except Exception:  # noqa: BLE001
            out[j] = math.radians(c.get('va_deg', 0.0))
    sol._cache[key] = out
    return out


def _alpha(orders):
    return np.array([req.summation_exponent(h) for h in orders])


# ----------------------------------------------------------------------------------------------
# PoC compliance quantities
# ----------------------------------------------------------------------------------------------

def _poc_open(sol, I, yf=None, filt_nodes=()):
    """PoC row of the impedance with the filters in service and the grid open.

    Returns z_pp (H,) and the open-grid PoC voltage contributions of the sources c0 = Z'_ps I_s
    (H, S). With the grid admittance y_g at the PoC (rank-one update) the PoC row becomes
    Z'_p. / (1 + y_g Z'_pp): every source contribution scales by the same factor, so a grid
    case or a whole impedance locus costs O(H G) once c0 is known."""
    Xp = sol.X[:, sol.p, :].astype(complex)                                   # (H, C)
    if yf is not None and len(filt_nodes):
        U = list(filt_nodes)
        cu = [sol.col_of[u] for u in U]
        XU = sol.X[:, U, :].astype(complex)                                   # (H, k, C)
        K = _kmat(XU[:, :, cu], yf)                                            # (H, k, k)
        Xp = Xp - np.einsum('hk,hkl,hlc->hc', Xp[:, cu], K, XU)
    return Xp[:, sol.col_of[sol.p]], Xp[:, sol.src_cols] * I


def _poc_quantities(sol, I, delta, E, yg, yf=None, filt_nodes=(), methods=('coh', 'iec', 'vec')):
    """Harmonic voltage at the PoC for grid admittances yg (H, G).

    Returns arrays (H, G): the plant contribution (pu) by the requested aggregation methods
    (coherent, IEC summation, vector with the fundamental angles), k (|k_h| background
    amplification) and |y_g| (for the plant current into the grid)."""
    zpp, c0 = _poc_open(sol, I, yf, filt_nodes)
    mag = np.abs(c0)
    q0 = {}
    if 'coh' in methods:
        q0['coh'] = mag.sum(axis=1)
    if 'iec' in methods:
        a = _alpha(sol.orders)
        q0['iec'] = (mag ** a[:, None]).sum(axis=1) ** (1.0 / a)
    if 'vec' in methods:
        ph = np.exp(1j * sol.orders[:, None] * delta[None, :])
        q0['vec'] = np.abs((c0 * ph).sum(axis=1))
    yz = yg * zpp[:, None]
    inv = 1.0 / np.abs(1.0 + yz)
    out = {name: v[:, None] * inv for name, v in q0.items()}
    out.update({'k': np.abs(yz) * inv, 'yabs': np.abs(yg), 'E': E})
    return out


def _combine(u, b, alpha, method):
    if method == 'coherent':
        return u + b
    a = alpha if np.ndim(u) == 1 else alpha[:, None]
    return (u ** a + b ** a) ** (1.0 / a)


def _poc_case(sol, I, delta, E, grid, case, method, yf=None, filt_nodes=(), coarse=False, all_methods=True):
    """Per-order PoC results for one grid case: worst point of the locus where the case is a locus.
    ``all_methods`` False computes the design aggregation method only (filter search)."""
    h = sol.orders
    if case['kind'] == 'sc':
        yg = grid.y_sc(case['id'], h)[:, None]
    else:
        yg = grid.locus_y(h, coarse)
    design = {'iec': 'iec', 'coherent': 'coh', 'vector': 'vec'}[method]
    q = _poc_quantities(sol, I, delta, E, yg, yf, filt_nodes,
                        methods=('coh', 'iec', 'vec') if all_methods else (design,))
    alpha = _alpha(h)
    bg = q['k'] * E[:, None]
    out = {}
    for name in ('coh', 'iec', 'vec'):
        if name not in q:
            continue
        comb = _combine(q[name], bg, alpha, 'coherent' if name == 'coh' else 'iec')
        out[name] = q[name].max(axis=1)
        out[name + '_comb'] = comb.max(axis=1)
    u = q[design]
    comb = _combine(u, bg, alpha, 'coherent' if design == 'coh' else 'iec')
    g_emis = u.argmax(axis=1)
    g_comb = comb.argmax(axis=1)
    out['owf'] = u.max(axis=1)
    out['comb'] = comb.max(axis=1)
    out['k'] = q['k'].max(axis=1)
    out['g_comb'] = g_comb
    out['yg_comb'] = yg[np.arange(len(h)), g_comb]
    out['yg_emis'] = yg[np.arange(len(h)), g_emis]
    out['i_grid'] = (u * q['yabs'])[np.arange(len(h)), g_emis]
    return out


# ----------------------------------------------------------------------------------------------
# full harmonic load flow: node voltages and element currents
# ----------------------------------------------------------------------------------------------

def _element_index(m):
    """Element table of the model: category, label, end nodes, and how to read the fundamental."""
    els = []
    for k, ln in enumerate(m.lines):
        els.append({'type': 'line', 'k': k, 'category': m.line_category(ln), 'label': ln['label'], 'name': ln['name'],
                    'index': ln['index'], 'nodes': (ln['f'], ln['t'])})
    for k, t in enumerate(m.trafos):
        cat = m.trafo_category(t)
        leg = t['leg']
        els.append({'type': 'trafo', 'k': k, 'category': cat, 'label': t['label'] + (f' ({leg} winding)' if leg else ''),
                    'name': t['name'], 'group': t['group'], 'leg': leg, 'nodes': (t['hv'], t['lv'])})
    for k, sh in enumerate(m.shunts):
        els.append({'type': 'shunt', 'k': k, 'category': 'shunt reactor' if sh['kind'] == 'reactor' else 'capacitor bank',
                    'label': sh['label'], 'name': sh['name'], 'index': sh['index'], 'nodes': (sh['node'],)})
    for k, c in enumerate(m.converters):
        els.append({'type': 'conv', 'k': k, 'category': 'WTG converter' if c['kind'] == 'wtg' else 'STATCOM',
                    'label': c['label'], 'name': c['name'], 'index': c['index'], 'kind': c['kind'], 'nodes': (c['node'],)})
    return els


def _fundamental(m, n, el):
    """(I1 kA, rated kA, node of the measured end) of one element from the scenario load flow."""
    try:
        if el['type'] == 'line':
            ln = m.lines[el['k']]
            i1 = np.nanmax([_num(n.res_line.loc[el['index'], 'i_from_ka'], 0.0), _num(n.res_line.loc[el['index'], 'i_to_ka'], 0.0)])
            rated = (ln['max_i_ka'] or 0.0) * ln['parallel']
            return float(i1), rated, ln['f']
        if el['type'] == 'trafo':
            t = m.trafos[el['k']]
            g = t['group']
            if g[0] == 'trafo':
                r = n.res_trafo.loc[g[1]]
                tr = n.trafo.loc[g[1]]
                i_hv, i_lv = _num(r.i_hv_ka, 0.0), _num(r.i_lv_ka, 0.0)
                rated_lv = _num(tr.sn_mva, 0.0) * _num(tr.get('parallel'), 1.0) / (SQ3 * _num(tr.vn_lv_kv, 1.0))
                return i_lv, rated_lv, t['lv']
            r = n.res_trafo3w.loc[g[1]]
            tr = n.trafo3w.loc[g[1]]
            leg = t['leg']
            i1 = _num(r[f'i_{leg}_ka'], 0.0)
            rated = _num(tr[f'sn_{leg}_mva'], 0.0) / (SQ3 * _num(tr[f'vn_{leg}_kv'], 1.0))
            return i1, rated, (t['hv'] if leg == 'hv' else t['lv'])
        if el['type'] == 'shunt':
            sh = m.shunts[el['k']]
            r = n.res_shunt.loc[el['index']]
            vm = _num(r.vm_pu, 1.0) or 1.0
            i1 = math.hypot(_num(r.p_mw, 0.0), _num(r.q_mvar, 0.0)) / (SQ3 * sh['vn_kv'] * vm)
            q_rated = abs(_num(n.shunt.loc[el['index'], 'q_mvar'], 0.0)) * max(_num(n.shunt.loc[el['index'], 'max_step'], 1.0) or 1.0, 1.0)
            return i1, q_rated / (SQ3 * sh['vn_kv']), sh['node']
        c = m.converters[el['k']]
        if c['kind'] == 'wtg':
            r = n.res_sgen.loc[c['index']]
            vm = _num(n.res_bus.loc[int(n.sgen.loc[c['index'], 'bus']), 'vm_pu'], 1.0) or 1.0
            i1 = math.hypot(_num(r.p_mw, 0.0), _num(r.q_mvar, 0.0)) / (SQ3 * c['vn_kv'] * vm)
        else:
            r = n.res_ssc.loc[c['index']]
            vm = _num(r.vm_pu, 1.0) or 1.0
            i1 = abs(_num(r.q_mvar, 0.0)) / (SQ3 * c['vn_kv'] * vm)
        return i1, c['sn_mva'] / (SQ3 * c['vn_kv']), c['node']
    except Exception:  # noqa: BLE001 - element not solved in this scenario
        return 0.0, 0.0, el['nodes'][0]


def _full_flow(sol, I, E, yg, yf=None, filt_nodes=(), filters=()):
    """Node voltages and element currents per order (aggregated with the IEC summation law).

    Returns: node_owf, node_comb (H, n) pu; element currents (H, E) pu with background included;
    and the filter branch quantities."""
    m = sol.model
    Z = sol.Z_full(yg, yf, filt_nodes)
    h = sol.orders
    a = _alpha(h)
    V = np.concatenate([Z[:, :, sol.src_cols] * I[:, None, :],
                        (Z[:, :, sol.col_of[sol.p]] * (yg * E)[:, None])[:, :, None]], axis=2)   # (H, n, S+1)
    av = a[:, None, None]
    mag = np.abs(V)
    pw = mag ** av
    node_owf = pw[:, :, :-1].sum(axis=2) ** (1.0 / a[:, None])
    node_comb = pw.sum(axis=2) ** (1.0 / a[:, None])
    node_coh = mag[:, :, :-1].sum(axis=2)
    o = sol.ops()
    cur = []

    def agg(x):
        return (np.abs(x) ** av).sum(axis=2) ** (1.0 / a[:, None])

    if m.lines:
        fi = np.array([ln['f'] for ln in m.lines])
        ti = np.array([ln['t'] for ln in m.lines])
        Vf, Vt = V[:, fi, :], V[:, ti, :]
        i_from = o['ys'][..., None] * (Vf - Vt) + o['yh'][..., None] * Vf
        i_to = o['ys'][..., None] * (Vt - Vf) + o['yh'][..., None] * Vt
        cur.append(np.maximum(agg(i_from), agg(i_to)))
    if m.trafos:
        ai = np.array([t['hv'] for t in m.trafos])
        bi = np.array([t['lv'] for t in m.trafos])
        Va, Vb = V[:, ai, :], V[:, bi, :]
        yt, tc, ym = o['yt'], o['tc'], o['ym']
        i_hv = (yt / np.abs(tc) ** 2)[..., None] * Va - (yt / np.conj(tc))[..., None] * Vb
        i_lv = -(yt / tc)[..., None] * Va + (yt + ym)[..., None] * Vb
        legs = np.array([t['leg'] == 'hv' for t in m.trafos])
        cur.append(np.where(legs[None, :], agg(i_hv), agg(i_lv)))
    if m.shunts:
        si = np.array([s['node'] for s in m.shunts])
        cur.append(agg(o['ysh'][..., None] * V[:, si, :]))
    if m.converters:
        ci = np.array([c['node'] for c in m.converters])
        ic = -o['yc'][..., None] * V[:, ci, :]
        ic[:, np.arange(len(ci)), np.arange(len(ci))] += I
        cur.append(agg(ic))
    currents = np.concatenate(cur, axis=1) if cur else np.zeros((len(h), 0))
    fq = []
    for k, (nd, spec) in enumerate(zip(filt_nodes, filters)):
        vf = V[:, nd, :]
        fq.append({'node': nd, 'v_contrib': vf})
    return {'node_owf': node_owf, 'node_comb': node_comb, 'node_coh': node_coh, 'currents': currents, 'filters': fq}


# ----------------------------------------------------------------------------------------------
# resonances
# ----------------------------------------------------------------------------------------------

def _peaks(f, z, kind='max', count=8):
    idx = fd.find_peaks(f, np.abs(z), kind, prominence=1.25, max_count=count)
    return idx


def _nearest_harmonic(fr, f1):
    h = fr / f1
    hn = int(round(h))
    char = min(CHARACTERISTIC, key=lambda c: abs(c - h))
    return {'order': _r(h, 2), 'nearest_integer': hn,
            'nearest_characteristic': char,
            'distance_to_characteristic_pct': _r(100.0 * abs(fr - char * f1) / (char * f1), 1)}


def _wtg_lcl_resonance(model):
    """Resonance of the turbine LCL filter with the turbine transformer (Hz), from the generic model."""
    if getattr(model, 'wtg_model', 'tb928_gfl') in ('table', 'ideal'):
        return None
    p = model.wtg_params
    wt = [t for t in model.trafos if model.trafo_category(t) == 'WTG transformer']
    wtg = [c for c in model.converters if c['kind'] == 'wtg']
    if not wt or not wtg:
        return None
    t = wt[0]
    c = wtg[0]
    # transformer leakage on the converter rating
    lg = t['x1'] * c['sn_mva'] / S_BASE
    lf, cf = p['l_f'], p['c_f']
    if lg <= 0 or lf <= 0 or cf <= 0:
        return None
    return model.f1 * math.sqrt((lf + lg) / (lf * lg * cf))


# ----------------------------------------------------------------------------------------------
# stability screening
# ----------------------------------------------------------------------------------------------

def _net_damping(f, y, y_conv=None):
    """Zero crossings of Im{Y} of a driving-point admittance; damping ratio zeta = G/(w |dB/dw|).

    Positive-net-damping criterion (TB 928): Re{Y} > 0 where Im{Y} = 0. Crossings through a pole of Y
    (a series resonance, where |B| is large on both sides) are skipped."""
    out = []
    g, b = y.real, y.imag
    small = 0.2 * float(np.median(np.abs(y)))
    for k in range(len(f) - 1):
        if b[k] == 0 or np.sign(b[k]) == np.sign(b[k + 1]):
            continue
        rising = b[k + 1] > b[k]
        # a passive driving-point admittance crosses Im = 0 rising at a parallel resonance of Z; a falling
        # crossing is a series resonance of Z (|Y| large) unless |Y| is small on both sides
        if not rising and not (abs(y[k]) < small and abs(y[k + 1]) < small):
            continue
        t = abs(b[k]) / (abs(b[k]) + abs(b[k + 1]))
        fc = f[k] + t * (f[k + 1] - f[k])
        gc = g[k] + t * (g[k + 1] - g[k])
        slope = (b[k + 1] - b[k]) / (2 * math.pi * (f[k + 1] - f[k]))
        zeta = gc / (2 * math.pi * fc * abs(slope)) if slope != 0 else float('inf')
        row = {'f_hz': fc, 'zeta': zeta, 'g': gc, 'rising': bool(rising)}
        if y_conv is not None:
            row['g_conv'] = float(y_conv.real[k] + t * (y_conv.real[k + 1] - y_conv.real[k]))
        out.append(row)
    return out


def _locus_negative_damping(f, ywf, grid, f1):
    """Frequencies where a grid impedance on the locus gives negative net damping at the PoC.

    Along the locus perimeter the total admittance D = Y_wf + Y_g crosses the real axis; a crossing
    with Re{D} < 0 means a grid impedance on the locus resonates with the plant without damping."""
    hits = []
    if not grid.has_locus:
        return hits
    for k in range(len(f)):
        if ywf[k].real >= 0:
            continue
        hit = False
        for zp in grid.locus_perimeters(float(f[k] / f1)):
            d = ywf[k] + 1.0 / zp
            im = d.imag
            for a in range(len(d)):
                b = (a + 1) % len(d)
                if np.sign(im[a]) != np.sign(im[b]) and im[a] != 0:
                    t = abs(im[a]) / (abs(im[a]) + abs(im[b]))
                    re = d[a].real + t * (d[b].real - d[a].real)
                    if re < 0:
                        hit = True
                        break
            if hit:
                break
        if hit:
            hits.append(float(f[k]))
    return hits


# ----------------------------------------------------------------------------------------------
# data quality checks and registers
# ----------------------------------------------------------------------------------------------

def _kv_in_name(text):
    m = re.search(r'(\d+(?:[.,]\d+)?)\s*kV', str(text or ''), re.I)
    if not m:
        return None
    try:
        return float(m.group(1).replace(',', '.'))
    except ValueError:
        return None


def _data_qa(net, m, grid_info, plant, s):
    rows = []

    def add(item, finding, severity, action, data_class='estimated'):
        rows.append({'item': item, 'finding': finding, 'severity': severity, 'action': action, 'data_class': data_class})

    groups = {}
    for ln in m.lines:
        key = (ln['label'], round(ln['vn_kv'], 3), ln['r_km'], ln['x_km'], ln['c_km'])
        g = groups.setdefault(key, {'count': 0, 'km': 0.0, 'cat': m.line_category(ln)})
        g['count'] += 1
        g['km'] += ln['length']
    for (label, vn, r, x, c), g in groups.items():
        kv_name = _kv_in_name(label)
        if kv_name and abs(kv_name - vn) > 0.15 * vn:
            add(label, f"Cable type named for {kv_name:g} kV is used at {vn:g} kV ({g['count']} sections, "
                       f"{g['km']:.1f} km): its R, X and C belong to a {kv_name:g} kV design.",
                'medium', 'Replace with the parameters of the cable that is actually installed at this voltage.')
        if c > 0:
            if x > 0.25:
                add(label, f'Series reactance {x:.3f} ohm/km is above the 0.08 to 0.25 ohm/km of HV and MV cables '
                           f"({g['count']} sections, {g['km']:.1f} km, {g['cat']}).",
                    'high' if g['cat'] != 'array cable' else 'medium',
                    'Confirm the cable data with the manufacturer; it moves the export-system resonances.')
            elif x < 0.05:
                add(label, f'Series reactance {x:.3f} ohm/km is unusually low for a cable.', 'medium',
                    'Confirm the cable data with the manufacturer.')
            cnf = c * 1e9
            if cnf < 80 or cnf > 700:
                add(label, f'Capacitance {cnf:.0f} nF/km is outside the usual 80 to 700 nF/km.', 'medium',
                    'Confirm the cable data with the manufacturer.')
    # zero-sequence data
    try:
        cols = [c for c in ('r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km') if c in net.line.columns]
        if cols and len(net.line):
            vals = set(np.round(net.line[cols].astype(float).values.ravel(), 6))
            if len(vals) <= 2:
                add('Cable zero-sequence data', 'r0, x0 and c0 are identical placeholder values on all cables: the '
                    'zero-sequence (triplen) path cannot be modelled.', 'medium',
                    'Obtain the zero-sequence impedance and capacitance of every cable; sheath bonding and earthing data.',
                    'requires confirmation')
    except Exception:  # noqa: BLE001
        pass
    for t in m.trafos:
        if t['r1'] <= 0:
            add(t['label'], 'No short-circuit resistance (vkr = 0): the transformer adds no damping.', 'medium',
                'Use the load losses from the factory test.')
    if grid_info.get('replaced_min'):
        add('External grid: minimum short-circuit power', grid_info['replaced_min'], 'high',
            f"Obtain the minimum short-circuit power and the impedance loci from the {s['tso_name']}.", 'assumed')
    ssc = getattr(net, 'ssc', None)
    if ssc is not None and len(ssc):
        for c in m.converters:
            if c['kind'] != 'statcom':
                continue
            if c['l_c'] > 0.3:
                add(c['label'], f"Coupling reactance {c['l_c']:.2f} pu on the STATCOM rating ({c['sn_mva']:.0f} MVA) is "
                                'above the usual 0.10 to 0.20 pu (transformer plus phase reactor).', 'medium',
                    'Confirm the STATCOM transformer and reactor data with the supplier.')
    ms = _model_status(s, plant)
    src_txt = ('source currents entered in the dialog' if s['wtg_spectrum'] else
               'generic Norton source currents (% of rated current)')
    if ms['oem_wtg']:
        add('WTG converters', f"OEM Norton admittance entered as a table ({presets.describe_table(s['wtg_table'])}), "
                              f"with {src_txt}.", 'medium',
            'Confirm the model version, the power bins and the reference terminals: the table is applied at the '
            'converter terminals (the Static Generator bus); an equivalent that includes the turbine transformer must '
            'be de-embedded first.', 'provisional OEM')
    else:
        add('WTG converters', f"No OEM harmonic model for the {plant['n_wtg']} turbines: {src_txt} in parallel with the "
                              f"{ms['wtg_label']} admittance are used. A spectrum measured at the terminals "
                              '(IEC 61400-21-1) is not a Norton source current and is not used as one.', 'high',
            'Obtain the OEM Norton equivalent (IEC 61400-21-2: source currents with phase angles per power bin and the '
            'frequency-dependent admittance in positive and negative sequence) at HP3.', 'generic')
    if plant['n_statcom']:
        if ms['oem_statcom']:
            add('STATCOM', f"Supplier Norton admittance entered as a table ({presets.describe_table(s['statcom_table'])}).",
                'medium', 'Confirm the control mode and the model version with the supplier.', 'provisional OEM')
        else:
            add('STATCOM', f"No supplier harmonic model: {ms['statcom_label']} admittance and generic emission are used.",
                'high', 'Obtain the STATCOM harmonic model (emission and output impedance, control mode) from the supplier '
                        '(HP3).', 'generic')
    for sh in m.shunts:
        if sh['kind'] == 'reactor' and sh['p_mw'] <= 0:
            add(sh['label'], 'No losses given: the reactor is modelled without damping.', 'low',
                'Use the reactor losses (Q factor) from the factory test.')
    return rows


def _data_register(m, plant, grid_info, s, filt):
    reg = []

    def add(component, quantity, value, source, data_class, status):
        reg.append({'component': component, 'quantity': quantity, 'value': value, 'source': source,
                    'data_class': data_class, 'status': status})

    tso = s['tso_name']
    add('External grid', 'maximum short-circuit power', f"{grid_info['sc_max']:,.0f} MVA (R/X {grid_info['rx_max']:g})",
        'network model' if not s['s_sc_max'] else 'study dialog', 'assumed', f'to be confirmed by the {tso}')
    add('External grid', 'minimum short-circuit power', f"{grid_info['sc_min']:,.0f} MVA (R/X {grid_info['rx_min']:g})",
        grid_info['min_source'], 'assumed', f'to be confirmed by the {tso}')
    loc = grid_info['locus']
    loc_txt = {'sector': f"generic sector, angle {s['locus_angle_min']:g} to +{s['locus_angle_max']:g} deg",
               'sector_bands': 'sectors per order band (illustrative): ' + presets.describe_bands(s['locus_shapes']),
               'tso': 'TSO loci entered: ' + presets.describe_shapes(s['locus_shapes']),
               'none': 'not used'}[loc]
    add('External grid', 'harmonic impedance loci', loc_txt, 'study dialog',
        'requires confirmation' if loc == 'tso' else 'generic',
        f'confirm the {tso} revision and cases (normal, contingency, future)' if loc == 'tso' else
        f'requires the {tso} loci per order (normal, contingency, future)')
    lb = s['limit_basis']
    add('External grid', 'background distortion', lb['background'], 'study dialog',
        'requires confirmation' if s['background_type'] == 'values' else 'assumed',
        f'confirm the {tso} measurement period and percentile' if s['background_type'] == 'values' else
        f'requires the {tso} background (magnitudes, phases, correlation)')
    add('Point of Connection', 'planning levels', lb['planning_source'] + f"; THD {lb['planning_thd']:g} %",
        'requirement set' if not lb['entered_planning_orders'] else 'requirement set and study dialog',
        'generic' if lb['class'] == 'generic' else 'requires confirmation', f'confirm with the {tso}')
    add('Point of Connection', 'emission limits', f"{lb['short']}: {lb['method']}; THD {lb['thd_alloc']:.2f} %",
        lb['source'][:160], 'generic' if lb['class'] == 'generic' and not s['emission_limits'] else 'requires confirmation',
        f'requires the {tso} allocation for the connection' if lb['class'] != 'TSO data' else
        f'confirm the {tso} allocation revision')
    cats = {}
    for ln in m.lines:
        c = cats.setdefault(m.line_category(ln), {'n': 0, 'km': 0.0})
        c['n'] += 1
        c['km'] += ln['length']
    for cat, v in cats.items():
        add(cat.capitalize() + 's', 'R, X, C per km and route length', f"{v['n']} sections, {v['km']:.1f} km",
            'network model (Electrisim cable types)', 'estimated',
            'requires the manufacturer data: geometry, sheath bonding, frequency-dependent R and L, length tolerance')
    tcat = {}
    for t in m.trafos:
        tcat.setdefault(m.trafo_category(t), set()).add(t['label'])
    for cat, labels in tcat.items():
        add(cat.capitalize() + 's', 'vk, vkr, vector group, taps; harmonic resistance (Electra 167 model)',
            ', '.join(sorted(labels))[:160], 'network model', 'estimated',
            'requires the factory test reports and the frequency dependence of the resistance')
    for sh in m.shunts:
        add('Shunt reactor', 'Q, losses, step', f"{sh['label']}: {abs(sh['q_mvar']):.0f} Mvar in operation", 'network model',
            'estimated', 'requires the rating plate, the Q factor and the switching scheme')
    ms = _model_status(s, plant)
    if plant['n_wtg']:
        add('Wind turbines', 'harmonic emission (magnitude and phase per order)',
            'custom spectrum' if s['wtg_spectrum'] else 'generic spectrum (illustrative)', 'study defaults',
            'provisional OEM' if s['wtg_spectrum'] else 'generic', 'requires the OEM IEC 61400-21-1 data with phase angles (HP3)')
        add('Wind turbines', 'output impedance (positive and negative sequence)',
            ms['wtg_label'] + (f" ({presets.describe_table(s['wtg_table'])})" if ms['oem_wtg'] else ''),
            'study dialog' if ms['oem_wtg'] else ('CIGRE TB 928' if s['wtg_model'] == 'tb928_gfl' else 'study defaults'),
            ms['wtg_class'], 'confirm the OEM model version and operating points (HP3)' if ms['oem_wtg'] else
            'requires the OEM impedance model for all operating points (HP3)')
    if plant['n_statcom']:
        add('STATCOM', 'harmonic emission and output impedance',
            ms['statcom_label'] + (f" ({presets.describe_table(s['statcom_table'])})" if ms['oem_statcom'] else ''),
            'study dialog' if ms['oem_statcom'] else 'study defaults', ms['statcom_class'],
            'confirm the supplier model version and control mode (HP3)' if ms['oem_statcom'] else
            'requires the supplier model (HP3); no procurement decision on it')
    if filt:
        add('Harmonic filter', 'C, L, R and ratings', filt.get('summary', ''), 'designed in this study', 'estimated',
            'preliminary: freeze only after HP3 and HP4 (HP5)')
    return reg


# ----------------------------------------------------------------------------------------------
# the study
# ----------------------------------------------------------------------------------------------

def _plant_info(net, m):
    wt = [c for c in m.converters if c['kind'] == 'wtg']
    st = [c for c in m.converters if c['kind'] == 'statcom']
    p_rated = sum(abs(_num(net.sgen.loc[c['index'], 'p_mw'], 0.0)) for c in wt)
    return {'n_wtg': len(wt), 'n_statcom': len(st), 'p_rated': p_rated,
            's_wtg': sum(c['sn_mva'] for c in wt), 'wtg_sn': wt[0]['sn_mva'] if wt else None,
            'wtg_kv': wt[0]['vn_kv'] if wt else None, 'statcom_mvar': sum(c['sn_mva'] for c in st)}


def _model_status(s, plant):
    """Labels and data classes of the converter models in use."""
    w = presets.WTG_MODELS[s['wtg_model']]
    st = presets.STATCOM_MODELS[s['statcom_model']]
    oem_wtg = s['wtg_model'] == 'table'
    oem_st = s['statcom_model'] == 'table'
    return {'wtg_label': w['label'], 'wtg_class': w['class'], 'statcom_label': st['label'], 'statcom_class': st['class'],
            'oem_wtg': oem_wtg, 'oem_statcom': oem_st, 'oem_all': oem_wtg and (oem_st or not plant['n_statcom'])}


def _grid_info(net, s, plant, warnings):
    eg = net.ext_grid[[_flag(v, True) for v in net.ext_grid.in_service]].iloc[0]
    sc_max = s['s_sc_max'] or _num(eg.get('s_sc_max_mva')) or 10000.0
    sc_min_model = _num(eg.get('s_sc_min_mva'))
    sc_min = s['s_sc_min'] or sc_min_model
    rx_max = s['rx_max'] if s['rx_max'] is not None else (_num(eg.get('rx_max')) or 0.1)
    rx_min = s['rx_min'] if s['rx_min'] is not None else (_num(eg.get('rx_min')) or rx_max)
    info = {'sc_max': sc_max, 'rx_max': rx_max, 'rx_min': rx_min, 'replaced_min': None,
            'min_source': 'study dialog' if s['s_sc_min'] else 'network model'}
    if not sc_min or sc_min < 0.05 * sc_max or sc_min < 3.0 * plant['p_rated']:
        new = 0.25 * sc_max
        info['replaced_min'] = (f"Minimum short-circuit power {sc_min or 0:,.0f} MVA is not credible for a "
                                f"{plant['p_rated']:.0f} MW plant at this voltage (below 5 % of the maximum or 3 times "
                                f"the plant rating); {new:,.0f} MVA (25 % of the maximum) is assumed.")
        warnings.append(info['replaced_min'])
        sc_min = new
        info['min_source'] = 'assumed (25 % of the maximum)'
    if sc_min > sc_max:
        sc_min, sc_max = sc_max, sc_min
    info['sc_min'] = sc_min
    info['sc_max'] = sc_max
    s_t = s['s_t_mva'] or 4.0 * max(plant['p_rated'], 1.0)
    info['s_t'] = s_t
    return info


def _fd_options(s):
    """Converter model options of the frequency-domain model."""
    st = presets.STATCOM_MODELS[s['statcom_model']]
    return {'statcom_mode': s['statcom_mode'], 'wtg_model': presets.WTG_MODELS[s['wtg_model']]['fd'],
            'statcom_model': st['fd'], 'statcom_params': dict(st['params']) or None,
            'wtg_table': s['wtg_table'], 'statcom_table': s['statcom_table']}


def _planning(s, orders, poc_kv):
    """Planning level per order (%): the requirement set's table, replaced by values entered in the dialog."""
    rs = s['rs']
    return np.array([s['planning_levels'].get(int(h), presets.planning_level(rs, h, poc_kv)) for h in orders])


def _background(s, orders, planning):
    t = s['background_type']
    if t == 'values':
        return np.array([s['background_values'].get(int(h), 0.0) for h in orders], dtype=float)
    if t == 'illustrative_ehv':
        return np.array([min(presets.illustrative_background(h), 0.9 * planning[k]) for k, h in enumerate(orders)])
    if t == 'none':
        return np.zeros(len(orders))
    return s['background_fraction'] * np.asarray(planning, dtype=float)


def _emission_limits(s, orders, background, planning, plant, grid_info, warnings):
    """Emission limit of the plant per order (%) by the requirement set; values entered in the dialog
    replace it order by order."""
    rs = s['rs']
    lim, src = [], []
    for k, h in enumerate(orders):
        v = s['emission_limits'].get(int(h))
        if v is not None:
            lim.append(v)
            src.append('TSO limit (dialog)')
        else:
            lim.append(presets.emission_limit(rs, h, planning[k], background[k], plant['p_rated'], grid_info['s_t'],
                                              s['s_t_mva'], s['planning_margin']))
            src.append(rs['short'])
    lim = np.array(lim, dtype=float)
    low = lim < presets.LIMIT_FLOOR
    if low.any():
        warnings.append(f"No emission headroom at order(s) {_ranges(np.asarray(orders)[low])} (background at or above "
                        f"the planning level, or a zero limit): {presets.LIMIT_FLOOR:g} % is used so that the margins "
                        'can be computed.')
        lim = np.maximum(lim, presets.LIMIT_FLOOR)
    return lim, src


def _background_text(s):
    t = s['background_type']
    if t == 'fraction':
        return f"{s['background_fraction'] * 100:.0f} % of the planning level at every order (assumed)"
    if t == 'values':
        return 'TSO values entered in the dialog (0 at orders without a value)'
    return presets.BACKGROUND_TYPES[t]


def _limit_basis(s, orders, limits, planning, background, plant, grid_info, poc_kv):
    """The requirement set as applied: sources, method, THD limits (stored in s['limit_basis'])."""
    rs = s['rs']
    planning_thd = s['planning_thd'] or presets.planning_thd(rs, poc_kv)
    bg_thd = float(np.sqrt((np.asarray(background) ** 2).sum()))
    if s['emission_thd'] is not None:
        alloc, how = s['emission_thd'], 'entered in the dialog'
    else:
        alloc, how = presets.emission_thd(rs, limits, planning_thd, bg_thd, plant['p_rated'], grid_info['s_t'],
                                          s['s_t_mva'], s['planning_margin'])
    entered_lim = sorted(h for h in s['emission_limits'] if 2 <= h <= s['max_order'])
    entered_plan = sorted(h for h in s['planning_levels'] if 2 <= h <= s['max_order'])
    planning_src = presets.planning_source(rs, poc_kv)
    if entered_plan:
        planning_src += f"; values entered in the dialog at order(s) {_ranges(entered_plan)}"
    method = presets.method_text(rs, plant['p_rated'], grid_info['s_t'], s['s_t_mva'], s['planning_margin'])
    if entered_lim:
        method += f"; TSO limits entered in the dialog at order(s) {_ranges(entered_lim)}"
    return {'id': s['requirement_set'], 'label': rs['label'], 'short': rs['short'], 'class': rs['class'],
            'source': rs['source'], 'notes': list(rs['notes']), 'percentile': rs['percentile'],
            'planning_source': planning_src, 'method': method,
            'orders': [int(orders[0]), int(orders[-1])],
            'planning_thd': float(planning_thd) if s['planning_thd'] is None else float(s['planning_thd']),
            'planning_thd_source': 'entered in the dialog' if s['planning_thd'] else 'requirement set',
            'thd_alloc': max(float(alloc), presets.LIMIT_FLOOR), 'thd_alloc_how': how,
            'background': _background_text(s), 'background_thd': bg_thd,
            'entered_limit_orders': entered_lim, 'entered_planning_orders': entered_plan}


def _table_coverage(s, warnings):
    for kind, name in (('wtg', 'turbine'), ('statcom', 'STATCOM')):
        tab = s.get(kind + '_table')
        if not tab:
            continue
        lo, hi = s['scan_step_hz'], s['scan_max_hz']
        if tab['f_min'] > lo + 1e-6 or tab['f_max'] < hi - 1e-6:
            generic = 'TB 928 benchmark' if kind == 'wtg' else 'generic MMC grid-following'
            warnings.append(f"The {name} admittance table covers {tab['f_min']:g} to {tab['f_max']:g} Hz; the {generic} "
                            f'model is used outside it (the scan runs from {lo:g} to {hi:g} Hz).')
        if tab['neg'] is None:
            warnings.append(f'The {name} admittance table has no negative-sequence columns: the positive-sequence '
                            'values are used for the negative sequence (orders 3k+2 and the negative-sequence scan).')


def _scan_grid(s, f1, negative=False):
    """Scan frequencies: the coarse step over the range and a fine step from the 2nd to the 4th
    harmonic (positive sequence); twice the coarse step for the negative-sequence screening."""
    if negative:
        f = np.arange(2 * s['scan_step_hz'], s['scan_max_hz'] + 1e-9, 2 * s['scan_step_hz'])
        return f[np.abs(f - f1) > 1.5]
    coarse = np.arange(s['scan_step_hz'], s['scan_max_hz'] + 1e-9, s['scan_step_hz'])
    fine = np.arange(2 * f1, 4 * f1 + 1e-9, s['fine_step_hz'])
    f = np.unique(np.round(np.concatenate([coarse, fine]), 6))
    return f[np.abs(f - f1) > 1.5]


def _status(margin):
    if margin is None:
        return 'n/a'
    if margin < 0:
        return 'fail'
    if margin < LOW_MARGIN:
        return 'low margin'
    return 'pass'


def _study(in_data, x, progress=None, cancel=None):
    ctl = _Ctl(progress, cancel)
    t_start = time.time()
    params = in_data[x]
    f1 = 60.0 if abs((_num(params.get('frequency'), 50.0) or 50.0) - 60.0) < 1 else 50.0
    s = _settings(params, f1)
    warnings, assumptions, limitations = [], [], []

    ctl('Load flow with the plant controllers (base case)...')
    net, lf_result, err = _base_load_flow(in_data, x, f1)
    if err:
        raise StudyError(f'The base-case load flow did not solve, so the harmonic study cannot start: {err}')
    friendly = getattr(net, 'user_friendly_names', {}) or {}
    if not len(net.ext_grid):
        raise StudyError('The network has no External Grid: the Point of Connection is not defined.')
    warnings.extend(s['input_warnings'])
    opts = _fd_options(s)
    m0 = fd.FDNetwork(net, options=opts, friendly=friendly, f1=f1)
    if not any(c['kind'] == 'wtg' for c in m0.converters):
        raise StudyError('No converter-based generation (Static Generator / wind turbine) is connected to the PoC: '
                         'there is no harmonic source to assess.')
    plant = _plant_info(net, m0)
    grid_info = _grid_info(net, s, plant, warnings)
    topo = _topology(m0, net)
    if params.get('filter_at_poc'):         # export at grid voltage: no onshore transformer, the filter stands at the PoC
        topo['onshore_hv'] = None
    poc_kv = topo['poc_kv']
    grid = _Grid(s, poc_kv, grid_info['sc_max'], grid_info['sc_min'], grid_info['rx_max'], grid_info['rx_min'],
                 warnings)
    grid_info['locus'] = grid.locus
    obs_pts = _observation_points(m0, topo)
    floc = _filter_locations(m0, topo)
    filter_keys = [k for loc in floc for k in loc['keys']]
    orders = np.arange(2, s['max_order'] + 1)
    planning = _planning(s, orders, poc_kv)
    background = _background(s, orders, planning)
    limits, limit_src = _emission_limits(s, orders, background, planning, plant, grid_info, warnings)
    s['limit_basis'] = _limit_basis(s, orders, limits, planning, background, plant, grid_info, poc_kv)
    lb = s['limit_basis']
    if lb['thd_alloc'] <= presets.LIMIT_FLOOR + 1e-12:
        warnings.append(f"No THD headroom: the background THD ({lb['background_thd']:.2f} %, root-sum-square of the "
                        f"background over orders 2 to {s['max_order']}) leaves nothing below the THD planning level "
                        f"({lb['planning_thd']:g} %) with this method; {presets.LIMIT_FLOOR:g} % is used. A background "
                        'given as a fraction of the planning level at every order overstates the background THD.')
    scope = presets.voltage_check(s['rs'], poc_kv)
    if scope:
        warnings.append(scope)
    _table_coverage(s, warnings)
    scan_f = _scan_grid(s, f1)
    scan_f_neg = _scan_grid(s, f1, negative=True)

    base = _static_copy(net)
    sdefs, p_rated, _ = _scenarios(base, m0, topo, s['depth'])
    data_qa = _data_qa(net, m0, grid_info, plant, s)

    # ---- scenario load flows and solutions --------------------------------------------------
    solutions, scen = {}, []
    for k, sd in enumerate(sdefs):
        ctl(f"Scenario {sd['id']} ({k + 1}/{len(sdefs)}): {sd['name']}")
        n, ok = _run_scenario(base, sd)
        if sd.get('q_factor') is not None and sd['q_factor'] < 1.0:
            sd['name'] += (f" - turbine Q limited to {sd['q_factor'] * 100:.0f} % of the target (voltages within "
                           '0.90-1.10 pu and STATCOM rating, no plant controller)')
            warnings.append(f"Scenario {sd['id']}: the turbine reactive power of cos phi 0.95 drives the voltages or the "
                            f"STATCOMs out of their range without the plant controller; {sd['q_factor'] * 100:.0f} % of it "
                            'is applied.')
        if sd.get('reactors_added'):
            sd['name'] += (f" - shunt reactor step(s) added ({', '.join(sd['reactors_added'])}) to keep the STATCOMs "
                           'within their rating (no plant controller)')
        if ok and sd.get('statcom_loading', 0.0) > 1.02:
            warnings.append(f"Scenario {sd['id']}: the STATCOMs run at {sd['statcom_loading'] * 100:.0f} % of their "
                            'reactive rating at the fundamental (no plant controller and no reactor step left); the '
                            'STATCOM duty in this scenario includes that overload.')
        if not ok:
            warnings.append(f"Scenario {sd['id']}: the load flow did not converge; the fundamental-frequency loading "
                            'is taken from the base case.')
        try:
            model = fd.FDNetwork(n, options=opts, friendly=friendly, f1=f1)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Scenario {sd['id']} skipped: {exc}")
            continue
        sig = model.signature()
        if sig not in solutions:
            solutions[sig] = _Solution(model, s, orders, [pt['key'] for pt in obs_pts], filter_keys, scan_f, ctl,
                                       neg_f=scan_f_neg)
        lf = _lf_summary(n if ok else net, ok)
        scen.append({'def': sd, 'net': n if ok else net, 'sig': sig, 'lf_ok': ok, 'lf': lf})
    if not scen:
        raise StudyError('No scenario could be built.')
    base_sig = scen[0]['sig']
    ctl(f'{len(solutions)} distinct network configurations solved over {len(scan_f)} scan frequencies '
        f'and {len(orders)} harmonic orders.')

    # ---- resonance scans with refinement ------------------------------------------------------
    ctl('Frequency scans: resonance detection and local refinement...')
    res_by_sig = {}
    for sig, sol in solutions.items():
        ctl.check()
        res_by_sig[sig] = _resonances(sol, grid, s, refine=True, full=(sig == base_sig))
    ctl('Resonance mode analysis of the critical resonances...')
    base_sol = solutions[base_sig]
    rma = _critical_rma(base_sol, grid, res_by_sig[base_sig], obs_pts)

    # ---- harmonic load flow and compliance ---------------------------------------------------
    ctl('Harmonic load flow and compliance for all scenarios and grid cases...')
    comp = _compliance(scen, solutions, grid, s, orders, background, limits, planning, obs_pts, ctl)

    # ---- aggregation methods and Monte Carlo --------------------------------------------------
    ctl('Aggregation: coherent, IEC summation, vector summation and Monte Carlo...')
    agg = _aggregation_study(scen[0], base_sol, grid, s, orders, background, limits, planning)

    # ---- stability -------------------------------------------------------------------------
    ctl('Harmonic stability screening...')
    stab = _stability(solutions, scen, grid, s, topo, obs_pts, plant, grid_info, m0)

    # ---- mitigation and filter -----------------------------------------------------------------
    mitigation, filt = _mitigation(comp, res_by_sig, stab, solutions, scen, grid, s, orders, background, limits,
                                   planning, floc, ctl)
    if filt is not None:
        ctl('Harmonic stability screening with the filter in service...')
        filt['stability'] = _stability(solutions, scen, grid, s, topo, obs_pts, plant, grid_info, m0,
                                       yf_fn=filt['yf_fn'])

    # ---- sensitivity ---------------------------------------------------------------------------
    ctl('Sensitivity to component tolerances and model uncertainty...')
    sens = _sensitivity(scen[0], base_sol, res_by_sig[base_sig], comp, grid, s, orders, background, limits, planning,
                        obs_pts, filter_keys, opts, friendly, filt, ctl)

    # ---- verification ------------------------------------------------------------------------
    ctl('Model verification checks...')
    verification = _verification(net, m0, base_sol, res_by_sig[base_sig], grid, s, lf_result, scen)

    ctl('Registers, conclusions and deliverables...')
    out = _report(s, net, m0, plant, grid_info, grid, topo, obs_pts, scen, solutions, res_by_sig, rma, comp, agg,
                  stab, mitigation, filt, sens, verification, data_qa, warnings, orders, background, limits, planning,
                  limit_src, in_data, t_start)
    return out


# ----------------------------------------------------------------------------------------------
# load-flow summary
# ----------------------------------------------------------------------------------------------

def _lf_summary(n, ok):
    try:
        eg = n.res_ext_grid
        out = {'converged': bool(ok), 'p_poc_mw': _r(-eg.p_mw.sum(), 2), 'q_poc_mvar': _r(-eg.q_mvar.sum(), 2),
               'p_wtg_mw': _r(n.res_sgen.p_mw[n.sgen.in_service].sum(), 2) if len(n.sgen) else 0.0,
               'q_wtg_mvar': _r(n.res_sgen.q_mvar[n.sgen.in_service].sum(), 2) if len(n.sgen) else 0.0,
               'vm_min': _r(n.res_bus.vm_pu.min(), 4), 'vm_max': _r(n.res_bus.vm_pu.max(), 4),
               'n_wtg': int(n.sgen.in_service.sum()) if len(n.sgen) else 0}
        if len(getattr(n, 'ssc', [])):
            out['q_statcom_mvar'] = _r(-n.res_ssc.q_mvar[n.ssc.in_service].sum(), 2)
        if len(n.shunt):
            out['q_reactors_mvar'] = _r(n.res_shunt.q_mvar[n.shunt.in_service].sum(), 2)
        return out
    except Exception:  # noqa: BLE001
        return {'converged': bool(ok)}


# ----------------------------------------------------------------------------------------------
# resonance analysis of one solution
# ----------------------------------------------------------------------------------------------

def _scan_curves(sol, grid, seq=1, yf=None, filt_nodes=()):
    """Driving-point impedance over the scan at every observation node for G0 (grid open), G1, G2."""
    f = sol.f
    h = f / sol.f1
    curves = {}
    for gid in ('G0', 'G1', 'G2'):
        yg = None if gid == 'G0' else grid.y_sc(gid, h)
        Z = sol.scan_Z(yg, yf, filt_nodes, seq=seq)
        curves[gid] = np.stack([Z[:, sol.r_of[nd], sol.r_of[nd]] for nd in sol.rset], axis=1)
    return curves


def _locus_envelope(sol, grid, yf=None, filt_nodes=()):
    """Largest |Z| at the PoC and largest |k_h| over the impedance locus at every scan frequency."""
    if not grid.has_locus:
        return None, None
    f = sol.f
    zwf = sol.scan_Z(None, yf, filt_nodes)[:, sol.r_of[sol.p], sol.r_of[sol.p]]
    zl = grid.locus_z(f / sol.f1)
    zpar = zwf[:, None] * zl / (zwf[:, None] + zl)
    k = zwf[:, None] / (zwf[:, None] + zl)
    return np.abs(zpar).max(axis=1), np.abs(k).max(axis=1)


def _resonances(sol, grid, s, refine=True, full=False):
    """Peaks of the driving-point impedances; local refinement around them; resolution check.

    The refinement (``refine_step_hz`` within one coarse step of a peak) covers the PoC peaks of
    the open, maximum and minimum grid cases and, with ``full`` (base configuration), the two
    largest peaks at every observation node for the maximum and minimum grid cases."""
    f1 = sol.f1
    coarse_f = sol.f.copy()
    curves = _scan_curves(sol, grid)
    windows = []
    step = s['scan_step_hz']
    found = []
    for gid, Z in curves.items():
        for j, nd in enumerate(sol.rset):
            for kind in ('max', 'min'):
                idx = _peaks(sol.f, Z[:, j], kind, count=6)
                for i in idx:
                    found.append((gid, nd, kind, float(sol.f[i]), float(abs(Z[i, j]))))
                if kind != 'max':
                    continue
                if nd == sol.p:
                    windows.extend(float(sol.f[i]) for i in idx)
                elif full and gid != 'G0':
                    windows.extend(float(sol.f[i]) for i in sorted(idx, key=lambda i: -abs(Z[i, j]))[:2])
    n_added = 0
    centres = sorted(set(np.round(windows, 3)))
    if refine and centres:
        rs = s['refine_step_hz']
        f_new = np.concatenate([np.arange(fc - step, fc + step + 1e-9, rs) for fc in centres])
        f_new = f_new[(f_new > 1.0) & (np.abs(f_new - f1) > 1.5)]
        n_added = sol.add_frequencies(f_new)
        sol.refined = True
        curves = _scan_curves(sol, grid)
    # peaks on the refined data, matched to the coarse ones (resolution independence)
    zb = {nd: sol.model.nodes[nd]['vn_kv'] ** 2 / S_BASE for nd in sol.rset}
    peaks = []
    for gid, Z in curves.items():
        for j, nd in enumerate(sol.rset):
            zabs = np.abs(Z[:, j])
            for kind in ('max', 'min'):
                for i in _peaks(sol.f, Z[:, j], kind, count=6):
                    fr = float(sol.f[i])
                    co = [c for c in found if c[0] == gid and c[1] == nd and c[2] == kind and abs(c[3] - fr) <= 2 * step]
                    c0 = min(co, key=lambda c: abs(c[3] - fr)) if co else None
                    q = fd.quality_factor(sol.f, zabs, i) if kind == 'max' else None
                    peaks.append({'grid': gid, 'node': nd, 'kind': 'parallel' if kind == 'max' else 'series',
                                  'f_hz': fr, 'z_ohm': float(zabs[i] * zb[nd]),
                                  'angle_deg': float(np.degrees(np.angle(Z[i, j]))), 'q': q,
                                  'coarse_f_hz': c0[3] if c0 else None,
                                  'coarse_z_ohm': c0[4] * zb[nd] if c0 else None})
    env_z, env_k = _locus_envelope(sol, grid)
    return {'curves': curves, 'peaks': peaks, 'env_z': env_z, 'env_k': env_k, 'coarse_n': len(coarse_f),
            'refined_n': int(n_added), 'refine_windows': len(centres)}


def _critical_rma(sol, grid, res, obs_pts):
    """Root cause (resonance mode analysis) of the main resonances of the base configuration."""
    out = []
    p = sol.p
    zb_p = sol.model.nodes[p]['vn_kv'] ** 2 / S_BASE
    cands = []
    for gid in ('G1', 'G2', 'G0'):
        pk = [r for r in res['peaks'] if r['grid'] == gid and r['node'] == p and r['kind'] == 'parallel']
        for r in sorted(pk, key=lambda r: -r['z_ohm'])[:3]:
            cands.append((r, p))
    for pt in obs_pts:
        nd = sol.obs.get(pt['key'])
        if nd is None or nd == p or 'offshore' not in pt['role']:
            continue
        pk = [r for r in res['peaks'] if r['grid'] == 'G1' and r['node'] == nd and r['kind'] == 'parallel']
        for r in sorted(pk, key=lambda r: -r['z_ohm'])[:1]:
            cands.append((r, nd))
    seen = set()
    for r, nd in cands:
        key = (round(r['f_hz'] / 10.0), r['grid'], nd)
        if key in seen:
            continue
        seen.add(key)
        zg = None
        if r['grid'] in ('G1', 'G2'):
            zg = 1.0 / grid.y_sc(r['grid'], np.array([r['f_hz'] / sol.f1]))[0]
        try:
            ma = fd.modal_analysis(sol.model, r['f_hz'], nd, seq=1, grid_z=zg)
        except Exception:  # noqa: BLE001
            continue
        out.append({'grid': r['grid'], 'node_label': sol.model.nodes[nd]['label'], 'f_hz': _r(r['f_hz'], 2),
                    'z_ohm': _sig(r['z_ohm']), 'q': _r(r['q'], 1),
                    'modal_impedance_ohm': _sig(abs(ma['modal_impedance_pu']) * sol.model.nodes[nd]['vn_kv'] ** 2 / S_BASE),
                    'share_of_driving_point': _r(ma['share_of_driving_point'], 2),
                    'buses': [{'label': b['label'], 'vn_kv': b['vn_kv'], 'participation': _r(b['participation'], 3)}
                              for b in ma['buses']],
                    'capacitive': ma['capacitive'], 'inductive': ma['inductive'], 'damping': ma['damping'],
                    'elements': ma['elements'], 'negative_damping': ma['negative_damping'],
                    'explanation': _explain_mode(ma, r, sol.f1)})
    return out


def _explain_mode(ma, r, f1):
    cap = ma['capacitive'][:2]
    ind = ma['inductive'][:3]
    damp = [d for d in ma['damping'] if d['percent'] > 0][:2]
    neg = [d for d in ma['damping'] if d['percent'] < 0]
    txt = (f"{'Parallel' if r['kind'] == 'parallel' else 'Series'} resonance at {r['f_hz']:.1f} Hz (order {r['f_hz'] / f1:.2f}): "
           + ' and '.join(f"{c['category']} ({c['percent']:.0f} %)" for c in cap) + ' capacitance against '
           + ', '.join(f"{c['category']} ({c['percent']:.0f} %)" for c in ind) + ' inductance.')
    if damp:
        txt += ' Damped mainly by ' + ', '.join(f"{d['category']} ({d['percent']:.0f} %)" for d in damp) + '.'
    if neg:
        txt += ' Negative damping from ' + ', '.join(d['category'].replace(' (negative damping)', '') for d in neg) + '.'
    return txt


# ----------------------------------------------------------------------------------------------
# compliance
# ----------------------------------------------------------------------------------------------

def _compliance(scen, solutions, grid, s, orders, background, limits, planning, obs_pts, ctl, yf_fn=None,
                filt_nodes_fn=None, keep_stress=True):
    """Harmonic load flow of every scenario and grid case.

    yf_fn(sol) -> (yf (H, k), filt_nodes) adds filters by rank updates (filter verification)."""
    H = len(orders)
    E = background / 100.0
    alpha = _alpha(orders)
    # compliance cases (the locus where there is one) and the informative short-circuit equivalents
    poc = {'owf': np.zeros(H), 'comb': np.zeros(H), 'k': np.zeros(H), 'i_grid_a': np.zeros(H),
           'owf_at': [None] * H, 'comb_at': [None] * H, 'k_at': [None] * H,
           'coh': np.zeros(H), 'iec': np.zeros(H), 'vec': np.zeros(H)}
    poc_info = {'owf': np.zeros(H), 'comb': np.zeros(H), 'k': np.zeros(H),
                'owf_at': [None] * H, 'comb_at': [None] * H, 'k_at': [None] * H}
    thd = []
    per_scen = []
    nodes_max = {}
    stress = {}
    poc_kv = grid.vn
    i_base_a = S_BASE / (SQ3 * poc_kv) * 1000.0
    for sc in scen:
        ctl.check()
        sol = solutions[sc['sig']]
        n = sc['net']
        I = _source_currents(sol, s, orders)
        delta = _angles(sol, n)
        yf, fnodes = (None, ())
        if yf_fn is not None:
            yf, fnodes = yf_fn(sol)
        els = _element_index(sol.model)
        fund = [_fundamental(sol.model, n, el) for el in els]
        sc_rows = {}
        for case in grid.cases:
            r = _poc_case(sol, I, delta, E, grid, case, s['aggregation'], yf, fnodes)
            tag = f"{sc['def']['id']}/{case['id']}"
            target = poc if case['compliance'] else poc_info
            for k in range(H):
                for key in ('owf', 'comb', 'k'):
                    if r[key][k] > target[key][k] + 1e-15:
                        target[key][k] = r[key][k]
                        target[key + '_at'][k] = tag
                if case['compliance']:
                    for key in ('coh', 'iec', 'vec'):
                        poc[key][k] = max(poc[key][k], r[key][k])
                    poc['i_grid_a'][k] = max(poc['i_grid_a'][k], r['i_grid'][k] * i_base_a)
            owf_pct = r['owf'] * 100.0
            comb_pct = r['comb'] * 100.0
            thd.append({'scenario': sc['def']['id'], 'grid': case['id'], 'compliance': case['compliance'],
                        'thd_owf': float(np.sqrt((owf_pct ** 2).sum())), 'thd_comb': float(np.sqrt((comb_pct ** 2).sum()))})
            sc_rows[case['id']] = {'emission_margin_min': float(np.min(100.0 * (limits - owf_pct) / limits)),
                                   'combined_margin_min': float(np.min(100.0 * (planning - comb_pct) / planning)),
                                   'k_max': float(r['k'].max()),
                                   'worst_order_emission': int(orders[int(np.argmin((limits - owf_pct) / limits))]),
                                   'worst_order_combined': int(orders[int(np.argmin((planning - comb_pct) / planning))]),
                                   'compliance': case['compliance']}
            if not case['compliance']:
                continue
            # internal levels and equipment stress at the worst grid point of the combined PoC distortion
            yg = r['yg_comb'] if case['kind'] == 'locus' else grid.y_sc(case['id'], orders)
            ff = _full_flow(sol, I, E, yg, yf, fnodes)
            for nd in range(sol.model.n):
                key = sol.model.nodes[nd]['key']
                rec = nodes_max.setdefault(key, {'label': sol.model.nodes[nd]['label'], 'vn_kv': sol.model.nodes[nd]['vn_kv'],
                                                 'comb': np.zeros(H), 'owf': np.zeros(H), 'at': [None] * H})
                v = ff['node_comb'][:, nd] * 100.0
                better = v > rec['comb']
                if better.any():
                    for k in np.where(better)[0]:
                        rec['at'][k] = tag
                    rec['comb'] = np.maximum(rec['comb'], v)
                rec['owf'] = np.maximum(rec['owf'], ff['node_owf'][:, nd] * 100.0)
            if keep_stress:
                _accumulate_stress(stress, sol, els, fund, ff['currents'], orders, tag)
        per_scen.append({'id': sc['def']['id'], 'name': sc['def']['name'], 'group': sc['def']['group'],
                         'lf': sc['lf'], 'cases': sc_rows, 'n_sources': len(sol.src)})
    return {'poc': poc, 'poc_info': poc_info, 'thd': thd, 'scenarios': per_scen, 'nodes': nodes_max, 'stress': stress}


def _accumulate_stress(stress, sol, els, fund, currents, orders, tag):
    m = sol.model
    h = orders.astype(float)
    kr = fd.skin_factor(h, m.opts['cable_r_model'])
    for e, el in enumerate(els):
        i1, rated, end = fund[e]
        if rated <= 0:
            continue
        vn = m.nodes[end]['vn_kv']
        ih = currents[:, e] * S_BASE / (SQ3 * vn)          # kA
        ih2 = float((ih ** 2).sum())
        thd_rated = 100.0 * math.sqrt(ih2) / rated
        imax = int(np.argmax(ih))
        rms = 100.0 * math.sqrt(i1 ** 2 + ih2) / rated
        metric = {'thd_rated': thd_rated, 'max_ih_pct': 100.0 * float(ih[imax]) / rated, 'max_ih_order': int(orders[imax]),
                  'rms_pct': rms, 'i1_ka': i1, 'rated_ka': rated, 'ih_ka': ih}
        if el['type'] == 'line':
            metric['eff_pct'] = 100.0 * math.sqrt(i1 ** 2 + float((ih ** 2 * kr).sum())) / rated
        if el['type'] == 'trafo' and i1 >= 0.1 * rated:
            metric['fhl'] = (i1 ** 2 + float((ih ** 2 * h ** 2).sum())) / (i1 ** 2 + ih2)
        key = (el['type'], el['label'], el.get('name'), el.get('leg'))
        old = stress.get(key)
        gov = metric.get('eff_pct', metric['rms_pct'])
        i1_pct = 100.0 * i1 / rated
        # harmonic increment of the loading, and the loading where the fundamental alone is within the rating
        inc = gov - i1_pct
        gov_fund_ok = gov if i1_pct <= 100.0 else 0.0
        if old is None:
            stress[key] = {'el': el, 'max': dict(metric), 'gov': gov, 'at': tag, 'thd_at': tag,
                           'i1_pct_max': i1_pct, 'i1_at': tag, 'inc_max': inc, 'gov_fund_ok': gov_fund_ok,
                           'fund_ok_at': tag}
        else:
            if i1_pct > old['i1_pct_max']:
                old['i1_pct_max'] = i1_pct
                old['i1_at'] = tag
            old['inc_max'] = max(old['inc_max'], inc)
            if gov_fund_ok > old['gov_fund_ok']:
                old['gov_fund_ok'] = gov_fund_ok
                old['fund_ok_at'] = tag
            if gov > old['gov']:
                old['gov'] = gov
                old['at'] = tag
                for k in ('rms_pct', 'eff_pct', 'i1_ka'):
                    if k in metric:
                        old['max'][k] = metric[k]
            if metric['thd_rated'] > old['max']['thd_rated']:
                old['max']['thd_rated'] = metric['thd_rated']
                old['max']['ih_ka'] = metric['ih_ka']
                old['thd_at'] = tag
            if metric['max_ih_pct'] > old['max']['max_ih_pct']:
                old['max']['max_ih_pct'] = metric['max_ih_pct']
                old['max']['max_ih_order'] = metric['max_ih_order']
            if 'fhl' in metric and metric['fhl'] > old['max'].get('fhl', 0.0):
                old['max']['fhl'] = metric['fhl']


# ----------------------------------------------------------------------------------------------
# aggregation study and Monte Carlo
# ----------------------------------------------------------------------------------------------

def _mc_phase_spread(h):
    """Half-width (rad) of the random phase spread of identical turbines: correlated at low orders."""
    if h < 5:
        return math.radians(30.0)
    if h <= 10:
        return math.radians(90.0)
    return math.pi


def _aggregation_study(sc, sol, grid, s, orders, background, limits, planning, yf=None, filt_nodes=()):
    """PoC emission of the base scenario by the three aggregation methods, and a Monte Carlo run with
    random phases, turbine availability, grid impedance within the locus and background phase."""
    H = len(orders)
    E = background / 100.0
    I = _source_currents(sol, s, orders)
    delta = _angles(sol, sc['net'])
    rows = {}
    for case in grid.cases:
        r = _poc_case(sol, I, delta, E, grid, case, 'iec', yf, filt_nodes)
        rows[case['id']] = {'coherent': r['coh'] * 100, 'iec': r['iec'] * 100, 'vector': r['vec'] * 100}
    # Monte Carlo
    rng = np.random.default_rng(s['seed'])
    R = s['mc_runs']
    S = len(sol.src)
    is_wtg = np.array([c['kind'] == 'wtg' for c in sol.model.converters])
    vn = grid.vn
    zb = vn ** 2 / S_BASE
    if grid.locus == 'sector':
        mag = np.exp(rng.uniform(math.log(vn ** 2 / grid.sc_max), math.log(vn ** 2 / grid.sc_min), R)) / zb
        ang = np.radians(rng.uniform(s['locus_angle_min'], s['locus_angle_max'], R))
        z1 = mag * np.exp(1j * ang)          # per unit order; scaled by h below
        grid_desc = 'uniform within the sector locus (log-uniform |Z|, uniform angle)'
    else:
        sc_r = np.exp(rng.uniform(math.log(grid.sc_min), math.log(grid.sc_max), R))
        rx = rng.uniform(min(grid.rx_min, grid.rx_max), max(grid.rx_min, grid.rx_max), R)
        x1 = vn ** 2 / sc_r / np.sqrt(1 + rx ** 2)
        z1 = None
        grid_desc = 'short-circuit power log-uniform between the minimum and the maximum'
    avail = rng.random((R, S)) < 0.95
    avail[:, ~is_wtg] = True
    bg_phase = rng.uniform(0, 2 * math.pi, R)
    cp95_owf, cp95_comb, cp95_half, mean_owf, cp99 = [], [], [], [], []
    zpp, c0 = _poc_open(sol, I, yf, filt_nodes)            # open-grid PoC row with the filters
    for k, h in enumerate(orders):
        spread = _mc_phase_spread(h)
        eps = rng.uniform(-spread, spread, (R, S))
        eps[:, ~is_wtg] = rng.uniform(-math.pi, math.pi, (R, (~is_wtg).sum()))
        if z1 is not None:
            zg = z1 * h
        else:
            zg = (rx * x1 + 1j * h * x1) / zb
        yg = 1.0 / zg
        den = 1.0 + yg * zpp[k]                             # grid at the PoC: rank-one factor (R,)
        v = (c0[k][None, :] * avail * np.exp(1j * (h * delta[None, :] + eps))).sum(axis=1) / den
        kk = yg * zpp[k] / den
        comb = np.abs(v + kk * E[k] * np.exp(1j * bg_phase))
        owf = np.abs(v)
        cp95_owf.append(float(np.percentile(owf, 95)) * 100)
        cp99.append(float(np.percentile(owf, 99)) * 100)
        cp95_comb.append(float(np.percentile(comb, 95)) * 100)
        cp95_half.append(float(np.percentile(owf[: R // 2], 95)) * 100)
        mean_owf.append(float(owf.mean()) * 100)
    cp95_owf = np.array(cp95_owf)
    conv = np.abs(np.array(cp95_half) - cp95_owf) / np.maximum(cp95_owf, 1e-12) * 100
    return {'by_grid': rows, 'mc': {'runs': R, 'cp95_owf': cp95_owf, 'cp99_owf': np.array(cp99),
                                     'cp95_comb': np.array(cp95_comb), 'mean_owf': np.array(mean_owf),
                                     'convergence_pct_max': float(conv.max()), 'grid': grid_desc,
                                     'phase_spread_deg': {'below 5th': 30, '5th to 10th': 90, 'above 10th': 180},
                                     'availability': 0.95, 'seed': s['seed']}}


# ----------------------------------------------------------------------------------------------
# stability
# ----------------------------------------------------------------------------------------------

def _stability(solutions, scen, grid, s, topo, obs_pts, plant, grid_info, m0, yf_fn=None):
    f1 = s['f1']
    base = solutions[scen[0]['sig']]
    fc = np.arange(10.0, s['scan_max_hz'] + 1e-9, 5.0)
    units = []
    ms = _model_status(s, plant)
    for kind, label in (('wtg', f"WTG converter ({ms['wtg_label']})"), ('statcom', f"STATCOM ({ms['statcom_label']})")):
        conv = [c for c in base.model.converters if c['kind'] == kind]
        if not conv:
            continue
        c = conv[0]
        yp = base.model.converter_admittance_own_base(c, fc, 1)
        yn = base.model.converter_admittance_own_base(c, fc, -1)
        units.append({'unit': label, 'kind': kind,
                      'non_passive_positive': _bands(fc, yp.real < 0), 'non_passive_negative': _bands(fc, yn.real < 0),
                      'curve': {'f': _sig_list(fc), 'g_pos': _sig_list(yp.real), 'b_pos': _sig_list(yp.imag),
                                'g_neg': _sig_list(yn.real), 'b_neg': _sig_list(yn.imag)}})
    lcl = _wtg_lcl_resonance(base.model)
    # plant passivity at the PoC and net damping at the converter terminals, per configuration
    configs = []
    seen = {}
    for sc in scen:
        seen.setdefault(sc['sig'], []).append(sc['def']['id'])
    stab_nodes = [(pt['key'], pt['role'], pt['label']) for pt in obs_pts
                  if pt['role'].startswith('WTG terminal') or pt['role'] == 'STATCOM terminal' or pt['role'] == 'PoC']
    min_zeta = None
    for sig, ids in seen.items():
        sol = solutions[sig]
        cfg = {'scenarios': ids, 'plant_non_passive': {}, 'locus_negative_damping_hz': [], 'net_damping': []}
        for seq, lab in ((1, 'positive'), (-1, 'negative')):
            if seq < 0 and sol.Zr_neg is None:
                continue
            fs = sol.freqs(seq)
            yf, fnodes = (None, ())
            if yf_fn is not None:
                yf, fnodes = yf_fn(sol, fs)
            Z = sol.scan_Z(None, yf, fnodes, seq=seq)
            zwf = Z[:, sol.r_of[sol.p], sol.r_of[sol.p]]
            cfg['plant_non_passive'][lab] = _bands(fs, zwf.real < 0)
            if seq > 0 and grid.has_locus:
                hits = _locus_negative_damping(fs, 1.0 / zwf, grid, f1)
                cfg['locus_negative_damping_hz'] = _bands_from_points(hits, s['scan_step_hz'])
            for gid in ('G1', 'G2'):
                Zg = sol.scan_Z(grid.y_sc(gid, fs / f1), yf, fnodes, seq=seq)
                for key, role, label in stab_nodes:
                    nd = sol.obs.get(key)
                    if nd is None:
                        continue
                    y = 1.0 / Zg[:, sol.r_of[nd], sol.r_of[nd]]
                    yc = np.zeros(len(fs), complex)
                    for c in sol.model.converters:
                        if c['node'] == nd:
                            yc += sol.model.converter_admittance(c, fs, seq)
                    for row in _net_damping(fs, y, yc):
                        if row['f_hz'] < 2 * f1:
                            continue
                        row.update({'node': label, 'role': role, 'grid': gid, 'sequence': lab})
                        cfg['net_damping'].append(row)
                        if min_zeta is None or row['zeta'] < min_zeta['zeta']:
                            min_zeta = dict(row, scenarios=ids)
        configs.append(cfg)
    # SCR screening
    scr = {'poc_max': grid_info['sc_max'] / max(plant['p_rated'], 1.0),
           'poc_min': grid_info['sc_min'] / max(plant['p_rated'], 1.0)}
    try:
        Y50 = base.model.build_Y([f1], seq=1, converters=False, grid_z=1.0 / grid.y_sc('G2', np.array([1.0]))[0])[0]
        Zb = np.linalg.inv(Y50)
        local = []
        for c in topo['circuits']:
            for b in c['offshore_busbars'][:1] + c['collection_busbars'][:1]:
                key = m0.nodes[b]['key']
                nd = base.key_idx.get(key)
                if nd is None:
                    continue
                ssc = S_BASE / abs(Zb[nd, nd])
                p_local = sum(abs(_num(scen[0]['net'].sgen.loc[i, 'p_mw'], 0.0)) for i in c['wtg_sgen'])
                local.append({'node': m0.nodes[b]['label'], 'vn_kv': m0.nodes[b]['vn_kv'], 's_sc_mva': ssc,
                              'p_mw': p_local, 'scr': ssc / max(p_local, 1.0)})
        scr['local'] = local
    except Exception:  # noqa: BLE001
        scr['local'] = []
    return {'units': units, 'lcl_resonance_hz': lcl, 'configs': configs, 'min_zeta': min_zeta, 'scr': scr}


def _bands_from_points(points, step):
    if not points:
        return []
    pts = sorted(points)
    out = [[pts[0], pts[0]]]
    for v in pts[1:]:
        if v - out[-1][1] <= 2.5 * step:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


# ----------------------------------------------------------------------------------------------
# mitigation: filter sizing and verification
# ----------------------------------------------------------------------------------------------

def _problem_orders(comp, orders, limits, planning):
    poc = comp['poc']
    em = 100.0 * (limits - poc['owf'] * 100) / limits
    cm = 100.0 * (planning - poc['comb'] * 100) / planning
    bad = [int(h) for k, h in enumerate(orders) if em[k] < 0 or cm[k] < 0]
    return bad, em, cm


def _filter_branches(design, s, loc_nodes, loc_kv):
    """Filter branches (spec per node) of a design: list of (node, spec) for every branch."""
    out = []
    for part in design['parts']:
        spec = fd.design_filter(part['type'], part['mvar'] / len(loc_nodes), loc_kv, part['order'], part['quality'], s['f1'])
        for nd in loc_nodes:
            out.append((nd, spec))
    return out


def _filter_y(branches, sol, f, scale=None):
    """Filter admittances (F, k) in pu at the nodes of the solution, grouped per node."""
    nodes = []
    for nd, _ in branches:
        if nd not in nodes:
            nodes.append(nd)
    y = np.zeros((len(f), len(nodes)), complex)
    for nd, spec in branches:
        sp = dict(spec)
        if scale:
            sp['c1_f'] *= scale.get('c', 1.0)
            if 'c2_f' in sp:
                sp['c2_f'] *= scale.get('c', 1.0)
            sp['l_h'] *= scale.get('l', 1.0)
            sp['r_ohm'] *= scale.get('r', 1.0)
        zb = sol.model.nodes[nd]['vn_kv'] ** 2 / S_BASE
        y[:, nodes.index(nd)] += fd.filter_admittance_siemens(f, sp) * zb
    return y, nodes


def _eval_design(design_branches_by_sig, solutions, scen, grid, s, orders, background, limits, planning,
                 order_mask=None, coarse=False):
    """Worst emission and combined margins (%) at the PoC over all configurations and grid cases.

    Every configuration (network signature) is evaluated with the load flow of its first scenario.
    ``order_mask`` limits the worst margins to some orders (filter part sizing); ``coarse`` uses the
    coarse locus perimeter (filter search)."""
    E = background / 100.0
    kmax = 0.0
    per_order_e = np.full(len(orders), 1e9)
    per_order_c = np.full(len(orders), 1e9)
    done = set()
    for sc in scen:
        if sc['sig'] in done:
            continue
        done.add(sc['sig'])
        sol = solutions[sc['sig']]
        branches = design_branches_by_sig(sol)
        yf, fnodes = (None, ())
        if branches:
            yf, fnodes = _filter_y(branches, sol, orders * s['f1'])
        I = _source_currents(sol, s, orders)
        delta = _angles(sol, sc['net'])
        for case in grid.compliance_cases:
            r = _poc_case(sol, I, delta, E, grid, case, s['aggregation'], yf, fnodes, coarse=coarse,
                         all_methods=False)
            em = 100.0 * (limits - r['owf'] * 100) / limits
            cm = 100.0 * (planning - r['comb'] * 100) / planning
            per_order_e = np.minimum(per_order_e, em)
            per_order_c = np.minimum(per_order_c, cm)
            kmax = max(kmax, float(r['k'].max()))
    mask = np.ones(len(orders), bool) if order_mask is None else np.asarray(order_mask, bool)
    return {'emission_margin': float(per_order_e[mask].min()), 'combined_margin': float(per_order_c[mask].min()),
            'k_max': kmax, 'per_order_e': per_order_e, 'per_order_c': per_order_c}


MORE_SIZES = 5       # larger filter sizes tried when the full check of the coarse choice fails


def _mitigation(comp, res_by_sig, stab, solutions, scen, grid, s, orders, background, limits, planning, floc, ctl):
    bad, em, cm = _problem_orders(comp, orders, limits, planning)
    options = [
        {'option': 'Turbine converter control or filter retuning (OEM)', 'assessment':
            'Requires the OEM; can shift the converter non-passive band and reduce the emission at specific orders. '
            'Cannot be quantified with generic data.', 'quantified': False},
        {'option': 'STATCOM active damping or harmonic current control', 'assessment':
            'An MMC STATCOM can provide damping in its control bandwidth (typically below 1 kHz) and active filtering '
            'of low orders; to be confirmed with the supplier.', 'quantified': False},
        {'option': 'Shunt reactor configuration', 'assessment':
            'The reactor steps move the low-order resonance of the export system; quantified in scenarios S12 and S13.',
         'quantified': True},
        {'option': 'Network reconfiguration (strings, export circuits)', 'assessment':
            'Resonances move with the number of strings and circuits in service; quantified in scenarios S10 and S11. '
            'Not a design measure for compliance.', 'quantified': True},
        {'option': 'Passive damped filter (C-type or second-order high-pass)', 'assessment':
            'Sized and verified below when the limits are exceeded.', 'quantified': True},
        {'option': 'Active filter or hybrid filter', 'assessment':
            'Possible where several orders are affected and a passive filter would be large; not sized here.',
         'quantified': False},
    ]
    out = {'problem_orders': bad, 'needed': bool(bad), 'options': options, 'candidates': [], 'selected': None,
           'reason': None}
    if not bad:
        out['reason'] = ('No order exceeds its limit in any scenario or grid case with the generic data, so no filter '
                         'is required at this stage. The conclusion must be re-checked with the TSO loci and '
                         'background and with the OEM models (HP2, HP3).')
        return out, None
    if not s['design_filter']:
        out['reason'] = 'Filter design is switched off in the study settings.'
        return out, None
    low = [h for h in bad if h <= 4]
    high = [h for h in bad if h >= 5]
    part_types = []          # (type, tuning order, problem orders the part is sized for)
    if low:
        part_types.append(('ctype', max(min(low) - 0.3, 1.6), low))
    if high:
        part_types.append(('hp2', max(0.9 * min(high), 4.6), high))
    out['reason'] = (f"Orders {', '.join(str(h) for h in bad)} exceed the emission limit or the combined planning level "
                     'in at least one scenario and grid case. A damped filter is the measure that can be quantified '
                     'with the data available; OEM measures and the TSO data may reduce or remove the need (HP4).')
    sizes = [10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250]
    qualities = {'ctype': [1.0, 2.0, 4.0], 'hp2': [0.7, 1.5, 3.0]}
    tried = [0]

    def evaluate(loc, parts, mask, coarse):
        tried[0] += 1
        design = {'location': loc, 'parts': [dict(p) for p in parts]}
        res = _eval_design(lambda sol, d=design: _branches_for(sol, d, s), solutions, scen, grid, s, orders,
                           background, limits, planning, order_mask=mask, coarse=coarse)
        return design, res

    def worst_of(res):
        return min(res['emission_margin'], res['combined_margin'])

    def size_part(loc, fixed, kind, h_t, mask):
        """One filter part for its orders (``mask``) with the parts ``fixed`` in service: the smallest
        size, over the quality factors, that clears these orders. When no size up to the largest one
        does, the part is insufficient: the result gives the best size and its margin."""
        _, r0 = evaluate(loc, fixed, mask, True)
        w0 = worst_of(r0)
        cands = []
        for q in qualities[kind]:
            for mv in sizes:
                ctl.check()
                part = {'type': kind, 'mvar': float(mv), 'order': float(h_t), 'quality': q}
                _, res = evaluate(loc, fixed + [part], mask, True)
                cands.append((float(mv), worst_of(res), part, res['k_max']))
                if worst_of(res) >= 0:
                    break
        feasible = [c for c in cands if c[1] >= 0]
        if feasible:
            c = min(feasible, key=lambda c: (c[0], -c[1]))
            return {'part': c[2], 'feasible': True, 'margin_without': w0, 'margin': c[1]}
        c = max(cands, key=lambda c: (c[1], -c[0]))
        return {'part': c[2], 'feasible': False, 'margin_without': w0, 'margin': c[1],
                'k_without': r0['k_max'], 'k': c[3]}

    def n_failing(res):
        return int(np.sum(np.minimum(res['per_order_e'], res['per_order_c']) < 0))

    names = {'ctype': 'C-type', 'hp2': 'second-order damped high-pass'}
    best = None
    for loc in floc:
        ctl(f"Filter sizing at {loc['label']}...")
        # 1. every part type alone for its own orders: the types that cannot clear them up to the largest
        #    size are not proposed (reported with their best effect)
        masks = {kind: np.isin(orders, part_orders) for kind, _, part_orders in part_types}
        alone = {kind: size_part(loc, [], kind, h_t, masks[kind]) for kind, h_t, _ in part_types}
        keep = [(kind, h_t) for kind, h_t, _ in part_types if alone[kind]['feasible']]
        insufficient = [{'type': names[kind], 'orders': [int(h) for h in part_orders],
                         'largest_mvar': float(max(sizes)), 'best_mvar': alone[kind]['part']['mvar'],
                         'margin_without_pct': _r(alone[kind]['margin_without'], 1),
                         'margin_best_pct': _r(alone[kind]['margin'], 1)}
                        for kind, _, part_orders in part_types if not alone[kind]['feasible']]
        if not keep:
            out['candidates'].append({'location': loc['label'], 'location_id': loc['id'], 'parts': [],
                                      'total_mvar': 0.0, 'feasible': False, 'insufficient_parts': insufficient})
            continue
        # 2. the parts that can clear their orders, sized in sequence with the parts before them in service;
        #    a second pass re-sizes every part with the others in service when the combination fails
        parts = []
        for kind, h_t in keep:
            parts.append(size_part(loc, parts, kind, h_t, masks[kind])['part'])
        design, res = evaluate(loc, parts, None, False)
        own = np.any([masks[kind] for kind, _ in keep], axis=0)
        if len(parts) > 1 and float(np.min(np.minimum(res['per_order_e'], res['per_order_c'])[own])) < 0:
            parts2 = list(parts)
            for i, (kind, h_t) in enumerate(keep):
                parts2[i] = size_part(loc, parts2[:i] + parts2[i + 1:], kind, h_t, masks[kind])['part']
            design2, res2 = evaluate(loc, parts2, None, False)
            if (n_failing(res2), -worst_of(res2)) < (n_failing(res), -worst_of(res)):
                parts, design, res = parts2, design2, res2
        # 3. the sizes come from a coarse search over the impedance area of the grid. Where the full area still
        #    leaves an order of these parts above its limit, the next larger sizes are tried there
        margin = lambda r, mask: float(np.min(np.minimum(r['per_order_e'], r['per_order_c'])[mask]))
        rows, last = [(parts, design, res)], (parts, res)
        while margin(last[1], own) < 0 and len(rows) <= MORE_SIZES:
            now, r_now = last
            i = min(range(len(keep)), key=lambda n: margin(r_now, masks[keep[n][0]]))
            size = next((v for v in sizes if v > now[i]['mvar']), None)
            if size is None:
                break
            ctl.check()
            larger = [now[:i] + [{**now[i], 'mvar': float(size), 'quality': q}] + now[i + 1:] for q in qualities[keep[i][0]]]
            found = [(p, *evaluate(loc, p, None, False)) for p in larger]
            rows.append(max(found, key=lambda x: (-n_failing(x[2]), margin(x[2], own))))
            last = rows[-1][0], rows[-1][2]
        parts, design, res = max(rows, key=lambda x: (-n_failing(x[2]), margin(x[2], own) >= 0, -sum(p['mvar'] for p in x[0])))
        total = sum(p['mvar'] for p in parts)
        row = {'location': loc['label'], 'location_id': loc['id'], 'parts': [dict(p) for p in parts],
               'total_mvar': total, 'emission_margin': res['emission_margin'],
               'combined_margin': res['combined_margin'], 'k_max': res['k_max'],
               'feasible': res['emission_margin'] >= 0 and res['combined_margin'] >= 0,
               'failing_orders': [int(h) for h, e, c in zip(orders, res['per_order_e'], res['per_order_c'])
                                  if min(e, c) < 0],
               'insufficient_parts': insufficient}
        out['candidates'].append(row)
        score = (-n_failing(res), -total)
        if best is None or score > best[0]:
            best = (score, design, row, res)
    if best is None:
        ins = out['candidates'][0].get('insufficient_parts', []) if out['candidates'] else []
        out['reason'] += (' No passive filter up to ' + f'{max(sizes)} Mvar per part clears the failing orders'
                          + (': ' + '; '.join(f"{p['type']} for orders {', '.join(map(str, p['orders']))} improves the "
                                              f"worst margin from {p['margin_without_pct']} % to {p['margin_best_pct']} % "
                                              f"at {p['best_mvar']:.0f} Mvar" for p in ins) if ins else '')
                          + '. No filter is proposed: the measures above and the TSO data are needed (HP2, HP4).')
        out['tried'] = tried[0]
        return out, None
    _, design, row, res = best
    out['selected'] = row
    out['tried'] = tried[0]
    if row['insufficient_parts']:
        tags = {int(h): comp['poc']['comb_at'][k] for k, h in enumerate(orders)}
        for p in row['insufficient_parts']:
            out['reason'] += (f" A {p['type']} filter cannot clear orders {', '.join(map(str, p['orders']))} "
                              f"(worst cases {', '.join(sorted({str(tags.get(h)) for h in p['orders']}))}): up to "
                              f"{p['largest_mvar']:.0f} Mvar it improves the worst margin from {p['margin_without_pct']} % "
                              f"to {p['margin_best_pct']} % only, so it is not proposed; these orders need the {s['tso_name']} "
                              'impedance locus and background at low orders, and operational measures for the '
                              'scenarios concerned (HP2, HP4).')
    ctl('Filter verification in all scenarios, grid cases and tolerances...')
    filt = _verify_filter(design, solutions, scen, grid, s, orders, background, limits, planning, comp, res_by_sig, ctl)
    filt['design'] = {'location': design['location']['label'], 'parts': design['parts']}
    filt['feasible'] = row['feasible']
    return out, filt


def _branches_for(sol, design, s):
    nodes = [sol.key_idx[k] for k in design['location']['keys'] if k in sol.key_idx]
    if not nodes:
        return []
    return _filter_branches(design, s, nodes, design['location']['vn_kv'])


def _verify_filter(design, solutions, scen, grid, s, orders, background, limits, planning, comp0, res_by_sig, ctl):
    f1 = s['f1']

    def yf_fn(sol, f=None, scale=None, drop_one=False):
        """Filter admittances (F, k) at frequencies f (default: the harmonic orders) and their nodes."""
        br = _branches_for(sol, design, s)
        if drop_one and len(br) > len(design['parts']):
            br = br[len(design['parts']):]
        if not br:
            return None, ()
        y, nodes = _filter_y(br, sol, orders * f1 if f is None else f, scale)
        return y, nodes

    # compliance with the filter in all scenarios
    comp = _compliance(scen, solutions, grid, s, orders, background, limits, planning, [], ctl,
                       yf_fn=yf_fn, keep_stress=True)
    # tolerances and partial availability
    tol_cases = [('C +5 %', {'c': 1.05}), ('C -5 %', {'c': 0.95}), ('L +3 %', {'l': 1.03}), ('L -3 %', {'l': 0.97}),
                 ('R +10 %', {'r': 1.10}), ('R -10 %', {'r': 0.90}),
                 ('detuned +2 % (C and L -2 %)', {'c': 0.98, 'l': 0.98}),
                 ('detuned -2 % (C and L +2 %)', {'c': 1.02, 'l': 1.02}),
                 ('failed capacitor units (C -8 %)', {'c': 0.92})]
    tol = []
    for name, sc_ in tol_cases:
        r = _eval_design(lambda sol, sc_=sc_: _scaled_branches(_branches_for(sol, design, s), sc_), solutions, scen,
                         grid, s, orders, background, limits, planning)
        tol.append({'case': name, 'emission_margin': r['emission_margin'], 'combined_margin': r['combined_margin'],
                    'k_max': r['k_max']})
    if len(design['location']['keys']) > 1:
        r = _eval_design(lambda sol: _branches_for(sol, design, s)[len(design['parts']):], solutions, scen, grid, s,
                         orders, background, limits, planning)
        tol.append({'case': 'one filter branch out of service', 'emission_margin': r['emission_margin'],
                    'combined_margin': r['combined_margin'], 'k_max': r['k_max']})
    # new resonances: PoC scans with and without filter for every configuration
    new_res = []
    for sig, sol in solutions.items():
        yf, fnodes = yf_fn(sol, sol.f)
        if yf is None:
            continue
        for gid in ('G1', 'G2'):
            yg = grid.y_sc(gid, sol.f / f1)
            z0 = np.abs(sol.scan_Z(yg)[:, sol.r_of[sol.p], sol.r_of[sol.p]])
            z1 = np.abs(sol.scan_Z(yg, yf, fnodes)[:, sol.r_of[sol.p], sol.r_of[sol.p]])
            for i in _peaks(sol.f, z1, 'max', count=8):
                if z1[i] > 1.05 * z0[i] and z1[i] > 0.5 * z0.max():
                    new_res.append({'configuration': sig[:8], 'grid': gid, 'f_hz': float(sol.f[i]),
                                    'z_with_filter_ohm': float(z1[i] * grid.vn ** 2 / S_BASE),
                                    'z_without_ohm': float(z0[i] * grid.vn ** 2 / S_BASE)})
    # filter element stress (worst over scenarios and grid cases) and 50 Hz duty
    elements = _filter_stress(design, solutions, scen, grid, s, orders, background)
    # PoC curves of the base configuration with the filter
    base = solutions[scen[0]['sig']]
    yf, fnodes = yf_fn(base, base.f)
    curves = _scan_curves(base, grid, yf=yf, filt_nodes=fnodes)
    env_z, env_k = _locus_envelope(base, grid, yf, fnodes)
    stab = None
    return {'compliance': comp, 'tolerances': tol, 'new_resonances': new_res, 'elements': elements,
            'curves': curves, 'env_z': env_z, 'env_k': env_k, 'stability': stab, 'yf_fn': yf_fn}


def _scaled_branches(branches, scale):
    out = []
    for nd, spec in branches:
        sp = dict(spec)
        sp['c1_f'] *= scale.get('c', 1.0)
        if 'c2_f' in sp:
            sp['c2_f'] *= scale.get('c', 1.0)
        sp['l_h'] *= scale.get('l', 1.0)
        sp['r_ohm'] *= scale.get('r', 1.0)
        out.append((nd, sp))
    return out


def _filter_stress(design, solutions, scen, grid, s, orders, background):
    """Voltages and currents of the filter components: fundamental plus harmonics (IEC summation),
    worst over the scenarios and grid cases."""
    f1 = s['f1']
    E = background / 100.0
    out = {}
    for sc in scen:
        sol = solutions[sc['sig']]
        br = _branches_for(sol, design, s)
        if not br:
            continue
        yf, fnodes = _filter_y(br, sol, orders * f1)
        I = _source_currents(sol, s, orders)
        for case in grid.compliance_cases:
            delta = _angles(sol, sc['net'])
            r = _poc_case(sol, I, delta, E, grid, case, s['aggregation'], yf, fnodes, all_methods=False)
            yg = r['yg_comb'] if case['kind'] == 'locus' else grid.y_sc(case['id'], orders)
            Z = sol.Z_full(yg, yf, fnodes)
            a = _alpha(orders)
            for nd, spec in br:
                vn = sol.model.nodes[nd]['vn_kv']
                vph = vn * 1e3 / SQ3
                V = np.concatenate([Z[:, nd, sol.src_cols] * I, (Z[:, nd, sol.col_of[sol.p]] * yg * E)[:, None]], axis=1)
                vh = (np.abs(V) ** a[:, None]).sum(axis=1) ** (1.0 / a) * vph       # V per order (phase)
                try:
                    vm = _num(sc['net'].res_bus.loc[sol.model.nodes[nd]['bus'], 'vm_pu'], 1.0) or 1.0
                except Exception:  # noqa: BLE001
                    vm = 1.0
                comp_ = _filter_components(spec, np.concatenate([[f1], orders * f1]),
                                           np.concatenate([[vm * vph], vh]))
                key = (design['location']['label'], spec['kind'], round(spec['c1_f'] * 1e9, 3))
                old = out.get(key)
                if old is None:
                    out[key] = dict(comp_, at=f"{sc['def']['id']}/{case['id']}")
                else:
                    for k2, v2 in comp_.items():
                        if isinstance(v2, (int, float)) and v2 > old.get(k2, -1e30):
                            old[k2] = v2
                            if k2 in ('c1_v_peak_kv', 'r_loss_kw'):
                                old['at'] = f"{sc['def']['id']}/{case['id']}"
    return list(out.values())


def _filter_components(spec, f, v):
    """RMS and peak duty of the filter components for phase voltages v (V) at frequencies f (Hz)."""
    w = 2 * math.pi * np.asarray(f)
    jw = 1j * w
    kind = spec['kind']
    if kind == 'ctype':
        zb = jw * spec['l_h'] + 1.0 / (jw * spec['c2_f'])
        zp = spec['r_ohm'] * zb / (spec['r_ohm'] + zb)          # R parallel to L-C2 (zero at f1: tuned branch)
        z = 1.0 / (jw * spec['c1_f']) + zp
        i = v / np.abs(z)
        vc1 = i / (w * spec['c1_f'])
        ir = i * np.abs(zb / (spec['r_ohm'] + zb))
        ilc = i * np.abs(spec['r_ohm'] / (spec['r_ohm'] + zb))
        vc2 = ilc / (w * spec['c2_f'])
        vl = ilc * w * spec['l_h']
    elif kind == 'hp2':
        zp = 1.0 / (1.0 / spec['r_ohm'] + 1.0 / (jw * spec['l_h']))
        z = 1.0 / (jw * spec['c1_f']) + zp
        i = v / np.abs(z)
        vc1 = i / (w * spec['c1_f'])
        ir = i * np.abs(jw * spec['l_h'] / (spec['r_ohm'] + jw * spec['l_h']))
        ilc = i * np.abs(spec['r_ohm'] / (spec['r_ohm'] + jw * spec['l_h']))
        vc2 = np.zeros_like(i)
        vl = ilc * w * spec['l_h']
    else:
        z = spec['r_ohm'] + jw * spec['l_h'] + 1.0 / (jw * spec['c1_f'])
        i = v / np.abs(z)
        vc1 = i / (w * spec['c1_f'])
        ir = i
        ilc = i
        vc2 = np.zeros_like(i)
        vl = i * w * spec['l_h']

    def rms(a):
        return float(np.sqrt((np.asarray(a) ** 2).sum()))

    q50 = 3 * v[0] * i[0] / 1e6
    return {'kind': kind, 'c1_uf': spec['c1_f'] * 1e6, 'c2_uf': spec.get('c2_f', 0.0) * 1e6, 'l_mh': spec['l_h'] * 1e3,
            'r_ohm': spec['r_ohm'], 'q_50hz_mvar': q50,
            'i_rms_a': rms(i), 'i_50hz_a': float(i[0]), 'c1_v_rms_kv': rms(vc1) / 1e3,
            'c1_v_peak_kv': math.sqrt(2) * float(np.sum(vc1)) / 1e3, 'c1_v_50hz_kv': float(vc1[0]) / 1e3,
            'c2_v_rms_kv': rms(vc2) / 1e3, 'l_i_rms_a': rms(ilc), 'r_i_rms_a': rms(ir),
            'r_loss_kw': 3 * spec['r_ohm'] * rms(ir) ** 2 / 1e3, 'r_loss_50hz_kw': 3 * spec['r_ohm'] * float(ir[0]) ** 2 / 1e3,
            'c1_current_ratio': rms(i) / max(float(i[0]), 1e-9), 'c1_voltage_ratio': rms(vc1) / max(float(vc1[0]), 1e-9)}


# ----------------------------------------------------------------------------------------------
# sensitivity
# ----------------------------------------------------------------------------------------------

SENSITIVITY_CASES = [
    ('Cable capacitance +10 %', 'passive', {'scale_cable_c': 1.10}),
    ('Cable capacitance -10 %', 'passive', {'scale_cable_c': 0.90}),
    ('Cable length +5 %', 'passive', {'scale_cable_length': 1.05}),
    ('Cable length -5 %', 'passive', {'scale_cable_length': 0.95}),
    ('Cable inductance +10 %', 'passive', {'scale_cable_l': 1.10}),
    ('Cable resistance without skin effect', 'passive', {'cable_r_model': 'constant'}),
    ('Transformer reactance +10 %', 'passive', {'scale_trafo_x': 1.10}),
    ('Transformer reactance -10 %', 'passive', {'scale_trafo_x': 0.90}),
    ('Transformer resistance constant (no Electra 167 Rp)', 'passive', {'trafo_model': 'constant'}),
    ('Shunt reactor Q +5 %', 'passive', {'scale_reactor_q': 1.05}),
    ('Shunt reactor Q -5 %', 'passive', {'scale_reactor_q': 0.95}),
    ('WTG converter admittance x 0.5', 'converter', {'scale_converter_y': 0.5}),
    ('WTG converter admittance x 2', 'converter', {'scale_converter_y': 2.0}),
    ('Converters as ideal current sources (no admittance)', 'converter', {'converter_model': 'ideal'}),
    ('STATCOM grid-forming instead of grid-following', 'converter', {'statcom_model': 'gfm', 'statcom_params': None}),
]


def _sensitivity(sc0, base_sol, res0, comp, grid, s, orders, background, limits, planning, obs_pts, filter_keys,
                 opts, friendly, filt, ctl):
    f1 = s['f1']
    E = background / 100.0
    # 10 Hz scan with parabolic interpolation of the peaks (about 1 Hz resolution of the shifts)
    fscan = np.arange(10.0, min(s['scan_max_hz'], 2500.0) + 1e-9, 10.0)
    fscan = fscan[np.abs(fscan - f1) > 1.5]

    def vertex(fz, zz, i):
        """Peak frequency and |Z| from a parabola through the log magnitudes of three points."""
        if 0 < i < len(fz) - 1 and abs((fz[i + 1] - fz[i]) - (fz[i] - fz[i - 1])) < 1e-6:
            a, b, c = np.log(zz[i - 1:i + 2])
            den = a - 2 * b + c
            if den < 0:
                d = 0.5 * (a - c) / den
                return float(fz[i] + d * (fz[i + 1] - fz[i])), float(np.exp(b - 0.25 * (a - c) * d))
        return float(fz[i]), float(zz[i])

    def key_metrics(sol, yf_fn=None):
        I = _source_currents(sol, s, orders)
        delta = _angles(sol, sc0['net'])
        em, cm, kmax = 1e9, 1e9, 0.0
        yf, fnodes = (None, ()) if yf_fn is None else yf_fn(sol)
        for case in grid.compliance_cases:
            r = _poc_case(sol, I, delta, E, grid, case, s['aggregation'], yf, fnodes, all_methods=False)
            em = min(em, float(np.min(100.0 * (limits - r['owf'] * 100) / limits)))
            cm = min(cm, float(np.min(100.0 * (planning - r['comb'] * 100) / planning)))
            kmax = max(kmax, float(r['k'].max()))
        out = {'emission_margin': em, 'combined_margin': cm, 'k_max': kmax}
        peaks = {}
        for gid in ('G1', 'G2'):
            z = np.abs(sol.scan_Z(grid.y_sc(gid, sol.f / f1))[:, sol.r_of[sol.p], sol.r_of[sol.p]])
            mask = sol.f <= 2500.0
            fz, zz = sol.f[mask], z[mask]
            idx = fd.find_peaks(fz, zz, 'max', prominence=1.25, max_count=8)
            peaks[gid] = [vertex(fz, zz, i) for i in idx if fz[i] > 1.5 * f1]
        return out, peaks

    def dominant(peaks, f_ref=None):
        """The largest PoC resonance, or (in a sensitivity case) the one nearest to the base-case one."""
        if not peaks:
            return None
        if f_ref is None:
            return max(peaks, key=lambda p: p[1])
        near = [p for p in peaks if abs(p[0] - f_ref) <= 0.25 * f_ref]
        return min(near, key=lambda p: abs(p[0] - f_ref)) if near else None

    base_m, base_peaks = key_metrics(_light_solution(base_sol.model, s, orders, fscan, ctl))
    f_ref = {}
    for gid in ('G1', 'G2'):
        top = dominant(base_peaks[gid])
        if top is not None:
            f_ref[gid] = top[0]
            base_m[f'{gid}_top_f'] = top[0]
            base_m[f'{gid}_top_z'] = top[1] * grid.vn ** 2 / S_BASE
    rows = []
    for name, group, o in SENSITIVITY_CASES:
        ctl.check()
        oo = dict(opts)
        oo.update(o)
        if name.startswith('STATCOM'):
            if opts.get('statcom_model') == 'gfm':
                oo['statcom_model'] = 'gfl'
                name = 'STATCOM grid-following instead of grid-forming'
            elif opts.get('statcom_model') != 'gfl' or opts.get('statcom_params'):
                name = 'STATCOM generic grid-forming instead of the selected model'
        factor = oo.pop('scale_converter_y', None)
        try:
            model = fd.FDNetwork(sc0['net'], options=oo, friendly=friendly, f1=f1)
            if factor is not None:
                model = _ScaledConverters(model, factor)          # the turbines only
            sol = _light_solution(model, s, orders, fscan, ctl)
            mtr, pk = key_metrics(sol)
        except Exception as exc:  # noqa: BLE001
            rows.append({'case': name, 'group': group, 'error': str(exc)})
            continue
        for gid, f0 in f_ref.items():
            p = dominant(pk[gid], f0)
            if p is not None:
                mtr[f'{gid}_top_f'] = p[0]
                mtr[f'{gid}_top_z'] = p[1] * grid.vn ** 2 / S_BASE
                mtr[f'{gid}_shift_pct'] = 100.0 * (p[0] - f0) / f0
        row = {'case': name, 'group': group}
        for k, v in mtr.items():
            row[k] = v
            if k in base_m and isinstance(v, float):
                row['d_' + k] = v - base_m[k]
        rows.append(row)
    # emission uncertainty: linear in the source magnitude
    for factor, name in ((1.2, 'Emission +20 %'), (1.5, 'Emission +50 % (provisional screening)')):
        em = 100.0 * (limits - comp['poc']['owf'] * 100 * factor) / limits
        rows.append({'case': name, 'group': 'source', 'emission_margin': float(em.min()),
                     'd_emission_margin': float(em.min() - np.min(100.0 * (limits - comp['poc']['owf'] * 100) / limits))})

    def impact(r):
        return max(abs(r.get('d_combined_margin', 0.0)), abs(r.get('d_emission_margin', 0.0)),
                   abs(r.get('G1_shift_pct', 0.0)), abs(r.get('G2_shift_pct', 0.0)))

    ranked = sorted([r for r in rows if 'error' not in r], key=lambda r: -impact(r))
    return {'base': base_m, 'cases': rows, 'ranking': [r['case'] for r in ranked[:6]], 'scan_max_hz': 2500.0,
            'tracked_resonance_hz': {gid: _r(f0, 1) for gid, f0 in f_ref.items()}}


class _ScaledConverters:
    """Proxy of an FDNetwork whose turbine converter admittance is scaled (sensitivity)."""

    def __init__(self, model, factor):
        self._m = model
        self._factor = factor

    def __getattr__(self, name):
        return getattr(self._m, name)

    def converter_admittances(self, f, seq=1):
        y = self._m.converter_admittances(f, seq)
        scale = np.array([self._factor if c['kind'] == 'wtg' else 1.0 for c in self._m.converters])
        return y * scale[None, :]

    def converter_admittance(self, conv, f, seq=1):
        y = self._m.converter_admittance(conv, f, seq)
        return y * (self._factor if conv['kind'] == 'wtg' else 1.0)

    def build_Y(self, f, seq=1, grid_z=None, converters=True, filters=True, extra=None):
        Y = self._m.build_Y(f, seq=seq, grid_z=grid_z, converters=False, filters=filters, extra=extra)
        if converters and self._m.converters:
            yc = self.converter_admittances(f, seq if seq else 1)
            for k, c in enumerate(self._m.converters):
                Y[:, c['node'], c['node']] += yc[:, k]
        return Y


def _light_solution(model, s, orders, fscan, ctl):
    """Solution with the PoC only (no observation or filter nodes) and no negative-sequence scan."""
    return _Solution(model, s, orders, [], [], fscan, ctl, negative=False)


# ----------------------------------------------------------------------------------------------
# verification
# ----------------------------------------------------------------------------------------------

def _verification(net, m0, base_sol, res0, grid, s, lf_result, scen):
    f1 = s['f1']
    out = {}
    # 1. 50 Hz nodal matrix against the load-flow matrix of pandapower (passive elements)
    try:
        m1 = fd.FDNetwork(net, options={'cable_model': 'lumped', 'trafo_model': 'constant', 'magnetising': False},
                          friendly={}, f1=f1)
        Y1 = m1.build_Y([f1], seq=1, converters=False, filters=False)[0]
        ppc = net._ppc
        Ybus = ppc['internal']['Ybus'].toarray() / S_BASE * ppc['baseMVA']
        lookup = net._pd2ppc_lookups['bus']
        nodes_b = [k for k in range(m1.n) if m1.nodes[k]['bus'] is not None]
        idx = [int(lookup[m1.nodes[k]['bus']]) for k in nodes_b]
        uniq = sorted(set(idx))
        pos = {v: i for i, v in enumerate(uniq)}
        others = [k for k in range(Ybus.shape[0]) if k not in pos]
        Yp = Ybus[np.ix_(uniq, uniq)]
        if others:
            Yp = Yp - Ybus[np.ix_(uniq, others)] @ np.linalg.solve(Ybus[np.ix_(others, others)], Ybus[np.ix_(others, uniq)])
        first = {}
        for k, i in zip(nodes_b, idx):
            first.setdefault(i, k)
        sel = [first[i] for i in uniq]
        star = [k for k in range(m1.n) if m1.nodes[k]['bus'] is None]
        A = Y1[np.ix_(sel, sel)]
        if star:
            A = A - Y1[np.ix_(sel, star)] @ np.linalg.solve(Y1[np.ix_(star, star)], Y1[np.ix_(star, sel)])
        yl = m1.load_admittance([f1])[0] if m1.loads else []
        for k_ld, ld in enumerate(m1.loads):
            if ld['node'] in sel:
                k = sel.index(ld['node'])
                A[k, k] -= yl[k_ld]
        for c in m1.converters:
            if c['kind'] == 'statcom' and c['node'] in sel:
                k = sel.index(c['node'])
                A[k, k] += 1.0 / ((c['r_c'] + 1j * c['l_c']) * (S_BASE / c['sn_mva']))
        dev = np.abs(A - Yp).max() / np.abs(Yp).max()
        out['ybus_50hz'] = {'max_relative_deviation': float(dev), 'nodes': len(sel),
                            'status': 'pass' if dev < 1e-2 else 'check',
                            'method': 'Kron-reduced nodal admittance matrix of the frequency-domain model (lumped pi, '
                                      'constant R) against the pandapower load-flow matrix at the fundamental'}
    except Exception as exc:  # noqa: BLE001
        out['ybus_50hz'] = {'status': 'not run', 'error': str(exc)}
    # 2. load flow balance of the base case
    out['load_flow'] = scen[0]['lf']
    try:
        out['taps'] = {str(m0.label(r['name'])): r.get('tap_pos') for r in (lf_result.get('tap_control_results') or [])}
    except Exception:  # noqa: BLE001
        out['taps'] = {}
    # 3. analytical cable check: quarter-wave resonance of the longest cable
    try:
        ln = max(m0.lines, key=lambda l: l['length'])
        L = ln['x_km'] / (2 * math.pi * f1)
        C = ln['c_km']
        v = 1.0 / math.sqrt(L * C)
        f_qw = v / (4.0 * ln['length'])
        f = np.arange(max(f_qw * 0.5, 5.0), f_qw * 1.5, 0.1)
        tmp = fd.FDNetwork.__new__(fd.FDNetwork)
        tmp.opts = dict(m0.opts)
        tmp.f1 = f1
        tmp.lines = [dict(ln, parallel=1.0, zb=1.0)]
        ys, yh = tmp.line_admittances(f)
        yin = yh[:, 0] + 1.0 / (1.0 / ys[:, 0] + 1.0 / yh[:, 0])
        f_ex = float(f[np.argmax(np.abs(yin))])
        tmp.opts['cable_model'] = 'lumped'
        ys2, yh2 = tmp.line_admittances(f)
        yin2 = yh2[:, 0] + 1.0 / (1.0 / ys2[:, 0] + 1.0 / yh2[:, 0])
        f_lu = float(f[np.argmax(np.abs(yin2))])
        out['cable_check'] = {'cable': ln['label'], 'length_km': ln['length'], 'f_quarter_wave_analytic_hz': f_qw,
                              'f_distributed_model_hz': f_ex, 'f_lumped_pi_hz': f_lu,
                              'deviation_distributed_pct': 100 * abs(f_ex - f_qw) / f_qw,
                              'deviation_lumped_pct': 100 * abs(f_lu - f_qw) / f_qw,
                              'status': 'pass' if abs(f_ex - f_qw) / f_qw < 0.03 else 'check'}
    except Exception as exc:  # noqa: BLE001
        out['cable_check'] = {'status': 'not run', 'error': str(exc)}
    # 4. transformer model: resistance and X/R over frequency (Electra 167)
    try:
        t = max(m0.trafos, key=lambda t: t['sn_mva'])
        rows = []
        for h in (1, 5, 13, 25, 50):
            y = m0.trafo_series([h * f1])
            z = 1.0 / y[0, m0.trafos.index(t)]
            rows.append({'order': h, 'r_ratio': float(z.real / t['r1']), 'x_over_r': float(z.imag / z.real)})
        out['transformer_model'] = {'transformer': t['label'], 'rows': rows}
    except Exception as exc:  # noqa: BLE001
        out['transformer_model'] = {'error': str(exc)}
    # 5. frequency resolution: refined against coarse peaks
    rows = []
    for r in res0['peaks']:
        if r['kind'] != 'parallel' or r['coarse_f_hz'] is None or r['node'] != base_sol.p:
            continue
        rows.append({'grid': r['grid'], 'f_refined_hz': r['f_hz'], 'f_coarse_hz': r['coarse_f_hz'],
                     'z_refined_ohm': r['z_ohm'], 'z_coarse_ohm': r['coarse_z_ohm'],
                     'dz_pct': 100.0 * (r['z_ohm'] - r['coarse_z_ohm']) / r['z_ohm'] if r['z_ohm'] else None})
    out['resolution'] = {'coarse_step_hz': s['scan_step_hz'], 'fine_band_step_hz': s['fine_step_hz'],
                         'refine_step_hz': s['refine_step_hz'], 'rows': rows,
                         'max_dz_pct': max([abs(r['dz_pct']) for r in rows if r['dz_pct'] is not None] or [0.0])}
    # 6. numerical residual of the solution at a few frequencies
    try:
        fchk = np.array([5 * f1, 13 * f1, 25 * f1])
        Y = base_sol.model.build_Y(fchk, seq=1)
        X = fd.solve_columns(Y, base_sol.rset)
        E = np.zeros((base_sol.model.n, len(base_sol.rset)))
        for k, nd in enumerate(base_sol.rset):
            E[nd, k] = 1.0
        resid = max(float(np.abs(Y[i] @ X[i] - E).max()) for i in range(len(fchk)))
        cond = max(float(np.linalg.cond(Y[i])) for i in range(len(fchk)))
        out['numerics'] = {'residual_max': resid, 'condition_number_max': cond}
    except Exception as exc:  # noqa: BLE001
        out['numerics'] = {'error': str(exc)}
    out['aggregation'] = ('Detailed model: every turbine, turbine transformer and array cable section is represented, '
                          'so no aggregated equivalent has to be validated.')
    return out


# ----------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------

def _curve_pack(f, z, zb, every=1):
    z = np.asarray(z)[::every]
    return {'mag_ohm': _sig_list(np.abs(z) * zb), 'ang_deg': [_r(v, 1) for v in np.degrees(np.angle(z))]}


def _report(s, net, m0, plant, grid_info, grid, topo, obs_pts, scen, solutions, res_by_sig, rma, comp, agg, stab,
            mitigation, filt, sens, verification, data_qa, warnings, orders, background, limits, planning, limit_src,
            in_data, t_start):
    import numpy
    f1 = s['f1']
    poc = comp['poc']
    H = len(orders)
    poc_kv = grid.vn
    base_sig = scen[0]['sig']
    base_sol = solutions[base_sig]
    # ---- compliance table at the PoC (D7, D15) ----
    filt_poc = filt['compliance']['poc'] if filt else None
    info = comp['poc_info'] if any(not c['compliance'] for c in grid.cases) else None
    filt_info = filt['compliance']['poc_info'] if (filt and info is not None) else None
    rows = []
    for k, h in enumerate(orders):
        owf = poc['owf'][k] * 100
        comb = poc['comb'][k] * 100
        em = 100.0 * (limits[k] - owf) / limits[k]
        cm = 100.0 * (planning[k] - comb) / planning[k]
        row = {'order': int(h), 'f_hz': float(h * f1), 'limit_pct': _r(limits[k], 4), 'limit_source': limit_src[k],
               'planning_pct': _r(planning[k], 4), 'background_pct': _r(background[k], 4),
               'k_max': _r(poc['k'][k], 3), 'k_at': poc['k_at'][k],
               'owf_pct': _r(owf, 4), 'owf_at': poc['owf_at'][k], 'combined_pct': _r(comb, 4), 'combined_at': poc['comb_at'][k],
               'emission_margin_pct': _r(em, 1), 'combined_margin_pct': _r(cm, 1),
               'status': _status(min(em, cm)), 'i_grid_a': _r(poc['i_grid_a'][k], 2),
               'coherent_pct': _r(poc['coh'][k] * 100, 4), 'iec_pct': _r(poc['iec'][k] * 100, 4),
               'vector_pct': _r(poc['vec'][k] * 100, 4)}
        if filt_poc is not None:
            fo = filt_poc['owf'][k] * 100
            fc = filt_poc['comb'][k] * 100
            row.update({'filter_owf_pct': _r(fo, 4), 'filter_combined_pct': _r(fc, 4), 'filter_k_max': _r(filt_poc['k'][k], 3),
                        'filter_emission_margin_pct': _r(100.0 * (limits[k] - fo) / limits[k], 1),
                        'filter_combined_margin_pct': _r(100.0 * (planning[k] - fc) / planning[k], 1)})
            row['filter_status'] = _status(min(row['filter_emission_margin_pct'], row['filter_combined_margin_pct']))
        if info is not None:
            # short-circuit equivalents (informative): upper bound of the amplification
            row.update({'sc_k_max': _r(info['k'][k], 3), 'sc_k_at': info['k_at'][k],
                        'sc_combined_pct': _r(info['comb'][k] * 100, 4), 'sc_combined_at': info['comb_at'][k]})
            if filt_info is not None:
                row['sc_filter_k_max'] = _r(filt_info['k'][k], 3)
        rows.append(row)
    thd_owf = max(t['thd_owf'] for t in comp['thd'] if t['compliance'])
    thd_comb = max(t['thd_comb'] for t in comp['thd'] if t['compliance'])
    thd_lim = s['limit_basis']['planning_thd']
    thd_alloc = s['limit_basis']['thd_alloc']
    fails = [r for r in rows if r['status'] == 'fail']
    lows = [r for r in rows if r['status'] == 'low margin']
    # ---- internal levels (D7) ----
    internal = []
    for pt in obs_pts + _wtg_terminal_points(m0, comp):
        rec = comp['nodes'].get(pt['key'])
        if rec is None:
            continue
        lev = np.array([req.harmonic_level(h, rec['vn_kv']) for h in orders])
        margin = 100.0 * (lev - rec['comb']) / lev
        k = int(np.argmin(margin))
        thd_v = float(np.sqrt((rec['comb'] ** 2).sum()))
        internal.append({'label': rec['label'], 'role': pt['role'], 'vn_kv': rec['vn_kv'],
                         'criterion': req.level_source(rec['vn_kv']), 'thd_pct': _r(thd_v, 3),
                         'thd_limit_pct': req.thd_level(rec['vn_kv']), 'worst_order': int(orders[k]),
                         'worst_vh_pct': _r(rec['comb'][k], 4), 'worst_level_pct': _r(lev[k], 3),
                         'margin_pct': _r(margin[k], 1), 'at': rec['at'][k],
                         'status': _status(min(margin[k], 100.0 * (req.thd_level(rec['vn_kv']) - thd_v) / req.thd_level(rec['vn_kv']))),
                         'vh_pct': _sig_list(rec['comb'], 3)})
    # ---- equipment stress (D7 section 13) ----
    stress_rows = _stress_rows(comp['stress'], orders)
    # ---- resonances (D6) ----
    resonance_rows = _resonance_rows(solutions, res_by_sig, scen, grid, obs_pts, f1, stab)
    scans = _scan_pack(base_sol, res_by_sig[base_sig], grid, obs_pts, filt, solutions, res_by_sig, scen)
    # ---- stability (D8) ----
    stability = _stability_pack(stab, resonance_rows, f1, s)
    # ---- sensitivity (D9) ----
    sensitivity = _sensitivity_pack(sens)
    # ---- filter (D10, D11) ----
    filter_pack = _filter_pack(filt, mitigation, orders, limits, planning, s, comp) if filt else None
    # ---- aggregation (D7 section 11) ----
    aggregation = _aggregation_pack(agg, orders, limits, poc)
    # ---- registers ----
    traceability = _traceability(in_data, s, scen)
    data_register = _data_register(m0, plant, grid_info, s, filter_pack)
    criteria = _acceptance(s, rows, fails, internal, stress_rows, grid, scen, aggregation, verification, resonance_rows,
                           stability, sensitivity, filter_pack, mitigation)
    holds = _hold_points(s, filter_pack, mitigation)
    basis = ' and '.join(f"{c['id']} ({'impedance locus' if c['kind'] == 'locus' else 'short-circuit equivalent'})"
                         for c in grid.compliance_cases)
    conclusions = _conclusions(s, rows, fails, lows, internal, stress_rows, resonance_rows, stability, filter_pack,
                               mitigation, thd_owf, thd_alloc, thd_comb, thd_lim, grid_info, plant, basis)
    summary = {
        'plant': plant, 'poc': {'label': m0.nodes[m0.poc]['label'], 'vn_kv': poc_kv},
        'grid': {'sc_max_mva': grid_info['sc_max'], 'sc_min_mva': grid_info['sc_min'], 'rx_max': grid_info['rx_max'],
                 'rx_min': grid_info['rx_min'], 'locus': grid.locus, 's_t_mva': grid_info['s_t']},
        'scenarios': len(scen), 'configurations': len(solutions), 'grid_cases': len(grid.cases),
        'orders': [int(orders[0]), int(orders[-1])],
        'scan': {'max_hz': s['scan_max_hz'], 'step_hz': s['scan_step_hz'], 'refine_step_hz': s['refine_step_hz'],
                 'points_base': int(len(base_sol.f))},
        'fails': [r['order'] for r in fails], 'low_margin': [r['order'] for r in lows],
        'thd_owf_pct': _r(thd_owf, 3), 'thd_allocation_pct': _r(thd_alloc, 3), 'thd_combined_pct': _r(thd_comb, 3),
        'thd_planning_pct': thd_lim, 'k_max': _r(float(np.max(poc['k'])), 2),
        'k_max_order': int(orders[int(np.argmax(poc['k']))]),
        'worst_emission_margin_pct': _r(float(min(r['emission_margin_pct'] for r in rows)), 1),
        'worst_combined_margin_pct': _r(float(min(r['combined_margin_pct'] for r in rows)), 1),
        'filter': filter_pack['summary'] if filter_pack else None,
        'compliance_cases': [c['id'] for c in grid.compliance_cases],
        'requirement_set': s['limit_basis']['short'],
        'runtime_s': _r(time.time() - t_start, 1),
    }
    if info is not None:
        summary['k_max_sc_equivalents'] = _r(float(np.max(info['k'])), 2)
        summary['k_max_sc_order'] = int(orders[int(np.argmax(info['k']))])
        summary['k_max_sc_at'] = info['k_at'][int(np.argmax(info['k']))]
    deliverables = _deliverables(s, filter_pack)
    matrix = _compliance_matrix(rows, thd_owf, thd_alloc, thd_comb, thd_lim, internal, stress_rows, stability,
                                filter_pack, poc_kv, s)
    out = {
        'study': STUDY_TITLE, 'version': STUDY_VERSION, 'traceability': traceability, 'summary': summary,
        'conclusions': conclusions, 'acceptance_criteria': criteria, 'hold_points': holds,
        'deliverables': deliverables, 'compliance_matrix': matrix,
        'requirements_register': req.requirements_register(s['tso_name']),
        'requirement_set': dict(s['limit_basis']),
        'impedance_locus': grid.locus_pack(),
        'converter_models': _converter_models(s, plant),
        'data_register': data_register, 'data_qa': data_qa, 'study_basis': _study_basis(s, grid, obs_pts, scen, plant, grid_info),
        'model_data': _model_data(m0, topo),
        'scenarios': [{'id': sc['def']['id'], 'name': sc['def']['name'], 'group': sc['def']['group'],
                       'configuration': sc['sig'][:8], 'lf': sc['lf']} for sc in scen],
        'scenario_results': comp['scenarios'],
        'grid_cases': grid.cases, 'observation_points': [{k: v for k, v in pt.items() if k != 'key'} for pt in obs_pts],
        'compliance': {'orders': rows, 'thd': {'owf_pct': _r(thd_owf, 3), 'allocation_pct': _r(thd_alloc, 3),
                                                'allocation_basis': s['limit_basis']['thd_alloc_how'],
                                                'combined_pct': _r(thd_comb, 3), 'planning_pct': thd_lim},
                       'method': {'design_aggregation': s['aggregation'],
                                  'compliance_cases': ', '.join(f"{c['id']} ({c['name']})" for c in grid.compliance_cases),
                                  'informative_cases': ', '.join(f"{c['id']}: {c['role']}" for c in grid.cases
                                                                 if not c['compliance']) or None,
                                  'locus_treatment': 'worst point on the locus perimeter per order (maximum modulus)',
                                  'background': 'amplified background k_h U_bg,h combined with the plant contribution '
                                                'by the IEC summation law (phase unknown); no arithmetic subtraction'}},
        'internal_levels': internal, 'equipment_stress': stress_rows, 'aggregation': aggregation,
        'resonances': resonance_rows, 'rma': rma, 'scans': scans, 'stability': stability, 'sensitivity': sensitivity,
        'mitigation': _mitigation_pack(mitigation), 'filter': filter_pack, 'verification': _verification_pack(verification),
        'emt_cases': _emt_cases(stability, resonance_rows, filter_pack, s),
        'commissioning_plan': req.commissioning_plan(
            [{'label': pt['label'], 'vn_kv': pt['vn_kv']} for pt in obs_pts], f1, s['max_order']),
        'as_built': {'status': 'not yet applicable', 'requirement':
                     'At HP6 the model is updated with the as-built cable lengths and parameters, transformer and '
                     'reactor test reports, the final OEM models and the filter test data; all scans and compliance '
                     'cases are repeated and the changes are documented.'},
        'assumptions': _assumptions(s, grid_info, plant),
        'limitations': _limitations(s),
        'warnings': warnings,
    }
    return _clean(out)


def _wtg_terminal_points(m0, comp):
    """The turbine terminal with the highest voltage distortion (in addition to the nearest and remote)."""
    best, key = -1.0, None
    for c in m0.converters:
        if c['kind'] != 'wtg':
            continue
        k = m0.nodes[c['node']]['key']
        rec = comp['nodes'].get(k)
        if rec is None:
            continue
        v = float(np.sqrt((rec['comb'] ** 2).sum()))
        if v > best:
            best, key = v, k
    if key is None:
        return []
    nd = [i for i, n in enumerate(m0.nodes) if n['key'] == key][0]
    return [{'key': key, 'role': 'WTG terminal (highest distortion)', 'label': m0.nodes[nd]['label'],
             'vn_kv': m0.nodes[nd]['vn_kv']}]


def _duty_text(stress_rows):
    """Conclusion text for the main plant items: one entry per distinct item."""
    parts, seen = [], set()
    for r in stress_rows:
        if r['category'] not in ('grid transformer', 'export cable', 'shunt reactor', 'STATCOM') or r['label'] in seen:
            continue
        seen.add(r['label'])
        parts.append(f"{r['label']}: harmonic current {r['thd_rated_pct']:.1f} % of rated, adding "
                     f"{r['harmonic_increment_pts']:.1f} points to a fundamental loading of up to {r['i1_pct_max']:.0f} % "
                     f"({r['status']})")
    return '; '.join(parts[:6]) + ('.' if parts else '')


def _stress_rows(stress, orders):
    crit = {'export cable': 'effective current incl. R(h) <= 100 % of ampacity',
            'array cable': 'effective current incl. R(h) <= 100 % of ampacity',
            'grid-connection cable': 'effective current incl. R(h) <= 100 % of ampacity',
            'grid transformer': 'harmonic current <= 5 % of rated (IEEE C57.12.00 / C57.110 basis) and RMS <= 100 %',
            'offshore transformer': 'harmonic current <= 5 % of rated (IEEE C57.12.00 / C57.110 basis) and RMS <= 100 %',
            'WTG transformer': 'harmonic current <= 5 % of rated (IEEE C57.12.00 / C57.110 basis) and RMS <= 100 %',
            'auxiliary transformer': 'harmonic current <= 5 % of rated and RMS <= 100 %',
            'shunt reactor': 'harmonic current <= 5 % of rated and RMS <= 100 % (indicative)',
            'STATCOM': 'absorbed harmonic current <= 5 % of rated (indicative; confirm with the supplier)',
            'WTG converter': 'absorbed harmonic current <= 5 % of rated (indicative; confirm with the OEM)'}
    by_cat = {}
    for key, rec in stress.items():
        el = rec['el']
        by_cat.setdefault(el['category'], []).append(rec)
    out = []
    for cat, recs in by_cat.items():
        recs.sort(key=lambda r: -max(r['max'].get('eff_pct', r['max']['rms_pct']), 20 * r['max']['thd_rated']))
        keep = recs if cat in ('export cable', 'grid-connection cable', 'grid transformer', 'offshore transformer',
                               'shunt reactor', 'STATCOM', 'capacitor bank') else recs[:3]
        for r in keep:
            mx = r['max']
            thd_ok = mx['thd_rated'] <= 5.0
            rms_val = mx.get('eff_pct', mx['rms_pct'])
            ok = thd_ok and rms_val <= 100.0
            # A loading above the rating is a harmonic finding only where the fundamental alone is within the
            # rating; a fundamental above the rating is a load-flow finding (rating or operating point).
            if r['gov_fund_ok'] > 100.0:
                status = 'fail'
            elif r['i1_pct_max'] > 100.0:
                status = 'fundamental overload'
            else:
                status = 'pass' if ok else 'check'
            row = {'category': cat, 'label': r['el']['label'], 'criterion': crit.get(cat, 'indicative'),
                   'i1_pct_max': _r(r['i1_pct_max'], 2), 'i1_max_at': r['i1_at'],
                   'harmonic_increment_pts': _r(r['inc_max'], 3),
                   'i1_ka': _r(mx['i1_ka'], 4), 'rated_ka': _r(mx['rated_ka'], 4),
                   'thd_rated_pct': _r(mx['thd_rated'], 3), 'max_ih_pct': _r(mx['max_ih_pct'], 3),
                   'max_ih_order': mx['max_ih_order'], 'rms_pct': _r(mx['rms_pct'], 2),
                   'eff_pct': _r(mx.get('eff_pct'), 2), 'fhl': _r(mx.get('fhl'), 3),
                   'worst_scenario': r['at'], 'worst_thd_scenario': r['thd_at'],
                   'status': status, 'count_in_category': len(recs)}
            out.append(row)
    order = ['grid-connection cable', 'grid transformer', 'export cable', 'shunt reactor', 'STATCOM', 'offshore transformer',
             'array cable', 'WTG transformer', 'WTG converter', 'auxiliary transformer', 'capacitor bank']
    out.sort(key=lambda r: (order.index(r['category']) if r['category'] in order else 99, -(r['eff_pct'] or r['rms_pct'] or 0)))
    return out


def _resonance_rows(solutions, res_by_sig, scen, grid, obs_pts, f1, stab):
    """Resonance table (D6): at the PoC the six largest parallel and four deepest series resonances
    per configuration and grid case; at the other observation points the three largest parallel
    resonances of the base configuration for the maximum and minimum short-circuit power."""
    sig_ids = {}
    for sc in scen:
        sig_ids.setdefault(sc['sig'], []).append(sc['def']['id'])
    base_sig = scen[0]['sig']
    units = {u['kind']: u for u in stab['units']}
    np_bands = units.get('wtg', {}).get('non_passive_positive', [])
    rows = []
    for sig, res in res_by_sig.items():
        sol = solutions[sig]
        label = {nd: sol.model.nodes[nd]['label'] for nd in sol.rset}
        role = {}
        for pt in obs_pts:
            nd = sol.obs.get(pt['key'])
            if nd is not None:
                role[nd] = pt['role']
        role[sol.p] = 'PoC'
        groups = {}
        for r in res['peaks']:
            if r['f_hz'] < 1.5 * f1:
                continue
            at_poc = r['node'] == sol.p
            if not at_poc and (r['kind'] == 'series' or sig != base_sig or r['grid'] == 'G0'):
                continue
            groups.setdefault((r['grid'], r['node'], r['kind']), []).append(r)
        for (gid, nd, kind), lst in groups.items():
            if kind == 'parallel':
                lst = sorted(lst, key=lambda r: -r['z_ohm'])[:6 if nd == sol.p else 3]
            else:
                lst = sorted(lst, key=lambda r: r['z_ohm'])[:4]
            for r in lst:
                near = _nearest_harmonic(r['f_hz'], f1)
                rows.append({'scenarios': sig_ids[sig], 'grid': gid, 'node': label[nd], 'role': role.get(nd, ''),
                             'kind': kind, 'f_hz': _r(r['f_hz'], 2), 'order': near['order'],
                             'z_ohm': _sig(r['z_ohm']), 'angle_deg': _r(r['angle_deg'], 1),
                             'q': _r(r['q'], 1) if kind == 'parallel' else None,
                             'coarse_f_hz': _r(r['coarse_f_hz'], 2),
                             'dz_resolution_pct': (_r(100.0 * (r['z_ohm'] - r['coarse_z_ohm']) / r['z_ohm'], 1)
                                                   if (kind == 'parallel' and r['coarse_z_ohm']) else None),
                             'nearest_characteristic': near['nearest_characteristic'],
                             'distance_to_characteristic_pct': near['distance_to_characteristic_pct'],
                             'in_converter_non_passive_band': any(a <= r['f_hz'] <= b for a, b in np_bands)})
    rows.sort(key=lambda r: (r['role'] != 'PoC', r['grid'], r['f_hz']))
    return rows


def _scan_pack(base_sol, res0, grid, obs_pts, filt, solutions, res_by_sig, scen):
    f = base_sol.f
    out = {'f_hz': _sig_list(f, 6), 'nodes': [], 'locus_envelope_ohm': None, 'locus_k_max': None}
    zb_p = grid.vn ** 2 / S_BASE
    for pt in [{'key': base_sol.model.nodes[base_sol.p]['key'], 'role': 'PoC', 'label': base_sol.model.nodes[base_sol.p]['label']}] + obs_pts:
        nd = base_sol.key_idx.get(pt['key'])
        if nd is None or nd not in base_sol.r_of:
            continue
        if pt['role'] == 'PoC' and any(n['role'] == 'PoC' for n in out['nodes']):
            continue
        j = base_sol.rset.index(nd)
        zb = base_sol.model.nodes[nd]['vn_kv'] ** 2 / S_BASE
        node = {'label': pt['label'], 'role': pt['role'], 'vn_kv': base_sol.model.nodes[nd]['vn_kv'], 'curves': {}}
        for gid, Z in res0['curves'].items():
            node['curves'][gid] = _curve_pack(f, Z[:, j], zb)
        out['nodes'].append(node)
    if res0['env_z'] is not None:
        out['locus_envelope_ohm'] = _sig_list(res0['env_z'] * zb_p)
        out['locus_k_max'] = _sig_list(res0['env_k'])
    if base_sol.Zr_neg is not None:
        zn = base_sol.scan_Z(None, seq=-1)[:, base_sol.r_of[base_sol.p], base_sol.r_of[base_sol.p]]
        out['poc_negative_sequence_G0'] = dict(_curve_pack(base_sol.f_neg, zn, zb_p),
                                               f_hz=_sig_list(base_sol.f_neg, 6))
    if filt:
        j = base_sol.r_of[base_sol.p]
        out['poc_with_filter'] = {gid: _curve_pack(f, Z[:, j], zb_p) for gid, Z in filt['curves'].items()}
        if filt['env_z'] is not None:
            out['locus_envelope_with_filter_ohm'] = _sig_list(filt['env_z'] * zb_p)
            out['locus_k_max_with_filter'] = _sig_list(filt['env_k'])
    # PoC curves of the other configurations on the coarse grid
    others = []
    sig_ids = {}
    for sc in scen:
        sig_ids.setdefault(sc['sig'], []).append(sc['def']['id'])
    fc = np.arange(5.0, 3000.0 + 1e-9, 5.0)
    for sig, res in res_by_sig.items():
        sol = solutions[sig]
        j = sol.r_of[sol.p]
        idx = np.searchsorted(sol.f, fc)
        idx = np.clip(idx, 0, len(sol.f) - 1)
        ent = {'scenarios': sig_ids[sig], 'curves': {}}
        for gid in ('G1', 'G2', 'G0'):
            ent['curves'][gid] = _sig_list(np.abs(res['curves'][gid][idx, j]) * zb_p)
        others.append(ent)
    out['configurations'] = {'f_hz': _sig_list(fc), 'items': others}
    return out


def _stability_pack(stab, resonance_rows, f1, s):
    units = []
    for u in stab['units']:
        units.append({'unit': u['unit'], 'kind': u['kind'], 'non_passive_positive_hz': u['non_passive_positive'],
                      'non_passive_negative_hz': u['non_passive_negative'], 'curve': u['curve']})
    configs = []
    worst = []
    for cfg in stab['configs']:
        nd = cfg['net_damping']
        neg = [r for r in nd if r['zeta'] < 0]
        red = [r for r in nd if r['zeta'] >= 0 and r.get('g_conv', 0.0) < 0]
        lowest = sorted(nd, key=lambda r: r['zeta'])[:6]
        configs.append({'scenarios': cfg['scenarios'], 'plant_non_passive_hz': cfg['plant_non_passive'],
                        'locus_negative_damping_hz': cfg['locus_negative_damping_hz'],
                        'negative_net_damping': [_nd_row(r) for r in neg[:10]],
                        'converter_reduces_damping': [_nd_row(r) for r in sorted(red, key=lambda r: r['zeta'])[:10]],
                        'lowest_damping': [_nd_row(r) for r in lowest]})
        worst += neg
    risk = []
    for r in resonance_rows:
        if r['in_converter_non_passive_band'] and r['kind'] == 'parallel':
            risk.append(r)
    status = 'negative net damping found' if worst else (
        'no negative net damping; converter non-passive bands overlap resonances' if risk else 'no instability indication')
    mz = stab['min_zeta']
    return {'units': units, 'wtg_lcl_resonance_hz': _r(stab['lcl_resonance_hz'], 1), 'configurations': configs,
            'min_zeta': _nd_row(mz) if mz else None, 'status': status,
            'resonances_in_non_passive_band': len(risk), 'scr': _scr_pack(stab['scr']),
            'method': [
                'Unit passivity: bands where Re{Y} of the converter Norton admittance is negative (positive and '
                'negative sequence)',
                'Plant passivity at the PoC: bands where Re{Z} of the plant seen from the grid is negative; a passive '
                'plant is stable with any passive grid impedance',
                'Locus check: a grid impedance on the locus that gives Re{Y_plant + Y_grid} < 0 where '
                'Im{Y_plant + Y_grid} = 0 (positive-net-damping criterion)',
                'Net damping at the converter terminals and the PoC with the short-circuit cases: damping ratio '
                'zeta = G / (w |dB/dw|) at every zero crossing of the imaginary part of the driving-point admittance',
                'Resonance mode analysis: modes with negative damping participation of the converters'],
            'validity': ('SISO sequence-domain screening, without the PLL and outer loops: indicative above about '
                         f"{10 * f1:.0f} Hz (mirror-frequency coupling is small there, TB 928), not valid near the "
                         'fundamental; low-frequency interaction is assessed with the TB 928 small-signal model '
                         '(Weak Grid Connection study) and EMT with the OEM models.')}


def _nd_row(r):
    if r is None:
        return None
    return {'f_hz': _r(r['f_hz'], 1), 'zeta_pct': _r(100.0 * r['zeta'], 3), 'node': r.get('node'), 'grid': r.get('grid'),
            'sequence': r.get('sequence'), 'converter_conductance_negative': bool(r.get('g_conv', 0.0) < 0),
            'scenarios': r.get('scenarios')}


def _scr_pack(scr):
    return {'poc_max': _r(scr['poc_max'], 1), 'poc_min': _r(scr['poc_min'], 1),
            'local': [{'node': x['node'], 'vn_kv': x['vn_kv'], 's_sc_mva': _r(x['s_sc_mva'], 0), 'p_mw': _r(x['p_mw'], 0),
                       'scr': _r(x['scr'], 2)} for x in scr.get('local', [])]}


def _sensitivity_pack(sens):
    rows = []
    for r in sens['cases']:
        rows.append({k: (_r(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return {'base': {k: _r(v, 3) for k, v in sens['base'].items()}, 'cases': rows, 'ranking': sens['ranking'],
            'tracked_resonance_hz': sens.get('tracked_resonance_hz'),
            'note': 'Effect on the worst emission and combined margins at the PoC (compliance grid cases) and on the '
                    'dominant PoC resonance for the maximum (G1) and minimum (G2) short-circuit power, tracked from '
                    'the base case (shift in %), base configuration S01. The margins are those of the base '
                    'configuration only.'}


def _filter_pack(filt, mitigation, orders, limits, planning, s, comp0):
    d = filt['design']
    comp = filt['compliance']
    poc = comp['poc']
    em = 100.0 * (limits - poc['owf'] * 100) / limits
    cm = 100.0 * (planning - poc['comb'] * 100) / planning
    parts = []
    for p in d['parts']:
        parts.append({'type': {'ctype': 'C-type', 'hp2': 'second-order damped high-pass', 'tuned': 'single-tuned'}[p['type']],
                      'mvar_50hz': p['mvar'], 'tuning_order': _r(p['order'], 2), 'quality': p['quality']})
    els = []
    for e in filt['elements']:
        els.append({k: (_sig(v, 4) if isinstance(v, float) else v) for k, v in e.items()})
    total = sum(p['mvar'] for p in d['parts'])
    summ = ' + '.join('%.0f Mvar %s' % (p['mvar'], pp['type']) for p, pp in zip(d['parts'], parts)) + ' at ' + d['location']
    stress_new = _stress_rows(comp['stress'], orders)
    failing = [int(h) for h, e, c in zip(orders, em, cm) if min(e, c) < 0]
    return {'summary': summ, 'location': d['location'], 'parts': parts, 'total_mvar': total,
            'feasible': not failing, 'failing_orders': failing,
            'worst_emission_margin_pct': _r(float(em.min()), 1), 'worst_combined_margin_pct': _r(float(cm.min()), 1),
            'k_max': _r(float(poc['k'].max()), 2), 'tolerances': [{k: (_r(v, 2) if isinstance(v, float) else v)
                                                                   for k, v in t.items()} for t in filt['tolerances']],
            'new_resonances': [{k: (_r(v, 1) if isinstance(v, float) else v) for k, v in r.items()}
                               for r in filt['new_resonances']],
            'elements': els, 'equipment_stress_with_filter': stress_new[:12],
            'specification_note': ('Preliminary specification from generic data: the component values and ratings '
                                   'follow from the worst case over all scenarios, grid cases and tolerances. Freeze '
                                   'only after the OEM models and the TSO data are available (HP3, HP4, HP5).')}


def _aggregation_pack(agg, orders, limits, poc):
    out = {'orders': [int(h) for h in orders], 'by_grid': {}}
    for gid, r in agg['by_grid'].items():
        out['by_grid'][gid] = {k: _sig_list(v, 4) for k, v in r.items()}
    mc = agg['mc']
    out['monte_carlo'] = {'runs': mc['runs'], 'cp95_owf_pct': _sig_list(mc['cp95_owf'], 4),
                          'cp99_owf_pct': _sig_list(mc['cp99_owf'], 4), 'cp95_combined_pct': _sig_list(mc['cp95_comb'], 4),
                          'mean_owf_pct': _sig_list(mc['mean_owf'], 4),
                          'convergence_pct_max': _r(mc['convergence_pct_max'], 2), 'grid': mc['grid'],
                          'phase_spread_deg': mc['phase_spread_deg'], 'availability': mc['availability'],
                          'seed': mc['seed']}
    iec = np.array(agg['by_grid'].get('G3', agg['by_grid']['G2'])['iec'])
    coh = np.array(agg['by_grid'].get('G3', agg['by_grid']['G2'])['coherent'])
    ratio = mc['cp95_owf'] / np.maximum(iec, 1e-12)
    out['justification'] = (
        'The coherent sum is an upper bound (all turbine emissions in phase). The IEC 61000-3-6 summation law '
        f'(exponents 1 / 1.4 / 2) gives {float(np.median(iec / np.maximum(coh, 1e-12)) * 100):.0f} % of it in the median '
        'over the orders. The Monte Carlo CP95, with random phases (correlated at low orders), 95 % turbine '
        f'availability and the grid impedance spread over the locus, is {float(np.median(ratio)) * 100:.0f} % of the '
        'IEC value at the worst locus point in the median; the IEC summation is used as the design method. The '
        'vector summation with the fundamental angle of every turbine shows how much the array itself spreads the '
        'phases (h times the angle difference).')
    return out


def _mitigation_pack(m):
    cands = sorted(m['candidates'], key=lambda c: (not c['feasible'], c['total_mvar']))[:12]
    return {'problem_orders': m['problem_orders'], 'needed': m['needed'], 'reason': m['reason'], 'options': m['options'],
            'candidates_evaluated': m.get('tried', len(m['candidates'])),
            'candidates': [{k: (_r(v, 2) if isinstance(v, float) else v) for k, v in c.items()} for c in cands],
            'selected': m['selected']}


def _verification_pack(v):
    out = {}
    for k, val in v.items():
        if isinstance(val, dict):
            out[k] = {kk: (_sig(vv, 4) if isinstance(vv, float) else vv) for kk, vv in val.items()}
        else:
            out[k] = val
    return out


def _emt_cases(stability, resonance_rows, filter_pack, s):
    rows = []
    if stability['status'] != 'no instability indication':
        rows.append({'case': 'Converter-network interaction where the converters are non-passive',
                     'reason': stability['status'] + '; SISO screening cannot confirm stability.',
                     'model': 'OEM black-box or switched EMT models of the turbines and the STATCOM, detailed cables'})
    low = [r for r in resonance_rows if r['role'] == 'PoC' and r['f_hz'] < 5 * s['f1']]
    if low:
        rows.append({'case': 'Low-order resonance of the export system (below the 5th harmonic)',
                     'reason': 'Resonance near ' + ', '.join(f"{r['f_hz']:.0f} Hz" for r in low[:3]) +
                               ': transformer energisation (inrush) and temporary overvoltages can excite it.',
                     'model': 'EMT with transformer saturation and frequency-dependent cable models'})
    rows.append({'case': 'Export cable energisation and shunt reactor switching',
                 'reason': 'Natural frequencies of the cable system; switching overvoltages; validation of the scan.',
                 'model': 'EMT with frequency-dependent cable models (as-built data)'})
    if filter_pack:
        rows.append({'case': 'Filter energisation and back-to-back switching',
                     'reason': 'Inrush current, transient overvoltage, interaction with the STATCOM control.',
                     'model': 'EMT with the filter, its circuit breaker and the STATCOM model'})
    rows.append({'case': 'Grid-forming / grid-following STATCOM with the turbines',
                 'reason': 'Control interaction below about 500 Hz is outside the validity of the SISO screening.',
                 'model': 'OEM average-value or switched EMT models (generic models are not validation)'})
    return rows


def _study_basis(s, grid, obs_pts, scen, plant, grid_info):
    f1 = s['f1']
    return {
        'objectives': ['Emission compliance at the PoC', 'Background amplification and combined distortion',
                       'Internal harmonic levels and equipment duty', 'Resonance identification and root cause',
                       'Harmonic stability screening', 'Need for, and robustness of, a filter'],
        'boundary': 'From the turbine converter terminals to the PoC, with the external grid as a frequency-dependent '
                    'impedance (short-circuit cases and impedance locus)',
        'standards': ['IEC 61000-3-6', 'IEC 61000-2-4', 'IEC 61000-4-7', 'IEC 61000-4-30', 'IEC 61400-21-1',
                      'IEC TR 61400-21-3', 'IEEE C57.110', 'IEC 60871-1', 'CIGRE TB 766', 'CIGRE TB 928'],
        'order_range': f"2 to {s['max_order']} (compliance)",
        'frequency_range': (f"{s['scan_step_hz']:g} Hz to {s['scan_max_hz']:g} Hz (resonance and stability): covers the "
                            'converter non-passive band and the turbine switching frequency of the generic model'),
        'resolution': (f"{s['scan_step_hz']:g} Hz coarse step (TB 766: at most f1/10), {s['fine_step_hz']:g} Hz between "
                       f"the 2nd and 4th harmonic, {s['refine_step_hz']:g} Hz around every resonance"),
        'grid': [c['name'] for c in grid.cases],
        'background': s['limit_basis']['background'],
        'requirement_set': s['limit_basis']['label'],
        'planning_levels': s['limit_basis']['planning_source'],
        'limits': f"{s['limit_basis']['short']}: {s['limit_basis']['method']}",
        'percentile': s['limit_basis']['percentile'],
        'aggregation': 'Design: IEC summation law; compared with coherent, vector (fundamental angle) and Monte Carlo (CP95)',
        'source_models': (f"Norton equivalents: turbines - {presets.WTG_MODELS[s['wtg_model']]['label']}; STATCOM - "
                          f"{presets.STATCOM_MODELS[s['statcom_model']]['label']}"),
        'network_models': 'Distributed-parameter cables with skin effect (TB 766), Electra 167 transformers with tap and '
                          'vector-group shift, reactors as series R-L, loads as parallel R-L',
        'sequence': ('Positive sequence for orders 3k+1, negative sequence for 3k+2; triplen orders are treated as '
                     'positive sequence (conservative for a balanced plant): the turbine and STATCOM converters are '
                     'three-wire and the turbine transformers delta-connected on the converter side, so the plant '
                     'injects no zero-sequence current; zero-sequence background from the grid is trapped in the '
                     'delta tertiary of the grid transformers (needs the zero-sequence data to quantify)'),
        'observation_points': [pt['label'] + ' (' + pt['role'] + ')' for pt in obs_pts],
        'scenarios': [sc['def']['id'] + ': ' + sc['def']['name'] for sc in scen],
        'tolerances': [c[0] for c in SENSITIVITY_CASES],
        'criteria': ['emission <= limit of the requirement set', 'combined <= planning level',
                     f'margin below {LOW_MARGIN:g} % flagged',
                     'internal levels <= IEC 61000-3-6 planning levels (MV, HV) and IEC 61000-2-4 class 2 (LV)',
                     'equipment duty indicative criteria (see equipment stress)', 'positive net damping'],
        'stability_method': 'Passivity, positive-net-damping, locus check, resonance mode analysis (TB 928)',
        'filter_principles': 'Damped filters only (C-type below the 5th, second-order high-pass above); sized for the '
                             'worst case of all scenarios and grid cases; verified for tolerances, one branch out and '
                             'new resonances',
        'software': f'Electrisim harmonic assessment {STUDY_VERSION} (frequency-domain engine on numpy), pandapower load flow',
    }


def _model_data(m, topo):
    lines = [{'label': ln['label'], 'category': m.line_category(ln), 'vn_kv': ln['vn_kv'], 'length_km': _r(ln['length'], 3),
              'r_ohm_km': ln['r_km'], 'x_ohm_km': ln['x_km'], 'c_nf_km': _r(ln['c_km'] * 1e9, 2), 'parallel': ln['parallel'],
              'from': m.nodes[ln['f']]['label'], 'to': m.nodes[ln['t']]['label']} for ln in m.lines]
    trafos = []
    for t in m.trafos:
        trafos.append({'label': t['label'], 'leg': t['leg'], 'category': m.trafo_category(t), 'sn_mva': t['sn_mva'],
                       'hv': m.nodes[t['hv']]['label'], 'lv': m.nodes[t['lv']]['label'], 'ratio': _r(t['ratio'], 5),
                       'shift_deg': t['shift'], 'r1_pu': _sig(t['r1']), 'x1_pu': _sig(t['x1'])})
    shunts = [{'label': s['label'], 'kind': s['kind'], 'q_mvar': _r(s['q_mvar'], 2), 'p_mw': _r(s['p_mw'], 4),
               'node': m.nodes[s['node']]['label']} for s in m.shunts]
    conv = [{'label': c['label'], 'kind': c['kind'], 'sn_mva': _r(c['sn_mva'], 2), 'node': m.nodes[c['node']]['label']}
            for c in m.converters]
    return {'base_mva': S_BASE, 'nodes': m.n, 'lines': lines, 'transformers': trafos, 'shunts': shunts,
            'converters': conv, 'wtg_model': m.wtg_params, 'statcom_model': m.st_params,
            'circuits': [{'id': c['id'], 'strings': len(c['strings']), 'wtg': len(c['wtg_sgen'])} for c in topo['circuits']]}


def _traceability(in_data, s, scen):
    try:
        import pandapower
        ppv = pandapower.__version__
    except Exception:  # noqa: BLE001
        ppv = 'unknown'
    payload = {k: v for k, v in in_data.items() if not (isinstance(v, dict) and 'Parameters' in str(v.get('typ', '')))}
    model_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode('utf-8')).hexdigest()[:16]
    return {'model_version': model_hash, 'input_revision': s['input_revision'] or 'not stated',
            'calculation_date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
            'software': f'Electrisim harmonic assessment {STUDY_VERSION}; pandapower {ppv}; numpy {np.__version__}',
            'scenario_ids': [sc['def']['id'] for sc in scen],
            'note': 'Every result row names its scenario and grid case (e.g. S11/G3).'}


def _assumptions(s, grid_info, plant):
    tso = s['tso_name']
    lb = s['limit_basis']
    ms = _model_status(s, plant)
    loc = {'tso': 'the TSO loci entered in the dialog', 'sector': 'a generic sector locus',
           'sector_bands': 'illustrative sectors per order band', 'none': 'no locus'}[grid_info['locus']]
    out = [
        f"Requirement set: {lb['label']}. Limits: {lb['method']}; THD limit {lb['thd_alloc']:.2f} % "
        f"({lb['thd_alloc_how']}). {'The ' + tso + ' allocation for the connection replaces them.' if lb['class'] != 'TSO data' else ''}".strip(),
        f"Planning levels: {lb['planning_source']}; THD {lb['planning_thd']:g} %. Time basis: {lb['percentile']}.",
        f"Background: {lb['background']}, phase unknown, applied to all grid cases (conservative combination of the "
        'maximum background with every impedance case).',
        f"Grid impedance: short-circuit equivalents R + jhX and {loc}"
        + ('.' if grid_info['locus'] == 'tso' else f"; the {tso} loci replace them."),
        ('Turbine emission: ' + ('source currents entered in the dialog' if s['wtg_spectrum'] else
                                 'generic Norton source currents in % of rated current')
         + f", with the {ms['wtg_label']} admittance in parallel, the same for every power bin (largest bin)"
         + ('.' if ms['oem_wtg'] and s['wtg_spectrum'] else
            '; the OEM Norton equivalent (IEC 61400-21-2) replaces them at HP3.')),
        (f"Turbine impedance: {ms['wtg_label']}" + ('' if ms['oem_wtg'] else ' (not OEM data)')
         + f"; STATCOM impedance: {ms['statcom_label']}" + ('.' if ms['oem_statcom'] else ' (not supplier data).')),
        'Turbine phase angles: unknown; IEC summation for design, coherent and vector sums and Monte Carlo for comparison.',
        'Triplen orders treated as positive sequence (no zero-sequence path from the converters).',
        'Out-of-service turbines: converter disconnected, turbine transformer and array cables energised.',
    ]
    if grid_info.get('replaced_min'):
        out.append(grid_info['replaced_min'])
    return out


def _limitations(s):
    oem = s['wtg_model'] == 'table' and s['statcom_model'] in ('table',)
    return [
        ('Converter models entered as OEM tables: confirm their version and operating points before filter procurement '
         'or final compliance (HP3, HP5).' if oem else
         'Generic converter or STATCOM models: the stability screening and the filter design are preliminary and are '
         'not sufficient for filter procurement or final compliance (HP3, HP5).'),
        'SISO sequence-domain converter models without PLL and outer loops: not valid near the fundamental; '
        'mirror-frequency coupling is neglected.',
        'No zero-sequence scan: the zero-sequence cable and transformer data are needed.',
        'Interharmonics and supraharmonics (above 2 kHz emission) are outside this study.',
        'Equipment duty criteria are indicative; the manufacturers confirm the ratings.',
        'EMT verification is listed (D12) but not performed in the frequency-domain tool.',
    ]


def _acceptance(s, rows, fails, internal, stress_rows, grid, scen, aggregation, verification, resonance_rows, stability,
                sensitivity, filter_pack, mitigation):
    generic = True
    poc_ok = not fails or (filter_pack is not None and filter_pack['worst_emission_margin_pct'] is not None
                           and filter_pack['worst_emission_margin_pct'] >= 0 and filter_pack['worst_combined_margin_pct'] >= 0)
    internal_bad = [r for r in internal if r['status'] == 'fail']
    stress_bad = [r for r in stress_rows if r['status'] == 'fail']
    stress_check = [r for r in stress_rows if r['status'] == 'check']
    stress_fund = [r for r in stress_rows if r['status'] == 'fundamental overload']
    neg = stability['status'] == 'negative net damping found'
    groups = {sc['def']['group'] for sc in scen}
    res_ok = verification.get('resolution', {}).get('max_dz_pct', 0.0)
    items = []

    def add(i, status, evidence):
        items.append({'id': i + 1, 'criterion': req.ACCEPTANCE_CRITERIA[i], 'status': status, 'evidence': evidence})

    lb = s['limit_basis']
    lim_word = 'generic limits' if lb['class'] == 'generic' else 'the ' + lb['short'] + ' limits'
    add(0, (f'demonstrated with {lim_word}' if not fails else
            ('demonstrated with the filter (generic data)' if poc_ok else 'unresolved design risk')),
        f"Compliance table D7 against {lb['short']}: {len(fails)} order(s) above the limits without mitigation"
        + (f"; with the filter worst margins {filter_pack['worst_emission_margin_pct']} % / {filter_pack['worst_combined_margin_pct']} %"
           if filter_pack else '')
        + ('. Project-specific TSO limits not yet available.' if lb['class'] != 'TSO data' else
           '. TSO limits entered in the dialog.'))
    add(1, 'demonstrated' if not internal_bad else 'unresolved design risk',
        f'Internal levels at {len(internal)} observation points; {len(internal_bad)} above the indicative criteria.')
    add(2, ('demonstrated (indicative criteria)' if not stress_bad and not stress_check and not stress_fund else
            ('unresolved design risk' if stress_bad else 'further check required')),
        f'{len(stress_rows)} equipment rows: {len(stress_bad)} exceed the criteria because of the harmonic currents, '
        f'{len(stress_check)} need a derating check, {len(stress_fund)} are loaded above their rating by the fundamental '
        'alone in the load flow (a rating or operating-point finding, not a harmonic one).')
    add(3, 'partially: generic cases only' if grid.locus != 'tso' else 'demonstrated for the loci provided',
        f"Grid cases: {', '.join(c['id'] for c in grid.cases)}; the TSO impedance and background cases are required (HP2).")
    add(4, 'demonstrated' if {'contingency', 'compensation', 'topology'} & groups else 'partially',
        f"{len(scen)} scenarios: " + ', '.join(sorted(groups)))
    add(5, 'demonstrated' if 'turbine number' in groups else 'partially',
        'Power levels 0 to 100 %, reactive power import and export, half the turbines at full power, strings out.')
    add(6, 'demonstrated', aggregation['justification'])
    add(7, 'demonstrated' if res_ok < 5 else 'further check required',
        f"Refinement to {s['refine_step_hz']:g} Hz changes the PoC peak impedances by at most {res_ok:.1f} %.")
    add(8, 'demonstrated', f'{len(resonance_rows)} resonances listed with frequency, Q, proximity to characteristic orders; '
                           'root cause by resonance mode analysis.')
    add(9, 'demonstrated', f"{len(sensitivity['cases'])} sensitivity cases; dominant: " + ', '.join(sensitivity['ranking'][:3]))
    oem = s['wtg_model'] == 'table' and (s['statcom_model'] == 'table' or not any(
        u.get('kind') == 'statcom' for u in stability.get('units', [])))
    add(10, ('demonstrated with provisional OEM tables' if oem else 'not met: mandatory reassessment defined'),
        ('OEM Norton tables used for the converters; confirm the model versions and operating points (HP3).' if oem else
         'Generic converter models used; reassessment with the OEM models is mandatory before the final stability '
         'conclusions and filter procurement (HP3, HP5).'))
    add(11, 'unresolved design risk' if neg else 'screening done; detailed assessment required',
        f"Screening status: {stability['status']}. Detailed assessment with OEM impedance models and EMT (D12).")
    add(12, ('demonstrated (generic data)' if filter_pack and filter_pack['feasible'] else
             ('not applicable: no filter needed' if not mitigation['needed'] else 'unresolved design risk')),
        ((f"Filter verified for all scenarios, grid cases and tolerances: worst margins "
          f"{filter_pack['worst_emission_margin_pct']} % (emission) / {filter_pack['worst_combined_margin_pct']} % (combined)"
          + ('.' if filter_pack['feasible'] else
             f"; order(s) {', '.join(str(h) for h in filter_pack['failing_orders'])} remain above the limits.")
          ) if filter_pack else mitigation['reason'] or ''))
    add(13, ('demonstrated' if filter_pack and not filter_pack['new_resonances'] else
             ('further check required' if filter_pack else 'not applicable')),
        (f"{len(filter_pack['new_resonances'])} new or higher resonance peaks with the filter." if filter_pack else
         'No mitigation proposed.'))
    ybus = verification.get('ybus_50hz', {})
    add(14, 'demonstrated', f"50 Hz nodal matrix check {ybus.get('status')}, cable quarter-wave check "
                            f"{verification.get('cable_check', {}).get('status')}, resolution and numerical checks; "
                            'traceability on every result.')
    add(15, 'demonstrated', 'Commissioning measurement and model-validation plan (D13).')
    return items


def _converter_models(s, plant):
    ms = _model_status(s, plant)
    out = {'wtg': {'model': s['wtg_model'], 'label': ms['wtg_label'], 'class': ms['wtg_class'],
                   'table': presets.describe_table(s['wtg_table']) if s['wtg_table'] else None,
                   'emission': 'entered in the dialog' if s['wtg_spectrum'] else 'generic (illustrative)'}}
    if plant['n_statcom']:
        out['statcom'] = {'model': s['statcom_model'], 'label': ms['statcom_label'], 'class': ms['statcom_class'],
                          'table': presets.describe_table(s['statcom_table']) if s['statcom_table'] else None,
                          'emission': 'entered in the dialog' if s['statcom_spectrum'] else 'generic (illustrative)'}
    return out


def _hold_points(s, filter_pack, mitigation):
    tso = s['tso_name']
    tso_in = s['limit_basis']['class'] == 'TSO data' and s['locus'] == 'tso' and s['background_type'] == 'values'
    oem = s['wtg_model'] == 'table'
    status = {
        'HP1': 'open: approve the study basis (D3) before the final calculations',
        'HP2': (f'in progress: {tso} limits, loci and background entered; confirm their revision, and the cable and '
                'transformer data (D2)' if tso_in else
                f'open: the {tso} limits, impedance loci and background, and the cable and transformer data are missing (D2)'),
        'HP3': ('in progress: OEM converter tables entered; confirm the model versions, the operating points and the '
                'STATCOM model' if oem else
                'open: OEM turbine and STATCOM harmonic models are not available; final stability conclusions on hold'),
        'HP4': ('open: mitigation concept proposed (D10) for review' if mitigation['needed'] else
                'not triggered: no mitigation needed with the generic data'),
        'HP5': ('on hold: filter parameters are preliminary; do not procure' if filter_pack else 'not triggered'),
        'HP6': 'future: as-built update before energisation (D14)',
        'HP7': 'future: measurement validation after connection (D13)',
    }
    return [{'id': hid, 'name': name, 'when': when, 'status': status[hid]} for hid, name, when in req.HOLD_POINTS]


def _resonance_text(r, f1):
    sc = list(r.get('scenarios') or [])
    at = ', '.join(sc) if len(sc) <= 3 else f"{', '.join(sc[:3])} and {len(sc) - 3} more"
    q = f", Q {r['q']:.0f}" if r.get('q') else ''
    return f"{r['f_hz']:.0f} Hz (order {r['f_hz'] / f1:.1f}, {r['grid']}, |Z| {r['z_ohm']:,.0f} ohm{q}, {at})"


def _provisional_text(s, plant, grid_info):
    tso = s['tso_name']
    ms = _model_status(s, plant)
    lb = s['limit_basis']
    parts = []
    if not ms['oem_all']:
        parts.append('generic ' + ' and '.join(k for k, oem in (('turbine', ms['oem_wtg']), ('STATCOM', ms['oem_statcom']))
                                                if not oem and (k == 'turbine' or plant['n_statcom'])) + ' models')
    else:
        parts.append('OEM converter tables (provisional until confirmed)')
    parts.append(f"limits: {lb['short']}" + ('' if lb['class'] == 'TSO data' else f' (example; the {tso} allocation replaces it)'))
    parts.append('loci: ' + {'tso': 'TSO data entered', 'sector': 'generic sector', 'sector_bands': 'illustrative bands',
                             'none': 'none'}[grid_info['locus']])
    parts.append('background: ' + lb['background'])
    parts.append(f"minimum short-circuit power {grid_info['sc_min']:,.0f} MVA")
    text = '; '.join(parts)
    return text[:1].upper() + text[1:] + '.'


def _conclusions(s, rows, fails, lows, internal, stress_rows, resonance_rows, stability, filter_pack, mitigation,
                 thd_owf, thd_alloc, thd_comb, thd_lim, grid_info, plant, basis):
    f1 = s['f1']
    tso = s['tso_name']
    worst = min(rows, key=lambda r: r['emission_margin_pct'])
    k_row = max(rows, key=lambda r: r['k_max'] or 0)
    sc_row = max(rows, key=lambda r: r.get('sc_k_max') or 0) if any('sc_k_max' in r for r in rows) else None
    # the most pronounced PoC resonance per short-circuit case, and the lowest pronounced one near the low orders
    poc_res = [r for r in resonance_rows if r['role'] == 'PoC' and r['kind'] == 'parallel' and r['grid'] in ('G1', 'G2')]
    top_res = [max(g, key=lambda r: r['z_ohm']) for g in
               ([r for r in poc_res if r['grid'] == gid] for gid in ('G1', 'G2')) if g]
    low_res = sorted([r for r in poc_res if (r['q'] or 0) >= 5.0 and r['f_hz'] < 5.0 * f1 and r not in top_res],
                     key=lambda r: r['f_hz'])[:1]
    fail_txt = (f"order(s) {', '.join(str(r['order']) for r in fails)} fail" if fails else 'no order fails')
    out = {
        'poc_emission': (f"Plant emission at the PoC against {s['limit_basis']['short']}: THD {thd_owf:.2f} % against "
                         f"{thd_alloc:.2f} % ({s['limit_basis']['thd_alloc_how']}); lowest margin at order "
                         f"{worst['order']} ({worst['owf_pct']:.3f} % against "
                         f"{worst['limit_pct']:.3f} %, margin {worst['emission_margin_pct']:.1f} %, {worst['owf_at']})."),
        'combined_distortion': (f"Combined distortion over {basis}: largest background amplification k = "
                                f"{k_row['k_max']:.2f} at order {k_row['order']} ({k_row['k_at']}); combined THD "
                                f"{thd_comb:.2f} % against the planning level {thd_lim:.1f} %; {fail_txt}, "
                                f"{len(lows)} with a low margin."
                                + (f" With the short-circuit equivalents (R constant with frequency, no network "
                                   f"damping; informative upper bound) k reaches {sc_row['sc_k_max']:.1f} at order "
                                   f"{sc_row['order']} ({sc_row['sc_k_at']})." if sc_row else '')),
        'internal_performance': ('; '.join(f"{r['label']} ({r['role']}): THD {r['thd_pct']:.2f} %, worst order "
                                           f"{r['worst_order']} margin {r['margin_pct']:.0f} %" for r in internal[:4])),
        'resonance_risk': (('Dominant parallel resonances at the PoC: ' + '; '.join(_resonance_text(r, f1) for r in top_res)
                            + (f"; lowest pronounced: {_resonance_text(low_res[0], f1)}" if low_res else '')
                            + '. See the root-cause analysis (D6).') if top_res else
                           'No pronounced parallel resonance at the PoC.'),
        'stability_risk': (f"{stability['status'].capitalize()}. Lowest net damping "
                           + (f"{stability['min_zeta']['zeta_pct']:.2f} % at {stability['min_zeta']['f_hz']:.0f} Hz "
                              f"({stability['min_zeta']['node']}, {stability['min_zeta']['grid']})" if stability['min_zeta'] else 'n/a')
                           + ('. OEM converter tables: confirm the model versions.' if _model_status(s, plant)['oem_all']
                              else '. Generic models: screening only.')),
        'equipment_duty': _duty_text(stress_rows),
        'filter_necessity': (mitigation['reason'] if not filter_pack else
                             f"{filter_pack['summary']}: worst emission margin {filter_pack['worst_emission_margin_pct']} %, "
                             f"combined margin {filter_pack['worst_combined_margin_pct']} % over all scenarios and "
                             f"{basis}; "
                             + ('compliant at all orders.' if filter_pack['feasible'] else
                                f"order(s) {', '.join(str(h) for h in filter_pack['failing_orders'])} still fail: "
                                'the filter is not sufficient alone.')),
        'provisional_assumptions': _provisional_text(s, plant, grid_info),
        'reassessment_conditions': ('Mandatory reassessment when: the OEM harmonic models are received (HP3); the '
                                    f'{tso} data are received (HP2); the cable or transformer data change; the filter '
                                    'design changes; before energisation with the as-built data (HP6).'),
        'residual_risks': ('Converter-network interaction in the converter non-passive band; low-order resonance of '
                           'the export system with transformer energisation; uncertainty of the TSO impedance at low '
                           'orders.'),
    }
    suit = {
        'concept selection': 'suitable',
        'connection application': f'suitable as a preliminary assessment; the {tso} data are required',
        'detailed design': 'not sufficient: OEM models and TSO data required',
        'filter procurement': 'not sufficient (generic data)',
        'construction': 'not sufficient',
        'energisation': 'not sufficient: as-built update (HP6) required',
        'final grid-code compliance': 'not sufficient: measurement validation (HP7) required',
    }
    out['suitability'] = [{'stage': k, 'statement': suit[k]} for k in req.SUITABILITY_STAGES]
    out['generic_data_statement'] = ('A study based on generic WTG or STATCOM data may be acceptable for preliminary '
                                     'design, but is not sufficient for final filter procurement or final compliance '
                                     'confirmation.')
    return out


def _deliverables(s, filter_pack):
    status = {'D4': 'produced: Electrisim diagram plus the frequency-domain model data (model_data)',
              'D11': 'preliminary' if filter_pack else 'not required',
              'D12': 'scoped (cases listed); EMT not performed', 'D14': 'at HP6'}
    return [{'id': d, 'title': t, 'section': sec, 'status': status.get(d, 'produced (generic data)')}
            for d, t, sec in req.DELIVERABLES]


def _compliance_matrix(rows, thd_owf, thd_alloc, thd_comb, thd_lim, internal, stress_rows, stability, filter_pack, poc_kv, s):
    tso = s['tso_name']
    out = []
    worst_e = min(rows, key=lambda r: r['emission_margin_pct'])
    worst_c = min(rows, key=lambda r: r['combined_margin_pct'])
    lb = s['limit_basis']
    out.append({'requirement': 'Individual harmonic emission at the PoC',
                'limit': f"{lb['short']} per order (worst: order {worst_e['order']}, {worst_e['limit_pct']:.3f} %)",
                'worst_case': f"{worst_e['owf_pct']:.3f} %", 'margin_pct': worst_e['emission_margin_pct'],
                'scenario': worst_e['owf_at'], 'status': _status(worst_e['emission_margin_pct']),
                'evidence': 'D7 compliance table',
                'open_action': (f'replace the generic allocation by the {tso} limits' if lb['class'] == 'generic' else
                                f'confirm against the {tso} allocation for the connection')})
    out.append({'requirement': 'Total harmonic distortion of the plant emission at the PoC', 'limit': f'{thd_alloc:.2f} %',
                'worst_case': f'{thd_owf:.2f} %', 'margin_pct': _r(100 * (thd_alloc - thd_owf) / thd_alloc, 1),
                'scenario': 'all', 'status': _status(100 * (thd_alloc - thd_owf) / thd_alloc), 'evidence': 'D7',
                'open_action': f'{tso} THD allocation'})
    out.append({'requirement': 'Combined distortion at the PoC (amplified background + plant)',
                'limit': f"planning level per order (worst: order {worst_c['order']}, {worst_c['planning_pct']:.2f} %)",
                'worst_case': f"{worst_c['combined_pct']:.3f} %", 'margin_pct': worst_c['combined_margin_pct'],
                'scenario': worst_c['combined_at'], 'status': _status(worst_c['combined_margin_pct']), 'evidence': 'D7',
                'open_action': f'{tso} background and loci'})
    out.append({'requirement': 'Combined THD at the PoC', 'limit': f'{thd_lim:.1f} %', 'worst_case': f'{thd_comb:.2f} %',
                'margin_pct': _r(100 * (thd_lim - thd_comb) / thd_lim, 1), 'scenario': 'all',
                'status': _status(100 * (thd_lim - thd_comb) / thd_lim), 'evidence': 'D7', 'open_action': ''})
    if filter_pack:
        out.append({'requirement': 'PoC compliance with the proposed filter', 'limit': 'allocation and planning level',
                    'worst_case': f"margins {filter_pack['worst_emission_margin_pct']} % / {filter_pack['worst_combined_margin_pct']} %",
                    'margin_pct': min(filter_pack['worst_emission_margin_pct'], filter_pack['worst_combined_margin_pct']),
                    'scenario': 'all', 'status': _status(min(filter_pack['worst_emission_margin_pct'], filter_pack['worst_combined_margin_pct'])),
                    'evidence': 'D10, D11', 'open_action': 'HP4, HP5'})
    for r in internal[:6]:
        out.append({'requirement': f"Internal voltage distortion: {r['label']}", 'limit': r['criterion'],
                    'worst_case': f"order {r['worst_order']}: {r['worst_vh_pct']:.3f} % (THD {r['thd_pct']:.2f} %)",
                    'margin_pct': r['margin_pct'], 'scenario': r['at'], 'status': r['status'], 'evidence': 'D7',
                    'open_action': 'OEM immunity levels' if r['vn_kv'] <= 1 else ''})
    seen = set()
    for r in stress_rows:
        if r['category'] in ('grid transformer', 'export cable', 'shunt reactor', 'STATCOM') and r['status'] != 'pass':
            if r['label'] in seen:
                continue
            seen.add(r['label'])
            fund = r['status'] == 'fundamental overload'
            out.append({'requirement': f"Equipment duty: {r['label']}", 'limit': r['criterion'],
                        'worst_case': (f"harmonic {r['thd_rated_pct']:.1f} % of rated (adds {r['harmonic_increment_pts']:.1f} "
                                       f"points); fundamental {r['i1_pct_max']:.0f} % of rated"),
                        'margin_pct': None, 'scenario': r['i1_max_at'] if fund else r['worst_scenario'], 'status': r['status'],
                        'evidence': 'D7 section 13',
                        'open_action': ('rating or operating point (load flow): not a harmonic finding' if fund
                                        else 'manufacturer derating check')})
    out.append({'requirement': 'Harmonic stability (screening)', 'limit': 'positive net damping',
                'worst_case': (f"zeta {stability['min_zeta']['zeta_pct']:.2f} % at {stability['min_zeta']['f_hz']:.0f} Hz"
                               if stability['min_zeta'] else 'n/a'),
                'margin_pct': None, 'scenario': ', '.join(stability['min_zeta']['scenarios'][:3]) if stability['min_zeta'] else '',
                'status': 'fail' if stability['status'] == 'negative net damping found' else 'open',
                'evidence': 'D8', 'open_action': 'OEM impedance models (HP3), EMT (D12)'})
    return out


# ----------------------------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------------------------

def harmonic_assessment_study(in_data, x, progress=None, cancel=None):
    """Run the assessment and return the result as a JSON string ({'error': ...} on failure)."""
    try:
        result = _study(in_data, x, progress, cancel)
        return json.dumps(result, allow_nan=False, separators=(',', ':'), default=_json_default)
    except HarmonicAssessmentCancelled:
        raise
    except StudyError as exc:
        return json.dumps({'error': str(exc)})
    except Exception as exc:  # noqa: BLE001 - always answer with a readable message
        import traceback
        traceback.print_exc()
        return json.dumps({'error': f'Harmonic assessment failed: {exc}'})
