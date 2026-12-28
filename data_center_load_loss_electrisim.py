"""Data center load loss: which grid faults make data centers leave the grid, and how many MW at once.

For a fault at every bus and at several points along every line the study finds the voltage at each
data center during the fault, decides whether the site stays, and adds up the MW that leave.

Voltage during the fault (method of fault positions): the load flow gives the voltages before the
fault, the inverse of the bus admittance matrix gives the drop at bus k for a fault at f,

    V_k = V_k(before) - Z_kf / (Z_ff + Z_fault) * V_f(before)

- the admittance matrix is the one of the load flow (lines, transformers with taps and phase
  shifts, shunts), with External Grids and generators added as sources behind their short-circuit
  impedance (c Un^2 / S"k and x"d) and loads as constant impedances;
- converters (static generators, storage, STATCOM) keep the current they had before the fault;
- a fault at a fraction x of a line uses the impedances of its two ends and x (1 - x) of the line;
- a single-phase fault adds the negative sequence (the transpose of the positive-sequence matrix:
  phase shifts turn the other way) and pandapower's zero-sequence matrix. The site sees its lowest
  phase-to-ground voltage or the positive sequence, as chosen.

A site leaves the grid for one of four reasons, checked in this order:

- ``isolated``   clearing the fault disconnects it (consequential loss, not a ride-through matter);
- ``curve``      the dip lasts longer than its ride-through curve allows at that voltage;
- ``counter``    its controls count the dips and the fault, with its reclosing, gives enough of them;
- ``high_voltage`` after the first sites have gone the voltage rises above its upper limit. The
  load flow is solved with the faulted element and the lost sites out, transformer taps and shunts
  as they were, and repeated until no further site leaves.

Sites that dip below the transfer voltage but stay are listed as ``ups``: the UPS carries the
servers through the dip and the load comes back by itself.
"""
from __future__ import annotations

import copy
import json
import math
import warnings

import numpy as np
import pandapower as pp
import pandas as pd
import pandapower.shortcircuit as sc
from scipy.sparse import coo_matrix, csgraph

import pandapower_electrisim as pe
from sc_zero_sequence_zbus import KEEP_ZBUS_KEY

MAX_BUSES = 2000
MAX_AFTER_LOAD_FLOWS = 600
MAX_FAULT_ROWS = 400
CONTINUOUS = float('inf')

# Ride-through curves as bands (voltage below which the band applies, longest dip in seconds that the
# site rides through), from the highest band down. A dip deeper than the last band uses the last one.
CURVES = {
    'itic': {
        'name': 'ITIC / CBEMA (IT equipment)',
        'bands': [(0.9, 10.0), (0.8, 0.5), (0.7, 0.02)],
        'source': 'ITI (CBEMA) curve: what IT power supplies tolerate without a UPS, at the equipment terminals.',
    },
    'pjm': {
        'name': 'PJM proposal (2026)',
        'bands': [(0.9, 2.0), (0.8, 0.5), (0.5, 0.25)],
        'source': 'PJM Manual 14B, draft Attachment D-2 (September/October 2026), at the point of delivery. A proposal.',
    },
    'ercot': {
        'name': 'ERCOT NOGRR 282',
        'bands': [(0.9, 2.0), (0.8, 0.5), (0.5, 0.25), (0.35, 0.15)],
        'source': 'ERCOT large load ride-through as listed in CIGRE USNC 2026, "Comparative Analysis of Large Load '
                  'Interconnection Requirements", Table III. Check the current ERCOT text.',
    },
    'miso_spp': {
        'name': 'MISO / SPP',
        'bands': [(0.9, 2.0), (0.8, 0.5), (0.5, 0.15)],
        'source': 'MISO and SPP values as listed in CIGRE USNC 2026, "Comparative Analysis of Large Load '
                  'Interconnection Requirements", Table III. Check the current text.',
    },
}
COMPARED_CURVES = ('itic', 'pjm', 'ercot', 'miso_spp')


class LoadLossError(ValueError):
    """The study cannot run; the message tells the user why."""


def _num(value, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clip(value, default, low, high):
    return min(max(_num(value, default), low), high)


def parse_custom_curve(text):
    """Bands from lines ``voltage_pu, seconds``: below this voltage the site rides through this long."""
    bands = []
    for line in str(text or '').replace(';', '\n').splitlines():
        parts = [p for p in line.replace(',', ' ').split() if p]
        if not parts:
            continue
        try:
            v, t = float(parts[0]), float(parts[1])
        except (IndexError, ValueError):
            raise LoadLossError(f"Ride-through curve: '{line.strip()}' is not 'voltage in p.u., time in seconds'.")
        if not (0 < v <= 1.0) or not (0 <= t < 1e6):
            raise LoadLossError(f"Ride-through curve: '{line.strip()}' needs a voltage between 0 and 1 p.u. "
                                "and a time of 0 s or more.")
        bands.append((v, t))
    if not bands:
        raise LoadLossError('Ride-through curve: enter at least one line, for example "0.9, 2".')
    bands.sort(key=lambda b: -b[0])
    for (v1, t1), (v2, t2) in zip(bands, bands[1:]):
        if v1 == v2:
            raise LoadLossError(f'Ride-through curve: {v1:g} p.u. is listed twice.')
        if t2 > t1:
            raise LoadLossError(f'Ride-through curve: the time below {v2:g} p.u. ({t2:g} s) is longer than the '
                                f'time below {v1:g} p.u. ({t1:g} s). A deeper dip cannot be ridden through for longer.')
    return bands


def allowed_seconds(bands, v):
    """Longest dip to voltage ``v`` that the curve rides through."""
    allowed = CONTINUOUS
    for v_below, seconds in bands:
        if v < v_below - 1e-9:
            allowed = seconds
    return allowed


def _friendly(net, table, idx):
    raw = str(net[table].at[idx, 'name'])
    label = (getattr(net, 'user_friendly_names', None) or {}).get(raw)
    return str(label).strip() if label not in (None, '') and str(label).strip() else raw


def _element_id(net, table, idx):
    if 'id' in net[table].columns:
        value = net[table].at[idx, 'id']
        if value is not None and str(value) not in ('', 'nan', 'None'):
            return str(value)
    return str(net[table].at[idx, 'name'])


def _wanted_loads(net, refs):
    wanted = {str(r).strip() for r in refs if str(r).strip()}
    found = []
    for idx in net.load.index:
        if not bool(net.load.at[idx, 'in_service']) or not bool(net.bus.at[net.load.at[idx, 'bus'], 'in_service']):
            continue
        keys = {str(net.load.at[idx, 'name']), _element_id(net, 'load', idx), _friendly(net, 'load', idx)}
        if keys & wanted:
            found.append(int(idx))
    return found


class _Network:
    """Pre-fault voltages and sequence impedance matrices of the solved network."""

    def __init__(self, net, sc_case, notes):
        self.net = net
        self.case = sc_case
        self.notes = notes
        try:
            pe.electrisim_runpp_robust(net, calculate_voltage_angles=True, **pe._electrisim_enforce_q_lims_kw(net))
            # once more with pandapower's own solver: it keeps the admittance matrix
            pp.runpp(net, algorithm='nr', init='results', calculate_voltage_angles=True, max_iteration=50,
                     lightsim2grid=False, **pe._electrisim_enforce_q_lims_kw(net))
        except Exception as e:
            raise LoadLossError(f'The load flow before the fault does not solve: {e}')
        ybus = net._ppc['internal']['Ybus']
        self.n = ybus.shape[0]
        if self.n > MAX_BUSES:
            raise LoadLossError(f'The study handles up to {MAX_BUSES} buses; this network has {self.n}.')
        self.sn = float(net.sn_mva)
        lookup = net._pd2ppc_lookups['bus']
        self.pos = {}
        for b in net.bus.index:
            if not bool(net.bus.at[b, 'in_service']):
                continue
            p = int(lookup[b])
            if 0 <= p < self.n and np.isfinite(net.res_bus.vm_pu.at[b]):
                self.pos[int(b)] = p
        self.v0 = np.full(self.n, np.nan, dtype=complex)
        for b, p in self.pos.items():
            self.v0[p] = net.res_bus.vm_pu.at[b] * np.exp(1j * math.radians(net.res_bus.va_degree.at[b]))
        internal_v = np.asarray(net._ppc['internal']['V']).ravel()
        missing = np.isnan(self.v0)
        self.v0[missing] = internal_v[missing]  # auxiliary buses (three-winding star points, open line ends)

        self.passive = ybus.tocsr().copy()
        y = ybus.toarray().astype(complex)
        self.sources = set()
        self._add_sources(y)
        if not self.sources:
            raise LoadLossError('No External Grid or synchronous generator feeds the fault: add a source with '
                                'short-circuit data.')
        self._add_loads(y)
        try:
            self.z1 = np.linalg.inv(y)
        except np.linalg.LinAlgError:
            raise LoadLossError('The network impedance matrix is singular. Check for buses with no source.')
        self.z2 = self.z1.T
        self.z0 = None

    def _c_factor(self, bus):
        """IEC 60909 voltage factor that belongs to the entered short-circuit power."""
        if self.case == 'max':
            return 1.1
        return 1.0 if float(self.net.bus.at[bus, 'vn_kv']) > 1.0 else 0.95

    def _add_sources(self, y):
        net = self.net
        for idx in net.ext_grid.index:
            bus = int(net.ext_grid.at[idx, 'bus'])
            if not bool(net.ext_grid.at[idx, 'in_service']) or bus not in self.pos:
                continue
            row = net.ext_grid.loc[idx]
            other = 'min' if self.case == 'max' else 'max'
            s_sc = _num(row.get(f's_sc_{self.case}_mva'), 0.0)
            rx = _num(row.get(f'rx_{self.case}'), 0.0)
            label = _friendly(net, 'ext_grid', idx)
            if s_sc <= 0:
                s_sc = _num(row.get(f's_sc_{other}_mva'), 0.0)
                if s_sc > 0:
                    self.notes.append(f"External Grid '{label}': no {self.case}imum short-circuit power, used the "
                                      f'{other}imum value ({s_sc:g} MVA).')
            if s_sc <= 0:
                raise LoadLossError(f"External Grid '{label}' has no short-circuit power. It sets how deep the dips "
                                    'are: enter S"k max and min in the External Grid dialog.')
            if rx <= 0:
                rx = _num(row.get(f'rx_{other}'), 0.0) or 0.1
            z = self._c_factor(bus) * self.sn / s_sc
            x = z / math.sqrt(1 + rx ** 2)
            y[self.pos[bus], self.pos[bus]] += 1 / complex(rx * x, x)
            self.sources.add(self.pos[bus])
        for idx in net.gen.index:
            bus = int(net.gen.at[idx, 'bus'])
            if not bool(net.gen.at[idx, 'in_service']) or bus not in self.pos:
                continue
            if str(net.gen.at[idx, 'name']).startswith(pe._SSC_EQUIV_PREFIX):
                continue  # a converter solved as a voltage source: it does not feed a fault
            vn_bus = float(net.bus.at[bus, 'vn_kv'])
            vn, sn = float(net.gen.at[idx, 'vn_kv']), float(net.gen.at[idx, 'sn_mva'])
            z_base = vn_bus ** 2 / self.sn
            x = float(net.gen.at[idx, 'xdss_pu']) * vn ** 2 / sn / z_base
            r = _num(net.gen.at[idx, 'rdss_ohm'], 0.0) / z_base
            y[self.pos[bus], self.pos[bus]] += 1 / complex(r, x)
            self.sources.add(self.pos[bus])

    def _add_loads(self, y):
        net = self.net
        for table in ('load', 'motor'):
            res = getattr(net, f'res_{table}', None)
            df = getattr(net, table, None)
            if df is None or df.empty or res is None or res.empty:
                continue
            for idx in df.index:
                bus = int(df.at[idx, 'bus'])
                p, q = _num(res.p_mw.get(idx), 0.0), _num(res.q_mvar.get(idx), 0.0)
                if bus not in self.pos or p <= 0:
                    continue
                k = self.pos[bus]
                y[k, k] += complex(p, -q) / self.sn / abs(self.v0[k]) ** 2

    def zero_sequence(self, in_data):
        """pandapower's zero-sequence impedance matrix in the order of this network."""
        work = copy.deepcopy(self.net)
        problem = pe.trafo3w_vector_group_problem(work, '1ph', in_data)
        if problem:
            raise LoadLossError(problem)
        # The same stand-in for an empty short-circuit power as in the positive sequence (_add_sources).
        used, other = (f's_sc_{c}_mva' for c in (('max', 'min') if self.case == 'max' else ('min', 'max')))
        if used in work.ext_grid.columns and other in work.ext_grid.columns:
            empty = ~(pd.to_numeric(work.ext_grid[used], errors='coerce') > 0)
            work.ext_grid.loc[empty, used] = work.ext_grid.loc[empty, other]
        pe.ensure_ext_grid_zero_sequence_min(work)
        for fill in (pe.ensure_ext_grid_zero_sequence_ratios, pe.ensure_trafo3w_zero_sequence_data,
                     pe.ensure_line_zero_sequence_data):
            self.notes.extend(fill(work, '1ph', in_data) or [])
        self._without_transformer_correction(work)
        # Static generators and converters solved as voltage sources are no part of the zero-sequence network,
        # but calc_sc would ask for their short-circuit data.
        if len(work.gen):
            work.gen.drop(work.gen.index[work.gen.name.astype(str).str.startswith(pe._SSC_EQUIV_PREFIX)], inplace=True)
        if len(work.sgen):
            work.sgen.drop(work.sgen.index, inplace=True)
        work[KEEP_ZBUS_KEY] = []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sc.calc_sc(work, fault='1ph', case=self.case, ip=False, ith=False, branch_results=False)
            zbus0 = np.asarray(work[KEEP_ZBUS_KEY][-1])
        except Exception as e:
            why = pe.short_circuit_failure_message(work, self.case, e).rstrip('.')
            raise LoadLossError(f'The zero-sequence network for single-phase faults cannot be built: {why}. '
                                'Run three-phase faults only, or complete the zero-sequence data.')
        lookup = work._pd2ppc_lookups['bus']
        z0 = np.full((self.n, self.n), 1e20 * (1 + 1j), dtype=complex)
        mine = np.array([p for p in self.pos.values()])
        theirs = np.array([int(lookup[b]) for b in self.pos])
        ok = theirs < zbus0.shape[0]
        z0[np.ix_(mine[ok], mine[ok])] = zbus0[np.ix_(theirs[ok], theirs[ok])]
        self.z0 = z0

    @staticmethod
    def _without_transformer_correction(work):
        """Cancel IEC 60909's K_T, which pandapower puts on two-winding transformers in calc_sc.

        K_T makes the largest short-circuit current safe for rating equipment. A dip is wanted as it
        is, and the positive sequence here comes from the load-flow matrix, which has no K_T.
        """
        t = work.trafo
        if t.empty or 'vk0_percent' not in t.columns:
            return
        for idx in t.index:
            vk, vkr = _num(t.at[idx, 'vk_percent'], 0.0), _num(t.at[idx, 'vkr_percent'], 0.0)
            c_max = 1.1  # lv_tol_percent = 10, the calc_sc default
            k_t = 0.95 * c_max / (1 + 0.6 * math.sqrt(max(vk ** 2 - vkr ** 2, 0.0)) / 100)
            for col in ('vk0_percent', 'vkr0_percent'):
                work.trafo.at[idx, col] = _num(t.at[idx, col], 0.0) / k_t

    # ------------------------------------------------------------------ voltages for one fault

    def dip(self, fault, k, fault_type, r_fault_ohm, measure):
        """Voltage magnitudes in p.u. at the positions ``k`` during the fault."""
        weights = fault['at']  # [(position, weight)]
        zf = r_fault_ohm * self.sn / fault['vn_kv'] ** 2
        vf = sum(w * self.v0[p] for p, w in weights)

        def seq(z, z_line_pu):
            z_kf = sum(w * z[k, p] for p, w in weights)
            z_ff = sum(wa * wb * z[a, b] for a, wa in weights for b, wb in weights) + z_line_pu
            return z_kf, z_ff

        z1_kf, z1_ff = seq(self.z1, fault['z1_line'])
        v_pos0 = self.v0[k]
        if fault_type == '3ph':
            return np.abs(v_pos0 - z1_kf * vf / (z1_ff + zf))
        z2_kf, z2_ff = seq(self.z2, fault['z1_line'])
        z0_kf, z0_ff = seq(self.z0, fault['z0_line'])
        current = vf / (z1_ff + z2_ff + z0_ff + 3 * zf)
        v1 = v_pos0 - z1_kf * current
        if measure == 'positive_sequence':
            return np.abs(v1)
        v2 = -z2_kf * current
        v0 = -z0_kf * current
        a = np.exp(2j * math.pi / 3)
        phases = np.abs(np.array([v0 + v1 + v2, v0 + a ** 2 * v1 + a * v2, v0 + a * v1 + a ** 2 * v2]))
        return phases.min(axis=0)


def _fault_positions(net, model, points, min_kv, on_buses, on_lines):
    faults = []
    seen = {}
    if on_buses:
        for b, p in model.pos.items():
            if float(net.bus.at[b, 'vn_kv']) < min_kv:
                continue
            if p in seen:  # joined by a closed switch: the same electrical point
                seen[p]['label'] += f" / {_friendly(net, 'bus', b)}"
                seen[p]['buses'].append(b)
                continue
            fault = {'kind': 'bus', 'index': b, 'buses': [b], 'label': _friendly(net, 'bus', b),
                     'id': _element_id(net, 'bus', b), 'vn_kv': float(net.bus.at[b, 'vn_kv']),
                     'at': [(p, 1.0)], 'z1_line': 0.0, 'z0_line': 0.0}
            seen[p] = fault
            faults.append(fault)
    if on_lines:
        opened = set()
        if len(net.switch):
            opened = {int(e) for e, et, closed in zip(net.switch.element, net.switch.et, net.switch.closed)
                      if et == 'l' and not closed}
        for li in net.line.index:
            f, t = int(net.line.at[li, 'from_bus']), int(net.line.at[li, 'to_bus'])
            if (not bool(net.line.at[li, 'in_service']) or li in opened or f not in model.pos or t not in model.pos
                    or float(net.bus.at[f, 'vn_kv']) < min_kv):
                continue
            row = net.line.loc[li]
            length, par = float(row.length_km), max(_num(row.get('parallel'), 1.0), 1.0)
            vn = float(net.bus.at[f, 'vn_kv'])
            z_base = vn ** 2 / model.sn
            z1 = complex(row.r_ohm_per_km, row.x_ohm_per_km) * length / z_base
            z0 = complex(_num(row.get('r0_ohm_per_km'), 0.0), _num(row.get('x0_ohm_per_km'), 0.0)) * length / z_base
            if z0 == 0:
                z0 = z1
            for i in range(points):
                x = (i + 0.5) / points
                # one circuit of ``par`` is faulted: between its ends the healthy circuits are in the bus matrix
                faults.append({'kind': 'line', 'index': int(li), 'buses': [], 'label': _friendly(net, 'line', li),
                               'id': _element_id(net, 'line', li), 'vn_kv': vn, 'x': x, 'parallel': par,
                               'from': _friendly(net, 'bus', f), 'to': _friendly(net, 'bus', t),
                               'at': [(model.pos[f], 1 - x), (model.pos[t], x)],
                               'z1_line': x * (1 - x) * z1, 'z0_line': x * (1 - x) * z0})
    return faults


def _isolated_after(net, model, fault):
    """Positions without a source once the faulted bus, or the faulted line, is out."""
    y = model.passive.tocoo()
    keep = (y.row != y.col) & (np.abs(y.data) > 1e-12)
    rows, cols = y.row[keep], y.col[keep]
    dead = {p for p, _w in fault['at']} if fault['kind'] == 'bus' else set()
    if fault['kind'] == 'line':
        if fault['parallel'] > 1:
            return set()
        a, b = fault['at'][0][0], fault['at'][1][0]
        others = 0
        for table, ends in (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus')),
                            ('impedance', ('from_bus', 'to_bus'))):
            df = getattr(net, table, None)
            if df is None or df.empty:
                continue
            for i in df.index:
                if (table == 'line' and i == fault['index']) or not bool(df.at[i, 'in_service']):
                    continue
                pair = {model.pos.get(int(df.at[i, ends[0]])), model.pos.get(int(df.at[i, ends[1]]))}
                others += pair == {a, b}
        if others:
            return set()
        cut = ((rows == a) & (cols == b)) | ((rows == b) & (cols == a))
        rows, cols = rows[~cut], cols[~cut]
    if dead:
        gone = np.isin(rows, list(dead)) | np.isin(cols, list(dead))
        rows, cols = rows[~gone], cols[~gone]
    _n, part = csgraph.connected_components(
        coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(model.n, model.n)), directed=False)
    fed = {part[s] for s in model.sources if s not in dead}
    return {p for p in range(model.n) if p in dead or part[p] not in fed}


class _AfterLoss:
    """Load flow with the faulted element and the lost sites out, remembered per combination."""

    def __init__(self, net, load_idx):
        self.net = net
        self.load_idx = load_idx
        self.work = None       # one copy for all load flows; what a case switches off is switched on again
        self.solved = {}       # results found ahead of time by prepare()
        self.cache = {}
        self.runs = 0
        self.skipped = 0

    @staticmethod
    def key(fault, lost):
        return fault['kind'], fault['index'], frozenset(lost)

    def __call__(self, fault, lost):
        key = self.key(fault, lost)
        if key in self.cache:
            return self.cache[key]
        if self.runs >= MAX_AFTER_LOAD_FLOWS:
            self.skipped += 1
            return None
        self.runs += 1
        self.cache[key] = self.solved[key] if key in self.solved else self._solve(fault, lost)
        return self.cache[key]

    def _solve(self, fault, lost):
        if self.work is None:
            self.work = copy.deepcopy(self.net)
        work, undo = self.work, []

        def put(table, idx, column, value):
            undo.append((table, idx, column, work[table].at[idx, column]))
            work[table].at[idx, column] = value

        out = None
        try:
            if fault['kind'] == 'bus':
                for b in fault['buses']:
                    put('bus', b, 'in_service', False)
            elif fault['parallel'] > 1:
                put('line', fault['index'], 'parallel', int(fault['parallel'] - 1))
            else:
                put('line', fault['index'], 'in_service', False)
            for i in lost:
                put('load', self.load_idx[i], 'in_service', False)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pe.electrisim_runpp_robust(work, calculate_voltage_angles=True, max_plans=3,
                                           **pe._electrisim_enforce_q_lims_kw(work))
            vm = work.res_bus.vm_pu.copy()
            if vm.notna().any():
                top = vm.idxmax()
                out = {'vm': vm, 'max_vm': float(vm.at[top]), 'max_bus': _friendly(self.net, 'bus', top)}
        except Exception:
            out = None
        for table, idx, column, value in reversed(undo):
            work[table].at[idx, column] = value
        return out

    def prepare(self, cases, more):
        """Solve on every processor what the study is about to ask for, case by case: [(fault, lost)].

        ``more(lost, state)`` gives the sites that leave next, so the cases go on in rounds. The study then
        goes through its cases in its own order and finds the answers ready; one that is missing (the budget
        of load flows is spent in another order here) it solves itself.
        """
        import parallel_sweep
        workers = parallel_sweep.cpu_count() if parallel_sweep.available() else 1
        if workers < 2 or len(cases) < 2 * workers:
            return
        cases = [(fault, set(lost)) for fault, lost in cases]
        while cases:
            wanted = {}
            for fault, lost in cases:
                key = self.key(fault, lost)
                if key not in self.solved:
                    wanted.setdefault(key, (fault, lost))
            wanted = list(wanted.items())[:max(MAX_AFTER_LOAD_FLOWS - len(self.solved), 0)]
            if len(wanted) < 2 * workers:
                return
            size = math.ceil(len(wanted) / (3 * workers))
            for part in parallel_sweep.run(
                    lambda items, _progress: [(key, self._solve(*case)) for key, case in items],
                    [wanted[i:i + size] for i in range(0, len(wanted), size)], workers=workers):
                self.solved.update(part)
            rounds = []
            for fault, lost in cases:
                state = self.solved.get(self.key(fault, lost))
                leaving = more(lost, state) if state else None
                if leaving:
                    rounds.append((fault, lost | leaving))
            cases = rounds


def _first_stage(bands, seconds, v, transfer, dips, counter, isolated):
    if isolated:
        return 'isolated'
    if seconds > allowed_seconds(bands, v) + 1e-9:
        return 'curve'
    if v < transfer - 1e-9:
        return 'counter' if counter and dips >= counter else 'ups'
    return 'ok'


def load_loss_study(net, params, in_data=None):
    """Run the study; returns a JSON string (``{"error": ...}`` when it cannot run)."""
    try:
        return json.dumps(pe._sanitize_for_strict_json(_study(net, params or {}, in_data or {})))
    except LoadLossError as e:
        return json.dumps({'error': str(e)})


def _study(net, params, in_data):
    progress = params.get('_progress_callback') or (lambda _m: None)
    notes = []
    curve_key = str(params.get('curve') or 'itic')
    if curve_key == 'custom':
        curve = {'name': 'Own curve', 'bands': parse_custom_curve(params.get('custom_curve')), 'source': ''}
    elif curve_key in CURVES:
        curve = CURVES[curve_key]
    else:
        raise LoadLossError(f"Unknown ride-through curve '{curve_key}'.")
    bands = curve['bands']
    fault_types = {'3ph': ['3ph'], '1ph': ['1ph']}.get(str(params.get('fault_type') or 'both'), ['3ph', '1ph'])
    measure = 'positive_sequence' if params.get('voltage_measure') == 'positive_sequence' else 'min_phase'
    where = str(params.get('fault_places') or 'lines')
    points = int(_clip(params.get('points_per_line'), 5, 1, 20))
    min_kv = max(_num(params.get('min_kv'), 0.0), 0.0)
    t_hv = _clip(params.get('clearing_ms'), 100.0, 1.0, 10000.0) / 1000.0
    t_lv = _clip(params.get('clearing_lv_ms'), 300.0, 1.0, 10000.0) / 1000.0
    r_fault = max(_num(params.get('fault_resistance_ohm'), 0.0), 0.0)
    transfer = _clip(params.get('transfer_pu'), 0.85, 0.05, 1.0)
    dips = int(_clip(params.get('dips_per_fault'), 1, 1, 20))
    counter = int(_clip(params.get('counter_limit'), 3, 0, 20))
    v_high = _clip(params.get('high_voltage_pu'), 1.1, 1.0, 2.0)
    limit_mw = max(_num(params.get('limit_mw'), 0.0), 0.0)
    case = 'min' if params.get('sc_case') == 'min' else 'max'

    refs = params.get('load_ids') or []
    if isinstance(refs, str):
        refs = refs.split(',')
    if not len(net.load):
        raise LoadLossError('The diagram has no Load. Draw each data center as a Load.')
    load_idx = _wanted_loads(net, refs)
    if not load_idx:
        raise LoadLossError('None of the chosen data center loads is in service on the diagram.')

    # Static generators keep their current here, so what was assumed for their fault current does not matter.
    assumed = [m for m in pe.ensure_gen_short_circuit_data(net, in_data) or [] if not m.startswith('Static Generator')]
    notes.extend(assumed[:3])
    if len(assumed) > 3:
        notes.append(f'{len(assumed) - 3} more generators have no short-circuit data and use typical values as well.')
    progress('Load flow before the faults…')
    model = _Network(net, case, notes)
    load_idx = [i for i in load_idx if int(net.load.at[i, 'bus']) in model.pos]
    if not load_idx:
        raise LoadLossError('The chosen data center loads are not connected to a source.')
    if '1ph' in fault_types:
        progress('Zero-sequence network…')
        model.zero_sequence(in_data)
    p_mw = np.array([max(_num(net.res_load.p_mw.at[i], 0.0), 0.0) for i in load_idx])
    buses = [int(net.load.at[i, 'bus']) for i in load_idx]
    k = np.array([model.pos[b] for b in buses])
    n_loads = len(load_idx)

    faults = _fault_positions(net, model, points, min_kv, where in ('both', 'buses'), where in ('both', 'lines'))
    if not faults:
        raise LoadLossError('There is no fault position: no bus or line in service at or above the chosen voltage level.')
    progress(f'{len(faults)} fault positions × {len(fault_types)} fault type(s)…')
    isolated_cache = {}
    after = _AfterLoss(net, load_idx)
    base_vm = net.res_bus.vm_pu
    rows = []
    for fault in faults:
        key = (fault['kind'], fault['index'])
        if key not in isolated_cache:
            isolated_cache[key] = _isolated_after(net, model, fault)
        isolated = [int(p) in isolated_cache[key] for p in k]
        seconds = t_hv if fault['vn_kv'] >= 100.0 else t_lv
        for fault_type in fault_types:
            v = model.dip(fault, k, fault_type, r_fault, measure)
            rows.append({'fault': fault, 'type': fault_type, 'v': v, 'seconds': seconds, 'isolated': isolated,
                         'why': [_first_stage(bands, seconds, float(v[i]), transfer, dips, counter, isolated[i])
                                 for i in range(n_loads)]})

    high_before = {i for i in range(n_loads) if float(base_vm.at[buses[i]]) > v_high + 1e-9}
    if high_before:
        notes.append(', '.join(_friendly(net, 'load', load_idx[i]) for i in sorted(high_before)) + ': the voltage is '
                     f'above {v_high:g} p.u. already before the fault, so the high-voltage check is left out there.')
    # The deepest losses first, so the load-flow budget goes to the faults that matter.
    leaves = ('isolated', 'curve', 'counter')
    order = sorted(range(len(rows)), key=lambda r: -sum(p_mw[i] for i in range(n_loads) if rows[r]['why'][i] in leaves))
    progress('Voltages after the load loss…')

    def leaves_next(lost, state):
        """Sites whose voltage is too high once the ``lost`` ones have gone."""
        return {i for i in range(n_loads) if i not in lost and i not in high_before
                and _num(state['vm'].get(buses[i]), 0.0) > v_high + 1e-9}

    first_lost = [(rows[r], {i for i in range(n_loads) if rows[r]['why'][i] in leaves}) for r in order]
    after.prepare([(row['fault'], lost) for row, lost in first_lost
                   if any(row['why'][i] in ('curve', 'counter') for i in lost)], leaves_next)
    for r in order:
        row = rows[r]
        lost = {i for i in range(n_loads) if row['why'][i] in leaves}
        row['stage1'] = set(lost)
        row['max_vm'] = row['max_bus'] = None
        if not any(row['why'][i] in ('curve', 'counter') for i in lost):
            continue
        while True:
            state = after(row['fault'], lost)
            if state is None:
                break
            row['max_vm'], row['max_bus'] = state['max_vm'], state['max_bus']
            more = leaves_next(lost, state)
            if not more:
                break
            for i in more:
                row['why'][i] = 'high_voltage'
            lost |= more
    if after.skipped:
        notes.append(f'The voltage after the load loss was computed for the {after.runs} largest cases only.')
    if any(state is None for state in after.cache.values()):
        notes.append('For some faults the load flow after the load loss does not solve; their voltage after the loss '
                     'is left empty.')

    if any((row['max_vm'] or 0) > 1.2 for row in rows):
        notes.append('Some voltages after the load loss are above 1.2 p.u. They assume that every capacitor and line '
                     'stays connected; in reality overvoltage protection would act first.')

    def mw(row, *codes):
        return float(sum(p_mw[i] for i in range(n_loads) if row['why'][i] in codes))

    out_rows = []
    for row in rows:
        fault = row['fault']
        x = fault.get('x')
        out_rows.append({
            'kind': fault['kind'], 'id': fault['id'], 'label': fault['label'], 'vn_kv': fault['vn_kv'],
            'x_percent': None if x is None else round(100 * x, 2),
            'from': fault.get('from'), 'to': fault.get('to'), 'type': row['type'],
            'clearing_ms': round(1000 * row['seconds'], 3),
            'v': [round(float(v), 4) for v in row['v']], 'why': row['why'],
            'lost_mw': round(mw(row, 'curve', 'counter', 'high_voltage'), 3),
            'first_mw': round(mw(row, 'curve', 'counter'), 3), 'second_mw': round(mw(row, 'high_voltage'), 3),
            'isolated_mw': round(mw(row, 'isolated'), 3), 'ups_mw': round(mw(row, 'ups'), 3),
            'max_vm_after': None if row['max_vm'] is None else round(row['max_vm'], 4),
            'max_vm_bus': row['max_bus'],
        })
    out_rows.sort(key=lambda r: (-r['lost_mw'], -r['ups_mw'], min(r['v'])))

    def lost_with(use_bands, use_counter):
        worst, n_bad = 0.0, 0
        for row in rows:
            total = sum(p_mw[i] for i in range(n_loads)
                        if _first_stage(use_bands, row['seconds'], float(row['v'][i]), transfer, dips, use_counter,
                                        row['isolated'][i]) in ('curve', 'counter'))
            worst, n_bad = max(worst, float(total)), n_bad + (total > 0)
        return {'max_mw': round(worst, 3), 'faults': n_bad}

    comparison = []
    compared = [(c, CURVES[c]) for c in COMPARED_CURVES] + ([('custom', curve)] if curve_key == 'custom' else [])
    for key, item in compared:
        comparison.append({'key': key, 'name': item['name'], 'chosen': key == curve_key,
                           'counter_off': lost_with(item['bands'], 0),
                           'counter_on': lost_with(item['bands'], counter) if counter else None})

    loads_out = []
    for i, idx in enumerate(load_idx):
        worst = min(rows, key=lambda r: r['v'][i])
        trips = [r for r in rows if r['why'][i] in ('curve', 'counter', 'high_voltage')]
        loads_out.append({
            'id': _element_id(net, 'load', idx), 'name': _friendly(net, 'load', idx),
            'bus': _friendly(net, 'bus', buses[i]), 'bus_id': _element_id(net, 'bus', buses[i]),
            'vn_kv': float(net.bus.at[buses[i], 'vn_kv']), 'p_mw': round(float(p_mw[i]), 3),
            'v_before': round(float(base_vm.at[buses[i]]), 4), 'v_min': round(float(worst['v'][i]), 4),
            'v_min_fault': worst['fault']['label'], 'faults_lost': len(trips),
            'faults_dip': sum(1 for r in rows if r['v'][i] < transfer - 1e-9),
        })

    top = out_rows[0]
    total = float(p_mw.sum())
    n_loss = sum(1 for r in out_rows if r['lost_mw'] > 0)
    n_over = sum(1 for r in out_rows if limit_mw and r['lost_mw'] > limit_mw)
    second = max(out_rows, key=lambda r: r['second_mw'])
    return {
        'study': 'data_center_load_loss',
        'settings': {
            'curve': curve_key, 'curve_name': curve['name'], 'curve_source': curve['source'],
            'bands': [[v, t] for v, t in bands], 'clearing_ms': 1000 * t_hv, 'clearing_lv_ms': 1000 * t_lv,
            'transfer_pu': transfer, 'dips_per_fault': dips, 'counter_limit': counter, 'high_voltage_pu': v_high,
            'limit_mw': limit_mw, 'fault_types': fault_types, 'voltage_measure': measure, 'points_per_line': points,
            'fault_resistance_ohm': r_fault, 'min_kv': min_kv, 'sc_case': case, 'fault_places': where,
        },
        'summary': {
            'total_mw': round(total, 3), 'faults': len(out_rows), 'faults_with_loss': n_loss,
            'max_lost_mw': top['lost_mw'], 'faults_over_limit': n_over,
            'max_second_mw': second['second_mw'],
            'max_ups_mw': max(r['ups_mw'] for r in out_rows),
            'max_isolated_mw': max(r['isolated_mw'] for r in out_rows),
        },
        'loads': loads_out, 'faults': out_rows[:MAX_FAULT_ROWS],
        'faults_left_out': max(len(out_rows) - MAX_FAULT_ROWS, 0),
        'comparison': comparison,
        'curves': {key: [[v, t] for v, t in item['bands']] for key, item in CURVES.items()},
        'load_flows_after': after.runs, 'notes': notes,
    }
