"""State estimation of an unbalanced network: weighted least squares on the voltages of every phase."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2

from .common import Result, StudyError, fmt, number, plural, text_rows
from .multiple_faults import A, A_INV
from .unbalanced_load_flow import PHASES, prepare, solve_3ph

UNIT = {'v': 'p.u.', 'p': 'MW', 'q': 'MVAr'}


def _sequence_matrices(net):
    """Zero, positive and negative sequence admittance of the network alone, after a three-phase load flow."""
    from pandapower.pf.runpp_3ph import _add_ext_grid_sc_impedance, _pd2ppc_recycle
    from pandapower.pypower.bustypes import bustypes
    from pandapower.pypower.idx_bus import BS, GS
    from pandapower.pypower.makeYbus import makeYbus
    parts = [_pd2ppc_recycle(net, sequence, recycle=None)[1] for sequence in (1, 2, 0)]
    positive, negative = (makeYbus(p['baseMVA'], p['bus'], p['branch'])[0].toarray() for p in parts[:2])
    g, b = _add_ext_grid_sc_impedance(net, parts[1])           # the zero-sequence table holds the source as well
    zero = parts[2]
    ref = bustypes(zero['bus'], zero['gen'])[0]
    zero['bus'][ref, GS] -= g
    zero['bus'][ref, BS] -= b
    return [makeYbus(zero['baseMVA'], zero['bus'], zero['branch'])[0].toarray(), positive, negative]


class _Model:
    """Phase admittance matrix from the sequence matrices of pandapower's three-phase load flow."""

    def __init__(self, ctx):
        net = self.net = ctx.net
        prepare(ctx)
        solve_3ph(ctx)
        y = _sequence_matrices(net)
        lookup = net._pd2ppc_lookups['bus']
        self.n = y[1].shape[0]
        self.pos = {int(b): int(lookup[b]) for b in net.bus.index if int(lookup[b]) < self.n and net.res_bus_3ph.vm_a_pu.get(b) == net.res_bus_3ph.vm_a_pu.get(b)}
        self.y = np.zeros((3 * self.n, 3 * self.n), complex)
        for i in range(self.n):
            for k in range(self.n):
                if any(m[i, k] for m in y):
                    self.y[3 * i:3 * i + 3, 3 * k:3 * k + 3] = A @ np.diag([m[i, k] for m in y]) @ A_INV
        self.base = float(net.sn_mva) / 3           # per phase, voltages in p.u. of the phase voltage
        self.v = np.zeros(3 * self.n, complex)
        for b, p in self.pos.items():
            for k, phase in enumerate(PHASES):
                self.v[3 * p + k] = net.res_bus_3ph[f'vm_{phase}_pu'].at[b] * np.exp(1j * math.radians(net.res_bus_3ph[f'va_{phase}_degree'].at[b]))
        self.line_y = {}
        for i in net.line.index[net.line.in_service.astype(bool)]:
            row = net.line.loc[i]
            a, b = self.pos.get(int(row.from_bus)), self.pos.get(int(row.to_bus))
            if a is None or b is None:
                continue
            zb = float(net.bus.vn_kv.at[row.from_bus]) ** 2 / float(net.sn_mva)
            w, km, par = 2 * math.pi * float(net.f_hz), float(row.length_km), float(row.parallel)
            z1, z0 = complex(row.r_ohm_per_km, row.x_ohm_per_km) * km / par / zb, complex(row.r0_ohm_per_km, row.x0_ohm_per_km) * km / par / zb
            c1, c0 = (1j * w * float(c) * 1e-9 * km * par * zb / 2 for c in (row.c_nf_per_km, row.c0_nf_per_km))
            series, shunt = A @ np.diag([1 / z0, 1 / z1, 1 / z1]) @ A_INV, A @ np.diag([c0, c1, c1]) @ A_INV
            self.line_y[int(i)] = (a, b, series + shunt, -series)

    def row(self, m):
        """(index of the voltage, admittance row) that give the power S = V conj(Y V) of a measurement."""
        k = PHASES.index(m['phase'])
        y = np.zeros(3 * self.n, complex)
        if m['table'] == 'bus':
            at = 3 * self.pos[m['idx']] + k
            return at, self.y[at]
        a, b, own, mutual = self.line_y[m['idx']]
        if m['side'] == 'to':
            a, b = b, a
        y[3 * a:3 * a + 3], y[3 * b:3 * b + 3] = own[k], mutual[k]
        return 3 * a + k, y


def _estimate(model, measurements, start):
    """Gauss-Newton in rectangular voltages. Returns (V, estimated values)."""
    n = 3 * model.n
    v = start.copy()
    weight = np.array([1 / m['sd'] for m in measurements])
    target = np.array([m['value'] for m in measurements])
    kinds = [(m['type'], *(model.row(m) if m['type'] != 'v' else (3 * model.pos[m['idx']] + PHASES.index(m['phase']), None))) for m in measurements]
    # Power measurements do not show how the phases are turned against each other: the three angles of
    # the supply bus are the reference.
    source = next((model.pos[int(b)] for b in model.net.ext_grid.bus if int(b) in model.pos), next(iter(model.pos.values())))
    ref = [(3 * source + k, float(np.angle(start[3 * source + k]))) for k in range(3)]
    for _ in range(40):
        h, jac = np.zeros(len(kinds)), np.zeros((len(kinds), 2 * n))
        for r, (kind, at, y) in enumerate(kinds):
            if kind == 'v':
                h[r] = abs(v[at])
                jac[r, at], jac[r, n + at] = v[at].real / h[r], v[at].imag / h[r]
                continue
            current = y @ v
            s = v[at] * np.conj(current) * model.base
            d_re, d_im = v[at] * np.conj(y) * model.base, v[at] * np.conj(1j * y) * model.base
            d_re = d_re.copy()
            d_im = d_im.copy()
            d_re[at] += np.conj(current) * model.base
            d_im[at] += 1j * np.conj(current) * model.base
            h[r] = s.real if kind == 'p' else s.imag
            jac[r, :n], jac[r, n:] = (d_re.real, d_im.real) if kind == 'p' else (d_re.imag, d_im.imag)
        fixed = np.zeros((3, 2 * n))
        for k, (at, angle) in enumerate(ref):
            fixed[k, at], fixed[k, n + at] = -1e3 * math.sin(angle), 1e3 * math.cos(angle)
        left = np.vstack([jac * weight[:, None], fixed])
        right = np.r_[(target - h) * weight, [-1e3 * (v[at] * np.exp(-1j * angle)).imag for at, angle in ref]]
        step, _res, rank, _s = np.linalg.lstsq(left, right, rcond=1e-11)
        if rank < 2 * len(model.pos) * 3 and rank < 2 * n:
            raise StudyError(f'There are not enough measurements to determine all phases ({len(measurements)} given). Measure P and Q of every phase at every bus, or in enough lines.')
        v = v + step[:n] + 1j * step[n:]
        if np.abs(step).max() < 1e-9:
            break
    else:
        raise StudyError('The estimation does not converge. Check the units (MW and MVAr per phase, p.u.) and the signs.')
    return v, h


def run(ctx):
    model = _Model(ctx)
    net = ctx.net
    if model.n > 150:
        raise StudyError(f'The unbalanced estimation handles up to 150 buses; this network has {model.n}.')
    measurements = []
    if ctx.text('source', 'simulate') == 'simulate':
        rng = np.random.default_rng(int(ctx.num('seed', 1)))
        for b in model.pos:
            measurements += [{'type': k, 'table': 'bus', 'idx': b, 'side': '', 'phase': p} for p in PHASES for k in 'vpq']
        measurements += [{'type': k, 'table': 'line', 'idx': i, 'side': 'from', 'phase': p} for i in model.line_y for p in PHASES for k in 'pq']
        for m in measurements:
            at, y = (3 * model.pos[m['idx']] + PHASES.index(m['phase']), None) if m['type'] == 'v' else model.row(m)
            s = 0 if y is None else model.v[at] * np.conj(y @ model.v) * model.base
            m['true'] = abs(model.v[at]) if y is None else (s.real if m['type'] == 'p' else s.imag)
        size = max(abs(m['true']) for m in measurements if m['type'] == 'p')
        for m in measurements:
            m['sd'] = 0.004 if m['type'] == 'v' else max(0.01 * abs(m['true']), 0.002 * size)
            m['value'] = m['true'] + float(rng.normal(0, m['sd']))
        wrong = max((m for m in measurements if m['type'] == 'p' and m['table'] == 'line'), key=lambda m: abs(m['true']), default=None)
        if wrong and ctx.flag('gross_error', True):
            wrong['value'], wrong['planted'] = -wrong['value'], True
    else:
        for row in text_rows(ctx.params.get('measurements'), ('type', 'element', 'side', 'phase', 'value', 'sd')):
            kind, phase, value = row['type'].lower(), row['phase'].lower(), number(row['value'])
            if kind not in UNIT:
                continue
            table = 'bus' if kind == 'v' or ctx.find('line', row['element']) is None else 'line'
            i = ctx.find(table, row['element'])
            if i is None or phase not in PHASES or value is None or (table == 'line' and int(i) not in model.line_y) or (table == 'bus' and int(i) not in model.pos):
                raise StudyError(f"Measurement '{row['_line']}': write quantity; element; side; phase (a, b, c); value; standard deviation.")
            measurements.append({'type': kind, 'table': table, 'idx': int(i), 'side': row['side'].lower() or ('from' if table == 'line' else ''), 'phase': phase, 'value': value, 'sd': number(row['sd']) or (0.004 if kind == 'v' else max(0.02 * abs(value), 1e-6))})
    if not any(m['type'] == 'v' for m in measurements):
        raise StudyError('At least one voltage measurement is needed.')
    states = 6 * len(model.pos) - 3
    start = np.tile(np.exp(1j * np.radians([0, -120, 120])), model.n)
    if len(net.trafo):               # transformers with a phase shift: start from the angles of the load flow
        start = np.where(np.abs(model.v) > 0, np.exp(1j * np.angle(model.v)), start)
    used, removed = list(measurements), []
    v, h = _estimate(model, used, start)
    while True:
        score = [abs(m['value'] - e) / m['sd'] for m, e in zip(used, h)]
        cost, limit = sum(s ** 2 for s in score), float(chi2.ppf(0.99, max(1, len(used) - states)))
        if not ctx.flag('remove_bad', True) or cost <= limit or len(removed) >= 8 or len(used) <= states:
            break
        best = None
        for k in np.argsort(score)[::-1][:4]:
            trial = used[:k] + used[k + 1:]
            try:
                found = _estimate(model, trial, v)
            except StudyError:
                continue
            total = sum(((m['value'] - e) / m['sd']) ** 2 for m, e in zip(trial, found[1]))
            if best is None or total < best[0]:
                best = (total, used[k], trial, found)
        if best is None or best[0] > cost - 9:
            break
        removed.append(best[1])
        used, (v, h) = best[2], best[3]
    good = cost <= limit
    result = Result('State Estimation: Unbalanced Network')
    names = ', '.join(f"{m['type'].upper()} {ctx.name(m['table'], m['idx'])} phase {m['phase'].upper()}" for m in removed)
    result.verdict('good' if good else 'bad', (f'{plural(len(removed), "measurement")} did not fit and {"was" if len(removed) == 1 else "were"} left out: {names}.' if removed else 'All measurements agree with the network model.') if good else 'The measurements do not agree with the network model.')
    for value, label in ((len(measurements), 'measurements'), (fmt(len(measurements) / states, 2), 'redundancy'), (f'{fmt(cost, 1)} / {fmt(limit, 1)}', 'weighted error / limit (chi-square, 99 %)')):
        result.tile(value, label)
    rows = [{'q': m['type'].upper(), 'element': ctx.name(m['table'], m['idx']), 'phase': m['phase'].upper(), 'unit': UNIT[m['type']], 'value': m['value'], 'estimate': float(e), 'ratio': abs(m['value'] - e) / m['sd'], 'state': 'used', **ctx.row_ref(m['table'], m['idx'])} for m, e in zip(used, h)]
    for m in removed:
        at, y = (3 * model.pos[m['idx']] + PHASES.index(m['phase']), None) if m['type'] == 'v' else model.row(m)
        s = 0 if y is None else v[at] * np.conj(y @ v) * model.base
        e = abs(v[at]) if y is None else (s.real if m['type'] == 'p' else s.imag)
        rows.append({'q': m['type'].upper(), 'element': ctx.name(m['table'], m['idx']), 'phase': m['phase'].upper(), 'unit': UNIT[m['type']], 'value': m['value'], 'estimate': float(e), 'ratio': abs(m['value'] - e) / m['sd'], 'state': 'left out', '_tone': 'bad', **ctx.row_ref(m['table'], m['idx'])})
    result.table('Measurements against the estimate', [('q', 'Quantity'), ('element', 'Element'), ('phase', 'Phase'), ('unit', 'Unit'), ('value', 'Measured', 5), ('estimate', 'Estimated', 5), ('ratio', 'Difference / std. dev.', 2), ('state', 'Status')], sorted(rows, key=lambda r: -r['ratio']))
    buses = []
    for b, p in model.pos.items():
        phase = v[3 * p:3 * p + 3]
        seq = np.abs(A_INV @ phase)
        buses.append({'bus': ctx.name('bus', b), 'va': abs(phase[0]), 'vb': abs(phase[1]), 'vc': abs(phase[2]), 'vuf': 100 * seq[2] / seq[1], **ctx.row_ref('bus', b)})
    result.table('Estimated voltages', [('bus', 'Bus'), ('va', 'A (p.u.)', 4), ('vb', 'B (p.u.)', 4), ('vc', 'C (p.u.)', 4), ('vuf', 'Unbalance (%)', 3)], buses)
    result.note('P and Q per phase. At a bus: generation minus load; in a line: into the line at the measured side.', 'The angles between the phases at the External Grid are taken as 120 degrees: power and voltage meters cannot show them.', 'Trial run: load flow results with noise, and one meter with the wrong sign.' if any(m.get('planted') for m in measurements) else '')
    return result.done(voltages={r['bus']: [r['va'], r['vb'], r['vc']] for r in buses}, removed=len(removed))
