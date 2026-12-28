"""Overhead line constants from the tower geometry: R, X and C in positive and zero sequence.

Series impedances with earth return after Carson (series form), capacitance by the method of images,
bundles as one equivalent conductor, earth wires eliminated.
"""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows

EPS0 = 8.854187817e-12
MU0 = 4e-7 * math.pi


def carson(h, d, theta, rho, f, terms=8):
    """Carson's correction (ohm/m) for the earth return. ``d`` = distance to the image (2h for the own conductor)."""
    w = 2 * math.pi * f
    a = 4 * math.pi * math.sqrt(5) * 1e-4 * d * math.sqrt(f / rho)
    b = [0, math.sqrt(2) / 6, 1 / 16]
    c = [0, 0, 1.3659315]
    for i in range(3, terms + 3):
        sign = 1 if ((i - 1) // 4) % 2 == 0 else -1
        b.append(abs(b[i - 2]) / (i * (i + 2)) * sign)
        c.append(c[i - 2] + 1 / i + 1 / (i + 2))
    p, q = math.pi / 8, 0.5 * (0.6159315 - math.log(a))
    for i in range(1, terms + 1):
        ci, si = a ** i * math.cos(i * theta), a ** i * math.sin(i * theta)
        bi, di = b[i], math.pi / 4 * b[i]
        kind = i % 4
        if kind == 1:
            p, q = p - bi * ci, q + bi * ci
        elif kind == 2:
            p, q = p + bi * ((c[i] - math.log(a)) * ci + theta * si), q - di * ci
        elif kind == 3:
            p, q = p + bi * ci, q + bi * ci
        else:
            p, q = p - di * ci, q - bi * ((c[i] - math.log(a)) * ci + theta * si)
    return 4 * w * 1e-7 * complex(p, q)


def matrices(conductors, rho, f):
    """Series impedance (ohm/m) and potential coefficient matrix (m/F) of all conductors."""
    n = len(conductors)
    w = 2 * math.pi * f
    z, pot = np.zeros((n, n), complex), np.zeros((n, n))
    for i, a in enumerate(conductors):
        for k, b in enumerate(conductors):
            if i == k:
                image = 2 * a['y']
                z[i, i] = a['r'] + 1j * w * MU0 / (2 * math.pi) * math.log(image / a['gmr']) + carson(a['y'], image, 0.0, rho, f)
                pot[i, i] = math.log(image / a['radius']) / (2 * math.pi * EPS0)
            else:
                near = math.hypot(a['x'] - b['x'], a['y'] - b['y'])
                far = math.hypot(a['x'] - b['x'], a['y'] + b['y'])
                if near < 1e-3:
                    raise StudyError('Two conductors are at the same place.')
                z[i, k] = 1j * w * MU0 / (2 * math.pi) * math.log(far / near) + carson(0, far, math.acos(min(1.0, (a['y'] + b['y']) / far)), rho, f)
                pot[i, k] = math.log(far / near) / (2 * math.pi * EPS0)
    return z, pot


def eliminate(matrix, keep):
    drop = [i for i in range(len(matrix)) if i not in keep]
    out = matrix[np.ix_(keep, keep)]
    if drop:
        out = out - matrix[np.ix_(keep, drop)] @ np.linalg.solve(matrix[np.ix_(drop, drop)], matrix[np.ix_(drop, keep)])
    return out


def run(ctx):
    f, rho = ctx.num('frequency', 50.0, 1), ctx.num('earth_resistivity', 100.0, 1)
    un = ctx.num('voltage_kv', 110.0, 0.1)
    diameter, r_dc = ctx.num('diameter_mm', 21.8, 0.1), ctx.num('r_ohm_km', 0.12, 0)
    bundle, spacing = int(ctx.num('bundle', 1, 1, 8)), ctx.num('bundle_spacing_cm', 40.0, 1) / 100
    gmr = ctx.num('gmr_mm', None, 0.01)
    ew_diameter, ew_r = ctx.num('earth_diameter_mm', 15.7, 0.1), ctx.num('earth_r_ohm_km', 0.3, 0)
    ew_gmr = ctx.num('earth_gmr_mm', None, 0.01)
    sag = ctx.num('sag_m', 0.0, 0)
    ew_sag = ctx.num('earth_sag_m', sag, 0)
    radius = diameter / 2000
    # stranded aluminium conductor: 0.809 for aluminium over a steel core, when no GMR is given
    inner = gmr / 1000 if gmr else 0.809 * radius
    around = spacing / (2 * math.sin(math.pi / bundle)) if bundle > 1 else 0.0
    gmr_bundle = (bundle * inner * around ** (bundle - 1)) ** (1 / bundle) if bundle > 1 else inner
    radius_bundle = (bundle * radius * around ** (bundle - 1)) ** (1 / bundle) if bundle > 1 else radius
    conductors = []
    for row in text_rows(ctx.params.get('conductors'), ('phase', 'x', 'y')):
        name, x, y = row['phase'].upper(), number(row['x']), number(row['y'])
        if x is None or y is None:
            if not conductors:
                continue
            raise StudyError(f"Conductor '{row['_line']}': write the name, the horizontal position and the height in metres.")
        earth = name.startswith(('E', 'G', 'N', 'S'))
        # mean height over the span: two thirds of the sag below the point of attachment
        height = y - 2 / 3 * (ew_sag if earth else sag)
        if height <= 0.5:
            raise StudyError(f"Conductor '{row['_line']}': its mean height must be above 0.5 m.")
        conductors.append({'name': name, 'x': x, 'y': height, 'earth': earth, 'r': (ew_r if earth else r_dc / bundle) / 1000,
                           'gmr': (ew_gmr / 1000 if ew_gmr else 0.7788 * ew_diameter / 2000) if earth else gmr_bundle, 'radius': ew_diameter / 2000 if earth else radius_bundle})
    phases = [k for k, c in enumerate(conductors) if not c['earth']]
    if len(phases) not in (3, 6):
        raise StudyError(f'{len(phases)} phase conductors found. Enter three (one circuit) or six (two circuits: A1 B1 C1 A2 B2 C2); names that start with E or G are earth wires.')
    z, pot = matrices(conductors, rho, f)
    z_phase, pot_phase = eliminate(z, phases), eliminate(pot, phases)
    cap = np.linalg.inv(pot_phase)
    a = np.exp(2j * math.pi / 3)
    s = np.array([[1, 1, 1], [1, a * a, a], [1, a, a * a]])
    circuits = [phases[k:k + 3] for k in range(0, len(phases), 3)]
    rows, sequence = [], []
    for n in range(len(circuits)):
        block = slice(3 * n, 3 * n + 3)
        z012 = np.linalg.inv(s) @ z_phase[block, block] @ s * 1000
        c012 = np.linalg.inv(s) @ cap[block, block] @ s * 1000 * 1e9
        r = {'circuit': n + 1, 'r1': z012[1, 1].real, 'x1': z012[1, 1].imag, 'c1': c012[1, 1].real, 'r0': z012[0, 0].real, 'x0': z012[0, 0].imag, 'c0': c012[0, 0].real,
             'unbalance': 100 * abs(z012[2, 1]) / abs(z012[1, 1])}
        zc = math.sqrt(r['x1'] / (2 * math.pi * f * r['c1'] * 1e-9))
        r.update(zc=zc, natural=un ** 2 / zc, charging=2 * math.pi * f * r['c1'] * 1e-9 * un ** 2)
        rows.append(r)
        sequence.append(z012)
    # highest field at the conductor surface at rated voltage, sum of the charges on one bundle
    volts = un * 1000 / math.sqrt(3) * math.sqrt(2)
    field = 0.0
    for angle in np.linspace(0, 2 * math.pi, 36, endpoint=False):
        u = np.array([volts * math.cos(angle - 2 * math.pi / 3 * (k % 3)) for k in range(len(phases))])
        charge = cap @ u
        mean = np.abs(charge).max() / (bundle * 2 * math.pi * EPS0 * radius)
        field = max(field, mean * (1 + (bundle - 1) * radius / around if bundle > 1 else 1))
    first = rows[0]
    result = Result('Overhead Line Constants')
    result.verdict('info', f"R1 = {fmt(first['r1'], 4)}, X1 = {fmt(first['x1'], 4)} ohm/km, C1 = {fmt(first['c1'], 2)} nF/km.", f"Zero sequence: R0 = {fmt(first['r0'], 4)}, X0 = {fmt(first['x0'], 4)} ohm/km, C0 = {fmt(first['c0'], 2)} nF/km.")
    result.tile(f"{fmt(first['zc'], 0)} ohm", 'surge impedance')
    result.tile(f"{fmt(first['natural'], 1)} MW", f'natural load at {un:g} kV')
    result.tile(f"{fmt(first['charging'], 3)} MVAr/km", 'charging power')
    result.tile(f'{fmt(field / 1e5, 1)} kV/cm', 'highest surface gradient (peak)')
    result.table('For the Line element', [('circuit', 'Circuit', 0), ('r1', 'R1 (ohm/km)', 5), ('x1', 'X1 (ohm/km)', 5), ('c1', 'C1 (nF/km)', 3), ('r0', 'R0 (ohm/km)', 5), ('x0', 'X0 (ohm/km)', 5), ('c0', 'C0 (nF/km)', 3), ('unbalance', 'Z21/Z11 (%)', 2)], rows,
                 'Averages of a transposed line. Z21/Z11: the unbalance without transposition.')
    names = [conductors[k]['name'] for k in phases]
    result.table('Phase impedances (ohm/km)', [('name', '')] + [(f'm{k}', name) for k, name in enumerate(names)],
                 [{'name': name, **{f'm{k}': f'{z_phase[i, k].real * 1000:.4f} + j{z_phase[i, k].imag * 1000:.4f}' for k in range(len(names))}} for i, name in enumerate(names)], 'Earth wires eliminated.')
    if len(circuits) == 2:
        mutual = (np.linalg.inv(s) @ z_phase[0:3, 3:6] @ s)[0, 0] * 1000
        result.note(f'Zero-sequence coupling between the circuits: {mutual.real:.4f} + j{mutual.imag:.4f} ohm/km.')
    result.chart('Conductor positions (mean height)', [{'name': 'Phases', 'x': [c['x'] for c in conductors if not c['earth']], 'y': [c['y'] for c in conductors if not c['earth']]}]
                 + ([{'name': 'Earth wires', 'x': [c['x'] for c in conductors if c['earth']], 'y': [c['y'] for c in conductors if c['earth']]}] if any(c['earth'] for c in conductors) else []), 'm', 'Height (m)', kind='scatter', equal=True)
    if field / 1e5 > 25:
        result.note('The surface gradient is above 25 kV/cm: expect corona. Use a thicker conductor or a larger bundle.')
    result.note(f'Earth resistivity {rho:g} ohm·m, {f:g} Hz. The resistance is used as entered: give the AC value at operating temperature.',
                '' if gmr else 'No GMR given: 0.809 of the radius used (aluminium conductor with steel core).')
    return result.done(circuits=rows, z_phase=[[[float(v.real) * 1000, float(v.imag) * 1000] for v in row] for row in z_phase])
