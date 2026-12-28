"""Harmonic filter design and the loading of transformers by harmonic currents."""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, number, text_rows


def _harmonics(ctx, needed=True):
    out = {}
    for row in text_rows(ctx.params.get('harmonics'), ('order', 'percent')):
        h, value = number(row['order']), number(row['percent'])
        if h is None or value is None:
            if out:
                raise StudyError(f"Harmonic '{row['_line']}': write the order and the current.")
            continue
        out[h] = abs(value)
    if needed and not out:
        raise StudyError('Enter the harmonic currents, one per line: order; current.')
    return out


def filter_impedance(kind, r, l, c, rp, w):
    if kind == 'high_pass':
        return 1 / (1j * w * c) + 1 / (1 / rp + 1 / (r + 1j * w * l))
    return r + 1j * w * l + 1 / (1j * w * c)


def double_tuned(q, u, w, n1, n2, quality):
    """Series and parallel circuit with the impedance of two single-tuned filters that share the reactive power."""
    parts = []
    for n in (n1, n2):
        xc = u ** 2 / (q / 2) * n ** 2 / (n ** 2 - 1)
        parts.append((1 / (w * xc), xc / n ** 2 / w))
    (ca, la), (cb, lb) = parts
    c1, l1 = ca + cb, la * lb / (la + lb)
    wa, wb = n1 * w, n2 * w
    # poles and zeros: the parallel circuit resonates where the two filters cancel each other
    w_p = math.sqrt((ca + cb) / (ca * cb * (la + lb)))
    # the product of the zeros fixes L2 C2, the remaining degree of freedom follows from their sum
    ls, cs, wp2 = l1, c1, w_p ** 2
    c2 = 1 / (ls * (wa ** 2 + wb ** 2 - 1 / (ls * cs) - wp2))
    return {'c1': cs, 'l1': ls, 'c2': c2, 'l2': 1 / (wp2 * c2), 'r1': 0.5 * (n1 + n2) * w * ls / quality}


def double_impedance(p, w):
    return p['r1'] + 1j * w * p['l1'] + 1 / (1j * w * p['c1']) + 1 / (1j * w * p['c2'] + 1 / (1j * w * p['l2']))


def double_design(ctx):
    f, u, q, sk = ctx.num('frequency', 50.0), ctx.num('voltage_kv', 20.0, 0.1), ctx.num('q_mvar', 2.0, 1e-4), ctx.num('sk_mva', 250.0, 0.01)
    n1, n2 = sorted((ctx.num('tuning_order', 4.85, 1.2, 60), ctx.num('second_order', 6.8, 1.2, 60)))
    if n2 - n1 < 0.2:
        raise StudyError('The two tuning orders must differ.')
    amps, rx, w = _harmonics(ctx), ctx.num('grid_rx', 0.1, 0, 10), 2 * math.pi * f
    p = double_tuned(q, u, w, n1, n2, ctx.num('quality', 50.0, 0.5, 500))
    xk = u ** 2 / sk / math.hypot(1, rx)

    def grid(h):
        return complex(rx * xk * math.sqrt(h), h * xk)
    rows, before, after = [], 0.0, 0.0
    for h, i in sorted(amps.items()):
        zf, zg = double_impedance(p, h * w), grid(h)
        v0, v1 = (math.sqrt(3) * i * abs(z) / u / 10 for z in (zg, zf * zg / (zf + zg)))
        before, after = math.hypot(before, v0), math.hypot(after, v1)
        rows.append({'h': h, 'i': i, 'filter': i * abs(zg / (zf + zg)), 'v0': v0, 'v1': v1, '_tone': 'bad' if v1 > 1.02 * v0 else None})
    orders = np.arange(1, 50.01, 0.05)
    result = Result('Harmonic Filter Design: Double-Tuned')
    result.verdict('bad' if after > before else 'good', f'The filter changes the voltage distortion from {fmt(before, 2)} to {fmt(after, 2)} %.')
    for value, label in ((f"{fmt(1e6 * p['c1'], 3)} µF / {fmt(1000 * p['l1'], 3)} mH", 'series part C1 / L1'), (f"{fmt(1e6 * p['c2'], 3)} µF / {fmt(1000 * p['l2'], 4)} mH", 'parallel part C2 / L2'), (f"{fmt(p['r1'], 3)} ohm", 'series resistance')):
        result.tile(value, label)
    result.chart('Impedance seen by the harmonic source', [{'name': 'Grid alone', 'x': orders.tolist(), 'y': [abs(grid(h)) for h in orders]}, {'name': 'Grid and filter', 'x': orders.tolist(), 'y': [abs(double_impedance(p, h * w) * grid(h) / (double_impedance(p, h * w) + grid(h))) for h in orders]}], 'Harmonic order', 'ohm')
    result.table('Harmonics', [('h', 'Order', 1), ('i', 'Source (A)', 2), ('filter', 'Into the filter (A)', 2), ('v0', 'Voltage without filter (%)', 3), ('v1', 'Voltage with filter (%)', 3)], rows)
    result.note(f'Tuned to orders {n1:g} and {n2:g}. Only the series part sees the full voltage: the parallel part needs less insulation than a second filter would.', 'Use Harmonic Analysis for the real network impedance.')
    return result.done(filter=p, thd=[before, after], reactive=u ** 2 / abs(double_impedance({**p, 'r1': 0}, w)))


def filter_design(ctx):
    if ctx.text('filter', 'single') == 'double':
        return double_design(ctx)
    f, u = ctx.num('frequency', 50.0), ctx.num('voltage_kv', 20.0, 0.1)
    q, sk = ctx.num('q_mvar', 2.0, 1e-4), ctx.num('sk_mva', 250.0, 0.01)
    n, quality = ctx.num('tuning_order', 4.85, 1.2, 60), ctx.num('quality', 50.0, 0.5, 500)
    kind = 'high_pass' if ctx.text('filter', 'single') == 'high_pass' else 'single'
    rx = ctx.num('grid_rx', 0.1, 0, 10)
    amps = _harmonics(ctx)
    w = 2 * math.pi * f
    # reactive power at the fundamental: U^2 / (Xc - Xl) with Xl = Xc / n^2
    xc = u ** 2 / q * n ** 2 / (n ** 2 - 1)
    xl = xc / n ** 2
    c, l, xn = 1 / (w * xc), xl / w, math.sqrt(xl * xc)
    r = xn / quality if kind == 'single' else xl / 100
    rp = quality * xn if kind == 'high_pass' else math.inf

    def z_filter(h):
        return filter_impedance(kind, r, l, c, rp, h * w)
    zk = u ** 2 / sk
    xk = zk / math.hypot(1, rx)

    def z_grid(h):
        return complex(rx * xk * math.sqrt(h), h * xk)
    rows, u_cap, i_total, loss = [], [], [], 0.0
    i1 = q / (math.sqrt(3) * u) * 1000
    u_cap.append(i1 * xc)
    i_total.append(i1)
    before, after = 0.0, 0.0
    for h, i in sorted(amps.items()):
        zf, zg = z_filter(h), z_grid(h)
        into = i * abs(zg / (zf + zg))
        v0, v1 = math.sqrt(3) * i * abs(zg) / u / 10, math.sqrt(3) * i * abs(zf * zg / (zf + zg)) / u / 10
        before, after = math.hypot(before, v0), math.hypot(after, v1)
        rows.append({'h': h, 'i': i, 'filter': into, 'grid': i * abs(zf / (zf + zg)), 'v0': v0, 'v1': v1, '_tone': 'bad' if v1 > v0 * 1.02 else None})
        u_cap.append(into * xc / h)
        i_total.append(into)
        loss += 3 * into ** 2 * zf.real / 1e6
    loss += 3 * i1 ** 2 * z_filter(1).real / 1e6
    orders = np.arange(1, 50.01, 0.05)
    grid = np.array([abs(z_grid(h)) for h in orders])
    both = np.array([abs(z_filter(h) * z_grid(h) / (z_filter(h) + z_grid(h))) for h in orders])
    peak = int(np.argmax(both[: int((n - 1) / 0.05)])) if n > 1.5 else 0
    result = Result('Harmonic Filter Design')
    u_rated = math.sqrt(3) * sum(u_cap) / 1000
    worse = [r_['h'] for r_ in rows if r_['_tone']]
    result.verdict('bad' if worse else 'good', f'The filter lowers the voltage distortion from {fmt(before, 2)} to {fmt(after, 2)} %.' if after < before else f'The filter raises the voltage distortion from {fmt(before, 2)} to {fmt(after, 2)} %.',
                   (f"It amplifies order {', '.join(f'{h:g}' for h in worse)}: move the tuning or add a stage. " if worse else '') + f'Parallel resonance with the grid at order {fmt(float(orders[peak]), 2)}.')
    for value, label in ((f'{fmt(1e6 * c, 3)} µF', 'capacitance per phase (star)'), (f'{fmt(1000 * l, 3)} mH', 'inductance per phase'), (f'{fmt(rp if kind == "high_pass" else r, 3)} ohm', 'parallel resistor' if kind == 'high_pass' else 'series resistance'),
                         (f'{fmt(u_rated, 2)} kV', 'capacitor voltage needed (sum of all orders)'), (f'{fmt(math.sqrt(sum(i ** 2 for i in i_total)), 1)} A', 'RMS current'), (f'{fmt(1000 * loss, 2)} kW', 'losses')):
        result.tile(value, label)
    result.chart('Impedance seen by the harmonic source', [{'name': 'Grid alone', 'x': orders.tolist(), 'y': grid.tolist()}, {'name': 'Grid and filter', 'x': orders.tolist(), 'y': both.tolist()}], 'Harmonic order', 'ohm')
    result.table('Harmonics', [('h', 'Order', 1), ('i', 'Source (A)', 2), ('filter', 'Into the filter (A)', 2), ('grid', 'Into the grid (A)', 2), ('v0', 'Voltage without filter (%)', 3), ('v1', 'Voltage with filter (%)', 3)], rows)
    result.note(f'{"Damped high-pass" if kind == "high_pass" else "Single-tuned"} filter tuned to order {n:g}, quality factor {quality:g}. Grid: {sk:g} MVA, resistance rising with the square root of the order.',
                'Capacitor tolerance, temperature and frequency deviation detune the filter: check it at 0.95 and 1.05 of the tuning order.', 'Use Harmonic Analysis for the real network impedance.')
    return result.done(c_uf=1e6 * c, l_mh=1000 * l, r_ohm=r, thd=[before, after])


def transformer_loading(ctx):
    """Harmonic loss factor (IEEE C57.110), K-factor (UL 1562) and factor K (EN 50541-2 form)."""
    shares = _harmonics(ctx)
    pec = ctx.num('eddy_percent', 8.0, 0, 50) / 100         # rated winding eddy loss / rated I2R loss
    exponent = ctx.num('exponent', 1.7, 1, 2)
    e = ctx.num('eddy_share', 0.1, 0, 0.5)
    sn = ctx.num('s_kva', 1000.0, 0.1)
    currents = {1.0: 100.0, **{h: v for h, v in shares.items() if h != 1}}
    if 1.0 in shares:
        currents[1.0] = shares[1.0]
    total = sum(i ** 2 for i in currents.values())
    fhl = sum((h * i) ** 2 for h, i in currents.items()) / total
    fstray = sum(h ** 0.8 * i ** 2 for h, i in currents.items()) / total
    imax = math.sqrt((1 + pec) / (1 + fhl * pec))
    k_us = fhl * total / currents[1.0] ** 2          # referred to the fundamental as the rated current
    ratio = currents[1.0] ** 2 / total
    k_eu = math.sqrt(1 + e / (1 + e) * ratio * sum(h ** exponent * (i / currents[1.0]) ** 2 for h, i in currents.items() if h > 1))
    thd = 100 * math.sqrt(total - currents[1.0] ** 2) / currents[1.0]
    standard = next((k for k in (1, 4, 9, 13, 20, 30, 40, 50) if k >= k_us), 50)
    result = Result('Transformer Loading by Harmonics')
    result.verdict('info', f'A standard transformer of {sn:g} kVA can carry {fmt(100 * imax, 1)} % of its rated current with these harmonics ({fmt(imax * sn, 0)} kVA).', f'K-factor {fmt(k_us, 2)}: choose a K-{standard} transformer, or a larger standard one.')
    for value, label in ((fmt(fhl, 3), 'harmonic loss factor FHL'), (fmt(k_us, 2), 'K-factor'), (fmt(k_eu, 3), 'factor K (European method)'), (f'{fmt(sn / k_eu, 0)} kVA', 'permissible load by the European method'), (f'{fmt(thd, 1)} %', 'current distortion')):
        result.tile(value, label)
    result.table('Contribution of each order', [('h', 'Order', 0), ('i', '% of the fundamental', 2), ('loss', 'Share of the eddy losses (%)', 2)],
                 [{'h': h, 'i': 100 * i / currents[1.0], 'loss': 100 * (h * i) ** 2 / sum((a * b) ** 2 for a, b in currents.items())} for h, i in sorted(currents.items())])
    result.note(f'Winding eddy losses {100 * pec:g} % of the I²R losses at rated current; European method with e = {e:g} and q = {exponent:g}. Take these values from the manufacturer.', f'Loss factor for other stray losses: {fmt(fstray, 3)}.')
    return result.done(fhl=fhl, k_factor=k_us, k_european=k_eu, imax_pu=imax)


def run(ctx):
    return transformer_loading(ctx) if ctx.params.get('study') == 'transformer_harmonics' else filter_design(ctx)
