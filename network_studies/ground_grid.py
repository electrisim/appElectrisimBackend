"""Grounding grid of a substation: touch and step voltage by the formulas of IEEE 80 and by a field calculation.

The field calculation cuts the grid into short pieces of conductor. Each piece leaks a current into a
soil of one or two layers; mirror images stand for the surface and the layer boundary. All pieces have
the same potential, which gives the currents, the resistance and the voltage at every point of the surface.
"""
from __future__ import annotations

import math

import numpy as np

from .common import Result, StudyError, fmt, plural

# resistance temperature coefficient (1/K), resistivity (uohm cm), K0 (degC), highest temperature, heat capacity (J/cm3 K)
MATERIAL = {'copper': (0.00381, 1.78, 242, 1084, 3.42), 'copper_steel': (0.00378, 4.40, 245, 1084, 3.85), 'steel': (0.0032, 20.1, 293, 419, 3.93), 'bolted': (0.00381, 1.78, 242, 250, 3.42)}


class Grid:
    def __init__(self, lx, ly, nx, ny, depth, diameter, rods, rod_length, rod_diameter):
        """``nx`` conductors run along x (spread over ``ly``), ``ny`` along y."""
        self.lx, self.ly, self.nx, self.ny, self.h, self.d = lx, ly, nx, ny, depth, diameter
        self.rods, self.rod_length, self.rod_diameter = rods, rod_length, rod_diameter

    @property
    def conductor(self):
        return self.nx * self.lx + self.ny * self.ly

    def rod_places(self):
        """Corners first, then the rest of the edge evenly, then the crossings inside."""
        xs, ys = np.linspace(0, self.lx, self.ny), np.linspace(0, self.ly, self.nx)
        corners = [(0, 0), (self.lx, self.ly), (self.lx, 0), (0, self.ly)]
        edge = [(x, y) for x in xs for y in ys if (x in (0, self.lx) or y in (0, self.ly)) and (x, y) not in corners]
        edge.sort(key=lambda p: math.atan2(p[1] - self.ly / 2, p[0] - self.lx / 2))
        inner = [(x, y) for x in xs for y in ys if 0 < x < self.lx and 0 < y < self.ly]
        count = self.rods - 4
        if count <= 0:
            return corners[:self.rods]
        if count <= len(edge):
            return corners + [edge[int(k * len(edge) / count)] for k in range(count)]
        return corners + edge + inner[:count - len(edge)]

    def pieces(self, most=420):
        """End points (n, 2, 3), z down, and the radius of every piece."""
        size = max(self.conductor + self.rods * self.rod_length, 1) / most
        size = max(size, min(self.lx, self.ly) / 40)
        ends, radius = [], []

        def cut(a, b, r):
            a, b = np.array(a, float), np.array(b, float)
            count = max(1, int(math.ceil(np.linalg.norm(b - a) / size)))
            for k in range(count):
                ends.append((a + (b - a) * k / count, a + (b - a) * (k + 1) / count))
                radius.append(r)
        xs, ys = np.linspace(0, self.lx, self.ny), np.linspace(0, self.ly, self.nx)
        for y in ys:
            for x0, x1 in zip(xs[:-1], xs[1:]):
                cut((x0, y, self.h), (x1, y, self.h), self.d / 2)
        for x in xs:
            for y0, y1 in zip(ys[:-1], ys[1:]):
                cut((x, y0, self.h), (x, y1, self.h), self.d / 2)
        for x, y in self.rod_places():
            cut((x, y, self.h), (x, y, self.h + self.rod_length), self.rod_diameter / 2)
        return np.array(ends), np.array(radius)


def _line_integral(points, a, b, floor):
    """Integral of 1/r along the pieces a-b seen from the points: (points, pieces)."""
    length = np.linalg.norm(b - a, axis=1)
    r1 = np.sqrt(((points[:, None, :] - a[None]) ** 2).sum(2) + floor ** 2)
    r2 = np.sqrt(((points[:, None, :] - b[None]) ** 2).sum(2) + floor ** 2)
    s = r1 + r2
    return np.log((s + length) / np.maximum(s - length, 1e-12))


def potential(points, ends, floor, rho1, rho2, layer):
    """Voltage at the points per ampere leaving each piece, for a soil of two layers (``layer`` = 0: one)."""
    a, b = ends[:, 0], ends[:, 1]
    length = np.linalg.norm(b - a, axis=1)

    def seen(sign, shift):
        flip = np.array([1.0, 1.0, sign])
        move = np.array([0.0, 0.0, shift])
        return _line_integral(points, a * flip + move, b * flip + move, floor)
    if not layer or abs(rho1 - rho2) < 1e-9 * rho1:
        return rho1 / (4 * math.pi) * (seen(1, 0) + seen(-1, 0)) / length
    k = (rho2 - rho1) / (rho2 + rho1)
    deep = ((a[:, 2] + b[:, 2]) / 2 > layer)[None, :]                       # pieces in the lower layer
    low = (points[:, 2] > layer)[:, None]                                       # points in the lower layer
    count = min(400, int(math.ceil(math.log(1e-3) / math.log(max(abs(k), 1e-3)))) + 1)
    upper = seen(1, 0) + seen(-1, 0)
    across_down, across_up, below = np.zeros_like(upper), np.zeros_like(upper), np.zeros_like(upper)
    any_deep = bool(deep.any()) or bool(low.any())
    for n in range(count):
        s, w = 2 * n * layer, k ** n
        if n:
            upper = upper + w * (seen(1, -s) + seen(-1, -s) + seen(1, s) + seen(-1, s))
        if any_deep:
            first, second = seen(1, -s), seen(-1, -s)
            across_down += w * (first + second)
            across_up += w * (seen(1, s) + second)
            below += w * second
    if not any_deep:
        return rho1 / (4 * math.pi) * upper / length
    both = 2 * rho1 * rho2 / (rho1 + rho2)
    lower = rho2 * (seen(1, 0) - k * seen(-1, 2 * layer) + (1 - k * k) * below)
    out = np.where(low, np.where(deep, lower, both * across_down), np.where(deep, both * across_up, rho1 * upper))
    return out / (4 * math.pi) / length


def solve(grid, rho1, rho2=None, layer=0.0, most=420):
    """(resistance, pieces, share of the current of every piece)."""
    ends, radius = grid.pieces(most)
    middle = ends.mean(1)
    p = potential(middle, ends, radius[None, :] * np.eye(len(ends)), rho1, rho2 if rho2 else rho1, layer)
    p = (p + p.T) / 2
    current = np.linalg.solve(p, np.ones(len(ends)))
    total = current.sum()
    return 1 / total, ends, current / total


def ieee80(grid, rho, current):
    """Resistance, mesh and step voltage by the simplified equations of IEEE 80 for a rectangular grid."""
    area, lc, lp = grid.lx * grid.ly, grid.conductor, 2 * (grid.lx + grid.ly)
    lr = grid.rods * grid.rod_length
    total, h = lc + lr, grid.h
    resistance = rho * (1 / total + 1 / math.sqrt(20 * area) * (1 + 1 / (1 + h * math.sqrt(20 / area))))
    n = 2 * lc / lp * math.sqrt(lp / (4 * math.sqrt(area)))
    spacing = (grid.ly / max(grid.nx - 1, 1) + grid.lx / max(grid.ny - 1, 1)) / 2
    d = grid.d
    k_ii = 1.0 if grid.rods >= 4 else 1 / (2 * n) ** (2 / n)
    k_h = math.sqrt(1 + h)
    k_m = 1 / (2 * math.pi) * (math.log(spacing ** 2 / (16 * h * d) + (spacing + 2 * h) ** 2 / (8 * spacing * d) - h / (4 * d)) + k_ii / k_h * math.log(8 / (math.pi * (2 * n - 1))))
    k_i = 0.644 + 0.148 * n
    k_s = 1 / math.pi * (1 / (2 * h) + 1 / (spacing + h) + 1 / spacing * (1 - 0.5 ** (n - 2)))
    effective = lc + (1.55 + 1.22 * grid.rod_length / math.hypot(grid.lx, grid.ly)) * lr if grid.rods >= 4 else total
    return {'r': resistance, 'mesh': rho * k_m * k_i * current / effective, 'step': rho * k_s * k_i * current / (0.75 * lc + 0.85 * lr), 'n': n, 'km': k_m, 'ks': k_s, 'ki': k_i}


def tolerable(rho, rho_s, thickness, seconds, weight):
    factor = {50: 0.116, 70: 0.157}[weight] / math.sqrt(seconds)
    cs = 1 - 0.09 * (1 - rho / rho_s) / (2 * thickness + 0.09) if thickness > 0 else 1.0
    base = rho_s if thickness > 0 else rho
    return (1000 + 1.5 * cs * base) * factor, (1000 + 6 * cs * base) * factor, cs


def surface(grid, ends, share, gpr, resistance, rho1, rho2, layer, margin, size=46):
    """Voltage of the soil surface on a raster: (x, y, volts)."""
    x = np.linspace(-margin, grid.lx + margin, size)
    y = np.linspace(-margin, grid.ly + margin, max(8, int(round(size * (grid.ly + 2 * margin) / (grid.lx + 2 * margin)))))[:80]
    points = np.array([(a, b, 0.0) for b in y for a in x])
    v = potential(points, ends, 0.0, rho1, rho2 if rho2 else rho1, layer) @ share * gpr / resistance
    return x, y, v.reshape(len(y), len(x))


def run(ctx):
    rho1 = ctx.num('rho', 100.0, 0.1)
    rho2, layer = ctx.num('rho2', None, 0.1), ctx.num('layer_m', 0.0, 0)
    if not rho2 or not layer:
        rho2, layer = None, 0.0
    lx, ly = ctx.num('length_m', 60.0, 1, 2000), ctx.num('width_m', 40.0, 1, 2000)
    depth, diameter = ctx.num('depth_m', 0.6, 0.1, 5), ctx.num('diameter_mm', 12.0, 1) / 1000
    rods, rod_length = int(ctx.num('rods', 8, 0, 400)), ctx.num('rod_length_m', 3.0, 0.3, 60)
    rod_diameter = ctx.num('rod_diameter_mm', 16.0, 1) / 1000
    seconds, weight = ctx.num('fault_s', 0.5, 0.02, 10), int(ctx.num('weight', 50))
    weight = 70 if weight >= 60 else 50
    rho_s, thickness = ctx.num('surface_rho', 2500.0, 1), ctx.num('surface_m', 0.1, 0, 1)
    fault = ctx.num('fault_ka', 5.0, 0.001) * 1000
    x_r, f = ctx.num('x_r', 10.0, 0), ctx.num('frequency', 50.0)
    t_a = x_r / (2 * math.pi * f)
    decrement = math.sqrt(1 + t_a / seconds * (1 - math.exp(-2 * seconds / t_a))) if t_a > 0 else 1.0
    current = fault * ctx.num('split_percent', 60.0, 1, 100) / 100 * decrement
    material = MATERIAL.get(ctx.text('material', 'copper'), MATERIAL['copper'])
    alpha, resistivity, k0, hot, heat = material
    need = fault * decrement / 1000 * math.sqrt(seconds) / math.sqrt(heat * 1e-4 / (alpha * resistivity) * math.log((k0 + hot) / (k0 + 40)))
    touch_ok, step_ok, cs = tolerable(rho1, rho_s, thickness, seconds, weight)
    average = rho1 if not layer else 1 / (min(layer / (math.sqrt(lx * ly) / 2), 1) / rho1 + max(0, 1 - layer / (math.sqrt(lx * ly) / 2)) / rho2)

    def make(nx, ny, count):
        return Grid(lx, ly, nx, ny, depth, diameter, count, rod_length, rod_diameter)
    note = ''
    if ctx.text('task', 'check') == 'design':
        best = None
        cost_m, cost_rod = ctx.num('cost_m', 30.0, 0), ctx.num('cost_rod', 150.0, 0)
        for mesh in np.arange(20.0, 2.4, -0.5):
            nx, ny = max(2, int(math.ceil(ly / mesh)) + 1), max(2, int(math.ceil(lx / mesh)) + 1)
            edge = 2 * (nx + ny) - 4
            for count in sorted({0, 4, edge // 2, edge}):
                grid = make(nx, ny, count)
                sums = ieee80(grid, average, current)
                safe = sums['r'] * current <= touch_ok or (sums['mesh'] <= touch_ok and sums['step'] <= step_ok)
                cost = grid.conductor * cost_m + count * (cost_rod + rod_length * cost_m)
                if safe and (best is None or cost < best[0]):
                    best = (cost, grid)
        if best is None:
            raise StudyError('No grid with a mesh of 2.5 m or more keeps the touch voltage. Enlarge the area, lower the earth current, add a better surface layer or longer rods.')
        grid = best[1]
        # the field calculation has the last word
        for _ in range(6):
            r, ends, share = solve(grid, rho1, rho2, layer, 260)
            x, y, v = surface(grid, ends, share, r * current, r, rho1, rho2, layer, 0.0, 30)
            if r * current - v.min() <= touch_ok or grid.nx > 60:
                break
            grid = make(grid.nx + 1, grid.ny + max(1, int(round(lx / ly))), max(grid.rods, 4))
        note = f'Cheapest grid that keeps the limits at {ctx.num("cost_m", 30.0, 0):g} per metre and {ctx.num("cost_rod", 150.0, 0):g} per rod.'
    else:
        grid = make(int(ctx.num('conductors_x', 6, 2, 100)), int(ctx.num('conductors_y', 8, 2, 100)), rods)
    sums = ieee80(grid, average, current)
    r, ends, share = solve(grid, rho1, rho2, layer)
    gpr = r * current
    margin = min(5.0, 0.25 * min(lx, ly))
    x, y, v = surface(grid, ends, share, gpr, r, rho1, rho2, layer, margin)
    inside = v[np.ix_((y >= -1e-9) & (y <= ly + 1e-9), (x >= -1e-9) & (x <= lx + 1e-9))]
    # one metre beyond the fence a person can still touch the grid
    reach = v[np.ix_((y >= -1.0001) & (y <= ly + 1.0001), (x >= -1.0001) & (x <= lx + 1.0001))]
    touch = gpr - float((reach if ctx.flag('touch_outside', False) else inside).min())
    corner = np.linspace(-margin, max(4.0, lx / 6), 160)
    diagonal = np.array([(c, c * ly / lx if c > 0 else c, 0.0) for c in corner])
    along = potential(diagonal, ends, 0.0, rho1, rho2 if rho2 else rho1, layer) @ share * current
    travelled = np.r_[0, np.cumsum(np.linalg.norm(np.diff(diagonal, axis=0), axis=1))]
    ahead = np.interp(travelled + 1.0, travelled, along, right=np.nan)
    step = float(np.nanmax(np.abs(ahead - along)))
    safe = gpr <= touch_ok or (touch <= touch_ok and step <= step_ok)
    result = Result('Grounding Grid')
    if gpr <= touch_ok:
        result.verdict('good', f'The grid is safe: its whole voltage rise of {fmt(gpr, 0)} V is below the tolerable touch voltage.')
    elif safe:
        result.verdict('good', f'The grid is safe: highest touch voltage {fmt(touch, 0)} V of {fmt(touch_ok, 0)} V allowed.', f'Highest step voltage {fmt(step, 0)} V of {fmt(step_ok, 0)} V.')
    else:
        what = [t for bad, t in ((touch > touch_ok, f'touch voltage {fmt(touch, 0)} V, {fmt(touch_ok, 0)} V allowed'), (step > step_ok, f'step voltage {fmt(step, 0)} V, {fmt(step_ok, 0)} V allowed')) if bad]
        result.verdict('bad', 'The grid is not safe: ' + ' and '.join(what) + '.', 'Smaller meshes, more rods at the edge, a thicker surface layer or faster clearing help. "Find the cheapest grid" does this for you.')
    result.tile(f'{fmt(r, 3)} Ω', 'resistance to earth')
    result.tile(f'{fmt(gpr, 0)} V', 'voltage rise of the grid')
    result.tile(f'{fmt(current, 0)} A', 'current into the earth')
    result.tile(f'{plural(grid.nx, "conductor")} × {grid.ny}, {plural(grid.rods, "rod")}', 'grid')
    result.data['charts'].append({'title': 'Touch voltage at the surface', 'type': 'heatmap', 'x_label': 'm', 'y_label': 'm', 'unit': 'V', 'x': x.tolist(), 'y': y.tolist(), 'z': (gpr - v).tolist(), 'limit': touch_ok, 'series': [], 'limits': [], 'equal': True,
                                  'lines': [[[float(e[0][0]), float(e[0][1])], [float(e[1][0]), float(e[1][1])]] for e in ends if e[0][2] == e[1][2]], 'points': [[float(a), float(b)] for a, b in grid.rod_places()],
                                  'note': f'Voltage between the grid and the soil where a person stands. Dark is high; the line is the limit of {fmt(touch_ok, 0)} V.'})
    result.chart('Voltage along the diagonal from outside a corner', [{'name': 'soil surface', 'x': (travelled - travelled[np.argmin(np.abs(corner))]).tolist(), 'y': along.tolist()}, {'name': 'grid', 'x': [float(travelled[0] - travelled[np.argmin(np.abs(corner))]), float(travelled[-1] - travelled[np.argmin(np.abs(corner))])], 'y': [gpr, gpr], 'bold': True}], 'Distance from the corner (m)', 'V')
    ok_text = lambda good: 'yes' if good else 'no'      # noqa: E731
    result.table('Field calculation and formulas side by side', [('what', 'Quantity'), ('unit', 'Unit'), ('field', 'Field calculation', 3), ('formula', 'IEEE 80 formulas', 3), ('limit', 'Allowed', 0), ('ok', 'Kept')], [
        {'what': 'Resistance to earth', 'unit': 'Ω', 'field': r, 'formula': sums['r'], 'limit': None, 'ok': ''}, {'what': 'Voltage rise', 'unit': 'V', 'field': gpr, 'formula': sums['r'] * current, 'limit': None, 'ok': ''},
        {'what': 'Touch voltage', 'unit': 'V', 'field': touch, 'formula': sums['mesh'], 'limit': touch_ok, 'ok': ok_text(touch <= touch_ok), '_tone': '' if touch <= touch_ok else 'bad'}, {'what': 'Step voltage', 'unit': 'V', 'field': step, 'formula': sums['step'], 'limit': step_ok, 'ok': ok_text(step <= step_ok), '_tone': '' if step <= step_ok else 'bad'}])
    wire = math.pi * (diameter * 1000) ** 2 / 4
    result.table('Conductor and material', [('what', 'Quantity'), ('value', 'Value', 1), ('unit', 'Unit')], [{'what': 'Cross-section needed for the fault current', 'value': need, 'unit': 'mm²', '_tone': 'bad' if wire < need else ''}, {'what': 'Cross-section of the conductor', 'value': wire, 'unit': 'mm²'},
                 {'what': 'Conductor length', 'value': grid.conductor, 'unit': 'm'}, {'what': 'Length of all rods', 'value': grid.rods * rod_length, 'unit': 'm'}, {'what': 'Mesh', 'value': (lx / (grid.ny - 1) + ly / (grid.nx - 1)) / 2, 'unit': 'm'}, {'what': 'Decrement factor for the DC part', 'value': decrement, 'unit': ''}, {'what': 'Surface layer factor Cs', 'value': cs, 'unit': ''}])
    if wire < need:
        result.data['verdict']['detail'] += f' The conductor is too thin for the fault current: {fmt(need, 0)} mm² are needed.'
        result.data['verdict']['tone'] = 'bad'
    result.note(note, 'The verdict uses the field calculation. The formulas of IEEE 80 hold for even, rectangular grids in uniform soil' + (f'; they use {fmt(average, 0)} Ωm here' if layer else '') + '.', f'Tolerable voltages for a person of {weight} kg and {seconds:g} s, with the surface layer dry or wet as entered.',
                'Take the earth-fault current (3·I0) from a single-phase short circuit. The share into the earth depends on the earth wires and cable screens; 60 % is only a common assumption.')
    return result.done(resistance=r, touch=touch, step=step, tolerable=[touch_ok, step_ok], formulas=sums, need_mm2=need, grid=[grid.nx, grid.ny, grid.rods])
