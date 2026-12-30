# -*- coding: utf-8 -*-
"""Array cable layout of an offshore wind farm with OptiWindNet (DTU Wind), as a separate process.

array_cables_electrisim.py starts this file, writes one JSON request to its stdin and reads one JSON
message per line from its stdout:

    {"type": "progress", "message": "..."}
    {"type": "incumbent", "data": {...}}     best layout so far
    {"type": "result", "data": {...}}        final layout
    {"type": "error", "message": "..."}

It is a process of its own because OptiWindNet needs Python 3.11 or newer, because its solvers cannot
be interrupted from Python (the parent stops the process instead), and because their memory is given
back when the process ends.

OptiWindNet: M. Souza de Alencar, T. Gocmen, N. A. Cutululis, "Flexible cable routing framework for
wind farm collection system optimization", European Journal of Operational Research 329 (2026)
1037-1051, https://doi.org/10.1016/j.ejor.2025.07.069. MIT licence.
"""
import functools
import itertools
import json
import math
import os
import sys
import time
import warnings

# ---- WGS84 transverse Mercator around the wind farm --------------------------------------------
# The solver works in metres. A transverse Mercator projection centred on the farm (scale 1 on its
# central meridian) keeps lengths within 0.01 % of the geodesic ones 90 km from the meridian.

_A = 6378137.0
_F = 1 / 298.257223563
_N = _F / (2 - _F)
_AHAT = _A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)
_ALPHA = (_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16,
          13 * _N ** 2 / 48 - 3 * _N ** 3 / 5,
          61 * _N ** 3 / 240)
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96,
         _N ** 2 / 48 + _N ** 3 / 15,
         17 * _N ** 3 / 480)
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3,
          7 * _N ** 2 / 3 - 8 * _N ** 3 / 5,
          56 * _N ** 3 / 15)
_E = 2 * math.sqrt(_N) / (1 + _N)


class LocalProjection:
    """Transverse Mercator (Krueger series) with its central meridian through the farm."""

    def __init__(self, lat0, lng0):
        self.lng0 = lng0
        self.y0 = 0.0
        self.y0 = self.forward(lat0, lng0)[1]

    def forward(self, lat, lng):
        phi = math.radians(lat)
        lam = math.radians((lng - self.lng0 + 180.0) % 360.0 - 180.0)
        t = math.sinh(math.atanh(math.sin(phi)) - _E * math.atanh(_E * math.sin(phi)))
        xi = math.atan2(t, math.cos(lam))
        eta = math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
        x = eta + sum(a * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, a in enumerate(_ALPHA, 1))
        y = xi + sum(a * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, a in enumerate(_ALPHA, 1))
        return _AHAT * x, _AHAT * y - self.y0

    def inverse(self, x, y):
        xi = (y + self.y0) / _AHAT
        eta = x / _AHAT
        xip = xi - sum(b * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, b in enumerate(_BETA, 1))
        etap = eta - sum(b * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, b in enumerate(_BETA, 1))
        chi = math.asin(math.sin(xip) / math.cosh(etap))
        phi = chi + sum(d * math.sin(2 * j * chi) for j, d in enumerate(_DELTA, 1))
        lng = self.lng0 + math.degrees(math.atan2(math.sinh(etap), math.cos(xip)))
        return math.degrees(phi), (lng + 180.0) % 360.0 - 180.0


class StudyError(Exception):
    """A problem of the input, worded for the user."""


class BarrierError(StudyError):
    """The array cables cannot all stay on their side of the export cables."""


# ---- the problem ---------------------------------------------------------------------------------

BORDER_MARGIN_M = 20.0          # turbines placed exactly on the edge of the area stay inside it
BARRIER_M = 15.0                # half the width of the strip along another cable that array cables do not cross
BARRIER_GAP_M = 40.0            # the strip leaves out the surroundings of a substation, and of a turbine it would touch
TOPOLOGIES = ('radial', 'branched', 'ringed')


def _names(items, limit=6):
    names = [str(i.get('name') or i['id']) for i in items]
    return ', '.join(names[:limit]) + (f' and {len(names) - limit} more' if len(names) > limit else '')


class Problem:
    """The request in metres and megawatts."""

    def __init__(self, req):
        import numpy as np
        import shapely as shp
        self.req = req
        self.turbines = req['turbines']
        self.substations = req['substations']
        self.T, self.R = len(self.turbines), len(self.substations)
        nodes = self.turbines + self.substations
        lngs = [n['lng'] for n in nodes]
        self.proj = LocalProjection(sum(n['lat'] for n in nodes) / len(nodes), sum(lngs) / len(lngs))
        fwd = self.proj.forward
        self.turbinesC = np.array([fwd(n['lat'], n['lng']) for n in self.turbines])
        self.substationsC = np.array([fwd(n['lat'], n['lng']) for n in self.substations])
        self.powers = [float(t['p_mw']) for t in self.turbines]
        self.uniform = max(self.powers) - min(self.powers) < 1e-9
        self.p_max = max(self.powers)
        self.topology = req['topology']
        self.ring_backup = self.topology == 'ringed' and bool(req.get('ring_backup'))
        self.mw_per_ka = math.sqrt(3) * req['voltage_kv'] * req['power_factor'] * req['rating_factor']
        self.cables = [dict(c, cap_mw=c['max_i_ka'] * self.mw_per_ka) for c in req['cables']]
        self.has_costs = all(c.get('cost_per_km') is not None for c in self.cables)
        self._check_positions(np, shp)
        self._make_area(np, shp)

    def _check_positions(self, np, shp):
        nodes = self.turbines + self.substations
        points = np.vstack((self.turbinesC, self.substationsC))
        tree = shp.STRtree(shp.points(points))
        close = tree.query(shp.points(points), predicate='dwithin', distance=20.0)
        for a, b in close.T:
            if a < b:
                raise StudyError(f'{_names([nodes[a]])} and {_names([nodes[b]])} are at the same place '
                                 '(less than 20 m apart). Move or delete one of them.')

    def _make_area(self, np, shp):
        """Border and holes of the area where cables may run, from the area and the exclusion zones."""
        req, fwd = self.req, self.proj.forward
        nodes = self.turbines + self.substations
        points = [shp.Point(p) for p in np.vstack((self.turbinesC, self.substationsC))]

        def polygon(coords, what):
            poly = shp.Polygon([fwd(*c) for c in coords])
            if not poly.is_valid or poly.area < 1.0:
                raise StudyError(f'{what} is not a simple polygon: its edges cross. Draw it again.')
            return poly

        zones = [polygon(z['coords'], f"Exclusion zone {z.get('name') or i + 1}")
                 for i, z in enumerate(req.get('exclusions') or [])]
        self.zones = shp.unary_union(zones) if zones else None
        self.lines = [shp.LineString([fwd(*c) for c in b['coords']]) for b in req.get('barriers') or []]
        stations = points[self.T:]
        every_line = shp.unary_union(self.lines) if self.lines else None
        # beside a turbine the strip only gets narrower: with a gap there a cable could slip through
        nodes_at = shp.unary_union([p.buffer(BARRIER_GAP_M) for p in stations] + [p.buffer(max(1.0, min(BARRIER_GAP_M, 0.8 * every_line.distance(p)))) for p in points[:self.T]]) if self.lines else None
        # what counts as a crossing: away from the substation, where all cables come together
        self.crossable = every_line.difference(shp.unary_union([p.buffer(1.5 * BARRIER_GAP_M) for p in stations] + [p.buffer(1.0) for p in points[:self.T]])) if self.lines else None
        strips = shp.unary_union([l.buffer(BARRIER_M, cap_style='flat', join_style='mitre') for l in self.lines]).difference(nodes_at) \
            if self.lines and not req.get('ignore_barriers') else None
        if self.zones is not None:
            inside = [n for n, p in zip(nodes, points) if self.zones.distance(p) < 1.0]
            if inside:
                raise StudyError(f'{_names(inside)} in an exclusion zone. Move the zone or the element.')
        areas = req.get('areas') or []
        self.keep_in_area = bool(areas)
        if areas:
            union = shp.unary_union([polygon(a['coords'], f"Area {a.get('name') or i + 1}")
                                     .buffer(BORDER_MARGIN_M, join_style='mitre')
                                     for i, a in enumerate(areas)])
            if union.geom_type != 'Polygon':
                raise StudyError('The wind farm areas do not touch, so no cable can run between them inside the '
                                 'areas. Turn off "Keep cables inside the wind farm area" or join the areas.')
            outside = [n for n, p in zip(nodes, points) if not union.covers(p)]
            if outside:
                raise StudyError(f'{_names(outside)} outside the wind farm area. Move them inside, or turn off '
                                 '"Keep cables inside the wind farm area".')
            border = shp.Polygon(union.exterior)
            if union.interiors:
                holes = shp.unary_union([shp.Polygon(r) for r in union.interiors])
                self.zones = holes if self.zones is None else self.zones.union(holes)
        else:
            box = shp.unary_union(points + ([self.zones] if self.zones is not None else [])).envelope
            x0, y0, x1, y1 = box.bounds
            margin = max(3000.0, 0.2 * max(x1 - x0, y1 - y0))
            border = shp.box(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
        self.border = border
        free = border if self.zones is None else border.difference(self.zones)
        if strips is not None:
            free = free.difference(strips)
            if free.geom_type != 'Polygon':     # slivers between strips that run side by side
                free = max((p for p in free.geoms), key=lambda p: (sum(p.covers(pt) for pt in points), p.area))
                if not all(free.covers(pt) for pt in points):
                    raise BarrierError('The export cables cut the wind farm into separate parts.')
        if free.geom_type != 'Polygon':
            parts = [p for p in free.geoms if all(p.covers(pt) for pt in points)]
            if not parts:
                raise StudyError('The exclusion zones cut the wind farm into separate parts, so some turbines '
                                 'cannot be reached by a cable from a substation.')
            free = parts[0]
        self.free = free.simplify(0.5)
        ring = lambda r: np.array(r.coords)[:-1]
        self.borderC = ring(self.free.exterior)
        self.obstaclesC = [ring(r) for r in self.free.interiors]

    def string_sizes(self):
        """Turbines of the largest rating per string for each distinct largest cable, smallest first."""
        limit = self.req.get('max_turbines_per_string')
        sizes = {}
        for c in sorted(self.cables, key=lambda c: c['cap_mw']):
            n = int(math.floor(c['cap_mw'] / self.p_max + 1e-6))
            if limit:
                n = min(n, limit)
            if self.ring_backup:
                n //= 2         # both halves of the ring fit on either of its two feeders
            if n >= 1:
                sizes.setdefault(n, c)
        if not sizes:
            big = max(self.cables, key=lambda c: c['cap_mw'])
            need = self.p_max * (2 if self.ring_backup else 1)
            raise StudyError(f"The largest cable ({big['name']}) carries {big['cap_mw']:.1f} MW, less than the "
                             f"{need:g} MW of {'two turbines of a ring' if self.ring_backup else 'one turbine'}. "
                             'Select a larger cable or a higher voltage.')
        return sizes


# ---- reading a solution ----------------------------------------------------------------------------

def trace_sections(G, T):
    """Cable sections (turbine to turbine or substation) as node paths through detour and contour nodes."""
    fnT = G.graph.get('fnT')
    seen, sections = set(), []
    for u in [n for n in G if n < T]:
        for v in G[u]:
            path, prev, cur = [u, v], u, v
            while cur >= T:
                nxt = [w for w in G[cur] if w != prev]
                prev, cur = cur, nxt[0]
                path.append(cur)
            key = min(tuple(path), tuple(reversed(path)))
            if key in seen:
                continue
            seen.add(key)
            sections.append({
                'ends': (path[0], path[-1]),
                'vertices': [path[0]] + [int(fnT[n]) for n in path[1:-1]] + [path[-1]],
                'open': G.edges[path[0], path[1]].get('load') == 0,
            })
    return sections


def shift_detours(sections, VertexC, T, clearance, free, budget_s=3):
    """Move detour points off the turbine they pass, so that the drawn cable keeps a clearance from it.

    OptiWindNet runs a detour through the position of the turbine it passes, or the corner of the zone
    it goes around, and several detours may share such a point. The bend goes around the point, so the
    cable moves outwards, away from the inside of the bend, and several cables at one point are nested.
    On a regular grid whole chains of points are shared: there the order follows from where the cables
    part. What still conflicts after that is improved point after point, and a section that would cross
    another one or leave the free area even so keeps its original path.
    """
    import numpy as np
    import shapely as shp
    original = [[tuple(VertexC[v]) for v in s['vertices']] for s in sections]
    for s, xy in zip(sections, original):
        s['xy'] = xy
    if clearance <= 0:
        return 0
    order = {}
    for i, s in enumerate(sections):
        for k in range(1, len(s['vertices']) - 1):
            p = np.array(original[i][k])
            a, b = np.array(original[i][k - 1]) - p, np.array(original[i][k + 1]) - p
            if min(np.hypot(*a), np.hypot(*b)) < 1e-6:
                continue
            a, b = a / np.hypot(*a), b / np.hypot(*b)
            inner = a + b
            if np.hypot(*inner) < 1e-9:
                inner = np.array([-a[1], a[0]])
            order.setdefault(s['vertices'][k], []).append((i, k, -inner / np.hypot(*inner), float(np.dot(a, b))))
    if not order:
        return 0
    spacing = min(clearance, 50.0)      # between two cables around the same point

    def turn(p, q, r):
        """Signed angle by which a path p-q-r turns at q."""
        d1, d2 = np.subtract(q, p), np.subtract(r, q)
        return math.atan2(d1[0] * d2[1] - d1[1] * d2[0], float(np.dot(d1, d2)))

    def compare(m, n):
        """Below zero when item m runs inside item n at the point both go around."""
        a, ka = sections[m[0]]['vertices'], m[1]
        b, kb = sections[n[0]]['vertices'], n[1]
        a_ends, b_ends = {a[ka - 1], a[ka + 1]}, {b[kb - 1], b[kb + 1]}
        if a_ends != b_ends:
            return n[3] - m[3]                  # the sharper bend is inside
        same = 1 if a[ka + 1] == b[kb + 1] else -1
        for step in (1, -1):
            inner = turn(VertexC[a[ka - step]], VertexC[a[ka]], VertexC[a[ka + step]])
            ia, ib = ka + step, kb + step * same
            while True:
                a_on, b_on = 0 < ia < len(a) - 1, 0 < ib < len(b) - 1
                if not a_on or not b_on:
                    if a_on != b_on:
                        # the one that ends there lies on the inside of the other one's bend
                        path, at, way = (a, ia, step) if a_on else (b, ib, step * same)
                        ends_inside = inner * turn(*(VertexC[path[at + d]] for d in (-way, 0, way))) > 0
                        return 1 if a_on == ends_inside else -1
                    break
                na, nb = a[ia + step], b[ib + step * same]
                if na != nb:
                    before, here = VertexC[a[ia - step]], VertexC[a[ia]]
                    more = turn(before, here, VertexC[na]) - turn(before, here, VertexC[nb])
                    return -1 if more * inner > 0 else 1
                ia, ib = ia + step, ib + step * same
        return 0

    for items in order.values():
        items.sort(key=functools.cmp_to_key(compare))
    keep = {i for i, xy in enumerate(original) if not free.covers(shp.LineString(xy))}
    flipped = set()
    scale = {}

    def path(i):
        if i in keep:
            return original[i]
        xy = list(original[i])
        for v in {v for v in sections[i]['vertices'][1:-1] if v in order}:
            for place, (n, k, out, bend) in enumerate(order[v]):
                if n == i:
                    side = -1 if i in flipped and bend < -0.999 else 1
                    # cables that pass on the other side take no room here
                    rank = sum(1 for it in order[v][:place] if it[0] not in keep and float(np.dot(it[2], out)) > 0)
                    # the innermost cable stays on the corner of a zone, but not on a turbine
                    xy[k] = tuple(np.array(VertexC[v]) + side * out * scale.get(v, 1.0) *
                                  ((clearance if v < T else 0) + spacing * rank))
        return xy

    lines = np.array([shp.LineString(path(i)) for i in range(len(sections))], dtype=object)

    def conflicts(group):
        """Crossings of the sections in group, and how many of them leave the free area."""
        found = set()
        outside = 0
        for i in group:
            for n in np.flatnonzero(shp.intersects(lines, lines[i])):
                n = int(n)
                if n != i and (min(i, n), max(i, n)) not in found and _cross(
                        lines[i], sections[i], lines[n], sections[n], VertexC, T):
                    found.add((min(i, n), max(i, n)))
            if i not in keep and not free.covers(lines[i]):
                outside += 1
        return found, outside

    def attempt(group, change, undo):
        """Apply a change, and take it back unless the group has fewer conflicts then."""
        nonlocal before
        change()
        old = lines[group].copy()
        for i in group:
            lines[i] = shp.LineString(path(i))
        found, outside = conflicts(group)
        now = len(found) + outside
        if now < before:
            before = now
            return True
        undo()
        lines[group] = old
        return False

    t0 = time.time()
    everything = list(range(len(sections)))
    for _ in range(8):
        found, _ = conflicts(everything)
        bad = {i for pair in found for i in pair} | {
            i for i in everything if i not in keep and not free.covers(lines[i])}
        if not bad or time.time() - t0 > budget_s:
            break
        improved = False
        for v in [v for v, items in order.items() if any(it[0] in bad for it in items)]:
            items = order[v]
            group = sorted({it[0] for it in items})
            found, outside = conflicts(group)
            before = len(found) + outside
            trials = [items[:n] + [items[n + 1], items[n]] + items[n + 2:] for n in range(len(items) - 1)]
            for trial in trials:
                if before == 0 or time.time() - t0 > budget_s:
                    break
                current = order[v]
                improved |= attempt(group, lambda: order.update({v: list(trial)}), lambda: order.update({v: current}))
            # another cable runs close by: go around the point more tightly
            for factor in (0.5, 0.25, 0.1):
                if before == 0 or time.time() - t0 > budget_s:
                    break
                current = scale.get(v, 1.0)
                if factor < current:
                    improved |= attempt(group, lambda: scale.update({v: factor}), lambda: scale.update({v: current}))
        for i in sorted(bad):
            if len(sections[i]['vertices']) < 3 or i in keep:
                continue
            found, outside = conflicts([i])
            before = len(found) + outside
            if before and any(it[0] == i and it[3] < -0.999 for items in order.values() for it in items):
                improved |= attempt([i], lambda: flipped.symmetric_difference_update({i}),
                                    lambda: flipped.symmetric_difference_update({i}))
            if before and not improved:
                improved |= attempt([i], lambda: keep.add(i), lambda: keep.discard(i))
        if not improved:
            break
    for i in everything:
        sections[i]['xy'] = path(i)
    # turbines that a cable passes closer than the clearance
    return sum(1 for v, items in order.items() if v < T and (scale.get(v, 1.0) < 1 or any(it[0] in keep for it in items)))


def _cross(line, s, other_line, other, VertexC, T):
    """Whether two sections cross away from the turbines and substations where they may meet."""
    if not line.intersects(other_line):
        return False
    import shapely as shp
    shared = [shp.Point(VertexC[v]) for v in set(s['ends']) & set(other['ends'])]
    # an unshifted detour touches the turbine it passes, where other sections end
    shared += [shp.Point(VertexC[v]) for v in set(s['vertices']) & set(other['vertices']) if v < T]
    rest = line.intersection(other_line)
    for p in shared:
        rest = rest.difference(p.buffer(1.0))
    return not rest.is_empty


def _cable_types(cables, sections, most, has_costs):
    """The cable types that make the layout cheapest with at most `most` different ones; all of them without a limit."""
    import numpy as np
    everything = list(range(len(cables)))
    if not most or most >= len(cables):
        return everything
    price = lambda k: cables[k]['cost_per_km'] if has_costs else cables[k]['cap_mw']
    km = lambda s: float(np.hypot(*np.diff(np.asarray(s['xy'], float), axis=0).T).sum())
    needs = [(s['design'], km(s)) for s in sections]
    # the largest load needs a cable of its size, or the largest one there is
    top = min(max(n[0] for n in needs), max(c['cap_mw'] for c in cables))

    def total(some):
        if max(cables[k]['cap_mw'] for k in some) < top - 1e-6:
            return math.inf
        return sum(length * min((price(k) for k in some if cables[k]['cap_mw'] >= min(mw, top) - 1e-6), default=math.inf) for mw, length in needs)
    return list(min(itertools.combinations(everything, int(most)), key=total))


def evaluate(problem, G, label):
    """Electrical data, lengths, costs and checks of a routed OptiWindNet network."""
    import shapely as shp
    req, T, R = problem.req, problem.T, problem.R
    VertexC = G.graph['VertexC']
    sections = trace_sections(G, T)
    tight = shift_detours(sections, VertexC, T, req['detour_clearance_m'], problem.free)

    # ---- loads: from the far end towards the substation, with the rings open at their split
    adj = {}
    for i, s in enumerate(sections):
        if not s['open']:
            a, b = s['ends']
            adj.setdefault(a, []).append((b, i))
            adj.setdefault(b, []).append((a, i))
    parent, order, string_of, strings = {}, [], {}, []
    for r in range(-R, 0):
        for first, i in sorted(adj.get(r, []), key=lambda x: x[0]):
            if first < 0 or first in parent:
                continue
            sid = len(strings)
            strings.append({'root': r, 'turbines': [], 'sections': []})
            parent[first] = (r, i)
            stack = [first]
            while stack:
                u = stack.pop()
                order.append(u)
                string_of[u] = sid
                strings[sid]['turbines'].append(u)
                for v, j in adj[u]:
                    if v >= 0 and v not in parent:
                        parent[v] = (u, j)
                        stack.append(v)
    connected = len(parent) == T
    down_mw, down_n = {u: problem.powers[u] for u in order}, {u: 1 for u in order}
    for u in reversed(order):
        up, i = parent[u]
        sections[i].update(load=down_mw[u], n=down_n[u], frm=u, to=up, string=string_of[u])
        strings[string_of[u]]['sections'].append(i)
        if up >= 0:
            down_mw[up] += down_mw[u]
            down_n[up] += down_n[u]
    for s in sections:
        s['design'] = s.get('load', 0.0)

    # ---- rings: join the two halves, and the load of each section with the ring fed from one end
    for i, s in enumerate(sections):
        if not s['open']:
            continue
        a, b = s['ends']
        s.update(load=0.0, n=0, frm=a, to=b)
        if a < 0 or b < 0 or string_of[a] == string_of[b]:
            s['string'] = string_of[a if a >= 0 else b]
            continue
        keep, gone = string_of[a], string_of[b]
        s['string'] = keep
        first, second = [], []                      # both from the open point towards the substation
        for u, half in ((a, first), (b, second)):
            while u >= 0:
                half.append(u)
                u = parent[u][0]
        nodes = first[::-1] + second
        secs = [parent[u][1] for u in first[::-1]] + [i] + [parent[u][1] for u in second]
        total, run = sum(problem.powers[u] for u in nodes), 0.0
        for k, j in enumerate(secs):
            if problem.ring_backup:
                sections[j]['design'] = max(run, total - run)
            if k < len(nodes):
                run += problem.powers[nodes[k]]
        strings[keep]['ring'] = True
        strings[keep]['turbines'] = nodes
        strings[keep]['sections'] = secs
        strings[gone]['merged'] = True
        for u in nodes:
            string_of[u] = keep
        for j in secs:
            sections[j]['string'] = keep
    renumber = {}
    for sid, st in enumerate(strings):
        if not st.get('merged'):
            renumber[sid] = len(renumber) + 1

    # ---- cable of each section, length, losses
    cables = problem.cables
    allow, ends_km = 1 + req['length_allowance_pct'] / 100.0, 2 * req['extra_per_end_m'] / 1000.0
    name_of = lambda v: problem.turbines[v] if v >= 0 else problem.substations[R + v]
    inv = problem.proj.inverse
    use = _cable_types(cables, sections, req.get('max_cable_types'), problem.has_costs)
    out, over = [], 0
    for s in sections:
        fits = [k for k in use if cables[k]['cap_mw'] >= s['design'] - 1e-6]
        if not fits:
            over += 1
            fits = [max(use, key=lambda k: cables[k]['cap_mw'])]
        k = min(fits, key=(lambda k: (cables[k]['cost_per_km'], cables[k]['cap_mw'])) if problem.has_costs
                else (lambda k: (cables[k]['cap_mw'], cables[k]['r_ohm_per_km'])))
        c = cables[k]
        xy = s['xy'] if s['frm'] == s['ends'][0] else s['xy'][::-1]
        vertices = s['vertices'] if s['frm'] == s['ends'][0] else s['vertices'][::-1]
        plan_km = shp.LineString(xy).length / 1000.0
        length_km = plan_km * allow + ends_km
        amp_ka = s['load'] / (math.sqrt(3) * req['voltage_kv'] * req['power_factor'])
        end = lambda v: (lambda n: [n['lat'], n['lng']])(name_of(v))
        s.update(plan_km=plan_km, length_km=length_km, cable=k, line=shp.LineString(xy))
        out.append({
            'from': name_of(s['frm'])['id'], 'to': name_of(s['to'])['id'],
            'coords': [end(s['frm'])] + [[round(q, 7) for q in inv(*p)] for p in xy[1:-1]] + [end(s['to'])],
            'passes': [name_of(v)['id'] for v in vertices[1:-1] if v < T],
            'plan_km': round(plan_km, 4), 'length_km': round(length_km, 4),
            'turbines': s['n'], 'load_mw': round(s['load'], 4), 'design_mw': round(s['design'], 4),
            'current_ka': round(amp_ka, 5),
            'cable': k, 'loading_pct': round(100 * s['design'] / c['cap_mw'], 2),
            'loss_kw': round(3 * (amp_ka * 1000) ** 2 * c['r_ohm_per_km'] * length_km / 1000.0, 3),
            'cost': round(length_km * c['cost_per_km'], 4) if problem.has_costs else None,
            'string': renumber[s['string']], 'normally_open': bool(s['open']),
        })

    # ---- checks, independent of the solver
    crossings = 0
    tree = shp.STRtree([s['line'] for s in sections])
    for a, b in tree.query([s['line'] for s in sections], predicate='intersects').T:
        if a < b and _cross(sections[a]['line'], sections[a], sections[b]['line'], sections[b], VertexC, T):
            crossings += 1
    in_zone = 0
    if problem.zones is not None:
        core = problem.zones.buffer(-2.0)
        in_zone = sum(1 for s in sections if s['line'].intersects(core)) if not core.is_empty else 0
    left_area = 0
    if problem.keep_in_area:
        big = problem.border.buffer(2.0)
        left_area = sum(1 for s in sections if not big.covers(s['line']))

    over_barrier = 0 if problem.crossable is None or problem.crossable.is_empty else sum(1 for s in sections if s['line'].crosses(problem.crossable))

    farm_mw = sum(problem.powers)
    losses_mw = sum(s['loss_kw'] for s in out) / 1000.0
    totals_by_cable = []
    for k, c in enumerate(cables):
        used = [s for s in out if s['cable'] == k]
        if used:
            km = sum(s['length_km'] for s in used)
            totals_by_cable.append({'cable': k, 'name': c['name'], 'sections': len(used), 'length_km': round(km, 3),
                                    'cost': round(km * c['cost_per_km'], 3) if problem.has_costs else None})
    string_rows = []
    for sid, st in enumerate(strings):
        if st.get('merged'):
            continue
        secs = [out[j] for j in dict.fromkeys(st['sections'])]
        string_rows.append({
            'string': renumber[sid], 'substation': name_of(st['root'])['id'], 'ring': bool(st.get('ring')),
            'turbines': [name_of(u)['id'] for u in st['turbines']], 'n': len(st['turbines']),
            'mw': round(sum(problem.powers[u] for u in st['turbines']), 3),
            'length_km': round(sum(s['length_km'] for s in secs), 3),
            'max_loading_pct': max(s['loading_pct'] for s in secs),
        })
    station_rows = []
    for r in range(-R, 0):
        rows = [s for s in string_rows if s['substation'] == name_of(r)['id']]
        station_rows.append({'id': name_of(r)['id'], 'name': name_of(r).get('name'), 'strings': len(rows),
                             'feeders': sum(1 for s in sections if r in s['ends']),
                             'turbines': sum(s['n'] for s in rows), 'mw': round(sum(s['mw'] for s in rows), 3)})
    plan_km = sum(s['plan_km'] for s in out)
    return {
        'label': label,
        'sections': out, 'strings': string_rows, 'substations': station_rows, 'cable_totals': totals_by_cable,
        'totals': {
            'sections': len(out), 'strings': len(string_rows), 'turbines': T, 'farm_mw': round(farm_mw, 3),
            'max_string_turbines': max((s['n'] for s in string_rows), default=0),
            'plan_km': round(plan_km, 3), 'length_km': round(sum(s['length_km'] for s in out), 3),
            'cost': round(sum(s['cost'] for s in out), 3) if problem.has_costs else None,
            'losses_mw': round(losses_mw, 4), 'losses_pct': round(100 * losses_mw / farm_mw, 3) if farm_mw else None,
            'detoured_sections': sum(1 for s in out if s['passes']),
        },
        'checks': {'all_turbines_connected': connected, 'crossings': crossings, 'overloaded_sections': over,
                   'tight_detours': tight, 'barrier_crossings': over_barrier,
                   'sections_in_exclusion_zones': in_zone, 'sections_outside_area': left_area},
        '_solver_m': float(G.size(weight='length')),
    }


# ---- solving -----------------------------------------------------------------------------------------

def crossed(checks):
    """Crossings of array cables with each other and with export cables."""
    return checks['crossings'] + checks['barrier_crossings']


class Study:
    def __init__(self, req, emit):
        self.p = Problem(req)
        self.req, self.emit = req, emit
        self.best = None
        self.alternatives = {}
        self.warnings = []
        self.bound_m = None
        self.termination = None
        self.t0 = time.time()

    # -- helpers
    def constraints(self, size, counted, more=0):
        """size: turbines per string at most. more: strings (rings) above the fewest possible ones; None: strings of unequal length, as many as it takes."""
        from optiwindnet.api import NetworkConstraints
        p, req = self.p, self.req
        kw = {'topology': p.topology}
        feeders = [s.get('max_feeders') for s in p.substations]
        loads = [s.get('max_mw') for s in p.substations]
        if any(f is not None for f in feeders):
            kw['max_substation_feeders'] = feeders
        if any(m is not None for m in loads):
            kw['max_substation_loads'] = [None if m is None else (int(math.floor(m / p.p_max + 1e-6)) if counted else m)
                                          for m in loads]
            if any(m is not None and m < 1 for m in kw['max_substation_loads']):
                raise StudyError('A substation limit is below the rating of one turbine.')
        if req.get('balanced') and counted and more is not None:
            ends = 2 if p.topology == 'ringed' else 1
            kw.update(feeders=f'min+{more * ends}' if more else 'min', balanced=True)
            if 'max_substation_loads' in kw:
                # OptiWindNet starts from the nearest substation of every turbine and only adds strings to that. Saying how many
                # strings of this length fit a substation leads it to the split that keeps the limits
                shortest = max(1, p.T // (math.ceil(p.T / (ends * size)) + more))
                kw['max_substation_feeders'] = [f if m is None else min(ends * (m // shortest), math.inf if f is None else f)
                                                for f, m in zip(feeders, kw['max_substation_loads'])]
        return NetworkConstraints(**kw)

    def network(self, size, counted=True, more=0):
        from optiwindnet.api import WindFarmNetwork
        p = self.p
        kw = {}
        capacity = size
        if not counted:
            capacity = math.floor(max(c['cap_mw'] for c in p.cables) * 1e4) / 1e4
            kw = {'turbine_powers': p.powers, 'power_unit': 'MW'}
        return WindFarmNetwork(cables=[(capacity, 0.0)], turbinesC=p.turbinesC.copy(),
                               substationsC=p.substationsC.copy(), borderC=p.borderC.copy(),
                               obstacleC_=[o.copy() for o in p.obstaclesC],
                               constraints=self.constraints(size, counted, more), **kw)

    def value(self, r):
        return r['totals']['cost'] if self.p.has_costs else r['totals']['plan_km']

    def take(self, wfn, size, label):
        r = evaluate(self.p, wfn.G, label)
        checks = r['checks']
        broken = (not checks['all_turbines_connected'] or checks['overloaded_sections']
                  or checks['sections_in_exclusion_zones'])
        r['string_size'], r['wfn'] = size, wfn
        alt = self.alternatives.get(size)
        if not broken and (alt is None or self.value(r) < self.value(alt)):
            self.alternatives[size] = r
        better = self.best is None or (broken, crossed(checks), self.value(r)) < (
            self.best['broken'], crossed(self.best['checks']), self.value(self.best))
        if better:
            r['broken'] = broken
            self.best = r
            self.emit({'type': 'incumbent', 'data': self.payload()})
        return r

    def genetic(self, size, seconds):
        """Genetic search for one string size. The fewest equally long strings often cannot be shared out within the power limits of the
        substations, e.g. 5 strings of 6 turbines between two substations for up to 16 turbines each: then with one string more, and
        so on, and with strings of unequal length where no number of equal ones fits."""
        from optiwindnet.api import HGSRouter
        shared = self.req.get('balanced') and self.p.R > 1
        for more in (*range(self.p.R + 1), None) if shared else (0,):
            self.last_refusal = None
            r = self.attempt(self.network(size, more=more), HGSRouter(time_limit=seconds, seed=1, max_retries=1), size, 'Hybrid genetic search')
            # next to export cables the first layout can have crossings that another number of strings does not need
            if (r is not None and not (self.p.lines and crossed(r['checks']))) or (r is None and not self.last_refusal):
                break

    def attempt(self, wfn, router, size, label):
        """One router run; what it cannot do is reported and leaves the best layout so far."""
        from optiwindnet.MILP import OWNSolutionNotFound
        try:
            wfn.optimize(router=router)
        except (NotImplementedError, OWNSolutionNotFound) as exc:
            print(f'{label}: {exc}', file=sys.stderr)
            return None
        except ValueError as exc:
            self.last_refusal = str(exc)
            print(f'{label}: {exc}', file=sys.stderr)
            return None
        r = self.take(wfn, size, label)
        t = r['totals']
        cost = f", cost {t['cost']:.1f}" if t['cost'] is not None else ''
        self.say(f"{label}, up to {size} turbines per {'half ring' if self.p.topology == 'ringed' else 'string'}: "
                 f"{t['strings']} strings, {t['plan_km']:.2f} km{cost}")
        return r

    def say(self, message):
        self.emit({'type': 'progress', 'message': message})

    # -- the study
    def run(self):
        from optiwindnet.api import EWRouter, HGSRouter, MILPRouter
        p, req = self.p, self.req
        method, budget = req['method'], float(req['time_limit_s'])
        self.last_refusal = None
        sizes = p.string_sizes()
        # OptiWindNet minimises length for one cable capacity. With prices, a smaller largest cable can
        # give a cheaper farm, so every cable type is tried as the largest one.
        tried = sorted(sizes) if p.has_costs else [max(sizes)]
        tried = [n for n in tried if n <= p.T] + ([min(n for n in sizes if n > p.T)] if any(n > p.T for n in tried) else [])
        if not p.uniform:
            self.warnings.append('The turbines have different ratings. '
                                 + ('Rings are sized as if every turbine had the largest rating.'
                                    if p.topology == 'ringed' else
                                    'The quick layout takes every turbine at the largest rating; the Standard and '
                                    'Optimal methods then use the real ratings where the solver allows it.'))
        limited = any(s.get('max_feeders') is not None or s.get('max_mw') is not None for s in p.substations)
        optimal = method == 'optimal'
        # with a limit on the number of turbines, strings are counted in turbines, not in megawatts
        real_ratings = (not p.uniform and p.topology != 'ringed' and method != 'fast'
                        and not req.get('max_turbines_per_string'))
        share = budget * (0.25 if optimal else 1.0) * (0.5 if real_ratings and not optimal else 1.0)
        hgs_s = max(1.0, share / len(tried))
        for size in tried:
            if not limited and not req.get('balanced'):
                self.attempt(self.network(size), EWRouter(), size, 'Esau-Williams heuristic')
            if method != 'fast' or limited or req.get('balanced'):
                self.genetic(size, hgs_s if method != 'fast' else 1.0)
        threads = max(1, min(8, (os.cpu_count() or 2)))
        milp = lambda seconds: MILPRouter('ortools.cp_sat', time_limit=max(5.0, seconds),
                                          mip_gap=req['gap_pct'] / 100.0, solver_options={'threads': threads})
        if real_ratings:
            size = max(sizes)
            left = max(5.0, budget - (time.time() - self.t0))
            wfn = self.network(size, counted=False)
            if p.R == 1 and p.topology == 'radial' and not req.get('balanced'):
                self.attempt(wfn, HGSRouter(time_limit=max(1.0, left * 0.3 if optimal else left), seed=1, max_retries=1),
                             size, 'Hybrid genetic search with the real ratings')
            if optimal or p.R > 1 or p.topology != 'radial':
                self.milp(wfn, milp(left * 0.7), size, 'Mathematical optimisation with the real ratings')
        elif optimal and self.best is not None:
            size = self.best['string_size']
            left = max(5.0, budget - (time.time() - self.t0))
            self.say(f'Mathematical optimisation (CP-SAT), up to {left:.0f} s…')
            self.milp(self.best['wfn'], milp(left), size, 'Mathematical optimisation (CP-SAT)')
        if self.best is None:
            raise StudyError('No cable layout satisfies these limits. '
                             + (f'OptiWindNet: {self.last_refusal} ' if self.last_refusal else '')
                             + 'Allow more feeders per substation, a larger cable, or fewer constraints.')
        return self.payload()

    def milp(self, wfn, router, size, label):
        r = self.attempt(wfn, router, size, label)
        if r is not None:
            info = wfn.solution_info()
            self.termination = str(info.get('termination'))
            if info.get('bound') is not None and math.isfinite(info['bound']):
                self.bound_m = float(info['bound'])
                self.bound_size = size
        return r

    def payload(self):
        import optiwindnet
        from importlib.metadata import version
        p, req, r = self.p, self.req, self.best
        warn, checks = list(self.warnings), r['checks']
        if checks['crossings']:
            better = {'fast': ' Run the Standard method.', 'standard': ' Run the Optimal method.'}.get(self.req['method'], '')
            warn.append(f"{checks['crossings']} pair(s) of cables cross or lie on each other.{better}")
        if checks['barrier_crossings']:
            warn.append(f"{checks['barrier_crossings']} array cable section(s) cross an export cable: no layout without a crossing was found.")
        if checks['tight_detours']:
            warn.append(f"Cables pass {checks['tight_detours']} turbine(s) closer than {self.req['detour_clearance_m']:g} m, "
                        'because other cables run there. Check these places on the map.')
        if checks['overloaded_sections']:
            warn.append(f"{checks['overloaded_sections']} section(s) carry more than the largest cable.")
        if checks['sections_in_exclusion_zones']:
            warn.append(f"{checks['sections_in_exclusion_zones']} section(s) run through an exclusion zone.")
        if checks['sections_outside_area']:
            warn.append(f"{checks['sections_outside_area']} section(s) leave the wind farm area.")
        gap = None
        if self.bound_m and r['string_size'] == getattr(self, 'bound_size', None) and r['_solver_m'] > 0:
            gap = max(0.0, 100 * (r['_solver_m'] - self.bound_m) / r['_solver_m'])
        data = {k: v for k, v in r.items() if k not in ('wfn', 'broken', '_solver_m', 'string_size', 'label')}
        # two string sizes can end in the same layout, when more strings than the fewest are needed
        others = {}
        for _, a in sorted(self.alternatives.items()):
            t = a['totals']
            key = t['max_string_turbines'], t['strings'], t['length_km'], t['cost']
            if a is r or key not in others:
                others[key] = a
        data.update({
            'ok': True,
            'engine': {'name': 'OptiWindNet', 'version': version('optiwindnet'), 'method': req['method'],
                       'found_by': r['label'], 'runtime_s': round(time.time() - self.t0, 1),
                       'gap_pct': None if gap is None else round(gap, 2),
                       'bound_km': None if gap is None else round(self.bound_m / 1000.0, 3)},
            'topology': p.topology, 'ring_backup': p.ring_backup,
            'cables': [{**{k: c.get(k) for k in ('name', 'max_i_ka', 'r_ohm_per_km', 'cost_per_km')},
                        'cap_mw': round(c['cap_mw'], 3)} for c in p.cables],
            'alternatives': [{'max_turbines_per_string': a['totals']['max_string_turbines'],
                              'largest_cable': p.cables[max((s['cable'] for s in a['sections']),
                                                            key=lambda k: p.cables[k]['cap_mw'])]['name'],
                              'strings': a['totals']['strings'], 'length_km': a['totals']['length_km'],
                              'cost': a['totals']['cost'], 'losses_mw': a['totals']['losses_mw'],
                              'chosen': a is r}
                             for a in others.values()],
            'warnings': warn,
        })
        return data


def main():
    # solvers and native libraries may print: keep the real stdout for the messages only
    channel = os.fdopen(os.dup(1), 'w', encoding='utf-8', newline='\n')
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def emit(message):
        channel.write(json.dumps(message, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        channel.flush()

    warnings.filterwarnings('ignore')
    try:
        req = json.loads(sys.stdin.buffer.read().decode('utf-8'))
        emit({'type': 'progress', 'message': 'Starting OptiWindNet…'})
        try:
            import optiwindnet  # noqa: F401
        except ImportError as exc:
            raise StudyError(f'OptiWindNet is not installed in this Python environment ({exc}).')
        best = None
        try:
            best = Study(req, emit).run()
        except Exception as exc:
            if not req.get('barriers') or isinstance(exc, StudyError) and not isinstance(exc, BarrierError) and 'No cable layout' not in str(exc):
                raise
            print(f'not possible without crossing an export cable: {exc}', file=sys.stderr)
        if best is None or req.get('barriers') and crossed(best['checks']):       # then with as few crossings as possible
            other = Study({**req, 'ignore_barriers': True}, emit if best is None else lambda message: None).run()
            best = other if best is None or crossed(other['checks']) < crossed(best['checks']) else best
        emit({'type': 'result', 'data': best})
    except StudyError as exc:
        emit({'type': 'error', 'message': str(exc)})
    except Exception as exc:
        import traceback
        traceback.print_exc()
        emit({'type': 'error', 'message': f'OptiWindNet could not solve this layout ({type(exc).__name__}: {exc}).'})


if __name__ == '__main__':
    main()
