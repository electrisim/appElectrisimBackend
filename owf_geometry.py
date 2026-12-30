# -*- coding: utf-8 -*-
"""Geometry of the offshore wind farm design: positions, cable routes and offshore substation sites.

Everything is computed in metres on a transverse Mercator plane through the farm (the projection of
array_cables_worker.py). numpy only: the backend's own interpreter has no shapely.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from array_cables_worker import LocalProjection

CLEARANCE_M = 50.0          # distance kept to the corners of an exclusion zone
OUTSIDE_WEIGHT = 8.0        # a metre outside the cable corridors counts as this many metres inside
MAX_CORNERS = 160


class Plane:
    """Latitude/longitude <-> metres."""

    def __init__(self, points):
        lat = sum(p[0] for p in points) / len(points)
        lng = sum(p[1] for p in points) / len(points)
        self.proj = LocalProjection(lat, lng)

    def xy(self, lat, lng):
        return np.array(self.proj.forward(lat, lng))

    def polygon(self, coords):
        return np.array([self.proj.forward(a, b) for a, b in coords])

    def latlng(self, p):
        lat, lng = self.proj.inverse(float(p[0]), float(p[1]))
        return [round(lat, 7), round(lng, 7)]


def length(points):
    p = np.asarray(points)
    return float(np.hypot(*(p[1:] - p[:-1]).T).sum()) if len(p) > 1 else 0.0


def inside(points, polygon):
    """Even-odd test for an (n, 2) array of points."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x1, y1 = polygon[:, 0][None, :], polygon[:, 1][None, :]
    x2, y2 = np.roll(polygon[:, 0], -1)[None, :], np.roll(polygon[:, 1], -1)[None, :]
    straddles = (y1 > y) != (y2 > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        cross = x < (x2 - x1) * (y - y1) / (y2 - y1) + x1
    return (straddles & cross).sum(axis=1) % 2 == 1


def _area(polygon):
    x, y = polygon.T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _simplify(polygon, limit):
    """Drop the corners that matter least until at most `limit` are left."""
    p = list(map(tuple, polygon))
    while len(p) > max(3, limit):
        n = len(p)
        size = [abs((p[i][0] - p[i - 1][0]) * (p[(i + 1) % n][1] - p[i - 1][1])
                    - (p[(i + 1) % n][0] - p[i - 1][0]) * (p[i][1] - p[i - 1][1])) for i in range(n)]
        p.pop(int(np.argmin(size)))
    return np.array(p)


def _offset_corners(polygon, distance):
    """The corners moved away from the polygon (distance > 0) or into it (< 0) along their bisector."""
    p = polygon if _area(polygon) > 0 else polygon[::-1]
    d = np.roll(p, -1, axis=0) - p
    d = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    normal = np.stack([d[:, 1], -d[:, 0]], axis=1)              # outwards for a counter-clockwise polygon
    bisector = normal + np.roll(normal, 1, axis=0)
    size = np.hypot(*bisector.T)
    bisector = np.where(size[:, None] > 1e-6, bisector / np.maximum(size, 1e-9)[:, None], normal)
    half = np.clip((bisector * normal).sum(axis=1), 0.35, 1.0)
    return p + bisector * (distance / half)[:, None]


def _edges(polygons):
    a = np.concatenate(polygons)
    b = np.concatenate([np.roll(p, -1, axis=0) for p in polygons])
    return a, b


def _crosses(p, q, a, b):
    """Which of the segments p[i]-q[i] cross any of the segments a[j]-b[j]."""
    def side(o, d, c):
        return (d[..., 0] - o[..., 0]) * (c[..., 1] - o[..., 1]) - (d[..., 1] - o[..., 1]) * (c[..., 0] - o[..., 0])
    P, Q, A, B = p[:, None], q[:, None], a[None], b[None]
    return ((side(P, Q, A) * side(P, Q, B) < 0) & (side(A, B, P) * side(A, B, Q) < 0)).any(axis=1)


def _corridor_crossings(polygons):
    """Points where the borders of two corridors cross: the only way from one into the next."""
    out = []
    for i, p in enumerate(polygons):
        for q in polygons[i + 1:]:
            p2, q2 = np.roll(p, -1, axis=0), np.roll(q, -1, axis=0)
            for a, b in zip(p, p2):
                r, s = b - a, q2 - q
                den = r[0] * s[:, 1] - r[1] * s[:, 0]
                with np.errstate(divide='ignore', invalid='ignore'):
                    w = q - a
                    t = (w[:, 0] * s[:, 1] - w[:, 1] * s[:, 0]) / den
                    u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / den
                hit = (den != 0) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
                out += [a + t_ * r for t_ in t[hit]]
    return out


def route(start, end, corridors=(), exclusions=(), line=None):
    """Cable route from start to end.

    line: a route drawn by the user, followed as it is. Otherwise the shortest way around the exclusion
    zones that stays in the corridor polygons where there are any. Returns (points, notes).
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    if line is not None and len(line) >= 2:
        line = np.asarray(line, float)
        if np.hypot(*(line[0] - start)) + np.hypot(*(line[-1] - end)) > \
                np.hypot(*(line[-1] - start)) + np.hypot(*(line[0] - end)):
            line = line[::-1]
        points = [p for p in line if min(np.hypot(*(p - start)), np.hypot(*(p - end))) > 1.0]
        return np.array([start, *points, end]), []
    total = sum(len(p) for p in (*corridors, *exclusions))
    share = min(1.0, MAX_CORNERS / total) if total else 1.0
    corridors = [_simplify(p, int(len(p) * share)) for p in corridors]
    solid = [_simplify(p, int(len(p) * share)) for p in exclusions]
    notes = []
    both = np.array([start, end])
    blocked = [p for p in solid if inside(both, p).any()]
    if blocked:
        notes.append('A route starts or ends in an exclusion zone; that zone is ignored for the route.')
    solid = [p for p in solid if not any(p is b for b in blocked)]
    nodes = [start, end]
    for p in solid:
        nodes += list(_offset_corners(p, CLEARANCE_M))
    for p in corridors:
        nodes += list(_offset_corners(p, -1.0))
    nodes += _corridor_crossings(corridors)
    nodes = np.array(nodes)
    if solid:
        free = np.ones(len(nodes), bool)
        for p in solid:
            free &= ~inside(nodes, p)
        free[:2] = True
        nodes = nodes[free]
    n = len(nodes)
    i, j = np.triu_indices(n, 1)
    p, q = nodes[i], nodes[j]
    dist = np.hypot(*(q - p).T)
    ok = np.ones(len(i), bool)
    if solid:
        a, b = _edges(solid)
        for k in range(0, len(i), 2000):
            ok[k:k + 2000] = ~_crosses(p[k:k + 2000], q[k:k + 2000], a, b)
    cost = dist.copy()
    if corridors:
        f = (np.arange(24) + 0.5) / 24
        for k in range(0, len(i), 1000):
            pk, qk = p[k:k + 1000], q[k:k + 1000]
            pts = (pk[:, None] + f[None, :, None] * (qk - pk)[:, None]).reshape(-1, 2)
            within = np.zeros(len(pts), bool)
            for c in corridors:
                within |= inside(pts, c)
            share_in = within.reshape(-1, len(f)).mean(axis=1)
            cost[k:k + 1000] = dist[k:k + 1000] * (share_in + OUTSIDE_WEIGHT * (1 - share_in))
    near = [[] for _ in range(n)]
    for a, b, c, good in zip(i, j, cost, ok):
        if good:
            near[a].append((b, c))
            near[b].append((a, c))
    best, before, heap = {0: 0.0}, {}, [(0.0, 0)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == 1:
            break
        if d > best.get(u, math.inf):
            continue
        for v, c in near[u]:
            if d + c < best.get(v, math.inf) - 1e-9:
                best[v] = d + c
                before[v] = u
                heapq.heappush(heap, (d + c, v))
    if 1 not in before:
        return both, notes + ['No way around the exclusion zones was found; the route is a straight line.']
    path = [1]
    while path[-1] != 0:
        path.append(before[path[-1]])
    points = nodes[path[::-1]]
    if corridors:
        f = np.linspace(0, 1, 60)
        pts = np.concatenate([a + f[:, None] * (b - a) for a, b in zip(points[:-1], points[1:])])
        within = np.zeros(len(pts), bool)
        for c in corridors:
            within |= inside(pts, c)
        seg = np.repeat(np.hypot(*(points[1:] - points[:-1]).T), 60) / 60
        outside_m = float(seg[~within].sum())
        if outside_m > 200:
            notes.append(f'{outside_m / 1000:.1f} km of a route runs outside the cable corridors.')
    return points, notes


TURBINE_CLEARANCE_M = 150.0


def route_around(start, end, corridors=(), exclusions=(), turbines=(), line=None):
    """route() that also keeps away from the turbines it would come close to. A line drawn by the user stays as it is."""
    found = route(start, end, corridors, exclusions, line)
    if line is not None or not len(turbines):
        return found
    t = np.asarray(turbines, float)
    # a turbine next to one of the ends cannot be avoided
    t = t[(np.hypot(*(t - np.asarray(start)).T) > 2 * TURBINE_CLEARANCE_M) & (np.hypot(*(t - np.asarray(end)).T) > 2 * TURBINE_CLEARANCE_M)]
    near, around = set(), np.array([[math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)] for k in range(6)])
    for _ in range(6):
        points = np.asarray(found[0])
        close = {i for i, p in enumerate(t) if _distance(p, points) < TURBINE_CLEARANCE_M} - near
        if not close or 6 * (len(near) + len(close)) + sum(len(p) for p in (*corridors, *exclusions)) > MAX_CORNERS:
            break
        near |= close
        found = route(start, end, corridors, [*exclusions, *(t[i] + around * (TURBINE_CLEARANCE_M * 1.16) for i in near)])
    return found


def crossings(path, lines, skip_m=60.0):
    """How often a path crosses other lines, away from its start (where all cables of a substation come together)."""
    path = np.asarray(path, float)
    a, b = path[:-1].copy(), path[1:]
    first = np.hypot(*(b[0] - a[0]))
    a[0] = a[0] + (b[0] - a[0]) * min(1.0, skip_m / max(first, 1e-9))
    if not len(lines):
        return 0
    c, d = (np.concatenate([np.asarray(l, float)[k] for l in lines])[None] for k in (slice(None, -1), slice(1, None)))
    a, b = a[:, None], b[:, None]
    side = lambda o, e, w: (e[..., 0] - o[..., 0]) * (w[..., 1] - o[..., 1]) - (e[..., 1] - o[..., 1]) * (w[..., 0] - o[..., 0])
    return int(((side(a, b, c) * side(a, b, d) < 0) & (side(c, d, a) * side(c, d, b) < 0)).sum())


def route_clear(start, end, lines, turbines, others=()):
    """The way from an offshore substation out of the wind farm that crosses none of the array cables (lines), or as few as possible.

    Over a grid: a step across an array cable costs as much as 100 km, one across another export cable 5 km."""
    start, end, t = np.asarray(start, float), np.asarray(end, float), np.asarray(turbines, float)
    everything = np.vstack([t, start[None], end[None]])
    lo, hi = everything.min(axis=0) - 2500.0, everything.max(axis=0) + 2500.0
    cell = max(120.0, float(np.sqrt(np.prod(hi - lo) / 22000)))
    nx, ny = (int(math.ceil(v / cell)) + 1 for v in hi - lo)
    lo = start - np.round((start - lo) / cell) * cell                       # the start is a point of the grid
    xy = lo + cell * np.stack(np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'), axis=-1).reshape(-1, 2)
    ends = lambda rows: tuple(np.concatenate([np.asarray(l, float)[k] for l in rows]) if len(rows) else np.zeros((0, 2)) for k in (slice(None, -1), slice(1, None)))
    walls = [(ends(lines), 100000.0), (ends(others), 5000.0)]
    near = np.min(np.hypot(xy[:, None, 0] - t[None, :, 0], xy[:, None, 1] - t[None, :, 1]), axis=1)
    slow = np.where(near < 200.0, 4.0, 1.0)
    index = np.arange(nx * ny).reshape(nx, ny)
    steps = []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)):
        u = index[:nx - dx, max(0, -dy):ny - max(0, dy)].ravel()
        v = u + dx * ny + dy
        cost = cell * math.hypot(dx, dy) * (slow[u] + slow[v]) / 2
        for (a, b), price in walls:
            for k in range(0, len(a), 40):
                p, q, c, d = xy[u][:, None], xy[v][:, None], a[None, k:k + 40], b[None, k:k + 40]
                side = lambda o, e, w: (e[..., 0] - o[..., 0]) * (w[..., 1] - o[..., 1]) - (e[..., 1] - o[..., 1]) * (w[..., 0] - o[..., 0])
                cost = cost + price * ((side(p, q, c) * side(p, q, d) <= 0) & (side(c, d, p) * side(c, d, q) <= 0)).sum(axis=1)
        steps.append((u, v, cost))
    u, v, cost = (np.concatenate(x) for x in zip(*steps))
    u, v, cost = np.concatenate([u, v]), np.concatenate([v, u]), np.concatenate([cost, cost])
    order = np.argsort(u, kind='stable')
    v, cost, first = v[order], cost[order], np.searchsorted(u[order], np.arange(nx * ny + 1))
    source, goal = (int(np.argmin(np.hypot(*(xy - p).T))) for p in (start, end))
    # the cables of the substation itself begin at the start: leaving it crosses none of them
    best, before, heap = np.full(nx * ny, np.inf), {}, [(0.0, source)]
    best[source] = 0.0
    while heap:
        far, i = heapq.heappop(heap)
        if i == goal:
            break
        if far > best[i]:
            continue
        for k in range(first[i], first[i + 1]):
            price = cost[k] % 100000.0 % 5000.0 if i == source else cost[k]
            if far + price < best[v[k]] - 1e-9:
                best[v[k]] = far + price
                before[int(v[k])] = i
                heapq.heappush(heap, (best[v[k]], int(v[k])))
    cells = [goal]
    while cells[-1] != source and cells[-1] in before:
        cells.append(before[cells[-1]])
    points = [start, *xy[cells[::-1][1:-1]], end]
    # straight where that crosses nothing more and passes the turbines at a distance
    limits, out, i = [*lines, *others], [points[0]], 0
    clear = lambda a, b: min(_distance(p, np.array([a, b])) for p in t) if len(t) else math.inf
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and (crossings([points[i], points[j]], limits, 60.0 if i == 0 else 0.0) > crossings(points[i:j + 1], limits, 60.0 if i == 0 else 0.0) or clear(points[i], points[j]) < 120.0):
            j -= 1
        out.append(points[j])
        i = j
    return np.array(out)


def _distance(p, path):
    a, d = path[:-1], path[1:] - path[:-1]
    s = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-9), 0, 1)
    return float(np.hypot(*(a + s[:, None] * d - p).T).min())


def substation_sites(turbines, powers, count, towards=None, exclusions=(), areas=(), clearance=500.0,
                     array_weight=8.0, export_weight=5.5):
    """Sites of `count` offshore substations: the point of a grid that minimises the power-weighted distance
    to its turbines and to the landing point (weights: indicative cable cost per MW and km)."""
    t, w = np.asarray(turbines, float), np.asarray(powers, float)
    lo, hi = t.min(axis=0), t.max(axis=0)
    steps = [np.linspace(lo[k], hi[k], 60) if hi[k] - lo[k] > 1 else np.array([lo[k] - 600, lo[k] + 600]) for k in (0, 1)]
    grid = np.array(np.meshgrid(*steps)).reshape(2, -1).T
    keep = np.ones(len(grid), bool)
    for p in exclusions:
        keep &= ~inside(grid, p)
    if areas:
        within = np.zeros(len(grid), bool)
        for p in areas:
            within |= inside(grid, p)
        if (keep & within).any():
            keep &= within
    grid = grid[keep] if keep.any() else grid
    near = np.array([np.hypot(*(t - g).T).min() for g in grid])
    for limit in (clearance, 0.6 * clearance, 0.3 * clearance, 0.0):
        if (near >= limit).any():
            grid = grid[near >= limit]
            break
    dist = np.hypot(grid[:, None, 0] - t[None, :, 0], grid[:, None, 1] - t[None, :, 1])
    pull = np.zeros(len(grid)) if towards is None else np.hypot(*(grid - np.asarray(towards)).T)

    # start: slices of equal power along the longest direction of the farm, across the way to the shore
    centre = np.average(t, axis=0, weights=w)
    axis = np.linalg.svd(t - centre, full_matrices=False)[2][0] if len(t) > 2 else np.array([1.0, 0.0])
    order = np.argsort((t - centre) @ axis)
    half = (np.cumsum(w[order]) - w[order] / 2) / w.sum()
    group = np.empty(len(t), int)
    group[order] = np.minimum((half * count).astype(int), count - 1)
    chosen = []
    for _ in range(12):
        previous, chosen = chosen, []
        for k in range(count):
            m = group == k
            if not m.any():
                m[:] = True
            cost = array_weight * (dist[:, m] * w[m]).sum(axis=1) + export_weight * w[m].sum() * pull
            for c in chosen:            # two substations never share a site
                cost = np.where(np.hypot(*(grid - grid[c]).T) < 1000, np.inf, cost)
            chosen.append(int(np.argmin(cost)))
        if chosen == previous or count == 1:
            break
        group = np.argmin(dist[chosen], axis=0)
    return grid[chosen]
