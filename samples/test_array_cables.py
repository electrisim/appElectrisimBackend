# -*- coding: utf-8 -*-
"""Array cable layout with OptiWindNet (array_cables_electrisim.py, array_cables_worker.py).

Run: python samples/test_array_cables.py [part ...]     parts: input projection layouts limits rings grid
The layout parts need OptiWindNet (see array_cables_electrisim.worker_python) and are skipped without it.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np  # noqa: E402
import array_cables_electrisim as ac  # noqa: E402
import array_cables_worker as worker  # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + (f'   {detail}' if detail else ''))
    if not ok:
        FAILED.append(name)


CABLES = [('300', 0.465, 0.13), ('500', 0.585, 0.09), ('800', 0.735, 0.05)]


def farm(n=30, substations=1, p_mw=15.0, **extra):
    """Staggered grid with about 1.6 km spacing in the German Bight."""
    k = math.ceil(math.sqrt(n))
    dlat, dlng = 1.6 / 111.2, 1.6 / (111.2 * math.cos(math.radians(54.5)))
    turbines = [{'id': f't{i}', 'name': f'WT{i + 1:02d}', 'p_mw': p_mw(i) if callable(p_mw) else p_mw,
                 'lat': 54.5 + (i // k) * dlat, 'lng': 7.0 + (i % k + (i // k % 2) * 0.5) * dlng} for i in range(n)]
    mid = (k - 1) / 2
    stations = [{'id': f's{j}', 'name': f'OSS{j + 1}', 'lat': 54.5 + (mid + 0.5) * dlat,
                 'lng': 7.0 + ((j + 1) * k / (substations + 1) - 0.2) * dlng} for j in range(substations)]
    req = {'typ': 'ArrayCablesOptiWindNet', 'turbines': turbines, 'substations': stations, 'voltage_kv': 66,
           'power_factor': 0.95, 'topology': 'radial', 'method': 'fast',
           'cables': [{'name': n, 'max_i_ka': i, 'r_ohm_per_km': r} for n, i, r in CABLES]}
    req.update(extra)
    return req


def box(lat0, lng0, lat1, lng1):
    return [[lat0, lng0], [lat0, lng1], [lat1, lng1], [lat1, lng0]]


def geodesic_m(p, q):
    """Vincenty inverse on WGS84."""
    a, f = 6378137.0, 1 / 298.257223563
    b = a * (1 - f)
    u1, u2 = (math.atan((1 - f) * math.tan(math.radians(v))) for v in (p[0], q[0]))
    lon = lam = math.radians(q[1] - p[1])
    for _ in range(100):
        s = math.hypot(math.cos(u2) * math.sin(lam),
                       math.cos(u1) * math.sin(u2) - math.sin(u1) * math.cos(u2) * math.cos(lam))
        c = math.sin(u1) * math.sin(u2) + math.cos(u1) * math.cos(u2) * math.cos(lam)
        sig, sa = math.atan2(s, c), math.cos(u1) * math.cos(u2) * math.sin(lam) / s
        c2a = 1 - sa * sa
        cm = c - 2 * math.sin(u1) * math.sin(u2) / c2a if c2a else 0
        cc = f / 16 * c2a * (4 + f * (4 - 3 * c2a))
        new = lon + (1 - cc) * f * sa * (sig + cc * s * (cm + cc * c * (2 * cm * cm - 1)))
        if abs(new - lam) < 1e-13:
            break
        lam = new
    uu = c2a * (a * a - b * b) / (b * b)
    aa = 1 + uu / 16384 * (4096 + uu * (-768 + uu * (320 - 175 * uu)))
    bb = uu / 1024 * (256 + uu * (-128 + uu * (74 - 47 * uu)))
    ds = bb * s * (cm + bb / 4 * (c * (2 * cm * cm - 1) - bb / 6 * cm * (4 * s * s - 3) * (4 * cm * cm - 3)))
    return b * aa * (sig - ds)


def cuts(sections):
    """Pairs of cables of which one passes through the other, away from a shared end."""
    def side(p, q, r):
        return (q[1] - p[1]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[1] - p[1])

    def cut(p, q, r, s):
        return side(p, q, r) * side(p, q, s) < 0 and side(r, s, p) * side(r, s, q) < 0
    pairs = 0
    for i, a in enumerate(sections):
        for b in sections[i + 1:]:
            pairs += any(cut(*x, *y) for x in zip(a['coords'], a['coords'][1:]) for y in zip(b['coords'], b['coords'][1:]))
    return pairs


def verify(name, req, res, open_links=None):
    """Checks a layout against the request without using the study's own checks."""
    if res.get('error'):
        check(name, False, res['error'])
        return
    power = {t['id']: t['p_mw'] for t in req['turbines']}
    stations = {s['id'] for s in req['substations']}
    closed = [s for s in res['sections'] if not s['normally_open']]
    out = {}
    for s in closed:
        out.setdefault(s['from'], []).append(s)
    check(name + ': every turbine has one cable towards the substation',
          set(out) == set(power) and all(len(v) == 1 for v in out.values()))

    def load(node):
        return power[node] + sum(load(s['from']) for s in closed if s['to'] == node)
    ends = set()
    for t in power:
        u, steps = t, 0
        while u not in stations and steps <= len(power):
            u, steps = out[u][0]['to'], steps + 1
        ends.add(u in stations)
    check(name + ': every turbine reaches a substation', ends == {True})
    check(name + ': section loads', all(abs(s['load_mw'] - load(s['from'])) < 1e-3 for s in closed))
    caps = [math.sqrt(3) * req['voltage_kv'] * req['power_factor'] * c['max_i_ka'] for c in req['cables']]
    check(name + ': cables carry their load', all(s['design_mw'] <= caps[s['cable']] + 1e-3 for s in res['sections']))
    km = [sum(geodesic_m(a, b) for a, b in zip(s['coords'], s['coords'][1:])) / 1000 for s in res['sections']]
    check(name + ': lengths match geodesic lengths', all(abs(k - s['plan_km']) < 1e-3 + 1e-4 * k
                                                         for k, s in zip(km, res['sections'])))
    check(name + ': no two cables cut each other', cuts(res['sections']) == 0, str(cuts(res['sections'])))
    check(name + ': no crossings, all inside', not any(v for k, v in res['checks'].items()
                                                               if k not in ('all_turbines_connected', 'tight_detours')),
          str(res['checks']))
    losses = sum(3 * (s['load_mw'] * 1e6 / (math.sqrt(3) * req['voltage_kv'] * 1e3 * req['power_factor'])) ** 2
                 * req['cables'][s['cable']]['r_ohm_per_km'] * s['length_km'] for s in res['sections']) / 1e6
    check(name + ': losses', abs(losses - res['totals']['losses_mw']) < 1e-3 * max(1, losses), f'{losses:.3f} MW')
    t = res['totals']
    print(f"      {t['plan_km']} km, {t['strings']} strings, up to {t['max_string_turbines']}, "
          f"{res['engine']['found_by']}, {res['engine']['runtime_s']} s, gap {res['engine']['gap_pct']}, {res['warnings']}")


def part_input():
    err = lambda **kw: ac.array_cables_study(farm(**kw)).get('error', '')
    check('no substation', 'offshore substation' in err(substations=0))
    check('one turbine', 'two wind turbines' in err(n=1))
    check('no cables', 'cable type' in err(cables=[]))
    check('cost for some cables only', 'every selected cable' in err(
        cables=[{'name': 'a', 'max_i_ka': .5, 'cost_per_km': 1}, {'name': 'b', 'max_i_ka': .6}]))
    check('text as rating', 'must be a number' in err(p_mw='abc'))
    check('NaN voltage', 'voltage' in err(voltage_kv=float('nan')))
    check('time limit above the maximum', 'Time limit' in err(method='optimal', time_limit_s=9999))
    check('too many turbines', 'up to 400' in err(n=401))
    check('not a dict', 'two wind turbines' in ac.array_cables_study(None)['error'])


def part_projection():
    p = worker.LocalProjection(54.5, 7.0)
    worst, back = 0, 0
    for a, b in (((54.3, 6.6), (54.7, 7.4)), ((54.5, 7.5), (54.52, 7.53)), ((54.4, 6.5), (54.4, 6.53))):
        (x1, y1), (x2, y2) = p.forward(*a), p.forward(*b)
        g = geodesic_m(a, b)
        worst = max(worst, abs(math.hypot(x2 - x1, y2 - y1) - g) / g)
        lat, lng = p.inverse(x1, y1)
        back = max(back, abs(lat - a[0]), abs(lng - a[1]))
    check('projected lengths within 0.002 % of the geodesic', worst < 2e-5, f'{worst:.1e}')
    check('inverse projection', back < 1e-8, f'{back:.1e} deg')
    south = worker.LocalProjection(-38.6, 179.95)
    x, y = south.forward(-38.5, -179.9)
    check('across the date line, southern hemisphere', abs(math.hypot(x, y) - geodesic_m((-38.6, 179.95), (-38.5, 180.1))) < 1)


def part_layouts():
    req = farm(30, method='standard', time_limit_s=3)
    seen = []
    res = ac.array_cables_study(req, lambda kind, _: seen.append(kind))
    verify('radial', req, res)
    check('progress and incumbents reported', {'progress', 'incumbent'} <= set(seen))
    degree = {}
    for s in res['sections']:
        for e in (s['from'], s['to']):
            degree[e] = degree.get(e, 0) + 1
    check('radial: no branches', all(degree[t['id']] <= 2 for t in req['turbines']))
    req = farm(36, 2, topology='branched', method='optimal', time_limit_s=12)
    res2 = ac.array_cables_study(req)
    verify('branched, two substations, optimal', req, res2)
    check('optimal reports its gap', res2.get('engine', {}).get('gap_pct') is not None)
    zone = box(54.518, 7.005, 54.526, 7.075)
    req = farm(30, exclusions=[{'name': 'wreck', 'coords': zone}], method='standard', time_limit_s=2)
    req['turbines'] = [t for t in req['turbines'] if not (54.517 < t['lat'] < 54.527 and 7.0 < t['lng'] < 7.08)]
    verify('exclusion zone', req, ac.array_cables_study(req))
    prices = farm(30, method='standard', time_limit_s=4)
    for c, cost in zip(prices['cables'], (300, 420, 900)):
        c['cost_per_km'] = cost
    res = ac.array_cables_study(prices)
    verify('with prices', prices, res)
    check('prices: cheapest of several largest cables', len(res['alternatives']) > 1 and
          abs(res['totals']['cost'] - min(a['cost'] for a in res['alternatives'])) < 1e-6, str(res['alternatives']))


def part_limits():
    err = lambda req: ac.array_cables_study(req).get('error', '')
    zone = farm(12)
    s = zone['substations'][0]
    zone['exclusions'] = [{'coords': box(s['lat'] - .002, s['lng'] - .003, s['lat'] + .002, s['lng'] + .003)}]
    check('substation in an exclusion zone', 'OSS1 in an exclusion zone' in err(zone), err(zone))
    small = farm(12, areas=[{'name': 'A', 'coords': box(54.49, 6.99, 54.52, 7.2)}])
    check('turbine outside the area', 'outside the wind farm area' in err(small), err(small))
    bow = farm(12, exclusions=[{'coords': [[54.4, 6.8], [54.45, 6.9], [54.4, 6.9], [54.45, 6.8]]}])
    check('crossed polygon', 'edges cross' in err(bow), err(bow))
    check('cable too small', 'carries' in err(farm(12, p_mw=90.0)), err(farm(12, p_mw=90.0)))
    few = farm(30)
    few['substations'][0]['max_feeders'] = 3
    check('too few feeders', 'No cable layout' in err(few), err(few))
    fine = farm(30, 2, method='standard', time_limit_s=2,
                areas=[{'coords': box(54.5, 7.0, 54.6, 7.2)}], max_turbines_per_string=4)
    fine['substations'][0]['max_feeders'] = 4
    res = ac.array_cables_study(fine)
    verify('limits: area, strings of 4, 4 feeders', fine, res)
    check('limits kept', res['totals']['max_string_turbines'] <= 4 and
          [s for s in res['substations'] if s['id'] == 's0'][0]['feeders'] <= 4, str(res['substations']))


def part_shared():
    """Strings of equal length between substations with a power limit: the fewest strings often do not fit, one or two more do."""
    prices = [{'name': n, 'max_i_ka': i, 'r_ohm_per_km': r, 'cost_per_km': c} for (n, i, r), c in zip(CABLES, (380, 470, 600))]
    fits = lambda res, req: all(s['mw'] <= next(x['max_mw'] for x in req['substations'] if x['id'] == s['id']) + 1e-6 for s in res['substations'])
    for name, n, limits, extra in (('30 turbines, up to 16 each', 30, (240, 240), {}), ('15 turbines, up to 8 each', 15, (120, 120), {}),
                                   ('20 turbines on three', 20, (105, 105, 105), {}), ('rings', 30, (240, 240), {'topology': 'ringed', 'ring_backup': True}),
                                   ('unequal limits', 30, (330, 120), {}), ('no room to spare', 17, (165, 90), {}), ('both in one corner', 30, (240, 240), {}),
                                   ('equal strings do not fit', 30, (420, 30), {})):
        req = farm(n, len(limits), balanced=True, cables=prices, **extra)
        if name == 'both in one corner':        # most turbines are nearest to the same substation
            for s, d in zip(req['substations'], (0.0, 0.012)):
                s.update(lat=54.49 + d, lng=6.98 + d)
        for s, mw in zip(req['substations'], limits):
            s['max_mw'] = mw
        res = ac.array_cables_study(req)
        verify(f'shared, {name}', req, res)
        if res.get('error'):
            continue
        long = [s['n'] for s in res['strings']]
        check(f'shared, {name}: limits kept', fits(res, req), str([(s['strings'], s['mw']) for s in res['substations']]))
        check(f'shared, {name}: strings of equal length', name == 'equal strings do not fit' or max(long) - min(long) <= 1, str(sorted(long)))
        rows = [tuple(a[k] for k in ('max_turbines_per_string', 'strings', 'length_km')) for a in res['alternatives']]
        check(f'shared, {name}: every alternative once, one chosen', len(set(rows)) == len(rows) and sum(a['chosen'] for a in res['alternatives']) == 1, str(rows))
    small = farm(30, 2, balanced=True)
    for s in small['substations']:
        s['max_mw'] = 200
    res = ac.array_cables_study(small)
    check('shared: limits below the power of the farm', 'less than the total' in res.get('error', ''), res.get('error', 'a layout'))


def part_barriers():
    """Array cables stay on their side of an export cable; where that is impossible the layout says how many cross it."""
    import owf_geometry as geo
    req = farm(40, 1, balanced=False)
    s = req['substations'][0]
    lat, lng = [t['lat'] for t in req['turbines']], [t['lng'] for t in req['turbines']]
    out = [[s['lat'], s['lng']], [min(lat) - 0.05, s['lng'] + 0.013]]           # to the south, between the turbines
    free = ac.array_cables_study({**req, 'barriers': []})
    res = ac.array_cables_study({**req, 'barriers': [{'coords': out}]})
    verify('barriers', req, res)
    check('barriers: nothing crosses the export cable', res['checks']['barrier_crossings'] == 0, f'{res["totals"]["length_km"]:.1f} km, without the export cable {free["totals"]["length_km"]:.1f} km')
    plane = geo.Plane([(s['lat'], s['lng'])])
    line = plane.polygon(out)
    near = [f'{x["from"]}-{x["to"]}' for x in res['sections'] if geo.crossings([line[0], line[1]], [plane.polygon(x['coords'])], 100.0)]
    check('barriers: the same without the solver', not near, ', '.join(near))
    ring = [[min(lat) - 0.02, min(lng) - 0.02], [max(lat) + 0.02, min(lng) - 0.02], [max(lat) + 0.02, max(lng) + 0.02], [min(lat) - 0.02, max(lng) + 0.02], [min(lat) - 0.02, min(lng) - 0.02]]
    middle = (sorted(lat)[len(lat) // 4] + s['lat']) / 2
    cut = ac.array_cables_study({**req, 'areas': [{'coords': ring[:4]}], 'barriers': [{'coords': [[middle, min(lng) - 0.05], [middle + 0.0007, max(lng) + 0.05]]}]})
    check('barriers: an export cable across the whole farm is crossed, and said', cut.get('ok') and cut['checks']['barrier_crossings'] > 0 and any('cross an export cable' in w for w in cut['warnings']), str(cut.get('error') or cut['checks']))


def part_rings():
    req = farm(24, topology='ringed', method='standard', time_limit_s=2, length_allowance_pct=3, extra_per_end_m=60)
    res = ac.array_cables_study(req)
    verify('rings', req, res)
    n_open = sum(s['normally_open'] for s in res['sections'])
    check('rings: one open section per ring', n_open == sum(s['ring'] for s in res['strings']) == len(res['strings']))
    check('allowance and ends', all(abs(s['length_km'] - (s['plan_km'] * 1.03 + 0.12)) < 1e-3 for s in res['sections']))
    req = farm(24, topology='ringed', ring_backup=True, method='standard', time_limit_s=2)
    res = ac.array_cables_study(req)
    verify('rings with full backup', req, res)
    cap = math.sqrt(3) * 66 * 0.95 * 0.735
    check('backup: a whole ring fits one feeder', all(s['mw'] <= cap for s in res['strings']))
    for ring in res['strings']:
        both = [s for s in res['sections'] if s['string'] == ring['string'] and {s['from'], s['to']} & {'s0'}]
        ok = len(both) == 2 and all(abs(s['design_mw'] - ring['mw']) < 1e-6 for s in both)
        if not ok:
            check('backup: both feeders sized for the whole ring', False, str(both))
    mixed = farm(20, 1, p_mw=lambda i: 15.0 if i % 3 else 9.5, method='standard', time_limit_s=3)
    verify('mixed ratings', mixed, ac.array_cables_study(mixed))
    mixed2 = farm(24, 2, p_mw=lambda i: 15.0 if i % 3 else 9.5, topology='branched', method='standard', time_limit_s=6)
    verify('mixed ratings, two substations, branched', mixed2, ac.array_cables_study(mixed2))


def part_grid():
    """The farm the map makes from an area: a regular grid, where many detours share the same points.

    They used to be drawn on top of each other there."""
    lat, lng = [54.488298 + 0.0165964 * r for r in range(8)], [6.314274 + 0.0285484 * c for c in range(10)]
    rows = [(1, 4), (1, 9), (0, 9), (0, 9), (0, 9), (0, 8), (0, 8), (4, 8)]
    turbines = [{'id': f'{r}-{c}', 'name': f'WT{r}{c}', 'lat': lat[r], 'lng': lng[c], 'p_mw': 15}
                for r, (a, b) in enumerate(rows) for c in range(a, b + 1) if (r, c) != (4, 4)]
    zone = [{'name': 'Z', 'coords': [[54.555, 6.4], [54.565, 6.44], [54.545, 6.45]]}]
    for label, extra in (('rings with full backup', {'topology': 'ringed', 'ring_backup': True}), ('radial', {})):
        req = farm(4, method='standard', time_limit_s=5, exclusions=zone, **extra)
        req['turbines'], req['substations'] = turbines, [{'id': 's0', 'name': 'OSS', 'lat': 54.536863, 'lng': 6.466141}]
        res = ac.array_cables_study(req)
        verify(f'regular grid, {label}', req, res)
        check(f'regular grid, {label}: no crossing', res.get('checks', {}).get('crossings') == 0, str(res.get('checks')))


if __name__ == '__main__':
    parts = sys.argv[1:] or ['input', 'projection', 'layouts', 'limits', 'shared', 'barriers', 'rings', 'grid']
    for part in parts:
        if part in ('layouts', 'limits', 'shared', 'barriers', 'rings', 'grid') and ac.worker_python() is None:
            print(f'skip  {part}: OptiWindNet is not installed (see array_cables_electrisim.py)')
            continue
        globals()['part_' + part]()
    print('FAILED: ' + ', '.join(FAILED) if FAILED else 'All array cable checks passed')
    sys.exit(1 if FAILED else 0)
