# -*- coding: utf-8 -*-
"""Writes a made-up PSS/E case (RAW, version 34) of the size and shape of the ERCOT system: about 6,800 buses at 345, 138 and 69 kV,
eight weather zones, 85 GW of load, wind in the west, sun, gas near the cities.

It is a test case for imports and studies of large networks. Nothing in it is ERCOT data: ERCOT's planning cases are confidential.
Places are drawn at random around cities, lines join neighbours, and ratings are chosen from the flows of nine operating points.

    python tools/synthetic_texas_case.py texas_style_6800.raw
    python tools/synthetic_texas_case.py texas_style_n_1.raw --n-1       ratings that also hold after any single outage
"""
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

ZONES = ['COAST', 'EAST', 'FAR_WEST', 'NORTH', 'NORTH_C', 'SOUTH', 'SOUTH_C', 'WEST']
# short name, latitude, longitude, share of the load, zone, spread in degrees
CITIES = [('HOUSTON', 29.76, -95.37, 25, 0, .38), ('GALVEST', 29.35, -94.95, 3, 0, .15), ('BAYTOWN', 29.74, -94.97, 4, 0, .12), ('VICTORI', 28.80, -97.00, 1.2, 0, .35), ('TYLER', 32.35, -95.30, 2, 1, .35),
          ('LUFKIN', 31.34, -94.73, 1, 1, .35), ('COLLEGE', 30.63, -96.33, 1.4, 1, .3), ('MIDLAND', 32.00, -102.08, 3.4, 2, .4), ('ODESSA', 31.85, -102.37, 2.4, 2, .3), ('PECOS', 31.42, -103.49, 2.2, 2, .45),
          ('WICHITA', 33.91, -98.49, 1.2, 3, .35), ('PARIS', 33.66, -95.55, 1, 3, .35), ('DALLAS', 32.78, -96.80, 17, 4, .3), ('FTWORTH', 32.75, -97.33, 9, 4, .27), ('DENTON', 33.21, -97.13, 3, 4, .2), ('WACO', 31.55, -97.15, 2, 4, .3),
          ('KILLEEN', 31.12, -97.73, 1.6, 4, .25), ('CORPUS', 27.80, -97.40, 3, 5, .28), ('LAREDO', 27.53, -99.48, 1.2, 5, .3), ('MCALLEN', 26.20, -98.23, 2.6, 5, .25), ('BROWNSV', 25.93, -97.48, 1.3, 5, .15),
          ('AUSTIN', 30.27, -97.74, 7, 6, .27), ('SANANTO', 29.42, -98.49, 9, 6, .3), ('ABILENE', 32.45, -99.73, 1.2, 7, .4), ('SANANGE', 31.46, -100.44, 1, 7, .4), ('SWEETWA', 32.47, -100.41, .6, 7, .4), ('LUBBOCK', 33.58, -101.86, 1.6, 7, .35)]
# kV: ohm/km r and x, uS/km, standard ratings in MVA
LINES = {345: (.037, .37, 4.5, (900, 1200, 1500, 1800, 2200, 2700, 3300, 4000, 5000, 6500, 8000, 10000)), 138: (.09, .48, 3.4, (120, 160, 220, 290, 360, 440, 550, 700, 900, 1200, 1600, 2200, 3000)), 69: (.21, .50, 3.3, (45, 60, 80, 110, 145, 190, 250, 340, 460, 600, 800))}
KM = np.array([111.0, 95.0])


def places(rng, count, urban):
    """(latitude and longitude, city) around the cities, in proportion to a mix of their load and an even spread."""
    weight = np.array([c[3] for c in CITIES]) ** urban
    city = rng.choice(len(CITIES), count, p=weight / weight.sum())
    centre, spread = np.array([[c[1], c[2]] for c in CITIES]), np.array([c[5] for c in CITIES])
    wide = np.where(rng.random(count) < .3, 2.2, 1.0)
    return centre[city] + rng.normal(0, 1, (count, 2)) * (spread[city] * wide)[:, None], city


def lines_between(xy, extra, rng):
    """Neighbours joined to a connected mesh: the shortest tree and ``extra`` more lines per node, short ones first."""
    points = xy * KM + rng.normal(0, .01, xy.shape)
    edges = np.unique(np.sort(np.vstack([Delaunay(points).simplices[:, p] for p in ([0, 1], [1, 2], [0, 2])]), axis=1), axis=0)
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1) + .5
    tree = minimum_spanning_tree(coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(len(xy),) * 2)).tocoo()
    inside = {tuple(sorted(e)) for e in zip(tree.row.tolist(), tree.col.tolist())}
    rest = [k for k in np.argsort(length * rng.uniform(.6, 1.6, len(length))) if tuple(edges[k]) not in inside][:int(extra * len(xy))]
    chosen = np.array(sorted(inside | {tuple(edges[k]) for k in rest}))
    return chosen, (np.linalg.norm(points[chosen[:, 0]] - points[chosen[:, 1]], axis=1) + .5) * 1.15


def build(seed=345, secure=False):
    rng = np.random.default_rng(seed)
    kv, zone, name, where = [], [], [], []
    counter = {}

    def add(level, xy, city):
        counter[city] = counter.get(city, 0) + 1
        kv.append(level), zone.append(CITIES[city][4]), where.append(xy)
        name.append(f'{CITIES[city][0]}{counter[city]}')
        return len(kv) - 1

    branches = []                                   # from, to, r, x, b, kV of the ratings, kind
    ids = {}
    xy69, city69 = places(rng, 1750, .55)
    xy138, city138 = places(rng, 3250, .8)
    # 345 kV at a part of the 138 kV places, spread over the map
    big = np.sort(rng.choice(len(xy138), 430, replace=False, p=(lambda w: w / w.sum())(np.array([CITIES[c][3] for c in city138]) ** -.35)))
    for level, xy, city, extra in ((138, xy138, city138, .33), (69, xy69, city69, .12), (345, xy138[big], city138[big], .75)):
        ids[level] = np.array([add(level, p, c) for p, c in zip(xy, city)])
        r, x, b, _ = LINES[level]
        base = level ** 2 / 100.0
        for (i, j), km in zip(*lines_between(xy, extra, rng)):
            for _circuit in range(2 if level == 345 and rng.random() < .45 else 1):
                branches.append([ids[level][i], ids[level][j], r * km / base, x * km / base, b * km * 1e-6 * base, level, 'line', km])
    for k, i in enumerate(big):
        for _bank in range(2):
            branches.append([ids[345][k], ids[138][i], .0002, .0165, 0, 138, 'auto', 0])
    # one 138/69 kV transformer at about every fifth 69 kV place, to the nearest 138 kV place
    for i in rng.choice(len(xy69), 400, replace=False):
        j = int(np.argmin(np.linalg.norm((xy138 - xy69[i]) * KM, axis=1)))
        branches.append([ids[138][j], ids[69][i], .003, .08, 0, 69, 'auto', 0])

    # ---- load
    total = 85000.0
    city = np.concatenate([city138, city69])
    size = rng.lognormal(0, .8, len(city)) * np.where(np.arange(len(city)) < len(city138), 1.0, .22)
    size[rng.random(len(city)) < .12] = 0
    share = np.array([c[3] for c in CITIES])
    for c in range(len(CITIES)):
        mine = city == c
        size[mine] *= share[c] / share.sum() * total / max(size[mine].sum(), 1e-9)
    load = {int(b): float(p) for b, p in zip(np.concatenate([ids[138], ids[69]]), np.minimum(size, 160)) if p > .5}

    # ---- power plants, each behind its own transformer
    west, south, plain = [7, 8, 9, 23, 24, 25, 26, 10], [17, 18, 19, 20, 3], list(range(len(CITIES)))
    fleet = [('N', 4, (1150, 1300), [3, 15], .95), ('C', 22, (450, 800), plain, .82), ('G', 430, (60, 420), plain, None), ('W', 260, (80, 260), west + west + south, .22), ('S', 230, (50, 230), west + plain, .70)]
    machines = []
    for letter, count, (low, high), cities, output in fleet:
        weight = np.array([share[c] ** (.8 if letter in 'GC' else 0) for c in cities])
        for c in rng.choice(cities, count, p=weight / weight.sum()):
            pmax = float(np.round(rng.uniform(low, high)))
            level = 345 if pmax > 200 else 138
            pool = ids[level][(city138[big] if level == 345 else city138) == c]
            if not len(pool):
                pool = ids[138][city138 == c]
            grid = int(rng.choice(pool))
            bus = add(34.5 if letter in 'WS' else 18.0, where[grid] + .01, c)
            name[bus] = f'{CITIES[c][0][:5]}_{"WND" if letter == "W" else "PV" if letter == "S" else "GEN"}{len(machines) + 1}'
            branches.append([grid, bus, .003 * 100 / pmax, .10 * 100 / pmax, 0, 0, 'unit', pmax * 1.15])
            machines.append([bus, letter, pmax, output])
    demand = sum(load.values())
    given = sum(m[2] * m[3] for m in machines if m[3])
    gas = (demand - given) / sum(m[2] for m in machines if not m[3])
    assert .3 < gas < .95, gas

    # ---- the highest flow at the peak, on windy nights, sunny noons and calm evenings; more circuits where one would not do
    n = len(kv)
    cases = []
    for load_part, wind, sun in ((1.0, None, None), (.5, .95, 0.0), (.7, .9, .9), (.7, .3, .97), (.9, .95, .97), (.98, .05, .2), (.95, .75, .7), (.8, .1, 0.0), (.42, .4, 0.0)):
        power = np.zeros(n)
        for b, p in load.items():
            power[b] -= p * load_part
        output = {'W': wind, 'S': sun}
        thermal = np.zeros(n)
        for b, letter, pmax, usual in machines:
            if letter in 'WS':
                power[b] += pmax * (usual if output[letter] is None else output[letter])
            else:
                thermal[b] = pmax * (usual or gas)
        cases.append(power - thermal * power.sum() / thermal.sum())
    cases = np.array(cases).T
    for _round in range(12):
        f, t = np.array([b[0] for b in branches]), np.array([b[1] for b in branches])
        y = 1 / np.array([b[3] for b in branches])
        matrix = coo_matrix((np.concatenate([y, y, -y, -y]), (np.concatenate([f, t, f, t]), np.concatenate([f, t, t, f]))), shape=(n, n)).tocsc()
        angle = np.vstack([np.zeros((1, cases.shape[1])), splu(matrix[1:, 1:]).solve(cases[1:])])
        top = (np.abs(angle[f] - angle[t]) * y[:, None]).max(axis=1)
        heavy = [k for k, branch in enumerate(branches) if branch[6] != 'unit' and top[k] > {345: 3000, 138: 900, 69: 300}[branch[5]]]
        if not heavy:
            break
        branches += [list(branches[k]) for k in heavy]
    if secure:
        top = np.maximum(top, _after_outages(f, t, y, matrix, angle, top) / 1.08)
    ratings = []
    for branch, mw in zip(branches, top):
        steps = LINES[branch[5]][3] if branch[6] == 'line' else (150, 220, 300, 450, 600, 800, 1100, 1500, 2000, 2600, 3300) if branch[5] == 138 else (50, 75, 100, 150, 225, 300, 450, 600, 800)
        ratings.append(branch[7] if branch[6] == 'unit' else next((s for s in steps if s >= 1.12 * mw), 1.2 * mw))
    return dict(kv=kv, zone=zone, name=name, branches=branches, ratings=ratings, load=load, machines=machines, gas=gas)


def _after_outages(f, t, y, matrix, angle, top):
    """The highest flow on every branch in the operating points after any single outage that leaves the network in one piece."""
    solver, flow = splu(matrix[1:, 1:]), (angle[f] - angle[t]) * y[:, None]
    for start in range(0, len(f), 256):
        lost = np.arange(start, min(start + 256, len(f)))
        inject = np.zeros((matrix.shape[0], len(lost)))
        inject[f[lost], lost - start], inject[t[lost], lost - start] = 1.0, -1.0
        moved = np.vstack([np.zeros((1, len(lost))), solver.solve(inject[1:])])
        share = (moved[f] - moved[t]) * y[:, None]
        left = 1 - share[lost, lost - start]
        whole = np.flatnonzero(left > 1e-6)
        if not len(whole):
            continue
        share = share[:, whole] / left[whole]
        share[lost[whole], np.arange(len(whole))] = 0
        for case in range(flow.shape[1]):
            top = np.maximum(top, np.abs(flow[:, case][:, None] + share * flow[lost[whole], case]).max(axis=1))
    return top


def raw(case):
    lines = ['0, 100.0, 34, 0, 1, 60.0 / synthetic test case', 'SYNTHETIC TEXAS-STYLE TEST CASE, NOT ERCOT DATA', '']
    swing = max((m for m in case['machines'] if m[1] == 'G'), key=lambda m: m[2])[0]
    kind = {m[0]: 3 if m[0] == swing else 2 for m in case['machines']}
    number = lambda i: 1000 + int(i)  # noqa: E731
    end = lambda now, following: lines.append(f'0 / END OF {now} DATA, BEGIN {following} DATA')  # noqa: E731
    for i, (kv, zone, name) in enumerate(zip(case['kv'], case['zone'], case['name'])):
        lines.append(f"{number(i)},'{name[:12]:<12}',{kv:.4f},{kind.get(i, 1)},{zone + 1},{zone + 1},1,1.00000,0.0000,1.1,0.9,1.1,0.9")
    end('BUS', 'LOAD')
    for b, p in case['load'].items():
        lines.append(f"{number(b)},'1',1,{case['zone'][b] + 1},{case['zone'][b] + 1},{p:.3f},{p * .2:.3f},0,0,0,0,1,1,0,0,0,0,''")
    end('LOAD', 'FIXED SHUNT'), end('FIXED SHUNT', 'GENERATOR')
    for b, letter, pmax, output in case['machines']:
        p = pmax * (output or case['gas'])
        lines.append(f"{number(b)},'{letter}1',{p:.3f},0,{pmax * .4:.1f},{-pmax * .4:.1f},1.0,0,{pmax * 1.1:.1f},0,0.2,0,0,1,1,100,{pmax:.1f},0,1,1,0,1,0,1,0,1,{1 if letter == 'W' else 4 if letter == 'S' else 0},1.0")
    end('GENERATOR', 'BRANCH')
    circuits, transformers = {}, []
    for (f, t, r, x, b, _level, what, km), rating in zip(case['branches'], case['ratings']):
        key = (min(f, t), max(f, t))
        circuits[key] = ckt = circuits.get(key, 0) + 1
        if what == 'line':
            rates = ','.join([f'{rating:.1f}'] * 3 + ['0.0'] * 9)
            lines.append(f"{number(f)},{number(t)},'{ckt}',{r:.6f},{x:.6f},{b:.6f},'',{rates},0,0,0,0,1,1,{km / 1.609:.2f},1,1.0")
        else:
            transformers += [f"{number(f)},{number(t)},0,'{ckt}',1,1,1,0,0,2,'',1,1,1.0,0,1,0,1,0,1,'',0", f'{r:.6f},{x:.6f},100.0', f"1.0,0,0,{','.join([f'{rating:.1f}'] * 3 + ['0.0'] * 9)},0,0,1.1,0.9,1.1,0.9,33,0,0,0,0", '1.0,0']
    end('BRANCH', 'SYSTEM SWITCHING DEVICE'), end('SYSTEM SWITCHING DEVICE', 'TRANSFORMER')
    lines += transformers
    end('TRANSFORMER', 'AREA')
    lines += [f"{k + 1},{number(swing) if k == case['zone'][swing] else 0},0,10,'{z}'" for k, z in enumerate(ZONES)]
    end('AREA', 'TWO-TERMINAL DC')
    lines.append('0 / END OF TWO-TERMINAL DC DATA')
    lines.append('Q')
    return '\r\n'.join(lines) + '\r\n'


if __name__ == '__main__':
    made = build(secure='--n-1' in sys.argv)
    with open(sys.argv[1], 'w', newline='') as out:
        out.write(raw(made))
    print(f"{len(made['kv'])} buses, {len(made['branches'])} branches, {len(made['machines'])} machines, {sum(made['load'].values()):.0f} MW load, gas at {made['gas']:.2f}")
