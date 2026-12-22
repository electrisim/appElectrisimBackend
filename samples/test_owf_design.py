# -*- coding: utf-8 -*-
"""Offshore wind farm design (owf_design_electrisim.py): input checks, site geometry, equipment data, sizing and complete designs.

Run: python samples/test_owf_design.py [part ...]     parts: input geometry library network cancel small ring direct sites us60 two
Without arguments: the fast parts and 'small'. The complete designs need OptiWindNet (see array_cables_electrisim.worker_python)
and are skipped without it; each takes one to three minutes, so run them side by side.
"""
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import numpy as np  # noqa: E402
import array_cables_electrisim as array_study  # noqa: E402
import owf_design_electrisim as owf  # noqa: E402
import owf_geometry as geo  # noqa: E402
import owf_library as lib  # noqa: E402
from owf_site import request  # noqa: E402

FAILED = []
REQUIRED = ('pq', 'uq', 'load_flow', 'ampacity', 'short_circuit', 'stability')


def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + (f'   {detail}' if detail else ''), flush=True)
    if not ok:
        FAILED.append(name)


def refuses(name, change, words):
    raw = request(10)
    change(raw)
    try:
        owf.clean(raw)
        text = 'accepted'
    except owf.InputError as exc:
        text = str(exc)
    check(f'refused: {name}', words.lower() in text.lower(), text)


def part_input():
    ctx = owf.clean(request(60))
    check('defaults', ctx['installed_mw'] == 900 and ctx['export_voltages'] == [220.0, 275.0] and ctx['station_counts'] == [1])
    check('minimum short-circuit power covers the farm', ctx['grid']['s_sc_min_mva'] >= 5 * 900 and ctx['grid']['s_sc_max_mva'] >= ctx['grid']['s_sc_min_mva'])
    refuses('three turbines', lambda r: r['site'].update(turbines=r['site']['turbines'][:3]), 'four turbines')
    refuses('no connection point', lambda r: r['site'].pop('grid_point'), 'connection point')
    refuses('same id twice', lambda r: r['site']['turbines'][1].update(id='t0'), 'same id')
    refuses('text as a rating', lambda r: r['turbine'].update(p_mw='big'), 'Turbine rating')
    refuses('infinite price', lambda r: r.update(economics={'price_eur_mwh': 'inf'}), 'price')
    refuses('Q min above Q max', lambda r: r['grid_code'].update(pq={'p_pu': [0, 1], 'q_min_pu': [0.3, 0], 'q_max_pu': [0.1, 0]}), 'Q min above')
    refuses('columns of different length', lambda r: r['grid_code'].update(uq={'u_pu': [1, 1.1], 'q_min_pu': [0], 'q_max_pu': [0, 0]}), 'same number')
    refuses('unknown voltage', lambda r: r.update(options={'array_voltages': [45]}), 'not available')
    refuses('weakest above strongest grid', lambda r: r['grid'].update(s_sc_min_mva=9000, s_sc_max_mva=8000), 'above the maximum')
    refuses('corridor of one point', lambda r: r['site'].update(corridors=[{'kind': 'line', 'coords': [[55, 17]]}]), 'too few')
    refuses('401 turbines', lambda r: r.update(site=request(401)['site']), 'turbines')
    for raw in (None, [], {'site': []}, {'site': {'turbines': 'x'}}):
        out = owf.owf_design_study(raw)
        check(f'request {raw!r} gives a message', bool(out.get('error')), out.get('error', ''))


def part_geometry():
    square = lambda x, y, a: np.array([[x - a, y - a], [x + a, y - a], [x + a, y + a], [x - a, y + a]], float)
    straight, _ = geo.route((0, 0), (10000, 0))
    check('free route is straight', abs(geo.length(straight) - 10000) < 1)
    path, notes = geo.route((0, 0), (10000, 0), exclusions=[square(5000, 0, 1000)])
    shortest = 2 * math.hypot(4000, 1000) + 2000
    check('route goes around a zone', shortest - 1 <= geo.length(path) <= shortest * 1.03 and not notes, f'{geo.length(path):.0f} m, shortest {shortest:.0f} m')
    mid = np.concatenate([np.linspace(a, b, 200) for a, b in zip(path[:-1], path[1:])])
    check('route stays out of the zone', not geo.inside(mid, square(5000, 0, 990)).any())
    corridor = np.array([[0, -200], [200, -200], [200, 5000], [9800, 5000], [9800, -200], [10000, -200], [10000, 5400], [0, 5400]], float)
    path, notes = geo.route((100, 0), (9900, 0), corridors=[corridor])
    check('route follows a corridor', geo.length(path) > 18000, f'{geo.length(path):.0f} m')
    path, _ = geo.route((0, 0), (10000, 0), line=[(9000, 3000), (1000, 3000)])
    check('drawn route is followed from the near end', len(path) == 4 and path[1][0] == 1000)
    turbines = [(x, y) for x in range(0, 9000, 1500) for y in range(0, 9000, 1500)]
    sites = np.asarray(geo.substation_sites(turbines, [15] * len(turbines), 2, towards=(4000, -40000)))
    gap = min(np.hypot(*(np.asarray(t) - s)) for t in turbines for s in sites)
    check('two substations between the turbines', len(sites) == 2 and gap > 300, f'nearest turbine {gap:.0f} m')


def part_library():
    env = lib.env_key(lib.ENVIRONMENT)
    rows = [lib.sea_cable(220.0, 'copper', a, env) for a in (800, 1000, 1200)]
    amps = [r['max_i_ka'] for r in rows]
    check('rating grows with the conductor', amps == sorted(amps) and 0.7 < amps[0] < amps[-1] < 1.4, f'{[round(1000 * a) for a in amps]} A')
    both = [lib.sea_cable(220.0, m, 1000, env)['max_i_ka'] for m in ('copper', 'aluminium')]
    check('copper above aluminium', 1.1 < both[0] / both[1] < 1.35, f'{both[0] / both[1]:.2f}')
    warm = lib.sea_cable(220.0, 'copper', 1000, lib.env_key({k: v + (10 if 'temp' in k else 0) for k, v in lib.ENVIRONMENT.items()}))['max_i_ka']
    check('warm seabed lowers the rating', warm < both[0])
    one, three = (lib.land_cable(220.0, 'aluminium', 1600, env, circuits=n)['max_i_ka'] for n in (1, 3))
    check('neighbouring circuits lower the rating', three < one, f'{1000 * one:.0f} -> {1000 * three:.0f} A')
    c = lib.sea_cable(220.0, 'copper', 1000, env)
    q = 2 * math.pi * 50 * c['c_nf_per_km'] * 1e-9 * 220e3 ** 2 / 1e6
    check('charging of a 220 kV cable', 2.0 < q < 4.0, f'{q:.2f} Mvar/km')
    check('hot conductor has more resistance', lib.resistance_factor(1.0) > lib.resistance_factor(0.2))


def part_cancel():
    stop = threading.Event()
    stop.set()
    check('stopped before the start', owf.owf_design_study(request(12), cancel_event=stop) is None)
    if not have_solver('cancel'):
        return
    stop, said = threading.Event(), []

    def progress(_kind, text):
        said.append(text)
        if 'candidate 1' in text:
            stop.set()
    t0 = time.time()
    out = owf.owf_design_study(request(12), progress, stop)
    check('stopped during the sizing', out is None and 'candidate 1' in said[-1], f'{time.time() - t0:.0f} s')


def have_solver(name):
    if array_study.worker_python():
        return True
    print(f'skip  {name}: OptiWindNet is not installed')
    return False


def design(name, raw, **expected):
    """A complete design: every calculated requirement met, and the parts of the result agree with each other."""
    if not have_solver(name):
        return None
    t0, stage = time.time(), []
    out = owf.owf_design_study(raw, lambda _k, text: stage.append(f'      {time.time() - t0:4.0f} s  {text}'))
    print(f'----  {name}: {time.time() - t0:.0f} s')
    if out.get('error'):
        check(f'{name}: runs', False, out['error'])
        return None
    print('\n'.join(stage))
    json.dumps(out, allow_nan=False)
    checks, d, s = out['checks'], out['design'], out['summary']
    check(f'{name}: requirements', all(checks[k]['status'] == 'pass' for k in REQUIRED), ', '.join(f'{k} {v["status"]}' for k, v in checks.items()))
    check(f'{name}: nothing failed', all(v['status'] != 'fail' for v in checks.values()))
    installed = len(raw['site']['turbines']) * raw['turbine']['p_mw']
    delivered = checks['load_flow']['p_poc_mw']
    check(f'{name}: delivered power', 0.93 * installed < delivered < installed, f'{delivered:.1f} of {installed:g} MW')
    check(f'{name}: cost adds up', abs(sum(out['capex'].values()) - out['capex_total']) < 0.01 * out['capex_total'], f'{out["capex_total"] / 1000:.0f} MEUR')
    drawn = out['network']['operating_point']
    check(f'{name}: drawn network at the same point', abs(drawn['p_mw'] - delivered) < 0.5 and abs(drawn['q_mvar']) < 1, str(drawn))
    names = [e['name'] for e in out['network']['elements'].values()] if isinstance(out['network']['elements'], dict) else [e['name'] for e in out['network']['elements']]
    check(f'{name}: names are unique', len(set(names)) == len(names), f'{len(names)} elements')
    chosen = [r for r in out['alternatives'] if r.get('chosen')]
    check(f'{name}: one option chosen', len(chosen) == 1 and len(out['alternatives']) >= 1)
    for key, value in expected.items():
        check(f'{name}: {key} {value}', d.get(key) == value, str(d.get(key)))
    print('      ' + json.dumps({k: v for k, v in s.items() if not isinstance(v, (list, dict))})[:600])
    return out


def part_small():
    design('small', request(16, grid={'kv': 132}, shore_km=18, land_km=3, grid_km=0, options={'array_voltages': [33, 66], 'export_voltages': [132, 220]}))


def part_ring():
    design('ring', request(24, options={'topology': 'ringed'}))


def part_direct():
    design('direct', request(40, p_mw=12, grid={'kv': 220}, shore_km=25, land_km=5, grid_km=0))


def part_sites():
    """Corridor, exclusion zone and a given substation; no landfall or onshore substation on the map."""
    raw = request(24)
    s = raw['site']
    lat, lng = s['landfall']['lat'], s['landfall']['lng']
    top = min(t['lat'] for t in s['turbines'])
    zone = [[top - 0.10, lng - 0.05], [top - 0.10, lng + 0.05], [top - 0.16, lng + 0.05], [top - 0.16, lng - 0.05]]
    s['exclusions'] = [{'name': 'Anchorage', 'coords': zone}]
    s['substations'] = [{'id': 'oss', 'name': 'OSS', 'lat': top - 0.02, 'lng': lng}]
    s['corridors'] = [{'name': 'Shore', 'kind': 'line', 'use': 'land', 'coords': [[lat, lng], [(lat + s['onshore_substation']['lat']) / 2, lng + 0.03], [s['onshore_substation']['lat'], lng]]}]
    out = design('sites', raw)
    if not out:
        return
    sea = next(r for r in out['routes'] if r['use'] == 'sea')
    plane = geo.Plane([(t['lat'], t['lng']) for t in s['turbines']])
    line = np.array([plane.xy(*p) for p in sea['coords']])
    mid = np.concatenate([np.linspace(a, b, 300) for a, b in zip(line[:-1], line[1:])])
    middle = np.mean(zone, axis=0)
    shrunk = [[middle[0] + 0.98 * (p[0] - middle[0]), middle[1] + 0.98 * (p[1] - middle[1])] for p in zone]
    check('sites: sea cable avoids the zone', not geo.inside(mid, plane.polygon(shrunk)).any())
    check('sites: given substation is used', [x['id'] for x in out['layout']['stations']] == ['oss'])
    check('sites: land cable follows the drawn route', any(abs(p[1] - lng - 0.03) < 1e-4 for r in out['routes'] if r['use'] == 'land' for p in r['coords']))


def part_us60():
    raw = request(50, grid={'kv': 345}, shore_km=40)
    raw['frequency'] = 60
    out = design('us60', raw)
    if out:
        check('us60: network at 60 Hz', out['network']['frequency'] == 60)


def part_two():
    design('two', request(94))


PARTS = {k[5:]: v for k, v in list(globals().items()) if k.startswith('part_')}
FAST = ('input', 'geometry', 'library', 'cancel', 'small')

if __name__ == '__main__':
    for part in sys.argv[1:] or FAST:
        PARTS[part]()
    print(f'\n{len(FAILED)} failed' + (': ' + ', '.join(FAILED) if FAILED else ''))
    sys.exit(1 if FAILED else 0)
