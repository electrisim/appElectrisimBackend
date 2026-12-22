# -*- coding: utf-8 -*-
"""Design of the electrical system of an offshore wind farm, from the turbines to the TSO's connection point.

    owf_design_study(raw, progress, cancel_event) -> result dict, {'error': message} or None (cancelled)

1. clean()        checks the request and fills in defaults
2. routes, sites  offshore substations (unless given), sea, land and grid cable routes (owf_geometry)
3. array cables   one OptiWindNet layout per array voltage and number of substations (array_cables_electrisim)
4. options        all export systems, ranked by life-cycle cost (owf_sizing)
5. sizing         reactive compensation of the best candidates from load flows at the corners of the requirement
6. checks         the chosen design run through Electrisim's own studies (owf_checks)

The result holds the design, the alternatives, the checks, costs, and the network as an Electrisim payload with
drawing hints, from which the frontend makes the diagram.
"""
from __future__ import annotations

import concurrent.futures
import json
import math

import numpy as np

import array_cables_electrisim as array_study
import owf_geometry as geo
import owf_library as lib
import owf_sizing as sizing
from array_cables_electrisim import InputError, _flag, _list, _node, _number, _polygons
from owf_network import Plant, build, default_q_curve

MAX_LAYOUTS = 4
MAX_CANDIDATES = 3
FINE_LEVELS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0]


# --------------------------------------------------------------------------------------------- request

def _dict(raw, key):
    value = raw.get(key)
    return value if isinstance(value, dict) else {}


def _choices(value, allowed, default, what):
    if value in (None, '', []):
        return list(default)
    out = []
    for v in value if isinstance(value, list) else [value]:
        try:
            v = type(allowed[0])(v)
        except (TypeError, ValueError):
            raise InputError(f'Unknown value for {what}.')
        if v not in allowed:
            raise InputError(f'{what}: {v} is not available. Choose from {", ".join(f"{a:g}" if isinstance(a, float) else str(a) for a in allowed)}.')
        if v not in out:
            out.append(v)
    return out


def _point(raw, what, required=False):
    if not isinstance(raw, dict) or raw.get('lat') in (None, ''):
        if required:
            raise InputError(f'{what} is missing. Place it on the map.')
        return None
    return {'name': str(raw.get('name') or what)[:80], 'lat': _number(raw.get('lat'), f'Latitude of the {what}', -84, 84),
            'lng': _number(raw.get('lng'), f'Longitude of the {what}', -180, 180)}


def _requirement(raw):
    """Corners (P pu, U pu, Q min pu, Q max pu) from the P-Q and U-Q tables of the grid code."""
    def table(t, x, lo, hi, what):
        rows = t.get(x) if isinstance(t, dict) else None
        if not rows:
            return []
        if not all(isinstance(t.get(k), list) and len(t[k]) == len(rows) for k in (lo, hi)) or len(rows) > 40:
            raise InputError(f'The {what} requirement needs the same number of values in every column (at most 40).')
        out = []
        for a, b, c in zip(rows, t[lo], t[hi]):
            a, b, c = _number(a, what, 0, 2), _number(b, what, -2, 2), _number(c, what, -2, 2)
            if b > c:
                raise InputError(f'The {what} requirement has Q min above Q max at {a:g} pu.')
            out.append((a, b, c))
        return sorted(out)
    pq = table(raw.get('pq'), 'p_pu', 'q_min_pu', 'q_max_pu', 'P-Q')
    uq = table(raw.get('uq'), 'u_pu', 'q_min_pu', 'q_max_pu', 'U-Q')
    for p, _lo, _hi in pq:
        if p > 1.0001:
            raise InputError('The P-Q requirement goes beyond the installed power (P above 1 pu).')
    for u, _lo, _hi in uq:
        if not 0.8 <= u <= 1.2:
            raise InputError('The voltages of the U-Q requirement must be between 0.8 and 1.2 pu.')
    corners = [(p, 1.0, lo, hi) for p, lo, hi in pq] + [(1.0, u, lo, hi) for u, lo, hi in uq]
    return pq, uq, list(dict.fromkeys(corners))


def clean(raw):
    """The request with numbers checked and defaults filled in. Raises InputError."""
    raw = raw if isinstance(raw, dict) else {}
    site, tb, grid, code = (_dict(raw, k) for k in ('site', 'turbine', 'grid', 'grid_code'))
    opt, eco, wind = (_dict(raw, k) for k in ('options', 'economics', 'wind'))
    p_mw = _number(tb.get('p_mw'), 'Turbine rating (MW)', 0.5, 50, default=15)
    sn = _number(tb.get('sn_mva'), 'Turbine converter rating (MVA)', p_mw * 0.9, 100, default=round(p_mw * 1.17, 2))
    curve = []
    for row in _list(tb.get('q_curve'), 'points of the reactive capability', 40):
        r = {k: _number(row.get(k), f'Reactive capability ({k})', None, None) for k in ('p_mw', 'q_min_mvar', 'q_max_mvar')}
        if r['q_min_mvar'] > r['q_max_mvar']:
            raise InputError('The reactive capability of the turbine has Q min above Q max.')
        curve.append(r)
    curve = sorted(curve, key=lambda r: r['p_mw']) if len(curve) >= 2 else default_q_curve(p_mw)
    turbine = {'p_mw': p_mw, 'sn_mva': sn, 'lv_kv': _number(tb.get('lv_kv'), 'Generator voltage (kV)', 0.3, 15, default=0.69),
               'ik_pu': _number(tb.get('ik_pu'), 'Short-circuit current of the turbine (pu)', 0, 6, default=1.1), 'q_curve': curve}
    turbines = []
    for t in _list(site.get('turbines'), 'turbines', array_study.MAX_TURBINES):
        node = _node(t, 'Turbine')
        node['p_mw'] = p_mw
        turbines.append(node)
    if len(turbines) < 4:
        raise InputError('The wind farm needs at least four turbines. Place them on the map or fill an area with them.')
    stations = [_node(s, 'Offshore substation') for s in _list(site.get('substations'), 'offshore substations', 4)]
    ids = [n['id'] for n in turbines + stations]
    if len(set(ids)) != len(ids):
        raise InputError('Two elements of the map have the same id.')
    corridors = []
    for i, c in enumerate(_list(site.get('corridors'), 'cable corridors', array_study.MAX_POLYGONS), 1):
        line = c.get('kind') == 'line'
        coords = c.get('coords')
        if not isinstance(coords, list) or not (2 if line else 3) <= len(coords) <= array_study.MAX_VERTICES:
            raise InputError(f'Cable corridor {i} has too few or too many points.')
        points = []
        for p in coords:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise InputError(f'The points of cable corridor {i} must be [latitude, longitude] pairs.')
            points.append([_number(p[0], 'Latitude', -84, 84), _number(p[1], 'Longitude', -180, 180)])
        corridors.append({'name': str(c.get('name') or f'Corridor {i}')[:80], 'line': line, 'coords': points,
                          'use': c.get('use') if c.get('use') in ('sea', 'land', 'grid') else 'any'})
    installed = p_mw * len(turbines)
    pq, uq, corners = _requirement(code)
    env = {k: _number(_dict(raw, 'environment').get(k), k.replace('_', ' '), 0.01 if 'temp' not in k else -5, 200, default=v)
           for k, v in lib.ENVIRONMENT.items()}
    costs = {k: _number(_dict(raw, 'costs').get(k), f'Cost {k}', 0, 1e7, default=v) for k, v in lib.COSTS.items()}
    kv = _number(grid.get('kv'), 'Grid voltage (kV)', 60, 800, default=400)
    level = math.sqrt(3) * kv * (31.5 if kv < 160 else 40.0 if kv < 300 else 50.0)          # typical breaking capacity of the grid
    s_max = _number(grid.get('s_sc_max_mva'), 'Maximum short-circuit power (MVA)', 50, 3e5, default=round(0.8 * level, -2))
    s_min = _number(grid.get('s_sc_min_mva'), 'Minimum short-circuit power (MVA)', 20, 3e5, default=round(min(s_max, max(0.2 * level, 5 * installed)), -2))
    if s_min > s_max:
        raise InputError('The minimum short-circuit power of the grid is above the maximum.')
    metals = ('copper', 'aluminium')
    ctx = {
        'frequency': _number(raw.get('frequency'), 'Frequency (Hz)', 49, 61, default=50),
        'turbines': turbines, 'given_stations': stations, 'turbine': turbine, 'installed_mw': installed,
        'landfall': _point(site.get('landfall'), 'landfall'), 'onshore': _point(site.get('onshore_substation'), 'onshore substation'),
        'poc': _point(site.get('grid_point'), 'grid connection point'),
        'areas': _polygons(site.get('areas'), 'wind farm areas'), 'exclusions': _polygons(site.get('exclusions'), 'exclusion zones'),
        'corridors': corridors,
        'grid': {'kv': kv, 's_sc_max_mva': s_max, 's_sc_min_mva': s_min, 'rx': _number(grid.get('rx'), 'R/X of the grid', 0.01, 2, default=0.1),
                 'x0x': _number(grid.get('x0x'), 'X0/X of the grid', 0.1, 10, default=1.0)},
        'code_name': str(code.get('name') or 'User-defined')[:120], 'pq': pq, 'uq': uq, 'requirement': corners,
        'frt': {'residual_pu': _number(_dict(code, 'frt').get('residual_pu'), 'Residual voltage of the fault', 0, 0.9, default=0),
                'duration_s': _number(_dict(code, 'frt').get('duration_s'), 'Fault duration (s)', 0.02, 1, default=0.15),
                'curve': str(_dict(code, 'frt').get('curve') or '0,0\n0.15,0\n1.5,0.85\n3,0.9')[:500]},
        'step_limit_pct': _number(code.get('voltage_step_pct'), 'Permitted voltage step (%)', 0.5, 10, default=3),
        'harmonic_set': str(code.get('harmonic_set') or 'iec')[:40],
        'array_voltages': _choices(opt.get('array_voltages'), [33.0, 66.0, 132.0], [66.0], 'Array voltage (kV)'),
        'export_voltages': _choices(opt.get('export_voltages'), sorted({132.0, 220.0, 275.0, 400.0} | ({kv} if kv <= 400 else set())),
                                    [220.0, 275.0] if kv > 291 else [220.0] if kv > 233 else [kv], 'Export voltage (kV)'),
        'array_material': _choices(opt.get('array_material'), metals, ['aluminium'], 'Array cable conductor')[0],
        'sea_materials': _choices(opt.get('sea_materials'), metals, metals, 'Submarine cable conductor'),
        'landfall_materials': _choices(opt.get('landfall_materials'), metals, metals, 'Landfall cable conductor'),
        'land_materials': _choices(opt.get('land_materials'), metals, metals, 'Land cable conductor'),
        'topology': _choices(opt.get('topology'), ('radial', 'branched', 'ringed'), ['radial'], 'Array topology')[0],
        'circuits_per_station': _choices(opt.get('circuits_per_station'), [1, 2, 3, 4, 5, 6], [1, 2, 3, 4], 'Export circuits per substation'),
        'min_grid_circuits': int(_number(opt.get('min_grid_circuits'), 'Smallest number of grid connection circuits', 1, 6, default=1)),
        'filter': _choices(opt.get('harmonic_filter'), ('auto', 'none'), ['auto'], 'Harmonic filter')[0],
        'trafo_factors': _choices(opt.get('transformer_factors'), [1.0, 1.25, 1.5, 2.0], [1.0, 1.25, 1.5], 'Transformer rating factor'),
        'array_rating_factor': _number(opt.get('array_rating_factor'), 'Array cable rating factor', 0.3, 1.2, default=0.9),
        'max_per_string': opt.get('max_turbines_per_string'),
        'loading_limit': _number(opt.get('max_cable_loading_pct'), 'Maximum cable loading (%)', 50, 100, default=97) / 100.0,
        'statcom_margin': 1 + _number(opt.get('statcom_margin_pct'), 'STATCOM margin (%)', 0, 100, default=5) / 100.0,
        'statcom_min_mvar': _number(opt.get('statcom_min_mvar'), 'Smallest STATCOM per circuit (Mvar)', 0, 500, default=0),
        'q_shares': [s for s in (1.0, 0.75, 0.5, 0.25, 0.0)
                     if s <= _number(opt.get('max_turbine_q_pct'), 'Reactive power used from the turbines (%)', 0, 100, default=100) / 100 + 1e-9],
        'length_allowance_pct': _number(opt.get('length_allowance_pct'), 'Cable length allowance (%)', 0, 50, default=3),
        'landfall_km': _number(opt.get('landfall_km'), 'Length of the landfall drilling (km)', 0, 5, default=1.0),
        'data_set': _choices(opt.get('failure_data'), ('tso', 'cigre', 'lowest'), ['tso'], 'Failure data')[0],
        'env': env, 'costs': costs,
        'checks': {k: _flag(_dict(raw, 'checks').get(k, True)) for k in ('pq', 'uq', 'short_circuit', 'stability', 'harmonics')},
        'trafo_wt': None,
    }
    ctx['overrides'] = {k: None if site.get(k) in (None, '') else _number(site[k], f'{k.replace("_", " ")}', 0, 500)
                        for k in ('sea_km', 'land_km', 'grid_km')}
    if ctx['poc'] is None and ctx['overrides']['sea_km'] is None:
        raise InputError('The grid connection point is missing. Place it on the map or enter the cable lengths.')
    ctx['eco'] = sizing.Economics(
        {'price_eur_mwh': _number(eco.get('price_eur_mwh'), 'Energy price (EUR/MWh)', 0, 1000, default=75),
         'discount_pct': _number(eco.get('discount_pct'), 'Discount rate (%)', 0, 30, default=6),
         'years': _number(eco.get('years'), 'Lifetime (years)', 1, 60, default=30),
         'opex_pct': _number(eco.get('opex_pct'), 'Operation and maintenance (% of the investment per year)', 0, 20, default=1.5)},
        {'mean_ms': _number(wind.get('mean_ms'), 'Mean wind speed (m/s)', 3, 15, default=9.5), 'k': _number(wind.get('k'), 'Weibull k', 1, 5, default=2.2),
         'cut_in': _number(wind.get('cut_in'), 'Cut-in wind speed', 1, 6, default=3), 'rated': _number(wind.get('rated'), 'Rated wind speed', 7, 20, default=11),
         'cut_out': _number(wind.get('cut_out'), 'Cut-out wind speed', 15, 40, default=25),
         'other_losses_pct': _number(wind.get('other_losses_pct'), 'Wake and availability losses (%)', 0, 60, default=12)})
    count = opt.get('substations')
    auto = [1] if installed <= 900 else [1, 2] if installed <= 1600 else [2, 3]
    ctx['station_counts'] = [len(stations)] if stations else _choices(count, [1, 2, 3, 4], auto, 'Number of offshore substations')
    return ctx


# --------------------------------------------------------------------------------------------- site

def site_plan(ctx):
    """Routes and lengths on land, and the cable layouts to calculate."""
    points = [(t['lat'], t['lng']) for t in ctx['turbines']]
    plane = ctx['plane'] = geo.Plane(points)
    at = lambda p: None if p is None else plane.xy(p['lat'], p['lng'])
    exclusions = [plane.polygon(p['coords']) for p in ctx['exclusions']]
    allowance = 1 + ctx['length_allowance_pct'] / 100.0
    poc, onshore, landfall = at(ctx['poc']), at(ctx['onshore']), at(ctx['landfall'])
    notes, routes = [], []

    def corridor(use):
        rows = [c for c in ctx['corridors'] if c['use'] in (use, 'any')]
        polygons = [plane.polygon(c['coords']) for c in rows if not c['line']]
        lines = [plane.polygon(c['coords']) for c in ctx['corridors'] if c['line'] and c['use'] == use]
        return polygons, lines[0] if lines else None

    def way(a, b, use, name):
        polygons, line = corridor(use)
        path, msg = geo.route(a, b, polygons, exclusions, line)
        notes.extend(m for m in msg if m not in notes)
        km = geo.length(path) / 1000.0 * allowance
        override = ctx['overrides'][f'{use}_km']
        if override is not None:
            km = override
        routes.append({'use': use, 'name': name, 'km': round(km, 3), 'coords': [plane.latlng(p) for p in path]})
        return km
    over = ctx['overrides']
    end = onshore if onshore is not None else poc                          # end of the export cable
    ctx['land_km'] = way(landfall, end, 'land', 'Land cable route') if landfall is not None and end is not None else over['land_km'] or 0.0
    if onshore is not None and poc is not None:
        ctx['grid_km'] = way(onshore, poc, 'grid', 'Grid connection route')
    else:
        ctx['grid_km'] = over['grid_km'] or 0.0
    ctx['has_landfall'] = ctx['landfall_km'] > 0
    target = landfall if landfall is not None else end                     # where the submarine cables go
    xy = np.array([plane.xy(*p) for p in points])
    ctx['target'], ctx['way'], ctx['routes'], ctx['notes'] = target, way, routes, notes
    areas = [plane.polygon(p['coords']) for p in ctx['areas']]
    plans = []
    for count in ctx['station_counts']:
        if ctx['given_stations']:
            stations = [dict(s) for s in ctx['given_stations']]
        else:
            sites = geo.substation_sites(xy, [t['p_mw'] for t in ctx['turbines']], count, target, exclusions, areas)
            stations = []
            for i, p in enumerate(sites):
                lat, lng = plane.latlng(p)
                stations.append({'id': f'owf_station_{i + 1}', 'name': f'OSS {i + 1}', 'lat': lat, 'lng': lng})
        station_routes = []
        for s in stations:
            if target is None:
                s['sea_km'] = over['sea_km']
                continue
            before = len(routes)
            s['sea_km'] = max(way(plane.xy(s['lat'], s['lng']), target, 'sea', f'Submarine cable route {s["name"]}'), 0.05)
            station_routes += routes[before:]
            del routes[before:]
        plans.append((stations, station_routes))
    return plans


def array_layouts(ctx, plans, report, cancel_event):
    """One OptiWindNet layout per array voltage and set of substations, with electrical data."""
    env, f = lib.env_key(ctx['env']), ctx['frequency']
    jobs = [(kv, stations, routes) for stations, routes in plans for kv in ctx['array_voltages']][:MAX_LAYOUTS]

    def run(job):
        kv, stations, _ = job
        sections = lib.ARRAY_SETS[int(kv)][0 if ctx['array_material'] == 'copper' else 1]
        cables = [lib.sea_cable(kv, ctx['array_material'], a, env, 1, 'array', f) for a in sections]
        cables = [{**c, 'kind': 'array'} for c in cables]
        feeders = None
        result = array_study.array_cables_study({
            'turbines': ctx['turbines'],
            'substations': [{**s, 'max_feeders': feeders,
                             'max_mw': None if len(stations) == 1 else math.ceil(1.12 * ctx['installed_mw'] / len(stations))} for s in stations],
            'areas': ctx['areas'], 'exclusions': ctx['exclusions'], 'topology': ctx['topology'], 'ring_backup': ctx['topology'] == 'ringed',
            'balanced': True, 'method': 'fast', 'time_limit_s': 5, 'voltage_kv': kv, 'power_factor': 0.95,
            'rating_factor': ctx['array_rating_factor'], 'max_turbines_per_string': ctx['max_per_string'],
            'length_allowance_pct': ctx['length_allowance_pct'], 'extra_per_end_m': 60,
            'cables': [{'name': c['name'], 'max_i_ka': c['max_i_ka'], 'r_ohm_per_km': c['r_ohm_per_km'],
                        'cost_per_km': lib.cable_cost(ctx['costs'], c)} for c in cables]}, None, cancel_event)
        return result, cables

    out, problems = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, jobs))
    for (kv, stations, routes), (result, cables) in zip(jobs, results):
        if result is None:
            return None
        if result.get('error'):
            problems.append(f'{kv:g} kV: {result["error"]}')
            continue
        by_id = {r['id']: r for r in result['substations']}
        rows = [{**s, 'mw': by_id[s['id']]['mw'], 'strings': by_id[s['id']]['strings']} for s in stations if s['id'] in by_id]
        rows = [s for s in rows if s['mw'] > 0]
        w = 2 * math.pi * f
        charging = sum(w * cables[s['cable']]['c_nf_per_km'] * 1e-9 * s['length_km'] * kv ** 2 for s in result['sections'])
        out.append({**result, 'index': len(out), 'kv': kv, 'cables': cables, 'stations': rows, 'routes': routes, 'charging_mvar': charging})
    if not out:
        raise InputError('No array cable layout was found. ' + ' '.join(problems))
    ctx['notes'] += [f'Array layout skipped, {p}' for p in problems]
    return out


# --------------------------------------------------------------------------------------------- study

def owf_design_study(raw, progress=None, cancel_event=None):
    try:
        return _study(raw, progress or (lambda kind, payload: None), cancel_event)
    except (InputError, sizing.DesignError) as exc:
        return {'error': str(exc)}


def _study(raw, progress, cancel_event):
    import owf_checks
    stopped = lambda: cancel_event is not None and cancel_event.is_set()
    say = lambda text: progress('progress', text)
    ctx = clean(raw)
    ctx['trafo_wt'] = lib.transformer('turbine', round(ctx['turbine']['sn_mva'] * 1.03, 2), 66.0, ctx['turbine']['lv_kv'])
    say('Cable routes and offshore substation sites')
    plans = site_plan(ctx)
    say(f'Array cables: {min(MAX_LAYOUTS, len(plans) * len(ctx["array_voltages"]))} layout(s) with OptiWindNet')
    layouts = array_layouts(ctx, plans, say, cancel_event)
    if layouts is None or stopped():
        return None
    say('Export system: comparing the options')
    everything, rejected = sizing.options(ctx, layouts)
    if not everything:
        raise sizing.DesignError('No export system is possible with these settings: ' + '; '.join(rejected) + '.')
    group = lambda o: (o['array_kv'], o['stations'], o['export_kv'], o['n_circuits'])
    leaders = {}
    for o in everything:
        leaders.setdefault(group(o), o)
    candidates = list(leaders.values())[:MAX_CANDIDATES]
    for i, o in enumerate(candidates, 1):
        say(f'Reactive power compensation of candidate {i} of {len(candidates)}: load flows at the corners of the requirement')
        _set_wt(ctx, o)
        try:
            if sizing.size_reactive(ctx, layouts[o['layout']], o, stopped) is None:
                return None
            o['sized'] = True
        except sizing.DesignError as exc:
            problem = exc
    candidates = sorted((o for o in candidates if o.get('sized')), key=lambda o: (bool(o.get('notes')), o['lcc']))
    if not candidates:
        raise problem

    # as they were compared: the chosen design changes afterwards (harmonic filter, corrections from the studies)
    compared = sorted(leaders.values(), key=lambda o: o['lcc'])[:12]
    rows, notes = [_row(o, False) for o in compared], []
    best = checks = None
    for o in candidates:
        _set_wt(ctx, o)
        name = f'{o["n_circuits"]} x {o["export_kv"]:g} kV'
        try:
            found = owf_checks.verify(ctx, layouts[o['layout']], o, say, stopped, last=o is candidates[-1])
        except sizing.DesignError as exc:
            problem = exc
            notes.append(f'The option {name} was given up: {exc}')
            say(f'The option {name} was given up, trying the next one')
            continue
        if found is None:
            return None
        failing = [k for k, v in found.items() if v['status'] == 'fail']
        if best is None or not failing:
            best, checks = o, found
        if not failing:
            break
        notes.append(f'The option {name} does not meet: {", ".join(owf_checks.NAMES[k] for k in failing)}.')
        if o is not candidates[-1]:
            say(f'{notes[-1]} Trying the next option')
    if best is None:
        raise problem
    layout = layouts[best['layout']]
    _set_wt(ctx, best)
    for row, o in zip(rows, compared):
        row['chosen'] = o is best
    say('Losses, energy and cost')
    full = Plant(sizing.to_design(ctx, layout, best, best['q_share']), full=True)
    levels = [full_level(full, p) for p in FINE_LEVELS]
    energy = energy_balance(ctx, layout, best, levels)
    if stopped():
        return None
    # the state drawn in the diagram: full power, Q = 0 at the connection point
    need, point = full.statcom_need(0.0, 1.0, 1.0, 0.0, 1.0)
    design = sizing.to_design(ctx, layout, best, best['q_share'])
    network = build(design, full=True, state=full.state())
    return json.loads(json.dumps({
        'summary': summary(ctx, layout, best, energy, checks),
        'design': _design(ctx, layout, best), 'alternatives': rows, 'rejected': rejected,
        'options_compared': len(everything),
        'checks': checks, 'energy': energy, 'capex': best['capex'], 'capex_total': best['capex_total'],
        'economics': {'pv_losses': best['pv_losses'], 'pv_ens': best['pv_ens'], 'pv_opex': best['pv_opex'], 'lcc': best['lcc'],
                      'pv_factor': ctx['eco'].pv, 'price_eur_mwh': ctx['eco'].price, 'years': ctx['eco'].years},
        'quantities': quantities(ctx, layout, best),
        'layout': {'array_kv': layout['kv'], 'cables': [c['name'] for c in layout['cables']], 'sections': layout['sections'],
                   'strings': layout['strings'], 'stations': layout['stations'], 'totals': layout['totals'], 'checks': layout['checks'],
                   'cable_totals': layout['cable_totals']},
        'routes': ctx['routes'] + layout['routes'],
        'network': {'elements': network.dict(), 'hints': network.hints, 'frequency': ctx['frequency'],
                    'operating_point': {'p_mw': point['p'], 'q_mvar': point['q'], 'statcom_mvar': need}},
        'notes': ctx['notes'] + notes + best.get('notes', []), 'assumptions': assumptions(ctx, best),
    }, default=_plain))


def _set_wt(ctx, option):
    ctx['trafo_wt'] = lib.transformer('turbine', round(ctx['turbine']['sn_mva'] * 1.03, 2), option['array_kv'], ctx['turbine']['lv_kv'])


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def full_level(plant, p):
    """Losses of the full network at one output, with Q = 0 at the connection point."""
    need, r = plant.statcom_need(0.0, p, 1.0, 0.0, 1.0)
    return {'output': p, 'p_poc_mw': r['p'], 'losses': plant.losses(), 'loading': r['loading'], 'q_injection_mvar': need}


def energy_balance(ctx, layout, option, levels):
    """Energy per year from the load flows; cable resistances corrected from the maximum to the actual temperature."""
    eco, pn = ctx['eco'], ctx['installed_mw']
    x = [r['output'] for r in levels]
    groups = {}
    for r in levels:
        cable = lib.resistance_factor(min(1.0, r['loading']['export'] / 100.0))
        array = lib.resistance_factor(min(1.0, 0.8 * r['loading']['array'] / 100.0))       # most sections run below the highest loading
        for key, mw in r['losses'].items():
            factor = cable if key in ('sea', 'landfall', 'land', 'grid') else array if key == 'array' else 1.0
            groups.setdefault(key, []).append(mw * factor)
    mwh = {k: eco.energy(x, v) for k, v in groups.items()}
    if option['statcom_mvar']:
        mwh['statcoms'] = 8760 * sizing.STATCOM_LOSS * option['statcom_mvar'] * option['n_circuits']
    gross = 8760 * eco.capacity_factor * pn
    option['loss_mwh'] = {**mwh}
    sizing.price_option(ctx, layout, option)
    option['loss_mwh'].pop('compensation', None)              # already in the load flows and the STATCOM term
    option['loss_mwh_total'] = total = sum(mwh.values())
    option['pv_losses'] = eco.value(total)
    option['lcc'] = option['capex_total'] + option['pv_losses'] + option['pv_ens'] + option['pv_opex']
    net = gross - total - option['ens_mwh']
    return {'gross_mwh': gross, 'losses_mwh': mwh, 'losses_total_mwh': total, 'losses_pct': 100 * total / gross if gross else 0.0,
            'not_exported_mwh': option['ens_mwh'], 'not_exported_pct': 100 * option['ens_mwh'] / gross if gross else 0.0, 'net_mwh': net,
            'capacity_factor': eco.capacity_factor,
            'levels': [{'output': r['output'], 'p_poc_mw': r['p_poc_mw'], 'losses_mw': {k: v[i] for k, v in groups.items()}}
                       for i, r in enumerate(levels)],
            'cost_eur_per_mwh': 1000 * option['lcc'] / (net * eco.pv) if net > 0 else None}


def summary(ctx, layout, o, energy, checks):
    states = [c['status'] for c in checks.values() if isinstance(c, dict)]
    return {'installed_mw': ctx['installed_mw'], 'turbines': len(ctx['turbines']), 'grid_kv': ctx['grid']['kv'], 'code': ctx['code_name'],
            'status': 'fail' if 'fail' in states else 'review' if 'review' in states else 'pass',
            'failed': [k for k, c in checks.items() if isinstance(c, dict) and c['status'] == 'fail'],
            'review': [k for k, c in checks.items() if isinstance(c, dict) and c['status'] == 'review'],
            'losses_pct': energy['losses_pct'], 'net_mwh': energy['net_mwh'], 'capex_total': o['capex_total'], 'lcc': o['lcc']}


def _cable(c):
    return None if c is None else {k: c[k] for k in ('name', 'kv', 'material', 'area_mm2', 'max_i_ka', 'r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'where')}


def _design(ctx, layout, o):
    return {**{k: o[k] for k in ('array_kv', 'export_kv', 'direct', 'stations', 'n_circuits', 'circuits_per_station', 'transformers_per_circuit',
                                 'n_grid', 'trafo_off', 'trafo_on', 'reactor_off_mvar', 'reactor_on_mvar', 'statcom_mvar', 'filter_mvar',
                                 'charging_mvar', 'circuit_capacity_mw', 'loading_pct')},
            'q_share_pct': 100 * o['q_share'], 'trafo_wt': ctx['trafo_wt'], 'grid_km': 0.0 if o['direct'] else ctx['grid_km'],
            'cables': {k: _cable(c) for k, c in o['cables'].items()},
            'circuits': [{k: c[k] for k in ('oss', 'sea_km', 'landfall_km', 'land_km', 'mw')} |
                         {'sections': [{'mw': s['mw'], 'strings': s['strings'], 'n_turbines': s['n_turbines']} for s in c['sections']]} for c in o['circuits']]
            if hasattr(dict, '__or__') else
            [dict({k: c[k] for k in ('oss', 'sea_km', 'landfall_km', 'land_km', 'mw')},
                  sections=[{'mw': s['mw'], 'strings': s['strings'], 'n_turbines': s['n_turbines']} for s in c['sections']]) for c in o['circuits']],
            'array_cables': [_cable(c) for c in layout['cables']],
            'compensation_pct': 100 * o['n_circuits'] * (o['reactor_off_mvar'] + o['reactor_on_mvar']) / o['charging_mvar'] if o['charging_mvar'] else 0.0}


def _row(o, chosen):
    c = o['cables']
    return {'chosen': chosen, 'sized': bool(o.get('sized')), 'array_kv': o['array_kv'], 'stations': o['stations'], 'export_kv': o['export_kv'],
            'circuits': o['n_circuits'], 'sea': c['sea']['name'], 'landfall': c['landfall'] and c['landfall']['name'], 'land': c['land'] and c['land']['name'],
            'transformers': f"{o['n_circuits'] * o['transformers_per_circuit']} x {o['trafo_off']['sn_mva']:g} MVA",
            'loading_pct': o['loading_pct'], 'statcom_mvar': o['n_circuits'] * o['statcom_mvar'],
            'reactors_mvar': o['n_circuits'] * (o['reactor_off_mvar'] + o['reactor_on_mvar']), 'capex': o['capex_total'], 'pv_losses': o['pv_losses'],
            'pv_ens': o['pv_ens'], 'pv_opex': o['pv_opex'], 'lcc': o['lcc'], 'notes': o.get('notes', [])}


def quantities(ctx, layout, o):
    """Bill of quantities: [group, item, quantity, unit]."""
    n, nk, kv_e, kv_g, c = o['n_circuits'], o['n_circuits'] * o['transformers_per_circuit'], o['export_kv'], ctx['grid']['kv'], o['cables']
    rows = [['Wind farm', f"Wind turbine {ctx['turbine']['p_mw']:g} MW", len(ctx['turbines']), 'pcs'],
            ['Wind farm', f"Turbine transformer {ctx['trafo_wt']['sn_mva']:g} MVA {o['array_kv']:g}/{ctx['turbine']['lv_kv']:g} kV", len(ctx['turbines']), 'pcs']]
    rows += [['Array cables', layout['cables'][r['cable']]['name'], round(r['length_km'], 2), 'km'] for r in layout['cable_totals']]
    rows += [['Offshore substation', 'Offshore substation platform', o['stations'], 'pcs'],
             ['Offshore substation', f"Transformer {o['trafo_off']['sn_mva']:g} MVA {kv_e:g}/{o['array_kv']:g} kV, OLTC", nk, 'pcs']]
    if o['reactor_off_mvar']:
        rows.append(['Offshore substation', f"Shunt reactor {o['reactor_off_mvar']:g} Mvar {kv_e:g} kV", n, 'pcs'])
    rows.append(['Offshore substation', f"GIS bay {o['array_kv']:g} kV", o['bays']['array'], 'pcs'])
    rows.append(['Export cables', f"Submarine cable {c['sea']['name']}", round(sum(x['sea_km'] for x in o['circuits']), 2), 'km'])
    if c['landfall']:
        rows.append(['Export cables', f"Landfall cable {c['landfall']['name']} in drilled ducts", round(sum(x['landfall_km'] for x in o['circuits']), 2), 'km'])
    if c['land']:
        rows.append(['Export cables', f"Land cable circuit {c['land']['name']}", round(sum(x['land_km'] for x in o['circuits']), 2), 'km'])
    if o['trafo_on']:
        rows.append(['Onshore substation', f"Transformer {o['trafo_on']['sn_mva']:g} MVA {kv_g:g}/{kv_e:g} kV, OLTC", n, 'pcs'])
    if o['reactor_on_mvar']:
        rows.append(['Onshore substation', f"Shunt reactor {o['reactor_on_mvar']:g} Mvar {kv_e:g} kV", n, 'pcs'])
    if o['statcom_mvar']:
        rows.append(['Onshore substation', f"STATCOM ±{o['statcom_mvar']:g} Mvar", n, 'pcs'])
    if o['filter_mvar']:
        rows.append(['Onshore substation', f"Harmonic filter {o['filter_mvar']:g} Mvar {kv_g:g} kV", 1, 'pcs'])
    rows.append(['Switchgear', f"Bay {kv_e:g} kV (offshore and onshore)", o['bays']['export'], 'pcs'])
    if o['bays']['grid']:
        rows.append(['Switchgear', f"Bay {kv_g:g} kV", o['bays']['grid'], 'pcs'])
    if c['grid']:
        rows.append(['Grid connection', f"Land cable circuit {c['grid']['name']}", round(o['n_grid'] * ctx['grid_km'], 2), 'km'])
    return rows


def assumptions(ctx, o):
    ring = ['The normally open links of the rings are in the layout, the quantities and the costs, not in the calculated network.'
            ] if ctx['topology'] == 'ringed' else []
    return ring + [
        'Costs are planning placeholders without a published source. They rank the options; replace them with quotations before using the amounts.',
        'Cable ratings: IEC 60287, steady state at 100 % load factor, typical cable dimensions for the voltage. '
        'J-tubes and crossings are not rated; the array cables carry a rating factor of '
        f'{ctx["array_rating_factor"]:g} for them.',
        'The shunt reactors are fixed while the P-Q and U-Q capability is checked. Reactors with tap changers would allow a smaller STATCOM.',
        f'The turbines give up to {100 * o["q_share"]:.0f} % of their reactive capability curve, also at low wind.',
        'Export circuits run as separate blocks, joined at the grid-voltage busbar. After a failure the remaining circuits of the same '
        'offshore substation take over what they can carry. Failures of array cables are not counted.',
        f'Failure data: {"TSO reference values" if ctx["data_set"] == "tso" else ctx["data_set"]}.',
        'Not covered: transient overvoltages, transient recovery voltage, delayed current zeros, control interaction, protection settings, '
        'auxiliary supply, and the grid behind the connection point.',
    ]
