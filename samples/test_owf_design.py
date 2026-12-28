# -*- coding: utf-8 -*-
"""Offshore wind farm design (owf_design_electrisim.py): input checks, site geometry, equipment data, sizing and complete designs.

Run: python samples/test_owf_design.py [part ...]     parts: input geometry library rvc dynamic interlink split count cancel small again ring direct sites us60 two
                                                     links hvdc hvdc_again hvdc_compare bipole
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
import cable_ampacity_iec60287 as amp  # noqa: E402
import cable_dynamic_rating as dyn  # noqa: E402
import owf_design_electrisim as owf  # noqa: E402
import owf_geometry as geo  # noqa: E402
import owf_hvdc as hvdc  # noqa: E402
import owf_interlinks as interlinks  # noqa: E402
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
    refuses('background without values', lambda r: r.update(harmonic={'background_type': 'values'}), 'background values')
    refuses('text as a spectrum', lambda r: r.update(harmonic={'wtg_spectrum': 'see datasheet'}), 'no values were found')
    refuses('admittance table with one row', lambda r: r.update(harmonic={'wtg_model': 'table', 'wtg_admittance_table': '50 1 90'}), 'at least two rows')
    h = owf.clean(dict(request(20), harmonic={'background_type': 'values', 'background_values': '5 0.8\n7;0,6', 'wtg_spectrum': '5:1.1, 7:0.8'}))['harmonic']
    check('harmonic data are taken over', h['background_type'] == 'values' and h['wtg_spectrum'] == '5:1.1, 7:0.8' and h['statcom_model'] == 'mmc_gfl', str(h)[:120])
    check('another export voltage', owf.clean(dict(request(20), options={'export_voltages': [245, 220]}))['export_voltages'] == [245.0, 220.0])
    refuses('export voltage above 420 kV', lambda r: r.update(options={'export_voltages': [500]}), 'Export voltage')
    old = owf.clean(dict(request(20), reliability={'sl_busbar': 'single', 'sm_busbar': 'double'}))
    check('busbars of a saved older request', old['busbars'] == {'onshore': 'single', 'offshore': 'double'} and old['reliability']['sm_busbar'] == 'double')
    refuses('unknown busbar', lambda r: r.update(switchgear={'offshore_busbar': 'triple'}), 'busbars')
    refuses('weakest above strongest grid', lambda r: r['grid'].update(s_sc_min_mva=9000, s_sc_max_mva=8000), 'above the maximum')
    refuses('corridor of one point', lambda r: r['site'].update(corridors=[{'kind': 'line', 'coords': [[55, 17]]}]), 'too few')
    refuses('401 turbines', lambda r: r.update(site=request(401)['site']), 'turbines')
    refuses('load event without full load', lambda r: r.update(cable_load={'profile': 'custom', 'steps': [{'load_pu': 0.8, 'hours': 10}]}), 'full load')
    refuses('short load series', lambda r: r.update(cable_load={'profile': 'series', 'series': [1, 2]}), '168')
    refuses('unknown load', lambda r: r.update(cable_load={'profile': 'x'}), 'unknown load')
    refuses('unknown cable of a given design', lambda r: r.update(fixed={
        'export_kv': 220, 'circuits_per_station': 1, 'transformers_per_circuit': 1, 'trafo_off_mva': 200, 'trafo_on_mva': 200, 'q_share_pct': 0,
        'sea': {'material': 'copper', 'area_mm2': 77}}), 'no sea cable')
    windy = owf.clean(dict(request(20), wind={'mean_ms': 13}))['env']['load']
    check('windy site raises the load before the event', windy.events[0][0] > 0.7, windy.name)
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
    # two offshore substations, each with its own line; the lines are in the "wrong" order
    raw = request(10)
    site = raw['site']
    end = site.get('landfall') or site['onshore_substation']
    p = [(site['turbines'][k]['lat'] + 0.01, site['turbines'][k]['lng'] + 0.01) for k in (0, -1)]
    site['substations'] = [{'id': f's{k}', 'name': f'OSS {k}', 'lat': a, 'lng': b} for k, (a, b) in enumerate(p)]
    bend = [[(p[k][0] + end['lat']) / 2, end['lng'] + (0.2 if k else -0.2)] for k in (0, 1)]
    site['corridors'] = [{'kind': 'line', 'use': 'sea', 'station': f's{k}', 'coords': [list(p[k]), bend[k], [end['lat'], end['lng']]]} for k in (1, 0)]
    routes = owf.site_plan(owf.clean(raw))[0][1]
    check('every substation follows its own line', all(np.hypot(*(np.array(r['coords'][1]) - bend[k])) < 1e-4 for k, r in enumerate(routes)))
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


def numeric_rise(study, response, hours):
    """Conductor temperature per W/m of conductor loss from finite volumes: the same cable, soil without a surface."""
    from scipy.linalg import solve_banded
    m = amp._Model(study)
    l1, l2 = response.lambdas
    cap, src, link = [3 * dyn.HEAT['aluminium'] * 0.88 * math.pi / 4 * m.dc_mm ** 2 * 1e-6], [1.0], []
    for e, layer in zip(m.elements, [x for x in study['cable']['layers'] if x.get('type') != 'core_assembly']):
        n = 3 if e['per_core'] else 1
        if e['kind'] == 'metal':
            cap[-1] += n * dyn._capacity(layer, 0, 0)
            src[-1] += l2 if e['role'] == 'armour' else l1
        else:
            c, p = n * dyn._capacity(layer, e['d_in'], e['d_out']), dyn._van_wormer(e['d_in'], e['d_out'])
            cap[-1] += p * c
            cap.append((1 - p) * c)
            src.append(0.0)
            link.append(n / (e['T'] * e['fac']))
    a, k = response.d / 2, 1 / response.rho
    edge = np.geomspace(a, 25, 700)
    mid = np.sqrt(edge[1:] * edge[:-1])
    cap = np.array(cap + list(k / response.diffusivity * math.pi * (edge[1:] ** 2 - edge[:-1] ** 2)))
    link = np.array(link + [2 * math.pi * k / math.log(mid[0] / a)] + list(2 * math.pi * k / np.log(mid[1:] / mid[:-1])))
    n = len(cap)
    power, diag, theta, t, out = np.array(src + [0.0] * (n - len(src))), np.zeros(n), np.zeros(n), 0.0, []
    diag[:-1] += link
    diag[1:] += link
    for h in hours:
        while t < h * 3600 - 1e-6:
            dt = min(max(60.0, 0.01 * t), 7200.0, h * 3600 - t)
            band = np.zeros((3, n))
            band[1], band[0, 1:], band[2, :-1] = cap / dt + diag, -link, -link
            theta = solve_banded((1, 1), band, cap / dt * theta + power)
            t += dt
        out.append(theta[0])
    return np.array(out)


def part_dynamic():
    """Ratings for the load over time (cable_dynamic_rating)."""
    env = dict(lib.ENVIRONMENT)
    steady = lib.sea_cable(220.0, 'aluminium', 1000, lib.env_key(env))
    check('continuous load gives the IEC 60287 rating', steady['max_i_ka'] == steady['steady_i_ka'] and steady['loss_factor'] == 1.0)
    load = lambda key: dyn.Load(key, dyn.PROFILES[key]['events'])
    cables = {}
    for key in ('tb610_worst_case', 'tb610_two_cases'):
        k = lib.env_key({**env, 'load': load(key)})
        cables[key] = c = [lib.sea_cable(220.0, 'aluminium', 1000, k), lib.sea_cable(220.0, 'copper', 1200, k, 2, 'landfall'), lib.land_cable(220.0, 'aluminium', 1400, k, 2)]
        gain = [x['max_i_ka'] / x['steady_i_ka'] for x in c]
        check(f'{key}: more than continuous, deeper cables gain more', all(1.02 < g < 1.3 for g in gain) and gain[1] > gain[0], ', '.join(f'{g:.3f}' for g in gain))
    r = steady['response']
    g = r(np.array([1.0, 24.0, 1000.0, 1e7]))
    check('response rises to one', all(np.diff(g) > 0) and abs(g[-1] - 1) < 0.01, ', '.join(f'{x:.3f}' for x in g))
    deep = dyn.Response({**steady['study'], 'installation': {**steady['study']['installation'], 'depth_mm': 30000.0}}, *r.lambdas)
    hours = np.array([24.0, 100.0, 300.0])
    inside = deep.cable(hours * 3600)
    own = inside + inside / deep.inside * deep.soil(hours * 3600)
    check('IEC 60853-2 against a finite volume calculation', np.all(np.abs(own / numeric_rise(deep_study(steady), deep, hours) - 1) < [0.04, 0.01, 0.01]))
    amps, share, s = 0.9, 0.2, 0.8
    check('rating and loading belong together', abs(dyn.equivalent_current(dyn.rating(1.0, s, share), share, s) - 1) < 1e-9 and dyn.equivalent_current(amps, 1.0, s) == amps)
    flat = dyn.Load('flat', series=[1.0] * 500)
    windy = dyn.Load('windy', series=[1.0 if i % 100 < 50 else 0.2 for i in range(3000)])
    check('constant series is continuous load', abs(flat.loss_factor(r) - 1) < 1e-6)
    check('varying series heats less', 0.5 < windy.loss_factor(r) < 0.95, f'{windy.loss_factor(r):.3f}')
    event = dyn.Load('event', ((0.7, ((0.83, 1000), (1.0, 80))),))
    as_series = dyn.Load('series', series=[0.7] * 1 + [0.83] * 1000 + [1.0] * 80)
    as_series.events = ((0.7, ()),)
    check('event and the same series agree', abs(event.loss_factor(r) - as_series.loss_factor(r)) < 0.01, f'{event.loss_factor(r):.3f} {as_series.loss_factor(r):.3f}')


def deep_study(cable):
    return {**cable['study'], 'installation': {**cable['study']['installation'], 'depth_mm': 30000.0}}


def part_again():
    """A small design, then the same one with changed equipment, soil and load."""
    raw = request(12, grid={'kv': 132}, shore_km=18, land_km=3, grid_km=0, options={'export_voltages': [132], 'offshore_reactor': 'half'},
                  checks={'stability': False, 'short_circuit': False, 'harmonics': False, 'availability': True})
    first = design_only('again', raw)
    if not first:
        return
    d, row = first['design'], first['circuits'][0]
    check('again: reactor on the offshore substation', d['reactor_off_mvar'] > 0, f'{d["reactor_off_mvar"]:g} Mvar')
    check('again: number of circuits follows from the ratings', row['needed'] == math.ceil(row['station_mw'] / min(row['capacity_mw'], row['max_circuit_mw'])) and not row['given'], str(row['needed']))
    check('again: continuous load carries less', row['steady_mw'] < row['capacity_mw'], f'{row["steady_mw"]:.0f} < {row["capacity_mw"]:.0f} MW')
    a = first['checks'].get('availability') or {}
    check('again: reliability study', 95 < a.get('availability_pct', 0) < 100 and len(a['devices']) > 3, a.get('text', '')[:90])
    size = lambda k: d['cables'][k] and {x: d['cables'][k][x] for x in ('material', 'area_mm2')}
    fixed = {k: d[k] for k in ('export_kv', 'circuits_per_station', 'transformers_per_circuit', 'reactor_off_mvar', 'reactor_on_mvar', 'statcom_mvar', 'filter_mvar', 'q_share_pct')}
    fixed.update(trafo_off_mva=d['trafo_off']['sn_mva'], trafo_on_mva=None, n_grid=1, **{k: size(k) for k in ('sea', 'landfall', 'land', 'grid')})

    def again(change=None, studies=(), **more):
        q = {**raw, 'layout': first['layout'], 'fixed': {**fixed, **(change or {})},
             'checks': {k: k in studies for k in ('pq', 'uq', 'short_circuit', 'stability', 'harmonics', 'availability')}, **more}
        return owf.owf_design_study(q)
    same = again()
    check('again: unchanged design has the same load flow and cost', abs(same['checks']['load_flow']['p_poc_mw'] - first['checks']['load_flow']['p_poc_mw']) < 0.01 and
          abs(same['capex_total'] - first['capex_total']) < 1)
    check('again: only the chosen studies run', 'pq' not in same['checks'] and 'ampacity' in same['checks'])
    if d['statcom_mvar']:
        weak = again({'statcom_mvar': 0}, ('pq',))
        check('again: without STATCOMs the P-Q requirement fails', weak['checks']['pq']['status'] == 'fail', weak['checks']['pq']['text'][:90])
    loading = lambda r, place: next(x['loading_pct'] for x in r['checks']['ampacity']['rows'] if x['where'].startswith(place))
    dry = again(environment={'land_rho': 2.0})
    check('again: dry soil raises the loading on land only', loading(dry, 'Land,') > 1.1 * loading(same, 'Land,') and abs(loading(dry, 'Seabed') - loading(same, 'Seabed')) < 0.5)
    flat = again(cable_load={'profile': 'continuous'})
    check('again: continuous load raises the loading', loading(flat, 'Landfall') > loading(same, 'Landfall'))
    broken = json.loads(json.dumps(first['layout']))
    broken['strings'][0]['turbines'].pop()
    check('again: array cables of another site are refused', 'whole design again' in owf.owf_design_study({**raw, 'layout': broken, 'fixed': fixed}).get('error', ''))
    check('again: missing array cables are refused', 'whole design again' in owf.owf_design_study({**raw, 'fixed': fixed}).get('error', ''))


def design_only(name, raw):
    if not have_solver(name):
        return None
    out = owf.owf_design_study(raw)
    check(f'{name}: runs', not out.get('error'), out.get('error', ''))
    return None if out.get('error') else out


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
    steps, ended = [], {}

    def progress(kind, data):
        if kind == 'steps':
            steps.extend(r['id'] for r in data)
        elif kind == 'step':
            ended[data['id']] = data['state']
        else:
            stage.append(f'      {time.time() - t0:4.0f} s  {data}')
    out = owf.owf_design_study(raw, progress)
    print(f'----  {name}: {time.time() - t0:.0f} s')
    if out.get('error'):
        check(f'{name}: runs', False, out['error'])
        return None
    print('\n'.join(stage + [f'      note: {n}' for n in out['notes']]))
    json.dumps(out, allow_nan=False)
    check(f'{name}: every announced step ended', steps and set(ended) == set(steps) and set(ended.values()) == {'done'}, ', '.join(k for k in steps if ended.get(k) != 'done'))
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
    ends = sum(1 for x in out['layout']['sections'] if not x['normally_open'] and x['to'] in {t['id'] for t in out['layout']['stations']})
    bays = next(q[2] for q in out['quantities'] if q[1] == f"GIS bay {d['array_kv']:g} kV")
    check(f'{name}: a bay for every array cable at the substation and every transformer', bays == ends + d['n_circuits'] * d['transformers_per_circuit'] * (2 if d['aux'] else 1), str(bays))
    drawn_network(name, out)
    missing = [f'{r["needed"]} x {r["kv"]:g} kV' for r in out['circuits'] if r['needed'] and r['needed'] / r['stations'] in r['compare']
               and not any(a['export_kv'] == r['kv'] and a['stations'] == r['stations'] and a['circuits'] == r['needed'] for a in out['alternatives'])
               and not any(k.startswith(f'{r["kv"]:g} kV, {r["needed"]} circuit(s)') and 'shared evenly' in k for k in out['rejected'])]
    check(f'{name}: the calculated number of cables is among the options', not missing, ', '.join(missing))
    v = checks['rvc']
    check(f'{name}: rapid voltage changes', {'cable', 'trafo_off', 'trafo_wt', 'farm'} <= {r['key'] for r in v.get('rows', [])} and len(v['curves']) >= 2, v['text'][:150])
    e = checks['energisation']
    row = next(r for r in v['rows'] if r['key'] == 'cable')
    check(f'{name}: the cable exchanges the same reactive power in both checks', abs(row['delta_q_mvar'] - e['net_mvar']) < 0.05 * e['charging_mvar'] + 1, f'{row["delta_q_mvar"]:.1f} and {e["net_mvar"]:.1f} Mvar')
    if d['filter_mvar']:
        both = [x for x in v['rows'] if x['key'] in ('filter', 'filter_reactor')]
        check(f'{name}: the filter has a shunt reactor for its reactive power', abs(d['filter_reactor_mvar'] - d['filter_mvar']) <= 2.5 and len(both) == 2 and abs(both[0]['max_pct']) < 0.1 < abs(both[1]['max_pct']),
              f'{d["filter_mvar"]:g} and {d["filter_reactor_mvar"]:g} Mvar, {both[0]["max_pct"]:.2f} and {both[1]["max_pct"]:.2f} %')
        check(f'{name}: the reactor is in the costs, the quantities and the network', out['capex'].get('filter_reactor', 0) > 0 and any('Shunt reactor of the harmonic filter' in q[1] for q in out['quantities']) and 'owf_filter_reactor' in names)
    chosen = [r for r in out['alternatives'] if r.get('chosen')]
    check(f'{name}: one option chosen', len(chosen) == 1 and len(out['alternatives']) >= 1)
    for key, value in expected.items():
        check(f'{name}: {key} {value}', d.get(key) == value, str(d.get(key)))
    print('      ' + json.dumps({k: v for k, v in s.items() if not isinstance(v, (list, dict))})[:600])
    return out


def drawn_network(name, out):
    """The network of the diagram, with both busbars of a double busbar, gives the load flow and the cable loadings of the result."""
    import contextlib
    import io
    import pandapower as pp
    import pandapower_electrisim as el
    data = out['network']['elements']
    with contextlib.redirect_stdout(io.StringIO()):
        net = pp.create_empty_network(f_hz=out['network']['frequency'])
        el.create_other_elements(data, net, None, el.create_busbars(data, net))
        el.powerflow(net, 'nr', True, 'dc', False, data, None)
    p = -float(net.res_ext_grid.p_mw.sum())
    check(f'{name}: load flow of the diagram', abs(p - out['network']['operating_point']['p_mw']) < 0.2, f'{p:.2f} MW')
    loading = dict(zip(net.line.name, net.res_line.loading_percent))
    if len(net.get('line_dc', ())):
        loading.update(zip(net.line_dc.name, net.res_line_dc.loading_percent))
    rows = out['cable_loading']['rows']
    worst = max(abs(loading[r['name']] - r['loading_pct']) for r in rows)
    check(f'{name}: loading of every cable as in the diagram', worst < 0.3 and all(r['worst_pct'] >= r['loading_pct'] - 1e-6 for r in rows), f'{len(rows)} cables, {worst:.3f} %')
    check(f'{name}: loading in % of max_i_ka', all(abs(100 * r['i_ka'] / r['max_i_ka'] - r['loading_pct']) < 0.05 for r in rows))
    for c in out['cable_loading']['profiles']:
        sea = next(r for r in rows if r['name'] == f'owf_sea_{c["circuit"]}')
        check(f'{name}: current along circuit {c["circuit"]} ends as in the load flow', max(c['full_ka']) >= sea['i_ka'] - 0.002 and abs(c['km'][-1] - sum(x['km'] for x in c['pieces'])) < 0.01)
    kinds = [e['typ'] for e in data.values()]
    check(f'{name}: wind turbine elements', sum(k == 'Wind Turbine' for k in kinds) == out['summary']['turbines'] and 'Static Generator' not in kinds)
    busbars, d = out['design']['busbars'], out['design']
    sections = d['n_circuits'] * d['transformers_per_circuit']
    want = (sections if busbars['offshore'] == 'double' else 0) + (1 if busbars['onshore'] == 'double' else 0)
    check(f'{name}: a coupler for every double busbar', sum(k.startswith('Switch') for k in kinds) == want, str(want))
    check(f'{name}: an earthing transformer at every array busbar', sum('aux_trafo' in e['name'] for e in data.values()) == (sections if d['aux'] else 0))


def part_interlink():
    """Energy the interlinks save, on a case that can be worked out by hand, and the data of the earthing transformer."""
    class Eco:
        output, weight = np.array([1.0, 0.0]), np.array([0.5, 0.5])             # full power half of the time
    stations, links = [{'mw': 100.0}, {'mw': 100.0}], [{'a': 0, 'b': 1}]
    one = lambda kind, transfer, trafo=130.0: interlinks.saved_energy(Eco, stations, links, 1, 120.0, trafo, 1, [100.0, 100.0], 10.0, kind, transfer)
    check('export link: the spare 20 MW of the neighbour cable, 100 h at each side', abs(one('export', 50) - 2 * 100 * 20 * 0.5) < 1e-6, str(one('export', 50)))
    check('array link: transformer failures as well', abs(one('array', 50) - 2 * (100 + 10) * 20 * 0.5) < 1e-6, str(one('array', 50)))
    check('the transfer limits it', abs(one('export', 5) - 2 * 100 * 5 * 0.5) < 1e-6)
    check('array link: the neighbour transformer limits it', abs(one('array', 50, trafo=110.0) - 2 * (100 + 10) * 10 * 0.5) < 1e-6)
    t = lib.earthing_transformer(66.0, 0.8, 1.0)
    z0 = t['vk0_percent'] / 100 * 66.0 ** 2 / t['sn_mva']
    check('earthing transformer: 1 kA', abs(3 * 66.0 / math.sqrt(3) / z0 - 1.0) < 1e-6 and t['sn_mva'] == 1.0, f'{z0:.1f} ohm')
    check('insulation between two voltages', lib.insulation_mm(220) == 23.0 and 23.0 < lib.insulation_mm(245) < 25.0)
    env = lib.env_key({**lib.ENVIRONMENT, 'load': None})
    a, b, c = (lib.sea_cable(kv, 'copper', 1000, env)['c_nf_per_km'] for kv in (220.0, 245.0, 275.0))
    check('a 245 kV cable lies between 220 kV and 275 kV', a > b > c, f'{a:.0f} {b:.0f} {c:.0f} nF/km')
    cost = lambda kv: lib.bay_cost(lib.COSTS, kv)
    check('costs between two voltages', cost(220) < cost(245) < cost(275) and cost(300) > cost(275))


def part_split():
    strings = [{'substation': 's', 'string': i, 'mw': mw, 'n': mw / 15} for i, mw in enumerate([90] * 5 + [75] * 4)]
    parts = owf.sizing.split_strings({'strings': strings}, 's', 2, 2)
    mw = sorted(sum(x['mw'] for x in c) for c in parts)
    check('strings are shared as evenly as they allow', mw == [360, 390] and sorted(s for c in parts for x in c for s in x['strings']) == list(range(9)), str([[x['mw'] for x in c] for c in parts]))


def part_count():
    """The number of export cables on its own: the smallest one whose cables carry the power next to the charging current."""
    raw = dict(request(67), options={'substations': [2], 'export_voltages': [220, 275]}, only='export_cables')
    t0 = time.time()
    out = owf.owf_design_study(raw)
    check('count: runs without the array cables', len(out['rows']) == 2, f'{time.time() - t0:.1f} s')
    for r in out['rows']:
        last = r['tries'][-1]
        check(f'count {r["kv"]:g} kV: smallest number that fits', last['fits'] and not any(t['fits'] for t in r['tries'][:-1]) and r['needed_per_station'] == len(r['tries']) and r['needed'] == 2 * len(r['tries']),
              f'{r["needed_per_station"]} per substation of {r["station_mw"]:.0f} MW, {r["capacity_mw"]:.0f} MW each, loading {last["loading_pct"]:.0f} %')
        # by hand: the limiting piece carries the active current next to the charging current there
        active = math.sqrt((0.97 * r['rating_a']) ** 2 - r['charging_a'] ** 2)
        check(f'count {r["kv"]:g} kV: capacity by hand', abs(math.sqrt(3) * r['kv'] * active / 1000 / r['capacity_mw'] - 1) < 0.03, f'{math.sqrt(3) * r["kv"] * active / 1000:.0f} and {r["capacity_mw"]:.0f} MW')
        check(f'count {r["kv"]:g} kV: aluminium carries less', r['metals']['aluminium']['capacity_mw'] < r['metals']['copper']['capacity_mw'] and r['metals']['aluminium']['needed'] >= r['metals']['copper']['needed'])
    far = owf.owf_design_study(dict(request(67, shore_km=120), options={'substations': [2], 'export_voltages': [220, 275]}, only='export_cables'))
    check('count: a longer cable carries less', all(b['capacity_mw'] < a['capacity_mw'] and b['charging_mvar'] > 2 * a['charging_mvar'] for a, b in zip(out['rows'], far['rows'])))
    ctx = owf.clean(dict(raw, options={'substations': [2], 'export_voltages': [220], 'circuits_rule': 'compare'}))
    r = owf.export_cables(ctx)['rows'][0]
    check('count: comparing adds one and two more', r['compare'] == [r['needed_per_station'] + i for i in range(3)] and not r['spare'], str(r['compare']))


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
    out = design('two', dict(request(70), options={'substations': [2], 'export_voltages': [220]}, switchgear={'offshore_busbar': 'double'}))
    if not out or out['design']['stations'] < 2:
        return
    link = out['interlink']
    check('two: both voltages of the interlink were compared', len(link['rows']) == 2 and link['better'] in ('array', 'export'), link['text'][:200])
    drawn = [e for e in out['network']['elements'].values() if e['name'].startswith('owf_interlink')]
    check('two: interlink is drawn open, and only when chosen', len(drawn) == (len(link['links']) if link['chosen'] else 0) and all(e['in_service'] == 'false' for e in drawn))
    check('two: interlink is in the costs', ('interlinks' in out['capex']) == bool(link['chosen']))


def part_rvc():
    """Rapid voltage change: inrush against a hand calculation, the time-dependent limits, and the limits of the user."""
    import owf_voltage_change as rvc
    case = {'r_s': 0.009, 'x_s': 0.09, 'r_1': 0.001, 'x_1': 0.0, 'x_air': 0.28, 'flux': 0.5, 'controlled': False}
    hard, soft, strong, sixty = rvc.inrush([case, {**case, 'controlled': True}, {**case, 'r_s': 0.0009, 'x_s': 0.009}, case], 50)[:3] + rvc.inrush([case], 60)
    # flux 1 + 1 + remanence, less the knee, over the air-core and the grid reactance
    hand = (2.5 - rvc.KNEE) / (0.28 + 0.09)
    check('rvc: peak of the inrush current by hand', abs(hard['i_peak'] / hand - 1) < 0.06, f'{hard["i_peak"]:.2f} and {hand:.2f} pu')
    dip = lambda x: 100 * (1 - x['u'].min())
    check('rvc: controlled switching and a strong grid give a small dip', dip(soft) < 2 < dip(strong) < 3.5 < dip(hard), f'{dip(soft):.1f}, {dip(strong):.1f}, {dip(hard):.1f} %')
    check('rvc: the inrush decays', abs(hard['u'][-1] - 1) < 0.02 and abs(dip(sixty) - dip(hard)) < 1.5)
    name, down, up = rvc.LIMITS['p28_infrequent']
    check('rvc: limits over time', list(rvc.permitted(down, 3, np.array([0.05, 0.1, 0.5, 2.0, 2.1]))) == [10, 10, 6, 6, 3] and list(rvc.permitted(up, 3, np.array([0.5, 1.0]))) == [6, 3])
    ctx = owf.clean(request(24, grid_code={'rvc_limits': 'own', 'rvc_max_pct': 4, 'voltage_step_pct': 2.5}))
    lim = rvc.limits(ctx)
    check('rvc: own limits', lim['dip'] == ((2.0, 4),) and lim['steady'] == 2.5)
    refuses('unknown limits', lambda r: r.setdefault('grid_code', {}).update(rvc_limits='other'), 'rapid voltage change')
    check('rvc: reactor of the filter in steps of 5 Mvar', __import__('owf_checks').filter_reactor({'filter_compensation': 1.0}, 158) == 160 and __import__('owf_checks').filter_reactor({'filter_compensation': 0.0}, 158) == 0)


def part_links():
    """HVDC without a run: the rating of a DC cable by hand, the number of platforms, the request."""
    ctx = owf.clean(request(24))
    env = lib.env_key(ctx['env'])
    c = hvdc.dc_cable(320, 'aluminium', 3000, env, 'sea')
    layers, d, t123 = hvdc._study(320, 'aluminium', 3000)[1]['layers'], None, 0.0
    outer = hvdc._study(320, 'aluminium', 3000)[2]
    d = hvdc._study(320, 'aluminium', 3000)[1]['conductor']['d_mm']
    for x in layers + [{'d_out': outer + 1.0, 'rho': 6.0}, {'d_out': outer + 11.0}, {'d_out': outer + 19.0, 'rho': 6.0}]:
        t123 += x.get('rho', 0.0) / (2 * math.pi) * math.log(x['d_out'] / d)
        d = x['d_out']
    # two equal cables side by side, touching: IEC 60287-2-1, 4.2.4.2.2
    t4 = c['rho'] / math.pi * (math.log(4000 * c['depth_m'] / d) - 0.451)
    r = c['r_ohm_per_km'] / 1000
    rise = (1000 * c['steady_i_ka']) ** 2 * r * (t123 + t4)
    check('links: rating of a DC cable by hand', abs(rise / (c['theta_c'] - c['ambient_c']) - 1) < 0.05, f'{rise:.1f} K by hand, {c["theta_c"] - c["ambient_c"]:.1f} K')
    amps = lambda *a: hvdc.dc_cable(a[0], a[1], a[2], env, *a[3:])['max_i_ka']
    check('links: rating against metal, section, voltage and a second link', amps(320, 'copper', 2000) > amps(320, 'aluminium', 2000) and amps(320, 'copper', 2500) > amps(320, 'copper', 2000)
          and amps(525, 'copper', 2000) < amps(320, 'copper', 2000) and amps(320, 'copper', 2000, 'land', 2) < amps(320, 'copper', 2000, 'land'))

    def platforms(n, **options):
        x = owf.clean(request(n, options={'technology': 'hvdc', **options}))
        return [hvdc.platforms_needed(x, kv) for kv in (320, 525)]
    check('links: converter platforms', platforms(67) == [1, 1] and platforms(120) == [2, 1] and platforms(150) == [2, 2], str([platforms(n) for n in (67, 120, 150)]))
    check('links: largest loss of power', platforms(120, dc_max_loss_mw=900) == [2, 1] and platforms(120, dc_max_link_mw=1000) == [2, 2])
    check('links: AC is the default', ctx['technology'] == 'ac' and owf.clean(request(24, options={'technology': 'compare'}))['technology'] == 'compare')
    refuses('unknown export technology', lambda q: q.setdefault('options', {}).update(technology='gas'), 'technology')
    refuses('unknown DC voltage', lambda q: q.setdefault('options', {}).update(technology='hvdc', dc_voltages=[400]), '320')
    curve = hvdc.converter_curve(1100, 1000)
    check('links: converter within its rating', all(math.hypot(p['p_mw'], p['q_max_mvar']) <= 1100.001 and p['q_max_mvar'] <= 550.001 for p in curve) and abs(curve[-1]['q_max_mvar'] - math.sqrt(1100 ** 2 - 1000 ** 2)) < 0.01)


def dc_design(name, raw, **expected):
    """A complete HVDC design: every requirement met, the parts of the result agree, and the network of the diagram gives the same load flow."""
    out = design_only(name, raw)
    if not out:
        return None
    json.dumps(out, allow_nan=False)
    checks, d, h = out['checks'], out['design'], out['design']['hvdc']
    want = [k for k in REQUIRED if raw.get('checks', {}).get(k, True)] + ['rvc', 'dc_link']
    check(f'{name}: requirements', all(checks[k]['status'] in ('pass', 'review' if k == 'dc_link' else 'pass') for k in want) and not any(v['status'] == 'fail' for v in checks.values()),
          ', '.join(f'{k} {v["status"]}' for k, v in checks.items()))
    installed, delivered = out['summary']['installed_mw'], checks['load_flow']['p_poc_mw']
    check(f'{name}: delivered power', 0.93 * installed < delivered < 0.98 * installed, f'{delivered:.1f} of {installed:g} MW')
    check(f'{name}: a pole for every circuit, with its link', d['n_circuits'] == h['links'] * h['poles'] and sorted((c['link'], c['pole']) for c in d['circuits']) == [(i + 1, p + 1) for i in range(h['links']) for p in range(h['poles'])])
    check(f'{name}: cost adds up, without STATCOMs and compensation of cables', abs(sum(out['capex'].values()) - out['capex_total']) < 0.001 * out['capex_total'] and not {'statcoms', 'reactors'} & {k for k, v in out['capex'].items() if v},
          f'{out["capex_total"] / 1000:.0f} MEUR')
    loss = checks['load_flow'] and out['energy']['losses_pct']
    check(f'{name}: losses', 2.5 < loss < 6, f'{loss:.2f} %')
    kinds = [e['typ'].rstrip('0123456789') for e in out['network']['elements'].values()]
    check(f'{name}: converters and DC busbars are drawn', kinds.count('VSC') == 2 * d['n_circuits'] and kinds.count('DC Bus') >= 2 * d['n_circuits'] and 'External Grid' in kinds)
    drawn_network(name, out)
    for key, value in expected.items():
        check(f'{name}: {key} {value}', {**d, **h}.get(key) == value, str({**d, **h}.get(key)))
    return out


def part_hvdc():
    """400 MW over a symmetrical monopole, with all studies."""
    out = dc_design('hvdc', request(27, shore_km=70, options={'technology': 'hvdc'}, checks={'availability': True}), dc_kv=320, links=1, poles=1)
    if not out:
        return
    c = out['checks']
    check('hvdc: the converter gives the reactive power', out['design']['statcom_mvar'] == 0 and out['design']['hvdc']['converter_mva'] >= math.hypot(1, 0.33) * 0.95 * out['summary']['installed_mw'], str(out['design']['hvdc']['converter_mva']))
    check('hvdc: harmonics and reliability of the link', {'harmonics', 'availability'} <= set(c) and 90 < c['availability']['availability_pct'] < 100, c['availability']['text'][:150])
    check('hvdc: loss of the link is among the voltage changes', any('Trip of the HVDC link' in r['event'] for r in c['rvc']['rows']))


def again_request(raw, first, change=None, studies=()):
    d, h = first['design'], first['design']['hvdc']
    size = lambda k: d['cables'][k] and {x: d['cables'][k][x] for x in ('material', 'area_mm2')}
    fixed = {'dc_kv': h['dc_kv'], 'converter_mva': h['converter_mva'], 'trafo_off_mva': d['trafo_off']['sn_mva'], 'trafo_on_mva': d['trafo_on']['sn_mva'], 'n_grid': d['n_grid'],
             **{k: d[k] for k in ('transformers_per_circuit', 'filter_mvar', 'filter_reactor_mvar')}, **{k: size(k) for k in ('sea', 'landfall', 'land', 'grid')}, **(change or {})}
    return {**raw, 'layout': first['layout'], 'fixed': fixed, 'checks': {k: k in studies for k in ('pq', 'uq', 'short_circuit', 'stability', 'harmonics', 'availability')}}


def part_hvdc_again():
    """Two substations with a cable route each on the map; HVDC needs one platform, placed by the design. The recalculation keeps its cable route."""
    raw = request(24, shore_km=60, options={'technology': 'hvdc'}, checks={k: False for k in ('pq', 'uq', 'short_circuit', 'stability', 'harmonics', 'availability')})
    s = raw['site']
    lat, lng = s['landfall']['lat'], s['landfall']['lng']
    s['substations'] = [{'id': f'oss{i}', 'name': f'OSS {i + 1}', 'lat': s['turbines'][0]['lat'] - 0.02, 'lng': lng + x} for i, x in enumerate((-0.05, 0.05))]
    s['corridors'] = [{'name': f'Route {i + 1}', 'kind': 'line', 'use': 'sea', 'station': o['id'], 'coords': [[o['lat'], o['lng']], [lat + 0.25, lng + 0.25 + 0.01 * i], [lat, lng]]} for i, o in enumerate(s['substations'])]
    first = dc_design('hvdc again', raw)
    if not first:
        return
    platform = first['layout']['stations'][0]
    straight = geo.length(np.array([geo.Plane([(platform['lat'], platform['lng'])]).xy(*p) for p in ((platform['lat'], platform['lng']), (lat, lng))])) / 1000
    check('hvdc again: the platform of the design uses the route on the map', platform['id'] == 'owf_platform_1' and platform['sea_km'] > 1.1 * straight, f'{platform["sea_km"]:.1f} km, straight {straight:.1f} km')
    check('hvdc again: name of the route', any(r['name'].endswith('Converter platform 1') for r in first['routes']))
    same = owf.owf_design_study(again_request(raw, first))
    check('hvdc again: unchanged design has the same cable, load flow and cost', not same.get('error') and abs(same['layout']['stations'][0]['sea_km'] - platform['sea_km']) < 0.01 and
          abs(same['checks']['load_flow']['p_poc_mw'] - first['checks']['load_flow']['p_poc_mw']) < 0.01 and abs(same['economics']['lcc'] - first['economics']['lcc']) < 1, same.get('error', ''))
    small = owf.owf_design_study(again_request(raw, first, {'converter_mva': 300, 'trafo_on_mva': 300}, ('pq',)))
    check('hvdc again: a small converter fails the P-Q requirement', not small.get('error') and small['checks']['pq']['status'] == 'fail' and small['checks']['load_flow']['status'] == 'fail', small.get('error') or small['checks']['pq']['text'][:160])
    other = owf.owf_design_study(again_request(raw, first, {'sea': {'material': 'copper', 'area_mm2': 1500}}))
    check('hvdc again: a section that does not exist is refused', '1500 mm²' in other.get('error', ''), other.get('error', ''))


def part_hvdc_compare():
    """AC against HVDC on one site: the AC side is the design that AC alone gives."""
    off = {k: False for k in ('pq', 'uq', 'short_circuit', 'stability', 'harmonics', 'availability')}
    both = design_only('compare', request(24, shore_km=60, options={'technology': 'compare'}, checks=off))
    alone = both and design_only('AC alone', request(24, shore_km=60, checks=off))
    if not alone:
        return
    t = both['technology']
    rows = {r['technology']: r for r in t['rows']}
    check('compare: both technologies', set(rows) == {'ac', 'hvdc'} and both['design']['technology'] == min(rows, key=lambda k: rows[k]['lcc']), t['text'])
    check('compare: AC as without HVDC', 'technology' not in alone or not alone['technology'], '')
    same = lambda r: (round(r['economics']['lcc'], 3), r['design']['cables'], r['design']['statcom_mvar'], r['design']['reactor_on_mvar'], r['checks']['load_flow']['p_poc_mw'])
    check('compare: the AC design is the one without HVDC', both['design']['technology'] == 'ac' and same(both) == same(alone), f'{both["economics"]["lcc"]:.0f} and {alone["economics"]["lcc"]:.0f}')
    # the table has the options before the studies correct them
    check('compare: cost in the table', abs(rows['ac']['lcc'] / alone['economics']['lcc'] - 1) < 0.02, f'{rows["ac"]["lcc"]:.0f}')
    ac, dc = ([p[k] for p in t['curve'] if p[k]] for k in ('ac', 'hvdc'))
    check('compare: cost grows with the length, AC faster', ac == sorted(ac) and dc == sorted(dc) and ac[-1] / ac[0] > dc[-1] / dc[0])
    check('compare: HVDC becomes cheaper at some length', 60 < (t['break_even_km'] or 0) < 275, str(t['break_even_km']))


def part_bipole():
    """1.8 GW: one bipole instead of two monopoles; after a failure of one pole the other goes on."""
    raw = request(120, shore_km=110, options={'technology': 'hvdc', 'dc_voltages': [525]}, checks={'pq': False, 'uq': False, 'stability': False, 'harmonics': False})
    out = dc_design('bipole', raw, dc_kv=525, links=1, poles=2, returns=1)
    if out:
        check('bipole: one outage takes half of the power', 'review' == out['checks']['dc_link']['status'] and any('trip of' in r['event'].lower() and '900 MW' in r['event'] for r in out['checks']['rvc']['rows']), out['checks']['dc_link']['text'][:160])


PARTS = {k[5:]: v for k, v in list(globals().items()) if k.startswith('part_')}
FAST = ('input', 'geometry', 'library', 'rvc', 'dynamic', 'interlink', 'split', 'count', 'links', 'cancel', 'small', 'again')

if __name__ == '__main__':
    for part in sys.argv[1:] or FAST:
        PARTS[part]()
    print(f'\n{len(FAILED)} failed' + (': ' + ', '.join(FAILED) if FAILED else ''))
    sys.exit(1 if FAILED else 0)
