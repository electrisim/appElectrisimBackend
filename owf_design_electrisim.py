# -*- coding: utf-8 -*-
"""Design of the electrical system of an offshore wind farm, from the turbines to the TSO's connection point.

    owf_design_study(raw, progress, cancel_event) -> result dict, {'error': message} or None (cancelled)

1. clean()        checks the request and fills in defaults
2. routes, sites  offshore substations (unless given), sea, land and grid cable routes (owf_geometry)
   cable count    how many export cables the power needs: ampacity in the soil, length and charging current (owf_sizing)
3. array cables   one OptiWindNet layout per array voltage, conductor and number of substations (array_cables_electrisim)
4. options        all export systems, ranked by life-cycle cost (owf_sizing)
5. sizing         reactive compensation of the best candidates from load flows at the corners of the requirement
6. checks         the chosen design run through Electrisim's own studies (owf_checks)

With 'fixed' (equipment) and 'layout' (of an earlier result) in the request nothing is optimised: _recalculate() runs the
chosen studies on the design as it is given. With 'only': 'export_cables' just the number of export cables is calculated.

The result holds the design, the alternatives, the checks, costs, and the network as an Electrisim payload with
drawing hints, from which the frontend makes the diagram.
"""
from __future__ import annotations

import concurrent.futures
import json
import math

import numpy as np

import array_cables_electrisim as array_study
import export_availability_electrisim as avail
import owf_geometry as geo
import cable_dynamic_rating as dyn
import owf_interlinks as interlinks
import owf_control as control
import owf_hvdc as hvdc
import owf_library as lib
import owf_sizing as sizing
from array_cables_electrisim import InputError, _flag, _list, _node, _number, _polygons
from owf_network import Plant, build, default_q_curve
from owf_progress import Report

MAX_LAYOUTS = 8
TYPICAL_MAX_KA = 63.0           # maximum short-circuit current of the grid where none was entered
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


def _export_voltages(value, default):
    """The export voltages to compare: any nominal voltage up to 420 kV."""
    if value in (None, '', []):
        return list(default)
    out = []
    for v in value if isinstance(value, list) else [value]:
        kv = _number(v, 'Export voltage (kV)', 60, 420)
        if kv not in out:
            out.append(kv)
    if len(out) > 5:
        raise InputError('At most five export voltages can be compared.')
    return out


def _pairs(value, ids):
    """The offshore substations the user wants an interlink between: pairs of their ids."""
    out = []
    for p in value if isinstance(value, list) else []:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or str(p[0]) == str(p[1]) or not {str(p[0]), str(p[1])} <= set(ids):
            raise InputError('An interlink joins two offshore substations of the map. Choose them again.')
        if tuple(sorted(map(str, p))) not in out:
            out.append(tuple(sorted(map(str, p))))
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


HARMONIC_TEXTS = {'background_values': 'background distortion', 'planning_levels': 'planning levels', 'emission_limits': 'emission limits of the plant',
                  'wtg_spectrum': 'harmonic currents of the turbine', 'statcom_spectrum': 'harmonic currents of the STATCOM'}


def _harmonic_data(raw):
    """Data of the TSO and of the manufacturers for the harmonic study, as its parameters (harmonic_assessment_electrisim._settings)."""
    import harmonic_assessment_presets as presets
    import harmonic_assessment_requirements as req
    out = {}
    text = lambda key: str(raw.get(key) or '').strip()[:60000]
    for key, name in HARMONIC_TEXTS.items():
        if text(key):
            if not req.parse_order_values(text(key)):
                raise InputError(f'Harmonic data: no values were found in the {name}. Write one order per row, for example "5 1.1", or "5:1.1, 7:0.8".')
            out[key] = text(key)
    out['background_type'] = _choices(raw.get('background_type'), tuple(presets.BACKGROUND_TYPES), ['fraction'], 'Background distortion')[0]
    if out['background_type'] == 'values' and 'background_values' not in out:
        raise InputError('Harmonic data: the background values of the TSO are missing.')
    if out['background_type'] != 'values':
        out.pop('background_values', None)
    out['background_percent_of_planning'] = _number(raw.get('background_percent_of_planning'), 'Background (% of the planning levels)', 0, 100, default=50)
    for key, name in (('planning_thd_pct', 'THD planning level (%)'), ('emission_thd_pct', 'THD limit of the plant (%)')):
        if raw.get(key) not in (None, ''):
            out[key] = _number(raw.get(key), name, 0.01, 100)
    for kind, models, name, default in (('wtg', presets.WTG_MODELS, 'turbine', 'tb928_gfl'), ('statcom', presets.STATCOM_MODELS, 'STATCOM', 'mmc_gfl')):
        model = out[f'{kind}_model'] = _choices(raw.get(f'{kind}_model'), tuple(models), [default], f'Harmonic model of the {name}')[0]
        if model == 'table':
            form = _choices(raw.get(f'{kind}_table_form'), tuple(presets.TABLE_FORMS), ['z_polar'], 'Columns of the admittance table')[0]
            unit = _choices(raw.get(f'{kind}_table_unit'), ('pu', 'si'), ['pu'], 'Unit of the admittance table')[0]
            table, errors = presets.parse_admittance_table(text(f'{kind}_admittance_table'), form, unit)
            if table is None:
                raise InputError(f'Harmonic data: the admittance table of the {name} needs at least two rows. ' + ' '.join(errors[:2]))
            out.update({f'{kind}_admittance_table': text(f'{kind}_admittance_table'), f'{kind}_table_form': form, f'{kind}_table_unit': unit})
    out['aggregation'] = _choices(raw.get('aggregation'), ('iec', 'coherent', 'vector'), ['iec'], 'Summation of the turbine emissions')[0]
    out['locus_type'] = _choices(raw.get('locus_type'), ('sector', 'tso', 'none'), ['sector'], 'Grid impedance')[0]
    if out['locus_type'] == 'tso':
        shapes, errors = presets.parse_loci(text('tso_loci_text'), 50.0)
        if not shapes:
            raise InputError('Harmonic data: the impedance loci of the TSO could not be read. ' + ' '.join(errors[:2]))
        out['tso_loci_text'] = text('tso_loci_text')
    return out


def _load_over_time(raw, wind):
    """The load of the cables over time (cable_dynamic_rating.Load) from the request."""
    key = str(raw.get('profile') or 'tb610_worst_case')
    if key == 'series':
        rows = raw.get('series')
        if not isinstance(rows, list) or not 168 <= len(rows) <= 43848:
            raise InputError('The load series needs between 168 (one week) and 43848 (five years) hourly values.')
        values = [_number(v, 'Load series', 0, 1e6) for v in rows]
        if not max(values) > 0:
            raise InputError('The load series has no value above zero.')
        return dyn.Load(f'load series of {len(values)} hours', series=values)
    if key == 'custom':
        steps = [(_number(r.get('load_pu'), 'Load of the event (pu)', 0, 1), _number(r.get('hours'), 'Duration of the event (h)', 0.1, 20000))
                 for r in _list(raw.get('steps'), 'steps of the load event', 20)]
        if not steps or max(s[0] for s in steps) < 0.999:
            raise InputError('The load event needs at least one step at full load (1 pu).')
        return dyn.Load('own load event', ((_number(raw.get('preload_pu'), 'Load before the event (pu)', 0, 1, default=0.7), tuple(steps)),))
    if key not in dyn.PROFILES:
        raise InputError(f'Unknown load of the cables: {key[:40]}.')
    events, name = dyn.PROFILES[key]['events'], dyn.PROFILES[key]['name']
    if key == 'tb610_worst_case':
        # the load before the event is the rms value of a normal year (TB 610, equation 13-2), at least the 0.70 of the example
        x, w = avail.wind_output_distribution(wind['mean_ms'], wind['k'], wind['cut_in'], wind['rated'], wind['cut_out'])
        rms = round(math.sqrt(float((np.asarray(x) ** 2 * np.asarray(w)).sum())), 3)
        if rms > events[0][0]:
            events, name = ((min(rms, 0.83), events[0][1]),), f'{name}, before it the {rms:g} pu rms load of the wind at the site'
    return dyn.Load(name, events)


FIXED = {'export_kv': (60, 420), 'circuits_per_station': (1, 8), 'transformers_per_circuit': (1, 4), 'trafo_off_mva': (5, 2000), 'trafo_on_mva': (5, 2000),
         'n_grid': (1, 8), 'reactor_off_mvar': (0, 1000), 'reactor_on_mvar': (0, 1000), 'statcom_mvar': (0, 2000), 'filter_mvar': (0, 2000), 'filter_reactor_mvar': (0, 2000), 'q_share_pct': (0, 100)}


LAND_FIXED = {**lib.LAND_SECTIONS, lib.OVERHEAD: tuple(sorted(n * a for n in (1, 2, 3, 4) for a in lib.OHL_CONDUCTORS))}


def _fixed(raw):
    """A given design to recalculate (see owf_sizing.fixed_option), or None."""
    if not isinstance(raw, dict) or not raw:
        return None
    if raw.get('dc_kv'):
        out = {'dc_kv': _choices([raw['dc_kv']], tuple(hvdc.LINKS), [320], 'DC voltage')[0], 'size_again': _flag(raw.get('size_reactive_again', False))}
        for k, limits in {'transformers_per_circuit': (1, 6), 'n_grid': (1, 8), 'trafo_off_mva': (5, 2000), 'trafo_on_mva': (5, 3000), 'converter_mva': (5, 3000), 'filter_mvar': (0, 2000), 'filter_reactor_mvar': (0, 2000)}.items():
            out[k] = _number(raw.get(k), k.replace('_', ' '), *limits, default=1 if k == 'n_grid' else 0 if k.startswith('filter') else None)
        out['transformers_per_circuit'], out['n_grid'] = int(out['transformers_per_circuit']), int(out['n_grid'])
        for k, sections in (('sea', hvdc.SECTIONS), ('landfall', hvdc.SECTIONS), ('land', hvdc.SECTIONS), ('grid', LAND_FIXED)):
            c = raw.get(k) if isinstance(raw.get(k), dict) else {'material': 'copper', 'area_mm2': 1200}
            if c.get('material') not in sections or c.get('area_mm2') not in sections[c['material']]:
                raise InputError(f'There is no {k} cable with {c.get("area_mm2")} mm² {c.get("material")}.')
            out[k] = (c['material'], int(c['area_mm2']))
        return out
    out = {k: _number(raw.get(k), k.replace('_', ' '), *limits, default=1 if k == 'n_grid' else 0 if k.endswith('mvar') else None)
           for k, limits in FIXED.items() if not (k == 'trafo_on_mva' and raw.get(k) in (None, ''))}
    out.setdefault('trafo_on_mva', 0.0)
    for k in ('circuits_per_station', 'transformers_per_circuit', 'n_grid'):
        out[k] = int(out[k])
    out['export_kv'] = float(out['export_kv'])
    known = {'sea': lib.SEA_SECTIONS, 'landfall': lib.LANDFALL_SECTIONS, 'land': LAND_FIXED, 'grid': LAND_FIXED}
    for k, sections in known.items():
        c = raw.get(k)
        if not isinstance(c, dict):
            out[k] = ('copper', 1200)
            continue
        material, area = str(c.get('material')), c.get('area_mm2')
        if material not in sections or area not in sections[material]:
            raise InputError(f'There is no {k} cable with {area} mm² {material}.')
        out[k] = (material, int(area))
    out['size_again'] = _flag(raw.get('size_reactive_again', False))
    return out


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
                          'use': c.get('use') if c.get('use') in ('sea', 'land', 'grid', 'interlink') else 'any',
                          'station': str(c.get('station') or '')[:120], 'proposed': _flag(c.get('proposed', False))})
    installed = p_mw * len(turbines)
    pq, uq, corners = _requirement(code)
    env = {k: _number(_dict(raw, 'environment').get(k), k.replace('_', ' '), 0.01 if 'temp' not in k else -5, 200, default=v)
           for k, v in lib.ENVIRONMENT.items()}
    for k in ('sea_armour', 'landfall_armour'):
        env[k] = _dict(raw, 'options').get(k) if _dict(raw, 'options').get(k) in lib.ARMOUR else 'steel'
    env['landfall_form'] = 'single_core' if _dict(raw, 'options').get('landfall_form') == 'single_core' else 'three_core'
    costs = {k: _number(_dict(raw, 'costs').get(k), f'Cost {k}', 0, 1e7, default=v) for k, v in lib.COSTS.items()}
    kv = _number(grid.get('kv'), 'Grid voltage (kV)', 60, 800, default=400)
    level = math.sqrt(3) * kv * (31.5 if kv < 160 else 40.0 if kv < 300 else 50.0)          # typical breaking capacity of the grid
    s_max = _number(grid.get('s_sc_max_mva'), 'Maximum short-circuit power (MVA)', 50, 3e5, default=round(math.sqrt(3) * kv * TYPICAL_MAX_KA))
    s_min = _number(grid.get('s_sc_min_mva'), 'Minimum short-circuit power (MVA)', 20, 3e5, default=round(min(s_max, max(0.2 * level, 5 * installed)), -2))
    if s_min > s_max:
        raise InputError('The minimum short-circuit power of the grid is above the maximum.')
    metals = ('copper', 'aluminium')
    weather = {'mean_ms': _number(wind.get('mean_ms'), 'Mean wind speed (m/s)', 3, 15, default=9.5), 'k': _number(wind.get('k'), 'Weibull k', 1, 5, default=2.2),
               'cut_in': _number(wind.get('cut_in'), 'Cut-in wind speed', 1, 6, default=3), 'rated': _number(wind.get('rated'), 'Rated wind speed', 7, 20, default=11),
               'cut_out': _number(wind.get('cut_out'), 'Cut-out wind speed', 15, 40, default=25),
               'other_losses_pct': _number(wind.get('other_losses_pct'), 'Wake and availability losses (%)', 0, 60, default=12)}
    env['load'] = _load_over_time(_dict(raw, 'cable_load'), weather)
    rel, gear, aux = _dict(raw, 'reliability'), _dict(raw, 'switchgear'), _dict(raw, 'auxiliary')
    busbars = {place: _choices(gear.get(f'{place}_busbar') or rel.get(old), ('double', 'single'), [default], f'{place.capitalize()} busbars')[0]
               for place, old, default in (('onshore', 'sl_busbar', 'double'), ('offshore', 'sm_busbar', 'single'))}
    # at the export voltage: a busbar for every export circuit, or one for all circuits of the substation
    busbars.update({f'{place}_export': _choices(gear.get(f'{place}_export_busbar'), ('block', 'single', 'double'), ['block'], f'{place.capitalize()} busbars at the export voltage')[0]
                    for place in ('onshore', 'offshore')})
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
        'rvc': {'limits': _choices(code.get('rvc_limits'), ('p28_infrequent', 'p28_very_infrequent', 'own'), ['p28_infrequent'], 'Limits of the rapid voltage change')[0],
                'max_pct': _number(code.get('rvc_max_pct'), 'Largest rapid voltage change (%)', 0.5, 20, default=5),
                'remanence_pu': _number(code.get('rvc_remanence_pu'), 'Remanent flux (pu)', 0, 0.9, default=0.5),
                'trafo_switching': _choices(code.get('trafo_switching'), ('auto', 'uncontrolled', 'controlled'), ['auto'], 'Switching of the transformers')[0]},
        'step_limit_pct': _number(code.get('voltage_step_pct'), 'Permitted voltage step (%)', 0.5, 10, default=3),
        'harmonic_set': str(code.get('harmonic_set') or 'iec')[:40],
        'array_voltages': _choices(opt.get('array_voltages'), [33.0, 66.0, 132.0], [66.0], 'Array voltage (kV)'),
        'export_voltages': _export_voltages(opt.get('export_voltages'), [220.0, 275.0] if kv > 291 else [220.0] if kv > 233 else [kv]),
        'interlink': _choices(opt.get('interlink'), ('auto', 'none', 'array', 'export'), ['auto'], 'Interlink between offshore substations')[0],
        'interlink_pairs': _pairs(opt.get('interlink_pairs'), [s['id'] for s in stations]),
        # on land: cables in the ground, or an overhead line
        **{f'{place}_line': _choices(opt.get(f'{place}_line'), ('cable', lib.OVERHEAD), ['cable'], f'{name}: cable or overhead line')[0]
           for place, name in (('land', 'Landfall to onshore substation'), ('grid', 'Onshore substation to grid connection'))},
        'busbars': busbars,
        'aux': {'mode': _choices(aux.get('mode'), ('combined', 'none'), ['combined'], 'Earthing and auxiliary transformers')[0],
                'load_mw': _number(aux.get('load_mw'), 'Auxiliary load of an offshore substation (MW)', 0.01, 20, default=0.8),
                'earth_fault_ka': _number(aux.get('earth_fault_ka'), 'Earth-fault current of an earthing transformer (kA)', 0.1, 10, default=1.0)},
        'array_materials': _choices(opt.get('array_material'), metals, ['aluminium'], 'Array cable conductor'),
        'sea_materials': _choices(opt.get('sea_materials'), metals, metals, 'Submarine cable conductor'),
        'landfall_materials': _choices(opt.get('landfall_materials'), metals, metals, 'Landfall cable conductor'),
        'land_materials': _choices(opt.get('land_materials'), metals, metals, 'Land cable conductor'),
        'topology': _choices(opt.get('topology'), ('radial', 'branched', 'ringed'), ['radial'], 'Array topology')[0],
        # None: calculated from the power and the ratings (owf_sizing.circuits_needed); 'needed' takes that number, 'compare' also one and two more
        'circuits_per_station': _choices(opt.get('circuits_per_station'), [1, 2, 3, 4, 5, 6, 7, 8], [], 'Export circuits per substation') or None,
        'circuits_rule': _choices(opt.get('circuits_rule'), ('needed', 'compare'), ['needed'], 'Rule for the number of export cables')[0],
        'circuit_table': {}, 'flow_count': {}, 'keep_reactor': set(), 'harmonic': _harmonic_data(_dict(raw, 'harmonic')),
        'offshore_reactor': _choices(opt.get('offshore_reactor'), ('auto', 'half', 'none'), ['auto'], 'Offshore shunt reactors')[0],
        'fixed': _fixed(raw.get('fixed')),
        'reliability': {'connection_mw': _number(rel.get('connection_mw'), 'Connection capacity (MW)', 1, 20000, default=0),
                        # a busbar of its own for every circuit is a single one
                        'sl_busbar': busbars['onshore'], 'sl_lv_busbar': 'double' if busbars['onshore_export'] == 'double' else 'single',
                        'sm_busbar': 'double' if busbars['offshore_export'] == 'double' else 'single',
                        'cdf_basis': _choices(rel.get('cdf_basis'), ('capability', 'connection'), ['capability'], 'CDF basis')[0]},
        'weather': weather,
        'min_grid_circuits': int(_number(opt.get('min_grid_circuits'), 'Smallest number of grid connection circuits', 1, 6, default=1)),
        'filter': _choices(opt.get('harmonic_filter'), ('auto', 'none'), ['auto'], 'Harmonic filter')[0],
        'filter_compensation': _number(opt.get('filter_compensation_pct'), 'Compensation of the harmonic filter (%)', 0, 120, default=100) / 100,
        'trafo_factors': _choices(opt.get('transformer_factors'), [1.0, 1.25, 1.5, 2.0], [1.0, 1.25, 1.5], 'Transformer rating factor'),
        'array_rating_factor': _number(opt.get('array_rating_factor'), 'Array cable rating factor', 0.3, 1.2, default=0.9),
        'max_per_string': opt.get('max_turbines_per_string'),
        'array_sections': int(_number(opt.get('array_sections'), 'Different cross-sections of the array cables', 1, 9, default=3)),
        'export_sections': int(_number(opt.get('export_sections'), 'Different cross-sections of the export cables', 1, 3, default=3)),
        'loading_limit': _number(opt.get('max_cable_loading_pct'), 'Maximum cable loading (%)', 50, 100, default=97) / 100.0,
        'statcom_margin': 1 + _number(opt.get('statcom_margin_pct'), 'STATCOM margin (%)', 0, 100, default=5) / 100.0,
        'statcom_min_mvar': _number(opt.get('statcom_min_mvar'), 'Smallest STATCOM per circuit (Mvar)', 0, 500, default=0),
        # reactive power of the turbines: where it lowers the cost, for the charging of the export cables as well, or none
        'turbine_q': _choices(opt.get('turbine_q'), ('cost', 'compensate', 'none'), ['cost'], 'Reactive power of the wind turbines')[0],
        'length_allowance_pct': _number(opt.get('length_allowance_pct'), 'Cable length allowance (%)', 0, 50, default=3),
        'landfall_km': _number(opt.get('landfall_km'), 'Length of the landfall drilling (km)', 0, 5, default=1.0),
        'data_set': _choices(opt.get('failure_data'), ('tso', 'cigre', 'lowest'), ['tso'], 'Failure data')[0],
        'env': env, 'costs': costs,
        'checks': {k: _flag(_dict(raw, 'checks').get(k, k != 'availability')) for k in ('pq', 'uq', 'short_circuit', 'stability', 'harmonics', 'availability')},
        'control': control.clean(_dict(raw, 'control'), _number, _choices, _flag),
        'trafo_wt': None,
    }
    most = _number(opt.get('max_turbine_q_pct'), 'Reactive power used from the turbines (%)', 0, 100, default=100) / 100
    if ctx['turbine_q'] == 'compensate' and most < 0.01:
        raise InputError('The turbines cannot compensate the export cables with 0 % of their reactive power. Raise the largest share, or let the design do without it.')
    ctx['q_shares'] = [0.0] if ctx['turbine_q'] == 'none' else sorted({most, *(s for s in (1.0, 0.75, 0.5, 0.25, 0.0) if s < most and (s or ctx['turbine_q'] == 'cost'))}, reverse=True)
    ctx['checks']['detail'] = _flag(_dict(raw, 'checks').get('detail', False))         # the capability studies with all their load flows
    ctx['technology'] = _choices(opt.get('technology'), ('ac', 'hvdc', 'compare'), ['ac'], 'Export technology')[0]
    if ctx['fixed']:
        ctx['technology'] = 'hvdc' if ctx['fixed'].get('dc_kv') else 'ac'
        for place in ('land', 'grid'):          # the equipment says what it is
            if place == 'grid' or ctx['technology'] == 'ac':
                ctx[f'{place}_line'] = lib.OVERHEAD if ctx['fixed'][place][0] == lib.OVERHEAD else 'cable'
    ctx['hvdc'] = {'voltages': _choices(opt.get('dc_voltages'), tuple(hvdc.LINKS), list(hvdc.LINKS), 'DC voltage (kV)'),
                   'max_link_mw': _number(opt.get('dc_max_link_mw'), 'Largest power of an HVDC link (MW)', 50, 3000) if opt.get('dc_max_link_mw') not in (None, '') else None,
                   'max_loss_mw': _number(opt.get('dc_max_loss_mw'), 'Largest permitted loss of power (MW)', 50, 5000) if opt.get('dc_max_loss_mw') not in (None, '') else None,
                   'loss_pct': _number(opt.get('dc_converter_loss_pct'), 'Losses of a converter at full power (%)', 0.1, 3, default=0.8)}
    ctx['overrides'] = {k: None if site.get(k) in (None, '') else _number(site[k], f'{k.replace("_", " ")}', 0, 500)
                        for k in ('sea_km', 'land_km', 'grid_km')}
    if ctx['poc'] is None and ctx['overrides']['sea_km'] is None:
        raise InputError('The grid connection point is missing. Place it on the map or enter the cable lengths.')
    ctx['eco'] = sizing.Economics(
        {'price_eur_mwh': _number(eco.get('price_eur_mwh'), 'Energy price (EUR/MWh)', 0, 1000, default=75),
         'discount_pct': _number(eco.get('discount_pct'), 'Discount rate (%)', 0, 30, default=6),
         'years': _number(eco.get('years'), 'Lifetime (years)', 1, 60, default=30),
         'opex_pct': _number(eco.get('opex_pct'), 'Operation and maintenance (% of the investment per year)', 0, 20, default=1.5)},
        weather)
    count = opt.get('substations')
    auto = [1] if installed <= 900 else [1, 2] if installed <= 1600 else [2, 3]
    ctx['station_counts'] = [len(stations)] if stations else _choices(count, [1, 2, 3, 4], auto, 'Number of offshore substations')
    return ctx


# --------------------------------------------------------------------------------------------- site

def platform_plan(ctx):
    """The converter platforms of the HVDC options: those on the map if their number is right, otherwise placed by the design."""
    out, given = [], ctx['given_stations']
    for count in sorted({hvdc.platforms_needed(ctx, kv) for kv in ctx['hvdc']['voltages']}):
        if count > 4:
            ctx['notes'].append(f'HVDC with {count} converter platforms was left out: at most 4 can be calculated.')
            continue
        own = len(given) == count
        before = ctx.get('notes') or []
        stations, routes = site_plan({**ctx, 'station_counts': [count], 'given_stations': given if own else [], 'platforms': True}, ctx)[0]
        ctx['notes'] = list(dict.fromkeys(before + ctx['notes']))
        if not own:
            for i, s in enumerate(stations):
                name = f'Converter platform {i + 1}'
                for r in routes:
                    r['name'] = r['name'].replace(f'route {s["name"]}', f'route {name}')
                s.update(id=f'owf_platform_{i + 1}', name=name)
            if given:
                ctx['notes'].append(f'HVDC needs {count} converter platform(s) here, not {len(given)}: the design placed {"it" if count == 1 else "them"}, and the turbines are connected to {"it" if count == 1 else "them"} directly.')
        out.append((stations, routes))
    return out


def site_plan(ctx, home=None):
    """Routes and lengths on land, and the cable layouts to calculate. home: the request to store the common results in, if it is not ctx."""
    home = ctx if home is None else home
    points = [(t['lat'], t['lng']) for t in ctx['turbines']]
    plane = home['plane'] = geo.Plane(points)
    at = lambda p: None if p is None else plane.xy(p['lat'], p['lng'])
    exclusions = [plane.polygon(p['coords']) for p in ctx['exclusions']]
    allowance = 1 + ctx['length_allowance_pct'] / 100.0
    poc, onshore, landfall = at(ctx['poc']), at(ctx['onshore']), at(ctx['landfall'])
    notes, routes = [], []

    def corridor(use, station, start):
        rows = [c for c in ctx['corridors'] if c['use'] in (use, 'any')]
        polygons = [plane.polygon(c['coords']) for c in rows if not c['line']]
        # every offshore substation has its own line, or shares one that is not tied to another substation
        rows = [c for c in ctx['corridors'] if c['line'] and c['use'] == use and c['station'] in ('', station)]
        own = [c for c in rows if c['station']] or rows
        if not own and ctx.get('platforms'):        # a platform placed by the design joins the route of the nearest substation where it is best
            best = None
            for c in ctx['corridors']:
                if not c['line'] or c['use'] != use:
                    continue
                p = plane.polygon(c['coords'])
                p = p if np.hypot(*(p[-1] - target)) <= np.hypot(*(p[0] - target)) else p[::-1]
                for k in range(len(p) - 1):
                    total = float(np.hypot(*(p[k] - start))) + geo.length(p[k:])
                    if best is None or total < best[0]:
                        best = total, p[k:]
            return polygons, None if best is None else best[1]
        lines = [plane.polygon(c['coords']) for c in own]
        return polygons, min(lines, key=lambda p: min(np.hypot(*(p[0] - start)), np.hypot(*(p[-1] - start)))) if lines else None

    def way(a, b, use, name, station=''):
        polygons, line = corridor(use, station, a)
        path, msg = geo.route_around(a, b, polygons, exclusions, xy if use == 'sea' else (), line)
        notes.extend(m for m in msg if m not in notes)
        km = geo.length(path) / 1000.0 * allowance
        override = ctx['overrides'][f'{use}_km']
        if override is not None:
            km = override
        routes.append({'use': use, 'name': name, 'km': round(km, 3), 'coords': [plane.latlng(p) for p in path]})
        return km
    over = ctx['overrides']
    end = onshore if onshore is not None else poc                          # end of the export cable
    target = landfall if landfall is not None else end                     # where the submarine cables go
    xy = np.array([plane.xy(*p) for p in points])
    over_land = lambda place: 'Overhead line route' if ctx[f'{place}_line'] == lib.OVERHEAD else 'Land cable route'
    home['land_km'] = way(landfall, end, 'land', over_land('land')) if landfall is not None and end is not None else over['land_km'] or 0.0
    if onshore is not None and poc is not None:
        home['grid_km'] = way(onshore, poc, 'grid', 'Grid connection route')
    else:
        home['grid_km'] = over['grid_km'] or 0.0
    home['has_landfall'] = ctx['landfall_km'] > 0
    home['target'], home['way'], home['routes'], home['notes'] = target, way, routes, notes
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
            s['sea_km'] = max(way(plane.xy(s['lat'], s['lng']), target, 'sea', f'Submarine cable route {s["name"]}', s['id']), 0.05)
            station_routes += routes[before:]
            del routes[before:]
        plans.append((stations, station_routes))
    return plans


def _station_mw(ctx, row, least):
    """Most power of one offshore substation with the calculated number of export cables (a row of ctx['circuit_table']). With the reactive
    power of the grid code a cable carries less than in the first estimate, but the turbines can always be shared out equally (least)."""
    n = row['needed_per_station']
    first = n * min(row['capacity_mw'], row['max_circuit_mw'])
    flows = [row['station_mw'] * 100.0 * ctx['loading_limit'] / x['loading_pct'] for x in row.get('with_mvar') or [] if x['fits'] and x.get('loading_pct') and x['circuits'] == n]
    return first if first < least else max(least, min([first] + flows))


def array_layouts(ctx, plans, report, cancel_event):
    """One OptiWindNet layout per array voltage and set of substations, with electrical data."""
    env, f = lib.env_key(ctx['env']), ctx['frequency']
    jobs = [(kv, metal, stations, routes) for stations, routes, _tech in plans for kv in ctx['array_voltages'] for metal in ctx['array_materials']]
    techs = [tech for _s, _r, tech in plans for _kv in ctx['array_voltages'] for _metal in ctx['array_materials']]
    if len(jobs) > MAX_LAYOUTS:
        ctx['notes'].append(f'Only {MAX_LAYOUTS} of {len(jobs)} array cable layouts were calculated. Tick fewer array voltages or numbers of substations to compare the others.')
    jobs = jobs[:MAX_LAYOUTS]

    def share_limit(n):
        """Most power of one of n substations: what the calculated number of export cables carries, if the turbines can be
        shared out like that. Otherwise one turbine too many would ask for another export cable."""
        least = math.ceil(len(ctx['turbines']) / n) * ctx['turbine']['p_mw']
        loose = max(math.ceil(1.12 * ctx['installed_mw'] / n), least)
        limits = [_station_mw(ctx, r, least) for (_kv, count), r in ctx['circuit_table'].items() if count == n and r['needed_per_station']]
        return min([x for x in limits if x >= least] + [loose])

    def station_limit(n, tech):
        """Most power of one of n substations or converter platforms, for every technology of this layout that can work with n of them."""
        limits = [share_limit(n)] if 'ac' in tech else []
        if 'hvdc' in tech:
            limits += [hvdc.limit_mw(ctx, kv) for kv in ctx['hvdc']['voltages'] if hvdc.platforms_needed(ctx, kv) <= n]
        return min(limits, default=None) if n > 1 else None

    def run(job):
        (kv, metal, stations, routes), tech = job
        sections = lib.ARRAY_SECTIONS[int(kv)][metal]
        cables = [lib.sea_cable(kv, metal, a, env, 1, 'array', f) for a in sections]
        cables = [{**c, 'kind': 'array'} for c in cables]
        limit = station_limit(len(stations), tech)
        result = array_study.array_cables_study({
            'turbines': ctx['turbines'],
            'substations': [{**s, 'max_feeders': None, 'max_mw': limit} for s in stations],
            'areas': ctx['areas'], 'exclusions': ctx['exclusions'], 'barriers': [{'coords': r['coords']} for r in routes if r['use'] == 'sea'], 'topology': ctx['topology'], 'ring_backup': ctx['topology'] == 'ringed',
            'balanced': True, 'method': 'fast', 'time_limit_s': 5, 'voltage_kv': kv, 'power_factor': 0.95,
            'max_cable_types': ctx['array_sections'], 'rating_factor': ctx['array_rating_factor'], 'max_turbines_per_string': ctx['max_per_string'],
            'length_allowance_pct': ctx['length_allowance_pct'], 'extra_per_end_m': 60,
            'cables': [{'name': c['name'], 'max_i_ka': c['max_i_ka'], 'r_ohm_per_km': c['r_ohm_per_km'],
                        'cost_per_km': lib.cable_cost(ctx['costs'], c)} for c in cables]}, None, cancel_event)
        return result, cables

    out, problems = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, zip(jobs, techs)))
    for (kv, metal, stations, routes), tech, (result, cables) in zip(jobs, techs, results):
        if result is None:
            return None
        if result.get('error'):
            problems.append(f'{kv:g} kV {metal}: {result["error"]}')
            continue
        # only the cross-sections in use, the smallest one first
        used = sorted({s['cable'] for s in result['sections']}, key=lambda i: cables[i]['area_mm2'])
        result = {**result, 'cables': [result['cables'][i] for i in used],
                  **{k: [{**r, 'cable': used.index(r['cable'])} for r in result[k]] for k in ('sections', 'cable_totals')}}
        result['cable_totals'].sort(key=lambda r: r['cable'])
        cables = [cables[i] for i in used]
        by_id = {r['id']: r for r in result['substations']}
        rows = [{**s, 'mw': by_id[s['id']]['mw'], 'strings': by_id[s['id']]['strings']} for s in stations if s['id'] in by_id]
        rows = [s for s in rows if s['mw'] > 0]
        routes = _clear_exports(ctx, result, rows, routes)
        w = 2 * math.pi * f
        charging = sum(w * cables[s['cable']]['c_nf_per_km'] * 1e-9 * s['length_km'] * kv ** 2 for s in result['sections'])
        out.append({**result, 'index': len(out), 'kv': kv, 'material': metal, 'cables': cables, 'stations': rows, 'routes': routes, 'charging_mvar': charging, 'tech': tech})
    if not out:
        raise InputError('No array cable layout was found. ' + ' '.join(problems))
    ctx['notes'] += [f'Array layout skipped, {p}' for p in problems]
    return out


def _clear_exports(ctx, result, stations, routes):
    """Array cables do not cross export cables. Where no such layout was found the export cables go another way through the wind farm,
    except those the user drew. Changes the lengths of the stations and the checks of the layout; returns the routes."""
    checks = result['checks']
    if not checks.get('barrier_crossings') or ctx['overrides']['sea_km'] is not None:
        return routes
    plane = ctx['plane']
    lines = [plane.polygon(s['coords']) for s in result['sections']]
    turbines = np.array([plane.xy(t['lat'], t['lng']) for t in ctx['turbines']])
    drawn = {c['station'] for c in ctx['corridors'] if c['line'] and c['use'] == 'sea' and not c['proposed']}
    out, left, allowance = [], 0, 1 + ctx['length_allowance_pct'] / 100.0
    paths = {r['name']: plane.polygon(r['coords']) for r in routes if r['use'] == 'sea'}
    for r in routes:
        s = next((s for s in stations if r['use'] == 'sea' and r['name'] == f'Submarine cable route {s["name"]}'), None)
        if s is None:
            out.append(r)
            continue
        path, now = paths[r['name']], geo.crossings(paths[r['name']], lines)
        if now and '' not in drawn and s['id'] not in drawn:
            # the part inside the wind farm is new; outside the route stays
            away = [min(np.hypot(*(turbines - p).T)) > 1500 for p in path]
            k = next((i for i in range(1, len(path)) if all(away[i:])), len(path) - 1)
            join, rest = path[k], path[k + 1:]
            far = join - path[k - 1]
            for part in np.linspace(0.1, 0.9, 9):               # not farther out than needed
                p = path[k - 1] + part * far
                if all(min(np.hypot(*(turbines - (p + q * (join - p))).T)) > 1500 for q in (0.0, 0.25, 0.5, 0.75)):
                    join, rest = p, path[k:]
                    break
            new = np.vstack([geo.route_clear(path[0], join, lines, turbines, [p for n, p in paths.items() if n != r['name']]), rest]) if len(rest) else \
                geo.route_clear(path[0], join, lines, turbines, [p for n, p in paths.items() if n != r['name']])
            better = geo.crossings(new, lines)
            if better < now:
                more = (geo.length(new) - geo.length(path)) / 1000.0 * allowance
                ctx['notes'].append(f'The export cable of {s["name"]} takes another way out of the wind farm ({more:+.1f} km), so that array cables do not cross it.')
                s['sea_km'], now, paths[r['name']] = s['sea_km'] + more, better, new
                r = {**r, 'km': round(s['sea_km'], 3), 'coords': [plane.latlng(p) for p in new]}
        left += now
        out.append(r)
    checks['barrier_crossings'] = left
    result['warnings'] = [w for w in result.get('warnings', []) if 'cross an export cable' not in w] + (
        [f'{left} crossing(s) of array cables with export cables are left: no way around them was found.'] if left else [])
    return out


# --------------------------------------------------------------------------------------------- study

def owf_design_study(raw, progress=None, cancel_event=None):
    try:
        return _study(raw, progress or (lambda kind, payload: None), cancel_event)
    except (InputError, sizing.DesignError) as exc:
        return {'error': str(exc)}


def _given_layout(ctx, raw):
    """The array layout of an earlier result, checked against the turbines of this request."""
    old = InputError('The array cables do not belong to this site. Run the whole design again.')
    try:
        kv, specs = float(raw['kv']), [(str(m), int(a)) for m, a in raw['cable_specs']]
        if kv not in (33.0, 66.0, 132.0) or not 0 < len(specs) <= 3 or any(m not in ('copper', 'aluminium') or not 50 <= a <= 3000 for m, a in specs):
            raise old
        ids = {t['id'] for t in ctx['turbines']}
        stations = [{**_node(s, 'Offshore substation'), 'strings': int(s['strings'])} for s in _list(raw['stations'], 'offshore substations', 4)]
        for s, r in zip(stations, raw['stations']):
            s['mw'] = _number(r['mw'], 'MW', 0, 1e5)
        names = {s['id'] for s in stations}
        strings = [{'string': int(s['string']), 'substation': str(s['substation']), 'n': int(s['n']), 'mw': _number(s['mw'], 'MW', 0, 1e5),
                    'length_km': _number(s['length_km'], 'km', 0, 1e4), 'max_loading_pct': _number(s['max_loading_pct'], '%', 0, 1e3),
                    'turbines': [str(t) for t in s['turbines']]} for s in _list(raw['strings'], 'strings', 400)]
        numbers = {s['string'] for s in strings}
        sections = []
        for s in _list(raw['sections'], 'array cable sections', 1200):
            row = {'string': int(s['string']), 'cable': int(s['cable']), 'from': str(s['from']), 'to': str(s['to']),
                   'length_km': _number(s['length_km'], 'km', 0, 1e3), 'load_mw': _number(s['load_mw'], 'MW', 0, 1e4),
                   'normally_open': bool(s['normally_open']), 'coords': [[float(a), float(b)] for a, b in s['coords'][:400]]}
            if not 0 <= row['cable'] < len(specs) or row['string'] not in numbers or not {row['from'], row['to']} <= ids | names:
                raise old
            sections.append({**s, **row})
        if sorted(t for s in strings for t in s['turbines']) != sorted(ids) or any(s['substation'] not in names for s in strings) or \
                abs(sum(s['mw'] for s in strings) - ctx['installed_mw']) > 0.01 * ctx['installed_mw']:
            raise old
        totals = {k: v for k, v in raw['totals'].items() if isinstance(v, (int, float, bool))}
        _number(totals['losses_mw'], 'losses', 0, 1e4)
        rows = [{**r, 'cable': int(r['cable']), 'length_km': _number(r['length_km'], 'km', 0, 1e5)} for r in raw['cable_totals']]
        if any(not 0 <= r['cable'] < len(specs) for r in rows):
            raise old
        before = [_number(v, 'rating', 0.01, 10) for v in raw['ratings_ka']]
    except InputError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        raise old
    env, f = lib.env_key(ctx['env']), ctx['frequency']
    cables = [{**lib.sea_cable(kv, m, a, env, 1, 'array', f), 'kind': 'array'} for m, a in specs]
    factor = max(b / c['max_i_ka'] for b, c in zip(before, cables))         # the laying conditions may have changed
    for s in strings:
        s['max_loading_pct'] *= factor
    charging = sum(2 * math.pi * f * cables[s['cable']]['c_nf_per_km'] * 1e-9 * s['length_km'] * kv ** 2 for s in sections)
    return {'index': 0, 'kv': kv, 'cables': cables, 'stations': stations, 'strings': strings, 'sections': sections, 'totals': totals,
            'checks': raw.get('checks') if isinstance(raw.get('checks'), dict) else {}, 'cable_totals': rows, 'charging_mvar': charging}


def _recalculate(raw, ctx, say, stopped):
    """The studies on a design the user changed: nothing is optimised, only what is asked for is calculated."""
    import owf_checks
    given = raw.get('layout') if isinstance(raw.get('layout'), dict) else {}
    layout = _given_layout(ctx, given)
    ctx['given_stations'], ctx['station_counts'] = layout['stations'], [len(layout['stations'])]
    ctx['platforms'] = ctx['technology'] == 'hvdc'          # the same cable routes as in platform_plan()
    say('Cable ratings and lengths of the changed design', 'routes')
    stations, routes = site_plan(ctx)[0]
    for s, r in zip(layout['stations'], stations):
        s['sea_km'] = r['sea_km']
    layout['routes'] = routes
    ctx['trafo_wt'] = lib.transformer('turbine', round(ctx['turbine']['sn_mva'] * 1.03, 2), layout['kv'], ctx['turbine']['lv_kv'])
    o = (hvdc if ctx['technology'] == 'hvdc' else sizing).fixed_option(ctx, layout, ctx['fixed'])
    if ctx['fixed']['size_again']:
        say('Reactive power compensation: load flows at the corners of the requirement', 'reactive')
        if owf_checks._size(ctx, layout, o, stopped) is None:
            return None
        say.finish('reactive', _compensation_text(o))
    o['sized'] = True
    checks = owf_checks.verify(ctx, layout, o, say, stopped)
    if checks is None:
        return None
    return _result(ctx, layout, o, checks, [_row(o, True)], {}, [], 1, say, stopped)


def _study(raw, progress, cancel_event):
    import owf_checks
    stopped = lambda: cancel_event is not None and cancel_event.is_set()
    ctx = clean(raw)
    if raw.get('only') == 'export_cables':
        return export_cables(ctx, None, None, stopped, lambda text: progress('progress', text))
    if raw.get('only') == 'cables':
        return cable_layout(ctx, progress, cancel_event)
    say = Report(progress, ctx['checks'], ctx['fixed'] and ('size' if ctx['fixed']['size_again'] else 'given'), ctx['technology'])
    if ctx['fixed']:
        return _recalculate(raw, ctx, say, stopped)
    ctx['trafo_wt'] = lib.transformer('turbine', round(ctx['turbine']['sn_mva'] * 1.03, 2), 66.0, ctx['turbine']['lv_kv'])
    say('Cable routes and offshore substation sites', 'routes')
    want = ctx['technology']
    plans = site_plan(ctx) if want != 'hvdc' else []
    platforms = platform_plan(ctx) if want != 'ac' else []
    say.finish('routes', _routes_text(ctx, plans or platforms))
    say('Number of export cables: ampacity, length, charging current and the reactive power of the grid code', 'count')
    counted = export_cables(ctx, plans, platforms, stopped, say)
    if stopped():
        return None
    say.finish('count', '; '.join(filter(None, [_count_text(counted['rows']), *[x['text'] for x in counted['hvdc']]])))
    plans = _merge(plans, platforms)
    say(f'Array cables: {min(MAX_LAYOUTS, len(plans) * len(ctx["array_voltages"]) * len(ctx["array_materials"]))} layout(s) with OptiWindNet', 'array')
    layouts = array_layouts(ctx, plans, say, cancel_event)
    if layouts is None or stopped():
        return None
    say.finish('array', '; '.join(f'{x["kv"]:g} kV {x["material"]}, {len(x["stations"])} substation(s): {x["totals"]["strings"]} strings, {x["totals"]["length_km"]:.0f} km' for x in layouts))
    say('Export system: comparing the options', 'options')
    everything, rejected = sizing.options(ctx, [x for x in layouts if 'ac' in x['tech']]) if want != 'hvdc' else ([], {})
    links, refused = hvdc.options(ctx, [x for x in layouts if 'hvdc' in x['tech']]) if want != 'ac' else ([], {})
    rejected.update(refused)
    dc = _best_link(ctx, layouts, links, say, stopped) if links else None
    if stopped():
        return None
    if dc and not everything:
        return _hvdc_result(ctx, layouts, dc, [], links, rejected, len(everything) + len(links), say, stopped)
    if not everything:
        raise sizing.DesignError('No export system is possible with these settings: ' + '; '.join(rejected) + '.')
    group = lambda o: (o['array_kv'], o['stations'], o['export_kv'], o['n_circuits'])
    leaders = {}
    for o in everything:
        leaders.setdefault(group(o), o)
    for o in leaders.values():
        o['conductors'] = sizing.conductors(ctx, layouts, everything, o)
    # with the calculated number of export cables one more is only tried when a design with that number does not pass
    batches = [b for b in ([o for o in leaders.values() if not o['spare']], [o for o in leaders.values() if o['spare']]) if b]
    say.finish('options', f'{len(everything)} possible combinations, the best {min(MAX_CANDIDATES, len(batches[0]))} are designed in detail')
    rows, compared, notes, before = [], [], [], {}
    best = checks = problem = None
    for number, batch in enumerate(batches):
        more = number + 1 < len(batches)
        if number:
            notes.append('The calculated number of export cables did not meet every requirement: one more per offshore substation was designed as well.')
            say(notes[-1])
        candidates = batch[:MAX_CANDIDATES]
        for i, o in enumerate(candidates, 1):
            say(f'Reactive power compensation of candidate {i} of {len(candidates)}, {_name(o)}: load flows at the corners of the requirement', 'reactive')
            _set_wt(ctx, o)
            try:
                if sizing.size_reactive(ctx, layouts[o['layout']], o, stopped) is None:
                    return None
                o['sized'] = True
                row = ctx['circuit_table'].get((o['export_kv'], o['stations']))
                if row:
                    row['load_flow'][o['n_circuits']] = max(r['export'] for r in o['need'])
            except sizing.DesignError as exc:
                problem = exc
        candidates = sorted((o for o in candidates if o.get('sized')), key=lambda o: (bool(o.get('notes')), o['lcc']))
        # as they were compared: the chosen design changes afterwards (harmonic filter, corrections from the studies)
        batch = sorted(batch, key=lambda o: o['lcc'])[:12]
        compared += batch
        rows += [_row(o, False) for o in batch]
        if candidates:
            say.finish('reactive', f'{_name(candidates[0])}: {_compensation_text(candidates[0])}' + (', before the harmonic filter' if ctx['checks']['harmonics'] else ''))
        if dc and not number and (not candidates or dc['lcc'] < candidates[0]['lcc']):
            found = _hvdc_result(ctx, layouts, dc, candidates + [o for o in batch if o not in candidates], links, rejected, len(everything) + len(links), say, stopped, last=not candidates)
            if found is not False:                  # it passes its checks, or there is nothing else
                return found
            notes.append(f'The option {_name(dc)} does not pass its checks.')
            say.again('HVDC does not pass its checks, trying AC')
        before.update({id(o): {**o, 'capex': dict(o['capex'])} for o in candidates})
        for o in candidates:
            _set_wt(ctx, o)
            name, last = _name(o), o is candidates[-1] and not more
            try:
                found = owf_checks.verify(ctx, layouts[o['layout']], o, say, stopped, last=last)
            except sizing.DesignError as exc:
                problem = exc
                notes.append(f'The option {name} was given up: {exc}')
                say.again(f'{name} was given up, trying the next option')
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
            if not last:
                say.again(f'{name} does not meet every requirement, trying the next option')
                say(f'{notes[-1]} Trying the next option')
        if best is not None and all(v['status'] != 'fail' for v in checks.values()):
            break
    if best is None:
        raise problem
    layout = layouts[best['layout']]
    _set_wt(ctx, best)
    for row, o in zip(rows, compared):
        row['chosen'] = o is best
    out = _result(ctx, layout, best, checks, rows + _link_rows(links, dc, False), rejected, notes, len(everything) + len(links), say, stopped)
    return _with_comparison(ctx, layouts, out, before[id(best)], dc)


def cable_layout(ctx, progress, cancel_event):
    """The cables on the map before the design: array cables of the first array voltage and conductor, the routes of the export cables and
    the interlinks the user wants. The design finds the same layout again."""
    hvdc_only = ctx['technology'] == 'hvdc'
    progress('progress', 'Cable routes')
    plans, platforms = ([], platform_plan(ctx)) if hvdc_only else (site_plan(ctx), [])
    export_cables(ctx, plans, platforms, lambda: bool(cancel_event and cancel_event.is_set()), lambda text: progress('progress', text), only_number=True)
    progress('progress', 'Array cables with OptiWindNet')
    one = {**ctx, 'array_voltages': ctx['array_voltages'][:1], 'array_materials': ctx['array_materials'][:1]}
    layouts = array_layouts(one, _merge(plans, platforms)[:1], None, cancel_event)
    if layouts is None:
        return None
    layout = layouts[0]
    links = interlinks.pairs(ctx, layout) if len(layout['stations']) > 1 and ctx['interlink'] != 'none' and not hvdc_only else []
    names = [s['name'] for s in layout['stations']]
    return json.loads(json.dumps({
        'array_kv': layout['kv'], 'material': layout['material'],
        'layout': {'cables': [c['name'] for c in layout['cables']], 'sections': layout['sections'], 'strings': layout['strings'], 'stations': layout['stations'], 'totals': layout['totals'], 'checks': layout['checks']},
        'routes': ctx['routes'] + layout['routes'] + [{'use': 'interlink', 'name': f'Interlink {names[p["a"]]} - {names[p["b"]]}', 'km': p['km'], 'coords': p['coords']} for p in links],
        'notes': list(dict.fromkeys(ctx['notes'] + layout.get('warnings', [])))}, default=_plain))


def _merge(plans, platforms):
    """AC and HVDC plans as one list of (stations, routes, technologies); the same substations are only laid out once."""
    place = lambda stations: tuple(sorted((round(s['lat'], 5), round(s['lng'], 5)) for s in stations))
    out = [(stations, routes, {'ac'}) for stations, routes in plans]
    for stations, routes in platforms:
        same = next((p for p in out if place(p[0]) == place(stations)), None)
        if same:
            same[2].add('hvdc')
        else:
            out.append((stations, routes, {'hvdc'}))
    return out


def _best_link(ctx, layouts, links, say, stopped):
    """The best HVDC option of every DC voltage, with its converter sized; the cheapest of them."""
    out = []
    for kv in ctx['hvdc']['voltages']:
        o = next((x for x in links if x['hvdc']['dc_kv'] == kv), None)
        if o is None or stopped():
            continue
        say(f'Converter rating of {_name(o)}: load flows at the corners of the requirement', 'reactive')
        _set_wt(ctx, o)
        if hvdc.size_converter(ctx, layouts[o['layout']], o, stopped) is None:
            return None
        o['sized'] = True
        out.append(o)
    best = min(out, key=lambda o: o['lcc'], default=None)
    if best:
        say.finish('reactive', f'{_name(best)}: converter on land of {best["hvdc"]["converter_mva"]:g} MVA' + (' per pole' if best['hvdc']['poles'] > 1 else '') + ', no STATCOM needed')
    return best


def _link_rows(links, best, chosen):
    """HVDC in the table of the options: the two best of each voltage."""
    out = []
    for kv in hvdc.LINKS:
        out += [_row(o, chosen and o is best) for o in [x for x in links if x['hvdc']['dc_kv'] == kv][:2]]
    return out


def _hvdc_result(ctx, layouts, o, others, links, rejected, compared, say, stopped, last=True):
    """Checks and result of a design with HVDC. False when it fails a check and another option is left."""
    import owf_checks
    layout = layouts[o['layout']]
    _set_wt(ctx, o)
    rows = sorted(_link_rows(links, o, True) + [_row(x, False) for x in others[:12]], key=lambda x: x['lcc'])       # as they were compared, before the filter
    plain = {**o, 'capex': dict(o['capex'])}
    o['conductors'] = hvdc.conductors(ctx, layout, o)
    try:
        checks = owf_checks.verify(ctx, layout, o, say, stopped)
    except sizing.DesignError:
        if last:
            raise
        return False
    if checks is None:
        return None
    if not last and any(v['status'] == 'fail' for v in checks.values()):
        return False
    out = _result(ctx, layout, o, checks, rows, rejected, [], compared, say, stopped)
    return _with_comparison(ctx, layouts, out, others[0] if others else None, plain)


def _with_comparison(ctx, layouts, out, ac, dc):
    if out and ac and dc:
        out['technology'] = json.loads(json.dumps(hvdc.comparison(ctx, layouts, ac, dc), default=_plain))
    return out


def _name(o):
    if o.get('hvdc'):
        return f'{o["hvdc"]["links"]} x ±{o["hvdc"]["dc_kv"]} kV HVDC'
    return f'{o["n_circuits"]} x {o["export_kv"]:g} kV'


def _routes_text(ctx, plans):
    stations, _ = plans[0]
    sea = max((s['sea_km'] or 0.0) for s in stations)
    parts = [f'{sea:.1f} km at sea', f'{ctx["land_km"]:.1f} km on land'] + ([f'{ctx["grid_km"]:.1f} km to the grid'] if ctx['grid_km'] else [])
    return f'{" or ".join(str(len(p[0])) for p in plans)} offshore substation(s), export route ' + ', '.join(parts)


def _count_text(rows):
    hardest = lambda r: next((f', {x["loading_pct"]:.0f} % loaded with the Mvar of the grid code' for x in r.get('with_mvar', []) if x['circuits'] == r['needed_per_station'] and x['loading_pct'] is not None), '')
    return '; '.join(f'{r["kv"]:g} kV: {r["needed_per_station"]} per offshore substation, each carries up to {min(r["capacity_mw"], r["max_circuit_mw"]):.0f} MW{hardest(r)}'
                     if r['needed_per_station'] else f'{r["kv"]:g} kV: not possible' for r in rows)


def _compensation_text(o):
    n = o['n_circuits']
    reactors = n * (o['reactor_off_mvar'] + o['reactor_on_mvar'])
    return f'{reactors:.0f} Mvar of shunt reactors, ' + (f'{n} STATCOM(s) of ±{o["statcom_mvar"]:g} Mvar' if o['statcom_mvar'] else 'no STATCOM needed') + \
        (f', the turbines with up to {100 * o["q_share"]:.0f} % of their reactive power' if o.get('q_share') else '')


CLEAR_PCT = 65.0         # with a first estimate below it the reactive power of the grid code never decides the number of cables


def _with_mvar(ctx, layout, kv, direct, stopped, say, only_number=False):
    """The number of export cables that also carries the reactive power of the grid code, by load flow. only_number: leave the load flows
    out where they cannot change it."""
    key = kv, len(layout['stations'])
    row = ctx['circuit_table'][key]
    if row['needed_per_station'] is None or (only_number and row['tries'][-1]['loading_pct'] < CLEAR_PCT):
        return
    found, first = [], row['needed_per_station']
    for n in ctx['circuits_per_station'] or range(first, min(first + 3, sizing.MAX_CIRCUITS) + 1):
        say(f'{kv:g} kV, {n} export cable(s) per offshore substation: load flows with the reactive power of the grid code')
        r = sizing.loading_with_mvar(ctx, layout['stations'], kv, n, stopped)
        if stopped():
            return
        found.append(r or {'circuits': n, 'loading_pct': None, 'fits': False, 'no_solution': True})
        if found[-1]['fits']:
            break
    enough = next((r['circuits'] for r in found if r['fits']), None)
    if enough and enough > first and not ctx['circuits_per_station']:
        ctx['flow_count'][key] = enough
        del ctx['circuit_table'][key]
        sizing.circuits_needed(ctx, layout, kv, direct)
        row = ctx['circuit_table'][key]
    if enough is None:
        ctx['notes'].append(f'{kv:g} kV: with the reactive power of the grid code no load flow showed that {" or ".join(str(r["circuits"]) for r in found)} export cable(s) per offshore substation are enough. '
                            'The number is the first estimate; the check of the design decides.')
    row['with_mvar'] = found
    sizing.mark_flows(row)


def export_cables(ctx, plans=None, platforms=None, stopped=lambda: False, say=lambda text: None, only_number=False):
    """How many export cables the power of the wind farm needs, for every voltage to compare. The array cables are not known
    yet, so the substations share the power equally."""
    if ctx['trafo_wt'] is None:             # the count runs on its own or before the array cables
        ctx['trafo_wt'] = lib.transformer('turbine', round(ctx['turbine']['sn_mva'] * 1.03, 2), ctx['array_voltages'][0], ctx['turbine']['lv_kv'])
    if plans is None:
        plans = site_plan(ctx) if ctx['technology'] != 'hvdc' else []
        platforms = platform_plan(ctx) if ctx['technology'] != 'ac' else []
    rows, skipped, links = [], [], [hvdc.count(ctx, stations) for stations, _routes in platforms or []]
    links = [x for group in links for x in group]
    for stations, _routes in plans:
        layout = {'stations': [{**s, 'mw': ctx['installed_mw'] / len(stations)} for s in stations]}
        for kv in ctx['export_voltages']:
            if kv > ctx['grid']['kv'] * 1.06:
                skipped.append(f'{kv:g} kV is above the grid voltage.')
                continue
            direct = abs(kv - ctx['grid']['kv']) <= 0.06 * ctx['grid']['kv']
            sizing.circuits_needed(ctx, layout, kv, direct)
            _with_mvar(ctx, layout, kv, direct, stopped, say, only_number)
            rows.append(ctx['circuit_table'][kv, len(stations)])
    if not rows and not links:
        raise InputError('No export voltage fits the grid voltage. ' + ' '.join(skipped))
    return {'rows': json.loads(json.dumps(rows, default=_plain)), 'hvdc': json.loads(json.dumps(links, default=_plain)), 'installed_mw': ctx['installed_mw'], 'cable_load': ctx['env']['load'].name,
            'loading_limit_pct': 100 * ctx['loading_limit'], 'notes': list(dict.fromkeys(ctx['notes'] + skipped))}


def _result(ctx, layout, best, checks, rows, rejected, notes, compared, say, stopped):
    import owf_checks
    if ctx['checks']['availability']:
        checks['availability'] = owf_checks.availability(ctx, layout, best, say, stopped)
        if stopped():
            return None
        say.finish('availability', owf_checks._short(checks['availability']), checks['availability']['status'])
    say('Losses, energy, cable loading and cost', 'cost')
    design = sizing.to_design(ctx, layout, best, best['q_share'])
    full = hvdc.HvdcPlant(design) if best.get('hvdc') else Plant(design, full=True)
    levels, currents, along, offshore = [], [], {}, []
    for p in FINE_LEVELS:
        levels.append(full_level(full, p))
        offshore.append([] if best.get('hvdc') else full.offshore_q())
        currents.append(full.line_currents())
        if p in (0.0, 1.0):
            along[p] = [full.along_export(c) for c in range(len(best['circuits']))]
    energy = energy_balance(ctx, layout, best, levels)
    if stopped():
        return None
    # the state drawn in the diagram: full power, Q = 0 at the connection point
    try:
        need, point, _ = full.operate(1.0)
    except ValueError as exc:
        raise sizing.DesignError(f'{exc} The STATCOMs, reactors or transformers of this design do not fit.')
    say.finish('cost', f'{energy["losses_pct"]:.2f} % electrical losses, lifetime cost {best["lcc"] / 1000:.0f} M EUR')
    design = sizing.to_design(ctx, layout, best, best['q_share'])
    network = build(design, full=True, state=full.state(), drawing=True)
    q_offshore = list(zip(*offshore))               # of every export circuit over the output
    found = control.result(ctx, design, network, control.add(ctx, design, network, q_offshore))
    if found:
        checks['control'] = found
    for key, text in owf_checks.ENGINES.items():
        if isinstance(checks.get(key), dict):
            checks[key]['engine'] = text
    return json.loads(json.dumps({
        'summary': summary(ctx, layout, best, energy, checks),
        'design': _design(ctx, layout, best), 'alternatives': rows, 'rejected': rejected,
        'options_compared': compared, 'recalculated': bool(ctx['fixed']),
        'conductors': _conductors(best),
        'circuits': [{**row, 'load_flow': [{'circuits': n, 'loading_pct': v} for n, v in sorted(row['load_flow'].items())]}
                     for row in ctx['circuit_table'].values()],
        'cable_load': ctx['env']['load'].name, 'cable_load_profile': load_profile(ctx['env']['load']),
        'cable_loading': cable_loading(ctx, layout, best, network, currents, along), 'interlink': interlinks.public(best['interlink']),
        'checks': checks, 'energy': energy, 'capex': best['capex'], 'capex_total': best['capex_total'],
        'economics': {'pv_losses': best['pv_losses'], 'pv_ens': best['pv_ens'], 'pv_opex': best['pv_opex'], 'lcc': best['lcc'],
                      'pv_factor': ctx['eco'].pv, 'price_eur_mwh': ctx['eco'].price, 'years': ctx['eco'].years},
        'quantities': quantities(ctx, layout, best),
        'layout': {'array_kv': layout['kv'], 'kv': layout['kv'], 'cables': [c['name'] for c in layout['cables']],
                   'cable_specs': [[c['material'], c['area_mm2']] for c in layout['cables']], 'ratings_ka': [c['max_i_ka'] for c in layout['cables']], 'sections': layout['sections'],
                   'strings': layout['strings'], 'stations': layout['stations'], 'totals': layout['totals'], 'checks': layout['checks'],
                   'cable_totals': layout['cable_totals']},
        'routes': ctx['routes'] + layout['routes'] + interlink_routes(layout, best),
        'network': {'elements': network.dict(), 'hints': network.hints, 'frequency': ctx['frequency'],
                    'operating_point': {'p_mw': point['p'], 'q_mvar': point['q'], 'statcom_mvar': need}},
        'controllers': found['controllers'] if found else [],
        'notes': ctx['notes'] + notes + best.get('notes', []), 'assumptions': assumptions(ctx, layout, best),
    }, default=_plain))


def _conductors(o):
    """Copper against aluminium for every cable, and what the design has in the end."""
    out = []
    for part in o.get('conductors') or []:
        final = o['cables'].get(part['key'])
        if final is not None:                       # the array cables come with their layout and do not change
            part = {**part, 'final': final['name'], 'final_material': final['material']}
        out.append(part)
    return out


def interlink_routes(layout, o):
    link = o['interlink'] and o['interlink']['design']
    names = [s['name'] for s in layout['stations']]
    return [] if not link else [{'use': 'interlink', 'name': f'Interlink {names[p["a"]]} - {names[p["b"]]}, {link["kv"]:g} kV', 'km': p['km'], 'coords': p['coords']}
                                for p in o['interlink']['links']]


def load_profile(load):
    """The load of the cables over time for a chart: load before the event and its steps (per unit, hours). A series stays with the request."""
    if load.series is not None:
        return {'name': load.name, 'series_hours': len(load.series), 'events': []}
    return {'name': load.name, 'series_hours': 0, 'events': [{'before_pu': float(before), 'steps': [[float(x), float(h)] for x, h in steps]} for before, steps in load.events]}


CABLE_GROUPS = {'array_line': 'Array cables', 'sea_line': 'Submarine cables', 'landfall_line': 'Landfall', 'land_line': 'Land cables', 'grid_line': 'Grid connection'}


def cable_loading(ctx, layout, o, network, currents, along):
    """Every cable against its max_i_ka: at the outputs of FINE_LEVELS with Q = 0 at the connection point, and the highest value at the
    corners of the reactive power requirement; and the current along the export cables."""
    elements = {e['name']: e for e in network.items}
    groups = {**CABLE_GROUPS, **{f'{k}_line': f'{CABLE_GROUPS[f"{k}_line"].replace("Land cables", "Onshore part")}, overhead line' for k in ('land', 'grid') if lib.is_overhead(o['cables'][k])}}
    label = lambda name: elements[name[:-2] if name.endswith('_b') else name]['userFriendlyName'].replace(' A ', ' ') if name in elements else name
    worst, rows, full = o.get('line_worst') or {}, [], FINE_LEVELS.index(1.0)
    for name, e in elements.items():
        group = groups.get(network.hints[name]['role'])
        if not group:
            continue
        amps, pct = currents[full][name]
        top = max(worst.get(name, (0.0, 0.0)), (amps, pct), key=lambda x: x[1])
        rows.append({'name': name, 'label': e['userFriendlyName'], 'group': group, 'from': label(e['busTo']), 'to': label(e['busFrom']), 'km': float(e['length_km']),
                     'max_i_ka': float(e['max_i_ka']), 'i_ka': amps, 'loading_pct': pct, 'worst_i_ka': top[0], 'worst_pct': top[1],
                     'levels_pct': [round(c[name][1], 2) for c in currents]})
    order = list(groups.values())
    rows.sort(key=lambda r: order.index(r['group']))
    profiles = []
    for c in range(len(o['circuits'])):
        (load, pieces), (idle, _) = along[1.0][c], along[0.0][c]
        profiles.append({'circuit': c + 1, 'km': [round(p[0], 3) for p in load], 'full_ka': [round(p[1], 5) for p in load], 'idle_ka': [round(p[1], 5) for p in idle],
                         'pieces': [{'kind': k, 'km': round(km, 3), 'max_i_ka': i} for k, km, i in pieces]})
    top = max(rows, key=lambda r: r['worst_pct'])
    return {'output': FINE_LEVELS, 'rows': rows, 'profiles': profiles,
            'text': f'Highest loading {top["worst_pct"]:.0f} % of max_i_ka: {top["label"]}, {1000 * top["worst_i_ka"]:.0f} A of {1000 * top["max_i_ka"]:.0f} A.'}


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
    need, r, used = plant.operate(p)
    return {'output': p, 'p_poc_mw': r['p'], 'losses': plant.losses(), 'loading': r['loading'], 'q_injection_mvar': need,
            'q_turbines_mvar': float(plant.net.sgen.q_mvar.loc[plant.turbines].sum()) if used else 0.0}


def energy_balance(ctx, layout, option, levels):
    """Energy per year from the load flows; cable resistances corrected from the maximum to the actual temperature."""
    eco, pn = ctx['eco'], ctx['installed_mw']
    x = [r['output'] for r in levels]
    groups = {}
    for r in levels:
        cable = lib.resistance_factor(min(1.0, r['loading']['export'] / 100.0), theta_max=hvdc.THETA_MAX if option.get('hvdc') else 90.0)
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
            'levels': [{'output': r['output'], 'p_poc_mw': r['p_poc_mw'], 'q_statcoms_mvar': r['q_injection_mvar'], 'q_turbines_mvar': r['q_turbines_mvar'], 'losses_mw': {k: v[i] for k, v in groups.items()}}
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
    return None if c is None else {k: c[k] for k in ('name', 'kv', 'material', 'area_mm2', 'max_i_ka', 'steady_i_ka', 'loss_factor', 'r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'where', 'armour', 'ducts') if k in c}


def _busbars(ctx, o):
    """The busbars this design has: a converter stands alone behind its transformer, and without a grid transformer there is no export voltage on land."""
    b = ctx['busbars']
    return {k: v for k, v in b.items() if not (k.endswith('_export') and o.get('hvdc')) and not (k == 'onshore_export' and o['direct'])}


def _cross_sections(ctx, layout, o):
    """How many different cross-sections the cables have, and how many the user allows."""
    kinds = lambda cables: len({(c['material'], c['area_mm2']) for c in cables if c and not lib.is_overhead(c)})
    return {'array': kinds(layout['cables']), 'array_max': ctx['array_sections'], 'export': kinds(o['cables'][k] for k in ('sea', 'landfall', 'land')), 'export_max': ctx['export_sections']}


def _design(ctx, layout, o):
    return {'technology': 'hvdc' if o.get('hvdc') else 'ac', 'hvdc': o.get('hvdc'), **{k: o[k] for k in ('array_kv', 'export_kv', 'direct', 'stations', 'n_circuits', 'circuits_per_station', 'transformers_per_circuit',
                                 'n_grid', 'trafo_off', 'trafo_on', 'reactor_off_mvar', 'reactor_on_mvar', 'statcom_mvar', 'filter_mvar', 'filter_reactor_mvar',
                                 'charging_mvar', 'circuit_capacity_mw', 'loading_pct')},
            'q_share_pct': 100 * o['q_share'], 'turbine_q': ctx['turbine_q'], 'turbine_q_table': [] if o.get('hvdc') else o.get('turbine_q_table') or [], 'busbars': _busbars(ctx, o), 'aux': o['aux'], 'trafo_wt': ctx['trafo_wt'], 'grid_km': 0.0 if o['direct'] else ctx['grid_km'],
            'cross_sections': _cross_sections(ctx, layout, o), 'land_line': ctx['land_line'], 'grid_line': ctx['grid_line'],
            'cables': {k: _cable(c) for k, c in o['cables'].items()},
            'circuits': [{k: c[k] for k in ('oss', 'sea_km', 'landfall_km', 'land_km', 'mw', *(('link', 'pole') if o.get('hvdc') else ()))} |
                         {'sections': [{'mw': s['mw'], 'strings': s['strings'], 'n_turbines': s['n_turbines']} for s in c['sections']]} for c in o['circuits']]
            if hasattr(dict, '__or__') else
            [dict({k: c[k] for k in ('oss', 'sea_km', 'landfall_km', 'land_km', 'mw', *(('link', 'pole') if o.get('hvdc') else ()))},
                  sections=[{'mw': s['mw'], 'strings': s['strings'], 'n_turbines': s['n_turbines']} for s in c['sections']]) for c in o['circuits']],
            'array_cables': [_cable(c) for c in layout['cables']],
            'compensation_pct': 100 * o['n_circuits'] * (o['reactor_off_mvar'] + o['reactor_on_mvar']) / o['charging_mvar'] if o['charging_mvar'] else 0.0}


def _row(o, chosen):
    c, h = o['cables'], o.get('hvdc')
    return {'technology': 'hvdc' if h else 'ac', 'dc_kv': h and h['dc_kv'], 'links': h and h['links'], 'chosen': chosen, 'sized': bool(o.get('sized')), 'array_kv': o['array_kv'], 'stations': o['stations'], 'export_kv': o['export_kv'],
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
    if o.get('hvdc'):
        return rows + hvdc.quantities(ctx, layout, o)
    rows += [['Offshore substation', 'Offshore substation platform', o['stations'], 'pcs'],
             ['Offshore substation', f"Transformer {o['trafo_off']['sn_mva']:g} MVA {kv_e:g}/{o['array_kv']:g} kV, OLTC", nk, 'pcs']]
    if o['aux']:
        t = o['aux']['trafo']
        rows.append(['Offshore substation', f"Earthing and auxiliary transformer {t['sn_mva']:g} MVA {t['vn_hv_kv']:g}/{t['vn_lv_kv']:g} kV, {t['connection']}", nk, 'pcs'])
    if o['reactor_off_mvar']:
        rows.append(['Offshore substation', f"Shunt reactor {o['reactor_off_mvar']:g} Mvar {kv_e:g} kV", n, 'pcs'])
    rows.append(['Offshore substation', f"GIS bay {o['array_kv']:g} kV", o['bays']['array'], 'pcs'])
    rows.append(['Export cables', f"Submarine cable {c['sea']['name']}", round(sum(x['sea_km'] for x in o['circuits']), 2), 'km'])
    if c['landfall']:
        rows.append(['Export cables', f"Landfall cable {c['landfall']['name']}, {'every single-core cable in its own drilled duct' if c['landfall'].get('ducts', 1) > 1 else 'in drilled ducts'}", round(sum(x['landfall_km'] for x in o['circuits']), 2), 'km'])
    if c['land']:
        rows.append(['Export cables', f"{'Circuit of the' if lib.is_overhead(c['land']) else 'Land cable circuit'} {c['land']['name']}", round(sum(x['land_km'] for x in o['circuits']), 2), 'km'])
    link = o['interlink'] and o['interlink']['design']
    if link:
        rows.append(['Interlinks', f"Cable {link['cable']} between offshore substations", round(link['parallel'] * sum(p['km'] for p in o['interlink']['links']), 2), 'km'])
    if o['trafo_on']:
        rows.append(['Onshore substation', f"Transformer {o['trafo_on']['sn_mva']:g} MVA {kv_g:g}/{kv_e:g} kV, OLTC", n, 'pcs'])
    if o['reactor_on_mvar']:
        rows.append(['Onshore substation', f"Shunt reactor {o['reactor_on_mvar']:g} Mvar {kv_e:g} kV", n, 'pcs'])
    if o['statcom_mvar']:
        rows.append(['Onshore substation', f"STATCOM ±{o['statcom_mvar']:g} Mvar", n, 'pcs'])
    if o['filter_mvar']:
        rows.append(['Onshore substation', f"Harmonic filter {o['filter_mvar']:g} Mvar {kv_g:g} kV", 1, 'pcs'])
    if o['filter_reactor_mvar']:
        rows.append(['Onshore substation', f"Shunt reactor of the harmonic filter {o['filter_reactor_mvar']:g} Mvar {kv_g:g} kV", 1, 'pcs'])
    rows.append(['Switchgear', f"Bay {kv_e:g} kV (offshore and onshore)", o['bays']['export'], 'pcs'])
    if o['bays']['grid']:
        rows.append(['Switchgear', f"Bay {kv_g:g} kV", o['bays']['grid'], 'pcs'])
    if c['grid']:
        rows.append(['Grid connection', f"{'Circuit of the' if lib.is_overhead(c['grid']) else 'Land cable circuit'} {c['grid']['name']}", round(o['n_grid'] * ctx['grid_km'], 2), 'km'])
    return rows


def _joined(ctx, o):
    b = _busbars(ctx, o)
    places = [name for key, name in (('offshore_export', 'offshore'), ('onshore_export', 'onshore')) if b.get(key, 'block') != 'block']
    if not places:
        return 'Export circuits run as separate blocks, joined at the grid-voltage busbar.'
    return f'The export circuits of a substation are joined at its {o["export_kv"]:g} kV busbar {" and ".join(places)}, with closed bus couplers.'


def _turbine_words(ctx, o):
    """What the reactive power of the turbines does in the design."""
    share = 100 * o['q_share']
    if share < 0.5:
        return ['The turbines run at power factor 1: the grid code requirement and the charging of the cables are met without their reactive power.']
    rows = [f'The turbines give up to {share:.0f} % of their reactive capability curve at the corners of the grid code requirement, also at low wind. At part load the plant controller holds them '
            'to the reactive power they have at full power. The drawn turbines have the whole curve.']
    if ctx['turbine_q'] == 'compensate':
        rows.append(f'The turbines also compensate the export cables in normal operation. This needs their converters in service without wind as well; with all turbines switched off the cables would feed about '
                    f'{max(0.0, o["charging_mvar"] - o["n_circuits"] * (o["reactor_off_mvar"] + o["reactor_on_mvar"])):.0f} Mvar into the grid.')
    return rows


def _armour_words(env):
    sea, fall = env['sea_armour'], env['landfall_armour']
    names = {'steel': 'galvanised steel wires', 'stainless': 'stainless steel wires'}
    if env['landfall_form'] == 'single_core':
        fall = sea
    where = f'an armour of {names[sea]}' + ('' if sea == fall else f', and of {names[fall]} in the landfall')
    return (f'Three-core cables have {where}. ' + ('The losses in magnetic steel wires follow IEC 60287, which is on the safe side. ' if 'steel' in (sea, fall) else '') +
            ('In stainless steel wires they are neglected. ' if 'stainless' in (sea, fall) else '') +
            ('The landfall has three single-core cables for each circuit, every one in its own drilled duct, with a joint to the three-core cable at the sea end of the drilling.' if env['landfall_form'] == 'single_core' else '')).strip()


def assumptions(ctx, layout, o):
    ring = ['The normally open links of the rings are in the layout, the quantities and the costs, not in the calculated network.'
            ] if ctx['topology'] == 'ringed' else []
    if any(lib.is_overhead(c) for c in o['cables'].values()):
        ring.append(f'Overhead lines: aluminium conductors with steel core (DIN EN 50182), rated at {lib.OHL_AMBIENT_C:g} °C air, {lib.OHL_WIND_MS:g} m/s wind and a conductor of {lib.OHL_THETA_C:g} °C. The impedances '
                    'follow from typical distances of the phases, without earth wires and without coupling between circuits on one tower.')
    crossed = layout['checks'].get('barrier_crossings') if isinstance(layout.get('checks'), dict) else None
    if crossed:
        ring.append(f'{crossed} crossing(s) of array cables with export cables: there was no way around them.')
    if o.get('hvdc'):
        return ring + ([] if ctx['land_line'] != lib.OVERHEAD else ['The HVDC link has cables on land as well: an overhead DC line is not part of this study.']) + hvdc.assumptions(ctx, o)
    return ring + [
        'Unit costs are planning values at the price level of 2025, set from public sources (unit investment costs of ACER, audited costs of Ofgem, published contracts). They rank the options and give the order of the '
        'investment; replace them with quotations before using the amounts.',
        ('Cable ratings: IEC 60287 for continuous full load' if ctx['env']['load'].continuous else
         f'Cable ratings: IEC 60287 raised for the load over time with the transient method of IEC 60853-2 ({ctx["env"]["load"].name}); '
         'the charging current counts as constant') + ', typical cable dimensions for the voltage. '
        f'{_armour_words(ctx["env"])} '
        'J-tubes and crossings are not rated; the array cables carry a rating factor of '
        f'{ctx["array_rating_factor"]:g} for them.',
        'The shunt reactors are fixed while the P-Q and U-Q capability is checked. Reactors with tap changers would allow a smaller STATCOM.',
        *_turbine_words(ctx, o),
        _joined(ctx, o) + ' After a failure the remaining circuits of the same '
        'offshore substation take over what they can carry. Failures of array cables are not counted.',
        f'Failure data: {"TSO reference values" if ctx["data_set"] == "tso" else ctx["data_set"]}.',
        'Not covered: transient overvoltages, transient recovery voltage, delayed current zeros, control interaction, protection settings, '
        'and the grid behind the connection point.',
    ] + ([f'Every array busbar has an earthing and auxiliary transformer (zigzag winding with neutral, {o["aux"]["trafo"]["earth_fault_ka"]:g} kA earth-fault current). Each one can supply '
          f'the whole platform: {o["aux"]["load_mw"]:g} MW, an assumption unless you entered it. In the network model the zigzag winding is a star with the same zero-sequence impedance.'] if o['aux'] else
         ['The auxiliary supply and the earthing of the array busbars are not included.']) + (
        ['The interlink between the offshore substations is open in normal operation: it is in the diagram, the quantities, the costs and the energy not exported, not in the load flows and '
         'the reliability study.'] if o['interlink'] and o['interlink']['design'] else [])
