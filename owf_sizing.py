# -*- coding: utf-8 -*-
"""Sizing of the export system of an offshore wind farm.

Step 0, circuits_needed(): the smallest number of export circuits whose largest cables carry the power in their soil for
the load over time (cable_dynamic_rating) next to the charging current, and up to two more to compare.

Step 1, options(): every combination of array layout, export voltage, number of circuits and cable is
calculated with a chain model (cable as a line with distributed charging, reactive power shared between
its two ends so that the highest current along the cable is smallest) and ranked by life-cycle cost:
investment + present value of losses, of energy not exported during failures, and of operation.

Step 2, size_reactive(): load flows on the equivalent plant at every corner of the P-Q and U-Q requirement give
the reactive power the onshore busbars must add. Half of its range is the STATCOM, its middle the shunt reactors.
"""
from __future__ import annotations

import math

import numpy as np

import export_availability_electrisim as avail
import owf_interlinks as interlinks
import owf_library as lib
from owf_network import STATCOM_VK, Plant

SQ3 = math.sqrt(3.0)
MAX_TRAFO_MVA = 500.0
MAX_CIRCUIT_MW = 520.0
STATCOM_LOSS = 0.005            # of the rating, average over the year
REACTOR_LOSS = 0.002
POWER_LEVELS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


class DesignError(ValueError):
    """No design is possible with the given data, worded for the user."""


class Economics:
    def __init__(self, params, wind):
        self.price, self.rate, self.years = params['price_eur_mwh'], params['discount_pct'] / 100.0, params['years']
        self.opex = params['opex_pct'] / 100.0
        self.pv = (1 - (1 + self.rate) ** -self.years) / self.rate if self.rate > 1e-9 else float(self.years)
        x, w = avail.wind_output_distribution(wind['mean_ms'], wind['k'], wind['cut_in'], wind['rated'], wind['cut_out'])
        # wakes and turbine outages reduce the time at every output equally
        keep = 1 - wind['other_losses_pct'] / 100.0
        self.output, self.weight = np.append(x, 0.0), np.append(w * keep, 1 - keep)
        self.capacity_factor = float((self.output * self.weight).sum())

    def energy(self, levels, mw):
        """MWh per year of a quantity given at power levels (per unit of the installed power)."""
        return 8760.0 * float((np.interp(self.output, levels, mw) * self.weight).sum())

    def lost_energy(self, total_mw, capacity_mw):
        """MWh per year not exported if only capacity_mw were available all year."""
        return 8760.0 * float((np.maximum(0.0, self.output * total_mw - capacity_mw) * self.weight).sum())

    def value(self, mwh_per_year):
        """Present value in k EUR."""
        return mwh_per_year * self.price * self.pv / 1000.0


# ------------------------------------------------------------------------------------------ chain model

def cable_profile(pieces, kv, p_sea, f, q_shore=None, trace=False):
    """Current along a cable that takes p_sea (MW) at its offshore end.

    pieces: [(cable, km)] from the shore to the sea. Returns the profile with the reactive power at the shore end
    that keeps the highest loading lowest (or with the given one). trace: also the current and its reactive part (A) over the km from the shore."""
    w = 2 * math.pi * f
    charging = sum(w * c['c_nf_per_km'] * 1e-9 * km * kv ** 2 for c, km in pieces)
    q = np.linspace(-1.3, 1.3, 105) * max(charging, 1.0) if q_shore is None else np.atleast_1d(np.asarray(q_shore, float))
    v0 = kv / SQ3
    p = np.full(len(q), p_sea, float)
    for _ in range(3):
        v, i = np.full(len(q), v0, complex), (p - 1j * q) / (3 * v0)            # kV, kA; current flows to the shore
        load, losses, by_piece, course = np.zeros(len(q)), np.zeros(len(q)), [], []

        def note(km, v, i):
            if trace:
                course.append((km, 1000 * np.abs(i), 1000 * np.imag(v * np.conj(i)) / np.abs(v)))
        at = 0.0
        note(at, v, i)

        def heating(c, v, i):
            reactive = (np.imag(v * np.conj(i)) / np.abs(v)) ** 2
            share = reactive / np.maximum(np.abs(i) ** 2, 1e-12)
            return lib.loading(c, np.abs(i), share), share
        for c, km in pieces:
            n = max(4, int(math.ceil(km / 4.0)))
            z = (c['r_ohm_per_km'] + 1j * c['x_ohm_per_km']) * km / n
            y = 1j * w * c['c_nf_per_km'] * 1e-9 * km / n
            (piece_load, piece_share), piece_loss = heating(c, v, i), np.zeros(len(q))
            for _k in range(n):
                i = i + v * y / 2
                v = v + i * z
                piece_loss += 3 * np.abs(i) ** 2 * z.real
                i = i + v * y / 2
                at += km / n
                note(at, v, i)
                here, share = heating(c, v, i)
                piece_share = np.where(here > piece_load, share, piece_share)
                piece_load = np.maximum(piece_load, here)
            load = np.maximum(load, piece_load)
            losses = losses + piece_loss
            by_piece.append((piece_load, piece_loss, piece_share))
        p = p_sea - losses
    best = int(np.argmin(load))
    s_sea = 3 * v[best] * np.conj(i[best])
    return {'loading': float(load[best]), 'loss_mw': float(losses[best]), 'q_shore': float(q[best]), 'q_sea': float(s_sea.imag),
            'v_sea': float(abs(v[best]) / v0), 'charging': charging,
            'pieces': [(float(a[best]), float(b[best]), float(c[best])) for a, b, c in by_piece],
            **({'course': [(round(km, 3), round(float(a[best]), 1), round(float(r[best]), 1)) for km, a, r in course]} if trace else {})}


def open_end_voltage(pieces, kv, f, v_shore=1.0, q_off=0.0):
    """Voltage (pu) at the offshore end of a cable that is energised from the shore, and its charging at the shore."""
    w = 2 * math.pi * f
    a = np.eye(2, dtype=complex)
    for c, km in pieces:
        n = max(4, int(math.ceil(km / 4.0)))
        z, y = (c['r_ohm_per_km'] + 1j * c['x_ohm_per_km']) * km / n, 1j * w * c['c_nf_per_km'] * 1e-9 * km / n
        cell = np.array([[1 + z * y / 2, z], [y * (1 + z * y / 4), 1 + z * y / 2]])
        a = a @ np.linalg.matrix_power(cell, n)
    y_r = -1j * q_off / kv ** 2
    ratio = 1 / (a[0, 0] + a[0, 1] * y_r)
    v2 = v_shore * ratio
    i1 = (a[1, 0] + a[1, 1] * y_r) * v2 * kv / SQ3
    q = -(3 * v_shore * kv / SQ3 * np.conj(i1)).imag
    return abs(v2), float(q)


def split_strings(layout, station_id, circuits, sections):
    """Strings of a substation shared evenly: first between the circuits, then between their transformers."""
    strings = sorted((s for s in layout['strings'] if s['substation'] == station_id), key=lambda s: -s['mw'])
    if len(strings) < circuits * sections:
        return None

    def share(items, bins):
        out = [[] for _ in range(bins)]
        for s in items:
            k = min(range(bins), key=lambda b: (sum(x['mw'] for x in out[b]), len(out[b])))
            out[k].append(s)
        load = lambda b: sum(x['mw'] for x in out[b])
        for _ in range(60):                     # then moved or swapped between the fullest and another one while that evens them out
            top = max(range(bins), key=load)
            best = None
            for b in (b for b in range(bins) if b != top):
                gap = load(top) - load(b)
                for x in out[top]:
                    for y in [None] + out[b]:
                        by = x['mw'] - (y['mw'] if y else 0.0)
                        if 1e-6 < by < gap - 1e-6 and (y or len(out[top]) > 1) and (best is None or abs(gap / 2 - by) < best[0] - 1e-9):
                            best = (abs(gap / 2 - by), b, x, y)
            if best is None:
                break
            _, b, x, y = best
            out[top].remove(x)
            out[b].append(x)
            if y:
                out[b].remove(y)
                out[top].append(y)
        return out
    result = []
    for group in share(strings, circuits):
        parts = share(group, sections)
        if not all(parts):
            return None
        result.append([{'strings': [s['string'] for s in part], 'mw': sum(s['mw'] for s in part),
                        'n_turbines': sum(s['n'] for s in part)} for part in parts])
    return result


def outage_hours(items, data_set):
    """Hours per year without the equipment: items of (key, kV, count or km)."""
    hours = 0.0
    for key, kv, count in items:
        fr, mttr = avail.failure_data(key, kv, data_set)[:2]
        hours += count * avail.aod_hours(fr, mttr)
    return hours


def circuit_outage(kv_e, kv_g, sea_km, land_km, direct, data_set):
    items = [('sea_cable', kv_e, sea_km), ('sea_termination', kv_e, 1), ('sm_cb', kv_e, 1), ('sl_lv_cb', kv_e, 1)]
    if land_km > 0:
        items += [('land_cable', kv_e, land_km), ('land_joint', kv_e, max(1, math.ceil(land_km))), ('land_termination', kv_e, 1)]
    if not direct:
        items += [('sl_trafo', kv_g, 1), ('sl_hv_cb', kv_g, 1)]
    return outage_hours(items, data_set)


def _segment(cables, km, current_ka, eco, costs, kv, limit):
    """Cheapest cable of a short segment for its current: investment + losses."""
    fits = [c for c in cables if c['max_i_ka'] * limit >= current_ka]
    if not fits:
        return None
    square = float((eco.output ** 2 * eco.weight).sum())
    return min(fits, key=lambda c: km * lib.cable_cost(costs, c)
               + eco.value(8760 * square * 3 * current_ka ** 2 * c['r_ohm_per_km'] * km))


def reactive_estimate(req, q_turbine, charging, x_mvar, pn):
    """STATCOM and reactor of the whole plant from the balance at the connection point (step 1 only)."""
    need_hi, need_lo = [], []
    for p, _u, q_min, q_max in req:
        qt = q_turbine(p)
        own = charging - x_mvar * p ** 2
        need_hi.append(q_max * pn - qt - own)
        need_lo.append(q_min * pn + qt - own)
    if not need_hi:
        return 0.0, max(0.0, charging - 0.5 * x_mvar)
    hi, lo = max(need_hi), min(need_lo)
    mid = -(hi + lo) / 2
    if hi <= lo:                            # the turbines cover the requirement by themselves
        return 0.0, max(0.0, mid)
    return ((hi - lo) / 2, mid) if mid > 0 else (max(abs(hi), abs(lo)), 0.0)


def circuit_capacity(ctx, kv, n_all, kms, steady=False):
    """Largest farm output (MW at the offshore end) one of n_all export circuits carries with the largest cables, and what
    limits it: the IEC 60287 rating of every piece in its own soil for the load over time, with the charging current shared
    between both ends."""
    env, f = lib.env_key(ctx['env']), ctx['frequency']
    top = lambda pool: max(pool, key=lambda c: c['max_i_ka'])
    pools = {
        'land': lambda: [lib.land_cable(kv, m, a, env, n_all, f) for m in ctx['land_materials'] for a in lib.LAND_SECTIONS[m]],
        'landfall': lambda: [lib.sea_cable(kv, m, a, env, n_all, 'landfall', f) for m in ctx['landfall_materials'] for a in lib.LANDFALL_SECTIONS[m]],
        'sea': lambda: [lib.sea_cable(kv, m, a, env, 1, 'sea', f) for m in ctx['sea_materials'] for a in lib.SEA_SECTIONS[m]]}
    names = [k for k in ('land', 'landfall', 'sea') if kms[k] > 0]
    cables = {k: top(pools[k]()) for k in names}
    chain = [({**cables[k], 'loss_factor': 1.0} if steady else cables[k], kms[k]) for k in names]
    lo, hi = 0.0, 1.5 * SQ3 * kv * max(c['max_i_ka'] for c in cables.values())
    for _ in range(12):
        mid = (lo + hi) / 2
        if cable_profile(chain, kv, mid, f)['loading'] <= ctx['loading_limit']:
            lo = mid
        else:
            hi = mid
    at = cable_profile(chain, kv, max(lo, 1.0), f)
    worst = int(np.argmax([p[0] for p in at['pieces']]))
    piece = names[worst]
    # the rating for the share of the charging current in the losses this cable really has
    rating = cables[piece]['steady_i_ka'] if steady else lib.for_share(cables[piece], at['pieces'][worst][2])['max_i_ka']
    return {'mw': lo, 'piece': piece, 'cable': cables[piece]['name'], 'rating_a': 1000 * rating, 'charging_mvar': at['charging'],
            # the part of the permitted current that the charging takes where the cable is loaded most
            'charging_a': 1000 * rating * ctx['loading_limit'] * math.sqrt(at['pieces'][worst][2]), 'km': sum(kms.values()), 'alone_mw': SQ3 * kv * rating * ctx['loading_limit'],
            'loading': lambda mw: 100 * cable_profile(chain, kv, mw, f)['loading'],
            'course': lambda mw: _course(chain, names, kv, mw, f)}


def _course(chain, names, kv, mw, f):
    """Current along one export cable at its power: for every place the current, the charging current in it and the rating, and
    the course over the km from the onshore end."""
    out = cable_profile(chain, kv, mw, f, trace=True)
    places, start = [], 0.0
    for name, (cable, km), (loading, _loss, share) in zip(names, chain, out['pieces']):
        here = [r for r in out['course'] if start - 1e-3 <= r[0] <= start + km + 1e-3]
        amps, reactive = max(((a, abs(q)) for _km, a, q in here))
        places.append({'place': name, 'km': km, 'from_km': start, 'cable': cable['name'], 'rating_a': 1000 * lib.for_share(cable, share)['max_i_ka'],
                       'current_a': amps, 'charging_a': reactive, 'loading_pct': 100 * loading})
        start += km
    return {'places': places, 'km': [r[0] for r in out['course']], 'current_a': [r[1] for r in out['course']], 'charging_a': [abs(r[2]) for r in out['course']]}


MAX_CIRCUITS = 8
WORDS = {'land': 'land cable', 'landfall': 'landfall', 'sea': 'submarine cable'}


def circuits_needed(ctx, layout, kv, direct):
    """The number of export circuits per offshore substation: the smallest one whose circuits carry the power, and up to two
    more to compare by cost. Fills ctx['circuit_table'] with the calculation. Returns the numbers to calculate, and those of them
    that are only tried when the calculated number does not pass."""
    stations = layout['stations']
    mw = max(s['mw'] for s in stations)
    key = kv, len(stations)
    before = ctx['circuit_table'].get(key)
    if before and mw <= before['station_mw'] + 0.5:
        return before['compare'], before['spare']
    kms = {'land': ctx['land_km'] + (ctx['grid_km'] if direct else 0.0), 'landfall': ctx['landfall_km'] if ctx['has_landfall'] else 0.0,
           'sea': max(s['sea_km'] for s in stations)}
    need, last, tries = None, None, []
    for n in range(1, MAX_CIRCUITS + 1):
        last = circuit_capacity(ctx, kv, n * len(stations), kms)        # the circuits on land heat each other
        fits = min(last['mw'], MAX_CIRCUIT_MW) >= mw / n
        tries.append({'circuits': n, 'mw': mw / n, 'capacity_mw': last['mw'], 'loading_pct': last['loading'](mw / n), 'fits': fits})
        if fits:
            need = n
            break
    course = last['course'](mw / (need or MAX_CIRCUITS))
    metals = {}
    for metal in ('copper', 'aluminium'):                               # what each conductor would need on its own
        if all(metal in ctx[f'{k}_materials'] for k in ('sea', 'landfall', 'land')):
            own = {**ctx, **{f'{k}_materials': [metal] for k in ('sea', 'landfall', 'land')}}
            for n in range(1, MAX_CIRCUITS + 1):
                r = circuit_capacity(own, kv, n * len(stations), kms)
                if min(r['mw'], MAX_CIRCUIT_MW) >= mw / n:
                    break
            else:
                n = None
            metals[metal] = {'needed': n, 'capacity_mw': r['mw'], 'cable': r['cable'], 'rating_a': r['rating_a']}
    row = {'kv': kv, 'stations': len(stations), 'station_mw': mw, 'capacity_mw': last['mw'], 'limit': WORDS[last['piece']], 'cable': last['cable'],
           'steady_mw': circuit_capacity(ctx, kv, (need or MAX_CIRCUITS) * len(stations), kms, steady=True)['mw'],
           'max_circuit_mw': MAX_CIRCUIT_MW, 'needed': None if need is None else need * len(stations), 'needed_per_station': need, 'tries': tries, 'metals': metals, 'course': course,
           'charging_total_a': 1000 * last['charging_mvar'] / (SQ3 * kv),
           **{k: last[k] for k in ('rating_a', 'charging_mvar', 'charging_a', 'km', 'alone_mw')}, 'kms': kms, 'load_flow': before['load_flow'] if before else {}}
    chosen, more = ctx['circuits_per_station'], 2 if ctx['circuits_rule'] == 'compare' else 0
    row['compare'] = chosen or ([] if need is None else [n for n in range(need, need + more + 1) if n <= MAX_CIRCUITS])
    row['spare'] = [] if chosen or need is None or more or need == MAX_CIRCUITS else [need + 1]
    row['given'] = bool(chosen)
    ctx['circuit_table'][key] = row
    return row['compare'], row['spare']


def options(ctx, layouts):
    """All feasible options, cheapest first. ctx: the checked request (see owf_design_electrisim.clean)."""
    out, rejected = [], {}
    env, costs, eco, f = lib.env_key(ctx['env']), ctx['costs'], ctx['eco'], ctx['frequency']
    grid, pn, limit = ctx['grid'], ctx['installed_mw'], ctx['loading_limit']
    q_curve = np.array([[r['p_mw'], r['q_max_mvar']] for r in plant_q_curve(ctx['turbine'])], float)
    q_turbine = lambda p: float(np.interp(p * ctx['turbine']['p_mw'], *q_curve.T)) / ctx['turbine']['p_mw'] * pn

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    for layout in layouts:
        stations = layout['stations']
        for kv in ctx['export_voltages']:
            direct = abs(kv - grid['kv']) <= 0.06 * grid['kv']
            if kv <= layout['kv'] * 1.2:
                reject(f'{kv:g} kV export is not above the array voltage')
                continue
            if kv > grid['kv'] * 1.06:
                reject(f'{kv:g} kV export is above the grid voltage')
                continue
            fewest = lambda n: max(1 if n > 1 else 2, math.ceil(max(s['mw'] for s in stations) / n / 0.95 / MAX_TRAFO_MVA))
            compare, spare = circuits_needed(ctx, layout, kv, direct)
            for n, k in [(n, fewest(n) + more) for n in compare + spare for more in (0, 1)]:
                n_all = n * len(stations)
                splits = [split_strings(layout, s['id'], n, k) for s in stations]
                if any(s is None for s in splits):
                    reject('fewer strings than transformer busbars')
                    continue
                power = [[sum(sec['mw'] for sec in c) for c in s] for s in splits]
                worst = max(max(p) for p in power)
                if worst > MAX_CIRCUIT_MW:
                    reject(f'{n_all} circuit(s): more than {MAX_CIRCUIT_MW:g} MW on one of them')
                    continue
                extra_land = ctx['grid_km'] if direct else 0.0
                land_km = ctx['land_km'] + extra_land
                lf_km = ctx['landfall_km'] if ctx['has_landfall'] else 0.0
                sea_km = max(s['sea_km'] for s in stations)
                i_worst = worst / (SQ3 * kv) * 1.02
                land_all = [lib.land_cable(kv, m, a, env, n_all, f) for m in ctx['land_materials'] for a in lib.LAND_SECTIONS[m]]
                lf_all = [lib.sea_cable(kv, m, a, env, n_all, 'landfall', f) for m in ctx['landfall_materials'] for a in lib.LANDFALL_SECTIONS[m]]
                # the current is an estimate: when no section fits it, the largest one goes on to the chain model, which decides
                # with the charging current, as the calculation of the number of cables does
                largest = lambda pool: max(pool, key=lambda c: c['max_i_ka'])
                land = (_segment(land_all, land_km, i_worst, eco, costs, kv, limit) or largest(land_all)) if land_km > 0 else None
                fall = (_segment(lf_all, lf_km, i_worst, eco, costs, kv, limit) or largest(lf_all)) if lf_km > 0 else None
                for material in ctx['sea_materials']:
                    found = 0
                    for area in lib.SEA_SECTIONS[material]:
                        sea = lib.sea_cable(kv, material, area, env, 1, 'sea', f)
                        chain = lambda land_, fall_: [x for x in ((land_, land_km), (fall_, lf_km), (sea, sea_km)) if x[0] is not None]
                        top = cable_profile(chain(land, fall), kv, worst, f)
                        land_, fall_ = land, fall
                        if top['loading'] > limit and sea_km > 0:        # a larger cable on land may be all it takes
                            for _ in range(4):
                                piece = {id(c): q[0] for (c, _km), q in zip(chain(land_, fall_), top['pieces'])}
                                changed = False
                                for which, pool in (('land', land_all), ('fall', lf_all)):
                                    cable = land_ if which == 'land' else fall_
                                    if cable is not None and piece.get(id(cable), 0) > limit:
                                        better = [c for c in pool if c['max_i_ka'] > cable['max_i_ka'] * 1.01]
                                        if better:
                                            pick = min(better, key=lambda c: c['max_i_ka'])
                                            land_, fall_ = (pick, fall_) if which == 'land' else (land_, pick)
                                            changed = True
                                if not changed:
                                    break
                                top = cable_profile(chain(land_, fall_), kv, worst, f)
                        if top['loading'] > limit:
                            continue
                        out.append({**_option(ctx, layout, kv, direct, n, k, splits, power, (sea, fall_, land_),
                                              (sea_km, lf_km, land_km), top, q_turbine), 'spare': n in spare})
                        found += 1
                        if found == 3:
                            break
                    if not found:
                        even = max(s['mw'] for s in stations) / n
                        reject(f'{kv:g} kV, {n_all} circuit(s), {material} at sea: ' + (
                            f'the array strings cannot be shared evenly, one cable would get {worst:g} instead of {even:g} MW, more than it carries'
                            if worst > 1.02 * even else 'no cable carries the current'))
    out.sort(key=lambda o: o['lcc'])
    return out, rejected


def conductors(ctx, layouts, everything, o):
    """Copper against aluminium for every cable of an option: the cheapest section of each metal that carries the current, and
    the lifetime cost of the whole system compared with the option (k EUR). Only where both may be used."""
    env, f, eco, costs = lib.env_key(ctx['env']), ctx['frequency'], ctx['eco'], ctx['costs']
    same = lambda x: all(x[k] == o[k] for k in ('array_kv', 'stations', 'export_kv', 'n_circuits'))
    metal = lambda x: layouts[x['layout']]['material']
    out = []

    def part(key, name, rows):
        rows = [r for r in rows if r]
        if len(rows) > 1:
            low = min(r['cost'] for r in rows)
            out.append({'key': key, 'name': name, 'rows': [{**r, 'cost': r['cost'] - low, 'chosen': r['cost'] == low} for r in sorted(rows, key=lambda r: r['cost'])]})

    def best(options, cable):
        options = list(options)
        if not options:
            return None
        x = min(options, key=lambda x: x['lcc'])
        c = cable(x)
        return {'material': c['material'], 'cable': c['name'], 'cost': x['lcc']}
    if len(ctx['array_materials']) > 1:
        part('array', 'Array cables', [best((x for x in everything if same(x) and metal(x) == m), lambda x: layouts[x['layout']]['cables'][-1]) for m in ctx['array_materials']])
    part('sea', 'Submarine cable', [best((x for x in everything if same(x) and metal(x) == metal(o) and x['cables']['sea']['material'] == m), lambda x: x['cables']['sea']) for m in ctx['sea_materials']])
    square = float((eco.output ** 2 * eco.weight).sum())
    i, n = max(c['mw'] for c in o['circuits']) / (SQ3 * o['export_kv']) * 1.02, o['n_circuits']
    for key, name, km, sections, rate in (
            ('landfall', 'Landfall cable', o['circuits'][0]['landfall_km'], lib.LANDFALL_SECTIONS, lambda m, a: lib.sea_cable(o['export_kv'], m, a, env, n, 'landfall', f)),
            ('land', 'Land cable', o['circuits'][0]['land_km'], lib.LAND_SECTIONS, lambda m, a: lib.land_cable(o['export_kv'], m, a, env, n, f))):
        rows = []
        for m in ctx[f'{key}_materials'] if km > 0 else ():
            c = _segment([rate(m, a) for a in sections[m]], km, i, eco, costs, o['export_kv'], ctx['loading_limit'])
            if c:
                rows.append({'material': m, 'cable': c['name'],
                             'cost': n * (km * lib.cable_cost(costs, c) + eco.value(8760 * square * 3 * i ** 2 * c['r_ohm_per_km'] * km))})
        part(key, name, rows)
    return out


def fixed_option(ctx, layout, fixed):
    """The option of a design that is given: its cables, transformers, reactors and STATCOMs are taken as they are."""
    kv, n, k = fixed['export_kv'], fixed['circuits_per_station'], fixed['transformers_per_circuit']
    env, f, stations, grid = lib.env_key(ctx['env']), ctx['frequency'], layout['stations'], ctx['grid']
    direct = abs(kv - grid['kv']) <= 0.06 * grid['kv']
    if kv > grid['kv'] * 1.06:
        raise DesignError(f'The export voltage {kv:g} kV is above the grid voltage.')
    splits = [split_strings(layout, s['id'], n, k) for s in stations]
    if any(s is None for s in splits):
        raise DesignError(f'There are fewer array cable strings than the {n * k} transformer busbars of a substation. Choose fewer circuits or transformers.')
    power = [[sum(sec['mw'] for sec in c) for c in s] for s in splits]
    kms = max(s['sea_km'] for s in stations), ctx['landfall_km'] if ctx['has_landfall'] else 0.0, ctx['land_km'] + (ctx['grid_km'] if direct else 0.0)
    n_all, cable = n * len(stations), lambda key: fixed[key]
    sea = lib.sea_cable(kv, *cable('sea'), env, 1, 'sea', f)
    fall = lib.sea_cable(kv, *cable('landfall'), env, n_all, 'landfall', f) if kms[1] > 0 else None
    land = lib.land_cable(kv, *cable('land'), env, n_all, f) if kms[2] > 0 else None
    chain = [x for x in ((land, kms[2]), (fall, kms[1]), (sea, kms[0])) if x[0] is not None]
    top = cable_profile(chain, kv, max(max(p) for p in power), f)
    q_curve = np.array([[r['p_mw'], r['q_max_mvar']] for r in plant_q_curve(ctx['turbine'])], float)
    q_turbine = lambda p: float(np.interp(p * ctx['turbine']['p_mw'], *q_curve.T)) / ctx['turbine']['p_mw'] * ctx['installed_mw']
    circuits_needed(ctx, layout, kv, direct)
    o = _option(ctx, layout, kv, direct, n, k, splits, power, (sea, fall, land), kms, top, q_turbine, fixed)
    o['q_share'] = fixed['q_share_pct'] / 100.0
    return o


def _option(ctx, layout, kv, direct, n, k, splits, power, cables, kms, top, q_turbine, fixed=None):
    costs, eco, f, grid = ctx['costs'], ctx['eco'], ctx['frequency'], ctx['grid']
    sea, fall, land = cables
    sea_km, lf_km, land_km = kms
    stations, pn = layout['stations'], ctx['installed_mw']
    n_all = n * len(stations)
    # the ratings in the network model hold for the share of the charging current this cable really has
    shares = iter([p[2] for p in top['pieces']])
    land, fall, sea = (None if c is None else lib.for_share(c, next(shares)) for c in (land, fall, sea))
    circuits = []
    for si, s in enumerate(stations):
        for c in range(n):
            circuits.append({'oss': si, 'sea_km': s['sea_km'], 'landfall_km': lf_km, 'land_km': land_km, 'mw': power[si][c],
                             'sections': splits[si][c]})
    worst = max(c['mw'] for c in circuits)
    # losses over the year at the loading of each output level
    loss = {'array': layout['totals']['losses_mw'] * POWER_LEVELS ** 2, 'export': np.zeros(5)}
    heat = lambda share: np.array([lib.resistance_factor(min(1.0, p * share)) for p in POWER_LEVELS])
    for c in circuits:
        chain = [x for x in ((land, land_km), (fall, lf_km), (sea, c['sea_km'])) if x[0] is not None]
        loss['export'] += [cable_profile(chain, kv, c['mw'] * p, f)['loss_mw'] for p in POWER_LEVELS] * heat(top['loading'])
    # transformers
    sec_mw = max(sec['mw'] for c in circuits for sec in c['sections'])
    mva_on = fixed['trafo_on_mva'] if fixed else lib.standard_mva(worst * corner_factor(ctx['requirement']))
    on = None if direct else lib.transformer('onshore', mva_on, grid['kv'], kv)
    best = None
    for mva_off in [fixed['trafo_off_mva']] if fixed else [lib.standard_mva(sec_mw / 0.95 * factor) for factor in ctx['trafo_factors']]:
        off = lib.transformer('offshore', mva_off, kv, layout['kv'])
        cost = n_all * k * (costs['trafo_fixed'] + costs['trafo_per_mva'] * off['sn_mva']) * costs['offshore_factor']
        hours = outage_hours([('sl_trafo', kv, 1), ('sm_cb', kv, 1), ('sl_mv_cb', layout['kv'], 1)], ctx['data_set'])
        ens = 0.0
        for s in stations:
            rest = (n * k - 1) * off['sn_mva'] * 0.95
            ens += n * k * hours / 8760.0 * eco.lost_energy(s['mw'], rest)
        total = cost + eco.value(ens)
        if best is None or total < best[0]:
            best = (total, off, cost, ens)
    _, off, off_cost, ens_trafo = best

    def trafo_loss(t, units, mw_unit):
        return units * (t['pfe_kw'] / 1000.0 + t['vkr_percent'] / 100.0 * t['sn_mva'] * (POWER_LEVELS * mw_unit / 0.98 / t['sn_mva']) ** 2)
    loss['transformers'] = trafo_loss(off, n_all * k, pn / (n_all * k)) + (0 if direct else trafo_loss(on, n_all, pn / n_all))
    tw = ctx['trafo_wt']
    loss['turbine_transformers'] = trafo_loss(tw, len(ctx['turbines']), ctx['turbine']['p_mw'])
    # reactive power: offshore reactor from the best sharing of the charging, the rest onshore
    absorbed = -top['q_sea']                  # the cable pushes this into the offshore busbar at full power
    x_off = off['vk_percent'] / 100.0 * (worst / k / 0.98) ** 2 / off['sn_mva'] * k
    q_off = max(0.0, absorbed - x_off - 0.15 * worst)
    q_off = 0.0 if q_off < 30 else round(q_off / 10) * 10.0
    if ctx['offshore_reactor'] == 'none':
        q_off = 0.0
    elif ctx['offshore_reactor'] == 'half':                      # one reactor at each end of the export cable
        q_off = max(q_off, 10.0, round(top['charging'] / 20) * 10.0)
    if fixed:
        q_off = fixed['reactor_off_mvar']
    charging = top['charging'] * n_all + layout['charging_mvar']
    series = n_all * x_off + (0 if direct else n_all * on['vk_percent'] / 100.0 * (worst / 0.98) ** 2 / on['sn_mva'])
    series += len(ctx['turbines']) * tw['vk_percent'] / 100.0 * ctx['turbine']['p_mw'] ** 2 / tw['sn_mva']
    q_s, q_r = reactive_estimate(ctx['requirement'], q_turbine, charging - n_all * q_off, series, pn)
    statcom, reactor = _step(q_s / n_all), _step(q_r / n_all)
    if fixed:
        statcom, reactor = fixed['statcom_mvar'], fixed['reactor_on_mvar']
    # grid cables between the onshore substation and the connection point
    grid_cable, n_grid, ens_grid = _grid_cables(ctx, fixed) if not direct and ctx['grid_km'] > 0.05 else (None, 0, 0.0)
    if grid_cable:
        i = pn / 0.95 / n_grid / (SQ3 * grid['kv'])
        loss['grid'] = n_grid * 3 * i ** 2 * grid_cable['r_ohm_per_km'] * ctx['grid_km'] * POWER_LEVELS ** 2
    # energy not exported while a circuit is out: the other circuits of the station take over what they can
    ens = ens_trafo + ens_grid
    capacity = worst / top['loading'] * 1.0
    if on:
        capacity = min(capacity, on['sn_mva'] * 0.97)
    hours_circuit = [circuit_outage(kv, grid['kv'], s['sea_km'] + lf_km, land_km, direct, ctx['data_set']) for s in stations]
    for s, hours in zip(stations, hours_circuit):
        ens += n * hours / 8760.0 * eco.lost_energy(s['mw'], (n - 1) * capacity)
    o = {'layout': layout['index'], 'array_kv': layout['kv'], 'stations': len(stations), 'export_kv': kv, 'direct': direct,
         'circuits_per_station': n, 'n_circuits': n_all, 'transformers_per_circuit': k, 'circuits': circuits,
         'cables': {'sea': sea, 'landfall': fall, 'land': land, 'grid': grid_cable}, 'n_grid': n_grid, 'trafo_off': off, 'trafo_on': on,
         'reactor_off_mvar': q_off, 'reactor_on_mvar': reactor, 'statcom_mvar': statcom, 'loading_pct': 100 * top['loading'],
         'charging_mvar': charging, 'circuit_capacity_mw': capacity, 'filter_mvar': fixed['filter_mvar'] if fixed else 0.0,
         'filter_reactor_mvar': fixed['filter_reactor_mvar'] if fixed else 0.0}
    o['loss_mw'] = {key: [float(x) for x in np.broadcast_to(v, 5)] for key, v in loss.items()}
    o['aux'] = None
    if ctx['aux']['mode'] != 'none':
        o['aux'] = {'load_mw': ctx['aux']['load_mw'], 'trafo': lib.earthing_transformer(layout['kv'], ctx['aux']['load_mw'], ctx['aux']['earth_fault_ka'])}
        loss['auxiliary'] = len(stations) * ctx['aux']['load_mw'] * np.ones(5)
        o['loss_mw']['auxiliary'] = [float(x) for x in loss['auxiliary']]
    hours_trafo = outage_hours([('sl_trafo', kv, 1), ('sm_cb', kv, 1), ('sl_mv_cb', layout['kv'], 1)], ctx['data_set'])
    o['interlink'] = interlinks.compare(ctx, layout, o, hours_circuit, hours_trafo)
    if o['interlink'] and o['interlink']['design']:
        ens = max(0.0, ens - o['interlink']['design']['saved_mwh'])
    o['ens_mwh'] = ens
    o['loss_mwh'] = {key: eco.energy(POWER_LEVELS, np.broadcast_to(v, 5)) for key, v in loss.items()}
    price_option(ctx, layout, o)
    return o


def corner_factor(requirement):
    """Highest current at the connection point over the current of the installed power at rated voltage."""
    return max([1.0] + [math.hypot(p, max(abs(lo), abs(hi))) / u for p, u, lo, hi in requirement])


def _grid_cables(ctx, fixed=None):
    grid, eco, costs, pn = ctx['grid'], ctx['eco'], ctx['costs'], ctx['installed_mw']
    env, best = lib.env_key(ctx['env']), None
    square = float((eco.output ** 2 * eco.weight).sum())
    for n in [fixed['n_grid']] if fixed else range(ctx['min_grid_circuits'], 7):
        i = pn * corner_factor(ctx['requirement']) / n / (SQ3 * grid['kv'])
        pool = [lib.land_cable(grid['kv'], m, a, env, n, ctx['frequency']) for m in ctx['land_materials'] for a in lib.LAND_SECTIONS[m]]
        fits = [lib.land_cable(grid['kv'], *fixed['grid'], env, n, ctx['frequency'])] if fixed else \
            [c for c in pool if c['max_i_ka'] * ctx['loading_limit'] >= i]
        for c in fits:
            hours = outage_hours([('land_cable', grid['kv'], ctx['grid_km']), ('land_termination', grid['kv'], 2),
                                  ('sl_hv_cb', grid['kv'], 2)], ctx['data_set'])
            ens = n * hours / 8760.0 * eco.lost_energy(pn, (n - 1) * c['max_i_ka'] * SQ3 * grid['kv'] * 0.95)
            total = n * (ctx['grid_km'] * lib.cable_cost(costs, c) + 2 * lib.bay_cost(costs, grid['kv'])) + eco.value(
                ens + 8760 * square * n * 3 * i ** 2 * c['r_ohm_per_km'] * ctx['grid_km'])
            if best is None or total < best[0]:
                best = (total, c, n, ens)
    if best is None:
        raise DesignError(f'No land cable for {grid["kv"]:g} kV carries {pn:g} MW to the connection point.')
    return best[1:]


def _step(mvar, step=5.0):
    return math.ceil(mvar / step - 1e-6) * step if mvar > 1.0 else 0.0


def price_option(ctx, layout, o):
    """Investment by group, and life-cycle cost, in k EUR. Uses the yearly losses and lost energy stored in o."""
    if o.get('hvdc'):
        import owf_hvdc
        return owf_hvdc.price(ctx, layout, o)
    costs, eco, grid = ctx['costs'], ctx['eco'], ctx['grid']
    n, nk = o['n_circuits'], o['n_circuits'] * o['transformers_per_circuit']
    cable = o['cables']
    capex = {'array_cables': sum(row['length_km'] * lib.cable_cost(costs, layout['cables'][row['cable']])
                                 for row in layout['cable_totals'])}
    capex['submarine_cables'] = sum(c['sea_km'] * lib.cable_cost(costs, cable['sea']) for c in o['circuits'])
    if cable['landfall']:
        capex['landfall'] = sum(c['landfall_km'] * lib.cable_cost(costs, cable['landfall']) for c in o['circuits']) + \
            n * costs['landfall_per_circuit']
    if cable['land']:
        capex['land_cables'] = sum(c['land_km'] * lib.cable_cost(costs, cable['land']) for c in o['circuits'])
    if cable['grid']:
        capex['grid_cables'] = o['n_grid'] * ctx['grid_km'] * lib.cable_cost(costs, cable['grid'])
    trafo = lambda t: costs['trafo_fixed'] + costs['trafo_per_mva'] * t['sn_mva']
    capex['offshore_transformers'] = nk * trafo(o['trafo_off']) * costs['offshore_factor']
    if o['aux']:
        capex['auxiliary_transformers'] = nk * costs['aux_trafo'] * costs['offshore_factor']
    if o['interlink'] and o['interlink']['design']:
        capex['interlinks'] = o['interlink']['design']['capex']
    if o['trafo_on']:
        capex['onshore_transformers'] = n * trafo(o['trafo_on'])
    reactor = lambda q: costs['reactor_fixed'] + costs['reactor_per_mvar'] * q if q else 0.0
    capex['shunt_reactors'] = n * (reactor(o['reactor_off_mvar']) * costs['offshore_factor'] + reactor(o['reactor_on_mvar']))
    if o['statcom_mvar']:
        capex['statcoms'] = n * (costs['statcom_fixed'] + costs['statcom_per_mvar'] * o['statcom_mvar'])
    if o['filter_mvar']:
        capex['harmonic_filter'] = costs['filter_fixed'] + costs['filter_per_mvar'] * o['filter_mvar']
    if o['filter_reactor_mvar']:
        capex['filter_reactor'] = reactor(o['filter_reactor_mvar'])
    bays_e = 2 * n + (n if o['reactor_off_mvar'] else 0) + (n if o['reactor_on_mvar'] else 0) + (n if o['statcom_mvar'] else 0) + nk
    bays_g = (0 if o['direct'] else n) + 2 * o['n_grid'] + (1 if o['filter_mvar'] else 0) + (1 if o['filter_reactor_mvar'] else 0)
    ids = {s['id'] for s in layout['stations']}
    bays_a = sum(1 for s in layout['sections'] if not s['normally_open'] and s['to'] in ids) + nk * (2 if o['aux'] else 1)       # a ring has two
    o['bays'] = {'export': bays_e, 'grid': bays_g, 'array': bays_a}
    twice = lambda place: costs['double_busbar_factor'] if ctx['busbars'][place] == 'double' else 1.0
    capex['switchgear'] = bays_e * lib.bay_cost(costs, o['export_kv']) + bays_g * lib.bay_cost(costs, grid['kv']) * twice('onshore') + \
        bays_a * lib.bay_cost(costs, o['array_kv']) * twice('offshore')
    capex['offshore_platforms'] = sum(costs['platform_fixed'] + costs['platform_per_mw'] * s['mw'] for s in layout['stations'])
    capex['onshore_substation'] = costs['onshore_station_fixed'] + costs['onshore_station_per_mw'] * ctx['installed_mw']
    o['capex'] = capex
    o['capex_total'] = sum(capex.values())
    shunts = REACTOR_LOSS * (n * (o['reactor_off_mvar'] + o['reactor_on_mvar']) + o['filter_reactor_mvar']) + n * STATCOM_LOSS * o['statcom_mvar']
    o['loss_mwh']['compensation'] = 8760.0 * shunts
    o['loss_mwh_total'] = sum(o['loss_mwh'].values())
    o['pv_losses'] = eco.value(o['loss_mwh_total'])
    o['pv_ens'] = eco.value(o['ens_mwh'])
    o['pv_opex'] = o['capex_total'] * eco.opex * eco.pv
    o['lcc'] = o['capex_total'] + o['pv_losses'] + o['pv_ens'] + o['pv_opex']


# ------------------------------------------------------------------------------------------ step 2

def plant_q_curve(turbine):
    """Capability curve with the plant controller's limit: at part load no more reactive power than at full power.
    Without the limit the turbines could push the array busbars far out of their voltage range at low wind."""
    p, curve = turbine['p_mw'], turbine['q_curve']
    x = [r['p_mw'] for r in curve]
    hi = max(0.33 * p, float(np.interp(p, x, [r['q_max_mvar'] for r in curve])))
    lo = min(-0.33 * p, float(np.interp(p, x, [r['q_min_mvar'] for r in curve])))
    return [{'p_mw': r['p_mw'], 'q_min_mvar': max(r['q_min_mvar'], lo), 'q_max_mvar': min(r['q_max_mvar'], hi)} for r in curve]


def to_design(ctx, layout, option, q_share=1.0):
    """The dictionary owf_network.build() works with."""
    if option.get('hvdc'):
        import owf_hvdc
        return owf_hvdc.to_design(ctx, layout, option)
    chosen = option['interlink'] and option['interlink']['design']
    link = chosen and {'kind': chosen['kind'], 'cable': chosen['data'], 'parallel': chosen['parallel'], 'links': option['interlink']['links']}
    return {'frequency': ctx['frequency'], 'aux': option['aux'], 'interlink': link, 'busbars': ctx['busbars'], 'grid': ctx['grid'], 'grid_km': 0.0 if option['direct'] else ctx['grid_km'],
            'turbine': {**ctx['turbine'], 'wind': ctx['weather'], 'q_curve': plant_q_curve(ctx['turbine'])}, 'turbines': ctx['turbines'], 'trafo_wt': ctx['trafo_wt'], 'layout': layout,
            'q_share': q_share, **{k: option[k] for k in (
                'array_kv', 'export_kv', 'direct', 'circuits', 'cables', 'n_grid', 'trafo_off', 'trafo_on', 'reactor_off_mvar',
                'reactor_on_mvar', 'statcom_mvar', 'filter_mvar', 'filter_reactor_mvar')}}


def reactive_need(plant, requirement, pn, share):
    """Injection needed at the onshore busbars at every corner, and the highest loadings there."""
    rows = []
    for p, u, q_min, q_max in requirement:
        for side, target in ((1, q_max), (-1, q_min)):
            need, r = plant.statcom_need(target * pn, max(p, 0.01), u, side, share)
            # turbines give less if the requirement is met without the STATCOM; the need is then on the easy side
            rows.append({'p': p, 'u': u, 'side': side, 'q_req': target * pn, 'need': need, **{k: r['loading'][k] for k in ('export', 'sea', 'landfall', 'land')},
                         'trafo_on': r['loading']['trafo_on'], 'trafo_off': r['loading']['trafo_off'], 'array': r['loading']['array'],
                         'grid': r['loading']['grid']})
    return rows


def _bounds(rows):
    return (max((r['need'] for r in rows if r['side'] > 0), default=0.0), min((r['need'] for r in rows if r['side'] < 0), default=0.0))


def _span(rows):
    """Range the STATCOMs have to cover (Mvar); negative if one fixed injection meets every corner."""
    hi, lo = _bounds(rows)
    return hi - lo


def _middle(rows):
    return sum(_bounds(rows)) / 2


def size_reactive(ctx, layout, option, cancelled=lambda: False):
    """STATCOM, onshore reactor and the used share of the turbines' reactive power for the requirement.

    Reactive power from the turbines saves STATCOM rating but loads the export cable. Each share is priced with the
    cables it needs, and the cheapest one is taken. Changes the option."""
    limit = array_share_limit(ctx, layout)
    shares = sorted(s for s in ctx['q_shares'] if s <= limit) or [round(limit, 2)]
    for _round in range(4):
        plant, trials = Plant(to_design(ctx, layout, option, 1.0)), []
        for share in shares:
            if cancelled():
                return None
            try:
                rows = reactive_need(plant, ctx['requirement'], ctx['installed_mw'], share)
            except ValueError:              # no solution, or more than the voltages offshore allow
                if trials:
                    break
                continue
            trial, changed = _compensation(ctx, option, rows, share)
            price_option(ctx, layout, trial)
            trials.append((bool(trial.get('notes')), trial['lcc'], changed, trial))
            if _span(rows) <= 0 and not changed:        # the turbines cover it; more of it changes nothing
                break
        if not trials:
            raise DesignError('The load flow has no solution at a corner of the reactive power requirement. '
                              'Check the short-circuit power and the voltages of the requirement.')
        _, _, changed, best = min(trials, key=lambda t: t[:2])
        option.update(best)
        if not changed:
            break
        shares = [option['q_share']]                    # once more with the new cables
    return option


def array_share_limit(ctx, layout):
    """Share of the turbines' reactive power the array cables carry on top of full active power."""
    top = max((s['load_mw'] / (math.sqrt(3) * layout['kv'] * layout['cables'][s['cable']]['max_i_ka'] * ctx['array_rating_factor'])
               for s in layout['sections'] if not s['normally_open']), default=0.0)
    room = (0.985 / top) ** 2 - 1 if top > 0 else 9.0           # 0.985: a little less than nominal voltage in the strings
    p = ctx['turbine']['p_mw']
    full = max(abs(plant_q_curve(ctx['turbine'])[-1][k]) for k in ('q_min_mvar', 'q_max_mvar')) / p
    return min(1.0, math.sqrt(max(0.0, room)) / full) if full > 0 else 1.0


def _compensation(ctx, option, rows, share):
    """A copy of the option with the cables, transformers, reactors and STATCOMs these corners need."""
    n, f, env = option['n_circuits'], ctx['frequency'], lib.env_key(ctx['env'])
    o = {**option, 'cables': dict(option['cables']), 'loss_mwh': dict(option['loss_mwh']), 'q_share': share, 'need': rows}
    o.pop('notes', None)
    changed = False
    for key in ('sea', 'landfall', 'land'):
        now, top = o['cables'][key], max((r[key] for r in rows), default=0.0)
        if now is None or top <= 100.0:
            continue
        sections = {'land': lib.LAND_SECTIONS, 'landfall': lib.LANDFALL_SECTIONS, 'sea': lib.SEA_SECTIONS}[key]
        rate = (lambda m, a: lib.land_cable(o['export_kv'], m, a, env, n, f)) if key == 'land' else (
            lambda m, a: lib.sea_cable(o['export_kv'], m, a, env, n if key == 'landfall' else 1, key, f))
        share = now['reactive_share']
        pool = [lib.for_share(rate(m, a), share) for m in ctx[f'{key}_materials'] for a in sections[m]]
        fits = [c for c in pool if c['max_i_ka'] >= now['max_i_ka'] * top / 99.8]
        if fits:
            # the cheapest one over the lifetime, as in the comparison of the options
            km = max(c[f'{key}_km'] for c in option['circuits'])
            amps = max(c['mw'] for c in option['circuits']) / (SQ3 * o['export_kv'])
            o['cables'][key] = _segment(fits, km, amps, ctx['eco'], ctx['costs'], o['export_kv'], math.inf)
            changed = True
        else:
            o['notes'] = [f'The export cable reaches {top:.0f} % at a corner of the reactive power requirement and no larger section is available.']
    for key in ('trafo_on', 'trafo_off'):                        # transformers follow the requirement
        top = max((r[key] for r in rows), default=0.0)
        if o[key] and top > 100.0:
            t = o[key]
            o[key] = lib.transformer('onshore' if key == 'trafo_on' else 'offshore', lib.standard_mva(t['sn_mva'] * top / 100.0),
                                     t['vn_hv_kv'], t['vn_lv_kv'])
    span, reactors = _span(rows), option['reactor_on_mvar'] * n - _middle(rows)     # found with the option's reactors in service
    q_s, q_r = (max(0.0, span / 2), reactors) if reactors > 0 else (max(0.0, span / 2) - reactors, 0.0)
    o['reactor_on_mvar'] = round(q_r / n / 5) * 5.0
    spare = max(0.0, -span / 2)                                  # room for the rounding of the reactors
    shift = max(0.0, abs(o['reactor_on_mvar'] * n - q_r) - spare)
    bay = 1.0 + STATCOM_VK / 100.0 if o['direct'] else 1.0       # its own transformer takes some of the reactive power
    o['statcom_mvar'] = max(_step((q_s + shift) * bay * ctx['statcom_margin'] / n), ctx['statcom_min_mvar'])
    return o, changed
