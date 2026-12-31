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

import itertools
import math

import numpy as np

import export_availability_electrisim as avail
import owf_interlinks as interlinks
import owf_library as lib
from owf_network import STATCOM_VK, Plant, shared_busbar, statcom_bays

SQ3 = math.sqrt(3.0)
MAX_TRAFO_MVA = 500.0
MAX_CIRCUIT_MW = 600.0       # on one AC export cable; the largest being built carry about 540 MW (Thor, 1080 MW on two 275 kV cables)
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


def circuit_outage(kv_e, kv_g, sea_km, land_km, direct, data_set, overhead=False):
    items = [('sea_cable', kv_e, sea_km), ('sea_termination', kv_e, 1), ('sm_cb', kv_e, 1), ('sl_lv_cb', kv_e, 1)]
    if land_km > 0 and overhead:
        items += [('land_ohl', kv_e, land_km), ('land_termination', kv_e, 1)]
    elif land_km > 0:
        items += [('land_cable', kv_e, land_km), ('land_joint', kv_e, max(1, math.ceil(land_km))), ('land_termination', kv_e, 1)]
    if not direct:
        items += [('sl_trafo', kv_g, 1), ('sl_hv_cb', kv_g, 1)]
    return outage_hours(items, data_set)


def _segment(cables, km, current_ka, eco, costs, kv, limit):
    """Cheapest cable of a short segment for its current: investment + losses."""
    fits = [c for c in cables if c['max_i_ka'] * limit >= current_ka]
    return min(fits, key=_segment_cost(km, current_ka, eco, costs), default=None)


def _segment_cost(km, current_ka, eco, costs):
    square = float((eco.output ** 2 * eco.weight).sum())
    return lambda c: km * lib.cable_cost(costs, c) + eco.value(8760 * square * 3 * current_ka ** 2 * c['r_ohm_per_km'] * km)


def cable_sets(pools, most):
    """One cable for every place, with at most `most` different conductors (metal and cross-section). pools: {place: [cables]}."""
    for some in itertools.product(*pools.values()):
        if len({(c['material'], c['area_mm2']) for c in some if not lib.is_overhead(c)}) <= most:
            yield dict(zip(pools, some))


def cheapest_sets(pools, most, cost):
    """cable_sets(), the cheapest one first. cost: {place: function of the cable}."""
    price = {k: {id(c): cost[k](c) for c in pool} for k, pool in pools.items()}
    return sorted(cable_sets(pools, most), key=lambda s: sum(price[k][id(c)] for k, c in s.items()))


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
        'land': lambda: [lib.land_cable(kv, m, a, env, n_all, f) for m, a in lib.land_choices(ctx, kv)],
        'landfall': lambda: [lib.sea_cable(kv, m, a, env, n_all, 'landfall', f) for m in ctx['landfall_materials'] for a in lib.LANDFALL_SECTIONS[m]],
        'sea': lambda: [lib.sea_cable(kv, m, a, env, 1, 'sea', f) for m in ctx['sea_materials'] for a in lib.SEA_SECTIONS[m]]}
    names = [k for k in ('land', 'landfall', 'sea') if kms[k] > 0]
    if ctx['export_sections'] < len(names):         # the set whose weakest cable carries most
        carries = lambda s: [c['max_i_ka'] for c in s.values()]
        cables = max(cable_sets({k: pools[k]() for k in names}, ctx['export_sections']), key=lambda s: (min(carries(s)), sum(carries(s))), default=None)
        if cables is None:
            raise DesignError('No cross-section is available for the submarine cable, the landfall and the land cable alike. Allow more cross-sections for the export cables, or the same metal everywhere.')
    else:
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


def mark_flows(row):
    """The load flows with the reactive power of the grid code decide how many cables are enough; the first estimate stays next to it."""
    for t in row['tries']:
        t['estimate_fits'] = t.get('estimate_fits', t['fits'])
        r = next((r for r in row['with_mvar'] if r['circuits'] == t['circuits']), None)
        if r:
            t['fits'], t['mvar_loading_pct'] = r['fits'], r['loading_pct']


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
    # with the reactive power of the grid code it can take more (loading_with_mvar)
    if need is not None and ctx['flow_count'].get(key, 0) > need:
        for n in range(need + 1, min(ctx['flow_count'][key], MAX_CIRCUITS) + 1):
            last = circuit_capacity(ctx, kv, n * len(stations), kms)
            tries.append({'circuits': n, 'mw': mw / n, 'capacity_mw': last['mw'], 'loading_pct': last['loading'](mw / n), 'fits': True})
        need = min(ctx['flow_count'][key], MAX_CIRCUITS)
    course = last['course'](mw / (need or MAX_CIRCUITS))
    overhead = kms['land'] > 0 and lib.land_choices(ctx, kv)[0][0] == lib.OVERHEAD
    metals = {}
    for metal in ('copper', 'aluminium'):                               # what each conductor would need on its own
        if all(metal in ctx[f'{k}_materials'] for k in ('sea', 'landfall') + (() if overhead else ('land',))):
            own = {**ctx, **{f'{k}_materials': [metal] for k in ('sea', 'landfall', 'land')}}
            for n in range(1, MAX_CIRCUITS + 1):
                r = circuit_capacity(own, kv, n * len(stations), kms)
                if min(r['mw'], MAX_CIRCUIT_MW) >= mw / n:
                    break
            else:
                n = None
            metals[metal] = {'needed': n, 'capacity_mw': r['mw'], 'cable': r['cable'], 'rating_a': r['rating_a']}
    row = {'kv': kv, 'stations': len(stations), 'station_mw': mw, 'capacity_mw': last['mw'], 'limit': 'overhead line' if overhead and last['piece'] == 'land' else WORDS[last['piece']], 'overhead': overhead, 'cable': last['cable'],
           'steady_mw': circuit_capacity(ctx, kv, (need or MAX_CIRCUITS) * len(stations), kms, steady=True)['mw'],
           'max_circuit_mw': MAX_CIRCUIT_MW, 'needed': None if need is None else need * len(stations), 'needed_per_station': need, 'tries': tries, 'metals': metals, 'course': course,
           'charging_total_a': 1000 * last['charging_mvar'] / (SQ3 * kv),
           **{k: last[k] for k in ('rating_a', 'charging_mvar', 'charging_a', 'km', 'alone_mw')}, 'kms': kms, 'load_flow': before['load_flow'] if before else {},
           'with_mvar': before.get('with_mvar', []) if before else []}
    mark_flows(row)
    chosen, more = ctx['circuits_per_station'], 2 if ctx['circuits_rule'] == 'compare' else 0
    row['compare'] = chosen or ([] if need is None else [n for n in range(need, need + more + 1) if n <= MAX_CIRCUITS])
    row['spare'] = [] if chosen or need is None or more or need == MAX_CIRCUITS else [need + 1]
    row['given'] = bool(chosen)
    ctx['circuit_table'][key] = row
    return row['compare'], row['spare']


def _plain_layout(ctx, stations):
    """An array layout that only stands for the power of the substations, for load flows before the array cables are known:
    48 equal strings of 3 km each, which any number of circuits and transformers can share."""
    kv, m = ctx['array_voltages'][0], 48
    cable = {**lib.sea_cable(kv, 'aluminium', max(lib.ARRAY_SECTIONS[int(kv)]['aluminium']), lib.env_key(ctx['env']), 1, 'array', ctx['frequency']), 'kind': 'array'}
    strings, sections = [], []
    for s in stations:
        for _ in range(m):
            k = len(strings) + 1
            strings.append({'string': k, 'substation': s['id'], 'n': 1, 'mw': s['mw'] / m, 'length_km': 3.0, 'max_loading_pct': 10.0, 'turbines': []})
            sections.append({'string': k, 'cable': 0, 'from': f't{k}', 'to': s['id'], 'length_km': 3.0, 'load_mw': s['mw'] / m, 'normally_open': False, 'coords': []})
    return {'index': 0, 'kv': kv, 'cables': [cable], 'stations': stations, 'strings': strings, 'sections': sections, 'totals': {'losses_mw': 0.006 * ctx['installed_mw']},
            'cable_totals': [], 'charging_mvar': 0.05 * ctx['installed_mw'], 'checks': {}, 'plain': True}


def loading_with_mvar(ctx, stations, kv, n, stopped=lambda: False):
    """Loading with n export circuits per substation at the hardest corner of the grid code (_loading_with_mvar). Turbines that compensate the cables
    replace the reactors offshore, but where the grid asks them to supply they cannot absorb the charging as well. If n circuits are not enough
    this way, the reactors stay (ctx['keep_reactor'], read by _tight) before another cable is taken."""
    out, key = _loading_with_mvar(ctx, stations, kv, n, stopped), (kv, len(stations), n)
    if ctx['turbine_q'] != 'compensate' or ctx['offshore_reactor'] == 'none' or key in ctx['keep_reactor'] or stopped() or (out and out['fits']):
        return out
    ctx['keep_reactor'].add(key)
    again = _loading_with_mvar(ctx, stations, kv, n, stopped)
    if again and (not out or again['loading_pct'] < out['loading_pct'] - 0.5):
        return {**again, 'reactor_kept': True}
    ctx['keep_reactor'].discard(key)
    return out


def _loading_with_mvar(ctx, stations, kv, n, stopped):
    """Load flows with n export circuits per substation and the largest cables at every corner of the P-Q and U-Q requirement, with the
    reactive power the grid code asks for. The turbines give as much of theirs as loads the cables least; STATCOMs and shunt reactors
    give the rest. Returns the hardest corner and the current along the cable there, or None without a solution."""
    layout, f, env = _plain_layout(ctx, stations), ctx['frequency'], lib.env_key(ctx['env'])
    direct, n_all = abs(kv - ctx['grid']['kv']) <= 0.06 * ctx['grid']['kv'], n * len(stations)
    mw = max(s['mw'] for s in stations)
    k = max(1 if n > 1 else 2, math.ceil(mw / n / 0.95 / MAX_TRAFO_MVA))
    kms = (max(s['sea_km'] for s in stations), ctx['landfall_km'] if ctx['has_landfall'] else 0.0, ctx['land_km'] + (ctx['grid_km'] if direct else 0.0))
    top = lambda pool: max(pool, key=lambda c: c['max_i_ka'])
    pools = {'sea': [lib.sea_cable(kv, m, a, env, 1, 'sea', f) for m in ctx['sea_materials'] for a in lib.SEA_SECTIONS[m]],
             'landfall': [lib.sea_cable(kv, m, a, env, n_all, 'landfall', f) for m in ctx['landfall_materials'] for a in lib.LANDFALL_SECTIONS[m]] if kms[1] > 0 else [],
             'land': [lib.land_cable(kv, m, a, env, n_all, f) for m, a in lib.land_choices(ctx, kv)] if kms[2] > 0 else []}
    pools = {key: pool for key, pool in pools.items() if pool}
    carries = lambda s: [c['max_i_ka'] for c in s.values()]
    cables = {key: top(pool) for key, pool in pools.items()} if ctx['export_sections'] >= len(pools) else \
        max(cable_sets(pools, ctx['export_sections']), key=lambda s: (min(carries(s)), sum(carries(s))), default=None)
    if cables is None:
        return None
    cables = tuple(cables.get(key) for key in ('sea', 'landfall', 'land'))
    splits = [split_strings(layout, s['id'], n, k) for s in stations]
    chain = [x for x in ((cables[2], kms[2]), (cables[1], kms[1]), (cables[0], kms[0])) if x[0] is not None]
    q_curve = np.array([[r['p_mw'], r['q_max_mvar']] for r in plant_q_curve(ctx['turbine'])], float)
    q_turbine = lambda p: float(np.interp(p * ctx['turbine']['p_mw'], *q_curve.T)) / ctx['turbine']['p_mw'] * ctx['installed_mw']
    o = _option(ctx, layout, kv, direct, n, k, splits, _power(ctx, splits), cables, kms, cable_profile(chain, kv, mw / n, f), q_turbine)
    plant, corners = Plant(to_design(ctx, layout, o, 1.0)), ctx['requirement'] or [(1.0, 1.0, 0.0, 0.0)]

    def course():
        """Current along the cable of the first circuit as the plant is solved now."""
        points, pieces = plant.along_export(0, reactive=True)
        places, start = [], 0.0
        for kind, km, _i in pieces:
            here = [p for p in points if start - 1e-3 <= p[0] <= start + km + 1e-3]
            value, _amps, q = plant.worst.get(kind, (0.0, 0.0, 0.0))
            places.append({'place': kind, 'km': km, 'from_km': start, 'cable': o['cables'][kind]['name'], 'rating_a': 1000 * lib.for_share(o['cables'][kind], q)['max_i_ka'],
                           'current_a': 1000 * max(p[1] for p in here), 'charging_a': 1000 * max(p[2] for p in here), 'loading_pct': value})
            start += km
        return {'places': places, 'km': [round(p[0], 3) for p in points], 'current_a': [1000 * p[1] for p in points], 'charging_a': [1000 * p[2] for p in points]}

    best = None
    for share in sorted({0.0, *ctx['q_shares']}):           # turbines that compensate the cables also give less where that loads them least
        if stopped():
            return None
        seen = {}

        def look(row):
            if not seen or row['export'] > seen['row']['export']:
                seen.update(row=row, course=course())
        missing = []
        rows = reactive_need(plant, corners, ctx['installed_mw'], share, look, missing)
        if 3 * len(missing) > len(rows) + len(missing):         # with this much reactive power from the turbines there is no way to run the plant
            continue
        worst = seen['row']
        if best is None or worst['export'] < best[1]['export'] - 0.05:
            best = share, worst, rows, seen['course'], len(missing)
        elif worst['export'] > best[1]['export'] + 0.5:         # past the lowest loading: more from the turbines only adds current
            break
        if best[1]['export'] <= 100.0 * ctx['loading_limit']:
            break
    if best is None:
        return None
    share, worst, rows, along, left_out = best
    hi, lo = _bounds(rows)
    return {'circuits': n, 'loading_pct': worst['export'], 'fits': worst['export'] <= 100.0 * ctx['loading_limit'] + 0.05, 'p_pu': worst['p'], 'u_pu': worst['u'], 'q_mvar': worst['q_req'],
            'q_share_pct': 100 * share, 'injection_mvar': [lo, hi], 'corners': len(corners), 'missing': left_out,
            'course': along}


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
                power = _power(ctx, splits)
                worst = max(max(p) for p in power)
                if worst > MAX_CIRCUIT_MW:
                    reject(f'{n_all} circuit(s): more than {MAX_CIRCUIT_MW:g} MW on one of them')
                    continue
                extra_land = ctx['grid_km'] if direct else 0.0
                land_km = ctx['land_km'] + extra_land
                lf_km = ctx['landfall_km'] if ctx['has_landfall'] else 0.0
                sea_km = max(s['sea_km'] for s in stations)
                i_worst = worst / (SQ3 * kv) * 1.02
                land_all = [lib.land_cable(kv, m, a, env, n_all, f) for m, a in lib.land_choices(ctx, kv)]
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
                        few = ctx['export_sections'] < 1 + (land is not None) + (fall is not None)
                        if few:
                            found_set = _few_sections(ctx, kv, worst, i_worst, sea, {'land': (land_all, land_km), 'landfall': (lf_all, lf_km), 'sea': ([sea], sea_km)}, limit)
                            if found_set is None:
                                continue
                            land_, fall_, top = found_set
                        elif top['loading'] > limit and sea_km > 0:        # a larger cable on land may be all it takes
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


def _few_sections(ctx, kv, worst, i_worst, sea, places, limit):
    """Land cable and landfall cable for a submarine cable, with no more different conductors than the user allows: the cheapest set
    that carries the power. Returns (land, landfall, chain model), or None."""
    pools = {k: [c for c in pool if c['max_i_ka'] * limit >= 0.95 * i_worst] for k, (pool, km) in places.items() if km > 0 or k == 'sea'}
    cost = {k: _segment_cost(places[k][1], i_worst, ctx['eco'], ctx['costs']) for k in pools}
    small = {k: 0.0 for k in pools}                              # ratings that turned out to be too small
    for some in cheapest_sets(pools, ctx['export_sections'], cost):
        if any(c['max_i_ka'] <= small[k] for k, c in some.items()):
            continue
        chain = [(some[k], places[k][1]) for k in ('land', 'landfall', 'sea') if k in some]
        top = cable_profile(chain, kv, worst, ctx['frequency'])
        if top['loading'] <= limit:
            return some.get('land'), some.get('landfall'), top
        for k, piece in zip([k for k in ('land', 'landfall', 'sea') if k in some], top['pieces']):
            if piece[0] > limit:
                small[k] = max(small[k], some[k]['max_i_ka'])
    return None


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
        if key == 'land' and lib.is_overhead(o['cables']['land']):
            continue
        # with fewer cross-sections than places one cable cannot be compared on its own
        for m in ctx[f'{key}_materials'] if km > 0 and ctx['export_sections'] >= sum(o['cables'][p] is not None for p in ('sea', 'landfall', 'land')) else ():
            c = _segment([rate(m, a) for a in sections[m]], km, i, eco, costs, o['export_kv'], ctx['loading_limit'])
            if c:
                rows.append({'material': m, 'cable': c['name'],
                             'cost': n * (km * lib.cable_cost(costs, c) + eco.value(8760 * square * 3 * i ** 2 * c['r_ohm_per_km'] * km))})
        part(key, name, rows)
    return out


def _power(ctx, splits):
    """MW of every export circuit of every substation. Circuits that are joined at an offshore busbar share the power of the substation evenly."""
    power = [[sum(sec['mw'] for sec in c) for c in s] for s in splits]
    return power if ctx['busbars']['offshore_export'] == 'block' else [[sum(p) / len(p)] * len(p) for p in power]


def _place(ctx, o):
    """What owf_network.shared_busbar() and statcom_bays() need of an option."""
    return {'direct': o['direct'], 'hvdc': o.get('hvdc'), 'busbars': ctx['busbars'], 'circuits': o['circuits']}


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
    power = _power(ctx, splits)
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


TIGHT_PCT = 85.0         # loading of the largest cables in the first estimate, above which the charging has to be shared between both ends


def _tight(ctx, kv, stations, n):
    """True where even the largest cables come close to their rating with n export circuits per substation. The reactor offshore relieves them at every
    corner of the requirement; the turbines cannot, where the grid asks them to supply."""
    row = ctx['circuit_table'].get((kv, stations)) or {'tries': []}
    return (kv, stations, n) in ctx['keep_reactor'] or any(t['circuits'] == n and t['loading_pct'] > TIGHT_PCT for t in row['tries'])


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
    relief = 0.0
    if ctx['turbine_q'] == 'compensate' and not _tight(ctx, kv, len(stations), n):      # what the turbines behind this busbar can absorb at full power
        relief = min(max(ctx['q_shares']), array_share_limit(ctx, layout)) * abs(plant_q_curve(ctx['turbine'])[-1]['q_min_mvar']) / ctx['turbine']['p_mw'] * worst
    q_off = max(0.0, absorbed - x_off - 0.15 * worst - relief)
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
    q_s, q_r = reactive_estimate(ctx['requirement'], q_turbine if max(ctx['q_shares']) > 0 else lambda p: 0.0, charging - n_all * q_off, series, pn)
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
    hours_circuit = [circuit_outage(kv, grid['kv'], s['sea_km'] + lf_km, land_km, direct, ctx['data_set'], lib.is_overhead(land)) for s in stations]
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
    o['interlink'] = None if layout.get('plain') else interlinks.compare(ctx, layout, o, hours_circuit, hours_trafo)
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
        pool = [lib.land_cable(grid['kv'], m, a, env, n, ctx['frequency']) for m, a in lib.land_choices(ctx, grid['kv'], 'grid')]
        fits = [lib.land_cable(grid['kv'], *fixed['grid'], env, n, ctx['frequency'])] if fixed else \
            [c for c in pool if c['max_i_ka'] * ctx['loading_limit'] >= i]
        for c in fits:
            way = [('land_ohl', grid['kv'], ctx['grid_km'])] if lib.is_overhead(c) else [('land_cable', grid['kv'], ctx['grid_km']), ('land_termination', grid['kv'], 2)]
            hours = outage_hours(way + [('sl_hv_cb', grid['kv'], 2)], ctx['data_set'])
            ens = n * hours / 8760.0 * eco.lost_energy(pn, (n - 1) * c['max_i_ka'] * SQ3 * grid['kv'] * 0.95)
            total = n * (ctx['grid_km'] * lib.cable_cost(costs, c) + 2 * lib.bay_cost(costs, grid['kv'])) + eco.value(
                ens + 8760 * square * n * 3 * i ** 2 * c['r_ohm_per_km'] * ctx['grid_km'])
            if best is None or total < best[0]:
                best = (total, c, n, ens)
    if best is None:
        raise DesignError(f'No {"overhead line" if ctx["grid_line"] == lib.OVERHEAD else "land cable"} for {grid["kv"]:g} kV carries {pn:g} MW to the connection point.')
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
            n * cable['landfall'].get('ducts', 1) * costs['landfall_per_circuit']
    if cable['land']:
        overhead = lib.is_overhead(cable['land'])
        capex['land_line' if overhead else 'land_cables'] = sum(c['land_km'] * lib.cable_cost(costs, cable['land']) for c in o['circuits']) + (n * costs['ohl_transition'] if overhead else 0.0)
    if cable['grid']:
        capex['grid_line' if lib.is_overhead(cable['grid']) else 'grid_cables'] = o['n_grid'] * ctx['grid_km'] * lib.cable_cost(costs, cable['grid'])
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
    # behind a busbar of its own the grid transformer needs no circuit breaker at the export voltage, at a common one it does
    bays_on = n * (1 + (o['reactor_on_mvar'] > 0) + (o['statcom_mvar'] > 0) + shared_busbar(_place(ctx, o), 'onshore'))
    bays_off = n * (1 + (o['reactor_off_mvar'] > 0)) + nk
    bays_g = (0 if o['direct'] else n) + 2 * o['n_grid'] + (1 if o['filter_mvar'] else 0) + (1 if o['filter_reactor_mvar'] else 0)
    ids = {s['id'] for s in layout['stations']}
    bays_a = sum(1 for s in layout['sections'] if not s['normally_open'] and s['to'] in ids) + nk * (2 if o['aux'] else 1)       # a ring has two
    o['bays'] = {'export': bays_on + bays_off, 'grid': bays_g, 'array': bays_a}
    twice = lambda place: costs['double_busbar_factor'] if ctx['busbars'].get(place) == 'double' else 1.0
    capex['switchgear'] = (bays_on * twice('onshore' if o['direct'] else 'onshore_export') + bays_off * twice('offshore_export')) * lib.bay_cost(costs, o['export_kv']) + bays_g * lib.bay_cost(costs, grid['kv']) * twice('onshore') + \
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
            'turbine': {**ctx['turbine'], 'wind': ctx['weather'], 'q_curve': plant_q_curve(ctx['turbine']), 'q_curve_full': ctx['turbine']['q_curve']}, 'turbines': ctx['turbines'],
            'trafo_wt': ctx['trafo_wt'], 'layout': layout, 'q_share': q_share, 'turbine_q': ctx['turbine_q'], **{k: option[k] for k in (
                'array_kv', 'export_kv', 'direct', 'circuits', 'cables', 'n_grid', 'trafo_off', 'trafo_on', 'reactor_off_mvar',
                'reactor_on_mvar', 'statcom_mvar', 'filter_mvar', 'filter_reactor_mvar')}}


def reactive_need(plant, requirement, pn, share, look=None, missing=None):
    """Injection needed at the onshore busbars at every corner, and the highest loadings there. look(row): called while the plant is solved
    at that corner. missing: a list for the corners without a solution; without it one of them is an error."""
    rows = []
    for p, u, q_min, q_max in requirement:
        for side, target in ((1, q_max), (-1, q_min)):
            try:
                need, r = plant.statcom_need(target * pn, max(p, 0.01), u, side, share)
            except ValueError:
                if missing is None:
                    raise
                missing.append((p, u, target * pn))
                continue
            # turbines give less if the requirement is met without the STATCOM; the need is then on the easy side
            rows.append({'p': p, 'u': u, 'side': side, 'q_req': target * pn, 'need': need, **{k: r['loading'][k] for k in ('export', 'sea', 'landfall', 'land')},
                         'trafo_on': r['loading']['trafo_on'], 'trafo_off': r['loading']['trafo_off'], 'array': r['loading']['array'],
                         'grid': r['loading']['grid']})
            if look:
                look(rows[-1])
    return rows


def _settled(plant, rows, pn, share, low, high, over):
    """The corners with the loadings they really have when the injection may lie between low and high: the turbines give no more than that asks for,
    while `rows` are at the end of their range. Only where over(row): the others hold in any case."""
    out = []
    for row in rows:
        if share and over(row):
            for start in (0.0, row['side']):
                try:
                    _, r, used = plant.within(row['q_req'], max(row['p'], 0.01), row['u'], share, low, high, start)
                except ValueError:
                    continue
                if r['loading']['export'] < row['export'] or r['loading']['trafo_on'] < row['trafo_on']:
                    row = {**row, 'used': used, **{k: r['loading'][k] for k in ('export', 'sea', 'landfall', 'land', 'trafo_on', 'trafo_off', 'array', 'grid')}}
                break
        out.append(row)
    return out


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
    cables it needs, and the cheapest one is taken. Where the turbines are to compensate the export cables, the share with the
    fewest Mvar of reactors and STATCOMs is taken, among those that need no larger cables. Changes the option."""
    limit, compensate, table = array_share_limit(ctx, layout), ctx['turbine_q'] == 'compensate', None
    shares = sorted(s for s in ctx['q_shares'] if s <= limit) or [round(limit, 2)]
    if compensate and max(shares) < max(ctx['q_shares']):         # as much as the array cables carry
        shares = sorted({*shares, math.floor(20 * limit) / 20 or round(limit, 2)})
    before, tried, round_ = dict(option), list(shares), 0
    while round_ < 4:
        round_ += 1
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
            trial, changed = _compensation(ctx, option, rows, share, plant)
            price_option(ctx, layout, trial)
            trials.append((2 if trial.get('notes') else 1 if trial.get('raised') else 0, trial['lcc'], changed, trial))       # first the ones that need no help
            if _span(rows) <= 0 and not changed and not compensate:        # the turbines cover it; more of it changes nothing
                break
        if not trials:
            tried = [s for s in tried if s not in shares] if round_ > 1 else []
            if not tried:
                raise DesignError('The load flow has no solution at a corner of the reactive power requirement. '
                                  'Check the short-circuit power and the voltages of the requirement.')
            for row in table:                           # with its reactors the best share has no solution after all: on with the others
                row['fits'] = row['fits'] and row['share_pct'] / 100 not in shares
            option.clear()
            option.update(before)
            shares, round_ = tried, 0
            continue
        found = [t[3] for t in trials]
        cables = [sum(t['capex'].get(k, 0.0) for k in ('submarine_cables', 'landfall', 'land_cables', 'land_line')) for t in found]
        least = min((c for c, t in zip(cables, found) if not t.get('notes')), default=0.0) * 1.005
        installed = lambda t: t['n_circuits'] * (t['reactor_off_mvar'] + t['reactor_on_mvar'] + t['statcom_mvar'])
        rank = lambda i: (trials[i][0], max(0.0, cables[i] - least), installed(found[i]), trials[i][1]) if compensate else trials[i][:2]
        _, _, changed, best = trials[min(range(len(trials)), key=rank)]
        if table is None:                               # what every share would mean, for the results
            table = [{'share_pct': 100 * t['q_share'], 'reactors_mvar': t['n_circuits'] * (t['reactor_off_mvar'] + t['reactor_on_mvar']), 'statcom_mvar': t['n_circuits'] * t['statcom_mvar'],
                      'loading_pct': max((r['export'] for r in t['need']), default=0.0), 'cable': t['cables']['sea']['name'], 'capex': t['capex_total'], 'lcc': t['lcc'], 'fits': not t.get('notes')} for t in found]
        option.update(best)
        option['turbine_q_table'] = table
        if not changed:
            break
        shares = [option['q_share']]                    # once more with the new cables
    return option


def switching_reactor(ctx, o):
    """Onshore reactor of a circuit (Mvar) with which switching its cable on, before any turbine runs, changes the voltage at the connection point by
    no more than the limit."""
    c = max(o['circuits'], key=lambda x: x['sea_km'])
    pieces = [(o['cables'][k], c[f'{k}_km']) for k in ('land', 'landfall', 'sea') if o['cables'][k] and c[f'{k}_km'] > 0]
    _, q = open_end_voltage(pieces, o['export_kv'], ctx['frequency'], 1.0, o['reactor_off_mvar'])
    return max(0.0, q - 0.9 * ctx['step_limit_pct'] / 100.0 * ctx['grid']['s_sc_min_mva'])


def array_share_limit(ctx, layout):
    """Share of the turbines' reactive power the array cables carry on top of full active power."""
    top = max((s['load_mw'] / (math.sqrt(3) * layout['kv'] * layout['cables'][s['cable']]['max_i_ka'] * ctx['array_rating_factor'])
               for s in layout['sections'] if not s['normally_open']), default=0.0)
    room = (0.985 / top) ** 2 - 1 if top > 0 else 9.0           # 0.985: a little less than nominal voltage in the strings
    p = ctx['turbine']['p_mw']
    full = max(abs(plant_q_curve(ctx['turbine'])[-1][k]) for k in ('q_min_mvar', 'q_max_mvar')) / p
    return min(1.0, math.sqrt(max(0.0, room)) / full) if full > 0 else 1.0


def _compensation(ctx, option, rows, share, plant):
    """A copy of the option with the cables, transformers, reactors and STATCOMs these corners need."""
    n, f, env = option['n_circuits'], ctx['frequency'], lib.env_key(ctx['env'])
    o = {**option, 'cables': dict(option['cables']), 'loss_mwh': dict(option['loss_mwh']), 'q_share': share}
    o.pop('notes', None)
    o.pop('raised', None)
    _shunts(ctx, option, o, rows, n)
    changed, limit = False, 100.0 * ctx['loading_limit'] + 0.05                   # the loading the user permits holds with the Mvar as well
    given, rating = n * (option['reactor_on_mvar'] - o['reactor_on_mvar']), n * o['statcom_mvar'] / ctx['statcom_margin']       # against the reactors in the load flows
    rows = o['need'] = _settled(plant, rows, ctx['installed_mw'], share, given - rating, given + rating, lambda r: max(r['sea'], r['landfall'], r['land']) > limit or max(r['trafo_on'], r['trafo_off']) > 100.0)
    aim = limit - 0.25
    places = [k for k in ('sea', 'landfall', 'land') if o['cables'][k] is not None]
    few, wide, short = ctx['export_sections'] < len(places) and not ctx['fixed'], {}, []
    for key in ('sea', 'landfall', 'land'):
        now, top = o['cables'][key], max((r[key] for r in rows), default=0.0)
        if now is None or top <= limit and not few:
            continue
        sections = {'landfall': lib.LANDFALL_SECTIONS, 'sea': lib.SEA_SECTIONS}.get(key)
        choices = lib.land_choices(ctx, o['export_kv']) if key == 'land' else [(m, a) for m in ctx[f'{key}_materials'] for a in sections[m]]
        rate = (lambda m, a: lib.land_cable(o['export_kv'], m, a, env, n, f)) if key == 'land' else (
            lambda m, a: lib.sea_cable(o['export_kv'], m, a, env, n if key == 'landfall' else 1, key, f))
        share = now['reactive_share']
        pool = [lib.for_share(rate(m, a), share) for m, a in choices]
        fits = [c for c in pool if c['max_i_ka'] >= now['max_i_ka'] * (max(1.0, top / aim) if few else top / aim) - 1e-6]
        if few:
            wide[key] = fits, top
        elif fits:
            # the cheapest one over the lifetime, as in the comparison of the options
            km = max(c[f'{key}_km'] for c in option['circuits'])
            amps = max(c['mw'] for c in option['circuits']) / (SQ3 * o['export_kv'])
            o['cables'][key] = _segment(fits, km, amps, ctx['eco'], ctx['costs'], o['export_kv'], math.inf)
            changed = True
        else:
            short.append(top)
    if few and max(top for _, top in wide.values()) > limit:     # all of them together, or there would be more cross-sections than allowed
        amps = max(c['mw'] for c in option['circuits']) / (SQ3 * o['export_kv'])
        km = {k: max(c[f'{k}_km'] for c in option['circuits']) for k in places}
        sets = cheapest_sets({k: wide[k][0] for k in places}, ctx['export_sections'], {k: _segment_cost(km[k], amps, ctx['eco'], ctx['costs']) for k in places})
        if sets:
            o['cables'].update(sets[0])
            changed = True
        else:
            short.append(max(top for _, top in wide.values()))
    if short:                                                    # no larger cable: a larger reactor offshore takes charging current off it
        more = _relief(ctx, option, max(short))
        if more:
            o['reactor_off_mvar'], o['relieved'], o['raised'] = option['reactor_off_mvar'] + more, max(short), True
            changed = True
        else:
            o['notes'] = [f'The export cable reaches {max(short):.0f} % of its rating at a corner of the reactive power requirement, more than the {100 * ctx["loading_limit"]:g} % of the input data, and no larger '
                          + (f'sections are available with at most {ctx["export_sections"]} different cross-section(s).' if few else 'section is available.')]
    for key in ('trafo_on', 'trafo_off'):                        # transformers follow the requirement
        top = max((r[key] for r in rows), default=0.0)
        if o[key] and top > 100.0:
            t = o[key]
            o[key] = lib.transformer('onshore' if key == 'trafo_on' else 'offshore', lib.standard_mva(t['sn_mva'] * top / 100.0),
                                     t['vn_hv_kv'], t['vn_lv_kv'])
    return o, changed


RELIEF_PCT = 5.0         # current a reactor offshore can take off a cable that is close to its rating anyway


def _relief(ctx, option, top):
    """How much larger the shunt reactor offshore has to be (Mvar per circuit) for a cable at `top` % that has no larger section; 0 where a reactor is
    not wanted, is not enough for so much current, or did not help the last time."""
    if ctx['fixed'] or ctx['offshore_reactor'] == 'none' or top > 100.0 * ctx['loading_limit'] + RELIEF_PCT or option.get('relieved', math.inf) < top + 0.2:
        return 0.0
    charging = option['charging_mvar'] / option['n_circuits']
    return max(0.0, min(max(20.0, round(charging / 100) * 10.0), math.floor(0.6 * charging / 10) * 10.0 - option['reactor_off_mvar']))


def _shunts(ctx, option, o, rows, n):
    """Onshore reactors and STATCOMs of `o` for the injection the corners need."""
    span, on, (hi, lo) = _span(rows), option['reactor_on_mvar'] * n, _bounds(rows)     # found with the option's reactors in service
    reactors, spare, up = on - _middle(rows), max(0.0, -span / 2), round      # spare: room for the rounding of the reactors
    if span < 0 and ctx['turbine_q'] == 'compensate':
        # the turbines meet every corner with any reactor between on - lo and on - hi: the smallest one that also lets a cable be switched on
        reactors = min(max(on - lo, 0.0, n * switching_reactor(ctx, o)), on - hi)
        spare, up = on - hi - reactors, lambda x: math.ceil(x - 1e-6)
    q_s, q_r = (max(0.0, span / 2), reactors) if reactors > 0 else (max(0.0, span / 2) - reactors, 0.0)
    o['reactor_on_mvar'] = up(q_r / n / 5) * 5.0
    shift = max(0.0, abs(o['reactor_on_mvar'] * n - q_r) - spare)
    bay = 1.0 + STATCOM_VK / 100.0 if statcom_bays(_place(ctx, o)) else 1.0       # its own transformer takes some of the reactive power
    o['statcom_mvar'] = max(_step((q_s + shift) * bay * ctx['statcom_margin'] / n), ctx['statcom_min_mvar'])
