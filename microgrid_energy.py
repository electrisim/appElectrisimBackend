# -*- coding: utf-8 -*-
"""Energy of a commune microgrid hour by hour: sun, wind, load, heat pumps, and the least-cost plant that serves it.

    climate(lat, lng)             hourly irradiance, temperature, wind and price of the place (microgrid_climate.npz)
    pv_yield, wind_yield          output of 1 MW of solar panels or wind turbines, MW
    loads(...)                    MW of households, business, public services, heat pumps and car charging
    optimise(case)                sizes (if asked) and hourly operation, one linear program over the 8760 hours of the year

The program knows the whole year in advance. It is therefore the best operation possible; greedy() is the operation of a
simple controller that only looks at the present hour, and the study reports both.
"""
from __future__ import annotations

import datetime
import functools
import math
import os
from zoneinfo import ZoneInfo

import numpy as np

HOURS = 8760
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'microgrid_climate.npz')
WARSAW = ZoneInfo('Europe/Warsaw')
SOLAR = 1361.0


@functools.lru_cache(maxsize=1)
def _file():
    with np.load(FILE) as z:
        return {k: z[k] for k in z.files}


@functools.lru_cache(maxsize=1)
def calendar():
    """Local month (0-11), kind of day (0 working day, 1 Saturday, 2 Sunday or holiday) and hour of each hour of the year (UTC)."""
    year = int(_file()['year'])
    start = datetime.datetime(year, 1, 1, tzinfo=datetime.timezone.utc)
    free = _holidays(year)
    out = np.zeros((3, HOURS), int)
    for h in range(HOURS):
        t = (start + datetime.timedelta(hours=h)).astimezone(WARSAW)
        kind = 2 if t.weekday() == 6 or (t.month, t.day) in free else 1 if t.weekday() == 5 else 0
        out[:, h] = t.month - 1, kind, t.hour
    return out


def _holidays(year):
    a, b, c = year % 19, year // 100, year % 100                       # Easter (Meeus)
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    m = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    n = h + m - 7 * ((a + 11 * h + 22 * m) // 451) + 114
    easter = datetime.date(year, n // 31, n % 31 + 1)
    moving = [easter + datetime.timedelta(days=d) for d in (0, 1, 49, 60)]
    return {(1, 1), (1, 6), (5, 1), (5, 3), (8, 15), (11, 1), (11, 11), (12, 24), (12, 25), (12, 26), *((d.month, d.day) for d in moving)}


def climate(lat, lng):
    f = _file()
    i, j = int(np.abs(f['lat'] - lat).argmin()), int(np.abs(f['lon'] - lng).argmin())
    return {'year': int(f['year']), 'ghi': f['ghi'][:, i, j].astype(float), 'temp': f['t2m'][:, i, j] / 10.0, 'wind': f['wind50'][:, i, j] / 10.0,
            'price_eur': f['price'].astype(float), 'cell': [float(f['lat'][i]), float(f['lon'][j])]}


# --------------------------------------------------------------------------------------------- generation

def sun_position(lat, lng):
    """Cosine of the zenith angle, zenith and azimuth (from south, west positive) in the middle of each hour, UTC."""
    t = np.arange(HOURS) + 0.5
    g = 2 * np.pi * (t / 24.0) / 365.0
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    w = np.radians(15.0 * ((t % 24.0) + lng / 15.0 + eot / 60.0 - 12.0))
    phi = math.radians(lat)
    cosz = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(w)
    azimuth = np.arctan2(np.cos(dec) * np.sin(w), np.sin(phi) * np.cos(dec) * np.cos(w) - np.cos(phi) * np.sin(dec))
    return cosz, np.arccos(np.clip(cosz, -1, 1)), azimuth, g


def pv_yield(place, lat, lng, tilt=30.0, azimuth=0.0, losses=0.14, dc_ac=1.0):
    """AC output (MW) of 1 MWp: Erbs diffuse share, Hay-Davies sky, cell temperature by NOCT, inverter limit 1/dc_ac."""
    cosz, _, az, g = sun_position(lat, lng)
    ghi = place['ghi']
    up = cosz > 0.05
    extra = SOLAR * (1 + 0.033 * np.cos(g))
    kt = np.where(up, ghi / np.maximum(extra * cosz, 1.0), 0.0).clip(0, 1)
    share = np.where(kt <= 0.22, 1 - 0.09 * kt, np.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))
    diffuse = np.where(up, share * ghi, ghi)
    beam = np.where(up, (ghi - diffuse) / np.maximum(cosz, 0.05), 0.0)
    b, a = math.radians(tilt), math.radians(azimuth)
    cosi = np.maximum(cosz * math.cos(b) + np.sin(np.arccos(np.clip(cosz, -1, 1))) * math.sin(b) * np.cos(az - a), 0.0)
    clear = np.clip(beam / extra, 0, 1)
    ratio = np.where(up, cosi / np.maximum(cosz, 0.087), 0.0)
    plane = beam * cosi + diffuse * (clear * ratio + (1 - clear) * (1 + math.cos(b)) / 2) + 0.2 * ghi * (1 - math.cos(b)) / 2
    cell = place['temp'] + plane * (45.0 - 20.0) / 800.0
    out = plane / 1000.0 * (1 - 0.0035 * (cell - 25.0)) * (1 - losses)
    return out.clip(0, 1.0 / dc_ac)


def roof_yield(place, lat, lng):
    """Roofs of a commune: half to the south, the rest to the east and west."""
    return 0.5 * pv_yield(place, lat, lng, 35, 0) + 0.25 * pv_yield(place, lat, lng, 35, -90) + 0.25 * pv_yield(place, lat, lng, 35, 90)


def wind_yield(place, hub=120.0):
    """Output (MW) of 1 MW of modern low-wind turbines (300 W/m2), 12 % lost by wakes, icing and outages.

    MERRA-2 is too windy inland. With 0.85 of its speed new turbines in central Poland reach about 3000 full-load hours,
    as built ones do."""
    v = 0.85 * place['wind'] * (hub / 50.0) ** 0.2
    speeds = [0, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 11, 25, 25.5, 100]
    power = [0, 0, 0.01, 0.06, 0.15, 0.28, 0.46, 0.68, 0.87, 0.97, 1.0, 1.0, 0, 0]
    smooth = np.convolve(np.r_[v[-1], v, v[0]], [0.25, 0.5, 0.25], 'valid')
    return 0.88 * np.interp(smooth, speeds, power)


# --------------------------------------------------------------------------------------------- demand

def _shape(kind):
    month, day, hour = calendar()
    out = _file()['load_' + kind][month, day, hour].astype(float)
    if kind == 'home':                                      # BDEW: households use more in winter
        t = np.arange(HOURS) / 24.0
        out = out * (-3.92e-10 * t ** 4 + 3.20e-7 * t ** 3 - 7.02e-5 * t ** 2 + 2.10e-3 * t + 1.24)
    return out / out.sum()


def heat_pump_shape(place, kind='air', flow='mixed'):
    """(MW of electricity per GWh of heat a year, seasonal performance). Heating below 15 degrees after the mean of the day,
    a fifth of the heat for hot water; COP by Ruhnau et al. 2019 (Scientific Data 6:189) with their correction of 0.85."""
    t = place['temp']
    smooth = np.convolve(np.r_[t[-23:], t], np.full(24, 1 / 24), 'valid')
    _, _, hour = calendar()
    space = np.maximum(15.0 - (0.7 * smooth + 0.3 * t), 0) * np.where((hour >= 23) | (hour < 5), 0.8, 1.05)
    water = np.interp(hour, [0, 5, 7, 9, 12, 17, 20, 23], [0.3, 0.6, 2.0, 1.2, 0.9, 1.3, 1.8, 0.5])
    space, water = 0.8 * space / space.sum(), 0.2 * water / water.sum()
    source = t - 5.0 if kind == 'air' else np.full(HOURS, 5.0)
    floor, radiator = 30.0 - 0.5 * t, 40.0 - 1.0 * t
    sink = {'floor': floor, 'radiator': radiator}.get(flow, (floor + radiator) / 2)

    def cop(hot):
        d = np.maximum(hot - source, 15.0)
        a, b, c = (6.08, -0.09, 0.0005) if kind == 'air' else (10.29, -0.21, 0.0012)
        return np.maximum(0.85 * (a + b * d + c * d ** 2), 1.0)
    power = space / cop(sink) + water / cop(np.full(HOURS, 50.0))
    return 1000.0 * power, float((space.sum() + water.sum()) / power.sum())


def street_light_shape(lat, lng):
    dark = sun_position(lat, lng)[0] < -0.05
    return dark / dark.sum()


def car_shape():
    """Charging at home: most of it in the evening and at night."""
    _, day, hour = calendar()
    out = np.interp(hour, [0, 3, 6, 9, 14, 17, 20, 23], [1.4, 0.7, 0.3, 0.3, 0.5, 1.3, 2.0, 1.7]) * np.where(day == 2, 0.8, 1.0)
    return out / out.sum()


def loads(place, lat, lng, gwh, heat):
    """gwh: {home, business, industry, public, cars} in GWh a year; heat: {gwh, kind, flow}. MW for each hour."""
    out = {k: 1000.0 * gwh.get(k, 0.0) * _shape(k) for k in ('home', 'business', 'industry')}
    out['public'] = 1000.0 * gwh.get('public', 0.0) * (0.6 * _shape('business') + 0.4 * street_light_shape(lat, lng))
    out['cars'] = 1000.0 * gwh.get('cars', 0.0) * car_shape()
    shape, spf = heat_pump_shape(place, heat.get('kind', 'air'), heat.get('flow', 'mixed'))
    out['heat_pumps'] = heat.get('gwh', 0.0) * shape
    return out, spf


# --------------------------------------------------------------------------------------------- operation and sizes

class Infeasible(ValueError):
    """The targets cannot be met with the plant that may be built."""


def optimise(case, step=1):
    """Least-cost sizes and operation of the microgrid for one year.

    case: load          MW each hour, without heat pumps
          heat          MW of the heat pumps each hour
          heat_buffer_h hours of their mean load that may be shifted (buffer tank, heavy floors)
          fixed         MW each hour of the generation that exists
          sources       {name: {profile (MW per MW), cost (PLN per MW and year), running (PLN per MWh), min, max (MW)}}
          biogas        {cost, running, min, max, hours} runs when it is worth it, or None
          battery       {cost_mw, cost_mwh (PLN per MW, MWh and year), min_mw, max_mw, min_mwh, max_mwh, efficiency, wear (PLN per MWh discharged)}
          buy, sell     PLN per MWh each hour
          limit_mw      highest exchange with the grid, or None
          own_share     lowest share of the demand that is served without import, 0 to 1
          generation    generation of the year with the existing plants, MWh, or None; the sources are sized to give exactly this
          no_surplus    True: over the year the microgrid gives the grid at most what it takes
          trading       True: the battery may also buy from and sell to the grid. Otherwise it stores local generation only
                        and serves local demand only, as a microgrid that balances itself does
    step: hours per time step; 2 or 3 give nearly the same sizes several times faster.
    Returns sizes, the hourly series and the cost of the year.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    mean = lambda x: np.asarray(x, float)[:HOURS // step * step].reshape(-1, step).mean(1)
    load, heat, fixed, buy, sell = (mean(case[k]) for k in ('load', 'heat', 'fixed', 'buy', 'sell'))
    # Below zero the program would buy energy only to waste it, and would sell what it buys
    buy = np.maximum(buy, 1.0)
    sell = np.minimum(sell, buy - 1.0)
    n = len(load)
    names = list(case['sources'])
    profiles = {k: mean(case['sources'][k]['profile']) for k in names}
    battery, bio = case['battery'], case.get('biogas')
    shift = case.get('heat_buffer_h', 0) > 0 and heat.sum() > 0
    limit = case.get('limit_mw')
    demand = (load.sum() + heat.sum()) * step

    blocks = {}                                                     # name -> first column
    low, high, cost = [], [], []

    def block(name, size, c, lo=0.0, hi=np.inf):
        blocks[name] = sum(map(len, cost))
        cost.append(np.broadcast_to(np.asarray(c, float), size))
        low.append(np.broadcast_to(np.asarray(lo, float), size))
        high.append(np.broadcast_to(np.asarray(hi, float), size))

    for k in names:
        s = case['sources'][k]
        block(k, 1, s['cost'] + s.get('running', 0.0) * profiles[k].sum() * step, s.get('min', 0.0), s['max'])
    block('p', 1, battery['cost_mw'], battery.get('min_mw', 0.0), battery['max_mw'])
    block('e', 1, battery['cost_mwh'], battery.get('min_mwh', 0.0), battery['max_mwh'])
    if bio:
        block('bio', 1, bio['cost'], bio.get('min', 0.0), bio['max'])
        block('bio_t', n, bio['running'] * step)
    top = limit if limit is not None else np.inf
    block('imp', n, buy * step, 0, top)
    block('exp', n, -sell * step, 0, top)
    block('ch', n, 0.0)
    block('dis', n, battery.get('wear', 0.0) * step)
    block('soc', n, 0.0)
    if shift:
        block('hp', n, 0.0, 0, max(1.25 * heat.max(), 1e-6))
        block('hb', n, 0.0, 0, case['heat_buffer_h'] * heat.sum() / n)
    width = sum(map(len, cost))
    eye = sparse.identity(n, format='csr')
    back = sparse.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) - 1) % n)), (n, n))
    col = lambda v: sparse.csr_matrix(np.asarray(v, float).reshape(-1, 1))

    def rows(size, parts):
        """Matrix rows from {block: matrix}."""
        out, at = [], 0
        for name in sorted(parts, key=lambda k: blocks[k]):
            if blocks[name] > at:
                out.append(sparse.csr_matrix((size, blocks[name] - at)))
            out.append(parts[name])
            at = blocks[name] + parts[name].shape[1]
        if at < width:
            out.append(sparse.csr_matrix((size, width - at)))
        return sparse.hstack(out, format='csr')

    # demand + charging + export <= generation + discharging + import; what is left over is curtailed
    power = {**{k: col(-profiles[k]) for k in names}, 'imp': -eye, 'exp': eye, 'ch': eye, 'dis': -eye}
    if bio:
        power['bio_t'] = -eye
    if shift:
        power['hp'] = eye
    one_way = math.sqrt(battery['efficiency'])
    ub = [rows(n, power), rows(n, {'ch': eye, 'dis': eye, 'p': col(-np.ones(n))}), rows(n, {'soc': eye, 'e': col(-np.ones(n))})]
    b_ub = [fixed - load - (0 if shift else heat), np.zeros(n), np.zeros(n)]
    if bio:
        ub += [rows(n, {'bio_t': eye, 'bio': col(-np.ones(n))}), rows(1, {'bio_t': sparse.csr_matrix(np.full((1, n), step)), 'bio': col([-bio['hours']])})]
        b_ub += [np.zeros(n), np.zeros(1)]
    if not case.get('trading'):                                     # export + charging <= generation
        local = {**{k: col(-profiles[k]) for k in names}, 'exp': eye, 'ch': eye}
        if bio:
            local['bio_t'] = -eye
        ub.append(rows(n, local))
        b_ub.append(fixed)
    if case.get('own_share', 0) > 0:
        ub.append(rows(1, {'imp': sparse.csr_matrix(np.full((1, n), step))}))
        b_ub.append(np.array([(1 - case['own_share']) * demand]))
    if case.get('no_surplus'):
        whole = sparse.csr_matrix(np.full((1, n), step / 1000.0))
        ub.append(rows(1, {'imp': -whole, 'exp': whole}))
        b_ub.append(np.zeros(1))
    eq = [rows(n, {'soc': eye - back, 'ch': -one_way * step * eye, 'dis': step / one_way * eye})]
    b_eq = [np.zeros(n)]
    if shift:
        eq.append(rows(n, {'hb': eye - back, 'hp': -step * eye}))
        b_eq.append(-heat * step)
    if case.get('generation') is not None:
        parts = {k: col([profiles[k].sum() * step / 1000.0]) for k in names}
        if bio:
            parts['bio_t'] = sparse.csr_matrix(np.full((1, n), step / 1000.0))
        eq.append(rows(1, parts))
        b_eq.append(np.array([max(case['generation'] - fixed.sum() * step, 0.0) / 1000.0]))
    # money in thousands: numbers of similar size help the solver
    answer = linprog(np.concatenate(cost) / 1000.0, A_ub=sparse.vstack(ub, format='csr'), b_ub=np.concatenate(b_ub), A_eq=sparse.vstack(eq, format='csr'),
                     b_eq=np.concatenate(b_eq), bounds=np.column_stack([np.concatenate(low), np.concatenate(high)]), method=case.get('method', 'highs-ipm'))
    if answer.status == 2:
        raise Infeasible('The targets cannot be reached.')
    if answer.status != 0 or answer.x is None:
        raise RuntimeError(f'The optimisation ended without a result: {answer.message}')
    x = answer.x
    part = lambda name, size=n: x[blocks[name]:blocks[name] + size]
    series = {'import': part('imp'), 'export': part('exp'), 'charge': part('ch'), 'discharge': part('dis'), 'stored': part('soc'),
              'biogas': part('bio_t') if bio else np.zeros(n), 'heat': part('hp') if shift else heat, 'load': load, 'fixed': fixed}
    sizes = {k: float(part(k, 1)[0]) for k in names}
    for k in names:
        series[k] = sizes[k] * profiles[k]
    sizes.update(battery_mw=float(part('p', 1)[0]), battery_mwh=float(part('e', 1)[0]), biogas=float(part('bio', 1)[0]) if bio else 0.0)
    made = fixed + sum(series[k] for k in names) + series['biogas']
    series['curtailed'] = (made + series['discharge'] + series['import'] - load - series['heat'] - series['charge'] - series['export']).clip(0)
    return {'sizes': sizes, 'series': series, 'step': step, 'cost': 1000.0 * float(answer.fun)}


def without_plant(load, fixed):
    """Hourly series when nothing is built: the existing generation serves the load, the grid does the rest."""
    zero = np.zeros(len(load))
    net = load - fixed
    return {'import': net.clip(0), 'export': (-net).clip(0), 'charge': zero, 'discharge': zero, 'stored': zero, 'biogas': zero, 'heat': zero, 'load': load,
            'fixed': fixed, 'curtailed': zero}


def survival(demand, generation, stored, mw, mwh, efficiency, critical, longest=72):
    """Hours the microgrid lives without the grid, for an outage that starts in each hour of the year with the energy stored then.
    critical: share of the demand that must be served. The battery also has to deliver the power."""
    one_way = math.sqrt(efficiency)
    n = len(demand)
    energy, alive, hours = stored.copy(), np.ones(n, bool), np.zeros(n)
    at = np.arange(n)
    for k in range(longest):
        i = (at + k) % n
        need = critical * demand[i] - generation[i]
        charge = np.minimum(np.minimum((-need).clip(0), mw), (mwh - energy).clip(0) / one_way)
        draw = need.clip(0)
        energy = energy + charge * one_way - draw / one_way
        alive &= (draw <= mw + 1e-9) & (energy >= -1e-6)
        hours[alive] = k + 1
    return hours


def greedy(load, generation, mw, mwh, efficiency, limit_mw=None):
    """Self-consumption controller: a surplus charges the battery, a deficit discharges it, the grid does the rest."""
    one_way = math.sqrt(efficiency)
    stored = 0.5 * mwh
    n = len(load)
    imp, out, soc = np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(n):
        net = generation[t] - load[t]
        if net >= 0:
            c = min(net, mw, (mwh - stored) / one_way)
            stored += c * one_way
            out[t] = net - c if limit_mw is None else min(net - c, limit_mw)
        else:
            d = min(-net, mw, stored * one_way)
            stored -= d / one_way
            imp[t] = -net - d
        soc[t] = stored
    return {'import': imp, 'export': out, 'stored': soc}
