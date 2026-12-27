# -*- coding: utf-8 -*-
"""Design of a microgrid for a whole commune (gmina) in Poland that balances itself behind one connection point.

    microgrid_design_study(raw, progress, cancel_event) -> result dict, {'error': message} or None (cancelled)

1. clean()      checks the request and fills in defaults (the public data of the commune come from the browser)
2. _demand()    hourly demand of households, business, public services, cars and heat pumps
3. _case()      least-cost sizes of solar farms, roofs, battery, wind and biogas for the goal (microgrid_energy)
4. variants     the same for other goals, without heat pumps, and with less flexible heat pumps
5. network      busbar sections, feeders and cables; load flows of the critical hours (microgrid_network)
6. outages      how long the microgrid lives without the grid
7. economy      investment, price for the customer under three legal forms, cash flow (microgrid_economy)

The result holds the design, hourly examples, the variants, the prices, the checks and the network as an Electrisim payload,
from which the frontend makes the diagram.
"""
from __future__ import annotations

import math

import numpy as np

import microgrid_economy as eco
import microgrid_energy as en
import microgrid_network as grid
import parallel_sweep
from array_cables_electrisim import InputError, _flag, _list, _number

HOURS = en.HOURS
USABLE = 0.9                                        # of the name-plate energy of a battery
EFFICIENCY = 0.88                                   # battery, there and back, with converters and transformer
WEAR = 5.0                                          # PLN per MWh discharged: keeps the battery from cycling for nothing
DC_AC = 1.25                                        # MWp of panels per MW of inverters of a solar farm
MW_PER_HA = 1.0
LOSSES_PCT = 5.0                                    # medium- and low-voltage network and transformers
MAX_PEAK_MW = 150.0
WORKERS = 4                                         # processes for the variants, at most
GOALS = {'balance': 'Balanced over the year', 'cost': 'Lowest cost', 'own': 'Own supply', 'sizes': 'Your sizes'}
SOURCES = ('field', 'roof', 'wind', 'biogas')
STEPS = (
    ('demand', 'Hourly demand, sun and wind of the commune'),
    ('sizes', 'Sizes of solar farms, battery and other sources'),
    ('operation', 'Operation in every hour of the year'),
    ('variants', 'Other goals and heat pump variants'),
    ('network', 'Medium-voltage network and connection point'),
    ('load_flow', 'Load flows of the critical hours'),
    ('outage', 'Supply without the grid'),
    ('economy', 'Investment, price for the customers and cash flow')
)


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------------------------- request

def _part(raw, key):
    value = raw.get(key)
    return value if isinstance(value, dict) else {}


def _text(value, default='', limit=80):
    return ' '.join(str(value if value is not None else default).split())[:limit] or default


def _place(raw, what):
    lat, lng = _number(raw.get('lat'), f'{what}: latitude', 48.9, 55.0), _number(raw.get('lng'), f'{what}: longitude', 14.0, 24.3)
    return {'lat': lat, 'lng': lng}


def _unique(rows):
    """Names tell the elements apart: a second one of the same name gets a number."""
    seen = {}
    for r in rows:
        name = r['name']
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            r['name'] = f'{name} ({seen[name]})'
    return rows


def _table(raw, defaults, what):
    """Costs or tariff of the request over the defaults."""
    out = dict(defaults)
    for k, default in defaults.items():
        if raw.get(k) not in (None, ''):
            out[k] = _number(raw[k], f'{what} "{k}"', 0, 1e9)
    return out


def clean(raw):
    if not isinstance(raw, dict):
        raise InputError('The request is empty.')
    commune = _part(raw, 'commune')
    ctx = {'commune': {**_place(commune, 'Commune'), 'name': _text(commune.get('name'), 'Commune'), 'kind': commune.get('kind') if commune.get('kind') in ('rural', 'mixed', 'urban') else 'rural',
                       'residents': _number(commune.get('residents'), 'Number of residents', 1, 3e6)}}
    demand = _part(raw, 'demand')
    share = _number(demand.get('share_pct'), 'Share of the commune in the microgrid (%)', 1, 100, default=100) / 100
    ctx['share'] = share
    homes = _number(demand.get('homes'), 'Number of households', 0, 2e6) * share
    kwh = _number(demand.get('kwh_home'), 'Use of a household (kWh)', 100, 50000, default=2277)
    ctx['homes'], ctx['kwh_home'] = homes, kwh
    cars = _number(demand.get('cars'), 'Number of electric cars', 0, 1e6, default=0) * share
    ctx['gwh'] = {'home': homes * kwh / 1e6, 'cars': cars * _number(demand.get('kwh_car'), 'Use of an electric car (kWh)', 0, 20000, default=2500) / 1e6,
                  **{k: share * _number(demand.get(f'{k}_gwh'), f'Yearly use: {k} (GWh)', 0, 20000, default=0) for k in ('business', 'industry', 'public')}}
    series = demand.get('series')
    if series:
        if not isinstance(series, list) or len(series) != HOURS:
            raise InputError(f'The measured load needs {HOURS} hourly values; it has {len(series) if isinstance(series, list) else 0}.')
        ctx['measured'] = np.array([_number(v, 'Measured load (MW)', 0, 1e5) for v in series])
    heat = _part(raw, 'heat')
    houses = _number(heat.get('houses'), 'Number of single-family houses', 0, 1e6, default=0) * share
    pumps = houses * _number(heat.get('pct'), 'Houses that get a heat pump (%)', 0, 100, default=0) / 100
    ctx['heat'] = {'pumps': pumps, 'kwh': _number(heat.get('kwh_heat'), 'Heat of a house (kWh)', 1000, 100000, default=15000), 'kind': 'ground' if heat.get('kind') == 'ground' else 'air',
                   'flow': heat.get('flow') if heat.get('flow') in ('floor', 'radiator') else 'mixed', 'buffer_h': _number(heat.get('buffer_h'), 'Heat storage of a house (h)', 0, 12, default=3)}
    ctx['heat']['gwh'] = pumps * ctx['heat']['kwh'] / 1e6
    if not (sum(ctx['gwh'].values()) + ctx['heat']['gwh'] > 0.05 or series):
        raise InputError('The commune has no demand. Enter the households or the yearly use.')

    existing = _part(raw, 'existing')
    ctx['existing'] = {
        'roof': share * _number(existing.get('roof_mw'), 'Solar panels on roofs (MWp)', 0, 5000, default=0),
        'field': [{**_place(f, 'Solar farm'), 'name': _text(f.get('name'), 'Solar farm'), 'mw': _number(f.get('mw'), 'Solar farm (MWp)', 0, 2000)} for f in _list(existing.get('field'), 'solar farms', 400)],
        'other': [{**_place(f, 'Plant'), 'name': _text(f.get('name'), 'Plant'), 'mw': _number(f.get('mw'), 'Plant (MW)', 0, 2000), 'kind': f.get('kind') if f.get('kind') in ('wind', 'biogas', 'biomass', 'hydro') else 'biogas'}
                  for f in _list(existing.get('other'), 'plants', 200)]
    }
    places = [{**_place(p, 'Place'), 'name': _text(p.get('name'), 'Place'), 'home': _number(p.get('home'), 'Share of the residents', 0, 1e6, default=0), 'work': _number(p.get('work'), 'Share of the business', 0, 1e6, default=0),
               'house': _number(p.get('houses'), 'Houses', 0, 1e6, default=0)} for p in _list(raw.get('places'), 'places', 40)]
    if not places:
        places = [{**{k: ctx['commune'][k] for k in ('lat', 'lng', 'name')}, 'home': 1, 'work': 1, 'house': 1}]
    for k in ('home', 'work', 'house'):
        total = sum(p[k] for p in places)
        for p in places:
            p[k] = p[k] / total if total else 1 / len(places)
    ctx['places'] = _unique(places)
    ctx['sites'] = _unique([{**_place(s, 'Site'), 'name': _text(s.get('name'), f'Solar farm {i}'), 'ha': _number(s.get('ha'), 'Area of a site (ha)', 0.1, 2000)} for i, s in enumerate(_list(raw.get('sites'), 'sites', 60), 1)])
    pcc = _part(raw, 'pcc')
    if not pcc:
        raise InputError('Choose the connection point: a 110 kV substation.')
    ctx['pcc'] = {**_place(pcc, 'Connection point'), 'name': _text(pcc.get('name'), 'Connection point'), 'kv': _number(pcc.get('kv'), 'Voltage of the connection point (kV)', 60, 400, default=110),
                  'mv_kv': _number(pcc.get('mv_kv'), 'Medium voltage (kV)', 6, 40, default=15), 's_sc_mva': _number(pcc.get('s_sc_mva'), 'Short-circuit power (MVA)', 100, 50000, default=2500)}
    for s in ctx['sites'] + ctx['places']:
        if grid.km(ctx['pcc'], s) > 45:
            raise InputError(f"{s['name']} is {grid.km(ctx['pcc'], s):.0f} km from the connection point. Choose a substation closer to the commune.")

    options = _part(raw, 'options')
    land = sum(s['ha'] for s in ctx['sites']) * MW_PER_HA
    top = lambda key, what, most: _number(options.get(f'{key}_max'), what, 0, 5000, default=most) if _flag(options.get(key, key in ('field', 'roof'))) else 0.0
    ctx['max'] = {'field': min(top('field', 'Solar farms at most (MWp)', land), land), 'roof': top('roof', 'Panels on large roofs at most (MWp)', 0.0), 'wind': top('wind', 'Wind power at most (MW)', 20.0), 'biogas': top('biogas', 'Biogas at most (MW)', 2.0)}
    ctx['battery_max'] = _number(options.get('battery_max'), 'Battery at most (MWh)', 0, 20000, default=5000) if _flag(options.get('battery', True)) else 0.0
    goal = _part(raw, 'goal')
    mode = goal.get('mode') if goal.get('mode') in GOALS else 'balance'
    ctx['goal'] = {'mode': mode, 'own': _number(goal.get('own_pct'), 'Own supply (%)', 5, 99, default=70) / 100, 'trading': _flag(goal.get('trading')),
                   'limit': _number(goal.get('limit_mw'), 'Connection power (MW)', 0.1, 5000) if goal.get('limit_mw') not in (None, '') else None}
    if mode == 'sizes':
        given = _part(goal, 'sizes')
        ctx['goal']['sizes'] = {k: _number(given.get(k), f'Your sizes: {k}', 0, 20000, default=0) for k in (*SOURCES, 'battery_mw', 'battery_mwh')}
        if given and ctx['goal']['sizes']['field'] > land + 1e-6:
            raise InputError(f"The sites on the map have room for {land:.0f} MWp of solar farms. Add sites, or enter less than {ctx['goal']['sizes']['field']:.0f} MWp.")
        if (ctx['goal']['sizes']['battery_mw'] > 0) != (ctx['goal']['sizes']['battery_mwh'] > 0):
            raise InputError('A battery needs both its power (MW) and its energy (MWh).')
    ctx['costs'] = _table(_part(raw, 'costs'), eco.COSTS, 'Cost')
    ctx['economy'] = _table(_part(raw, 'economy'), eco.ECONOMY, 'Economy')
    ctx['economy']['years'] = int(min(max(ctx['economy']['years'], 5), 40))
    if ctx['economy']['grant_pct'] > 95 or ctx['economy']['discount_pct'] > 30:
        raise InputError('Grant up to 95 % and interest up to 30 % are possible.')
    ctx['tariff'] = _table(_part(raw, 'tariff'), eco.TARIFF, 'Tariff')
    if not 20 <= ctx['tariff']['boiler_pct'] <= 110 or ctx['tariff']['vat_pct'] > 50:
        raise InputError('The efficiency of the boiler must be between 20 and 110 %, VAT up to 50 %.')
    ctx['settlement'] = raw.get('settlement') if raw.get('settlement') in eco.SETTLEMENTS else 'cluster'
    ctx['critical'] = _number(_part(raw, 'outage').get('critical_pct'), 'Critical load (%)', 1, 100, default=30) / 100
    return ctx


# --------------------------------------------------------------------------------------------- the study

class Report:
    def __init__(self, progress, cancel_event):
        self.progress, self.cancel, self.now = progress, cancel_event, None
        progress('steps', [{'id': k, 'name': name} for k, name in STEPS])

    def start(self, step, text=''):
        if self.stopped():
            raise Cancelled()
        self.now = step
        self.progress('step', {'id': step, 'state': 'running', 'text': text})
        if text:
            self.progress('progress', text)

    def stopped(self):
        return self.cancel is not None and self.cancel.is_set()

    def solve(self, function, items):
        """[function(item, progress)], in processes of their own: the user can stop them in the middle."""
        out = parallel_sweep.run(function, items, lambda text: self.progress('progress', text), self.stopped, min(WORKERS, parallel_sweep.cpu_count()))
        if out is None:
            raise Cancelled()
        return out

    def done(self, text='', status=None):
        self.progress('step', {'id': self.now, 'state': 'done', 'text': text, **({'status': status} if status else {})})


def microgrid_design_study(raw, progress=None, cancel_event=None):
    try:
        return _study(raw, progress or (lambda kind, payload: None), cancel_event)
    except Cancelled:
        return None
    except (InputError, en.Infeasible) as exc:
        return {'error': str(exc)}


def _demand(ctx, place):
    """Hourly demand with the losses of the network, and the generation that exists."""
    lat, lng = ctx['commune']['lat'], ctx['commune']['lng']
    parts, spf = en.loads(place, lat, lng, ctx['gwh'], ctx['heat'])
    if 'measured' in ctx:                                       # the measured curve replaces all but cars and heat pumps
        whole = parts['home'] + parts['business'] + parts['industry'] + parts['public']
        ratio = ctx['measured'] / np.maximum(whole, 1e-9) if whole.sum() else None
        for k in ('home', 'business', 'industry', 'public'):
            parts[k] = parts[k] * ratio if ratio is not None else (ctx['measured'] if k == 'business' else parts[k])
    factor = 1 + LOSSES_PCT / 100
    parts = {k: v * factor for k, v in parts.items()}
    e = ctx['existing']
    panels = en.pv_yield(place, lat, lng, dc_ac=DC_AC)
    made = {'roof': e['roof'] * en.roof_yield(place, lat, lng), 'field': sum(f['mw'] for f in e['field']) * panels}
    for kind, profile in (('wind', en.wind_yield(place)), ('biogas', np.full(HOURS, 0.85)), ('biomass', np.full(HOURS, 0.6)), ('hydro', np.full(HOURS, 0.45))):
        made[kind] = sum(f['mw'] for f in e['other'] if f['kind'] == kind) * profile
    return parts, spf, sum(made.values()), {k: float(v.sum()) for k, v in made.items()}


class Case:
    """The commune with its demand and prices; solve() finds sizes and operation for a goal."""

    def __init__(self, ctx, place, parts, fixed):
        self.ctx, self.parts, self.fixed = ctx, parts, fixed
        e, c = ctx['economy'], ctx['costs']
        lat, lng = ctx['commune']['lat'], ctx['commune']['lng']
        self.price = place['price_eur'] / place['price_eur'].mean() * e['price_mwh']
        self.load = sum(v for k, v in parts.items() if k != 'heat_pumps')
        self.profiles = {'field': en.pv_yield(place, lat, lng, dc_ac=DC_AC), 'roof': en.roof_yield(place, lat, lng), 'wind': en.wind_yield(place)}
        # cables, control and design come on top of the plants: they belong to the price the sizes are found with
        works = lambda capex: capex * (1 + c['design_pct'] / 100) + 0.12e6
        self.cost = {k: eco.yearly(k, works(c[f'{k}_capex']), c[f'{k}_opex'], e) for k in SOURCES}
        self.battery_cost = [eco.yearly('battery', c[f'battery_{u}_capex'] * (1 + c['design_pct'] / 100), c[f'battery_{u}_capex'] * c['battery_opex_pct'] / 100, e) for u in ('mw', 'mwh')]
        peak = float((self.load + parts['heat_pumps']).max())
        self.limit = ctx['goal']['limit'] or math.ceil(peak * 1.05 * 2) / 2
        self.surplus_now = fixed.sum() >= (self.load + parts['heat_pumps']).sum()

    def solve(self, mode, own=0.0, step=3, sizes=None, pumps=True, buffer=True):
        ctx, c = self.ctx, self.ctx['costs']
        heat = self.parts['heat_pumps'] if pumps else np.zeros(HOURS)
        top = dict(ctx['max'])
        if sizes is None and mode == 'balance' and self.surplus_now:
            top = {k: 0.0 for k in top}                         # it already gives more than it takes: only the battery is sized
        bound = (lambda k: (sizes[k], sizes[k])) if sizes else (lambda k: (0.0, top[k]))
        mw, mwh = (sizes['battery_mw'], sizes['battery_mwh'] * USABLE) if sizes else (None, None)
        case = {
            'load': self.load, 'heat': heat, 'fixed': self.fixed, 'heat_buffer_h': ctx['heat']['buffer_h'] if buffer else 0,
            'sources': {k: {'profile': self.profiles[k], 'cost': self.cost[k], 'min': bound(k)[0], 'max': bound(k)[1]} for k in ('field', 'roof', 'wind')},
            'biogas': {'cost': self.cost['biogas'], 'running': c['biogas_running'], 'min': bound('biogas')[0], 'max': bound('biogas')[1], 'hours': 8000} if bound('biogas')[1] > 0 else None,
            'battery': {'cost_mw': self.battery_cost[0], 'cost_mwh': self.battery_cost[1] / USABLE, 'efficiency': EFFICIENCY, 'wear': WEAR,
                        'min_mw': mw or 0.0, 'max_mw': ctx['battery_max'] if mw is None else mw, 'min_mwh': mwh or 0.0, 'max_mwh': ctx['battery_max'] * USABLE if mwh is None else mwh},
            'buy': self.price + ctx['economy']['margin_mwh'], 'sell': self.price * (1 - ctx['economy']['sell_discount_pct'] / 100), 'limit_mw': self.limit,
            'own_share': own if mode == 'own' else 0.0, 'trading': ctx['goal']['trading'],
            'generation': float((self.load + heat).sum()) if mode == 'balance' and not sizes and not self.surplus_now else None,
            'no_surplus': mode == 'own' and not sizes
        }
        try:
            r = en.optimise(case, step)
        except en.Infeasible:
            raise en.Infeasible(self._why(mode, own)) from None
        s = r['sizes'] = {k: max(v, 0.0) + 0.0 for k, v in r['sizes'].items()}
        s['battery_mwh'] /= USABLE
        return r

    def _why(self, mode, own):
        land = f"{self.ctx['max']['field']:.0f} MWp of solar farms and {self.ctx['max']['roof']:.0f} MWp on roofs"
        if mode == 'own':
            return f'{100 * own:.0f} % of own supply cannot be reached with at most {land}. Add sites, wind or biogas, or ask for less.'
        if mode == 'balance':
            return f'The commune cannot generate as much as it uses over the year with at most {land} and a connection of {self.limit:g} MW. Add sites on the map, allow more on roofs, wind or biogas, enter more connection power, or choose another goal.'
        return f'The connection of {self.limit:g} MW is too small for the demand of the commune. Enter more, or leave the field empty.'


def _solved(say, case, *args, **kw):
    """case.solve() that can be stopped. A process passes on the words of an error but not its kind."""
    def one(_, tell):
        try:
            return case.solve(*args, **kw)
        except en.Infeasible as exc:
            return str(exc)
    out, = say.solve(one, [0])
    if isinstance(out, str):
        raise en.Infeasible(out)
    return out


def _round(value, coarse):
    step = coarse if value >= 20 * coarse else coarse / 5
    return round(math.ceil(value / step - 0.02) * step, 3) if value > 0.05 else 0.0


def _rounded(sizes, top):
    out = {k: min(_round(sizes[k], 0.5), max(top[k], 0)) if k != 'biogas' else round(sizes[k], 2) + 0.0 for k in SOURCES}
    out['battery_mw'], out['battery_mwh'] = _round(sizes['battery_mw'], 0.5), _round(sizes['battery_mwh'], 1.0)
    if min(out['battery_mw'], out['battery_mwh']) < 0.05:
        out['battery_mw'] = out['battery_mwh'] = 0.0
    return out


def _use_sites(ctx, mwp):
    """The solar farms: the sites closest to the connection point first."""
    left, out = mwp, []
    for s in sorted(ctx['sites'], key=lambda s: grid.km(ctx['pcc'], s)):
        if left <= 0.05:
            break
        room = s['ha'] * MW_PER_HA
        take = min(room, left)
        if left - take < 0.1 * room:
            take = min(room, left)
        out.append({**s, 'mwp': round(take, 3)})
        left -= take
    return out


def _network(ctx, case, sizes, series):
    """Places with their peak and roofs, the sites in use, and the plan of the network."""
    parts, e = case.parts, ctx['existing']
    own = {k: v for k, v in parts.items()}
    if not series['heat'].any():
        own['heat_pumps'] = np.zeros(HOURS)
    extra_at = {p['name']: 0.0 for p in ctx['places']}
    for f in e['field'] + e['other']:
        extra_at[min(ctx['places'], key=lambda p: grid.km(p, f))['name']] += f['mw']
    total = e['roof'] + sizes['roof'] + sum(extra_at.values())
    places = []
    for p in ctx['places']:
        mw = e['roof'] * p['house'] + sizes['roof'] * p['work'] + extra_at[p['name']]
        places.append({**p, 'peak': max(float(grid.place_load(p, own, slice(None)).max()), 0.02), 'roof_mw': mw, 'roof_share': mw / total if total else 0.0})
    used = _use_sites(ctx, sizes['field'])
    free = [s for s in sorted(ctx['sites'], key=lambda s: grid.km(ctx['pcc'], s)) if s['name'] not in {u['name'] for u in used}]
    extra = []
    for kind, name, most in (('wind', 'Wind turbines', 15.0), ('biogas', 'Biogas plant', 5.0)):
        n = math.ceil(sizes[kind] / most) if sizes[kind] > 0 else 0
        for i in range(n):
            at = free.pop() if free else ctx['commune']
            extra.append({'name': name + (f' {i + 1}' if n > 1 else ''), 'lat': at['lat'], 'lng': at['lng'], 'mw': sizes[kind] / n, 'kind': kind, 'share': 1 / n})
    return grid.lay_out(ctx['pcc'], places, used, sizes, DC_AC, series, extra), used


def _energy_facts(series, step):
    total = lambda k: float(series[k].sum()) * step / 1000
    demand = total('load') + total('heat')
    made = total('fixed') + total('field') + total('roof') + total('wind') + total('biogas')
    return {'demand_gwh': demand, 'import_gwh': total('import'), 'export_gwh': total('export'), 'curtailed_gwh': total('curtailed'), 'generation_gwh': made,
            'own_supply_pct': 100 * (1 - total('import') / demand) if demand else 0.0, 'own_use_pct': 100 * (1 - (total('export') + total('curtailed')) / made) if made else 0.0,
            'balance_pct': 100 * (made - total('curtailed')) / demand if demand else 0.0, 'import_max_mw': float(series['import'].max()), 'export_max_mw': float(series['export'].max()),
            'discharged_gwh': total('discharge'),
            'hours_alone_pct': 100 * float(np.mean(series['import'] < 0.01))}


def _economics(ctx, case, sizes, series, step, plan):
    """Investment and prices under the three legal forms."""
    delivered = (float(series['load'].sum()) + float(series['heat'].sum())) * step / (1 + LOSSES_PCT / 100)
    flows = eco.energy_flows(series, step, case.price, ctx['economy'], delivered)
    out = {}
    for form in eco.SETTLEMENTS:
        items = eco.plant(sizes, plan['quantities'], ctx['costs'], ctx['economy'], form)
        parts, bought = eco.price_of_energy(items, flows, ctx['costs'], ctx['economy'], form)
        price = eco.customer_price(sum(parts.values()), bought, flows, ctx['tariff'], form, exempt=eco.hours_half_covered(series) >= 0.999)
        out[form] = {'items': items, 'parts': parts, 'price': price, 'bill': eco.bill(ctx['kwh_home'], price, ctx['tariff']), 'capex': sum(i['capex'] for i in items)}
    return flows, out


def _variants(ctx, case, chosen):
    """The same commune with other goals; coarser time steps, good enough to compare."""
    goals = [('cost', 0.0, {}, 'Lowest cost'), ('balance', 0.0, {}, 'Balanced over the year')] + [('own', x / 100, {}, f'{x} % own supply') for x in (50, 60, 70, 80, 90)]
    if ctx['heat']['pumps'] > 0:
        mode, own = (chosen, ctx['goal']['own']) if chosen != 'sizes' else ('balance', 0.0)
        name = GOALS[mode].lower() if mode != 'own' else f'{100 * own:.0f} % own supply'
        goals += [(mode, own, {'pumps': False}, f'No new heat pumps, {name}'), (mode, own, {'buffer': False}, f'Heat pumps without heat storage, {name}')]
    return [(name, mode, own, kw) for mode, own, kw, name in goals]


def _variant(ctx, case, name, mode, own, kw):
    try:
        v = case.solve(mode, own, step=3, **kw)
    except en.Infeasible:
        return {'name': name, 'possible': False}
    plan, _ = _network(ctx, case, _rounded(v['sizes'], ctx['max']), v['series'])
    _, money = _economics(ctx, case, v['sizes'], v['series'], v['step'], plan)
    return {'name': name, 'possible': True, 'sizes': v['sizes'], 'energy': _energy_facts(v['series'], v['step']), 'capex': {k: m['capex'] for k, m in money.items()},
            'per_kwh': {k: m['bill']['per_kwh'] for k, m in money.items()}, 'per_mwh': {k: sum(m['parts'].values()) for k, m in money.items()}}


def _study(raw, progress, cancel_event):
    ctx = clean(raw)
    say = Report(progress, cancel_event)
    say.start('demand', f"Demand and weather of {ctx['commune']['name']}")
    lat, lng = ctx['commune']['lat'], ctx['commune']['lng']
    place = en.climate(lat, lng)
    parts, spf, fixed, made_now = _demand(ctx, place)
    case = Case(ctx, place, parts, fixed)
    peak = float((case.load + parts['heat_pumps']).max())
    if peak > MAX_PEAK_MW:
        raise InputError(f'The demand reaches {peak:.0f} MW. One connection point serves up to {MAX_PEAK_MW:.0f} MW: lower the "Share of the commune in the microgrid" to {max(1, math.floor(100 * ctx["share"] * MAX_PEAK_MW / peak))} % or less.')
    total = float((case.load + parts['heat_pumps']).sum()) / 1000
    say.done(f'{total:.0f} GWh a year, at most {peak:.1f} MW; existing generation {fixed.sum() / 1000:.0f} GWh')

    goal = ctx['goal']
    say.start('sizes', f'{GOALS[goal["mode"]]}: looking for the lowest cost')
    if goal['mode'] == 'sizes':
        sizes = dict(goal['sizes'])
    else:
        sizes = _rounded(_solved(say, case, goal['mode'], goal['own'], step=2)['sizes'], ctx['max'])
    say.done(f"{sizes['field']:g} MWp solar farms, {sizes['roof']:g} MWp on roofs, battery {sizes['battery_mw']:g} MW / {sizes['battery_mwh']:g} MWh")

    say.start('operation', 'Optimising 8760 hours')
    try:
        r = _solved(say, case, goal['mode'], max(goal['own'] - 0.005, 0), step=1, sizes=sizes)
    except en.Infeasible:
        if goal['mode'] != 'own':
            raise
        r = _solved(say, case, 'sizes', step=1, sizes=sizes)
    series = r['series']
    energy = _energy_facts(series, 1)
    generation = series['fixed'] + series['field'] + series['roof'] + series['wind'] + series['biogas']
    simple = en.greedy(series['load'] + parts['heat_pumps'], generation, sizes['battery_mw'], sizes['battery_mwh'] * USABLE, EFFICIENCY, case.limit)
    energy['simple_control_pct'] = 100 * (1 - float(simple['import'].sum()) / float((series['load'] + parts['heat_pumps']).sum()))
    say.done(f"{energy['own_supply_pct']:.0f} % own supply, {energy['import_gwh']:.0f} GWh from and {energy['export_gwh']:.0f} GWh to the grid")

    say.start('variants', 'Comparing goals')
    def compare(item, tell):
        tell(item[0])
        return _variant(ctx, case, *item)
    variants = say.solve(compare, _variants(ctx, case, goal['mode']))
    say.done(f'{sum(v["possible"] for v in variants)} of {len(variants)} are possible')

    say.start('network', 'Feeders, busbar sections and transformers')
    plan, used = _network(ctx, case, sizes, series)
    n = len(plan['sections'])
    say.done(f"{n} transformers of {plan['trafo_mva']:g} MVA, {len(used)} solar farms, {sum(len(s['feeders']) for s in plan['sections'])} feeders")

    say.start('load_flow', 'Load flows')
    cases, ik = grid.check(plan, parts, series)
    problems = _network_problems(cases)
    say.done('voltages and loadings within the limits' if not problems else problems[0], 'review' if problems else 'pass')

    say.start('outage', 'Outages that start in every hour of the year')
    outage = _outage(ctx, series, generation, sizes)
    say.done(f"{outage['curve'][2][1]:.0f} % of the outages of {outage['curve'][2][0]} h are bridged for {100 * ctx['critical']:.0f} % of the load")

    say.start('economy', 'Costs and prices')
    flows, money = _economics(ctx, case, sizes, series, 1, plan)
    result = _result(ctx, case, place, parts, spf, made_now, sizes, r, energy, variants, plan, used, cases, ik, problems, outage, flows, money)
    best = result['prices'][ctx['settlement']]['bill']
    say.done(f"{result['summary']['capex'] / 1e6:.0f} million PLN, {best['per_kwh']:.2f} PLN/kWh for a household")
    return result


def _network_problems(cases):
    out = []
    for c in cases:
        r = c['result']
        if r['u_min'] < grid.VM_LOW:
            out.append(f"{c['name']}: {r['u_min']:.3f} pu at {r['u_min_at']}, below {grid.VM_LOW:g} pu.")
        if r['u_max'] > grid.VM_HIGH:
            out.append(f"{c['name']}: {r['u_max']:.3f} pu at {r['u_max_at']}, above {grid.VM_HIGH:g} pu.")
        for key, what in (('cable', 'Cable'), ('trafo', 'Transformer')):
            limit = 120 if key == 'trafo' and c['key'] in ('outage', 'backup') else 100
            if r[f'{key}_pct'] > limit:
                out.append(f"{c['name']}: {r[f'{key}_at']} is loaded with {r[f'{key}_pct']:.0f} %.")
    return out


def _outage(ctx, series, generation, sizes):
    demand = series['load'] + series['heat']
    out = {'critical_pct': 100 * ctx['critical']}
    steps = (1, 2, 4, 8, 12, 24, 48, 72)
    for key, share in (('curve', ctx['critical']), ('full', 1.0)):
        hours = en.survival(demand, generation, series['stored'], sizes['battery_mw'], sizes['battery_mwh'] * USABLE, EFFICIENCY, share)
        out[key] = [[k, 100 * float(np.mean(hours >= k))] for k in steps]
        out[f'{key}_median_h'] = float(np.median(hours))
    return out


def _r(value, digits=4):
    """Plain numbers for JSON."""
    if isinstance(value, dict):
        return {k: _r(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_r(v, digits) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _weeks(series, generation):
    """Three weeks of the year, hour by hour: the sunniest, the one with the highest import, and one of the middle."""
    n = HOURS // 168
    sums = lambda x: x[:n * 168].reshape(n, 168).sum(1)
    sun, imports = sums(generation), sums(series['import'])
    middle = int(np.argsort(imports)[n // 2])
    keys = ('load', 'heat', 'fixed', 'field', 'roof', 'wind', 'biogas', 'charge', 'discharge', 'import', 'export', 'curtailed', 'stored')
    return [{'name': name, 'week': w, 'series': {k: np.round(series[k][w * 168:(w + 1) * 168], 2).tolist() for k in keys}}
            for name, w in (('Sunniest week', int(np.argmax(sun))), ('Average week', middle), ('Week with the highest import', int(np.argmax(imports))))]


def _result(ctx, case, place, parts, spf, made_now, sizes, r, energy, variants, plan, used, cases, ik, problems, outage, flows, money):
    series, e, t = r['series'], ctx['economy'], ctx['tariff']
    form = ctx['settlement']
    month = en.calendar()[0]
    monthly = {k: [float(series[k][month == m].sum()) / 1000 for m in range(12)] for k in ('load', 'heat', 'fixed', 'field', 'roof', 'wind', 'biogas', 'import', 'export', 'curtailed', 'discharge', 'charge')}
    now = en.without_plant(case.load, case.fixed)
    later = en.without_plant(case.load + parts['heat_pumps'], case.fixed)
    flow_later = eco.energy_flows(later, 1, case.price, e, flows['delivered'])
    items = money[form]['items']
    cash = eco.cash_flow(items, flows, flow_later, ctx['costs'], e)
    generation = series['fixed'] + series['field'] + series['roof'] + series['wind'] + series['biogas']
    existing_mw = ctx['existing']['roof'] + sum(f['mw'] for f in ctx['existing']['field'] + ctx['existing']['other'])
    law = eco.legal(sizes, existing_mw, flows, series, ctx['commune']['kind'])
    kwh, pump = ctx['kwh_home'], ctx['heat']['kwh'] / spf
    today = eco.today_price(t)
    homes = []
    for name, use in (('Household', kwh), ('House with a heat pump', kwh + pump)):
        homes.append({'name': name, 'kwh': use, 'today': eco.bill(use, today, t), **{k: eco.bill(use, money[k]['price'], t) for k in eco.SETTLEMENTS}})
    business = {'name': 'Small business, without VAT', 'kwh': t['business_kwh'], 'today': eco.business_bill(e['price_mwh'] + t['business_margin_mwh'], 'today', today, t),
                **{k: eco.business_bill(sum(m['parts'].values()), k, m['price'], t) for k, m in money.items()}}
    gas = ctx['heat']['kwh'] / (t['boiler_pct'] / 100) * t['gas_kwh']
    duration = lambda x: np.sort(x)[::-1][np.linspace(0, HOURS - 1, 120).astype(int)]
    co2 = eco.GRID_CO2 * (flow_later['import'] - flows['import'])
    co2_gas = ctx['heat']['gwh'] * 1000 / (t['boiler_pct'] / 100) * eco.GAS_CO2
    hours = {k: float(case.profiles[k].sum()) for k in case.profiles}
    picture = cases[0]
    elements = grid.payload(plan, picture['state'], picture['result']['taps'])
    result = {
        'commune': ctx['commune'], 'goal': {**{k: v for k, v in ctx['goal'].items() if k != 'sizes'}, 'limit': case.limit, 'name': GOALS[ctx['goal']['mode']]}, 'settlement': form,
        'settlements': eco.SETTLEMENTS, 'sizes': sizes, 'energy': energy, 'limits': ctx['max'],
        'summary': {
            'status': 'review' if problems else 'pass', 'capex': money[form]['capex'], 'per_kwh': money[form]['bill']['per_kwh'], 'today_per_kwh': homes[0]['today']['per_kwh'],
            'peak_mw': float((series['load'] + series['heat']).max()), 'co2_t': co2 + co2_gas, 'heat_pump_capex': ctx['heat']['pumps'] * ctx['costs']['heat_pump'], 'existing_mw': existing_mw
        },
        'demand': {**{k: float(v.sum()) / 1000 for k, v in parts.items()}, 'losses_pct': LOSSES_PCT},
        'existing': {**made_now, 'mw': existing_mw},
        'today': {'import_gwh': float(now['import'].sum()) / 1000, 'export_gwh': float(now['export'].sum()) / 1000, 'import_max_mw': float(now['import'].max())},
        'heat': {**ctx['heat'], 'spf': spf, 'electricity_gwh': float(parts['heat_pumps'].sum()) / 1000, 'gas_bill': gas, 'capex_house': ctx['costs']['heat_pump'],
                 'bill': {k: homes[1][k]['total'] - homes[0][k]['total'] for k in ('today', *eco.SETTLEMENTS)}, 'co2_t': co2_gas - eco.GRID_CO2 * float(parts['heat_pumps'].sum()) * (1 - energy['own_supply_pct'] / 100)},
        'monthly': monthly, 'weeks': _weeks(series, generation), 'duration': {'before': duration(later['import'] - later['export']), 'after': duration(series['import'] - series['export'])},
        'variants': variants,
        'prices': {k: {'name': eco.SETTLEMENTS[k], 'parts': m['parts'], 'energy_mwh': sum(m['parts'].values()), 'capex': m['capex'], 'bill': m['bill'], 'price': m['price'], 'legal': law[k]} for k, m in money.items()},
        'today_price': homes[0]['today'], 'homes': homes, 'business': business, 'investment': [{k: i[k] for k in ('key', 'name', 'capex', 'opex', 'yearly', 'life')} for i in items], 'cash': cash,
        'lcoe': [{'name': name, 'hours': hours.get(k, 8000.0), 'mwh': eco.levelised(k, ctx['costs'], e, hours.get(k, 8000.0))} for k, name in
                 (('field', 'Solar farm'), ('roof', 'Solar on large roofs'), ('wind', 'Wind turbines'), ('biogas', 'Biogas'))],
        'grid_price': {'mean': float(case.price.mean()), 'year': place['year'], 'solar': float((case.price * case.profiles['field']).sum() / case.profiles['field'].sum())},
        'plan': _plan(plan, used), 'checks': {'cases': [{k: c[k] for k in ('key', 'name', 'hour', 'result')} for c in cases], 'problems': problems, 'ik_ka': ik}, 'outage': outage,
        'notes': _notes(ctx, case, sizes, energy, homes, form, law[form]), 'assumptions': _assumptions(ctx, place, spf, hours)
    }
    result = _r(result)
    result['network'] = {'frequency': 50, 'elements': elements.dict(), 'hints': elements.hints, 'case': picture['name']}
    return result


def _plan(plan, used):
    pcc = plan['pcc']
    lines, at = [], lambda p: [round(p['lat'], 5), round(p['lng'], 5)]
    for i, s in enumerate(plan['sections'], 1):
        for f in s['feeders']:
            last = pcc
            for leg in f['legs']:
                lines.append({'kind': 'feeder', 'section': i, 'name': leg['to']['name'], 'coords': [at(last), at(leg['to'])], 'km': leg['km'], 'mm2': leg['mm2'], 'n': leg['n'], 'mw': leg['mw']})
                last = leg['to']
        for p in s['solar'] + s['extra']:
            lines.append({'kind': 'plant', 'section': i, 'name': p['name'], 'coords': [at(pcc), at(p)], 'km': p['km'], 'mm2': p['mm2'], 'n': p['n'], 'mw': p['mw']})
    return {'pcc': pcc, 'kv': plan['kv'], 'sections': len(plan['sections']), 'trafo_mva': plan['trafo_mva'], 'lines': lines, 'sites': used,
            'plants': [{k: x[k] for k in ('name', 'lat', 'lng', 'mw', 'kind')} for s in plan['sections'] for x in s['extra']],
            'cable_km': {k: sum(x['km'] * x['n'] for x in lines if x['kind'] == k) for k in ('feeder', 'plant')}}


def _notes(ctx, case, sizes, energy, homes, form, law):
    out = []
    if case.surplus_now and ctx['goal']['mode'] == 'balance':
        out.append('The generation that exists already gives more than the commune uses over the year. Only a battery was looked for.')
    if sizes['field'] >= ctx['max']['field'] - 0.6 and sizes['field'] > 0 and ctx['goal']['mode'] != 'sizes':
        out.append('All sites on the map are used. More sites may give a cheaper design.')
    if energy['curtailed_gwh'] > 0.05 * energy['generation_gwh']:
        out.append(f"{energy['curtailed_gwh']:.0f} GWh a year cannot be used, stored or sold and are curtailed. A higher connection power or more demand at noon would use them.")
    if not sizes['wind'] and not sizes['biogas'] and energy['own_supply_pct'] < 85:
        out.append('Sun alone cannot carry the winter. Wind or biogas raise the own supply at much lower storage; allow them under "What may be built".')
    if form != 'own' and not all(c['ok'] for c in law):
        out.append(f"{eco.SETTLEMENTS[form]}: " + '; '.join(f"{c['text'][0].lower()}{c['text'][1:]} ({c['value']})" for c in law if not c['ok']) + '. These conditions are not met as the design stands.')
    if homes[0][form]['total'] > homes[0]['today']['total']:
        out.append('With this legal form and these prices a household pays more than today. The "Price" tab shows what the difference comes from.')
    if ctx['heat']['pumps'] > 0 and energy['own_supply_pct'] < 90:
        out.append('Heat pumps need most of their electricity when the sun gives least: they raise the import in winter.')
    return out


def _assumptions(ctx, place, spf, hours):
    e = ctx['economy']
    return [
        f"Weather and hourly market prices of {place['year']} (NASA POWER, Ember) for the grid cell at {place['cell'][0]:g}° N, {place['cell'][1]:g}° E. The prices are scaled to a mean of {e['price_mwh']:g} PLN/MWh.",
        f"Solar farms: {hours['field']:.0f} kWh per kWp and year (30° south, {DC_AC:g} kWp of panels per kW of inverter); roofs {hours['roof']:.0f} kWh per kWp. Wind: {hours['wind']:.0f} full-load hours.",
        f'Battery: {100 * EFFICIENCY:.0f} % efficiency there and back, {100 * USABLE:.0f} % of the energy usable. ' + ('It may trade with the grid.' if ctx['goal']['trading'] else 'It stores local generation only and serves the commune only.'),
        'The operation is optimised for the lowest cost with the whole year known in advance. Real control with forecasts costs a little more.',
        f"Heat pumps: seasonal performance {spf:.1f} from the air temperature of each hour (Ruhnau et al. 2019), {ctx['heat']['buffer_h']:g} h of heat storage in the house.",
        'Load curves: German standard profiles (BDEW) with Polish holidays. Measured hourly values of the operator give a better design.',
        f'Losses of the medium- and low-voltage network: {LOSSES_PCT:g} %.',
        f"Investment is spread over the life of the equipment with {e['discount_pct']:g} % interest at constant prices; grant {e['grant_pct']:g} %.",
        'Cable lengths are straight lines with 30 % added. The low-voltage network and the 15/0.4 kV substations are not modelled.',
        'With a cluster or cooperatives the substation and the cables to the places stay with the present operator. A connection fee it may ask for is not included.',
        'The heat pumps are paid by the owners of the houses and are not part of the investment of the microgrid.',
        'Legal conditions as reported in December 2026. They change: have them checked before a decision.'
    ]
