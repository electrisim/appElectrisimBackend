# -*- coding: utf-8 -*-
"""Microgrid design (microgrid_design_electrisim.py): input checks, weather and demand, the optimiser, prices, the network and a complete design.

Run: python samples/test_microgrid_design.py [part ...]     parts: input climate optimise economy network study variants server
Without arguments: all of them, about one minute. The fixture is the request the window makes for the commune Lesznowola.
"""
import copy
import json
import math
import os
import sys
import threading
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import numpy as np  # noqa: E402
import microgrid_design_electrisim as mg  # noqa: E402
import microgrid_economy as eco  # noqa: E402
import microgrid_energy as en  # noqa: E402
import microgrid_network as grid  # noqa: E402

LAT, LNG = 52.0711, 20.9128
FAILED = []


def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + (f'   {detail}' if detail != '' else ''), flush=True)
    if not ok:
        FAILED.append(name)


def near(name, value, wanted, tolerance):
    check(name, abs(value - wanted) <= tolerance, f'{value:.4g}, expected {wanted:g} +- {tolerance:g}')


def request(**changes):
    with open(os.path.join(HERE, 'fixtures', 'microgrid_lesznowola.json'), encoding='utf-8') as f:
        raw = json.load(f)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def small(**changes):
    """Three places, two sites: a design of a few seconds."""
    raw = request()
    raw['places'], raw['sites'] = raw['places'][:3], raw['sites'][:2]
    raw['demand'].update(homes=2000, business_gwh=4, industry_gwh=2, public_gwh=0.5, cars=0)
    raw['heat'].update(houses=1500, pct=10)
    raw['existing'] = {'roof_mw': 1.0, 'field': [], 'other': []}
    for key, value in changes.items():
        if isinstance(value, dict):
            raw[key].update(value)
        else:
            raw[key] = value
    return raw


def refuses(name, raw, words):
    out = mg.microgrid_design_study(raw)
    check(f'refused: {name}', words.lower() in str((out or {}).get('error', 'accepted')).lower(), (out or {}).get('error', 'accepted'))


def part_input():
    ctx = mg.clean(request())
    check('defaults', ctx['goal']['mode'] == 'balance' and ctx['costs']['field_capex'] == 2.5e6 and ctx['tariff']['vat_pct'] == 23)
    check('shares of the places add up', all(abs(sum(p[k] for p in ctx['places']) - 1) < 1e-9 for k in ('home', 'work', 'house')))
    half = mg.clean(request(demand={'share_pct': 50}))
    check('half of the commune halves customers, houses and panels', math.isclose(half['homes'], ctx['homes'] / 2) and math.isclose(half['existing']['roof'], ctx['existing']['roof'] / 2) and math.isclose(half['heat']['pumps'], ctx['heat']['pumps'] / 2))
    twins = mg.clean(request(sites=[{'name': 'Site', 'lat': 52.1, 'lng': 20.95, 'ha': 5}, {'name': 'Site', 'lat': 52.09, 'lng': 20.95, 'ha': 5}]))
    check('sites of one name are told apart', [s['name'] for s in twins['sites']] == ['Site', 'Site (2)'])
    refuses('no request', None, 'empty')
    refuses('no connection point', request(pcc=None), 'connection point')
    refuses('outside Poland', request(commune={'lat': 40.0}), 'latitude')
    refuses('text as a number', request(demand={'homes': 'many'}), 'households')
    refuses('infinite price', request(economy={'price_mwh': 'inf'}), 'price_mwh')
    refuses('no demand', request(demand={'homes': 0, 'business_gwh': 0, 'industry_gwh': 0, 'public_gwh': 0, 'cars': 0}, heat={'pct': 0}), 'no demand')
    refuses('substation far away', request(pcc={'lat': 54.3, 'lng': 18.6}), 'closer')
    refuses('more solar farms than sites', request(goal={'mode': 'sizes', 'sizes': {'field': 5000}}), 'room for')
    refuses('battery without energy', request(goal={'mode': 'sizes', 'sizes': {'battery_mw': 5}}), 'both')
    refuses('a whole city', request(demand={'homes': 400000}), 'share of the commune')
    refuses('short load curve', request(demand={'series': [1.0] * 100}), '8760')


def part_climate():
    place = en.climate(LAT, LNG)
    near('sunshine on the horizontal plane, kWh/m2', place['ghi'].sum() / 1000, 1090, 60)
    near('solar farm, kWh per kWp', en.pv_yield(place, LAT, LNG).sum(), 1052, 50)
    south, east = en.pv_yield(place, LAT, LNG, 35, 0), en.pv_yield(place, LAT, LNG, 35, -90)
    check('east gives less and earlier than south', east.sum() < south.sum() and np.average(np.arange(8760) % 24, weights=east) < np.average(np.arange(8760) % 24, weights=south))
    near('wind, full-load hours', en.wind_yield(place).sum(), 3000, 500)
    for key in ('home', 'business', 'industry'):
        check(f'load curve {key} adds up to one', math.isclose(en._shape(key).sum(), 1.0) and en._shape(key).min() > 0)
    month, day, hour = en.calendar()
    check('calendar: New Year is a holiday, summer time shifts the hours', day[12] == 2 and hour[12] == 13 and hour[24 * 180 + 12] == 14)
    check('Easter Monday 2025 is a holiday', day[24 * (31 + 28 + 31 + 20) + 12] == 2)
    shape, spf = en.heat_pump_shape(place)
    near('heat pump, seasonal performance', spf, 2.8, 0.4)
    check('ground source and floor heating are better', en.heat_pump_shape(place, 'ground')[1] > en.heat_pump_shape(place, 'air', 'floor')[1] > en.heat_pump_shape(place, 'air', 'radiator')[1])
    near('electricity for 1 GWh of heat', shape.sum(), 1000 / spf, 1e-6)
    check('most of it in the cold months', shape[month <= 1].sum() + shape[month == 11].sum() > 0.45 * shape.sum())


def case(**more):
    n = np.arange(8760)
    sun = np.clip(np.sin((n % 24 - 6) / 12 * np.pi), 0, None)
    return {'load': np.full(8760, 1.0), 'heat': np.zeros(8760), 'fixed': np.zeros(8760), 'heat_buffer_h': 0, 'buy': np.full(8760, 600.0), 'sell': np.full(8760, 200.0), 'limit_mw': None, 'own_share': 0,
            'sources': {'field': {'profile': sun, 'cost': 200000.0, 'max': 50.0}}, 'biogas': None,
            'battery': {'cost_mw': 10000.0, 'cost_mwh': 30000.0, 'max_mw': 50.0, 'max_mwh': 500.0, 'efficiency': 0.88, 'wear': 5.0}, **more}


def balance_of(name, r):
    """Every hour of the result against the laws it has to keep."""
    s, z = r['series'], r['sizes']
    made = s['fixed'] + sum(s[k] for k in ('field', 'roof', 'wind') if k in s) + s['biogas']
    gap = made + s['discharge'] + s['import'] - s['load'] - s['heat'] - s['charge'] - s['export'] - s['curtailed']
    check(f'{name}: power balance in every hour', np.abs(gap).max() < 1e-4 * max(1, s['load'].max()), f'{np.abs(gap).max():.1e} MW')
    one_way = math.sqrt(0.88)
    kept = s['stored'] - np.roll(s['stored'], 1) - (s['charge'] * one_way - s['discharge'] / one_way) * r['step']
    check(f'{name}: energy of the battery', np.abs(kept).max() < 1e-4 * max(1, z['battery_mwh']) and s['stored'].min() > -1e-6)
    check(f'{name}: battery within its power', (s['charge'] + s['discharge']).max() <= z['battery_mw'] + 1e-4)


def part_optimise():
    r = en.optimise(case(), 1)
    balance_of('constant load', r)
    # the same without the program: the cost of buying everything is an upper bound
    check('cheaper than buying everything', r['cost'] < 600.0 * 8760, f"{r['cost'] / 1e6:.2f} of {600 * 8760 / 1e6:.2f} million")
    s = r['series']
    check('no trading: the battery only takes local generation', (s['charge'] + s['export'] - s['field']).max() < 1e-5)
    own = en.optimise(case(own_share=0.95), 2)
    check('own supply is reached', 1 - own['series']['import'].sum() / own['series']['load'].sum() >= 0.95 - 1e-6 and own['cost'] >= en.optimise(case(), 2)['cost'] - 1)
    even = en.optimise(case(generation=8760.0), 2)
    near('generation of the year is as asked', even['series']['field'].sum() * 2, 8760, 5)
    limited = en.optimise(case(limit_mw=0.8), 2)
    check('connection power is kept', max(limited['series']['import'].max(), limited['series']['export'].max()) <= 0.8 + 1e-6)
    try:
        en.optimise(case(own_share=0.99, sources={'field': {'profile': case()['sources']['field']['profile'], 'cost': 1.0, 'max': 0.5}}), 3)
        check('impossible own supply is refused', False)
    except en.Infeasible:
        check('impossible own supply is refused', True)
    # a price that changes only by the hour: trading pays, and only when it is allowed
    price = np.where(np.arange(8760) % 24 < 12, 100.0, 900.0)
    trade = dict(buy=price + 1, sell=price, sources={'field': {'profile': np.zeros(8760), 'cost': 1.0, 'max': 0.0}}, limit_mw=20.0)
    check('a battery trades with the grid only when it may', en.optimise(case(**trade, trading=True), 2)['sizes']['battery_mw'] > 5 and en.optimise(case(**trade), 2)['sizes']['battery_mw'] < 1e-3)
    below = en.optimise(case(buy=np.full(8760, -50.0), sell=np.full(8760, -80.0)), 3)
    check('prices below zero do not break it', below['series']['curtailed'].max() < 60)
    # independent controller with the same plant
    z = r['sizes']
    simple = en.greedy(s['load'], s['field'], z['battery_mw'], z['battery_mwh'], 0.88)
    check('the simple controller keeps the limits of the battery', simple['stored'].min() >= -1e-9 and simple['stored'].max() <= z['battery_mwh'] + 1e-9)
    lived = en.survival(np.full(8760, 1.0), np.zeros(8760), np.full(8760, 4.0), 1.0, 4.0, 1.0, 1.0)
    check('4 MWh feed 1 MW for 4 hours', (lived == 4).all() and (en.survival(np.full(8760, 1.0), np.zeros(8760), np.full(8760, 4.0), 0.5, 4.0, 1.0, 1.0) == 0).all())


def part_economy():
    near('annuity of 1000 over 25 years at 6 %', eco.annuity(1000, 25, 0.06), 78.2267, 1e-3)
    near('without interest', eco.annuity(1000, 25, 0), 40, 1e-9)
    today = eco.today_price(eco.TARIFF)
    vat = 1.23
    near('G11 of PGE for 2027 without monthly fees, PLN/kWh gross', (today['energy'] + today['network'] + today['fees']) * vat / 1000, 1.09, 0.006)
    b = eco.bill(2000, today, eco.TARIFF)
    near('bill: parts add up', sum(b['parts'].values()), b['total'], 1e-6)
    near('bill of 2000 kWh', b['total'], 1.0902 * 2000 + 12 * (11.26 + 4.5 + 17.18) * vat, 1.0)
    check('the capacity fee follows the use', eco.bill(2801, today, eco.TARIFF)['fixed'] > b['fixed'] > eco.bill(499, today, eco.TARIFF)['fixed'])
    flows = {'delivered': 1000.0, 'import': 400.0, 'export': 500.0, 'existing': 0.0, 'biogas': 0.0, 'import_cost': 240000.0, 'export_income': 100000.0}
    parts, bought = eco.price_of_energy([], flows, eco.COSTS, eco.ECONOMY, 'cooperative')
    near('cooperative: 0.6 of the surplus comes back', bought, (400 - 300) / 1000, 1e-9)
    near('and only the rest is bought', parts['grid'], 240000 * 0.25 / 1000, 1e-9)
    parts, bought = eco.price_of_energy([], flows, eco.COSTS, eco.ECONOMY, 'cluster')
    near('cluster: the surplus is sold', sum(parts.values()), 140.0, 1e-9)
    items = [{'key': 'field', 'capex': 1000.0, 'opex': 10.0, 'life': 25}]
    cash = eco.cash_flow(items, {'import_cost': 0.0, 'export_income': 0.0, 'biogas': 0.0}, {'import_cost': 110.0, 'export_income': 0.0}, eco.COSTS, {**eco.ECONOMY, 'discount_pct': 6.0})
    near('rate of return: value at that rate is zero', sum(v / (1 + cash['irr_pct'] / 100) ** y for y, v in enumerate(cash['rows'])), 0, 8)
    check('paid back after ten years and a bit', cash['payback_years'] == 11, cash['payback_years'])


def part_network():
    kv = 15.0
    pcc = {'name': 'A', 'lat': 52.0, 'lng': 20.0, 'kv': 110, 'mv_kv': kv, 's_sc_mva': 2500}
    places = [{'name': f'P{i}', 'lat': 52.0 + 0.03 * math.cos(i), 'lng': 20.0 + 0.06 * math.sin(i), 'peak': 1.5, 'roof_mw': 0.0} for i in range(9)]
    lines = grid.routes(pcc, places, 9.0, kv)
    check('every place is on one feeder', sorted(p['name'] for l in lines for p in l) == sorted(p['name'] for p in places))
    check('feeders within their limits', all(sum(p['peak'] for p in l) <= 9 and len(l) <= grid.FEEDER_PLACES for l in lines) and len(lines) < 9)
    mm2, n = grid.cable_for(12, kv)
    check('cable for 12 MW at 15 kV', n * grid.CABLES[mm2][3] >= 12000 / (math.sqrt(3) * kv * 0.95), f'{n} x {mm2}')
    leg = [{'mw': 8.0, 'km': 9.0, 'mm2': 120, 'n': 1, 'tan': 0.3}]
    grid.hold_voltage(leg, kv, 0.04)
    check('cable strengthened until the voltage holds', grid._drop(leg[0], kv) <= 0.04, f"{leg[0]['n']} x {leg[0]['mm2']}")


def part_study():
    seen = []
    raw = request()
    out = mg.microgrid_design_study(raw, lambda kind, payload: seen.append((kind, payload)))
    check('design of Lesznowola', out and not out.get('error'), out.get('error', ''))
    if out.get('error'):
        return
    json.dumps(out, allow_nan=False)
    steps = [p['id'] for k, p in seen if k == 'step' and p['state'] == 'done']
    check('every step is reported', steps == [k for k, _ in mg.STEPS], steps)
    e, z = out['energy'], out['sizes']
    near('as much generation as demand', e['generation_gwh'] / e['demand_gwh'], 1.0, 0.01)
    near('demand: customers, heat pumps and 5 % losses', e['demand_gwh'], 1.05 * (17811 * 2277 / 1e6 + sum(raw['demand'][k] for k in ('business_gwh', 'industry_gwh', 'public_gwh')) + raw['demand']['cars'] * 2500 / 1e6) + out['heat']['electricity_gwh'], 0.1)
    near('energy of the year', e['generation_gwh'] + e['import_gwh'] - e['demand_gwh'] - e['export_gwh'] - e['curtailed_gwh'], e['discharged_gwh'] * (1 / 0.88 - 1), 0.2)
    check('exchange within the connection power', max(e['import_max_mw'], e['export_max_mw']) <= out['goal']['limit'] + 1e-6)
    check('months add up to the year', abs(sum(out['monthly']['import']) - e['import_gwh']) < 0.05)
    near('solar farms on the sites', sum(s['mwp'] for s in out['plan']['sites']), z['field'], 0.05)
    check('voltages and loadings within the limits', out['checks']['problems'] == [], out['checks']['problems'])
    check('the outage of a transformer is one of the cases', [c['key'] for c in out['checks']['cases']] == ['import', 'export', 'generation', 'backup', 'outage'])
    prices = {k: v['bill']['per_kwh'] for k, v in out['prices'].items()}
    check('cooperatives are cheapest: they pay fewer fees', prices['cooperative'] < min(prices['cluster'], prices['own']), prices)
    for form, p in out['prices'].items():
        near(f'{form}: investment is in the price', sum(p['parts'][k] for k in ('solar', 'battery', 'works')) * e['demand_gwh'] * 1000 / 1.05,
             sum(i['yearly'] for i in eco.plant(z, _quantities(out), mg.clean(raw)['costs'], mg.clean(raw)['economy'], form)), 2e5)
    near('investment adds up', sum(i['capex'] for i in out['investment']), out['summary']['capex'], 5)
    near('solar farms cost what was entered', next(i for i in out['investment'] if i['key'] == 'field')['capex'], z['field'] * raw['costs']['field_capex'], 1)
    legal = {c['text']: c['ok'] for c in out['prices']['cluster']['legal']}
    check('more than 100 MW is no single cluster', legal['Up to 100 MW installed'] is False)
    check('longer outages are bridged less often', all(a[1] >= b[1] for a, b in zip(out['outage']['curve'], out['outage']['curve'][1:])))
    _same_load_flow(out)


def _quantities(out):
    lines = out['plan']['lines']
    rows = lambda kind: [(l['km'], l['n'], l['mm2']) for l in lines if l['kind'] == kind]
    first = {(l['section'], tuple(l['coords'][0])): 1 for l in lines}
    pcc = [round(out['plan']['pcc'][k], 5) for k in ('lat', 'lng')]
    return {'plant_cables': rows('plant'), 'backbone_cables': rows('feeder'), 'station_mva': out['plan']['sections'] * out['plan']['trafo_mva'],
            'plant_bays': sum(l['n'] for l in lines if l['kind'] == 'plant') + out['plan']['sections'], 'backbone_bays': sum(l['kind'] == 'feeder' and l['coords'][0] == pcc for l in lines), 'first': first}


def _same_load_flow(out):
    """The diagram drawn from the design gives the load flow of the design in Electrisim's own study."""
    import app
    elements = {k: v for k, v in out['network']['elements'].items()}
    body = {'0': {'typ': 'PowerFlowPandaPower Parameters', 'frequency': '50', 'algorithm': 'nr', 'calculate_voltage_angles': 'auto', 'initialization': 'auto'}, **elements}
    answer = json.loads(app.app.test_client().post('/', json=body).get_data(as_text=True))
    text = json.dumps(answer)
    first = out['checks']['cases'][0]['result']
    grid_rows = answer.get('externalgrids') or answer.get('ext_grids') or []
    p = next((float(r['p_mw']) for r in grid_rows if 'p_mw' in r), None)
    check('the diagram gives the same load flow', p is not None and abs(p - first['p_mw']) < 0.25, f"{p} and {first['p_mw']} MW" if p is not None else text[:300])


def part_variants():
    out = mg.microgrid_design_study(small(goal={'mode': 'own', 'own_pct': 70}, options={'wind': True, 'wind_max': 5, 'biogas': True, 'biogas_max': 1}))
    check('own supply with wind and biogas', out and not out.get('error') and out['energy']['own_supply_pct'] >= 69, out.get('error') or out['sizes'])
    rows = {v['name']: v for v in out['variants']}
    check('other goals and heat pump variants are compared', len(rows) == 9 and any('No new heat pumps' in k for k in rows))
    ok = [v for v in out['variants'] if v['possible'] and v['name'][0].isdigit()]
    check('every goal is reached, with less import each time', len(ok) >= 3 and all(v['energy']['own_supply_pct'] >= int(v['name'].split()[0]) - 0.1 for v in ok) and all(a['energy']['import_gwh'] >= b['energy']['import_gwh'] - 0.01 for a, b in zip(ok, ok[1:])))
    check('with a goal of own supply no more is sold than bought', all(v['energy']['export_gwh'] <= v['energy']['import_gwh'] + 0.05 for v in ok))
    none = mg.microgrid_design_study(small(goal={'mode': 'sizes', 'sizes': {}}, heat={'pct': 0}))
    check('nothing built: no investment, all from the grid and the old panels', none['summary']['capex'] == 0 and none['cash']['irr_pct'] is None and none['energy']['own_supply_pct'] < 20)
    full = mg.microgrid_design_study(small(existing={'roof_mw': 30.0}))
    check('a commune with enough panels gets a battery only', full['sizes']['field'] == 0 and full['notes'][0].startswith('The generation that exists'), full['sizes'])
    flat = mg.microgrid_design_study(small(demand={'series': [1.0] * 8760}, heat={'pct': 0}))
    near('measured load replaces the estimate', flat['energy']['demand_gwh'], 8.76 * 1.05, 0.05)


def part_server():
    import app
    client = app.app.test_client()
    lines = [json.loads(x) for x in client.post('/', json={'microgrid_design_params': small(goal={'mode': 'sizes', 'sizes': {'field': 5}})}).get_data(as_text=True).splitlines()]
    kinds = {x['type'] for x in lines}
    check('stream: steps, messages and the result', {'steps', 'step', 'progress', 'result'} <= kinds and lines[-1]['type'] == 'result', kinds)
    bad = [json.loads(x) for x in client.post('/', json={'microgrid_design_params': request(pcc=None)}).get_data(as_text=True).splitlines()]
    check('stream: the error in words', bad[-1]['type'] == 'error' and 'connection point' in bad[-1]['message'])
    other = [json.loads(x) for x in client.post('/', json={'owf_design_params': {'typ': 'OffshoreWindFarmDesign'}}).get_data(as_text=True).splitlines()]
    check('the offshore wind design still answers', other[-1]['type'] == 'error' and other[-1]['message'])
    stop = threading.Event()
    check('stopped', mg.microgrid_design_study(small(), lambda kind, payload: stop.set(), stop) is None)


PARTS = {k[5:]: v for k, v in list(globals().items()) if k.startswith('part_')}
if __name__ == '__main__':
    for part in sys.argv[1:] or PARTS:
        print(f'---- {part}', flush=True)
        PARTS[part]()
    print(f'{len(FAILED)} failed: {FAILED}' if FAILED else 'Microgrid design: all checks passed')
    sys.exit(bool(FAILED))
