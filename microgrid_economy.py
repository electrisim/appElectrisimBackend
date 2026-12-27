# -*- coding: utf-8 -*-
"""Money of a commune microgrid: investment, what a customer pays, cash flow and the legal limits in Poland.

All amounts are in PLN without VAT and at constant prices, unless a name says gross. Every value below can be changed in
the window. They are planning values of December 2026:

    solar farm        IEO 2024: 2.5 to 3.1 million PLN/MWp; market portals 2026: 1.9 to 3.6
    battery           PGE and Elektrotim, 2026: four plants, 372 MWh, 331.7 million PLN turnkey = 0.89 million PLN/MWh
    wind, biogas      market portals 2026: 4 to 7 and 14 to 20 million PLN/MW
    household tariff  G11 of PGE for 2027 (approved by URE in December 2026): 1.09 PLN/kWh gross in all, without monthly fees
    110 kV connection tariff A23 of PGE Dystrybucja 2026: 14 840 PLN/MW a month
    network, control  estimates of Electrisim without a published source
"""
from __future__ import annotations

import math

import numpy as np

COSTS = {
    # PLN per MW (solar: MWp) or per MWh, and PLN per MW and year
    'field_capex': 2.5e6, 'field_opex': 55e3, 'roof_capex': 3.2e6, 'roof_opex': 45e3,
    'wind_capex': 6.5e6, 'wind_opex': 220e3, 'biogas_capex': 17e6, 'biogas_opex': 700e3, 'biogas_running': 330.0,
    'battery_mw_capex': 0.35e6, 'battery_mwh_capex': 0.80e6, 'battery_opex_pct': 1.5,
    'heat_pump': 45e3,                                              # one house, paid by its owner
    'station_fixed': 14e6, 'station_per_mva': 0.16e6, 'feeder_bay': 0.35e6, 'cable_base_km': 0.27e6, 'cable_per_mm2_km': 580.0,
    'control_fixed': 5e6, 'control_per_mw': 15e3, 'design_pct': 8.0,
    'network_opex_pct': 1.5
}
LIFE = {'field': 25, 'roof': 25, 'wind': 25, 'biogas': 20, 'battery': 15, 'network': 35, 'control': 12}
ECONOMY = {
    'discount_pct': 6.0, 'grant_pct': 0.0, 'years': 25,
    'price_mwh': 567.0,                                             # wholesale base load for 2027, November 2026
    'margin_mwh': 45.0,                                             # seller's margin, balancing and certificates on energy from the grid
    'sell_discount_pct': 10.0,                                      # what a buyer keeps of the market price of the surplus
    'existing_mwh': 300.0                                           # paid to the owners of the solar panels that exist
}
TARIFF = {
    'energy_mwh': 498.2, 'excise_mwh': 5.0, 'network_mwh': 337.5, 'quality_mwh': 35.8, 'res_mwh': 6.40, 'chp_mwh': 3.41,
    'network_month': 11.26, 'subscription_month': 4.50, 'vat_pct': 23.0,
    'pcc_mw_month': 14840.0, 'pcc_mwh': 25.0,                       # connection of a local network operator at 110 kV
    'own_network_mwh': 200.0,                                       # running the medium- and low-voltage network of the commune
    # small business, tariff C11 of PGE Dystrybucja 2026, energy at the market price and the seller's margin
    'business_kwh': 30000.0, 'business_kw': 20.0, 'business_margin_mwh': 60.0, 'business_network_mwh': 256.8, 'business_kw_month': 6.54, 'capacity_mwh': 200.0,
    'gas_kwh': 0.341, 'boiler_pct': 92.0                            # gross, W-3.6 for 2027 with the price cap
}
CAPACITY_FEE = ((500, 4.29), (1200, 10.31), (2800, 17.18), (float('inf'), 24.05))      # kWh a year, PLN a month, 2027
GRID_CO2 = 0.553                                                    # t/MWh at the customers, KOBiZE, December 2025
GAS_CO2 = 0.202                                                     # t/MWh of fuel
SETTLEMENTS = {'cluster': 'Energy cluster on the network of the operator', 'cooperative': 'Energy cooperatives',
               'own': 'Own network operator of the commune'}
COOPERATIVE_RATIO = 0.6                                             # of 1 MWh fed in, 0.6 MWh is taken back


def annuity(capex, years, discount):
    if discount <= 0:
        return capex / years
    return capex * discount / (1 - (1 + discount) ** -years)


def yearly(kind, capex, opex, economy):
    """Cost of a year: investment after the grant spread over the life, and operation."""
    return annuity(capex * (1 - economy['grant_pct'] / 100), LIFE[kind], economy['discount_pct'] / 100) + opex


def plant(sizes, network, costs, economy, settlement):
    """Investment and yearly cost by item. sizes in MW and MWh of name-plate capacity, network: quantities of the grid works."""
    c = costs
    battery = sizes['battery_mw'] * c['battery_mw_capex'] + sizes['battery_mwh'] * c['battery_mwh_capex']
    new_mw = sizes['field'] + sizes['roof'] + sizes['wind'] + sizes['biogas'] + sizes['battery_mw']
    cable = lambda rows: sum(km * n * (c['cable_base_km'] + c['cable_per_mm2_km'] * mm2) for km, n, mm2 in rows)
    items = [
        ('field', 'Solar farms', 'field', sizes['field'] * c['field_capex'], sizes['field'] * c['field_opex']),
        ('roof', 'Solar panels on large roofs', 'roof', sizes['roof'] * c['roof_capex'], sizes['roof'] * c['roof_opex']),
        ('battery', 'Battery storage', 'battery', battery, battery * c['battery_opex_pct'] / 100),
        ('wind', 'Wind turbines', 'wind', sizes['wind'] * c['wind_capex'], sizes['wind'] * c['wind_opex']),
        ('biogas', 'Biogas plant', 'biogas', sizes['biogas'] * c['biogas_capex'], sizes['biogas'] * c['biogas_opex']),
        ('connection', 'Cables and bays of the new plants', 'network', cable(network['plant_cables']) + network['plant_bays'] * c['feeder_bay'], None),
        ('control', 'Microgrid control and metering', 'control', (c['control_fixed'] + c['control_per_mw'] * new_mw) if new_mw else 0.0, None)
    ]
    if settlement == 'own':
        items += [('station', 'Substation at the connection point', 'network', c['station_fixed'] + network['station_mva'] * c['station_per_mva'], None),
                  ('backbone', 'Medium-voltage cables to the places', 'network', cable(network['backbone_cables']) + network['backbone_bays'] * c['feeder_bay'], None)]
    out = []
    for key, name, life, capex, opex in items:
        if not capex:
            continue
        opex = capex * c['network_opex_pct'] / 100 if opex is None else opex
        out.append({'key': key, 'name': name, 'life': LIFE[life], 'capex': capex, 'opex': opex, 'yearly': yearly(life, capex, opex, economy)})
    works = sum(i['capex'] for i in out)
    if works:
        design = works * c['design_pct'] / 100
        out.append({'key': 'design', 'name': 'Design, permits and reserve', 'life': LIFE['network'], 'capex': design, 'opex': 0.0, 'yearly': yearly('network', design, 0.0, economy)})
    return out


def energy_flows(series, step, price, economy, delivered_mwh):
    """MWh and PLN of a year at the connection point and of the generation, from the hourly series."""
    total = lambda k: float(series[k].sum()) * step
    mean = price[:len(series['import']) * step].reshape(-1, step).mean(1)
    sell = 1 - economy['sell_discount_pct'] / 100
    return {
        'delivered': delivered_mwh, 'import': total('import'), 'export': total('export'), 'curtailed': total('curtailed'), 'existing': total('fixed'),
        'demand': total('load') + total('heat'), 'import_max': float(series['import'].max()), 'export_max': float(series['export'].max()),
        'import_cost': float((series['import'] * mean).sum()) * step + total('import') * economy['margin_mwh'],
        'export_income': float((series['export'] * mean).sum()) * step * sell, 'biogas': total('biogas')
    }


def price_of_energy(items, flows, costs, economy, settlement):
    """Cost of the energy part per MWh delivered, by component."""
    d = flows['delivered']
    group = {'field': 'solar', 'roof': 'solar', 'battery': 'battery', 'wind': 'other', 'biogas': 'other'}
    parts = {k: 0.0 for k in ('solar', 'battery', 'other', 'works', 'existing', 'grid', 'surplus')}
    for i in items:
        parts[group.get(i['key'], 'works')] += i['yearly'] / d
    parts['other'] += flows['biogas'] * costs['biogas_running'] / d
    parts['existing'] = flows['existing'] * economy['existing_mwh'] / d
    bought, income = flows['import'], flows['export_income']
    if settlement == 'cooperative':
        # the surplus is not sold: 60 % of it comes back within twelve months
        settled = min(COOPERATIVE_RATIO * flows['export'], flows['import'])
        bought, income = flows['import'] - settled, 0.0
    parts['grid'] = flows['import_cost'] * (bought / flows['import'] if flows['import'] else 0.0) / d
    parts['surplus'] = -income / d
    return parts, bought / d


def hours_half_covered(series):
    """Share of the hours in which the cluster covers at least half of its supply itself."""
    return float(np.mean(series['import'] <= 0.5 * (series['load'] + series['heat']) + 1e-6))


def customer_price(energy_mwh, bought_share, flows, tariff, settlement, exempt=True):
    """Price per MWh by component and the share of the monthly fees, for a household in the microgrid.
    exempt: a cluster meets the conditions, so its own energy is free of the renewable and the cogeneration fee."""
    t = tariff
    if settlement == 'own':
        network = t['own_network_mwh'] + (12 * t['pcc_mw_month'] * max(flows['import_max'], flows['export_max']) + (t['pcc_mwh'] + t['quality_mwh']) * flows['import']) / flows['delivered']
        fees, capacity = t['res_mwh'] + t['chp_mwh'], 1.0
    elif settlement == 'cooperative':
        network = (t['network_mwh'] + t['quality_mwh']) * bought_share
        fees, capacity = (t['res_mwh'] + t['chp_mwh']) * bought_share, bought_share
    else:
        network = t['network_mwh'] + t['quality_mwh']
        fees, capacity = (t['res_mwh'] + t['chp_mwh']) * (bought_share if exempt else 1.0), 1.0
    return {'energy': energy_mwh + t['excise_mwh'], 'network': network, 'fees': fees, 'capacity_share': capacity, 'bought_share': bought_share}


def today_price(tariff):
    t = tariff
    return {'energy': t['energy_mwh'] + t['excise_mwh'], 'network': t['network_mwh'] + t['quality_mwh'], 'fees': t['res_mwh'] + t['chp_mwh'], 'capacity_share': 1.0}


def bill(kwh, price, tariff):
    """PLN a year, gross, of a household with this price."""
    vat = 1 + tariff['vat_pct'] / 100
    capacity = next(fee for top, fee in CAPACITY_FEE if kwh <= top)
    variable = (price['energy'] + price['network'] + price['fees']) * kwh / 1000
    fixed = 12 * (tariff['network_month'] + tariff['subscription_month'] + capacity * price['capacity_share'])
    return {'variable': variable * vat, 'fixed': fixed * vat, 'total': (variable + fixed) * vat, 'per_kwh': (variable + fixed) * vat / kwh,
            'parts': {'energy': price['energy'] * kwh / 1000, 'network': price['network'] * kwh / 1000 + 12 * (tariff['network_month'] + tariff['subscription_month']),
                      'fees': price['fees'] * kwh / 1000 + 12 * capacity * price['capacity_share'], 'vat': (variable + fixed) * (vat - 1)}}


def business_bill(energy_mwh, form, price, tariff):
    """PLN a year without VAT of a small business. energy_mwh: energy part; price: customer_price() of the legal form."""
    t, mwh = tariff, tariff['business_kwh'] / 1000
    # the capacity fee is due on working days from 7 to 22 h, about six tenths of the use of a business
    capacity, fees = 0.6 * t['capacity_mwh'], price['fees']
    grid = t['business_network_mwh'] + t['quality_mwh']
    if form == 'cooperative':
        grid, capacity = grid * price['bought_share'], capacity * price['bought_share']
    elif form == 'own':
        grid = price['network']
    fixed = 12 * t['business_kw'] * t['business_kw_month']
    total = (energy_mwh + t['excise_mwh'] + grid + fees + capacity) * mwh + fixed
    return {'total': total, 'per_kwh': total / t['business_kwh']}


def cash_flow(items, flows, today, costs, economy):
    """The investment against buying the same energy as today: yearly saving, payback, net present value and rate of return."""
    years, r = int(economy['years']), economy['discount_pct'] / 100
    grant = 1 - economy['grant_pct'] / 100
    capex = sum(i['capex'] for i in items) * grant
    running = sum(i['opex'] for i in items) + flows['biogas'] * costs['biogas_running']
    saving = (today['import_cost'] - today['export_income']) - (flows['import_cost'] - flows['export_income']) - running
    rows = [-capex]
    for y in range(1, years + 1):
        value = saving * (1 - 0.004 * (y - 1))                      # the panels lose 0.4 % a year
        for i in items:
            if y % i['life'] == 0 and y < years:
                value -= i['capex'] * (0.6 if i['key'] == 'battery' else 1.0)          # batteries get cheaper: 60 % at the replacement
        rows.append(value)
    # what is left of the equipment after the last year
    rows[-1] += sum(i['capex'] * (0.6 if i['key'] == 'battery' and years >= i['life'] else 1.0) * (i['life'] - years % i['life']) % i['life'] / i['life'] for i in items) * grant * 0.5
    value = lambda rate: sum(v / (1 + rate) ** y for y, v in enumerate(rows))
    low, high = -0.5, 1.0
    irr = None
    if capex > 0 and value(low) > 0 > value(high):
        for _ in range(80):
            middle = (low + high) / 2
            low, high = (middle, high) if value(middle) > 0 else (low, middle)
        irr = 100 * (low + high) / 2
    total = np.cumsum(rows)
    paid = next((y for y in range(1, years + 1) if total[y] >= 0), None)
    return {'capex': capex, 'saving': saving, 'npv': value(r), 'irr_pct': irr, 'payback_years': paid, 'rows': [round(v) for v in rows]}


def levelised(kind, costs, economy, hours):
    """PLN per MWh of a source with so many full-load hours a year."""
    running = costs['biogas_running'] if kind == 'biogas' else 0.0
    return yearly(kind, costs[f'{kind}_capex'], costs[f'{kind}_opex'], economy) / hours + running if hours else math.inf


def legal(sizes, existing_mw, flows, series, kind):
    """Conditions of the Polish act on renewable energy for the two community forms, checked on the design."""
    mw = existing_mw + sizes['field'] + sizes['roof'] + sizes['wind'] + sizes['biogas']
    hourly = hours_half_covered(series)
    share = (sizes['battery_mw'] / mw) if mw else 0.0
    generated = flows['demand'] - flows['import'] + flows['export']
    row = lambda text, ok, value: {'text': text, 'ok': bool(ok), 'value': value}
    return {
        'cluster': [
            row('Up to 100 MW installed', mw <= 100, f'{mw:.0f} MW, {math.ceil(mw / 100)} cluster{"s" if mw > 100 else ""} needed'),
            row('Storage of at least 5 % of the installed power', share >= 0.05, f'{100 * share:.0f} %'),
            row('At least half of the supply covered in every hour', hourly >= 0.999, f'{100 * hourly:.0f} % of the hours'),
            row('At least half of the energy from renewable sources', True, '100 % of the local generation')],
        'cooperative': [
            row('Rural or urban-rural commune', kind != 'urban', {'rural': 'rural', 'mixed': 'urban-rural', 'urban': 'urban'}[kind]),
            row('Up to 10 MW for each cooperative', mw <= 10, f'{mw:.0f} MW, {math.ceil(mw / 10)} cooperative{"s" if mw > 10 else ""} needed'),
            row('Generation of at least 70 % of the yearly need', generated >= 0.7 * flows['demand'], f"{100 * generated / flows['demand']:.0f} %")],
        'own': [
            row('Concession and appointment as an operator by the regulator URE', False, 'to be applied for'),
            row('Agreement with the present operator on the existing network', False, 'to be negotiated')]
    }
