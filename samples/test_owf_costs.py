# -*- coding: utf-8 -*-
"""Unit costs of the offshore wind farm design (owf_library.COSTS) against projects whose costs are public.

Run: python samples/test_owf_costs.py

The equipment is described as the reports give it; what they do not say (number and rating of transformers and reactors, bays) is
taken as this program would design it. Array cables count only where the source includes them.

    Seagreen        1075 MW, 3 x 220 kV: Ofgem, Cost Assessment Report, 2025: capital expenditure 542.5 million GBP
    Dogger Bank A   1200 MW, +-320 kV: Ofgem, Cost Assessment Report, 2026: capital expenditure 754.3 million GBP
    2 GW link       +-525 kV, both converters with the platform: about 2000 million EUR for each of the links of TenneT (hvdcworld.com, Nederwiek 2, 2025)
    Guide           1000 MW, 75 km from the shore: Guide to an Offshore Wind Farm, The Crown Estate and BVG Associates, 2025: 940 000 GBP per MW for cables and substations

Amounts of 2021 and 2022 are raised by 21 % to 2025 and those of 2024 by 3 % (assumed rise of prices), at 1.18 EUR per GBP.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import owf_hvdc as hvdc  # noqa: E402
import owf_library as lib  # noqa: E402

C, FAILED = lib.COSTS, []
EUR = 1.18
ENV = lib.env_key(dict(lib.ENVIRONMENT))


def compare(name, parts, published, limit=0.15):
    total = sum(parts.values()) / 1000.0
    ok = abs(total / published - 1) <= limit
    print(('ok    ' if ok else 'FAIL  ') + f'{name}: {total:.0f} million EUR, published {published:.0f} ({100 * (total / published - 1):+.0f} %)   ' + ', '.join(f'{k} {v / 1000:.0f}' for k, v in parts.items()))
    if not ok:
        FAILED.append(name)


def trafo(count, mva, sea=False):
    return count * (C['trafo_fixed'] + C['trafo_per_mva'] * mva) * (C['offshore_factor'] if sea else 1.0)


def reactor(count, mvar, sea=False):
    return count * (C['reactor_fixed'] + C['reactor_per_mvar'] * mvar) * (C['offshore_factor'] if sea else 1.0)


def ac(mw, kv, circuits, sea_km, sea, land_km, land, off, on, reactors, statcom=0.0, platforms=1, grid_kv=400.0, array=None):
    """sea, land: (metal, mm2); off, on: (number, MVA) of the transformers; reactors: [(number, Mvar, at sea)]; array: (km, metal, mm2)."""
    cable = lambda c, where: lib.cable_cost(C, {'kv': kv, 'material': c[0], 'area_mm2': c[1], 'where': where, 'kind': where})
    parts = {'submarine cables': circuits * sea_km * cable(sea, 'sea'), 'landfall': circuits * C['landfall_per_circuit'], 'land cables': circuits * land_km * cable(land, 'land'),
             'platforms': platforms * C['platform_fixed'] + C['platform_per_mw'] * mw, 'transformers': trafo(*off, True) + trafo(*on),
             'compensation': sum(reactor(*r) for r in reactors) + (C['statcom_fixed'] * circuits + C['statcom_per_mvar'] * statcom if statcom else 0.0),
             'switchgear': (3 * circuits + off[0]) * lib.bay_cost(C, kv) + (circuits + 2) * lib.bay_cost(C, grid_kv) * C['double_busbar_factor'] + 2 * off[0] * lib.bay_cost(C, 66) * 2,
             'onshore substation': C['onshore_station_fixed'] + C['onshore_station_per_mw'] * mw}
    if array:
        parts['array cables'] = array[0] * lib.cable_cost(C, {'kv': 66, 'material': array[1], 'area_mm2': array[2], 'where': 'array', 'kind': 'array'})
    return parts


compare('Seagreen', ac(1075, 220, 3, 63.5, ('copper', 1200), 20.0, ('aluminium', 2000), (6, 200), (3, 400), [(3, 100, False), (3, 50, True)]), 542.5 * 1.21 * EUR)

# HVDC: the contracts for Dogger Bank A are from 2019 and 2020, those for the links of 2 GW from 2023 on and about twice as high per MW; the defaults lie between them
link = hvdc.LINKS[320]
converters = lambda mw, mva: {'converters': mw * C['dc_converter_off_per_mw'] + mva * C['dc_converter_on_per_mw'], 'platform': C['dc_platform_fixed'] + mw * C['dc_platform_per_mw']}
dc = lambda metal, area, where: hvdc._set_cost(C, link, {'kv': 320, 'material': metal, 'area_mm2': area, 'where': where})
compare('Dogger Bank A', {
    'submarine cables': 175 * dc('copper', 2000, 'sea'), 'landfall': 2 * C['landfall_per_circuit'], 'land cables': 30 * dc('copper', 2500, 'land'),
    **converters(1200, 1330),
    'transformers': trafo(2, 700, True) + trafo(1, 1330), 'switchgear': 5 * lib.bay_cost(C, 400) * C['double_busbar_factor'], 'onshore substation': C['onshore_station_fixed'] + 1200 * C['onshore_station_per_mw']},
    754.3 * 1.21 * EUR, limit=0.3)
compare('2 GW link', {**converters(2000, 2200), 'transformers': trafo(2, 1000, True) + trafo(2, 1100), 'onshore substation': C['onshore_station_fixed'] + 2000 * C['onshore_station_per_mw']}, 2000.0, limit=0.3)

guide = (76.0 + 270.0 + 36.0 + 240.0 + 43.4 + 44.0 + 29.4 + 193.0 + 8.4)           # thousand GBP per MW
compare('Guide to an Offshore Wind Farm', ac(1000, 275, 3, 75.0, ('copper', 1000), 5.0, ('copper', 1600), (6, 200), (3, 360), [(3, 150, False), (3, 100, True)], statcom=300.0,
                                          array=(150.0, 'aluminium', 500)), guide * 1.03 * EUR)

print(f'\n{len(FAILED)} failed' + (': ' + ', '.join(FAILED) if FAILED else ''))
sys.exit(1 if FAILED else 0)
