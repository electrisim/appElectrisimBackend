# -*- coding: utf-8 -*-
"""Wind farm sites used by the tests of the offshore wind farm design."""
import math


def site(n=60, lat=54.95, lng=17.2, spacing_km=1.5, shore_km=35.0, land_km=8.0, grid_km=1.5):
    """Staggered grid of n turbines with the shore to the south."""
    k = math.ceil(math.sqrt(n))
    dlat, dlng = spacing_km / 111.2, spacing_km / (111.2 * math.cos(math.radians(lat)))
    turbines = [{'id': f't{i}', 'name': f'WT{i + 1:02d}', 'lat': lat + (i // k) * dlat, 'lng': lng + (i % k + (i // k % 2) * 0.5) * dlng}
                for i in range(n)]
    x = lng + k / 2 * dlng
    south = lambda km: lat - km / 111.2
    return {'turbines': turbines, 'landfall': {'lat': south(shore_km), 'lng': x},
            'onshore_substation': {'lat': south(shore_km + land_km), 'lng': x},
            'grid_point': {'lat': south(shore_km + land_km + grid_km), 'lng': x}}


PQ = {'p_pu': [0, 0.1, 0.2, 1.0], 'q_min_pu': [-0.05, -0.33, -0.33, -0.33], 'q_max_pu': [0.05, 0.33, 0.33, 0.33]}
UQ = {'u_pu': [0.9, 0.95, 1.05, 1.1], 'q_min_pu': [0.0, -0.33, -0.33, -0.33], 'q_max_pu': [0.33, 0.33, 0.33, 0.0]}


def request(n=60, p_mw=15.0, **extra):
    geometry = {k: extra.pop(k) for k in ('shore_km', 'land_km', 'grid_km', 'spacing_km') if k in extra}
    req = {'typ': 'OffshoreWindFarmDesign', 'site': site(n, **geometry), 'turbine': {'p_mw': p_mw}, 'grid': {'kv': 400},
           'grid_code': {'name': 'Test code', 'pq': PQ, 'uq': UQ}}
    for key, value in extra.items():
        req[key] = {**req.get(key, {}), **value} if isinstance(value, dict) else value
    return req
