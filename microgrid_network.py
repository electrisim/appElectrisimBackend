# -*- coding: utf-8 -*-
"""Medium-voltage network of a commune microgrid, and load flows on it.

The microgrid meets the network of the distribution operator at one point, a 110 kV busbar. Behind it stand transformers,
each with its own medium-voltage busbar section. Places, solar farms and batteries are shared out so that every section is
balanced on its own as far as possible: the transformers then carry only what the commune really exchanges with the grid.

    lay_out(...)    sections, feeders to the places, cables of the solar farms, transformer rating
    payload(...)    the network as an ordinary Electrisim payload (elements as the diagram has them) with drawing hints
    check(...)      load flows of the critical hours, with the same builder that serves the diagram
"""
from __future__ import annotations

import math

import numpy as np

from owf_network import Payload

SQ3 = math.sqrt(3.0)
# mm2: r and x (ohm/km), c (nF/km), A buried; single-core XLPE aluminium cables, trefoil, typical values for 12/20 kV
CABLES = {120: (0.253, 0.123, 230, 285), 240: (0.125, 0.110, 310, 415), 400: (0.0778, 0.102, 380, 530), 630: (0.0469, 0.095, 460, 680)}
TRAFO_MVA = (6.3, 10, 16, 25, 31.5, 40, 63)
DETOUR = 1.3                                        # length of a cable along roads against the straight line
FEEDER_PLACES = 6
TAN_PHI = 0.3
SECTION_LOAD_MW, SECTION_SOLAR_MW, MAX_SECTIONS = 20.0, 32.0, 8
VM_LOW, VM_HIGH = 0.95, 1.05
BAR_PU = 1.01                                       # voltage the tap changers hold at the busbars
DROP, RISE = 0.040, 0.028                           # along a feeder at its peak, along the cable of a plant at full power


def km(a, b):
    return math.hypot((a['lat'] - b['lat']) * 111.2, (a['lng'] - b['lng']) * 111.32 * math.cos(math.radians(a['lat'])))


def cable_for(mw, kv, derating=0.9):
    """(section, number in parallel): the smallest cable that carries the power."""
    amps = 1000.0 * mw / (SQ3 * kv * 0.95)
    for n in range(1, 13):
        for mm2, (_, _, _, rated) in CABLES.items():
            if n > 1 and mm2 < 400:
                continue
            if amps <= rated * derating * n * (1.0 if n == 1 else 0.9):
                return mm2, n
    return 630, max(1, math.ceil(amps / (680 * derating * 0.9)))


def _drop(leg, kv, power='mw'):
    """Change of the voltage along a cable in per unit; 'back' is power without reactive power that flows to the busbar."""
    r, x, _, _ = CABLES[leg['mm2']]
    return leg[power] * leg['km'] * (r + x * (leg.get('tan', 0.0) if power == 'mw' else 0.0)) / leg['n'] / kv ** 2


def _stronger(leg):
    """The next larger cable; above 630 mm2 one more in parallel."""
    sizes = sorted(CABLES)
    i = sizes.index(leg['mm2'])
    if i + 1 < len(sizes):
        leg['mm2'] = sizes[i + 1]
    else:
        leg['mm2'], leg['n'] = 400, leg['n'] + 1


def hold_voltage(legs, kv, limit, power='mw'):
    """Strengthens the cables of a feeder, where it helps most, until the voltage at its end is within the limit."""
    for _ in range(40):
        if sum(_drop(g, kv, power) for g in legs) <= limit:
            return
        _stronger(max(legs, key=lambda g: _drop(g, kv, power)))


def _reaches(station, line, kv):
    """Whether one 400 mm2 cable along the places keeps the voltage at the end."""
    at, left, legs = station, sum(p['peak'] for p in line), []
    for p in line:
        legs.append({'mw': left, 'km': DETOUR * km(at, p), 'mm2': 400, 'n': 1, 'tan': TAN_PHI})
        left, at = left - p['peak'], p
    return sum(_drop(g, kv) for g in legs) <= DROP


def routes(station, places, limit_mw, kv):
    """Radial feeders by the savings of Clarke and Wright: each a list of places in the order from the substation. Places
    are joined as long as one cable carries them and holds the voltage."""
    lines = [[p] for p in places]
    pairs = sorted(((km(station, a) + km(station, b) - km(a, b), i, j) for i, a in enumerate(places) for j, b in enumerate(places) if i < j), reverse=True)
    where = {id(p): line for line in lines for p in line}
    for saving, i, j in pairs:
        a, b = where[id(places[i])], where[id(places[j])]
        if saving <= 0 or a is b or len(a) + len(b) > FEEDER_PLACES or sum(p['peak'] for p in a + b) > limit_mw:
            continue
        # both places must be at an end of their feeder
        for left in (a, a[::-1]):
            for right in (b, b[::-1]):
                if left[-1] is places[i] and right[0] is places[j]:
                    joined = left + right
                    break
            else:
                continue
            break
        else:
            continue
        if not (_reaches(station, joined, kv) or _reaches(station, joined[::-1], kv)):
            continue
        lines = [x for x in lines if x is not a and x is not b] + [joined]
        for p in joined:
            where[id(p)] = joined
    # from the end that holds the voltage, and of two such ends from the nearer one
    return [min((line, line[::-1]), key=lambda x: (not _reaches(station, x, kv), km(station, x[0]))) for line in lines]


def lay_out(pcc, places, sites, sizes, dc_ac, series, extra):
    """The network of a design. places: with peak (MW) and shares; sites: solar farms in use with mwp; series: hourly result;
    extra: other new plants [{name, lat, lng, mw, kind}]."""
    kv = pcc['mv_kv']
    solar = [{**s, 'mw': s['mwp'] / dc_ac} for s in sites]
    peak = float((series['load'] + series['heat']).max())
    count = max(2, math.ceil(peak / SECTION_LOAD_MW), math.ceil(sum(s['mw'] for s in solar) / SECTION_SOLAR_MW))
    count = min(MAX_SECTIONS, count)
    limit = 1000 ** -1 * SQ3 * kv * CABLES[240][3] * 0.9 * 0.95
    feeders = sorted(({'places': r, 'mw': sum(p['peak'] for p in r)} for r in routes(pcc, places, limit, kv)), key=lambda f: -f['mw'])
    sections = [{'feeders': [], 'solar': [], 'extra': [], 'load': 0.0, 'mw': 0.0} for _ in range(count)]
    for f in feeders:
        s = min(sections, key=lambda s: s['load'])
        s['feeders'].append(f)
        s['load'] += f['mw']
    for p in sorted(solar, key=lambda p: -p['mw']):
        s = min(sections, key=lambda s: s['mw'] - 0.3 * s['load'])
        s['solar'].append(p)
        s['mw'] += p['mw']
    for x in extra:
        s = min(sections, key=lambda s: s['mw'] - 0.3 * s['load'])
        s['extra'].append(x)
        s['mw'] += x['mw']
    for s in sections:
        for f in s['feeders']:
            # the feeder also carries what solar panels and other plants at its places give at noon and the places do not use
            back = [0.85 * p['roof_mw'] - 0.25 * p['peak'] for p in f['places']]
            left, at = f['mw'], pcc
            f['legs'] = []
            for i, p in enumerate(f['places']):
                given = max(sum(back[i:]), 0.0)
                mm2, n = cable_for(max(left, given, 0.5), kv)
                f['legs'].append({'to': p, 'km': max(DETOUR * km(at, p), 0.2), 'mm2': mm2, 'n': n, 'mw': left, 'tan': TAN_PHI, 'back': given})
                left, at = left - p['peak'], p
            hold_voltage(f['legs'], kv, DROP)
            hold_voltage(f['legs'], kv, RISE, 'back')
        for p in s['solar'] + s['extra']:
            p['mm2'], p['n'] = cable_for(p['mw'], kv)
            p['km'] = max(DETOUR * km(pcc, p), 0.2)
            hold_voltage([p], kv, RISE)
    plan = {'pcc': pcc, 'kv': kv, 'sections': sections, 'battery_mw': sizes['battery_mw'], 'battery_mwh': sizes['battery_mwh']}
    flow = section_flows(plan, series)
    worst = max(float(np.abs(f).max()) for f in flow) / 0.95
    # with one transformer out its neighbour carries both sections, for the hours of a repair up to 20 % above its rating
    pairs = [flow[i] + flow[max(i - 1, 0) if i else 1] for i in range(count)]
    need = max(worst, max(float(np.abs(f).max()) for f in pairs) / 0.95 / 1.2)
    plan['trafo_mva'] = next((m for m in TRAFO_MVA if m >= need), None) or 10 * math.ceil(need / 10)
    plan['quantities'] = {
        'station_mva': count * plan['trafo_mva'],
        'plant_cables': [(p['km'], p['n'], p['mm2']) for s in sections for p in s['solar'] + s['extra']],
        'plant_bays': sum(p['n'] for s in sections for p in s['solar'] + s['extra']) + (count if sizes['battery_mw'] else 0),
        'backbone_cables': [(g['km'], g['n'], g['mm2']) for s in sections for f in s['feeders'] for g in f['legs']],
        'backbone_bays': sum(len(s['feeders']) for s in sections)
    }
    return plan


def at_hour(plan, series, h):
    """MW of every element in the hour h: {places: [(load, roof)], solar: share of its power, battery, ...}."""
    share = lambda k: float(series[k][h])
    potential = share('field')
    # what is not needed is curtailed at the solar farms first
    field = max(potential - share('curtailed'), 0.0) / potential if potential > 1e-6 else 0.0
    return {'field': field, 'potential': potential, 'battery': share('charge') - share('discharge'), 'series': {k: share(k) for k in series}}


def place_load(p, parts, h):
    return p['home'] * (parts['home'][h] + parts['cars'][h]) + p['house'] * parts['heat_pumps'][h] + p['work'] * (parts['business'][h] + parts['industry'][h] + parts['public'][h])


def section_flows(plan, series):
    """MW through the transformer of each section over the year, import positive."""
    farms = sum(p['mwp'] for s in plan['sections'] for p in s['solar']) or 1.0
    loads = sum(s['load'] for s in plan['sections']) or 1.0
    n = len(plan['sections'])
    others = sum(x['mw'] for s in plan['sections'] for x in s['extra']) or 1.0
    field = (series['field'] - series['curtailed']).clip(0)
    battery = (series['charge'] - series['discharge']) / n
    rest = series['load'] + series['heat'] - series['fixed'] - series['roof']
    extra = series['wind'] + series['biogas']
    return [rest * s['load'] / loads - field * sum(p['mwp'] for p in s['solar']) / farms + battery - extra * sum(x['mw'] for x in s['extra']) / others for s in plan['sections']]


# ---------------------------------------------------------------------------------------------- payload

def _cable(mm2):
    r, x, c, amps = CABLES[mm2]
    return {'r_ohm_per_km': r, 'x_ohm_per_km': x, 'c_nf_per_km': c, 'g_us_per_km': 0.0, 'max_i_ka': amps / 1000.0,
            'r0_ohm_per_km': 4 * r, 'x0_ohm_per_km': 3.5 * x, 'c0_nf_per_km': c}


def _trafo(mva, hv, mv):
    return {'sn_mva': mva, 'vn_hv_kv': hv, 'vn_lv_kv': mv, 'vkr_percent': 0.4, 'vk_percent': 12.0 if mva <= 16 else 14.0 if mva <= 31.5 else 16.0,
            'pfe_kw': 0.6 * mva, 'i0_percent': 0.1, 'vector_group': 'YNd11', 'tap_range': 8, 'tap_step_percent': 1.25}


def payload(plan, state, taps=None):
    """state: from operating(): MW of every place, plant and battery at one hour."""
    kv, hv, pcc = plan['kv'], plan['pcc']['kv'], plan['pcc']
    pl = Payload(50)
    taps = taps or {}
    top = pl.bus('mg_pcc', f'Connection point {hv:g} kV', hv, 'pcc')
    pl.add('External Grid0', 'mg_grid', 'Distribution operator', 'grid', bus=top, vm_pu=1.0, va_degree=0, s_sc_max_mva=pcc['s_sc_mva'], s_sc_min_mva=0.7 * pcc['s_sc_mva'],
           rx_max=0.1, rx_min=0.1, r0x0_max=0.1, x0x_max=1, r0x0_min=0.1, x0x_min=1, in_service=True)
    converter = dict(scaling=1, type='wye', k=1.1, rx=0.1, generator_type='current_source', lrc_pu=1.1, max_ik_ka=0, kappa=1.5, current_source=True, spectrum='defaultgen',
                     q_setpoint_mode='manual', reactive_capability_curve=False, curve_style='straightLineYValues', q_capability_curve_json='')
    n = len(plan['sections'])
    for i, s in enumerate(plan['sections'], 1):
        h = {'section': i - 1}
        bar = pl.bus(f'mg_bar_{i}', f'Busbar {i} {kv:g} kV', kv, 'bar', **h)
        name = f'mg_trafo_{i}'
        pl.trafo(name, f'Transformer {i} {plan["trafo_mva"]:g} MVA {hv:g}/{kv:g} kV', top, bar, _trafo(plan['trafo_mva'], hv, kv), 'trafo', control=BAR_PU, tap=taps.get(name, 0), **h)
        if plan['battery_mw'] > 0:
            mw, mwh = plan['battery_mw'] / n, plan['battery_mwh'] / n
            pl.add('Storage', f'mg_battery_{i}', f'Battery {i} {mw:.1f} MW / {mwh:.1f} MWh', 'battery', h, bus=bar, p_mw=round(state['battery'] / n, 4), q_mvar=0, sn_mva=round(mw / 0.95, 3),
                   scaling=1, type='storage', max_e_mwh=round(mwh, 3), min_e_mwh=0, soc_percent=50, max_p_mw=round(mw, 3), min_p_mw=round(-mw, 3),
                   max_q_mvar=round(0.33 * mw, 3), min_q_mvar=round(-0.33 * mw, 3), in_service=True, max_ik_ka=0, rx=0.1, current_source=True)
        for f_i, f in enumerate(s['feeders'], 1):
            at = bar
            for j, leg in enumerate(f['legs'], 1):
                p, tag = leg['to'], f'{i}_{f_i}_{j}'
                hint = {**h, 'feeder': f_i - 1, 'order': j - 1}
                bus = pl.bus(f'mg_place_{tag}', f'{p["name"]} {kv:g} kV', kv, 'place', **hint)
                pl.line(f'mg_cable_{tag}', f'Cable to {p["name"]} {leg["n"]}x3x{leg["mm2"]} mm² Al', at, bus, leg['km'], _cable(leg['mm2']), 'feeder', parallel=leg['n'], **hint)
                load, roof = state['places'][p['name']]
                pl.add('Load0', f'mg_load_{tag}', p['name'], 'load', hint, bus=bus, p_mw=round(load, 4), q_mvar=round(TAN_PHI * load, 4), const_z_percent=0, const_i_percent=0,
                       sn_mva=round(1.05 * p['peak'], 3), scaling=1, type='wye', in_service=True)
                if p['roof_mw'] > 0.005:
                    pl.add('Static Generator', f'mg_roof_{tag}', f'Roof solar {p["name"]} {p["roof_mw"]:.1f} MWp', 'roof', hint, bus=bus, p_mw=round(roof, 4), q_mvar=0, sn_mva=round(p['roof_mw'], 3), in_service=True, **converter)
                at = bus
        for k, p in enumerate(s['solar'] + s['extra'], 1):
            tag, hint = f'{i}_{k}', {**h, 'plant': k - 1}
            solar = 'mwp' in p
            bus = pl.bus(f'mg_plant_{tag}', f'{p["name"]} {kv:g} kV', kv, 'plant', **hint)
            pl.line(f'mg_plant_cable_{tag}', f'Cable to {p["name"]} {p["n"]}x3x{p["mm2"]} mm² Al', bar, bus, p['km'], _cable(p['mm2']), 'plant_line', parallel=p['n'], **hint)
            pl.add('Static Generator', f'mg_gen_{tag}', f'{p["name"]} {p["mwp"]:.1f} MWp' if solar else f'{p["name"]} {p["mw"]:.1f} MW', 'solar' if solar else 'gen', hint, bus=bus,
                   p_mw=round(state['plants'].get(p['name'], 0.0), 4), q_mvar=0, sn_mva=round(1.05 * p['mw'], 3), in_service=True, **converter)
        if i > 1:
            pl.add('Switch0', f'mg_coupler_{i - 1}', f'Coupler {i - 1}-{i}', 'coupler', h, bus=f'mg_bar_{i - 1}', element=bar, et='b', type='CB', closed=False, z_ohm=0)
    return pl


def operating(plan, parts, series, h, battery=True, sun=True):
    """MW of every element at the hour h of the year."""
    total = sum(p['mwp'] for s in plan['sections'] for p in s['solar'])
    now = at_hour(plan, series, h)
    out = {'battery': now['battery'] if battery else 0.0, 'places': {}, 'plants': {}}
    roof = float(series['fixed'][h] + series['roof'][h]) if sun else 0.0
    planned = float(parts['heat_pumps'][h])
    heat = float(series['heat'][h]) / planned if planned > 1e-9 and battery else 1.0
    for s in plan['sections']:
        for f in s['feeders']:
            for p in f['places']:
                load = place_load(p, parts, h) + (heat - 1.0) * p['house'] * planned
                out['places'][p['name']] = (load, roof * p['roof_share'])
        for p in s['solar']:
            out['plants'][p['name']] = now['potential'] * now['field'] * p['mwp'] / total if sun and total else 0.0
        for x in s['extra']:
            out['plants'][x['name']] = float(series[x['kind']][h]) * x['share'] if sun else 0.0
    return out


# ---------------------------------------------------------------------------------------------- load flow

class Grid:
    """The network of one plan in pandapower; the powers of an hour are set and the taps follow the voltage."""

    def __init__(self, plan, state):
        import pandapower as pp
        import pandapower_electrisim as el
        self.pp, self.plan = pp, plan
        data = payload(plan, state).dict()
        self.net = net = pp.create_empty_network(f_hz=50)
        self.bus = el.create_busbars(data, net)
        el.create_other_elements(data, net, None, self.bus)
        self.names = {e['name']: e['userFriendlyName'] for e in data.values()}

    def set(self, state):
        net = self.net
        for e in payload(self.plan, state).dict().values():
            table = {'Load0': net.load, 'Static Generator': net.sgen, 'Storage': net.storage}.get(e['typ'])
            if table is not None:
                i = table.index[table.name == e['name']][0]
                table.at[i, 'p_mw'] = float(e['p_mw'])
                table.at[i, 'q_mvar'] = float(e['q_mvar'])

    def run(self, state, out=None):
        """Load flow at one hour; out: number of the transformer out of service, its section is then supplied through the coupler."""
        net, pp = self.net, self.pp
        self.set(state)
        net.trafo['in_service'] = True
        net.trafo['tap_pos'] = 0
        net.switch['closed'] = False
        if out:
            net.trafo.loc[net.trafo.name == f'mg_trafo_{out}', 'in_service'] = False
            net.switch.loc[net.switch.name == f'mg_coupler_{max(out - 1, 1)}', 'closed'] = True
        for _ in range(12):
            pp.runpp(net, calculate_voltage_angles=False, init='flat', max_iteration=30)
            moved = False
            for i, t in net.trafo[net.trafo.in_service].iterrows():
                dv = float(net.res_bus.vm_pu.at[t.lv_bus]) - BAR_PU
                if abs(dv) > 0.65 * t.tap_step_percent / 100:
                    new = min(max(t.tap_pos + (round(dv / (t.tap_step_percent / 100)) or math.copysign(1, dv)), t.tap_min), t.tap_max)
                    if new != t.tap_pos:
                        net.trafo.at[i, 'tap_pos'] = new
                        moved = True
            if not moved:
                break
        return self.result()

    def result(self):
        net = self.net
        label = lambda table, i: self.names.get(table.name.at[i], str(table.name.at[i]))
        v = net.res_bus.vm_pu.drop(int(net.ext_grid.bus.iloc[0]))
        low, high = v.idxmin(), v.idxmax()
        line, trafo = net.res_line.loading_percent, net.res_trafo.loading_percent[net.trafo.in_service]
        g = net.res_ext_grid
        return {
            'p_mw': float(g.p_mw.sum()), 'q_mvar': float(g.q_mvar.sum()), 'u_min': float(v.min()), 'u_max': float(v.max()), 'u_min_at': label(net.bus, low), 'u_max_at': label(net.bus, high),
            'cable_pct': float(line.max()), 'cable_at': label(net.line, line.idxmax()), 'trafo_pct': float(trafo.max()), 'trafo_at': label(net.trafo, trafo.idxmax()),
            'losses_mw': float(net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()),
            'taps': {net.trafo.name.at[i]: int(net.trafo.tap_pos.at[i]) for i in net.trafo.index}
        }

    def short_circuit(self):
        """Highest three-phase current at the busbars (kA), IEC 60909 with all converters."""
        import pandapower.shortcircuit as sc
        net = self.net
        net.trafo['in_service'] = True
        net.switch['closed'] = False
        sc.calc_sc(net, fault='3ph', case='max', ip=False, ith=False)
        bars = [i for i, n in net.bus.name.items() if self.names.get(n, '').startswith('Busbar')]
        return float(net.res_bus_sc.ikss_ka.loc[bars].max())


def check(plan, parts, series):
    """Load flows of the critical hours: [{key, name, hour, state, result}] and the short-circuit current."""
    generation = (series['field'] + series['fixed'] + series['roof'] + series['wind'] + series['biogas'] - series['curtailed'])
    demand = series['load'] + series['heat']
    hours = [('import', 'Highest import from the grid', int(np.argmax(series['import'])), {}), ('export', 'Highest export to the grid', int(np.argmax(series['export'])), {}),
             ('generation', 'Highest local generation', int(np.argmax(generation)), {}),
             ('backup', 'Highest demand without sun and battery', int(np.argmax(demand)), {'battery': False, 'sun': False})]
    states = [(k, name, h, operating(plan, parts, series, h, **kw)) for k, name, h, kw in hours]
    grid = Grid(plan, states[0][3])
    out = []
    for k, name, h, state in states:
        out.append({'key': k, 'name': name, 'hour': h, 'state': state, 'result': grid.run(state)})
    k, name, h, state = states[0]
    out.append({'key': 'outage', 'name': 'Highest import, one transformer out', 'hour': h, 'state': state, 'result': grid.run(state, out=1)})
    try:
        ik = grid.short_circuit()
    except Exception as exc:                        # the study goes on without it
        print(f'Microgrid design: short circuit not calculated: {exc}')
        ik = None
    return out, ik
