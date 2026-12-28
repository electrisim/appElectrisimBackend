"""Unit commitment: which generators run in which hour, at the lowest cost.

Mixed-integer linear program (HiGHS): output, on/off state and starts of every unit per hour, with
minimum up and down times, ramps, start costs, spinning reserve and, on request, the ratings of the
lines and transformers through a linear network model.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .common import Result, StudyError, fmt, number, plural, text_rows
from .dcmodel import DcModel
from .n2_contingency import _rating_mva

LOAD_SHAPE = [0.66, 0.62, 0.60, 0.59, 0.60, 0.65, 0.75, 0.86, 0.93, 0.96, 0.97, 0.98, 0.97, 0.96, 0.94, 0.93, 0.95, 0.99, 1.00, 0.98, 0.94, 0.87, 0.78, 0.71]
SOLAR = [0, 0, 0, 0, 0, 0.02, 0.10, 0.25, 0.45, 0.65, 0.80, 0.92, 0.95, 0.90, 0.78, 0.60, 0.40, 0.20, 0.06, 0, 0, 0, 0, 0]


def _profile(text, default, hours, name):
    values = [number(v) for v in str(text or '').replace(';', ' ').replace(',', ' ').split()]
    if not values:
        return [default[h % len(default)] for h in range(hours)]
    if any(v is None for v in values):
        raise StudyError(f'The {name} must be numbers separated by spaces (one per hour, 1 = the value in the diagram).')
    return [values[h % len(values)] for h in range(hours)]


def _units(ctx):
    net = ctx.net
    typed = {}
    for row in text_rows(ctx.params.get('units'), ('name', 'pmin', 'pmax', 'cost', 'noload', 'start', 'up', 'down', 'ramp', 'energy')):
        if row['name'].lower() in ('name', 'generator', 'unit') and number(row['pmax']) is None:
            continue
        hit = next(((t, ctx.find(t, row['name'])) for t in ('gen', 'ext_grid', 'sgen') if ctx.find(t, row['name']) is not None), None)
        if hit is None:
            raise StudyError(f"Unit '{row['_line']}': there is no generator or External Grid called '{row['name']}'.")
        typed[(hit[0], int(hit[1]))] = row
    units, assumed = [], []
    for table in ('gen', 'ext_grid', 'sgen'):
        df = net[table]
        for i in df.index[df.in_service.astype(bool)] if len(df) else []:
            row = typed.get((table, int(i)))
            if table == 'sgen' and row is None:
                continue

            def value(key, default):
                got = number(row[key]) if row else None
                return default if got is None else got
            p = float(df.p_mw.at[i]) if 'p_mw' in df else 0.0
            top = [number(df[c].at[i]) for c in ('max_p_mw', 'sn_mva') if c in df]
            pmax = value('pmax', next((t for t in top if t and t > 0), abs(p) if table != 'ext_grid' else None))
            if table == 'ext_grid' and pmax is None:
                pmax = ctx.num('import_max_mw', 1e4, 0)
            if not pmax or pmax <= 0:
                raise StudyError(f"{ctx.name(table, i)} has no maximum power. Enter it in the table of units.")
            low = number(df['min_p_mw'].at[i]) if 'min_p_mw' in df else None
            pmin = value('pmin', max(0.0, low) if low is not None else 0.0)
            cost = value('cost', None)
            if cost is None and len(net.poly_cost):
                hit = net.poly_cost[(net.poly_cost.et == table) & (net.poly_cost.element == i)]
                cost = float(hit.cp1_eur_per_mw.iloc[0]) if len(hit) else None
            if cost is None:
                cost = ctx.num('import_price', 90.0) if table == 'ext_grid' else 50.0
                if table != 'ext_grid':
                    assumed.append(ctx.name(table, i))
            if pmin > pmax:
                raise StudyError(f'{ctx.name(table, i)}: the minimum power is above the maximum.')
            units.append({'table': table, 'idx': int(i), 'name': ctx.name(table, i), 'bus': int(df.bus.at[i]), 'pmin': pmin, 'pmax': pmax, 'cost': cost,
                          'noload': value('noload', 0.0), 'start': value('start', 0.0), 'up': int(value('up', 1)), 'down': int(value('down', 1)), 'ramp': value('ramp', math.inf), 'energy': value('energy', None),
                          'always': table == 'ext_grid' and row is None})
    return units, assumed


def _batteries(ctx):
    out = []
    for row in text_rows(ctx.params.get('batteries'), ('name', 'mw', 'mwh', 'efficiency', 'start')):
        mw, mwh = number(row['mw']), number(row['mwh'])
        if not mw or not mwh:
            if not out and mw is None:
                continue
            raise StudyError(f"Battery '{row['_line']}': write the name, MW and MWh.")
        i = ctx.find('storage', row['name']) if len(ctx.net.storage) else None
        bus = int(ctx.net.storage.bus.at[i]) if i is not None else ctx.find('bus', row['name'])
        out.append({'name': row['name'], 'mw': mw, 'mwh': mwh, 'eta': (number(row['efficiency']) or 90.0) / 100, 'start': (number(row['start']) if number(row['start']) is not None else 50.0) / 100, 'bus': bus})
    return out


def solve(units, load, wind, reserve, flow_rows=(), unserved_cost=5000.0, time_limit=40.0, batteries=()):
    """Returns (status, P[unit, hour], on[unit, hour], curtailed[hour], unserved[hour], cost).

    With batteries their output (discharge minus charge, MW) follows as a seventh value [battery, hour].
    A flow row may carry the weights of the batteries as a seventh entry.
    """
    n, hours = len(units), len(load)
    size = n * hours
    # order of the variables: p, on, start, curtailed renewable, unserved load
    p0, u0, s0, c0, x0 = 0, size, 2 * size, 3 * size, 3 * size + hours
    b0 = x0 + hours              # per battery and hour: charge, discharge, energy
    n_b = len(batteries)
    total = b0 + 3 * n_b * hours
    cost = np.zeros(total)
    low, high = np.zeros(total), np.full(total, np.inf)
    integer = np.zeros(total)
    rows, lower, upper = [], [], []

    def add(entries, lo, hi):
        rows.append(entries)
        lower.append(lo)
        upper.append(hi)
    for g, unit in enumerate(units):
        for h in range(hours):
            p, u, s = p0 + g * hours + h, u0 + g * hours + h, s0 + g * hours + h
            cost[p], cost[u], cost[s] = unit['cost'], unit['noload'], unit['start']
            high[p], high[u], high[s] = unit['pmax'], 1, 1
            integer[u] = 1
            if unit['always']:
                low[u] = 1
            add({p: 1, u: -unit['pmax']}, -np.inf, 0)
            add({p: 1, u: -unit['pmin']}, 0, np.inf)
            if h:
                add({s: 1, u: -1, u - 1: 1}, 0, np.inf)
                if math.isfinite(unit['ramp']):
                    # a unit that starts or stops may move to or from its minimum
                    jump = max(unit['ramp'], unit['pmin'])
                    add({p: 1, p - 1: -1, u - 1: jump - unit['ramp']}, -np.inf, jump)
                    add({p - 1: 1, p: -1, u: jump - unit['ramp']}, -np.inf, jump)
                for later in range(h + 1, min(hours, h + unit['up'])):
                    add({u: 1, u - 1: -1, u0 + g * hours + later: -1}, -np.inf, 0)
                for later in range(h + 1, min(hours, h + unit['down'])):
                    add({u - 1: 1, u: -1, u0 + g * hours + later: 1}, -np.inf, 1)
    for b, item in enumerate(batteries):
        first = b0 + 3 * b * hours
        for h in range(hours):
            charge, discharge, energy = first + h, first + hours + h, first + 2 * hours + h
            high[charge], high[discharge], high[energy] = item['mw'], item['mw'], item['mwh']
            cost[charge] = cost[discharge] = 1e-3          # no idle circling of energy
            before = {energy - 1: -1} if h else {}
            initial = 0.0 if h else item['start'] * item['mwh']
            side = math.sqrt(item['eta'])
            add({energy: 1, **before, charge: -side, discharge: 1 / side}, initial, initial)
        low[first + 3 * hours - 1] = item['start'] * item['mwh']         # as full at the end as at the start
    for g, unit in enumerate(units):
        if unit.get('energy') is not None:       # hydro: only so much water for the whole period
            add({p0 + g * hours + h: 1 for h in range(hours)}, -np.inf, unit['energy'])
    for h in range(hours):
        high[c0 + h], high[x0 + h] = max(0.0, wind[h]), max(0.0, load[h])
        cost[x0 + h] = unserved_cost
        stored = {k: v for b in range(n_b) for k, v in ((b0 + 3 * b * hours + h, -1), (b0 + (3 * b + 1) * hours + h, 1))}
        add({**{p0 + g * hours + h: 1 for g in range(n)}, c0 + h: -1, x0 + h: 1, **stored}, load[h] - wind[h], load[h] - wind[h])
        if reserve > 0:
            entries = {}
            for g, unit in enumerate(units):
                entries[u0 + g * hours + h] = unit['pmax']
                entries[p0 + g * hours + h] = -1
            add({**entries, x0 + h: 1}, reserve * load[h], np.inf)
    for h, weights, w_curtail, w_unserved, lo, hi, *w_battery in flow_rows:
        entries = {p0 + g * hours + h: w for g, w in enumerate(weights) if abs(w) > 1e-9}
        entries[c0 + h] = w_curtail
        entries[x0 + h] = w_unserved
        for b, w in enumerate(w_battery[0] if w_battery else []):
            entries[b0 + 3 * b * hours + h], entries[b0 + (3 * b + 1) * hours + h] = -w, w
        add(entries, lo, hi)
    r = [k for k, entries in enumerate(rows) for _ in entries]
    c = [j for entries in rows for j in entries]
    d = [v for entries in rows for v in entries.values()]
    matrix = coo_matrix((d, (r, c)), shape=(len(rows), total)).tocsr()
    out = milp(cost, constraints=LinearConstraint(matrix, lower, upper), integrality=integer, bounds=Bounds(low, high), options={'time_limit': time_limit, 'mip_rel_gap': 1e-4})
    if out.x is None:
        return (out, None, None, None, None, None) + ((None,) if n_b else ())
    x = out.x
    answer = (out, x[p0:u0].reshape(n, hours), np.round(x[u0:s0]).reshape(n, hours), x[c0:x0], x[x0:b0], float(out.fun))
    if n_b:
        block = x[b0:].reshape(n_b, 3, hours)
        answer += (block[:, 1] - block[:, 0],)
    return answer


def run(ctx):
    ctx.require_network('Unit commitment')
    converters = ctx.fix_converters()
    net = ctx.net
    hours = int(ctx.num('hours', 24, 1, 72))
    units, assumed = _units(ctx)
    if not units:
        raise StudyError('There is no generator or External Grid in service.')
    typed = {(u['table'], u['idx']) for u in units}
    demand = {}
    for t, column in (('load', 'p_mw'),):
        for i in net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else []:
            demand[int(net[t].bus.at[i])] = demand.get(int(net[t].bus.at[i]), 0.0) + float(net[t][column].at[i] * net[t].scaling.at[i])
    renewable = {}
    for i in net.sgen.index[net.sgen.in_service.astype(bool)] if len(net.sgen) else []:
        if ('sgen', int(i)) not in typed:
            renewable[int(net.sgen.bus.at[i])] = renewable.get(int(net.sgen.bus.at[i]), 0.0) + float(net.sgen.p_mw.at[i] * net.sgen.scaling.at[i])
    peak, green = sum(demand.values()), sum(renewable.values())
    if peak <= 0:
        raise StudyError('There is no load in service.')
    load_shape = _profile(ctx.params.get('load_profile'), LOAD_SHAPE, hours, 'load profile')
    default_green = SOLAR if ctx.text('renewable', 'constant') == 'solar' else [1.0]
    green_shape = _profile(ctx.params.get('renewable_profile'), default_green, hours, 'renewable profile')
    load, wind = [peak * f for f in load_shape], [green * f for f in green_shape]
    reserve = ctx.num('reserve_percent', 5.0, 0, 100) / 100

    batteries = _batteries(ctx)
    flow_rows, model = [], None
    if ctx.flag('network', True):
        model = DcModel(ctx)
        positions = [model.bus_pos(u['bus']) for u in units]
        branches = [(t, int(i), model.row(t, i), _rating_mva(net, t, i)) for t in ('line', 'trafo') for i in net[t].index if model.row(t, i) is not None]
        rows = [b[2] for b in branches]
        ratings = np.array([b[3] for b in branches]) * ctx.num('max_loading_percent', 100.0, 1) / 100
        ptdf = model.ptdf[rows]
        if ctx.flag('n1', False):
            # every branch once more for every outage: its flow is a fixed mix of the intact flows
            extra, limit, names = [ptdf], [ratings], list(branches)
            for out in branches:
                column = model.lodf_column(out[2])
                if column is None:
                    continue
                keep = [n for n, k in enumerate(rows) if k != out[2] and abs(column[k]) > 1e-3]
                extra.append(ptdf[keep] + column[[rows[n] for n in keep]][:, None] * model.ptdf[out[2]][None, :])
                limit.append(ratings[keep])
                names += [branches[n][:2] + (None, None, out) for n in keep]
            ptdf, ratings, branches = np.vstack(extra), np.concatenate(limit), names
        at_units = ptdf[:, positions]
        lost = [b['name'] for b in batteries if b['bus'] is None or model.bus_pos(b['bus']) is None]
        if lost:
            raise StudyError(f"Battery '{lost[0]}' needs a place in the network: use the name of a Storage element or of a bus.")
        at_batteries = ptdf[:, [model.bus_pos(b['bus']) for b in batteries]] if batteries else np.zeros((len(ptdf), 0))

        def bus_flow(values):
            out = np.zeros(len(ptdf))
            for b, mw in values.items():
                if model.bus_pos(b) is not None:
                    out += ptdf[:, model.bus_pos(b)] * mw
            return out
        load_flow, green_flow = bus_flow(demand), bus_flow(renewable)
    added = set()
    for _ in range(8):
        out, power, on, curtailed, unserved, cost, *more = solve(units, load, wind, reserve, flow_rows, time_limit=25.0, batteries=batteries)
        stored = more[0] if more and more[0] is not None else np.zeros((0, hours))
        if power is None:
            raise StudyError('No schedule meets the demand, the reserve and the minimum powers. Raise the maximum power, lower the reserve or the minimum powers.')
        if model is None:
            break
        new = 0
        for h in range(hours):
            green_now = green_flow * green_shape[h] * (1 - (curtailed[h] / wind[h] if wind[h] > 0 else 0))
            load_now = load_flow * load_shape[h] * (1 - unserved[h] / load[h])
            flow = at_units @ power[:, h] + green_now - load_now + (at_batteries @ stored[:, h] if batteries else 0.0)
            for k in np.nonzero(np.abs(flow) > ratings * 1.001 + 1e-6)[0]:
                if (int(k), h) in added:
                    continue
                added.add((int(k), h))
                new += 1
                rest = green_flow[k] * green_shape[h] - load_flow[k] * load_shape[h]
                flow_rows.append((h, at_units[k], -green_flow[k] * green_shape[h] / wind[h] if wind[h] > 0 else 0.0,
                                  load_flow[k] * load_shape[h] / load[h] if load[h] > 0 else 0.0, -ratings[k] - rest, ratings[k] - rest, at_batteries[k]))
        if not new:
            break
    result = Result('Unit Commitment')
    result.note(converters)
    missing = float(sum(unserved))
    energy = float(sum(load))
    spill = float(sum(curtailed))
    real_cost = cost - 5000.0 * missing
    if missing > 1e-3:
        result.verdict('bad', f'{fmt(missing, 1)} MWh of the demand cannot be supplied.', 'The units or the lines are too small in some hours.')
    else:
        result.verdict('good', f'The cheapest schedule costs {fmt(real_cost, 0)} for {hours} hours, {fmt(real_cost / energy, 2)} per MWh.',
                       f"{plural(int(sum(((on[g, 1:] - on[g, :-1]) > 0).sum() for g in range(len(units)))), 'start')}" + (f', {fmt(spill, 1)} MWh of renewable energy curtailed.' if spill > 1e-3 else '.'))
    result.tile(fmt(real_cost, 0), 'total cost')
    result.tile(f'{fmt(energy, 1)} MWh', 'demand')
    result.tile(f'{fmt(spill, 1)} MWh', 'renewables curtailed')
    if model is not None:
        busy = sorted({branches[k][:2] for k, _h in added})
        result.tile(len(busy), 'lines and transformers that limit the schedule')
        if busy:
            if ctx.flag('n1', False):
                result.note('The limits hold after any single line or transformer outage as well.')
            result.note('At their limit in some hours: ' + ', '.join(ctx.name(*b) for b in busy[:12]) + '.')
    x = list(range(1, hours + 1))
    shown = sorted(range(len(units)), key=lambda g: -power[g].sum())[:7]
    series = [{'name': 'Demand', 'x': x, 'y': load, 'bold': True}] + [{'name': units[g]['name'], 'x': x, 'y': power[g].tolist()} for g in shown]
    if green > 0:
        series.append({'name': 'Static generators', 'x': x, 'y': [w - c for w, c in zip(wind, curtailed)]})
    for item, output in zip(batteries, stored):
        series.append({'name': f"{item['name']} (battery)", 'x': x, 'y': output.tolist()})
    result.chart('Schedule', series, 'Hour', 'MW', kind='step', note='Batteries: positive when they discharge.' if batteries else '')
    if batteries:
        result.table('Batteries', [('name', 'Battery'), ('mw', 'MW', 2), ('mwh', 'MWh', 2), ('out', 'Discharged (MWh)', 1), ('in', 'Charged (MWh)', 1), ('cycles', 'Full cycles', 2)],
                     [{'name': b['name'], 'mw': b['mw'], 'mwh': b['mwh'], 'out': float(np.maximum(o, 0).sum()), 'in': float(np.maximum(-o, 0).sum()), 'cycles': float(np.maximum(o, 0).sum()) / b['mwh']} for b, o in zip(batteries, stored)])
    result.table('Units', [('name', 'Unit'), ('pmin', 'Min (MW)', 1), ('pmax', 'Max (MW)', 1), ('cost', 'Cost per MWh', 2), ('hours', 'Hours on', 0), ('starts', 'Starts', 0), ('energy', 'Energy (MWh)', 1), ('total', 'Cost', 0)],
                 [{'name': u['name'], 'pmin': u['pmin'], 'pmax': u['pmax'], 'cost': u['cost'], 'hours': int(on[g].sum()), 'starts': int(((on[g, 1:] - on[g, :-1]) > 0).sum()), 'energy': float(power[g].sum()),
                   'total': float(power[g].sum() * u['cost'] + on[g].sum() * u['noload'] + ((on[g, 1:] - on[g, :-1]) > 0).sum() * u['start']), **ctx.row_ref(u['table'], u['idx'])} for g, u in enumerate(units)])
    result.table('Hour by hour', [('hour', 'Hour', 0), ('load', 'Demand (MW)', 1)] + [(f'u{g}', units[g]['name'], 1) for g in shown] + [('spill', 'Curtailed (MW)', 1), ('missing', 'Not supplied (MW)', 1)],
                 [{'hour': h + 1, 'load': load[h], **{f'u{g}': float(power[g, h]) for g in shown}, 'spill': float(curtailed[h]), 'missing': float(unserved[h]), '_tone': 'bad' if unserved[h] > 1e-3 else None} for h in range(hours)])
    if assumed:
        result.note('No cost given, 50 per MWh used: ' + ', '.join(assumed[:12]) + '.')
    result.note('Units that run in the first hour are taken as already running: no start cost.', f'Spinning reserve: {100 * reserve:g} % of the demand.',
                'Linear network model without losses. Static generators follow their profile and may be curtailed at no cost, unless they are listed as units.')
    return result.done(cost=real_cost)
