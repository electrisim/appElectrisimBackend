"""Reliability of supply: SAIFI, SAIDI, CAIDI, ASAI and energy not supplied.

Each line, transformer and bus fails in turn. The breakers around the fault open, so everything
that hung on them loses supply; after the switching time the fault is isolated by the nearest
switches and the healthy parts come back, over tie switches too when the network can carry them;
the rest waits for the repair.
"""
from __future__ import annotations

from collections import defaultdict

from .common import Result, StudyError, fmt, number, text_rows

HOURS = 8760.0
TRANSMISSION_KV = 60.0


class _Topology:
    """Buses joined by branches; a branch end may hold a breaker or another switch."""

    def __init__(self, ctx, protection, isolation):
        net = ctx.net
        self.net = net
        self.branches = {}      # (table, idx) -> list of buses
        for table, columns in (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus')), ('trafo3w', ('hv_bus', 'mv_bus', 'lv_bus')),
                               ('impedance', ('from_bus', 'to_bus'))):
            for i in net[table].index[net[table].in_service.astype(bool)] if len(net[table]) else []:
                self.branches[(table, int(i))] = [int(net[table].at[i, c]) for c in columns]
        self.sources = {b for b in ctx.slack_buses()}
        self.switch = {}        # ('end', branch, bus) or ('bb', idx) -> {breaker, closed}
        self.couplers = {}      # idx -> (bus, bus)
        kinds = {'l': 'line', 't': 'trafo', 't3': 'trafo3w'}
        for s in net.switch.index:
            row = net.switch.loc[s]
            breaker = str(row.type or 'CB').upper() == 'CB'
            if row.et == 'b':
                self.couplers[int(s)] = (int(row.bus), int(row.element))
                self.switch[('bb', int(s))] = {'breaker': breaker, 'closed': bool(row.closed)}
            else:
                branch = (kinds[row.et], int(row.element))
                if branch in self.branches:
                    key = ('end', branch, int(row.bus))
                    old = self.switch.get(key)
                    self.switch[key] = {'breaker': breaker or bool(old and old['breaker']), 'closed': bool(row.closed) and (old is None or old['closed'])}
        drawn_breakers = any(s['breaker'] for s in self.switch.values())
        self.any_switch = bool(self.switch)
        self.protection = protection if protection != 'auto' else ('drawn' if drawn_breakers else 'typical')
        if self.protection in ('every', 'typical'):
            # Nothing drawn: transmission lines have a breaker at both ends, a distribution feeder one at its start.
            for branch, buses in self.branches.items():
                if self.protection == 'typical' and any(float(net.bus.vn_kv.at[b]) < TRANSMISSION_KV for b in buses):
                    continue
                for b in buses:
                    old = self.switch.get(('end', branch, b), {'closed': True})
                    self.switch[('end', branch, b)] = {'breaker': True, 'closed': old['closed']}
        if self.protection in ('feeder', 'typical'):
            # a breaker at the first branch end seen from every source, and at the lower side of the transformers there
            heads = set(self.sources)
            for branch, buses in self.branches.items():
                if branch[0] != 'line' and set(buses) & self.sources:
                    heads |= set(buses)
            for branch, buses in self.branches.items():
                for b in buses:
                    if b in heads:
                        old = self.switch.get(('end', branch, b), {'closed': True})
                        self.switch[('end', branch, b)] = {'breaker': True, 'closed': old['closed']}
        if isolation == 'every':
            for branch, buses in self.branches.items():
                for b in buses:
                    self.switch.setdefault(('end', branch, b), {'breaker': False, 'closed': True})

    def edges(self, state):
        """Links between nodes (buses and branches). ``state(key, switch)`` says whether a switch conducts."""
        for branch, buses in self.branches.items():
            for b in buses:
                s = self.switch.get(('end', branch, b))
                if s is None or state(('end', branch, b), s):
                    yield branch, b
        for i, (a, b) in self.couplers.items():
            if state(('bb', i), self.switch[('bb', i)]):
                yield a, b

    @staticmethod
    def reach(starts, links, blocked=frozenset()):
        graph = defaultdict(list)
        for a, b in links:
            graph[a].append(b)
            graph[b].append(a)
        seen = {s for s in starts if s not in blocked}
        stack = list(seen)
        while stack:
            for other in graph[stack.pop()]:
                if other not in seen and other not in blocked:
                    seen.add(other)
                    stack.append(other)
        return seen


def _rates(ctx, topo):
    """(table, idx) -> (failures per year, repair hours)."""
    net = ctx.net
    line_rate, cable_rate = ctx.num('line_rate', 5.0, 0), ctx.num('cable_rate', 3.0, 0)
    trafo_rate, bus_rate = ctx.num('trafo_rate', 0.005, 0), ctx.num('bus_rate', 0.0, 0)
    line_repair, trafo_repair = ctx.num('line_repair', 5.0, 0), ctx.num('trafo_repair', 48.0, 0)
    cable_repair, bus_repair = ctx.num('cable_repair', 12.0, 0), ctx.num('bus_repair', 6.0, 0)
    out = {}
    for table, i in topo.branches:
        if table == 'line':
            row = net.line.loc[i]
            cable = str(row.type).lower() in ('cs', 'cable')
            out[(table, i)] = ((cable_rate if cable else line_rate) / 100.0 * float(row.length_km), cable_repair if cable else line_repair)
        elif table in ('trafo', 'trafo3w'):
            out[(table, i)] = (trafo_rate, trafo_repair)
        else:
            out[(table, i)] = (0.0, 0.0)
    for b in net.bus.index[net.bus.in_service.astype(bool)]:
        out[('bus', int(b))] = (bus_rate, bus_repair)
    for row in text_rows(ctx.params.get('element_rates'), ('element', 'rate', 'repair')):
        hit = next(((t, ctx.find(t, row['element'])) for t in ('line', 'trafo', 'trafo3w', 'bus') if ctx.find(t, row['element']) is not None), None)
        if hit is None:
            raise StudyError(f"Failure data '{row['_line']}': there is no element called '{row['element']}'.")
        rate, repair = number(row['rate']), number(row['repair'])
        key = (hit[0], int(hit[1]))
        if rate is None:
            raise StudyError(f"Failure data '{row['_line']}': the failures per year are missing.")
        out[key] = (rate, repair if repair is not None else out.get(key, (0, line_repair))[1])
    return out


def _load_points(ctx):
    """bus -> [name, MW, customers, ref] per load."""
    net = ctx.net
    customers = {}
    for row in text_rows(ctx.params.get('customers'), ('load', 'number')):
        idx, count = ctx.find('load', row['load']), number(row['number'])
        if idx is None or count is None:
            raise StudyError(f"Customers '{row['_line']}': write the name of a load and its number of customers.")
        customers[idx] = count
    points = []
    for i in net.load.index[net.load.in_service.astype(bool)] if len(net.load) else []:
        mw = float(net.load.p_mw.at[i] * net.load.scaling.at[i])
        points.append({'name': ctx.name('load', i), 'bus': int(net.load.bus.at[i]), 'mw': mw, 'customers': customers.get(i, 1.0 if not customers else 0.0),
                       **ctx.row_ref('load', i)})
    for i in net.asymmetric_load.index[net.asymmetric_load.in_service.astype(bool)] if len(net.asymmetric_load) else []:
        row = net.asymmetric_load.loc[i]
        points.append({'name': ctx.name('asymmetric_load', i), 'bus': int(row.bus), 'mw': float((row.p_a_mw + row.p_b_mw + row.p_c_mw) * row.scaling),
                       'customers': 1.0 if not customers else 0.0, **ctx.row_ref('asymmetric_load', i)})
    return points, bool(customers)


def _second_order(ctx, topo, rates, normal, points, load_factor):
    """Overlapping failures and stuck breakers. Adds to the load points; returns [(name, rate, customer hours, MWh)]."""
    out = []
    if ctx.flag('second_failures', False):
        items = [(e, r, h) for e, (r, h) in rates.items() if r > 0 and h > 0 and (e if e[0] != 'bus' else e[1]) in normal]
        if len(items) > 120:
            raise StudyError(f'{len(items)} elements are too many for second failures. Leave that option out.')
        alive = {e: topo.reach(topo.sources, topo.edges(lambda key, s: True), blocked=topo.reach([e if e[0] != 'bus' else e[1]], topo.edges(lambda key, s: False))) for e, _r, _h in items}
        rate_sum = hours_sum = energy = 0.0
        for x, (e, r1, h1) in enumerate(items):
            for f, r2, h2 in items[x + 1:]:
                zone = topo.reach([e if e[0] != 'bus' else e[1], f if f[0] != 'bus' else f[1]], topo.edges(lambda key, s: False))
                left = topo.reach(topo.sources, topo.edges(lambda key, s: True), blocked=zone)
                hit = [p for p in points if p['bus'] not in left and p['bus'] in alive[e] and p['bus'] in alive[f]]
                if not hit:
                    continue
                rate, hours = r1 * r2 * (h1 + h2) / HOURS, h1 * h2 / (h1 + h2)
                rate_sum += rate
                for p in hit:
                    p['rate'] += rate
                    p['hours'] += rate * hours
                    hours_sum += rate * hours * p['customers']
                    energy += rate * hours * p['mw'] * load_factor
        out.append(('Second failure during a repair', rate_sum, hours_sum, energy))
    stuck = ctx.num('breaker_failure_percent', 0.0, 0, 100) / 100
    if stuck:
        manual = ctx.num('switching_h', 1.0, 0)
        rate_sum = hours_sum = energy = 0.0
        for e, (r, h) in rates.items():
            node = e if e[0] != 'bus' else e[1]
            if r <= 0 or node not in normal:
                continue
            zone = topo.reach([node], topo.edges(lambda key, s: s['closed'] and not s['breaker']))
            live = topo.reach(topo.sources, topo.edges(lambda key, s: s['closed']), blocked=zone)
            trips = [k for k, s in topo.switch.items() if s['closed'] and s['breaker'] and sum(n in zone for n in ((k[1], k[2]) if k[0] == 'end' else topo.couplers[k[1]])) == 1]
            for k in trips:
                wide = topo.reach([node], topo.edges(lambda key, s, k=k: s['closed'] and (not s['breaker'] or key == k)))
                left = topo.reach(topo.sources, topo.edges(lambda key, s: s['closed']), blocked=wide)
                hit = [p for p in points if p['bus'] not in left and p['bus'] in live]
                rate = r * stuck
                rate_sum += rate if hit else 0
                for p in hit:
                    p['rate'] += rate
                    p['hours'] += rate * min(manual, h)
                    hours_sum += rate * min(manual, h) * p['customers']
                    energy += rate * min(manual, h) * p['mw'] * load_factor
        out.append(('A breaker fails to open', rate_sum, hours_sum, energy))
    return out


def run(ctx):
    ctx.require_network('Reliability analysis')
    task = ctx.text('task', 'indices')
    if task != 'indices':
        from . import restoration
        return {'restoration': restoration.plan, 'reclosers': restoration.reclosers}.get(task, restoration.remote_switches)(ctx)
    net = ctx.net
    ctx.solve()
    topo = _Topology(ctx, ctx.text('protection', 'auto'), ctx.text('isolation', 'drawn'))
    points, known_customers = _load_points(ctx)
    if not points:
        raise StudyError('There are no loads in service, so there is nobody to interrupt.')
    rates = _rates(ctx, topo)
    switching = ctx.num('switching_h', 1.0, 0)
    ties = ctx.flag('use_ties', True)
    check = ctx.flag('check_backfeed', True)
    vmin, load_max = ctx.num('min_vm_pu', 0.9), ctx.num('max_loading_percent', 100.0)
    normal = topo.reach(topo.sources, topo.edges(lambda key, s: s['closed']))
    points = [p for p in points if p['bus'] in normal]
    if not points:
        raise StudyError('No load is connected to an External Grid.')
    load_factor = ctx.num('load_factor', 1.0, 0.01, 1.0)
    for p in points:
        p.update(rate=0.0, hours=0.0)
    causes, refused = [], []

    def backfeed_ok(isolated, restored_by_tie, opened):
        """AC load flow of the switched network: the tie switches closed, the faulted zone out."""
        saved = {t: net[t].in_service.copy() for t in ('line', 'trafo', 'trafo3w', 'bus') if len(net[t])}
        saved_switch = net.switch.closed.copy()
        try:
            for node in isolated:
                table, i = node if isinstance(node, tuple) else ('bus', node)
                if table in saved:
                    net[table].at[i, 'in_service'] = False
            for s in net.switch.index:
                net.switch.at[s, 'closed'] = s not in opened
            if not ctx.try_solve():
                return False
            low = [b for b in restored_by_tie if not isinstance(b, tuple) and not float(net.res_bus.vm_pu.at[b]) >= vmin]
            return not low and all(value <= load_max for *_, value in ctx.branch_loadings())
        finally:
            for t, column in saved.items():
                net[t]['in_service'] = column
            net.switch['closed'] = saved_switch

    for element, (rate, repair) in rates.items():
        if rate <= 0:
            continue
        node = element if element[0] != 'bus' else element[1]
        if node not in normal:
            continue
        # 1. the breakers around the fault open
        zone = topo.reach([node], topo.edges(lambda key, s: s['closed'] and not s['breaker']))
        alive = topo.reach(topo.sources, topo.edges(lambda key, s: s['closed']), blocked=zone)
        hit = [p for p in points if p['bus'] not in alive]
        if not hit:
            causes.append({'element': element, 'rate': rate, 'ci': 0.0, 'cmi': 0.0, 'ens': 0.0})
            continue
        # 2. the nearest switches isolate the fault, the rest is switched back on
        isolated = topo.reach([node], topo.edges(lambda key, s: False))
        back = topo.reach(topo.sources, topo.edges(lambda key, s: s['closed']), blocked=isolated)
        if ties:
            more = topo.reach(topo.sources, topo.edges(lambda key, s: True), blocked=isolated)
            by_tie = more - back
            if by_tie and any(p['bus'] in by_tie for p in hit):
                opened = {i for i, (a, b) in topo.couplers.items() if a in isolated or b in isolated}
                if not check or backfeed_ok(isolated, by_tie, opened):
                    back = more
                else:
                    refused.append(element)
        ci = cmi = ens = 0.0
        for p in hit:
            hours = min(switching, repair) if p['bus'] in back else repair
            p['rate'] += rate
            p['hours'] += rate * hours
            ci += rate * p['customers']
            cmi += rate * hours * p['customers']
            ens += rate * hours * p['mw'] * load_factor
        causes.append({'element': element, 'rate': rate, 'ci': ci, 'cmi': cmi, 'ens': ens})

    extra = _second_order(ctx, topo, rates, normal, points, load_factor)
    total = sum(p['customers'] for p in points)
    if total <= 0:
        raise StudyError('The loads listed under customers are not connected, so the indices cannot be calculated.')
    saifi = sum(p['rate'] * p['customers'] for p in points) / total
    saidi = sum(p['hours'] * p['customers'] for p in points) / total
    ens = sum(p['hours'] * p['mw'] for p in points) * load_factor
    caidi = saidi / saifi if saifi else 0.0
    asai = 1 - saidi / HOURS
    result = Result('Reliability of Supply')
    who = 'customer' if known_customers else 'load'
    result.verdict('info', f'On average a {who} is interrupted {fmt(saifi, 3)} times and {fmt(saidi, 2)} hours a year.',
                   f'Energy not supplied: {fmt(ens, 2)} MWh a year. Supply is available {fmt(100 * asai, 4)} % of the time.')
    for value, label in ((fmt(saifi, 4), 'SAIFI (interruptions per year)'), (fmt(saidi, 3), 'SAIDI (hours per year)'), (fmt(caidi, 3), 'CAIDI (hours per interruption)'),
                         (f'{fmt(100 * asai, 5)} %', 'ASAI'), (f'{fmt(ens, 3)} MWh', 'ENS per year')):
        result.tile(value, label)
    ranked = sorted((c for c in causes if c['cmi'] > 0), key=lambda c: -c['cmi'])
    if ranked:
        shown = ranked[:15]
        result.chart('What contributes most to SAIDI', [{'name': 'hours per year', 'x': [ctx.name(*c['element']) for c in shown], 'y': [c['cmi'] / total for c in shown]}],
                     '', 'SAIDI (h/a)', kind='bar')
    result.table('Load points', [('name', 'Load'), ('at', 'Bus'), ('mw', 'MW', 3), ('customers', 'Customers', 0), ('rate', 'Interruptions per year', 4), ('hours', 'Hours per year', 3),
                                 ('each', 'Hours each', 2), ('ens', 'Energy not supplied (MWh/a)', 3)],
                 [{**{k: v for k, v in p.items() if k != 'bus'}, 'at': ctx.name('bus', p['bus']), 'each': p['hours'] / p['rate'] if p['rate'] else 0.0,
                   'ens': p['hours'] * p['mw'] * load_factor} for p in sorted(points, key=lambda p: -p['hours'])])
    result.table('Elements that cause the interruptions', [('kind', 'Type'), ('name', 'Element'), ('rate', 'Failures per year', 4), ('saifi', 'SAIFI share', 4), ('saidi', 'SAIDI share (h/a)', 4), ('ens', 'ENS (MWh/a)', 3)],
                 [{'kind': ctx.BRANCH_LABEL.get(c['element'][0], ''), 'name': ctx.name(*c['element']), 'rate': c['rate'], 'saifi': c['ci'] / total, 'saidi': c['cmi'] / total,
                   'ens': c['ens'], **ctx.row_ref(*c['element'])} for c in ranked])
    result.note({'drawn': 'Breakers as drawn: a fault trips every closed breaker (switch type CB) around it.',
                 'feeder': 'A breaker is assumed at the start of each feeder (at the External Grid bus and at the transformers next to it).',
                 'typical': 'No breaker is drawn, so typical ones are assumed: at both ends of every line and transformer from 60 kV up, and one at the start of each feeder below.',
                 'every': 'A breaker is assumed at both ends of every line and transformer.'}[topo.protection])
    if not topo.any_switch and ctx.text('isolation', 'drawn') == 'drawn':
        result.note('The diagram has no switches, so a faulted part cannot be isolated and its loads wait for the repair. Draw the switches, or choose switches at both ends of every line.')
    if extra:
        result.table('Second-order events', [('name', 'Event'), ('rate', 'Per year', 6), ('saidi', 'SAIDI share (h/a)', 6), ('ens', 'ENS (MWh/a)', 5)], [{'name': n, 'rate': r, 'saidi': m / total, 'ens': e} for n, r, m, e in extra])
        result.note('Second failures: another element fails while the first one is under repair; loads that lose supply only through both wait for the shorter of the two repairs. Breaker failure: the next breakers upstream clear the fault.')
    if refused:
        result.note('The network could not be supplied over the tie switches (voltage or loading limit) after a fault of: ' + ', '.join(ctx.name(*e) for e in refused[:12]) + '. Those loads wait for the repair.')
    if len(net.gen) or len(net.sgen):
        result.note('Supply means a connection to an External Grid: generators in the diagram do not keep an island running.')
    if not known_customers:
        result.note('Every load counts as one customer. Enter the number of customers per load to get the usual SAIFI and SAIDI.')
    result.note('One failure at a time, breakers always work, no planned outages. The failure rates in the window are typical values: replace them with your own statistics.')
    return result.done(indices={'saifi': saifi, 'saidi': saidi, 'caidi': caidi, 'asai': asai, 'ens_mwh': ens})
