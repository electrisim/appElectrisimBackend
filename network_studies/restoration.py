"""Supply restoration after one fault (switching plan) and the best places for remote-controlled switches.

Uses the topology of the reliability study: breakers clear the fault, switches isolate it, tie
switches bring supply from the other side.
"""
from __future__ import annotations

from .common import Result, StudyError, fmt, plural
from .reliability import _load_points, _rates, _Topology


class _Names:
    def __init__(self, ctx, topo):
        self.ctx, self.of = ctx, {}
        kinds = {'l': 'line', 't': 'trafo', 't3': 'trafo3w'}
        for s in ctx.net.switch.index:
            row = ctx.net.switch.loc[s]
            key = ('bb', int(s)) if row.et == 'b' else ('end', (kinds[row.et], int(row.element)), int(row.bus))
            self.of.setdefault(key, int(s))

    def __call__(self, key):
        if key in self.of:
            return self.ctx.name('switch', self.of[key])
        _end, branch, bus = key
        return f"switch of {self.ctx.name(*branch)} at {self.ctx.name('bus', bus)}"

    def ref(self, key):
        return self.ctx.row_ref('switch', self.of[key]) if key in self.of else (self.ctx.row_ref(*key[1]) if key[0] == 'end' else {})


def _ends(topo, key):
    return (key[1], key[2]) if key[0] == 'end' else topo.couplers[key[1]]


def analyse(topo, node):
    """What a fault at ``node`` does and which switches bring supply back."""
    closed = topo.edges(lambda key, s: s['closed'])
    zone = topo.reach([node], topo.edges(lambda key, s: s['closed'] and not s['breaker']))
    alive = topo.reach(topo.sources, closed, blocked=zone)
    isolated = topo.reach([node], topo.edges(lambda key, s: False))
    back = topo.reach(topo.sources, topo.edges(lambda key, s: s['closed']), blocked=isolated)
    full = topo.reach(topo.sources, topo.edges(lambda key, s: True), blocked=isolated)
    trips = [k for k, s in topo.switch.items() if s['closed'] and s['breaker'] and sum(e in zone for e in _ends(topo, k)) == 1]
    opens = [k for k, s in topo.switch.items() if s['closed'] and sum(e in isolated for e in _ends(topo, k)) == 1]
    ties = [k for k, s in topo.switch.items() if not s['closed'] and not any(e in isolated for e in _ends(topo, k)) and sum(e in back for e in _ends(topo, k)) == 1 and all(e in full for e in _ends(topo, k))]
    return {'zone': zone, 'alive': alive, 'isolated': isolated, 'back': back, 'full': full, 'trips': trips, 'opens': opens, 'ties': ties}


def _topology(ctx):
    ctx.solve()
    topo = _Topology(ctx, ctx.text('protection', 'auto'), ctx.text('isolation', 'drawn'))
    normal = topo.reach(topo.sources, topo.edges(lambda key, s: s['closed']))
    points, known = _load_points(ctx)
    points = [p for p in points if p['bus'] in normal]
    if not points:
        raise StudyError('No load is connected to an External Grid.')
    return topo, normal, points, known


def plan(ctx):
    net = ctx.net
    hit = next(((t, int(ctx.find(t, ctx.params.get('fault_id')))) for t in ('line', 'trafo', 'trafo3w', 'bus') if ctx.find(t, ctx.params.get('fault_id')) is not None), None)
    if hit is None:
        raise StudyError('Choose the line with the fault.')
    topo, normal, points, known = _topology(ctx)
    node = hit if hit[0] != 'bus' else hit[1]
    if node not in normal:
        raise StudyError(f'{ctx.name(*hit)} is not supplied, so a fault there interrupts nobody.')
    names = _Names(ctx, topo)
    info = analyse(topo, node)
    out = [p for p in points if p['bus'] not in info['alive']]
    vmin, load_max = ctx.num('min_vm_pu', 0.9), ctx.num('max_loading_percent', 100.0)
    # the ties, one after another: each must be able to carry what it takes over
    saved = {t: net[t].in_service.copy() for t in ('line', 'trafo', 'trafo3w', 'bus') if len(net[t])}
    for n in info['isolated']:
        table, i = n if isinstance(n, tuple) else ('bus', n)
        if table in saved:
            net[table].at[i, 'in_service'] = False
    used, refused, supplied = [], [], set(info['back'])
    for key in sorted(info['ties'], key=str):
        a, b = _ends(topo, key)
        if a in supplied and b in supplied:
            continue
        if key in names.of:
            net.switch.at[names.of[key], 'closed'] = True
        ok = ctx.try_solve()
        loading = max((x[2] for x in ctx.branch_loadings()), default=0.0) if ok else None
        low = float(net.res_bus.vm_pu.min()) if ok else None
        if ok and loading <= load_max and low >= vmin:
            used.append((key, loading, low))
            state = {k for k, *_x in used}
            supplied = topo.reach(topo.sources, topo.edges(lambda k, s: s['closed'] or k in state), blocked=info['isolated'])
        else:
            refused.append((key, loading, low))
            if key in names.of:
                net.switch.at[names.of[key], 'closed'] = False
    for t, column in saved.items():
        net[t]['in_service'] = column
    waiting = [p for p in out if p['bus'] not in supplied]
    steps = [{'what': 'Trips by itself', 'switch': names(k), **names.ref(k)} for k in info['trips']]
    steps += [{'what': 'Open to isolate the fault', 'switch': names(k), **names.ref(k)} for k in info['opens'] if k not in info['trips']]
    keep_open = set(info['opens'])
    steps += [{'what': 'Close again', 'switch': names(k), **names.ref(k)} for k in info['trips'] if k not in keep_open]
    steps += [{'what': 'Close to supply from the other side', 'switch': names(k), 'effect': f'highest loading {fmt(loading, 0)} %, lowest voltage {fmt(low, 3)} p.u.', **names.ref(k)} for k, loading, low in used]
    for n, s in enumerate(steps, 1):
        s['step'] = n
    mw = sum(p['mw'] for p in out)
    left = sum(p['mw'] for p in waiting)
    result = Result('Supply Restoration Plan')
    place = ctx.name(*hit)
    if not out:
        result.verdict('good', f'A fault at {place} interrupts no load.')
    else:
        result.verdict('good' if not waiting else 'info', f'A fault at {place} interrupts {fmt(mw, 3)} MW. Switching brings back {fmt(mw - left, 3)} MW' + ('.' if not waiting else f'; {fmt(left, 3)} MW wait for the repair.'),
                       'Waiting: ' + ', '.join(p['name'] for p in waiting[:12]) + '.' if waiting else '')
    result.tile(f'{fmt(mw, 3)} MW', 'interrupted at first')
    result.tile(f'{fmt(left, 3)} MW', 'without supply until the repair')
    result.tile(len(steps) - len(info['trips']), 'switching steps')
    result.table('Switching plan', [('step', 'Step', 0), ('what', 'Action'), ('switch', 'Switch'), ('effect', 'Network after it')], steps)
    result.table('Interrupted loads', [('name', 'Load'), ('mw', 'MW', 3), ('customers', 'Customers', 0), ('when', 'Supply back')],
                 [{'name': p['name'], 'mw': p['mw'], 'customers': p['customers'], 'when': 'after the repair' if p in waiting else ('after isolating the fault' if p['bus'] in info['back'] else 'over the tie switch'), '_tone': 'bad' if p in waiting else None, '_id': p['_id'], '_name': p['_name']} for p in out])
    for s in steps:
        if s.get('_id') or s.get('_name'):
            result.overlay({'id': s['_id'], 'name': s['_name']}, f"{s['step']}. {s['what'].split(' ')[0].lower()}", 'bad' if s['what'].startswith(('Trips', 'Open')) else 'good')
    if refused:
        result.note('Not usable, because a voltage or loading limit would be broken: ' + ', '.join(names(k) for k, *_x in refused) + '.')
    if not topo.any_switch:
        result.note('The diagram has no switches: the switches in this plan are assumed ones.')
    del known
    return result.done(waiting=[p['name'] for p in waiting], steps=[(s['what'], s['switch']) for s in steps])


def reclosers(ctx):
    """Best line starts for reclosers: each clears the faults behind it, so the part in front stays supplied."""
    topo, normal, points, known = _topology(ctx)
    count = int(ctx.num('remote_count', 3, 1, 20))
    passing = ctx.num('transient_percent', 70.0, 0, 100) / 100
    total = sum(p['customers'] for p in points)
    rates = {e: r for e, r in _rates(ctx, topo).items() if r[0] > 0 and (e if e[0] != 'bus' else e[1]) in normal}
    places = [k for k in ((('end', e, b)) for e, buses in topo.branches.items() if e[0] == 'line' for b in buses) if not topo.switch.get(k, {}).get('breaker')]

    def interruptions(chosen):
        """Customer interruptions a year. Passing faults behind a recloser end with its reclosing."""
        value = 0.0
        for e, (rate, _repair) in rates.items():
            node = e if e[0] != 'bus' else e[1]

            def links(cut):
                for branch, buses in topo.branches.items():
                    for b in buses:
                        key = ('end', branch, b)
                        s = topo.switch.get(key)
                        if s is not None and not s['closed'] or cut and (key in chosen or s is not None and s['breaker']):
                            continue
                        yield branch, b
                for i, (a, b) in topo.couplers.items():
                    s = topo.switch[('bb', i)]
                    if s['closed'] and not (cut and s['breaker']):
                        yield a, b
            zone = topo.reach([node], links(True))
            alive = topo.reach(topo.sources, links(False), blocked=zone)
            guarded = any((k[1] in zone) != (k[2] in zone) for k in chosen)
            value += rate * (1 - passing if guarded else 1) * sum(p['customers'] for p in points if p['bus'] not in alive)
        return value / total
    if len(places) > 120:
        raise StudyError(f'{len(places)} possible places are too many for one run.')
    chosen, history = set(), [(0, interruptions(set()), '')]
    names = _Names(ctx, topo)
    for _ in range(count):
        options = [(interruptions(chosen | {k}), str(k), k) for k in places if k not in chosen]
        if not options or min(options)[0] >= history[-1][1] - 1e-9:
            break
        value, _t, key = min(options)
        chosen.add(key)
        history.append((len(chosen), value, f"{ctx.name(*key[1])} at {ctx.name('bus', key[2])}"))
    result = Result('Places for Reclosers')
    if not chosen:
        result.verdict('info', 'A recloser brings nothing here: breakers already separate every section.')
    else:
        result.verdict('good', f'{plural(len(chosen), "recloser")} cut the interruptions from {fmt(history[0][1], 3)} to {fmt(history[-1][1], 3)} a year and customer.', f'First: {history[1][2]}.')
        result.table('Where to put them, in this order', [('n', 'Reclosers', 0), ('place', 'At the start of'), ('saifi', 'SAIFI', 3)], [{'n': n, 'place': p, 'saifi': v} for n, v, p in history[1:]])
        result.chart('SAIFI with more reclosers', [{'name': 'SAIFI', 'x': [h[0] for h in history], 'y': [h[1] for h in history]}], 'Reclosers', 'interruptions a year')
        for key in chosen:
            ref = names.ref(key)
            if ref.get('_id') or ref.get('_name'):
                result.overlay({'id': ref['_id'], 'name': ref['_name']}, 'recloser', 'good')
    result.note(f'{100 * passing:g} % of the faults pass by themselves and are cleared by reclosing.', '' if known else 'Every load counts as one customer.')
    return result.done(saifi=[h[1] for h in history], places=[h[2] for h in history[1:]])


def remote_switches(ctx):
    topo, normal, points, known = _topology(ctx)
    names = _Names(ctx, topo)
    budget = int(ctx.num('remote_count', 3, 1, 50))
    manual, remote = ctx.num('switching_h', 1.0, 0), ctx.num('remote_h', 0.02, 0)
    if remote >= manual:
        raise StudyError('Remote switching must be faster than manual switching.')
    total = sum(p['customers'] for p in points)
    events, fixed = [], 0.0
    for element, (rate, repair) in _rates(ctx, topo).items():
        node = element if element[0] != 'bus' else element[1]
        if rate <= 0 or node not in normal:
            continue
        info = analyse(topo, node)
        hit = [p for p in points if p['bus'] not in info['alive']]
        direct = sum(p['customers'] for p in hit if p['bus'] in info['back'])
        tied = sum(p['customers'] for p in hit if p['bus'] in info['full'] and p['bus'] not in info['back'])
        fixed += rate * repair * sum(p['customers'] for p in hit if p['bus'] not in info['full'])
        need = frozenset(info['opens'])
        if direct:
            events.append((rate * direct, need, repair))
        if tied:
            events.append((rate * tied, need | frozenset(info['ties'][:1]), repair))
    # breakers are remote-controlled already
    ready = {k for k, s in topo.switch.items() if s['breaker']}

    def minutes(chosen):
        return fixed + sum(w * min(repair, remote if need <= chosen | ready else manual) for w, need, repair in events)
    chosen, history = set(), [(0, minutes(set()) / total, '')]
    while len(chosen) < budget:
        best = None
        now = minutes(chosen)
        for extra in {need - chosen - ready for _w, need, _r in events}:
            if not extra or len(chosen) + len(extra) > budget:
                continue
            gain = (now - minutes(chosen | extra)) / len(extra)
            if gain > 1e-12 and (best is None or (gain, -len(extra)) > best[0]):
                best = ((gain, -len(extra)), extra)
        if best is None:
            break
        chosen |= best[1]
        history.append((len(chosen), minutes(chosen) / total, ', '.join(names(k) for k in best[1])))
    result = Result('Places for Remote-Controlled Switches')
    if not chosen:
        result.verdict('info', 'Remote control brings nothing here: breakers already do the switching, or there is no switch that isolates a fault.', '' if topo.any_switch else 'Draw the switches in the diagram, or choose switches at both ends of every line.')
    else:
        result.verdict('good', f'{plural(len(chosen), "remote-controlled switch", "remote-controlled switches")} cut SAIDI from {fmt(history[0][1], 3)} to {fmt(history[-1][1], 3)} hours a year ({fmt(100 * (1 - history[-1][1] / history[0][1]), 1)} % less).')
        result.tile(f'{fmt(history[0][1], 3)} → {fmt(history[-1][1], 3)} h', 'SAIDI')
        result.table('Where to put them, in this order', [('n', 'Switches in total', 0), ('switch', 'Add'), ('saidi', 'SAIDI (h/a)', 3)], [{'n': n, 'switch': s, 'saidi': v} for n, v, s in history[1:]])
        result.chart('SAIDI with more remote-controlled switches', [{'name': 'SAIDI', 'x': [h[0] for h in history], 'y': [h[1] for h in history]}], 'Remote-controlled switches', 'hours a year')
        for k in chosen:
            ref = names.ref(k)
            if ref.get('_id') or ref.get('_name'):
                result.overlay({'id': ref['_id'], 'name': ref['_name']}, 'remote control', 'good')
    result.note(f'Manual switching {manual:g} h, remote {remote:g} h. A fault gains only when all switches needed for it are remote-controlled.', '' if known else 'Every load counts as one customer.',
                'Whether a tie line can carry the load is not checked here: the reliability indices do that.')
    return result.done(chosen=sorted(names(k) for k in chosen), saidi=[h[1] for h in history])
