"""Open points of a ring or meshed distribution network with the lowest losses.

All switchable branches are closed first; the loops are then opened one by one at the branch with
the smallest current, and every open point is finally moved to its neighbours as long as that
lowers the losses (branch exchange). AC load flow at every step.
"""
from __future__ import annotations

import networkx as nx

from .common import Result, StudyError, fmt


def run(ctx):
    ctx.require_network('Open point optimisation')
    net = ctx.net
    vmin, load_max = ctx.num('min_vm_pu', 0.9), ctx.num('max_loading_percent', 100.0)
    every_line = ctx.text('candidates', 'switched') == 'all'
    hours = ctx.num('loss_hours', 4000.0, 0, 8760)
    price = ctx.num('price_mwh', 80.0, 0)

    # A line is open when it is out of service or one of its switches is. The study works on
    # in_service alone and closes the switches, so opening a line is one change.
    line_switch = {}
    for s in net.switch.index[net.switch.et == 'l'] if len(net.switch) else []:
        line_switch.setdefault(int(net.switch.element.at[s]), []).append(s)
    open_now = {int(i) for i in net.line.index if not bool(net.line.in_service.at[i])
                or any(not bool(net.switch.closed.at[s]) for s in line_switch.get(int(i), []))}
    usable = [int(i) for i in net.line.index if bool(net.bus.in_service.at[net.line.from_bus.at[i]]) and bool(net.bus.in_service.at[net.line.to_bus.at[i]])]
    movable = {i for i in usable if every_line or i in line_switch or i in open_now}
    if not open_now & set(usable):
        raise StudyError('The network has no open point. Draw the ring with its tie line and an open switch on it (or the tie line out of service).')

    def graph(open_lines):
        g = nx.MultiGraph()
        g.add_nodes_from(net.bus.index[net.bus.in_service.astype(bool)])
        for i in usable:
            if i not in open_lines:
                g.add_edge(int(net.line.from_bus.at[i]), int(net.line.to_bus.at[i]), key=('line', i))
        for table, columns in (('trafo', ('hv_bus', 'lv_bus')), ('trafo3w', ('hv_bus', 'mv_bus')), ('trafo3w', ('hv_bus', 'lv_bus')), ('impedance', ('from_bus', 'to_bus'))):
            for i in net[table].index[net[table].in_service.astype(bool)] if len(net[table]) else []:
                g.add_edge(int(net[table].at[i, columns[0]]), int(net[table].at[i, columns[1]]), key=(table, int(i), columns[1]))
        for s in net.switch.index[(net.switch.et == 'b') & net.switch.closed.astype(bool)] if len(net.switch) else []:
            g.add_edge(int(net.switch.bus.at[s]), int(net.switch.element.at[s]), key=('switch', int(s)))
        # All sources are one node: two feeders from different grids make a loop as well.
        sources = [b for b in ctx.slack_buses() if b in g]
        for b in sources[1:]:
            g.add_edge(sources[0], b, key=('source', int(b)))
        return g

    def loop_lines(open_lines):
        """Movable lines that lie on a loop (opening them cuts nobody off)."""
        g = graph(open_lines)
        simple = nx.Graph(g)
        bridges = {frozenset(e) for e in nx.bridges(simple)} if simple.number_of_edges() else set()
        return [k[1] for a, b, k in g.edges(keys=True) if k[0] == 'line' and k[1] in movable and (g.number_of_edges(a, b) > 1 or frozenset((a, b)) not in bridges)]

    def solve(open_lines):
        net.line['in_service'] = [int(i) in usable and int(i) not in open_lines for i in net.line.index]
        if not ctx.try_solve(enforce_q_lims=False):
            return None
        vm = net.res_bus.vm_pu.dropna()
        loading = max((x[2] for x in ctx.branch_loadings()), default=0.0)
        return {'loss': ctx.losses_mw(), 'vmin': float(vm.min()), 'loading': loading, 'supplied': len(vm)}

    def score(state):
        """Losses, plus a penalty that rules out limit violations before losses count."""
        if state is None:
            return float('inf')
        return state['loss'] + 1e3 * (max(0, vmin - state['vmin']) + max(0, state['loading'] - load_max) / 100) + 1e4 * (full - state['supplied'])

    for switches in line_switch.values():
        for s in switches:
            net.switch.at[s, 'closed'] = True
    full = len(ctx.supplied()) if ctx.try_solve() else 0
    before = solve(open_now)
    if before is None:
        raise StudyError('The load flow of the network as drawn does not converge.')
    full = max(full, before['supplied'])
    loops_before = len(loop_lines(open_now))

    # 1. close everything, then open each loop at its smallest current
    current = {i for i in open_now if i not in movable}
    while True:
        lines = loop_lines(current)
        if not lines:
            break
        if solve(current) is None:
            break
        amps = net.res_line.i_ka
        current.add(min(lines, key=lambda i: float(amps.at[i])))
    best, best_state = current, solve(current)
    if loops_before == 0 and score(before) < score(best_state):
        best, best_state = set(open_now), before

    # 2. branch exchange
    evaluated, improved = {frozenset(best)}, True
    while improved and len(evaluated) < 600:
        improved = False
        for line in sorted(best & movable):
            closed = best - {line}
            trials = []
            for other in loop_lines(closed):
                option = frozenset(closed | {other})
                if option in evaluated:
                    continue
                evaluated.add(option)
                state = solve(option)
                trials.append((score(state), option, state))
            if trials:
                top = min(trials, key=lambda t: t[0])
                if top[0] < score(best_state) - 1e-9:
                    best, best_state, improved = set(top[1]), top[2], True
    solve(best)

    saved = before['loss'] - best_state['loss']
    to_open, to_close = sorted(best - open_now), sorted((open_now & set(usable)) - best)
    result = Result('Open Point Optimisation')
    if not to_open and not to_close:
        result.verdict('good', 'The open points are already the best ones.', f"Losses: {fmt(before['loss'] * 1000, 1)} kW.")
    else:
        result.verdict('info', f"Moving the open points cuts the losses from {fmt(before['loss'] * 1000, 1)} to {fmt(best_state['loss'] * 1000, 1)} kW ({fmt(100 * saved / before['loss'] if before['loss'] else 0, 1)} % less).",
                       'Open: ' + (', '.join(ctx.name('line', i) for i in to_open) or 'none') + '. Close: ' + (', '.join(ctx.name('line', i) for i in to_close) or 'none') + '.')
    result.tile(f'{fmt(saved * 1000, 1)} kW', 'lower losses')
    result.tile(f'{fmt(saved * hours * price, 0)}', f'saved per year ({hours:g} h at {price:g} per MWh)')
    result.tile(f"{fmt(before['vmin'], 3)} → {fmt(best_state['vmin'], 3)} p.u.", 'lowest voltage')
    result.tile(f"{fmt(before['loading'], 1)} → {fmt(best_state['loading'], 1)} %", 'highest loading')
    rows = [{'line': ctx.name('line', i), 'before': 'open' if i in open_now else 'closed', 'after': 'open' if i in best else 'closed',
             'action': 'open' if i in to_open else ('close' if i in to_close else 'leave open'), '_tone': 'bad' if i in to_open else ('good' if i in to_close else None),
             **ctx.row_ref('line', i)} for i in sorted(best | (open_now & set(usable)))]
    result.table('Switching', [('line', 'Line'), ('before', 'Now'), ('after', 'Best'), ('action', 'Action')], rows)
    for r in rows:
        if r['action'] != 'leave open':
            result.overlay({'id': r['_id'], 'name': r['_name']}, r['action'].upper(), r['_tone'])
    result.note(f'{len(evaluated)} networks compared, all radial and with every bus supplied. The search follows single exchanges, so in large meshed networks a slightly better combination can exist.',
                'Every line may be opened.' if every_line else 'Only lines with a switch, or lines that are open now, may be opened.',
                f'Best at the loads of the diagram. Limits: at least {vmin:g} p.u. and at most {load_max:g} % loading.')
    return result.done(open_lines=[ctx.name('line', i) for i in sorted(best)], losses_kw=[before['loss'] * 1000, best_state['loss'] * 1000])
