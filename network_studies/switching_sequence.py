"""Switching sequence: every step is checked for interlocks, lost loads, overloads and work on live parts."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pandapower.topology as top

from .common import Result, StudyError, fmt, plural, text_rows

ELEMENTS = ('line', 'trafo', 'trafo3w', 'gen', 'sgen', 'load', 'shunt', 'ext_grid')
VERBS = {'open': False, 'off': False, 'close': True, 'on': True, 'earth': 'earth', 'unearth': 'unearth', 'check dead': 'dead', 'dead': 'dead'}


def _live(net):
    """Bus -> number of its supplied island (None when dead)."""
    graph = top.create_nxgraph(net, respect_switches=True)
    sources = {int(b) for t in ('ext_grid', 'gen') for b in (net[t].bus[net[t].in_service.astype(bool)] if len(net[t]) else [])}
    out = {int(b): None for b in net.bus.index}
    for k, part in enumerate(nx.connected_components(graph)):
        if part & sources:
            out.update({int(b): k for b in part})
    return out


def run(ctx):
    ctx.require_network('Switching sequence')
    net = ctx.net
    vmin, vmax, load_max = ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1), ctx.num('max_loading_percent', 100.0)
    charging = ctx.num('no_load_a', 5.0, 0)
    ctx.solve()
    live = _live(net)
    earthed = set()
    supplied = {int(i) for i in net.load.index if bool(net.load.in_service.at[i]) and live[int(net.load.bus.at[i])] is not None}
    rows = []

    def limits():
        if not ctx.try_solve():
            return ['the load flow does not converge']
        out = []
        over = [(t, i, p) for t, i, p in ctx.branch_loadings() if p > load_max]
        if over:
            t, i, p = max(over, key=lambda o: o[2])
            out.append(f'{ctx.name(t, i)} carries {fmt(p, 0)} %' + (f' and {len(over) - 1} more' if len(over) > 1 else ''))
        vm = net.res_bus.vm_pu.dropna()
        for test, where in ((vm < vmin, vm.idxmin), (vm > vmax, vm.idxmax)):
            if test.any():
                out.append(f"{ctx.name('bus', where())} at {fmt(float(vm.at[where()]), 3)} p.u.")
        return out
    first = limits()
    steps = [r for r in text_rows(ctx.params.get('steps'), ('verb', 'name')) if r['verb'].lower() not in ('step', 'action')]
    if not steps:
        raise StudyError('Enter the steps, one per line: open or close; switch   |   off or on; element   |   earth, unearth or dead; bus.')
    for number_, step in enumerate(steps, 1):
        verb = VERBS.get(step['verb'].lower())
        if verb is None:
            raise StudyError(f"'{step['_line']}': the first word is open, close, off, on, earth, unearth or dead.")
        errors, notes = [], []
        if verb in ('earth', 'unearth', 'dead'):
            b = ctx.find('bus', step['name'])
            if b is None:
                raise StudyError(f"There is no bus '{step['name']}'.")
            b, ref = int(b), ctx.row_ref('bus', b)
            if verb == 'unearth':
                notes.append('earth removed' if b in earthed else 'was not earthed')
                earthed.discard(b)
            elif live[b] is not None:
                errors.append('the bus is LIVE')
            else:
                notes.append('dead' if verb == 'dead' else 'dead, earth connected')
                if verb == 'earth':
                    earthed.add(b)
            text = f"{step['verb']} {ctx.name('bus', b)}"
        else:
            table, i = 'switch', ctx.find('switch', step['name']) if len(net.switch) else None
            if i is None:
                table, i = next(((t, ctx.find(t, step['name'])) for t in ELEMENTS if len(net[t]) and ctx.find(t, step['name']) is not None), (None, None))
            if i is None:
                raise StudyError(f"There is no switch or element '{step['name']}'.")
            column = 'closed' if table == 'switch' else 'in_service'
            text, ref = f"{step['verb']} {ctx.name(table, i)}", ctx.row_ref(table, i)
            if bool(net[table].at[i, column]) == verb:
                notes.append('no change: it already is ' + ({True: 'closed', False: 'open'} if table == 'switch' else {True: 'on', False: 'off'})[verb])
            else:
                weak = table == 'switch' and str(net.switch.type.at[i]).upper() == 'DS'        # disconnector: must not break or make current
                sides = None
                if table == 'switch':
                    bus, other, kind = int(net.switch.bus.at[i]), int(net.switch.element.at[i]), net.switch.et.at[i]
                    if kind == 'b':
                        sides = bus, other
                    elif kind == 'l' and other in net.line.index:
                        sides = bus, int(net.line.to_bus.at[other] if net.line.from_bus.at[other] == bus else net.line.from_bus.at[other])
                        if not verb and weak and other in net.res_line.index:
                            amps = 1000 * float(np.nan_to_num(net.res_line.i_from_ka.at[other] if net.line.from_bus.at[other] == bus else net.res_line.i_to_ka.at[other]))
                            if amps > charging:
                                errors.append(f'the disconnector breaks {fmt(amps, 0)} A')
                elif table == 'line':
                    sides = int(net.line.from_bus.at[i]), int(net.line.to_bus.at[i])
                if verb and sides:
                    if any(s in earthed for s in sides) and any(live[s] is not None for s in sides):
                        errors.append('live part is switched onto an EARTHED one')
                    a, b = (live[s] for s in sides)
                    if a is not None and b is not None:
                        va, vb = (net.res_bus.vm_pu.at[s] * np.exp(1j * math.radians(net.res_bus.va_degree.at[s])) for s in sides)
                        gap = 100 * abs(va - vb)
                        if a != b:
                            errors.append('connects two separate networks: synchronise first')
                        elif gap > 1e-6:
                            notes.append(f'closes a loop with {fmt(gap, 2)} % voltage difference')
                            if weak and gap > 0.5:
                                errors.append('a disconnector must not close a loop')
                net[table].at[i, column] = verb
                before = live
                live = _live(net)
                if weak and sides and not verb and net.switch.et.at[i] == 'b':
                    lost = [s for s in sides if live[s] is None and before[s] is not None]
                    dark = {b for b in live if live[b] is None and before[b] is not None}
                    power = float(net.load.p_mw[net.load.bus.isin(dark) & net.load.in_service.astype(bool)].sum()) if len(net.load) else 0.0
                    if lost and power > 0:
                        errors.append(f'the disconnector breaks {fmt(power, 3)} MW of load')
                now = {int(k) for k in net.load.index if bool(net.load.in_service.at[k]) and live[int(net.load.bus.at[k])] is not None}
                lost, back = supplied - now, now - supplied
                supplied = now
                if lost and not (table == 'load'):
                    notes.append(f"{plural(len(lost), 'load')} without supply ({fmt(float(net.load.p_mw.loc[sorted(lost)].sum()), 3)} MW): " + ', '.join(ctx.name('load', k) for k in sorted(lost)[:4]))
                if back and table != 'load':
                    notes.append(f"{plural(len(back), 'load')} supplied again")
                wrong = {b for b in earthed if live[b] is not None}
                if wrong:
                    errors.append('puts voltage on the earthed bus ' + ', '.join(ctx.name('bus', b) for b in sorted(wrong)))
                errors += [f'limit: {x}' for x in limits() if x not in first]
        rows.append({'n': number_, 'step': text, 'error': '; '.join(errors), 'note': '; '.join(notes), 'state': 'stop' if errors else 'ok', '_tone': 'bad' if errors else '', **ref})
    bad = [r for r in rows if r['_tone']]
    result = Result('Switching Sequence')
    result.verdict('bad' if bad else 'good', f"Step {bad[0]['n']} must not be done like this: {bad[0]['error']}." if bad else f'All {plural(len(rows), "step")} can be done in this order.', f'{plural(len(bad), "step")} of {len(rows)} with a problem.' if bad else '')
    off = [i for i in net.load.index if bool(net.load.in_service.at[i]) and live[int(net.load.bus.at[i])] is None]
    result.tile(str(len(rows)), 'steps')
    result.tile(f"{fmt(float(net.load.p_mw.loc[off].sum()) if off else 0, 3)} MW", 'without supply at the end')
    result.tile(str(len({v for v in live.values() if v is not None})), 'supplied networks at the end')
    result.table('Steps', [('n', 'No.', 0), ('step', 'Step'), ('state', 'Check'), ('error', 'Problem'), ('note', 'What happens')], rows)
    dead = [b for b in live if live[b] is None and bool(net.bus.in_service.at[b])]
    if dead:
        result.table('Dead buses at the end', [('name', 'Bus'), ('earth', 'Earthed')], [{'name': ctx.name('bus', b), 'earth': 'yes' if b in earthed else 'no', **ctx.row_ref('bus', b)} for b in dead])
    result.note('Switches of type DS are disconnectors: they must not break load or close a loop. CB, LBS and LS can.', 'Limits that the network already breaks before the first step are left out.' if first else '', 'The check does not replace the switching permit and the five safety rules on site.')
    return result.done(errors=[r['n'] for r in bad], steps=rows)
