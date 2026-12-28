"""Outage planning: do the planned outages fit together, and what does one more failure do meanwhile?"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from .common import Result, StudyError, fmt, plural, text_rows
from .n2_contingency import check_state


def _date(text, line):
    for pattern in ('%Y-%m-%d %H:%M', '%Y-%m-%d', '%d.%m.%Y %H:%M', '%d.%m.%Y'):
        try:
            return datetime.strptime(text.strip(), pattern)
        except ValueError:
            continue
    raise StudyError(f"Outage '{line}': write dates as 2027-03-01 or 2027-03-01 08:00.")


def run(ctx):
    ctx.require_network('Outage planning')
    net = ctx.net
    vmin, vmax, load_max = ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1), ctx.num('max_loading_percent', 100.0)
    with_failure = ctx.flag('n1', True)
    plans = []
    for row in text_rows(ctx.params.get('outages'), ('element', 'start', 'end', 'reason', 'repeat')):
        hit = next(((t, int(ctx.find(t, row['element']))) for t in ('line', 'trafo', 'trafo3w', 'gen', 'sgen', 'bus') if ctx.find(t, row['element']) is not None), None)
        if hit is None:
            if row['element'].lower() in ('element', 'name'):
                continue
            raise StudyError(f"Outage '{row['_line']}': there is no element called '{row['element']}'.")
        start, end = _date(row['start'], row['_line']), _date(row['end'], row['_line'])
        if ':' not in row['end']:
            end += timedelta(days=1)            # a day given as the end is included
        if end <= start:
            raise StudyError(f"Outage '{row['_line']}': the end is before the start.")
        repeat = re.fullmatch(r'(daily|weekly|monthly|\d+\s*d)\s*x\s*(\d+)', row['repeat'].strip().lower()) if row['repeat'] else None
        if row['repeat'] and not repeat:
            raise StudyError(f"Outage '{row['_line']}': write the repetition as daily x 5, weekly x 4, monthly x 3 or 10 d x 6.")
        times = min(int(repeat.group(2)), 60) if repeat else 1
        days = {'daily': 1, 'weekly': 7, 'monthly': 30}.get(repeat.group(1)) or int(repeat.group(1).rstrip('d ')) if repeat else 0
        for n in range(times):
            shift = timedelta(days=days * n)
            plans.append({'element': hit, 'start': start + shift, 'end': end + shift, 'reason': row['reason']})
    if not plans:
        raise StudyError('Enter the planned outages, one per line: element; start; end; reason; repetition.')
    ctx.solve()
    supplied = set(ctx.supplied())
    dead = {int(b) for b in net.bus.index if b not in supplied}
    edges = sorted({p['start'] for p in plans} | {p['end'] for p in plans})
    branches = [(t, int(i)) for t in ('line', 'trafo', 'trafo3w') for i in (net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else [])]
    checked, periods = {}, []

    def judge(state):
        if state is None:
            return 'no load flow solution'
        out = []
        if state['dead']:
            out.append(f"{plural(state['dead'], 'bus', 'buses')} without supply ({fmt(state['lost_mw'], 2)} MW)")
        if state['overload']:
            out.append(f"{ctx.name(*state['loaded'])} at {fmt(state['loading'], 0)} %")
        if state['undervoltage']:
            out.append(f"{ctx.name('bus', state['vmin_bus'])} at {fmt(state['vmin'], 3)} p.u.")
        if state['overvoltage']:
            out.append(f"{ctx.name('bus', state['vmax_bus'])} at {fmt(state['vmax'], 3)} p.u.")
        return ', '.join(out)
    for a, b in zip(edges, edges[1:]):
        active = tuple(sorted({p['element'] for p in plans if p['start'] <= a and p['end'] >= b}))
        if not active:
            continue
        if active not in checked:
            with ctx.out_of_service(*active):
                first = judge(check_state(ctx, vmin, vmax, load_max, dead) if ctx.try_solve() else None)
                failures = []
                if with_failure and not first:
                    for other in branches:
                        if other in active:
                            continue
                        with ctx.out_of_service(other):
                            text = judge(check_state(ctx, vmin, vmax, load_max, dead) if ctx.try_solve() else None)
                        if text:
                            failures.append((ctx.name(*other), text))
            checked[active] = (first, failures)
        first, failures = checked[active]
        periods.append({'start': a, 'end': b, 'active': active, 'first': first, 'failures': failures})
    # failures that hurt without any planned outage are no argument against the plan
    already = set()
    if with_failure:
        for other in branches:
            with ctx.out_of_service(other):
                if judge(check_state(ctx, vmin, vmax, load_max, dead) if ctx.try_solve() else None):
                    already.add(ctx.name(*other))
    rows = []
    for p in periods:
        new = [f for f in p['failures'] if f[0] not in already]
        state = 'not possible' if p['first'] else ('at risk' if new else 'fine')
        rows.append({'from': p['start'].strftime('%Y-%m-%d %H:%M'), 'to': p['end'].strftime('%Y-%m-%d %H:%M'), 'out': ', '.join(ctx.name(*e) for e in p['active']), 'state': state,
                     'why': p['first'] or '; '.join(f'if {n} fails: {t}' for n, t in new[:3]) + (f' and {len(new) - 3} more' if len(new) > 3 else ''), '_tone': 'bad' if p['first'] else None, '_new': len(new)})
    impossible, risky = [r for r in rows if r['state'] == 'not possible'], [r for r in rows if r['state'] == 'at risk']
    result = Result('Outage Planning')
    if impossible:
        result.verdict('bad', f"The plan does not work from {impossible[0]['from']} to {impossible[0]['to']}: {impossible[0]['why'].rstrip('.')}.", 'Move one of the outages of this period: ' + impossible[0]['out'] + '.')
    elif risky:
        result.verdict('info', f"The plan works, but in {plural(len(risky), 'period')} one more failure would break a limit.", f"First: {risky[0]['from']}, {risky[0]['why'].rstrip('.')}.")
    else:
        result.verdict('good', 'All planned outages fit together' + (', also with one more failure.' if with_failure else '.'))
    result.tile(len(plans), 'planned outages')
    result.tile(len(rows), 'periods with outages')
    zero = edges[0]
    days = [(p, (p['start'] - zero).total_seconds() / 86400, (p['end'] - zero).total_seconds() / 86400) for p in plans]
    result.data['charts'].append({'title': 'Time plan', 'type': 'gantt', 'x_label': f"Days from {zero.strftime('%Y-%m-%d')}", 'y_label': '', 'note': '', 'limits': [], 'equal': False,
                                  'series': [{'name': ctx.name(*p['element']) + (f" ({p['reason']})" if p['reason'] else ''), 'x': [a, b], 'y': [n, n]} for n, (p, a, b) in enumerate(days)]})
    result.table('Periods', [('from', 'From'), ('to', 'To'), ('out', 'Out of service'), ('state', 'Verdict'), ('why', 'Reason')], [{k: v for k, v in r.items() if k != '_new'} for r in rows])
    if already:
        result.note('These single failures break a limit even without planned outages and are not counted: ' + ', '.join(sorted(already)[:12]) + '.')
    result.note(f'Loads and generation as drawn in every period. Limits: {vmin:g} to {vmax:g} p.u., {load_max:g} % loading.')
    return result.done(periods=[{'from': r['from'], 'to': r['to'], 'state': r['state']} for r in rows])
