"""Contingency analysis with own outage groups, remedial actions, and over the hours of a day."""
from __future__ import annotations

import contextlib

from .common import Result, StudyError, fmt, number, plural, text_rows
from .n2_contingency import check_state
from .unit_commitment import LOAD_SHAPE, SOLAR, _profile

TABLES = ('line', 'trafo', 'trafo3w', 'gen', 'sgen', 'load', 'shunt', 'bus', 'switch')
ACTIONS = {'p': ('p_mw', ('gen', 'sgen', 'load')), 'tap': ('tap_pos', ('trafo', 'trafo3w')), 'voltage': ('vm_pu', ('gen', 'ext_grid')), 'step': ('step', ('shunt',))}


def _element(ctx, ref, tables=TABLES):
    for t in tables:
        if len(ctx.net[t]):
            i = ctx.find(t, ref)
            if i is not None:
                return t, int(i)
    return None


def _problem(ctx, state):
    if state is None:
        return 'no load flow solution', 1e6
    text, size = [], 0.0
    if state['dead']:
        text.append(f"{plural(state['dead'], 'bus', 'buses')} without supply ({fmt(state['lost_mw'], 2)} MW)")
        size += 1000 + 10 * state['lost_mw']
    if state['overload']:
        text.append(f"{ctx.name(*state['loaded'])} at {fmt(state['loading'], 0)} %")
        size += state['loading']
    if state['undervoltage']:
        text.append(f"{ctx.name('bus', state['vmin_bus'])} at {fmt(state['vmin'], 3)} p.u.")
        size += 500 * (1 - state['vmin'])
    if state['overvoltage']:
        text.append(f"{ctx.name('bus', state['vmax_bus'])} at {fmt(state['vmax'], 3)} p.u.")
        size += 500 * (state['vmax'] - 1)
    return ', '.join(text), size


def _actions(ctx):
    out = []
    for row in text_rows(ctx.params.get('actions'), ('element', 'what', 'value')):
        hit = _element(ctx, row['element'], TABLES + ('ext_grid',))
        what = row['what'].lower()
        if hit is None:
            raise StudyError(f"Action '{row['_line']}': there is no element called '{row['element']}'.")
        if what in ('on', 'off', 'open', 'close'):
            column, value = ('closed', what == 'close') if hit[0] == 'switch' else ('in_service', what in ('on', 'close'))
        elif what in ACTIONS and hit[0] in ACTIONS[what][1] and number(row['value']) is not None:
            column, value = ACTIONS[what][0], number(row['value'])
        else:
            raise StudyError(f"Action '{row['_line']}': write element; on, off, open, close, p, tap, voltage or step; value.")
        out.append({'table': hit[0], 'idx': hit[1], 'column': column, 'value': value, 'text': f"{ctx.name(*hit)} {what} {row['value']}".strip()})
    return out


@contextlib.contextmanager
def _applied(net, actions):
    saved = [(a, net[a['table']].at[a['idx'], a['column']]) for a in actions]
    try:
        for a in actions:
            net[a['table']].at[a['idx'], a['column']] = a['value']
        yield
    finally:
        for a, old in reversed(saved):
            net[a['table']].at[a['idx'], a['column']] = old


def run(ctx):
    ctx.require_network('Contingency analysis')
    net = ctx.net
    vmin, vmax = (ctx.num('min_vm_pu', 0.9), ctx.num('max_vm_pu', 1.1)) if ctx.flag('voltage_limits', True) else (0.0, 9.0)
    load_max = ctx.num('max_loading_percent', 100.0) if ctx.flag('thermal_limits', True) else 1e9
    ctx.solve()
    supplied = set(ctx.supplied())
    dead = {int(b) for b in net.bus.index if b not in supplied}

    def judge():
        return _problem(ctx, check_state(ctx, vmin, vmax, load_max, dead) if ctx.try_solve() else None)
    kinds = {'line': ('line',), 'transformer': ('trafo', 'trafo3w'), 'generator': ('gen',)}.get(ctx.text('element_type', 'line'), ('line', 'trafo', 'trafo3w', 'gen'))
    singles = [((t, int(i)),) for t in kinds for i in (net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else [])]
    if ctx.text('outages', 'groups') == 'sweep':
        return _sweep(ctx, singles, judge)
    groups = []
    for raw in str(ctx.params.get('groups') or '').splitlines():
        cells = [c.strip() for c in raw.split(';') if c.strip()]
        if not cells or cells[0].startswith('#'):
            continue
        members = []
        for ref in cells:
            hit = _element(ctx, ref)
            if hit is None:
                raise StudyError(f"Outage group '{raw.strip()}': there is no element called '{ref}'.")
            members.append(hit)
        groups.append(tuple(members))
    cases = groups or singles
    if not cases:
        raise StudyError('Enter outage groups, one per line: element; element; ...')
    actions = _actions(ctx)
    rows = []
    for case in cases:
        name = ' + '.join(ctx.name(*m) for m in case)
        outages = [{'table': t, 'idx': i, 'column': 'closed' if t == 'switch' else 'in_service', 'value': False} for t, i in case]
        with _applied(net, outages):
            text, size = judge()
            fix, left, used = '', text, []
            if text and actions:
                # one action after another, always the one that helps most
                while left and len(used) < 6:
                    trials = []
                    for a in actions:
                        if a in used:
                            continue
                        with _applied(net, used + [a]):
                            found = judge()
                        trials.append((found[1], found[0], a))
                    best = min(trials, key=lambda x: x[0], default=None)
                    if best is None or best[0] >= size - 1e-6:
                        break
                    size, left = best[0], best[1]
                    used.append(best[2])
                fix = ', then '.join(a['text'] for a in used)
        rows.append({'case': name, 'outcome': text or 'within limits', 'fix': fix, 'left': (left or 'solved') if text and actions else '', 'state': 'fine' if not text else ('solved' if actions and not left else 'broken'), '_tone': 'bad' if text and (left or not actions) else None, **ctx.row_ref(*case[0])})
    broken = [r for r in rows if r['state'] == 'broken']
    solved = [r for r in rows if r['state'] == 'solved']
    rows.sort(key=lambda r: ('broken', 'solved', 'fine').index(r['state']))
    result = Result('Contingency Analysis: Own Cases')
    if broken:
        result.verdict('bad', f'{len(broken)} of {len(rows)} cases break a limit' + (' and no action solves them.' if actions else '.'), f"First: {broken[0]['case']} ({broken[0]['outcome']}).")
    else:
        result.verdict('good', f'All {len(rows)} cases stay within the limits' + (f', {len(solved)} of them after an action.' if solved else '.'))
    for value, label in ((len(rows), 'cases'), (len(rows) - len(broken) - len(solved), 'fine without action'), (len(solved), 'solved by an action'), (len(broken), 'still broken')):
        result.tile(value, label)
    result.table('Cases', [('case', 'Out of service'), ('outcome', 'Outcome')] + ([('fix', 'Action'), ('left', 'After it')] if actions else []), [{k: v for k, v in r.items() if k != 'state'} for r in rows])
    result.note('Actions are tried one after another, the most effective first, up to six per case.' if actions else 'Enter remedial actions to see which one repairs a case.')
    return result.done(states={r['case']: [r['state'], r['fix']] for r in rows})


def _sweep(ctx, cases, judge):
    net = ctx.net
    load_day = _profile(ctx.params.get('load_profile'), LOAD_SHAPE, 24, 'load profile')
    sun = _profile(ctx.params.get('renewable_profile'), SOLAR if ctx.text('renewable', 'constant') == 'solar' else [1.0], 24, 'renewable profile')
    if len(cases) * 24 > 4000:
        raise StudyError(f'{len(cases)} outages in 24 hours are too many for one run. Choose lines, transformers or generators only.')
    base = {t: net[t].scaling.copy() for t in ('load', 'sgen') if len(net[t])}
    hours, worst = [], {}
    for h in range(24):
        for t, scaling in base.items():
            net[t]['scaling'] = scaling * (load_day[h] if t == 'load' else sun[h])
        intact = judge()[0]
        bad = 0
        for case in cases:
            with ctx.out_of_service(*case):
                text, size = judge()
            if text:
                bad += 1
                name = ctx.name(*case[0])
                old = worst.get(name)
                worst[name] = {'hours': (old['hours'] if old else 0) + 1, 'size': max(size, old['size'] if old else 0), 'text': text if not old or size > old['size'] else old['text'], 'at': h + 1 if not old or size > old['size'] else old['at'], 'ref': ctx.row_ref(*case[0])}
        hours.append({'hour': h + 1, 'load': load_day[h] * 100, 'bad': bad, 'intact': intact or 'within limits', '_tone': 'bad' if intact else None})
    for t, scaling in base.items():
        net[t]['scaling'] = scaling
    top = max(hours, key=lambda x: x['bad'])
    result = Result('Contingency Analysis Over the Day')
    result.verdict('bad' if top['bad'] else 'good', f"The network is N-1 secure in {sum(not x['bad'] for x in hours)} of 24 hours." + (f" Worst: hour {top['hour']} with {plural(top['bad'], 'critical outage')}." if top['bad'] else ''))
    result.chart('Critical outages per hour', [{'name': 'Outages that break a limit', 'x': [x['hour'] for x in hours], 'y': [x['bad'] for x in hours]}], 'Hour', 'number', kind='step')
    result.table('Outages that break a limit', [('name', 'Out of service'), ('hours', 'Hours a day', 0), ('at', 'Worst hour', 0), ('text', 'What happens then')], [{'name': n, **{k: w[k] for k in ('hours', 'at', 'text')}, **w['ref']} for n, w in sorted(worst.items(), key=lambda kv: -kv[1]['size'])])
    result.table('Hours', [('hour', 'Hour', 0), ('load', 'Load (%)', 0), ('bad', 'Critical outages', 0), ('intact', 'Intact network')], hours)
    result.note('Loads follow the profile; static generators ' + ('a solar day.' if ctx.text('renewable', 'constant') == 'solar' else 'stay constant unless a profile is entered.'))
    return result.done(critical=[x['bad'] for x in hours])
