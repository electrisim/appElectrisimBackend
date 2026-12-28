"""Overvoltage cascade: one unit or line trips, the voltage rises, and generating units trip one after the other.

The chain behind the Iberian blackout of 28 April 2025. A plant that absorbs reactive power trips; its
absorption is gone and the lines it loaded give up less reactive power to their own reactance; the voltage
rises and reaches the overvoltage setting of the next plant.

For every first event (loss of a generating unit, a line, a transformer or a load) the study follows the
chain as a sequence of steady states:

- after each change the load flow is solved again, with transformer taps and switched shunts as they were
  (they need seconds to minutes) and voltage-controlled generators holding their set point within Q limits;
- a unit whose voltage is above its setting starts its delay, and trips when the voltage is still above the
  setting at the end of it; a voltage that falls back below resets the delay;
- with automatic shunt reactors, the reactors that are out of service on the diagram switch in after their
  own delay when the voltage at their bus is above a threshold;
- the chain ends when nothing is above its setting, or when the load flow has no solution any more.

The same events are repeated with one measure at a time (voltage control instead of fixed power factor,
automatic reactors, a higher setting), so the measures can be compared.

Not covered: the fast electromechanical and converter dynamics, loss of synchronism, frequency and load
shedding, and the voltage dependence of loads.
"""
from __future__ import annotations

import copy
import json
import math
import time
import warnings

import numpy as np
import pandapower as pp

import pandapower_electrisim as pe

MAX_EVENTS = 400
MAX_STEPS = 60
TIME_FOR_RUN_S = 60.0        # the chosen settings
TIME_FOR_ALL_S = 100.0       # with the comparison of measures
SAME_TIME_S = 1e-3
EVENT_KINDS = ('unit', 'line', 'trafo', 'load')
UNNAMED = {'sgen': 'Generator', 'gen': 'Generator', 'storage': 'Storage', 'load': 'Load', 'shunt': 'Reactor'}


class CascadeError(ValueError):
    """The study cannot run; the message tells the user why."""


def _num(value, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clip(value, default, low, high):
    return min(max(_num(value, default), low), high)


def _flag(value, default=False):
    if value is None or value == '':
        return default
    return str(value).strip().lower() in ('true', '1', 'yes', 'on')


def _friendly(net, table, idx):
    raw = str(net[table].at[idx, 'name'])
    label = (getattr(net, 'user_friendly_names', None) or {}).get(raw)
    if label not in (None, '') and str(label).strip() and not str(label).startswith('mxCell'):
        return str(label).strip()
    if (raw.startswith('mxCell') or raw in ('None', 'nan', '')) and table in UNNAMED:      # drawn without a name: say what and where it is
        return f"{UNNAMED[table]} at {_friendly(net, 'bus', net[table].at[idx, 'bus'])}"
    return raw


def _add_labels(net, in_data):
    """Names from the diagram for the elements that the network builder leaves without one (shunts)."""
    labels = getattr(net, 'user_friendly_names', None) or {}
    for element in (in_data or {}).values():
        if isinstance(element, dict) and element.get('name') and element.get('userFriendlyName'):
            labels.setdefault(str(element['name']), element['userFriendlyName'])
    net.user_friendly_names = labels


def _element_id(net, table, idx):
    if 'id' in net[table].columns:
        value = net[table].at[idx, 'id']
        if value is not None and str(value) not in ('', 'nan', 'None'):
            return str(value)
    return str(net[table].at[idx, 'name'])


def _keys(net, table, idx):
    return {str(net[table].at[idx, 'name']), _element_id(net, table, idx), _friendly(net, table, idx)}


def _unit_settings(raw):
    """{key: {'trip_pu', 'delay_s', 'can_trip'}} from the dialog's table (JSON text or dict)."""
    if isinstance(raw, dict):
        return raw
    if not str(raw or '').strip():
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        raise CascadeError('The table of protection settings could not be read.')
    return data if isinstance(data, dict) else {}


class _Grid:
    """The network of the study, changed in place and put back after each event."""

    def __init__(self, net):
        self.net = net
        self.solves = 0
        self.q_lims = bool(pe._electrisim_enforce_q_lims_kw(net).get('enforce_q_lims'))
        self.tables = [t for t in ('sgen', 'gen', 'storage', 'load', 'line', 'trafo', 'trafo3w', 'shunt')
                       if len(getattr(net, t, ()))]
        self.start = {t: net[t].in_service.copy() for t in self.tables}
        self.parallel = net.line.parallel.copy() if len(net.line) else None
        self.trafo_parallel = net.trafo.parallel.copy() if len(net.trafo) else None
        self.steps = net.shunt.step.copy() if len(net.shunt) else None

    def reset(self):
        for t in self.tables:
            self.net[t]['in_service'] = self.start[t].copy()
        if self.parallel is not None:
            self.net.line['parallel'] = self.parallel.copy()
        if self.trafo_parallel is not None:
            self.net.trafo['parallel'] = self.trafo_parallel.copy()
        if self.steps is not None:
            self.net.shunt['step'] = self.steps.copy()

    def solve(self, warm=True):
        """Bus voltages in p.u., or None when the load flow has no solution."""
        self.solves += 1
        kw = {'calculate_voltage_angles': True, 'enforce_q_lims': self.q_lims}
        for extra in ([{'init': 'results', 'max_iteration': 30}] if warm else []) + [
                {'init': 'dc', 'max_iteration': 50}, {'init': 'flat', 'max_iteration': 60}]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    pe.electrisim_runpp(self.net, algorithm='nr', **kw, **extra)
            except Exception:
                continue
            vm = self.net.res_bus.vm_pu
            if bool(self.net.converged) and vm.notna().any() and float(vm.min(skipna=True)) > 0.3:
                return vm.copy()
        return None


def _units(net, settings, trip_pu, delay_s):
    """Generating units: static generators, generators and storage that deliver power."""
    units = []
    for table, sign in (('sgen', 1.0), ('gen', 1.0), ('storage', -1.0)):
        df = getattr(net, table, None)
        if df is None or df.empty:
            continue
        for idx in df.index:
            if not bool(df.at[idx, 'in_service']) or not bool(net.bus.at[df.at[idx, 'bus'], 'in_service']):
                continue
            if table == 'gen' and str(df.at[idx, 'name']).startswith(pe._SSC_EQUIV_PREFIX):
                continue   # a STATCOM solved as a voltage source
            p = sign * float(net[f'res_{table}'].p_mw.at[idx])
            if not math.isfinite(p) or p <= 1e-6:
                continue
            q = sign * float(net[f'res_{table}'].q_mvar.at[idx])
            own = next((settings[k] for k in _keys(net, table, idx) if k in settings), {})
            slack = table == 'gen' and 'slack' in df.columns and bool(df.at[idx, 'slack'])
            units.append({
                'table': table, 'index': idx, 'bus': int(df.at[idx, 'bus']), 'p': p, 'q': q,
                'id': _element_id(net, table, idx), 'name': _friendly(net, table, idx),
                'trip_pu': _clip(own.get('trip_pu'), trip_pu, 0.8, 3.0),
                'delay_s': _clip(own.get('delay_s'), delay_s, 0.0, 600.0),
                'can_trip': not slack and _flag(own.get('can_trip'), True), 'slack': slack,
                'holds_v': table == 'sgen' and _flag(own.get('holds_v')),
            })
    return units


def _events(net, units, kinds):
    out = []
    if 'unit' in kinds:
        out += [{'kind': 'unit', 'table': u['table'], 'index': u['index'], 'name': u['name'], 'id': u['id'],
                 'text': f"Loss of {u['name']}", 'mw': u['p']} for u in units if not u['slack']]
    for kind, table in (('line', 'line'), ('trafo', 'trafo'), ('trafo', 'trafo3w'), ('load', 'load')):
        df = getattr(net, table, None)
        if kind not in kinds or df is None or df.empty:
            continue
        for idx in df.index:
            if not bool(df.at[idx, 'in_service']):
                continue
            name = _friendly(net, table, idx)
            par = int(_num(df.at[idx, 'parallel'], 1)) if 'parallel' in df.columns else 1
            what = {'line': 'line', 'trafo': 'transformer', 'load': 'load'}[kind]
            called = name if name.lower().startswith(what) else f'{what} {name}'      # not "load Load North"
            text = f'Loss of one circuit of {called}' if par > 1 else f'Loss of {called}'
            out.append({'kind': kind, 'table': table, 'index': idx, 'name': name, 'id': _element_id(net, table, idx),
                        'text': text, 'mw': 0.0, 'parallel': par})
    return out


def _apply_event(net, event):
    df = net[event['table']]
    if event.get('parallel', 1) > 1:
        df.at[event['index'], 'parallel'] = event['parallel'] - 1
    else:
        df.at[event['index'], 'in_service'] = False


def _voltage_controlled(net, units, q_range, base, chosen=False):
    """A copy of the network where static generators (``chosen``: only those marked holds_v) hold their voltage before the event within +-Q limits.

    ``base``: the bus voltages before the event (the result tables of ``net`` hold the last state solved).
    A plant beside an External Grid or a voltage-controlled generator stays as it is: that bus is held already.
    Returns the network and the units pointing at the new generators.
    """
    work = copy.deepcopy(net)
    held = {int(b) for b, on in zip(net.ext_grid.bus, net.ext_grid.in_service) if on}
    if len(net.gen):
        held |= {int(b) for b, on in zip(net.gen.bus, net.gen.in_service) if on}
    if 'controllable' not in work.gen.columns:
        work.gen['controllable'] = True
    if len(work.gen) and not pe._electrisim_enforce_q_lims_kw(net).get('enforce_q_lims'):
        work.gen['min_q_mvar'], work.gen['max_q_mvar'] = -1e6, 1e6      # as in the run it is compared with
    moved = []
    for u in units:
        if u['table'] != 'sgen' or u['bus'] in held or (chosen and not u['holds_v']):
            moved.append(dict(u))
            continue
        reach = q_range * u['p']
        work.sgen.at[u['index'], 'in_service'] = False
        g = pp.create_gen(work, u['bus'], p_mw=u['p'], vm_pu=float(base.at[u['bus']]),
                          min_q_mvar=min(-reach, u['q']), max_q_mvar=max(reach, u['q']),
                          name=str(net.sgen.at[u['index'], 'name']))
        moved.append({**u, 'table': 'gen', 'index': g})
    return work, moved


def run_event(grid, units, event, reactors=None, reactor_pu=1.05, reactor_s=1.0):
    """Follow the chain of one first event. ``reactors``: shunt indices that may switch in, or None."""
    net = grid.net
    grid.reset()
    _apply_event(net, event)
    alive = {i for i, u in enumerate(units) if not (event['kind'] == 'unit' and u['table'] == event['table']
                                                    and u['index'] == event['index'])}
    waiting = {('unit', i): None for i in alive if units[i]['can_trip']}
    for s in reactors or []:
        waiting[('reactor', s)] = None
    steps, t = [], 0.0
    actions = [{'what': 'event', 'name': event['name'], 'id': event['id'], 'mw': event['mw']}]
    cut_off = 0.0
    solved = True
    while True:
        vm = grid.solve()
        if vm is None:
            solved = False
            steps.append({'t': t, 'actions': actions, 'v': None, 'vmax': None})
            break
        dead = [i for i in alive if not math.isfinite(_num(vm.get(units[i]['bus']), float('nan')))]
        for i in dead:      # the event has cut the unit off from the grid
            alive.discard(i)
            waiting.pop(('unit', i), None)
            cut_off += units[i]['p']
            actions.append({'what': 'cut_off', 'name': units[i]['name'], 'id': units[i]['id'], 'mw': units[i]['p']})
        steps.append({'t': t, 'actions': actions, 'vmax': float(vm.max(skipna=True)),
                      'v': [None if not math.isfinite(_num(vm.get(u['bus']), float('nan'))) else float(vm.at[u['bus']])
                            for u in units]})
        if len(steps) >= MAX_STEPS:
            break
        due = {}
        for key, since in waiting.items():
            what, i = key
            if what == 'unit':
                over, delay = vm.at[units[i]['bus']] > units[i]['trip_pu'] + 1e-9, units[i]['delay_s']
            else:
                v_bus = _num(vm.get(net.shunt.at[i, 'bus']), 0.0)
                over, delay = v_bus > reactor_pu + 1e-9, reactor_s
            waiting[key] = (t if since is None else since) if over else None
            if over:
                due[key] = waiting[key] + delay
        if not due:
            break
        t = max(t, min(due.values()))
        actions = []
        for key, when in due.items():
            if when > t + SAME_TIME_S:
                continue
            what, i = key
            waiting.pop(key)
            if what == 'unit':
                net[units[i]['table']].at[units[i]['index'], 'in_service'] = False
                alive.discard(i)
                actions.append({'what': 'trip', 'name': units[i]['name'], 'id': units[i]['id'], 'mw': units[i]['p']})
            else:
                net.shunt.at[i, 'in_service'] = True
                if _num(net.shunt.at[i, 'step'], 1.0) == 0:
                    net.shunt.at[i, 'step'] = net.shunt.at[i, 'max_step']
                actions.append({'what': 'reactor', 'name': _friendly(net, 'shunt', i),
                                'id': _element_id(net, 'shunt', i), 'mw': 0.0, 'mvar': _reactor_mvar(net, i)})
    grid.reset()
    tripped = sum(a['mw'] for s in steps for a in s['actions'] if a['what'] == 'trip')
    n_trips = sum(a['what'] == 'trip' for s in steps for a in s['actions'])
    return {'event': event, 'steps': steps, 'solved': solved, 'tripped_mw': tripped, 'trips': n_trips,
            'first_mw': event['mw'] + cut_off, 'total_mw': event['mw'] + cut_off + tripped,
            'duration_s': steps[-1]['t'], 'vmax': max((s['vmax'] for s in steps if s['vmax'] is not None), default=None)}


def _reactor_mvar(net, idx):
    """Rated Mvar of a reactor once it is switched in."""
    row = net.shunt.loc[idx]
    return float(row.q_mvar) * (_num(row.get('step'), 1.0) or _num(row.get('max_step'), 1.0))


def _spare_reactors(net):
    """Shunt reactors that stand ready: drawn on the diagram but out of service, or at step 0."""
    out = []
    for i in net.shunt.index:
        row = net.shunt.loc[i]
        off = not bool(row.in_service) or (_num(row.get('step'), 1.0) == 0 and _num(row.get('max_step'), 0.0) > 0)
        if off and float(row.q_mvar) > 0 and bool(net.bus.at[row.bus, 'in_service']):
            out.append(i)
    return out


def _summary(runs):
    worst = max(runs, key=lambda r: (r['tripped_mw'], not r['solved']))
    return {'max_tripped_mw': round(worst['tripped_mw'], 3), 'max_total_mw': round(max(r['total_mw'] for r in runs), 3),
            'events_with_cascade': sum(r['trips'] > 0 for r in runs), 'no_solution': sum(not r['solved'] for r in runs)}


def overvoltage_cascade_study(net, params, in_data=None):
    """Run the study; returns a JSON string (``{"error": ...}`` when it cannot run)."""
    try:
        _add_labels(net, in_data)
        return json.dumps(pe._sanitize_for_strict_json(_study(net, params or {})))
    except CascadeError as e:
        return json.dumps({'error': str(e)})


def _study(net, params):
    clock = time.monotonic()
    notes = []
    trip_pu = _clip(params.get('trip_pu'), 1.10, 0.8, 3.0)
    delay_s = _clip(params.get('delay_s'), 1.0, 0.0, 600.0)
    kinds = [k for k in str(params.get('events') or 'unit,line').replace(' ', '').split(',') if k in EVENT_KINDS]
    if not kinds:
        raise CascadeError('Choose at least one kind of first event.')
    plan = {
        'q_mode': params.get('q_mode') if params.get('q_mode') in ('voltage', 'chosen') else 'as_drawn',
        'q_range': _clip(params.get('q_range_percent'), 33.0, 0.0, 200.0) / 100.0,
        'reactors': _flag(params.get('reactors_auto')),
        'reactor_pu': _clip(params.get('reactor_pu'), 1.05, 0.8, 2.0),
        'reactor_s': _clip(params.get('reactor_delay_s'), 1.0, 0.0, 600.0),
        'other_trip_pu': _clip(params.get('compare_trip_pu'), 1.15, 0.8, 3.0),
    }
    limit_mw = max(_num(params.get('limit_mw'), 0.0), 0.0)
    if not len(net.ext_grid) and not (len(net.gen) and 'slack' in net.gen.columns and net.gen.slack.any()):
        raise CascadeError('The network needs an External Grid (or a slack generator) that balances the lost power.')

    try:
        pe.electrisim_runpp_robust(net, calculate_voltage_angles=True, **pe._electrisim_enforce_q_lims_kw(net))
    except Exception as e:
        raise CascadeError(f'The load flow before the first event does not solve: {e}')
    grid = _Grid(net)
    base = grid.solve()
    if base is None:
        raise CascadeError('The load flow before the first event does not solve.')
    units = _units(net, _unit_settings(params.get('units')), trip_pu, delay_s)
    if not units:
        raise CascadeError('No generating unit delivers power. Draw the plants as Static Generators or Generators.')
    above = [u for u in units if u['can_trip'] and base.at[u['bus']] > u['trip_pu'] + 1e-9]
    if above:
        raise CascadeError('Before any event the voltage is already above the overvoltage setting of '
                           + ', '.join(f"{u['name']} ({base.at[u['bus']]:.3f} p.u., setting {u['trip_pu']:g})" for u in above[:6])
                           + '. Correct the operating point or the settings first.')
    events = _events(net, units, kinds)
    if not events:
        raise CascadeError('There is nothing in service on the diagram for the chosen kinds of first event.')
    if len(events) > MAX_EVENTS:
        notes.append(f'{len(events)} first events are possible; the {MAX_EVENTS} units with the most power and the first '
                     'lines, transformers and loads were studied.')
        events = sorted(events, key=lambda e: -e['mw'])[:MAX_EVENTS]
    spare = _spare_reactors(net)

    if plan['q_mode'] == 'chosen' and not any(u['holds_v'] for u in units):
        notes.append('No plant is marked to hold the voltage, so every plant keeps its reactive power as drawn.')

    held = {}       # networks with voltage control: at all plants, at the chosen ones

    def variant(q_mode, reactors, setting=None, until=TIME_FOR_ALL_S):
        use_grid, use_units = grid, units
        if q_mode != 'as_drawn':
            if q_mode not in held:
                work, moved = _voltage_controlled(net, units, plan['q_range'], base, q_mode == 'chosen')
                work = _Grid(work)
                work.q_lims = True
                if work.solve(warm=False) is None:
                    raise CascadeError('The load flow with voltage control at the plants does not solve.')
                held[q_mode] = work, moved
            use_grid, use_units = held[q_mode]
        if setting is not None:
            use_units = [{**u, 'trip_pu': max(u['trip_pu'], setting)} for u in use_units]
        runs = []
        for event in events:
            ev = event
            if q_mode != 'as_drawn' and event['kind'] == 'unit':     # the same plant, maybe a voltage-controlled one now
                u = use_units[next(i for i, x in enumerate(units) if x['table'] == event['table'] and x['index'] == event['index'])]
                ev = {**event, 'table': u['table'], 'index': u['index']}
            if runs and time.monotonic() - clock > until:
                break
            runs.append(run_event(use_grid, use_units, ev, spare if reactors else None, plan['reactor_pu'], plan['reactor_s']))
        return runs

    runs = variant(plan['q_mode'], plan['reactors'], until=TIME_FOR_RUN_S)
    if len(runs) < len(events):
        notes.append(f'The study stopped after {TIME_FOR_RUN_S:g} s: {len(runs)} of {len(events)} first events were followed. '
                     'Choose fewer kinds of first event to cover the rest.')

    comparison = [{'key': 'run', 'name': 'This run', **_summary(runs)}]
    rows = []
    if plan['q_mode'] != 'voltage' and any(u['table'] == 'sgen' for u in units):
        rows.append(('voltage', f"All plants control the voltage (Q up to {100 * plan['q_range']:g} % of P)", ('voltage', plan['reactors'], None)))
    if plan['q_mode'] != 'as_drawn':
        rows.append(('fixed', 'All plants with fixed Q, as drawn', ('as_drawn', plan['reactors'], None)))
    if spare and not plan['reactors']:
        rows.append(('reactors', f"Spare reactors switch in after {plan['reactor_s']:g} s", (plan['q_mode'], True, None)))
    if plan['other_trip_pu'] > min(u['trip_pu'] for u in units):
        rows.append(('setting', f"Overvoltage setting at least {plan['other_trip_pu']:g} p.u.", (plan['q_mode'], plan['reactors'], plan['other_trip_pu'])))
    unsolved = 0
    for key, name, spec in rows:
        try:
            other = variant(*spec) if len(runs) == len(events) and time.monotonic() - clock < TIME_FOR_ALL_S else []
        except CascadeError as e:       # a measure that cannot be compared does not cost the user the run itself
            unsolved += 1
            notes.append(f'Not compared: {name}. {e}')
            continue
        if len(other) == len(events):
            comparison.append({'key': key, 'name': name, **_summary(other)})
    if len(comparison) + unsolved <= len(rows):
        notes.append('Not every measure was compared: the network is too large for the time a study may take.')
    if not spare:
        notes.append('No shunt reactor stands ready: draw spare reactors and set them out of service to compare automatic switching.')
    if any(not r['solved'] for r in runs):
        notes.append('Some chains end without a load-flow solution: the remaining network cannot carry the power at a stable '
                     'voltage. Take that as a collapse, and simulate the case dynamically.')

    out = []
    for r in sorted(runs, key=lambda r: (-r['tripped_mw'], r['solved'], -(r['vmax'] or 0))):
        e = r['event']
        out.append({'kind': e['kind'], 'id': e['id'], 'name': e['name'], 'text': e['text'], 'trips': r['trips'],
                    'tripped_mw': round(r['tripped_mw'], 3), 'first_mw': round(r['first_mw'], 3), 'total_mw': round(r['total_mw'], 3),
                    'duration_s': round(r['duration_s'], 4), 'vmax': None if r['vmax'] is None else round(r['vmax'], 4),
                    'solved': r['solved'],
                    'steps': [{'t': round(s['t'], 4), 'vmax': None if s['vmax'] is None else round(s['vmax'], 4),
                               'v': None if s['v'] is None else [None if v is None else round(v, 4) for v in s['v']],
                               'actions': [{**a, 'mw': round(a['mw'], 3)} for a in s['actions']]} for s in r['steps']]})
    total = sum(u['p'] for u in units)
    return {
        'study': 'overvoltage_cascade',
        'settings': {'trip_pu': trip_pu, 'delay_s': delay_s, 'events': kinds, 'limit_mw': limit_mw,
                     'q_mode': plan['q_mode'], 'q_range_percent': 100 * plan['q_range'], 'reactors_auto': plan['reactors'],
                     'reactor_pu': plan['reactor_pu'], 'reactor_delay_s': plan['reactor_s'], 'compare_trip_pu': plan['other_trip_pu']},
        'summary': {'generation_mw': round(total, 3), 'events': len(runs), 'units': len(units),
                    'spare_reactors': len(spare), 'spare_mvar': round(sum(_reactor_mvar(net, i) for i in spare), 1),
                    'events_over_limit': sum(bool(limit_mw) and r['total_mw'] > limit_mw for r in runs),
                    'duration_s': round(max((r['duration_s'] for r in runs if r['trips']), default=0.0), 3), **_summary(runs)},
        'units': [{'id': u['id'], 'name': u['name'], 'bus': _friendly(net, 'bus', u['bus']),
                   'vn_kv': float(net.bus.at[u['bus'], 'vn_kv']), 'p_mw': round(u['p'], 3), 'q_mvar': round(u['q'], 3),
                   'v_before': round(float(base.at[u['bus']]), 4), 'trip_pu': u['trip_pu'], 'delay_s': u['delay_s'],
                   'can_trip': u['can_trip'],
                   'holds_v': u['table'] == 'sgen' and (plan['q_mode'] == 'voltage' or (plan['q_mode'] == 'chosen' and u['holds_v'])),
                   'trips_in': sum(any(a['what'] == 'trip' and a['id'] == u['id'] for s in r['steps'] for a in s['actions']) for r in runs)}
                  for u in units],
        'events': out, 'comparison': comparison, 'load_flows': grid.solves + sum(g.solves for g, _ in held.values()),
        'notes': notes,
    }
