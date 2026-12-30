# -*- coding: utf-8 -*-
"""Controllers of a designed offshore wind farm, as elements of its network diagram.

    Plant Supervisory Controller   leads the STATCOMs together to one target at the connection point: constant Q, voltage with
                                   Q-V droop, power factor, or an edge of the P-Q requirement
    Park Controllers               one for the turbines behind every offshore export busbar. They hold the reactive power the turbines
                                   feed into that busbar, or its voltage

They act at different places, so that they do not work against each other. In a design without STATCOMs one Park Controller for all
turbines takes over the target at the connection point. STATCOMs without a Plant Supervisory Controller hold the voltage of their own busbars;
nothing then controls the reactive power at the connection point.
"""
from __future__ import annotations

import contextlib
import io
import json
import math

from owf_network import build, export_busbars

PSC_MODES = {'Q': 'constant reactive power', 'V_droop': 'voltage with Q-V droop', 'cosphi': 'constant power factor', 'QP_max': 'upper edge of the P-Q requirement',
             'QP_min': 'lower edge of the P-Q requirement'}
PARK_MODES = {'design': 'cos phi 1 at the turbines, as in the design', 'Q': 'constant reactive power', 'V': 'constant voltage'}
CASES = ((1.0, 1.0), (0.5, 1.0), (0.1, 1.0), (1.0, 0.95), (1.0, 1.05))          # output and grid voltage of the check


def clean(raw, number, choices, flag):
    """The settings of the request; number, choices and flag: the checks of owf_design_electrisim."""
    return {'psc': flag(raw.get('psc', True)), 'mode': choices(raw.get('psc_mode'), tuple(PSC_MODES), ['Q'], 'Target of the Plant Supervisory Controller')[0],
            'q_mvar': number(raw.get('psc_q_mvar'), 'Reactive power at the connection point (Mvar)', -2000, 2000, default=0), 'vm_pu': number(raw.get('psc_vm_pu'), 'Voltage set point (pu)', 0.85, 1.15, default=1.0),
            'droop_pct': number(raw.get('psc_droop_pct'), 'Q-V droop (%)', 0.5, 20, default=4), 'cos_phi': number(raw.get('psc_cos_phi'), 'Power factor', 0.5, 1, default=1.0),
            'excitation': choices(raw.get('psc_excitation'), ('Overexcited', 'Underexcited'), ['Overexcited'], 'Direction of the reactive power')[0],
            'park': flag(raw.get('park', True)), 'park_mode': choices(raw.get('park_mode'), tuple(PARK_MODES), ['design'], 'Task of the Park Controllers')[0],
            'park_q_mvar': number(raw.get('park_q_mvar'), 'Reactive power of the turbines of an export circuit (Mvar)', -1000, 1000, default=0),
            'park_vm_pu': number(raw.get('park_vm_pu'), 'Voltage of the offshore busbar (pu)', 0.9, 1.1, default=1.0)}


def _target(ctx):
    """Reactive power (Mvar) wanted at the connection point for the active power there and the grid voltage."""
    c, pn = ctx['control'], ctx['installed_mw']
    q_ref = _q_ref(ctx)
    if c['mode'] == 'V_droop':
        return lambda p, u: max(-q_ref, min(q_ref, q_ref * 100.0 / c['droop_pct'] * (c['vm_pu'] - u)))
    if c['mode'] == 'cosphi':
        return lambda p, u: (1 if c['excitation'] == 'Overexcited' else -1) * abs(p) * math.tan(math.acos(c['cos_phi']))
    if c['mode'].startswith('QP'):
        points = _edge(ctx)
        return lambda p, u: _interp(points, p)
    return lambda p, u: c['q_mvar']


def _q_ref(ctx):
    """Reference of the droop: the largest reactive power of the requirement, at least a third of the installed power."""
    return max([0.33 * ctx['installed_mw']] + [max(abs(lo), abs(hi)) * ctx['installed_mw'] for _p, _u, lo, hi in ctx['requirement']])


def _edge(ctx):
    side = 2 if ctx['control']['mode'] == 'QP_max' else 1
    return [(row[0] * ctx['installed_mw'], row[side] * ctx['installed_mw']) for row in ctx['pq']] or [(0.0, 0.0)]


def _interp(points, x):
    if x <= points[0][0]:
        return points[0][1]
    for (a, b), (c, d) in zip(points, points[1:]):
        if x <= c:
            return d if c == a else b + (d - b) * (x - a) / (c - a)
    return points[-1][1]


def add(ctx, design, network, q_offshore):
    """Adds the controllers to a built network. q_offshore: [[(MW, Mvar)]] the turbines of every export circuit feed into its offshore
    busbar in the load flows of the design, over the output. Returns what was added, for the report."""
    c = ctx['control']
    if design.get('hvdc'):
        return []
    items = {e['name']: e for e in network.items}
    label = lambda name: items[name]['userFriendlyName']
    turbines = {}
    for e in network.items:
        hint = network.hints[e['name']]
        if hint['role'] == 'wt':
            turbines.setdefault(hint['circuit'], []).append(e)
    statcoms = [e for e in network.items if network.hints[e['name']]['role'] == 'statcom']
    machines = lambda rows: json.dumps([{'id': '', 'name': e['userFriendlyName'], 'connected': True, 'q_percent': round(100 / len(rows), 4)} for e in rows])
    points = json.dumps([{'p_mw': round(p, 3), 'q_mvar': round(q, 3)} for p, q in _edge(ctx)])
    added, supervised = [], bool(c['psc'] and statcoms)

    def put(typ, name, title, role, text, **fields):
        network.add(typ, name, title, role, None, enabled=True, **fields)
        added.append({'kind': 'psc' if typ.startswith('Plant') else 'park', 'name': title, 'text': text, 'poc': name in ('owf_psc', 'owf_park')})
    where = label('owf_poc')
    if supervised:
        kind = 'QP' if c['mode'].startswith('QP') else c['mode']
        put('PlantSupervisoryController', 'owf_psc', 'Plant Supervisory Controller', 'controller', f'{len(statcoms)} STATCOM(s) at {where}: {_words(ctx)}', control_bus=where, control_mode=kind, q_set_mvar=c['q_mvar'],
            vm_set_pu=c['vm_pu'], droop_percent=c['droop_pct'], q_ref_mvar=round(_q_ref(ctx), 3), cos_phi=c['cos_phi'], excitation=c['excitation'], qp_characteristic_json=points,
            statcoms_json=json.dumps([{'id': '', 'name': e['userFriendlyName']} for e in statcoms]), reactors_json='[]', statcom_band_percent=50)
    if not c['park']:
        return added
    common = dict(distribution_method='According to Rated Power', use_q_capability=True, consider_q_dispatch=True, q_change_response='same', node_selection='User Selection')
    if not statcoms:
        everyone = [e for rows in turbines.values() for e in rows]
        signed = (1 if c['excitation'] == 'Overexcited' else -1) * math.tan(math.acos(c['cos_phi']))
        mode = {'Q': dict(control_mode='Reactive Power Control', q_control_type='Const. Q', control_q_at=where, q_set_mvar=c['q_mvar']),
                'V_droop': dict(control_mode='Voltage Control', controlled_bus=where, vm_set_pu=c['vm_pu'], enable_droop=True, droop_percent=c['droop_pct'], q_rated_mvar=round(_q_ref(ctx), 3)),
                'cosphi': dict(control_mode='tan(phi) Control', control_q_at=where, tan_phi=round(signed, 6))}.get(
                    c['mode'], dict(control_mode='Reactive Power Control', q_control_type='Q(P)', control_q_at=where, qp_characteristic_json=points))
        put('ParkController', 'owf_park', 'Park Controller', 'controller', f'{len(everyone)} turbines at {where}: {_words(ctx)}', machines_json=machines(everyone), **common, **mode)
        return added
    groups = {}
    for i in sorted(turbines):
        groups.setdefault(export_busbars(design, i)[1], []).append(i)
    for n, (bus, circuits) in enumerate(groups.items(), 1):
        rows, at = [e for i in circuits for e in turbines[i]], label(bus)
        q = c['park_q_mvar'] * len(circuits)
        if c['park_mode'] == 'design':
            task = PARK_MODES['design'] if ctx.get('turbine_q') != 'compensate' else 'the reactive power of the design, with which the turbines compensate the export cables'
            curve = [{'p_mw': round(sum(x[0] for x in level), 3), 'q_mvar': round(sum(x[1] for x in level), 3)} for level in zip(*(q_offshore[i] for i in circuits))]
            curve = [r for i, r in enumerate(curve) if not i or r['p_mw'] > curve[i - 1]['p_mw'] + 1e-3]
            mode, text = dict(control_mode='Reactive Power Control', q_control_type='Q(P)', control_q_at=at, qp_characteristic_json=json.dumps(curve)), f'{task} (Q(P) characteristic)'
        elif c['park_mode'] == 'V':
            mode, text = dict(control_mode='Voltage Control', controlled_bus=at, vm_set_pu=c['park_vm_pu'], enable_droop=False), f'{c["park_vm_pu"]:g} pu'
        else:
            mode, text = dict(control_mode='Reactive Power Control', q_control_type='Const. Q', control_q_at=at, q_set_mvar=round(q, 3)), f'{q:.0f} Mvar'
        put('ParkController', f'owf_park_{n}', f'Park Controller {n}' if len(groups) > 1 else 'Park Controller', 'controller', f'{len(rows)} turbines at {at}: {text}', machines_json=machines(rows), **common, **mode)
    return added


def _words(ctx):
    c = ctx['control']
    return {'Q': f'{c["q_mvar"]:g} Mvar', 'V_droop': f'{c["vm_pu"]:g} pu with {c["droop_pct"]:g} % droop', 'cosphi': f'cos phi {c["cos_phi"]:g} {c["excitation"].lower()}'}.get(c['mode'], PSC_MODES[c['mode']])


def _has_target(added):
    """Does one of the controllers act at the connection point?"""
    return any(r['kind'] == 'psc' or r.get('poc') for r in added)


def check(ctx, design, network, has_target=True):
    """Load flows of the full network with its controllers: does the reactive power at the connection point follow the target?"""
    import pandapower as pp
    import pandapower_electrisim as el
    target, limit, rows = _target(ctx), max(1.0, 0.005 * ctx['installed_mw']), []
    rated = design['statcom_mvar'] * len(design['circuits'])
    for output, u in CASES:
        data = {k: dict(e) for k, e in network.dict().items()}
        for e in data.values():
            if e['typ'] == 'Wind Turbine':          # as a set point, not from the wind speed
                e['p_mw'] = str(float(e['p_mw']) * output)
                e['wind_speed_ms'] = str(_speed(e, output))
            elif e['typ'].startswith('External Grid'):
                e['vm_pu'] = str(u)
        row = {'output': output, 'u_pu': u}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                net = pp.create_empty_network(f_hz=design['frequency'])
                el.create_other_elements(data, net, None, el.create_busbars(data, net))
                el.powerflow(net, 'nr', True, 'dc', False, data, None)
        except Exception as exc:
            rows.append({**row, 'error': f'{type(exc).__name__}'})
            continue
        if not getattr(net, 'converged', False):
            rows.append({**row, 'error': 'no solution'})
            continue
        p, q = -float(net.res_ext_grid.p_mw.sum()), -float(net.res_ext_grid.q_mvar.sum())
        given = -float(net.res_ssc.q_mvar.sum()) if len(net.get('ssc', ())) else None
        machines = float(net.res_sgen.q_mvar.sum())
        lo, hi = (float(net.sgen[k].sum()) if k in net.sgen else float('nan') for k in ('min_q_mvar', 'max_q_mvar'))
        vm = net.res_bus.vm_pu.dropna()
        rows.append({**row, 'p_mw': p, 'q_mvar': q, 'target_mvar': target(p, u) if has_target else None, 'statcom_mvar': given, 'turbines_mvar': machines, 'vm_min': float(vm.min()), 'vm_max': float(vm.max()),
                     'met': not has_target or abs(q - target(p, u)) <= limit, 'at_limit': bool(rated and given is not None and abs(abs(given) - rated) < 0.02 * rated),
                     'turbines_at_limit': bool(machines <= 0.99 * lo or machines >= 0.99 * hi) if hi > 1 > -1 > lo else False})
    return rows


def _speed(element, output):
    """Wind speed at which the power curve of the element gives this share of its rated power."""
    curve = json.loads(element['wind_power_curve_json'])
    top = max(r['p_mw'] for r in curve)
    rising = curve[:next(i for i, r in enumerate(curve) if r['p_mw'] >= top) + 1]
    for a, b in zip(rising, rising[1:]):
        if a['p_mw'] <= output * top <= b['p_mw'] and b['p_mw'] > a['p_mw']:
            return round(a['v_ms'] + (b['v_ms'] - a['v_ms']) * (output * top - a['p_mw']) / (b['p_mw'] - a['p_mw']), 5)
    return rising[-1]['v_ms']


def result(ctx, design, network, added):
    """The finding for the list of checks, or None without controllers."""
    if not added:
        return None
    has_target = _has_target(added)
    rows = check(ctx, design, network, has_target)
    bad = [r for r in rows if 'error' in r or not r['met']]
    name = 'Plant Supervisory Controller' if added[0]['kind'] == 'psc' else 'Park Controller' + ('s' if len(added) > 1 else '')
    def why(r):
        if r['at_limit']:
            return ', the STATCOMs are at their rating'
        if given_by_turbines and r['turbines_at_limit']:
            return ', the turbines are at the limits of their reactive power'
        return '' if given_by_turbines else ', the controllers of the turbines and of the STATCOMs work against each other'
    given_by_turbines = added[0]['kind'] == 'park'
    words = lambda r: f'{100 * r["output"]:.0f} % output and {r["u_pu"]:g} pu grid voltage'
    if not has_target:
        text = f'{len(added)} Park Controller(s) lead the turbines. Without a Plant Supervisory Controller the STATCOMs hold the voltage of their own busbars, and nothing holds the reactive power at the connection point: ' + \
            ', '.join(f'{r["q_mvar"]:.0f} Mvar at {100 * r["output"]:.0f} % output and {r["u_pu"]:g} pu' for r in rows if 'error' not in r) + '.'
        return {'status': 'review', 'text': text, 'rows': rows, 'controllers': added, 'mode': None}
    if not bad:
        text = f'The {name} holds the target at the connection point ({_words(ctx)}) in load flows of the full network at {len(rows)} operating points.'
    else:
        text = f'The {name} does not reach the target ({_words(ctx)}) at ' + '; '.join(
            words(r) + (': no load flow solution' if 'error' in r else f': {r["q_mvar"]:.0f} instead of {r["target_mvar"]:.0f} Mvar' + why(r)) for r in bad) + \
            '. The tap changers stay in the position of the diagram in this check.'
    return {'status': 'review' if bad else 'pass', 'text': text, 'rows': rows, 'controllers': added, 'mode': ctx['control']['mode']}
