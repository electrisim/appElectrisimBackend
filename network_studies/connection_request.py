"""Connection request: may a new plant, load or motor connect at this bus?

Voltage change, switching, flicker, harmonics and short-circuit contribution at the point of
connection, with the short-circuit power and impedance angle taken from the network of the diagram.
"""
from __future__ import annotations

import math

import pandapower as pp
import pandapower.shortcircuit as sc

import pandapower_electrisim as pe

from .common import Result, StudyError, fmt, number, text_rows

# Permissible harmonic current in A per MVA of short-circuit power at 10 kV (German medium-voltage
# guideline of 2008); at another voltage it scales with 10 kV / Un.
CURRENT_LIMIT_10KV = {5: 0.058, 7: 0.082, 11: 0.052, 13: 0.038, 17: 0.022, 19: 0.018, 23: 0.012, 25: 0.010}


# Rule sets: slow change, switching, Plt (%, %, -), unbalance (%), commutation notch depth (%), harmonic method.
# Values as commonly published; they are defaults that the window can override.
RULES = {
    'general': {'name': 'Common values', 'lv': (3.0, 3.0, 0.5, 2.0, 5.0), 'mv': (2.0, 2.0, 0.46, 2.0, 5.0), 'harmonics': 'bdew'},
    'bdew': {'name': 'German medium-voltage guideline 2008', 'lv': (3.0, 3.0, 0.5, 0.7, 5.0), 'mv': (2.0, 2.0, 0.46, 0.7, 2.5), 'harmonics': 'bdew'},
    'vde_lv': {'name': 'VDE-AR-N 4105 (low voltage)', 'lv': (3.0, 3.0, 0.5, 0.7, 5.0), 'mv': (3.0, 3.0, 0.5, 0.7, 5.0), 'harmonics': 'vde_lv'},
    'vde_mv': {'name': 'VDE-AR-N 4110 (medium voltage)', 'lv': (2.0, 2.0, 0.5, 0.7, 2.5), 'mv': (2.0, 2.0, 0.5, 0.7, 2.5), 'harmonics': 'bdew'},
    'dach': {'name': 'D-A-CH-CZ technical rules', 'lv': (3.0, 3.0, 0.65, 0.7, 5.0), 'mv': (2.0, 2.0, 0.65, 0.7, 5.0), 'harmonics': 'dach'},
}
VDE_LV = {3: 3.0, 5: 1.5, 7: 1.0, 9: 0.7, 11: 0.5, 13: 0.4, 17: 0.3, 19: 0.25, 23: 0.2, 25: 0.15}          # A per MVA
DACH = {3: 6.0, 5: 15.0, 7: 10.0, 11: 5.0, 13: 4.0, 17: 2.0, 19: 1.5}                                         # per mille of the own current


def _limit_current(h, vn_kv, sk_mva, method='bdew', i_rated=0.0, s_mva=1.0):
    if method == 'dach':
        return DACH.get(h, 1.0) / 1000 * math.sqrt(sk_mva / s_mva) * i_rated
    if method == 'vde_lv':
        base = VDE_LV.get(h) or ((1.5 / h if h % 2 == 0 else 3.75 / h) if h < 40 else 4.5 / h)
        return base * sk_mva
    if h in CURRENT_LIMIT_10KV:
        base = CURRENT_LIMIT_10KV[h]
    elif h % 2 == 0:
        base = 0.06 / h
    elif h < 40:
        base = 0.01 * 25 / h
    else:
        base = 0.18 / h
    return base * sk_mva * 10.0 / vn_kv


def run(ctx):
    ctx.require_network('Connection request')
    converters = ctx.fix_converters()
    net = ctx.net
    buses = ctx.buses_from('bus_id') or ctx.buses_from('bus_ids')
    if not buses:
        raise StudyError('Choose the bus where the installation connects.')
    bus = buses[0]
    kind = ctx.text('kind', 'generation')
    s_mva = ctx.num('s_mva', None, 0)
    if not s_mva:
        raise StudyError('Enter the rated apparent power of the installation.')
    pf = ctx.num('power_factor', 1.0, 0.1, 1.0)
    absorbing = ctx.text('reactive', 'absorbs') == 'absorbs'
    ctx.solve()
    if bus not in ctx.supplied():
        raise StudyError(f"Bus {ctx.name('bus', bus)} is not supplied.")
    vn = float(net.bus.vn_kv.at[bus])
    lv = vn <= 1.0
    rules = RULES.get(ctx.text('rules', 'general'), RULES['general'])
    preset = rules['lv' if lv else 'mv']
    lim_static, lim_switch, lim_plt = ctx.num('limit_static_percent', preset[0], 0.1), ctx.num('limit_switching_percent', preset[1], 0.1), ctx.num('limit_plt', preset[2], 0.01)

    # short-circuit power without the new installation, lowest case: it decides the voltage quality
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    ctx.short_circuit_defaults()
    saved = net.sgen.in_service.copy() if len(net.sgen) else None
    try:
        if saved is not None:
            net.sgen['in_service'] = False      # converters do not stiffen the voltage
        levels = {}
        for case in ('min', 'max'):
            sc.calc_sc(net, fault='3ph', case=case, ip=False, ith=False)
            levels[case] = (float(net.res_bus_sc.ikss_ka.at[bus]), float(net.res_bus_sc.rk_ohm.at[bus]), float(net.res_bus_sc.xk_ohm.at[bus]))
    except Exception as exc:
        raise StudyError('The short-circuit power at the bus could not be calculated. Enter the short-circuit power (max and min) and R/X of the External Grid '
                         f'and the short-circuit data of the generators. ({exc})')
    finally:
        if saved is not None:
            net.sgen['in_service'] = saved
    ik, rk, xk = levels['min']
    given = ctx.num('sk_mva', None, 0)
    sk = given or math.sqrt(3) * vn * ik
    psi = math.atan2(xk, rk)

    # 1. slow voltage change: load flow with and without
    p, q = s_mva * pf, s_mva * math.sqrt(1 - pf ** 2)
    v0 = net.res_bus.vm_pu.copy()
    loading0 = {(t, i): value for t, i, value in ctx.branch_loadings()}
    if kind == 'generation':
        pp.create_sgen(net, bus, p_mw=p, q_mvar=-q if absorbing else q, name='__request__')
    else:
        pp.create_load(net, bus, p_mw=p, q_mvar=q if absorbing else -q, name='__request__')
    solved = ctx.try_solve()
    checks = []

    def check(name, value, limit, unit, basis, digits=2):
        checks.append({'check': name, 'value': value, 'limit': limit, 'unit': unit, 'use': 100 * value / limit if limit else None, 'basis': basis,
                       'ok': 'yes' if value <= limit * (1 + 1e-9) else 'no', '_tone': 'good' if value <= limit * (1 + 1e-9) else 'bad'})
    where = bus
    if solved:
        change = 100 * (net.res_bus.vm_pu - v0).abs()
        where = int(change.idxmax())
        check('Slow voltage change', float(change.max()), lim_static, '%', f"load flow with and without the installation; largest at {ctx.name('bus', where)}")
        # only branches the installation loads more: an overload elsewhere is not its doing
        overload = [(t, i, value) for t, i, value in ctx.branch_loadings() if value > loading0.get((t, i), 0.0) + 0.01]
        if overload:
            t, i, value = max(overload, key=lambda item: item[2])
            check('Highest loading', value, 100.0, '%', ctx.name(t, i))
    # 2. switching
    k_i = ctx.num('inrush_factor', 1.2 if kind == 'generation' else 5.0, 0)
    units = int(ctx.num('units', 1, 1, 10000))
    s_unit = s_mva / units
    phi = ctx.num('inrush_angle', -math.degrees(math.acos(pf)) if kind == 'generation' else 75.0, -180, 180)
    # dU = S * cos(psi - phi) / Sk; without a known angle the full S / Sk is the safe value
    exact = ctx.flag('use_angle', False)
    share = abs(math.cos(psi - math.radians(phi))) if exact else 1.0
    check('Voltage change when one unit switches', 100 * k_i * s_unit / sk * share, lim_switch, '%', f'{k_i:g} × {fmt(s_unit, 3)} MVA / {fmt(sk, 1)} MVA')
    # 3. flicker
    c_flicker = ctx.num('flicker_coefficient', 0.0, 0)
    if c_flicker:
        check('Long-term flicker Plt, running', c_flicker * s_unit * math.sqrt(units) / sk, lim_plt, '', f'flicker coefficient {c_flicker:g}, {units} unit(s)', 3)
    per_2h = ctx.num('switchings_2h', 0.0, 0)
    if per_2h:
        k_f = ctx.num('flicker_step_factor', 0.0, 0)
        if k_f:
            plt = 8 * k_f * (per_2h * units) ** (1 / 3.2) * s_unit / sk
            basis = f'step factor {k_f:g}, {per_2h:g} switchings per unit in 2 h'
        else:
            # rectangular steps: Pst = 1 for a 1 % change about 13 times in 10 min; here the 3.2 power law on d in %
            d = 100 * k_i * s_unit / sk * share
            plt = d * (2.3 * per_2h * units / 7200) ** (1 / 3.2)
            basis = f'steps of {fmt(d, 2)} %, {per_2h * units:g} in 2 h'
        check('Long-term flicker Plt, switching', plt, lim_plt, '', basis, 3)
    # 4. harmonics
    harmonic_rows = []
    i_rated = 1000 * s_mva / (math.sqrt(3) * vn)
    for row in text_rows(ctx.params.get('harmonics'), ('order', 'percent')):
        h, percent = number(row['order']), number(row['percent'])
        if h is None or percent is None:
            if not harmonic_rows and not row['order'][:1].isdigit():
                continue
            raise StudyError(f"Harmonic '{row['_line']}': write the order and the current in % of the rated current.")
        h = int(h)
        if h < 2:
            continue
        amps = percent / 100 * i_rated
        limit = _limit_current(h, vn, sk, rules['harmonics'], i_rated, s_mva) * (s_mva / ctx.num('s_grid_mva', s_mva, s_mva))
        u_h = 100 * math.sqrt(3) * amps * math.hypot(rk, h * xk) / (1000 * vn)
        harmonic_rows.append({'order': h, 'percent': percent, 'amps': amps, 'limit': limit, 'use': 100 * amps / limit, 'voltage': u_h, 'ok': 'yes' if amps <= limit else 'no', '_tone': 'bad' if amps > limit else 'good'})
    if harmonic_rows:
        worst = max(harmonic_rows, key=lambda r: r['use'])
        check(f"Harmonic current, order {worst['order']}", worst['amps'], worst['limit'], 'A', 'order that uses most of its limit')
    # unbalance of single-phase units, notches of line-commutated converters, ripple control signal
    uneven = ctx.num('single_phase_mva', 0.0, 0)
    if uneven:
        check('Voltage unbalance', 100 * uneven / sk, preset[3], '%', f'{fmt(uneven, 4)} MVA between phases / {fmt(sk, 1)} MVA')
    converter = ctx.num('converter_mva', 0.0, 0)
    if converter:
        reactor = ctx.num('converter_reactor_percent', 4.0, 0, 50) / 100
        xk_pu = converter / sk
        check('Commutation notch', 100 * xk_pu / (xk_pu + reactor) , preset[4], '%', f'line-commutated converter of {fmt(converter, 3)} MVA behind {100 * reactor:g} %')
    ripple = ctx.num('ripple_hz', 0.0, 0)
    if ripple:
        # the installation (as an impedance at the signal frequency) must not short the signal
        order = ripple / ctx.num('frequency', 50.0)
        own = vn ** 2 / s_mva * ctx.num('ripple_impedance_percent', 100.0, 1) / 100
        signal = 100 * (1 - own / abs(complex(rk, order * xk) + own))
        check('Loss of the ripple control signal', signal, ctx.num('limit_ripple_percent', 5.0, 0.1), '%', f'signal at {ripple:g} Hz')
    # 5. short circuit
    k_sc = ctx.num('sc_factor', 1.1 if kind == 'generation' else 0.0, 0)
    added = k_sc * i_rated / 1000
    ik_max = levels['max'][0] + added
    rating = ctx.num('switchgear_ka', None, 0)
    if rating:
        check('Short-circuit current with the installation', ik_max, rating, 'kA', f"{fmt(levels['max'][0], 2)} kA from the grid + {fmt(added, 2)} kA")
    failed = [c for c in checks if c['ok'] == 'no']
    result = Result('Connection Request')
    result.note(converters)
    name = ctx.name('bus', bus)
    if not solved:
        result.verdict('bad', f'{fmt(s_mva, 3)} MVA cannot connect at {name}: the load flow has no solution with it.')
    elif failed:
        result.verdict('bad', f"{fmt(s_mva, 3)} MVA cannot connect at {name} as entered: {', '.join(c['check'].lower() for c in failed)}.", 'The limits that are met leave the connection open; the ones listed need a change or a closer study.')
    else:
        result.verdict('good', f'{fmt(s_mva, 3)} MVA can connect at {name}: all {len(checks)} checks pass.')
    result.tile(f'{fmt(sk, 1)} MVA', 'lowest short-circuit power' + (' (entered)' if given else ''))
    result.tile(fmt(sk / s_mva, 1), 'short-circuit ratio Sk / S')
    result.tile(f'{fmt(math.degrees(psi), 1)}°', 'impedance angle')
    # the largest power the closed formulas allow
    largest = lim_switch / 100 * sk / k_i / share * units if k_i and share else None
    if largest:
        result.tile(f'{fmt(largest, 3)} MVA', 'largest size for the switching limit')
    result.table('Checks', [('check', 'Check'), ('value', 'Value', 3), ('limit', 'Limit', 3), ('unit', 'Unit'), ('use', 'Used (%)', 1), ('ok', 'Met'), ('basis', 'From')], checks)
    if harmonic_rows:
        result.table('Harmonic currents', [('order', 'Order', 0), ('percent', '% of rated', 3), ('amps', 'Current (A)', 3), ('limit', 'Permissible (A)', 3), ('use', 'Used (%)', 1), ('voltage', 'Voltage it causes (%)', 4), ('ok', 'Met')], harmonic_rows,
                     'The voltage assumes a grid impedance that rises with frequency. A resonance changes it: use Harmonic Analysis for that.')
    result.overlay(ctx.ref('bus', bus), f"{fmt(s_mva, 3)} MVA: {'not as entered' if failed or not solved else 'can connect'}", 'bad' if failed or not solved else 'good')
    result.note(f"Rules: {rules['name']}. Values as commonly published: compare them with the edition that applies." if rules is not RULES['general'] else '')
    result.note(f'Limits used: slow voltage change {lim_static:g} %, switching {lim_switch:g} %, Plt {lim_plt:g}. They are common values; the grid operator\'s own rules decide.',
                {'bdew': 'Permissible harmonic currents follow the German medium-voltage guideline of 2008 (A per MVA of short-circuit power, scaled with the voltage).', 'vde_lv': 'Permissible harmonic currents in A per MVA of short-circuit power (low voltage).', 'dach': 'Permissible harmonic currents in per mille of the own current times the root of Sk / S.'}[rules['harmonics']] if harmonic_rows else '',
                'Static generators in the diagram do not count for the short-circuit power.')
    return result.done(checks={c['check']: [c['value'], c['limit'], c['ok']] for c in checks}, sk_mva=sk, psi_deg=math.degrees(psi))
