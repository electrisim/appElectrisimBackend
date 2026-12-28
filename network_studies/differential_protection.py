"""Transformer differential protection: settings, and where load, faults and inrush lie in the tripping diagram."""
from __future__ import annotations

import copy
import math

import pandapower.shortcircuit as sc

import pandapower_electrisim as pe

from .common import Result, StudyError


def threshold(restraint, pickup, slope1, knee, slope2, high):
    """Tripping limit of the differential current (all in multiples of the rated current)."""
    value = max(pickup, slope1 * restraint)
    if restraint > knee:
        value = max(value, slope1 * knee + slope2 * (restraint - knee))
    return min(value, high)


def run(ctx):
    ctx.require_network('Differential protection')
    net = ctx.net
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    ctx.short_circuit_defaults()
    if not len(net.trafo):
        raise StudyError('The diagram has no two-winding transformer.')
    ctx.solve()
    ct_error, mismatch, margin = ctx.num('ct_error_percent', 10.0, 0, 50) / 100, ctx.num('mismatch_percent', 2.0, 0, 20) / 100, ctx.num('margin_percent', 5.0, 0, 30) / 100
    knee, inrush = ctx.num('knee', 4.0, 1, 20), ctx.num('inrush', 10.0, 1, 30)
    work = copy.deepcopy(net)
    try:
        sc.calc_sc(work, fault='3ph', case='max', ip=False, ith=False)
        low = copy.deepcopy(net)
        sc.calc_sc(low, fault='2ph', case='min', ip=False, ith=False)
    except Exception as exc:
        raise StudyError(f'The short-circuit currents could not be calculated: {exc}')
    rows, details = [], {}
    for i in net.trafo.index[net.trafo.in_service.astype(bool)]:
        row = net.trafo.loc[i]
        tap = max(abs(float(row.tap_max) - float(row.tap_neutral)), abs(float(row.tap_min) - float(row.tap_neutral))) * float(row.tap_step_percent) / 100 if all(row[c] == row[c] for c in ('tap_max', 'tap_min', 'tap_neutral', 'tap_step_percent')) else 0.0
        magnetising = float(row.i0_percent or 0) / 100
        sn = float(row.sn_mva * row.parallel)
        ir_hv, ir_lv = (sn / math.sqrt(3) / float(row[v]) for v in ('vn_hv_kv', 'vn_lv_kv'))
        slope1 = math.ceil(20 * (ct_error + mismatch + tap + margin)) / 20
        pickup = max(0.2, math.ceil(20 * (magnetising + 0.5 * (ct_error + mismatch + tap) + margin)) / 20)
        slope2 = max(0.5, slope1 + 0.2)
        # a fault just behind the transformer: the largest current that must not trip
        z = float(row.vk_percent) / 100 / sn
        s_grid = float(work.res_bus_sc.skss_mw.at[row.hv_bus]) if 'skss_mw' in work.res_bus_sc else math.sqrt(3) * float(net.bus.vn_kv.at[row.hv_bus]) * float(work.res_bus_sc.ikss_ka.at[row.hv_bus])
        through = 1.1 / (z + 1 / s_grid) / sn
        high = max(8.0, math.ceil(max(inrush * 0.8, 1.2 * through * (ct_error + tap + 0.2))))
        settings = (pickup, slope1, knee, slope2, high)
        load = max(float(net.res_trafo.i_hv_ka.at[i]) / ir_hv, float(net.res_trafo.i_lv_ka.at[i]) / ir_lv)
        points = [('Load now', load, load * (tap + mismatch)), ('Highest load', 1.2, 1.2 * (ct_error * 0.3 + tap + mismatch)), ('Fault behind the transformer', through, through * (ct_error + tap + mismatch))]
        inside = float(low.res_bus_sc.ikss_ka.at[row.lv_bus]) / ir_lv
        points.append(('Smallest fault inside (two-phase, LV side)', inside / 2, inside))
        wrong = [name for name, r, d in points[:3] if d > threshold(r, *settings)]
        blind = points[3][2] < 1.5 * threshold(points[3][1], *settings)
        remark = '; '.join((['trips wrongly: ' + ', '.join(wrong)] if wrong else []) + (['may not see the smallest inner fault'] if blind else [])) or 'ok'
        rows.append({'trafo': ctx.name('trafo', i), 'ihv': 1000 * ir_hv, 'ilv': 1000 * ir_lv, 'tap': 100 * tap, 'pickup': pickup, 's1': 100 * slope1, 'knee': knee, 's2': 100 * slope2, 'high': high, 'through': through, 'inside': inside, 'remark': remark, '_tone': None if remark == 'ok' else 'bad', **ctx.row_ref('trafo', i)})
        details[i] = (settings, points)
    wanted = ctx.find('trafo', ctx.params.get('trafo_id'))
    shown = wanted if wanted in details else next(iter(details))
    settings, points = details[shown]
    flagged = [r for r in rows if r['_tone']]
    result = Result('Differential Protection')
    result.verdict('bad' if flagged else 'good', f'{len(rows)} transformers set, {len(flagged)} need attention.' if flagged else f'{len(rows)} transformers set: stable for load and outer faults, sensitive to inner ones.', f"{flagged[0]['trafo']}: {flagged[0]['remark']}." if flagged else '')
    top = max(1.3 * max(p[1] for p in points), knee * 1.5)
    xs = [top * k / 200 for k in range(201)]
    result.chart(f"Tripping diagram of {ctx.name('trafo', shown)}", [{'name': 'Trips above this line', 'x': xs, 'y': [threshold(x, *settings) for x in xs], 'bold': True}] + [{'name': n, 'x': [r, r], 'y': [0, d]} for n, r, d in points], 'Restraint current (× rated)', 'Differential current (× rated)')
    result.table('Settings', [('trafo', 'Transformer'), ('ihv', 'Rated current HV (A)', 1), ('ilv', 'Rated current LV (A)', 1), ('tap', 'Tap range (%)', 1), ('pickup', 'Pickup Id> (× In)', 2), ('s1', 'Slope 1 (%)', 0), ('knee', 'Knee (× In)', 1), ('s2', 'Slope 2 (%)', 0), ('high', 'Unrestrained Id>> (× In)', 1),
                              ('through', 'Outer fault (× In)', 1), ('inside', 'Smallest inner fault (× In)', 1), ('remark', 'Remarks')], rows)
    result.note(f'Slope 1 covers current transformer errors ({100 * ct_error:g} %), ratio mismatch ({100 * mismatch:g} %), the tap range and a margin of {100 * margin:g} %. Restraint: mean of both sides.',
                f'Inrush of about {inrush:g} times the rated current has to be blocked by its second harmonic (usual limit 15 %). Check the saturation of the current transformers for outer faults.')
    return result.done(settings={r['trafo']: [r['pickup'], r['s1'], r['s2'], r['high'], r['remark']] for r in rows})
