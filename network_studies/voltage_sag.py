"""Voltage sag (dip) statistics: how often and how deep the voltage drops at the chosen buses.

Faults are placed at the buses and along the lines (method of fault positions); each position stands
for its share of the yearly faults of the line. The voltages come from the fault model of the Data
Center Load Loss study: load flow before the fault, bus impedance matrix during it.
"""
from __future__ import annotations

import numpy as np

import data_center_load_loss_electrisim as dl
import pandapower_electrisim as pe

from .common import Result, StudyError, fmt

CLASSES = [(0.8, 0.9), (0.7, 0.8), (0.4, 0.7), (0.05, 0.4), (0.0, 0.05)]


def run(ctx):
    ctx.require_network('Voltage sag analysis')
    converters = ctx.fix_converters()
    net = ctx.net
    notes = []
    points = int(ctx.num('points_per_line', 5, 1, 20))
    line_rate, cable_rate = ctx.num('line_rate', 5.0, 0), ctx.num('cable_rate', 2.0, 0)
    bus_rate = ctx.num('bus_rate', 0.01, 0)
    single = ctx.num('single_phase_percent', 80.0, 0, 100) / 100
    t_hv, t_lv = ctx.num('clearing_ms', 100.0, 1), ctx.num('clearing_lv_ms', 500.0, 1)
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    try:
        model = dl._Network(net, 'min' if ctx.text('sc_case') == 'min' else 'max', notes)
        if single > 0:
            model.zero_sequence(ctx.in_data)
        faults = dl._fault_positions(net, model, points, 0.0, True, True)
    except dl.LoadLossError as exc:
        raise StudyError(str(exc))
    buses = [b for b in (ctx.buses_from('bus_ids') or [int(b) for b in net.load.bus.unique()] or list(model.pos)) if b in model.pos][:60]
    if not buses:
        raise StudyError('Choose at least one supplied bus.')
    k = np.array([model.pos[b] for b in buses])
    kinds = [(kind, share) for kind, share in (('1ph', single), ('3ph', 1 - single)) if share > 0]
    table = np.zeros((len(buses), len(CLASSES)))
    sarfi = {limit: np.zeros(len(buses)) for limit in (0.9, 0.7, 0.4)}
    events, area = [], np.zeros(len(buses))
    for fault in faults:
        if fault['kind'] == 'bus':
            rate = bus_rate
        else:
            row = net.line.loc[fault['index']]
            per_km = (cable_rate if str(row.type).lower() == 'cs' else line_rate) / 100
            rate = per_km * float(row.length_km) * float(row.parallel or 1) / points
        worst = np.ones(len(buses))
        for kind, share in kinds:
            v = np.asarray(model.dip(fault, k, kind, 0.0, 'min_phase'), float)
            worst = np.minimum(worst, v)
            for n, (low, high) in enumerate(CLASSES):
                table[:, n] += rate * share * ((v < high) & (v >= low))
            for limit in sarfi:
                sarfi[limit] += rate * share * (v < limit)
        if fault['kind'] == 'line':
            area += (worst < 0.9) * float(net.line.length_km.at[fault['index']]) / points
        events.append({'fault': f"{fault['label']}" + (f", {fmt(100 * fault['x'], 0)} % from {fault['from']}" if fault['kind'] == 'line' else ' (bus)'),
                       'rate': rate, 'ms': t_hv if fault['vn_kv'] >= 100 else t_lv, 'v': worst, '_id': fault['id'], '_name': fault['label']})
    order = np.argsort(-sarfi[0.7] - 1e-3 * sarfi[0.9])
    result = Result('Voltage Sags')
    result.note(converters)
    top = int(order[0])
    result.verdict('info', f"{ctx.name('bus', buses[top])} sees most sags: {fmt(sarfi[0.9][top], 1)} a year below 0.9 p.u., {fmt(sarfi[0.7][top], 1)} of them below 0.7 p.u.",
                   f'{len(faults)} fault positions. A sag lasts until the fault is cleared: {t_hv:g} ms from 100 kV up, {t_lv:g} ms below.')
    result.tile(fmt(sarfi[0.9][top], 2), 'SARFI-90 at the worst bus (per year)')
    result.tile(fmt(sarfi[0.7][top], 2), 'SARFI-70 at the worst bus (per year)')
    result.tile(f'{fmt(float(sarfi[0.9].mean()), 2)}', 'SARFI-90, average')
    rows = [{'bus': ctx.name('bus', buses[n]), 'vn': float(net.bus.vn_kv.at[buses[n]]), 's90': sarfi[0.9][n], 's70': sarfi[0.7][n], 's40': sarfi[0.4][n],
             **{f'c{i}': table[n, i] for i in range(len(CLASSES))}, 'area': area[n], **ctx.row_ref('bus', buses[n])} for n in order]
    result.table('Sags per year', [('bus', 'Bus'), ('vn', 'kV', 2), ('s90', 'Below 0.9', 2), ('s70', 'Below 0.7', 2), ('s40', 'Below 0.4', 2),
                                   ('c0', '0.8 to 0.9', 2), ('c1', '0.7 to 0.8', 2), ('c2', '0.4 to 0.7', 2), ('c3', '0.05 to 0.4', 2), ('c4', 'Below 0.05', 2), ('area', 'Exposed lines (km)', 1)], rows,
                 'Remaining voltage of the lowest phase in p.u. Exposed lines: a fault there pulls the voltage below 0.9.')
    levels = np.round(np.arange(0.0, 0.91, 0.05), 2)
    shown = [int(n) for n in order[:6]]
    counts = {n: [sum(e['rate'] for e in events if e['v'][n] < level) for level in levels] for n in shown}
    result.chart('Faults per year that pull the voltage below a level', [{'name': ctx.name('bus', buses[n]), 'x': levels.tolist(), 'y': counts[n]} for n in shown],
                 'Remaining voltage (p.u.)', 'per year', note='For the worse of the fault types at each position.')
    deepest = sorted(events, key=lambda e: float(e['v'][top]))[:25]
    result.table(f"Faults that hit {ctx.name('bus', buses[top])} hardest", [('fault', 'Fault'), ('v', 'Remaining voltage (p.u.)', 3), ('ms', 'Duration (ms)', 0), ('rate', 'Per year', 4)],
                 [{**e, 'v': float(e['v'][top])} for e in deepest])
    for r in rows:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"{fmt(r['s90'], 1)} sags/a < 0.9", 'info')
    result.note(f'Faults per 100 km and year: {line_rate:g} on overhead lines, {cable_rate:g} on cables; {bus_rate:g} per bus. {100 * single:g} % single-phase, the rest three-phase.',
                'Only faults inside the diagram count. Faults in the grid behind the External Grid come on top.', *notes[:6])
    return result.done()
