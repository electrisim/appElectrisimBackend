"""Arc flash by the arc energy method used in Germany (DGUV Information 203-077): choice of protective clothing."""
from __future__ import annotations

import copy
import math

import pandapower.shortcircuit as sc

import pandapower_electrisim as pe

from .common import Result, StudyError, fmt


def run(ctx):
    ctx.require_network('Arc flash')
    net = ctx.net
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    ctx.short_circuit_defaults()
    seconds, distance = min(ctx.num('clearing_s', 0.2, 0.001, 10), 1.0), ctx.num('distance_mm', 300.0, 100, 5000)
    k_t, reduction = ctx.num('transmission_factor', 1.0, 0.5, 3), ctx.num('current_factor', 0.5, 0.1, 1)
    level = {1: ctx.num('class1_kj', 168.0, 1), 2: ctx.num('class2_kj', 320.0, 1)}
    out = {}
    for case in ('max', 'min'):
        work = copy.deepcopy(net)
        try:
            sc.calc_sc(work, fault='3ph', case=case, ip=False, ith=False)
        except Exception as exc:
            raise StudyError(f'The short circuit could not be calculated: {exc}')
        out[case] = work.res_bus_sc
    chosen = ctx.buses_from('bus_ids')
    rows = []
    for b in out['max'].index:
        if chosen and b not in chosen or not float(out['max'].ikss_ka.at[b]) > 0:
            continue
        vn, ik = float(net.bus.vn_kv.at[b]), float(out['max'].ikss_ka.at[b])
        r, x = float(out['max'].rk_ohm.at[b]), float(out['max'].xk_ohm.at[b])
        k_p = min(0.29 / max(r / x, 0.05) ** 0.17, 0.5) if x > 0 else 0.29          # highest possible normalised arc power
        s = math.sqrt(3) * vn * ik                                                     # MVA
        energy = k_p * s * seconds * 1000                                              # kJ
        allowed = {c: k_t * (distance / 300) ** 2 * w for c, w in level.items()}
        need = 1 if energy <= allowed[1] else (2 if energy <= allowed[2] else None)
        rows.append({'bus': ctx.name('bus', b), 'vn': vn, 'ik': ik, 'i_arc': reduction * float(out['min'].ikss_ka.at[b]) if vn <= 1 else float(out['min'].ikss_ka.at[b]), 'kp': k_p, 'energy': energy, 'w1': allowed[1], 'w2': allowed[2], 'need': f'class {need}' if need else 'above class 2: work de-energised',
                     'max_s': allowed[2] / (k_p * s * 1000), '_tone': None if need else 'bad', **ctx.row_ref('bus', b)})
    if not rows:
        raise StudyError('No bus has a short-circuit current.')
    rows.sort(key=lambda r: -r['energy'])
    bad = [r for r in rows if r['_tone']]
    result = Result('Arc Flash: Arc Energy Method')
    result.verdict('bad' if bad else 'good', f"{len(bad)} of {len(rows)} places are above clothing class 2." if bad else 'Clothing of class 1 or 2 is enough at every place.', f"Highest arc energy: {fmt(rows[0]['energy'], 0)} kJ at {rows[0]['bus']}.")
    result.table('Places', [('bus', 'Bus'), ('vn', 'kV', 2), ('ik', 'Ik" max (kA)', 2), ('i_arc', 'Arc current for the clearing time (kA)', 2), ('kp', 'Arc power factor kP', 3), ('energy', 'Arc energy (kJ)', 0), ('w1', 'Class 1 holds (kJ)', 0), ('w2', 'Class 2 holds (kJ)', 0), ('need', 'Clothing'), ('max_s', 'Class 2 is enough up to (s)', 3)], rows)
    for r in rows:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"{fmt(r['energy'], 0)} kJ, {r['need']}", 'bad' if r['_tone'] else 'info')
    result.note(f'Clearing time {seconds:g} s, distance {distance:g} mm, transmission factor {k_t:g} (1 for a small closed box, up to 2.4 in the open).', 'The highest possible arc power is used. Read the clearing time from the protection at the lower arc current of the table.',
                f'Test levels: {level[1]:g} kJ for class 1 and {level[2]:g} kJ for class 2. Check them against the edition that applies to you.')
    return result.done(energy={r['bus']: r['energy'] for r in rows})
