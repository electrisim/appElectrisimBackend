"""Open-air arc from one conductor to earth on lines and in outdoor substations (medium and high voltage)."""
from __future__ import annotations

import copy
import math

import pandapower.shortcircuit as sc

import pandapower_electrisim as pe

from .common import Result, StudyError, fmt


def energy_rate(current_ka, gap_mm, distance_mm):
    """cal/cm2 per second at the distance from a free arc.

    The arc voltage per metre rises slowly with the current and the heat spreads evenly in all directions.
    The two constants are fitted to the clearing times the US regulation 29 CFR 1910.269 publishes for 4 cal/cm2.
    """
    gradient = 1200 * (current_ka / 5) ** 0.4                       # V/m
    watts = 1.3 * current_ka * 1000 * gradient * gap_mm / 1000
    return watts / (4 * math.pi * (distance_mm / 10) ** 2) / 4.184


def usual_gap(kv):
    return 51 if kv <= 15 else 102 if kv <= 25 else 152 if kv <= 36 else 229 if kv <= 46 else 2.54 * 1.05 * kv / math.sqrt(3)


def run(ctx):
    ctx.require_network('Arc flash')
    net = ctx.net
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    ctx.short_circuit_defaults()
    work = copy.deepcopy(net)
    try:
        sc.calc_sc(work, fault='1ph', case='max', ip=False, ith=False)
        ik = work.res_bus_sc.ikss_ka
        kind = 'single-phase'
    except Exception:
        try:
            work = copy.deepcopy(net)
            sc.calc_sc(work, fault='3ph', case='max', ip=False, ith=False)
        except Exception as exc:
            raise StudyError(f'The short circuit could not be calculated: {exc}')
        ik, kind = work.res_bus_sc.ikss_ka, 'three-phase'
    seconds, distance = ctx.num('clearing_s', 0.2, 0.001, 10), ctx.num('distance_mm', 381.0, 100, 10000)
    typed, clothing = ctx.num('gap_mm', None, 1), ctx.num('rating_cal', 8.0, 0.1)
    rows = []
    for b in ik.index:
        kv, amps = float(net.bus.vn_kv.at[b]), float(ik.at[b])
        if kv <= 1 or not amps > 0:
            continue
        gap = typed or usual_gap(kv)
        rate = energy_rate(amps, gap, distance)
        energy = rate * seconds
        rows.append({'bus': ctx.name('bus', b), 'kv': kv, 'ik': amps, 'gap': gap, 'energy': energy, 'longest': clothing / rate, 'boundary': distance * math.sqrt(energy / 1.2), 'state': 'enough' if energy <= clothing else 'not enough', '_tone': '' if energy <= clothing else 'bad', **ctx.row_ref('bus', b)})
    if not rows:
        raise StudyError('No bus above 1 kV has a fault current to earth. In a network with isolated or compensated neutral a single arc to earth carries only a small current.')
    rows.sort(key=lambda r: -r['energy'])
    bad = [r for r in rows if r['_tone']]
    result = Result('Arc Flash: Open Air')
    result.verdict('bad' if bad else 'good', f'Clothing of {clothing:g} cal/cm² is not enough at {len(bad)} of {len(rows)} places.' if bad else f'Clothing of {clothing:g} cal/cm² is enough at every place.', f"Highest energy: {fmt(rows[0]['energy'], 1)} cal/cm² at {rows[0]['bus']}.")
    result.table('Places', [('bus', 'Bus'), ('kv', 'kV', 1), ('ik', f'Fault current, {kind} (kA)', 2), ('gap', 'Arc length (mm)', 0), ('energy', 'Incident energy (cal/cm²)', 2), ('boundary', 'Arc flash boundary, 1.2 cal/cm² (mm)', 0), ('longest', 'Clothing holds up to (s)', 3), ('state', f'{clothing:g} cal/cm² is')], rows)
    for r in rows:
        result.overlay({'id': r['_id'], 'name': r['_name']}, f"{fmt(r['energy'], 1)} cal/cm²", 'bad' if r['_tone'] else 'info')
    result.note('One conductor to earth in open air. For closed switchgear use IEEE 1584 or the arc energy method.', f'Clearing time {seconds:g} s, distance {distance:g} mm.', 'The formula is fitted to published clearing times for 5 to 20 kA at up to 46 kV; beyond that it is an estimate.', 'The neutral of the network carries no single-phase fault current; the three-phase current was used instead.' if kind == 'three-phase' else '')
    return result.done(energy={r['bus']: r['energy'] for r in rows})
