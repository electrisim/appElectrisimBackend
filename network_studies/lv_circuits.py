"""Low-voltage circuits: overload, voltage drop, disconnection in a fault, protective conductor, touch voltage (IEC 60364)."""
from __future__ import annotations

import copy
import math

import pandapower.shortcircuit as sc

from .common import Context, Result, StudyError, fmt, number, plural, text_rows

RHO = {'cu': 0.0225, 'al': 0.036}                  # ohm mm2/m at about the temperature of a fault
K = {'cu': 143.0, 'al': 94.0}                      # separate protective conductor, PVC
SIZES = (1.5, 2.5, 4, 6, 10, 16, 25, 35, 50, 70, 95, 120, 150, 185, 240, 300)
MAGNETIC = {'B': 5.0, 'C': 10.0, 'D': 20.0, 'K': 14.0, 'Z': 3.0}


FUSE = ((5.0, 3.15), (0.4, 5.0), (0.2, 5.6), (0.1, 6.6))         # s, factor on rated^1.14: upper edge of gG melting bands


def let_through(kind, rated, amps):
    """Square root of I2t (A s^0.5) that the device lets through at this current."""
    if kind == 'gG':
        base = rated ** 1.14
        if amps >= FUSE[-1][1] * base:
            return FUSE[-1][1] * base * math.sqrt(FUSE[-1][0])              # adiabatic melting: I2t no longer changes
        if amps <= FUSE[0][1] * base:
            return amps * math.sqrt(5.0)
        for (t1, k1), (t2, k2) in zip(FUSE[:-1], FUSE[1:]):
            if amps <= k2 * base:
                share = math.log(amps / (k1 * base)) / math.log(k2 / k1)
                return amps * math.sqrt(math.exp(math.log(t1) + share * math.log(t2 / t1)))
    if kind == 'mcb':
        # energy limiting class 3 breakers cut the current off before its peak
        return min(amps * math.sqrt(0.01), 187.0 if rated <= 16 else 215.0 if rated <= 32 else 300.0)
    return amps * math.sqrt(0.1)


def device(text):
    """(rated A, function seconds -> A that trips it for sure within that time, name, kind)."""
    raw = text.strip().upper().replace(' ', '')
    if raw[:1] in MAGNETIC and number(raw[1:]) is not None:
        rated = number(raw[1:])
        return rated, lambda s: MAGNETIC[raw[0]] * rated, raw, 'mcb'
    if raw.startswith('GG') and number(raw[2:]) is not None:
        rated = number(raw[2:])
        return rated, lambda s: rated ** 1.14 * next(k for t, k in FUSE if s >= t or t == 0.1), f'gG {rated:g}', 'gG'
    if raw.startswith('CB') and '/' in raw:
        rated, magnetic = (number(v) for v in raw[2:].split('/', 1))
        if rated and magnetic:
            return rated, lambda s: 1.2 * magnetic, f'CB {rated:g}/{magnetic:g} A', 'cb'
    raise StudyError(f"Device '{text}': write a miniature breaker (B16, C32, D63), a fuse (gG100) or a breaker with its settings (CB 250/2500).")


def _source(ctx, volts):
    """Impedance (R + jX) of phase and of the whole earth-fault loop up to the board, from the diagram or typed."""
    chosen = ctx.buses_from('bus_id') if ctx.net is not None and len(ctx.net.bus) else []
    if chosen:
        net, b = ctx.net, chosen[0]
        if float(net.bus.vn_kv.at[b]) > 1.0:
            raise StudyError('Choose a bus with up to 1 kV.')
        out = {}
        for fault in ('3ph', '1ph'):
            work = Context(copy.deepcopy(net), {}, ctx.in_data)
            work.short_circuit_defaults()
            try:
                import pandapower_electrisim as pe
                pe.ensure_gen_short_circuit_data(work.net, ctx.in_data)
                sc.calc_sc(work.net, bus=b, fault=fault, case='min', ip=False, ith=False)
                out[fault] = float(work.net.res_bus_sc.ikss_ka.at[b])
            except Exception as exc:
                raise StudyError(f'The {"single" if fault == "1ph" else "three"}-phase short circuit at {ctx.name("bus", b)} cannot be calculated ({exc}). Type the currents instead and leave the bus empty.')
        return out['3ph'], out['1ph'], ctx.name('bus', b)
    three = ctx.num('ik3_ka', 10.0, 0.01)
    return three, ctx.num('ik1_ka', None, 0.01) or 0.9 * three, 'the typed values'


def run(ctx):
    volts = ctx.num('voltage', 400.0, 24, 1000)
    u0 = volts / math.sqrt(3)
    three, one, origin = _source(ctx, volts)
    system = ctx.text('system', 'TN')
    z_phase, z_loop = 0.95 * u0 / (three * 1000), 0.95 * u0 / (one * 1000)
    earth = ctx.num('earth_ohm', 10.0, 0.01)
    drop_max = ctx.num('drop_percent', 4.0, 0.1, 20)
    rows = []
    for row in text_rows(ctx.params.get('circuits'), ('name', 'device', 'load', 'length', 'phase', 'pe', 'carries', 'rcd', 'kind')):
        load, length, area = number(row['load']), number(row['length']), number(row['phase'])
        if None in (load, length, area):
            if not rows:
                continue
            raise StudyError(f"'{row['_line']}': write name; device; load A; length m; phase mm²; PE mm²; rating of the cable A; RCD mA; final or distribution, 1 or 3 phases, cu or al.")
        rated, trip, name, kind = device(row['device'])
        words = row['kind'].lower().replace(',', ' ').split()
        metal = 'al' if 'al' in words else 'cu'
        single = '1' in words
        limit = 5.0 if 'distribution' in words else {'TN': 0.4, 'TT': 0.2}.get(system, 0.4)
        if system == 'TT' and 'distribution' in words:
            limit = 1.0
        protective = number(row['pe']) or area
        carries = number(row['carries'])
        r, r_pe = RHO[metal] * length / area, RHO[metal] * length / protective
        x = 0.08e-3 * length
        # resistance and reactance of the grid are added as if they had the same angle: the current comes out on the low side
        loop = z_loop + math.hypot(r + r_pe, 2 * x)
        rcd = number(row['rcd'], 0.0, 0) / 1000
        need = trip(limit)
        i_fault = 0.95 * u0 / loop if system == 'TN' else 0.95 * u0 / (earth + z_phase + math.hypot(r + r_pe, 2 * x))
        by_device = i_fault >= need
        by_rcd = rcd > 0 and i_fault >= 5 * rcd and (system == 'TN' or earth * rcd <= 50)
        touch = i_fault * (r_pe if system == 'TN' else r_pe + earth)
        drop = 100 * (2 if single else math.sqrt(3)) * load * (r * 0.95 / 1.2 + x * 0.3) / (u0 if single else volts)
        high = one * 1000 * 1.2 * 1.05 / 0.95 if system == 'TN' else i_fault          # largest earth fault right at the board
        # the protective conductor has to survive a fault at the start and at the end of the circuit
        heat = [let_through(kind, rated, i) if i >= need else i * math.sqrt(0.04 if by_rcd else 5.0) for i in (high, i_fault)]
        thermal = max(heat) / K[metal]
        longest = max(0.0, (0.95 * u0 / need - z_loop) / (RHO[metal] * (1 / area + 1 / protective))) if system == 'TN' and not by_rcd else None
        problems = []
        if load > rated:
            problems.append('load above the device rating')
        if carries and rated > carries:
            problems.append('cable not protected against overload')
        if not (by_device or by_rcd):
            problems.append(f'not switched off within {limit:g} s')
        if drop > drop_max:
            problems.append('voltage drop')
        if thermal > protective:
            problems.append(f'protective conductor too small ({next((s for s in SIZES if s >= thermal), SIZES[-1]):g} mm²)')
        rows.append({'name': row['name'], 'device': name, 'ib': load, 'in': rated, 'iz': carries, 'drop': drop, 'zs': 1000 * loop, 'ik': i_fault, 'need': need, 'how': 'device' if by_device else f'RCD {1000 * rcd:g} mA' if by_rcd else 'no', 'touch': touch, 'pe': protective, 'pe_min': thermal, 'longest': longest, 'state': ', '.join(problems) or 'fine', '_tone': 'bad' if problems else ''})
    if not rows:
        raise StudyError('Enter the circuits, one per line.')
    bad = [r for r in rows if r['_tone']]
    result = Result('Low-Voltage Circuits and Shock Protection')
    result.verdict('bad' if bad else 'good', f"{plural(len(bad), 'circuit')} of {len(rows)} {'needs' if len(bad) == 1 else 'need'} a change: " + '; '.join(f"{r['name']} ({r['state']})" for r in bad[:4]) + '.' if bad else f'All {plural(len(rows), "circuit")} are protected and keep the voltage drop.')
    result.tile(f"{fmt(max(r['drop'] for r in rows), 2)} %", 'largest voltage drop in a circuit')
    result.tile(f"{fmt(min(r['ik'] for r in rows), 0)} A", 'smallest earth-fault current')
    result.tile(system, 'earthing system')
    result.table('Overload and voltage drop', [('name', 'Circuit'), ('device', 'Device'), ('ib', 'Load (A)', 1), ('in', 'Device (A)', 0), ('iz', 'Cable (A)', 0), ('drop', 'Voltage drop (%)', 2), ('state', 'Result')], rows)
    result.table('Fault to earth at the end of the circuit', [('name', 'Circuit'), ('zs', 'Loop impedance (mΩ)', 0), ('ik', 'Fault current (A)', 0), ('need', 'Device needs (A)', 0), ('how', 'Switched off by'), ('touch', 'Touch voltage until then (V)', 0), ('longest', 'Longest length (m)', 0), ('pe', 'PE (mm²)', 1), ('pe_min', 'PE needed (mm²)', 1)], rows)
    result.note(f'Supply from {origin}: {fmt(three, 2)} kA three-phase and {fmt(one, 2)} kA to earth (minimum values).', 'Disconnection times: final circuits 0.4 s (TN) or 0.2 s (TT), distribution circuits 5 s (TN) or 1 s (TT) at 230/400 V.', 'gG fuses use a fitted upper edge of their time-current band, miniature breakers the usual limits of energy limiting class 3. The rating of the cable for your laying conditions goes into the list; the study does not look it up.', 'In a TT system the RCD does the work: earth resistance × rated residual current must stay below 50 V.' if system == 'TT' else '')
    return result.done(circuits=rows)
