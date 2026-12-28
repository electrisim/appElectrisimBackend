"""Distance protection: zone settings of the relays at both ends of every line, and what they reach.

Zone 1 covers most of the own line, zone 2 all of it with a reserve without passing zone 1 of the
next line, zone 3 the longest next line as backup. The impedance a relay really sees during a fault
behind the next bus is calculated with the other sources feeding in, because infeed shortens the reach.
"""
from __future__ import annotations

import cmath
import math

import numpy as np

import data_center_load_loss_electrisim as dl
import pandapower_electrisim as pe

from .common import Result, StudyError, fmt


def run(ctx):
    ctx.require_network('Distance protection')
    converters = ctx.fix_converters()
    net = ctx.net
    k1, k2, k3 = (ctx.num(key, default, 1, 300) / 100 for key, default in (('zone1_percent', 85), ('zone2_percent', 120), ('zone3_percent', 120)))
    times = [ctx.num('t1', 0.0, 0), ctx.num('t2', 0.4, 0), ctx.num('t3', 0.8, 0)]
    min_kv = ctx.num('min_kv', 30.0, 0)
    arc_m = ctx.num('arc_length_m', 3.0, 0)
    ct, vt = ctx.num('ct_ratio', 600.0, 1), ctx.num('vt_secondary', 100.0, 1)
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    notes = []
    try:
        model = dl._Network(net, 'max', notes)
    except dl.LoadLossError as exc:
        raise StudyError(str(exc))
    opened = {int(e) for e, et, c in zip(net.switch.element, net.switch.et, net.switch.closed) if et == 'l' and not c} if len(net.switch) else set()

    def ohm(i):
        row = net.line.loc[i]
        return complex(row.r_ohm_per_km, row.x_ohm_per_km) * float(row.length_km)

    lines = [int(i) for i in net.line.index if bool(net.line.in_service.at[i]) and int(i) not in opened
             and int(net.line.from_bus.at[i]) in model.pos and int(net.line.to_bus.at[i]) in model.pos and net.bus.vn_kv.at[net.line.from_bus.at[i]] >= min_kv]
    if not lines:
        raise StudyError(f'There is no line in service at or above {min_kv:g} kV. Lower the voltage limit in the window.')
    wanted = ctx.find('line', ctx.params.get('line_id'))
    at_bus = {}
    for i in lines:
        for b in (int(net.line.from_bus.at[i]), int(net.line.to_bus.at[i])):
            at_bus.setdefault(model.pos[b], []).append(i)
    trafo_at = {}
    for i in net.trafo.index[net.trafo.in_service.astype(bool)] if len(net.trafo) else []:
        row = net.trafo.loc[i]
        for bus in (int(row.hv_bus), int(row.lv_bus)):
            if bus in model.pos:
                z = float(row.vk_percent) / 100 * float(net.bus.vn_kv.at[bus]) ** 2 / float(row.sn_mva) / float(row.parallel or 1)
                trafo_at.setdefault(model.pos[bus], []).append(z)

    def seen(relay_bus, far_bus, line, fault):
        """Impedance (ohm) the relay at relay_bus on ``line`` measures for a three-phase fault at ``fault`` [(pos, weight)], z_line."""
        at, z_extra = fault
        vf = sum(w * model.v0[p] for p, w in at)
        z_ff = sum(wa * wb * model.z1[a, b] for a, wa in at for b, wb in at) + z_extra
        current = vf / z_ff
        a, b = model.pos[relay_bus], model.pos[far_bus]
        va = model.v0[a] - sum(w * model.z1[a, p] for p, w in at) * current
        vb = model.v0[b] - sum(w * model.z1[b, p] for p, w in at) * current
        base = float(net.bus.vn_kv.at[relay_bus]) ** 2 / model.sn
        i_line = (va - vb) / (ohm(line) / base)      # one circuit
        return (va / i_line) * base if abs(i_line) > 1e-6 else complex(math.inf, 0)

    rows, details = [], {}
    for i in lines:
        for a, b in ((int(net.line.from_bus.at[i]), int(net.line.to_bus.at[i])), (int(net.line.to_bus.at[i]), int(net.line.from_bus.at[i]))):
            z = ohm(i)
            angle = cmath.phase(z)
            vn = float(net.bus.vn_kv.at[a])
            following = [j for j in at_bus.get(model.pos[b], []) if j != i]
            mags = [abs(ohm(j)) for j in following]
            z1 = k1 * abs(z)
            z2, z3, remarks = k2 * abs(z), None, []
            if mags:
                ceiling = abs(z) + 0.9 * k1 * min(mags)      # stay inside zone 1 of the shortest next line
                if z2 > ceiling:
                    remarks.append('zone 2 passes zone 1 of the short next line: delay zone 2 one step more or use a teleprotection scheme')
                else:
                    z2 = min(max(z2, abs(z) + 0.5 * min(mags)), ceiling)
                z3 = max(k3 * (abs(z) + max(mags)), 1.1 * z2)
            transformers = trafo_at.get(model.pos[b], [])
            if transformers:
                ceiling = abs(z) + 0.8 * min(transformers)
                if z2 > ceiling:
                    remarks.append('zone 2 reaches through the transformer at the next bus')
                if z3 is None:
                    z3 = max(ceiling, 1.05 * z2)
                elif z3 > ceiling:
                    remarks.append('zone 3 reaches through the transformer at the next bus: check its time against the transformer protection')
            if z3 is None:
                z3 = 1.5 * z2
            # infeed: the impedance seen for a fault at the far end of the longest next line
            infeed = None
            if following:
                j = max(following, key=lambda n: abs(ohm(n)))
                far = int(net.line.to_bus.at[j]) if model.pos[int(net.line.from_bus.at[j])] == model.pos[b] else int(net.line.from_bus.at[j])
                view = seen(a, b, i, ([(model.pos[far], 1.0)], 0.0))
                infeed = abs(view)
                if view.real != math.inf and z3 < infeed:
                    remarks.append(f"zone 3 does not reach the end of {ctx.name('line', j)}: with infeed the relay sees {fmt(infeed, 1)} ohm")
            i_max = float(net.line.max_i_ka.at[i] * net.line.df.at[i])
            load = 0.9 * vn / math.sqrt(3) / i_max
            # Load has an angle of up to 30 degrees; a mho circle through z3 at the line angle reaches this far there.
            reach_at_load = z3 * math.cos(angle - math.radians(30))
            if reach_at_load > 0.85 * load:
                remarks.append('zone 3 comes close to the load impedance: use load blinders or a quadrilateral zone')
            ik = abs(model.v0[model.pos[b]] / model.z1[model.pos[b], model.pos[b]]) * model.sn / (math.sqrt(3) * vn)
            arc = 28700 * arc_m / (1000 * ik) ** 1.4 if arc_m and ik else 0.0
            sir = abs(model.z1[model.pos[a], model.pos[a]]) * vn ** 2 / model.sn / abs(z)
            if sir > 4:
                remarks.append(f'short line for this source (source to line ratio {fmt(sir, 1)}): prefer line differential protection')
            secondary = ct * vt / (1000 * vn)
            rows.append({'line': ctx.name('line', i), 'at': ctx.name('bus', a), 'zl': abs(z), 'angle': math.degrees(angle), 'z1': z1, 'z2': z2, 'z3': z3,
                         's1': z1 * secondary, 's2': z2 * secondary, 's3': z3 * secondary, 'seen': infeed if infeed and math.isfinite(infeed) else None, 'load': load,
                         'arc': arc, 'remarks': '; '.join(remarks) or 'ok', '_tone': 'bad' if remarks else None, **ctx.row_ref('line', i)})
            details[(i, a)] = {'z': z, 'zones': (z1, z2, z3), 'angle': angle, 'b': b, 'load': load, 'next': following, 'arc': arc}
    flagged = [r for r in rows if r['remarks'] != 'ok']
    result = Result('Distance Protection')
    result.note(converters)
    result.verdict('bad' if flagged else 'good', f'{len(rows)} relays set, {len(flagged)} need attention.' if flagged else f'{len(rows)} relays set without a conflict.',
                   f"{flagged[0]['line']} at {flagged[0]['at']}: {flagged[0]['remarks'].split(';')[0]}." if flagged else '')
    result.tile(len(rows), 'relays (both ends of each line)')
    result.tile(f'{times[0]:g} / {times[1]:g} / {times[2]:g} s', 'zone times')
    result.tile(len(flagged), 'with a remark')

    line = int(wanted) if wanted is not None and int(wanted) in lines else lines[0]
    a = int(net.line.from_bus.at[line])
    d = details[(line, a)]
    series = []
    for n, reach in enumerate(d['zones']):
        centre = cmath.rect(reach / 2, d['angle'])
        circle = [centre + cmath.rect(reach / 2, t) for t in np.linspace(0, 2 * math.pi, 73)]
        series.append({'name': f'Zone {n + 1}', 'x': [p.real for p in circle], 'y': [p.imag for p in circle]})
    series.append({'name': ctx.name('line', line), 'x': [0, d['z'].real], 'y': [0, d['z'].imag], 'bold': True})
    for j in d['next'][:3]:
        end = d['z'] + ohm(j)
        series.append({'name': f"then {ctx.name('line', j)}", 'x': [d['z'].real, end.real], 'y': [d['z'].imag, end.imag]})
    wedge = [cmath.rect(d['load'], math.radians(t)) for t in range(-30, 31, 5)]
    series.append({'name': 'Highest load', 'x': [p.real for p in wedge], 'y': [p.imag for p in wedge]})
    result.chart(f"R-X diagram: relay of {ctx.name('line', line)} at {ctx.name('bus', a)}", series, 'R (ohm)', 'X (ohm)', note='Primary ohms, mho circles.', equal=True)

    # time-distance diagram along the chosen line and the longest line after it
    series, offset, i, bus = [], 0.0, line, a
    visited = set()
    while i is not None and len(visited) < 5:
        visited.add(i)
        e = details[(i, bus)]
        x, y, previous = [], [], 0.0
        for reach, t in zip(e['zones'], times):
            x += [offset + previous, offset + reach]
            y += [t, t]
            previous = reach
        series.append({'name': f"{ctx.name('line', i)} at {ctx.name('bus', bus)}", 'x': x, 'y': y})
        offset += abs(e['z'])
        bus = e['b']
        options = [j for j in e['next'] if j not in visited]
        i = max(options, key=lambda j: abs(ohm(j))) if options else None
        if i is not None and (i, bus) not in details:
            bus = next((s for (l, s) in details if l == i and model.pos[s] == model.pos[bus]), None)
            if bus is None:
                break
    result.chart('Time-distance diagram', series, 'Impedance from the first relay (ohm)', 'Time (s)', note='The relays looking away from the first bus, along the longest path.')
    result.table('Settings', [('line', 'Line'), ('at', 'Relay at'), ('zl', 'Line (ohm)', 2), ('angle', 'Angle (deg)', 1), ('z1', 'Zone 1 (ohm)', 2), ('z2', 'Zone 2 (ohm)', 2), ('z3', 'Zone 3 (ohm)', 2),
                              ('s1', 'Z1 secondary', 3), ('s2', 'Z2 secondary', 3), ('s3', 'Z3 secondary', 3), ('seen', 'Seen at the end of the next line (ohm)', 2), ('load', 'Lowest load impedance (ohm)', 1),
                              ('arc', 'Arc (ohm)', 2), ('remarks', 'Remarks')], rows, f'Primary ohms per circuit; secondary with a CT ratio of {ct:g} and {vt:g} V.')
    result.note(f'Zone 1 = {100 * k1:g} % of the line. Zone 2 = at least {100 * k2:g} % of it, up to half of the shortest next line. Zone 3 = {100 * k3:g} % of the line plus the longest next line.',
                f'Arc resistance after Warrington for an arc of {arc_m:g} m. Highest load: rated line current at 0.9 of the rated voltage.',
                'Positive sequence only: set the earth-fault factor k0 from R0 and X0 of the line. Parallel circuits and power swings need their own check.', *notes[:4])
    return result.done()
