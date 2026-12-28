"""Short circuit at the operating point (superposition method).

The load flow gives the voltages before the fault; the fault is a source of that voltage at the
faulted bus. Loads, generator voltages and converters are as they are at that moment, without the
voltage factor c and the correction factors of IEC 60909. Converters can add reactive current in
proportion to the voltage drop (dynamic voltage support).
"""
from __future__ import annotations

import cmath
import copy
import math

import numpy as np
import pandapower.shortcircuit as sc

import data_center_load_loss_electrisim as dl
import pandapower_electrisim as pe

from .common import Result, StudyError, fmt

LABEL = {'3ph': 'three-phase', '2ph': 'two-phase', '2phg': 'two-phase to earth', '1ph': 'single-phase to earth'}


def sequence_currents(kind, v, z1, z2, z0, zf):
    """(I1, I2, I0) in p.u. at the fault."""
    if kind == '3ph':
        return v / (z1 + zf), 0j, 0j
    if kind == '2ph':
        i1 = v / (z1 + z2 + zf)
        return i1, -i1, 0j
    if kind == '1ph':
        i1 = v / (z1 + z2 + z0 + 3 * zf)
        return i1, i1, i1
    earth = z0 + 3 * zf
    i1 = v / (z1 + z2 * earth / (z2 + earth))
    return i1, -i1 * earth / (z2 + earth), -i1 * z2 / (z2 + earth)


def phase_currents(i1, i2, i0):
    a = cmath.exp(2j * math.pi / 3)
    return [i0 + i1 + i2, i0 + a * a * i1 + a * i2, i0 + a * i1 + a * a * i2]


def sn_of(net):
    return float(net.sn_mva)


def run(ctx):
    ctx.require_network('Short circuit at the operating point')
    net = ctx.net
    kind = ctx.text('fault', '3ph')
    k_support, i_max = ctx.num('k_factor', 2.0, 0, 10), ctx.num('i_max', 1.1, 0.5, 3)
    r_f, x_f = ctx.num('r_fault_ohm', 0.0, 0), ctx.num('x_fault_ohm', 0.0, 0)
    pe.ensure_gen_short_circuit_data(net, ctx.in_data)
    converters = ctx.fix_converters()
    notes, infeed = [], 0.0
    try:
        model = dl._Network(net, 'min' if ctx.text('case') == 'min' else 'max', notes)
        infeed = ctx.num('load_infeed', 0.0, 0, 10)
        if infeed:             # motors in the general load: MVA of fault infeed per MVA of load, X/R = 2.76
            y = np.linalg.inv(model.z1)
            for i in net.load.index[net.load.in_service.astype(bool)] if len(net.load) else []:
                at = model.pos.get(int(net.load.bus.at[i]))
                size = math.hypot(float(net.res_load.p_mw.at[i]), float(net.res_load.q_mvar.at[i]))
                if at is not None and size > 0:
                    y[at, at] += infeed * size / sn_of(net) / complex(1, 2.76) * math.hypot(1, 2.76)
            model.z1 = np.linalg.inv(y)
            model.z2 = model.z1.T
        if kind in ('1ph', '2phg'):
            model.zero_sequence(ctx.in_data)
    except dl.LoadLossError as exc:
        raise StudyError(str(exc))
    sn = model.sn
    units = []          # converters: position, current now, rated current (p.u.)
    for i in net.sgen.index[net.sgen.in_service.astype(bool)] if len(net.sgen) else []:
        at = model.pos.get(int(net.sgen.bus.at[i]))
        rated = float(net.sgen.sn_mva.at[i]) if net.sgen.sn_mva.at[i] == net.sgen.sn_mva.at[i] else 0.0
        s = complex(net.res_sgen.p_mw.at[i], net.res_sgen.q_mvar.at[i]) / sn
        rated = max(rated / sn, abs(s))
        if at is not None and rated > 0:
            units.append((at, np.conj(s / model.v0[at]), rated))

    def fault(bus):
        p = model.pos[bus]
        zf = complex(r_f, x_f) * sn / float(net.bus.vn_kv.at[bus]) ** 2
        z0 = model.z0[p, p] if model.z0 is not None else 0j
        extra = np.zeros(len(units), complex)
        i1 = i2 = i0 = 0j
        v = model.v0
        for _ in range(60 if units and k_support else 1):
            shift = sum((model.z1[:, at] * d for (at, _i, _r), d in zip(units, extra)), np.zeros(model.n, complex))
            i1, i2, i0 = sequence_currents(kind, model.v0[p] + shift[p], model.z1[p, p], model.z2[p, p], z0, zf)
            v = model.v0 + shift - model.z1[:, p] * i1
            wanted = np.zeros(len(units), complex)
            for n, (at, now, rated) in enumerate(units):
                drop = max(0.0, abs(model.v0[at]) - abs(v[at]))
                if drop < 0.1 or not k_support:       # dead band: no support for a small dip
                    continue
                direction = v[at] / abs(v[at]) if abs(v[at]) > 1e-3 else model.v0[at] / abs(model.v0[at])
                reactive = min(k_support * drop, i_max) * rated
                active = min(abs((now * np.conj(direction)).real), math.sqrt(max((i_max * rated) ** 2 - reactive ** 2, 0.0)))
                wanted[n] = direction * complex(active, -reactive) - now
            if np.abs(wanted - extra).max(initial=0.0) < 1e-6:
                break
            extra += 0.5 * (wanted - extra)
        return i1, i2, i0, v, float(np.abs(extra).sum())

    chosen = [b for b in (ctx.buses_from('bus_ids') or list(model.pos)) if b in model.pos]
    if not chosen:
        raise StudyError('Choose at least one supplied bus.')
    standard = {}
    if kind == '3ph' and not (r_f or x_f):
        try:
            other = copy.deepcopy(net)
            sc.calc_sc(other, fault='3ph', case='max', ip=False, ith=False)
            standard = other.res_bus_sc.ikss_ka.to_dict()
        except Exception:
            standard = {}
    rows, single = [], None
    for bus in chosen:
        i1, i2, i0, v, _support = fault(bus)
        base = sn / (math.sqrt(3) * float(net.bus.vn_kv.at[bus]))
        currents = phase_currents(i1, i2, i0)
        strongest = max(currents, key=abs)
        z = model.z1[model.pos[bus], model.pos[bus]]
        kappa = 1.02 + 0.98 * math.exp(-3 * z.real / z.imag) if z.imag > 0 else 1.02
        ik = abs(strongest) * base
        rows.append({'bus': ctx.name('bus', bus), 'vn': float(net.bus.vn_kv.at[bus]), 'v0': abs(model.v0[model.pos[bus]]), 'ik': ik, 'angle': math.degrees(cmath.phase(strongest)),
                     'ip': kappa * math.sqrt(2) * ik, 'earth': 3 * abs(i0) * base if kind in ('1ph', '2phg') else None, 'iec': standard.get(bus),
                     'diff': 100 * (ik / standard[bus] - 1) if standard.get(bus) else None, **ctx.row_ref('bus', bus)})
        if len(chosen) == 1:
            single = (bus, i1, v)
        result_text = f'Ik" {fmt(ik, 2)} kA'
        rows[-1]['_text'] = result_text
    rows.sort(key=lambda r: -r['ik'])
    result = Result('Short Circuit at the Operating Point')
    result.note(converters)
    top = rows[0]
    result.verdict('info', f"The highest {LABEL[kind]} fault current is {fmt(top['ik'], 2)} kA at {top['bus']}.", 'Superposition on the load flow: voltages, loads and infeeds as drawn, no voltage factor c.')
    result.tile(f"{fmt(top['ik'], 2)} kA", f"highest Ik\" ({top['bus']})")
    result.tile(f"{fmt(rows[-1]['ik'], 2)} kA", f"lowest Ik\" ({rows[-1]['bus']})")
    if standard:
        gaps = [r['diff'] for r in rows if r['diff'] is not None]
        result.tile(f'{fmt(min(gaps), 1)} to {fmt(max(gaps), 1)} %', 'against IEC 60909 (maximum)')
    result.table('Fault currents', [('bus', 'Bus'), ('vn', 'kV', 2), ('v0', 'Voltage before (p.u.)', 4), ('ik', 'Ik" (kA)', 3), ('angle', 'Angle (deg)', 1), ('ip', 'Peak ip (kA)', 3)]
                 + ([('earth', 'Earth current (kA)', 3)] if kind in ('1ph', '2phg') else []) + ([('iec', 'IEC 60909 Ik" max (kA)', 3), ('diff', 'Difference (%)', 1)] if standard else []),
                 [{k: v for k, v in r.items() if k != '_text'} for r in rows])
    if single:
        bus, i1, v = single
        flows = []
        for t, ends in (('line', ('from_bus', 'to_bus')),):
            for i in net[t].index[net[t].in_service.astype(bool)] if len(net[t]) else []:
                a, b = (model.pos.get(int(net[t].at[i, c])) for c in ends)
                if a is None or b is None:
                    continue
                vn = float(net.bus.vn_kv.at[net[t].at[i, ends[0]]])
                row = net.line.loc[i]
                z = complex(row.r_ohm_per_km, row.x_ohm_per_km) * float(row.length_km) / float(row.parallel) * sn / vn ** 2
                current = abs((v[a] - v[b]) / z) * sn / (math.sqrt(3) * vn)
                flows.append({'line': ctx.name(t, i), 'i': current, 'times': current / float(row.max_i_ka * row.df * row.parallel), **ctx.row_ref(t, i)})
        flows.sort(key=lambda r: -r['i'])
        result.table(f"Currents in the lines during the fault at {ctx.name('bus', bus)} (positive sequence)", [('line', 'Line'), ('i', 'Current (kA)', 3), ('times', '× rated current', 2)], flows)
        result.table('Voltages during the fault (positive sequence)', [('bus', 'Bus'), ('before', 'Before (p.u.)', 3), ('during', 'During (p.u.)', 3)],
                     sorted(({'bus': ctx.name('bus', b), 'before': abs(model.v0[p]), 'during': abs(v[p]), **ctx.row_ref('bus', b)} for b, p in model.pos.items()), key=lambda r: r['during']))
    for r in rows:
        result.overlay({'id': r['_id'], 'name': r['_name']}, r['_text'])
    if infeed:
        result.note(f'Motors inside the general load feed in {infeed:g} MVA per MVA of load with X/R = 2.76.')
    result.note('Generators behind x"d, External Grids behind their short-circuit impedance, loads as constant impedance.',
                f'Converters keep their current and add {k_support:g} p.u. reactive current per p.u. of voltage drop beyond a dead band of 0.1 p.u., up to {i_max:g} times their rated current.' if units and k_support else '',
                'For rating equipment use IEC 60909 or ANSI: they cover the worst operating point, this method only the drawn one.', *notes[:4])
    return result.done(ik_ka={r['bus']: r['ik'] for r in rows})
