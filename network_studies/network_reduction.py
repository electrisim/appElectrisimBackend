"""Network reduction: replace the part of the network outside the study area by an equivalent.

Extended Ward equivalent from the solved load flow. The buses to remove are eliminated from the
admittance matrix; what is left between the boundary buses becomes impedances, shunts and constant
powers, so the load flow inside the area does not change.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandapower as pp

from .common import Result, StudyError, fmt, plural
from .netscript import net_to_script

BRANCHES = (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus')), ('trafo3w', ('hv_bus', 'mv_bus', 'lv_bus')), ('impedance', ('from_bus', 'to_bus')))


def _ybus(ctx, net):
    import pandapower_electrisim as pe
    pp.runpp(net, calculate_voltage_angles=True, lightsim2grid=False, voltage_depend_loads=False, **pe._electrisim_enforce_q_lims_kw(net))
    internal = net._ppc['internal']
    bus = np.real(net._ppc['bus'])
    kept = {int(r[0]): k for k, r in enumerate([r for r in bus if int(r[1]) != 4])}
    lookup = net._pd2ppc_lookups['bus']
    pos = {int(b): kept[int(lookup[b])] for b in net.bus.index if int(lookup[b]) in kept}
    return internal['Ybus'].toarray(), np.asarray(internal['V']).ravel(), pos


def _rei(net, work, y, v, pos, k_nodes, e_nodes, border, y_inner, alone, base):
    """Radial equivalent independent: the outer generators and loads on one fictitious bus each.

    A zero-power star joins the outer nodes of a group: node i to the centre with S_i* / |V_i|^2, the
    centre to the fictitious bus so that the star itself takes no power. Then all outer nodes and the
    centres are eliminated.
    """
    n = len(v)
    groups = {}
    for table, sign, column in (('gen', 1, 'gen'), ('ext_grid', 1, 'gen'), ('sgen', 1, 'gen'), ('load', -1, 'load')):
        for i in work[table].index[work[table].in_service.astype(bool)] if len(work[table]) else []:
            at = pos.get(int(work[table].bus.at[i]))
            if at in e_nodes:
                s = sign * complex(work[f'res_{table}'].p_mw.at[i], work[f'res_{table}'].q_mvar.at[i]) / base
                groups.setdefault(column, {}).setdefault(at, 0j)
                groups[column][at] += s
    groups = {k: {a: s for a, s in g.items() if abs(s) > 1e-9} for k, g in groups.items()}
    groups = {k: g for k, g in groups.items() if g}
    size = n + 2 * len(groups)
    big = np.zeros((size, size), complex)
    big[:n, :n] = y
    heads = {}
    for m, (kind, g) in enumerate(groups.items()):
        centre, head = n + 2 * m, n + 2 * m + 1
        current = sum(np.conj(s / v[a]) for a, s in g.items())
        total = sum(g.values())
        v_head = total / np.conj(current)
        for a, s in g.items():           # the centre is at zero volts
            ya = -np.conj(s) / abs(v[a]) ** 2
            big[a, a] += ya
            big[centre, centre] += ya
            big[a, centre] -= ya
            big[centre, a] -= ya
        yh = np.conj(total) / abs(v_head) ** 2
        big[head, head] += yh
        big[centre, centre] += yh
        big[head, centre] -= yh
        big[centre, head] -= yh
        heads[kind] = (head, v_head, total)
    keep = list(k_nodes) + [h[0] for h in heads.values()]
    drop = [k for k in range(size) if k not in keep]
    y_drop = big[np.ix_(drop, drop)]
    small = big[np.ix_(keep, keep)] - big[np.ix_(keep, drop)] @ np.linalg.pinv(y_drop) @ big[np.ix_(drop, keep)]
    out = copy.deepcopy(alone)
    place = {k_nodes.index(pos[b]): b for b in border}
    names = {'gen': 'REI generation', 'load': 'REI load'}
    for m, (kind, (_h, v_head, total)) in enumerate(heads.items()):
        k = len(k_nodes) + m
        vn = float(net.bus.vn_kv.at[border[0]])
        bus = pp.create_bus(out, vn, name=names[kind])
        place[k] = bus
        if kind == 'gen':
            pp.create_gen(out, bus, p_mw=total.real * base, vm_pu=abs(v_head), sn_mva=max(1.0, abs(total) * base), name=names[kind])
        else:
            pp.create_load(out, bus, -total.real * base, -total.imag * base, name=names[kind])
    # what the outside adds between the boundary and the fictitious buses
    outer = small.copy()
    outer[:len(k_nodes), :len(k_nodes)] -= y_inner
    idx = sorted(place)
    for x in range(len(idx)):
        for z in range(x + 1, len(idx)):
            i, j = idx[x], idx[z]
            if max(abs(outer[i, j]), abs(outer[j, i])) < 1e-6:
                continue
            z_ab, z_ba = -1 / outer[i, j], -1 / outer[j, i]
            pp.create_impedance(out, place[i], place[j], rft_pu=z_ab.real, xft_pu=z_ab.imag, rtf_pu=z_ba.real, xtf_pu=z_ba.imag, sn_mva=base, name='Equivalent REI')
    for i in idx:
        shunt = outer[i, i] + sum(outer[i, j] for j in idx if j != i)
        power = np.conj(shunt) * base
        if abs(power) > 1e-7:
            pp.create_ward(out, place[i], ps_mw=0.0, qs_mvar=0.0, pz_mw=power.real, qz_mvar=power.imag, name='Equivalent REI shunt')
    return out


def _other_equivalent(ctx, reduced, kind):
    """Turn the ward equivalents into extended wards (voltage held) or plain loads (no links)."""
    net = copy.deepcopy(reduced)
    if not ctx.try_solve(net):
        return reduced
    mine = net.ward.index[net.ward.name.astype(str).str.startswith('Equivalent')]
    if kind == 'load':
        links = net.impedance.index[net.impedance.name.astype(str).str.startswith('Equivalent')]
        flows = {}
        for i in links:
            for side, bus in (('from', int(net.impedance.from_bus.at[i])), ('to', int(net.impedance.to_bus.at[i]))):
                p, q = flows.get(bus, (0.0, 0.0))
                flows[bus] = (p + float(net.res_impedance[f'p_{side}_mw'].at[i]), q + float(net.res_impedance[f'q_{side}_mvar'].at[i]))
        for i in mine:
            bus = int(net.ward.bus.at[i])
            p, q = flows.get(bus, (0.0, 0.0))
            pp.create_load(net, bus, p + float(net.res_ward.p_mw.at[i]), q + float(net.res_ward.q_mvar.at[i]), name=str(net.ward.name.at[i]))
        net.impedance.drop(links, inplace=True)
        net.ward.drop(mine, inplace=True)
        return net
    held = {int(b) for b in net.gen.bus} | {int(b) for b in net.ext_grid.bus}
    for i in mine:
        bus = int(net.ward.bus.at[i])
        if bus in held:
            continue
        q = float(net.ward.qs_mvar.at[i])
        pp.create_gen(net, bus, p_mw=0.0, vm_pu=float(net.res_bus.vm_pu.at[bus]), name=f'{net.ward.name.at[i]} (voltage source)', sn_mva=max(1.0, abs(q)))
        net.ward.at[i, 'qs_mvar'] = 0.0          # the source gives it now
    return net


def _short_circuit_equivalent(ctx, net, keep, border):
    """Strength of the removed part at each boundary bus: its impedance with everything inside the area off."""
    import data_center_load_loss_electrisim as dl
    import pandapower_electrisim as pe
    outside = copy.deepcopy(net)
    for table, columns in BRANCHES:
        for i in outside[table].index if len(outside[table]) else []:
            if all(int(outside[table].at[i, c]) in keep for c in columns):
                outside[table].at[i, 'in_service'] = False
    for table in ('ext_grid', 'gen', 'load', 'sgen', 'motor', 'shunt', 'ward', 'xward', 'storage', 'asymmetric_load', 'asymmetric_sgen'):
        if len(outside[table]):
            outside[table].drop(outside[table].index[outside[table].bus.isin(keep)], inplace=True)
    if not len(outside.ext_grid) or not bool(outside.ext_grid.in_service.any()):
        return []
    try:
        pe.ensure_gen_short_circuit_data(outside, ctx.in_data)
        model = dl._Network(outside, 'max', [])
    except Exception:            # no short-circuit data: the load flow equivalent stands on its own
        return []
    rows = []
    for b in border:
        if b not in model.pos:
            continue
        z = model.z1[model.pos[b], model.pos[b]]
        sk = model.sn / abs(z)
        rows.append({'bus': ctx.name('bus', b), 'sk': sk, 'ik': sk / math.sqrt(3) / float(net.bus.vn_kv.at[b]), 'rx': z.real / z.imag if z.imag else None, **ctx.row_ref('bus', b)})
    return rows


def run(ctx):
    ctx.require_network('Network reduction')
    converters = ctx.fix_converters()
    net = ctx.net
    keep = set(ctx.buses_from('bus_ids'))
    if not keep:
        raise StudyError('Select the buses to keep on the diagram, then start the study again.')
    ctx.solve()
    supplied = set(ctx.supplied())
    keep &= supplied
    if not keep:
        raise StudyError('None of the selected buses is supplied.')
    # Everything solved with constant powers: voltage-dependent loads would sit in the matrix twice.
    work = copy.deepcopy(net)
    for column in [c for c in work.load.columns if c.startswith('const_')]:
        work.load[column] = 0.0
    if len(work.load):
        work.load['p_mw'], work.load['q_mvar'] = net.res_load.p_mw.reindex(work.load.index).fillna(0.0), net.res_load.q_mvar.reindex(work.load.index).fillna(0.0)
        work.load['scaling'] = 1.0
    try:
        y, v, pos = _ybus(ctx, work)
    except Exception as exc:
        raise StudyError(f'The load flow with constant powers does not converge. ({exc})')
    # Buses joined by closed switches are one node: keep all of them.
    nodes = {pos[b] for b in keep}
    keep = {b for b in pos if pos[b] in nodes}
    removed = [b for b in pos if b not in keep]
    if not removed:
        raise StudyError('All supplied buses are selected, so there is nothing to reduce.')
    sources = ctx.slack_buses()
    inner = copy.deepcopy(work)
    # Three-winding transformers and lines across the border belong to the outside.
    drop = [b for b in inner.bus.index if b not in keep]
    pp.drop_buses(inner, drop)
    boundary = set()
    for table, columns in BRANCHES:
        for i in work[table].index[work[table].in_service.astype(bool)] if len(work[table]) else []:
            ends = [int(work[table].at[i, c]) for c in columns]
            if any(b in keep for b in ends) and any(b not in keep for b in ends):
                boundary |= {b for b in ends if b in keep}
    if not boundary:
        raise StudyError('The selected buses have no connection to the rest of the network.')

    base = float(work.sn_mva)
    k_nodes = sorted(nodes)
    e_nodes = [n for n in range(len(v)) if n not in nodes]
    current = y @ v
    y_ee = y[np.ix_(e_nodes, e_nodes)]
    solve = np.linalg.solve(y_ee, np.column_stack([y[np.ix_(e_nodes, k_nodes)], current[e_nodes]]))
    y_equivalent = y[np.ix_(k_nodes, k_nodes)] - y[np.ix_(k_nodes, e_nodes)] @ solve[:, :-1]
    moved = -y[np.ix_(k_nodes, e_nodes)] @ solve[:, -1]           # outside currents seen at the kept nodes

    # The network inside alone. An island without a source gets one for the matrix only.
    slack_inside = [b for b in keep if b in sources]
    alone = copy.deepcopy(inner)
    first = sorted(boundary)[0]
    lost_source = not slack_inside
    if lost_source:
        pp.create_ext_grid(alone, first, vm_pu=float(net.res_bus.vm_pu.at[first]), va_degree=float(net.res_bus.va_degree.at[first]))
    probe = copy.deepcopy(alone)
    # Only its matrix is needed. A source at every bus, with the voltage found there, leaves nothing to
    # iterate, and it holds parts of the area that hang together only through the outside.
    for table in ('ext_grid', 'load', 'sgen', 'gen', 'storage', 'motor', 'asymmetric_load', 'asymmetric_sgen'):
        if len(probe[table]):
            probe[table].drop(probe[table].index, inplace=True)
    for b in sorted(keep):
        pp.create_ext_grid(probe, b, vm_pu=float(work.res_bus.vm_pu.at[b]), va_degree=float(work.res_bus.va_degree.at[b]))
    # One floating bus, so that there is something to solve (otherwise no matrix is built). It carries no
    # current and cancels out when it is eliminated with the star points below.
    floating = pp.create_bus(probe, float(work.bus.vn_kv.at[first]))
    pp.create_impedance(probe, first, floating, rft_pu=0.0, xft_pu=0.1, sn_mva=base)
    try:
        y_in, _v, pos_in = _ybus(ctx, probe)
    except Exception as exc:
        raise StudyError(f'The study area could not be separated from the network. Select a connected group of buses. ({exc})')
    order = {}
    for b in keep:
        if b not in pos_in:
            raise StudyError(f"Bus {ctx.name('bus', b)} is only supplied through the part that is removed over an open connection. Add its neighbours to the selection.")
        order[pos[b]] = pos_in[b]
    take = [order[n] for n in k_nodes]
    star = [n for n in range(y_in.shape[0]) if n not in take]     # star points of three-winding transformers inside
    y_inner = y_in[np.ix_(take, take)]
    if star:
        y_inner = y_inner - y_in[np.ix_(take, star)] @ np.linalg.solve(y_in[np.ix_(star, star)], y_in[np.ix_(star, take)])
    delta = y_equivalent - y_inner
    index = {n: k for k, n in enumerate(k_nodes)}
    border = sorted({pos[b]: b for b in sorted(boundary, reverse=True)}.values())
    reduced = copy.deepcopy(alone)
    links, wards = [], []
    limit = ctx.num('max_impedance_pu', 500.0, 1)
    for a in range(len(border)):
        for b in range(a + 1, len(border)):
            i, j = index[pos[border[a]]], index[pos[border[b]]]
            if max(abs(delta[i, j]), abs(delta[j, i])) < 1 / limit * base / 100.0:
                continue
            z_ab, z_ba = -1 / delta[i, j], -1 / delta[j, i]
            pp.create_impedance(reduced, border[a], border[b], rft_pu=z_ab.real, xft_pu=z_ab.imag, rtf_pu=z_ba.real, xtf_pu=z_ba.imag, sn_mva=base, name=f"Equivalent {ctx.name('bus', border[a])} - {ctx.name('bus', border[b])}")
            vn = float(net.bus.vn_kv.at[border[a]])
            ohm = z_ab * vn ** 2 / base
            same = abs(vn - float(net.bus.vn_kv.at[border[b]])) < 1e-6 * vn
            links.append({'a': ctx.name('bus', border[a]), 'b': ctx.name('bus', border[b]), 'r': z_ab.real * 100 / base, 'x': z_ab.imag * 100 / base,
                          'r_ohm': ohm.real if same else None, 'x_ohm': ohm.imag if same else None, '_pair': (i, j)})
    taken = np.zeros(len(k_nodes), complex)
    for link in links:
        i, j = link.pop('_pair')
        taken[i] += -delta[i, j]
        taken[j] += -delta[j, i]
    for b in border:
        i = index[pos[b]]
        shunt = delta[i, i] - taken[i]
        voltage = v[pos[b]]
        injected = voltage * np.conj(moved[i]) * base
        z_power = np.conj(shunt) * base
        if lost_source and b == first:
            injected = 0j                                          # the new External Grid gives this power
        pp.create_ward(reduced, b, ps_mw=-injected.real, qs_mvar=-injected.imag, pz_mw=z_power.real, qz_mvar=z_power.imag, name=f"Equivalent at {ctx.name('bus', b)}")
        wards.append({'bus': ctx.name('bus', b), 'vn': float(net.bus.vn_kv.at[b]), 'ps': -injected.real, 'qs': -injected.imag, 'pz': z_power.real, 'qz': z_power.imag, **ctx.row_ref('bus', b)})

    # short-circuit strength of the removed part is lost with constant powers: give its Thevenin data as well
    check = copy.deepcopy(reduced)
    worst = None
    if ctx.try_solve(check):
        difference = {b: 100 * abs(float(check.res_bus.vm_pu.at[b]) - float(work.res_bus.vm_pu.at[b])) for b in keep}
        worst = max(difference, key=difference.get)
    kind, rei_failed = ctx.text('equivalent', 'ward'), False
    if kind == 'rei' and worst is not None:
        swap = _rei(net, work, y, v, pos, k_nodes, e_nodes, border, y_inner, alone, base)
        again = copy.deepcopy(swap)
        if ctx.try_solve(again):
            difference = {b: 100 * abs(float(again.res_bus.vm_pu.at[b]) - float(work.res_bus.vm_pu.at[b])) for b in keep}
            worst, reduced = max(difference, key=difference.get), swap
        else:
            kind = 'ward'
            rei_failed = True
    if kind in ('xward', 'load') and worst is not None:
        swap = _other_equivalent(ctx, reduced, kind)
        again = copy.deepcopy(swap)
        if ctx.try_solve(again):
            difference = {b: 100 * abs(float(again.res_bus.vm_pu.at[b]) - float(work.res_bus.vm_pu.at[b])) for b in keep}
            worst, reduced = max(difference, key=difference.get), swap
    result = Result('Network Reduction')
    result.note(converters)
    if kind == 'xward':
        result.note('Extended ward: a source without active power at each boundary bus holds the voltage of today, as the generators of the removed part do.')
    elif kind == 'rei':
        result.note('REI equivalent: all generators of the removed part feed one fictitious bus that holds its voltage, all its loads another one. The ward table below shows the plain ward values for comparison.')
    elif rei_failed:
        result.note('The REI network does not converge here, so the ward equivalent is used instead.')
    elif kind == 'load':
        result.note('Load equivalent: the exchange at each boundary bus as a constant load. The impedances between the boundary buses are left out, so it is exact only for the drawn operating point.')
    strength = _short_circuit_equivalent(ctx, net, keep, border)
    if strength:
        result.table('Short-circuit equivalent at the boundary buses', [('bus', 'Bus'), ('sk', 'Sk" from outside (MVA)', 1), ('ik', 'Ik" (kA)', 3), ('rx', 'R/X', 3)], strength,
                     'What the removed part alone feeds into a three-phase fault at each boundary bus (positive sequence, each bus on its own).')
    if worst is None:
        result.verdict('bad', 'The equivalent was calculated, but the reduced network does not converge.', 'Keep more buses around the study area.')
    else:
        good = difference[worst] < 0.05
        result.verdict('good' if good else 'bad', f'{plural(len(removed), "bus", "buses")} replaced by {plural(len(links), "impedance")} and {plural(len(wards), "ward equivalent")}.',
                       f"The load flow of the reduced network differs by at most {fmt(difference[worst], 4)} % at {ctx.name('bus', worst)}.")
        result.tile(f'{fmt(difference[worst], 4)} %', 'largest voltage difference')
    result.tile(f'{len(pos)} → {len(keep)}', 'buses')
    result.tile(len(border), 'boundary buses')
    if links:
        result.table('Equivalent impedances between the boundary buses', [('a', 'From'), ('b', 'To'), ('r', 'R (p.u. on 100 MVA)', 5), ('x', 'X (p.u. on 100 MVA)', 5), ('r_ohm', 'R (ohm)', 3), ('x_ohm', 'X (ohm)', 3)], links)
    result.table('Ward equivalents at the boundary buses', [('bus', 'Bus'), ('vn', 'kV', 2), ('ps', 'Constant P (MW)', 3), ('qs', 'Constant Q (MVAr)', 3), ('pz', 'P at 1 p.u. as impedance (MW)', 3), ('qz', 'Q at 1 p.u. as impedance (MVAr)', 3)], wards,
                 'Consumption is positive.')
    for w in wards:
        result.overlay({'id': w['_id'], 'name': w['_name']}, f"equivalent: P {fmt(w['ps'], 2)} MW, Q {fmt(w['qs'], 2)} MVAr")
    if worst is not None:
        result.file('reduced_network.py', net_to_script(reduced, ctx._labels), 'text/x-python')
        result.note('Download reduced_network.py and open it with File > Import to get the reduced network as a diagram.')
    if lost_source:
        result.note(f"The External Grid was in the removed part. The reduced network gets a new one at {ctx.name('bus', first)}, with the voltage and angle found there.")
    result.note('Valid for load flow near this operating point. The removed generators no longer hold their voltage, so the equivalent reacts more weakly to large changes than the full network.',
                'The downloaded network is for load flow: its equivalents carry no fault current.')
    return result.done(max_difference_percent=None if worst is None else difference[worst])
