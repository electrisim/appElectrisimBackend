"""Equivalent of a wind power plant collector system for power flow, after the WECC guide.

WECC Wind Generator Modeling Group, "WECC Wind Power Plant Power Flow Modeling Guide" (2008), with the
collector equivalencing method of E. Muljadi, A. Ellis et al., "Equivalencing the Collector System of a
Large Wind Power Plant" (IEEE PES General Meeting 2006):

- the interconnection line, the station transformer(s) and the plant-level reactive compensation stay
  as they are;
- the collector system becomes one branch with Z_eq = sum(Z_i * n_i^2) / N^2 and B_eq = sum(B_i), with
  n_i the number of turbines whose power flows through branch i and N the number of turbines;
- the pad-mounted (unit) transformers become one transformer with N times the rating at the same
  per-unit impedance, and the turbines one generator with N times the rating.

The equivalent keeps the real and reactive losses of the collector system and the terminal voltage
of the "average" turbine; individual turbines can see quite different voltages, which the comparison
with the detailed load flow shows. Turbines of different ratings count with their power instead of 1,
and a meshed collector uses the share of the current in each branch (for radial feeders that share is
n_i / N), so the losses of the equivalent stay those of the collector. Parallel unit transformers of
different sizes are combined as admittances in parallel.

Grouping: one equivalent per MV collector bus, so every station transformer winding keeps its own
collector as the guide asks, or one per feeder leaving the collector bus.
"""
from __future__ import annotations

import contextlib
import copy
import io
import math

import numpy as np

MODES = ('collector', 'feeder')
# elements that may sit inside a collector group; anything else keeps that group detailed
_GROUP_TABLES = {'line', 'trafo', 'sgen', 'switch'}
_OTHER_TABLES = ('load', 'shunt', 'gen', 'ext_grid', 'storage', 'ward', 'xward', 'trafo3w', 'impedance',
                 'ssc', 'svc', 'tcsc', 'dcline', 'asymmetric_load', 'asymmetric_sgen', 'motor')
_SKIP_COPY = {'name', 'in_service', 'id', 'geo'}


class AggregationError(Exception):
    pass


def _num(value, default=0.0):
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _r(value, digits=4):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def _friendly(net, name):
    names = getattr(net, 'user_friendly_names', None) or {}
    return str(names.get(str(name), name))


def _bus_label(net, b):
    name = net.bus.at[int(b), 'name']
    if name is None or str(name) in ('', 'nan', 'None'):
        return f'Bus {int(b)}'
    return _friendly(net, name).strip() or f'Bus {int(b)}'


# --------------------------------------------------------------------------- closed forms
def collector_equivalent(branches, shares):
    """Z_eq = sum(Z_i |s_i|^2), B_eq = sum(B_i) for branch impedances Z_i [ohm], charging B_i [S] and the
    share s_i of the plant current in branch i (n_i / N for radial feeders)."""
    z = sum(complex(br['z']) * abs(s) ** 2 for br, s in zip(branches, shares))
    b = sum(float(br.get('b', 0.0)) for br in branches)
    return z, b


def transformers_in_parallel(units):
    """Equivalent of unit transformers in parallel (each: sn_mva, vk_percent, vkr_percent, vn_hv_kv).

    Returns sn_mva, vk_percent, vkr_percent of the equivalent; for N identical units that is N x sn at
    the same per-unit impedance, as in the WECC guide."""
    vn = float(units[0]['vn_hv_kv'])
    y = 0j
    s_tot = 0.0
    for t in units:
        sn = float(t['sn_mva'])
        vk, vkr = float(t['vk_percent']) / 100.0, float(t['vkr_percent']) / 100.0
        zk = complex(vkr, math.sqrt(max(vk * vk - vkr * vkr, 0.0))) * vn * vn / sn
        y += 1.0 / zk
        s_tot += sn
    z = 1.0 / y
    zb = vn * vn / s_tot
    return s_tot, abs(z) / zb * 100.0, z.real / zb * 100.0


# --------------------------------------------------------------------------- topology
def _graph(net):
    import pandapower.topology as top
    return top.create_nxgraph(net, respect_switches=True, include_out_of_service=False)


def _edge(graph, a, b, prefer=('trafo', 'line', 'switch', 'impedance', 'trafo3w')):
    data = graph.get_edge_data(a, b) or {}
    keys = list(data.keys())
    for table in prefer:
        for k in keys:
            if isinstance(k, tuple) and k[0] == table:
                return k
    return keys[0] if keys else None


def plant_units(net, poc, graph=None):
    """Converter units connected to the connection point, each with its unit transformer, MV bus,
    collector bus (the bus before the next voltage step towards the connection point) and feeder."""
    import networkx as nx
    graph = graph if graph is not None else _graph(net)
    if poc not in graph:
        raise AggregationError('The connection point is not connected to the network.')
    paths = nx.single_source_shortest_path(graph, poc)
    vn = net.bus.vn_kv
    units = []
    sg = net.sgen[net.sgen.in_service.astype(bool)] if len(net.sgen) else net.sgen
    for idx, row in sg.iterrows():
        b = int(row['bus'])
        path = paths.get(b)
        if path is None or len(path) < 2:
            continue
        rev = list(reversed(path))  # unit ... poc
        trafo = None
        mv = b
        k0 = 0
        first = _edge(graph, rev[0], rev[1])
        if float(vn.at[b]) < 1.0 and first is not None and first[0] == 'trafo':
            trafo = int(first[1])
            mv = rev[1]
            k0 = 1
        coll = None
        for i in range(k0, len(rev) - 1):
            if abs(float(vn.at[rev[i]]) - float(vn.at[rev[i + 1]])) > 1e-6:
                coll = rev[i]
                break
        if coll is None:
            coll = poc
        ci = rev.index(coll)
        feeder = rev[ci - 1] if ci - 1 >= k0 else None   # first bus after the collector towards the unit
        units.append({'sgen': int(idx), 'bus': b, 'trafo': trafo, 'mv': int(mv), 'collector': int(coll),
                      'feeder': int(feeder) if feeder is not None else None,
                      'p_mw': _num(row.get('p_mw')) * _num(row.get('scaling'), 1.0),
                      'q_mvar': _num(row.get('q_mvar')) * _num(row.get('scaling'), 1.0),
                      'sn_mva': abs(_num(row.get('sn_mva')))})
    return units


def _components(graph, collector, start_buses):
    """Buses behind the collector bus that hold the given units (the collector removed from the graph)."""
    import networkx as nx
    g = graph.subgraph([n for n in graph.nodes if n != collector])
    seen, comps = set(), []
    for b in start_buses:
        if b in seen or b not in g:
            continue
        comp = set(nx.node_connected_component(g, b))
        seen |= comp
        comps.append(comp)
    return comps


def _blocking_elements(net, buses):
    """Elements other than lines, unit transformers, turbines and switches on the group's buses."""
    out = []
    for table in _OTHER_TABLES:
        if table not in net or not len(net[table]):
            continue
        df = net[table]
        cols = [c for c in ('bus', 'hv_bus', 'mv_bus', 'lv_bus', 'from_bus', 'to_bus') if c in df.columns]
        live = df[df.in_service.astype(bool)] if 'in_service' in df.columns else df
        for c in cols:
            hit = live[live[c].isin(list(buses))]
            if len(hit):
                out.append(f'{table} {", ".join(_friendly(net, n) for n in hit["name"].astype(str).head(2))}')
                break
    return out


def _groups(net, graph, units, mode):
    keyed = {}
    for u in units:
        key = (u['collector'], u['feeder']) if mode == 'feeder' else (u['collector'], None)
        keyed.setdefault(key, []).append(u)
    groups = []
    for (coll, feeder), us in keyed.items():
        starts = [u['mv'] for u in us if u['mv'] != coll] + [u['bus'] for u in us]
        comps = _components(graph, coll, starts)
        buses = set().union(*comps) if comps else set()
        groups.append({'collector': coll, 'feeder': feeder, 'units': us, 'buses': buses})
    # feeders joined by a ring are one group
    merged = []
    for g in groups:
        for m in merged:
            if m['collector'] == g['collector'] and m['buses'] & g['buses']:
                m['units'] += g['units']
                m['buses'] |= g['buses']
                m['feeder'] = None
                break
        else:
            merged.append(g)
    return merged


# --------------------------------------------------------------------------- one group
def _branch_shares(net, group, f0):
    """Lines of the group with Z, B and the share of the plant current that each one carries."""
    coll = group['collector']
    buses = set(group['buses'])
    mv_level = float(net.bus.at[coll, 'vn_kv'])
    mv_buses = {b for b in buses if abs(float(net.bus.at[b, 'vn_kv']) - mv_level) < 1e-6} | {coll}
    # closed bus-bus switches tie buses together
    parent = {b: b for b in mv_buses}

    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b
    if len(net.switch):
        sw = net.switch[(net.switch.et == 'b') & net.switch.closed.astype(bool)]
        for _i, s in sw.iterrows():
            a, b = int(s['bus']), int(s['element'])
            if a in mv_buses and b in mv_buses:
                parent[find(a)] = find(b)
    lines = net.line[net.line.in_service.astype(bool)] if len(net.line) else net.line
    lines = lines[lines.from_bus.isin(list(mv_buses)) & lines.to_bus.isin(list(mv_buses))]
    if not len(lines):
        return [], [], mv_buses
    nodes = sorted({find(b) for b in mv_buses})
    ref = find(coll)
    others = [n for n in nodes if n != ref]
    pos = {n: i for i, n in enumerate(others)}
    n = len(others)
    y = np.zeros((n, n), dtype=complex)
    branches = []
    w = 2 * math.pi * f0
    for idx, ln in lines.iterrows():
        par = max(_num(ln.get('parallel'), 1.0), 1.0)
        length = _num(ln['length_km'])
        z = complex(_num(ln['r_ohm_per_km']), _num(ln['x_ohm_per_km'])) * length / par
        z0 = None
        if all(c in lines.columns for c in ('r0_ohm_per_km', 'x0_ohm_per_km')):
            r0, x0 = _num(ln.get('r0_ohm_per_km'), None), _num(ln.get('x0_ohm_per_km'), None)
            if r0 is not None and x0 is not None:
                z0 = complex(r0, x0) * length / par
        b = w * _num(ln['c_nf_per_km']) * 1e-9 * length * par
        c0 = _num(ln.get('c0_nf_per_km'), None) if 'c0_nf_per_km' in lines.columns else None
        g = _num(ln.get('g_us_per_km'), 0.0) * 1e-6 * length * par if 'g_us_per_km' in lines.columns else 0.0
        fa, ta = find(int(ln['from_bus'])), find(int(ln['to_bus']))
        br = {'index': int(idx), 'z': z, 'z0': z0, 'b': b, 'g': g,
              'c0_nf': (c0 * length * par) if c0 is not None else None, 'f': fa, 't': ta}
        branches.append(br)
        if fa == ta or abs(z) <= 0:
            continue
        ya = 1.0 / z
        for p, q in ((fa, ta), (ta, fa)):
            if p != ref:
                y[pos[p], pos[p]] += ya
                if q != ref:
                    y[pos[p], pos[q]] -= ya
    inj = np.zeros(n, dtype=complex)
    total = 0.0
    for u in group['units']:
        weight = abs(u['p_mw']) if abs(u['p_mw']) > 0 else (u['sn_mva'] or 1.0)
        node = find(u['mv']) if u['mv'] in parent else ref
        total += weight
        if node != ref:
            inj[pos[node]] += weight
    if total <= 0:
        raise AggregationError('The units of the group have no power.')
    try:
        v = np.linalg.solve(y, inj) if n else np.zeros(0, dtype=complex)
    except np.linalg.LinAlgError as exc:
        raise AggregationError('The collector cables of the group do not form one connected network.') from exc
    vfull = {ref: 0j}
    vfull.update({node: v[pos[node]] for node in others})
    shares = []
    for br in branches:
        if br['f'] == br['t'] or abs(br['z']) <= 0:
            shares.append(0.0)
            continue
        shares.append((vfull[br['f']] - vfull[br['t']]) / br['z'] / total)
    return branches, shares, mv_buses


def _copy_row(net, table, src_idx, dst_idx, skip):
    for col in net[table].columns:
        if col in skip or col in _SKIP_COPY:
            continue
        try:
            net[table].at[dst_idx, col] = net[table].at[src_idx, col]
        except (ValueError, TypeError):
            pass


def _aggregate_group(net, group, f0, k, label):
    """Replace one group by its equivalent in ``net``; return the parameters."""
    import pandapower as pp
    coll = group['collector']
    units = group['units']
    trafos = [u['trafo'] for u in units if u['trafo'] is not None]
    if trafos and len(trafos) != len(units):
        raise AggregationError('some units have a unit transformer and others not')
    branches, shares, mv_buses = _branch_shares(net, group, f0)
    z_eq, b_eq = collector_equivalent(branches, shares)
    other_lines = 0
    if len(net.line):
        live = net.line[net.line.in_service.astype(bool)]
        inner = live[live.from_bus.isin(list(group['buses'])) | live.to_bus.isin(list(group['buses']))]
        other_lines = int(sum(1 for _i, ln in inner.iterrows()
                              if not (int(ln['from_bus']) in mv_buses and int(ln['to_bus']) in mv_buses)))
    z0_eq = None
    if branches and all(br['z0'] is not None for br in branches):
        z0_eq = sum(br['z0'] * abs(s) ** 2 for br, s in zip(branches, shares))
    c0_eq = sum(br['c0_nf'] for br in branches) if branches and all(br['c0_nf'] is not None for br in branches) else None
    g_eq = sum(br['g'] for br in branches)
    vn_mv = float(net.bus.at[coll, 'vn_kv'])
    p_tot = sum(u['p_mw'] for u in units)
    q_tot = sum(u['q_mvar'] for u in units)
    s_tot = sum(u['sn_mva'] for u in units)

    first_sgen = units[0]['sgen']
    first_line = branches[0]['index'] if branches else None
    first_mv_bus = next((b for b in group['buses'] if b in mv_buses and b != coll), None)
    tr_rows = []
    for t in trafos:
        row = net.trafo.loc[t]
        par = max(_num(row.get('parallel'), 1.0), 1.0)
        tr_rows.append({'sn_mva': _num(row['sn_mva']) * par, 'vk_percent': _num(row['vk_percent']),
                        'vkr_percent': _num(row['vkr_percent']), 'vn_hv_kv': _num(row['vn_hv_kv']),
                        'vn_lv_kv': _num(row['vn_lv_kv']), 'pfe_kw': _num(row.get('pfe_kw')) * par,
                        'i0_percent': _num(row.get('i0_percent'))})
    notes = []
    if other_lines:
        notes.append(f'{other_lines} cable(s) below the collector voltage (between turbines and their transformers) '
                     'are not in the equivalent; their losses are left out.')
    if tr_rows:
        if any(abs(t['vn_hv_kv'] - tr_rows[0]['vn_hv_kv']) > 1e-3 * tr_rows[0]['vn_hv_kv'] or
               abs(t['vn_lv_kv'] - tr_rows[0]['vn_lv_kv']) > 1e-3 * tr_rows[0]['vn_lv_kv'] for t in tr_rows):
            notes.append('The unit transformers have different rated voltages; the first one sets the equivalent.')
        st, vk, vkr = transformers_in_parallel(tr_rows)
        pfe = sum(t['pfe_kw'] for t in tr_rows)
        i0 = sum(t['i0_percent'] * t['sn_mva'] for t in tr_rows) / st
        lv_kv = tr_rows[0]['vn_lv_kv']
        lv_bus_kv = float(net.bus.at[units[0]['bus'], 'vn_kv'])
    first_trafo = trafos[0] if trafos else None
    first_bus_row = net.bus.loc[units[0]['bus']]

    # take the group out and put the equivalent in
    drop = sorted(set(group['buses']) - {coll})
    pp.toolbox.drop_buses(net, drop, drop_elements=True)
    tag = f'WECC_eq_{k}'
    mv_new = pp.create_bus(net, vn_kv=vn_mv, name=f'{tag}_mv',
                           zone=net.bus.at[coll, 'zone'] if 'zone' in net.bus.columns else None)
    net.user_friendly_names = getattr(net, 'user_friendly_names', None) or {}
    net.user_friendly_names[f'{tag}_mv'] = f'WECC equivalent collector, {label}'
    line_idx = None
    if branches:
        c_nf = b_eq / (2 * math.pi * f0) * 1e9
        i_rated = s_tot / (math.sqrt(3) * vn_mv) if s_tot > 0 else 1.0
        kw = {}
        if z0_eq is not None:
            kw.update(r0_ohm_per_km=z0_eq.real, x0_ohm_per_km=z0_eq.imag)
        if c0_eq is not None:
            kw['c0_nf_per_km'] = c0_eq
        line_idx = pp.create_line_from_parameters(
            net, coll, mv_new, length_km=1.0, r_ohm_per_km=z_eq.real, x_ohm_per_km=z_eq.imag, c_nf_per_km=c_nf,
            max_i_ka=1.1 * i_rated, name=f'{tag}_line', g_us_per_km=g_eq * 1e6, **kw)
        net.user_friendly_names[f'{tag}_line'] = f'WECC equivalent collector branch, {label}'
    else:
        # units straight on the collector bus: the equivalent MV bus is the collector bus itself
        pp.toolbox.drop_buses(net, [mv_new])
        mv_new = coll
    trafo_idx = None
    if trafos:
        lv_new = pp.create_bus(net, vn_kv=lv_bus_kv, name=f'{tag}_lv')
        net.user_friendly_names[f'{tag}_lv'] = f'WECC equivalent turbine terminal, {label}'
        trafo_idx = pp.create_transformer_from_parameters(
            net, mv_new, lv_new, sn_mva=st, vn_hv_kv=tr_rows[0]['vn_hv_kv'], vn_lv_kv=lv_kv,
            vkr_percent=vkr, vk_percent=vk, pfe_kw=pfe, i0_percent=i0, name=f'{tag}_trafo')
        net.user_friendly_names[f'{tag}_trafo'] = f'WECC equivalent unit transformer, {label}'
        gen_bus = lv_new
    else:
        gen_bus = mv_new
    sgen_idx = pp.create_sgen(net, gen_bus, p_mw=p_tot, q_mvar=q_tot, sn_mva=s_tot or None, name=f'{tag}_wtg')
    net.user_friendly_names[f'{tag}_wtg'] = f'WECC equivalent turbine, {label}'
    return {
        'tag': tag, 'mv_bus': int(mv_new), 'gen_bus': int(gen_bus), 'line': line_idx, 'trafo': trafo_idx,
        'sgen': int(sgen_idx), 'first': {'sgen': first_sgen, 'line': first_line, 'trafo': first_trafo,
                                         'bus': first_bus_row, 'mv_bus': first_mv_bus},
        'z_ohm': z_eq, 'b_s': b_eq, 'z0_ohm': z0_eq, 'branches': len(branches),
        'p_mw': p_tot, 'q_mvar': q_tot, 'sn_mva': s_tot, 'units': len(units),
        'trafo_eq': ({'sn_mva': st, 'vk_percent': vk, 'vkr_percent': vkr, 'vn_hv_kv': tr_rows[0]['vn_hv_kv'],
                      'vn_lv_kv': lv_kv, 'pfe_kw': pfe, 'i0_percent': i0,
                      'unit_sn_mva': tr_rows[0]['sn_mva'], 'unit_vk_percent': tr_rows[0]['vk_percent']}
                     if trafos else None),
        'vn_mv_kv': vn_mv, 'notes': notes,
    }


# --------------------------------------------------------------------------- load flow check
def _run_lf(net):
    """Load flow set up as in the Load Flow study (a STATCOM solved as a voltage-controlled source)."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            import pandapower_electrisim as pe
        except ImportError:
            pe = None
        if pe is not None and hasattr(pe, 'electrisim_runpp_robust'):
            pe.electrisim_runpp_robust(net)
        else:
            import pandapower as pp
            pp.runpp(net, calculate_voltage_angles=True, init='auto', max_iteration=50)


def _into_collector(net, coll, lines, trafos):
    p = q = 0.0
    for i in lines:
        if i not in net.res_line.index:
            continue
        if int(net.line.at[i, 'from_bus']) == coll:
            p -= float(net.res_line.at[i, 'p_from_mw']); q -= float(net.res_line.at[i, 'q_from_mvar'])
        elif int(net.line.at[i, 'to_bus']) == coll:
            p -= float(net.res_line.at[i, 'p_to_mw']); q -= float(net.res_line.at[i, 'q_to_mvar'])
    for i in trafos:
        if i in net.res_trafo.index and int(net.trafo.at[i, 'hv_bus']) == coll:
            p -= float(net.res_trafo.at[i, 'p_hv_mw']); q -= float(net.res_trafo.at[i, 'q_hv_mvar'])
    return p, q


def _losses(net, lines, trafos):
    pl = sum(float(net.res_line.at[i, 'pl_mw']) for i in lines if i in net.res_line.index)
    ql = sum(float(net.res_line.at[i, 'ql_mvar']) for i in lines if i in net.res_line.index)
    pl += sum(float(net.res_trafo.at[i, 'pl_mw']) for i in trafos if i in net.res_trafo.index)
    ql += sum(float(net.res_trafo.at[i, 'ql_mvar']) for i in trafos if i in net.res_trafo.index)
    return pl, ql


def _grid_exchange(net):
    if not len(net.ext_grid) or not len(net.res_ext_grid):
        return None, None
    return float(net.res_ext_grid.p_mw.sum()), float(net.res_ext_grid.q_mvar.sum())


def _comparison(detailed, groups_detail, equivalent, groups_eq, poc):
    out = {'ok': False, 'groups': []}
    try:
        _run_lf(detailed)
    except Exception as exc:  # noqa: BLE001
        out['error'] = f'The load flow of the detailed model did not converge ({exc}).'
        return out
    try:
        _run_lf(equivalent)
    except Exception as exc:  # noqa: BLE001
        out['error'] = f'The load flow of the equivalent did not converge ({exc}).'
        return out
    for gd, ge in zip(groups_detail, groups_eq):
        p_d, q_d = _into_collector(detailed, gd['collector'], gd['lines'], gd['trafos'])
        pl_d, ql_d = _losses(detailed, gd['lines'], gd['trafos'])
        v = [float(detailed.res_bus.at[b, 'vm_pu']) for b in gd['unit_buses'] if b in detailed.res_bus.index]
        eq_lines = [ge['line']] if ge['line'] is not None else []
        eq_trafos = [ge['trafo']] if ge['trafo'] is not None else []
        p_e, q_e = _into_collector(equivalent, gd['collector'], eq_lines, eq_trafos)
        if not eq_lines and not eq_trafos:
            p_e, q_e = ge['p_mw'], ge['q_mvar']
        pl_e, ql_e = _losses(equivalent, eq_lines, eq_trafos)
        v_e = float(equivalent.res_bus.at[ge['gen_bus'], 'vm_pu'])
        p_units = ge['p_mw']
        out['groups'].append({
            'p_detailed_mw': _r(p_d, 3), 'p_equivalent_mw': _r(p_e, 3),
            'q_detailed_mvar': _r(q_d, 3), 'q_equivalent_mvar': _r(q_e, 3),
            'loss_detailed_mw': _r(pl_d, 4), 'loss_equivalent_mw': _r(pl_e, 4),
            'loss_detailed_percent': _r(100.0 * pl_d / p_units, 3) if p_units > 0 else None,
            'loss_equivalent_percent': _r(100.0 * pl_e / p_units, 3) if p_units > 0 else None,
            'qloss_detailed_mvar': _r(ql_d, 3), 'qloss_equivalent_mvar': _r(ql_e, 3),
            'v_min_pu': _r(min(v), 4) if v else None, 'v_mean_pu': _r(float(np.mean(v)), 4) if v else None,
            'v_max_pu': _r(max(v), 4) if v else None, 'v_equivalent_pu': _r(v_e, 4),
        })
    pd_, qd_ = _grid_exchange(detailed)
    pe_, qe_ = _grid_exchange(equivalent)
    out.update({'ok': True, 'grid_p_detailed_mw': _r(pd_, 3), 'grid_p_equivalent_mw': _r(pe_, 3),
                'grid_q_detailed_mvar': _r(qd_, 3), 'grid_q_equivalent_mvar': _r(qe_, 3),
                'poc_v_detailed_pu': _r(float(detailed.res_bus.at[poc, 'vm_pu']), 4) if poc in detailed.res_bus.index else None,
                'poc_v_equivalent_pu': _r(float(equivalent.res_bus.at[poc, 'vm_pu']), 4) if poc in equivalent.res_bus.index else None})
    return out


# --------------------------------------------------------------------------- entry point
def aggregate(net, poc, mode='collector', f0=50.0, compare=True):
    """WECC equivalent of the collector system behind ``poc``.

    Returns ``{'net': aggregated copy, 'summary': JSON-ready description}``; ``net`` is not changed.
    """
    if mode not in MODES:
        raise AggregationError(f'Unknown aggregation {mode!r}.')
    graph = _graph(net)
    units = plant_units(net, poc, graph)
    if not units:
        raise AggregationError('No Static Generator or Wind Turbine is connected to the connection point, so there '
                               'is no collector system to aggregate.')
    groups = _groups(net, graph, units, mode)
    work = copy.deepcopy(net)
    done, skipped, detail_info, warnings = [], [], [], []
    k = 0
    feeder_no = {}
    for g in groups:
        coll = g['collector']
        if mode == 'collector':
            label = _bus_label(net, coll)
        else:
            feeder_no[coll] = feeder_no.get(coll, 0) + 1
            label = f"{_bus_label(net, coll)}, feeder {feeder_no[coll]}" + (' (ring)' if g['feeder'] is None else '')
        if len(g['units']) < 2:
            skipped.append({'label': label, 'why': 'one unit only'})
            continue
        if poc in g['buses']:
            skipped.append({'label': label, 'why': 'the connection point lies inside the collector'})
            continue
        block = _blocking_elements(net, set(g['buses']) - {coll})
        if block:
            skipped.append({'label': label, 'why': 'other equipment inside the collector: ' + '; '.join(block)})
            continue
        lines = [int(i) for i in net.line.index[net.line.from_bus.isin(list(g['buses'] | {coll})) &
                                                net.line.to_bus.isin(list(g['buses'] | {coll})) &
                                                net.line.in_service.astype(bool)]] if len(net.line) else []
        lines = [i for i in lines if int(net.line.at[i, 'from_bus']) in g['buses'] or int(net.line.at[i, 'to_bus']) in g['buses']]
        trafos = [u['trafo'] for u in g['units'] if u['trafo'] is not None]
        k += 1
        try:
            res = _aggregate_group(work, g, f0, k, label)
        except AggregationError as exc:
            skipped.append({'label': label, 'why': str(exc)})
            k -= 1
            continue
        # copy the data of the first unit, cable and transformer that the equivalent does not set itself
        first = res['first']
        _copy_row_from(work, net, 'sgen', first['sgen'], res['sgen'],
                       skip={'bus', 'p_mw', 'q_mvar', 'sn_mva', 'scaling', 'min_p_mw', 'max_p_mw', 'min_q_mvar',
                             'max_q_mvar', 'max_ik_ka', 'id_q_capability_characteristic', 'reactive_capability_curve',
                             'curve_style'})
        _scale_sgen_limits(work, net, [u['sgen'] for u in g['units']], res['sgen'])
        _scale_q_curve(work, net, [u['sgen'] for u in g['units']], res['sgen'], res['notes'])
        if res['line'] is not None and first['line'] is not None:
            _copy_row_from(work, net, 'line', first['line'], res['line'],
                           skip={'from_bus', 'to_bus', 'length_km', 'r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km',
                                 'g_us_per_km', 'max_i_ka', 'parallel', 'r0_ohm_per_km', 'x0_ohm_per_km',
                                 'c0_nf_per_km', 'g0_us_per_km', 'std_type'})
        if res['trafo'] is not None and first['trafo'] is not None:
            _copy_row_from(work, net, 'trafo', first['trafo'], res['trafo'],
                           skip={'hv_bus', 'lv_bus', 'sn_mva', 'vn_hv_kv', 'vn_lv_kv', 'vk_percent', 'vkr_percent',
                                 'pfe_kw', 'i0_percent', 'parallel', 'std_type'})
        done.append((g, res, label))
        detail_info.append({'collector': coll, 'lines': lines, 'trafos': trafos,
                            'unit_buses': [u['bus'] for u in g['units']]})
    if not done:
        why = '; '.join(f"{s['label']}: {s['why']}" for s in skipped) or 'no group'
        raise AggregationError(f'No part of the collector system could be aggregated ({why}).')

    comparison = _comparison(copy.deepcopy(net), detail_info, copy.deepcopy(work), [r for _g, r, _l in done], poc) \
        if compare else None
    rows = []
    for i, (g, res, label) in enumerate(done):
        vn = res['vn_mv_kv']
        zb100 = vn * vn / 100.0
        z = res['z_ohm']
        row = {
            'label': label, 'collector': _bus_label(net, g['collector']), 'units': res['units'],
            'p_mw': _r(res['p_mw'], 3), 'q_mvar': _r(res['q_mvar'], 3), 'sn_mva': _r(res['sn_mva'], 3),
            'branches': res['branches'], 'vn_kv': vn,
            'r_ohm': _r(z.real, 5), 'x_ohm': _r(z.imag, 5), 'b_us': _r(res['b_s'] * 1e6, 3),
            'r_pu_100': _r(z.real / zb100, 6), 'x_pu_100': _r(z.imag / zb100, 6), 'b_pu_100': _r(res['b_s'] * zb100, 6),
            'x_over_r': _r(z.imag / z.real, 3) if z.real > 0 else None,
            'trafo': {kk: _r(vv, 4) for kk, vv in res['trafo_eq'].items()} if res['trafo_eq'] else None,
            'notes': res['notes'],
            'names': {'mv_bus': f"{res['tag']}_mv", 'line': f"{res['tag']}_line", 'trafo': f"{res['tag']}_trafo",
                      'wtg': f"{res['tag']}_wtg"},
        }
        if comparison and comparison.get('ok') and i < len(comparison['groups']):
            row['comparison'] = comparison['groups'][i]
        rows.append(row)
    summary = {
        'mode': mode, 'groups': rows, 'skipped': skipped,
        'units_detailed': len(units), 'units_equivalent': len(rows) + sum(
            len(g['units']) for g in groups if not any(g is d[0] for d in done)),
        'comparison': {kk: vv for kk, vv in (comparison or {}).items() if kk != 'groups'} if comparison else None,
        'warnings': warnings,
    }
    return {'net': work, 'summary': summary, 'groups': done}


def _copy_row_from(dst, src, table, src_idx, dst_idx, skip):
    if src_idx is None or src_idx not in src[table].index:
        return
    for col in src[table].columns:
        if col in skip or col in _SKIP_COPY or col not in dst[table].columns:
            continue
        val = src[table].at[src_idx, col]
        try:
            dst[table].at[dst_idx, col] = val
        except (ValueError, TypeError):
            pass


def _scale_q_curve(dst, src, members, dst_idx, notes):
    """Reactive capability curve of the equivalent: the first turbine's curve times the rating ratio."""
    import pandas as pd
    cols = {'reactive_capability_curve', 'id_q_capability_characteristic', 'curve_style'}
    if not cols <= set(src.sgen.columns):
        return
    flags = [bool(src.sgen.at[m, 'reactive_capability_curve']) if pd.notna(src.sgen.at[m, 'reactive_capability_curve'])
             else False for m in members]
    if not any(flags):
        return
    for c in cols:
        if c not in dst.sgen.columns:
            dst.sgen[c] = np.nan if c == 'id_q_capability_characteristic' else None
    dst.sgen.at[dst_idx, 'reactive_capability_curve'] = False
    tbl = src['q_capability_curve_table'] if 'q_capability_curve_table' in src else None
    first = members[0]
    cid = src.sgen.at[first, 'id_q_capability_characteristic']
    if not all(flags) or tbl is None or not len(tbl) or pd.isna(cid):
        notes.append('Not every turbine has a reactive capability curve, so the equivalent has none.')
        return
    pts = tbl[tbl['id_q_capability_curve'] == cid]
    s_first = abs(_num(src.sgen.at[first, 'sn_mva'])) or abs(_num(src.sgen.at[first, 'p_mw']))
    s_all = sum(abs(_num(src.sgen.at[m, 'sn_mva'])) or abs(_num(src.sgen.at[m, 'p_mw'])) for m in members)
    if len(pts) < 2 or s_first <= 0:
        return
    k = s_all / s_first
    rows = pts.copy()
    dtbl = dst['q_capability_curve_table']
    new_id = int(max(dtbl['id_q_capability_curve'].max(), -1)) + 1
    rows['id_q_capability_curve'] = new_id
    for c in ('p_mw', 'q_min_mvar', 'q_max_mvar'):
        rows[c] = rows[c].astype(float) * k
    dst['q_capability_curve_table'] = pd.concat([dtbl, rows], ignore_index=True)
    dst.sgen.at[dst_idx, 'id_q_capability_characteristic'] = new_id
    dst.sgen.at[dst_idx, 'curve_style'] = src.sgen.at[first, 'curve_style']
    dst.sgen.at[dst_idx, 'reactive_capability_curve'] = True
    try:
        from pandapower.control.util.auxiliary import create_q_capability_characteristics_object
        with contextlib.redirect_stdout(io.StringIO()):
            create_q_capability_characteristics_object(dst)
    except Exception:  # noqa: BLE001 - the load flow does not need the curve
        dst.sgen.at[dst_idx, 'reactive_capability_curve'] = False
        notes.append('The reactive capability curve of the equivalent could not be built.')
    if len({round(abs(_num(src.sgen.at[m, 'sn_mva'])), 3) for m in members}) > 1:
        notes.append('The turbines have different ratings; the curve of the first one, scaled, is used.')


def _scale_sgen_limits(dst, src, members, dst_idx):
    """Capability limits and short-circuit current of the equivalent: the sum over the turbines."""
    for col in ('min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar', 'max_ik_ka'):
        if col not in src.sgen.columns:
            continue
        vals = [_num(src.sgen.at[m, col], None) for m in members]
        if vals and all(v is not None for v in vals):
            if col not in dst.sgen.columns:
                dst.sgen[col] = np.nan
            dst.sgen.at[dst_idx, col] = float(sum(vals))
