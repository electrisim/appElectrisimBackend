# -*- coding: utf-8 -*-
"""What pandapower leaves out for SVC, TCSC and DC grids: missing values, firing-angle limits, a missing voltage reference."""
import math

DEFAULT_ANGLES = (90.0, 180.0)


def _label(net, table, index):
    name = str(getattr(net, table).at[index, 'name'])
    return (getattr(net, 'user_friendly_names', None) or {}).get(name) or name


def _warn(net, text):
    if not getattr(net, 'warnings', None):
        net.warnings = []
    if text not in net.warnings:
        net.warnings.append(text)


def _number(value, default):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _rows(net, table):
    devices = getattr(net, table, None)
    return [] if devices is None or not len(devices) else [i for i in devices.index if bool(devices.at[i, 'in_service'])]


def check_and_prepare(net):
    """Refuse values that no load flow can work with, by name, instead of "divide by zero"; start the angles sensibly."""
    problems = []

    def need(table, i, kind, column, label):
        if not _number(getattr(net, table).at[i, column], 0.0) > 0:
            problems.append(f"{kind} '{_label(net, table, i)}': {label} is 0")

    for table, kind in (('svc', 'SVC'), ('tcsc', 'TCSC')):
        for i in _rows(net, table):
            devices = getattr(net, table)
            # the capacitor counts negative; entered as a positive number it can only mean the same
            devices.at[i, 'x_cvar_ohm'] = -abs(_number(devices.at[i, 'x_cvar_ohm'], 0.0))
            need(table, i, kind, 'x_l_ohm', 'the reactance of the reactor (x_l_ohm)')
            if devices.at[i, 'x_cvar_ohm'] == 0:
                problems.append(f"{kind} '{_label(net, table, i)}': the reactance of the capacitor (x_cvar_ohm, negative) is 0")
            if table == 'svc' and bool(devices.at[i, 'controllable']):
                need(table, i, kind, 'set_vm_pu', 'the voltage set point (set_vm_pu, usually 1)')
            low = _number(devices.at[i, 'min_angle_degree'], DEFAULT_ANGLES[0])
            high = _number(devices.at[i, 'max_angle_degree'], DEFAULT_ANGLES[1])
            if low >= high:
                low, high = DEFAULT_ANGLES
                devices.at[i, 'min_angle_degree'], devices.at[i, 'max_angle_degree'] = low, high
            if bool(devices.at[i, 'controllable']) and not low <= _number(devices.at[i, 'thyristor_firing_angle_degree'], 0.0) <= high:
                devices.at[i, 'thyristor_firing_angle_degree'] = min(max(140.0, low), high)      # only where the iteration starts
    for i in _rows(net, 'dcline'):
        need('dcline', i, 'DC Line', 'vm_from_pu', 'the voltage at its start (vm_from_pu, usually 1)')
        need('dcline', i, 'DC Line', 'vm_to_pu', 'the voltage at its end (vm_to_pu, usually 1)')
    for i in _rows(net, 'xward'):
        need('xward', i, 'Extended Ward', 'vm_pu', 'the voltage of its source (vm_pu, usually 1)')
    if problems:
        raise ValueError('; '.join(problems) + '. Open the element and enter the value.')


def hold_firing_angle_limits(net, rerun, rounds=4):
    """Hold SVCs and TCSCs whose solved firing angle lies outside its limits at the limit, and solve again.

    pandapower treats min_angle_degree and max_angle_degree as placeholders: an SVC then supplies more reactive power
    than its capacitor can. The susceptance falls steadily with the angle, so the nearest limit is the right one.
    ``net`` keeps the data of the diagram; only the results are those at the limit.
    """
    held = {}
    for _ in range(rounds):
        moved = False
        for table in ('svc', 'tcsc'):
            devices, results = getattr(net, table, None), getattr(net, f'res_{table}', None)
            if devices is None or results is None or not len(devices) or not len(results):
                continue
            for i in devices.index:
                if (table, i) in held or not bool(devices.at[i, 'in_service']) or not bool(devices.at[i, 'controllable']):
                    continue
                angle = _number(results.at[i, 'thyristor_firing_angle_degree'], None)
                low = _number(devices.at[i, 'min_angle_degree'], DEFAULT_ANGLES[0])
                high = _number(devices.at[i, 'max_angle_degree'], DEFAULT_ANGLES[1])
                if angle is None or low > high or low - 0.01 <= angle <= high + 0.01:
                    continue
                limit = low if angle < low else high
                held[(table, i)] = (limit, devices.at[i, 'thyristor_firing_angle_degree'])
                devices.at[i, 'thyristor_firing_angle_degree'] = limit
                devices.at[i, 'controllable'] = False
                moved = True
        if not moved:
            break
        rerun()
    for (table, i), (limit, entered) in held.items():
        devices = getattr(net, table)
        devices.at[i, 'controllable'] = True
        devices.at[i, 'thyristor_firing_angle_degree'] = entered
        name, res = _label(net, table, i), getattr(net, f'res_{table}')
        if table == 'svc':
            q = float(res.at[i, 'q_mvar'])
            _warn(net, f"SVC '{name}' is at its limit (firing angle {limit:g}°): it {'supplies' if q < 0 else 'absorbs'} "
                       f"{abs(q):.2f} Mvar, and its busbar is at {float(res.at[i, 'vm_pu']):.4f} pu instead of the "
                       f"setpoint of {float(devices.at[i, 'set_vm_pu']):g} pu.")
        else:
            _warn(net, f"TCSC '{name}' is at its limit (firing angle {limit:g}°): its power at the second busbar is "
                       f"{float(res.at[i, 'p_to_mw']):.2f} MW instead of the setpoint of "
                       f"{float(devices.at[i, 'set_p_to_mw']):g} MW.")
    return list(held)


def warn_dc_without_voltage(net):
    """Name DC busbars that no converter and no source keeps at a voltage: pandapower returns 0 MW there without a word."""
    buses = getattr(net, 'bus_dc', None)
    if buses is None or not len(buses):
        return []
    group = {int(b): int(b) for b in buses.index if bool(buses.at[b, 'in_service'])}

    def root(b):
        while group[b] != b:
            b = group[b]
        return b

    lines = getattr(net, 'line_dc', None)
    if lines is not None:
        for _, line in lines.iterrows():
            a, b = int(line['from_bus_dc']), int(line['to_bus_dc'])
            if bool(line['in_service']) and a in group and b in group:
                group[root(a)] = root(b)
    held = set()
    for table, columns in (('vsc', ('bus_dc',)), ('b2b_vsc', ('bus_dc_plus', 'bus_dc_minus')), ('source_dc', ('bus_dc',))):
        devices = getattr(net, table, None)
        if devices is None:
            continue
        for _, device in devices.iterrows():
            if bool(device['in_service']) and (table == 'source_dc' or device['control_mode_dc'] == 'vm_pu'):
                held |= {root(int(device[c])) for c in columns if int(device[c]) in group}
    names = [_label(net, 'bus_dc', b) for b in group if root(b) not in held]
    if names:
        _warn(net, f"DC busbar {', '.join(names)} has no voltage, so no power flows on this DC side: nothing keeps it at a "
                   "voltage. Set 'DC Control Mode' of one VSC to vm_pu (with the voltage as its value), or connect a Source DC.")
    return names


def converter_hint(net, unsupplied):
    """Hint for the message about busbars without a source: a converter there can form the voltage itself."""
    vscs = getattr(net, 'vsc', None)
    if vscs is None or not len(vscs):
        return ''
    unsupplied = {int(b) for b in unsupplied}
    names = [_label(net, 'vsc', i) for i in vscs.index if bool(vscs.at[i, 'in_service']) and int(vscs.at[i, 'bus']) in unsupplied]
    if not names:
        return ''
    return (f" Only VSC {', '.join(repr(n) for n in names)} links this part to a source: set its AC Control Mode to 'slack' and it forms "
            "the voltage there (grid-forming converter).")


def devices_text(net):
    """"the STATCOM (SSC)", "the SVC and VSC": what a message about the load flow is about."""
    present = [label for table, label in (('ssc', 'STATCOM (SSC)'), ('svc', 'SVC'), ('tcsc', 'TCSC'), ('vsc', 'VSC')) if _rows(net, table)]
    return 'the ' + (' and '.join(present) or 'FACTS devices')


def source_power(net):
    """Power each Source DC feeds in [MW]. pandapower leaves out the loads at the busbar of the source and reports
    -5 MW for one that supplies 15 of the 20 MW there. Several sources at a busbar share these loads."""
    results, loads = net.res_source_dc['p_dc_mw'], getattr(net, 'load_dc', None)
    at_bus = {}
    if loads is not None and len(loads):
        for i, bus in loads['bus_dc'].items():
            at_bus[int(bus)] = at_bus.get(int(bus), 0.0) + _number(net.res_load_dc.at[i, 'p_dc_mw'], 0.0)
    active = net.source_dc[net.source_dc['in_service'].astype(bool)]
    sharing = active['bus_dc'].value_counts()
    return {i: None if results.at[i] != results.at[i] else float(results.at[i]) + (
        at_bus.get(int(net.source_dc.at[i, 'bus_dc']), 0.0) / sharing[net.source_dc.at[i, 'bus_dc']] if i in active.index else 0.0)
        for i in net.source_dc.index if i in results.index}


def create_back_to_back(net, pp, element, from_bus, to_bus, values, in_service):
    """A B2B VSC between two AC busbars: one converter holds the voltage of a DC link of its own, the other follows the
    dialog. ``control_value_dc`` is the power from ``from_bus`` to ``to_bus`` [MW]; with AC control "slack" it follows from
    the network at ``to_bus``."""
    name, label = element['name'], element.get('userFriendlyName') or element['name']
    if not getattr(net, '_electrisim_back_to_back', None):
        net._electrisim_back_to_back = {}
    if not in_service:          # pandapower fails on a DC side of which nothing is in service
        net._electrisim_back_to_back[name] = {'id': element.get('id', ''), 'buses': (from_bus, to_bus)}
        return
    link = pp.create_bus_dc(net, vn_kv=float(max(net.bus.at[from_bus, 'vn_kv'], net.bus.at[to_bus, 'vn_kv'])), name=f'{name}_dc_link')
    names = getattr(net, 'user_friendly_names', None) or {}
    names.update({f'{name}_dc_link': f'{label} (DC link)', f'{name}_from': label, f'{name}_to': label})
    net.user_friendly_names = names
    common = {'r_ohm': values['r_ohm'], 'x_ohm': values['x_ohm'], 'r_dc_ohm': values['r_dc_ohm']}
    first = pp.create_vsc(net, from_bus, link, name=f'{name}_from', control_mode_ac='q_mvar', control_value_ac=0.0,
                          control_mode_dc='vm_pu', control_value_dc=1.0, **common)
    power = values['control_value_dc'] if values['control_mode_dc'] == 'p_mw' else 0.0
    second = pp.create_vsc(net, to_bus, link, name=f'{name}_to', control_mode_ac=values['control_mode_ac'],
                           control_value_ac=values['control_value_ac'], control_mode_dc='p_mw', control_value_dc=power, **common)
    if values['control_mode_dc'] != 'p_mw' and values['control_mode_ac'] != 'slack':
        _warn(net, f"B2B VSC '{label}' joins two AC busbars and its DC control is not p_mw: no power is set, so it transfers 0 MW.")
    net._electrisim_back_to_back[name] = {'id': element.get('id', ''), 'from': int(first), 'to': int(second), 'link': int(link)}


def back_to_back_results(net):
    """One row per B2B VSC between AC busbars, and the converters and DC links that belong to them (not reported apart)."""
    rows, converters, links = [], set(), set()
    for name, parts in (getattr(net, '_electrisim_back_to_back', None) or {}).items():
        if 'link' not in parts:
            rows.append({'name': name, 'id': parts['id'], **dict.fromkeys(('p_from_mw', 'q_from_mvar', 'p_to_mw', 'q_to_mvar', 'pl_mw'), 0.0)})
            continue
        converters |= {parts['from'], parts['to']}
        links.add(parts['link'])
        a, b = net.res_vsc.loc[parts['from']], net.res_vsc.loc[parts['to']]
        volt = {side: net.res_bus.loc[int(net.vsc.at[parts[side], 'bus'])] for side in ('from', 'to')}
        rows.append({'name': name, 'id': parts['id'], 'p_from_mw': float(a['p_mw']), 'q_from_mvar': float(a['q_mvar']),
                     'p_to_mw': float(b['p_mw']), 'q_to_mvar': float(b['q_mvar']), 'pl_mw': float(a['p_mw'] + b['p_mw']),
                     'vm_from_pu': float(volt['from']['vm_pu']), 'va_from_degree': float(volt['from']['va_degree']),
                     'vm_to_pu': float(volt['to']['vm_pu']), 'va_to_degree': float(volt['to']['va_degree'])})
    return rows, converters, links


def set_aside_switched_off_converters(net):
    """Take converters out of service off the network: with none in service pandapower stops with "max() arg is an empty
    sequence". Returns nothing; ``switched_off_converters`` lists them for the results."""
    vscs = getattr(net, 'vsc', None)
    if vscs is None or not len(vscs):
        return
    off = [i for i in vscs.index if not bool(vscs.at[i, 'in_service'])]
    net._electrisim_vsc_off = [{'name': vscs.at[i, 'name'], 'id': vscs.at[i, 'id'] if 'id' in vscs.columns else '', 'p_mw': 0.0, 'q_mvar': 0.0,
                                'vm_pu': None, 'p_dc_mw': 0.0, 'vm_dc_pu': None} for i in off]
    vscs.drop(index=off, inplace=True)


def switched_off_converters(net):
    return list(getattr(net, '_electrisim_vsc_off', None) or [])


def warn_converters_without_fault_current(net):
    """The short circuit of pandapower knows neither converters nor DC lines: say so, by name."""
    known = getattr(net, 'user_friendly_names', None) or {}
    names = []
    for table in ('vsc', 'dcline'):
        names += [_label(net, table, i) for i in _rows(net, table)]
    for name in dict.fromkeys(getattr(net, '_electrisim_back_to_back', None) or {}):
        names.append(known.get(name) or name)
    names = list(dict.fromkeys(names))
    if names:
        _warn(net, f"No short-circuit current from {', '.join(names)}: converters and DC lines are left out of the calculation. "
                   "A converter with voltage control adds about its rated current.")


def leave_out_converter_grids(net):
    """Short circuit: a network that only a converter feeds (an offshore grid behind an HVDC link, control mode 'slack') has no source
    pandapower knows. It is taken out of the network with a warning; the rest is calculated."""
    vscs = getattr(net, 'vsc', None)
    if vscs is None or not len(vscs) or 'control_mode_ac' not in vscs.columns:
        return []
    forming = [i for i in vscs.index if bool(vscs.at[i, 'in_service']) and str(vscs.at[i, 'control_mode_ac']) == 'slack']
    if not forming:
        return []
    import pandapower.topology as top
    graph, buses = top.create_nxgraph(net), set()
    sources = set(net.ext_grid.bus[net.ext_grid.in_service.astype(bool)]) | (set(net.gen.bus[net.gen.in_service.astype(bool)]) if len(net.gen) else set())
    for i in forming:
        bus = vscs.at[i, 'bus']
        part = set(top.connected_component(graph, bus)) if bus in graph else set()
        if not part & sources:
            buses |= part
    if not buses:
        return []
    names = list(dict.fromkeys(_label(net, 'vsc', i) for i in forming))
    _warn(net, f"The network that {', '.join(names)} feeds ({len(buses)} busbars) is left out of the short circuit: a converter that forms the grid has no "
               "IEC 60909 model here. Its fault currents are about the rated current of the converters.")
    from pandapower.toolbox import drop_buses
    drop_buses(net, buses)
    return sorted(buses)


def opf_obstacle(net):
    """Text when the OPF cannot be calculated because pandapower has no model of an element there, '' otherwise. It
    crashed on converters and left the others out without a word, a network behind a TCSC included."""
    def names(*tables):
        return ', '.join(dict.fromkeys(f"'{_label(net, t, i)}'" for t in tables for i in _rows(net, t)))

    series = names('vsc', 'tcsc')
    if series:
        return (f"The optimal power flow has no model of converters (VSC, B2B VSC) and TCSCs: {series}. Switch them off for this study. "
                "An HVDC link can be drawn as a DC Line, whose power is optimised; a TCSC at a fixed angle as an Impedance.")
    shunt = names('svc', 'ssc')
    if shunt:
        _warn(net, f"The optimal power flow has no model of SVC and STATCOM: {shunt} supplies no reactive power in this result.")
    return ''
