# -*- coding: utf-8 -*-
"""Busbars switched off in the diagram ("In Service" of the busbar dialog).

pandapower knows ``bus.in_service``, OpenDSS and ANDES do not, and pandapower on its own leaves a line to such a busbar
energised from its other end. Therefore everything connected to the busbar goes out of service here, before any study
looks at the network: loads and generators, but also lines and transformers, whose breakers at this busbar are open
as well.
"""
import re

_NOT_A_COMPONENT = re.compile(r'Parameters|Controller|RegControl|CapControl')


def _is_off(value):
    return value is False or str(value).strip().lower() in ('false', '0', 'no')


def _busbars(value):
    """Busbar names in a field: a name, or a list of names."""
    return value if isinstance(value, list) else [value]


def switch_off_with_busbars(network):
    """Take out of service, in place, what is connected to a busbar that is out of service. Returns their number."""
    if not isinstance(network, dict):
        return 0
    elements = [e for e in network.values() if isinstance(e, dict)]
    # the controlled operating point of the harmonic analysis brings a network of its own
    changed = sum(switch_off_with_busbars(e['operatingPointNetwork']) for e in elements if 'operatingPointNetwork' in e)
    off = {str(e['name']) for e in elements
           if re.fullmatch(r'(DC )?Bus\d*', str(e.get('typ', ''))) and e.get('name') and _is_off(e.get('in_service', True))}
    if not off:
        return changed
    for e in elements:
        typ = str(e.get('typ', ''))
        if _NOT_A_COMPONENT.search(typ) or re.fullmatch(r'(DC )?Bus\d*', typ):
            continue
        is_switch = typ.startswith('Switch')
        ends = [v for k, v in e.items() if 'bus' in k.lower() or (is_switch and k == 'element')]
        if any(str(name) in off for value in ends for name in _busbars(value) if name is not None):
            e['closed' if is_switch else 'in_service'] = False
            changed += 1
    return changed
