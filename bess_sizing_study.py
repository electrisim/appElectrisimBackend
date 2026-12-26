# -*- coding: utf-8 -*-
"""Battery Sizing for Busbar Requirements: the P and Q a battery must provide so that a target P and Q is met at the POC.

Signs, as in the BESS sizing notebook this study comes from; do not change them:
    POC      positive = delivered to the grid at the POC, negative = taken from the grid
    battery  as in pandapower's storage: negative P = discharging, positive P = charging

The battery is not limited to its rating, because the power it needs is what the study is asked for; the answer says
whether the rating is enough.
"""
import json
import math
from copy import deepcopy

import networkx as nx
import numpy as np
import pandapower.topology as top

# table: [(column of the busbar, columns of the results)]
_BRANCHES = {
    'line': [('from_bus', 'p_from_mw', 'q_from_mvar'), ('to_bus', 'p_to_mw', 'q_to_mvar')],
    'trafo': [('hv_bus', 'p_hv_mw', 'q_hv_mvar'), ('lv_bus', 'p_lv_mw', 'q_lv_mvar')],
    'trafo3w': [('hv_bus', 'p_hv_mw', 'q_hv_mvar'), ('mv_bus', 'p_mv_mw', 'q_mv_mvar'), ('lv_bus', 'p_lv_mw', 'q_lv_mvar')],
    'impedance': [('from_bus', 'p_from_mw', 'q_from_mvar'), ('to_bus', 'p_to_mw', 'q_to_mvar')],
}
_NOTHING = {key: None for key in ('bess_p_mw', 'bess_q_mvar', 'bess_s_mva', 'achieved_p_mw', 'achieved_q_mvar', 'error_p_mw', 'error_q_mvar')}


class _Stop(Exception):
    """A reason, in words for the user, why there is no answer."""


def _find(table, wanted, what):
    """Index of the element with this id (of the diagram), name or index."""
    for column in ('id', 'name'):
        if column in table.columns:
            hit = table.index[table[column].astype(str) == str(wanted)]
            if len(hit):
                return hit[0]
    if len(table) == 1:
        return table.index[0]
    if not len(table):
        raise _Stop(f'The network has no {what}.')
    raise _Stop(f'The selected {what} is not in the network. Open the dialog again and select it.')


def _name(net, table, index):
    name = str(net[table].at[index, 'name'])
    return (getattr(net, 'user_friendly_names', None) or {}).get(name, name)


class _Poc:
    """The power that goes through a busbar to the side of the grid."""

    def __init__(self, net, bus):
        graph = top.create_nxgraph(net, respect_switches=True)
        fused = nx.Graph()
        fused.add_node(bus)
        closed = net.switch[(net.switch.et == 'b') & net.switch.closed.astype(bool)]
        fused.add_edges_from(zip(closed.bus, closed.element))
        self.buses = set(nx.node_connected_component(fused, bus))
        grids = net.ext_grid[net.ext_grid.in_service.astype(bool)]
        self.here = grids.index[grids.bus.isin(self.buses)]
        rest = graph.copy()
        rest.remove_nodes_from(self.buses)
        self.grid_side = set()
        for grid in set(grids.bus) - self.buses:
            if grid in rest:
                self.grid_side |= set(nx.node_connected_component(rest, grid))
        self.ends = []
        for table, ends in _BRANCHES.items():
            if not len(net[table]):
                continue
            on = net[table]['in_service'].astype(bool)
            for column, p, q in ends:
                others = [c for c, _, _ in ends if c != column]
                away = np.logical_or.reduce([net[table][c].isin(self.grid_side) for c in others])
                index = net[table].index[net[table][column].isin(self.buses) & away & on]
                if len(index):
                    self.ends.append((table, index, p, q))
        if not len(self.here) and not self.ends:
            raise _Stop('The POC busbar is not connected to an External Grid, so no power is exchanged there.')

    def delivered(self, net):
        p = -float(net.res_ext_grid.p_mw[self.here].sum())
        q = -float(net.res_ext_grid.q_mvar[self.here].sum())
        for table, index, p_column, q_column in self.ends:
            results = net['res_' + table]
            p += float(np.nansum(results.loc[index, p_column]))
            q += float(np.nansum(results.loc[index, q_column]))
        return p, q


def _size(net, params):
    from pandapower_electrisim import electrisim_runpp
    target_p, target_q = float(params.get('targetP', 0.0)), float(params.get('targetQ', 0.0))
    tolerance = float(params.get('tolerance', 0.001))
    steps = min(max(int(params.get('maxIterations', 50)), 1), 1000)
    gain_p, gain_q = float(params.get('kpP', 0.5)), float(params.get('kpQ', 0.5))

    storage = _find(net.storage, params.get('storageId'), 'battery (Storage)')
    bus = _find(net.bus, params.get('pocBusbarId'), 'POC busbar')
    if not len(net.ext_grid):
        raise _Stop('The network has no External Grid. Connect one on the grid side of the POC.')
    net = deepcopy(net)
    net.storage.at[storage, 'in_service'] = True
    if 'scaling' in net.storage.columns:
        net.storage.at[storage, 'scaling'] = 1.0            # the answer is the power itself
    poc = _Poc(net, bus)
    if net.storage.at[storage, 'bus'] in poc.grid_side:
        raise _Stop(f'"{_name(net, "storage", storage)}" is on the grid side of the POC busbar "{_name(net, "bus", bus)}", so it does not change '
                    'the power there. Select a POC between the battery and the External Grid.')

    def solve(p, q):
        net.storage.at[storage, 'p_mw'], net.storage.at[storage, 'q_mvar'] = p, q
        try:
            electrisim_runpp(net, algorithm='nr', calculate_voltage_angles=True, init='auto', verbose=False)
        except Exception as error:
            raise _Stop(f'The load flow has no solution with the battery at P = {p:.3f} MW, Q = {q:.3f} Mvar. The network cannot carry the target, '
                        'or it has no solution without the battery either; run a Load Flow to see.') from error
        return poc.delivered(net)

    without = solve(0.0, 0.0)
    # First guess: the battery supplies the target and 5 % for losses; then a proportional controller
    p, q = -target_p * 1.05, -target_q * 1.05
    damping, converged = 0.5, False
    for step in range(1, steps + 1):
        reached = solve(p, q)
        missing = target_p - reached[0], target_q - reached[1]
        converged = abs(missing[0]) < tolerance and abs(missing[1]) < tolerance
        if converged or step == steps:
            break
        p -= gain_p * damping * missing[0]
        q -= gain_q * damping * missing[1]

    needed = math.hypot(p, q)
    rated = float(net.storage.at[storage, 'sn_mva']) if 'sn_mva' in net.storage.columns else math.nan
    rated = rated if math.isfinite(rated) and rated > 0 else None
    return {
        'bess_p_mw': float(p), 'bess_q_mvar': float(q), 'bess_s_mva': needed,
        'achieved_p_mw': reached[0], 'achieved_q_mvar': reached[1],
        'error_p_mw': reached[0] - target_p, 'error_q_mvar': reached[1] - target_q,
        'converged': bool(converged), 'iterations': step,
        'without_p_mw': without[0], 'without_q_mvar': without[1],
        'storage_name': _name(net, 'storage', storage), 'poc_name': _name(net, 'bus', bus),
        'rated_mva': rated, 'rating_enough': None if rated is None or not converged else bool(needed <= rated * 1.0001),
    }


def bess_sizing(net, params):
    """JSON text with the answer, or with 'error'."""
    try:
        return json.dumps(_size(net, params))
    except _Stop as reason:
        return json.dumps({**_NOTHING, 'error': str(reason), 'converged': False, 'iterations': 0})
    except Exception as error:
        import traceback
        print(traceback.format_exc())
        return json.dumps({**_NOTHING, 'error': f'BESS sizing calculation failed: {error}', 'converged': False, 'iterations': 0})
