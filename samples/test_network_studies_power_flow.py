"""Network studies of the power flow group: sensitivities, N-2, transfer capacity, Q-V curves, state
estimation, three-phase load flow. Compared with direct load flows and closed formulas.

Run with ``python samples/test_network_studies_power_flow.py``.
"""
from __future__ import annotations

import copy
import math

from network_study_helpers import grid, line, ok, rows, run_all, study

import numpy as np
import pandapower as pp
import pandapower.networks as nw


def test_sensitivity_matches_a_direct_change():
    net = nw.case14()
    result = ok(study('sensitivity', net, mode='bus', bus_ids=['bus13']))
    row = next(r for r in rows(result, 'Voltage change') if r['bus'] == 'bus9')
    pp.runpp(net)
    before = net.res_bus.vm_pu.at[9]
    pp.create_sgen(net, 13, 0.0, q_mvar=0.5)
    pp.runpp(net)
    assert abs(100 * (net.res_bus.vm_pu.at[9] - before) / 0.5 - row['dvdq']) < 0.02 * abs(row['dvdq'])


def test_lodf_matches_a_dc_load_flow():
    net = nw.case39()
    result = ok(study('sensitivity', net, mode='outage', line_id='line2'))
    table = rows(result, 'Line outage')
    pp.rundcpp(net)
    before, lost = net.res_line.p_from_mw.copy(), net.res_line.p_from_mw.at[2]
    net.line.at[2, 'in_service'] = False
    pp.rundcpp(net)
    checked = 0
    for r in table:
        if r['element'].startswith('line'):
            i = int(r['element'][4:])
            assert abs((net.res_line.p_from_mw.at[i] - before.at[i]) / lost - r['lodf']) < 1e-3, r
            checked += 1
    assert checked > 20


def test_n2_finds_the_double_circuit_and_skips_radial_parts():
    net = pp.create_empty_network()
    b = [pp.create_bus(net, 110) for _ in range(3)]
    grid(net, b[0])
    line(net, b[0], b[1], 20), line(net, b[0], b[1], 20)      # double circuit
    line(net, b[1], b[2], 20)                                  # radial: cuts off bus 2 on its own
    pp.create_load(net, b[1], 10), pp.create_load(net, b[2], 5)
    result = ok(study('n2_contingency', net))
    table = rows(result, 'Pairs')
    assert [r['pair'] for r in table] == ['line0 + line1'] and abs(table[0]['lost_mw'] - 15) < 1e-6, table
    assert any('line2' in n for n in result['notes'])


def test_n2_screens_generators_and_three_winding_transformers():
    """The linear estimate of a lost generator and a lost three-winding transformer against a DC load flow."""
    from network_studies.common import Context
    from network_studies.dcmodel import DcModel
    net = nw.example_multivoltage()
    net.load[['const_z_p_percent', 'const_i_p_percent']] = 0.0
    model = DcModel(Context(net, {}, {}))
    pp.rundcpp(net)
    before = net.res_line.p_from_mw.copy()
    g, t3 = net.gen.index[0], net.trafo3w.index[0]
    cases = {'gen': ((), ((model.bus_pos(net.gen.bus.at[g]), net.gen.p_mw.at[g]),)), 'trafo3w': ((model.row('trafo3w', t3), model.row('trafo3w', t3, 1)), ())}
    for table, index in (('gen', g), ('trafo3w', t3)):
        net[table].at[index, 'in_service'] = False
        pp.rundcpp(net)
        net[table].at[index, 'in_service'] = True
        flows = model.flows_after(*cases[table])
        if flows is None:       # the transformer is the only way to a part of the network
            assert table == 'trafo3w' and net.res_bus.vm_pu.isna().sum() > 0
            continue
        for i in net.line.index:
            k = model.row('line', i)
            if k is not None and not np.isnan(net.res_line.p_from_mw.at[i]):
                assert abs((flows[k] - model.flow[k]) - (net.res_line.p_from_mw.at[i] - before.at[i])) < 0.02 * net.gen.p_mw.at[g], (table, i)
    result = ok(study('n2_contingency', nw.case39(), element_type='generator', max_ac=20))
    assert all('gen' in r['pair'] for r in rows(result, 'Pairs')), rows(result, 'Pairs')[:3]
    free = ok(study('n2_contingency', nw.case9(), voltage_limits='false', thermal_limits='false'))
    assert not any('overload' in r['outcome'] or 'voltage' in r['outcome'] for r in rows(free, 'Pairs'))


def test_transfer_capacity_of_two_lines():
    """Two equal lossless lines: N-1 the remaining line carries sqrt(3) U I at unity power factor (nearly)."""
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110), pp.create_bus(net, 110)
    grid(net, a)
    for _ in range(2):
        line(net, a, b, 5, r_ohm_per_km=1e-6, max_i_ka=0.5)
    pp.create_load(net, b, 1.0)
    result = ok(study('transfer_capacity', net, source_ids='bus0', sink_ids='bus1', min_vm_pu=0.8))
    capacity = math.sqrt(3) * 110 * 0.5
    tiles = [float(t['value'].split()[0]) for t in result['tiles']]
    assert abs(tiles[0] + 1.0 - capacity) < 0.01 * capacity, (tiles, capacity)
    assert abs(tiles[1] + 1.0 - 2 * capacity) < 0.01 * 2 * capacity, (tiles, capacity)


def test_qv_margin_of_two_buses():
    """Lossless line, no load: Q drawn at V is V E / X - V^2 / X, largest at V = E/2 with E^2 / 4X."""
    net = pp.create_empty_network()
    a, b = pp.create_bus(net, 110), pp.create_bus(net, 110)
    grid(net, a)
    line(net, a, b, 100, r_ohm_per_km=1e-7)
    result = ok(study('qv_curves', net, bus_ids=['bus1'], v_low=0.3))
    row = rows(result, 'Reactive margin')[0]
    assert abs(row['margin'] - 110 ** 2 / (4 * 40)) < 0.05, row
    assert abs(row['v_crit'] - 0.5) < 0.011, row
    # the eigenvalue of the only mode is dQ/dV at V = 1: E^2 / X (2V - E)
    assert abs(rows(result, 'Weakest')[0]['eigenvalue'] - 110 ** 2 / 40) < 0.5


def test_state_estimation_finds_the_wrong_meter():
    for net in (nw.case14(), nw.case9()):
        result = ok(study('state_estimation', net))
        left_out = [r for r in rows(result, 'Measurements') if r['state'] == 'left out']
        assert result['verdict']['tone'] == 'good', result['verdict']
        assert len(left_out) == 1 and left_out[0]['value'] * left_out[0]['estimate'] < 0, left_out
        pp.runpp(net)
        for r in rows(result, 'Estimated state'):
            assert abs(r['vm'] - net.res_bus.vm_pu.at[int(r['bus'][3:])]) < 0.006


def test_state_estimation_from_typed_values():
    net = nw.case9()
    pp.runpp(net)
    lines = ['quantity; element; side; value; sd', f'V; bus0; ; {net.res_bus.vm_pu.at[0]}; 0.002']
    for i in net.line.index:
        lines += [f'P; line{i}; from; {net.res_line.p_from_mw.at[i]}; 0.5', f'Q; line{i}; from; {net.res_line.q_from_mvar.at[i]}; 0.5']
    result = ok(study('state_estimation', net, source='text', measurements='\n'.join(lines)))
    for r in rows(result, 'Estimated state'):
        assert abs(r['vm'] - net.res_bus.vm_pu.at[int(r['bus'][3:])]) < 1e-4
    few = study('state_estimation', net, source='text', measurements='V; bus0; ; 1.0')
    assert 'not enough measurements' in few['error']
    assert 'no element called' in study('state_estimation', net, source='text', measurements='P; nothing; from; 1')['error']


def test_three_phase_load_flow():
    net = nw.create_cigre_network_lv()
    balanced = ok(study('unbalanced_load_flow', net))
    pp.runpp(net)
    for r in rows(balanced, 'Buses'):
        i = int(r['bus'][3:])
        assert abs(r['va'] - net.res_bus.vm_pu.at[i]) < 2e-3 and r['vuf'] < 1e-3, (r, net.res_bus.vm_pu.at[i])
    net = copy.deepcopy(net)
    pp.create_asymmetric_load(net, 18, p_a_mw=0.02, p_b_mw=0, p_c_mw=0)
    uneven = ok(study('unbalanced_load_flow', net))
    row = next(r for r in rows(uneven, 'Buses') if r['bus'] == 'bus18')
    assert row['va'] < min(row['vb'], row['vc']) and row['vuf'] > 0.1, row


def test_three_phase_load_flow_counts_every_generator_and_load():
    """Voltage-controlled generators, loads without a type and a static generator of type PV."""
    net = nw.case9()
    pp.create_sgen(net, 4, 30, 5, type='PV')
    result = ok(study('unbalanced_load_flow', net))
    pp.runpp(net)
    for r in rows(result, 'Buses'):
        assert abs(r['va'] - net.res_bus.vm_pu.at[int(r['bus'][3:])]) < 5e-3, (r, net.res_bus.vm_pu.at[int(r['bus'][3:])])


if __name__ == '__main__':
    run_all(dict(globals()))
