"""Protection Coordination: earth-fault relays measure the residual current 3 I0.

The earth-fault relays (protection type "earth_fault", settings I_e_a / t_e) compared the
switch's phase current with their pickup, as if it were the residual current. That is wrong
wherever 3 I0 differs from the phase current:

* An earth-fault relay on the HV side of a Dyn transformer sees no zero-sequence current for a
  fault on the LV side (the delta winding keeps it in the LV network), yet it tripped on the
  phase current that the fault draws through the transformer.
* Where the network is earthed at several points each branch carries only its share of the
  fault's 3 I0, and a branch that carries zero-sequence current alone (a YNd earthing
  transformer) has a residual current three times its phase current.

The relays now get 3|I0| at their own switch from the sequence networks, in both fault location
modes. Overcurrent relays keep the phase current.

Run with ``python samples/test_protection_earth_fault_residual.py``.
"""
from __future__ import annotations

import contextlib
import copy
import gzip
import io
import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandapower as pp  # noqa: E402
import pandapower.shortcircuit as sc  # noqa: E402

import app  # noqa: E402
import pandapower_electrisim as pe  # noqa: E402

RATIO = 0.4 / 10.0  # Dyn transformer, LV / HV
T_E = 0.3  # earth-fault trip time of every earth-fault relay, s
HV_PICKUP_A = 40.0  # earth-fault pickup on the 10 kV side, below the phase current of an LV fault
TN_PICKUP_A = 1000.0  # earth-fault pickup of the earthing transformer, between its phase and residual current


def bus(key, name, vn_kv):
    return {"typ": f"Bus{key}", "name": f"mxCell_{name}", "id": name, "vn_kv": vn_kv, "userFriendlyName": name}


def line(key, name, bus_from, bus_to, length_km, r, x, c, r0, x0, c0, max_i_ka):
    return {"typ": f"Line{key}", "name": f"mxCell_{name}", "id": f"id_{name}", "userFriendlyName": name,
            "busFrom": f"mxCell_{bus_from}", "busTo": f"mxCell_{bus_to}", "length_km": length_km,
            "parallel": "1", "df": "1", "in_service": "true", "r_ohm_per_km": r, "x_ohm_per_km": x,
            "c_nf_per_km": c, "g_us_per_km": "0", "max_i_ka": max_i_ka, "type": "cs", "r0_ohm_per_km": r0,
            "x0_ohm_per_km": x0, "c0_nf_per_km": c0, "endtemp_degree": "250"}


def transformer(key, name, hv_bus, lv_bus, vector_group, shift_degree):
    return {"typ": f"Transformer{key}", "name": f"mxCell_{name}", "id": name, "userFriendlyName": name.upper(),
            "hv_bus": f"mxCell_{hv_bus}", "lv_bus": f"mxCell_{lv_bus}", "sn_mva": "0.63", "vn_hv_kv": "10",
            "vn_lv_kv": "0.4", "vkr_percent": "1.03", "vk_percent": "4", "pfe_kw": "1.0", "i0_percent": "0.2",
            "vector_group": vector_group, "vk0_percent": "4", "vkr0_percent": "1.03", "mag0_percent": "100",
            "si0_hv_partial": "0.9", "parallel": "1", "shift_degree": shift_degree, "tap_side": "hv",
            "tap_pos": "0", "tap_neutral": "0", "tap_max": "0", "tap_min": "0", "tap_step_percent": "0",
            "in_service": "true"}


def switch(key, name, at_bus, element, et, settings):
    s = {"typ": f"Switch{key}", "id": f"sw_{name}", "name": f"mxCell_sw_{name}", "userFriendlyName": name,
         "et": et, "type": "CB", "closed": "true", "z_ohm": "0", "in_ka": "0.63",
         "bus": f"mxCell_{at_bus}", "element": f"mxCell_{element}"}
    s.update(settings)
    return s


def earth_fault(key, name, at_bus, element, et, pickup_a):
    return switch(key, name, at_bus, element, et, {"protection_type": "earth_fault", "I_e_a": str(pickup_a),
                                                   "t_e": str(T_E)})


def payload(fault_type="1ph", case="min", mode="bus", fault_bus="end", sc_line_id="", earthing_trafo=False):
    """10 kV grid, 1 km cable, Dyn 10/0.4 kV transformer T1, 100 m LV feeder to a load.

    Relays: overcurrent F1 at the grid end of the 10 kV cable; earth-fault F1-E at its other end,
    T1-HV on the transformer's HV side and L1 at the start of the LV feeder. With
    ``earthing_trafo`` a YNd transformer TN on the 10 kV bus earths that bus a second time,
    with earth-fault relay TN on its HV side.
    """
    p = {
        "0": {"typ": "ProtectionCoordinationPandaPower", "user_email": "t@e.com", "fault_type": fault_type,
              "frequency": "50", "case": case, "fault_location_mode": mode, "fault_bus_id": fault_bus,
              "sc_line_id": sc_line_id, "sc_fraction": 0.5, "grading_mode": "manual",
              "curve_type": "standard_inverse", "t_diff": 0.3, "t_g": 0.5, "t_gg": 0.07, "tms": 1.0,
              "t_grade": 0.5, "overload_factor": 1.25, "ct_current_factor": 1.2, "safety_factor": 1.0},
        "1": {"typ": "External Grid0", "name": "mxCell_eg", "id": "eg", "bus": "mxCell_src", "vm_pu": "1",
              "va_degree": "0", "s_sc_max_mva": "250", "s_sc_min_mva": "200", "rx_max": "0.1",
              "rx_min": "0.1", "r0x0_max": "0.1", "x0x_max": "1", "r0x0_min": "0.1", "x0x_min": "1",
              "in_service": "true", "userFriendlyName": "Grid"},
        "2": bus(0, "src", "10"),
        "3": bus(1, "b1", "10"),
        "4": bus(2, "lv", "0.4"),
        "5": bus(3, "end", "0.4"),
        "6": transformer(0, "t1", "b1", "lv", "Dyn", "150"),
        "7": line(0, "feeder", "src", "b1", "1", "0.161", "0.117", "406", "0.64", "0.47", "406", "0.36"),
        "8": line(1, "lv1", "lv", "end", "0.1", "0.206", "0.08", "260", "0.83", "0.33", "260", "0.27"),
        "9": {"typ": "Load0", "name": "mxCell_ld", "id": "ld", "userFriendlyName": "Load", "bus": "mxCell_end",
              "p_mw": "0.1", "q_mvar": "0.02", "const_z_percent": "0", "const_i_percent": "0", "sn_mva": "0",
              "scaling": "1", "type": "wye", "in_service": "true"},
    }
    if earthing_trafo:
        p["10"] = bus(4, "aux", "0.4")
        p["11"] = transformer(1, "tn", "b1", "aux", "YNd", "330")
    p["20"] = switch(0, "F1", "src", "feeder", "l", {
        "protection_type": "ocr", "oc_relay_type": "DTOC", "pickup_mode": "manual", "I_g_a": "30",
        "I_gg_a": "5000", "t_g": "0.9", "t_gg": "0.1", "curve_type": "standard_inverse",
        "overload_factor": "1.25", "ct_current_factor": "1.2", "safety_factor": "1"})
    p["21"] = earth_fault(1, "F1-E", "b1", "feeder", "l", HV_PICKUP_A)
    p["22"] = earth_fault(2, "T1-HV", "b1", "t1", "t", HV_PICKUP_A)
    p["23"] = earth_fault(3, "L1", "lv", "lv1", "l", 200.0)
    if earthing_trafo:
        p["24"] = earth_fault(4, "TN", "b1", "tn", "t", TN_PICKUP_A)
    return p


def solve(p):
    # Sent as text: the test client's json= sorts the keys as strings ("10" before "7"), while
    # the browser sends them in numeric order, which decides the element indices.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = app.app.test_client().post("/", data=json.dumps(p), content_type="application/json")
    assert response.status_code == 200, response.data[:400]
    body = response.data
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    return json.loads(body)


def scenario(data):
    assert not data.get("error"), data.get("message")
    assert len(data["scenarios"]) == 1, data["scenarios"]
    sc_res = data["scenarios"][0]
    assert not sc_res.get("error"), sc_res.get("error")
    assert not sc_res.get("warning"), sc_res.get("warning")
    return sc_res


def trips(sc_res):
    return {t["user_friendly_name"]: t for t in sc_res["trip"]}


def residual_a(trip):
    """The residual current the earth-fault relay compared with its pickup, in A."""
    value = trip["evaluation"]["residual_current_a"]
    act = trip["activation_parameter_value"]
    assert act is not None and close(act * 1000.0, value), trip  # the activation value is the residual too
    return value


def close(a, b, rel=1e-6):
    return a is not None and b is not None and abs(a - b) <= rel * max(1.0, abs(b))


def main() -> None:
    # 1. LV single-phase fault, at the end of the LV feeder and along it: the HV side sees no
    #    residual current, the LV feeder relay sees 3 I0 = Ik1 (radial feed).
    for mode, fault_bus, sc_line_id in (("bus", "end", ""), ("line", "", "id_lv1")):
        for case in ("min", "max"):
            sc_res = scenario(solve(payload("1ph", case, mode, fault_bus, sc_line_id)))
            ik1_a = sc_res["short_circuit"]["ikss_ka"] * 1000.0
            t = trips(sc_res)
            hv_phase_a = ik1_a * RATIO / math.sqrt(3.0)  # two HV phases carry Ik1 * ratio / sqrt(3)
            for name in ("F1-E", "T1-HV"):
                assert close(t[name]["ikss_ka"] * 1000.0, hv_phase_a, 1e-4), (name, t[name], hv_phase_a)
                assert t[name]["ikss_ka"] * 1000.0 > HV_PICKUP_A, "the phase current alone would trip it"
                assert abs(residual_a(t[name])) < 1e-6, (name, t[name])
                assert not t[name]["tripped"] and t[name]["t_trip_s"] is None, (name, t[name])
            assert close(residual_a(t["L1"]), ik1_a), (t["L1"], ik1_a)
            assert t["L1"]["tripped"] and close(t["L1"]["t_trip_s"], T_E), t["L1"]
            # The overcurrent relay at the same feeder still reads the phase current and trips.
            assert close(t["F1"]["ikss_ka"] * 1000.0, hv_phase_a, 1e-4), (t["F1"], hv_phase_a)
            assert t["F1"]["tripped"] and close(t["F1"]["t_trip_s"], 0.9), t["F1"]
            print(f"1ph {mode} {case}: Ik1 = {ik1_a:.0f} A; HV earth-fault relays 0 A residual "
                  f"({hv_phase_a:.1f} A phase current), LV feeder relay {residual_a(t['L1']):.0f} A, trips")

    # 2. Two- and three-phase faults have no residual current: no earth-fault relay trips.
    for fault_type in ("2ph", "3ph"):
        t = trips(scenario(solve(payload(fault_type, "max"))))
        for name in ("F1-E", "T1-HV", "L1"):
            assert residual_a(t[name]) == 0.0 and not t[name]["tripped"], (fault_type, name, t[name])
        assert t["F1"]["tripped"], (fault_type, t["F1"])
    print("2ph, 3ph: no residual current, no earth-fault trip")

    # 3. A YNd earthing transformer on the 10 kV bus: for a fault on that bus it carries
    #    zero-sequence current only (3 I0 = 3 x its phase current), the cable only its share.
    for case in ("min", "max"):
        sc_res = scenario(solve(payload("1ph", case, "bus", "b1", earthing_trafo=True)))
        ik1_a = sc_res["short_circuit"]["ikss_ka"] * 1000.0
        t = trips(sc_res)
        tn_phase_a, tn_residual_a = t["TN"]["ikss_ka"] * 1000.0, residual_a(t["TN"])
        assert close(tn_residual_a, 3.0 * tn_phase_a), (t["TN"], tn_phase_a)
        assert tn_phase_a < TN_PICKUP_A < tn_residual_a and t["TN"]["tripped"], t["TN"]  # only 3 I0 reaches I_e
        cable_phase_a, cable_residual_a = t["F1-E"]["ikss_ka"] * 1000.0, residual_a(t["F1-E"])
        assert 0.0 < cable_residual_a < cable_phase_a and cable_residual_a < ik1_a, (t["F1-E"], ik1_a)
        # Both zero-sequence paths add up to the fault current (as phasors).
        assert tn_residual_a + cable_residual_a >= ik1_a >= tn_residual_a - cable_residual_a, (
            tn_residual_a, cable_residual_a, ik1_a)
        assert t["T1-HV"]["ikss_ka"] == 0.0 and residual_a(t["T1-HV"]) == 0.0, t["T1-HV"]
        print(f"1ph at the 10 kV bus {case}: Ik1 = {ik1_a:.0f} A; earthing transformer {tn_residual_a:.0f} A "
              f"residual ({tn_phase_a:.0f} A phase), cable {cable_residual_a:.0f} A ({cable_phase_a:.0f} A phase)")

    # 4. electrisim_branch_sc_results adds the residual columns only when asked (the Short
    #    Circuit study and its Python export are unchanged).
    net = pp.create_empty_network()
    hv, lv = pp.create_bus(net, vn_kv=10.0), pp.create_bus(net, vn_kv=0.4)
    pp.create_ext_grid(net, hv, s_sc_max_mva=250.0, rx_max=0.1, r0x0_max=0.1, x0x_max=1.0)
    pp.create_transformer_from_parameters(net, hv, lv, 0.63, 10.0, 0.4, 1.03, 4.0, 1.0, 0.2, shift_degree=150,
                                          vector_group="Dyn", vk0_percent=4.0, vkr0_percent=1.03,
                                          mag0_percent=100.0, mag0_rx=0.0, si0_hv_partial=0.9)
    end = pp.create_bus(net, vn_kv=0.4)
    pp.create_line_from_parameters(net, lv, end, 0.1, 0.206, 0.08, 260.0, 0.27, r0_ohm_per_km=0.83,
                                   x0_ohm_per_km=0.33, c0_nf_per_km=260.0, endtemp_degree=250.0)
    for residual in (False, True):
        work = copy.deepcopy(net)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sc.calc_sc(work, fault="1ph", case="max", bus=end, branch_results=True)
            assert pe.electrisim_branch_sc_results(work, fault="1ph", case="max", bus=end, residual=residual)
        columns = [c for table in (work.res_line_sc, work.res_trafo_sc) for c in table.columns
                   if c.startswith("residual_")]
        if not residual:
            assert not columns, columns
            continue
        assert sorted(columns) == ["residual_from_ka", "residual_hv_ka", "residual_lv_ka", "residual_to_ka"]
        ik1 = work.res_bus_sc.at[end, "ikss_ka"]
        assert work.res_trafo_sc.at[0, "residual_hv_ka"] == 0.0
        assert close(work.res_trafo_sc.at[0, "residual_lv_ka"], ik1)
        assert close(work.res_line_sc.at[0, "residual_from_ka"], ik1)
        assert close(work.res_line_sc.at[0, "residual_to_ka"], ik1)
    print("residual columns only with residual=True; Dyn HV side 0, LV side and feeder Ik1")

    # 5. A YNynd three-winding transformer, fault at its MV terminal: no residual current at the
    #    delta winding's terminals, 3 I0 = Ik1 in the MV winding (the only earth on the MV side),
    #    and on the HV side less residual than phase current (the delta takes part of I0).
    net = pp.create_empty_network()
    hv, mv, lv = (pp.create_bus(net, vn_kv=v) for v in (110.0, 20.0, 10.0))
    pp.create_ext_grid(net, hv, s_sc_max_mva=5000.0, rx_max=0.1, r0x0_max=0.1, x0x_max=1.0,
                       s_sc_min_mva=4000.0, rx_min=0.1, r0x0_min=0.1, x0x_min=1.0)
    pp.create_transformer3w_from_parameters(
        net, hv, mv, lv, vn_hv_kv=110.0, vn_mv_kv=20.0, vn_lv_kv=10.0, sn_hv_mva=40.0, sn_mv_mva=40.0,
        sn_lv_mva=10.0, vk_hv_percent=10.0, vk_mv_percent=10.0, vk_lv_percent=10.0, vkr_hv_percent=0.3,
        vkr_mv_percent=0.3, vkr_lv_percent=0.3, pfe_kw=30.0, i0_percent=0.1, shift_mv_degree=0.0,
        shift_lv_degree=150.0, vector_group="YNynd", vk0_hv_percent=10.0, vk0_mv_percent=10.0,
        vk0_lv_percent=10.0, vkr0_hv_percent=0.3, vkr0_mv_percent=0.3, vkr0_lv_percent=0.3)
    for case in ("max", "min"):  # min: each winding at its largest for a fault at the terminals
        work = copy.deepcopy(net)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sc.calc_sc(work, fault="1ph", case=case, bus=mv, branch_results=True)
            assert pe.electrisim_branch_sc_results(work, fault="1ph", case=case, bus=mv, residual=True)
        row, ik1 = work.res_trafo3w_sc.loc[0], work.res_bus_sc.at[mv, "ikss_ka"]
        assert row["residual_lv_ka"] == 0.0 and close(row["residual_mv_ka"], ik1), (case, row, ik1)
        assert 0.0 < row["residual_hv_ka"] < row["ikss_hv_ka"], (case, row)
    print("three-winding YNynd: delta terminals 0, MV winding Ik1, HV side below its phase current")
    print("ok")


if __name__ == "__main__":
    main()
