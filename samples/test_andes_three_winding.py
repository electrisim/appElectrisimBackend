# -*- coding: utf-8 -*-
"""Three-winding transformers in the ANDES studies: the operating point equals the load flow of pandapower for
every kind of tap changer, the transient and eigenvalue studies run, the internal star bus stays out of the
results, and a network without a source is explained instead of ending in "Array must not contain infs or NaNs"."""
import contextlib
import io
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import pandapower as pp

import andes_electrisim as ae
import pandapower_electrisim as pp_el


def network(study=None, **trafo):
    """220 kV grid, 160/160/50 MVA transformer to 110 kV (load and generator) and 20 kV (load), as the editor sends it."""
    t3 = {
        "typ": "Three Winding Transformer0", "name": "t3", "id": "t3", "userFriendlyName": "T3",
        "hv_bus": "b220", "mv_bus": "b110", "lv_bus": "b20", "sn_hv_mva": "160", "sn_mv_mva": "160", "sn_lv_mva": "50",
        "vn_hv_kv": "230", "vn_mv_kv": "115", "vn_lv_kv": "21", "vk_hv_percent": "12", "vk_mv_percent": "7",
        "vk_lv_percent": "21", "vkr_hv_percent": "0.3", "vkr_mv_percent": "0.25", "vkr_lv_percent": "0.4",
        "pfe_kw": "80", "i0_percent": "0.1", "vector_group": "YNyn0d5", "shift_mv_degree": "0", "shift_lv_degree": "0",
        "vk0_hv_percent": "0", "vk0_mv_percent": "0", "vk0_lv_percent": "0", "vkr0_hv_percent": "0",
        "vkr0_mv_percent": "0", "vkr0_lv_percent": "0",
        "tap_side": "hv", "tap_neutral": "0", "tap_min": "-9", "tap_max": "9", "tap_pos": "0",
        "tap_step_percent": "1.25", "tap_step_degree": "0", "tap_at_star_point": "false",
        "tap_changer_type": "Ratio", "in_service": "true"}
    t3.update({k: str(v) for k, v in trafo.items()})
    generator = {
        "typ": "Generator0", "name": "g1", "id": "g1", "userFriendlyName": "G1", "bus": "b110", "p_mw": "40", "vm_pu": "1.02",
        "sn_mva": "60", "scaling": "1", "vn_kv": "110", "xdss_pu": "0.2", "rdss_ohm": "0.5", "cos_phi": "0.85",
        "pg_percent": "0", "power_station_trafo": "0", "in_service": "true"}
    grid = {
        "typ": "External Grid0", "name": "eg", "id": "eg", "userFriendlyName": "Grid", "bus": "b220", "vm_pu": "1.01",
        "va_degree": "0", "s_sc_max_mva": "8000", "s_sc_min_mva": "6000", "rx_max": "0.1", "rx_min": "0.1",
        "r0x0_max": "0.1", "x0x_max": "1", "in_service": "true"}

    def load(name, bus, p, q):
        return {"typ": f"Load{name[-1]}", "name": name, "id": name, "userFriendlyName": name, "bus": bus, "p_mw": str(p),
                "q_mvar": str(q), "const_z_percent": "0", "const_i_percent": "0", "sn_mva": "0", "scaling": "1",
                "type": "wye", "in_service": "true"}

    elements = [study or {"typ": "PowerFlowPandaPower Parameters"},
                {"typ": "Bus0", "name": "b220", "id": "b220", "vn_kv": "220", "userFriendlyName": "Bus 220"},
                {"typ": "Bus1", "name": "b110", "id": "b110", "vn_kv": "110", "userFriendlyName": "Bus 110"},
                {"typ": "Bus2", "name": "b20", "id": "b20", "vn_kv": "20", "userFriendlyName": "Bus 20"},
                grid, t3, generator, load("load0", "b110", 90, 30), load("load1", "b20", 25, 10)]
    return {str(i): e for i, e in enumerate(elements)}


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return function(*args, **kwargs)


def voltages_pandapower(diagram):
    net = pp.create_empty_network()
    buses = pp_el.create_busbars(diagram, net)
    pp_el.create_other_elements(diagram, net, None, buses)
    pp.runpp(net, lightsim2grid=False, calculate_voltage_angles=False, tolerance_mva=1e-9)
    return [float(net.res_bus.vm_pu[buses[b]]) for b in ("b220", "b110", "b20")], net


def voltages_andes(diagram):
    ss, meta = ae.build_system(diagram, {"frequency": 50})
    assert ss.PFlow.run()
    assert not [w for w in meta["warnings"] if "Three Winding" in w], meta["warnings"]
    assert ss.Bus.n == 4 and len(meta["star_buses"]) == 1 and meta["n_buses"] == 3
    return [float(ss.dae.y[ss.Bus.v.a[i]]) for i in range(3)]


def test_operating_point():
    cases = {
        "neutral tap": {},
        "hv tap -4": {"tap_pos": -4},
        "hv tap +6": {"tap_pos": 6},
        "mv tap": {"tap_side": "mv", "tap_pos": 3},
        "lv tap": {"tap_side": "lv", "tap_pos": -5},
        "marked as at the star point, which the load flow does not read": {"tap_pos": 5, "tap_at_star_point": "true"},
        "phase-shifting tap": {"tap_pos": 4, "tap_step_degree": 60},
        "equal ratings, lossless iron": {"sn_lv_mva": 160, "pfe_kw": 0, "i0_percent": 0},
        "negative leg": {"vk_hv_percent": 10, "vk_mv_percent": 6, "vk_lv_percent": 25},
    }
    seen = set()
    for name, changes in cases.items():
        diagram = network(**changes)
        reference, _ = quiet(voltages_pandapower, diagram)
        got = quiet(voltages_andes, diagram)
        error = max(abs(a - b) for a, b in zip(reference, got))
        assert error < 2e-5, f"{name}: pandapower {reference}, ANDES {got}"
        seen.add(round(got[2], 4))
        print(f"  {name}: 20 kV bus {got[2]:.5f} pu, largest difference {error:.1e} pu")
    assert len(seen) >= 6, "the tap settings do not change the result"


def test_studies_run():
    tds_params = {"typ": "TransientStabilityAndes Parameters", "frequency": "50", "tf": "1", "fault_enabled": "true",
                  "fault_bus": "b110", "fault_tf": "0.2", "fault_tc": "0.3"}
    tds = json.loads(quiet(ae.run_tds, network(tds_params), tds_params))
    assert not tds.get("error"), tds.get("message")
    assert sorted(s["name"] for s in tds["bus_voltage"]) == ["Bus 110", "Bus 20", "Bus 220"], tds["bus_voltage"]
    lv = next(s["values"] for s in tds["bus_voltage"] if s["name"] == "Bus 20")
    assert min(v for v in lv if v is not None) < 0.5, "a fault at 110 kV is seen at 20 kV"
    eig_params = {"typ": "EigenvalueAndes Parameters", "frequency": "50"}
    eig = json.loads(quiet(ae.run_eig, network(eig_params), eig_params))
    assert not eig.get("error") and eig["eigenvalues"], eig.get("message")
    print(f"transient stability and eigenvalues OK ({len(eig['eigenvalues'])} modes)")


def test_no_source():
    params = {"typ": "EigenvalueAndes Parameters", "frequency": "50"}
    diagram = network(params, in_service="false")
    diagram["99"] = {"typ": "Bus9", "name": "far", "id": "far", "vn_kv": "20", "userFriendlyName": "Lonely"}
    out = json.loads(quiet(ae.run_eig, diagram, params))
    text = " ".join(out["warnings"])
    assert not out["error"] and "Bus 20" in text and "Lonely" in text and "star point" not in text, out
    print("single buses without a source:", out["warnings"][-1])

    diagram["100"] = {
        "typ": "Line0", "name": "line", "id": "line", "userFriendlyName": "Line", "busFrom": "b20", "busTo": "far",
        "length_km": "5", "r_ohm_per_km": "0.2", "x_ohm_per_km": "0.3", "c_nf_per_km": "10", "g_us_per_km": "0",
        "max_i_ka": "0.3", "parallel": "1", "df": "1", "type": "cs", "in_service": "true"}
    out = json.loads(quiet(ae.run_eig, diagram, params))
    assert out["error"] and "Bus 20" in out["message"] and "Lonely" in out["message"], out
    assert "star point" not in out["message"], out["message"]
    print("part of two buses without a source:", out["message"])


if __name__ == "__main__":
    test_operating_point()
    test_studies_run()
    test_no_source()
    print("test_andes_three_winding OK")
