"""Protection Coordination: faults along a line, and relay currents behind a Dyn transformer.

1. A fault "Along a line" put a fault bus on the line with pandapower's create_sc_bus, which
   built the second part of the line from R, X, C and the current rating only. That part had no
   zero-sequence data, so every single-phase line fault failed with "calc_sc failed: invalid
   value encountered in divide", and it had one system instead of `parallel`.
2. The relays read pandapower's branch currents. For a single-phase fault those spread the whole
   fault current over the positive-sequence network, and for a two-phase fault they left out the
   transformer phase shift, so behind a Dyn transformer a relay saw sqrt(3) times its current
   (single-phase) or 2/sqrt(3) less (two-phase), in both fault location modes. The relays now get
   the largest phase current, as the IEC Short Circuit study reports for lines and transformers.

A line fault at 50 % must give the same results as a busbar fault on a model with the line drawn
as two halves (the user's own check).

Run with ``python samples/test_protection_line_fault.py``.
"""
from __future__ import annotations

import contextlib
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

import app  # noqa: E402
import pandapower_electrisim as pe  # noqa: E402

RATIO = 0.42 / 10.0  # Dyn transformer, LV / HV


def bus(key, name, vn_kv):
    return {"typ": f"Bus{key}", "name": f"mxCell_{name}", "id": name, "vn_kv": vn_kv, "userFriendlyName": name}


def line(key, name, bus_from, bus_to, length_km, parallel="1", r0="0.88", x0="0.3"):
    return {"typ": f"Line{key}", "name": f"mxCell_{name}", "id": f"id_{name}", "userFriendlyName": name,
            "busFrom": f"mxCell_{bus_from}", "busTo": f"mxCell_{bus_to}", "length_km": length_km,
            "parallel": parallel, "df": "1", "in_service": "true", "r_ohm_per_km": "0.125",
            "x_ohm_per_km": "0.0911", "c_nf_per_km": "290", "g_us_per_km": "0", "max_i_ka": "0.4",
            "type": "cs", "r0_ohm_per_km": r0, "x0_ohm_per_km": x0, "c0_nf_per_km": "100",
            "endtemp_degree": "250"}


def relay(key, name, at_bus, element, et, kind, settings):
    s = {"typ": f"Switch{key}", "id": f"sw_{name}", "name": f"mxCell_sw_{name}", "userFriendlyName": name,
         "et": et, "type": "CB", "closed": "true", "z_ohm": "0", "in_ka": "0.63",
         "bus": f"mxCell_{at_bus}", "element": f"mxCell_{element}", "protection_type": "ocr",
         "oc_relay_type": kind, "curve_type": "extremely_inverse", "pickup_mode": "manual",
         "overload_factor": "1.25", "ct_current_factor": "1.2", "safety_factor": "1"}
    s.update(settings)
    return s


def payload(fault_type="1ph", case="min", mode="line", sc_line_id="id_lv1", split=False, fault_bus=""):
    """10 kV feeder, Dyn 10/0.42 kV transformer, 15 m LV cable (2 systems) to a load.

    With ``split`` the LV cable is drawn as two 7.5 m halves with bus "mid" between them.
    """
    p = {
        "0": {"typ": "ProtectionCoordinationPandaPower", "user_email": "t@e.com", "fault_type": fault_type,
              "frequency": "50", "case": case, "fault_location_mode": mode, "fault_bus_id": fault_bus,
              "sc_line_id": sc_line_id, "sc_fraction": 0.5, "grading_mode": "manual",
              "curve_type": "standard_inverse", "t_diff": 0.3, "t_g": 0.5, "t_gg": 0.07, "tms": 1.0,
              "t_grade": 0.5, "overload_factor": 1.25, "ct_current_factor": 1.2, "safety_factor": 1.0},
        "1": {"typ": "External Grid0", "name": "mxCell_eg", "id": "eg", "bus": "mxCell_src", "vm_pu": "1",
              "va_degree": "0", "s_sc_max_mva": "205.77", "s_sc_min_mva": "205.77", "rx_max": "0.0543",
              "rx_min": "0.0543", "r0x0_max": "1.95", "x0x_max": "16.3", "r0x0_min": "1.95",
              "x0x_min": "16.3", "in_service": "true", "userFriendlyName": "Grid"},
        "2": bus(0, "src", "10"),
        "3": bus(1, "b1", "10"),
        "4": bus(2, "lv", "0.42"),
        "5": bus(3, "end", "0.42"),
        "6": {"typ": "Transformer0", "name": "mxCell_tr", "id": "tr", "userFriendlyName": "TR",
              "hv_bus": "mxCell_b1", "lv_bus": "mxCell_lv", "sn_mva": "1", "vn_hv_kv": "10",
              "vn_lv_kv": "0.42", "vkr_percent": "0.75", "vk_percent": "5.6", "pfe_kw": "0.63",
              "i0_percent": "0.079", "vector_group": "Dyn", "vk0_percent": "5.69", "vkr0_percent": "0.752",
              "mag0_percent": "100", "si0_hv_partial": "0.5", "parallel": "1", "shift_degree": "330",
              "tap_side": "hv", "tap_pos": "0", "tap_neutral": "0", "tap_max": "0", "tap_min": "0",
              "tap_step_percent": "0", "in_service": "true"},
        "7": line(0, "feeder", "src", "b1", "0.47"),
        "8": {"typ": "Load0", "name": "mxCell_ld", "id": "ld", "userFriendlyName": "Load", "bus": "mxCell_end",
              "p_mw": "0.1", "q_mvar": "0.02", "const_z_percent": "0", "const_i_percent": "0", "sn_mva": "0",
              "scaling": "1", "type": "wye", "in_service": "true"},
    }
    if split:
        p["9"] = bus(4, "mid", "0.42")
        p["10"] = line(1, "lv1a", "lv", "mid", "0.0075", parallel="2")
        p["11"] = line(2, "lv1b", "mid", "end", "0.0075", parallel="2")
    else:
        p["10"] = line(1, "lv1", "lv", "end", "0.015", parallel="2")
    # 10 kV feeder relay (DTOC) and transformer relay (IDMT) on the HV side.
    p["20"] = relay(0, "F12", "src", "feeder", "l", "DTOC", {"t_g": "1.2", "t_gg": "0.5", "I_g_a": "600",
                                                             "I_gg_a": "3000"})
    p["21"] = relay(1, "T2", "b1", "tr", "t", "IDMT", {"tms": "0.15", "t_grade": "0", "I_s_a": "90.3"})
    return p


def solve(p):
    # Sent as text: the test client's json= sorts the keys as strings ("10" before "7"), while
    # the browser sends them in numeric order, which decides the line indices.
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
    return sc_res


def trips(sc_res):
    return {t.get("user_friendly_name") or t["switch_name"]: t for t in sc_res["trip"]}


def close(a, b, rel=1e-6):
    return a is not None and b is not None and abs(a - b) <= rel * max(1.0, abs(b))


def main() -> None:
    # 1. Single-phase line fault (the report): runs, and equals a busbar fault on the split drawing.
    for case in ("min", "max"):
        for fault_type in ("1ph", "2ph", "3ph"):
            line_sc = scenario(solve(payload(fault_type, case)))
            bus_sc = scenario(solve(payload(fault_type, case, mode="bus", sc_line_id="all", split=True,
                                            fault_bus="mid")))
            assert line_sc["sc_line_name"] == "lv1" and line_sc["fault_bus"] == "lv1 at 50 %", line_sc
            ik_line, ik_bus = line_sc["short_circuit"]["ikss_ka"], bus_sc["short_circuit"]["ikss_ka"]
            assert close(ik_line, ik_bus), (fault_type, case, ik_line, ik_bus)
            for name, t in trips(line_sc).items():
                other = trips(bus_sc)[name]
                assert close(t["ikss_ka"], other["ikss_ka"]), (fault_type, case, name, t, other)
                assert t["tripped"] == other["tripped"], (fault_type, case, name, t, other)
                if t["t_trip_s"] is not None:
                    assert close(t["t_trip_s"], other["t_trip_s"]), (fault_type, case, name, t, other)
            print(f"{fault_type} {case}: line fault at 50 % = busbar fault on the split drawing, "
                  f"Ik = {ik_line:.3f} kA")

    # 2. Relay currents behind the Dyn transformer are phase currents.
    ik = {}
    for fault_type in ("1ph", "2ph", "3ph"):
        sc_res = scenario(solve(payload(fault_type, "min")))
        ik[fault_type] = sc_res["short_circuit"]["ikss_ka"]
        hv = {name: t["ikss_ka"] for name, t in trips(sc_res).items()}
        if fault_type == "1ph":
            expected = ik["1ph"] * RATIO / math.sqrt(3.0)  # two HV phases carry Ik1 * ratio / sqrt(3)
        elif fault_type == "2ph":
            expected = ik["2ph"] * RATIO * 2.0 / math.sqrt(3.0)  # one HV phase carries 2/sqrt(3) Ik2 * ratio
        else:
            expected = ik["3ph"] * RATIO
        for name, value in hv.items():
            assert close(value, expected, 1e-4), (fault_type, name, value, expected)
        print(f"{fault_type}: HV relays see {expected * 1000:.1f} A (Ik at the LV fault {ik[fault_type]:.3f} kA)")
    t2 = trips(scenario(solve(payload("1ph", "min"))))["T2"]
    i_relay = t2["ikss_ka"] / 0.0903
    expected_t = 0.15 * 80.0 / (i_relay ** 2 - 1.0)  # IEC extremely inverse
    assert t2["tripped"] and close(t2["t_trip_s"], expected_t, 1e-6), (t2, expected_t)
    print(f"1ph: transformer relay trips in {t2['t_trip_s']:.3f} s")

    # 3. The faulted line is chosen by its diagram id or by its index; an unknown one is named.
    by_index = scenario(solve(payload(sc_line_id="1")))
    by_id = scenario(solve(payload(sc_line_id="id_lv1")))
    assert by_index["sc_line_id"] == by_id["sc_line_id"] == 1 and close(
        by_index["short_circuit"]["ikss_ka"], by_id["short_circuit"]["ikss_ka"]), (by_index, by_id)
    data = solve(payload(sc_line_id="7"))
    assert data.get("error") and "no line with index 7" in data["message"], data
    data = solve(payload(sc_line_id="gone"))
    assert data.get("error") and '"gone" was not found' in data["message"], data
    sweep = solve(payload(sc_line_id="all"))
    assert not sweep.get("error") and len(sweep["scenarios"]) == 2, sweep
    assert not any(s.get("error") for s in sweep["scenarios"]), sweep["scenarios"]
    print("line chosen by id or index; unknown lines named; the sweep runs every line")

    # 4. Both parts of a split line keep every parameter; only the to-end line switch moves.
    net = pp.create_empty_network()
    b = [pp.create_bus(net, vn_kv=10.0) for _ in range(3)]
    pp.create_ext_grid(net, b[0])
    pp.create_line_from_parameters(net, b[0], b[1], 1.0, 0.1, 0.1, 10.0, 0.4)  # line 0
    pp.create_line_from_parameters(net, b[1], b[2], 2.0, 0.2, 0.3, 250.0, 0.5, parallel=3, df=0.8,
                                   g_us_per_km=1.5, r0_ohm_per_km=0.6, x0_ohm_per_km=0.9,
                                   c0_nf_per_km=120.0, g0_us_per_km=0.7, endtemp_degree=160.0)  # line 1
    pp.create_transformer_from_parameters(net, b[2], pp.create_bus(net, vn_kv=0.4), 1.0, 10.0, 0.4, 0.75,
                                          5.6, 0.6, 0.08)  # trafo 0
    pp.create_transformer_from_parameters(net, b[2], pp.create_bus(net, vn_kv=0.4), 1.0, 10.0, 0.4, 0.75,
                                          5.6, 0.6, 0.08)  # trafo 1: same number as the split line
    sw_from = pp.create_switch(net, b[1], 1, et="l")
    sw_to = pp.create_switch(net, b[2], 1, et="l")
    sw_trafo = pp.create_switch(net, b[2], 1, et="t")
    split, fault_bus = pe._prot_split_line(net, 1, 0.25)
    second = int(split.line.index.max())
    first_row, second_row = split.line.loc[1], split.line.loc[second]
    assert (first_row.from_bus, first_row.to_bus, second_row.from_bus, second_row.to_bus) == (
        b[1], fault_bus, fault_bus, b[2])
    assert close(first_row.length_km, 0.5) and close(second_row.length_km, 1.5)
    for column in ("r_ohm_per_km", "x_ohm_per_km", "c_nf_per_km", "g_us_per_km", "r0_ohm_per_km",
                   "x0_ohm_per_km", "c0_nf_per_km", "g0_us_per_km", "max_i_ka", "parallel", "df",
                   "endtemp_degree", "in_service"):
        assert first_row[column] == second_row[column] == net.line.at[1, column], (column, first_row, second_row)
    assert split.bus.at[fault_bus, "vn_kv"] == 10.0
    assert split.switch.at[sw_from, "element"] == 1 and split.switch.at[sw_to, "element"] == second
    assert split.switch.at[sw_trafo, "element"] == 1, "a transformer switch must not follow the line"
    assert len(net.line) == 2 and net.line.at[1, "to_bus"] == b[2], "the base network is unchanged"
    print("split line: both parts keep R0/X0/C0/G0, parallel, df, G and end temperature")
    print("ok")


if __name__ == "__main__":
    main()
