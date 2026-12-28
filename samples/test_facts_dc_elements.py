"""DC Line, TCSC, SVC and grid-forming VSC in the load flow, in the payload format the app sends.

A DC Line between two AC busbars and a TCSC used to end every load flow in "Server error: 'id'"; an SVC supplied more
than its capacitor can, because pandapower ignores the firing-angle limits; and a DC side without a voltage reference
came back with 0 MW and no word about it.

Run with ``python samples/test_facts_dc_elements.py``.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402

LINE = {"length_km": "20", "r_ohm_per_km": "0.06", "x_ohm_per_km": "0.4", "c_nf_per_km": "9", "g_us_per_km": "0",
        "max_i_ka": "1", "parallel": "1", "df": "1", "type": "ol", "in_service": "true"}


SHORT_CIRCUIT = {"typ": "ShortCircuitPandaPower Parameters", "fault_type": "3ph", "fault_location": "max", "lv_tol_percent": "6", "topology": "auto",
                 "tk_s": "1", "r_fault_ohm": "0", "x_fault_ohm": "0", "inverse_y": "true", "user_email": "test@example.invalid"}


OPF = {"typ": "OptimalPowerFlowPandaPower Parameters", "opf_type": "ac", "frequency": "50", "calculate_voltage_angles": "auto", "init": "pf",
       "delta": "1e-8", "numba": False, "suppress_warnings": True, "cost_function": "none", "user_email": "test@example.invalid"}


def solve(elements, engine="pandapower"):
    pandapower = {"typ": "PowerFlowPandaPower Parameters", "frequency": "50", "algorithm": "nr", "calculate_voltage_angles": "auto",
                  "initialization": "auto", "user_email": "test@example.invalid"}
    opendss = {"typ": "PowerFlowOpenDss Parameters", "frequency": "50", "mode": "Snapshot", "algorithm": "Normal",
               "loadmodel": "Powerflow", "maxIterations": "100", "tolerance": "0.0001", "controlmode": "Static",
               "user_email": "test@example.invalid"}
    data = {"0": {"pandapower": pandapower, "opendss": opendss, "short circuit": SHORT_CIRCUIT, "opf": OPF}[engine]}
    for i, element in enumerate(elements, 1):
        data[str(i)] = {"id": element["name"], "userFriendlyName": element["name"].upper(), **element}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        answer = app.app.test_client().post("/", json=data)
    return json.loads(answer.data)


def bus(name, number, **more):
    return {"typ": f"Bus{number}", "name": name, "vn_kv": "110", **more}


def grid(at, number=0):
    return {"typ": f"External Grid{number}", "name": f"grid{number}", "bus": at, "vm_pu": "1", "va_degree": "0", "s_sc_max_mva": "10000",
            "s_sc_min_mva": "8000", "rx_max": "0.1", "rx_min": "0.1", "r0x0_max": "0.1", "x0x_max": "1", "in_service": "true"}


def load(at, p, q=0):
    return {"typ": "Load0", "name": "load", "bus": at, "p_mw": str(p), "q_mvar": str(q), "const_z_percent": "0", "const_i_percent": "0", "sn_mva": "0",
            "scaling": "1", "type": "Wye", "in_service": "true"}


def line(name, number, a, b):
    return {"typ": "Line", "name": name, "busFrom": a, "busTo": b, **LINE}


def converter(name, number, ac, dc, mode_ac="vm_pu", value_ac="1", mode_dc="p_mw", value_dc="0"):
    return {"typ": f"VSC{number}", "name": name, "bus": ac, "bus_dc": dc, "r_ohm": "0.01", "x_ohm": "0.1", "r_dc_ohm": "0.01",
            "control_mode_ac": mode_ac, "control_value_ac": value_ac, "control_mode_dc": mode_dc, "control_value_dc": value_dc,
            "in_service": "true"}


def said(result, *words):
    text = " | ".join(result.get("warnings") or [])
    assert all(w in text for w in words), (words, text)


# DC Line between two AC busbars: 25 MW sent, 2 % and 0.5 MW lost
r = solve([bus("a", 0), bus("b", 1), grid("a", 0), grid("b", 1), load("b", 60),
           {"typ": "DC Line0", "name": "hvdc", "busFrom": "a", "busTo": "b", "p_mw": "25", "loss_percent": "2", "loss_mw": "0.5",
            "vm_from_pu": "1", "vm_to_pu": "1", "in_service": "true"}])
link = r["dclines"][0]
assert link["id"] == "hvdc" and abs(link["p_from_mw"] - 25) < 1e-6 and abs(link["p_to_mw"] + 24) < 0.02, link

# short circuit: a DC line and converters feed nothing, and the answer says so
hvdc = {"typ": "DC Line0", "name": "hvdc", "busFrom": "a", "busTo": "b", "p_mw": "25", "loss_percent": "2", "loss_mw": "0.5",
        "vm_from_pu": "1", "vm_to_pu": "1", "in_service": "true"}
without, with_line = (solve([bus("a", 0), bus("b", 1), grid("a", 0), grid("b", 1)] + more, engine="short circuit") for more in ([], [hvdc]))
assert [b["ikss_ka"] for b in without["busbars"]] == [b["ikss_ka"] for b in with_line["busbars"]] and without["busbars"][0]["ikss_ka"] > 50, with_line
said(with_line, "No short-circuit current from HVDC")

# TCSC in series: the angle that belongs to the set point lies outside its limits, so it is held at 180 degrees
ring = [bus("a", 0), bus("b", 1), bus("c", 2), bus("d", 3), grid("a"), load("c", 50, 10), line("ab", 0, "a", "b"), line("ac", 1, "a", "c"),
        line("dc", 2, "d", "c")]
tcsc = {"typ": "TCSC0", "name": "tcsc", "busFrom": "b", "busTo": "d", "x_l_ohm": "1", "x_cvar_ohm": "-10", "set_p_to_mw": "-25",
        "thyristor_firing_angle_degree": "140", "controllable": "true", "min_angle_degree": "90", "max_angle_degree": "180", "in_service": "true"}
r = solve(ring + [tcsc])
device = r["tcscs"][0]
assert device["thyristor_firing_angle_degree"] == 180 and abs(device["x_ohm"] + 10) < 1e-6 and abs(device["p_to_mw"] + 28.43) < 0.05, device
said(r, "TCSC 'TCSC' is at its limit")

# SVC: at most U^2 / X_C
svc = {"typ": "SVC0", "name": "svc", "bus": "b", "x_l_ohm": "1000", "x_cvar_ohm": "-700", "set_vm_pu": "1",
       "thyristor_firing_angle_degree": "130", "controllable": "true", "min_angle_degree": "90", "max_angle_degree": "180", "in_service": "true"}
feeder = [bus("a", 0), bus("b", 1), grid("a"), line("ab", 0, "a", "b")]
r = solve(feeder + [load("b", 40, 20), svc])
device = r["svcs"][0]
assert abs(-device["q_mvar"] - (device["vm_pu"] * 110) ** 2 / 700) < 1e-3 and device["vm_pu"] < 1, device
said(r, "SVC 'SVC' is at its limit", "supplies 17.")
r = solve(feeder + [load("b", 40, 5), svc])           # within its range: holds the voltage, no message
assert abs(r["svcs"][0]["vm_pu"] - 1) < 1e-6 and 90 <= r["svcs"][0]["thyristor_firing_angle_degree"] <= 180 and not r.get("warnings"), r["svcs"]

# HVDC into a network without a source: 'slack' forms the voltage there
dc = [bus("a", 0), bus("b", 1), grid("a"), load("b", 30, 5), {"typ": "DC Bus0", "name": "da", "vn_kv": "150", "in_service": "true"},
      {"typ": "DC Bus1", "name": "db", "vn_kv": "150", "in_service": "true"}, {**line("cable", 0, "da", "db"), "r_ohm_per_km": "0.02"},
      converter("v1", 0, "a", "da", "q_mvar", "0", "vm_pu", "1")]
r = solve(dc + [converter("v2", 1, "b", "db", "slack")])
far = next(v for v in r["vscs"] if v["name"] == "v2")
assert abs(far["p_mw"] + 30) < 0.01 and abs(far["q_mvar"] + 5) < 0.01 and far["p_dc_mw"] > 30, far
r = solve(dc + [converter("v2", 1, "b", "db")])
assert "'slack'" in json.dumps(r) and "V2" in json.dumps(r), r

# no voltage reference on the DC side, and a DC side without a converter
r = solve([bus("a", 0), grid("a"), {"typ": "DC Bus0", "name": "da", "vn_kv": "150", "in_service": "true"}, converter("v1", 0, "a", "da"),
           {"typ": "Load DC0", "name": "dl", "bus": "da", "p_mw": "20", "in_service": "true"}])
said(r, "DA has no voltage")
r = solve([bus("a", 0), grid("a"), {"typ": "DC Bus0", "name": "da", "vn_kv": "150", "in_service": "true"},
           {"typ": "Load DC0", "name": "dl", "bus": "da", "p_mw": "20", "in_service": "true"}])
said(r, "DA has no converter")

# a DC source that shares the load at its busbar with the converter: 20 - 5 MW (pandapower itself reports -5)
r = solve(dc[:1] + [grid("a")] + dc[4:7] + [converter("v1", 0, "a", "da", "q_mvar", "0", "p_mw", "-5"),
          {"typ": "Source DC0", "name": "s", "bus": "db", "vm_pu": "1", "in_service": "true"},
          {"typ": "Load DC0", "name": "dl", "bus": "db", "p_mw": "20", "in_service": "true"}])
assert abs(r["sourcesdc"][0]["p_mw"] - 15) < 0.02 and abs(r["loadsdc"][0]["p_mw"] - 20) < 1e-6, (r.get("sourcesdc"), r)

# B2B VSC between two AC networks: 25 MW from a to b, held voltage at b; and one that feeds a network without a source
def back_to_back(**more):
    return {"typ": "B2B VSC0", "name": "bb", "bus": "a", "bus_dc": None, "busFrom": "a", "busTo": "b", "r_ohm": "0.01", "x_ohm": "0.1", "r_dc_ohm": "0.01",
            "control_mode_ac": "q_mvar", "control_value_ac": "3", "control_mode_dc": "p_mw", "control_value_dc": "25", "in_service": "true", **more}


two = [bus("a", 0), bus("b", 1), bus("c", 2), grid("a", 0), line("bc", 0, "b", "c"), load("b", 60)]
r = solve(two + [grid("c", 1), back_to_back()])
row = r["b2bvscs"][0]
assert abs(row["p_to_mw"] + 25) < 0.01 and 25 < row["p_from_mw"] < 25.1 and "vscs" not in r and "dcbuses" not in r, r
assert abs(row["q_to_mvar"] - 3) < 1e-3 and abs(r["externalgrids"][0]["p_mw"] - row["p_from_mw"]) < 1e-3, (row, r["externalgrids"])
r = solve(two + [back_to_back(control_mode_ac="slack", control_value_ac="1")])
assert abs(r["b2bvscs"][0]["p_to_mw"] + 60) < 0.01 and abs(r["busbars"][1]["vm_pu"] - 1) < 1e-6, r
r = solve(two + [grid("c", 1), back_to_back(in_service="false")])
assert abs(r["externalgrids"][0]["p_mw"]) < 1e-6 and r["b2bvscs"][0]["p_from_mw"] == 0, r
# converters of a DC network switched off
off = [{**e, "in_service": "false"} if e["name"] == "v1" else e for e in dc]
r = solve(off + [{**converter("v2", 1, "b", "db"), "in_service": "false"}, grid("b", 1)])
assert not r.get("error") and abs(sum(g["p_mw"] for g in r["externalgrids"]) - 30) < 1e-6 and [v["p_mw"] for v in r["vscs"]] == [0, 0], r
r = solve(two + [grid("c", 1), back_to_back(busTo=None)])
said(r, "B2B VSC 'BB' is not connected at both sides")

# a network that only a converter feeds: the short circuit leaves it out and says so, for every kind of fault; no-load losses count
link = dc + [converter("v2", 1, "b", "db", "slack")]
for kind in ("3ph", "1ph", "2ph"):
    SHORT_CIRCUIT["fault_type"] = kind
    r = solve(link, engine="short circuit")
    assert not r.get("error") and "NaN" not in json.dumps(r) and "b" not in [x["name"] for x in r["busbars"]] and r["busbars"][0]["ikss_ka"] > 40, (kind, r)
    said(r, "The network that V2 feeds", "left out of the short circuit")
    assert "out of bounds" not in str(r["warnings"]), r["warnings"]
SHORT_CIRCUIT["fault_type"] = "3ph"
plain = solve(link)["externalgrids"][0]["p_mw"]
idle = solve([{**e, "pl_dc_mw": "2"} if e["name"] == "v1" else e for e in link])["externalgrids"][0]["p_mw"]
assert abs(idle - plain - 2) < 0.02, (plain, idle)
# a DC cable without X and C is what it should be; with them a warning says that they are not used
said(solve(link), "calculated as a DC line")
assert "calculated as a DC line" not in str(solve([{**e, "x_ohm_per_km": "0", "c_nf_per_km": "0"} if e["typ"].startswith("Line") else e for e in link]).get("warnings"))

# OPF: no model of converters and TCSC, and none of an SVC, which is named; a DC line is optimised
r = solve(two + [grid("c", 1), back_to_back()], engine="opf")
assert "'BB'" in str(r.get("error")) and "DC Line" in r["error"], r
assert "'TCSC'" in str(solve(ring + [tcsc], engine="opf").get("error"))
r = solve(feeder + [load("b", 40, 5), svc], engine="opf")
said(r, "'SVC' supplies no reactive power")
r = solve(feeder + [load("b", 40, 5), hvdc], engine="opf")
assert r["opf_converged"] and r["dclines"][0]["p_from_mw"] > 0, r

# OpenDSS has no DC side and says which elements are missing
r = solve(dc + [converter("v2", 1, "b", "db", "slack")], engine="opendss")
said(r, "Not part of the OpenDSS calculation", "'V1'", "'V2'", "'CABLE'")

print("DC line, TCSC, SVC limits, grid-forming VSC and DC warnings OK")
