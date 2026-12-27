"""A busbar switched off in its dialog is dead in every engine, and no answer contains NaN.

"In Service" of a busbar was never sent by the editor. pandapower then keeps lines to it energised from the other end,
and OpenDSS does not know the setting at all, so bus_service.py switches off what is connected.

Run with ``python samples/test_busbar_out_of_service.py``.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402
import bus_service  # noqa: E402
import strict_json  # noqa: E402

LINE = {"length_km": "10", "r_ohm_per_km": "0.12", "x_ohm_per_km": "0.35", "c_nf_per_km": "10", "g_us_per_km": "0", "max_i_ka": "0.4",
        "parallel": "1", "df": "1", "type": "ol", "in_service": "true", "r0_ohm_per_km": "0.3", "x0_ohm_per_km": "1", "c0_nf_per_km": "5",
        "endtemp_degree": "80"}
GRID = {"vm_pu": "1", "va_degree": "0", "s_sc_max_mva": "1000", "s_sc_min_mva": "800", "rx_max": "0.1", "rx_min": "0.1",
        "r0x0_max": "0.1", "x0x_max": "1", "r0x0_min": "0.1", "x0x_min": "1", "in_service": "true"}


def load(name, number, at, p):
    return {"typ": f"Load{number}", "name": name, "bus": at, "p_mw": str(p), "q_mvar": "1", "const_z_percent": "0", "const_i_percent": "0",
            "sn_mva": "0", "scaling": "1", "type": "Wye", "in_service": "true"}


# a - b - c with a spur b - d; c is switched off
NETWORK = [{"typ": f"Bus{i}", "name": n, "vn_kv": "20", **({"in_service": "false"} if n == "c" else {})} for i, n in enumerate("abcd")] + [
    {"typ": "External Grid0", "name": "grid", "bus": "a", **GRID}, {"typ": "Line", "name": "ab", "busFrom": "a", "busTo": "b", **LINE},
    {"typ": "Line", "name": "bc", "busFrom": "b", "busTo": "c", **LINE}, {"typ": "Line", "name": "bd", "busFrom": "b", "busTo": "d", **LINE},
    load("lc", 0, "c", 3), load("ld", 1, "d", 2)]
STUDIES = {
    "pandapower": {"typ": "PowerFlowPandaPower Parameters", "frequency": "50", "algorithm": "nr", "calculate_voltage_angles": "auto",
                   "initialization": "auto"},
    "opendss": {"typ": "PowerFlowOpenDss Parameters", "frequency": "50", "mode": "Snapshot", "algorithm": "Normal", "loadmodel": "Powerflow",
                "maxIterations": "100", "tolerance": "0.0001", "controlmode": "Static"},
    "short circuit": {"typ": "ShortCircuitPandaPower Parameters", "fault_type": "3ph", "fault_location": "max", "lv_tol_percent": "6",
                      "topology": "auto", "tk_s": "1", "r_fault_ohm": "0", "x_fault_ohm": "0", "inverse_y": "true"},
    "opf": {"typ": "OptimalPowerFlowPandaPower Parameters", "opf_type": "ac", "frequency": "50", "calculate_voltage_angles": "auto",
            "init": "flat", "delta": "1e-8", "numba": False, "suppress_warnings": True, "cost_function": "none"},
}


def solve(study, elements=NETWORK):
    data = {"0": {**STUDIES[study], "user_email": "test@example.invalid"}}
    for i, element in enumerate(elements, 1):
        data[str(i)] = {"id": element["name"], "userFriendlyName": element["name"].upper(), **copy.deepcopy(element)}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        raw = app.app.test_client().post("/", json=data).get_data(as_text=True)

    def refuse(token):
        raise AssertionError(f"{study}: {token} in the answer")
    return json.loads(raw, parse_constant=refuse)


def row(result, table, name):
    return next(r for r in result[table] if str(r["name"]).split(" (")[0].lower() == name or f"({name})" in str(r["name"]))


for engine in ("pandapower", "opendss"):
    r = solve(engine)
    assert not row(r, "busbars", "c")["vm_pu"], (engine, r["busbars"])
    assert abs(row(r, "externalgrids", "grid")["p_mw"] - 2) < 0.05, (engine, r["externalgrids"])      # load d alone
    assert abs(row(r, "lines", "bc")["p_from_mw"]) < 1e-9 and abs(row(r, "lines", "bc")["q_from_mvar"]) < 1e-9, engine
    assert row(r, "loads", "lc")["p_mw"] == 0 and row(r, "loads", "ld")["p_mw"] > 1.9, engine

r = solve("short circuit")
assert row(r, "busbars", "c")["ikss_ka"] is None and row(r, "busbars", "d")["ikss_ka"] > 1, r["busbars"]
r = solve("opf")
assert not r.get("error") and row(r, "busbars", "c")["vm_pu"] is None and abs(row(r, "externalgrids", "grid")["p_mw"] - 2) < 0.05, r

# the step itself: switches open, controllers and parameters stay, a nested network is treated as well
net = {"1": {"typ": "Bus0", "name": "x", "in_service": False}, "2": {"typ": "Switch0", "name": "s", "bus": "y", "element": "x", "closed": True},
       "3": {"typ": "Three Winding Transformer0", "name": "t", "hv_bus": "y", "mv_bus": "z", "lv_bus": "x", "in_service": "true"},
       "4": {"typ": "ParkController", "name": "p", "control_bus": "x"}, "5": {"typ": "Load0", "name": "l", "bus": "y", "in_service": "true"}}
wrapped = {"0": {"typ": "PowerFlowOpenDss Parameters", "operatingPointNetwork": copy.deepcopy(net)}, **net}
assert bus_service.switch_off_with_busbars(wrapped) == 4
for part in (wrapped, wrapped["0"]["operatingPointNetwork"]):
    assert part["2"]["closed"] is False and part["3"]["in_service"] is False and "in_service" not in part["4"] and part["5"]["in_service"] == "true"

# NaN inside a text is a text
assert strict_json.strict('{"NaN": [NaN, -Infinity, "a \\"NaN\\" b", 1.5]}') == '{"NaN": [null, null, "a \\"NaN\\" b", 1.5]}'
print("Busbar out of service: load flow (both engines), short circuit, OPF, no NaN OK")
