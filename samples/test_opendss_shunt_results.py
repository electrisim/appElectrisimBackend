"""Results of shunt reactors in the OpenDSS load flow: with negative Q, at step 0, out of service.

A shunt with negative Q is a Capacitor in OpenDSS and one at step 0 did not exist there. Both were read as "Reactor.x":
OpenDSS answers -1 to an unknown name and keeps the element before active, so its power was reported instead.

Run with ``python samples/test_opendss_shunt_results.py``.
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

OPENDSS = {"typ": "PowerFlowOpenDss Parameters", "frequency": "50", "mode": "Snapshot", "algorithm": "Normal", "loadmodel": "Powerflow",
           "maxIterations": "100", "tolerance": "0.0001", "controlmode": "Static"}
PANDAPOWER = {"typ": "PowerFlowPandaPower Parameters", "frequency": "50", "algorithm": "nr", "calculate_voltage_angles": "auto",
              "initialization": "auto"}


def shunt(number, name, bus, q, step="1", **more):
    return {"typ": f"Shunt Reactor{number}", "name": name, "bus": bus, "p_mw": "0", "q_mvar": str(q), "vn_kv": "20", "step": step,
            "max_step": "4", "in_service": "true", **more}


NETWORK = [
    {"typ": "Bus0", "name": "a", "vn_kv": "20"}, {"typ": "Bus1", "name": "b", "vn_kv": "20"},
    {"typ": "External Grid0", "name": "grid", "bus": "a", "vm_pu": "1", "va_degree": "0", "s_sc_max_mva": "1000", "s_sc_min_mva": "800",
     "rx_max": "0.1", "rx_min": "0.1", "r0x0_max": "0.1", "x0x_max": "1", "in_service": "true"},
    {"typ": "Line", "name": "ab", "busFrom": "a", "busTo": "b", "length_km": "5", "r_ohm_per_km": "0.12", "x_ohm_per_km": "0.35",
     "c_nf_per_km": "10", "g_us_per_km": "0", "max_i_ka": "0.4", "parallel": "1", "df": "1", "type": "ol", "in_service": "true"},
    {"typ": "Load0", "name": "load", "bus": "b", "p_mw": "6", "q_mvar": "4", "const_z_percent": "0", "const_i_percent": "0", "sn_mva": "0",
     "scaling": "1", "type": "Wye", "in_service": "true"},
    shunt(0, "zero", "b", 2, step="0"), shunt(1, "cap1", "a", -1), shunt(2, "cap2", "b", -0.5, step="3"), shunt(3, "two", "b", 0.8, step="2"),
    shunt(4, "off", "b", 3, in_service="false"), shunt(5, "losses", "b", 0, p_mw="0.05"),
]


def solve(parameters):
    data = {"0": {**parameters, "user_email": "test@example.invalid"}}
    for i, element in enumerate(NETWORK, 1):
        data[str(i)] = {"id": element["name"], "userFriendlyName": element["name"], **element}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = json.loads(app.app.test_client().post("/", json=data).data)
    assert not result.get("error"), result
    return result


pandapower, opendss = solve(PANDAPOWER), solve(OPENDSS)
expected = {s["name"]: s for s in pandapower["shunts"]}
found = {s["name"]: s for s in opendss["shunts"]}
assert set(found) == set(expected), (sorted(found), sorted(expected))
for name, want in expected.items():
    for value in ("p_mw", "q_mvar"):
        assert abs((want[value] or 0) - found[name][value]) < 0.03, (name, value, want[value], found[name][value])
assert found["zero"]["q_mvar"] == 0 and found["off"]["q_mvar"] == 0 and found["cap1"]["q_mvar"] < -0.99 and found["losses"]["p_mw"] > 0.045
grid = [r["externalgrids"][0] for r in (pandapower, opendss)]
assert abs(grid[0]["q_mvar"] - grid[1]["q_mvar"]) < 0.02 and abs(grid[0]["p_mw"] - grid[1]["p_mw"]) < 0.02, grid
print("OpenDSS shunt results: negative Q, step 0, out of service and losses agree with pandapower OK")
