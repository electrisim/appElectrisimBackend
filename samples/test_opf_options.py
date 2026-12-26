"""Options of the OPF dialog and of the generator dialog that had no effect.

pandapower takes trafo_model and trafo_loading in runopp without a word and calculates with "t" and "current"; the
editor did not send "Controllable" of a generator, so that the OPF moved generators that were meant to stay.

Run with ``python samples/test_opf_options.py``.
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


def solve(controllable="true", **options):
    parameters = {"typ": "OptimalPowerFlowPandaPower Parameters", "opf_type": "ac", "frequency": "50", "calculate_voltage_angles": "auto",
                  "init": "flat", "delta": "1e-10", "trafo_model": "t", "trafo_loading": "current", "numba": False, "suppress_warnings": True,
                  "cost_function": "polynomial", "ext_grid_cost_cp1": {"grid": 50}, "generator_cost_cp1": {"gen": 10},
                  "user_email": "test@example.invalid", **options}
    elements = [
        {"typ": "Bus0", "name": "a", "vn_kv": "110", "min_vm_pu": "0.9", "max_vm_pu": "1.1"},
        {"typ": "Bus1", "name": "b", "vn_kv": "20", "min_vm_pu": "0.9", "max_vm_pu": "1.1"},
        {"typ": "External Grid0", "name": "grid", "bus": "a", "vm_pu": "1.04", "va_degree": "0", "s_sc_max_mva": "1000", "s_sc_min_mva": "800",
         "rx_max": "0.1", "rx_min": "0.1", "r0x0_max": "0.1", "x0x_max": "1", "in_service": "true"},
        {"typ": "Transformer0", "name": "t", "hv_bus": "a", "lv_bus": "b", "sn_mva": "40", "vn_hv_kv": "110", "vn_lv_kv": "20",
         "vk_percent": "14", "vkr_percent": "0.4", "pfe_kw": "40", "i0_percent": "1.5", "vector_group": "YNyn", "parallel": "1",
         "shift_degree": "0", "tap_side": "hv", "tap_pos": "0", "tap_neutral": "0", "tap_min": "0", "tap_max": "0", "tap_step_percent": "0",
         "tap_step_degree": "0", "tap_phase_shifter": "false", "in_service": "true"},
        {"typ": "Generator", "name": "gen", "bus": "b", "p_mw": "5", "vm_pu": "1", "sn_mva": "12", "scaling": "1", "vn_kv": "20",
         "xdss_pu": "0.2", "rdss_ohm": "0.1", "cos_phi": "0.8", "pg_percent": "0", "power_station_trafo": "", "slack": "false", "min_p_mw": "0",
         "max_p_mw": "10", "min_q_mvar": "-5", "max_q_mvar": "5", "controllable": controllable, "in_service": "true"},
        {"typ": "Load0", "name": "load", "bus": "b", "p_mw": "30", "q_mvar": "12", "const_z_percent": "0", "const_i_percent": "0", "sn_mva": "0",
         "scaling": "1", "type": "Wye", "in_service": "true"}]
    data = {"0": parameters}
    for i, element in enumerate(elements, 1):
        data[str(i)] = {"id": element["name"], "userFriendlyName": element["name"], **element}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = json.loads(app.app.test_client().post("/", json=data).data)
    assert not result.get("error"), result
    return result["generators"][0]["p_mw"], result["transformers"][0]


p, base = solve()
assert abs(p - 10) < 1e-3, f"the cheap generator goes to its limit: {p}"
p, _ = solve(controllable="false")
assert abs(p - 5) < 1e-3, f"a generator that is not controllable keeps its power: {p}"

_, by_power = solve(trafo_loading="power")
assert abs(by_power["loading_percent"] - base["loading_percent"]) > 0.05, (base["loading_percent"], by_power["loading_percent"])
s = max((by_power[f"p_{side}_mw"] ** 2 + by_power[f"q_{side}_mvar"] ** 2) ** 0.5 for side in ("hv", "lv"))
assert abs(by_power["loading_percent"] - 100 * s / 40) < 1e-3, (by_power["loading_percent"], s)
_, pi = solve(trafo_model="pi")
assert abs(pi["q_hv_mvar"] - base["q_hv_mvar"]) > 1e-5, (pi["q_hv_mvar"], base["q_hv_mvar"])
print("OPF options: transformer model and loading, controllable generator OK")
