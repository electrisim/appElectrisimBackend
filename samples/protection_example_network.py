"""Example network of the Protection Coordination template (110/20/0.4 kV).

The same network as the Electrisim template "Protection coordination 110/20/0.4 kV"
(templates/distribution/protection_coordination_110_20_04kV.drawio), as the payload the
browser sends. Used by samples/test_protection_coordination_checks.py.

Grading chain for a fault on the LV cable to MCC-1:
  FU-1 (NH 250 A fuse) -> ACB-LV (1600 A breaker, short-time 0.3 s) -> R-TR2 (20 kV, DTOC)
  -> R-F1 (20 kV feeder, IEC standard inverse) -> R-INC (20 kV incomer, IEC standard inverse).
"""
from __future__ import annotations

import contextlib
import copy
import gzip
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def bus(key, name, vn_kv):
    return {"typ": f"Bus{key}", "name": f"mxCell_{name}", "id": name, "vn_kv": str(vn_kv),
            "userFriendlyName": name}


def line(key, name, bus_from, bus_to, length_km, r, x, c, max_i_ka, r0, x0, c0, endtemp="250"):
    return {"typ": f"Line{key}", "name": f"mxCell_{name}", "id": f"id_{name}", "userFriendlyName": name,
            "busFrom": f"mxCell_{bus_from}", "busTo": f"mxCell_{bus_to}", "length_km": str(length_km),
            "parallel": "1", "df": "1", "in_service": "true", "r_ohm_per_km": str(r), "x_ohm_per_km": str(x),
            "c_nf_per_km": str(c), "g_us_per_km": "0", "max_i_ka": str(max_i_ka), "type": "cs",
            "r0_ohm_per_km": str(r0), "x0_ohm_per_km": str(x0), "c0_nf_per_km": str(c0),
            "endtemp_degree": str(endtemp)}


def transformer(key, name, hv_bus, lv_bus, sn_mva, vn_hv, vn_lv, vk, vkr, pfe_kw, i0, vector_group, shift):
    return {"typ": f"Transformer{key}", "name": f"mxCell_{name}", "id": name, "userFriendlyName": name,
            "hv_bus": f"mxCell_{hv_bus}", "lv_bus": f"mxCell_{lv_bus}", "sn_mva": str(sn_mva),
            "vn_hv_kv": str(vn_hv), "vn_lv_kv": str(vn_lv), "vkr_percent": str(vkr), "vk_percent": str(vk),
            "pfe_kw": str(pfe_kw), "i0_percent": str(i0), "vector_group": vector_group,
            "vk0_percent": str(vk), "vkr0_percent": str(vkr), "mag0_percent": "100", "si0_hv_partial": "0.5",
            "parallel": "1", "shift_degree": str(shift), "tap_side": "hv", "tap_pos": "0", "tap_neutral": "0",
            "tap_max": "2", "tap_min": "-2", "tap_step_percent": "2.5", "in_service": "true"}


def load(key, name, at_bus, p_mw, q_mvar):
    return {"typ": f"Load{key}", "name": f"mxCell_{name}", "id": name, "userFriendlyName": name,
            "bus": f"mxCell_{at_bus}", "p_mw": str(p_mw), "q_mvar": str(q_mvar), "const_z_percent": "0",
            "const_i_percent": "0", "sn_mva": "0", "scaling": "1", "type": "wye", "in_service": "true"}


def switch(key, name, at_bus, element, et, protection):
    s = {"typ": f"Switch{key}", "id": f"sw_{name}", "name": f"mxCell_sw_{name}", "userFriendlyName": name,
         "et": et, "type": "CB", "closed": "true", "z_ohm": "0", "in_ka": "0",
         "bus": f"mxCell_{at_bus}", "element": f"mxCell_{element}",
         "protection_type": "none", "oc_relay_type": "DTOC", "curve_type": "standard_inverse",
         "tms": "1.0", "t_grade": "0.5", "t_gg": "0.07", "t_g": "0.5", "t_diff": "0.3", "pickup_mode": "auto",
         "I_s_a": "0", "I_g_a": "0", "I_gg_a": "0", "fuse_type": "", "fuse_mode": "library", "rated_i_a": "0",
         "overload_factor": "1.25", "ct_current_factor": "1.2", "safety_factor": "1.0"}
    s.update(protection)
    return s


# Relay and fuse settings of the template (manual pickups and times).
SETTINGS = {
    "R-INC": {"protection_type": "ocr", "oc_relay_type": "IDMT", "curve_type": "standard_inverse",
              "pickup_mode": "manual", "I_s_a": "900", "tms": "0.2", "t_grade": "0"},
    "R-F1": {"protection_type": "ocr", "oc_relay_type": "IDMT", "curve_type": "standard_inverse",
             "pickup_mode": "manual", "I_s_a": "400", "tms": "0.15", "t_grade": "0"},
    "R-F2": {"protection_type": "ocr", "oc_relay_type": "IDMT", "curve_type": "standard_inverse",
             "pickup_mode": "manual", "I_s_a": "300", "tms": "0.15", "t_grade": "0"},
    "R-TR2": {"protection_type": "ocr", "oc_relay_type": "DTOC", "pickup_mode": "manual",
              "I_g_a": "130", "t_g": "0.6", "I_gg_a": "650", "t_gg": "0.05"},
    # LV main breaker: long-time Ir 1500 A (extremely inverse), short-time Isd 6000 A / 0.3 s,
    # instantaneous off (I>> = 0).
    "ACB-LV": {"protection_type": "ocr", "oc_relay_type": "IDTOC", "curve_type": "extremely_inverse",
               "pickup_mode": "manual", "I_s_a": "1500", "tms": "1.0", "t_grade": "0",
               "I_g_a": "6000", "t_g": "0.3", "I_gg_a": "0", "t_gg": "0.03"},
    "FU-1": {"protection_type": "fuse", "fuse_type": "Siemens NH-2-250", "rated_i_a": "250"},
    "FU-2": {"protection_type": "fuse", "fuse_type": "Siemens NH-2-315", "rated_i_a": "315"},
}


def payload(fault_type="3ph", case="max", mode="line", sc_line_id="all", fault_bus="", grading="manual",
            sc_fraction=0.5, t_diff=0.3, settings=None, study=None):
    settings = copy.deepcopy(settings or SETTINGS)
    p = {
        "0": {"typ": "ProtectionCoordinationPandaPower", "user_email": "t@e.com", "fault_type": fault_type,
              "frequency": "50", "case": case, "fault_location_mode": mode, "fault_bus_id": fault_bus,
              "sc_line_id": sc_line_id, "sc_fraction": sc_fraction, "grading_mode": grading,
              "curve_type": "standard_inverse", "t_diff": t_diff, "t_g": 0.5, "t_gg": 0.07, "tms": 1.0,
              "t_grade": 0.5, "overload_factor": 1.25, "ct_current_factor": 1.2, "safety_factor": 1.0,
              **(study or {})},
        "1": {"typ": "External Grid0", "name": "mxCell_eg", "id": "eg", "bus": "mxCell_110 kV busbar", "vm_pu": "1",
              "va_degree": "0", "s_sc_max_mva": "3000", "s_sc_min_mva": "2000", "rx_max": "0.1",
              "rx_min": "0.1", "r0x0_max": "0.1", "x0x_max": "1.0", "r0x0_min": "0.1",
              "x0x_min": "1.0", "in_service": "true", "userFriendlyName": "Grid 110 kV"},
        "2": bus(0, "110 kV busbar", 110),
        "3": bus(1, "20 kV busbar", 20),
        "4": bus(2, "RMU F1", 20),
        "5": bus(3, "RMU F2", 20),
        "6": bus(4, "LV main switchboard", 0.4),
        "7": bus(5, "MCC-1", 0.4),
        "8": bus(6, "Workshop board", 0.4),
        "9": transformer(0, "TR1 110/20 kV", "110 kV busbar", "20 kV busbar", 25, 110, 20, 12, 0.4, 18, 0.05,
                         "YNd", 330),
        "10": transformer(1, "TR2 20/0.4 kV", "RMU F1", "LV main switchboard", 1, 20, 0.4, 6, 1.05, 1.4, 0.25,
                          "Dyn", 150),
        "11": line(0, "Feeder F1", "20 kV busbar", "RMU F1", 4, 0.122, 0.112, 304, 0.421, 0.49, 0.37, 304),
        "12": line(1, "Feeder F2", "20 kV busbar", "RMU F2", 6, 0.206, 0.116, 250, 0.319, 0.58, 0.38, 250),
        "13": line(2, "Cable MCC-1", "LV main switchboard", "MCC-1", 0.06, 0.208, 0.08, 261, 0.27, 0.832, 0.32,
                   261, endtemp="160"),
        "14": line(3, "Cable workshop", "LV main switchboard", "Workshop board", 0.1, 0.125, 0.08, 300, 0.364,
                   0.5, 0.32, 300, endtemp="160"),
        "15": load(0, "F2 loads", "RMU F2", 3.0, 1.0),
        "16": load(1, "MCC-1 load", "MCC-1", 0.15, 0.06),
        "17": load(2, "Workshop load", "Workshop board", 0.18, 0.06),
        "20": switch(0, "R-INC", "20 kV busbar", "TR1 110/20 kV", "t", settings["R-INC"]),
        "21": switch(1, "R-F1", "20 kV busbar", "Feeder F1", "l", settings["R-F1"]),
        "22": switch(2, "R-F2", "20 kV busbar", "Feeder F2", "l", settings["R-F2"]),
        "23": switch(3, "R-TR2", "RMU F1", "TR2 20/0.4 kV", "t", settings["R-TR2"]),
        "24": switch(4, "ACB-LV", "LV main switchboard", "TR2 20/0.4 kV", "t", settings["ACB-LV"]),
        "25": switch(5, "FU-1", "LV main switchboard", "Cable MCC-1", "l", settings["FU-1"]),
        "26": switch(6, "FU-2", "LV main switchboard", "Cable workshop", "l", settings["FU-2"]),
    }
    return p


def solve(p):
    """POST the payload to the Flask app like the browser does (keys in numeric order)."""
    import app  # noqa: E402  (imported late: slow, and only needed to solve)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = app.app.test_client().post("/", data=json.dumps(p), content_type="application/json",
                                              headers={"Accept-Encoding": "gzip"})
    assert response.status_code == 200, response.data[:400]
    body = response.data
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    return json.loads(body)
