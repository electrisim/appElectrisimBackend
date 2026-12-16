"""Protection Coordination checks on the 110/20/0.4 kV template network.

What this locks in:
  1. The template settings are coordinated: every pair keeps its margin over the whole shared
     current range, every fault is cleared by the device nearest to it, verdict "pass".
  2. An incomer that trips before its feeder relay (R-INC TMS 0.1) is reported, with the TMS
     that fixes it. The old check compared only relays at different bus distances and missed it.
  3. A crossing in the overload range (HV definite-time relay against the LV breaker's
     long-time curve) is found by the range check, although every single fault looks fine.
  4. Automatic pickups + automatic grading on a network with transformers give a coordinated
     result (pandapower's own grading failed there, and auto pickups stayed at 0 A).
  5. Earth faults in the isolated 20 kV network are a warning about earthing, a fault on the
     source busbar is outside the study.
  6. Equipment data: cable I_th,1s from IEC 60949 and transformer through-fault current
     from IEC 60076-5; fuses above their last curve point clear in the curve's shortest time.

Run with ``python samples/test_protection_coordination_checks.py``.
"""
from __future__ import annotations

import copy
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from protection_example_network import SETTINGS, payload, solve  # noqa: E402


def pairs_by_name(data):
    return {(p["downstream"], p["upstream"]): p for p in data["coordination"]["pairs"]}


def assessments(data):
    return [sc["assessment"] for sc in data["scenarios"] if sc.get("assessment")]


def main() -> None:
    # 1. Template settings: coordinated.
    data = solve(payload())
    assert not data.get("error"), data.get("error")
    coord = data["coordination"]
    assert coord["verdict"]["status"] == "pass", coord["verdict"]
    assert coord["verdict"]["n_pairs"] == 6 and coord["verdict"]["n_pairs_ok"] == 6, coord["pairs"]
    nearest = {"Feeder F1": "R-F1", "Feeder F2": "R-F2", "Cable MCC-1": "FU-1", "Cable workshop": "FU-2"}
    for a in assessments(data):
        line = a["fault"].replace("Fault on ", "").split(" at ")[0]
        assert a["status"] == "ok" and a["cleared_by"] == nearest[line], a
    acb = pairs_by_name(data)[("ACB-LV", "R-TR2")]
    assert acb["min_margin_s"] >= 0.3 - 1e-6, acb
    fuse_rows = [t for sc in data["scenarios"] for t in sc["trip"] if t.get("is_fuse") and t.get("tripped")]
    assert fuse_rows and all(t["t_trip_s"] > 0 and t.get("beyond_curve") for t in fuse_rows), fuse_rows
    print("template settings: verdict pass, 6/6 pairs, every fault cleared by the nearest device")

    # 2. Incomer faster than the feeder relay.
    s = copy.deepcopy(SETTINGS)
    s["R-INC"]["tms"] = "0.1"
    data = solve(payload(settings=s))
    pair = pairs_by_name(data)[("R-F1", "R-INC")]
    assert pair["status"] == "fail" and pair["min_margin_s"] < 0, pair
    assert "TMS ≥" in pair.get("suggestion", ""), pair
    f1 = next(a for a in assessments(data) if "Feeder F1" in a["fault"])
    assert f1["status"] == "miscoordinated" and f1["cleared_by"] == "R-INC", f1
    assert any(m["backup_user_friendly_name"] == "R-INC" for m in data["miscoordination"]), data["miscoordination"]
    print(f"R-INC TMS 0.1: miscoordination found, suggestion '{pair['suggestion']}'")

    # 3. Overload-range crossing that no single fault shows.
    s = copy.deepcopy(SETTINGS)
    s["R-TR2"]["I_g_a"] = "50"
    s["ACB-LV"]["I_g_a"] = "6000"
    data = solve(payload(settings=s))
    pair = pairs_by_name(data)[("ACB-LV", "R-TR2")]
    assert pair["status"] == "fail" and pair["at_downstream_current_a"] < 6000, pair
    assert all(a["status"] == "ok" for a in assessments(data)), [a["status"] for a in assessments(data)]
    assert data["coordination"]["verdict"]["status"] == "fail"
    print(f"R-TR2 I> 50 A: crossing at {pair['at_downstream_current_a']:.0f} A on the LV side "
          f"(margin {pair['min_margin_s']:.2f} s), every single fault still looked fine")

    # 4. Automatic pickups and grading.
    s = copy.deepcopy(SETTINGS)
    for name in ("R-INC", "R-F1", "R-F2", "R-TR2", "ACB-LV"):
        s[name]["pickup_mode"] = "auto"
    data = solve(payload(settings=s, grading="auto"))
    coord = data["coordination"]
    assert coord["verdict"]["status"] == "pass", (coord["verdict"], coord["pairs"], coord["setting_notes"])
    devices = {d["user_friendly_name"]: d["settings"] for d in data["devices"]}
    assert devices["ACB-LV"]["I_g_a"] > devices["ACB-LV"]["I_s_a"] > 0, devices["ACB-LV"]
    assert 29 < devices["R-TR2"]["I_g_a"] < devices["R-TR2"]["I_gg_a"], devices["R-TR2"]
    assert all(d["engine"] == "pandapower" for d in data["attach_summaries"]), data["attach_summaries"]
    assert any("I> raised" in n for n in coord["setting_notes"]), coord["setting_notes"]
    print("automatic pickups + grading: verdict pass; " +
          "; ".join(n for n in coord["setting_notes"] if "graded over" in n))

    # 5. Earth faults in the isolated 20 kV network; fault on the 110 kV source busbar.
    data = solve(payload(fault_type="1ph", mode="bus", fault_bus="all"))
    coord = data["coordination"]
    assert coord["verdict"]["n_errors"] == 0 and coord["verdict"]["status"] == "warnings", coord["verdict"]
    by_status = {}
    for a in assessments(data):
        by_status.setdefault(a["status"], []).append(a)
    assert len(by_status.get("earth_fault_low", [])) == 3, list(by_status)
    assert all(a["fault_current_a"] < 100 for a in by_status["earth_fault_low"])
    assert len(by_status.get("source", [])) == 1 and coord["verdict"]["n_faults"] == 6, coord["verdict"]
    print(f"1ph: 20 kV earth-fault current {by_status['earth_fault_low'][0]['fault_current_a']:.0f} A -> warning; "
          f"110 kV source busbar outside the study")

    # 6. Equipment withstand data.
    data = solve(payload())
    eq = {e["name"]: e for e in data["equipment"]}
    cable = eq["Cable MCC-1"]
    assert abs(cable["i_th_1s_a"] - 2065.0 / 0.208) < 1.0, cable  # PVC (160 °C), IEC 60949 adiabatic
    tr2 = eq["TR2 20/0.4 kV"]
    in_hv = 1000.0 / (3 ** 0.5 * 20.0)
    assert abs(tr2["isc_a"] - in_hv * 100 / 6) < 1.0, tr2  # IEC 60076-5: In x 100 / uk for 2 s
    assert abs(tr2["inrush"]["i_a"] - 12 * in_hv) < 1.0, tr2
    print(f"equipment: Cable MCC-1 I_th,1s = {cable['i_th_1s_a']:.0f} A, TR2 Isc = {tr2['isc_a']:.0f} A (HV), "
          f"inrush {tr2['inrush']['i_a']:.0f} A")
    print("ok")


if __name__ == "__main__":
    main()
