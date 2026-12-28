"""Arc flash above 15 kV (Ralph Lee method) is reported in cal/cm2, not J/cm2.

The Lee equation of IEEE 1584-2002, E = 2.142e6 * V * Ibf * t / D^2 (kV, kA, s, mm), gives J/cm2.
arcflash_electrisim used that constant and reported the result as cal/cm2, and solved the boundary
for 1.2 cal/cm2 with it. Above 15 kV the incident energy came out 4.184 times too high and the
arc-flash boundary sqrt(4.184) = 2.05 times too far.

Hand calculation for 33 kV, 20 kA, 0.2 s at 1829 mm (72 in):
* 2.142e6 * 33 * 20 * 0.2 / 1829^2 = 84.52 J/cm2 = 20.20 cal/cm2
* boundary = sqrt(2.142e6 / 4.184 * 33 * 20 * 0.2 / 1.2) = 7504 mm

Run with ``python samples/test_arc_flash_lee_units.py``.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandapower as pp  # noqa: E402

import arcflash_electrisim as af  # noqa: E402

CASE = dict(ibf_ka=20.0, voc_kv=33.0, working_distance_mm=1829.0, clearing_time_s=0.2)


def close(actual, expected, rel=1e-3):
    return abs(actual - expected) <= rel * abs(expected)


def test_hand_calculation():
    energy, boundary = af._ralph_lee(**CASE)
    assert close(energy, 20.20), f"incident energy {energy:.2f}, expected 20.20 cal/cm2"
    assert close(boundary, 7504), f"boundary {boundary:.0f}, expected 7504 mm"


def test_matches_the_inch_form_of_nfpa_70e():
    # E = 793 * F * V * t / D^2 in cal/cm2, D in inches. The published 793 has three digits.
    energy, _ = af._ralph_lee(**CASE)
    in_inches = 793 * 20.0 * 33.0 * 0.2 / (1829.0 / 25.4) ** 2
    assert close(energy, in_inches, rel=2e-3), f"{energy:.3f} against {in_inches:.3f} cal/cm2"


def test_energy_at_the_boundary_is_1_2_cal():
    for v, i, t in ((20.0, 5.0, 0.1), (33.0, 20.0, 0.2), (110.0, 31.5, 0.5)):
        _, boundary = af._ralph_lee(i, v, 455.0, t)
        at_boundary, _ = af._ralph_lee(i, v, boundary, t)
        assert close(at_boundary, 1.2, rel=1e-9), f"{v} kV: {at_boundary} cal/cm2 at the boundary"


def test_study_reports_the_corrected_values():
    """Through the study itself: a 33 kV bus with 20 kA, feeding 0.48 kV switchgear."""
    net = pp.create_empty_network(f_hz=50)
    hv = pp.create_bus(net, 33.0, name="HV")
    lv = pp.create_bus(net, 0.48, name="LV")
    pp.create_ext_grid(net, hv, s_sc_max_mva=3 ** 0.5 * 33.0 * 20.0, rx_max=0.1)
    pp.create_transformer_from_parameters(
        net, hv_bus=hv, lv_bus=lv, sn_mva=1.5, vn_hv_kv=33.0, vn_lv_kv=0.48,
        vkr_percent=1.0, vk_percent=6.0, pfe_kw=0.0, i0_percent=0.0)
    out = json.loads(af.arcflash(net, {"working_distance_mm": 1829, "conductor_gap_mm": 32,
                                       "clearing_time_s": 0.2}))
    assert not out.get("error"), out
    rows = {r["name"]: r for r in out["arc_flash"]}

    high = rows["HV"]
    assert high["method"] == "RalphLee", high
    assert close(high["ikss_ka"], 20.0), high
    assert close(high["incident_energy_cal_cm2"], 20.20), high
    assert close(high["arc_flash_boundary_mm"], 7504), high
    assert high["ppe_category"] == "3", high  # 8 to 25 cal/cm2; it said "Dangerous" (84.5)

    # Up to 15 kV the IEEE 1584-2018 library converts its own units: compare with the library.
    low = rows["LV"]
    assert low["method"] == "IEEE1584-2018", low
    cubicle = af.Cubicle(V_oc=0.48 * af.kV, EC="VCB", G=32 * af.mm, D=1829 * af.mm,
                         height=508 * af.mm, width=508 * af.mm, depth=508 * af.mm)
    full = af.Calculation(cubicle, low["ikss_ka"] * af.kA, "full")
    full.calculate_I_arc()
    full.calculate_E_AFB(200 * af.ms)
    assert close(low["incident_energy_cal_cm2"], float(full.E.to(af.cal_per_sq_cm).magnitude)), low


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e}")
    sys.exit(1 if failed else 0)
