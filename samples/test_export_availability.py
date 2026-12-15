"""Availability of the offshore wind export system (Dz.U. 2022 poz. 1257, chapter 3, and the TSO's
verification procedure of the design availability).

The method of the TSO procedure, for a generation of 100 % of the connection capacity:
    MTBF = 1 / FR                                       [years]
    AOD  = (1 - MTBF*8760 / (MTBF*8760 + MTTR*24)) * 8760    [h per device and year]
    EOD  = AOD * CDF
    FCU  = count * EOD / 8760 * 100                     [%]
    design availability = 100 - sum(FCU)
Criterion 1: availability >= 98.84 % (two or more export cables) or 96.80 % (one export cable).
Criterion 2: availability + FCU of the export cable line >= 99 % or 98 %.

The network part runs on the 450 MW offshore wind fixture (one 275 kV export cable, 90 km offshore and
10 km onshore, a 400/275 kV transformer and a 5 km 400 kV cable to the connection point).

Run with ``python samples/test_export_availability.py``.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FIXTURES = os.path.join(ROOT, "samples", "fixtures")

import app  # noqa: E402
import export_availability_electrisim as ea  # noqa: E402

CLIENT = app.app.test_client()
_CACHE = {}


def _aod(fr, mttr_days):
    mtbf_h = 1.0 / fr * 8760.0
    return (1.0 - mtbf_h / (mtbf_h + mttr_days * 24.0)) * 8760.0


def _fixture():
    with open(os.path.join(FIXTURES, "study_offshore_wind_statcom.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _payload(data=None, **params):
    data = data if data is not None else _fixture()
    key = next(k for k, v in data.items() if isinstance(v, dict) and "PowerFlowPandaPower" in str(v.get("typ", "")))
    study = {"typ": "OffshoreExportAvailability Parameters", "frequency": "50", "user_email": "t@e.com"}
    study.update(params)
    data[key] = study
    return data


def _post(data=None, **params):
    body = _payload(data, **params)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = CLIENT.post("/", json=body)
    assert response.status_code == 200, response.get_data(as_text=True)[:300]
    text = response.get_data(as_text=True)
    return json.loads(text), text


def _base():
    if "base" not in _CACHE:
        _CACHE["base"] = _post()
    return _CACHE["base"]


# ---------------------------------------------------------------------------- the TSO formulas
def test_aod_and_fcu_follow_the_tso_formulas():
    for key in ("sea_cable", "sl_trafo", "sl_hv_switchgear", "sm_cb", "land_joint", "ppsl_termination"):
        fr, mttr = ea.TSO_DATA[key][0], ea.TSO_DATA[key][1]
        assert abs(ea.aod_hours(fr, mttr) - _aod(fr, mttr)) < 1e-9, key
        assert abs(ea.mtbf_years(fr) - 1.0 / fr) < 1e-9
    # worked values with the TSO reference data
    assert abs(ea.aod_hours(0.000377, 65.0) - 0.5881) < 1e-4          # offshore export cable, per km
    assert abs(ea.aod_hours(0.006, 93.2) - 13.4003) < 1e-4            # onshore substation transformer
    assert abs(ea.aod_hours(0.0046, 42.6) - 4.7005) < 1e-4            # onshore switchgear (busbar section)
    assert abs(ea.aod_hours(0.003, 61.5) - 4.4258) < 1e-4             # circuit breaker at the offshore substation
    # FCU = count * AOD * CDF / 8760 * 100
    assert abs(ea.fcu_percent(90, 0.000377, 65.0, 1.0) - 90 * _aod(0.000377, 65.0) / 87.6) < 1e-12
    assert abs(ea.fcu_percent(2, 0.006, 93.2, 0.5) - 2 * _aod(0.006, 93.2) * 0.5 / 87.6) < 1e-12
    # no data: the device does not count
    assert ea.aod_hours(None, 10.0) == 0.0 and ea.aod_hours(0.01, None) == 0.0


def test_criteria_and_loss_limits():
    # criterion 1: 23 years at the base level and twice at the lowered level of section 20
    assert abs(ea.criterion1_limit(True) - 98.84) < 1e-9
    assert abs(ea.criterion1_limit(False) - 96.80) < 1e-9
    assert ea.criterion2_limit(True) == 99.0 and ea.criterion2_limit(False) == 98.0
    # section 24: the smaller of 2/3 of the connection capacity (more than one connection) and 1100 MW
    assert abs(ea.loss_limit_mw(900.0, True) - 600.0) < 1e-9
    assert ea.loss_limit_mw(2000.0, True) == 1100.0
    assert ea.loss_limit_mw(900.0, False) == 1100.0


def test_assess_adds_the_export_cable_back_for_criterion_two():
    rows = [{"fcu": 0.9, "export_cable": True}, {"fcu": 0.4, "export_cable": False}]
    out = ea.assess(rows, multi=True)
    assert abs(out["availability_percent"] - 98.7) < 1e-9
    assert abs(out["partial_availability_percent"] - 99.6) < 1e-9
    assert not out["criterion1"]["pass"] and out["criterion2"]["pass"] and not out["positive"]
    out = ea.assess(rows, multi=False)
    assert out["criterion1"]["pass"] and out["criterion2"]["pass"] and out["positive"]


def test_cigre_values_follow_the_voltage_class():
    fr, mttr, src, _ = ea.cigre_value("land_cable", "275")
    assert (fr, mttr) == (0.00229, 13.1) and "815" in src and "as published" in src
    fr, mttr, _, _ = ea.cigre_value("land_cable", "400")
    assert (fr, mttr) == (0.000511, 23.8)
    fr, mttr, _, _ = ea.cigre_value("land_cable", "132")
    assert (fr, mttr) == (0.000199, 33.9)
    assert ea.cigre_value("sea_cable", "275")[:2] == (0.00103, 105.0)
    assert ea.cigre_value("sl_trafo", "400")[0] == 0.0038
    assert ea.cigre_value("sl_trafo", "220")[0] == 0.0029
    assert ea.cigre_value("sm_cb", "275")[0] == 0.000679
    # a device without reference data keeps no value in the TSO set
    # the STATCOM and its coupling transformer: the same Electrisim defaults in every data set
    for ds in ("tso", "cigre", "lowest"):
        assert ea.failure_data("statcom", "275", ds)[:2] == (0.063, 0.25)
        assert ea.failure_data("statcom_trafo", "275", ds)[:2] == (0.024, 90.0)


def test_lowest_data_set_takes_the_lower_failure_rate_with_its_own_repair_time():
    # onshore cable 275 kV: the TSO 0.00067/45 d is lower than CIGRE 0.00229/13.1 d (TB 815 Table 10a as published)
    assert ea.failure_data("land_cable", "275", "lowest")[:2] == (0.00067, 45.0)
    # at 275 kV every part of the export cable line keeps the TSO values: CIGRE is higher or the same
    for key, (_, _, _, export_cable) in ea.DEVICE_TYPES.items():
        if export_cable:
            assert ea.failure_data(key, "275", "lowest")[:2] == ea.TSO_DATA[key][:2], key
    # offshore cable: the TSO 0.000377/65 d is lower than CIGRE 0.00103/105 d
    assert ea.failure_data("sea_cable", "275", "lowest")[:2] == (0.000377, 65.0)
    # the same failure rate in both sets: the shorter repair time (offshore joint: TSO 65 d, CIGRE 105 d)
    assert ea.failure_data("sea_joint", "275", "lowest")[:2] == (0.000266, 65.0)
    for key in ea.TSO_DATA:
        fr = ea.failure_data(key, "275", "lowest")[0]
        assert fr == min(ea.TSO_DATA[key][0], ea.cigre_value(key, "275")[0]), key


def test_expected_energy_availability():
    base = ea.energy_availability([], 9.5, 2.2, 3.0, 11.0, 25.0)
    assert abs(base["dp_expected_percent"] - 100.0) < 1e-12
    assert 0.4 < base["capacity_factor"] < 0.7
    # a device that takes the whole output loses only the quarter-hours with wind
    row = {"count": 1, "fr": 0.006, "mttr": 93.2, "cdf": 1.0}
    q = _aod(0.006, 93.2) / 8760.0
    out = ea.energy_availability([row], 9.5, 2.2, 3.0, 11.0, 25.0)
    expect = 100.0 - 100.0 * q * (1.0 - out["time_without_output_percent"] / 100.0)
    assert abs(out["dp_expected_percent"] - expect) < 1e-9
    # a device that takes half the capability loses less than half of that
    half = ea.energy_availability([dict(row, cdf=0.5)], 9.5, 2.2, 3.0, 11.0, 25.0)
    assert 100.0 - half["dp_expected_percent"] < 0.5 * (100.0 - out["dp_expected_percent"])


# ---------------------------------------------------------------------------- the 450 MW fixture
def test_offshore_fixture_device_list_and_result():
    out, text = _base()
    assert out.get("study") == "export_availability", out
    assert "PSE" not in text                       # the TSO is called the TSO in every text
    s = out["summary"]
    assert s["export_cables"] == 1 and s["multi"] is False
    assert s["poc"].startswith("Bus - 400 kV")
    assert s["intact_status"] == "full" and abs(s["p_intact_mw"] - 450.0) < 1e-6
    # the export system starts at the HV side of the offshore substation transformers, found automatically
    assert s["export_kv"] == 275 and s["export_kv_source"] == "automatic", s
    assert s["limits"]["loading_lines"] == 100.0 and s["limits"]["loading_trafos"] == 130.0
    assert s["cdf_basis"] == "capability" and s["data_set"] == "tso"
    # the TSO's substation at the connection point: no busbar, bay or circuit breaker of it is counted
    poc_label = s["poc"]
    assert all(poc_label not in r["comment"] for r in out["devices"]), [r["comment"] for r in out["devices"] if poc_label in r["comment"]]
    assert [x["counted"] for x in out["substations"] if x["role"] == "poc"] == [False]
    # a STATCOM counts with its coupling transformer, both with the STATCOM's CDF
    st = [r for r in out["devices"] if r["key"] in ("statcom", "statcom_trafo")]
    assert {r["key"] for r in st} == {"statcom", "statcom_trafo"} and len({r["cdf"] for r in st}) == 1, st
    assert s["intact_q_reached"] is True and abs(s["intact_q_export_mvar"]) <= 2.0
    assert abs(s["criterion1"]["limit"] - 96.80) < 1e-9 and abs(s["criterion2"]["limit"] - 98.0) < 1e-9
    # the TSO matrix: one export cable 90 km offshore and 10 km onshore
    by_key = {}
    for r in out["devices"]:
        by_key.setdefault(r["key"], []).append(r)
    assert abs(sum(r["count"] for r in by_key["sea_cable"]) - 90.0) < 1e-6
    assert abs(sum(r["count"] for r in by_key["land_cable"]) - 10.0) < 1e-6
    assert sum(r["count"] for r in by_key["land_joint"]) == 30      # 10 sections of 1 km: 9 bays + transition
    assert sum(r["count"] for r in by_key["sea_termination"]) == 3
    assert all(r["cdf"] == 1.0 for r in by_key["sea_cable"])        # one export cable: its loss is total
    assert all(r["export_cable"] for r in by_key["sea_cable"] + by_key["land_joint"])
    # each FCU follows the formula with the row's own data
    for r in out["devices"]:
        assert abs(r["fcu"] - ea.fcu_percent(r["count"], r["fr"], r["mttr"], r["cdf"])) < 1e-9, r["device"]
    total = sum(r["fcu"] for r in out["devices"])
    assert abs(s["availability_percent"] - (100.0 - total)) < 1e-9
    assert 97.5 < s["availability_percent"] < 98.6, s["availability_percent"]
    assert s["criterion1"]["pass"] and s["criterion2"]["pass"] and s["positive"]
    # a STATCOM out: the turbines hold Q = 0 and the plant keeps its output
    statcom = next(c for c in out["cases"] if c["label"].startswith("STATCOM"))
    assert statcom["status"] == "full" and statcom["cdf"] == 0.0
    # the reactor at the offshore end out: the turbines absorb the charging it took, within their voltage
    # limits, and the plant keeps its output
    reactor = next(c for c in out["cases"] if "Fixed Shunt Reactor" in c["label"])
    assert reactor["status"] == "full" and reactor["cdf"] == 0.0, reactor
    assert reactor["groups"] and reactor["groups"][0]["turbine_q_mvar"] < -5.0, reactor
    assert reactor["vm_min_pu"] >= 0.9 - 5e-4
    # section 24 with one connection: 1100 MW
    assert out["loss_check"]["limit_mw"] == 1100.0 and out["loss_check"]["pass"]
    assert out["energy"]["dp_expected_percent"] > s["availability_percent"]
    assert s["seconds"] < 120


def test_without_turbine_reactive_support_the_reactor_outage_costs_export():
    out, _ = _post(turbine_q_relief="false", energy_estimate="false")
    reactor = next(c for c in out["cases"] if "Fixed Shunt Reactor" in c["label"])
    # the STATCOM alone cannot take the reactor's share: the onshore cable limits the export a little
    assert reactor["status"] == "curtailed" and 0.0 < reactor["cdf"] < 0.15, reactor
    assert out["summary"]["availability_percent"] < _base()[0]["summary"]["availability_percent"]
    assert any("reactive" in a.lower() and "turbines" in a.lower() for a in out["assumptions"])
    assert out["summary"]["turbine_q_relief"] is False and out["summary"]["q_target_condition"] is True


def test_cigre_data_set_and_reactive_power_target():
    out, _ = _post(data_set="cigre", q_mode="value", q_poc_mvar="-40", energy_estimate="false")
    s = out["summary"]
    assert s["data_set"] == "cigre" and out["energy"] is None
    sea = next(r for r in out["devices"] if r["key"] == "sea_cable")
    assert (sea["fr"], sea["mttr"]) == (0.00103, 105.0) and (sea["tso_fr"], sea["tso_mttr"]) == (0.000377, 65.0)
    assert s["intact_q_reached"] is True and abs(s["intact_q_export_mvar"] + 40.0) <= 2.0, s
    base = _base()[0]["summary"]
    assert abs(s["availability_percent"] - base["availability_percent"]) > 0.05


def test_mv_breaker_of_a_three_winding_onshore_transformer():
    # the onshore 400/275/15 kV transformer feeds the auxiliary supply (15/0.4 kV) from its 15 kV winding: that
    # winding's circuit breaker sits in the transformer's protection zone and counts with the transformer's CDF
    out, _ = _base()
    mv = [r for r in out["devices"] if r["key"] == "sl_mv_cb"]
    assert len(mv) == 1 and mv[0]["kv"] == 15 and mv[0]["count"] == 1, mv
    trafo = next(r for r in out["devices"] if r["key"] == "sl_trafo")
    assert mv[0]["cdf"] == trafo["cdf"] == 1.0 and mv[0]["outages"] == trafo["outages"], (mv, trafo)
    assert (mv[0]["fr"], mv[0]["mttr"]) == ea.TSO_DATA["sl_lv_cb"][:2]
    # without the auxiliary supply the winding has no breaker to count
    data = _fixture()
    for k in [k for k, v in data.items() if isinstance(v, dict) and v.get("hv_bus") == "mxCell_9690"
              and str(v.get("typ", "")).startswith("Transformer")]:
        del data[k]
    out2, _ = _post(data, energy_estimate="false")
    assert "error" not in out2, out2
    assert not [r for r in out2["devices"] if r["key"] == "sl_mv_cb"]


def test_loading_limits_of_lines_and_transformers():
    out, _ = _post(max_loading_lines="80", max_loading_trafos="150", energy_estimate="false")
    s = out["summary"]
    assert s["limits"]["loading_lines"] == 80.0 and s["limits"]["loading_trafos"] == 150.0
    assert s["intact_status"] == "curtailed" and s["p_intact_mw"] < 450.0, s
    assert s["intact_max_loading_percent"] <= 80.0 + 1e-6 and "limit 80 %" in s["intact_detail"], s
    # an older dialog sends one limit for both
    old, _ = _post(max_loading_percent="80", energy_estimate="false")
    assert old["summary"]["limits"]["loading_lines"] == 80.0 and old["summary"]["limits"]["loading_trafos"] == 80.0


def test_cdf_against_the_connection_capacity():
    cap, _ = _post(max_loading_lines="80", energy_estimate="false")
    con, _ = _post(max_loading_lines="80", energy_estimate="false", cdf_basis="connection")
    sc, sn = cap["summary"], con["summary"]
    assert sn["cdf_basis"] == "connection" and sn["p_cdf_mw"] == sn["p_ref_mw"] == 450.0
    assert abs(sc["p_intact_mw"] - sn["p_intact_mw"]) < 1e-6 and sc["p_intact_mw"] < 450.0
    floor = 1.0 - sn["p_intact_mw"] / 450.0
    # every outage counts at least the shortfall of the intact system against the connection capacity
    assert all(c["cdf"] >= floor - 1e-6 for c in con["cases"]), [(c["label"], c["cdf"]) for c in con["cases"]]
    assert all(r["cdf"] >= floor - 1e-6 for r in con["devices"] if r["count"] > 0)
    assert sn["availability_percent"] < sc["availability_percent"] - 0.01, (sn["availability_percent"], sc["availability_percent"])
    assert any("connection capacity" in w for w in con["warnings"]), con["warnings"]


def test_lowest_data_set_and_entered_export_voltage():
    out, _ = _post(data_set="lowest", export_kv="275", energy_estimate="false")
    s = out["summary"]
    assert s["data_set"] == "lowest" and s["export_kv"] == 275 and s["export_kv_source"] == "entered in the dialog"
    land = next(r for r in out["devices"] if r["key"] == "land_cable")
    assert (land["fr"], land["mttr"]) == (0.00067, 45.0), land
    assert s["availability_percent"] > _base()[0]["summary"]["availability_percent"]
    assert all("lowest" in d for d in out["data_sets"].values())


def test_two_export_cables_share_the_export():
    data = _fixture()
    names = ("Onshore Cable", "Offshore 275kV")
    for v in data.values():
        if isinstance(v, dict) and str(v.get("typ", "")).startswith("Line") \
                and any(n in str(v.get("userFriendlyName", "")) for n in names):
            v["parallel"] = 2
    out, _ = _post(data)
    s = out["summary"]
    assert s["multi"] is True and s["export_cables"] == 2
    # two cables charge twice as much with the same reactors: Q = 0 at the connection point cannot be held even
    # with all devices in service, so the study warns and lets only the loading and voltage limits decide
    assert s["q_target_condition"] is False and s["intact_status"] == "full", s
    assert any("cannot be held" in w for w in out["warnings"]), out["warnings"]
    assert abs(s["criterion1"]["limit"] - 98.84) < 1e-9 and s["criterion2"]["limit"] == 99.0
    cable = [c for c in out["cases"] if c["label"].startswith("Export cable")]
    # one circuit out: the other carries the whole output (the transformer is the most loaded element)
    assert cable and all(c["kind"] == "circuit" and c["status"] == "full" and c["cdf"] == 0.0 for c in cable), cable
    assert all("one circuit" in c["label"] for c in cable)
    sea = [r for r in out["devices"] if r["key"] == "sea_cable"]
    assert abs(sum(r["count"] for r in sea) - 180.0) < 1e-6
    # section 24 with two connections: 2/3 of 450 MW; a busbar outage loses everything
    assert abs(out["loss_check"]["limit_mw"] - 300.0) < 1e-6 and not out["loss_check"]["pass"]


def test_double_busbar_keeps_the_switchgear_out_of_the_sum():
    out, _ = _post(sl_busbar="double", sm_busbar="double", energy_estimate="false")
    # the busbar systems: the bays move to the healthy system, so a busbar outage costs no export
    # (rows with the same device and CDF are merged, so a bay that costs nothing can share the busbar's row)
    busbars = [r for r in out["devices"] if r["key"] in ("sl_hv_switchgear", "sl_lv_switchgear", "sm_switchgear")
               and "double busbar" in r["comment"]]
    assert {r["key"] for r in busbars} == {"sl_hv_switchgear", "sl_lv_switchgear", "sm_switchgear"}, busbars
    assert all(r["cdf"] == 0.0 and r["count"] >= 2.0 for r in busbars), busbars
    # offshore the TSO procedure also counts the switchgear of each bay, with the bay's CDF
    bays = [r for r in out["devices"] if r["key"] == "sm_switchgear" and r["outages"]]
    assert bays and any(r["cdf"] == 1.0 for r in bays)
    assert out["summary"]["availability_percent"] > _base()[0]["summary"]["availability_percent"]


def test_streamed_run_reports_progress():
    body = _payload(rpc_stream=True, energy_estimate="false")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = CLIENT.post("/", json=body)
        lines = [json.loads(line) for line in response.get_data(as_text=True).splitlines() if line.strip()]
    kinds = [m["type"] for m in lines]
    assert "progress" in kinds and kinds[-1] == "result", kinds
    assert lines[-1]["data"]["study"] == "export_availability"


def test_unknown_connection_point_is_reported():
    out, _ = _post(poc_bus_id="no-such-bus")
    assert "error" in out and "connection point" in out["error"].lower(), out


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("All export system availability tests passed.")
