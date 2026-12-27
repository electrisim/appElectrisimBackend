"""Weak grid connection (CIGRE TB 671): the indices must reproduce the worked examples of the brochure.

- Appendix B, Table B.1: lambda, mu and the voltage rise / fall for SCR 3, X/R 5, pf 0.95, and the
  power at voltage collapse at unity power factor (1.866 p.u.).
- Table 6.2: ESCR, CSCR and WSCR of two plants on one 1000 MVA bus behind 0.15 p.u. (100 MVA base).
- 6.6.1: available fault level 600 MVA and the largest new plant (150 MVA at MSCR 4, 200 MVA at MSCR 3).
- 7.1.6: losing 450 MW with 25 000 MW s of inertia gives 0.45 Hz/s at 50 Hz.
- NERC (2017): WSCR = sum(S"k_i P_i) / (sum P_i)^2, and the largest output that keeps it at a limit.

The network part runs on the offshore wind fixture (450 MW, 66 kV collectors, 100 km 275 kV export):
fault levels must equal pandapower's IEC 60909 results with the turbines switched off, and the composite
SCR must equal the fault level of the two 66 kV buses tied together.

Run with ``python samples/test_weak_grid_connection.py``.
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

import pandapower as pp  # noqa: E402
import pandapower.shortcircuit as sc  # noqa: E402

import app  # noqa: E402
import weak_grid_connection_electrisim as wg  # noqa: E402

CLIENT = app.app.test_client()


def close(a, b, tol):
    return a is not None and abs(a - b) <= tol


# --------------------------------------------------------------------------- closed form
def test_table_b1_voltage_sensitivity():
    r, x = wg.rx_from_scr(3.0, 5.0)
    rows = wg.sensitivity_rows(r, x, 0.95)
    expected = [  # output, mode, lambda, mu, linear, quadratic, exact (TB 671 Table B.1)
        (100, 'export', 0.164, 0.290, 1.164, 1.122, 1.113),
        (100, 'import', -0.040, 0.331, 0.960, 0.905, 0.881),
        (50, 'export', 0.082, 0.145, 1.082, 1.071, 1.068),
        (50, 'import', -0.020, 0.166, 0.980, 0.966, 0.964),
    ]
    for (out, mode, lam, mu, vl, vq, ve) in expected:
        row = next(rw for rw in rows if rw['output_percent'] == out and rw['mode'] == mode)
        assert close(row['lambda'], lam, 0.0015), (out, mode, row)
        assert close(row['mu'], mu, 0.0015), (out, mode, row)
        assert close(row['v_linear'], vl, 0.0015), (out, mode, row)
        assert close(row['v_quadratic'], vq, 0.002), (out, mode, row)
        assert close(row['v_exact'], ve, 0.0015), (out, mode, row)
    assert close(wg.p_max_fixed_pf(r, x, 0.0), 1.866, 0.001)
    # (6.35) at q = 0 is the same point
    assert close(wg.p_max_fixed_q(r, x, 0.0), wg.p_max_fixed_pf(r, x, 0.0), 1e-9)
    # least voltage sensitivity: lambda = 0, so the power factor is X/|Z| (absorbing)
    assert close(wg.optimal_power_factor(r, x), 5 / math.sqrt(26), 1e-9)


def test_rocof_eirgrid():
    assert close(wg.rocof_hz_s(450.0, 25000.0, 0.0, 50.0), 0.45, 1e-9)
    assert close(wg.inertia_needed_mws(450.0, 0.45, 0.0, 50.0), 25000.0, 1e-6)
    assert wg.classify_rocof(0.45) == 'strong' and wg.classify_rocof(1.5) == 'weak' and wg.classify_rocof(2.5) == 'very_weak'


# --------------------------------------------------------------------------- small networks
def test_nerc_wscr_closed_form():
    # two plants: 1000 MVA / 200 MW and 1500 MVA / 300 MW -> (200 000 + 450 000) / 500^2 = 2.6
    assert close(wg.nerc_wscr([(1000.0, 200.0), (1500.0, 300.0)]), 2.6, 1e-12)
    # one plant: WSCR is its SCR, and S / limit is the largest output
    assert close(wg.nerc_wscr([(1000.0, 400.0)]), 2.5, 1e-12)
    assert close(wg.p_max_for_wscr(1000.0, [], 1.5), 1000.0 / 1.5, 1e-9)
    # with a 300 MW neighbour on 1500 MVA: 2 (p + 300)^2 = 1000 p + 450 000 -> p = 320.81 MW
    p = wg.p_max_for_wscr(1000.0, [(1500.0, 300.0)], 2.0)
    assert close(p, (-100.0 + math.sqrt(100.0 ** 2 + 4 * 135000.0)) / 2.0, 1e-9)
    assert close(wg.nerc_wscr([(1000.0, p), (1500.0, 300.0)]), 2.0, 1e-9)
    # neighbours already below the limit on their own leave nothing for this plant
    assert wg.p_max_for_wscr(100.0, [(300.0, 300.0)], 1.5) == 0.0


def _bus_net(s_sc_mva, x_plant_pu=None):
    """1000 MVA bus; the plant either on it or behind a reactance (pu on 100 MVA) as a 110 kV line.

    Lines instead of transformers keep the IEC 60909 transformer correction factor out, so the
    impedances are exactly those of the brochure.
    """
    net = pp.create_empty_network(sn_mva=1.0)
    hv = pp.create_bus(net, 110.0, name='HV')
    pp.create_ext_grid(net, hv, s_sc_max_mva=s_sc_mva, s_sc_min_mva=s_sc_mva, rx_max=0.0, rx_min=0.0)
    mv = hv
    if x_plant_pu is not None:
        mv = pp.create_bus(net, 110.0, name='MV1')
        pp.create_line_from_parameters(net, hv, mv, length_km=1.0, r_ohm_per_km=0.0,
                                       x_ohm_per_km=x_plant_pu * 110.0 ** 2 / 100.0, c_nf_per_km=0.0,
                                       max_i_ka=10.0, endtemp_degree=20.0)
    pp.create_sgen(net, mv, p_mw=100.0, sn_mva=100.0)
    return net, hv, mv


def _ctx(net, poc, unit_bus, nearby):
    units = [{'index': 0, 'bus': unit_bus, 'rating': 100.0, 'collector': unit_bus, 'name': 'WF1', 'cell_id': None}]
    return wg._Ctx(net, poc, units, [unit_bus], nearby, 100.0, None)


def test_table_6_2_escr_cscr_wscr():
    # (P2 [MW], ESCR WF1, ESCR WF2, CSCR, WSCR) from TB 671 Table 6.2 (it prints 6.667 as 6.66)
    expected = [(100, 2.86, 2.86, 2.86, 5.0), (50, 3.33, 4.44, 3.81, 6.67),
                (200, 2.22, 1.67, 1.90, 3.33)]
    for p2, e1, e2, cscr, wscr in expected:
        net, hv, mv = _bus_net(1000.0, 0.15)
        # WF2 on the same HV bus, behind the same 0.15 p.u. on 100 MVA (= 15 % x P2 / 100 on its own rating)
        nearby = [{'key': 1, 'bus': hv, 'mw': float(p2), 'mscr': 3.0, 'x_percent': 15.0 * p2 / 100.0, 'label': 'WF2'}]
        ctx = _ctx(net, hv, mv, nearby)
        st = wg._State(wg._prepare_sc(net, 'min'), 'min', ctx.buses)
        ind = wg._indices(ctx, st)
        assert close(ind['mv']['escr_min'], e1, 0.006), (p2, ind['mv'])
        assert close(ind['multi']['plants'][1]['escr_mv'], e2, 0.006), (p2, ind['multi'])
        assert close(ind['mv']['cscr'], cscr, 0.006), (p2, ind['mv'])
        assert close(ind['multi']['wscr'], wscr, 0.006), (p2, ind['multi'])
        # with the turbines at the MV bus the turbine-level ESCR is the MV ESCR
        assert close(ind['wtg']['escr_min'], e1, 0.006)


def test_available_fault_level_6_6_1():
    net, hv, _mv = _bus_net(1000.0)
    nearby = [{'key': 1, 'bus': hv, 'mw': 100.0, 'mscr': 4.0, 'x_percent': 15.0, 'label': 'Existing WPP'}]
    ctx = _ctx(net, hv, hv, nearby)
    st = wg._State(wg._prepare_sc(net, 'min'), 'min', ctx.buses)
    for mscr, cap in ((4.0, 150.0), (3.0, 200.0)):
        out = wg._allocation(ctx, st, mscr)
        assert close(out['before'][0]['sg_mva'], 1000.0, 0.01), out['before']
        assert close(out['before'][0]['afl_mva'], 600.0, 0.1), out['before']
        assert close(out['max_capacity_mva'], cap, 0.2), out


# --------------------------------------------------------------------------- offshore wind model
def _fixture():
    with open(os.path.join(FIXTURES, "study_offshore_wind_statcom.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _fixture_with_second_statcom():
    """The offshore fixture with a twin of its 200 Mvar STATCOM on the same 275 kV bus."""
    data = _fixture()
    ssc = next(v for v in data.values() if isinstance(v, dict) and str(v.get("typ", "")).startswith("SSC"))
    twin = copy.deepcopy(ssc)
    twin.update(id=f"{ssc.get('id')}-twin", name=f"{ssc.get('name')}_twin", userFriendlyName="SSC twin")
    data[str(max(int(k) for k in data if str(k).isdigit()) + 1)] = twin
    return data


def _post(data=None, **params):
    data = data if data is not None else _fixture()
    key = next(k for k, v in data.items() if isinstance(v, dict) and "Parameters" in str(v.get("typ", "")))
    study = {"typ": "WeakGridConnectionTB671 Parameters", "frequency": "50", "user_email": "t@e.com"}
    study.update(params)
    data[key] = study
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        response = CLIENT.post("/", json=data)
    assert response.status_code == 200, response.get_data(as_text=True)[:300]
    return json.loads(response.get_data(as_text=True))


def test_offshore_wind_model():
    out = _post(sk_min_mva="10000")
    assert out.get("study") == "weak_grid_connection_tb671", out
    plant = out["plant"]
    assert plant["units"] == 30 and close(plant["p_rated_mw"], 450.0, 1e-6)
    assert plant["poc"]["vn_kv"] == 400.0 and "Plant Supervisory Controller" in plant["poc"]["source"]
    assert sorted(c["vn_kv"] for c in plant["collectors"]) == [66.0, 66.0]
    assert all(c["units"] == 15 for c in plant["collectors"])
    intact = out["cases"][0]
    assert intact["case"] == "min" and close(intact["poc_sk_mva"], 10000.0, 0.5)
    # strong grid, weak MV collector behind the 100 km AC export (TB 671 6.2.6)
    cls = out["classification"]
    assert cls["poc_category"] == "strong" and cls["mv_category"] == "weak" and cls["category"] == "weak", cls
    assert cls["branch"] == "rms" and cls["governing"]["level"] == "MV collector"
    assert cls["wtg_lowest"] < intact["mv_index"]
    # radial export: every outage disconnects the plant; the auxiliary transformer is a dead end
    assert out["outages"]["calculated"] == 0 and len(out["outages"]["radial"]) == 7 and out["outages"]["dead_ends"] == 1
    assert len(out["turbines"]) == 30 and all(t["cell_id"] for t in out["turbines"])
    assert close(out["allocation"]["max_capacity_mva"], 10000.0 / 3.0, 0.5)
    assert out["allocation"]["case"] == "System intact, minimum fault level"
    vs = out["voltage_sensitivity"]
    assert len(vs["poc"]["rows"]) == 4 and len(vs["poc"]["pv_curves"]) == 7
    assert vs["wtg"]["z_pu"] > vs["poc"]["z_pu"]
    sizing = out["synchronous_condenser"]
    assert sizing and sizing["targets"][0]["required_mva"] > 0 and sizing["targets"][0]["after"]["wtg"] >= 2.0 - 0.01
    actions = {p["action"] for p in out["study_plan"] if p["action"]}
    assert {"transientStabilityAndes", "gridCodePqCalculation", "harmonicAnanalysis"} <= actions


def test_offshore_fault_levels_match_pandapower():
    """S"k at the 66 kV buses equals pandapower with the turbines off; CSCR equals the tied buses."""
    data = _fixture()
    key = next(k for k, v in data.items() if isinstance(v, dict) and "Parameters" in str(v.get("typ", "")))
    data[key] = {"typ": "WeakGridConnectionTB671 Parameters", "frequency": "50", "sk_min_mva": "10000"}
    net = wg._build_net(data, key, 50.0)
    net.ext_grid.at[0, 's_sc_min_mva'] = 10000.0
    out = json.loads(wg.weak_grid_connection_study(data, key))
    intact = out["cases"][0]
    work = wg._prepare_sc(net, 'min')
    names = net.user_friendly_names
    mv_buses = [b for b in net.bus.index if 'Substation 66 kV' in str(names.get(net.bus.at[b, 'name'], ''))]
    with contextlib.redirect_stdout(io.StringIO()):
        sc.calc_sc(work, fault='3ph', case='min', ip=False, ith=False, branch_results=False)
    for row in intact["mv_buses"]:
        b = next(bb for bb in mv_buses if str(names[net.bus.at[bb, 'name']]).strip() == row["bus"])
        assert close(row["sk_mva"], float(work.res_bus_sc.at[b, 'skss_mw']), 0.2), row
    tied = wg._prepare_sc(net, 'min')
    pp.create_switch(tied, mv_buses[0], mv_buses[1], et='b', closed=True)
    with contextlib.redirect_stdout(io.StringIO()):
        sc.calc_sc(tied, fault='3ph', case='min', ip=False, ith=False, branch_results=False)
    assert close(intact["mv_composite_sk_mva"], float(tied.res_bus_sc.at[mv_buses[0], 'skss_mw']), 0.5)


def test_placeholder_grid_level_is_flagged():
    out = _post()
    assert out["classification"]["category"] == "very_weak"
    assert "placeholder" in out["warnings"][0]


def test_empty_grid_fault_level_is_named():
    """0 MVA used to end in pandapower's "nan value detected in Ybus matrix"."""
    data = _fixture()
    grid = next(v for v in data.values() if isinstance(v, dict) and str(v.get("typ", "")).startswith("External Grid"))
    grid["s_sc_min_mva"] = "0"
    message = _post(copy.deepcopy(data))["error"]
    assert "minimum short-circuit power" in message and str(grid["userFriendlyName"]) in message, message
    assert "nan" not in message.lower(), message
    # the value typed in the study's dialog is enough
    assert _post(copy.deepcopy(data), sk_min_mva="10000").get("study") == "weak_grid_connection_tb671"


def test_nearby_plant_and_parallel_export():
    data = _fixture()
    # one more circuit on the 79 km export cable: losing it is a credible outage
    for v in data.values():
        if isinstance(v, dict) and str(v.get('typ', '')).startswith('Line') and str(v.get('length_km')) == '79':
            v['parallel'] = '2'
    key = next(k for k, v in data.items() if isinstance(v, dict) and "Parameters" in str(v.get("typ", "")))
    poc = next(v['bus'] for v in data.values() if isinstance(v, dict) and str(v.get('typ', '')).startswith('External Grid'))
    data[key] = {"typ": "WeakGridConnectionTB671 Parameters", "frequency": "50", "sk_min_mva": "10000",
                 "nearby_1_bus": poc, "nearby_1_mw": "300", "nearby_1_mscr": "3", "nearby_1_x_percent": "15",
                 "inertia_mws": "25000", "infeed_loss_mw": "450"}
    with contextlib.redirect_stdout(io.StringIO()):
        out = json.loads(wg.weak_grid_connection_study(data, key))
    assert "error" not in out, out
    assert out["outages"]["calculated"] == 1 and out["cases"][2]["label"].startswith("Outage: One circuit")
    intact, outage = out["cases"][0], out["cases"][2]
    assert outage["mv_index"] < intact["mv_index"]
    assert intact.get("wscr") is not None and len(intact["plants"]) == 2
    alloc = out["allocation"]
    assert len(alloc["after"]) == 2 and alloc["max_capacity_mva"] < (10000 - 3 * 300) / 3 + 1
    assert close(out["rocof"]["rocof_hz_s"], 0.45, 1e-6)
    # NERC: with a neighbour the weighted SCR is the TB 671 one on the MW base
    nerc = out["nerc"]
    assert close(intact["nerc_wscr_mw"], intact["wscr"], 0.011), intact
    assert nerc["lowest_mw"] is not None and nerc["nearby"] == 1 and nerc["ok"] is True
    plant, near = nerc["groups"][0], nerc["groups"][1]
    expect = (plant["sk_mva"] * plant["p_mw"] + near["sk_mva"] * near["p_mw"]) / (plant["p_mw"] + near["p_mw"]) ** 2
    assert close(nerc["intact"]["wscr_mw"], expect, 0.011), nerc
    # curtailing this plant to the limit with the neighbour at full output gives the limit back
    p = nerc["intact"]["p_max_mw"]
    again = wg.nerc_wscr([(plant["sk_mva"], p), (near["sk_mva"], near["p_mw"])])
    assert close(again, nerc["limit"], 0.01), (p, again)


def test_nerc_wscr_offshore():
    out = _post(sk_min_mva="10000")
    nerc = out["nerc"]
    intact = out["cases"][0]
    # one plant: WSCR-MW is the SCR at the connection point
    assert close(nerc["intact"]["wscr_mw"], intact["poc_scr"], 0.011), (nerc["intact"], intact["poc_scr"])
    # the 200 Mvar STATCOM counts in WSCR-MVA, so it is lower than WSCR-MW
    kinds = [g["kind"] for g in nerc["groups"]]
    assert kinds.count("statcom") == 1 and nerc["devices"] == 1, nerc["groups"]
    assert nerc["intact"]["wscr_mva"] < nerc["intact"]["wscr_mw"]
    # over the two 66 kV collectors: each bus with the units behind it, all sharing the grid
    mv = intact["mv_buses"]
    expect = sum(b["sk_mva"] * b["p_mw"] for b in mv) / sum(b["p_mw"] for b in mv) ** 2
    assert close(nerc["intact"]["wscr_mv"], expect, 0.011), (nerc["intact"], mv)
    assert nerc["intact"]["wscr_mv"] < min(b["scr_section"] for b in mv)
    assert "mxCell" not in nerc["groups"][1]["label"], nerc["groups"]
    assert close(nerc["intact"]["p_max_mw"], intact["poc_sk_mva"] / 1.5, 1.0)
    # a weak grid takes WSCR below the reference and makes the EMT study required
    weak = _post(sk_min_mva="500")
    assert weak["nerc"]["ok"] is False and any("WSCR" in w for w in weak["warnings"])
    emt = next(p for p in weak["study_plan"] if p["key"] == "emt")
    assert emt["priority"] == "required" and "NERC" in emt["ref"]



def test_grid_n1_fault_level_from_the_tso():
    """The TSO's N-1 minimum fault level is one more outage case: it sets the lowest indices and the screening."""
    out = _post(sk_min_mva="9000", sk_n1_mva="5000", small_signal="false")
    assert out["grid"]["sk_n1_mva"] == 5000.0, out["grid"]
    n1 = [c for c in out["cases"] if "N-1 from the TSO" in c["label"]]
    assert len(n1) == 1 and n1[0]["kind"] == "outage", [c["label"] for c in out["cases"]]
    intact = out["cases"][0]
    assert close(intact["poc_scr"], 9000 / 450, 0.02) and close(n1[0]["poc_scr"], 5000 / 450, 0.02), (intact, n1)
    # the grid outage lowers every index; it is the lowest case here (the export outages are radial)
    assert n1[0]["mv_index"] < intact["mv_index"] and n1[0]["wtg_escr_min"] < intact["wtg_escr_min"]
    cls = out["classification"]
    assert close(cls["poc_lowest"], 11.11, 0.01) and "N-1 from the TSO" in cls["poc_case"], cls
    assert out["outages"]["calculated"] >= 1
    assert out["nerc"]["lowest_mw_case"] == n1[0]["label"]
    # the fault level allocation uses the lowest case too: 5,000 MVA left for plants of MSCR 3
    alloc = out["allocation"]
    assert alloc["case"] == n1[0]["label"] and close(alloc["max_capacity_mva"], 5000.0 / 3.0, 0.5), alloc
    # without the value the case is not there, and a value above the intact minimum is flagged
    assert not any("N-1 from the TSO" in c["label"] for c in _post(sk_min_mva="9000", small_signal="false")["cases"])
    odd = _post(sk_min_mva="5000", sk_n1_mva="9000", small_signal="false")
    assert any("above the intact minimum" in w for w in odd["warnings"]), odd["warnings"]
    # the small-signal screening checks the lowest SCR, the N-1 value
    ss = _post(sk_min_mva="9000", sk_n1_mva="5000", ss_gfm_h_s="6.75")["small_signal"]
    assert ss["scr_check_source"] == "lowest" and close(ss["scr_check"], 11.11, 0.01), ss["scr_check"]
    assert ss["status"] == "ok" and all(c["status"] == "ok" for c in ss["configs"]), [c["status"] for c in ss["configs"]]
    need = ss["configs"][0]["stability"]["scr_low"]
    assert 3.0 < need < 4.5 and ss["configs"][2]["stability"]["scr_low"] < need


# --------------------------------------------------------------------------- small-signal screening (TB 928)
def _one_converter(scr, pll_hz=15.0, p_mw=90.0):
    import small_signal_tb928_electrisim as ss
    u = ss.Unit('T', 'turbines', 'gfl', 100.0, complex(0.003, 0.15), 50.0, p_mw=p_mw, pll_hz=pll_hz, v_hold=1.0)
    zg = (1.0 / scr) * complex(1.0, 10.0) / abs(complex(1.0, 10.0))
    return ss.assess(ss.Model([u], [[0.0]], zg, 50.0))


def test_small_signal_pll_on_a_stiff_grid():
    """On a stiff grid the PLL mode is the textbook second-order loop: 15 Hz natural frequency and 0.707
    damping, so 10.6 Hz damped."""
    sm = _one_converter(100.0)
    assert sm['stable']
    pll = next(m for m in sm['modes'] if m['oscillatory'] and any(p['group'] == 'pll' for p in m['participation']))
    assert close(pll['f_hz'], 15.0 * math.sqrt(1 - 0.707 ** 2), 0.15), pll
    assert close(pll['zeta'], 0.707, 0.01), pll


def test_small_signal_critical_scr_and_pll():
    """A grid-following converter at 0.9 p.u. power loses small-signal stability between SCR 1.2 and 1.1 (PLL
    with the reactive power control); a slower PLL needs a stronger grid, as in the TB 928 offshore case where
    a higher PLL gain damps the PLL modes."""
    assert _one_converter(1.2)['stable'] and not _one_converter(1.1)['stable']
    assert not _one_converter(1.2, pll_hz=5.0)['stable']


def test_small_signal_offshore_screening():
    """Offshore fixture on a 1000 MVA grid (SCR 2.2): the plant alone and with a grid-following STATCOM is
    unstable, a grid-forming STATCOM at the 275 kV bus stabilises it and the rating sweep finds the smallest
    one that does (the workflow of the TB 928 offshore case)."""
    out = _post(sk_min_mva="1000", outages="false")
    ss = out["small_signal"]
    assert ss and close(ss["scr_check"], 2.22, 0.01), ss
    assert len(ss["groups"]) == 2 and ss["statcom"]["bus"].startswith("Bus 275kV") and not ss["statcom"]["assumed"]
    by = {c["key"]: c for c in ss["configs"]}
    assert by["none"]["status"] == "unstable" and by["gfl"]["status"] == "unstable", by["none"]["sentence"]
    assert by["gfm"]["status"] == "ok", by["gfm"]["sentence"]
    need_none = by["none"]["stability"]["scr_needed"]
    assert 3.0 < need_none < 4.5 and by["gfl"]["stability"]["scr_needed"] < need_none
    assert by["gfm"]["stability"]["scr_low"] < 2.22
    rating = ss["gfm_rating"]
    assert 50.0 < rating["stable_from_mva"] <= rating["target_from_mva"] <= 200.0, rating
    # unstable modes and the oscillatory modes up to the range of the aggregated model, with their controls
    assert all(m["f_hz"] <= ss["f_max_hz"] or not m["stable"] for c in ss["configs"] for m in c["modes"])
    assert all(m["text"] for c in ss["configs"] for m in c["modes"])
    plan = {p["key"]: p for p in out["study_plan"]}
    assert plan["small_signal"]["priority"] == "required" and "TB 928" in plan["small_signal"]["ref"]
    assert "TB 928" in plan["grid_forming"]["ref"] and "TB 928" in plan["emt"]["ref"]
    assert any("TB 928" in w for w in out["warnings"])
    # a slower PLL in the turbines needs a stronger grid
    slow = _post(sk_min_mva="1000", outages="false", ss_pll_hz="5")
    assert slow["small_signal"]["configs"][0]["stability"]["scr_needed"] > need_none
    # the WECC collector equivalent gives the same answer as the rating-weighted detailed plant
    eq = _post(sk_min_mva="1000", outages="false", aggregation="collector")
    need_eq = eq["small_signal"]["configs"][0]["stability"]["scr_needed"]
    assert abs(need_eq - need_none) < 0.05 * need_none, (need_eq, need_none)
    # it can be switched off
    assert _post(sk_min_mva="1000", outages="false", small_signal="false")["small_signal"] is None


def test_small_signal_two_statcoms():
    """Two STATCOMs in the diagram are screened as two converters, each on its own rating; a rating
    typed in the dialog is their total, split by their ratings."""
    one = _post(sk_min_mva="1000", outages="false")["small_signal"]
    ss = _post(_fixture_with_second_statcom(), sk_min_mva="1000", outages="false")["small_signal"]
    st = ss["statcom"]
    assert st["count"] == 2 and close(st["s_mva"], 400.0, 1e-6) and not st["assumed"], st
    assert [u["name"] for u in st["units"]] == ["SSC", "SSC twin"], st["units"]
    assert all(close(u["s_mva"], 200.0, 1e-6) for u in st["units"]), st["units"]
    by = {c["key"]: c for c in ss["configs"]}
    assert by["gfl"]["label"] == "Grid-following STATCOMs" and by["gfm"]["label"] == "Grid-forming STATCOMs"
    assert "with grid-forming STATCOMs" in by["gfm"]["sentence"], by["gfm"]["sentence"]
    assert by["gfm"]["status"] == "ok", by["gfm"]["sentence"]
    # twice the grid-forming rating on the same bus stabilises the plant on a grid at least as weak
    one_gfm = {c["key"]: c for c in one["configs"]}["gfm"]
    assert by["gfm"]["stability"]["scr_low"] <= one_gfm["stability"]["scr_low"] + 1e-6
    rating = ss["gfm_rating"]
    assert rating["statcoms"] == 2 and close(rating["diagram_mva"], 400.0, 1e-6), rating
    # the sweep is over the total rating, so two STATCOMs need about what one STATCOM of that total needs
    assert rating["stable_from_mva"] <= one["gfm_rating"]["stable_from_mva"] * 1.5 + 1e-6, (rating, one["gfm_rating"])
    split = _post(_fixture_with_second_statcom(), sk_min_mva="1000", outages="false", ss_statcom_mva="100")
    units = split["small_signal"]["statcom"]["units"]
    assert [round(u["s_mva"], 6) for u in units] == [50.0, 50.0], units
    # a typed rating is a converter of that size with the same coupling reactance in ohms: on 50 MVA instead of
    # 200 MVA the per-unit reactance is a quarter
    x200 = {u["name"]: u["x_coupling_pu"] for u in st["units"]}
    assert all(abs(u["x_coupling_pu"] - x200[u["name"]] * 50.0 / 200.0) < 1e-3 for u in units), (units, x200)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {exc!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
