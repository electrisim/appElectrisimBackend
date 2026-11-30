"""WECC equivalent of a wind power plant collector system (WECC Wind Power Plant Power Flow Modeling Guide).

- Closed form: Z_eq = sum(Z_i n_i^2) / N^2 and B_eq = sum(B_i); for a string of three equal cables with one
  turbine at each node that is 14/9 of one cable. N identical unit transformers in parallel: N times the
  rating at the same per-unit impedance.
- A small radial feeder: the equivalent keeps the collector losses and the voltage of the average turbine.
- Feeders joined in a ring become one equivalent; equipment inside a collector keeps it detailed.
- The offshore wind fixture (30 turbines, two 66 kV collectors): two equivalents whose load flow matches the
  detailed model, and the TB 671 indices at the turbine terminals equal the aggregate SCR of the detailed model.

Run with ``python samples/test_wecc_aggregation.py``.
"""
from __future__ import annotations

import contextlib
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

import weak_grid_connection_electrisim as wg  # noqa: E402
import wecc_aggregation_electrisim as wa  # noqa: E402


def close(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


# --------------------------------------------------------------------------- closed form
def test_closed_form_string():
    z = complex(0.15, 0.18)
    b = 1e-4
    branches = [{'z': z, 'b': b}] * 3
    z_eq, b_eq = wa.collector_equivalent(branches, [1.0, 2.0 / 3.0, 1.0 / 3.0])
    assert close(abs(z_eq - z * 14.0 / 9.0), 0.0, 1e-12), z_eq
    assert close(b_eq, 3 * b, 1e-15)


def test_transformers_in_parallel():
    unit = {'sn_mva': 17.0, 'vk_percent': 9.0, 'vkr_percent': 0.8, 'vn_hv_kv': 66.0}
    s, vk, vkr = wa.transformers_in_parallel([unit] * 15)
    assert close(s, 255.0, 1e-9) and close(vk, 9.0, 1e-9) and close(vkr, 0.8, 1e-9)
    # different sizes at the same per-unit impedance: the sum of the ratings, the same per-unit values
    s, vk, vkr = wa.transformers_in_parallel([dict(unit, sn_mva=10.0, vk_percent=8.0, vkr_percent=0.6),
                                              dict(unit, sn_mva=20.0, vk_percent=8.0, vkr_percent=0.6)])
    assert close(s, 30.0, 1e-9) and close(vk, 8.0, 1e-9) and close(vkr, 0.6, 1e-9)


# --------------------------------------------------------------------------- small networks
def _feeder_net(n_feeders=1, ring=False, load_in_feeder=False):
    """220 kV grid, 220/66 kV station transformer, radial 66 kV feeders of three cables with a
    5 MVA unit transformer and a 4 MW turbine at each node."""
    net = pp.create_empty_network(f_hz=50.0)
    hv = pp.create_bus(net, 220.0, name='HV')
    pp.create_ext_grid(net, hv, s_sc_max_mva=5000.0, s_sc_min_mva=4000.0, rx_max=0.1, rx_min=0.1)
    coll = pp.create_bus(net, 66.0, name='Collector')
    pp.create_transformer_from_parameters(net, hv, coll, sn_mva=60.0, vn_hv_kv=220.0, vn_lv_kv=66.0, vk_percent=12.0,
                                          vkr_percent=0.3, pfe_kw=20.0, i0_percent=0.05, name='Station')
    ends = []
    for f in range(n_feeders):
        prev = coll
        for k in range(3):
            b = pp.create_bus(net, 66.0, name=f'F{f}N{k}')
            pp.create_line_from_parameters(net, prev, b, length_km=1.5, r_ohm_per_km=0.1, x_ohm_per_km=0.12,
                                           c_nf_per_km=300.0, max_i_ka=0.5, name=f'F{f}C{k}')
            lv = pp.create_bus(net, 0.69, name=f'F{f}T{k}')
            pp.create_transformer_from_parameters(net, b, lv, sn_mva=5.0, vn_hv_kv=66.0, vn_lv_kv=0.69, vk_percent=8.0,
                                                  vkr_percent=0.9, pfe_kw=4.0, i0_percent=0.4, name=f'F{f}TR{k}')
            pp.create_sgen(net, lv, p_mw=4.0, q_mvar=0.5, sn_mva=4.5, name=f'F{f}WTG{k}')
            prev = b
        ends.append(prev)
        if load_in_feeder and f == 0:
            pp.create_load(net, prev, p_mw=0.2, name='Auxiliary')
    if ring and n_feeders >= 2:
        pp.create_line_from_parameters(net, ends[0], ends[1], length_km=1.0, r_ohm_per_km=0.1, x_ohm_per_km=0.12,
                                       c_nf_per_km=300.0, max_i_ka=0.5, name='Ring tie')
    return net, hv, coll


def test_radial_feeder():
    net, hv, _coll = _feeder_net()
    out = wa.aggregate(net, hv, mode='collector')
    s = out['summary']
    assert s['units_detailed'] == 3 and len(s['groups']) == 1 and not s['skipped'], s
    g = s['groups'][0]
    assert g['units'] == 3 and g['branches'] == 3
    # 14/9 of one 1.5 km cable
    assert close(g['r_ohm'], 0.15 * 14 / 9, 1e-4) and close(g['x_ohm'], 0.18 * 14 / 9, 1e-4), g
    assert close(g['b_us'], 3 * 2 * math.pi * 50 * 300e-9 * 1.5 * 1e6, 0.01), g
    t = g['trafo']
    assert close(t['sn_mva'], 15.0, 1e-6) and close(t['vk_percent'], 8.0, 1e-6) and close(t['pfe_kw'], 12.0, 1e-6)
    assert close(g['p_mw'], 12.0, 1e-9) and close(g['sn_mva'], 13.5, 1e-9)
    c = g['comparison']
    # the equivalent keeps the losses and the average turbine voltage
    assert close(c['loss_equivalent_mw'], c['loss_detailed_mw'], 0.02 * c['loss_detailed_mw']), c
    assert close(c['q_equivalent_mvar'], c['q_detailed_mvar'], 0.05), c
    assert c['v_min_pu'] - 1e-4 <= c['v_equivalent_pu'] <= c['v_max_pu'] + 1e-4, c
    assert close(c['v_equivalent_pu'], c['v_mean_pu'], 0.002), c
    an = out['net']
    assert len(an.sgen) == 1 and len(an.trafo) == 2 and len(an.line) == 1
    # the original network is unchanged
    assert len(net.sgen) == 3 and len(net.line) == 3


def test_feeders_and_ring():
    net, hv, _coll = _feeder_net(n_feeders=2)
    s = wa.aggregate(net, hv, mode='feeder')['summary']
    assert len(s['groups']) == 2 and all(g['units'] == 3 for g in s['groups'])
    assert s['groups'][0]['label'].endswith('feeder 1') and s['groups'][1]['label'].endswith('feeder 2'), s['groups']
    s = wa.aggregate(net, hv, mode='collector')['summary']
    assert len(s['groups']) == 1 and s['groups'][0]['units'] == 6
    # a tie between the feeder ends: one meshed collector, current shares from the nodal solution
    net, hv, _coll = _feeder_net(n_feeders=2, ring=True)
    out = wa.aggregate(net, hv, mode='feeder')
    s = out['summary']
    assert len(s['groups']) == 1 and s['groups'][0]['units'] == 6 and s['groups'][0]['branches'] == 7, s['groups']
    c = s['groups'][0]['comparison']
    assert close(c['loss_equivalent_mw'], c['loss_detailed_mw'], 0.03 * c['loss_detailed_mw']), c


def test_equipment_inside_keeps_detail():
    net, hv, _coll = _feeder_net(n_feeders=2, load_in_feeder=True)
    s = wa.aggregate(net, hv, mode='feeder')['summary']
    assert len(s['groups']) == 1 and len(s['skipped']) == 1 and 'load' in s['skipped'][0]['why'], s
    assert s['units_equivalent'] == 1 + 3
    try:
        wa.aggregate(net, hv, mode='collector')
    except wa.AggregationError as exc:
        assert 'load' in str(exc)
    else:
        raise AssertionError('a load inside the only collector must keep the plant detailed')


# --------------------------------------------------------------------------- offshore wind model
def _fixture():
    with open(os.path.join(FIXTURES, "study_offshore_wind_statcom.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _study(**params):
    data = _fixture()
    key = next(k for k, v in data.items() if isinstance(v, dict) and "Parameters" in str(v.get("typ", "")))
    data[key] = dict({"typ": "WeakGridConnectionTB671 Parameters", "frequency": "50", "sk_min_mva": "10000"}, **params)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return json.loads(wg.weak_grid_connection_study(data, key)), data, key


def test_offshore_collector_equivalent():
    out, data, key = _study(aggregation="collector")
    assert "error" not in out, out
    w = out["wecc"]
    assert w["mode"] == "collector" and w["units_detailed"] == 30 and len(w["groups"]) == 2, w
    assert out["plant"]["units"] == 2 and out["plant"]["units_detailed"] == 30 and out["plant"]["aggregation"] == "collector"
    assert close(out["plant"]["p_rated_mw"], 450.0, 1e-6)
    for g in w["groups"]:
        assert g["units"] == 15 and g["branches"] == 15 and close(g["trafo"]["sn_mva"], 255.0, 1e-6)
        c = g["comparison"]
        assert close(c["loss_equivalent_mw"], c["loss_detailed_mw"], 0.005 * c["loss_detailed_mw"]), c
        assert close(c["v_equivalent_pu"], c["v_mean_pu"], 0.001), c
        assert close(c["q_equivalent_mvar"], c["q_detailed_mvar"], 0.05), c
    assert w["comparison"]["ok"] and close(w["comparison"]["grid_p_equivalent_mw"], w["comparison"]["grid_p_detailed_mw"], 0.05)
    rows = {r["key"]: r for r in w["indices"]["rows"]}
    for k in ("poc_scr", "mv_index", "nerc_wscr_mw", "nerc_wscr_mva", "nerc_wscr_mv"):
        assert close(rows[k]["equivalent"], rows[k]["detailed"], 0.011), rows[k]
    # the equivalent turbine is the aggregate of the detailed turbines (TB 671 aggregate SCR), not the weakest one
    assert close(rows["wtg_escr_min"]["equivalent"], rows["wtg_scr_aggregate"]["detailed"], 0.011), rows
    assert rows["wtg_escr_min"]["equivalent"] >= rows["wtg_escr_min"]["detailed"] - 1e-9, rows
    assert w["indices"]["detailed_units"] == 30
    assert any("WECC" in n for n in out["notes"])
    assert all("WECC equivalent turbine" in t["name"] for t in out["turbines"])


def test_offshore_feeder_equivalent_and_q_curve():
    out, data, key = _study(aggregation="feeder")
    w = out["wecc"]
    # six strings; on the second collector one has 4 turbines and one 6
    assert sorted(g["units"] for g in w["groups"]) == [4, 5, 5, 5, 5, 6], [g["units"] for g in w["groups"]]
    for g in w["groups"]:
        c = g["comparison"]
        assert close(c["loss_equivalent_mw"], c["loss_detailed_mw"], 0.005 * c["loss_detailed_mw"]), (g["label"], c)
    # the equivalent turbine carries the reactive capability curve of 5 turbines
    net = wg._build_net(data, key, 50.0)
    poc, _src = wg._default_poc(net, data)
    agg = wa.aggregate(net, poc, mode="collector", compare=False)
    an = agg["net"]
    eq = an.sgen[an.sgen.name.astype(str).str.startswith("WECC_eq_")]
    assert len(eq) == 2 and eq.reactive_capability_curve.astype(bool).all()
    first = net.sgen.index[0]
    tbl, atbl = net.q_capability_curve_table, an.q_capability_curve_table
    q1 = tbl[tbl.id_q_capability_curve == net.sgen.at[first, "id_q_capability_characteristic"]].q_max_mvar.max()
    qe = atbl[atbl.id_q_capability_curve == eq.id_q_capability_characteristic.iloc[0]].q_max_mvar.max()
    assert close(qe, 15 * q1, 1e-6), (qe, q1)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {t.__name__}: {exc!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
