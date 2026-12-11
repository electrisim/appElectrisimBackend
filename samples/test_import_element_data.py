"""Importing a pandapower .py keeps static-generator, line and generator short-circuit data.

Before the fix:
- static generators were sent as the raw pandapower 3 DataFrame, so min_q_mvar / max_q_mvar /
  controllable sat where the diagram reads sn_mva, scaling and in_service (sn_mva came in empty);
- line rows dropped any column pandapower lacked, which shifts the fixed positions the diagram
  reads, and carried no zero-sequence data;
- a generator given ``rdss_pu`` (not a pandapower column) reached the diagram as an ohm value.
Run with ``python samples/test_import_element_data.py``.
"""
import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402

CODE = """
import pandapower as pp
net = pp.create_empty_network(f_hz=60)
b0 = pp.create_bus(net, vn_kv=138.0, name="Utility_138")
b1 = pp.create_bus(net, vn_kv=138.0, name="POI_138")
b2 = pp.create_bus(net, vn_kv=34.5, name="Campus_34.5")
pp.create_ext_grid(net, bus=b0, s_sc_max_mva=8000, rx_max=0.1, name="Utility_Grid")
pp.create_line_from_parameters(net, b0, b1, length_km=12, r_ohm_per_km=0.05, x_ohm_per_km=0.42,
                               c_nf_per_km=12, max_i_ka=1.8, name="Line_A")
pp.create_line_from_parameters(net, b0, b1, length_km=14, r_ohm_per_km=0.05, x_ohm_per_km=0.42,
                               c_nf_per_km=12, max_i_ka=1.8, name="Line_B", type="ol",
                               r0_ohm_per_km=0.15, x0_ohm_per_km=1.26, c0_nf_per_km=7, endtemp_degree=80)
pp.create_gen(net, bus=b1, p_mw=120, vm_pu=1.01, sn_mva=150, vn_kv=138, name="Remote_Gen",
              xdss_pu=0.18, rdss_pu=0.01, cos_phi=0.85)
pp.create_gen(net, bus=b2, p_mw=0, vm_pu=1.0, sn_mva=50, vn_kv=34.5, name="Backup_Gen",
              xdss_pu=0.12, rdss_ohm=0.5)
pp.create_sgen(net, bus=b2, p_mw=5, q_mvar=1, sn_mva=100, name="Campus_BESS", k=1.0, rx=0.1)
pp.create_switch(net, bus=b1, element=0, et="l", type="CB", name="POI_CB_LineA",
                 interrupting_rating_ka=40.0, momentary_rating_ka=50.0)
"""


def _table(model, key):
    return json.loads(model['_object'][key]['_object'])


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        r = app.app.test_client().post('/import-pandapower', json={'content': CODE})
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    model = json.loads(r.get_data())

    # sgen: [name, bus, p_mw, q_mvar, sn_mva, scaling, in_service, type, current_source]
    sgen = _table(model, 'sgen')['data']
    assert sgen == [['Campus_BESS', 2, 5.0, 1.0, 100.0, 1.0, True, 'wye', True]], sgen
    print('ok static generator row in the order the diagram reads it')

    # line: 14 load-flow columns, then r0, x0, c0, endtemp
    lines = _table(model, 'line')['data']
    assert all(len(row) == 18 for row in lines), [len(row) for row in lines]
    a, b = lines
    assert a[0] == 'Line_A' and a[2:4] == [0, 1] and a[9] == 1.8 and a[11] == 1 and a[13] is True, a
    assert a[12] is None and a[14:] == [None, None, None, None], a
    assert b[0] == 'Line_B' and b[12] == 'ol' and b[14:] == [0.15, 1.26, 7.0, 80.0], b
    print('ok line rows keep fixed positions and carry zero-sequence data')

    side = json.loads(model['_object']['electrisim_import_sidecar']['_object'])
    rg, bg = side['gen']['Remote_Gen'], side['gen']['Backup_Gen']
    # rdss_pu on the machine base: 0.01 * 138^2 / 150
    assert abs(rg['rdss_ohm'] - 0.01 * 138 ** 2 / 150) < 1e-9, rg
    assert rg['vn_kv'] == 138.0 and rg['xdss_pu'] == 0.18 and rg['cos_phi'] == 0.85, rg
    assert bg['rdss_ohm'] == 0.5, bg  # a real rdss_ohm is kept as it is
    assert side['sgen']['Campus_BESS']['k'] == 1.0 and side['sgen']['Campus_BESS']['rx'] == 0.1, side['sgen']
    sw = side['switch']['POI_CB_LineA']
    assert sw['interrupting_rating_ka'] == 40.0 and sw['momentary_rating_ka'] == 50.0, sw
    print('ok generator, static generator and breaker short-circuit data in the sidecar')


if __name__ == '__main__':
    main()
