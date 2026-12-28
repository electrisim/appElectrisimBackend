"""CGMES files: written, read again, and compared with the load flow of the original network.

The writer was also checked with pandapower's own CIM converter (needs lxml, which the backend does not
install): that part runs only where lxml is present.

Run with ``python samples/test_network_studies_cim.py``.
"""
from __future__ import annotations

import base64
import contextlib
import io
import os
import tempfile

from network_study_helpers import run_all

import numpy as np
import pandapower as pp
import pandapower.networks as nw

from network_studies import cgmes
from network_studies.common import Context


def networks():
    multi = nw.example_multivoltage()
    for t in ('xward', 'impedance'):
        multi[t].drop(multi[t].index, inplace=True)
    multi.line.loc[multi.line.name == '', 'name'] = 'x'
    return {'case9': nw.case9(), 'case39': nw.case39(), 'mv': nw.create_cigre_network_mv(with_der='pv_wind'), 'multi': multi}


def _volts(net):
    pp.runpp(net, calculate_voltage_angles=True, init='dc', max_iteration=50, voltage_depend_loads=False)
    return np.sort(net.res_bus.vm_pu.dropna().to_numpy())


def test_written_files_give_the_same_load_flow():
    for name, net in networks().items():
        for column in [c for c in net.load.columns if c.startswith('const_')]:
            net.load[column] = 0.0
        files, _notes = cgmes.write(Context(net, {}, {}))
        again, _n = cgmes.read(list(files.values()), float(net.f_hz))
        a, b = np.unique(np.round(_volts(net), 5)), np.unique(np.round(_volts(again), 5))
        assert abs(a.min() - b.min()) < 2e-4 and abs(a.max() - b.max()) < 2e-4, (name, a.min(), b.min(), a.max(), b.max())
        assert abs(net.res_line.pl_mw.sum() - again.res_line.pl_mw.sum()) < 0.002 * max(1e-3, net.res_line.pl_mw.sum()), name


def test_zip_and_damaged_files():
    text, _notes = cgmes.write_zip(Context(nw.case9(), {}, {}))
    net, _n = cgmes.read(cgmes.unpack([{'name': 'a.zip', 'data': text}]))
    assert len(net.bus) == 9 and len(net.line) == 9 and len(net.ext_grid) == 1
    for data, words in ((b'<a><b></a>', 'not valid XML'), (b'<!DOCTYPE x [<!ENTITY a "b">]><x/>', 'document type'), (b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/>', 'equipment profile')):
        try:
            cgmes.read(cgmes.unpack([{'data': base64.b64encode(data)}]))
        except cgmes.CgmesProblem as problem:
            assert words in str(problem), problem
        else:
            raise AssertionError(words)


def test_files_read_by_pandapower():
    try:
        import lxml  # noqa: F401
    except ImportError:
        print('  skipped: lxml is not installed')
        return
    from pandapower.converter.cim.cim2pp.from_cim import from_cim
    for name, net in networks().items():
        files, _notes = cgmes.write(Context(net, {}, {}))
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for profile, text in files.items():
                paths.append(os.path.join(folder, f'x_{profile}.xml'))
                with open(paths[-1], 'w', encoding='utf-8') as out:
                    out.write(text)
            with contextlib.redirect_stdout(io.StringIO()):
                other = from_cim(file_list=paths)
        solved = _volts(other)
        a = net.res_bus.vm_pu.dropna()
        print(f'  {name}: pandapower reads {len(other.bus)} buses, {len(other.line)} lines, {len(other.trafo)} + {len(other.trafo3w)} transformers; voltages {solved.min():.4f} to {solved.max():.4f}, original {a.min():.4f} to {a.max():.4f}')
        assert abs(solved.min() - a.min()) < 2e-3 and abs(solved.max() - a.max()) < 2e-3, name


if __name__ == '__main__':
    run_all(dict(globals()))
