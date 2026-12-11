"""Frequency-domain network model for harmonic and resonance studies.

The model is built from a solved pandapower network (after the Electrisim load flow) and gives
the positive- (or negative-) sequence nodal admittance matrix Y(f) at any frequency, in per unit
on S_BASE and the nominal voltage of each bus.

Component models (CIGRE TB 766, "Network modelling for harmonic studies"):
- cables and lines: distributed parameters (exact equivalent pi from the hyperbolic functions),
  series resistance R(h) with a skin-effect correction (TB 766 Table 3-1), lumped pi as an option;
- two- and three-winding transformers: Electra 167 "Model 1" with the datasheet X/R
  (Rs = X1/tan psi, Rp = 10 X1 tan psi), off-nominal tap ratio and vector-group phase shift
  (+shift for positive-sequence orders, -shift for negative-sequence orders), magnetising branch;
- shunt reactors: series R-L with constant R (quality factor from the load-flow P and Q);
  capacitors: B(h) = h B1;
- loads: parallel R-L (CIGRE C4.605 "model 2");
- converters (CIGRE TB 928): Norton admittance of a grid-following VSC with an LCL filter
  (converter-side current control in dq, voltage feedforward, capacitor-current active damping,
  1.5-sample delay, anti-aliasing filter); MMC STATCOM as grid-following or grid-forming;
- harmonic filters: C-type, second-order damped high-pass and single-tuned branches.

Converter admittances are SISO positive- / negative-sequence models: they leave out the PLL and
the mirror-frequency coupling, so they are valid above about twice the fundamental frequency.
"""
from __future__ import annotations

import math

import numpy as np

S_BASE = 100.0          # MVA
_TWO_PI = 2.0 * math.pi


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------

def _num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _flag(value, default=True):
    if value is None:
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ('true', '1', 'yes', 'on'):
        return True
    if text in ('false', '0', 'no', 'off', ''):
        return False
    return default


def sequence_of_order(order, triplen='positive'):
    """+1 positive, -1 negative sequence of a characteristic harmonic of integer order h."""
    h = int(round(order))
    rem = h % 3
    if rem == 1:
        return 1
    if rem == 2:
        return -1
    return 1 if triplen == 'positive' else 0


def skin_factor(h, model='skin'):
    """Series-resistance multiplier R(h)/R1 of a cable or line (TB 766 Table 3-1 forms)."""
    h = np.asarray(h, dtype=float)
    if model == 'constant':
        return np.ones_like(h)
    if model == 'sqrt':                       # NGC 400/275 kV correction
        out = np.where(h <= 4.21, 1.0 + 3.45 * h ** 2 / (192.0 + 2.77 * h ** 2),
                       np.where(h <= 7.76, 0.806 + 0.105 * h, 0.267 + 0.485 * np.sqrt(np.maximum(h, 0.0))))
        return np.maximum(out, 1.0)
    # 'skin': 132/150 kV form, saturates at about 2.25 R1 (keeps the damping conservative)
    return 1.0 + 0.646 * h ** 2 / (192.0 + 0.518 * h ** 2)


def butterworth2(s, wc):
    return wc ** 2 / (s ** 2 + math.sqrt(2.0) * wc * s + wc ** 2)


# ----------------------------------------------------------------------------------------------
# converter models (CIGRE TB 928)
# ----------------------------------------------------------------------------------------------

# Grid-following two-level VSC of the TB 928 benchmark (Tables 14 and 15), per unit on the
# converter rating. The grid-side inductance of the LCL filter is the WTG transformer, which the
# network model holds separately.
TB928_GFL_WTG = {
    'model': 'gfl_lcl',
    'f_sw_hz': 2950.0,
    'f_samp_hz': 5900.0,           # 2 x f_sw
    'delay_samples': 1.5,          # computation (1) + zero-order hold (0.5)
    'l_f': 0.1055776,
    'r_f': 0.1055776 / 20.0,
    'c_f': 0.0757204,
    'r_cf': 0.003,
    'kp_c': 0.2,
    'ki_c': 5.0,                   # per second (PI zero at 25 rad/s)
    'k_ff': 1.0,
    'f_ff_hz': 0.0,                # 0 = no low-pass filter on the voltage feedforward
    'k_ad': 0.2,                   # capacitor-current active damping
    'f_aa_hz': 2950.0,             # second-order Butterworth anti-aliasing filter
    'gfm_l_v': 0.15,               # grid-forming variant (illustrative): virtual inductance, pu
    'gfm_r_v': 0.015,              # and virtual resistance, pu
}

# Generic MMC STATCOM (provisional): coupling impedance from the network data, current control
# with a 300 Hz bandwidth, 150 us total delay, filtered voltage feedforward.
GENERIC_MMC_STATCOM = {
    'model': 'gfl_l',
    'delay_s': 150e-6,
    'bandwidth_hz': 300.0,
    'k_ff': 1.0,
    'f_ff_hz': 1000.0,
    'f_aa_hz': 5000.0,
    'l_arm_eq': 0.05,              # half the arm inductance, pu, in addition to the coupling impedance
    'gfm_l_v': 0.10,               # grid-forming virtual inductance, pu
    'gfm_r_v': 0.02,
}


def gfl_lcl_admittance(f_signed, p, f1):
    """Output admittance (pu, converter base) of a grid-following VSC with LCL filter capacitor.

    f_signed: signed frequency in Hz (negative = negative-sequence evaluation)."""
    w = _TWO_PI * np.asarray(f_signed, dtype=float)
    w1 = _TWO_PI * f1
    s = 1j * w
    w_safe = np.where(np.abs(w) < 1e-6, 1e-6, w)
    zl = p['r_f'] + 1j * (w / w1) * p['l_f']
    ycf = 1.0 / (p['r_cf'] + 1.0 / (1j * (w_safe / w1) * p['c_f']))
    s_dq = 1j * (w - w1)
    s_dq = np.where(np.abs(s_dq) < 1e-9, 1e-9j, s_dq)
    gc = p['kp_c'] + p['ki_c'] / s_dq
    td = p.get('delay_s') or p['delay_samples'] / p['f_samp_hz']
    delay = np.exp(-s * td)
    haa = butterworth2(s, _TWO_PI * p['f_aa_hz']) if p.get('f_aa_hz') else 1.0
    if p.get('f_ff_hz'):
        wlp = _TWO_PI * p['f_ff_hz']
        hff = p['k_ff'] * wlp / (s_dq + wlp)
    else:
        hff = p['k_ff']
    num = 1.0 - delay * hff * haa + delay * p['k_ad'] * haa * ycf
    den = zl + delay * gc * haa
    return num / den + ycf


def gfl_l_admittance(f_signed, p, f1, r_c, l_c):
    """Output admittance (pu) of a grid-following converter behind an inductive coupling r_c + j l_c."""
    w = _TWO_PI * np.asarray(f_signed, dtype=float)
    w1 = _TWO_PI * f1
    s = 1j * w
    zc = r_c + 1j * (w / w1) * l_c
    kp = l_c * _TWO_PI * p['bandwidth_hz'] / w1
    ki = kp * (r_c * w1 / max(l_c, 1e-9))
    s_dq = 1j * (w - w1)
    s_dq = np.where(np.abs(s_dq) < 1e-9, 1e-9j, s_dq)
    gc = kp + ki / s_dq
    delay = np.exp(-s * p['delay_s'])
    haa = butterworth2(s, _TWO_PI * p['f_aa_hz']) if p.get('f_aa_hz') else 1.0
    if p.get('f_ff_hz'):
        wlp = _TWO_PI * p['f_ff_hz']
        hff = p['k_ff'] * wlp / (s_dq + wlp)
    else:
        hff = p['k_ff']
    return (1.0 - delay * hff * haa) / (zc + delay * gc * haa)


def gfm_admittance(f_signed, p, f1, r_c, l_c):
    """Grid-forming converter: voltage source behind coupling and virtual impedance (passive)."""
    w = _TWO_PI * np.asarray(f_signed, dtype=float)
    w1 = _TWO_PI * f1
    z = (r_c + p['gfm_r_v']) + 1j * (w / w1) * (l_c + p['gfm_l_v'])
    return 1.0 / z


def lcl_capacitor_admittance(f_signed, p, f1):
    """Admittance (pu, converter base) of the LCL filter capacitor branch alone: a current-source
    converter behind the filter capacitor (control not modelled)."""
    w = _TWO_PI * np.asarray(f_signed, dtype=float)
    w1 = _TWO_PI * f1
    w_safe = np.where(np.abs(w) < 1e-6, 1e-6, w)
    return 1.0 / (p['r_cf'] + 1.0 / (1j * (w_safe / w1) * p['c_f']))


def gfm_wtg_admittance(f_signed, p, f1):
    """Grid-forming turbine converter (illustrative passive approximation): voltage source behind the
    filter inductance and a virtual impedance, in parallel with the filter capacitor."""
    w = _TWO_PI * np.asarray(f_signed, dtype=float)
    w1 = _TWO_PI * f1
    z = (p['r_f'] + p['gfm_r_v']) + 1j * (w / w1) * (p['l_f'] + p['gfm_l_v'])
    return 1.0 / z + lcl_capacitor_admittance(f_signed, p, f1)


def table_admittance(tab, f, seq, z_base_ohm):
    """Admittance (pu on the converter rating) from an entered Norton table at frequencies f (Hz).

    Interpolation is linear in the quantities of the table (log |Z| and the unwrapped angle for the
    polar form). Returns (y, inside); inside is False outside the tabulated frequency range."""
    f = np.abs(np.atleast_1d(np.asarray(f, dtype=float)))
    a, b = tab['neg'] if (seq < 0 and tab.get('neg') is not None) else tab['pos']
    ft = tab['f']
    inside = (f >= ft[0] - 1e-9) & (f <= ft[-1] + 1e-9)
    if tab['form'] == 'z_polar':
        lm = np.interp(f, ft, np.log(np.maximum(a, 1e-12)))
        ang = np.interp(f, ft, np.unwrap(np.radians(b)))
        y = 1.0 / (np.exp(lm) * np.exp(1j * ang))
    elif tab['form'] == 'z_rect':
        z = np.interp(f, ft, a) + 1j * np.interp(f, ft, b)
        y = 1.0 / np.where(np.abs(z) < 1e-12, 1e-12, z)
    else:
        y = np.interp(f, ft, a) + 1j * np.interp(f, ft, b)
    if tab['unit'] == 'si':
        y = y * z_base_ohm
    return y.astype(complex), inside


# ----------------------------------------------------------------------------------------------
# filter models
# ----------------------------------------------------------------------------------------------

def design_filter(kind, q_mvar, v_kv, order, quality, f1):
    """Element values of a shunt harmonic filter rated q_mvar at 50 Hz, tuned to `order`.

    kind: 'ctype' (C-type, L-C2 series resonant at f1), 'hp2' (second-order damped high-pass) or
    'tuned' (single-tuned, quality = X/R at tuning). Values in ohm, H and F."""
    w1 = _TWO_PI * f1
    v = v_kv * 1e3
    q = abs(q_mvar) * 1e6
    h = max(float(order), 1.05)
    if kind == 'ctype':
        c1 = q / (w1 * v ** 2)
        c2 = c1 * (h ** 2 - 1.0)
        l2 = 1.0 / (w1 ** 2 * c2)
        r = quality * h * w1 * l2
        return {'kind': kind, 'c1_f': c1, 'c2_f': c2, 'l_h': l2, 'r_ohm': r}
    if kind == 'hp2':
        c = q * (h ** 2 - 1.0) / (h ** 2 * w1 * v ** 2)
        l = 1.0 / (h ** 2 * w1 ** 2 * c)
        r = quality * h * w1 * l
        return {'kind': kind, 'c1_f': c, 'l_h': l, 'r_ohm': r}
    c = q * (h ** 2 - 1.0) / (h ** 2 * w1 * v ** 2)
    l = 1.0 / (h ** 2 * w1 ** 2 * c)
    r = h * w1 * l / max(quality, 1.0)
    return {'kind': 'tuned', 'c1_f': c, 'l_h': l, 'r_ohm': r}


def filter_admittance_siemens(f, spec):
    """Admittance (S) of a filter at frequencies f (Hz)."""
    w = _TWO_PI * np.asarray(f, dtype=float)
    w = np.where(np.abs(w) < 1e-6, 1e-6, w)
    jw = 1j * w
    kind = spec['kind']
    if kind == 'ctype':
        z_branch = jw * spec['l_h'] + 1.0 / (jw * spec['c2_f'])
        z_par = spec['r_ohm'] * z_branch / (spec['r_ohm'] + z_branch)
        z = 1.0 / (jw * spec['c1_f']) + z_par
    elif kind == 'hp2':
        z_par = 1.0 / (1.0 / spec['r_ohm'] + 1.0 / (jw * spec['l_h']))
        z = 1.0 / (jw * spec['c1_f']) + z_par
    else:
        z = spec['r_ohm'] + jw * spec['l_h'] + 1.0 / (jw * spec['c1_f'])
    return 1.0 / z


# ----------------------------------------------------------------------------------------------
# the network model
# ----------------------------------------------------------------------------------------------

DEFAULT_OPTIONS = {
    'cable_model': 'distributed',      # 'distributed' | 'lumped'
    'cable_r_model': 'skin',           # 'skin' | 'sqrt' | 'constant'
    'trafo_model': 'electra167',       # 'electra167' | 'constant' | 'sqrt'
    'converter_model': 'norton',       # 'norton' | 'ideal' (current source only, no admittance)
    'statcom_mode': 'gfl',             # 'gfl' | 'gfm' (used when statcom_model is not given)
    'wtg_model': 'tb928_gfl',          # 'tb928_gfl' | 'gfm' | 'filter_only' | 'ideal' | 'table'
    'statcom_model': None,             # 'gfl' | 'gfm' | 'ideal' | 'table'
    'wtg_table': None,                 # entered Norton tables (harmonic_assessment_presets.parse_admittance_table)
    'statcom_table': None,
    'triplen': 'positive',             # treatment of orders 3k: 'positive' | 'blocked'
    'magnetising': True,
    'scale_cable_c': 1.0,
    'scale_cable_l': 1.0,
    'scale_cable_r': 1.0,
    'scale_cable_length': 1.0,
    'scale_trafo_x': 1.0,
    'scale_reactor_q': 1.0,
    'scale_converter_y': 1.0,          # sensitivity of the converter Norton admittance
    'wtg_params': None,                # overrides of TB928_GFL_WTG
    'statcom_params': None,            # overrides of GENERIC_MMC_STATCOM
}


class FDNetwork:
    """Linear frequency-domain model of one network configuration (one scenario)."""

    def __init__(self, net, options=None, friendly=None, f1=50.0):
        self.opts = dict(DEFAULT_OPTIONS)
        self.opts.update(options or {})
        self.f1 = float(f1)
        self.friendly = friendly or {}
        self.wtg_params = dict(TB928_GFL_WTG)
        self.wtg_params.update(self.opts.get('wtg_params') or {})
        self.st_params = dict(GENERIC_MMC_STATCOM)
        self.st_params.update(self.opts.get('statcom_params') or {})
        self.wtg_model = self.opts.get('wtg_model') or 'tb928_gfl'
        self.statcom_model = self.opts.get('statcom_model') or ('gfm' if self.opts['statcom_mode'] == 'gfm' else 'gfl')
        if self.wtg_model == 'table' and not self.opts.get('wtg_table'):
            self.wtg_model = 'tb928_gfl'
        if self.statcom_model == 'table' and not self.opts.get('statcom_table'):
            self.statcom_model = 'gfl'
        self.nodes = []          # dicts: key, name, label, vn_kv, bus (pandapower index or None)
        self.node_of_bus = {}
        self.lines = []
        self.trafos = []         # two-winding branches, including three-winding legs
        self.shunts = []
        self.loads = []
        self.converters = []
        self.filters = []
        self.poc = None
        self.warnings = []
        self._build(net)

    # ----- construction -----------------------------------------------------------------------
    def label(self, name, fallback=None):
        if name is None:
            return fallback or ''
        return str(self.friendly.get(str(name), fallback if fallback is not None else name))

    def _add_node(self, key, name, label, vn_kv, bus=None):
        idx = len(self.nodes)
        self.nodes.append({'key': key, 'name': name, 'label': label, 'vn_kv': float(vn_kv), 'bus': bus})
        return idx

    def _build(self, net):
        f1 = self.f1
        o = self.opts
        # bus fusion over closed bus-bus switches
        parent = {}

        def find(b):
            while parent.get(b, b) != b:
                b = parent[b]
            return b

        open_elements = set()
        sw = getattr(net, 'switch', None)
        if sw is not None and len(sw):
            for _, row in sw.iterrows():
                closed = _flag(row.get('closed'), True)
                et = str(row.get('et'))
                if et == 'b' and closed:
                    a, b = find(int(row['bus'])), find(int(row['element']))
                    if a != b:
                        parent[b] = a
                elif not closed and et in ('l', 't', 't3'):
                    open_elements.add((et, int(row['element'])))

        live_bus = {int(i) for i, r in net.bus.iterrows() if _flag(r.get('in_service'), True)}

        # in-service branches decide connectivity
        branches = []
        for i, r in net.line.iterrows():
            if _flag(r.get('in_service'), True) and ('l', int(i)) not in open_elements:
                if int(r.from_bus) in live_bus and int(r.to_bus) in live_bus:
                    branches.append(('line', int(i), find(int(r.from_bus)), find(int(r.to_bus))))
        for i, r in net.trafo.iterrows():
            if _flag(r.get('in_service'), True) and ('t', int(i)) not in open_elements:
                if int(r.hv_bus) in live_bus and int(r.lv_bus) in live_bus:
                    branches.append(('trafo', int(i), find(int(r.hv_bus)), find(int(r.lv_bus))))
        t3 = getattr(net, 'trafo3w', None)
        if t3 is not None:
            for i, r in t3.iterrows():
                if _flag(r.get('in_service'), True) and ('t3', int(i)) not in open_elements:
                    if all(int(r[c]) in live_bus for c in ('hv_bus', 'mv_bus', 'lv_bus')):
                        branches.append(('trafo3w', int(i), find(int(r.hv_bus)), find(int(r.mv_bus)), find(int(r.lv_bus))))

        if not len(net.ext_grid):
            raise ValueError('the network has no External Grid: the Point of Connection is not defined')
        eg = net.ext_grid[[_flag(v, True) for v in net.ext_grid.in_service]]
        if not len(eg):
            raise ValueError('the External Grid is out of service')
        poc_bus = find(int(eg.iloc[0].bus))
        self.ext_grid = eg.iloc[0]

        # connected component of the PoC
        adj = {}
        for br in branches:
            ends = br[2:]
            for a in ends:
                for b in ends:
                    if a != b:
                        adj.setdefault(a, set()).add(b)
        seen = {poc_bus}
        stack = [poc_bus]
        while stack:
            a = stack.pop()
            for b in adj.get(a, ()):
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        self.dropped_buses = sorted(b for b in live_bus if find(b) not in seen)

        for bus in sorted(seen):
            row = net.bus.loc[bus]
            name = str(row.get('name'))
            self.node_of_bus[bus] = self._add_node(('bus', bus), name, self.label(name), row.vn_kv, bus)
        for b in live_bus:
            rb = find(b)
            if rb in self.node_of_bus:
                self.node_of_bus[b] = self.node_of_bus[rb]
        self.poc = self.node_of_bus[poc_bus]

        def node(b):
            return self.node_of_bus.get(find(b))

        scale_len = o['scale_cable_length']
        for kind, idx, *ends in branches:
            if any(node(b) is None for b in ends):
                continue
            if kind == 'line':
                r = net.line.loc[idx]
                fn, tn = node(ends[0]), node(ends[1])
                if fn == tn:
                    continue
                vn = self.nodes[fn]['vn_kv']
                name = str(r.get('name'))
                self.lines.append({
                    'name': name, 'label': self.label(name), 'f': fn, 't': tn, 'index': idx,
                    'r_km': _num(r.r_ohm_per_km) * o['scale_cable_r'],
                    'x_km': _num(r.x_ohm_per_km) * o['scale_cable_l'],
                    'c_km': _num(r.c_nf_per_km) * 1e-9 * o['scale_cable_c'],
                    'g_km': _num(r.get('g_us_per_km'), 0.0) * 1e-6,
                    'length': max(_num(r.length_km), 1e-6) * scale_len,
                    'parallel': max(_num(r.get('parallel'), 1.0), 1.0),
                    'zb': vn ** 2 / S_BASE, 'vn_kv': vn,
                    'max_i_ka': _num(r.get('max_i_ka'), 0.0),
                })
            elif kind == 'trafo':
                r = net.trafo.loc[idx]
                hv, lv = node(ends[0]), node(ends[1])
                name = str(r.get('name'))
                self._add_two_winding(
                    name, self.label(name), hv, lv, sn=_num(r.sn_mva, 1.0), vn_hv=_num(r.vn_hv_kv),
                    vn_lv=_num(r.vn_lv_kv), vk=_num(r.vk_percent), vkr=_num(r.vkr_percent),
                    shift=_num(r.get('shift_degree'), 0.0), tap=self._tap(r), parallel=max(_num(r.get('parallel'), 1.0), 1.0),
                    pfe=_num(r.get('pfe_kw'), 0.0), i0=_num(r.get('i0_percent'), 0.0), group=('trafo', idx),
                    vector_group=str(r.get('vector_group') or ''))
            else:
                r = net.trafo3w.loc[idx]
                self._add_three_winding(idx, r, node(ends[0]), node(ends[1]), node(ends[2]))

        # shunts (step and voltage from the load flow result)
        res_sh = getattr(net, 'res_shunt', None)
        for i, r in net.shunt.iterrows():
            if not _flag(r.get('in_service'), True) or node(int(r.bus)) is None:
                continue
            p_mw, q_mvar = None, None
            if res_sh is not None and i in res_sh.index:
                vm = _num(res_sh.loc[i].get('vm_pu'), 0.0)
                if vm > 0.1:
                    p_mw = _num(res_sh.loc[i].p_mw) / vm ** 2
                    q_mvar = _num(res_sh.loc[i].q_mvar) / vm ** 2
            if q_mvar is None:
                step = max(_num(r.get('step'), 1.0), 1.0)
                q_mvar = _num(r.q_mvar) * step
                p_mw = _num(r.p_mw) * step
            if abs(q_mvar) < 1e-6 and abs(p_mw) < 1e-6:
                continue                                    # switched to step 0: not connected
            n = node(int(r.bus))
            vn_bus = self.nodes[n]['vn_kv']
            name = str(r.get('name'))
            nameplate = _num(r.q_mvar, 0.0) or q_mvar
            self.shunts.append({'name': name, 'label': self.label(name), 'node': n, 'index': int(i),
                                'p_mw': p_mw, 'q_mvar': q_mvar * o['scale_reactor_q'], 'vn_kv': vn_bus,
                                'kind': 'reactor' if nameplate > 0 else ('capacitor' if nameplate < 0 else 'resistor')})

        res_load = getattr(net, 'res_load', None)
        for i, r in net.load.iterrows():
            if not _flag(r.get('in_service'), True) or node(int(r.bus)) is None:
                continue
            p, q = _num(r.p_mw) * _num(r.get('scaling'), 1.0), _num(r.q_mvar) * _num(r.get('scaling'), 1.0)
            if res_load is not None and i in res_load.index:
                p, q = _num(res_load.loc[i].p_mw, p), _num(res_load.loc[i].q_mvar, q)
            if abs(p) < 1e-9 and abs(q) < 1e-9:
                continue
            name = str(r.get('name'))
            self.loads.append({'name': name, 'label': self.label(name), 'node': node(int(r.bus)), 'index': int(i),
                               'p_mw': p, 'q_mvar': q})

        # converters: static generators (WTGs and other converter-based units) and SSCs (STATCOMs)
        res_bus = getattr(net, 'res_bus', None)
        for i, r in net.sgen.iterrows():
            if not _flag(r.get('in_service'), True) or node(int(r.bus)) is None:
                continue
            n = node(int(r.bus))
            sn = _num(r.get('sn_mva'), 0.0)
            p = abs(_num(r.p_mw)) * _num(r.get('scaling'), 1.0)
            if sn <= 0:
                sn = max(p / 0.9, 0.1)
            va = 0.0
            if res_bus is not None and int(r.bus) in res_bus.index:
                va = _num(res_bus.loc[int(r.bus)].va_degree, 0.0)
            name = str(r.get('name'))
            self.converters.append({'kind': 'wtg', 'name': name, 'label': self.label(name, 'WTG'), 'index': int(i),
                                    'node': n, 'sn_mva': sn, 'p_mw': p, 'vn_kv': self.nodes[n]['vn_kv'],
                                    'va_deg': va})
        ssc = getattr(net, 'ssc', None)
        if ssc is not None:
            for i, r in ssc.iterrows():
                if not _flag(r.get('in_service'), True) or node(int(r.bus)) is None:
                    continue
                n = node(int(r.bus))
                vn = self.nodes[n]['vn_kv']
                s = max(abs(_num(r.get('q_max_mvar'), 0.0)), abs(_num(r.get('q_min_mvar'), 0.0)), 1.0)
                zb = vn ** 2 / s
                va = 0.0
                if res_bus is not None and int(r.bus) in res_bus.index:
                    va = _num(res_bus.loc[int(r.bus)].va_degree, 0.0)
                name = str(r.get('name'))
                self.converters.append({'kind': 'statcom', 'name': name, 'label': self.label(name, 'STATCOM'),
                                        'index': int(i), 'node': n, 'sn_mva': s, 'vn_kv': vn,
                                        'r_c': _num(r.get('r_ohm'), 0.0) / zb, 'l_c': max(_num(r.get('x_ohm'), 0.0) / zb, 0.05),
                                        'va_deg': va})

    @staticmethod
    def _tap(r):
        side = str(r.get('tap_side') or '').lower()
        pos, neutral = _num(r.get('tap_pos'), 0.0), _num(r.get('tap_neutral'), 0.0)
        step = _num(r.get('tap_step_percent'), 0.0)
        if side not in ('hv', 'lv', 'mv') or not step:
            return ('', 1.0)
        return (side, 1.0 + (pos - neutral) * step / 100.0)

    def _add_two_winding(self, name, label, hv, lv, sn, vn_hv, vn_lv, vk, vkr, shift, tap, parallel, pfe, i0,
                         group, leg=None, vector_group=''):
        vn_hv_bus = self.nodes[hv]['vn_kv']
        vn_lv_bus = self.nodes[lv]['vn_kv']
        tap_side, tap_factor = tap
        vhv = vn_hv * (tap_factor if tap_side == 'hv' else 1.0)
        vlv = vn_lv * (tap_factor if tap_side == 'lv' else 1.0)
        ratio = (vhv / vn_hv_bus) / (vlv / vn_lv_bus)
        zk = vk / 100.0
        rk = min(abs(vkr) / 100.0, abs(zk)) * (1.0 if vkr >= 0 else -1.0)
        xk = math.copysign(math.sqrt(max(zk ** 2 - rk ** 2, 0.0)), zk) * self.opts['scale_trafo_x']
        conv = (S_BASE / max(sn, 1e-6)) * (vn_lv / vn_lv_bus) ** 2 / max(parallel, 1.0)
        g_m, b_m = 0.0, 0.0
        if self.opts['magnetising'] and sn > 0:
            g = pfe / 1000.0 / sn
            y = i0 / 100.0
            b = -math.sqrt(max(y ** 2 - g ** 2, 0.0))
            back = (sn / S_BASE) * (vn_lv_bus / vn_lv) ** 2 * max(parallel, 1.0)
            g_m, b_m = g * back, b * back
        self.trafos.append({
            'name': name, 'label': label, 'hv': hv, 'lv': lv, 'r1': rk * conv, 'x1': xk * conv,
            'ratio': ratio, 'shift': shift, 'sn_mva': sn * max(parallel, 1.0), 'vn_hv_kv': vn_hv, 'vn_lv_kv': vn_lv,
            'g_m': g_m, 'b_m': b_m, 'group': group, 'leg': leg, 'vector_group': vector_group})

    def _add_three_winding(self, idx, r, hv, mv, lv):
        sn = np.array([_num(r.sn_hv_mva), _num(r.sn_mv_mva), _num(r.sn_lv_mva)])
        vk3 = np.array([_num(r.vk_hv_percent), _num(r.vk_mv_percent), _num(r.vk_lv_percent)])
        vkr3 = np.array([_num(r.vkr_hv_percent), _num(r.vkr_mv_percent), _num(r.vkr_lv_percent)])

        def to_hv_base(z):     # pandapower z_br_to_bus: pairwise values on the hv rating
            return sn[0] * np.array([z[0] / min(sn[0], sn[1]), z[1] / min(sn[1], sn[2]), z[2] / min(sn[0], sn[2])])

        def wye(zb):           # pandapower wye_delta: star legs, each on its own rating
            return 0.5 * sn / sn[0] * np.array([zb[0] + zb[2] - zb[1], zb[1] + zb[0] - zb[2], zb[2] + zb[1] - zb[0]])

        vk_leg = wye(to_hv_base(vk3))
        vkr_leg = wye(to_hv_base(vkr3))
        name = str(r.get('name'))
        label = self.label(name)
        vn_hv = _num(r.vn_hv_kv)
        star = self._add_node(('star', idx), f'{name}_star', f'{label} (star point)', vn_hv)
        side, factor = self._tap(r)
        group = ('trafo3w', idx)
        legs = [('hv', hv, vn_hv, 0.0), ('mv', mv, _num(r.vn_mv_kv), _num(r.get('shift_mv_degree'), 0.0)),
                ('lv', lv, _num(r.vn_lv_kv), _num(r.get('shift_lv_degree'), 0.0))]
        for k, (leg, bus_node, vn_leg, shift) in enumerate(legs):
            tap = ('lv', factor) if side == leg and leg != 'hv' else (('hv', factor) if side == 'hv' and leg == 'hv' else ('', 1.0))
            if leg == 'hv':
                # star point -> hv winding: model it hv (bus) -> star, tap on the bus side
                self._add_two_winding(name, label, bus_node, star, sn[k], vn_hv, vn_hv, vk_leg[k], vkr_leg[k], 0.0,
                                      ('hv', factor) if side == 'hv' else ('', 1.0), 1.0,
                                      _num(r.get('pfe_kw'), 0.0), _num(r.get('i0_percent'), 0.0), group, leg='hv')
            else:
                self._add_two_winding(name, label, star, bus_node, sn[k], vn_hv, vn_leg, vk_leg[k], vkr_leg[k], shift,
                                      tap, 1.0, 0.0, 0.0, group, leg=leg)

    # ----- filters ----------------------------------------------------------------------------
    def add_filter(self, node, spec, name='Filter', label=None, scale_c=1.0, scale_l=1.0, scale_r=1.0):
        s = dict(spec)
        s['c1_f'] = s['c1_f'] * scale_c
        if 'c2_f' in s:
            s['c2_f'] = s['c2_f'] * scale_c
        s['l_h'] = s['l_h'] * scale_l
        s['r_ohm'] = s['r_ohm'] * scale_r
        self.filters.append({'name': name, 'label': label or name, 'node': node, 'spec': s,
                             'zb': self.nodes[node]['vn_kv'] ** 2 / S_BASE})

    # ----- element admittances ----------------------------------------------------------------
    def line_admittances(self, f):
        """Series admittance and half shunt admittance (pu) of every line, shape (F, L)."""
        f = np.atleast_1d(np.asarray(f, dtype=float))
        h = f / self.f1
        n = len(self.lines)
        ys = np.zeros((len(f), n), complex)
        yh = np.zeros((len(f), n), complex)
        kr = skin_factor(h, self.opts['cable_r_model'])
        w = _TWO_PI * f
        for k, ln in enumerate(self.lines):
            z = ln['r_km'] * kr + 1j * h * ln['x_km']
            y = ln['g_km'] + 1j * w * ln['c_km']
            l = ln['length']
            if self.opts['cable_model'] == 'distributed' and ln['c_km'] > 0:
                gam = np.sqrt(z * y)
                zc = np.sqrt(z / y)
                gl = gam * l
                zser = zc * np.sinh(gl)
                ysh2 = np.tanh(gl / 2.0) / zc
            else:
                zser = z * l
                ysh2 = y * l / 2.0
            par = ln['parallel']
            ys[:, k] = par * ln['zb'] / zser
            yh[:, k] = par * ysh2 * ln['zb']
        return ys, yh

    def trafo_series(self, f):
        f = np.atleast_1d(np.asarray(f, dtype=float))
        h = f / self.f1
        out = np.zeros((len(f), len(self.trafos)), complex)
        model = self.opts['trafo_model']
        for k, t in enumerate(self.trafos):
            r1, x1 = t['r1'], t['x1']
            if model == 'electra167' and r1 > 0 and x1 > 0:
                rp = 10.0 * x1 * x1 / r1
                xh = h * x1
                z = r1 + 1j * xh * rp / (rp + 1j * xh)
            elif model == 'sqrt':
                z = r1 * np.sqrt(np.maximum(h, 1.0)) + 1j * h * x1
            else:
                z = r1 + 1j * h * x1
            z = np.where(np.abs(z) < 1e-9, 1e-9, z)
            out[:, k] = 1.0 / z
        return out

    def trafo_magnetising(self, f):
        f = np.atleast_1d(np.asarray(f, dtype=float))
        h = np.maximum(f / self.f1, 1e-3)
        return np.stack([t['g_m'] + 1j * t['b_m'] / h for t in self.trafos], axis=1) if self.trafos else np.zeros((len(f), 0), complex)

    def shunt_admittance(self, f):
        f = np.atleast_1d(np.asarray(f, dtype=float))
        h = np.maximum(f / self.f1, 1e-3)
        out = np.zeros((len(f), len(self.shunts)), complex)
        for k, s in enumerate(self.shunts):
            y1 = (s['p_mw'] - 1j * s['q_mvar']) / S_BASE
            if s['kind'] == 'reactor':
                z1 = 1.0 / y1
                out[:, k] = 1.0 / (z1.real + 1j * h * z1.imag)
            elif s['kind'] == 'capacitor':
                out[:, k] = y1.real + 1j * h * y1.imag
            else:
                out[:, k] = y1.real
        return out

    def load_admittance(self, f):
        f = np.atleast_1d(np.asarray(f, dtype=float))
        h = np.maximum(f / self.f1, 1e-3)
        out = np.zeros((len(f), len(self.loads)), complex)
        for k, ld in enumerate(self.loads):
            g = ld['p_mw'] / S_BASE
            b1 = -ld['q_mvar'] / S_BASE
            out[:, k] = g + 1j * (b1 / h if b1 < 0 else b1 * h)
        return out

    def _model_admittance(self, conv, f, seq, kind):
        """Admittance (pu, converter rating) of a converter model; seq < 0: negative sequence."""
        fs = f * (1 if seq >= 0 else -1)
        if conv['kind'] == 'wtg':
            if kind == 'gfm':
                y = gfm_wtg_admittance(fs, self.wtg_params, self.f1)
            elif kind == 'filter_only':
                y = lcl_capacitor_admittance(fs, self.wtg_params, self.f1)
            else:
                y = gfl_lcl_admittance(fs, self.wtg_params, self.f1)
        elif kind == 'gfm':
            y = gfm_admittance(fs, self.st_params, self.f1, conv['r_c'], conv['l_c'] + self.st_params['l_arm_eq'])
        else:
            y = gfl_l_admittance(fs, self.st_params, self.f1, conv['r_c'], conv['l_c'] + self.st_params['l_arm_eq'])
        return np.conj(y) if seq < 0 else y

    def converter_admittance_own_base(self, conv, f, seq=1):
        """Norton admittance (pu on the converter rating) of one converter at frequencies f (Hz).

        An entered table is used inside its frequency range and the generic model of the same kind
        outside it."""
        f = np.atleast_1d(np.asarray(f, dtype=float))
        if self.opts['converter_model'] == 'ideal':
            return np.zeros(len(f), complex)
        wtg = conv['kind'] == 'wtg'
        kind = self.wtg_model if wtg else self.statcom_model
        if kind == 'ideal':
            return np.zeros(len(f), complex)
        if kind == 'table':
            tab = self.opts['wtg_table' if wtg else 'statcom_table']
            zb = conv['vn_kv'] ** 2 / max(conv['sn_mva'], 1e-9)
            y, inside = table_admittance(tab, f, seq, zb)
            if not inside.all():
                y[~inside] = self._model_admittance(conv, f[~inside], seq, 'tb928_gfl' if wtg else 'gfl')
        else:
            y = self._model_admittance(conv, f, seq, kind)
        return y * self.opts.get('scale_converter_y', 1.0)

    def converter_admittance(self, conv, f, seq=1):
        """Norton admittance (pu, system base) of one converter at frequencies f (Hz)."""
        return self.converter_admittance_own_base(conv, f, seq) * conv['sn_mva'] / S_BASE

    def _converter_key(self, conv):
        return (conv['kind'], round(float(conv.get('r_c', 0.0)), 12), round(float(conv.get('l_c', 0.0)), 12),
                round(float(conv.get('sn_mva', 0.0)), 6), round(float(conv.get('vn_kv', 0.0)), 6))

    def converter_admittances(self, f, seq=1):
        """System-base Norton admittance of every converter, shape (F, C); identical units share one evaluation."""
        f = np.atleast_1d(np.asarray(f, dtype=float))
        out = np.zeros((len(f), len(self.converters)), complex)
        cache = {}
        for k, c in enumerate(self.converters):
            key = self._converter_key(c)
            if key not in cache:
                cache[key] = self.converter_admittance_own_base(c, f, seq)
            out[:, k] = cache[key] * c['sn_mva'] / S_BASE
        return out

    def signature(self):
        """Hash of everything that sets Y(f): scenarios with the same signature share one solution."""
        import hashlib
        import json as _json

        def r(v, d=9):
            return round(float(v), d)

        parts = {
            'nodes': [str(nd['key']) for nd in self.nodes],
            'lines': [(ln['name'], ln['f'], ln['t'], r(ln['length']), r(ln['r_km']), r(ln['x_km']), r(ln['c_km'] * 1e9),
                       r(ln['parallel'])) for ln in self.lines],
            'trafos': [(t['name'], t['hv'], t['lv'], r(t['ratio']), r(t['shift']), r(t['r1'], 12), r(t['x1'], 12))
                       for t in self.trafos],
            'shunts': [(s['name'], s['node'], r(s['p_mw'], 4), r(s['q_mvar'], 4)) for s in self.shunts],
            'loads': [(ld['name'], ld['node'], r(ld['p_mw'], 4), r(ld['q_mvar'], 4)) for ld in self.loads],
            'conv': [(c['kind'], c['node'], r(c['sn_mva'], 6), r(c.get('r_c', 0.0)), r(c.get('l_c', 0.0)))
                     for c in self.converters],
            'filters': [(fl['node'], sorted((k, str(v)) for k, v in fl['spec'].items())) for fl in self.filters],
            'opts': sorted((k, str(v)) for k, v in self.opts.items()),
            'wtg': sorted((k, str(v)) for k, v in self.wtg_params.items()),
            'st': sorted((k, str(v)) for k, v in self.st_params.items()),
        }
        return hashlib.sha1(_json.dumps(parts, default=str).encode('utf-8')).hexdigest()

    def filter_admittance(self, flt, f):
        return filter_admittance_siemens(f, flt['spec']) * flt['zb']

    # ----- nodal matrix -----------------------------------------------------------------------
    @property
    def n(self):
        return len(self.nodes)

    def build_Y(self, f, seq=1, grid_z=None, converters=True, filters=True, extra=None):
        """Nodal admittance matrices, shape (F, n, n).

        seq: +1 positive-sequence (transformer shift +theta), -1 negative sequence (-theta), 0 no shift.
        grid_z: grid impedance at the PoC (pu), scalar or array (F,), or None (grid open).
        extra: list of (node, admittance array (F,)) added to the diagonal."""
        f = np.atleast_1d(np.asarray(f, dtype=float))
        F, n = len(f), self.n
        Y = np.zeros((F, n, n), complex)
        if self.lines:
            ys, yh = self.line_admittances(f)
            for k, ln in enumerate(self.lines):
                a, b = ln['f'], ln['t']
                Y[:, a, a] += ys[:, k] + yh[:, k]
                Y[:, b, b] += ys[:, k] + yh[:, k]
                Y[:, a, b] -= ys[:, k]
                Y[:, b, a] -= ys[:, k]
        if self.trafos:
            yt = self.trafo_series(f)
            ym = self.trafo_magnetising(f) if self.opts['magnetising'] else None
            for k, t in enumerate(self.trafos):
                tc = t['ratio'] * np.exp(1j * math.radians(t['shift']) * (1 if seq > 0 else (-1 if seq < 0 else 0)))
                a, b = t['hv'], t['lv']
                y = yt[:, k]
                Y[:, a, a] += y / (abs(tc) ** 2)
                Y[:, a, b] -= y / np.conj(tc)
                Y[:, b, a] -= y / tc
                Y[:, b, b] += y
                if ym is not None:
                    Y[:, b, b] += ym[:, k]
        if self.shunts:
            ysh = self.shunt_admittance(f)
            for k, s in enumerate(self.shunts):
                Y[:, s['node'], s['node']] += ysh[:, k]
        if self.loads:
            yl = self.load_admittance(f)
            for k, ld in enumerate(self.loads):
                Y[:, ld['node'], ld['node']] += yl[:, k]
        if converters and self.converters:
            yc = self.converter_admittances(f, seq if seq else 1)
            for k, c in enumerate(self.converters):
                Y[:, c['node'], c['node']] += yc[:, k]
        if filters:
            for flt in self.filters:
                Y[:, flt['node'], flt['node']] += self.filter_admittance(flt, f)
        if extra:
            for nd, y in extra:
                Y[:, nd, nd] += y
        if grid_z is not None:
            gz = np.broadcast_to(np.asarray(grid_z, dtype=complex), (F,))
            Y[:, self.poc, self.poc] += 1.0 / gz
        return Y

    # ----- element stamps for modal (root-cause) analysis -----------------------------------
    def element_stamps(self, f, seq=1, grid_z=None):
        """List of (category, label, kind, nodes (i, j or None), stamp matrix 2x2 or 1x1) at one frequency."""
        f = float(f)
        out = []
        ys, yh = self.line_admittances([f]) if self.lines else (None, None)
        for k, ln in enumerate(self.lines):
            cat = self.line_category(ln)
            y, sh = ys[0, k], yh[0, k]
            out.append((cat, ln['label'], 'series', (ln['f'], ln['t']), np.array([[y, -y], [-y, y]])))
            out.append((cat, ln['label'], 'shunt', (ln['f'], None), np.array([[sh]])))
            out.append((cat, ln['label'], 'shunt', (ln['t'], None), np.array([[sh]])))
        if self.trafos:
            yt = self.trafo_series([f])[0]
            for k, t in enumerate(self.trafos):
                tc = t['ratio'] * np.exp(1j * math.radians(t['shift']) * (1 if seq > 0 else (-1 if seq < 0 else 0)))
                y = yt[k]
                m = np.array([[y / abs(tc) ** 2, -y / np.conj(tc)], [-y / tc, y]])
                out.append((self.trafo_category(t), t['label'], 'series', (t['hv'], t['lv']), m))
        ysh = self.shunt_admittance([f])[0] if self.shunts else []
        for k, s in enumerate(self.shunts):
            out.append(('shunt reactor' if s['kind'] == 'reactor' else 'capacitor bank', s['label'], 'shunt',
                        (s['node'], None), np.array([[ysh[k]]])))
        yc = self.converter_admittances([f], seq if seq else 1)[0] if self.converters else []
        for k, c in enumerate(self.converters):
            out.append(('WTG converter' if c['kind'] == 'wtg' else 'STATCOM', c['label'], 'shunt', (c['node'], None),
                        np.array([[yc[k]]])))
        for flt in self.filters:
            y = self.filter_admittance(flt, [f])[0]
            out.append(('harmonic filter', flt['label'], 'shunt', (flt['node'], None), np.array([[y]])))
        if grid_z is not None:
            out.append(('external grid', 'External grid', 'shunt', (self.poc, None), np.array([[1.0 / complex(grid_z)]])))
        return out

    def _levels(self):
        if getattr(self, '_lv_cache', None) is None:
            poc_kv = self.nodes[self.poc]['vn_kv']
            wtg_nodes = {c['node'] for c in self.converters if c['kind'] == 'wtg'}
            coll = [t['vn_hv_kv'] for t in self.trafos if t['lv'] in wtg_nodes]
            coll_kv = max(set(coll), key=coll.count) if coll else None
            self._lv_cache = (poc_kv, coll_kv, wtg_nodes)
        return self._lv_cache

    def line_category(self, ln):
        poc_kv, coll_kv, _ = self._levels()
        vn = ln['vn_kv']
        if abs(vn - poc_kv) <= 0.02 * poc_kv:
            return 'grid-connection cable'
        if coll_kv is not None and vn <= 1.05 * coll_kv:
            return 'array cable'
        return 'export cable'

    def trafo_category(self, t):
        poc_kv, coll_kv, wtg_nodes = self._levels()
        if t['lv'] in wtg_nodes:
            return 'WTG transformer'
        hv_kv = self.nodes[t['hv']]['vn_kv']
        lv_kv = self.nodes[t['lv']]['vn_kv']
        if abs(hv_kv - poc_kv) <= 0.02 * poc_kv and t['leg'] in (None, 'hv'):
            return 'grid transformer'
        if t['leg'] == 'hv' or t['group'][0] == 'trafo3w':
            legs = [x for x in self.trafos if x['group'] == t['group']]
            kvs = [self.nodes[x['hv']]['vn_kv'] for x in legs if x['leg'] == 'hv']
            if kvs and abs(kvs[0] - poc_kv) <= 0.02 * poc_kv:
                return 'grid transformer' if (lv_kv > 30.0 or t['leg'] == 'mv') else 'auxiliary transformer'
            return 'offshore transformer'
        if coll_kv is not None and abs(lv_kv - coll_kv) <= 0.05 * coll_kv:
            return 'offshore transformer'
        return 'auxiliary transformer'

    # ----- graph helpers ----------------------------------------------------------------------
    def cable_distance_from_poc(self):
        """Cable length (km) from the PoC to every node along in-service branches (transformers 0 km)."""
        import heapq
        adj = [[] for _ in range(self.n)]
        for ln in self.lines:
            adj[ln['f']].append((ln['t'], ln['length']))
            adj[ln['t']].append((ln['f'], ln['length']))
        for t in self.trafos:
            adj[t['hv']].append((t['lv'], 0.0))
            adj[t['lv']].append((t['hv'], 0.0))
        dist = [math.inf] * self.n
        dist[self.poc] = 0.0
        heap = [(0.0, self.poc)]
        while heap:
            d, a = heapq.heappop(heap)
            if d > dist[a]:
                continue
            for b, w in adj[a]:
                if d + w < dist[b]:
                    dist[b] = d + w
                    heapq.heappush(heap, (d + w, b))
        return dist


# ----------------------------------------------------------------------------------------------
# solving helpers
# ----------------------------------------------------------------------------------------------

def solve_columns(Y, cols, chunk=64):
    """Y^-1 E_cols for every frequency: Y (F, n, n) -> (F, n, len(cols))."""
    F, n, _ = Y.shape
    B = np.zeros((n, len(cols)), complex)
    for k, c in enumerate(cols):
        B[c, k] = 1.0
    out = np.empty((F, n, len(cols)), complex)
    for s in range(0, F, chunk):
        e = min(F, s + chunk)
        out[s:e] = np.linalg.solve(Y[s:e], np.broadcast_to(B, (e - s, n, len(cols))))
    return out


def driving_point(Y, nodes, chunk=64):
    """Driving-point impedances Z_kk (pu) at `nodes`, shape (F, len(nodes))."""
    X = solve_columns(Y, nodes, chunk)
    return np.stack([X[:, nd, k] for k, nd in enumerate(nodes)], axis=1)


def modal_analysis(model, f, node, seq=1, grid_z=None, top=6):
    """Resonance mode analysis at frequency f, for the resonance seen at `node`.

    The nodal matrix is decomposed, Y = U diag(lambda) U^-1, so Z_kk = sum_m U[k,m] U^-1[m,k] / lambda_m.
    The critical mode is the one that contributes most to the driving-point impedance at the
    observation node (a weakly connected node elsewhere does not mask it). Its right eigenvector is
    the voltage pattern of the resonance; the complex power each element absorbs under that
    pattern splits the resonance into capacitive and inductive participation (reactive power,
    which balances at resonance) and damping (active power; negative = the element feeds the
    oscillation, as a non-passive converter does)."""
    Yf = model.build_Y([f], seq=seq, grid_z=grid_z)[0]
    lam, U = np.linalg.eig(Yf)
    Winv = np.linalg.inv(U)
    contrib_k = U[node, :] * Winv[:, node] / lam
    m = int(np.argmax(np.abs(contrib_k)))
    u = U[:, m]
    if abs(u[node]) > 0:
        u = u / u[node]
    w = Winv[m, :]
    pf = np.abs(U[:, m] * w)
    pf = pf / pf.sum() if pf.sum() > 0 else pf
    order = np.argsort(-pf)[:top]
    buses = [{'node': int(i), 'label': model.nodes[i]['label'], 'vn_kv': model.nodes[i]['vn_kv'],
              'participation': float(pf[i])} for i in order if pf[i] > 0.005]
    by_elem = {}
    for cat, lab, kind, nodes, M in model.element_stamps(f, seq=seq, grid_z=grid_z):
        i, j = nodes
        v = np.array([u[i]]) if j is None else u[[i, j]]
        cur = M @ v
        key = (cat, lab)
        by_elem[key] = by_elem.get(key, 0.0) + complex(np.sum(v * np.conj(cur)))   # power absorbed
    cap = sum(max(-v.imag, 0.0) for v in by_elem.values()) or 1.0
    ind = sum(max(v.imag, 0.0) for v in by_elem.values()) or 1.0
    damp_pos = sum(max(v.real, 0.0) for v in by_elem.values()) or 1.0
    cats = {}
    for (cat, lab), v in by_elem.items():
        c = cats.setdefault(cat, [0.0, 0.0, 0.0, 0.0])
        c[0] += max(-v.imag, 0.0)
        c[1] += max(v.imag, 0.0)
        c[2] += max(v.real, 0.0)
        c[3] += min(v.real, 0.0)
    capacitive = sorted(((k, 100.0 * v[0] / cap) for k, v in cats.items() if v[0] > 0), key=lambda t: -t[1])
    inductive = sorted(((k, 100.0 * v[1] / ind) for k, v in cats.items() if v[1] > 0), key=lambda t: -t[1])
    damping = sorted([(k, 100.0 * v[2] / damp_pos) for k, v in cats.items() if v[2] > 0] +
                     [(k + ' (negative damping)', 100.0 * v[3] / damp_pos) for k, v in cats.items() if v[3] < 0],
                     key=lambda t: -abs(t[1]))
    elem_c = sorted(((k[0], k[1], -v.imag) for k, v in by_elem.items() if v.imag < 0), key=lambda t: -t[2])
    elem_l = sorted(((k[0], k[1], v.imag) for k, v in by_elem.items() if v.imag > 0), key=lambda t: -t[2])
    elements = ([{'role': 'capacitive', 'category': c, 'label': l, 'percent': round(100.0 * q / cap, 1)}
                 for c, l, q in elem_c[:5] if q / cap >= 0.02] +
                [{'role': 'inductive', 'category': c, 'label': l, 'percent': round(100.0 * q / ind, 1)}
                 for c, l, q in elem_l[:5] if q / ind >= 0.02])
    negative = [{'category': k[0], 'label': k[1], 'percent': round(100.0 * v.real / damp_pos, 1)}
                for k, v in sorted(by_elem.items(), key=lambda kv: kv[1].real) if v.real < -0.01 * damp_pos][:5]
    return {
        'frequency_hz': float(f), 'eigenvalue': complex(lam[m]), 'modal_impedance_pu': complex(1.0 / lam[m]),
        'share_of_driving_point': float(abs(contrib_k[m]) / max(np.abs(contrib_k).sum(), 1e-30)),
        'buses': buses,
        'capacitive': [{'category': k, 'percent': round(v, 1)} for k, v in capacitive if v >= 0.5],
        'inductive': [{'category': k, 'percent': round(v, 1)} for k, v in inductive if v >= 0.5],
        'damping': [{'category': k, 'percent': round(v, 1)} for k, v in damping if abs(v) >= 0.5],
        'elements': elements,
        'negative_damping': negative,
    }


def find_peaks(f, z_abs, kind='max', prominence=1.25, max_count=12):
    """Local maxima (parallel resonance) or minima (series resonance) of |Z| with a prominence test."""
    f = np.asarray(f, dtype=float)
    z = np.asarray(z_abs, dtype=float)
    out = []
    n = len(z)
    if n < 3:
        return out
    for i in range(1, n - 1):
        if kind == 'max':
            if not (z[i] > z[i - 1] and z[i] >= z[i + 1]):
                continue
            j = i
            while j > 0 and z[j - 1] <= z[j]:
                j -= 1
            k = i
            while k < n - 1 and z[k + 1] <= z[k]:
                k += 1
            base = max(z[j], z[k])
            if z[i] >= prominence * base:
                out.append(i)
        else:
            if not (z[i] < z[i - 1] and z[i] <= z[i + 1]):
                continue
            j = i
            while j > 0 and z[j - 1] >= z[j]:
                j -= 1
            k = i
            while k < n - 1 and z[k + 1] >= z[k]:
                k += 1
            top = min(z[j], z[k])
            if top >= prominence * z[i]:
                out.append(i)
    if kind == 'max':
        out.sort(key=lambda i: -z[i])
    else:
        out.sort(key=lambda i: z[i])
    return sorted(out[:max_count])


def quality_factor(f, z_abs, i):
    """Half-power (|Z|/sqrt 2) bandwidth quality factor of the peak at index i, or None."""
    z = np.asarray(z_abs, dtype=float)
    f = np.asarray(f, dtype=float)
    level = z[i] / math.sqrt(2.0)
    lo = i
    while lo > 0 and z[lo] > level:
        lo -= 1
    hi = i
    while hi < len(z) - 1 and z[hi] > level:
        hi += 1
    if z[lo] > level or z[hi] > level or hi == lo:
        return None

    def interp(a, b):
        if z[a] == z[b]:
            return f[a]
        return f[a] + (level - z[a]) * (f[b] - f[a]) / (z[b] - z[a])

    f_lo = interp(lo, lo + 1)
    f_hi = interp(hi - 1, hi)
    bw = f_hi - f_lo
    return f[i] / bw if bw > 0 else None
