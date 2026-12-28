"""Write a pandapower network as a short Python script that Electrisim can import again."""
from __future__ import annotations

import math

TABLES = [
    ('bus', 'create_bus', ('vn_kv', 'name')),
    ('ext_grid', 'create_ext_grid', ('bus', 'vm_pu', 'va_degree', 's_sc_max_mva', 's_sc_min_mva', 'rx_max', 'rx_min', 'x0x_max', 'r0x0_max', 'name', 'in_service')),
    ('gen', 'create_gen', ('bus', 'p_mw', 'vm_pu', 'sn_mva', 'min_q_mvar', 'max_q_mvar', 'min_p_mw', 'max_p_mw', 'scaling', 'slack', 'vn_kv', 'xdss_pu', 'rdss_ohm', 'cos_phi', 'name', 'in_service')),
    ('sgen', 'create_sgen', ('bus', 'p_mw', 'q_mvar', 'sn_mva', 'scaling', 'name', 'in_service')),
    ('load', 'create_load', ('bus', 'p_mw', 'q_mvar', 'sn_mva', 'scaling', 'name', 'in_service')),
    ('storage', 'create_storage', ('bus', 'p_mw', 'max_e_mwh', 'q_mvar', 'sn_mva', 'scaling', 'name', 'in_service')),
    ('shunt', 'create_shunt', ('bus', 'q_mvar', 'p_mw', 'vn_kv', 'step', 'max_step', 'name', 'in_service')),
    ('ward', 'create_ward', ('bus', 'ps_mw', 'qs_mvar', 'pz_mw', 'qz_mvar', 'name', 'in_service')),
    ('line', 'create_line_from_parameters', ('from_bus', 'to_bus', 'length_km', 'r_ohm_per_km', 'x_ohm_per_km', 'c_nf_per_km', 'max_i_ka', 'g_us_per_km', 'parallel', 'df', 'type',
                                             'r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km', 'endtemp_degree', 'name', 'in_service')),
    ('trafo', 'create_transformer_from_parameters', ('hv_bus', 'lv_bus', 'sn_mva', 'vn_hv_kv', 'vn_lv_kv', 'vkr_percent', 'vk_percent', 'pfe_kw', 'i0_percent', 'shift_degree', 'tap_side', 'tap_neutral',
                                                     'tap_max', 'tap_min', 'tap_step_percent', 'tap_pos', 'tap_changer_type', 'parallel', 'df', 'vector_group', 'vk0_percent', 'vkr0_percent', 'mag0_percent', 'mag0_rx', 'si0_hv_partial', 'name', 'in_service')),
    ('trafo3w', 'create_transformer3w_from_parameters', ('hv_bus', 'mv_bus', 'lv_bus', 'vn_hv_kv', 'vn_mv_kv', 'vn_lv_kv', 'sn_hv_mva', 'sn_mv_mva', 'sn_lv_mva', 'vk_hv_percent', 'vk_mv_percent', 'vk_lv_percent',
                                                         'vkr_hv_percent', 'vkr_mv_percent', 'vkr_lv_percent', 'pfe_kw', 'i0_percent', 'shift_mv_degree', 'shift_lv_degree', 'tap_side', 'tap_step_percent', 'tap_pos', 'tap_neutral', 'tap_max', 'tap_min', 'name', 'in_service')),
    ('impedance', 'create_impedance', ('from_bus', 'to_bus', 'rft_pu', 'xft_pu', 'sn_mva', 'rtf_pu', 'xtf_pu', 'name', 'in_service')),
    ('switch', 'create_switch', ('bus', 'element', 'et', 'closed', 'type', 'name')),
]
BUS_COLUMNS = {'bus', 'from_bus', 'to_bus', 'hv_bus', 'mv_bus', 'lv_bus'}


def _literal(value):
    if value is None:
        return None
    if isinstance(value, str):
        return repr(value) if value not in ('nan', 'None', '') else None
    if isinstance(value, bool) or type(value).__name__ == 'bool_':
        return str(bool(value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return repr(int(number)) if number == int(number) and abs(number) < 1e15 else repr(number)


def net_to_script(net, friendly=None):
    friendly = friendly or {}
    lines = ['import pandapower as pp', '', f'net = pp.create_empty_network(sn_mva={float(net.sn_mva)!r}, f_hz={float(net.f_hz)!r})', '']
    index = {}          # (table, old index) -> new index: the script numbers every table from 0
    for table, function, columns in TABLES:
        df = net[table]
        if not len(df):
            continue
        for new, (old, row) in enumerate(df.iterrows()):
            index[(table, old)] = new
            args = []
            for column in columns:
                if column not in df.columns:
                    continue
                value = row[column]
                if column in BUS_COLUMNS:
                    value = index[('bus', int(value))]
                elif table == 'switch' and column == 'element':
                    value = index.get(({'b': 'bus', 'l': 'line', 't': 'trafo', 't3': 'trafo3w'}[row['et']], int(value)))
                elif column == 'name':
                    value = str(friendly.get(str(value)) or value)
                text = _literal(value)
                if text is None or (column == 'in_service' and text == 'True'):
                    continue
                args.append(f'{column}={text}')
            lines.append(f"pp.{function}(net, {', '.join(args)})")
        lines.append('')
    return '\n'.join(lines)
