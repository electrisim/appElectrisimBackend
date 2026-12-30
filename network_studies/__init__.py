"""Network studies that share one request type, one settings window and one results window.

A study is a module of this package with a function ``run(ctx) -> dict``. ``STUDIES`` maps the study
key sent by the browser (``params['study']``) to that module; modules are imported on first use.
The dict a study returns is described in ``common.Result``.
"""
from __future__ import annotations

import importlib
import json

from .common import Context, StudyError, clean

# key -> (module, needs a network)
STUDIES = {
    'unbalanced_load_flow': ('unbalanced_load_flow', True),
    'sensitivity': ('sensitivity', True),
    'n2_contingency': ('n2_contingency', True),
    'transfer_capacity': ('transfer_capacity', True),
    'state_estimation': ('state_estimation', True),
    'qv_curves': ('qv_curves', True),
    'hosting_capacity': ('hosting_capacity', True),
    'reliability': ('reliability', True),
    'tie_open_point': ('tie_open_point', True),
    'capacitor_placement': ('capacitor_placement', True),
    'phase_balancing': ('phase_balancing', True),
    'tap_optimisation': ('tap_optimisation', True),
    'cable_sizing': ('cable_sizing', True),
    'voltage_sag': ('voltage_sag', True),
    'distance_protection': ('distance_protection', True),
    'dc_short_circuit': ('dc_short_circuit', False),
    'connection_request': ('connection_request', True),
    'network_reduction': ('network_reduction', True),
    'unit_commitment': ('unit_commitment', True),
    'line_constants': ('line_constants', False),
    'grid_export': ('exchange', True),
    'complete_short_circuit': ('complete_short_circuit', True),
    'iec61363': ('iec61363', False),
    'pv_contingency': ('pv_contingency', True),
    'probabilistic_load_flow': ('probabilistic_load_flow', True),
    'generation_adequacy': ('generation_adequacy', True),
    'redispatch': ('redispatch', True),
    'motor_identification': ('motor_identification', False),
    'flickermeter': ('flickermeter', False),
    'harmonic_filter': ('harmonic_filter', False),
    'transformer_harmonics': ('harmonic_filter', False),
    'feeder_analysis': ('feeder_analysis', True),
    'outage_planning': ('outage_planning', True),
    'investment_comparison': ('investment_comparison', False),
    'energy_yield': ('energy_yield', True),
    'site_hourly': ('site_hourly', True),
    'contingency_cases': ('contingency_cases', True),
    'loop_flows': ('loop_flows', True),
    'backbone': ('backbone', True),
    'reactive_optimisation': ('reactive_optimisation', True),
    'probabilistic_dispatch': ('probabilistic_dispatch', True),
    'frequency_response': ('frequency_response', True),
    'critical_clearing': ('critical_clearing', True),
    'line_rating': ('line_rating', True),
    'multiple_faults': ('multiple_faults', True),
    'arc_flash_dguv': ('arc_flash_dguv', True),
    'differential_protection': ('differential_protection', True),
    'ground_grid': ('ground_grid', False),
    'cable_pulling': ('cable_pulling', False),
    'sag_tension': ('sag_tension', False),
    'line_fields': ('line_fields', False),
    'cable_transient': ('cable_transient', False),
    'battery_sizing': ('battery_sizing', False),
    'transformer_inrush': ('transformer_inrush', False),
    'transformer_thermal': ('transformer_thermal', False),
    'ct_saturation': ('ct_saturation', False),
    'generator_set': ('generator_set', False),
    'lightning_risk': ('lightning_risk', False),
    'lv_circuits': ('lv_circuits', True),
    'dc_traction': ('dc_traction', False),
    'load_schedule': ('load_schedule', True),
    'load_shedding': ('load_shedding', True),
    'switching_sequence': ('switching_sequence', True),
    'emissions': ('emissions', True),
    'energy_balance': ('energy_balance', True),
    'arc_flash_open_air': ('arc_flash_open_air', True),
    'script': ('script', True),
    'key_figures': ('key_figures', True),
    'neural_load_flow': ('neural_load_flow', True),
    'parameter_identification': ('parameter_identification', True),
    'step_identification': ('parameter_identification', False),
}


def needs_network(study):
    return STUDIES.get(study, (None, True))[1]


def run_study(study, net, params, in_data=None):
    """Run a study and return its result as a JSON string (errors as ``{"error": ...}``)."""
    entry = STUDIES.get(study)
    if entry is None:
        return json.dumps({'error': f"Unknown network study '{study}'."})
    try:
        module = importlib.import_module(f'.{entry[0]}', __name__)
        result = module.run(Context(net, {**(params or {}), 'study': study}, in_data or {}))
        result['study'] = study
        return json.dumps(clean(result), allow_nan=False, separators=(',', ':'), ensure_ascii=False)
    except StudyError as exc:
        return json.dumps({'error': str(exc)})
    except Exception as exc:  # unexpected: still answer with a readable message
        import traceback
        traceback.print_exc()
        return json.dumps({'error': f"The study failed: {exc}"})
