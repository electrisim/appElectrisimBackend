# -*- coding: utf-8 -*-
"""Array cable layout of an offshore wind farm (Map Editor) with OptiWindNet from DTU Wind.

This module checks the request, runs array_cables_worker.py in a separate process and passes its
progress on. It has no OptiWindNet import itself: the package needs Python 3.11 or newer, and the
backend also runs on older versions during development. The worker's interpreter is

    1. the one named in the environment variable OPTIWINDNET_PYTHON,
    2. the backend's own, when OptiWindNet is installed in it (production),
    3. .venv-optiwindnet next to this file:
           py -3.14 -m venv .venv-optiwindnet
           .venv-optiwindnet/Scripts/python -m pip install optiwindnet==0.3.2
"""
import importlib.util
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKER = os.path.join(_HERE, 'array_cables_worker.py')

MAX_TURBINES = 400
MAX_SUBSTATIONS = 12
MAX_POLYGONS = 60
MAX_VERTICES = 400
MAX_CABLES = 12
TIME_LIMITS = {'fast': (1, 10, 5), 'standard': (2, 60, 10), 'optimal': (10, 180, 60)}   # min, max, default
GRACE_S = 75        # start of the worker, compilation on its first run, and the final checks


class InputError(ValueError):
    """A request that cannot be studied, worded for the user."""


def _number(value, what, low=None, high=None, default=None):
    if value is None or (isinstance(value, str) and not value.strip()):
        if default is not None:
            return float(default)
        raise InputError(f'{what} is missing.')
    if isinstance(value, bool):
        raise InputError(f'{what} must be a number.')
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InputError(f'{what} must be a number.')
    if not math.isfinite(number) or (low is not None and number < low) or (high is not None and number > high):
        limits = f'between {low:g} and {high:g}' if high is not None else f'at least {low:g}'
        raise InputError(f'{what} must be {limits}.' if low is not None else f'{what} must be a finite number.')
    return number


def _optional(value, what, low, high):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _number(value, what, low, high)


def _flag(value):
    return value in (True, 1) or str(value).strip().lower() in ('true', '1', 'yes', 'on')


def _list(value, what, limit):
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        raise InputError(f'{what} must be a list.')
    if len(value) > limit:
        raise InputError(f'The study takes up to {limit} {what}; the map has {len(value)}.')
    return value


def _node(raw, what):
    name = str(raw.get('name') or raw.get('id') or what)[:80]
    if raw.get('id') in (None, ''):
        raise InputError(f'{what} {name} has no id.')
    return {'id': str(raw['id']), 'name': name,
            'lat': _number(raw.get('lat'), f'Latitude of {name}', -84, 84),
            'lng': _number(raw.get('lng'), f'Longitude of {name}', -180, 180)}


def _polygons(raw, what):
    out = []
    for i, zone in enumerate(_list(raw, what, MAX_POLYGONS), 1):
        coords = zone.get('coords')
        if not isinstance(coords, list) or not 3 <= len(coords) <= MAX_VERTICES:
            raise InputError(f'Each of the {what} needs 3 to {MAX_VERTICES} corners.')
        points = []
        for c in coords:
            if not isinstance(c, (list, tuple)) or len(c) != 2:
                raise InputError(f'The corners of the {what} must be [latitude, longitude] pairs.')
            points.append([_number(c[0], 'Latitude', -84, 84), _number(c[1], 'Longitude', -180, 180)])
        out.append({'name': str(zone.get('name') or i)[:80], 'coords': points})
    return out


def _lines(raw):
    """Other cables the array cables may not cross: lines of [latitude, longitude]."""
    out = []
    for line in _list(raw, 'export cable routes', MAX_POLYGONS):
        coords = line.get('coords')
        if isinstance(coords, list) and 2 <= len(coords) <= 4 * MAX_VERTICES and all(isinstance(c, (list, tuple)) and len(c) == 2 for c in coords):
            out.append({'coords': [[_number(c[0], 'Latitude', -84, 84), _number(c[1], 'Longitude', -180, 180)] for c in coords]})
    return out


def clean_params(raw):
    """The checked request for the worker. Raises InputError."""
    turbines = []
    for t in _list(raw.get('turbines'), 'turbines', MAX_TURBINES):
        node = _node(t, 'Turbine')
        node['p_mw'] = _number(t.get('p_mw'), f"Rating of {node['name']} (MW)", 0.01, 100)
        turbines.append(node)
    substations = []
    for s in _list(raw.get('substations'), 'offshore substations', MAX_SUBSTATIONS):
        node = _node(s, 'Substation')
        feeders = _optional(s.get('max_feeders'), f"Maximum feeders of {node['name']}", 1, 200)
        node['max_feeders'] = None if feeders is None else int(feeders)
        node['max_mw'] = _optional(s.get('max_mw'), f"Maximum power of {node['name']} (MW)", 0.01, 1e5)
        substations.append(node)
    if len(turbines) < 2:
        raise InputError('Place at least two wind turbines on the map.')
    if not substations:
        raise InputError('Place an offshore substation on the map.')
    ids = [n['id'] for n in turbines + substations]
    if len(set(ids)) != len(ids):
        raise InputError('Two elements of the map have the same id.')

    cables = []
    for c in _list(raw.get('cables'), 'cable types', MAX_CABLES):
        name = str(c.get('name') or 'Cable')[:120]
        cables.append({
            'name': name,
            'max_i_ka': _number(c.get('max_i_ka'), f'Current rating of {name} (kA)', 0.01, 10),
            'r_ohm_per_km': _number(c.get('r_ohm_per_km'), f'Resistance of {name}', 0, 10, default=0.0),
            'cost_per_km': _optional(c.get('cost_per_km'), f'Cost of {name}', 0, 1e9),
        })
    if not cables:
        raise InputError('Select at least one cable type.')
    priced = [c['cost_per_km'] is not None for c in cables]
    if any(priced) and not all(priced):
        raise InputError('Enter a cost for every selected cable type, or for none.')

    topology = str(raw.get('topology') or 'radial')
    if topology not in ('radial', 'branched', 'ringed'):
        raise InputError('Unknown topology.')
    method = str(raw.get('method') or 'standard')
    if method not in TIME_LIMITS:
        raise InputError('Unknown method.')
    low, high, default = TIME_LIMITS[method]
    per_string = _optional(raw.get('max_turbines_per_string'), 'Maximum turbines per string', 1, MAX_TURBINES)
    return {
        'turbines': turbines, 'substations': substations, 'cables': cables,
        'areas': _polygons(raw.get('areas'), 'wind farm areas'),
        'exclusions': _polygons(raw.get('exclusions'), 'exclusion zones'),
        'barriers': _lines(raw.get('barriers')),
        'voltage_kv': _number(raw.get('voltage_kv'), 'Array voltage (kV)', 1, 400, default=66),
        'power_factor': _number(raw.get('power_factor'), 'Power factor', 0.5, 1, default=0.95),
        'rating_factor': _number(raw.get('rating_factor'), 'Cable rating factor', 0.1, 2, default=1),
        'topology': topology, 'ring_backup': _flag(raw.get('ring_backup')), 'balanced': _flag(raw.get('balanced')),
        'method': method,
        'time_limit_s': _number(raw.get('time_limit_s'), 'Time limit (s)', low, high, default=default),
        'gap_pct': _number(raw.get('gap_pct'), 'Optimality gap (%)', 0, 20, default=0.5),
        'max_turbines_per_string': None if per_string is None else int(per_string),
        'max_cable_types': int(_optional(raw.get('max_cable_types'), 'Different cable types', 1, MAX_CABLES) or 0) or None,
        'length_allowance_pct': _number(raw.get('length_allowance_pct') or 0, 'Length allowance (%)', 0, 100),
        'extra_per_end_m': _number(raw.get('extra_per_end_m') or 0, 'Extra cable per end (m)', 0, 5000),
        'detour_clearance_m': _number(raw['detour_clearance_m'] if raw.get('detour_clearance_m') not in (None, '')
                                      else 100, 'Clearance of passing cables (m)', 0, 1000),
    }


def worker_python():
    """Interpreter with OptiWindNet, or None."""
    named = os.environ.get('OPTIWINDNET_PYTHON', '').strip()
    if named:
        return named
    if sys.version_info >= (3, 11) and importlib.util.find_spec('optiwindnet') is not None:
        return sys.executable
    for path in (('Scripts', 'python.exe'), ('bin', 'python')):
        candidate = os.path.join(_HERE, '.venv-optiwindnet', *path)
        if os.path.isfile(candidate):
            return candidate
    return None


def array_cables_study(raw, progress=None, cancel_event=None):
    """Run the study. Returns the result as a dict, or {'error': message}; None if cancelled.

    progress(kind, payload) gets ('progress', text) and ('incumbent', result dict).
    """
    try:
        params = clean_params(raw if isinstance(raw, dict) else {})
    except InputError as exc:
        return {'error': str(exc)}
    python = worker_python()
    if python is None:
        return {'error': 'OptiWindNet is not installed on this server. It needs Python 3.11 or newer: see '
                         'array_cables_electrisim.py for the setup.'}
    flags = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    try:
        # -I: the worker imports nothing from the current folder or the user's site-packages
        process = subprocess.Popen([python, '-I', _WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, **flags)
    except OSError as exc:
        return {'error': f'OptiWindNet could not be started ({exc}).'}

    messages, stderr_tail = queue.Queue(), []

    def read_messages():
        for line in process.stdout:
            try:
                messages.put(json.loads(line.decode('utf-8')))
            except ValueError:
                pass
        messages.put(None)

    def read_stderr():
        for line in process.stderr:
            stderr_tail.append(line.decode('utf-8', 'replace').rstrip())
            del stderr_tail[:-30]

    def send_request():
        try:
            process.stdin.write(json.dumps(params).encode('utf-8'))
            process.stdin.close()
        except OSError:
            pass        # the worker has ended; its messages say why

    threads = [threading.Thread(target=f, daemon=True) for f in (read_messages, read_stderr, send_request)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + params['time_limit_s'] + GRACE_S
    incumbent = None
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return None
            if time.monotonic() > deadline:
                if incumbent is None:
                    return {'error': 'OptiWindNet found no layout in time. Use the Fast method or a longer time limit.'}
                incumbent['warnings'] = incumbent.get('warnings', []) + [
                    'The solver was stopped at its time limit; this is the best layout found until then.']
                return incumbent
            try:
                message = messages.get(timeout=0.5)
            except queue.Empty:
                continue
            if message is None:
                print('array cables worker ended without a result:', '\n'.join(stderr_tail), file=sys.stderr)
                if incumbent is not None:
                    incumbent['warnings'] = incumbent.get('warnings', []) + [
                        'The solver ended early; this is the best layout found until then.']
                    return incumbent
                return {'error': 'OptiWindNet ended without a result.'}
            kind = message.get('type')
            if kind == 'result':
                return message['data']
            if kind == 'error':
                return {'error': message.get('message') or 'OptiWindNet failed.'}
            if kind == 'incumbent':
                incumbent = message['data']
                if progress:
                    progress('incumbent', incumbent)
            elif kind == 'progress' and progress:
                progress('progress', message.get('message', ''))
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
