# -*- coding: utf-8 -*-
import logging
import os
import sys

# One thread for matrix operations, set before numpy is loaded: a process whose OpenBLAS has threads must not
# fork (parallel_sweep.py), and up to a few hundred buses one thread is also the fastest.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')


class _SafeTextStream:
    """A closed Windows console makes print() raise OSError 22 and abort the request.

    The browser then reports "Failed to fetch" because the debugger page has no
    CORS header. Swallow console errors and keep the response.
    """

    def __init__(self, stream):
        self._stream = stream

    def write(self, data):
        try:
            return self._stream.write(data)
        except OSError:
            return 0

    def flush(self):
        try:
            self._stream.flush()
        except OSError:
            return None

    def reconfigure(self, **kwargs):
        try:
            return self._stream.reconfigure(**kwargs)
        except OSError:
            return None

    def isatty(self):
        try:
            return self._stream.isatty()
        except OSError:
            return False

    def __getattr__(self, name):
        return getattr(self._stream, name)


if not isinstance(getattr(sys, 'stdout', None), _SafeTextStream):
    sys.stdout = _SafeTextStream(sys.stdout)
if not isinstance(getattr(sys, 'stderr', None), _SafeTextStream):
    sys.stderr = _SafeTextStream(sys.stderr)

# line_buffering: PowerShell/Cursor often capture Werkzeug stderr but drop block-buffered stdout.
sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)


def _log_warnings_to_stdout():
    """Library warnings to stdout, errors to stderr.

    Railway shows every stderr line as an error, so stderr is kept for real errors. Without
    this, the first logging.warning() of a library would send all levels to stderr."""
    root = logging.getLogger()
    if root.handlers:
        return
    below_error = logging.StreamHandler(sys.stdout)
    below_error.setLevel(logging.WARNING)
    below_error.addFilter(lambda record: record.levelno < logging.ERROR)
    errors = logging.StreamHandler(sys.stderr)
    errors.setLevel(logging.ERROR)
    for handler in (below_error, errors):
        handler.setFormatter(logging.Formatter(logging.BASIC_FORMAT))
        root.addHandler(handler)


_log_warnings_to_stdout()


_DEV_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'electrisim-dev.log')


_DEV_LOG_MAX_BYTES = 5 * 1024 * 1024


def _rotate_dev_log_if_large():
    """Keep one previous copy so the dev log cannot grow without bound."""
    try:
        if os.path.getsize(_DEV_LOG_PATH) < _DEV_LOG_MAX_BYTES:
            return
    except OSError:
        return
    os.replace(_DEV_LOG_PATH, _DEV_LOG_PATH + '.1')


def _console(msg):
    """A normal message: stdout plus a file. Not stderr, which Railway shows as an error."""
    line = str(msg)
    try:
        sys.stdout.write(line + '\n')
        sys.stdout.flush()
    except Exception:
        pass
    try:
        _rotate_dev_log_if_large()
        with open(_DEV_LOG_PATH, 'a', encoding='utf-8') as logf:
            logf.write(line + '\n')
            logf.flush()
    except Exception:
        pass


def _parse_frequency(value, default=50.0):
    """Parse a system frequency sent by the frontend (e.g. "50", 60, "60.0").

    The value comes from the request body, so it is parsed as a number and never
    executed as Python code. Non-numeric input raises ValueError.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return float(default)
    if isinstance(value, bool):
        raise ValueError(f"Invalid frequency: {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"Invalid frequency: {value!r}")


def _iec_60909_frequency(value):
    """System frequency of an IEC 60909 short circuit: 50 or 60 Hz.

    IEC 60909 defines both (kappa method C takes fc = 20 or 24 Hz and pandapower refuses any
    other frequency), so a value such as 59.94 Hz is taken as 60 Hz.
    """
    return 60.0 if _parse_frequency(value) >= 55.0 else 50.0


def _coerce_export_flag(value):
    """Normalize JSON export checkboxes from the Electrisim frontend."""
    if value is True or value == 1:
        return True
    if isinstance(value, str) and value.strip().lower() in ('true', '1', 'yes', 'on'):
        return True
    return False


import bus_service
import strict_json
import pandapower_electrisim
import warm_loadflow
import grid_code_pq_electrisim
import grid_code_vq_electrisim
import opendss_electrisim
import opender_electrisim
import arcflash_electrisim
import andes_electrisim
import motor_starting_electrisim
import bess_sizing_study
import json

from flask import Flask, request, jsonify, make_response, Response, stream_with_context
from flask_cors import CORS, cross_origin #żeby działało trzeba wywołać polecenie pip install -U flask-cors==3.0.10 
import pandapower as pp
import pandas as pd
import gzip
import math
import io
import queue
import threading
import re

import numpy as np

from typing import List

import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# Get CORS origins from environment variable or use defaults
_cors_env = os.getenv('CORS_ORIGINS', '').strip()
cors_origins = [o.strip() for o in _cors_env.split(',') if o.strip()] if _cors_env else [
    # Any live-server / Cursor Simple Browser port on loopback
    re.compile(r'^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$'),
    re.compile(r'^https://[\w.-]+\.devtunnels\.ms$'),
    re.compile(r'^https://[\w.-]+\.githubpreview\.dev$'),
    # Production origins
    'https://app.electrisim.com',
    'https://www.electrisim.com',
    'https://electrisim.com',
]

# CORS configuration for both development and production
CORS(app, 
     origins=cors_origins, 
     methods=['GET', 'POST', 'OPTIONS'],
     allow_headers=['Content-Type', 'Authorization', 'Accept', 'Accept-Encoding',
                    'Content-Encoding', 'Access-Control-Allow-Credentials'],
     supports_credentials=True)

app.config['CORS_HEADERS'] = 'Content-Type'
#app.config['CORS_ORIGINS'] = 'http://128.0.0.1:5500' #nie było tego
 #nie było tego
 #@cross_origin()
#@cross_origin(origins=['http://127.0.0.1:5500'],allow_headers=['Content-Type, access-control-allow-origin'])#supports_credentials=True #nie było tego

def _element_typ(item):
    """Return the element type string, or '' if this payload entry is not an element dict."""
    if not isinstance(item, dict):
        return ''
    typ = item.get('typ')
    return typ if isinstance(typ, str) else ''


def _gzip(data):
    """Level 5 packs a study's numbers four times faster than the default (9) into nearly the same size."""
    return gzip.compress(strict_json.strict(data), compresslevel=5)


def _is_json(response):
    """Studies often return their JSON as a plain string, which Flask labels text/html."""
    if response.direct_passthrough or 'Content-Encoding' in response.headers:
        return False
    return response.mimetype in ('application/json', 'application/x-ndjson') or (
        response.mimetype == 'text/html' and not response.is_streamed and response.get_data()[:1] in (b'{', b'['))


@app.after_request
def _strict_json(response):
    """No NaN in any answer; what leaves compressed was cleaned in _gzip."""
    if _is_json(response):
        if response.is_streamed:
            response.response = strict_json.strict_lines(response.response)
        else:
            data = response.get_data()
            clean = strict_json.strict(data)
            if clean is not data:
                response.set_data(clean)
    return response


@app.after_request
def _compress_json(response):
    """Answers made with jsonify leave compressed too; a year of a time series is 15 MB, packed 1.2 MB."""
    if (response.status_code == 200 and response.mimetype == 'application/json' and not response.is_streamed
            and not response.direct_passthrough and 'Content-Encoding' not in response.headers
            and 'gzip' in request.headers.get('Accept-Encoding', '')):
        data = response.get_data()
        if len(data) > 1024:
            response.set_data(_gzip(data))          # sets Content-Length as well
            response.headers['Content-Encoding'] = 'gzip'
            response.headers.add('Vary', 'Accept-Encoding')
    return response


@app.after_request
def add_noindex_header(response):
    """API host is not a website — keep it out of Google Search index."""
    response.headers.setdefault('X-Robots-Tag', 'noindex, nofollow')
    response.headers.setdefault('Access-Control-Allow-Private-Network', 'true')
    return response


def _stream_steps(study):
    """Runs study(progress, cancel_event) in a thread and streams its steps, messages and result as NDJSON.

    The study returns its result, {'error': message}, or None when it was cancelled. It is cancelled when the browser
    closes the connection (Stop)."""
    def _stream():
        q = queue.Queue()
        cancel_event = threading.Event()

        def _worker():
            try:
                out = study(lambda kind, payload: q.put((kind, payload)), cancel_event)
            except Exception as ex:
                out = {'error': str(ex)}
            q.put(('end', out))

        threading.Thread(target=_worker, daemon=True).start()
        try:
            while True:
                try:
                    kind, payload = q.get(timeout=5)
                except queue.Empty:
                    yield json.dumps({'type': 'heartbeat'}) + '\n'
                    continue
                if kind == 'progress':
                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                elif kind in ('steps', 'step'):         # the list of steps, and where the study is on it
                    yield json.dumps({'type': kind, 'data': payload}, ensure_ascii=False) + '\n'
                else:
                    if payload is None:
                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}) + '\n'
                    elif payload.get('error'):
                        yield json.dumps({'type': 'error', 'message': payload['error']}, ensure_ascii=False) + '\n'
                    else:
                        yield json.dumps({'type': 'result', 'data': payload}, ensure_ascii=False, separators=(',', ':')) + '\n'
                    break
        finally:
            # the browser closed the connection or the study is over: end the solver process and the next step
            cancel_event.set()

    resp = Response(stream_with_context(_stream()), mimetype='application/x-ndjson')
    resp.headers['Cache-Control'] = 'no-cache'
    resp.headers['X-Accel-Buffering'] = 'no'
    return resp


@app.route('/robots.txt', methods=['GET'])
def robots_txt():
    body = 'User-agent: *\nDisallow: /\n'
    resp = make_response(body)
    resp.headers['Content-Type'] = 'text/plain; charset=utf-8'
    return resp


#pobieranie danych z frontend
@app.route('/', methods=['GET'])
def index():
        return 'Please send data to backend'

@app.before_request
def _log_incoming_request():
    _console(f"[incoming] {request.method} {request.path} from {request.remote_addr}")


@app.before_request
def _decompress_gzip_body():
    """Accept gzip JSON uploads. The browser sends the load-flow model compressed."""
    if request.method not in ('POST', 'PUT', 'PATCH'):
        return None
    encoding = (request.headers.get('Content-Encoding') or '').lower()
    if 'gzip' not in encoding:
        return None
    raw = request.get_data(cache=True)
    if not raw:
        return None
    try:
        decoded = gzip.decompress(raw)
    except OSError:
        return jsonify({'error': 'Could not decompress gzip request body.'}), 400
    request._cached_data = decoded
    request.environ['CONTENT_LENGTH'] = str(len(decoded))
    request.environ.pop('HTTP_CONTENT_ENCODING', None)
    return None


def _json_text_response(text):
    """A JSON string as the response body, gzip compressed when the browser accepts it."""
    body = text.encode('utf-8')
    compress = 'gzip' in request.headers.get('Accept-Encoding', '') and len(body) > 1024
    response = make_response(gzip.compress(body) if compress else body)
    if compress:
        response.headers['Content-Encoding'] = 'gzip'
    response.headers['Content-Type'] = 'application/json'
    return response


@app.route('/', methods=['POST'])
def simulation():
    try:
        in_data = request.get_json(force=True, silent=True)
        if not isinstance(in_data, dict):
            return jsonify({
                'error': 'Request body must be a JSON object with simulation elements.'
            }), 400
        try:
            _typs = sorted({
                _element_typ(v) for v in in_data.values() if _element_typ(v)
            })
            _console(f"payload keys={len(in_data)} typs={_typs[:16]}")
        except Exception:
            _console('payload (unprintable)')
       
        bus_service.switch_off_with_busbars(in_data)
        Busbars = {}

        # Cable current rating (ampacity) per IEC 60287 / CIGRE TB 880 - no network needed
        cable_amp_params = in_data.get('cable_ampacity_params')
        if isinstance(cable_amp_params, dict) and cable_amp_params.get('typ') == 'CableAmpacityIEC60287':
            import cable_ampacity_iec60287
            user_email = cable_amp_params.get('user_email', 'unknown@user.com')
            _console(f"=== CABLE AMPACITY (IEC 60287) REQUESTED BY USER: {user_email} ===")
            response_data = cable_ampacity_iec60287.cable_ampacity_study(cable_amp_params)
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = _gzip(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            return response_data

        # Array cable layout of an offshore wind farm (Map Editor, OptiWindNet) - no network needed
        array_cable_params = in_data.get('array_cables_params')
        if isinstance(array_cable_params, dict) and array_cable_params.get('typ') == 'ArrayCablesOptiWindNet':
            import array_cables_electrisim
            user_email = array_cable_params.get('user_email', 'unknown@user.com')
            _console(f"=== ARRAY CABLE LAYOUT (OPTIWINDNET) REQUESTED BY USER: {user_email} ===")

            def _array_cables_ndjson_stream():
                q = queue.Queue()
                cancel_event = threading.Event()

                def _worker():
                    try:
                        out = array_cables_electrisim.array_cables_study(
                            array_cable_params, lambda kind, payload: q.put((kind, payload)), cancel_event)
                    except Exception as ex:
                        out = {'error': str(ex)}
                    q.put(('end', out))

                threading.Thread(target=_worker, daemon=True).start()
                try:
                    while True:
                        try:
                            kind, payload = q.get(timeout=5)
                        except queue.Empty:
                            yield json.dumps({'type': 'heartbeat'}) + '\n'
                            continue
                        if kind == 'progress':
                            yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                        elif kind == 'incumbent':
                            yield json.dumps({'type': 'incumbent', 'data': payload}, ensure_ascii=False,
                                             separators=(',', ':')) + '\n'
                        else:
                            if payload is None:
                                yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}) + '\n'
                            elif payload.get('error'):
                                yield json.dumps({'type': 'error', 'message': payload['error']},
                                                 ensure_ascii=False) + '\n'
                            else:
                                yield json.dumps({'type': 'result', 'data': payload}, ensure_ascii=False,
                                                 separators=(',', ':')) + '\n'
                            break
                finally:
                    # the browser closed the connection (Stop) or the study is over: end the solver process
                    cancel_event.set()

            resp = Response(stream_with_context(_array_cables_ndjson_stream()), mimetype='application/x-ndjson')
            resp.headers['Cache-Control'] = 'no-cache'
            resp.headers['X-Accel-Buffering'] = 'no'
            return resp

        # Design of the electrical system of an offshore wind farm, from the turbines to the grid - it builds the network itself
        owf_design_params = in_data.get('owf_design_params')
        if isinstance(owf_design_params, dict) and owf_design_params.get('typ') == 'OffshoreWindFarmDesign':
            import owf_design_electrisim
            user_email = owf_design_params.get('user_email', 'unknown@user.com')
            _console(f"=== OFFSHORE WIND FARM DESIGN REQUESTED BY USER: {user_email} ===")
            return _stream_steps(lambda progress, cancel_event: owf_design_electrisim.owf_design_study(owf_design_params, progress, cancel_event))

        # Microgrid of a whole commune: solar farms, battery, heat pumps, network and price - it builds the network itself
        microgrid_params = in_data.get('microgrid_design_params')
        if isinstance(microgrid_params, dict) and microgrid_params.get('typ') == 'MicrogridDesign':
            import microgrid_design_electrisim
            user_email = microgrid_params.get('user_email', 'unknown@user.com')
            _console(f"=== MICROGRID DESIGN REQUESTED BY USER: {user_email} ===")
            return _stream_steps(lambda progress, cancel_event: microgrid_design_electrisim.microgrid_design_study(microgrid_params, progress, cancel_event))

        # BESS dispatch reversal / P-step voltage screening (OpenDER + OpenDSS)
        bess_rev_params = in_data.get('bess_dispatch_reversal_params')
        if isinstance(bess_rev_params, dict) and bess_rev_params.get('typ') == 'BessDispatchReversalOpenDss':
            user_email = bess_rev_params.get('user_email', 'unknown@user.com')
            _console(f"=== BESS DISPATCH REVERSAL REQUESTED BY USER: {user_email} ===")
            response_data = opender_electrisim.bess_dispatch_reversal(in_data, bess_rev_params)
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = _gzip(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            return response_data

        # DG Interconnection Screening (OpenDSS)
        dg_params = in_data.get('dg_interconnection_params')
        if isinstance(dg_params, dict) and 'DgInterconnectionOpenDss' in str(dg_params.get('typ', '')):
            user_email = dg_params.get('user_email', 'unknown@user.com')
            print(f"=== DG INTERCONNECTION SCREENING REQUESTED BY USER: {user_email} ===")
            response_data = opendss_electrisim.dg_interconnection_screening(in_data, dg_params)
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = _gzip(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            return response_data

        # Export of the diagram to DIgSILENT PowerFactory (DGS file)
        pf_export_params = in_data.get('powerfactory_export_params')
        if isinstance(pf_export_params, dict) and pf_export_params.get('typ') == 'PowerFactoryExport':
            import powerfactory_export
            print(f"=== POWERFACTORY EXPORT REQUESTED BY USER: {pf_export_params.get('user_email', 'unknown@user.com')} ===")
            try:
                out = powerfactory_export.export(pf_export_params, in_data)
            except Exception as ex:
                import traceback            # local to this function: its last lines import it as well
                traceback.print_exc()
                out = {'error': str(ex)}
            response = make_response(_gzip(json.dumps(out).encode('utf-8')))
            response.headers['Content-Encoding'] = 'gzip'
            response.headers['Content-Type'] = 'application/json'
            return response

        # Export of the diagram as a PSS/E or MATPOWER case
        network_export_params = in_data.get('network_export_params')
        if isinstance(network_export_params, dict) and network_export_params.get('typ') == 'NetworkExport':
            import bus_branch_export
            print(f"=== EXPORT ({network_export_params.get('format')}) REQUESTED BY USER: {network_export_params.get('user_email', 'unknown@user.com')} ===")
            try:
                out = bus_branch_export.export(network_export_params, in_data)
            except Exception as ex:
                if not isinstance(ex, ValueError):
                    import traceback
                    traceback.print_exc()
                out = {'error': str(ex)}
            response = make_response(_gzip(json.dumps(out).encode('utf-8')))
            response.headers['Content-Encoding'] = 'gzip'
            response.headers['Content-Type'] = 'application/json'
            return response

        # BESS preliminary design study
        bess_prelim_params = in_data.get('bess_preliminary_params')
        if isinstance(bess_prelim_params, dict) and bess_prelim_params.get('typ') == 'BessPreliminaryPandaPower':
            import bess_preliminary_electrisim
            user_email = bess_prelim_params.get('user_email', 'unknown@user.com')
            print(f"=== BESS PRELIMINARY DESIGN REQUESTED BY USER: {user_email} ===")
            frequency = float(bess_prelim_params.get('frequency', 50))
            net = pp.create_empty_network(f_hz=frequency)
            Busbars = pandapower_electrisim.create_busbars(in_data, net)
            pandapower_electrisim.create_other_elements(in_data, net, None, Busbars)
            use_stream = bool(bess_prelim_params.get('rpc_stream', False))
            if use_stream:
                def _prelim_ndjson_stream():
                    q = queue.Queue()
                    cancel_event = threading.Event()

                    def _progress_cb(msg):
                        if cancel_event.is_set():
                            raise grid_code_pq_electrisim.GridCodePqCancelled('Stopped by user')
                        q.put(('p', msg))

                    def _worker():
                        try:
                            rp = {**bess_prelim_params, '_progress_callback': _progress_cb, '_cancel_event': cancel_event}
                            out = bess_preliminary_electrisim.bess_preliminary_study(net, rp, in_data)
                            q.put(('d', out))
                        except grid_code_pq_electrisim.GridCodePqCancelled:
                            q.put(('c', 'Stopped by user'))
                        except Exception as ex:
                            q.put(('e', str(ex)))

                    threading.Thread(target=_worker, daemon=True).start()
                    try:
                        while True:
                            try:
                                kind, payload = q.get(timeout=10)
                            except queue.Empty:
                                if cancel_event.is_set():
                                    yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    break
                                yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                continue
                            if kind == 'p':
                                yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                            elif kind == 'd':
                                raw = payload if isinstance(payload, str) else json.dumps(payload)
                                try:
                                    obj = json.loads(raw)
                                except Exception:
                                    yield json.dumps({'type': 'error', 'message': 'Invalid study JSON'}, ensure_ascii=False) + '\n'
                                    break
                                if isinstance(obj, dict) and obj.get('error'):
                                    yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                    break
                                yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                                break
                            elif kind == 'c':
                                yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                break
                            elif kind == 'e':
                                yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                break
                    except GeneratorExit:
                        cancel_event.set()

                resp = Response(
                    stream_with_context(_prelim_ndjson_stream()),
                    mimetype='application/x-ndjson',
                )
                resp.headers['Cache-Control'] = 'no-cache'
                resp.headers['X-Accel-Buffering'] = 'no'
                return resp
            response_data = bess_preliminary_electrisim.bess_preliminary_study(net, bess_prelim_params, in_data)
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = _gzip(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            return response_data

        # Check for BESS sizing request first (it's in a nested structure)
        bess_params = in_data.get('bess_sizing_params')
        if isinstance(bess_params, dict) and bess_params.get('typ') == 'BessSizingPandaPower':
            # Extract user email for logging
            user_email = bess_params.get('user_email', 'unknown@user.com')
            print(f"=== BESS SIZING REQUESTED BY USER: {user_email} ===")
            
            # Extract BESS sizing parameters
            frequency = float(bess_params.get('frequency', 50))
            algorithm = bess_params.get('algorithm', 'nr')
            calculation_mode = bess_params.get('calculationMode', 'single')
            
            # Check if multiple scenarios mode
            if calculation_mode == 'multiple' and 'scenarios' in bess_params:
                scenarios = bess_params.get('scenarios', [])
                print(f"=== MULTIPLE SCENARIOS MODE: {len(scenarios)} scenarios ===")
                
                scenario_results = []
                for scenario in scenarios:
                    scenario_name = scenario.get('name', 'Unknown')
                    scenario_p = float(scenario.get('p', 0.0))
                    scenario_q = float(scenario.get('q', 0.0))
                    
                    print(f"=== Processing scenario: {scenario_name} (P={scenario_p} MW, Q={scenario_q} Mvar) ===")
                    
                    # Create fresh network for each scenario (as in notebook)
                    net = pp.create_empty_network(f_hz=frequency)
                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, None, Busbars)
                    
                    # Create scenario-specific params
                    scenario_params = bess_params.copy()
                    scenario_params['targetP'] = scenario_p
                    scenario_params['targetQ'] = scenario_q
                    
                    # Run BESS sizing calculation for this scenario
                    scenario_result_json = bess_sizing_study.bess_sizing(net, scenario_params)
                    scenario_result = json.loads(scenario_result_json)
                    
                    # Add scenario name to result
                    scenario_result['scenario_name'] = scenario_name
                    scenario_result['scenario_p'] = scenario_p
                    scenario_result['scenario_q'] = scenario_q
                    scenario_results.append(scenario_result)
                
                # Aggregate results
                response_data = json.dumps({
                    'calculationMode': 'multiple',
                    'scenarios': scenario_results,
                    'total_scenarios': len(scenarios)
                })
            else:
                # Single target mode (existing logic)
                print(f"=== SINGLE TARGET MODE ===")
                
                # Create network
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                # Process all elements (create_other_elements loops internally, so call once)
                pandapower_electrisim.create_other_elements(in_data, net, None, Busbars)
                
                # Run BESS sizing calculation
                response_data = bess_sizing_study.bess_sizing(net, bess_params)
            
            # Check if client accepts gzip compression
            accept_encoding = request.headers.get('Accept-Encoding', '')
            if 'gzip' in accept_encoding and len(response_data) > 1024:
                compressed = _gzip(response_data.encode('utf-8'))
                response = make_response(compressed)
                response.headers['Content-Encoding'] = 'gzip'
                response.headers['Content-Type'] = 'application/json'
                response.headers['Content-Length'] = len(compressed)
                return response
            else:
                return response_data
              
        #utworzenie sieci - w pierwszej petli sczytujemy parametry symulacji i tworzymy szyny
        for x in in_data:    
            typ = _element_typ(in_data[x])
            if not typ:
                continue
            if "FuseCharacteristicPreviewPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== FUSE CHARACTERISTIC PREVIEW: {user_email} ===")
                body = pandapower_electrisim.fuse_characteristic_preview(in_data[x])
                return Response(body, mimetype='application/json')

            if "OptimalPowerFlowPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract OPF parameters
                opf_params = {
                    'opf_type': in_data[x]['opf_type'],
                    'frequency': _parse_frequency(in_data[x]['frequency']),
                    'ac_algorithm': in_data[x].get('ac_algorithm') or 'pypower',
                    'dc_algorithm': in_data[x].get('dc_algorithm') or 'pypower',
                    'calculate_voltage_angles': in_data[x]['calculate_voltage_angles'],
                    'init': in_data[x]['init'],
                    'delta': in_data[x]['delta'],
                    'trafo_model': in_data[x].get('trafo_model') or 't',
                    'trafo_loading': in_data[x].get('trafo_loading') or 'current',
                    'numba': in_data[x]['numba'],
                    'suppress_warnings': in_data[x]['suppress_warnings'],
                    'cost_function': in_data[x]['cost_function'],
                    'cost_currency': in_data[x].get('cost_currency') or 'EUR',
                    'generator_cost_cp1': in_data[x].get('generator_cost_cp1') or {},
                    'generator_cost_cp2': in_data[x].get('generator_cost_cp2') or {},
                    'ext_grid_cost_cp1': in_data[x].get('ext_grid_cost_cp1') or {},
                    'ext_grid_cost_cp2': in_data[x].get('ext_grid_cost_cp2') or {},
                    'storage_cost_cp1': in_data[x].get('storage_cost_cp1') or {},
                    'storage_cost_cp2': in_data[x].get('storage_cost_cp2') or {},
                    'sgen_cost_cp1': in_data[x].get('sgen_cost_cp1') or {},
                    'sgen_cost_cp2': in_data[x].get('sgen_cost_cp2') or {},
                    'load_cost_cp1': in_data[x].get('load_cost_cp1') or {},
                    'load_cost_cp2': in_data[x].get('load_cost_cp2') or {},
                    'dcline_cost_cp1': in_data[x].get('dcline_cost_cp1') or {},
                    'dcline_cost_cp2': in_data[x].get('dcline_cost_cp2') or {},
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=opf_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run optimal power flow
                response = pandapower_electrisim.optimalPowerFlow(net, opf_params)
                return jsonify(response) # Changed to jsonify for direct dict return
            
            if "PowerFlowPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== LOAD FLOW SIMULATION REQUESTED BY USER: {user_email} ===")

                response_data = warm_loadflow.solve_if_cached(in_data, x)
                if response_data is None:
                    _console("FULL load flow: building the pandapower model")
                    frequency=_parse_frequency(in_data[x]['frequency'])
                    algorithm=in_data[x]['algorithm']
                    calculate_voltage_angles = in_data[x]['calculate_voltage_angles']
                    init = in_data[x]['initialization']
                    export_python = in_data[x].get('exportPython', False)  # Export Python code flag
                    rc2, rc3, rcs = pandapower_electrisim._resolve_controller_family_flags(in_data[x])
                    _console(
                        f"Load flow controller ticks: 2w={rc2} 3w={rc3} shunt={rcs} "
                        f"raw_shunt={in_data[x].get('run_control_shunt')!r}"
                    )

                    net = pandapower_electrisim.electrisim_empty_network(f_hz=frequency)

                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                    pandapower_electrisim.apply_load_flow_dialog_settings(net, in_data[x])
                    pandapower_electrisim.apply_ext_grid_source_impedance(net, in_data[x])

                    response_data = pandapower_electrisim.powerflow(
                        net, algorithm, calculate_voltage_angles, init, export_python, in_data, Busbars,
                        run_control_trafo2w=rc2, run_control_trafo3w=rc3, run_control_shunt=rcs,
                    )
                    response_data = warm_loadflow.remember_after_full(
                        response_data, net, Busbars, in_data[x], user_email,
                    )  

                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data
            
            
            if "RPCAnalysisPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== RPC ANALYSIS REQUESTED BY USER: {user_email} ===")

                frequency = float(in_data[x].get('frequency', 50))
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                q_mode = in_data[x].get('q_capability_mode', 'from_rating')
                if q_mode == 'from_sgen_curve':
                    pandapower_electrisim.apply_sgen_q_capability_curves(
                        net, in_data, rpc_use_diagram_curves=True)

                rpc_params = {
                    'pcc_bus_name': in_data[x].get('pcc_bus_name'),
                    'ext_grid_name': in_data[x].get('ext_grid_name'),
                    'generator_names': in_data[x].get('generator_names', []),
                    'voltage_levels': [float(v) for v in in_data[x].get('voltage_levels', [1.0])],
                    'p_min_mw': in_data[x].get('p_min_mw', 0),
                    'p_max_mw': in_data[x].get('p_max_mw', 0),
                    'p_steps': in_data[x].get('p_steps', 10),
                    'q_capability_mode': q_mode,
                    'limit_overloads': in_data[x].get('limit_overloads', False),
                    'max_loading_percent': in_data[x].get('max_loading_percent', 100),
                    'requirements': in_data[x].get('requirements', None),
                    'uq_requirements': in_data[x].get('uq_requirements', None),
                    'verbose_iwamoto': in_data[x].get('verbose_iwamoto', False),
                    'run_control': in_data[x].get('run_control', False),
                    'grid_code_template_key': in_data[x].get('grid_code_template_key'),
                    'grid_code_template_name': in_data[x].get('grid_code_template_name'),
                    'uq_grid_code_template_key': in_data[x].get('uq_grid_code_template_key'),
                    'uq_grid_code_template_name': in_data[x].get('uq_grid_code_template_name'),
                }
                for _rpc_flag in ('run_control_trafo2w', 'run_control_trafo3w', 'run_control_shunt'):
                    if _rpc_flag in in_data[x]:
                        rpc_params[_rpc_flag] = in_data[x].get(_rpc_flag)

                use_rpc_stream = bool(in_data[x].get('rpc_stream', False))

                if use_rpc_stream:

                    def _rpc_ndjson_stream():
                        q = queue.Queue()

                        def _progress_cb(msg):
                            q.put(('p', msg))

                        def _worker():
                            try:
                                rp = {**rpc_params, '_progress_callback': _progress_cb}
                                out = pandapower_electrisim.reactive_power_capability(net, rp)
                                q.put(('d', out))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()

                        while True:
                            try:
                                kind, payload = q.get(timeout=10)
                            except queue.Empty:
                                # Heartbeat: keep the HTTP/2 stream from going idle (dev tunnels /
                                # proxies drop long-silent connections). Frontend ignores this type.
                                yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                continue
                            if kind == 'p':
                                yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                            elif kind == 'e':
                                yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                return
                            elif kind == 'd':
                                raw = payload
                                break

                        if raw is None:
                            yield json.dumps({'type': 'error', 'message': 'No RPC result'}, ensure_ascii=False) + '\n'
                            return
                        try:
                            obj = json.loads(raw)
                        except Exception:
                            yield json.dumps({'type': 'error', 'message': 'Invalid RPC JSON'}, ensure_ascii=False) + '\n'
                            return
                        if isinstance(obj, dict) and obj.get('error'):
                            yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                            return
                        yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'

                    resp = Response(
                        stream_with_context(_rpc_ndjson_stream()),
                        mimetype='application/x-ndjson'
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = pandapower_electrisim.reactive_power_capability(net, rpc_params)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "GridCodePqPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== GRID CODE COMPLIANCE (P-Q) REQUESTED BY USER: {user_email} ===")

                frequency = float(in_data[x].get('frequency', 50))
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                q_mode = in_data[x].get('q_capability_mode', 'from_rating')
                if q_mode == 'from_sgen_curve':
                    pandapower_electrisim.apply_sgen_q_capability_curves(
                        net, in_data, rpc_use_diagram_curves=True)

                pq_params = dict(in_data[x])
                use_pq_stream = bool(in_data[x].get('rpc_stream', False))

                if use_pq_stream:

                    def _pq_ndjson_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            if cancel_event.is_set():
                                raise grid_code_pq_electrisim.GridCodePqCancelled('Stopped by user')
                            q.put(('p', msg))

                        def _worker():
                            try:
                                rp = {
                                    **pq_params,
                                    '_progress_callback': _progress_cb,
                                    '_cancel_event': cancel_event,
                                }
                                out = grid_code_pq_electrisim.grid_code_pq_capability(net, rp, in_data)
                                q.put(('d', out))
                            except grid_code_pq_electrisim.GridCodePqCancelled:
                                q.put(('c', 'Stopped by user'))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()

                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    if cancel_event.is_set():
                                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                        return
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'e':
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'd':
                                    raw = payload
                                    break

                            if raw is None:
                                yield json.dumps({'type': 'error', 'message': 'No P-Q result'}, ensure_ascii=False) + '\n'
                                return
                            try:
                                obj = json.loads(raw)
                            except Exception:
                                yield json.dumps({'type': 'error', 'message': 'Invalid P-Q JSON'}, ensure_ascii=False) + '\n'
                                return
                            if isinstance(obj, dict) and obj.get('error'):
                                yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                return
                            yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                        except GeneratorExit:
                            cancel_event.set()
                            raise
                        except Exception:
                            cancel_event.set()
                            raise

                    resp = Response(
                        stream_with_context(_pq_ndjson_stream()),
                        mimetype='application/x-ndjson'
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = grid_code_pq_electrisim.grid_code_pq_capability(net, pq_params, in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "GridCodeVqPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== GRID CODE COMPLIANCE (V-Q) REQUESTED BY USER: {user_email} ===")

                frequency = float(in_data[x].get('frequency', 50))
                net = pp.create_empty_network(f_hz=frequency)
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                q_mode = in_data[x].get('q_capability_mode', 'from_rating')
                if q_mode == 'from_sgen_curve':
                    pandapower_electrisim.apply_sgen_q_capability_curves(
                        net, in_data, rpc_use_diagram_curves=True)

                vq_params = dict(in_data[x])
                use_vq_stream = bool(in_data[x].get('rpc_stream', False))

                if use_vq_stream:

                    def _vq_ndjson_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            if cancel_event.is_set():
                                raise grid_code_vq_electrisim.GridCodeVqCancelled('Stopped by user')
                            q.put(('p', msg))

                        def _worker():
                            try:
                                rp = {
                                    **vq_params,
                                    '_progress_callback': _progress_cb,
                                    '_cancel_event': cancel_event,
                                }
                                out = grid_code_vq_electrisim.grid_code_vq_capability(net, rp, in_data)
                                q.put(('d', out))
                            except grid_code_vq_electrisim.GridCodeVqCancelled:
                                q.put(('c', 'Stopped by user'))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()

                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    if cancel_event.is_set():
                                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                        return
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'e':
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                    return
                                elif kind == 'd':
                                    raw = payload
                                    break

                            if raw is None:
                                yield json.dumps({'type': 'error', 'message': 'No V-Q result'}, ensure_ascii=False) + '\n'
                                return
                            try:
                                obj = json.loads(raw)
                            except Exception:
                                yield json.dumps({'type': 'error', 'message': 'Invalid V-Q JSON'}, ensure_ascii=False) + '\n'
                                return
                            if isinstance(obj, dict) and obj.get('error'):
                                yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                return
                            yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                        except GeneratorExit:
                            cancel_event.set()
                            raise
                        except Exception:
                            cancel_event.set()
                            raise

                    resp = Response(
                        stream_with_context(_vq_ndjson_stream()),
                        mimetype='application/x-ndjson'
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = grid_code_vq_electrisim.grid_code_vq_capability(net, vq_params, in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ShortCircuitPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')

                # The system frequency sets the DC time constant of the breaking current and the
                # line charging (C0) that carries single-phase faults on unearthed systems.
                net = pp.create_empty_network(f_hz=_iec_60909_frequency(in_data[x].get('frequency', '50')))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                export_python = _coerce_export_flag(in_data[x].get('exportPython', False))
                response_data = pandapower_electrisim.shortcircuit(
                    net, in_data[x], in_data, export_python=export_python, Busbars=Busbars,
                )
                
                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ShortCircuitAnsi" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== ANSI/IEEE C37 SHORT CIRCUIT REQUESTED BY USER: {user_email} ===")

                import ansi_shortcircuit_electrisim
                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = ansi_shortcircuit_electrisim.shortcircuit_with_optional_pre_post(
                    net, in_data[x], in_data
                )

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "PoiFaultStudy" in typ:
                import poi_fault_study_electrisim

                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = poi_fault_study_electrisim.poi_fault_study(
                    net, in_data[x], in_data
                )
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "ArcFlashPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== ARC FLASH REQUESTED BY USER: {user_email} ===")

                net = pp.create_empty_network()
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = arcflash_electrisim.arcflash(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "MotorStartingPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== MOTOR STARTING REQUESTED BY USER: {user_email} ===")

                mode = str(in_data[x].get('mode', 'steady')).lower()
                if mode in ('dynamic', 'transient', 'tds', 'andes'):
                    # andes_electrisim.build_system reads the system frequency from the same params.
                    response_data = motor_starting_electrisim.motor_starting(None, in_data[x], in_data)
                else:
                    # The load flows before, during and after the start use the system frequency
                    # for the line and cable charging, like the dynamic mode.
                    net = pp.create_empty_network(f_hz=_parse_frequency(in_data[x].get('frequency', '50')))
                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                    response_data = motor_starting_electrisim.motor_starting(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "TransientStabilityAndes" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== TRANSIENT STABILITY (ANDES) REQUESTED BY USER: {user_email} ===")
                response_data = andes_electrisim.run_tds(in_data, in_data[x])
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "EigenvalueAndes" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== EIGENVALUE ANALYSIS (ANDES) REQUESTED BY USER: {user_email} ===")
                response_data = andes_electrisim.run_eig(in_data, in_data[x])
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "ShortCircuitOpenDss" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                frequency = int(in_data[x].get('frequency', 50))
                fault_type = in_data[x].get('fault', '3ph')
                export_open_dss_results = _coerce_export_flag(in_data[x].get('exportOpenDSSResults', False))
                export_commands = _coerce_export_flag(in_data[x].get('exportCommands', False))

                response_data = opendss_electrisim.shortcircuit(
                    in_data,
                    frequency=frequency,
                    fault_type=fault_type,
                    export_open_dss_results=export_open_dss_results,
                    export_commands=export_commands,
                    fault_bus_mode=in_data[x].get('fault_bus_mode', 'all'),
                    fault_bus_ids=in_data[x].get('fault_bus_ids') or [],
                    fault_bus_names=in_data[x].get('fault_bus_names') or [],
                )

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data
           
            if "DgInterconnectionOpenDss" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== DG INTERCONNECTION SCREENING REQUESTED BY USER: {user_email} ===")
                response_data = opendss_electrisim.dg_interconnection_screening(in_data, in_data[x])
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "PowerFlowOpenDss" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract OpenDSS parameters based on OpenDSS documentation
                # Reference: https://opendss.epri.com/PowerFlow.html
                frequency = float(in_data[x]['frequency'])  # Base frequency (Hz)
                analysis_type = in_data[x].get('analysisType', 'loadflow')
                mode = in_data[x].get('mode', 'Snapshot')  # Solution mode (Snapshot, Daily, Dutycycle, Yearly)
                algorithm = in_data[x].get('algorithm', 'Normal')  # Solution algorithm (Normal, Newton)
                loadmodel = in_data[x].get('loadmodel', 'Powerflow')  # Load model (Powerflow, Admittance)
                harmonics = in_data[x].get('harmonics', '3,5,7,11,13')
                neglect_load_y = bool(in_data[x].get('neglectLoadY', False))
                max_iterations = int(in_data[x].get('maxIterations', 100))  # Maximum iterations
                tolerance = float(in_data[x].get('tolerance', 0.0001))  # Convergence tolerance
                controlmode = in_data[x].get('controlmode', 'Static')  # Control mode (Static, Event, Time)
                export_commands = in_data[x].get('exportCommands', False)  # Export OpenDSS commands flag
                monte_carlo_number = in_data[x].get('monteCarloNumber', 100)
                monte_carlo_random = in_data[x].get('monteCarloRandom', 'Uniform')
                monte_carlo_hour = in_data[x].get('monteCarloHour')
                
                # For backwards compatibility, default to standard power flow when analysisType is missing
                if str(analysis_type).lower() == 'harmonic':
                    response_data = opendss_electrisim.harmonic_analysis(
                        in_data,
                        frequency,
                        mode,
                        algorithm,
                        loadmodel,
                        max_iterations,
                        tolerance,
                        controlmode,
                        harmonics,
                        neglect_load_y,
                        export_commands,
                        operating_point_network=in_data[x].pop('operatingPointNetwork', None),
                        scan={
                            'bus_ids': in_data[x].get('scanBusIds') or [],
                            'max_order': in_data[x].get('scanMaxOrder'),
                            'step': in_data[x].get('scanStep'),
                        },
                    )
                else:
                    response_data = opendss_electrisim.powerflow(
                        in_data, 
                        frequency, 
                        mode,
                        algorithm, 
                        loadmodel,
                        max_iterations, 
                        tolerance, 
                        controlmode,
                        export_commands,
                        monte_carlo_number,
                        monte_carlo_random,
                        monte_carlo_hour
                    )
                
                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data
            
            if "DataCenterSiteScreeningPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                import data_center_site_screening_electrisim

                screening_params = {
                    'site_load_ids': in_data[x].get('site_load_ids', ''),
                    'mw_sizes': in_data[x].get('mw_sizes', '300,500,1000'),
                    'power_factor': in_data[x].get('power_factor', '0.95'),
                    'include_n11': in_data[x].get('include_n11', 'true'),
                    'element_type': in_data[x].get('element_type', 'all'),
                    'voltage_limits': in_data[x].get('voltage_limits', 'true'),
                    'thermal_limits': in_data[x].get('thermal_limits', 'true'),
                    'min_vm_pu': in_data[x].get('min_vm_pu', '0.95'),
                    'max_vm_pu': in_data[x].get('max_vm_pu', '1.05'),
                    'max_loading_percent': in_data[x].get('max_loading_percent', '100'),
                }
                use_stream = in_data[x].get('rpc_stream') in (True, 'true', '1', 1, 'yes')

                def _run_site_screening(progress_cb=None, cancel_event=None):
                    if progress_cb:
                        progress_cb('Building network model…')
                    net = pp.create_empty_network()
                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                    if progress_cb:
                        progress_cb('Network model ready.')
                    rp = dict(screening_params)
                    if progress_cb:
                        rp['_progress_callback'] = progress_cb
                    if cancel_event is not None:
                        rp['_cancel_event'] = cancel_event
                    return data_center_site_screening_electrisim.site_screening_analysis(net, rp)

                if use_stream:
                    def _site_ndjson_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            if cancel_event.is_set():
                                raise data_center_site_screening_electrisim.SiteScreeningCancelled('Stopped by user')
                            q.put(('p', msg))

                        def _worker():
                            try:
                                out = _run_site_screening(_progress_cb, cancel_event)
                                q.put(('d', out))
                            except data_center_site_screening_electrisim.SiteScreeningCancelled:
                                q.put(('c', 'Stopped by user'))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()
                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    if cancel_event.is_set():
                                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                        break
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                elif kind == 'd':
                                    raw = payload if isinstance(payload, str) else json.dumps(payload)
                                    try:
                                        obj = json.loads(raw)
                                    except Exception:
                                        yield json.dumps({'type': 'error', 'message': 'Invalid study JSON'}, ensure_ascii=False) + '\n'
                                        break
                                    if isinstance(obj, dict) and obj.get('error'):
                                        yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                        break
                                    yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                                    break
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    break
                                elif kind == 'e':
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                    break
                        except GeneratorExit:
                            cancel_event.set()

                    resp = Response(
                        stream_with_context(_site_ndjson_stream()),
                        mimetype='application/x-ndjson',
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = _run_site_screening()

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "DataCenterLoadLossPandaPower" in typ:
                import data_center_load_loss_electrisim

                net = pp.create_empty_network(f_hz=_parse_frequency(in_data[x].get('frequency', '60')))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = data_center_load_loss_electrisim.load_loss_study(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "TransientAnalysisPandaPower" in typ:
                # Transient analysis: EMT waveforms (with an ATP-EMTP file), ANDES stability, or both coupled
                import transient_analysis_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== TRANSIENT ANALYSIS ({in_data[x].get('mode') or 'fast'}) REQUESTED BY USER: {user_email} ===")

                def _transient_network(key=x):
                    net = pp.create_empty_network(f_hz=_parse_frequency(in_data[key].get('frequency', '50')))
                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, key, Busbars)
                    return net

                response_data = transient_analysis_electrisim.transient_analysis(in_data, x, _transient_network)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "OvervoltageCascadePandaPower" in typ:
                import overvoltage_cascade_electrisim

                net = pp.create_empty_network(f_hz=_parse_frequency(in_data[x].get('frequency', '50')))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = overvoltage_cascade_electrisim.overvoltage_cascade_study(net, in_data[x], in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if typ.startswith("NetworkStudy"):
                import network_studies
                study = str(in_data[x].get('study') or '')
                print(f"=== NETWORK STUDY '{study}' REQUESTED BY USER: {in_data[x].get('user_email', 'unknown@user.com')} ===")
                net = None
                if network_studies.needs_network(study):
                    net = pp.create_empty_network(f_hz=_parse_frequency(in_data[x].get('frequency', '50')))
                    Busbars = pandapower_electrisim.create_busbars(in_data, net)
                    pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                return _json_text_response(network_studies.run_study(study, net, in_data[x], in_data))

            if "VoltageStabilityPandaPower" in typ:
                import voltage_stability_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== VOLTAGE STABILITY (P-V CURVES) REQUESTED BY USER: {user_email} ===")

                net = pp.create_empty_network(f_hz=_parse_frequency(in_data[x].get('frequency', '50')))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                response_data = voltage_stability_electrisim.voltage_stability_study(net, in_data[x])

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "HarmonicAssessmentPandaPower" in typ:
                # Harmonic performance, resonance and harmonic stability assessment (scope of work,
                # CIGRE TB 766 / TB 928): long study, streamed as NDJSON when rpc_stream is set.
                import harmonic_assessment_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== HARMONIC ASSESSMENT (TB 766 / TB 928) REQUESTED BY USER: {user_email} ===")
                use_stream = in_data[x].get('rpc_stream') in (True, 'true', '1', 1, 'yes')

                if use_stream:
                    def _harmonic_assessment_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            if cancel_event.is_set():
                                raise harmonic_assessment_electrisim.HarmonicAssessmentCancelled('Stopped by user')
                            q.put(('p', msg))

                        def _worker():
                            try:
                                out = harmonic_assessment_electrisim.harmonic_assessment_study(
                                    in_data, x, progress=_progress_cb, cancel=cancel_event)
                                q.put(('d', out))
                            except harmonic_assessment_electrisim.HarmonicAssessmentCancelled:
                                q.put(('c', 'Stopped by user'))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()
                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    if cancel_event.is_set():
                                        yield json.dumps({'type': 'cancelled', 'message': 'Stopped by user'}, ensure_ascii=False) + '\n'
                                        break
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                elif kind == 'd':
                                    try:
                                        obj = json.loads(payload)
                                    except Exception:
                                        yield json.dumps({'type': 'error', 'message': 'Invalid study JSON'}, ensure_ascii=False) + '\n'
                                        break
                                    if isinstance(obj, dict) and obj.get('error'):
                                        yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                        break
                                    yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False, separators=(',', ':')) + '\n'
                                    break
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload or 'Stopped by user'}, ensure_ascii=False) + '\n'
                                    break
                                elif kind == 'e':
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                    break
                        except GeneratorExit:
                            cancel_event.set()

                    resp = Response(
                        stream_with_context(_harmonic_assessment_stream()),
                        mimetype='application/x-ndjson',
                    )
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = harmonic_assessment_electrisim.harmonic_assessment_study(in_data, x)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "WeakGridConnectionTB671" in typ:
                import weak_grid_connection_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== WEAK GRID CONNECTION (CIGRE TB 671) REQUESTED BY USER: {user_email} ===")
                response_data = weak_grid_connection_electrisim.weak_grid_connection_study(in_data, x)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "OffshoreExportAvailability" in typ:
                import export_availability_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== OFFSHORE EXPORT SYSTEM AVAILABILITY REQUESTED BY USER: {user_email} ===")
                use_stream = in_data[x].get('rpc_stream') in (True, 'true', '1', 1, 'yes')

                if use_stream:
                    def _availability_ndjson_stream():
                        q = queue.Queue()
                        cancel_event = threading.Event()

                        def _progress_cb(msg):
                            q.put(('p', msg))

                        def _worker():
                            try:
                                out = export_availability_electrisim.export_availability_study(
                                    in_data, x, _progress_cb, cancel_event)
                                q.put(('c', 'Stopped by user') if cancel_event.is_set() else ('d', out))
                            except Exception as ex:
                                q.put(('e', str(ex)))

                        threading.Thread(target=_worker, daemon=True).start()
                        try:
                            while True:
                                try:
                                    kind, payload = q.get(timeout=10)
                                except queue.Empty:
                                    yield json.dumps({'type': 'heartbeat'}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'p':
                                    yield json.dumps({'type': 'progress', 'message': payload}, ensure_ascii=False) + '\n'
                                    continue
                                if kind == 'd':
                                    try:
                                        obj = json.loads(payload)
                                    except Exception:
                                        obj = {'error': 'Invalid study JSON'}
                                    if isinstance(obj, dict) and obj.get('error'):
                                        yield json.dumps({'type': 'error', 'message': obj['error']}, ensure_ascii=False) + '\n'
                                    else:
                                        yield json.dumps({'type': 'result', 'data': obj}, ensure_ascii=False,
                                                         separators=(',', ':')) + '\n'
                                elif kind == 'c':
                                    yield json.dumps({'type': 'cancelled', 'message': payload}, ensure_ascii=False) + '\n'
                                else:
                                    yield json.dumps({'type': 'error', 'message': payload}, ensure_ascii=False) + '\n'
                                break
                        except GeneratorExit:
                            cancel_event.set()

                    resp = Response(stream_with_context(_availability_ndjson_stream()),
                                    mimetype='application/x-ndjson')
                    resp.headers['Cache-Control'] = 'no-cache'
                    resp.headers['X-Accel-Buffering'] = 'no'
                    return resp

                response_data = export_availability_electrisim.export_availability_study(in_data, x)
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "GridFormingStatcomEmt" in typ:
                import grid_forming_emt_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== GRID-FORMING STATCOM EMT TEST REQUESTED BY USER: {user_email} ===")
                response_data = grid_forming_emt_electrisim.grid_forming_emt_study(in_data, x)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "GridFormingStatcomSizing" in typ:
                import grid_forming_statcom_electrisim
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== GRID-FORMING STATCOM SIZING REQUESTED BY USER: {user_email} ===")
                response_data = grid_forming_statcom_electrisim.grid_forming_statcom_study(in_data, x)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                return response_data

            if "ContingencyAnalysisPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract contingency analysis parameters
                contingency_params = {
                    'element_type': in_data[x].get('element_type', 'line'),
                    'voltage_limits': in_data[x].get('voltage_limits', 'true'),
                    'thermal_limits': in_data[x].get('thermal_limits', 'true'),
                    'min_vm_pu': in_data[x].get('min_vm_pu', '0.95'),
                    'max_vm_pu': in_data[x].get('max_vm_pu', '1.05'),
                    'max_loading_percent': in_data[x].get('max_loading_percent', '100'),
                    'compact': in_data[x].get('compact', 'false'),
                }
                
                # Create network at the system frequency chosen in the dialog (line charging
                # scales with it; older clients send none and get 50 Hz as before).
                net = pp.create_empty_network(f_hz=_parse_frequency(in_data[x].get('frequency', '50')))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run contingency analysis
                response_data = pandapower_electrisim.contingency_analysis(net, contingency_params)
                
                # Check if client accepts gzip compression
                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:  # Only compress if > 1KB
                    # Compress response
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "ProtectionCoordinationPandaPower" in typ:
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== PROTECTION COORDINATION REQUESTED BY USER: {user_email} ===")

                prot_params = {
                    'fault_type': in_data[x].get('fault_type', '3ph'),
                    'case': in_data[x].get('case', 'max'),
                    'fault_location_mode': in_data[x].get('fault_location_mode', 'line'),
                    'fault_bus_id': in_data[x].get('fault_bus_id', ''),
                    'sc_line_id': in_data[x].get('sc_line_id'),
                    'sc_fraction': in_data[x].get('sc_fraction', 0.5),
                    'grading_mode': in_data[x].get('grading_mode', 'auto'),
                    'curve_type': in_data[x].get('curve_type', 'standard_inverse'),
                    'overload_factor': in_data[x].get('overload_factor', 1.25),
                    'ct_current_factor': in_data[x].get('ct_current_factor', 1.2),
                    'safety_factor': in_data[x].get('safety_factor', 1.0),
                    't_diff': in_data[x].get('t_diff', 0.3),
                    't_g': in_data[x].get('t_g', 0.5),
                    't_gg': in_data[x].get('t_gg', 0.07),
                    'tms': in_data[x].get('tms', 1.0),
                    't_grade': in_data[x].get('t_grade', 0.5),
                    't_diff_fuse': in_data[x].get('t_diff_fuse'),
                    'inrush_multiple': in_data[x].get('inrush_multiple', 12),
                    'export_results': in_data[x].get('export_results', False),
                }

                # The fault currents are IEC 60909 short circuits at the system frequency. On an
                # unearthed or high-resistance-earthed network a single-phase fault drives only the
                # line charging current (6/5 as large at 60 Hz), which earth-fault relays are set against.
                net = pp.create_empty_network(f_hz=_iec_60909_frequency(in_data[x].get('frequency', '50')))
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)

                response_data = pandapower_electrisim.protection_coordination(net, prot_params, in_data)

                accept_encoding = request.headers.get('Accept-Encoding', '')
                if 'gzip' in accept_encoding and len(response_data) > 1024:
                    compressed = _gzip(response_data.encode('utf-8'))
                    response = make_response(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Type'] = 'application/json'
                    response.headers['Content-Length'] = len(compressed)
                    return response
                else:
                    return response_data

            if "EconomicAnalysisPandaPower" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                print(f"=== ECONOMIC ANALYSIS REQUESTED BY USER: {user_email} ===")
                
                # Extract economic analysis parameters
                economic_params = {
                    'frequency': _parse_frequency(in_data[x].get('frequency', '50')),
                    'currency': in_data[x].get('currency', 'EUR'),
                    'algorithm': in_data[x].get('algorithm', 'nr'),
                    'calculate_voltage_angles': in_data[x].get('calculate_voltage_angles', 'auto'),
                    'init': in_data[x].get('init', 'dc'),
                    'use_generation_profile': in_data[x].get('use_generation_profile', False),
                    'time_steps': int(in_data[x].get('time_steps', 24)),
                    'lifetime_years': int(in_data[x].get('lifetime_years', 30)),
                    'calculation_mode': in_data[x].get('calculation_mode', 'full'),
                    'load_profile': in_data[x].get('load_profile', 'constant'),
                    'generation_profile': in_data[x].get('generation_profile', 'constant'),
                    'energy_price_per_mwh': in_data[x].get('energy_price_per_mwh'),
                    'energy_price_currency': in_data[x].get('energy_price_currency', 'EUR')
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=economic_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run economic analysis
                response = pandapower_electrisim.economic_analysis(net, in_data, economic_params)
                print(f"=== ECONOMIC ANALYSIS RESPONSE: total_capex={response.get('total_capex')}, total_power_losses_mw={response.get('total_power_losses_mw')}, error={response.get('error')} ===")
                return jsonify(response)
                
            if "ControllerSimulationPandaPower Parameters" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract controller simulation parameters
                controller_params = {
                    'voltage_control': in_data[x].get('voltage_control', False),
                    'tap_control': in_data[x].get('tap_control', False),
                    'discrete_tap_control': in_data[x].get('discrete_tap_control', False),
                    'continuous_tap_control': in_data[x].get('continuous_tap_control', False),
                    'frequency': _parse_frequency(in_data[x].get('frequency', '50')),
                    'algorithm': in_data[x].get('algorithm', 'nr'),
                    'calculate_voltage_angles': in_data[x].get('calculate_voltage_angles', 'auto'),
                    'init': in_data[x].get('init', 'dc')
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=controller_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run controller simulation
                response = pandapower_electrisim.controller_simulation(net, controller_params)
                return jsonify(response)
                
            if "TimeSeriesSimulationPandaPower Parameters" in typ:
                # Extract user email for logging
                user_email = in_data[x].get('user_email', 'unknown@user.com')
                
                # Extract time series simulation parameters
                timeseries_params = {
                    'time_steps': int(in_data[x].get('time_steps', 24)),
                    'load_profile': in_data[x].get('load_profile', 'constant'),
                    'generation_profile': in_data[x].get('generation_profile', 'constant'),
                    'profile_mode': in_data[x].get('profile_mode', 'preset'),
                    'element_profiles': in_data[x].get('element_profiles') or {},
                    'frequency': _parse_frequency(in_data[x].get('frequency', '50')),
                    'algorithm': in_data[x].get('algorithm', 'nr'),
                    'calculate_voltage_angles': in_data[x].get('calculate_voltage_angles', 'auto'),
                    'init': in_data[x].get('init') or in_data[x].get('initialization') or 'auto',
                }
                
                # Create network
                net = pp.create_empty_network(f_hz=timeseries_params['frequency'])
                Busbars = pandapower_electrisim.create_busbars(in_data, net)
                pandapower_electrisim.create_other_elements(in_data, net, x, Busbars)
                
                # Run time series simulation
                response = pandapower_electrisim.time_series_simulation(net, timeseries_params)
                return jsonify(response)
                 
        #print(net.bus)
        #print(net.shunt)
#print(net.ext_grid)    
#print(net.line))

# If no simulation type matches, return error
        seen_typs = sorted({
            _element_typ(v) for v in in_data.values() if _element_typ(v)
        })
        param_typs = [t for t in seen_typs if 'Parameters' in t or 'PandaPower' in t or 'OpenDss' in t]
        print(
            f'=== NO MATCHING SIMULATION TYPE. Parameter-like typs: {param_typs} ===',
            flush=True,
        )
        hint = ', '.join(param_typs) if param_typs else '(none)'
        return jsonify({
            'error': (
                'No valid simulation type found in request data. '
                f'Parameter types in payload: {hint}. '
                'If you just added Grid Code Compliance (V-Q), restart the Flask backend '
                'so it loads GridCodeVqPandaPower.'
            )
        })
    
    except ValueError as ve:
        # Handle validation errors (like missing bus connections)
        error_message = str(ve)
        print(f"Validation Error: {error_message}")
        return jsonify({'error': error_message}), 400
    
    except Exception as e:
        # Handle other unexpected errors
        error_message = (
            f"Server error: {str(e)} "
            f"- if this problem persists, please contact electrisim@electrisim.com for support."
        )
        print(f"Unexpected Error: {error_message}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': error_message}), 500   


def pandapower_net_to_json(net):
    """
    Convert a pandapower network to the JSON structure expected by the frontend.
    This matches the format used by insertComponentsForData in supportingFunctions.js

    pandapower 3.x DataFrames include extra columns (e.g. zone, controllable) vs the
    fixed tuple positions assumed by the frontend. Missing bus names become None and
    render as "null", so findVertexByBusId matches the same bus for every element.
    We normalize rows/columns here so import layouts resolve correctly.
    """
    import json
    import numpy as np

    from import_common import shunts_of_impedances
    shunts_of_impedances(net)
    # a large network without coordinates gets some that make a map-like drawing
    computed_coordinates = False
    try:
        import network_coordinates
        computed_coordinates = network_coordinates.fill_large(net)
    except Exception as error:
        print(f'Import: no coordinates computed: {error}')

    def dataframe_to_list(df):
        """Convert a pandapower DataFrame to a list of lists for the frontend"""
        if df.empty:
            return []
        return df.replace({np.nan: None, pd.NA: None}).values.tolist()

    def _table_rows(df):
        """(index, {column: value}) of every row: DataFrame.iterrows and .loc build a Series per row, which took
        most of the time of an import of thousands of busbars."""
        columns = list(df.columns)
        for idx, *values in df.itertuples(index=True, name=None):
            yield idx, dict(zip(columns, values))

    def _is_blank_name(val):
        if val is None:
            return True
        try:
            if pd.isna(val):
                return True
        except Exception:
            pass
        s = str(val).strip()
        return s == '' or s.lower() == 'none'

    def _scalar(val):
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
        except Exception:
            pass
        if hasattr(val, 'item'):
            try:
                return val.item()
            except Exception:
                pass
        return val

    def _bus_geo_xy_from_cell(val):
        """Return (x, y) from pandapower bus ``geo`` (GeoJSON Point dict or JSON string)."""
        if val is None:
            return None, None
        try:
            if pd.isna(val):
                return None, None
        except Exception:
            pass
        try:
            if isinstance(val, str):
                text = val.strip()
                if not text:
                    return None, None
                import json as _json
                val = _json.loads(text)
            if isinstance(val, dict):
                coord = val.get('coordinates')
                if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                    return float(coord[0]), float(coord[1])
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                return float(val[0]), float(val[1])
        except (TypeError, ValueError):
            return None, None
        return None, None

    # The diagram addresses buses as T.data[i], i.e. the row in this export.
    # Pandapower bus.index is often sparse (LV Schutterwald is 1..3298 with
    # gaps). Leaving those ids in from_bus/to_bus makes lines miss their busbars.
    bus_pos = {}
    bus_export_name = {}
    if hasattr(net, 'bus') and net.bus is not None and not net.bus.empty:
        _used_bus_names = set()
        for _bi, _bidx in enumerate(net.bus.index):
            _raw = net.bus.at[_bidx, 'name'] if 'name' in net.bus.columns else None
            if _is_blank_name(_raw):
                _base = f'Bus_{_bidx}'
            else:
                _base = str(_raw).strip()
            _uniq = _base
            _dup = 0
            while _uniq in _used_bus_names:
                _dup += 1
                _uniq = f'{_base}_{_dup}'
            _used_bus_names.add(_uniq)
            bus_pos[int(_bidx)] = _bi
            bus_export_name[int(_bidx)] = _uniq

    def _pos_bus(val):
        try:
            i = int(_scalar(val))
        except (TypeError, ValueError):
            return val
        return bus_pos.get(i, i)

    def export_element_rows(df):
        if df is None or getattr(df, 'empty', True):
            return []
        bus_cols = [c for c in (
            'bus', 'from_bus', 'to_bus', 'hv_bus', 'mv_bus', 'lv_bus',
        ) if c in getattr(df, 'columns', [])]
        if not bus_cols:
            return dataframe_to_list(df)
        slim = df.copy()
        for c in bus_cols:
            slim[c] = [_pos_bus(v) for v in slim[c].tolist()]
        return dataframe_to_list(slim)

    def normalize_bus_rows():
        df = net.bus
        if df.empty:
            return []
        names_out = []
        geo_x_out = []
        geo_y_out = []
        for idx in df.index:
            names_out.append(bus_export_name.get(int(idx), f'Bus_{idx}'))
            gx, gy = None, None
            if 'geo' in df.columns:
                gx, gy = _bus_geo_xy_from_cell(df.at[idx, 'geo'])
            geo_x_out.append(gx)
            geo_y_out.append(gy)
        slim = pd.DataFrame({
            'name': names_out,
            'vn_kv': df['vn_kv'].values if 'vn_kv' in df.columns else 0.0,
            'type': df['type'].values if 'type' in df.columns else 'b',
            'in_service': df['in_service'].values if 'in_service' in df.columns else True,
            'geo_x': geo_x_out,
            'geo_y': geo_y_out,
        }, index=df.index)
        return dataframe_to_list(slim)

    def normalize_ext_grid_rows():
        df = net.ext_grid
        if df.empty:
            return []
        rows = []
        for idx, r in _table_rows(df):
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'ExtGrid_{idx}'
            rows.append([
                nm,
                _pos_bus(r['bus']),
                _scalar(r['vm_pu']),
                _scalar(r['va_degree']),
                _scalar(r['slack_weight']),
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
                # short-circuit data, in the column order the OpenDSS import already sends; without it
                # the diagram fell back to a 1,000,000 MVA grid
                *[_scalar(r[c]) if c in df.columns else None
                  for c in ('s_sc_max_mva', 's_sc_min_mva', 'rx_max', 'rx_min',
                            'r0x0_max', 'x0x_max', 'r0x0_min', 'x0x_min')],
            ])
        return rows

    def normalize_gen_rows():
        df = net.gen
        if df.empty:
            return []
        rows = []
        for idx, r in _table_rows(df):
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Gen_{idx}'
            rows.append([
                nm,
                _pos_bus(r['bus']),
                _scalar(r['p_mw']),
                _scalar(r['vm_pu']),
                _scalar(r['sn_mva']),
                _scalar(r['min_q_mvar']),
                _scalar(r['max_q_mvar']),
                _scalar(r['scaling']),
                bool(_scalar(r['slack'])) if 'slack' in df.columns and r.get('slack') is not None else False,
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
                float(_scalar(r['slack_weight'])) if 'slack_weight' in df.columns and r.get('slack_weight') is not None else 0.0,
                _scalar(r['type']) if r.get('type') is not None else 'async',
            ])
        return rows

    def _power_station_trafo_name(val):
        val = _scalar(val)
        if val is None:
            return None
        try:
            idx = int(float(val))
        except (TypeError, ValueError):
            return None
        if not hasattr(net, 'trafo') or idx not in net.trafo.index:
            return None
        nm = net.trafo.at[idx, 'name'] if 'name' in net.trafo.columns else None
        return f'Trafo_{idx}' if _is_blank_name(nm) else str(nm)

    def import_element_rows():
        """What the fixed columns of the element tables have no place for, per element in table order.

        {table: [[name, {diagram attribute: value}], ...]}. In table order because names repeat: the
        diagram takes its cells in the same order. Left out so far, and so silently changed on import:
        elements switched off, a scaling of 0, limits and costs for the optimal power flow, and the
        phase shift of the LV winding.
        """
        limits = ('min_p_mw', 'max_p_mw', 'min_q_mvar', 'max_q_mvar', 'controllable')
        columns = {
            'bus': ('min_vm_pu', 'max_vm_pu'), 'line': ('max_loading_percent',), 'trafo': ('max_loading_percent', 'tap_changer_type', 'mag0_percent', 'mag0_rx', 'si0_hv_partial'),
            'trafo3w': ('shift_lv_degree', 'max_loading_percent', 'vector_group', 'tap_changer_type', 'tap_step_degree', 'vk0_hv_percent', 'vk0_mv_percent',
                        'vk0_lv_percent', 'vkr0_hv_percent', 'vkr0_mv_percent', 'vkr0_lv_percent'),
            'load': limits, 'gen': limits, 'sgen': limits, 'ext_grid': limits, 'storage': limits,
            'shunt': (), 'motor': (), 'ward': (), 'xward': (), 'impedance': (),
        }
        costs = {}
        if 'poly_cost' in net and len(net.poly_cost):
            for _, c in _table_rows(net.poly_cost):
                costs[(str(c['et']), int(c['element']))] = {
                    'opf_marginal_cost_eur_per_mwh': _scalar(c.get('cp1_eur_per_mw')),
                    'opf_cp2_eur_per_mw2': _scalar(c.get('cp2_eur_per_mw2')),
                }
        out = {}
        for table, wanted in columns.items():
            df = net[table] if table in net else None
            if df is None or df.empty:
                continue
            rows = []
            for idx, r in _table_rows(df):
                extra = {}
                for c in wanted:
                    value = _scalar(r[c]) if c in df.columns else None
                    if isinstance(value, float) and not math.isfinite(value):
                        continue
                    if value is not None and value != '' and not (c == 'tap_changer_type' and value not in ('Ratio', 'Ideal', 'Symmetrical')):
                        extra[c] = ('true' if value else 'false') if isinstance(value, bool) else value
                if 'in_service' in df.columns and _scalar(r['in_service']) is not None and not bool(r['in_service']):
                    extra['in_service'] = 'false'
                # attributes of the diagram that pandapower has no column for (powerfactory_import.py)
                extra.update((getattr(net, 'electrisim_attributes', None) or {}).get(table, {}).get(int(idx), {}))
                if 'scaling' in df.columns and _scalar(r['scaling']) == 0:
                    extra['scaling'] = 0
                extra.update({k: v for k, v in costs.get((table, int(idx)), {}).items() if v is not None})
                name = bus_export_name.get(int(idx)) if table == 'bus' else _scalar(r.get('name'))
                rows.append([None if _is_blank_name(name) else str(name), extra])
            if any(extra for _, extra in rows):
                out[table] = rows
        return out

    def build_electrisim_import_sidecar():
        """Extra SC / breaker fields keyed by element name for frontend import."""
        sidecar = {'switch': {}, 'gen': {}, 'sgen': {}, 'storage': {}, 'trafo': {},
                   'rows': import_element_rows(), 'f_hz': _scalar(getattr(net, 'f_hz', None))}
        if hasattr(net, 'switch') and net.switch is not None and not net.switch.empty:
            for idx, r in _table_rows(net.switch):
                nm = r.get('name', f'Switch_{idx}')
                if _is_blank_name(nm):
                    nm = f'Switch_{idx}'
                sidecar['switch'][str(nm)] = {
                    'interrupting_rating_ka': _scalar(r.get('interrupting_rating_ka')),
                    'momentary_rating_ka': _scalar(r.get('momentary_rating_ka')),
                    'in_ka': _scalar(r.get('in_ka')),
                    'type': _scalar(r.get('type')),
                    'ansi_device_class': _scalar(r.get('ansi_device_class')),
                }
        if hasattr(net, 'gen') and not net.gen.empty:
            for idx, r in _table_rows(net.gen):
                nm = r.get('name', f'Gen_{idx}')
                if _is_blank_name(nm):
                    nm = f'Gen_{idx}'
                rdss_ohm = _scalar(r.get('rdss_ohm'))
                rdss_pu = _scalar(r.get('rdss_pu'))
                if rdss_ohm is None and rdss_pu is not None:
                    # pandapower has no rdss_pu column (scripts that pass it get an extra column),
                    # so convert it on the machine base: Z_base = vn_kv^2 / sn_mva
                    vn = _scalar(r.get('vn_kv'))
                    sn = _scalar(r.get('sn_mva'))
                    try:
                        if vn and sn and float(sn) > 0:
                            rdss_ohm = float(rdss_pu) * float(vn) ** 2 / float(sn)
                    except (TypeError, ValueError):
                        rdss_ohm = None
                sidecar['gen'][str(nm)] = {
                    'vn_kv': _scalar(r.get('vn_kv')),
                    'xdss_pu': _scalar(r.get('xdss_pu')),
                    'rdss_ohm': rdss_ohm,
                    'rdss_pu': rdss_pu,
                    'cos_phi': _scalar(r.get('cos_phi')),
                    'pg_percent': _scalar(r.get('pg_percent')),
                    # Sent as the unit transformer's name: the diagram's transformer order is not
                    # pandapower's, so an index would point at the wrong transformer.
                    'power_station_trafo': _power_station_trafo_name(r.get('power_station_trafo')),
                    'min_p_mw': _scalar(r.get('min_p_mw')),
                    'max_p_mw': _scalar(r.get('max_p_mw')),
                }
        if hasattr(net, 'sgen') and not net.sgen.empty:
            for idx, r in _table_rows(net.sgen):
                nm = r.get('name', f'Sgen_{idx}')
                if _is_blank_name(nm):
                    nm = f'Sgen_{idx}'
                sidecar['sgen'][str(nm)] = {
                    'generator_type': _scalar(r.get('generator_type')),
                    'max_ik_ka': _scalar(r.get('max_ik_ka')),
                    'rx': _scalar(r.get('rx')),
                    'k': _scalar(r.get('k')),
                    'kappa': _scalar(r.get('kappa')),
                    'current_source': _scalar(r.get('current_source')),
                    'lrc_pu': _scalar(r.get('lrc_pu')),
                }
        if hasattr(net, 'storage') and not net.storage.empty:
            for idx, r in _table_rows(net.storage):
                nm = r.get('name', f'Storage_{idx}')
                if _is_blank_name(nm):
                    nm = f'Storage_{idx}'
                sidecar['storage'][str(nm)] = {
                    'max_ik_ka': _scalar(r.get('max_ik_ka')),
                    'rx': _scalar(r.get('rx')),
                    'current_source': _scalar(r.get('current_source')),
                }
        if hasattr(net, 'trafo') and not net.trafo.empty:
            for idx, r in _table_rows(net.trafo):
                nm = r.get('name', f'Trafo_{idx}')
                if _is_blank_name(nm):
                    nm = f'Trafo_{idx}'
                sidecar['trafo'][str(nm)] = {
                    'vector_group': _scalar(r.get('vector_group')),
                    'vk0_percent': _scalar(r.get('vk0_percent')),
                    'vkr0_percent': _scalar(r.get('vkr0_percent')),
                    'rn_ohm': _scalar(r.get('rn_ohm')),
                    'xn_ohm': _scalar(r.get('xn_ohm')),
                    'oltc': (bool(_scalar(r.get('oltc'))) if _scalar(r.get('oltc')) is not None else None),
                    'pt_percent': _scalar(r.get('pt_percent')),
                }
        return sidecar

    def normalize_load_rows():
        df = net.load
        if df.empty:
            return []
        rows = []
        for idx, r in _table_rows(df):
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Load_{idx}'
            cz = None
            if 'const_z_percent' in df.columns:
                cz = _scalar(r['const_z_percent'])
            elif 'const_z_p_percent' in df.columns:
                cz = _scalar(r['const_z_p_percent'])
            ci = None
            if 'const_i_percent' in df.columns:
                ci = _scalar(r['const_i_percent'])
            elif 'const_i_p_percent' in df.columns:
                ci = _scalar(r['const_i_p_percent'])
            rows.append([
                nm,
                _pos_bus(r['bus']),
                _scalar(r['p_mw']),
                _scalar(r['q_mvar']),
                cz,
                ci,
                _scalar(r['sn_mva']),
                _scalar(r['scaling']),
                _scalar(r['type']) if r.get('type') is not None else 'wye',
            ])
        return rows

    def normalize_trafo_rows():
        df = net.trafo
        if df.empty:
            return []
        def _electrisim_trafo_shift(r):
            # pandapower's shift_degree already holds the vector-group shift (YNd5 -> 150 deg).
            # Electrisim adds 30 deg x clock number of the vector group (sent in the sidecar) to
            # shift_degree, so export only the part beyond the group's own shift.
            sh = _scalar(r['shift_degree'])
            vg = _scalar(r.get('vector_group')) if 'vector_group' in df.columns else None
            m = re.match(r'^[A-Za-z]+(\d+)$', str(vg).strip()) if vg not in (None, '') else None
            if sh is None or m is None:
                return sh
            try:
                rest = (float(sh) - int(m.group(1)) * 30.0) % 360.0
            except (TypeError, ValueError):
                return sh
            return rest - 360.0 if rest > 180.0 else rest

        rows = []
        for idx, r in _table_rows(df):
            nm = r['name'] if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Trafo_{idx}'
            tap_phase = False
            if 'tap_phase_shifter' in df.columns and r.get('tap_phase_shifter') is not None:
                tap_phase = bool(_scalar(r['tap_phase_shifter']))
            rows.append([
                nm,
                _scalar(r['std_type']),
                _pos_bus(r['hv_bus']),
                _pos_bus(r['lv_bus']),
                _scalar(r['sn_mva']),
                _scalar(r['vn_hv_kv']),
                _scalar(r['vn_lv_kv']),
                _scalar(r['vk_percent']),
                _scalar(r['vkr_percent']),
                _scalar(r['pfe_kw']),
                _scalar(r['i0_percent']),
                _electrisim_trafo_shift(r),
                _scalar(r['tap_side']),
                _scalar(r['tap_neutral']),
                _scalar(r['tap_min']),
                _scalar(r['tap_max']),
                _scalar(r['tap_step_percent']),
                _scalar(r['tap_step_degree']),
                _scalar(r['tap_pos']),
                tap_phase,
                _scalar(r['parallel']),
                _scalar(r['df']),
                bool(_scalar(r['in_service'])) if r.get('in_service') is not None else True,
            ])
        return rows

    # Column order the frontend reads a trafo3w row in (supportingFunctions.js destructures
    # the row by position). pandapower 3.x added and reordered trafo3w columns
    # (vk0_*, tap_changer_type, ...), so the raw DataFrame export shifted every field after
    # vn_lv_kv: sizes and impedances arrived empty and the taps landed in the wrong fields.
    trafo3w_cols = [
        'name', 'std_type', 'hv_bus', 'mv_bus', 'lv_bus', 'sn_hv_mva', 'sn_mv_mva', 'sn_lv_mva',
        'vn_hv_kv', 'vn_mv_kv', 'vn_lv_kv', 'vk_hv_percent', 'vk_mv_percent', 'vk_lv_percent',
        'vkr_hv_percent', 'vkr_mv_percent', 'vkr_lv_percent', 'pfe_kw', 'i0_percent',
        'shift_mv_degree', 'tap_side', 'tap_neutral', 'tap_min', 'tap_max', 'tap_step_percent',
        'tap_step_degree', 'tap_pos', 'tap_at_star_point', 'in_service',
    ]

    def normalize_trafo3w_rows():
        df = net.trafo3w if hasattr(net, 'trafo3w') else None
        if df is None or df.empty:
            return []
        rows = []
        for idx, r in _table_rows(df):
            row = []
            for c in trafo3w_cols:
                v = _scalar(r[c]) if c in df.columns else None
                if c == 'name' and _is_blank_name(v):
                    v = f'Trafo3w_{idx}'
                elif c in ('hv_bus', 'mv_bus', 'lv_bus'):
                    v = _pos_bus(v)
                elif c == 'in_service':
                    v = True if v is None else bool(v)
                elif c == 'tap_at_star_point':
                    v = False if v is None else bool(v)
                row.append(v)
            rows.append(row)
        return rows

    line_cols = [
        'name', 'std_type', 'from_bus', 'to_bus', 'length_km', 'r_ohm_per_km',
        'x_ohm_per_km', 'c_nf_per_km', 'g_us_per_km', 'max_i_ka', 'df',
        'parallel', 'type', 'in_service',
    ]

    # Zero-sequence / SC columns appended after line_cols (positions 14-17). pandapower only
    # has them when the script sets them, so they are None otherwise.
    line_sc_cols = ['r0_ohm_per_km', 'x0_ohm_per_km', 'c0_nf_per_km', 'endtemp_degree']

    def normalize_line_rows():
        """Each row: line_cols then line_sc_cols, always in that order.

        Columns pandapower does not have become None instead of being dropped, so the
        frontend's fixed positions never shift (a missing g_us_per_km used to move
        max_i_ka, parallel and type one place left).
        """
        df = net.line
        if df.empty:
            return []
        rows = []
        for idx, r in _table_rows(df):
            row = []
            for c in line_cols + line_sc_cols:
                v = _scalar(r[c]) if c in df.columns else None
                if c == 'name' and _is_blank_name(v):
                    v = f'Line_{idx}'
                elif c in ('from_bus', 'to_bus'):
                    v = _pos_bus(v)
                elif c == 'in_service':
                    v = True if v is None else bool(v)
                row.append(v)
            rows.append(row)
        return rows

    def normalize_sgen_rows():
        """Each row: [name, bus, p_mw, q_mvar, sn_mva, scaling, in_service, type, current_source].

        The raw DataFrame export put pandapower 3 columns (min_q_mvar, max_q_mvar,
        controllable, ...) where the frontend expects sn_mva, scaling and in_service.
        """
        df = net.sgen if hasattr(net, 'sgen') else None
        if df is None or df.empty:
            return []
        rows = []
        for idx, r in _table_rows(df):
            nm = _scalar(r['name']) if 'name' in df.columns else None
            if _is_blank_name(nm):
                nm = f'Sgen_{idx}'

            def col(c, default=None):
                v = _scalar(r[c]) if c in df.columns else None
                return default if v is None else v

            rows.append([
                nm,
                _pos_bus(r['bus']),
                col('p_mw', 0.0),
                col('q_mvar', 0.0),
                col('sn_mva'),
                col('scaling', 1.0),
                bool(col('in_service', True)),
                col('type', 'wye'),
                bool(col('current_source', True)),
            ])
        return rows

    def normalize_switch_rows():
        """Export pandapower switches for Electrisim import (protection coordination).

        Each row: [name, bus_name, element_name, et, closed, type, z_ohm, in_ka]
        bus_name / element_name match XML ``name`` on imported buses / lines / trafos.
        """
        if not hasattr(net, 'switch') or net.switch is None or getattr(net.switch, 'empty', True):
            return []
        rows = []
        for idx in net.switch.index:
            r = net.switch.loc[idx]
            nm = r['name'] if 'name' in net.switch.columns else None
            if _is_blank_name(nm):
                nm = f'Switch_{idx}'
            bus_i = int(_scalar(r['bus']))
            bus_nm = bus_export_name.get(bus_i)
            if _is_blank_name(bus_nm):
                bus_nm = f'Bus_{bus_i}'
            et = _scalar(r['et']) if 'et' in net.switch.columns else 'l'
            if et is None or str(et).strip() == '':
                et = 'l'
            et = str(et)
            el_i = int(_scalar(r['element']))
            elem_nm = None
            try:
                if et == 'l' and not net.line.empty and el_i in net.line.index:
                    elem_nm = net.line.at[el_i, 'name']
                elif et == 't' and not net.trafo.empty and el_i in net.trafo.index:
                    elem_nm = net.trafo.at[el_i, 'name']
                elif et == 't3' and hasattr(net, 'trafo3w') and not net.trafo3w.empty and el_i in net.trafo3w.index:
                    elem_nm = net.trafo3w.at[el_i, 'name']
                elif et == 'b':
                    elem_nm = bus_export_name.get(el_i)
            except Exception:
                elem_nm = None
            if _is_blank_name(elem_nm):
                elem_nm = str(el_i)
            closed = True
            if 'closed' in net.switch.columns and r.get('closed') is not None:
                closed = bool(_scalar(r['closed']))
            sw_type = _scalar(r['type']) if 'type' in net.switch.columns and r.get('type') is not None else 'CB'
            zohm = _scalar(r['z_ohm']) if 'z_ohm' in net.switch.columns else 0.0
            inka = _scalar(r['in_ka']) if 'in_ka' in net.switch.columns else float('nan')
            rows.append([nm, bus_nm, elem_nm, et, closed, sw_type, zohm, inka])
        return rows

    model = {
        "_object": {
            "bus": {
                "_object": json.dumps({
                    "data": normalize_bus_rows()
                })
            },
            "line": {
                "_object": json.dumps({
                    "data": normalize_line_rows()
                })
            },
            "switch": {
                "_object": json.dumps({
                    "data": normalize_switch_rows()
                })
            },
            "ext_grid": {
                "_object": json.dumps({
                    "data": normalize_ext_grid_rows()
                })
            },
            "gen": {
                "_object": json.dumps({
                    "data": normalize_gen_rows()
                })
            },
            "sgen": {
                "_object": json.dumps({
                    "data": normalize_sgen_rows()
                })
            },
            "asymmetric_sgen": {
                "_object": json.dumps({
                    "data": export_element_rows(net.asymmetric_sgen) if hasattr(net, 'asymmetric_sgen') and not net.asymmetric_sgen.empty else []
                })
            },
            "trafo": {
                "_object": json.dumps({
                    "data": normalize_trafo_rows()
                })
            },
            "trafo3w": {
                "_object": json.dumps({
                    "data": normalize_trafo3w_rows()
                })
            },
            "shunt": {
                "_object": json.dumps({
                    "data": export_element_rows(net.shunt) if hasattr(net, 'shunt') and not net.shunt.empty else []
                })
            },
            "load": {
                "_object": json.dumps({
                    "data": normalize_load_rows()
                })
            },
            "asymmetric_load": {
                "_object": json.dumps({
                    "data": export_element_rows(net.asymmetric_load) if hasattr(net, 'asymmetric_load') and not net.asymmetric_load.empty else []
                })
            },
            "impedance": {
                "_object": json.dumps({
                    "data": export_element_rows(net.impedance) if hasattr(net, 'impedance') and not net.impedance.empty else []
                })
            },
            "ward": {
                "_object": json.dumps({
                    "data": export_element_rows(net.ward) if hasattr(net, 'ward') and not net.ward.empty else []
                })
            },
            "xward": {
                "_object": json.dumps({
                    "data": export_element_rows(net.xward) if hasattr(net, 'xward') and not net.xward.empty else []
                })
            },
            "motor": {
                "_object": json.dumps({
                    "data": export_element_rows(net.motor) if hasattr(net, 'motor') and not net.motor.empty else []
                })
            },
            "storage": {
                "_object": json.dumps({
                    "data": export_element_rows(net.storage) if hasattr(net, 'storage') and not net.storage.empty else []
                })
            },
            "svc": {
                "_object": json.dumps({
                    "data": export_element_rows(net.svc) if hasattr(net, 'svc') and not net.svc.empty else []
                })
            },
            "tcsc": {
                "_object": json.dumps({
                    "data": export_element_rows(net.tcsc) if hasattr(net, 'tcsc') and not net.tcsc.empty else []
                })
            },
            "dcline": {
                "_object": json.dumps({
                    "data": export_element_rows(net.dcline) if hasattr(net, 'dcline') and not net.dcline.empty else []
                })
            },
            "electrisim_import_sidecar": {
                "_object": json.dumps(build_electrisim_import_sidecar())
            },
            "user_friendly_names": {
                "_object": json.dumps(getattr(net, 'user_friendly_names', {}) or {})
            },
        }
    }
    if computed_coordinates:
        model['_object']['_geo_computed'] = True

    return json.dumps(model)


@app.route('/import-pandapower', methods=['POST'])
def import_pandapower():
    """
    Accepts a Pandapower .py script, executes it to build `net`,
    and returns the network as JSON (the structure expected by insertComponentsForData).
    """
    payload = request.get_json(force=True, silent=True)
    code = payload.get('content', '') if isinstance(payload, dict) else ''

    if not code or not isinstance(code, str):
        return jsonify({'error': 'Empty file content'}), 400

    import script_guard

    try:
        try:
            # Checked and run with restricted builtins and imports; see script_guard.py.
            namespace = script_guard.run_script(code)
        except script_guard.ScriptRejected as rejected:
            return jsonify({'error': str(rejected)}), 400
        except SyntaxError as syntax_err:
            return jsonify({'error': f'The file is not valid Python: {syntax_err}'}), 400

        net = namespace.get('net')
        if net is None:
            return jsonify({'error': 'No variable named `net` found in Python file'}), 400

        # Convert pandapower net to the JSON structure the frontend expects
        model_json = pandapower_net_to_json(net)
        # Return as plain JSON string (frontend will JSON.parse it)
        return model_json, 200, {'Content-Type': 'application/json'}
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in import_pandapower: {error_details}", file=sys.stderr)
        return jsonify({'error': str(e), 'details': error_details}), 400


@app.route('/import-grid-file', methods=['POST'])
def import_grid_file():
    """PSS/E RAW or MATPOWER case file -> the JSON the diagram builder expects (as /import-pandapower)."""
    from network_studies import exchange

    payload = request.get_json(force=True, silent=True)
    content = payload.get('content', '') if isinstance(payload, dict) else ''
    files = payload.get('files') if isinstance(payload, dict) else None      # CIM: [{name, data (base64)}]
    if not files and (not content or not isinstance(content, str)):
        return jsonify({'error': 'Empty file content'}), 400
    try:
        if files:
            from network_studies import cgmes
            try:
                net, notes = cgmes.read(cgmes.unpack(files))
            except cgmes.CgmesProblem as problem:
                return jsonify({'error': str(problem)}), 400
        else:
            net, notes = exchange.read_file(payload.get('fileName'), content)
        model = json.loads(pandapower_net_to_json(net))
        from import_common import report
        net.electrisim_program, net.electrisim_import_notes = ('CIM (CGMES)' if files else 'a grid file'), notes
        net.electrisim_results = {}
        model['_object']['electrisim_import_report'] = report(net)
        model['import_notes'] = notes
        return _json_text_response(json.dumps(model))
    except exchange.ImportProblem as problem:
        return jsonify({'error': str(problem)}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'The file could not be read: {e}'}), 400


_NETWORK_FILES = {'powerfactory': 'powerfactory_import', 'psse': 'psse_import', 'matpower': 'matpower_import', 'pandapower-json': 'pandapower_json_import'}


@app.route('/import-powerfactory', methods=['POST'])        # the name while there was only this one
@app.route('/import-network', methods=['POST'])
def import_network():
    """A network file of another program (``format``, see _NETWORK_FILES) as the diagram data insertComponentsForData expects,
    with a report for the user."""
    import importlib
    from import_common import NotReadable, report

    payload = request.get_json(force=True, silent=True)
    payload = payload if isinstance(payload, dict) else {}
    text, kind = payload.get('content', ''), str(payload.get('format') or 'powerfactory').lower()
    if not isinstance(text, str) or not text.strip():
        return jsonify({'error': 'The file is empty.'}), 400
    if kind not in _NETWORK_FILES:
        return jsonify({'error': f'Unknown file format "{kind[:40]}".'}), 400
    try:
        net = importlib.import_module(_NETWORK_FILES[kind]).read(text)
        model = json.loads(pandapower_net_to_json(net))
        model['_object']['electrisim_import_report'] = report(net)
        if getattr(net, 'electrisim_layout', None):
            model['_object']['_import_layout'] = net.electrisim_layout
        body = json.dumps(model).encode('utf-8')
        headers = {'Content-Type': 'application/json'}
        if 'gzip' in request.headers.get('Accept-Encoding', '') and len(body) > 1024:
            body = _gzip(body)
            headers['Content-Encoding'] = 'gzip'
        return body, 200, headers
    except NotReadable as problem:
        return jsonify({'error': str(problem)}), 400
    except Exception as e:
        import traceback
        print(f'Error in import_network ({kind}): {traceback.format_exc()}', file=sys.stderr)
        return jsonify({'error': f'The file could not be read ({type(e).__name__}: {e}).'}), 400


def _infer_opendss_voltage_bases(dss, dss_text=''):
    """Collect line-to-line voltage levels (kV) for OpenDSS calcv from equipment."""
    import re
    import math

    levels = set()
    for vname in dss.Vsources.AllNames() or []:
        try:
            dss.Vsources.Name(vname)
            levels.add(float(dss.Vsources.BasekV()))
        except (TypeError, ValueError):
            pass
    for tname in dss.Transformers.AllNames() or []:
        try:
            dss.Transformers.Name(tname)
            for wdg in (1, 2, 3):
                try:
                    dss.Transformers.Wdg(wdg)
                    kv = float(dss.Transformers.kV())
                    if kv > 0:
                        levels.add(kv)
                except Exception:
                    break
        except (TypeError, ValueError):
            pass
    for pname in dss.PVsystems.AllNames() or []:
        try:
            dss.Circuit.SetActiveClass('PVSystem')
            dss.ActiveClass.Name(pname)
            kv = float(dss.Properties.Value('kV'))
            if kv > 0:
                levels.add(kv)
        except (TypeError, ValueError):
            pass
    m = re.search(r'voltagebases\s*=\s*\[([^\]]+)\]', dss_text, re.IGNORECASE)
    if m:
        for part in m.group(1).split(','):
            try:
                levels.add(float(part.strip()))
            except ValueError:
                pass
    positive = sorted((v for v in levels if v > 0), reverse=True)
    return positive


def _bus_voltages_from_equipment(dss, bus_names):
    """Map each bus to line-to-line kV from Vsource, transformer windings, and PV kV."""
    canon = {b.lower(): b for b in bus_names}
    vn = {}

    def set_vn(bus_raw, kv_ll):
        key = bus_raw.split('.')[0]
        c = canon.get(key.lower())
        if c is None:
            return
        prev = vn.get(c)
        if prev is None or kv_ll > prev:
            vn[c] = kv_ll

    for vname in dss.Vsources.AllNames() or []:
        try:
            dss.Circuit.SetActiveElement(f'Vsource.{vname}')
            bus_raw = dss.CktElement.BusNames()[0]
            dss.Vsources.Name(vname)
            set_vn(bus_raw, float(dss.Vsources.BasekV()))
        except (TypeError, ValueError, IndexError):
            pass

    for tname in dss.Transformers.AllNames() or []:
        try:
            dss.Circuit.SetActiveElement(f'Transformer.{tname}')
            buses = [b.split('.')[0] for b in dss.CktElement.BusNames()]
            dss.Transformers.Name(tname)
            kvs = []
            for wdg in (1, 2, 3):
                try:
                    dss.Transformers.Wdg(wdg)
                    kvs.append(float(dss.Transformers.kV()))
                except Exception:
                    break
            for bus, kv in zip(buses, kvs):
                set_vn(bus, kv)
        except (TypeError, ValueError, IndexError):
            pass

    for pname in dss.PVsystems.AllNames() or []:
        try:
            dss.Circuit.SetActiveClass('PVSystem')
            dss.ActiveClass.Name(pname)
            kv = float(dss.Properties.Value('kV'))
            dss.Circuit.SetActiveElement(f'PVSystem.{pname}')
            set_vn(dss.CktElement.BusNames()[0], kv)
        except (TypeError, ValueError, IndexError):
            pass

    return vn


@app.route('/import-opendss', methods=['POST'])
def import_opendss():
    """
    Accepts an OpenDSS .dss text, builds a model, and returns
    a JSON structure compatible with insertComponentsForData.
    NOTE: this is a minimal implementation focused on buses and lines;
    you can extend it to cover more element types as needed. 
    """
    payload = request.get_json(force=True)
    dss_text = payload.get('content', '')

    if not dss_text:
        return jsonify({'error': 'Empty file content'}), 400

    try:
        import tempfile
        import opendssdirect as dss
        import json as _json
        import os
        import re

        # Inject TCR_PU and HVDC_PU spectrum definitions if referenced but not defined
        dss_text_to_use = dss_text
        needs_tcr = bool(re.search(r'spectrum\s*=\s*TCR_PU', dss_text, re.IGNORECASE))
        needs_hvdc = bool(re.search(r'spectrum\s*=\s*HVDC_PU', dss_text, re.IGNORECASE))
        has_tcr = bool(re.search(r'New\s+Spectrum\.TCR_PU\b', dss_text, re.IGNORECASE))
        has_hvdc = bool(re.search(r'New\s+Spectrum\.HVDC_PU\b', dss_text, re.IGNORECASE))
        if (needs_tcr and not has_tcr) or (needs_hvdc and not has_hvdc):
            inj = []
            if needs_tcr and not has_tcr:
                cmd = opendss_electrisim._spectrum_dss_from_csv('TCR_PU', opendss_electrisim.SPECTRUM_TCR_PU_CSV)
                if cmd:
                    inj.append('! Injected TCR_PU spectrum (IEEE benchmark)')
                    inj.append(cmd)
            if needs_hvdc and not has_hvdc:
                cmd = opendss_electrisim._spectrum_dss_from_csv('HVDC_PU', opendss_electrisim.SPECTRUM_HVDC_PU_CSV)
                if cmd:
                    inj.append('! Injected HVDC_PU spectrum (IEEE benchmark)')
                    inj.append(cmd)
            if inj:
                # Insert after first "Clear" so spectra exist before Loads
                inj_block = '\n'.join(inj) + '\n\n'
                if re.match(r'^\s*Clear\s*$', dss_text, re.MULTILINE | re.IGNORECASE):
                    dss_text_to_use = re.sub(r'^(\s*Clear\s*)$', r'\1\n\n' + inj_block, dss_text, count=1, flags=re.MULTILINE | re.IGNORECASE)
                else:
                    dss_text_to_use = inj_block + dss_text

        # Create temp file without auto-delete (Windows issue)
        fd, temp_path = tempfile.mkstemp(suffix='.dss', text=True)
        try:
            # Write the DSS content
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(dss_text_to_use)
            
            # Now load it in OpenDSS
            dss.Text.Command("Clear")
            # OpenDSS keeps the last base frequency for good, also over "Clear": after a 50 Hz study a file
            # that names none would be read at 50 Hz. 60 Hz is what OpenDSS itself assumes.
            dss.Text.Command("Set DefaultBaseFrequency=60")
            dss.Text.Command(f"Redirect \"{temp_path}\"")

            # Assign per-bus kV bases (HV + LV) before reading bus nominal voltages
            vb_list = _infer_opendss_voltage_bases(dss, dss_text_to_use)
            if vb_list:
                dss.Text.Command('set voltagebases=[' + ','.join(str(v) for v in vb_list) + ']')
            dss.Text.Command('calcv')
            dss.Solution.Solve()

            # Build a complete model JSON with all OpenDSS elements
            import math
            notes = []          # what the diagram cannot show, told to the user after the import
            if not dss.Solution.Converged():
                notes.append('OpenDSS itself does not find a solution for this file, so tap positions are as in the file.')

            def _prop(element_class, name, prop, default=None):
                """A property of an element as OpenDSS prints it, or the default."""
                try:
                    dss.Circuit.SetActiveElement(f'{element_class}.{name}')
                    value = dss.Properties.Value(prop)
                except Exception:
                    return default
                return default if value in (None, '') else value

            def _prop_float(element_class, name, prop, default=0.0):
                value = _prop(element_class, name, prop, default)
                try:
                    return float(value)
                except (TypeError, ValueError):
                    first = re.search(r'-?\d[-+\d.eE]*', str(value))     # "[ 41.99]": a property with steps
                    try:
                        return float(first.group(0)) if first else default
                    except ValueError:
                        return default

            def _enabled(element_class, name):
                return str(_prop(element_class, name, 'enabled', 'yes')).strip().lower() not in ('no', 'false', '0')
            bus_names = dss.Circuit.AllBusNames()
            equip_vn = _bus_voltages_from_equipment(dss, bus_names)
            buses = []
            for idx, bname in enumerate(bus_names):
                dss.Circuit.SetActiveBus(bname)
                kv_base = dss.Bus.kVBase()
                # OpenDSS kVBase is line-to-neutral; Electrisim vn_kv expects line-to-line (pandapower convention)
                vn_kv_ll = float(kv_base) * math.sqrt(3) if kv_base is not None else 0.0
                if bname in equip_vn:
                    vn_kv_ll = equip_vn[bname]
                buses.append([bname, round(vn_kv_ll, 6), "b", True])

            # Lines
            line_names = dss.Lines.AllNames()
            lines = []
            if line_names:
                for lname in line_names:
                    dss.Lines.Name(lname)
                    bus1 = dss.Lines.Bus1()
                    bus2 = dss.Lines.Bus2()
                    length = dss.Lines.Length()
                    r1 = dss.Lines.R1()
                    x1 = dss.Lines.X1()
                    c1 = dss.Lines.C1()
                    # Map OpenDSS fields into something close to the pandapower "line" table layout
                    # [name, std_type, from_bus, to_bus, length_km, r_ohm_per_km, x_ohm_per_km, c_nf_per_km, g_us_per_km, max_i_ka, df, parallel, type, in_service]
                    try:
                        from_idx = bus_names.index(bus1.split('.')[0])
                        to_idx = bus_names.index(bus2.split('.')[0])
                    except ValueError:
                        # Skip lines whose buses are not found
                        continue
                    # Impedances are per length unit of the line: none, mi, kft, km, m, ft, in, cm, mm
                    km = {1: 1.609344, 2: 0.3048, 4: 1e-3, 5: 3.048e-4, 6: 2.54e-5, 7: 1e-5, 8: 1e-6}.get(
                        int(dss.Lines.Units()), 1.0)
                    length_km = float(length) * km
                    r_ohm_per_km = float(r1) / km
                    x_ohm_per_km = float(x1) / km
                    c_nf_per_km = float(c1) / km
                    zero = [float(dss.Lines.R0()) / km, float(dss.Lines.X0()) / km, float(dss.Lines.C0()) / km]
                    rating_a = float(dss.Lines.NormAmps() or 0.0)
                    line_row = [
                        lname,           # name
                        "",              # std_type
                        from_idx,        # from_bus index
                        to_idx,          # to_bus index
                        length_km,
                        r_ohm_per_km,
                        x_ohm_per_km,
                        c_nf_per_km,
                        0.0,             # g_us_per_km
                        rating_a / 1000.0 if rating_a > 0 else 1.0,   # max_i_ka
                        1.0,             # df
                        1,               # parallel
                        "ol",            # type
                        _enabled('Line', lname),   # in_service
                        *zero,           # r0_ohm_per_km, x0_ohm_per_km, c0_nf_per_km
                    ]
                    lines.append(line_row)

            # Parse transformer connection/vector group from DSS text
            import re
            _trafo_vecgrp_cache = {}
            trafo_blocks = re.split(r'(?=New\s+Transformer\.)', dss_text, flags=re.IGNORECASE)
            for blk in trafo_blocks:
                m = re.match(r'New\s+Transformer\.(\w+)', blk, re.IGNORECASE)
                if not m:
                    continue
                tname = m.group(1)
                info = {}
                conns_m = re.search(r'conns\s*=\s*\[([^\]]+)\]', blk, re.IGNORECASE)
                if conns_m:
                    info['conns'] = [c.strip().lower() for c in conns_m.group(1).split(',')]
                ang1_m = re.search(r'ANG1[^\d]*(-?\d+(?:\.\d+)?)', blk, re.IGNORECASE)
                if ang1_m:
                    info['ang1'] = float(ang1_m.group(1))
                vecgrp_m = re.search(r'\(record\s+in\s+table\s+is\s+"([^"]+)"\)', blk, re.IGNORECASE)
                if vecgrp_m:
                    info['vecgrp'] = vecgrp_m.group(1).strip()
                leadlag_m = re.search(r'leadlag\s*=\s*(\w+)', blk, re.IGNORECASE)
                if leadlag_m:
                    info['leadlag'] = leadlag_m.group(1).strip().lower()
                if info:
                    _trafo_vecgrp_cache[tname] = info

            def _opendss_vecgrp_to_iec(tname):
                """IEC vector group from the winding connections and LeadLag.

                The LV side of a delta-wye pair lags by 30 degrees (clock 1) unless LeadLag is Lead or Euro
                (clock 11). A group that a converter wrote into a comment only counts when it says the same: it
                may know more about the neutral points, but OpenDSS calculates with the statement.
                """
                info = _trafo_vecgrp_cache.get(tname, {})
                group = _vecgrp_of_statement(tname, info)
                comment = info.get('vecgrp') or ''

                def bare(g):
                    return re.sub('n', '', g.lower())
                return comment if comment and bare(comment) == bare(group) else group

            def _vecgrp_of_statement(tname, info):
                conns = []
                for winding in (1, 2):
                    dss.Transformers.Name(tname)
                    dss.Transformers.Wdg(winding)
                    conns.append((float(dss.Transformers.kV()), bool(dss.Transformers.IsDelta())))
                (_, hv_delta), (_, lv_delta) = sorted(conns, key=lambda c: -c[0])
                if hv_delta == lv_delta:
                    if hv_delta:
                        return 'Dd0'
                    return 'YNyn6' if info.get('ang1', 0.0) > 1 else 'YNyn0'
                lead = str(_prop('Transformer', tname, 'LeadLag', 'Lag')).strip().lower()[:2] in ('le', 'eu')
                return ('D' if hv_delta else 'YN') + ('d' if lv_delta else 'yn') + ('11' if lead else '1')

            def _winding(tname, winding):
                """(kV, kVA, tap, step in percent, bus) of one winding."""
                buses_of = (dss.Circuit.SetActiveElement(f'Transformer.{tname}'), dss.CktElement.BusNames())[1]
                dss.Transformers.Name(tname)
                dss.Transformers.Wdg(winding)
                steps = max(int(dss.Transformers.NumTaps() or 0), 1)
                step = 100.0 * (float(dss.Transformers.MaxTap()) - float(dss.Transformers.MinTap())) / steps
                return (float(dss.Transformers.kV()), float(dss.Transformers.kVA()), float(dss.Transformers.Tap()),
                        step, buses_of[winding - 1].split('.')[0])

            def _winding_resistances(tname):
                raw = _prop('Transformer', tname, '%Rs', '')
                values = raw if isinstance(raw, (list, tuple)) else re.findall(r'[-+\d.eE]+', str(raw))
                try:
                    return [float(x) for x in values if x not in (None, '')]
                except ValueError:
                    return []

            trafos3w = []
            groups3w = []       # {vector_group, shift_lv_degree} of each of them

            def _add_three_windings(tname):
                """A row of trafo3w_cols (pandapower import); False when the windings do not form one."""
                windings = sorted((_winding(tname, w) + (w,) for w in (1, 2, 3)), key=lambda x: -x[0])
                try:
                    at = [bus_names.index(w[4]) for w in windings]
                except ValueError:
                    return False
                if len(set(at)) < 3 or int(_prop_float('Transformer', tname, 'phases', 3)) != 3:
                    return False        # the two halves of a centre-tapped winding sit on one bus
                x = {frozenset((1, 2)): 'XHL', frozenset((1, 3)): 'XHT', frozenset((2, 3)): 'XLT'}
                r = _winding_resistances(tname) or [0.0, 0.0, 0.0]
                base = _winding(tname, 1)[1]
                vk, vkr = [], []
                for i, j in ((0, 1), (1, 2), (0, 2)):      # HV-MV, MV-LV, HV-LV on the smaller of the two ratings
                    a, b = windings[i], windings[j]
                    x_pair = _prop_float('Transformer', tname, x[frozenset((a[5], b[5]))]) * min(a[1], b[1]) / base
                    r_pair = r[a[5] - 1] * min(a[1], b[1]) / a[1] + r[b[5] - 1] * min(a[1], b[1]) / b[1]
                    vkr.append(r_pair)
                    vk.append(math.hypot(x_pair, r_pair))
                sn = [w[1] / 1000.0 for w in windings]
                delta = []
                for w in windings:
                    dss.Transformers.Name(tname)
                    dss.Transformers.Wdg(w[5])
                    delta.append(bool(dss.Transformers.IsDelta()))
                clock = [0 if d == delta[0] else 1 for d in delta]       # LV lags HV by 30 degrees, as above
                groups3w.append({'vector_group': ('D' if delta[0] else 'YN') + ''.join(
                    ('d' if d else 'yn') + str(c) for d, c in zip(delta[1:], clock[1:])),
                    'shift_lv_degree': 30.0 * clock[2]})
                trafos3w.append([tname, '', *at, *sn, *(w[0] for w in windings), *vk, *vkr,
                                 _prop_float('Transformer', tname, '%noloadloss') * sn[0] * 10.0,
                                 _prop_float('Transformer', tname, '%imag'), 30.0 * clock[1], 'hv', 0, 0, 0, 0.0, 0.0,
                                 0, False,
                                 _enabled('Transformer', tname)])
                if any(abs(w[2] - 1.0) > 1e-6 for w in windings):
                    notes.append(f"Transformer '{tname}': the tap positions of its three windings are not taken over.")
                return True

            # Transformers
            trafo_names = dss.Transformers.AllNames()
            trafos = []
            if trafo_names:
                for tname in trafo_names:
                    dss.Circuit.SetActiveElement(f"Transformer.{tname}")
                    dss.Transformers.Name(tname)
                    num_windings = dss.Transformers.NumWindings()
                    if num_windings == 2:
                        # Get bus names using CktElement interface
                        bus_names_xfmr = dss.CktElement.BusNames()
                        if len(bus_names_xfmr) >= 2:
                            # Each winding is asked for by name: after SetActiveElement the
                            # Transformers interface still showed the transformer read before
                            first, second = _winding(tname, 1), _winding(tname, 2)
                            (hv_kv, _, hv_tap, hv_step, hv_bus), (lv_kv, _, lv_tap, lv_step, lv_bus) = (
                                (first, second) if first[0] >= second[0] else (second, first))
                            sn_mva = first[1] / 1000.0  # Convert to MVA
                            xhl = _prop_float('Transformer', tname, 'XHL', 6.0)
                            vkr = sum(_winding_resistances(tname)[:2])
                            pfe_kw = _prop_float('Transformer', tname, '%noloadloss') * sn_mva * 10.0  # % of kVA -> kW
                            i0_pct = _prop_float('Transformer', tname, '%imag')
                            tap_side, tap_step, tap_pos = None, 0.0, 0
                            for side, tap, step in (('hv', hv_tap, hv_step), ('lv', lv_tap, lv_step)):
                                if abs(tap - 1.0) > 1e-6 and step > 0:
                                    if tap_side is None:
                                        tap_side, tap_step, tap_pos = side, step, round(100.0 * (tap - 1.0) / step, 6)
                                    else:
                                        lv_kv *= tap     # taps on both sides: the second one in the rated voltage
                            vk_percent = math.sqrt(xhl ** 2 + vkr ** 2)
                            
                            try:
                                hv_idx = bus_names.index(hv_bus)
                                lv_idx = bus_names.index(lv_bus)
                            except ValueError:
                                continue
                            
                            vector_group = _opendss_vecgrp_to_iec(tname)
                            
                            # [name, std_type, hv_bus, lv_bus, sn_mva, vn_hv_kv, vn_lv_kv, vk_percent, vkr_percent, pfe_kw, i0_percent, shift_degree, ..., vector_group]
                            trafo_row = [
                                tname, "", hv_idx, lv_idx, sn_mva, hv_kv, lv_kv,
                                vk_percent, vkr, pfe_kw, i0_pct,
                                0.0,             # shift_degree: the study adds the clock number of the group itself
                                tap_side, 0, min(-16, tap_pos) if tap_side else 0, max(16, tap_pos) if tap_side else 0,
                                tap_step, 0.0, tap_pos, False, 1, 1.0, _enabled('Transformer', tname),
                                vector_group
                            ]
                            trafos.append(trafo_row)
                    elif num_windings != 3 or not _add_three_windings(tname):
                        notes.append(f"Transformer '{tname}' with {num_windings} windings is not drawn.")

            # Parse spectrum definitions from DSS text for custom spectra
            import re
            _SPECTRUM_TEMPLATES = {'defaultload', 'defaultgen', 'defaultvsource', 'linear', 'none'}
            _spectrum_cache = {}
            for spec_match in re.finditer(
                r'New\s+Spectrum\.(\w+).*?harmonic=\s*\(([^)]+)\).*?%mag=\s*\(([^)]+)\).*?angle=\s*\(([^)]+)\)',
                dss_text, re.IGNORECASE | re.DOTALL
            ):
                spec_name, harm_s, mag_s, ang_s = spec_match.groups()
                try:
                    harms = [int(x.strip()) for x in harm_s.split()]
                    mags = [float(x.strip()) for x in mag_s.split()]
                    angs = [float(x.strip()) for x in ang_s.split()]
                    csv_lines = [f'{h},{m},{a}' for h, m, a in zip(harms, mags, angs)]
                    _spectrum_cache[spec_name.lower()] = '\n'.join(csv_lines)
                except (ValueError, TypeError):
                    pass

            # Loads
            load_names = dss.Loads.AllNames()
            loads = []
            few_phases = []
            if load_names:
                for lname in load_names:
                    dss.Circuit.SetActiveElement(f"Load.{lname}")
                    bus_names_load = dss.CktElement.BusNames()
                    if bus_names_load:
                        bus = bus_names_load[0].split('.')[0]
                        if not _enabled('Load', lname):
                            notes.append(f"Load '{lname}' is disabled in the file and is left out.")
                            continue
                        dss.Loads.Name(lname)
                        if int(dss.Loads.Phases()) < 3:
                            few_phases.append(lname)
                        kw = dss.Loads.kW()
                        kvar = dss.Loads.kvar()
                        
                        try:
                            bus_idx = bus_names.index(bus)
                        except ValueError:
                            continue
                        
                        # Harmonic parameters
                        try:
                            spec_name = (dss.Loads.Spectrum() or 'defaultload').strip() or 'defaultload'
                        except (TypeError, AttributeError):
                            spec_name = 'defaultload'
                        spec_lower = spec_name.lower()
                        pct_series_rl = 100.0
                        try:
                            pct_series_rl = float(dss.Loads.puSeriesRL())
                        except (TypeError, AttributeError):
                            pass
                        pu_xharm = 0.0
                        xr_harm = 6.0
                        try:
                            dss.Circuit.SetActiveClass('Load')
                            dss.ActiveClass.Name(lname)
                            pv = dss.Properties.Value('puXharm')
                            if pv:
                                pu_xharm = float(pv)
                            xv = dss.Properties.Value('XRharm')
                            if xv:
                                xr_harm = float(xv)
                        except (TypeError, AttributeError, ValueError):
                            pass
                        conn_load = 'wye'
                        try:
                            dss.Circuit.SetActiveClass('Load')
                            dss.ActiveClass.Name(lname)
                            cv = dss.Properties.Value('conn')
                            if cv:
                                conn_load = str(cv).strip().lower()
                        except (TypeError, AttributeError):
                            pass
                        
                        if spec_lower in _SPECTRUM_TEMPLATES:
                            spectrum = 'Linear' if spec_lower == 'linear' else spec_lower
                            spectrum_csv = ''
                        elif spec_lower in ('tcr_pu', 'hvdc_pu'):
                            spectrum = spec_name  # preserve TCR_PU or HVDC_PU
                            spectrum_csv = ''
                        else:
                            spectrum = 'custom'
                            spectrum_csv = _spectrum_cache.get(spec_lower, '')
                        
                        # [name, bus, p_mw, q_mvar, const_z, const_i, sn_mva, scaling, type, spectrum, spectrum_csv, pctSeriesRL, puXharm, XRharm, conn]
                        load_row = [
                            lname, bus_idx, kw/1000.0, kvar/1000.0,
                            100.0 if int(dss.Loads.Model()) == 2 else 0.0,    # model 2: constant impedance
                            100.0 if int(dss.Loads.Model()) == 5 else 0.0,    # model 5: constant current
                            None, 1.0, "wye",
                            spectrum, spectrum_csv, pct_series_rl, pu_xharm, xr_harm, conn_load
                        ]
                        loads.append(load_row)

            # Generators (Vsources in OpenDSS)
            vsource_names = dss.Vsources.AllNames()
            generators = []
            ext_grids = []
            if vsource_names:
                for idx, vname in enumerate(vsource_names):
                    dss.Circuit.SetActiveElement(f"Vsource.{vname}")
                    bus_names_vsrc = dss.CktElement.BusNames()
                    if bus_names_vsrc:
                        bus = bus_names_vsrc[0].split('.')[0]
                        try:
                            bus_idx = bus_names.index(bus)
                        except ValueError:
                            continue
                        dss.Vsources.Name(vname)
                        basekv = dss.Vsources.BasekV()
                        pu = dss.Vsources.PU()
                        angle = dss.Vsources.AngleDeg()
                        bus_vn_ll = float(buses[bus_idx][1]) if bus_idx < len(buses) else float(basekv) * math.sqrt(3)
                        s_sc_max = 1000000.0
                        s_sc_min = 0.0
                        rx_max = 0.0
                        rx_min = 0.0
                        r0x0_max = 0.0
                        x0x_max = 0.0
                        r0x0_min = 0.0
                        x0x_min = 0.0
                        try:
                            dss.Circuit.SetActiveClass('Vsource')
                            dss.ActiveClass.Name(vname)
                            r1 = float(dss.Properties.Value('R1') or 0)
                            x1 = float(dss.Properties.Value('X1') or 0)
                            r0 = float(dss.Properties.Value('R0') or 0)
                            x0 = float(dss.Properties.Value('X0') or 0)
                            if abs(r1) > 1e-9 or abs(x1) > 1e-9:
                                z1 = math.hypot(r1, x1)
                                if z1 > 0 and bus_vn_ll > 0:
                                    s_sc_max = (bus_vn_ll ** 2) / z1
                                    rx_max = r1 / x1 if abs(x1) > 1e-9 else 0.0
                                if abs(r0) > 1e-9 or abs(x0) > 1e-9:
                                    z0 = math.hypot(r0, x0)
                                    if z0 > 0 and bus_vn_ll > 0:
                                        s_sc_min = (bus_vn_ll ** 2) / z0
                                        r0x0_max = r0 / x0 if abs(x0) > 1e-9 else 0.0
                                        r0x0_min = r0x0_max
                                        x0x_max = 1.0
                                        x0x_min = 1.0
                            else:
                                try:
                                    mvasc3 = float(dss.Vsources.MVAsc3())
                                    if mvasc3 > 0.1:
                                        s_sc_max = mvasc3
                                except (TypeError, ValueError, AttributeError):
                                    pass
                        except (TypeError, ValueError, AttributeError):
                            pass
                        
                        if idx == 0 and s_sc_max < 1e6:
                            # The file has the source behind this impedance; Load Flow has an ideal one by default
                            dss.Circuit.SetActiveBus(bus)
                            here = dss.Bus.SeqVoltages()[1] * math.sqrt(3) / 1000.0
                            if bus_vn_ll > 0 and pu > 0 and abs(here / bus_vn_ll - pu) > 0.002:
                                notes.append(
                                    f"The source has a short-circuit power of {s_sc_max:,.0f} MVA. In OpenDSS its bus is at "
                                    f"{here / bus_vn_ll:.3f} p.u. instead of {pu:.3f}. To include this, choose External Grid "
                                    "Model: Voltage behind S\"k max impedance in Load Flow.")

                        # First Vsource is typically the external grid (slack bus)
                        if idx == 0:
                            ext_grid_row = [
                                vname, bus_idx, pu, angle, 1.0, True,
                                s_sc_max, s_sc_min, rx_max, rx_min, r0x0_max, x0x_max, r0x0_min, x0x_min,
                            ]
                            ext_grids.append(ext_grid_row)
                        else:
                            # Other Vsources as generators
                            # [name, bus, p_mw, vm_pu, sn_mva, min_q_mvar, max_q_mvar, scaling, slack, in_service, slack_weight, type]
                            # The power it supplies and the voltage at its bus as OpenDSS solved them: a source is
                            # given by the voltage behind its reactance, a generator by what arrives at the bus
                            dss.Circuit.SetActiveElement(f"Vsource.{vname}")
                            p_mw = -float(dss.CktElement.TotalPowers()[0]) / 1000.0
                            dss.Circuit.SetActiveBus(bus)
                            here = dss.Bus.SeqVoltages()[1] * math.sqrt(3) / 1000.0
                            vm_pu = here / bus_vn_ll if bus_vn_ll > 0 and here > 0 else pu
                            sn_mva = _prop_float('Vsource', vname, 'baseMVA', 100.0) or 100.0
                            gen_row = [vname, bus_idx, p_mw, vm_pu, max(sn_mva, abs(p_mw)), None, None, 1.0, False,
                                       _enabled('Vsource', vname), 0.0, ""]
                            generators.append(gen_row)

            # Reactors (inductors) - these connect buses and are used in filters
            reactor_names = dss.Reactors.AllNames()
            impedances = []
            shunts = []
            # Read base MVA from OpenDSS circuit for per-unit conversion
            base_mva = 100.0
            try:
                if hasattr(dss.Circuit, 'BaseMVA'):
                    base_mva = float(dss.Circuit.BaseMVA())
                else:
                    # Fallback: parse from DSS text (e.g. baseMVA=100.0 in Circuit or Vsource)
                    m = re.search(r'baseMVA\s*=\s*([\d.]+)', dss_text, re.IGNORECASE)
                    if m:
                        base_mva = float(m.group(1))
            except (TypeError, ValueError, AttributeError):
                pass
            if base_mva <= 0:
                base_mva = 100.0
            if reactor_names:
                print(f"Found {len(reactor_names)} reactors in OpenDSS model (baseMVA={base_mva})")
                for rname in reactor_names:
                    dss.Circuit.SetActiveElement(f"Reactor.{rname}")
                    bus_names_reactor = dss.CktElement.BusNames()
                    print(f"Reactor {rname}: buses = {bus_names_reactor}")
                    if len(bus_names_reactor) >= 2:
                        from_bus = bus_names_reactor[0].split('.')[0]
                        to_bus = bus_names_reactor[1].split('.')[0]
                        
                        dss.Reactors.Name(rname)
                        r_ohm = dss.Reactors.R()
                        x_ohm = dss.Reactors.X()
                        if from_bus == to_bus:
                            # The other end is grounded: a shunt reactor, not an impedance between buses
                            if from_bus in bus_names:
                                kv = _prop_float('Reactor', rname, 'kV') or float(buses[bus_names.index(from_bus)][1])
                                z2 = float(r_ohm) ** 2 + float(x_ohm) ** 2
                                if z2 > 0:
                                    shunts.append([bus_names.index(from_bus), rname, kv ** 2 * float(x_ohm) / z2,
                                                   kv ** 2 * float(r_ohm) / z2, kv, 1, 1, _enabled('Reactor', rname)])
                            continue
                        
                        try:
                            from_idx = bus_names.index(from_bus)
                            to_idx = bus_names.index(to_bus)
                            print(f"  Reactor {rname}: {from_bus}({from_idx}) -> {to_bus}({to_idx}), R={r_ohm}, X={x_ohm}")
                        except ValueError as ve:
                            print(f"  WARNING: Skipping reactor {rname}, bus not found: {ve}")
                            continue
                        
                        # Convert R and X from Ohms to per-unit
                        # Z_base = V_base^2 / S_base (V_base in kV, S_base in MVA)
                        vn_kv = float(buses[from_idx][1]) if buses[from_idx][1] else 1.0
                        z_base = (vn_kv ** 2) / base_mva if vn_kv > 0 else 1.0
                        r_pu = float(r_ohm) / z_base
                        x_pu = float(x_ohm) / z_base
                        
                        # [name, from_bus, to_bus, rft_pu, xft_pu, rtf_pu, xtf_pu, sn_mva, in_service]
                        impedance_row = [rname, from_idx, to_idx, r_pu, x_pu, r_pu, x_pu, base_mva, True]
                        impedances.append(impedance_row)
                
                print(f"Total impedances extracted: {len(impedances)}")

            # Capacitors
            cap_names = dss.Capacitors.AllNames()
            if cap_names:
                for cname in cap_names:
                    dss.Circuit.SetActiveElement(f"Capacitor.{cname}")
                    bus_names_cap = dss.CktElement.BusNames()
                    if bus_names_cap:
                        bus = bus_names_cap[0].split('.')[0]
                        dss.Capacitors.Name(cname)
                        kvar_val = dss.Capacitors.kvar()
                        
                        try:
                            bus_idx = bus_names.index(bus)
                        except ValueError:
                            continue
                        
                        if len(bus_names_cap) > 1 and bus_names_cap[1].split('.')[0] not in ('', bus):
                            notes.append(f"Series capacitor '{cname}' is not drawn.")
                            continue
                        # [bus, name, q_mvar, p_mw, vn_kv, step, max_step, in_service]
                        # A capacitor supplies reactive power: negative Q in the load convention of a shunt
                        cap_kv = float(dss.Capacitors.kV() or 0.0) or float(buses[bus_idx][1])
                        cap_mvar = float(kvar_val) / 1000.0
                        # OpenDSS does not work out kvar for a capacitor given in microfarad: take what it supplied
                        dss.Circuit.SetActiveElement(f"Capacitor.{cname}")
                        supplied = -float(dss.CktElement.TotalPowers()[1]) / 1000.0
                        dss.Circuit.SetActiveBus(bus)
                        at_kv = dss.Bus.SeqVoltages()[1] * math.sqrt(3) / 1000.0
                        if _prop_float('Capacitor', cname, 'Cuf') > 0 and supplied > 0 and at_kv > 0:
                            cap_kv = float(buses[bus_idx][1]) or cap_kv
                            cap_mvar = supplied * (cap_kv / at_kv) ** 2
                        shunts.append([bus_idx, cname, -cap_mvar, 0.0, cap_kv, 1, 1, _enabled('Capacitor', cname)])

            # Generators: machines with fixed P and Q
            sgens = []
            for gname in dss.Generators.AllNames() or []:
                dss.Circuit.SetActiveElement(f"Generator.{gname}")
                gen_buses = dss.CktElement.BusNames()
                if not gen_buses or gen_buses[0].split('.')[0] not in bus_names:
                    continue
                dss.Generators.Name(gname)
                gen_kva = _prop_float('Generator', gname, 'kVA')
                # [name, bus, p_mw, q_mvar, sn_mva, scaling, in_service, type, current_source]
                sgens.append([gname, bus_names.index(gen_buses[0].split('.')[0]), float(dss.Generators.kW()) / 1000.0,
                              float(dss.Generators.kvar()) / 1000.0, gen_kva / 1000.0 if gen_kva > 0 else None, 1.0,
                              _enabled('Generator', gname), 'wye', False])

            # PVSystems (OpenDSS-only; mapped to Electrisim PVSystem cells on import)
            pvsystems = []
            pv_names = dss.PVsystems.AllNames()
            if pv_names:
                def _pv_float(pvname, prop, default=0.0):
                    try:
                        dss.Circuit.SetActiveClass('PVSystem')
                        dss.ActiveClass.Name(pvname)
                        raw = dss.Properties.Value(prop)
                        if raw in (None, ''):
                            return default
                        return float(raw)
                    except (TypeError, ValueError, AttributeError):
                        return default

                for pvname in pv_names:
                    dss.Circuit.SetActiveElement(f"PVSystem.{pvname}")
                    bus_names_pv = dss.CktElement.BusNames()
                    if not bus_names_pv:
                        continue
                    bus = bus_names_pv[0].split('.')[0]
                    try:
                        bus_idx = bus_names.index(bus)
                    except ValueError:
                        continue
                    pmpp = _pv_float(pvname, 'pmpp', 0.0)
                    kva = _pv_float(pvname, 'kVA', pmpp if pmpp else 0.0)
                    cutin_pct = _pv_float(pvname, '%Cutin', 10.0)
                    cutout_pct = _pv_float(pvname, '%Cutout', 10.0)
                    # Electrisim stores cut-in/out as per-unit (0.1); OpenDSS uses percent (10)
                    pvsystems.append([
                        pvname,
                        bus_idx,
                        _pv_float(pvname, 'irradiance', 1.0),
                        pmpp,
                        _pv_float(pvname, 'temperature', 25.0),
                        int(_pv_float(pvname, 'phases', 3)),
                        _pv_float(pvname, 'kV', 0.4),
                        _pv_float(pvname, 'pf', 1.0),
                        _pv_float(pvname, 'kvar', 0.0),
                        kva,
                        cutin_pct / 100.0,
                        cutout_pct / 100.0,
                        True,
                    ])

            # Storage (BESS) — OpenDSS-only; mapped to Electrisim Storage cells on import
            storages = []
            try:
                storage_names = dss.Storages.AllNames() if hasattr(dss, 'Storages') else []
            except (TypeError, AttributeError):
                storage_names = []
            if storage_names:
                def _storage_float(sname, prop, default=0.0):
                    try:
                        dss.Circuit.SetActiveClass('Storage')
                        dss.ActiveClass.Name(sname)
                        raw = dss.Properties.Value(prop)
                        if raw in (None, ''):
                            return default
                        return float(raw)
                    except (TypeError, ValueError, AttributeError):
                        return default

                for sname in storage_names:
                    dss.Circuit.SetActiveElement(f"Storage.{sname}")
                    bus_names_st = dss.CktElement.BusNames()
                    if not bus_names_st:
                        continue
                    bus = bus_names_st[0].split('.')[0]
                    try:
                        bus_idx = bus_names.index(bus)
                    except ValueError:
                        # OpenDSS may lowercase bus names; match case-insensitively
                        bus_lower = bus.lower()
                        matches = [i for i, bn in enumerate(bus_names) if bn.lower() == bus_lower]
                        if not matches:
                            continue
                        bus_idx = matches[0]
                    kw = _storage_float(sname, 'kW', 0.0)
                    kvar = _storage_float(sname, 'kvar', 0.0)
                    kva = _storage_float(sname, 'kVA', 0.0)
                    # OpenDSS: +kW discharge, +kvar supply; Electrisim: -p_mw export, +q_mvar absorb
                    p_mw = -kw / 1000.0
                    q_mvar = -kvar / 1000.0
                    sn_mva = kva / 1000.0 if kva > 0 else abs(p_mw)
                    kwh = _storage_float(sname, 'kWhrated', 0.0)
                    max_e_mwh = kwh / 1000.0 if kwh > 0 else 0.0
                    soc_percent = _storage_float(sname, '%stored', 50.0)
                    pct_reserve = _storage_float(sname, '%reserve', 0.0)
                    min_e_mwh = (pct_reserve / 100.0) * max_e_mwh if max_e_mwh > 0 else 0.0
                    in_service = True
                    try:
                        dss.Circuit.SetActiveClass('Storage')
                        dss.ActiveClass.Name(sname)
                        en = dss.Properties.Value('enabled')
                        if en is not None and str(en).lower() in ('no', 'false', '0'):
                            in_service = False
                    except (TypeError, AttributeError):
                        pass
                    storages.append([
                        sname, bus_idx, p_mw, q_mvar, sn_mva,
                        soc_percent, min_e_mwh, max_e_mwh, 1.0, in_service, 'BESS',
                    ])

            # a network of single-phase lines and transformers has elements of its own in the editor
            import opendss_single_phase
            single_phase_network = opendss_single_phase.read(dss)
            single_phase = single_phase_network is not None
            if single_phase:
                notes[:] = [n for n in notes if 'windings is not drawn' not in n and 'load(s) on one or two phases' not in n] + single_phase_network.pop('notes')

            # Control classes are not exposed consistently by all OpenDSSDirect
            # bindings, so retain their authored properties from the DSS source.
            def _import_control_rows(class_name, properties):
                rows = []
                pattern = rf'^\s*(?:new|edit)\s+{class_name}\.([^\s]+)\s+([^\r\n!]*)'
                for match in re.finditer(pattern, dss_text_to_use, re.IGNORECASE | re.MULTILINE):
                    values = []
                    text = match.group(2)
                    for prop, default in properties:
                        value_match = re.search(rf'(?<!\w){re.escape(prop)}\s*=\s*(?:\[([^\]]*)\]|([^\s]+))', text, re.IGNORECASE)
                        values.append((value_match.group(1) or value_match.group(2)) if value_match else default)
                    rows.append([match.group(1)] + values)
                return rows

            regcontrols = _import_control_rows('RegControl', [
                ('Transformer', ''), ('Winding', '2'), ('VReg', '120'), ('Band', '3'),
                ('PTRatio', '60'), ('CTPrim', '300'), ('Delay', '15'), ('Enabled', 'yes')
            ])
            capcontrols = _import_control_rows('CapControl', [
                ('Capacitor', ''), ('Type', 'Voltage'), ('ONSetting', '115'),
                ('OFFSetting', '125'), ('CTRatio', '1'), ('PTRatio', '1'),
                ('Delay', '15'), ('Enabled', 'yes')
            ])
            storagecontrollers = _import_control_rows('StorageController', [
                ('ElementList', ''), ('Element', ''), ('Mode', 'PeakShave'),
                ('kWTarget', '0'), ('%Reserve', '20'), ('Enabled', 'yes')
            ])

            if few_phases and not single_phase:
                notes.append(f"{len(few_phases)} load(s) on one or two phases are drawn as balanced three-phase loads: "
                             + ', '.join(few_phases[:6]) + (' …' if len(few_phases) > 6 else '') + '.')
            # Compose structure similar to example_simple.json
            model = {
                "_object": {
                    "meta": {
                        "_object": _json.dumps({
                            "single_phase": single_phase,
                            "import_mode": "opendss_1ph" if single_phase else "standard",
                        })
                    },
                    "bus": {
                        "_object": _json.dumps({
                            "data": buses
                        })
                    },
                    "line": {
                        "_object": _json.dumps({
                            "data": lines
                        })
                    },
                    "ext_grid": {
                        "_object": _json.dumps({
                            "data": ext_grids
                        })
                    },
                    "gen": {
                        "_object": _json.dumps({
                            "data": generators
                        })
                    },
                    "trafo": {
                        "_object": _json.dumps({
                            "data": trafos
                        })
                    },
                    "load": {
                        "_object": _json.dumps({
                            "data": loads
                        })
                    },
                    "shunt": {
                        "_object": _json.dumps({
                            "data": shunts
                        })
                    },
                    "impedance": {
                        "_object": _json.dumps({
                            "data": impedances
                        })
                    },
                    "pvsystems": {
                        "_object": _json.dumps({
                            "data": pvsystems
                        })
                    },
                    "regcontrol": {"_object": _json.dumps({"data": regcontrols})},
                    "capcontrol": {"_object": _json.dumps({"data": capcontrols})},
                    "storagecontroller": {"_object": _json.dumps({"data": storagecontrollers})},
                    "network_1ph": {
                        "_object": _json.dumps(single_phase_network)
                    },
                    # Empty tables for elements not yet extracted
                    "sgen": {"_object": _json.dumps({"data": sgens})},
                    "asymmetric_sgen": {"_object": _json.dumps({"data": []})},
                    "trafo3w": {"_object": _json.dumps({"data": trafos3w})},
                    "asymmetric_load": {"_object": _json.dumps({"data": []})},
                    "ward": {"_object": _json.dumps({"data": []})},
                    "xward": {"_object": _json.dumps({"data": []})},
                    "motor": {"_object": _json.dumps({"data": []})},
                    "storage": {
                        "_object": _json.dumps({
                            "data": storages
                        })
                    },
                    "svc": {"_object": _json.dumps({"data": []})},
                    "tcsc": {"_object": _json.dumps({"data": []})},
                    "dcline": {"_object": _json.dumps({"data": []})},
                    # The frequency the network was read at, for the studies of the diagram
                    "electrisim_import_sidecar": {
                        "_object": _json.dumps({
                            "f_hz": float(dss.Solution.Frequency()), "notes": notes,
                            "rows": {"trafo": [[row[0], {"vector_group": row[23]}] for row in trafos],
                                     "trafo3w": [[row[0], extra] for row, extra in zip(trafos3w, groups3w)]}})}
                }
            }

            return _json.dumps(model)
        finally:
            # Clean up temp file
            try:
                os.unlink(temp_path)
            except OSError:
                pass
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in import_opendss: {error_details}", file=sys.stderr)
        return jsonify({'error': str(e), 'details': error_details}), 400

#DLA PRODUKCJI USUWAJ PONIŻSZE WERSJE        
if __name__ == '__main__':
    # Get port from environment variable (Railway sets this automatically)
    port = int(os.getenv('PORT', 5000))
    
    # Check if running in production
    is_production = os.getenv('RAILWAY_ENVIRONMENT') or os.getenv('FLASK_ENV') == 'production'
    
    if is_production:
        # Production mode
        app.run(host='0.0.0.0', port=port, debug=False)
    else:
        import socket
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            already = probe.connect_ex(('127.0.0.1', port)) == 0
        finally:
            probe.close()
        if already:
            _console(
                f'[Electrisim] Port {port} is already taken by another python app.py. '
                f'Stop that process first or this window will get no requests/logs.'
            )
            raise SystemExit(1)
        _console(f'[Electrisim] logging to this terminal; POST / on port {port}')
        # The Werkzeug debugger gives code execution to anyone who can reach the port,
        # so it is opt-in (FLASK_DEBUG=1) rather than always on in development.
        dev_debug = str(os.getenv('FLASK_DEBUG', '')).strip().lower() in ('1', 'true', 'yes', 'on')
        dev_host = os.getenv('HOST', '0.0.0.0')
        app.run(host=dev_host, port=port, debug=dev_debug, use_reloader=False, threaded=True)