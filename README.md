# Electrisim Backend

The simulation server behind **[Electrisim](https://app.electrisim.com/)**, a web application for drawing power system single-line diagrams and running engineering studies on them.

The frontend sends the diagram as JSON. This Flask server builds the network in pandapower, OpenDSS or ANDES, runs the study and returns the results that the frontend puts back on the diagram.

- 🌐 **Application**: [app.electrisim.com](https://app.electrisim.com/)
- 📖 **Documentation**: [electrisim.com/documentation.html](https://electrisim.com/documentation.html)
- 📁 **Frontend repository**: [electrisim/appElectrisimFrontend](https://github.com/electrisim/appElectrisimFrontend)
- 🏷️ **Current release**: 1.24.0

## Studies

The studies follow the groups of the **Simulate** menu in the frontend.

| Group | Study | Engine / standard | Module |
|---|---|---|---|
| **Power Flow** | Load Flow (Newton-Raphson, Iwamoto, BFSW, Gauss-Seidel, FDBX/FDXB; tap-changer and shunt controllers; Q limits) | pandapower; lightsim2grid for large Newton-Raphson cases | `pandapower_electrisim.py`, `warm_loadflow.py` |
| | Load Flow on OpenDSS (Snapshot, Daily, Yearly, Duty cycle, Monte Carlo) | OpenDSSDirect.py | `opendss_electrisim.py` |
| | Contingency Analysis (N-1, islanding) | pandapower | `pandapower_electrisim.py` |
| | Time Series Simulation | pandapower | `pandapower_electrisim.py` |
| | Optimal Power Flow (AC/DC) | pandapower | `pandapower_electrisim.py` |
| **Short Circuit & Protection** | Short Circuit IEC 60909 (3-phase, 2-phase, 1-phase; min/max; 50/60 Hz; converter contribution; unearthed networks) | pandapower | `pandapower_electrisim.py`, `converter_sc_electrisim.py`, `sc_zero_sequence_zbus.py`, `sc_fault_location.py` |
| | Breaking current, DC component and IEC 62271-100 circuit-breaker check | IEC 60909 / IEC 62271-100 | `iec_breaking_electrisim.py` |
| | Short Circuit ANSI/IEEE C37 (momentary and interrupting duty) | ANSI/IEEE C37 | `ansi_shortcircuit_electrisim.py` |
| | Short Circuit on OpenDSS | OpenDSSDirect.py | `opendss_electrisim.py` |
| | POI fault study (breaker duty, NGR grounding, close-in vs remote) | IEC 60909 | `poi_fault_study_electrisim.py` |
| | Protection Coordination (IDMT/definite time relays, fuses) | pandapower | `pandapower_electrisim.py` |
| | Arc Flash | IEEE 1584-2018 | `arcflash_electrisim.py` |
| **Stability & Dynamics** | Voltage Stability Margin (P-V curves) | pandapower | `voltage_stability_electrisim.py` |
| | Motor Starting (steady-state locked rotor and dynamic run-up) | pandapower / ANDES | `motor_starting_electrisim.py` |
| | Transient Stability (incl. STATCOM and data-centre UPS models) | ANDES | `andes_electrisim.py` |
| | Eigenvalue Analysis | ANDES | `andes_electrisim.py` |
| | Small-signal screening of a converter plant on a weak grid | CIGRE TB 928 | `small_signal_tb928_electrisim.py` |
| | Grid-Forming STATCOM EMT Test (STATCOM and supercapacitors in the time domain) | own EMT model | `grid_forming_emt_electrisim.py` |
| **Grid Connection & Power Quality** | Grid Code Compliance P-Q and V-Q (U-Q/Pmax) at the point of connection | pandapower | `grid_code_pq_electrisim.py`, `grid_code_vq_electrisim.py` |
| | Reactive Power Capability (park controller, plant supervisory controller) | pandapower | `park_q_control.py`, `plant_supervisory_control.py`, `storage_q_capability.py` |
| | Weak Grid Connection of a wind power plant | CIGRE TB 671 | `weak_grid_connection_electrisim.py` |
| | Harmonic Analysis | OpenDSS | `opendss_electrisim.py`, `harmonic_operating_point.py` |
| | DG Interconnection Screening | OpenDSS | `opendss_electrisim.py` |
| **Planning & Sizing** | BESS Preliminary Design (load-flow cases, rating checks, P/Q envelope, tap sweep) | pandapower | `bess_preliminary_electrisim.py` |
| | BESS Sizing for busbar requirements | pandapower | `pandapower_electrisim.py` |
| | BESS Dispatch Reversal (IEEE 1547 inverter) | OpenDSS + EPRI OpenDER | `opender_electrisim.py` |
| | Grid-Forming STATCOM Sizing (converter rating and supercapacitor bank) | pandapower | `grid_forming_statcom_electrisim.py` |
| | Data Center Site Screening (MW sweep, headroom, N-1, N-1-1) | pandapower | `data_center_site_screening_electrisim.py` |
| | Economic Analysis | pandapower | `pandapower_electrisim.py` |

Also supported:

- **Import** of pandapower `.py` scripts (run in a restricted sandbox, see `script_guard.py`) and OpenDSS `.dss` files into a diagram.
- **Export** of the network as a pandapower Python script, and of the pandapower/OpenDSS results as text.
- **WECC aggregation** of a wind farm collector system into an equivalent for power flow (`wecc_aggregation_electrisim.py`).

## Technology

| | |
|---|---|
| Web framework | Flask 3, Flask-CORS, Gunicorn |
| Power flow / short circuit | [pandapower](https://pandapower.readthedocs.io/) 3.3.2, [lightsim2grid](https://github.com/Grid2Op/lightsim2grid) 1.0.0, numba |
| Distribution / harmonics | [OpenDSSDirect.py](https://github.com/dss-extensions/OpenDSSDirect.py) |
| Dynamics | [ANDES](https://github.com/CURENT/andes) |
| Inverter models | [EPRI OpenDER](https://github.com/epri-dev/OpenDER) |
| Arc flash | arcflash-calc, pint |
| Numerics | NumPy, pandas, matplotlib |

All versions are in [requirements.txt](requirements.txt).

## Project structure

```
appElectrisimBackend/
├── app.py                         # Flask app: CORS, request handling, study dispatch, import endpoints
├── pandapower_electrisim.py       # Builds the pandapower network; load flow, SC, OPF, contingency, time series, protection, economics
├── opendss_electrisim.py          # OpenDSS load flow, short circuit, harmonics, DG screening
├── andes_electrisim.py            # ANDES transient stability and eigenvalues
├── *_electrisim.py                # One module per study (see the table above)
├── script_guard.py                # Sandbox for uploaded pandapower scripts
├── create_network_from_data.py    # Writes a pandapower .py model from diagram JSON
├── samples/
│   ├── run_all_tests.py           # Runs every smoke test
│   ├── test_*.py                  # Standalone smoke tests, one per feature
│   ├── fixtures/                  # Diagram JSON payloads used by the tests
│   └── *.py                       # Example networks
├── requirements.txt
├── runtime.txt                    # Python version
├── Procfile                       # web: gunicorn app:app
└── railway.toml                   # Railway deployment
```

## Running locally

Requires Python 3.10 or 3.11.

```bash
git clone https://github.com/electrisim/appElectrisimBackend.git
cd appElectrisimBackend

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

The server listens on `http://127.0.0.1:5000` and logs to the terminal and to `electrisim-dev.log`. If the port is already taken by another `app.py`, it stops with a message.

When the frontend runs on `localhost` or `127.0.0.1`, it sends its requests to `http://127.0.0.1:5000` automatically. You can force a backend with `?backend=local` or `?backend=tunnel` in the frontend URL.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5000` | Port to listen on (Railway sets it) |
| `HOST` | `0.0.0.0` | Bind address in development |
| `CORS_ORIGINS` | see below | Comma-separated list of allowed origins |
| `FLASK_DEBUG` | off | `1` turns on the Werkzeug debugger. Never enable it on a reachable port: it allows code execution |
| `FLASK_ENV` / `RAILWAY_ENVIRONMENT` | — | Either one switches to production mode |

When `CORS_ORIGINS` is not set, the server allows any `localhost` / `127.0.0.1` / `[::1]` port, `*.devtunnels.ms`, `*.githubpreview.dev`, `app.electrisim.com`, `www.electrisim.com` and `electrisim.com`.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/` | Run a study |
| `POST` | `/import-pandapower` | `{"content": "<pandapower .py script>"}` → diagram JSON |
| `POST` | `/import-opendss` | `{"content": "<OpenDSS .dss text>"}` → diagram JSON |
| `GET` | `/robots.txt` | Disallows indexing |

### `POST /`

The body is a JSON object of diagram elements keyed by index. Each element has a `typ`. One entry carries the study and its settings; its `typ` selects the study, for example `PowerFlowPandaPower Parameters`, `ShortCircuitPandaPower`, `TransientStabilityAndes` or `WeakGridConnectionTB671`.

```json
{
  "0": { "typ": "PowerFlowPandaPower Parameters", "frequency": "50", "algorithm": "nr",
         "calculate_voltage_angles": "auto", "initialization": "auto" },
  "1": { "typ": "External Grid0", "name": "mxCell_5128", "bus": "mxCell_5020",
         "vm_pu": "1.03", "va_degree": "0", "s_sc_max_mva": "10000" },
  "2": { "typ": "Bus0", "name": "mxCell_5020", "vn_kv": "380" }
}
```

Full payloads are in [samples/fixtures](samples/fixtures).

- The request body may be gzip-compressed (`Content-Encoding: gzip`), and responses over 1 KB are gzip-compressed when the client accepts it.
- Long studies (BESS preliminary design, reactive power capability, grid code P-Q / V-Q, data center site screening) can stream progress as NDJSON when the frontend asks for it.
- Errors come back as JSON with an `error` field. Results are keyed by element so the frontend can place them on the diagram.

## Tests

Each `samples/test_*.py` is a standalone smoke test that exits non-zero on failure.

```bash
python samples/run_all_tests.py                 # run all
python samples/run_all_tests.py -k ansi grid    # only files whose name contains a term
python samples/run_all_tests.py --timeout 900   # per-file timeout in seconds (default 600)
python samples/test_weak_grid_connection.py     # run one
```

## Deployment

Production runs on [Railway](https://railway.app) at `https://sim.electrisim.com`, built with Nixpacks from [railway.toml](railway.toml) and started with `gunicorn app:app`. Railway redeploys on every push to `main`.

Any host that runs a Python WSGI app works the same way:

```bash
pip install -r requirements.txt
gunicorn app:app --bind 0.0.0.0:$PORT
```

Put it behind HTTPS and set `CORS_ORIGINS` to the domain that serves the frontend.

## Contributing

1. Create a branch from `main`.
2. Add the study as its own `*_electrisim.py` module and dispatch it from `app.py` on its `typ`.
3. Add a `samples/test_*.py` smoke test, with a fixture in `samples/fixtures/` if it needs a diagram.
4. Run `python samples/run_all_tests.py` and open a pull request.

## License

Apache License 2.0.

---

For the editor, the dialogs and the result views, see the [frontend repository](https://github.com/electrisim/appElectrisimFrontend).
