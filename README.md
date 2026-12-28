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
| | Transient Stability (incl. three-winding transformers, STATCOM and data-centre UPS models) | ANDES | `andes_electrisim.py` |
| | Eigenvalue Analysis | ANDES | `andes_electrisim.py` |
| | Small-signal screening of a converter plant on a weak grid | CIGRE TB 928 | `small_signal_tb928_electrisim.py` |
| | Transient analysis: ANDES stability and EMT waveforms from one list of events, coupled | ANDES + own EMTP-type solver | `transient_analysis_electrisim.py` |
| | EMT part (faults, switching, lightning; ATP-EMTP file of the same circuit) | own EMTP-type solver | `emt_transients_electrisim.py`, `emt_network.py`, `emt_solver.py`, `atp_export.py` |
| | Grid-Forming STATCOM EMT Test (STATCOM and supercapacitors in the time domain) | own EMT model | `grid_forming_emt_electrisim.py` |
| **Grid Connection & Power Quality** | Grid Code Compliance P-Q and V-Q (U-Q/Pmax) at the point of connection | pandapower | `grid_code_pq_electrisim.py`, `grid_code_vq_electrisim.py` |
| | Reactive Power Capability (park controller, plant supervisory controller) | pandapower | `park_q_control.py`, `plant_supervisory_control.py`, `storage_q_capability.py` |
| | Weak Grid Connection of a wind power plant | CIGRE TB 671 | `weak_grid_connection_electrisim.py` |
| | Harmonic Analysis | OpenDSS | `opendss_electrisim.py`, `harmonic_operating_point.py` |
| | Harmonic Performance, Resonance and Harmonic Stability Assessment of a converter plant (scenarios, frequency scans with refinement, grid impedance locus, IEC 61000-3-6 allocation and summation, Monte Carlo, equipment duty, sensitivity, stability screening, damped filter design, registers of the scope of work; requirement sets from grid codes, TSO loci, OEM admittance tables) | CIGRE TB 766 / TB 928, IEC 61000-3-6 | `harmonic_assessment_electrisim.py`, `harmonic_fd_model.py`, `harmonic_assessment_requirements.py`, `harmonic_assessment_presets.py` |
| | DG Interconnection Screening | OpenDSS | `opendss_electrisim.py` |
| **Planning & Sizing** | BESS Preliminary Design (load-flow cases, rating checks, P/Q envelope, tap sweep) | pandapower | `bess_preliminary_electrisim.py` |
| | BESS Sizing for busbar requirements | pandapower | `pandapower_electrisim.py` |
| | BESS Dispatch Reversal (IEEE 1547 inverter) | OpenDSS + EPRI OpenDER | `opender_electrisim.py` |
| | Cable Current Rating (ampacity of HV, MV and HVDC cables, single or parallel circuits; buried, in ducts, in air, in troughs or in landfall HDD bores; verified against every CIGRE TB 880 worked example) | IEC 60287-1-1 / 60287-2-1, CIGRE TB 880 | `cable_ampacity_iec60287.py`, `cable_ampacity_tb880_cases.py` |
| | Grid-Forming STATCOM Sizing (converter rating and supercapacitor bank) | pandapower | `grid_forming_statcom_electrisim.py` |
| | Array Cable Layout of an offshore wind farm (Map Editor: radial strings, branches or rings; exclusion zones, several substations, cable types, losses; needs Python 3.11 or a separate environment, see the head of `array_cables_electrisim.py`) | [OptiWindNet](https://github.com/DTUWindEnergy/OptiWindNet) (DTU Wind) | `array_cables_electrisim.py`, `array_cables_worker.py` |
| | Microgrid Design (Beta) of a commune of Poland (solar farms, battery, heat pumps, wind and biogas sized over 8760 hours; feeders, load flows, outages; investment and price for the customers by legal form) | scipy (HiGHS), pandapower | `microgrid_design_electrisim.py`, `microgrid_energy.py`, `microgrid_economy.py`, `microgrid_network.py` |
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
| Wind farm cable layout | [OptiWindNet](https://optiwindnet.readthedocs.io) 0.3.2 |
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
├── pandapower_speed.py            # Same pandapower tables and results, faster: creating elements, preparing load flows
├── parallel_sweep.py              # Runs the independent parts of a long study in processes of their own
├── warm_up.py                     # Compiles the solvers when a worker starts (gunicorn.conf.py)
├── create_network_from_data.py    # Writes a pandapower .py model from diagram JSON
├── microgrid_climate.npz          # Hourly weather, prices and load curves of Poland, written by tools/update_microgrid_climate.py
├── tools/                         # Scripts that renew data files; not needed by the server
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
- Long studies (BESS preliminary design, reactive power capability, grid code P-Q / V-Q, data center site screening, harmonic assessment) can stream progress as NDJSON when the frontend asks for it (`"rpc_stream": true`): `progress` and `heartbeat` lines, then one `result`, `error` or `cancelled` line. Closing the stream stops the study.
- Errors come back as JSON with an `error` field. Results are keyed by element so the frontend can place them on the diagram.

### Microgrid design

The study does not use the diagram. The body is `{"microgrid_design_params": {"typ": "MicrogridDesign", ...}}`: one commune with its places, sites, demand, existing generation, connection point, goal, costs and tariff. [samples/fixtures/microgrid_lesznowola.json](samples/fixtures/microgrid_lesznowola.json) is a complete request, as the frontend makes it for the commune Lesznowola. The answer is an NDJSON stream with `steps`, `step` and `progress` lines and then one `result`, `error` or `cancelled` line.

- `goal.mode` is `balance` (the commune generates as much in a year as it uses), `cost`, `own` (with `own_pct`) or `sizes` (with `sizes`). `limit_mw` is the connection power; without it, it is the highest demand and 5 %.
- `settlement` is the legal form shown first: `cluster`, `cooperative` or `own`. All three are calculated.
- `demand.series` takes 8760 measured hourly values in MW instead of the estimate.
- The weather and price year is replaced with `python tools/update_microgrid_climate.py <year>`.

### Cable current rating (IEC 60287)

The study does not use the diagram. The body is `{"cable_ampacity_params": {"typ": "CableAmpacityIEC60287", "mode": ...}}`:

- `builder` (the dialog): `cable_inputs` describes a circuit of single-core cables by their datasheet dimensions (conductor, screens, insulation, Al or lead sheath or copper wire screen with an optional Al foil, oversheath) and the installation (direct in the ground, in ducts or in air; trefoil, flat or one cable; bonding). The resistance defaults to the IEC 60228 class 2 maximum. The answer includes the layered model it built (`study`).
- `rate`: `study` is the layered model of any construction (one or three cores, wire or tape armour, pipe-type, HVDC). It is an ordered list of thermal layers and metallic layers, plus the installation and options. The schema is described in `cable_ampacity_iec60287.py`, and the cables of `cable_ampacity_tb880_cases.py` are examples of it.
- `tb880_case` (`case_id`, e.g. `"5a"`): the model of one CIGRE TB 880 worked example, its rating and the comparison with the brochure.
- `model` (`case_id` or `cable_inputs`): only the layered model of a TB 880 example or of the datasheet form, not rated. The construction editor of the dialog loads it, the user changes it, and it is rated with `rate`.
- `tb880_verification`: rates every TB 880 worked example (cases 0 to 10, 27 variants) and compares the rating and the intermediate values (R, Wd, T1 to T4, λ1, λ2) printed in the brochure.

Parallel circuits: `installation.circuits` (up to 12) and `circuit_spacing_mm` (axis to axis) repeat the circuit side by side, buried or in ducts. Sheath losses are those of each circuit alone (IEC 60287-1-1), mutual heating through the soil covers all cables, and the answer adds `current_per_phase_total_A` and `capacity_MVA`. The builder takes the same two inputs.

Parallel circuits in air or in a trough: the standards give no calculation for groups in air, so the request must state `installation.group_factor` (0 to 1, from IEC 60287-2-2 or IEC 60364-5-52). The rating of each circuit is that factor times the rating of one circuit alone (`current_single_circuit_A`). The cable temperatures in the answer are those of the circuit alone.

Ducts filled with bentonite, grout or water: `duct_filling: "filled"` with `rho_fill` (K·m/W) replaces the air-gap resistance T4' by rho_fill/(2π)·ln(Dd/De), taking the cable as concentric in the duct (conservative).

Landfall (builder `installation_type: "hdd"`): one cable per HDD bore, bores in flat formation several metres apart, filled bores by default, any number of parallel circuits. The rating is taken at the deepest point of the bore.

The rating is the current at which the hottest conductor reaches its maximum temperature. For HVDC it is also limited by the temperature drop across the insulation, and the lower current is taken. `python cable_ampacity_tb880_cases.py` prints the comparison table.

### Harmonic assessment inputs

`HarmonicAssessmentPandaPower Parameters` carries the options of the dialog. The example data sets are in `harmonic_assessment_presets.py`. The grid-code sets are examples: the connection agreement or the TSO allocation for the connection replaces them. The generic converter models are illustrative, not manufacturer data.

- `requirement_set` selects the limits:
  - `iec` (default): IEC/TR 61000-3-6 planning levels and allocation by the share of the supply capacity.
  - `pl_reg_gen`: Poland, regulation of 22 March 2023 on the detailed conditions of operation of the power system (Dz.U. 2025 poz. 919) § 45 ust. 4. A generating module at 110 kV or above may cause at most 50 % of the § 45 ust. 1 table at each order and a THD of 1.5 %, 99 % of each week.
  - `pl_iriesp_220`, `pl_iriesp_110`: TSO grid code (IRiESP) 2.2.3.3.3.8.3 and .8.4. A wind farm may cause 1.0 % per order and a THD of 1.5 % at 220 kV and above, or 1.5 % and 2.5 % on the coordinated 110 kV network.
  - `ie_eirgrid`: EirGrid Policy on Harmonics, issue 3 (2021). The plant gets 30 % of the headroom above the background increased by 20 %, at orders 2 to 40.
  - `dk_tr327`: the Energinet TR 3.2.7 rev. 2 method. The limit is the planning level minus the background and a planning margin (`planning_margin_pct`), shared by apparent power.
  - `custom`: the values entered.

  `emission_limits`, `planning_levels`, `emission_thd_pct` and `planning_thd_pct` replace the values of the set. Order lists are `5:1.1, 7:0.8`, or one `order value` per row.
- `locus_type` is `sector` (`locus_angle_min_deg`, `locus_angle_max_deg`), `sector_bands` (`locus_bands`), `tso` (`tso_loci_text`) or `none`. The loci have one shape per row, in ohm at the PoC:

  ```text
  2-4: circle 40, 120, 110, 2         # centre R, centre X, radius, optional minimum R
  5-13: polygon 2,20; 80,300; 400,200; 500,-100; 80,-350; 2,-30
  14-25: sector -80, 80, 50, 900      # angle limits, optional |Z| range
  1250-2500 Hz: sector -75, 75        # a band in Hz
  ```

- `background_type` is `fraction` (`background_percent_of_planning`), `illustrative_ehv`, `none` or `values` (`background_values`).
- `wtg_model` is `tb928_gfl`, `gfm`, `filter_only`, `ideal` or `table`. `statcom_model` is `mmc_gfl`, `mmc_gfm`, `mmc_gfl_slow`, `ideal` or `table`.
  - A Norton admittance table (`wtg_admittance_table`, `statcom_admittance_table`) has rows `f, a, b[, a_neg, b_neg]`.
  - `*_table_form` is `z_polar`, `z_rect` or `y_rect`. `*_table_unit` is `pu` (on the converter rating) or `si`.
  - Outside the frequency range of the table the generic model is used.

## Tests

Each `samples/test_*.py` is a standalone smoke test that exits non-zero on failure.

```bash
pip install -r requirements-dev.txt
python samples/run_all_tests.py                 # run all
python samples/run_all_tests.py -j 4            # run all, four files at a time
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
