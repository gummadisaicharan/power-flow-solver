# Power Flow Analysis Tool

A Python power-system load-flow analysis tool implementing **Newton-Raphson** and
**Gauss-Seidel** methods with a full analytic Jacobian and correct Ybus construction.
Ships with an interactive **Streamlit** web interface and a validated numerical test suite.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the web app

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501 in your browser.

### 3. Run the test suite

```bash
python test_solver.py
```

All tests should print `ALL TESTS PASSED ✓`.

---

## Project Structure

```
Power_Flow_Analysis/
├── streamlit_app.py        # Streamlit UI (entry point)
├── requirements.txt        # Pinned Python dependencies
├── test_solver.py          # Numerical validation suite
│
├── powerflow/              # Solver package
│   ├── __init__.py
│   └── solver.py           # Newton-Raphson + Gauss-Seidel + Ybus builder
│
├── data/                   # Bundled 5-bus example dataset
│   ├── bus_data.csv
│   └── line_data.csv
│
├── archived/               # Preserved originals (misnamed files from prior repo)
│   └── bus_data_original.pdf
│
└── Ruas-assignment-1-pdf-report.pdf
```

---

## CSV File Formats

### bus_data.csv

| Column | Type | Description |
|--------|------|-------------|
| BusID | int | Bus identifier (1-based) |
| Type | str | `slack` (exactly 1), `PV` (generator), or `PQ` (load) |
| P_MW | float | Scheduled net active power injection (MW). Positive = generation, negative = load |
| Q_MVAR | float | Scheduled net reactive power injection (MVAR). Used for PQ buses; ignored for PV/slack |
| V_pu | float | Voltage magnitude in pu. Controlled value for slack/PV; flat-start initial guess for PQ |
| Angle_deg | float | Voltage angle in degrees (flat-start; reference = 0° for slack) |

**Example:**
```csv
BusID,Type,P_MW,Q_MVAR,V_pu,Angle_deg
1,slack,0.0,0.0,1.06,0.0
2,PV,40.0,0.0,1.045,0.0
3,PQ,-25.0,-15.0,1.0,0.0
```

### line_data.csv

| Column | Type | Description |
|--------|------|-------------|
| FromBus | int | Sending-end bus ID (1-based) |
| ToBus | int | Receiving-end bus ID (1-based) |
| R_pu | float | Series resistance in per-unit |
| X_pu | float | Series reactance in per-unit |
| B_pu | float | Total line-charging susceptance in pu (split evenly at each end). Optional — defaults to 0 |

**Example:**
```csv
FromBus,ToBus,R_pu,X_pu,B_pu
1,2,0.02,0.06,0.030
1,3,0.08,0.24,0.025
2,3,0.06,0.18,0.020
```

All values are on a **100 MVA base**. Use the same voltage base (kV) consistently
across your network.

---

## Solver Details

### Newton-Raphson

- Builds full Ybus from line impedances and line-charging susceptances
- Assembles the correct 4-quadrant analytic Jacobian:
  - `J1 = dP/dθ`, `J2 = dP/d|V|`, `J3 = dQ/dθ`, `J4 = dQ/d|V|`
- Updates **PV + PQ** bus angles and **PQ** bus voltage magnitudes
- Enforces slack bus reference (θ₁ = 0, |V₁| = specified)
- Enforces PV bus voltage magnitude (|Vᵢ| = specified) after each iteration
- Typically converges in 3–6 iterations

### Gauss-Seidel

- Classic sequential voltage-update method
- Supports acceleration factor (1.4–1.7 recommended)
- Slower than N-R; may need 100–500 iterations

### Outputs (both methods)

- Bus voltage magnitudes and angles
- Per-line active/reactive power flows (from-end and to-end)
- Per-line active/reactive losses
- Total system active and reactive loss
- Iteration count and convergence status

---

## Deploying to Streamlit Community Cloud

1. Push this repository to a **public** GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
3. Click **New app**
4. Select your repository, branch (`main`), and set **Main file path** to `streamlit_app.py`
5. Click **Deploy!**

Streamlit Cloud will automatically install `requirements.txt` and serve the app.

---

## Reference

Glover, J. D., Sarma, M. S., & Overbye, T. J. (2012).  
*Power Systems Analysis and Design*, 5th Edition. Cengage Learning.  
(5-bus example in Ch. 6–7 is the reference case used in `test_solver.py`.)
