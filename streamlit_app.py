"""
streamlit_app.py — Power Flow Analysis Interactive Web App
===========================================================
Entry point: streamlit run streamlit_app.py
"""

import io
import pathlib

import numpy as np
import pandas as pd
import streamlit as st

from powerflow.solver import newton_raphson, gauss_seidel

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Power Flow Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #e8f4fd;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #90caf9;
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        font-weight: 400;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a237e, #283593);
        border: 1px solid #3949ab;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(26,35,126,0.3);
    }
    .metric-card .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #64b5f6;
        margin: 0;
    }
    .metric-card .metric-label {
        font-size: 0.8rem;
        color: #90caf9;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.25rem;
    }

    .converged-badge {
        display: inline-block;
        padding: 0.35rem 1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
    }
    .badge-success {
        background: rgba(76,175,80,0.2);
        color: #81c784;
        border: 1px solid #4caf50;
    }
    .badge-failure {
        background: rgba(244,67,54,0.2);
        color: #e57373;
        border: 1px solid #f44336;
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e0e0e0;
        margin-bottom: 0.75rem;
        border-left: 3px solid #42a5f5;
        padding-left: 0.75rem;
    }

    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }

    .hint-box {
        background: rgba(66,165,245,0.08);
        border: 1px solid rgba(66,165,245,0.3);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.85rem;
        color: #90caf9;
        margin-top: 0.5rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1b2a 0%, #1b2838 100%);
        border-right: 1px solid #1e3050;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <h1>⚡ Power Flow Analysis</h1>
        <p>Newton-Raphson &amp; Gauss-Seidel load-flow solver — per-unit system, 100 MVA base</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — inputs
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ Solver Settings")

    method = st.selectbox(
        "Solver Method",
        ["Newton-Raphson", "Gauss-Seidel"],
        help="Newton-Raphson converges in ~5 iterations. Gauss-Seidel may need hundreds.",
    )

    tol = st.select_slider(
        "Convergence Tolerance (pu)",
        options=[1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8],
        value=1e-6,
        format_func=lambda x: f"{x:.0e}",
    )

    max_iter = st.slider(
        "Max Iterations",
        min_value=10,
        max_value=2000,
        value=50 if method == "Newton-Raphson" else 1000,
        step=10,
    )

    if method == "Gauss-Seidel":
        accel = st.slider(
            "Acceleration Factor",
            min_value=1.0,
            max_value=2.0,
            value=1.6,
            step=0.05,
            help="1.0 = plain Gauss-Seidel. Values 1.4–1.7 speed convergence.",
        )
    else:
        accel = 1.6

    st.markdown("---")
    st.markdown("### 📂 Input Data")

    data_source = st.radio(
        "Data Source",
        ["Use bundled 5-bus example", "Upload my own CSV files"],
    )

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

BUNDLE_DIR = pathlib.Path(__file__).parent / "data"


def load_bundled():
    bus_path  = BUNDLE_DIR / "bus_data.csv"
    line_path = BUNDLE_DIR / "line_data.csv"
    bus_df    = pd.read_csv(bus_path)
    line_df   = pd.read_csv(line_path)
    return bus_df, line_df


def safe_read_csv(uploaded_file, label):
    """Read uploaded CSV, returning (df, error_message)."""
    try:
        df = pd.read_csv(uploaded_file)
        return df, None
    except Exception as e:
        return None, f"Could not parse {label}: {e}"


bus_df   = None
line_df  = None
load_err = None

if data_source == "Use bundled 5-bus example":
    try:
        bus_df, line_df = load_bundled()
    except Exception as e:
        load_err = f"Error loading bundled data: {e}"
else:
    with st.sidebar:
        bus_file  = st.file_uploader("Upload bus_data.csv",  type=["csv"])
        line_file = st.file_uploader("Upload line_data.csv", type=["csv"])

    if bus_file and line_file:
        bus_df,  err1 = safe_read_csv(bus_file,  "bus_data.csv")
        line_df, err2 = safe_read_csv(line_file, "line_data.csv")
        load_err = err1 or err2
    elif bus_file or line_file:
        load_err = "Please upload **both** bus_data.csv and line_data.csv."

# ---------------------------------------------------------------------------
# CSV format reference (collapsible)
# ---------------------------------------------------------------------------

with st.expander("📋 CSV Format Reference", expanded=(data_source != "Use bundled 5-bus example")):
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**bus_data.csv**")
        st.code(
            "BusID,Type,P_MW,Q_MVAR,V_pu,Angle_deg\n"
            "1,slack,0.0,0.0,1.06,0.0\n"
            "2,PV,40.0,0.0,1.045,0.0\n"
            "3,PQ,-25.0,-15.0,1.0,0.0\n"
            "4,PQ,-40.0,-5.0,1.0,0.0\n"
            "5,PQ,-50.0,-10.0,1.0,0.0",
            language="text",
        )
        st.markdown(
            "<div class='hint-box'>"
            "Type: <b>slack</b> (reference bus, exactly 1), <b>PV</b> (generator with fixed |V|), "
            "<b>PQ</b> (load bus).<br>"
            "P/Q: positive = injection (generation), negative = consumption (load).<br>"
            "V_pu / Angle_deg: initial flat-start values; controlled value for slack/PV."
            "</div>",
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown("**line_data.csv**")
        st.code(
            "FromBus,ToBus,R_pu,X_pu,B_pu\n"
            "1,2,0.02,0.06,0.030\n"
            "1,3,0.08,0.24,0.025\n"
            "2,3,0.06,0.18,0.020",
            language="text",
        )
        st.markdown(
            "<div class='hint-box'>"
            "R_pu, X_pu: series resistance and reactance in per-unit.<br>"
            "B_pu: total line-charging susceptance in pu (split evenly at each end).<br>"
            "B_pu is optional; omit the column or set to 0 if unknown."
            "</div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Preview loaded data
# ---------------------------------------------------------------------------

if bus_df is not None and line_df is not None:
    with st.expander("👀 Preview Input Data"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Bus Data**")
            st.dataframe(bus_df, use_container_width=True)
        with c2:
            st.markdown("**Line Data**")
            st.dataframe(line_df, use_container_width=True)

# ---------------------------------------------------------------------------
# Run button
# ---------------------------------------------------------------------------

st.markdown("---")
run_disabled = bus_df is None or line_df is None

if load_err:
    st.error(f"⚠️ {load_err}")

run_btn = st.button(
    "▶ Run Power Flow",
    type="primary",
    disabled=run_disabled,
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# Solver execution & results
# ---------------------------------------------------------------------------

if run_btn:
    if load_err:
        st.error(load_err)
        st.stop()

    # Validate required columns before calling solver
    required_bus  = {"BusID", "Type", "P_MW", "Q_MVAR", "V_pu", "Angle_deg"}
    required_line = {"FromBus", "ToBus", "R_pu", "X_pu"}
    missing_bus   = required_bus  - set(bus_df.columns)
    missing_line  = required_line - set(line_df.columns)

    if missing_bus:
        st.error(f"bus_data.csv is missing required columns: `{missing_bus}`")
        st.stop()
    if missing_line:
        st.error(f"line_data.csv is missing required columns: `{missing_line}`")
        st.stop()

    # Run selected solver
    with st.spinner(f"Running {method}…"):
        try:
            if method == "Newton-Raphson":
                result = newton_raphson(
                    bus_df.copy(), line_df.copy(),
                    tol=tol, max_iter=max_iter,
                )
            else:
                result = gauss_seidel(
                    bus_df.copy(), line_df.copy(),
                    tol=tol, max_iter=max_iter,
                    acceleration=accel,
                )
        except ValueError as e:
            st.error(f"**Input error:** {e}")
            st.stop()
        except np.linalg.LinAlgError as e:
            st.error(f"**Singular Jacobian (network may be islanded or ill-conditioned):** {e}")
            st.stop()
        except Exception as e:
            st.error(f"**Unexpected solver error:** {e}")
            st.stop()

    # ── Convergence badge ──────────────────────────────────────────────────

    conv      = result["converged"]
    badge_cls = "badge-success" if conv else "badge-failure"
    badge_txt = f"✓ Converged in {result['iterations']} iterations" if conv else f"✗ Did not converge ({result['iterations']} iterations)"

    st.markdown(
        f"<div style='margin: 1rem 0;'>"
        f"<span class='converged-badge {badge_cls}'>{badge_txt}</span>"
        f"&nbsp;&nbsp;<span style='color:#9e9e9e; font-size:0.85rem;'>{result['message']}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if not conv:
        st.warning(
            "The solver did not reach the specified tolerance. Results below reflect the "
            "last iteration and may not be accurate. Try increasing Max Iterations, "
            "loosening the tolerance, or checking your network data for islands / "
            "disconnected buses."
        )

    # ── Summary metrics ────────────────────────────────────────────────────

    n_buses = len(result["bus_table"])
    n_lines = len(result["line_table"])
    loss_MW = result["total_loss_MW"]
    loss_MV = result["total_loss_MVAR"]

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in [
        (c1, n_buses,                            "Buses"),
        (c2, n_lines,                            "Lines"),
        (c3, f"{loss_MW:.3f} MW",               "Total Active Loss"),
        (c4, f"{loss_MV:.3f} MVAR",             "Total Reactive Loss"),
    ]:
        col.markdown(
            f"<div class='metric-card'>"
            f"<div class='metric-value'>{val}</div>"
            f"<div class='metric-label'>{label}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Bus voltage table ──────────────────────────────────────────────────

    st.markdown("<div class='section-title'>Bus Voltage Results</div>", unsafe_allow_html=True)

    bus_tbl = result["bus_table"].copy()
    bus_tbl["V_pu"]      = bus_tbl["V_pu"].map("{:.5f}".format)
    bus_tbl["Angle_deg"] = bus_tbl["Angle_deg"].map("{:.4f}°".format)
    bus_tbl["P_MW"]      = bus_tbl["P_MW"].map("{:.3f}".format)
    bus_tbl["Q_MVAR"]    = bus_tbl["Q_MVAR"].map("{:.3f}".format)

    st.dataframe(
        bus_tbl.rename(columns={
            "BusID"     : "Bus",
            "Type"      : "Type",
            "V_pu"      : "|V| (pu)",
            "Angle_deg" : "θ (deg)",
            "P_MW"      : "P (MW)",
            "Q_MVAR"    : "Q (MVAR)",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # ── Line flow / loss table ─────────────────────────────────────────────

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Line Flow & Loss Results</div>", unsafe_allow_html=True)

    line_tbl = result["line_table"].copy()
    for col in ["P_from_MW", "Q_from_MVAR", "P_to_MW", "Q_to_MVAR", "P_loss_MW", "Q_loss_MVAR"]:
        line_tbl[col] = line_tbl[col].map("{:.4f}".format)

    st.dataframe(
        line_tbl.rename(columns={
            "FromBus"    : "From",
            "ToBus"      : "To",
            "P_from_MW"  : "P_from (MW)",
            "Q_from_MVAR": "Q_from (MVAR)",
            "P_to_MW"    : "P_to (MW)",
            "Q_to_MVAR"  : "Q_to (MVAR)",
            "P_loss_MW"  : "P_loss (MW)",
            "Q_loss_MVAR": "Q_loss (MVAR)",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # ── Download results ───────────────────────────────────────────────────

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Export Results</div>", unsafe_allow_html=True)

    dl1, dl2 = st.columns(2)

    def df_to_csv_bytes(df):
        return df.to_csv(index=False).encode("utf-8")

    with dl1:
        st.download_button(
            "⬇ Download Bus Results (CSV)",
            data=df_to_csv_bytes(result["bus_table"]),
            file_name="bus_results.csv",
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "⬇ Download Line Results (CSV)",
            data=df_to_csv_bytes(result["line_table"]),
            file_name="line_results.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown(
    """
    <hr style='margin-top:2rem; border-color:#1e3050;'>
    <p style='text-align:center; color:#546e7a; font-size:0.8rem;'>
        Power Flow Analysis Tool · Newton-Raphson &amp; Gauss-Seidel solvers ·
        Reference: Glover, Sarma &amp; Overbye — <em>Power Systems Analysis and Design</em>, 5th ed.
    </p>
    """,
    unsafe_allow_html=True,
)
