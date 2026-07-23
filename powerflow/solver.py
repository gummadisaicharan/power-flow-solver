"""
powerflow/solver.py — Correct Power System Load Flow Solvers
=============================================================

Implements:
  - build_ybus()       : Build the nodal admittance matrix (Ybus) from line data
  - newton_raphson()   : Full N-R with analytic 4-quadrant Jacobian
  - gauss_seidel()     : Classic Gauss-Seidel voltage iteration

Reference notation follows:
  Glover, Sarma & Overbye, "Power Systems Analysis and Design", 5th ed., Ch. 6-7.
  Bergen & Vittal, "Power Systems Analysis", 2nd ed., Ch. 9.

All values are in per-unit (pu) unless otherwise noted.

Bus DataFrame columns expected
------------------------------
  BusID    : int, 1-based
  Type     : str, one of {'slack', 'PV', 'PQ'}
  P_MW     : float, scheduled net active injection (positive = generation, negative = load)
  Q_MVAR   : float, scheduled net reactive injection (PQ buses; ignored for PV/slack)
  V_pu     : float, voltage magnitude (flat start overrides; controlled value for PV/slack)
  Angle_deg: float, initial angle in degrees (flat start overrides; 0 for slack reference)

Line DataFrame columns expected
-------------------------------
  FromBus  : int, 1-based
  ToBus    : int, 1-based
  R_pu     : float, series resistance in pu
  X_pu     : float, series reactance in pu
  B_pu     : float, total line-charging susceptance in pu (half placed at each end)

Return dict keys
----------------
  converged   : bool
  iterations  : int
  V_mag       : np.ndarray, shape (n,) — voltage magnitudes in pu
  V_ang_deg   : np.ndarray, shape (n,) — voltage angles in degrees
  bus_table   : pd.DataFrame — per-bus summary
  line_table  : pd.DataFrame — per-line P/Q flows and losses
  total_loss_MW  : float
  total_loss_MVAR: float
  message     : str — human-readable convergence status
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Ybus construction
# ---------------------------------------------------------------------------

def build_ybus(line_df: pd.DataFrame, n_buses: int) -> np.ndarray:
    """
    Build the nodal admittance matrix Ybus (complex, n×n) from line data.

    Each transmission line k (from bus i to bus j) contributes:
      - Series admittance : y_k = 1 / (R_k + jX_k)
      - Shunt admittance  : jb_k/2 at each end (line-charging susceptance)

    Ybus[i,i] += y_k + jb_k/2   (both ends)
    Ybus[i,j] -= y_k
    Ybus[j,i] -= y_k

    Parameters
    ----------
    line_df  : DataFrame with columns FromBus, ToBus, R_pu, X_pu, B_pu
    n_buses  : total number of buses (1-based IDs, so matrix is n_buses × n_buses)

    Returns
    -------
    Ybus : complex np.ndarray, shape (n_buses, n_buses)
    """
    Ybus = np.zeros((n_buses, n_buses), dtype=complex)

    for _, row in line_df.iterrows():
        i = int(row["FromBus"]) - 1   # 0-based index
        j = int(row["ToBus"]) - 1
        R = float(row["R_pu"])
        X = float(row["X_pu"])
        B = float(row.get("B_pu", 0.0))

        z_series = complex(R, X)
        if abs(z_series) < 1e-12:
            raise ValueError(
                f"Line {int(row['FromBus'])}-{int(row['ToBus'])} has near-zero impedance; "
                "use an ideal transformer model instead."
            )
        y_series = 1.0 / z_series
        y_shunt  = complex(0.0, B / 2.0)

        # Diagonal elements
        Ybus[i, i] += y_series + y_shunt
        Ybus[j, j] += y_series + y_shunt

        # Off-diagonal elements
        Ybus[i, j] -= y_series
        Ybus[j, i] -= y_series

    return Ybus


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _parse_buses(bus_df: pd.DataFrame):
    """
    Parse and validate bus DataFrame.

    Returns
    -------
    n         : int, number of buses
    bus_types : list of str
    P_sch     : np.ndarray — scheduled P in pu (MW / base_MVA, base_MVA=100)
    Q_sch     : np.ndarray — scheduled Q in pu (MVAR / base_MVA)
    V_ctrl    : np.ndarray — controlled |V| in pu (PV/slack buses)
    V0        : np.ndarray (complex) — initial voltage phasors
    slack_idx : int
    pv_idx    : list[int]
    pq_idx    : list[int]
    """
    base_MVA = 100.0
    required = {"BusID", "Type", "P_MW", "Q_MVAR", "V_pu", "Angle_deg"}
    missing  = required - set(bus_df.columns)
    if missing:
        raise ValueError(f"bus_data is missing columns: {missing}")

    # Sort by BusID so index i == BusID-1
    bus_df = bus_df.sort_values("BusID").reset_index(drop=True)
    n = len(bus_df)

    bus_types = [str(t).strip().lower() for t in bus_df["Type"]]

    slack_buses = [i for i, t in enumerate(bus_types) if t == "slack"]
    if len(slack_buses) == 0:
        raise ValueError("No slack bus found. Exactly one bus must have Type='slack'.")
    if len(slack_buses) > 1:
        raise ValueError("More than one slack bus found; exactly one is required.")
    slack_idx = slack_buses[0]

    pv_idx = [i for i, t in enumerate(bus_types) if t == "pv"]
    pq_idx = [i for i, t in enumerate(bus_types) if t == "pq"]

    P_sch = bus_df["P_MW"].values.astype(float) / base_MVA
    Q_sch = bus_df["Q_MVAR"].values.astype(float) / base_MVA

    V_mag0 = bus_df["V_pu"].values.astype(float)
    V_ang0 = np.radians(bus_df["Angle_deg"].values.astype(float))
    V_ctrl = V_mag0.copy()  # keep controlled magnitudes for PV / slack

    # Flat start for PQ buses (1.0 pu, 0 rad) if angles all zero (initial guess)
    V0 = V_mag0 * np.exp(1j * V_ang0)

    return n, bus_types, P_sch, Q_sch, V_ctrl, V0, slack_idx, pv_idx, pq_idx, bus_df


def _compute_power_injections(V: np.ndarray, Ybus: np.ndarray):
    """
    Compute complex power injections S = V * conj(Ybus @ V).

    Returns P_calc, Q_calc as real np.ndarrays.
    """
    I = Ybus @ V
    S = V * np.conj(I)
    return S.real, S.imag


def _build_line_results(V: np.ndarray, line_df: pd.DataFrame, base_MVA: float = 100.0):
    """
    Compute per-line active/reactive power flows and losses.

    For line i→j:
      I_ij = (V_i - V_j) * y_series  +  V_i * (jb/2)
      S_ij = V_i * conj(I_ij)          (complex power sent from bus i)
      S_ji = V_j * conj(-I_ij + ...)   (complex power received at bus j)
      Loss = S_ij + S_ji
    """
    records = []
    for _, row in line_df.iterrows():
        i  = int(row["FromBus"]) - 1
        j  = int(row["ToBus"])   - 1
        R  = float(row["R_pu"])
        X  = float(row["X_pu"])
        B  = float(row.get("B_pu", 0.0))

        z  = complex(R, X)
        y  = 1.0 / z
        yc = complex(0.0, B / 2.0)   # line-charging admittance at each end

        # Current flowing from i → j through series element
        I_ij = y * (V[i] - V[j]) + yc * V[i]
        I_ji = y * (V[j] - V[i]) + yc * V[j]

        S_ij = V[i] * np.conj(I_ij)   # power sent from bus i
        S_ji = V[j] * np.conj(I_ji)   # power sent from bus j

        S_loss = S_ij + S_ji           # complex line loss

        records.append({
            "FromBus"    : int(row["FromBus"]),
            "ToBus"      : int(row["ToBus"]),
            "P_from_MW"  : S_ij.real * base_MVA,
            "Q_from_MVAR": S_ij.imag * base_MVA,
            "P_to_MW"    : -S_ji.real * base_MVA,
            "Q_to_MVAR"  : -S_ji.imag * base_MVA,
            "P_loss_MW"  : S_loss.real * base_MVA,
            "Q_loss_MVAR": S_loss.imag * base_MVA,
        })

    return pd.DataFrame(records)


def _build_bus_table(V: np.ndarray, P_calc: np.ndarray, Q_calc: np.ndarray,
                     bus_df: pd.DataFrame, base_MVA: float = 100.0):
    df = bus_df[["BusID", "Type"]].copy()
    df["V_pu"]      = np.abs(V)
    df["Angle_deg"] = np.degrees(np.angle(V))
    df["P_MW"]      = P_calc * base_MVA
    df["Q_MVAR"]    = Q_calc * base_MVA
    return df


def _pack_result(converged, iterations, V, Ybus, bus_df, line_df, message, base_MVA=100.0):
    """Package all results into a uniform dict."""
    P_calc, Q_calc = _compute_power_injections(V, Ybus)
    line_table = _build_line_results(V, line_df, base_MVA)
    bus_table  = _build_bus_table(V, P_calc, Q_calc, bus_df, base_MVA)

    total_loss_MW   = line_table["P_loss_MW"].sum()
    total_loss_MVAR = line_table["Q_loss_MVAR"].sum()

    return {
        "converged"     : converged,
        "iterations"    : iterations,
        "V_mag"         : np.abs(V),
        "V_ang_deg"     : np.degrees(np.angle(V)),
        "bus_table"     : bus_table,
        "line_table"    : line_table,
        "total_loss_MW" : total_loss_MW,
        "total_loss_MVAR": total_loss_MVAR,
        "message"       : message,
    }


# ---------------------------------------------------------------------------
# Newton-Raphson solver
# ---------------------------------------------------------------------------

def _build_jacobian(V: np.ndarray, Ybus: np.ndarray,
                    pv_idx: list, pq_idx: list, slack_idx: int, n: int):
    """
    Build the full Newton-Raphson power-flow Jacobian.

    State vector x = [theta_PV, theta_PQ | |V|_PQ]   (slack excluded)

    Mismatch vector f = [Delta_P_PV, Delta_P_PQ | Delta_Q_PQ]

    J = | J1  J2 |   where:
        | J3  J4 |

    J1[m,k] = dP_m/dtheta_k
    J2[m,k] = dP_m/d|V_k|  (only PQ voltage magnitudes)
    J3[m,k] = dQ_m/dtheta_k (only PQ buses)
    J4[m,k] = dQ_m/d|V_k|  (only PQ buses)

    Analytic expressions (polar form, Glover-Sarma eq. 11.24-11.27):

    Off-diagonal (m ≠ k):
      dP_m/dtheta_k  =  |V_m| |V_k| (G_mk sin(θ_mk) - B_mk cos(θ_mk))
      dP_m/d|V_k|    =  |V_m| (G_mk cos(θ_mk) + B_mk sin(θ_mk))
      dQ_m/dtheta_k  = -|V_m| |V_k| (G_mk cos(θ_mk) + B_mk sin(θ_mk))
      dQ_m/d|V_k|    =  |V_m| (G_mk sin(θ_mk) - B_mk cos(θ_mk))

    Diagonal (m == k):
      dP_m/dtheta_m  = -Q_m - B_mm |V_m|^2
      dP_m/d|V_m|    = ( P_m + G_mm |V_m|^2) / |V_m|
      dQ_m/dtheta_m  =  P_m - G_mm |V_m|^2
      dQ_m/d|V_m|    = ( Q_m - B_mm |V_m|^2) / |V_m|
    """
    G = Ybus.real
    B = Ybus.imag

    Vmag  = np.abs(V)
    theta = np.angle(V)

    # Pre-compute P, Q injections
    P_calc = (V * np.conj(Ybus @ V)).real
    Q_calc = (V * np.conj(Ybus @ V)).imag

    # Indices that appear in the Jacobian rows/cols
    pv_pq = pv_idx + pq_idx         # rows for ΔP (both PV and PQ)
    pq    = pq_idx                  # rows for ΔQ (PQ only)

    n_pv_pq = len(pv_pq)
    n_pq    = len(pq)
    dim     = n_pv_pq + n_pq        # total size of J

    J = np.zeros((dim, dim))

    for row_k, m in enumerate(pv_pq):
        for col_k, k in enumerate(pv_pq):
            # J1 (upper-left): dP_m / dtheta_k
            if m == k:
                J[row_k, col_k] = -Q_calc[m] - B[m, m] * Vmag[m] ** 2
            else:
                th_mk = theta[m] - theta[k]
                J[row_k, col_k] = Vmag[m] * Vmag[k] * (
                    G[m, k] * np.sin(th_mk) - B[m, k] * np.cos(th_mk)
                )

        for col_k, k in enumerate(pq):
            # J2 (upper-right): dP_m / d|V_k|
            if m == k:
                J[row_k, n_pv_pq + col_k] = (P_calc[m] + G[m, m] * Vmag[m] ** 2) / Vmag[m]
            else:
                th_mk = theta[m] - theta[k]
                J[row_k, n_pv_pq + col_k] = Vmag[m] * (
                    G[m, k] * np.cos(th_mk) + B[m, k] * np.sin(th_mk)
                )

    for row_k, m in enumerate(pq):
        for col_k, k in enumerate(pv_pq):
            # J3 (lower-left): dQ_m / dtheta_k
            if m == k:
                J[n_pv_pq + row_k, col_k] = P_calc[m] - G[m, m] * Vmag[m] ** 2
            else:
                th_mk = theta[m] - theta[k]
                J[n_pv_pq + row_k, col_k] = -Vmag[m] * Vmag[k] * (
                    G[m, k] * np.cos(th_mk) + B[m, k] * np.sin(th_mk)
                )

        for col_k, k in enumerate(pq):
            # J4 (lower-right): dQ_m / d|V_k|
            if m == k:
                J[n_pv_pq + row_k, n_pv_pq + col_k] = (Q_calc[m] - B[m, m] * Vmag[m] ** 2) / Vmag[m]
            else:
                th_mk = theta[m] - theta[k]
                J[n_pv_pq + row_k, n_pv_pq + col_k] = Vmag[m] * (
                    G[m, k] * np.sin(th_mk) - B[m, k] * np.cos(th_mk)
                )

    return J


def newton_raphson(
    bus_df: pd.DataFrame,
    line_df: pd.DataFrame,
    tol: float = 1e-6,
    max_iter: int = 50,
    base_MVA: float = 100.0,
) -> dict:
    """
    Newton-Raphson power flow solver.

    Parameters
    ----------
    bus_df   : bus data DataFrame (see module docstring for column spec)
    line_df  : line data DataFrame
    tol      : convergence tolerance on |ΔP|, |ΔQ| (pu)
    max_iter : maximum number of N-R iterations
    base_MVA : system MVA base (default 100 MVA)

    Returns
    -------
    dict — see module docstring for keys
    """
    n, bus_types, P_sch, Q_sch, V_ctrl, V0, slack_idx, pv_idx, pq_idx, bus_df = (
        _parse_buses(bus_df)
    )

    required_line = {"FromBus", "ToBus", "R_pu", "X_pu"}
    missing_line  = required_line - set(line_df.columns)
    if missing_line:
        raise ValueError(f"line_data is missing columns: {missing_line}")

    # Scale scheduled injections to pu
    P_sch_pu = P_sch
    Q_sch_pu = Q_sch

    Ybus = build_ybus(line_df, n)
    V    = V0.copy()

    pv_pq = pv_idx + pq_idx

    converged  = False
    iterations = 0

    for iteration in range(1, max_iter + 1):
        P_calc, Q_calc = _compute_power_injections(V, Ybus)

        # Mismatch vector: [ΔP for PV+PQ | ΔQ for PQ]
        dP = P_sch_pu[pv_pq] - P_calc[pv_pq]
        dQ = Q_sch_pu[pq_idx] - Q_calc[pq_idx]
        mismatch = np.concatenate([dP, dQ])

        if np.max(np.abs(mismatch)) < tol:
            converged  = True
            iterations = iteration - 1   # converged before update
            break

        # Build and solve Jacobian system J * dx = mismatch
        J = _build_jacobian(V, Ybus, pv_idx, pq_idx, slack_idx, n)

        try:
            dx = np.linalg.solve(J, mismatch)
        except np.linalg.LinAlgError as exc:
            return {
                "converged" : False,
                "iterations": iteration,
                "message"   : f"Singular Jacobian at iteration {iteration}: {exc}",
                "V_mag"     : np.abs(V),
                "V_ang_deg" : np.degrees(np.angle(V)),
                "bus_table" : None,
                "line_table": None,
                "total_loss_MW" : None,
                "total_loss_MVAR": None,
            }

        n_pv_pq = len(pv_pq)
        dtheta  = dx[:n_pv_pq]           # angle corrections
        dVmag   = dx[n_pv_pq:]           # |V| corrections (PQ only)

        # Apply corrections
        Vmag  = np.abs(V)
        theta = np.angle(V)

        for k, bus_i in enumerate(pv_pq):
            theta[bus_i] += dtheta[k]

        for k, bus_i in enumerate(pq_idx):
            Vmag[bus_i] += dVmag[k]

        # Enforce PV bus voltage magnitudes (regulated buses)
        for bus_i in pv_idx:
            Vmag[bus_i] = V_ctrl[bus_i]

        V = Vmag * np.exp(1j * theta)

        iterations = iteration

    if not converged:
        message = (
            f"Did not converge in {max_iter} iterations. "
            f"Max mismatch = {np.max(np.abs(mismatch)):.6f} pu."
        )
    else:
        message = f"Converged in {iterations} iterations (tol={tol})."

    return _pack_result(converged, iterations, V, Ybus, bus_df, line_df, message, base_MVA)


# ---------------------------------------------------------------------------
# Gauss-Seidel solver
# ---------------------------------------------------------------------------

def gauss_seidel(
    bus_df: pd.DataFrame,
    line_df: pd.DataFrame,
    tol: float = 1e-6,
    max_iter: int = 1000,
    base_MVA: float = 100.0,
    acceleration: float = 1.6,
) -> dict:
    """
    Gauss-Seidel power flow solver.

    Parameters
    ----------
    bus_df       : bus data DataFrame
    line_df      : line data DataFrame
    tol          : convergence tolerance on max |ΔV| between iterations (pu)
    max_iter     : maximum iterations (GS needs many more than N-R)
    base_MVA     : system MVA base
    acceleration : acceleration factor (1.0 = plain GS; 1.4–1.7 typical)

    Returns
    -------
    dict — see module docstring for keys
    """
    n, bus_types, P_sch, Q_sch, V_ctrl, V0, slack_idx, pv_idx, pq_idx, bus_df = (
        _parse_buses(bus_df)
    )

    required_line = {"FromBus", "ToBus", "R_pu", "X_pu"}
    missing_line  = required_line - set(line_df.columns)
    if missing_line:
        raise ValueError(f"line_data is missing columns: {missing_line}")

    Ybus = build_ybus(line_df, n)
    V    = V0.copy()

    P_sch_pu = P_sch
    Q_sch_pu = Q_sch

    converged  = False
    iterations = 0

    for iteration in range(1, max_iter + 1):
        V_prev = V.copy()

        for i in range(n):
            if i == slack_idx:
                continue   # slack bus: V fixed by definition

            # Compute scheduled complex power injection for bus i
            P_i = P_sch_pu[i]
            Q_i = Q_sch_pu[i]

            # For PQ buses: both P and Q are scheduled
            # For PV buses: P is scheduled; Q is computed from voltage constraint

            if i in pv_idx:
                # Estimate Q from current voltage to match |V| = V_ctrl[i]
                I_conj = np.conj(Ybus[i, :] @ V)
                Q_i    = -np.imag(V[i] * I_conj)   # reactive injection that satisfies KCL

            # GS update formula:
            # V_i = (1/Y_ii) * ( (P_i - jQ_i)/conj(V_i) - sum_{j≠i} Y_ij * V_j )
            S_i   = complex(P_i, Q_i)
            sum_j = np.dot(Ybus[i, :], V) - Ybus[i, i] * V[i]

            V_new = (np.conj(S_i) / np.conj(V[i]) - sum_j) / Ybus[i, i]

            # Acceleration
            V_new = V[i] + acceleration * (V_new - V[i])

            # Enforce |V| for PV buses
            if i in pv_idx:
                V_new = V_ctrl[i] * np.exp(1j * np.angle(V_new))

            V[i] = V_new

        max_dV = np.max(np.abs(V - V_prev))
        iterations = iteration

        if max_dV < tol:
            converged = True
            break

    if not converged:
        P_calc, Q_calc = _compute_power_injections(V, Ybus)
        pv_pq   = pv_idx + pq_idx
        dP      = P_sch_pu[pv_pq] - P_calc[pv_pq]
        dQ      = Q_sch_pu[pq_idx] - Q_calc[pq_idx]
        mismatch = np.max(np.abs(np.concatenate([dP, dQ])))
        message = (
            f"Did not converge in {max_iter} iterations. "
            f"Max power mismatch = {mismatch:.6f} pu."
        )
    else:
        message = f"Converged in {iterations} iterations (tol={tol})."

    return _pack_result(converged, iterations, V, Ybus, bus_df, line_df, message, base_MVA)
