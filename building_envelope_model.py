"""
BUILDING-ENVELOPE INSULATION STUDY
Reproducible Python implementation of the methodology and results reported in
"Steady and Transient Heat Transfer in Building Walls: A Comparative Study of
Six Materials and Composite Insulation Systems" (Shaggar Institute of Technology).

Run:
    pip install numpy scipy pandas matplotlib
    python building_envelope_model.py

Optional NASA POWER input (hourly 2-m air temperature for 2023 at
9.03 N, 38.74 E). Two file layouts are accepted, auto-detected:

  1. POWER Point Hourly export (local solar time, LST):
       POWER_Point_Hourly_20230101_20231231_009d03N_038d74E_LST.csv
     Header block, then columns YEAR | MO | DY | HR | T2M. No time shift is
     applied because the stamps are already local solar time.
  2. Generic two-column file with columns "timestamp" (UTC) and "T2M";
     UTC stamps are shifted by +3 h to local time.

The script forms the 24-hour annual-mean diurnal cycle, fits its first
harmonic by least squares, reports the fit statistics, and compares them with
the values used in the report (mean 16.07 C, amplitude 5.98 K, peak 13.7 h
local, RMS error 1.2 K). If no CSV is present it falls back to the rounded
forcing stated in the report (16 C mean, 6 K amplitude, peak 13.7 h); it does
not fabricate observations.

IMPORTANT INTERPRETATION NOTES
- HCB and Chika properties are effective estimates, not measurements; they are
  kept exactly as stated in the report, and Section VII.7 of the report (and
  conductivity_sensitivity() here) quantifies their influence.
- The step-response time t95 (midpoint deviation falling to 5 % of its initial
  value) and the phase lag of a periodic temperature wave are different
  quantities and are never interchanged in the outputs.
- The fixed-indoor and insulated-indoor periodic cases are separate
  idealizations with different mean-temperature solutions; their outputs are
  reported in separate tables and must not be combined.
"""

from pathlib import Path
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq

OUT = Path("building_envelope_outputs")
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. INPUTS: values transcribed from Table 1 and the methodology
# ---------------------------------------------------------------------------

L0 = 0.20                 # wall thickness [m]
TI = 25.0                 # indoor prescribed surface temperature [deg C]
TO_OLD = 5.0              # initial outdoor wall-surface temperature [deg C]
TO_NEW = 15.0             # final outdoor wall-surface temperature [deg C]
DTO_STEP = TO_NEW - TO_OLD
N_MODES = 200
SECONDS_PER_HOUR = 3600.0
DAY = 24.0 * 3600.0
OMEGA = 2.0 * np.pi / DAY

# Forcing used in the report (rounded from the NASA POWER fit).
REPORT_FORCING = {"mean": 16.0, "amplitude": 6.0, "peak_h": 13.7}
REPORT_FIT = {"mean": 16.07, "amplitude": 5.98, "peak_h": 13.70, "rmse": 1.2}

materials = pd.DataFrame([
    ["Dense Concrete", 1.400, 2300.0, 880.0, "Literature reference (verified)"],
    ["Burnt-Clay Brick", 0.980, 1920.0, 800.0, "Adopted benchmark"],
    ["HCB (estimated)", 0.650, 1250.0, 840.0, "Assumed effective masonry"],
    ["Chika + Timber (estimated)", 0.450, 1352.0, 1108.0, "Derived effective composite"],
    ["Structural Timber", 0.140, 550.0, 1600.0, "Assumed benchmark; across-grain scalar"],
    ["EPS", 0.035, 25.0, 1400.0, "Assumed benchmark (molded-bead board)"],
], columns=["material", "k_W_mK", "rho_kg_m3", "cp_J_kgK", "data_status"])

materials["Cv_J_m3K"] = materials.rho_kg_m3 * materials.cp_J_kgK
materials["Cv_MJ_m3K"] = materials.Cv_J_m3K / 1e6
materials["alpha_m2_s"] = materials.k_W_mK / materials.Cv_J_m3K
materials["effusivity"] = np.sqrt(materials.k_W_mK * materials.Cv_J_m3K)

# ---------------------------------------------------------------------------
# 2. CORE ANALYTICAL FUNCTIONS
# ---------------------------------------------------------------------------

def steady_slab(k, L=L0, Tin=TI, Tout=TO_NEW):
    """Steady conductive resistance and positive indoor-to-outdoor heat flux."""
    R = L / k
    q = (Tin - Tout) / R
    return R, q

def modal_times(alpha, L=L0):
    """Dirichlet dominant modal time constant and 95 % midpoint time."""
    tau = L**2 / (np.pi**2 * alpha)
    t95 = np.log(80.0 / np.pi) * tau
    return tau, t95

def steady_profile(x, Tin, Tout, L=L0):
    return Tin + (Tout - Tin) * np.asarray(x) / L

def fourier_temperature(x, t, alpha, k, N=N_MODES, L=L0,
                        Tin=TI, Tout_old=TO_OLD, Tout_new=TO_NEW):
    """
    Exact Fourier-series temperature after a step in the prescribed OUTDOOR
    WALL-SURFACE temperature. Valid for t > 0; t <= 0 returns the old profile.
    """
    x = np.asarray(x, dtype=float)
    if t <= 0:
        return steady_profile(x, Tin, Tout_old, L)
    n = np.arange(1, N + 1, dtype=float)
    B = 2.0 * (Tout_new - Tout_old) * (-1.0)**n / (n * np.pi)
    modes = np.sin(np.pi * np.outer(x.ravel(), n) / L)
    decay = np.exp(-alpha * (n * np.pi / L)**2 * t)
    u = (modes @ (B * decay)).reshape(x.shape)
    return steady_profile(x, Tin, Tout_new, L) + u

def fourier_indoor_flux(t, alpha, k, N=N_MODES, L=L0,
                        Tin=TI, Tout_old=TO_OLD, Tout_new=TO_NEW):
    """Indoor-face conductive flux, positive from indoors into the wall."""
    q_new = k * (Tin - Tout_new) / L
    if t <= 0:
        return k * (Tin - Tout_old) / L
    n = np.arange(1, N + 1, dtype=float)
    s = np.sum((-1.0)**n * np.exp(-alpha * (n*np.pi/L)**2 * t))
    return q_new - (2.0 * k * (Tout_new - Tout_old) / L) * s

def midpoint_completion(t, alpha, L=L0):
    """Percentage completion relative to the initial midpoint deviation."""
    if t <= 0:
        return 0.0
    n = np.arange(1, N_MODES + 1, dtype=float)
    B = 2.0 * DTO_STEP * (-1.0)**n / (n * np.pi)
    u_mid = np.sum(B * np.sin(n*np.pi/2.0) *
                   np.exp(-alpha*(n*np.pi/L)**2*t))
    initial_magnitude = DTO_STEP / 2.0
    return 100.0 * (1.0 - abs(u_mid) / initial_magnitude)

def semi_infinite_step_temperature(x, t, alpha, Tin, Tout_old, Tout_new, L=L0):
    """
    Semi-infinite approximation near the outdoor face, with the old steady
    profile at the same depth used as the far-field temperature.
    x is measured from the indoor face; the inward distance is d = L - x.
    """
    from scipy.special import erfc
    d = L - x
    old_local = steady_profile(x, Tin, Tout_old, L)
    if t <= 0:
        return old_local
    return old_local + (Tout_new - Tout_old) * erfc(d / (2*np.sqrt(alpha*t)))

# ---------------------------------------------------------------------------
# 3. MATERIAL COMPARISON, THICKNESS SCALING, COMPOSITE WALLS
# ---------------------------------------------------------------------------

def make_material_table():
    df = materials.copy()
    df["R_m2K_W"] = L0 / df.k_W_mK
    df["q_old_W_m2"] = df.k_W_mK * (TI - TO_OLD) / L0
    df["q_new_W_m2"] = df.k_W_mK * (TI - TO_NEW) / L0
    times = df.alpha_m2_s.apply(lambda a: modal_times(a, L0))
    df["tau1_h"] = [v[0] / SECONDS_PER_HOUR for v in times]
    df["t95_h"] = [v[1] / SECONDS_PER_HOUR for v in times]
    df["steady_rank"] = df.q_new_W_m2.rank(method="min").astype(int)
    df["response_time_rank"] = df.t95_h.rank(ascending=False, method="min").astype(int)
    return df

def thickness_table(k, alpha):
    rows = []
    for L in [0.10, 0.15, 0.20, 0.25, 0.30]:
        R = L / k
        q_old = k * (TI - TO_OLD) / L
        q_new = k * (TI - TO_NEW) / L
        tau, t95 = modal_times(alpha, L)
        rows.append([L, L/L0, R, q_old, q_new,
                     tau/SECONDS_PER_HOUR, t95/SECONDS_PER_HOUR])
    return pd.DataFrame(rows, columns=[
        "L_m", "L_over_L0", "R_m2K_W", "q_old_W_m2", "q_new_W_m2",
        "tau1_h", "t95_h"
    ])

def composite_wall_table():
    """Two-layer masonry + EPS walls. Total resistance and flux are
    independent of layer order; the interface temperature is not."""
    rows = []
    eps_L = 0.05
    for name, km in [("Brick + EPS", 0.98),
                     ("HCB + EPS (estimated)", 0.65)]:
        Rm = 0.20/km
        Re = eps_L/0.035
        Rtot = Rm + Re
        q = (TI - TO_NEW)/Rtot
        tint_eps_outside = TI - q*Rm      # masonry first from the indoor side
        tint_eps_inside = TI - q*Re       # EPS first from the indoor side
        rows.append([name, Rtot, q, tint_eps_outside, tint_eps_inside])
    return pd.DataFrame(rows, columns=[
        "assembly", "R_total_m2K_W", "q_W_m2",
        "interface_EPS_outside_C", "interface_EPS_inside_C"
    ])

# ---------------------------------------------------------------------------
# 4. FOURIER TRUNCATION AUDIT
# ---------------------------------------------------------------------------

def fourier_audit(alpha, k):
    rows = []
    for N in [1, 3, 5, 10, 20, 50, 200]:
        mid = fourier_temperature(0.10, 3600.0, alpha, k, N=N).item()
        near = fourier_temperature(0.18, 180.0, alpha, k, N=N).item()
        rows.append([N, mid, near])
    df = pd.DataFrame(rows, columns=["N_modes", "T_mid_C", "T_near_C"])
    ref_mid, ref_near = df.iloc[-1][["T_mid_C", "T_near_C"]]
    df["mid_abs_error_K"] = abs(df.T_mid_C - ref_mid)
    df["near_abs_error_K"] = abs(df.T_near_C - ref_near)
    return df

# ---------------------------------------------------------------------------
# 5. ROBIN OUTDOOR CONVECTION EXTENSION
# ---------------------------------------------------------------------------

def robin_root(Bi, n=1):
    """Root in ((2n-1)pi/2, n*pi) of tan(xi) = -xi/Bi."""
    lo = (2*n - 1) * np.pi/2 + 1e-10
    hi = n*np.pi - 1e-10
    return brentq(lambda z: np.tan(z) + z/Bi, lo, hi, xtol=1e-13)

def robin_results(k=0.98, rho=1920, cp=800, L=L0,
                  Tin=TI, Tair_old=TO_OLD, Tair_new=TO_NEW):
    alpha = k/(rho*cp)
    rows = []
    for h in [5.0, 10.0, 25.0, 50.0]:
        Bi = h*L/k
        xi = robin_root(Bi, 1)
        Rwall = L/k
        Rfilm = 1.0/h
        q = (Tin - Tair_new)/(Rwall + Rfilm)
        Tsurf = Tair_new + q/h
        tau = L**2/(alpha*robin_root(Bi, 1)**2)
        rows.append([h, Bi, xi, tau/SECONDS_PER_HOUR, q, Tsurf])
    tauD = L**2/(np.pi**2*alpha)
    rows.append([np.inf, np.inf, np.pi, tauD/SECONDS_PER_HOUR,
                 k*(Tin-Tair_new)/L, Tair_new])
    return pd.DataFrame(rows, columns=[
        "h_W_m2K", "Bi", "xi1_rad", "tau1_Robin_h",
        "steady_flux_W_m2", "outdoor_surface_C"
    ])

# ---------------------------------------------------------------------------
# 6. PERIODIC 24-HOUR FORCING
# ---------------------------------------------------------------------------

NASA_PATTERNS = ("POWER_Point_Hourly", "nasa_power_addis")

def load_or_use_report_weather(csv_path=None):
    """
    Load hourly 2-m air temperature and fit the annual-mean diurnal cycle.
    Returns (mean_C, amplitude_K, peak_h_local, stats_or_None).

    Layout 1 (POWER Point Hourly, LST): header block, then YEAR|MO|DY|HR|T2M.
    Layout 2 (generic): columns timestamp (UTC) and T2M; shifted +3 h.
    Without a file, the rounded forcing stated in the report is returned.
    """
    candidates = ([csv_path] if csv_path else
                  [p for p in Path(".").glob("*.csv")
                   if any(k in p.name for k in NASA_PATTERNS)])
    if not candidates:
        print("NASA CSV not found: using the rounded forcing stated in the "
              "report (mean=16 C, amplitude=6 K, peak=13.7 h local).")
        return (REPORT_FORCING["mean"], REPORT_FORCING["amplitude"],
                REPORT_FORCING["peak_h"], None)

    path = Path(candidates[0])
    lines = path.read_text(errors="replace").splitlines()
    start = next((i for i, l in enumerate(lines)
                  if l.strip().startswith("YEAR") or l.strip().lower().startswith("timestamp")), None)
    if start is None:
        raise ValueError("No header row (YEAR... or timestamp...) found in " + str(path))
    sep = "|" if "|" in lines[start] else ","
    raw = pd.read_csv(path, skiprows=start, sep=sep, skipinitialspace=True)
    raw.columns = [c.strip() for c in raw.columns]
    if {"YEAR", "MO", "DY", "HR", "T2M"}.issubset(raw.columns):
        stamps = pd.to_datetime(dict(year=raw.YEAR, month=raw.MO,
                                     day=raw.DY, hour=raw.HR))
        note = "POWER Point Hourly LST stamps used as local solar time (no shift)."
    elif {"timestamp", "T2M"}.issubset(raw.columns):
        stamps = pd.to_datetime(raw.timestamp, utc=True) + pd.Timedelta(hours=3)
        note = "UTC timestamps shifted by +3 h to local time."
    else:
        raise ValueError("Unrecognized NASA POWER CSV layout; expected "
                         "YEAR/MO/DY/HR/T2M or timestamp/T2M columns.")

    data = pd.DataFrame({"time": stamps,
                         "T2M": pd.to_numeric(raw.T2M, errors="coerce")})
    data = data.dropna()
    data = data[data.T2M > -900.0]          # drop the -999 missing-value code
    hourly = data.groupby(data.time.dt.hour).T2M.mean().reindex(range(24))
    if hourly.isna().any():
        raise ValueError("The NASA data must provide valid values for all 24 hours.")

    h = np.arange(24, dtype=float)
    w = 2*np.pi/24
    X = np.column_stack([np.ones(24), np.cos(w*h), np.sin(w*h)])
    C, a, b = np.linalg.lstsq(X, hourly.values, rcond=None)[0]
    amp = np.hypot(a, b)
    peak = (np.arctan2(b, a) / w) % 24.0
    fitted = C + a*np.cos(w*h) + b*np.sin(w*h)
    rmse = np.sqrt(np.mean((hourly.values - fitted)**2))
    print(f"NASA-derived fit: mean={C:.3f} C, amplitude={amp:.3f} K, "
          f"peak={peak:.2f} h local, RMSE={rmse:.3f} K. {note}")
    stats = {"annual_mean_diurnal_cycle": hourly, "fit": fitted, "rmse_K": rmse,
             "n_records": int(len(data))}
    return float(C), float(amp), float(peak), stats

def periodic_transfer(alpha, L=L0, omega=OMEGA):
    """Flux and insulated-face temperature complex transfer functions."""
    gamma = (1.0 + 1.0j) * np.sqrt(omega/(2.0*alpha))
    z = gamma*L
    Hq = z/np.sinh(z)
    HT = 1.0/np.cosh(z)
    fq, fT = abs(Hq), abs(HT)
    lag_q = (-np.angle(Hq)/omega)/3600.0
    lag_T = (-np.angle(HT)/omega)/3600.0
    if lag_q < 0: lag_q += 24.0
    if lag_T < 0: lag_T += 24.0
    delta = np.sqrt(2.0*alpha/omega)
    return delta, z, Hq, HT, fq, lag_q, fT, lag_T

def clock_format(hours):
    """Decimal hours since midnight -> HH:MM local clock string."""
    total_min = int(round(hours*60)) % (24*60)
    return f"{total_min//60:02d}:{total_min%60:02d}"

def periodic_tables(Tmean=16.0, Tamp=6.0, peak_h=13.7):
    """
    Fixed-indoor case: mean flux, decrement, swing and phase lag (Table 9A).
    Insulated-indoor case: surface-temperature decrement, amplitude, lag and
    peak clock time, all referred to the uniform mean Tmean (Table 9B).
    """
    flux_rows, temp_rows = [], []
    for _, m in materials.iterrows():
        k, alpha, name = m.k_W_mK, m.alpha_m2_s, m.material
        delta, z, Hq, HT, fq, lagq, fT, lagT = periodic_transfer(alpha)
        mean_q = k*(TI-Tmean)/L0
        amp_q = (k*Tamp/L0)*fq
        amp_T = Tamp*fT
        peak_time = (peak_h + lagT) % 24.0
        flux_rows.append([name, delta*100, abs(z), mean_q, fq, amp_q, lagq])
        temp_rows.append([name, fT, amp_T, lagT, peak_time, clock_format(peak_time)])
    flux = pd.DataFrame(flux_rows, columns=[
        "material", "penetration_depth_cm", "z", "mean_flux_W_m2",
        "flux_decrement_fq", "flux_amplitude_W_m2", "flux_lag_h"
    ])
    temp = pd.DataFrame(temp_rows, columns=[
        "material", "temperature_decrement_fT", "temperature_amplitude_K",
        "temperature_lag_h", "peak_time_h", "peak_clock_local"
    ])
    return flux, temp

def plot_periodic_waves(Tmean, Tamp, peak_h):
    hours = np.linspace(0, 24, 481)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for _, m in materials.iterrows():
        _, _, _, _, _, _, fT, lagT = periodic_transfer(m.alpha_m2_s)
        peak = (peak_h + lagT) % 24
        T = Tmean + Tamp*fT*np.cos(2*np.pi*(hours-peak)/24)
        ax.plot(hours, T, label=m.material)
    ax.set(xlabel="Local time after midnight [h]",
           ylabel="Indoor-surface temperature [\u00b0C]",
           title="Insulated-interior idealization: 24-hour surface-temperature waves")
    ax.grid(True, alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/"figure_periodic_indoor_surface.png", dpi=200)
    plt.close(fig)

# ---------------------------------------------------------------------------
# 7. CRANK-NICOLSON SOLVER AND GRID REFINEMENT
# ---------------------------------------------------------------------------

def thomas_solve(a, b, c, d):
    """Solve a tridiagonal system (lower a, diagonal b, upper c, rhs d)."""
    n = len(b)
    ac, bc, cc, dc = map(lambda x: np.array(x, dtype=float).copy(), (a, b, c, d))
    for i in range(1, n):
        w = ac[i-1]/bc[i-1]
        bc[i] -= w*cc[i-1]
        dc[i] -= w*dc[i-1]
    x = np.empty(n)
    x[-1] = dc[-1]/bc[-1]
    for i in range(n-2, -1, -1):
        x[i] = (dc[i]-cc[i]*x[i+1])/bc[i]
    return x

def crank_nicolson(alpha, L, t_end, dx, dt, Delta=DTO_STEP):
    """
    CN solution of u_t = alpha*u_xx on (0, L) with u(0,t) = u(L,t) = 0 and
    u(x,0) = -Delta*x/L. The initial profile and the boundary values are
    incompatible at the two space-time corners; this is retained exactly as in
    the report's setup, with the corner value present in the first RHS.
    """
    M = int(round(L/dx))
    dx = L/M
    x = np.linspace(0, L, M+1)
    nsteps = int(np.floor(t_end/dt + 1e-8))
    dt = t_end/nsteps
    r = alpha*dt/dx**2
    u = -Delta*x/L
    u[0] = 0.0
    ni = M-1
    lower = np.full(ni-1, -r/2)
    diag = np.full(ni, 1+r)
    upper = np.full(ni-1, -r/2)
    for _ in range(nsteps):
        rhs = (1-r)*u[1:-1] + (r/2)*(u[:-2]+u[2:])
        u[1:-1] = thomas_solve(lower, diag, upper, rhs)
        u[0] = u[-1] = 0.0
    T = steady_profile(x, TI, TO_NEW, L) + u
    return x, T, r, nsteps, dt

def cn_grid_refinement(k=0.98, rho=1920, cp=800):
    alpha = k/(rho*cp)
    t_end = 3600.0
    dx_values = [0.02, 0.01, 0.005, 0.0025, 0.00125]
    target_r = 0.0957
    exact = fourier_temperature(0.10, t_end, alpha, k, N=200).item()
    rows = []
    for dx in dx_values:
        dt = target_r*dx**2/alpha
        x, T, r, steps, dt_actual = crank_nicolson(alpha, L0, t_end, dx, dt)
        val = np.interp(0.10, x, T)
        rows.append([dx, len(x), dt_actual, steps, r, val, abs(val-exact)])
    df = pd.DataFrame(rows, columns=[
        "dx_m", "nodes", "dt_s", "steps", "r", "CN_midpoint_C", "abs_error_K"
    ])
    ratios, orders = [np.nan], [np.nan]
    for i in range(1, len(df)):
        ratio = df.abs_error_K.iloc[i-1]/df.abs_error_K.iloc[i]
        ratios.append(ratio)
        orders.append(np.log(ratio)/np.log(2))
    df["error_ratio"] = ratios
    df["observed_order_p"] = orders
    df.attrs["exact_reference_C"] = exact
    return df

# ---------------------------------------------------------------------------
# 8. CHIKA EFFECTIVE-MEDIUM BOUNDS AND CONDUCTIVITY SENSITIVITY
# ---------------------------------------------------------------------------

def chika_bounds():
    """Parallel/series and 3-D Hashin-Shtrikman bounds for the Chika composite."""
    fm, fw = 0.78, 0.22
    km, kw = 0.58, 0.16
    parallel = fm*km + fw*kw
    series = 1.0/(fm/km + fw/kw)
    k1, k2 = km, kw                     # k1 > k2
    f1, f2 = fm, fw
    hs_upper = k1 + f2 / (1.0/(k2-k1) + f1/(3*k1))
    hs_lower = k2 + f1 / (1.0/(k1-k2) + f2/(3*k2))
    return {"series_lower": series, "HS_lower": hs_lower,
            "HS_upper": hs_upper, "parallel_upper": parallel}

def conductivity_sensitivity():
    """Conductivity-only sensitivity; rho and cp held at baseline (report VII.7)."""
    rows = []
    cases = [
        ("Chika", 0.368, 1352, 1108),
        ("Chika", 0.450, 1352, 1108),
        ("Chika", 0.488, 1352, 1108),
        ("HCB", 0.4875, 1250, 840),
        ("HCB", 0.6500, 1250, 840),
        ("HCB", 0.8125, 1250, 840),
    ]
    for name, k, rho, cp in cases:
        q = k*(TI-TO_NEW)/L0
        alpha = k/(rho*cp)
        _, t95 = modal_times(alpha)
        rows.append([name, k, q, t95/SECONDS_PER_HOUR])
    return pd.DataFrame(rows, columns=["model", "k_W_mK", "q_new_W_m2", "t95_h"])

# ---------------------------------------------------------------------------
# 9. PLOTS AND REPORT OUTPUTS
# ---------------------------------------------------------------------------

def save_csv(df, name):
    df.to_csv(OUT/name, index=False)
    print(f"Saved {OUT/name}")

def plot_transient_brick():
    brick = materials.loc[materials.material == "Burnt-Clay Brick"].iloc[0]
    alpha, k = brick.alpha_m2_s, brick.k_W_mK
    x = np.linspace(0, L0, 201)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for hours in [0, .5, 1, 2, 4, 5.712, 8]:
        T = fourier_temperature(x, hours*3600, alpha, k)
        ax.plot(x, T, label=f"{hours:g} h")
    ax.set(xlabel="Distance from indoor face x [m]",
           ylabel="Temperature [\u00b0C]",
           title="Transient temperature profiles: 200 mm burnt-clay brick")
    ax.grid(True, alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"figure_transient_profiles_brick.png", dpi=200)
    plt.close(fig)

def plot_flux_response():
    brick = materials.loc[materials.material == "Burnt-Clay Brick"].iloc[0]
    alpha, k = brick.alpha_m2_s, brick.k_W_mK
    hours = np.linspace(0, 12, 500)
    q = [fourier_indoor_flux(t*3600, alpha, k) for t in hours]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(hours, q)
    ax.axhline(k*(TI-TO_NEW)/L0, linestyle="--", label="New steady flux")
    ax.set(xlabel="Elapsed time [h]", ylabel="Indoor-face heat flux [W/m\u00b2]",
           title="Indoor-face heat-flux response: burnt-clay brick")
    ax.grid(True, alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"figure_indoor_flux_brick.png", dpi=200)
    plt.close(fig)

def crosscheck_against_report(mat_table, periodic_temp):
    """Compare computed headline values with the numbers reported in the report."""
    checks = [
        ("brick t95 [h]", mat_table.loc[mat_table.material == "Burnt-Clay Brick",
                                        "t95_h"].iloc[0], 5.712, 0.005),
        ("brick q_new [W/m2]", mat_table.loc[mat_table.material == "Burnt-Clay Brick",
                                             "q_new_W_m2"].iloc[0], 49.00, 0.01),
        ("Chika fT [-]", periodic_temp.loc[periodic_temp.material == "Chika + Timber (estimated)",
                                           "temperature_decrement_fT"].iloc[0], 0.222, 0.002),
        ("Chika surface lag [h]", periodic_temp.loc[periodic_temp.material == "Chika + Timber (estimated)",
                                                    "temperature_lag_h"].iloc[0], 8.45, 0.02),
    ]
    print("\n=== CROSS-CHECK AGAINST REPORTED VALUES ===")
    for name, got, want, tol in checks:
        status = "OK " if abs(got-want) <= tol else "DIFF"
        print(f"  [{status}] {name}: computed {got:.4f}, report {want}")

def main():
    print("\n=== MATERIAL PROPERTY MATRIX ===")
    save_csv(materials, "table_material_properties.csv")
    print(materials.to_string(index=False))

    mat_table = make_material_table()
    print("\n=== MATERIAL PERFORMANCE ===")
    save_csv(mat_table, "table_material_performance.csv")
    print(mat_table[["material", "R_m2K_W", "q_old_W_m2", "q_new_W_m2",
                     "alpha_m2_s", "tau1_h", "t95_h",
                     "steady_rank", "response_time_rank"]].to_string(index=False))

    brick = materials.loc[materials.material == "Burnt-Clay Brick"].iloc[0]
    k, rho, cp = brick.k_W_mK, brick.rho_kg_m3, brick.cp_J_kgK
    alpha = brick.alpha_m2_s

    tau, t95 = modal_times(alpha)
    print("\n=== BRICK BENCHMARK ===")
    print(f"Cv = {rho*cp/1e6:.6f} MJ/(m^3 K)")
    print(f"alpha = {alpha:.8e} m^2/s")
    print(f"R'' = {L0/k:.6f} m^2 K/W")
    print(f"q_old = {k*(TI-TO_OLD)/L0:.4f} W/m^2")
    print(f"q_new = {k*(TI-TO_NEW)/L0:.4f} W/m^2")
    print(f"tau1 = {tau/3600:.4f} h; t95 = {t95/3600:.4f} h")

    times_h = [0, .05, .5, 1, 2, 4, 5.712, 8]
    rows = []
    for th in times_h:
        t = th*3600
        vals = [fourier_temperature(x, t, alpha, k).item() for x in [.10, .15, .18]]
        q = fourier_indoor_flux(t, alpha, k)
        comp = midpoint_completion(t, alpha)
        rows.append([th, alpha*t/L0**2, np.sqrt(alpha*t)*100,
                     *vals, q, comp])
    transient = pd.DataFrame(rows, columns=[
        "time_h", "Fourier_number", "diffusion_length_cm",
        "T_x010_C", "T_x015_C", "T_x018_C", "indoor_flux_W_m2",
        "midpoint_completion_percent"
    ])
    save_csv(transient, "table_brick_transient.csv")

    save_csv(thickness_table(k, alpha), "table_thickness_sensitivity.csv")
    save_csv(composite_wall_table(), "table_composite_walls.csv")
    save_csv(fourier_audit(alpha, k), "table_fourier_truncation_audit.csv")

    Tsemi = semi_infinite_step_temperature(.18, 180, alpha, TI, TO_OLD, TO_NEW)
    Tseries = fourier_temperature(.18, 180, alpha, k).item()
    print(f"\nSemi-infinite check: {Tsemi:.6f} C; Fourier series: "
          f"{Tseries:.6f} C; difference = {abs(Tsemi-Tseries):.3e} K")

    save_csv(robin_results(), "table_robin_convection.csv")

    Tmean, Tamp, peak_h, weather_stats = load_or_use_report_weather()
    flux_periodic, temp_periodic = periodic_tables(Tmean, Tamp, peak_h)
    save_csv(flux_periodic, "table_periodic_fixed_indoor_flux.csv")
    save_csv(temp_periodic, "table_periodic_insulated_indoor_temperature.csv")
    plot_periodic_waves(Tmean, Tamp, peak_h)

    cn = cn_grid_refinement()
    save_csv(cn, "table_crank_nicolson_refinement.csv")
    print("\nCN analytical reference:", cn.attrs["exact_reference_C"])
    print(cn.to_string(index=False))

    print("\nConductivity sensitivity (rho, cp held at baseline):")
    save_csv(conductivity_sensitivity(), "table_conductivity_sensitivity.csv")
    print("Chika effective-conductivity bounds:", chika_bounds())

    plot_transient_brick()
    plot_flux_response()

    if weather_stats:
        weather_stats["annual_mean_diurnal_cycle"].rename("T2M_C").to_csv(
            OUT/"nasa_power_annual_mean_diurnal_cycle.csv")
        pd.DataFrame({"hour": np.arange(24),
                      "fitted_T2M_C": weather_stats["fit"]}).to_csv(
            OUT/"nasa_power_harmonic_fit.csv", index=False)

    crosscheck_against_report(mat_table, temp_periodic)

    print("\nAll tables and figures were written to:", OUT.resolve())
    print("Reminder: the fixed-indoor and insulated-indoor periodic cases are "
          "different idealizations; do not combine their mean temperatures or outputs.")

if __name__ == "__main__":
    main()
