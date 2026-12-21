# Building Envelope Heat Transfer in Building Walls

Code, weather data, and documentation for **Steady and Transient Heat Transfer in Building Walls: A Comparative Study of Six Materials and Composite Insulation Systems**.

## Files

- [building_envelope_model.py](https://github.com/yaredcheru/building-envelope-heat-transfer/blob/main/building_envelope_model.py): Python script that runs the steady-state, transient, convection, diurnal, sensitivity, and verification calculations.
- [POWER_Point_Hourly_20230101_20231231_009d03N_038d74E_LST.csv](https://github.com/yaredcheru/building-envelope-heat-transfer/blob/main/POWER_Point_Hourly_20230101_20231231_009d03N_038d74E_LST.csv): NASA POWER hourly 2-m air temperature (`T2M`, local solar time) for Addis Ababa (9.03 N, 38.74 E), 2023-01-01 to 2023-12-31.
- Source viewer: [NASA POWER Data Access Viewer](https://power.larc.nasa.gov)

## What the Model Operates On

- Geometry and baseline step: A 1D plane wall of thickness `L0 = 0.20 m` (thickness sweep: `0.10, 0.15, 0.20, 0.25, 0.30 m`), indoor surface fixed at `TI = 25.0 C`, and outdoor wall-surface temperature stepped from `TO_OLD = 5.0 C` to `TO_NEW = 15.0 C` at `t = 0`.
- Six wall models: Dense concrete, burnt-clay brick, hollow concrete block (HCB), Chika + timber lattice, structural timber, and expanded polystyrene (EPS), each defined by `k`, `rho`, and `cp`, with derived `Cv = rho * cp`, `alpha = k / Cv`, and effusivity `sqrt(k * Cv)`.
- Weather input (optional at runtime): If the NASA POWER CSV is in the current working directory (or passed to `load_or_use_report_weather`), the script skips header lines up to `YEAR` or `timestamp`, drops missing values (`T2M <= -900`), averages by hour of day (`0-23`), and fits the first harmonic by least squares (`mean`, `amplitude`, `peak_h`, `RMSE`). If no matching CSV is present, it falls back to `16.0 C` mean, `6.0 K` amplitude, and `13.7 h` peak without fabricating data.

## How Results Are Computed

1. Steady-state and composite walls: Computes `R = L / k` and `q = (Tin - Tout) / R` for single slabs, plus series resistance `Rm + Re` and interface temperatures for `0.20 m` brick or HCB paired with `0.05 m` EPS.
2. Transient step response: Evaluates the exact 1D Fourier series (`N_MODES = 200`) for temperature profiles, indoor-face heat flux, and midpoint completion; extracts `tau1 = L^2 / (pi^2 * alpha)` and `t95 = ln(80 / pi) * tau1`; cross-checks early near-surface heating against a semi-infinite `erfc` approximation.
3. Exterior convection (Robin): Solves `tan(xi) + xi / Bi = 0` with `scipy.optimize.brentq` for `h = 5, 10, 25, 50 W/(m^2 K)` on the brick benchmark to get `tau1_Robin`, steady flux, and surface temperature.
4. 24-hour diurnal forcing: Uses complex transfer functions `Hq = z / sinh(z)` (fixed indoor `25 C`, mean flux, decrement `fq`, lag) and `HT = 1 / cosh(z)` (insulated interior, uniform mean `Tmean`, decrement `fT`, lag, local peak clock time).
5. Numerical verification: Runs an implicit Crank-Nicolson scheme at fixed grid Fourier number `r = 0.0957`, solves the tridiagonal system with the Thomas algorithm (`thomas_solve`), and compares against the `N = 200` analytical midpoint temperature at `t = 3600 s` across refined `dx` grids.
6. Sensitivity and bounds: Computes Chika series, parallel, and 3D Hashin-Shtrikman conductivity bounds (`0.58` and `0.16 W/(m K)` at `0.78 / 0.22` fractions) and runs conductivity-only `q_new` and `t95` sweeps for Chika and HCB.

## Setup and Execution

1. Keep `building_envelope_model.py` and `POWER_Point_Hourly_20230101_20231231_009d03N_038d74E_LST.csv` in the same folder.
2. Install dependencies:

```bash
pip install numpy scipy pandas matplotlib
