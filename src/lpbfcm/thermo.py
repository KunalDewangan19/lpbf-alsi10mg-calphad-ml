"""CALPHAD layer: equilibrium, Scheil-Gulliver solidification and derived indices."""
import warnings
from functools import lru_cache
import numpy as np
from pycalphad import Database, equilibrium, calculate, variables as v
from scheil import simulate_scheil_solidification
from .config import COMPS, PHASES, P_ATM, MOLAR_MASS as M, TDB_PATH

warnings.filterwarnings("ignore")


@lru_cache(maxsize=1)
def load_db():
    return Database(str(TDB_PATH))


def wt_to_x(w_si, w_mg):
    """wt.% -> mole fractions (Si, Mg) and mean molar mass (g/mol)."""
    w_al = 100.0 - w_si - w_mg
    n = np.array([w_al / M["AL"], w_si / M["SI"], w_mg / M["MG"]])
    return float(n[1] / n.sum()), float(n[2] / n.sum()), float(100.0 / n.sum())


# ------------------------------------------------------------------ Scheil
def run_scheil(w_si, w_mg, start_T=950.0, step=0.5):
    xs, xm, _ = wt_to_x(w_si, w_mg)
    r = simulate_scheil_solidification(
        load_db(), COMPS, PHASES, {v.X("SI"): xs, v.X("MG"): xm},
        start_temperature=start_T, step_temperature=step, adaptive=True)
    T = np.asarray(r.temperatures, float)
    fL = np.asarray(r.fraction_liquid, float)
    n = len(T)
    ph = {}
    for p in ("FCC_A1", "DIAMOND_A4", "MG2SI"):
        a = np.asarray(r.cum_phase_amounts.get(p, np.zeros(n)), float)
        ph[p] = a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)), mode="edge")
    xl = {e: np.array([np.nan if a is None else a for a in r.x_liquid[e]], float)[:n]
          for e in ("SI", "MG")}
    return dict(T=T, fL=fL, fS=1.0 - fL, ph=ph, xl=xl, w_si=w_si, w_mg=w_mg)


def _monotone(T, fS):
    order = np.argsort(fS)
    f, t = fS[order], T[order]
    f, idx = np.unique(f, return_index=True)
    return f, t[idx]


def kou_index(T, fS, lo=0.87, hi=0.94):
    """Kou (2015): max |dT/d(fS^1/2)| for fS^1/2 in [0.87, 0.94]."""
    s = np.sqrt(np.clip(fS, 0, 1))
    su, tu = _monotone(T, s)
    grid = np.linspace(lo, hi, 60)
    return float(np.max(np.abs(np.gradient(np.interp(grid, su, tu), grid))))


def csc_index(T, fS):
    """Clyne-Davies cracking susceptibility coefficient, constant cooling rate: tV/tR."""
    f, t = _monotone(T, fS)
    t40, t90, t99 = (float(np.interp(x, f, t)) for x in (0.40, 0.90, 0.99))
    return float((t90 - t99) / max(t40 - t90, 1e-6))


def scheil_summary(res):
    T, fS, fL = res["T"], res["fS"], res["fL"]
    TL = float(T[np.argmax(fS > 1e-4)])
    TS = float(T[-1])
    fin = {p: float(a[-1]) for p, a in res["ph"].items()}
    ok = fL > 1e-3
    return dict(
        TL=TL, TS=TS, dT=TL - TS, kou=kou_index(T, fS), csc=csc_index(T, fS),
        f_alpha=fin["FCC_A1"], f_Si=fin["DIAMOND_A4"], f_Mg2Si=fin["MG2SI"],
        Tsi_onset=float(T[np.argmax(res["ph"]["DIAMOND_A4"] > 1e-4)]) if (res["ph"]["DIAMOND_A4"] > 1e-4).any() else np.nan,
        xSi_liq_max=float(np.nanmax(res["xl"]["SI"][ok])) if ok.any() else np.nan,
        xMg_liq_max=float(np.nanmax(res["xl"]["MG"][ok])) if ok.any() else np.nan,
    )


# ------------------------------------------------------------------ equilibrium
def eq_fractions(w_si, w_mg, T):
    """Equilibrium phase mole fractions (dict of arrays over T)."""
    xs, xm, _ = wt_to_x(w_si, w_mg)
    T = np.atleast_1d(np.asarray(T, float))
    eq = equilibrium(load_db(), COMPS, PHASES,
                     {v.X("SI"): xs, v.X("MG"): xm, v.T: T, v.P: P_ATM, v.N: 1})
    ph = eq.Phase.values.reshape(len(T), -1)
    npv = np.nan_to_num(eq.NP.values.reshape(len(T), -1), nan=0.0)
    return {p: np.where(ph == p, npv, 0.0).sum(axis=1) for p in PHASES}


def eq_property(w_si, w_mg, T, output):
    xs, xm, _ = wt_to_x(w_si, w_mg)
    T = np.atleast_1d(np.asarray(T, float))
    eq = equilibrium(load_db(), COMPS, PHASES,
                     {v.X("SI"): xs, v.X("MG"): xm, v.T: T, v.P: P_ATM, v.N: 1}, output=output)
    return np.asarray(getattr(eq, output).values).reshape(len(T))


def eq_mu(w_si, w_mg, T):
    xs, xm, _ = wt_to_x(w_si, w_mg)
    T = np.atleast_1d(np.asarray(T, float))
    eq = equilibrium(load_db(), COMPS, PHASES,
                     {v.X("SI"): xs, v.X("MG"): xm, v.T: T, v.P: P_ATM, v.N: 1})
    return {e: eq.MU.sel(component=e).values.reshape(len(T)) / 1000.0 for e in ("AL", "SI", "MG")}


def gm_curve(phase, T, x_max=0.30):
    res = calculate(load_db(), ["AL", "SI", "VA"], phase, P=P_ATM, T=float(T))
    xs = res.X.sel(component="SI").values.flatten()
    gm = res.GM.values.flatten() / 1000.0
    m = (xs >= 0) & (xs <= x_max) & np.isfinite(gm)
    o = np.argsort(xs[m])
    return xs[m][o], gm[m][o]


def binary_eq_mu(x_si, T):
    eq = equilibrium(load_db(), ["AL", "SI", "VA"], ["LIQUID", "FCC_A1", "DIAMOND_A4"],
                     {v.X("SI"): x_si, v.T: float(T), v.P: P_ATM, v.N: 1})
    return (float(eq.MU.sel(component="AL").values.squeeze()) / 1000.0,
            float(eq.MU.sel(component="SI").values.squeeze()) / 1000.0)


def thermo_properties(w_si, w_mg, TL, TS_eq):
    """Enthalpy-based latent heat and baseline c_p (per kg) from equilibrium H_m."""
    _, _, Mavg = wt_to_x(w_si, w_mg)
    T = np.linspace(TS_eq - 60.0, TL + 60.0, 161)
    H = eq_property(w_si, w_mg, T, "HM")
    S = eq_property(w_si, w_mg, T, "SM")
    h = (H - H[0]) / Mavg                      # kJ/kg  (J/mol / g/mol)
    cp = np.gradient(h, T)
    i_s = int(np.argmin(np.abs(T - (TS_eq - 8.0))))
    i_l = int(np.argmin(np.abs(T - (TL + 8.0))))
    cps = float(np.mean(cp[: max(i_s - 4, 3)]))
    cpl = float(np.mean(cp[i_l + 4:]))
    Lf = float((h[i_l] - h[i_s]) - 0.5 * (cps + cpl) * (T[i_l] - T[i_s]))
    return dict(T=T, h=h, S=S, cp=cp, cp_solid=cps, cp_liquid=cpl, Lf=Lf, Mavg=Mavg)


def solidus_equilibrium(w_si, w_mg, lo=780.0, hi=960.0):
    """Equilibrium solidus / liquidus from liquid fraction on a fine grid."""
    T = np.linspace(lo, hi, 721)
    fL = eq_fractions(w_si, w_mg, T)["LIQUID"]
    TS = float(T[np.argmax(fL > 1e-3)]) if (fL > 1e-3).any() else np.nan
    TL = float(T[::-1][np.argmax(fL[::-1] < 0.999)])
    return TS, TL


def binary_fractions(x_si, T):
    """Al-Si binary equilibrium phase mole fractions (dict over T)."""
    T = np.atleast_1d(np.asarray(T, float))
    ph = ["LIQUID", "FCC_A1", "DIAMOND_A4"]
    eq = equilibrium(load_db(), ["AL", "SI", "VA"], ph, {v.X("SI"): x_si, v.T: T, v.P: P_ATM, v.N: 1})
    pn = eq.Phase.values.reshape(len(T), -1)
    npv = np.nan_to_num(eq.NP.values.reshape(len(T), -1), nan=0.0)
    return {p: np.where(pn == p, npv, 0.0).sum(axis=1) for p in ph}
