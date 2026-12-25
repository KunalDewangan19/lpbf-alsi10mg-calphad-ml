"""Dataset construction: (i) CALPHAD composition grid, (ii) physics-based LPBF process dataset."""
import itertools
import pickle
import time
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import qmc
from . import thermo, thermal
from .config import (DATA, ALLOYS, SI_GRID, MG_GRID, PROCESS_RANGES, FEATURES, SEED, MAT)

GRID_CSV = DATA / "calphad_composition_grid.csv"
CURVES_PKL = DATA / "scheil_curves_named_alloys.pkl"
PROCESS_CSV = DATA / "lpbf_process_dataset.csv"


def build_calphad_grid(max_seconds=None, verbose=True):
    """Scheil-Gulliver run for every (Si, Mg) pair; resumable (cached in CSV)."""
    done = pd.read_csv(GRID_CSV) if GRID_CSV.exists() else pd.DataFrame()
    have = set(zip(done.get("Si", []), done.get("Mg", [])))
    rows = done.to_dict("records")
    t0 = time.time()
    todo = [(s, m) for s, m in itertools.product(SI_GRID, MG_GRID) if (s, m) not in have]
    for s, m in todo:
        if max_seconds and time.time() - t0 > max_seconds:
            break
        sm = thermo.scheil_summary(thermo.run_scheil(s, m))
        sm.update(Si=s, Mg=m)
        rows.append(sm)
        if verbose and len(rows) % 10 == 0:
            print(f"  grid {len(rows)}/{len(SI_GRID) * len(MG_GRID)}", flush=True)
    df = pd.DataFrame(rows).sort_values(["Si", "Mg"]).reset_index(drop=True)
    df.to_csv(GRID_CSV, index=False)
    return df, len(todo) - sum(1 for _ in rows[len(done):])


def load_grid():
    return pd.read_csv(GRID_CSV)


def build_named_curves(force=False):
    """Full Scheil curves, equilibrium properties and thermophysical data for the named alloys."""
    if CURVES_PKL.exists() and not force:
        return pickle.load(open(CURVES_PKL, "rb"))
    out = {}
    for key, label, si, mg in ALLOYS:
        res = thermo.run_scheil(si, mg)
        smy = thermo.scheil_summary(res)
        TS_eq, TL_eq = thermo.solidus_equilibrium(si, mg)
        tp = thermo.thermo_properties(si, mg, smy["TL"], TS_eq)
        out[key] = dict(label=label, si=si, mg=mg, res=res, smy=smy, TS_eq=TS_eq, TL_eq=TL_eq, tp=tp)
    pickle.dump(out, open(CURVES_PKL, "wb"))
    return out


def grid_interpolators(df=None):
    df = load_grid() if df is None else df
    si, mg = sorted(df.Si.unique()), sorted(df.Mg.unique())
    f = {}
    for col in ("TL", "TS", "dT", "kou", "csc", "f_alpha", "f_Si", "f_Mg2Si"):
        z = df.pivot(index="Si", columns="Mg", values=col).loc[si, mg].values
        f[col] = RegularGridInterpolator((si, mg), z, method="linear", bounds_error=False, fill_value=None)
    return f


def build_process_dataset(n=4000, seed=SEED, eta=None, k=None, force=False):
    """Latin-hypercube sample of composition + process space -> thermal + CALPHAD-linked targets."""
    if PROCESS_CSV.exists() and not force and eta is None and k is None:
        return pd.read_csv(PROCESS_CSV)
    r = PROCESS_RANGES
    lo = np.array([r[f][0] for f in FEATURES])
    hi = np.array([r[f][1] for f in FEATURES])
    X = qmc.scale(qmc.LatinHypercube(d=len(FEATURES), seed=seed).random(n), lo, hi)
    df = pd.DataFrame(X, columns=FEATURES)
    return enrich(df, eta=eta, k=k, save=(eta is None and k is None))


def enrich(df, eta=None, k=None, save=False, interp=None):
    """Attach CALPHAD properties and Rosenthal outputs to a table of feature rows."""
    interp = interp or grid_interpolators()
    pts = df[["Si", "Mg"]].values
    out = df.copy()
    for col in ("TL", "TS", "dT", "kou", "csc", "f_alpha", "f_Si", "f_Mg2Si"):
        out[col] = interp[col](pts)
    W, D, L = thermal.melt_pool(out.P, out.v, out.T0, out.TL, eta=eta, k=k)
    Td = thermal.cooling_rate_mushy(out.P, out.v, out.T0, out.TL, out.TS, eta=eta, k=k)
    out["W"], out["D"], out["L"] = W, D, L
    out["Tdot"] = Td
    out["logTdot"] = np.log10(Td)
    out["lam"] = thermal.spacing(Td)
    out["LOF"] = thermal.lack_of_fusion_percent(W, D, out.h.values, out.t.values)
    out["VED"] = thermal.ved(out.P, out.v, out.h, out.t)
    out["alpha_bf"] = thermal.back_diffusion_alpha(Td, out.dT.values, out.lam.values)
    if save:
        out.to_csv(PROCESS_CSV, index=False)
    return out


ALLOY_SET_CSV = DATA / "lpbf_process_dataset_named_alloys.csv"


def build_alloy_process_sets(n=600, seed=SEED + 1, force=False):
    """Same process space sampled separately for each named alloy (composition held fixed)."""
    if ALLOY_SET_CSV.exists() and not force:
        return pd.read_csv(ALLOY_SET_CSV)
    r = PROCESS_RANGES
    proc = ["P", "v", "h", "t", "T0"]
    lo = np.array([r[f][0] for f in proc]); hi = np.array([r[f][1] for f in proc])
    X = qmc.scale(qmc.LatinHypercube(d=len(proc), seed=seed).random(n), lo, hi)
    interp = grid_interpolators()
    parts = []
    for key, label, si, mg in ALLOYS:
        d = pd.DataFrame(X, columns=proc)
        d.insert(0, "Mg", mg); d.insert(0, "Si", si)
        d = enrich(d[FEATURES], interp=interp)
        d.insert(0, "alloy", label); d.insert(0, "key", key)
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(ALLOY_SET_CSV, index=False)
    return out
