"""Tables and the machine-readable results file consumed by the manuscript builder."""
import json
import numpy as np
import pandas as pd
from . import mlkit, thermal, thermo, figs_ml
from .config import ALLOYS, FEATURES, TARGETS, REF_PROC, REF_KEY, PROCESS_RANGES, HYER_VED_WINDOW, MAT, SPACING, TAB, RES, REF_PROC
from .style import QA_LOG


def _save(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False)
    return df


def dataset_table(df):
    rows = []
    for c, lab in [("Si", "Si (wt.%)"), ("Mg", "Mg (wt.%)"), ("P", "Laser power P (W)"), ("v", "Scan speed v (mm/s)"), ("h", "Hatch spacing h (um)"),
                   ("t", "Layer thickness t (um)"), ("T0", "Platform temperature T0 (K)"), ("VED", "VED (J/mm3)"), ("TL", "T_L (K)"), ("TS", "T_S,Scheil (K)"),
                   ("Tdot", "Mushy-zone cooling rate (K/s)"), ("lam", "Cell spacing lambda (um)"), ("W", "Melt-pool width W (um)"),
                   ("LOF", "Lack-of-fusion area (%)"), ("kou", "Kou index (K)")]:
        rows.append({"Variable": lab, "Role": "input" if c in FEATURES else ("target" if c in TARGETS or c == "Tdot" else "derived"),
                     "Min": df[c].min(), "Median": df[c].median(), "Mean": df[c].mean(), "Max": df[c].max(), "SD": df[c].std()})
    out = pd.DataFrame(rows)
    for c in ["Min", "Median", "Mean", "Max", "SD"]:
        out[c] = out[c].map(lambda x: float(f"{x:.4g}"))
    return _save(out, "Table_dataset_summary")


def model_tables(comp):
    allr = pd.concat(comp.values(), ignore_index=True)
    allr = allr[["target", "model", "cv_R2", "cv_R2_sd", "test_R2", "test_RMSE", "test_MAE", "ood_R2", "ood_RMSE", "ood_MAE", "fit_s"]].round(4)
    _save(allr, "Table_model_comparison_all")
    return allr


def final_table(finals):
    rows = []
    for t, f in finals.items():
        rows.append({"Target": TARGETS[t]["label"], "Feature set": "raw + physics" if f["fset"] == "pi" else "raw",
                     "R2 hold-out": round(f["m_te"]["R2"], 4), "R2 95% CI": f"{f['ci']['R2'][0]:.4f}-{f['ci']['R2'][1]:.4f}",
                     "RMSE": float(f"{f['m_te']['RMSE']:.4g}"), "RMSE 95% CI": f"{f['ci']['RMSE'][0]:.3g}-{f['ci']['RMSE'][1]:.3g}",
                     "MAE": float(f"{f['m_te']['MAE']:.4g}"), "R2 extrapolation": round(f["m_ood"]["R2"], 4),
                     "RMSE extrapolation": float(f"{f['m_ood']['RMSE']:.4g}"), "R2 default XGB": round(f["m_te_default"]["R2"], 4),
                     "CV R2 (tuning)": round(f["cv_r2"], 4)})
    out = pd.DataFrame(rows); _save(out, "Table_final_model_metrics")
    hp = pd.DataFrame([{"Target": t, **f["params"]} for t, f in finals.items()]); _save(hp, "Table_xgboost_hyperparameters")
    return out, hp


def per_alloy_table(finals, curves):
    rows = []
    for k, lab, si, mg in ALLOYS:
        s = curves[k]["smy"]
        d = figs_ml.ref_frame(1, Si=si, Mg=mg)
        W, D, L = [float(a[0]) for a in thermal.melt_pool(REF_PROC["P"], REF_PROC["v"], REF_PROC["T0"], s["TL"])]
        Td = float(thermal.cooling_rate_mushy(REF_PROC["P"], REF_PROC["v"], REF_PROC["T0"], s["TL"], s["TS"]))
        lam_p = float(thermal.spacing(Td)); lof_p = float(thermal.lack_of_fusion_percent([W], [D], [REF_PROC["h"]], [REF_PROC["t"]])[0])
        ml = {t: float(figs_ml.predict(finals[t], d)[0]) for t in TARGETS}
        rows.append({"Alloy": lab, "T_L (K)": round(s["TL"], 1), "Kou CALPHAD (K)": round(s["kou"], 0), "Kou ML (K)": round(ml["kou"], 0),
                     "lambda physics (um)": round(lam_p, 3), "lambda ML (um)": round(ml["lam"], 3), "W physics (um)": round(W, 1), "W ML (um)": round(ml["W"], 1),
                     "LOF physics (%)": round(lof_p, 2), "LOF ML (%)": round(ml["LOF"], 2), "Cooling rate physics (K/s)": float(f"{Td:.3g}")})
    return _save(pd.DataFrame(rows), "Table_per_alloy_reference_predictions")


def window_table(win, curves):
    rows = [{"Alloy": lab, "Kou (K)": round(win[k]["kou"], 0), "P-v plane with LOF <= 1% (%)": round(100 * win[k]["frac_dense"], 1)} for k, lab, _, _ in ALLOYS]
    return _save(pd.DataFrame(rows), "Table_process_window_fractions")


def sensitivity_table(base, cases):
    rows = [{"Perturbation": n.replace("$_0$", "0").replace("$_S$", "S"), "lambda change, first setting (%)": round(a, 1), "lambda change, second setting (%)": round(b, 1)} for n, a, b in cases]
    return _save(pd.DataFrame(rows), "Table_sensitivity_lambda")


def collect_results(df, curves, grid, finals, comp, shap_info, lit, base, cases, win, thermal_ranges):
    r = {}
    r["n_samples"] = int(len(df)); r["n_grid"] = int(len(grid)); r["n_train"] = int(len(finals["lam"]["te"]) * 4); r["n_test"] = int(len(finals["lam"]["te"]))
    r["n_ood_test"] = int(len(finals["lam"]["ote"]))
    s = curves[REF_KEY]; r["ref"] = {k: float(v) if np.isscalar(v) else None for k, v in s["smy"].items()}
    r["ref"].update(TS_eq=float(s["TS_eq"]), TL_eq=float(s["TL_eq"]), Lf=float(s["tp"]["Lf"]), cp_s=float(s["tp"]["cp_solid"]), cp_l=float(s["tp"]["cp_liquid"]))
    r["alloys"] = {k: {kk: (float(vv) if np.isscalar(vv) else None) for kk, vv in curves[k]["smy"].items()} | {"Lf": float(curves[k]["tp"]["Lf"]), "TS_eq": float(curves[k]["TS_eq"])} for k, *_ in ALLOYS}
    g = grid
    r["kou_peak"] = {"Si": float(g.loc[g.kou.idxmax(), "Si"]), "Mg": float(g.loc[g.kou.idxmax(), "Mg"]), "value": float(g.kou.max())}
    r["kou_plateau_mg04"] = float(g[(g.Mg == 0.4) & (g.Si >= 5)].kou.mean())
    r["kou_min"] = float(g.kou.min()); r["kou_max"] = float(g.kou.max())
    r["kou_si3_mg04"] = float(g[(g.Si == 3) & (g.Mg == 0.4)].kou.iloc[0]); r["kou_si35_mg04"] = float(g[(g.Si == 3.5) & (g.Mg == 0.4)].kou.iloc[0]); r["kou_si4_mg04"] = float(g[(g.Si == 4) & (g.Mg == 0.4)].kou.iloc[0])
    r["kou_si2_mg04"] = float(g[(g.Si == 2) & (g.Mg == 0.4)].kou.iloc[0])
    r["kou_plateau_by_mg"] = {str(m): float(g[(g.Mg == m) & (g.Si >= 5)].kou.mean()) for m in (0.1, 0.4, 1.0)}
    r["csc_mg01_si10"] = float(g[(g.Si == 10) & (g.Mg == 0.1)].csc.iloc[0]); r["csc_mg04_si10"] = float(g[(g.Si == 10) & (g.Mg == 0.4)].csc.iloc[0]); r["csc_mg10_si10"] = float(g[(g.Si == 10) & (g.Mg == 1.0)].csc.iloc[0])
    r["dataset"] = {c: [float(df[c].min()), float(df[c].median()), float(df[c].max())] for c in ["lam", "W", "LOF", "kou", "Tdot", "VED", "logTdot"]}
    r["frac_lof_gt1"] = float((df.LOF > 1).mean()); r["frac_lof_zero"] = float((df.LOF < 1e-9).mean())
    win_m = (df.VED >= HYER_VED_WINDOW[0]) & (df.VED <= HYER_VED_WINDOW[1])
    r["ved_window_frac"] = float(win_m.mean()); r["lof_mean_in_window"] = float(df.LOF[win_m].mean()); r["lof_mean_below_window"] = float(df.LOF[df.VED < HYER_VED_WINDOW[0]].mean())
    r["lof_mean_above_window"] = float(df.LOF[df.VED > HYER_VED_WINDOW[1]].mean())
    r["alpha_bf_max"] = float(df.alpha_bf.max()); r["alpha_bf_median"] = float(df.alpha_bf.median())
    r["models"] = {t: {"fset": f["fset"], "R2": f["m_te"]["R2"], "RMSE": f["m_te"]["RMSE"], "MAE": f["m_te"]["MAE"], "R2_ood": f["m_ood"]["R2"], "RMSE_ood": f["m_ood"]["RMSE"],
                       "R2_ci": list(map(float, f["ci"]["R2"])), "R2_default": f["m_te_default"]["R2"], "cv": f["cv_r2"]} for t, f in finals.items()}
    best = {}
    for t, c in comp.items():
        c = c.set_index("model"); best[t] = {"best_cv": c.cv_R2.idxmax(), "best_cv_val": float(c.cv_R2.max()), "best_ood": c.ood_R2.idxmax(), "best_ood_val": float(c.ood_R2.max()),
                                                "ridge_test": float(c.loc["Ridge (poly-2)", "test_R2"]), "xgb_test": float(c.loc["XGBoost", "test_R2"]), "xgbpi_test": float(c.loc["XGBoost-PI", "test_R2"]),
                                                "xgbpi_ood": float(c.loc["XGBoost-PI", "ood_R2"]), "xgb_ood": float(c.loc["XGBoost", "ood_R2"]), "mlp_ood": float(c.loc["MLP", "ood_R2"]), "mlp_test": float(c.loc["MLP", "test_R2"]),
                                                "ridge_ood": float(c.loc["Ridge (poly-2)", "ood_R2"]), "et_ood": float(c.loc["Extra Trees", "ood_R2"]), "knn_test": float(c.loc["kNN", "test_R2"])}
    r["best"] = best
    r["shap"] = shap_info
    r["literature"] = lit.to_dict("records"); r["sens_base"] = float(base); r["sens"] = [[n, float(a), float(b)] for n, a, b in cases]
    r["window"] = {k: v for k, v in win.items()}; r["thermal_ranges"] = thermal_ranges
    r["qa"] = {"n": len(pd.read_csv(RES / "figure_qa.csv")), "n_pass": int((pd.read_csv(RES / "figure_qa.csv").status == "PASS").sum())}
    json.dump(r, open(RES / "results.json", "w"), indent=1, default=float)
    return r


def shap_groups():
    """Group-level share (%) of mean |SHAP| per target and the three leading features."""
    import pickle
    groups = {"energy": ["P", "v", "LED", "VED"], "T0": ["T0"], "comp": ["Si", "Mg"], "geom": ["h", "t", "h_over_t"]}
    out = {}
    for t in TARGETS:
        S = pickle.load(open(RES / f"shap_{t}.pkl", "rb"))
        cols = list(S["X"].columns); m = np.abs(S["sv"]).mean(0)
        out[t] = {g: float(100 * sum(m[cols.index(c)] for c in cs if c in cols) / m.sum()) for g, cs in groups.items()}
        out[t]["top"] = [cols[i] for i in np.argsort(m)[::-1][:3]]
        out[t]["share"] = {c: float(100 * m[i] / m.sum()) for i, c in enumerate(cols)}
    json.dump(out, open(RES / "shap_groups.json", "w"), indent=1)
    return out
