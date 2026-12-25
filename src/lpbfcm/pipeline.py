"""Training pipeline with on-disk caching so every stage can be resumed."""
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from xgboost import XGBRegressor
from . import mlkit
from .config import FEATURES, TARGETS, RES, SEED


def comparison(df, target, force=False):
    f = RES / f"model_comparison_{target}.csv"
    if f.exists() and not force:
        return pd.read_csv(f)
    r = mlkit.compare_models(df, target)
    r.to_csv(f, index=False)
    return r


def ensure_pi_row(df, target):
    f = RES / f"model_comparison_{target}.csv"
    r = pd.read_csv(f)
    if "XGBoost-PI" not in set(r.model):
        r = pd.concat([r, pd.DataFrame([mlkit.pi_row(df, target)])], ignore_index=True)
        r.to_csv(f, index=False)
    return r


def final_model(df, target, force=False, n_iter=16):
    """Tuned XGBoost + hold-out/OOD predictions + bootstrap CI (cached)."""
    f = RES / f"final_{target}.pkl"
    if f.exists() and not force:
        return pickle.load(open(f, "rb"))
    t0 = time.time()
    fset, cvs = mlkit.choose_fset(df, target)
    est, params, cvr2 = mlkit.tune_xgb(df, target, n_iter=n_iter, fset=fset)
    tr, te = mlkit.split(df)
    otr, ote = mlkit.ood_split(df)
    D = mlkit.design(df, fset)
    y_te = df.loc[te, target].values
    p_te = mlkit.inverse_target(target, est.predict(D.loc[te]))
    ood = clone(est).fit(D.loc[otr], mlkit.transform_target(target, df.loc[otr, target].values))
    p_ood = mlkit.inverse_target(target, ood.predict(D.loc[ote]))
    y_ood = df.loc[ote, target].values
    out = dict(target=target, model=est, fset=fset, fset_cv=cvs, params=params, cv_r2=cvr2, te=np.asarray(te), ote=np.asarray(ote),
               y_te=y_te, p_te=p_te, y_ood=y_ood, p_ood=p_ood,
               m_te=mlkit.metrics(y_te, p_te), m_ood=mlkit.metrics(y_ood, p_ood),
               ci=mlkit.bootstrap_ci(y_te, p_te), seconds=time.time() - t0)
    # default (untuned) XGBoost for the tuning-gain table
    base = mlkit.xgb_default().fit(D.loc[tr], mlkit.transform_target(target, df.loc[tr, target].values))
    out["m_te_default"] = mlkit.metrics(y_te, mlkit.inverse_target(target, base.predict(D.loc[te])))
    pickle.dump(out, open(f, "wb"))
    return out


def learning_curve_cached(df, target, model, fset='raw', force=False):
    f = RES / f"lc_{target}.pkl"
    if f.exists() and not force:
        return pickle.load(open(f, "rb"))
    r = mlkit.get_learning_curve(model, df, target, fset=fset)
    pickle.dump(r, open(f, "wb"))
    return r


def shap_cached(df, target, model, fset="raw", n=1200, n_int=300, force=False):
    f = RES / f"shap_{target}.pkl"
    if f.exists() and not force:
        return pickle.load(open(f, "rb"))
    _, te = mlkit.split(df)
    idx = np.asarray(te)[: n]
    X = mlkit.design(df.loc[idx], fset)
    sv, base, _ = mlkit.shap_values(model, X)
    _, _, inter = mlkit.shap_values(model, X.iloc[:n_int], interactions=True)
    out = dict(idx=idx, X=X, sv=sv, base=base, inter=inter, n_int=n_int)
    pickle.dump(out, open(f, "wb"))
    return out
