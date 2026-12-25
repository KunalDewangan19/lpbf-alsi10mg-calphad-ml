"""Machine-learning layer: model zoo, validation protocols, tuning, SHAP."""
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split, learning_curve
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor
from .config import FEATURES, SEED, RES

warnings.filterwarnings("ignore")


PHYS = ["VED", "LED", "h_over_t"]


def design(df, fset="raw"):
    """Design matrix: raw process/composition inputs, optionally + physics descriptors."""
    X = df[FEATURES].copy()
    if fset == "pi":
        X["VED"] = df.P / (df.v * df.h * 1e-3 * df.t * 1e-3)   # J/mm3
        X["LED"] = df.P / df.v                                  # J/mm (line energy)
        X["h_over_t"] = df.h / df.t
    return X


def feature_names(fset="raw"):
    return FEATURES + (PHYS if fset == "pi" else [])


def xgb_default(seed=SEED):
    return XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.06, subsample=0.85,
                        colsample_bytree=0.9, n_jobs=1, random_state=seed, verbosity=0)


def model_zoo(seed=SEED):
    return {
        "Ridge (poly-2)": make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)),
        "kNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7, weights="distance")),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=30.0, epsilon=0.01, gamma="scale")),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=600, early_stopping=True,
                                                            random_state=seed)),
        "Random Forest": RandomForestRegressor(200, min_samples_leaf=2, n_jobs=1, random_state=seed),
        "Extra Trees": ExtraTreesRegressor(300, min_samples_leaf=1, n_jobs=1, random_state=seed),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.08,
                                                       subsample=0.8, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.06, subsample=0.85,
                                colsample_bytree=0.9, n_jobs=1, random_state=seed, verbosity=0),
    }


def transform_target(name, y):
    """Targets spanning decades are modelled in log10 space (LOF has a spike at zero -> log1p)."""
    return np.log10(y) if name in ("W",) else (np.log1p(y) if name == "LOF" else y)


def inverse_target(name, z):
    return 10 ** z if name == "W" else (np.expm1(z) if name == "LOF" else z)


def metrics(y, p):
    return dict(R2=r2_score(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), MAE=mean_absolute_error(y, p))


def split(df, seed=SEED, test_size=0.2):
    tr, te = train_test_split(df.index, test_size=test_size, random_state=seed)
    return tr, te


def ood_split(df):
    """Range-extrapolation test: train on moderate scan speeds/powers, test on the unseen high corner."""
    te = df.index[(df.v > 1500) | (df.P > 330)]
    tr = df.index.difference(te)
    return tr, te


def compare_models(df, target, seed=SEED, cv=5, models=None):
    """5-fold CV on the training split + hold-out + OOD scores for every model."""
    models = models or model_zoo(seed)
    tr, te = split(df, seed)
    otr, ote = ood_split(df)
    rows = []
    for name, m in models.items():
        t0 = time.time()
        Xtr, ytr = df.loc[tr, FEATURES], transform_target(target, df.loc[tr, target].values)
        scores = cross_validate(clone(m), Xtr, ytr, cv=KFold(cv, shuffle=True, random_state=seed),
                                scoring=("r2", "neg_root_mean_squared_error"))
        fit = clone(m).fit(Xtr, ytr)
        p = inverse_target(target, fit.predict(df.loc[te, FEATURES]))
        h = metrics(df.loc[te, target].values, p)
        fo = clone(m).fit(df.loc[otr, FEATURES], transform_target(target, df.loc[otr, target].values))
        po = inverse_target(target, fo.predict(df.loc[ote, FEATURES]))
        o = metrics(df.loc[ote, target].values, po)
        rows.append(dict(target=target, model=name, cv_R2=scores["test_r2"].mean(), cv_R2_sd=scores["test_r2"].std(),
                         test_R2=h["R2"], test_RMSE=h["RMSE"], test_MAE=h["MAE"],
                         ood_R2=o["R2"], ood_RMSE=o["RMSE"], ood_MAE=o["MAE"], fit_s=time.time() - t0))
    rows.append(pi_row(df, target, seed, cv))
    return pd.DataFrame(rows)


def pi_row(df, target, seed=SEED, cv=5):
    """Same protocol as compare_models for XGBoost on raw + physics descriptors."""
    tr, te = split(df, seed)
    otr, ote = ood_split(df)
    t0 = time.time()
    D = design(df, "pi")
    ytr = transform_target(target, df.loc[tr, target].values)
    sc = cross_validate(xgb_default(seed), D.loc[tr], ytr, cv=KFold(cv, shuffle=True, random_state=seed), scoring=("r2",))
    p = inverse_target(target, xgb_default(seed).fit(D.loc[tr], ytr).predict(D.loc[te]))
    h = metrics(df.loc[te, target].values, p)
    po = inverse_target(target, xgb_default(seed).fit(D.loc[otr], transform_target(target, df.loc[otr, target].values)).predict(D.loc[ote]))
    o = metrics(df.loc[ote, target].values, po)
    return dict(target=target, model="XGBoost-PI", cv_R2=sc["test_r2"].mean(), cv_R2_sd=sc["test_r2"].std(),
                test_R2=h["R2"], test_RMSE=h["RMSE"], test_MAE=h["MAE"], ood_R2=o["R2"], ood_RMSE=o["RMSE"],
                ood_MAE=o["MAE"], fit_s=time.time() - t0)


def choose_fset(df, target, seed=SEED, margin=0.005, nblocks=5):
    """Choose raw vs physics-augmented inputs from the TRAINING split only.

    Score = mean R2 of a blocked CV in which each fold is a contiguous band of scan speed v
    (the two outer bands force extrapolation).  The random 5-fold score is returned as well.
    """
    tr, _ = split(df, seed)
    d = df.loc[tr]
    y = transform_target(target, d[target].values)
    blk = pd.qcut(d.v.values, nblocks, labels=False, duplicates="drop")
    kf = KFold(5, shuffle=True, random_state=seed)
    out = {}
    for fs in ("raw", "pi"):
        X = design(d, fs)
        sc = []
        for b in np.unique(blk):
            m = blk == b
            mdl = xgb_default(seed).fit(X[~m], y[~m])
            sc.append(r2_score(y[m], mdl.predict(X[m])))
        out[fs] = dict(blocked=float(np.mean(sc)),
                       random=float(cross_validate(xgb_default(seed), X, y, cv=kf, scoring="r2")["test_score"].mean()))
    pick = "pi" if out["pi"]["blocked"] - out["raw"]["blocked"] > margin else "raw"
    return pick, out


def tune_xgb(df, target, seed=SEED, n_iter=20, fset="raw"):
    tr, _ = split(df, seed)
    space = dict(n_estimators=[200, 400, 600], max_depth=[3, 4, 5, 6, 8], learning_rate=[0.03, 0.06, 0.1],
                 subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.7, 0.9, 1.0], min_child_weight=[1, 3, 5],
                 reg_lambda=[0.5, 1.0, 3.0])
    rs = RandomizedSearchCV(XGBRegressor(n_jobs=1, random_state=seed, verbosity=0), space, n_iter=n_iter, cv=3,
                            scoring="r2", random_state=seed, n_jobs=1)
    rs.fit(design(df.loc[tr], fset), transform_target(target, df.loc[tr, target].values))
    return rs.best_estimator_, rs.best_params_, float(rs.best_score_)


def bootstrap_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    r2 = np.array([r2_score(y[i], p[i]) for i in idx])
    rm = np.array([np.sqrt(mean_squared_error(y[i], p[i])) for i in idx])
    return dict(R2=(np.percentile(r2, 2.5), np.percentile(r2, 97.5)), RMSE=(np.percentile(rm, 2.5), np.percentile(rm, 97.5)))


def get_learning_curve(model, df, target, seed=SEED, fset="raw"):
    tr, _ = split(df, seed)
    sizes, trs, vas = learning_curve(clone(model), design(df.loc[tr], fset), transform_target(target, df.loc[tr, target].values),
                                     train_sizes=np.linspace(0.1, 1.0, 7), cv=KFold(4, shuffle=True, random_state=seed),
                                     scoring="r2", n_jobs=1)
    return sizes, trs, vas


def shap_values(model, X, interactions=False):
    import shap
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X)
    inter = ex.shap_interaction_values(X) if interactions else None
    base = float(np.atleast_1d(ex.expected_value)[0])
    return sv, base, inter
