"""EDA, model-comparison, SHAP, 3-D prediction and validation figures."""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde
from . import mlkit, thermal, thermo, pipeline
from .config import (ALLOYS, ALLOY_COLORS, FEATURES, FEATURE_LABELS, TARGETS, HYER_VED_WINDOW, REF_PROC, REF_KEY,
                     PROCESS_RANGES, LITERATURE, SPACING, SPACING_ALT, SPACING_ALT2, MAT, RES, TAB)
from .style import apply_style, save, panel, legend_below, legend_right, pad_limits

LAB = dict(FEATURE_LABELS)
LAB.update({"VED": "VED (J/mm$^3$)", "LED": "P/v (J/mm)", "h_over_t": "h/t (-)"})
TLAB = {k: v["label"] for k, v in TARGETS.items()}
TSHORT = {"lam": "\u03bb", "W": "W", "LOF": "LOF", "kou": "Kou", "logTdot": "log $\\dot T$"}


def predict(fin, df):
    return mlkit.inverse_target(fin["target"], fin["model"].predict(mlkit.design(df, fin["fset"])))


def ref_frame(n, **over):
    d = dict(Si=10.0, Mg=0.4, **REF_PROC); d.update(over)
    return pd.DataFrame({k: np.full(n, v) if np.isscalar(v) else v for k, v in d.items()})


def _grid_df(si, mg, Pg, vg, h, t, T0):
    PP, VV = np.meshgrid(Pg, vg)
    return PP, VV, pd.DataFrame(dict(Si=si, Mg=mg, P=PP.ravel(), v=VV.ravel(), h=h, t=t, T0=T0))


# ================================================================= Fig. 6  thermal maps (physics)
def fig_thermal_maps(curves, h=100.0, t=40.0, T0=308.15, name="Fig06_thermal_model_maps"):
    apply_style()
    s = curves[REF_KEY]["smy"]
    Pg, vg = np.linspace(100, 400, 120), np.linspace(400, 2000, 120)
    PP, VV = np.meshgrid(Pg, vg)
    Td = thermal.cooling_rate_mushy(PP, VV, T0, s["TL"], s["TS"])
    W, D, L = thermal.melt_pool(PP.ravel(), VV.ravel(), T0, s["TL"]); W = W.reshape(PP.shape); D = D.reshape(PP.shape)
    lof = thermal.lack_of_fusion_percent(W.ravel(), D.ravel(), np.full(W.size, h), np.full(W.size, t)).reshape(PP.shape)
    lam = thermal.spacing(Td); ved = thermal.ved(PP, VV, h, t)
    fig, axs = plt.subplots(2, 2, figsize=(13.4, 11.6)); fig.subplots_adjust(hspace=0.62, wspace=0.36, bottom=0.14)
    specs = [(np.log10(Td), "log$_{10}$ $\\dot T$ (K/s)", "Mushy-zone cooling rate", "viridis"),
             (lam, "Cell spacing \u03bb (\u00b5m)", "Cell spacing, $\\lambda = A\\dot T^{-n}$", "magma_r"),
             (W, "Melt-pool width W (\u00b5m)", "Melt-pool width (Rosenthal)", "cividis"),
             (np.minimum(lof, 30), "LOF area (%), capped at 30", "Lack-of-fusion area", "Reds")]
    for i, (ax, (Z, cl, ttl, cm)) in enumerate(zip(axs.ravel(), specs)):
        cf = ax.contourf(PP, VV, Z, levels=16, cmap=cm)
        cb = fig.colorbar(cf, ax=ax, fraction=0.05, pad=0.03); cb.set_label(cl)
        for lv, ls in zip(HYER_VED_WINDOW, ("--", "-")):
            ax.contour(PP, VV, ved, levels=[lv], colors="white" if i != 3 else "#1F3A93", linewidths=2.6, linestyles=ls)
        ax.set_xlabel("Laser power P (W)"); ax.set_ylabel("Scan speed v (mm/s)"); ax.set_title(ttl, pad=14); panel(ax, "abcd"[i], dx=-0.15)
    hs = [Line2D([0], [0], color="#444444", lw=2.6, ls="--", label=f"VED = {HYER_VED_WINDOW[0]:.0f} J/mm$^3$"),
          Line2D([0], [0], color="#444444", lw=2.6, ls="-", label=f"VED = {HYER_VED_WINDOW[1]:.0f} J/mm$^3$")]
    fig.legend(hs, [h_.get_label() for h_ in hs], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), title=f"AlSi10Mg, h = {h:.0f} \u00b5m, t = {t:.0f} \u00b5m, T$_0$ = {T0:.0f} K")
    save(fig, name)
    return dict(lam_range=(float(lam.min()), float(lam.max())), Td_range=(float(Td.min()), float(Td.max())))


# ================================================================= EDA
def fig_eda_main(df):
    apply_style()
    fig, axs = plt.subplots(2, 2, figsize=(13.4, 11.8)); fig.subplots_adjust(hspace=0.62, wspace=0.38)
    ax = axs[0, 0]
    hb = ax.hexbin(df.P, df.v, C=df.lam, reduce_C_function=np.mean, gridsize=24, cmap="magma_r", mincnt=1)
    fig.colorbar(hb, ax=ax, fraction=0.05, pad=0.03).set_label("Mean \u03bb (\u00b5m)")
    ax.set_xlabel("Laser power P (W)"); ax.set_ylabel("Scan speed v (mm/s)"); ax.set_title("Sampled process space", pad=14); panel(ax, "a", dx=-0.15)
    ax = axs[0, 1]
    sc = ax.scatter(df.VED, df.LOF, c=df.W / df.h, s=14, cmap="viridis", alpha=0.75, rasterized=True, linewidths=0, vmin=0.5, vmax=4.5)
    ax.axvspan(*HYER_VED_WINDOW, color="#F5B041", alpha=0.35, zorder=0)
    ax.set_xscale("log"); ax.set_xlim(4, 700); ax.set_ylim(-2, 80)
    fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03).set_label("W / h (-)")
    ax.set_xlabel("VED (J/mm$^3$)"); ax.set_ylabel("Lack-of-fusion area (%)"); ax.set_title("Lack of fusion versus VED", pad=14)
    hs = [Patch(fc="#F5B041", alpha=0.5, label="Dense-part window, 32\u201354 J/mm$^3$")]
    legend_below(ax, hs, [hs[0].get_label()], ncol=1, gap=0.2); panel(ax, "b", dx=-0.15)
    ax = axs[1, 0]
    ax.hist(df.logTdot, bins=40, color="#2874A6", edgecolor="white", alpha=0.95)
    ax.axvspan(5, 7, color="#F5B041", alpha=0.3, zorder=0)
    ax.set_xlim(4.5, 7.5); ax.set_xlabel("log$_{10}$ cooling rate (K/s)"); ax.set_ylabel("Count"); ax.set_title("Distribution of cooling rates", pad=14)
    hs = [Patch(fc="#F5B041", alpha=0.5, label="$10^5$\u2013$10^7$ K/s reported for LPBF AlSi10Mg")]
    legend_below(ax, hs, [hs[0].get_label()], ncol=1, gap=0.2); panel(ax, "c", dx=-0.15)
    ax = axs[1, 1]
    sc = ax.scatter(df.Si, df.kou, c=df.Mg, s=14, cmap="plasma", alpha=0.8, rasterized=True, linewidths=0)
    fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03).set_label("Mg (wt.%)")
    ax.set_xlabel("Si content (wt.%)"); ax.set_ylabel("Kou index (K)"); ax.set_title("CALPHAD-derived Kou index", pad=14); panel(ax, "d", dx=-0.17)
    save(fig, "Fig07_exploratory_data_analysis")


def fig_eda_supp(df, alloy_df):
    apply_style()
    cols = FEATURES + ["VED", "lam", "W", "LOF", "kou", "logTdot"]
    nice = [LAB.get(c, c) for c in FEATURES] + ["VED", "\u03bb", "W", "LOF", "Kou", "log $\\dot T$"]
    # correlation heat-maps
    fig, axs = plt.subplots(1, 2, figsize=(18.5, 9.4)); fig.subplots_adjust(wspace=0.4)
    for ax, how, l in zip(axs, ("pearson", "spearman"), "ab"):
        c = df[cols].corr(method=how).values
        im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(nice, rotation=90, ha="center", fontsize=11.5)
        ax.set_yticks(range(len(cols))); ax.set_yticklabels(nice, fontsize=11)
        for i in range(len(cols)):
            for j in range(len(cols)):
                ax.text(j, i, f"{c[i, j]:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=9.5,
                        color="white" if abs(c[i, j]) > 0.6 else "#111111")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label(f"{how.capitalize()} r")
        ax.set_title(f"{how.capitalize()} correlation", pad=14); panel(ax, l, dx=-0.18)
    save(fig, "FigS_correlation_matrices")
    # histograms
    fig, axs = plt.subplots(2, 4, figsize=(19, 9.0)); fig.subplots_adjust(hspace=0.6, wspace=0.62)
    for ax, c, l in zip(axs.ravel(), FEATURES + ["VED"], "abcdefgh"):
        ax.hist(df[c], bins=30, color="#2874A6", edgecolor="white"); ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.set_xlabel(LAB.get(c, c)); ax.set_ylabel("Count"); panel(ax, l, dx=-0.2)
    save(fig, "FigS_input_distributions")
    # per-alloy violins
    fig, axs = plt.subplots(2, 2, figsize=(15, 11.5)); fig.subplots_adjust(hspace=0.5, wspace=0.42)
    keys = [a[0] for a in ALLOYS]; xl = [f"{a[2]:g}" for a in ALLOYS]
    for ax, (col, ylab, tr), l in zip(axs.ravel(), [("lam", "Cell spacing \u03bb (\u00b5m)", None), ("W", "Melt-pool width W (\u00b5m)", None),
                                                    ("LOF", "Lack-of-fusion area (%)", None), ("Tdot", "Mushy-zone cooling rate (K/s)", "log")], "abcd"):
        data = [alloy_df.loc[alloy_df.key == k, col].values for k in keys]
        vp = ax.violinplot(data, showmedians=True, showextrema=False, widths=0.85)
        for b, c in zip(vp["bodies"], ALLOY_COLORS):
            b.set_facecolor(c); b.set_alpha(0.8); b.set_edgecolor("#222222")
        vp["cmedians"].set_color("#111111"); vp["cmedians"].set_linewidth(2.4)
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(xl); ax.set_xlabel("Si content (wt.%), 0.4 wt.% Mg"); ax.set_ylabel(ylab)
        if tr == "log":
            ax.set_yscale("log"); ax.set_ylim(2e5, 2e7)
        panel(ax, l, dx=-0.15)
    save(fig, "FigS_alloywise_distributions")
    # 3-D scatter EDA
    fig = plt.figure(figsize=(16, 7.6)); fig.subplots_adjust(wspace=0.18)
    a1 = fig.add_subplot(1, 2, 1, projection="3d"); s1 = a1.scatter(df.P, df.v, np.log10(df.VED), c=df.lam, cmap="magma_r", s=9, alpha=0.8)
    a1.set_xlabel("P (W)", labelpad=12); a1.set_ylabel("v (mm/s)", labelpad=14); a1.set_zlabel("log$_{10}$ VED", labelpad=6); a1.view_init(22, -58)
    fig.colorbar(s1, ax=a1, shrink=0.65, pad=0.2).set_label("\u03bb (\u00b5m)"); a1.set_title("Process space coloured by \u03bb", pad=6)
    a2 = fig.add_subplot(1, 2, 2, projection="3d"); s2 = a2.scatter(df.Si, df.Mg, df.kou, c=df.TL, cmap="viridis", s=9, alpha=0.8)
    a2.set_xlabel("Si (wt.%)", labelpad=12); a2.set_ylabel("Mg (wt.%)", labelpad=12); a2.set_zlabel("Kou (K)", labelpad=6); a2.view_init(24, -60)
    fig.colorbar(s2, ax=a2, shrink=0.65, pad=0.2).set_label("$T_L$ (K)"); a2.set_title("Composition space coloured by $T_L$", pad=6)
    for a in (a1, a2):
        a.tick_params(labelsize=11)
    save(fig, "FigS_3D_eda_scatter", qa=True)
    # pair plot
    pc = ["P", "v", "VED", "lam", "W", "LOF"]; pl = ["P (W)", "v (mm/s)", "VED", "\u03bb (\u00b5m)", "W (\u00b5m)", "LOF (%)"]
    sub = df.sample(700, random_state=1)
    fig, axs = plt.subplots(6, 6, figsize=(17, 16.5)); fig.subplots_adjust(hspace=0.13, wspace=0.13)
    for i in range(6):
        for j in range(6):
            ax = axs[i, j]
            if i == j:
                bins = np.logspace(np.log10(sub[pc[i]].min()), np.log10(sub[pc[i]].max()), 25) if pc[i] == "VED" else 24
                ax.hist(sub[pc[i]], bins=bins, color="#2874A6", edgecolor="white")
            else:
                ax.scatter(sub[pc[j]], sub[pc[i]], s=6, c="#1F618D", alpha=0.45, rasterized=True, linewidths=0)
            if i == 5:
                ax.set_xlabel(pl[j], fontsize=13)
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel(pl[i], fontsize=13)
            else:
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=10)
            if pc[i] == "VED" or pc[j] == "VED":
                pass
    for i in range(6):
        for j in range(6):
            if pc[j] == "VED": axs[i, j].set_xscale("log")
            if pc[i] == "VED" and i != j: axs[i, j].set_yscale("log")
    save(fig, "FigS_pairplot", qa=False)


# ================================================================= Fig. 8  model comparison
def fig_model_comparison(comp):
    apply_style()
    order = ["Ridge (poly-2)", "kNN", "SVR (RBF)", "MLP", "Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost", "XGBoost-PI"]
    tg = list(TARGETS.keys())
    def mat(col):
        return np.array([[comp[t].set_index("model").loc[m, col] for t in tg] for m in order])
    fig, axs = plt.subplots(2, 2, figsize=(14.6, 12.8)); fig.subplots_adjust(hspace=0.5, wspace=0.52)
    for ax, col, ttl, l in [(axs[0, 0], "test_R2", "Hold-out R$^2$ (20% random split)", "a"), (axs[0, 1], "ood_R2", "Range-extrapolation R$^2$", "b")]:
        M = mat(col)
        shown = np.clip(M, 0, 1)
        im = ax.imshow(shown, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
        ax.set_xticks(range(5)); ax.set_xticklabels([TSHORT[t] for t in tg]); ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=12)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.3f}" if M[i, j] > -9.99 else "<-9", ha="center", va="center", fontsize=11,
                        color="white" if shown[i, j] > 0.6 else "#111111")
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03).set_label("R$^2$ (clipped at 0)")
        ax.set_title(ttl, pad=14); panel(ax, l, dx=-0.5 if l == "a" else -0.1)
    ax = axs[1, 0]
    c = comp["lam"].set_index("model").loc[order]
    y = np.arange(len(order))[::-1]
    ax.barh(y, c.cv_R2, xerr=c.cv_R2_sd, color="#2874A6", edgecolor="#222222", capsize=4, error_kw=dict(lw=1.8))
    for yi, v_, s_ in zip(y, c.cv_R2, c.cv_R2_sd):
        ax.text(min(v_ + s_ + 0.004, 1.085), yi, f"{v_:.3f}", va="center", ha="left", fontsize=11.5)
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=12); ax.set_xlim(0.88, 1.12); ax.set_xticks([0.9, 0.95, 1.0])
    ax.set_xlabel("5-fold CV R$^2$ for \u03bb (mean \u00b1 SD)"); ax.set_title("Cross-validated accuracy for \u03bb", pad=14); panel(ax, "c", dx=-0.5)
    ax = axs[1, 1]
    c2 = comp["LOF"].set_index("model").loc[order]
    ax.barh(y, c2.fit_s, color="#B9770E", edgecolor="#222222")
    ax.set_xscale("log"); ax.set_xlim(0.01, 600)
    for yi, v_ in zip(y, c2.fit_s):
        ax.text(v_ * 1.25, yi, f"{v_:.1f} s", va="center", ha="left", fontsize=11.5)
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=12); ax.set_xlabel("Wall-clock time of the full protocol (s)")
    ax.set_title("Computational cost (LOF target)", pad=14); panel(ax, "d", dx=-0.5)
    save(fig, "Fig08_model_comparison")


# ================================================================= Fig. 9  parity
def fig_parity(finals, df):
    apply_style()
    tg = list(TARGETS.keys())
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 11.8)); fig.subplots_adjust(hspace=0.62, wspace=0.34)
    for ax, t, l in zip(axs.ravel()[:5], tg, "abcde"):
        f = finals[t]
        ax.scatter(f["y_te"], f["p_te"], s=14, c="#2874A6", alpha=0.65, rasterized=True, label="Hold-out", linewidths=0)
        ax.scatter(f["y_ood"], f["p_ood"], s=14, c="#C0392B", alpha=0.35, rasterized=True, label="Range-extrapolation", linewidths=0, marker="^")
        lo = min(f["y_te"].min(), f["y_ood"].min(), f["p_te"].min()); hi = max(f["y_te"].max(), f["y_ood"].max(), f["p_te"].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.8, label="y = x")
        ax.set_xlabel(f"Simulated {TLAB[t]}"); ax.set_ylabel("Predicted")
        ax.set_title(f"{TSHORT[t]}: R$^2$ = {f['m_te']['R2']:.3f}", pad=14); panel(ax, l, dx=-0.2)
        if t == "LOF":
            ax.set_xlim(-2, hi * 1.03); ax.set_ylim(-2, hi * 1.03)
        if l == "a":
            h, lb = ax.get_legend_handles_labels()
        ax.tick_params(labelsize=11.5)
    ax = axs[1, 2]; ax.axis("off")
    rows = [(TSHORT[t], finals[t]["m_te"]["R2"], finals[t]["m_te"]["RMSE"], finals[t]["m_ood"]["R2"]) for t in tg]
    ax.text(0.0, 0.98, "Final XGBoost models", fontsize=15, fontweight="bold", va="top", transform=ax.transAxes)
    for xx, tx in ((0.0, "Target"), (0.24, "R$^2$"), (0.45, "RMSE"), (0.7, "R$^2$ (extrap.)")):
        ax.text(xx, 0.88, tx, fontsize=13, va="top", transform=ax.transAxes)
    for i, (n, r2, rm, ro) in enumerate(rows):
        ax.text(0.0, 0.76 - i * 0.13, f"{n}", fontsize=13, va="top", transform=ax.transAxes)
        ax.text(0.24, 0.76 - i * 0.13, f"{r2:.3f}", fontsize=13, va="top", transform=ax.transAxes)
        ax.text(0.45, 0.76 - i * 0.13, f"{rm:.3g}", fontsize=13, va="top", transform=ax.transAxes)
        ax.text(0.7, 0.76 - i * 0.13, f"{ro:.3f}", fontsize=13, va="top", transform=ax.transAxes)
    panel(ax, "f", dx=0.0, dy=1.02)
    fig.legend(h, lb, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.03))
    save(fig, "Fig09_parity_plots")


# ================================================================= SHAP
def beeswarm(fig, ax, sv, X, names, max_display=10, rng=0):
    order = np.argsort(np.abs(sv).mean(0))[::-1][:max_display][::-1]
    for row, j in enumerate(order):
        s = sv[:, j]; x = X.iloc[:, j].values
        lo, hi = np.percentile(x, [5, 95]); c = np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)
        bins = np.linspace(s.min(), s.max() + 1e-12, 40); idx = np.digitize(s, bins)
        dens = np.bincount(idx)[idx]; dens = dens / dens.max()
        jit = (np.random.RandomState(rng + j).rand(len(s)) - 0.5) * 2 * 0.42 * dens
        ax.scatter(s, row + jit, c=c, cmap="coolwarm", vmin=0, vmax=1, s=9, alpha=0.85, rasterized=True, linewidths=0)
        ax.axhline(row, color="#E5E5E5", lw=0.8, zorder=0)
    ax.axvline(0, color="#333333", lw=1.4)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LAB.get(names[j], names[j]) for j in order]); ax.set_ylim(-0.7, len(order) - 0.3)
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), cmap="coolwarm"), ax=ax, fraction=0.05, pad=0.03, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"]); cb.set_label("Feature value")
    ax.grid(False)


def shap_bar(ax, sv, names, max_display=10, color="#2874A6"):
    m = np.abs(sv).mean(0); order = np.argsort(m)[::-1][:max_display][::-1]
    ax.barh(range(len(order)), m[order], color=color, edgecolor="#222222")
    for i, j in enumerate(order):
        ax.text(m[order].max() * 0.015 + m[j], i, f"{m[j]:.3g}", va="center", ha="left", fontsize=11.5)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LAB.get(names[j], names[j]) for j in order])
    ax.set_xlim(0, m[order].max() * 1.22)


def dependence(fig, ax, sv, X, names, j, k=None):
    x = X.iloc[:, j].values; s = sv[:, j]
    if k is None:
        res = s - np.polyval(np.polyfit(x, s, 3), x)
        cor = [abs(np.corrcoef(res, X.iloc[:, c].values)[0, 1]) if c != j and X.iloc[:, c].std() > 0 else 0 for c in range(X.shape[1])]
        k = int(np.argmax(cor))
    sc = ax.scatter(x, s, c=X.iloc[:, k].values, cmap="viridis", s=12, alpha=0.8, rasterized=True, linewidths=0)
    fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03).set_label(LAB.get(names[k], names[k]))
    ax.axhline(0, color="#333333", lw=1.2); ax.set_xlabel(LAB.get(names[j], names[j]))


def fig_shap_target(shaps, finals, target):
    apply_style()
    S = shaps[target]; names = list(S["X"].columns); sv = S["sv"]
    fig, axs = plt.subplots(2, 2, figsize=(14.4, 12.2)); fig.subplots_adjust(hspace=0.5, wspace=0.55)
    beeswarm(fig, axs[0, 0], sv, S["X"], names); axs[0, 0].set_xlabel("SHAP value"); axs[0, 0].set_title("SHAP summary", pad=14); panel(axs[0, 0], "a", dx=-0.4)
    shap_bar(axs[0, 1], sv, names); axs[0, 1].set_xlabel("Mean |SHAP value|"); axs[0, 1].set_title("Global importance", pad=14); panel(axs[0, 1], "b", dx=-0.4)
    top = np.argsort(np.abs(sv).mean(0))[::-1]
    for ax, j, l in zip((axs[1, 0], axs[1, 1]), top[:2], "cd"):
        dependence(fig, ax, sv, S["X"], names, int(j)); ax.set_ylabel("SHAP value"); ax.set_title(f"Dependence: {LAB.get(names[int(j)], names[int(j)])}", pad=14); panel(ax, l, dx=-0.2)
    fig.suptitle(f"Target: {TLAB[target]}", fontsize=16, fontweight="bold", y=0.955)
    save(fig, f"FigS_shap_{target}")


def fig_shap_main(shaps, finals, curves):
    apply_style()
    fig, axs = plt.subplots(2, 2, figsize=(15.6, 12.8)); fig.subplots_adjust(hspace=0.52, wspace=0.85)
    for ax, t, l in ((axs[0, 0], "lam", "a"), (axs[0, 1], "LOF", "b")):
        S = shaps[t]; beeswarm(fig, ax, S["sv"], S["X"], list(S["X"].columns)); ax.set_xlabel("SHAP value" + (" (log1p of LOF %)" if t == "LOF" else " (\u00b5m)"))
        ax.set_title(f"SHAP summary: {TSHORT[t]}", pad=14); panel(ax, l, dx=-0.42)
    allf = list(dict.fromkeys(FEATURES + mlkit.PHYS))
    M = np.full((len(allf), 5), np.nan)
    for j, t in enumerate(TARGETS):
        S = shaps[t]; m = np.abs(S["sv"]).mean(0); m = m / m.sum() * 100
        for n, v in zip(S["X"].columns, m):
            M[allf.index(n), j] = v
    ax = axs[1, 0]; im = ax.imshow(M, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(5)); ax.set_xticklabels([TSHORT[t] for t in TARGETS]); ax.set_yticks(range(len(allf))); ax.set_yticklabels([LAB.get(a, a) for a in allf])
    for i in range(len(allf)):
        for j in range(5):
            if np.isnan(M[i, j]):
                ax.text(j, i, "\u2013", ha="center", va="center", fontsize=13)
            else:
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=12, color="white" if M[i, j] > 55 else "#111111")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03).set_label("Share of mean |SHAP| (%)")
    ax.set_title("Feature share per target", pad=14); panel(ax, "c", dx=-0.42)
    # waterfall: AlSi10Mg, reference process
    ax = axs[1, 1]
    f = finals["lam"]; X1 = mlkit.design(ref_frame(1), f["fset"])
    sv1, base, _ = mlkit.shap_values(f["model"], X1); sv1 = sv1[0]
    names = list(X1.columns); order = np.argsort(np.abs(sv1))[::-1]
    cum = base; yv = np.arange(len(order))[::-1]
    for y_, j in zip(yv, order):
        c = "#C0392B" if sv1[j] > 0 else "#2874A6"
        ax.barh(y_, sv1[j], left=cum, color=c, edgecolor="#222222")
        xend = cum + sv1[j]
        ax.text(max(cum, xend) + 0.004, y_, f"{sv1[j]:+.3f}", va="center", ha="left", fontsize=11.5)
        cum = xend
    ax.axvline(base, color="#555555", ls=":", lw=1.6); ax.axvline(cum, color="#111111", ls="--", lw=1.6)
    ax.set_yticks(yv); ax.set_yticklabels([f"{LAB.get(names[j], names[j])} = {X1.iloc[0, j]:.4g}" for j in order], fontsize=11.5)
    lo = min(base, cum) - 0.09; hi = max(base, cum) + 0.2; ax.set_xlim(lo, hi)
    ax.set_xlabel("Predicted \u03bb (\u00b5m)"); ax.set_title(f"AlSi10Mg case: E[f] = {base:.3f}, f(x) = {cum:.3f} \u00b5m", pad=14); panel(ax, "d", dx=-0.62)
    save(fig, "Fig10_shap_analysis")
    return dict(base=float(base), pred=float(cum), contrib={names[j]: float(sv1[j]) for j in order})


def fig_shap_interactions(shaps):
    apply_style()
    fig, axs = plt.subplots(2, 3, figsize=(19.5, 13.5)); fig.subplots_adjust(hspace=0.75, wspace=0.6)
    for ax, t, l in zip(axs.ravel(), TARGETS, "abcde"):
        S = shaps[t]; I = np.abs(S["inter"]).mean(0); names = [LAB.get(n, n) for n in S["X"].columns]
        np.fill_diagonal(I, 0)
        im = ax.imshow(I, cmap="Purples"); ax.grid(False)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, ha="center", fontsize=10.5)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=10.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Mean |interaction|")
        ax.set_title(f"{TSHORT[t]} (off-diagonal)", pad=14); panel(ax, l, dx=-0.25)
    axs.ravel()[5].axis("off")
    save(fig, "FigS_shap_interactions")


# ================================================================= diagnostics
def fig_residuals(finals):
    apply_style()
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 11.5)); fig.subplots_adjust(hspace=0.6, wspace=0.36)
    allr = []
    for ax, t, l in zip(axs.ravel()[:5], TARGETS, "abcde"):
        f = finals[t]; r = f["p_te"] - f["y_te"]; allr.append(r / f["y_te"].std())
        ax.scatter(f["p_te"], r, s=12, c="#2874A6", alpha=0.6, rasterized=True, linewidths=0); ax.axhline(0, color="k", lw=1.6)
        ax.set_xlabel(f"Predicted {TSHORT[t]}"); ax.set_ylabel("Residual"); ax.set_title(f"{TSHORT[t]}", pad=14); panel(ax, l, dx=-0.2)
    ax = axs[1, 2]; ax.hist(np.concatenate(allr), bins=50, color="#7D3C98", edgecolor="white")
    ax.set_xlabel("Residual / SD of target"); ax.set_ylabel("Count"); ax.set_title("Standardised residuals, all targets", pad=14); panel(ax, "f", dx=-0.2)
    save(fig, "FigS_residual_diagnostics")


def fig_learning_curves(df, finals):
    apply_style()
    fig, axs = plt.subplots(2, 3, figsize=(17.5, 11.5)); fig.subplots_adjust(hspace=0.62, wspace=0.36)
    for ax, t, l in zip(axs.ravel()[:5], TARGETS, "abcde"):
        sizes, trs, vas = pipeline.learning_curve_cached(df, t, finals[t]["model"], fset=finals[t]["fset"])
        for arr, c, lab in ((trs, "#C0392B", "Training"), (vas, "#2874A6", "Cross-validation")):
            ax.plot(sizes, arr.mean(1), "-o", color=c, label=lab); ax.fill_between(sizes, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1), color=c, alpha=0.2)
        ax.set_xlabel("Training samples"); ax.set_ylabel("R$^2$"); ax.set_title(TSHORT[t], pad=14); panel(ax, l, dx=-0.2)
        if l == "a":
            h, lb = ax.get_legend_handles_labels()
    axs.ravel()[5].axis("off")
    fig.legend(h, lb, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.03))
    save(fig, "FigS_learning_curves")


# ================================================================= Fig. 11  3-D predictions
def fig_surfaces_3d(finals):
    apply_style()
    fig = plt.figure(figsize=(16.5, 13.4)); fig.subplots_adjust(hspace=0.22, wspace=0.12)
    Pg, vg = np.linspace(100, 400, 45), np.linspace(400, 2000, 45)
    PP, VV, g = _grid_df(10.0, 0.4, Pg, vg, REF_PROC["h"], REF_PROC["t"], REF_PROC["T0"])
    def surf(ax, X, Y, Z, cm, xl, yl, zl, ttl, view, lab):
        s = ax.plot_surface(X, Y, Z, cmap=cm, linewidth=0, antialiased=True, alpha=0.96)
        ax.set_xlabel(xl, labelpad=14); ax.set_ylabel(yl, labelpad=14); ax.set_zlabel(zl, labelpad=14, rotation=90); ax.view_init(*view)
        ax.tick_params(labelsize=11); ax.set_title(f"({lab}) {ttl}", pad=4)
        cb = fig.colorbar(s, ax=ax, shrink=0.62, pad=0.16); cb.set_label(zl)
    a = fig.add_subplot(2, 2, 1, projection="3d"); surf(a, PP, VV, predict(finals["lam"], g).reshape(PP.shape), "magma_r", "P (W)", "v (mm/s)", "\u03bb (\u00b5m)", "ML cell spacing, AlSi10Mg", (24, -128), "a")
    a = fig.add_subplot(2, 2, 2, projection="3d"); surf(a, PP, VV, np.minimum(predict(finals["LOF"], g).reshape(PP.shape), 40), "Reds", "P (W)", "v (mm/s)", "LOF (%)", "ML lack-of-fusion area, AlSi10Mg", (24, -128), "b")
    Sg, Mg_ = np.linspace(0.5, 14, 40), np.linspace(0.1, 1.0, 30); SS, MM = np.meshgrid(Sg, Mg_)
    gc = ref_frame(SS.size, Si=SS.ravel(), Mg=MM.ravel())
    a = fig.add_subplot(2, 2, 3, projection="3d"); surf(a, SS, MM, predict(finals["kou"], gc).reshape(SS.shape), "YlOrRd", "Si (wt.%)", "Mg (wt.%)", "Kou (K)", "ML Kou index over composition", (26, -58), "c")
    hg, tg_ = np.linspace(50, 180, 40), np.linspace(20, 80, 40); HH, TT = np.meshgrid(hg, tg_)
    gh = ref_frame(HH.size, h=HH.ravel(), t=TT.ravel(), P=200.0, v=1200.0)
    a = fig.add_subplot(2, 2, 4, projection="3d"); surf(a, HH, TT, np.minimum(predict(finals["LOF"], gh).reshape(HH.shape), 40), "Reds", "h (\u00b5m)", "t (\u00b5m)", "LOF (%)", "LOF versus h and t (P = 200 W, v = 1200 mm/s)", (24, -50), "d")
    save(fig, "Fig11_3D_ml_predictions")


# ================================================================= Fig. 12  process windows per alloy
def fig_process_windows(finals, curves, lof_limit=1.0, name="Fig12_process_windows_per_alloy"):
    apply_style()
    Pg, vg = np.linspace(100, 400, 70), np.linspace(400, 2000, 70)
    fig, axs = plt.subplots(4, 2, figsize=(13.8, 21.5)); fig.subplots_adjust(hspace=0.62, wspace=0.34, right=0.86)
    zmax = 0.78
    out = {}
    for ax, (k, lab, si, mg), l in zip(axs.ravel(), ALLOYS, "abcdefgh"):
        PP, VV, g = _grid_df(si, mg, Pg, vg, REF_PROC["h"], REF_PROC["t"], REF_PROC["T0"])
        lam = predict(finals["lam"], g).reshape(PP.shape); lof = predict(finals["LOF"], g).reshape(PP.shape)
        kou = float(predict(finals["kou"], ref_frame(1, Si=si, Mg=mg))[0])
        cf = ax.contourf(PP, VV, lam, levels=np.linspace(0.2, zmax, 15), cmap="magma_r", extend="both")
        ax.contourf(PP, VV, lof, levels=[lof_limit, 1e4], colors="none", hatches=["///"])
        ax.contour(PP, VV, lof, levels=[lof_limit], colors="black", linewidths=2.4)
        ved = thermal.ved(PP, VV, REF_PROC["h"], REF_PROC["t"])
        for lv, ls in zip(HYER_VED_WINDOW, ("--", "-")):
            ax.contour(PP, VV, ved, levels=[lv], colors="white", linewidths=2.2, linestyles=ls)
        ax.set_xlabel("P (W)"); ax.set_ylabel("v (mm/s)")
        ax.set_title(f"{lab}", pad=26); ax.text(0.5, 1.02, f"Kou = {kou:.0f} K", transform=ax.transAxes, ha="center", va="bottom", fontsize=12.5,
                                                color="#B22222" if kou > 400 else "#145A32")
        panel(ax, l, dx=-0.17, dy=1.1)
        out[k] = dict(frac_dense=float((lof <= lof_limit).mean()), kou=kou)
    cax = fig.add_axes([0.89, 0.25, 0.022, 0.5]); fig.colorbar(cf, cax=cax).set_label("Predicted \u03bb (\u00b5m)")
    hs = [Patch(fc="white", ec="black", hatch="///", label=f"LOF > {lof_limit:g}% (ML)"), Line2D([0], [0], color="black", lw=2.4, label=f"LOF = {lof_limit:g}% contour"),
          Line2D([0], [0], color="#777777", lw=2.2, ls="--", label="VED = 32 J/mm$^3$"), Line2D([0], [0], color="#777777", lw=2.2, label="VED = 54 J/mm$^3$")]
    fig.legend(hs, [h.get_label() for h in hs], loc="lower center", ncol=4, bbox_to_anchor=(0.48, 0.05), title="h = 100 \u00b5m, t = 40 \u00b5m, T$_0$ = 308 K")
    save(fig, name)
    return out


# ================================================================= Fig. 13  validation and sensitivity
def literature_table(curves):
    c = curves[REF_KEY]
    from .config import MOLAR_MASS
    pure = thermo.eq_fractions(0.0001, 0.0001, [940.0, 920.0])  # placeholder to ensure database loads
    rows = []
    # pure Al and eutectic anchors from the database itself
    Tm_al = _pure_Al_melting()
    rows.append(("Tm_Al", Tm_al[0], 0)); rows.append(("Lf_Al", Tm_al[1], 0))
    rows.append(("TE_AlSi", _eutectic_T(), 0))
    rows.append(("TL_10", c["smy"]["TL_eq"] if "TL_eq" in c["smy"] else c["TL_eq"], 0))
    rows.append(("TS_10", c["TS_eq"], 0)); rows.append(("Lf_10", c["tp"]["Lf"], 0))
    ref = {k: (lab, u, val, src, kind) for k, lab, u, val, src, kind in LITERATURE}
    out = []
    for k, calc, _ in rows:
        lab, u, val, src, kind = ref[k]
        out.append(dict(key=k, Quantity=lab, Unit=u, Reference=val, Computed=round(float(calc), 2), Abs_error=round(float(calc) - val, 2),
                        Rel_error_pct=round(100 * (float(calc) - val) / val, 2), Source=src, Kind=kind))
    df = pd.DataFrame(out); df.to_csv(TAB / "Table_literature_comparison.csv", index=False)
    return df


def _pure_Al_melting():
    from pycalphad import equilibrium, variables as v
    T = np.arange(925.0, 942.0, 0.05)
    eq = equilibrium(thermo.load_db(), ["AL", "VA"], ["LIQUID", "FCC_A1"], {v.T: T, v.P: 101325, v.N: 1})
    ph = eq.Phase.values.reshape(len(T), -1); npv = np.nan_to_num(eq.NP.values.reshape(len(T), -1))
    fl = np.where(ph == "LIQUID", npv, 0).sum(1)
    Tm = float(T[np.argmax(fl > 0.5)])
    H = np.asarray(equilibrium(thermo.load_db(), ["AL", "VA"], ["LIQUID", "FCC_A1"], {v.T: [Tm - 0.2, Tm + 0.2], v.P: 101325, v.N: 1}, output="HM").HM.values).ravel()
    return Tm, float((H[1] - H[0]) / 26.982 - 0.0)


def _eutectic_T():
    T = np.arange(845.0, 856.0, 0.05)
    fl = thermo.eq_fractions(12.6, 0.0001, T)["LIQUID"]
    return float(T[np.argmax(fl > 0.999)] - 0.0 if (fl > 0.999).any() else np.nan)


def sensitivity(curves):
    s = curves[REF_KEY]["smy"]; P, v_, T0 = REF_PROC["P"], REF_PROC["v"], REF_PROC["T0"]
    def lam(eta=None, k=None, T0_=T0, A=None, n=None, TL=s["TL"], TS=s["TS"]):
        Td = thermal.cooling_rate_mushy(P, v_, T0_, TL, TS, eta=eta, k=k)
        return float(thermal.spacing(Td, A=A, n=n))
    base = lam()
    cases = [("Absorptivity \u03b7: 0.30 / 0.50", lam(eta=0.30), lam(eta=0.50)),
             ("Conductivity k: \u221220% / +20%", lam(k=MAT["k"] * 0.8), lam(k=MAT["k"] * 1.2)),
             ("Platform T$_0$: 308 / 473 K", lam(T0_=308.15), lam(T0_=473.15)),
             ("Spacing law: Takata / Leis", lam(A=SPACING_ALT["A"], n=SPACING_ALT["n"]), lam(A=SPACING_ALT2["A"], n=SPACING_ALT2["n"])),
             ("Mushy range: T$_S$ = 831 K (lit.) vs Scheil", lam(TS=831.0), base)]
    return base, [(n, 100 * (a / base - 1), 100 * (b / base - 1)) for n, a, b in cases]


def fig_validation(curves, finals, df):
    apply_style()
    lt = literature_table(curves)
    fig, axs = plt.subplots(2, 2, figsize=(14.6, 12.6)); fig.subplots_adjust(hspace=0.58, wspace=0.7)
    ax = axs[0, 0]; y = np.arange(len(lt))[::-1]
    col = ["#7F8C8D" if k == "anchor" else "#C0392B" for k in lt.Kind]
    ax.barh(y, lt.Rel_error_pct.abs(), color=col, edgecolor="#222222")
    xm = max(lt.Rel_error_pct.abs().max(), 1)
    for yi, r, a, u in zip(y, lt.Rel_error_pct, lt.Abs_error, lt.Unit):
        ax.text(abs(r) + xm * 0.03, yi, f"{a:+.1f} {u} ({r:+.1f}%)", va="center", ha="left", fontsize=11)
    short = ["Al $T_m$", "Al $L_f$", "Eutectic $T$", "AlSi10Mg $T_L$", "AlSi10Mg $T_S$", "AlSi10Mg $L_f$"]
    ax.set_yticks(y); ax.set_yticklabels(short); ax.set_xlim(0, xm * 2.2); ax.set_xlabel("|Relative error| (%)")
    ax.set_title("Thermodynamic checks against literature", pad=14)
    legend_below(ax, [Patch(fc="#7F8C8D", ec="k"), Patch(fc="#C0392B", ec="k")], ["Calibration anchor", "Independent check"], ncol=1, gap=0.2); panel(ax, "a", dx=-0.38)
    ax = axs[0, 1]
    Tg = np.logspace(5, 7, 100)
    ax.loglog(Tg, thermal.spacing(Tg), color="#1F618D", label="Tang et al. ($A$=43, $n$=0.32)")
    ax.loglog(Tg, thermal.spacing(Tg, **SPACING_ALT), color="#C0392B", ls="--", label="Takata et al. ($A$=38.4, $n$=0.33)")
    ax.loglog(Tg, thermal.spacing(Tg, **SPACING_ALT2), color="#117A65", ls="-.", label="Leis et al. ($A$=165, $n$=0.40)")
    ax.axvspan(df.Tdot.min(), df.Tdot.max(), color="#F5B041", alpha=0.3, zorder=0, label="Range spanned by the dataset")
    ax.set_xlabel("Mushy-zone cooling rate (K/s)"); ax.set_ylabel("Cell spacing \u03bb (\u00b5m)"); ax.set_title("Spacing\u2013cooling-rate laws", pad=14)
    legend_below(ax, ncol=1, gap=0.2); panel(ax, "b", dx=-0.2)
    ax = axs[1, 0]
    base, cases = sensitivity(curves); y = np.arange(len(cases))[::-1]
    for yi, (n, a, b) in zip(y, cases):
        lo, hi = min(a, b), max(a, b)
        ax.barh(yi, hi - lo, left=lo, color="#2874A6", edgecolor="#222222", height=0.55)
        ax.text(hi + 1.2, yi, f"{a:+.0f}% / {b:+.0f}%", va="center", ha="left", fontsize=11)
    ax.axvline(0, color="k", lw=1.6)
    ax.set_yticks(y); ax.set_yticklabels([c[0] for c in cases], fontsize=11); ax.set_xlim(-45, 70)
    ax.set_xlabel(f"Change in \u03bb (%) from {base:.3f} \u00b5m (reference)"); ax.set_title("One-at-a-time sensitivity of \u03bb", pad=14); panel(ax, "c", dx=-0.95)
    ax = axs[1, 1]
    tg = list(TARGETS); x = np.arange(len(tg)); w = 0.38
    a = [finals[t]["m_te"]["R2"] for t in tg]; b = [finals[t]["m_ood"]["R2"] for t in tg]
    ax.bar(x - w / 2, a, w, color="#2874A6", edgecolor="#222222", label="Hold-out"); ax.bar(x + w / 2, b, w, color="#C0392B", edgecolor="#222222", label="Range-extrapolation")
    for xi, v_ in zip(x - w / 2, a): ax.text(xi, v_ + 0.012, f"{v_:.2f}", ha="center", va="bottom", fontsize=10.5, rotation=90)
    for xi, v_ in zip(x + w / 2, b): ax.text(xi, v_ + 0.012, f"{v_:.2f}", ha="center", va="bottom", fontsize=10.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([TSHORT[t] for t in tg]); ax.set_ylim(0.6, 1.2); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_ylabel("R$^2$")
    ax.set_title("Interpolation versus extrapolation", pad=14); legend_below(ax, ncol=2, gap=0.2); panel(ax, "d", dx=-0.2)
    save(fig, "Fig13_validation_and_sensitivity")
    return lt, base, cases
