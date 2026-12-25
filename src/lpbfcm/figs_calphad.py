"""Figures and tables derived from the CALPHAD layer."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pycalphad import binplot, variables as v
from . import thermo, dataset
from .config import ALLOYS, ALLOY_COLORS, REF_KEY, P_ATM, COMPS, PHASES, TAB
from .style import apply_style, save, panel, legend_below, legend_right, pad_limits

PHC = {"LIQUID": "#C0392B", "FCC_A1": "#1F618D", "DIAMOND_A4": "#1E8449", "MG2SI": "#7D3C98"}
PHL = {"LIQUID": "Liquid", "FCC_A1": r"$\alpha$-Al (FCC_A1)", "DIAMOND_A4": "Si (DIAMOND_A4)", "MG2SI": r"Mg$_2$Si"}
K = lambda T: T - 273.15


def _tab(df, name, caption):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.caption.txt").write_text(caption, encoding="utf-8")
    return df


# =============================================================== Fig. 2  phase diagrams
def fig_phase_diagrams(curves):
    apply_style()
    ref = curves[REF_KEY]
    xs0, xm0, _ = thermo.wt_to_x(10.0, 0.4)
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 11.6))
    fig.subplots_adjust(hspace=0.62, wspace=0.28)
    # (a) binary Al-Si
    ax = axs[0, 0]
    binplot(thermo.load_db(), ["AL", "SI", "VA"], ["LIQUID", "FCC_A1", "DIAMOND_A4"],
            {v.X("SI"): (0.0, 0.30, 0.005), v.T: (700, 1150, 5), v.P: P_ATM, v.N: 1},
            plot_kwargs={"ax": ax})
    if ax.get_legend():
        ax.get_legend().remove()
    ax.axvline(xs0, color="#B22222", ls="--", lw=2.4, label=f"AlSi10Mg ({xs0 * 100:.1f} at.% Si)")
    ax.axhline(850.15, color="#1F618D", ls=":", lw=2.2, label="Eutectic, 850.15 K")
    ax.scatter([0.122], [850.15], s=80, color="#1F618D", zorder=6, label="Eutectic point")
    ax.set_xlim(0, 0.30); ax.set_ylim(700, 1150)
    for xt, yt, tx in [(0.075, 1060, "Liquid"), (0.215, 780, r"Liquid-free: $\alpha$-Al + Si"), (0.045, 905, r"L + $\alpha$"), (0.215, 1000, "L + Si")]:
        ax.text(xt, yt, tx, ha="center", va="center", fontsize=12.5, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_xlabel("Si mole fraction, $X_{\\mathrm{Si}}$"); ax.set_ylabel("Temperature (K)")
    ax.set_title("Al\u2013Si binary equilibrium diagram", pad=14)
    legend_below(ax, ncol=1, gap=0.17); panel(ax, "a", dx=-0.13)
    # (b) isopleth at 0.4 wt.% Mg
    ax = axs[0, 1]
    w_si = np.linspace(0.5, 15.0, 70); T = np.linspace(780, 945, 120)
    fld = np.zeros((len(T), len(w_si)))
    for j, w in enumerate(w_si):
        f = thermo.eq_fractions(w, 0.4, T)
        L, A, S, M = (f[p] > 1e-4 for p in ("LIQUID", "FCC_A1", "DIAMOND_A4", "MG2SI"))
        fld[:, j] = np.select([L & ~A & ~S, L & A & ~S, L & S & ~A, L & A & S, ~L & ~M, ~L & M],
                              [0, 1, 2, 3, 4, 5], 6)
    cols = ["#FDEDEC", "#D6EAF8", "#FCF3CF", "#E8DAEF", "#D5F5E3", "#A9DFBF", "#F2F3F4"]
    ax.contourf(w_si, T, fld, levels=np.arange(-0.5, 7.5, 1), colors=cols)
    ax.contour(w_si, T, fld, levels=np.arange(0.5, 6.5, 1), colors="#222222", linewidths=1.2)
    ax.axvline(10.0, color="#B22222", ls="--", lw=2.4)
    ax.set_xlabel("Si content, $w_{\\mathrm{Si}}$ (wt.%)"); ax.set_ylabel("Temperature (K)")
    ax.set_title("Al\u2013Si\u20130.4 wt.% Mg isopleth", pad=14)
    names = ["L", r"L + $\alpha$", "L + Si", r"L + $\alpha$ + Si", r"$\alpha$ + Si",
             r"$\alpha$ + Si + Mg$_2$Si", "other"]
    present = sorted(set(np.unique(fld).astype(int)))
    hs = [Patch(fc=cols[i], ec="#222222", label=names[i]) for i in present]
    hs.append(Line2D([0], [0], color="#B22222", ls="--", lw=2.4, label="AlSi10Mg"))
    legend_below(ax, hs, [h.get_label() for h in hs], ncol=2, gap=0.17); panel(ax, "b", dx=-0.13)
    # (c) step diagram
    ax = axs[1, 0]
    Ts = np.linspace(430, 950, 261)
    f = thermo.eq_fractions(10.0, 0.4, Ts)
    for p in PHASES:
        ax.plot(Ts, f[p], color=PHC[p], label=PHL[p])
    for Tht, tag in [(433.15, "DA"), (573.15, "SR"), (803.15, "T6")]:
        ax.axvline(Tht, color="#555555", ls=":", lw=1.8)
        ax.text(Tht, 1.02, tag, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=12)
    ax.set_xlim(400, 950); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Temperature (K)"); ax.set_ylabel("Equilibrium phase mole fraction")
    ax.set_title("AlSi10Mg equilibrium step diagram", pad=30)
    legend_below(ax, ncol=2, gap=0.17); panel(ax, "c", dx=-0.13)
    # (d) heat-treatment table as annotated heat-map
    ax = axs[1, 1]
    states = [("DA 160 \u00b0C", 433.15), ("SR 300 \u00b0C", 573.15), ("T6 530 \u00b0C", 803.15),
              ("572 \u00b0C", 845.15), ("585 \u00b0C", 858.15), ("650 \u00b0C", 923.15)]
    mat = np.array([[thermo.eq_fractions(10, 0.4, Tv)[p][0] * 100 for p in PHASES] for _, Tv in states])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(["Liquid", r"$\alpha$-Al", "Si", r"Mg$_2$Si"])
    ax.set_yticks(range(len(states))); ax.set_yticklabels([s for s, _ in states])
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=13,
                    color="white" if mat[i, j] > 55 else "#111111")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.set_label("mol.%")
    ax.set_title("Phase amounts at processing states (mol.%)", pad=14); panel(ax, "d", dx=-0.2)
    save(fig, "Fig02_equilibrium_phase_diagrams")
    rows = []
    for (s, Tv), p in zip(states, mat):
        rows.append({"State": s, "T (K)": round(Tv, 2), "Liquid (mol.%)": round(p[0], 2), "alpha-Al (mol.%)": round(p[1], 2),
                     "Si (mol.%)": round(p[2], 2), "Mg2Si (mol.%)": round(p[3], 2)})
    return _tab(pd.DataFrame(rows), "Table_equilibrium_states",
                "Equilibrium phase amounts of AlSi10Mg at post-process heat-treatment and melt-pool temperatures.")


# =============================================================== Fig. 3  Gibbs energy
def fig_gibbs(curves):
    apply_style()
    xs0, xm0, _ = thermo.wt_to_x(10.0, 0.4)
    xg = np.linspace(0.001, 0.30, 80)
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 11.4))
    fig.subplots_adjust(hspace=0.55, wspace=0.28)
    ax = axs[0, 0]
    for ph, c, lab in [("LIQUID", PHC["LIQUID"], "Liquid"), ("FCC_A1", PHC["FCC_A1"], r"$\alpha$-Al")]:
        x, g = thermo.gm_curve(ph, 850.15); ax.plot(x, g, color=c, label=lab)
    ma, ms = thermo.binary_eq_mu(0.122, 850.15)
    ax.plot(xg, (1 - xg) * ma + xg * ms, "k--", lw=2.2, label="Eutectic common tangent")
    ax.axvline(xs0, color="#1E8449", ls=":", lw=2.4, label="AlSi10Mg")
    ax.set_xlabel("Si mole fraction, $X_{\\mathrm{Si}}$"); ax.set_ylabel("$G_m$ (kJ/mol)")
    ax.set_title("Molar Gibbs energy at 850.15 K", pad=14); ax.set_xlim(0, 0.30)
    legend_below(ax, ncol=2, gap=0.17); panel(ax, "a", dx=-0.13)
    ax = axs[0, 1]
    Tm = np.linspace(760, 920, 81); mu = thermo.eq_mu(10, 0.4, Tm)
    for e, c in zip(("AL", "SI", "MG"), ("#1F618D", "#1E8449", "#7D3C98")):
        ax.plot(Tm, mu[e], color=c, label=f"$\\mu_{{\\mathrm{{{e.capitalize()}}}}}$")
    ax.axvline(867.0, color="#C0392B", ls="--", lw=2.2, label="$T_L$")
    ax.axvline(curves[REF_KEY]["smy"]["TS"], color="#555555", ls=":", lw=2.2, label="Scheil $T_S$")
    ax.set_xlabel("Temperature (K)"); ax.set_ylabel("Chemical potential (kJ/mol)")
    ax.set_title("AlSi10Mg chemical potentials", pad=14); ax.set_xlim(760, 920)
    legend_below(ax, ncol=3, gap=0.17); panel(ax, "b", dx=-0.13)
    ax = axs[1, 0]
    for Tv, c in zip((900.0, 867.0, 840.0), ("#922B21", "#1F618D", "#117A65")):
        x, g = thermo.gm_curve("LIQUID", Tv); xf, gf = thermo.gm_curve("FCC_A1", Tv)
        ax.plot(x, g, color=c, ls="-", label=f"Liquid, {Tv:.0f} K"); ax.plot(xf, gf, color=c, ls="--", label=f"FCC, {Tv:.0f} K")
    ax.axvline(xs0, color="k", ls=":", lw=2.0)
    ax.set_xlim(0, 0.30); ax.set_xlabel("Si mole fraction, $X_{\\mathrm{Si}}$"); ax.set_ylabel("$G_m$ (kJ/mol)")
    ax.set_title("$G_m$ curves at three temperatures", pad=14)
    legend_below(ax, ncol=2, gap=0.17); panel(ax, "c", dx=-0.13)
    ax = axs[1, 1]
    tp = curves[REF_KEY]["tp"]
    l1, = ax.plot(tp["T"], tp["h"], color="#1F618D", label="Enthalpy $h(T)$ (left)")
    ax.set_xlabel("Temperature (K)"); ax.set_ylabel("Specific enthalpy (kJ/kg)", color="#1F618D")
    ax.tick_params(axis="y", labelcolor="#1F618D")
    ax2 = ax.twinx(); ax2.grid(False)
    l2, = ax2.plot(tp["T"], tp["cp"], color="#C0392B", ls="--", label="Apparent $c_p$ (right)")
    ax2.set_ylabel("Apparent $c_p$ (kJ kg$^{-1}$ K$^{-1}$)", color="#C0392B"); ax2.tick_params(axis="y", labelcolor="#C0392B")
    ax2.set_ylim(0, max(12, float(np.max(tp["cp"])) * 1.05))
    ax.set_title(f"Latent-heat release (computed $L_f$ = {tp['Lf']:.0f} kJ/kg)", pad=14)
    legend_below(ax, [l1, l2], [l1.get_label(), l2.get_label()], ncol=1, gap=0.17); panel(ax, "d", dx=-0.15)
    save(fig, "Fig03_gibbs_chemical_potentials")


# =============================================================== Fig. 4  Scheil vs equilibrium
def _eq_fs(w_si, w_mg, lo=780.0, hi=960.0):
    T = np.linspace(lo, hi, 721)
    return T, 1.0 - thermo.eq_fractions(w_si, w_mg, T)["LIQUID"]


def fig_scheil(curves):
    apply_style()
    r = curves[REF_KEY]["res"]; smy = curves[REF_KEY]["smy"]
    Te, fe = _eq_fs(10, 0.4)
    fig, axs = plt.subplots(2, 2, figsize=(13.2, 11.8))
    fig.subplots_adjust(hspace=0.6, wspace=0.3)
    ax = axs[0, 0]
    ax.plot(r["fS"], r["T"], color="#C0392B", label="Gulliver\u2013Scheil")
    ax.plot(fe, Te, color="#1F618D", ls="--", label="Equilibrium (lever rule)")
    ax.axhline(867.0, color="#555555", ls=":", lw=2.0, label="Literature $T_L$ = 867 K")
    ax.axhline(831.0, color="#117A65", ls="-.", lw=2.0, label="Literature $T_S$ = 831 K")
    ax.set_xlim(0, 1.0); ax.set_ylim(815, 885)
    ax.set_xlabel("Solid fraction, $f_S$"); ax.set_ylabel("Temperature (K)")
    ax.set_title("Solidification path", pad=14); legend_below(ax, ncol=2, gap=0.17); panel(ax, "a", dx=-0.13)
    ax = axs[0, 1]
    for p, lab in (("FCC_A1", PHL["FCC_A1"]), ("DIAMOND_A4", PHL["DIAMOND_A4"]), ("MG2SI", PHL["MG2SI"])):
        ax.plot(r["T"], r["ph"][p], color=PHC[p], label=lab)
    ax.set_xlim(880, 822); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Temperature (K), cooling \u2192"); ax.set_ylabel("Cumulative solid (mole fraction)")
    ax.set_title("Scheil phase evolution", pad=14); legend_below(ax, ncol=1, gap=0.17); panel(ax, "b", dx=-0.13)
    ax = axs[1, 0]
    ok = r["fL"] > 1e-3
    l1, = ax.plot(r["fS"][ok], r["xl"]["SI"][ok] * 100, color="#1E8449", label="$X_{\\mathrm{Si}}^{L}$")
    ax.set_xlabel("Solid fraction, $f_S$"); ax.set_ylabel("Liquid Si (at.%)", color="#1E8449")
    ax.tick_params(axis="y", labelcolor="#1E8449"); ax.set_xlim(0, 1.0)
    ax2 = ax.twinx(); ax2.grid(False)
    l2, = ax2.plot(r["fS"][ok], r["xl"]["MG"][ok] * 100, color="#7D3C98", ls="--", label="$X_{\\mathrm{Mg}}^{L}$")
    ax2.set_ylabel("Liquid Mg (at.%)", color="#7D3C98"); ax2.tick_params(axis="y", labelcolor="#7D3C98")
    ax.set_title("Microsegregation in residual liquid", pad=14)
    legend_below(ax, [l1, l2], [l1.get_label(), l2.get_label()], ncol=2, gap=0.17); panel(ax, "c", dx=-0.15)
    ax = axs[1, 1]
    Tm = (r["T"][1:] + r["T"][:-1]) / 2.0
    dfs = np.diff(r["fS"]) / np.abs(np.diff(r["T"]))
    ax.plot(Tm, dfs, color="#B9770E", label="$\\mathrm{d}f_S/\\mathrm{d}T$ (Scheil)")
    ax.set_xlim(880, 822)
    ax.set_xlabel("Temperature (K), cooling \u2192"); ax.set_ylabel("$\\mathrm{d}f_S/\\mathrm{d}T$ (K$^{-1}$)")
    ax.set_title("Solid-fraction release rate", pad=14); legend_below(ax, ncol=1, gap=0.17); panel(ax, "d", dx=-0.15)
    save(fig, "Fig04_scheil_vs_equilibrium")


# =============================================================== Fig. 5  hot cracking
def fig_cracking(curves, grid):
    apply_style()
    fig, axs = plt.subplots(2, 2, figsize=(13.4, 12.0))
    fig.subplots_adjust(hspace=0.78, wspace=0.3)
    ax = axs[0, 0]
    for (k, lab, si, mg), c in zip(ALLOYS, ALLOY_COLORS):
        r = curves[k]["res"]
        ax.plot(np.sqrt(r["fS"]), r["T"], color=c, lw=3.4 if k == REF_KEY else 2.0, label=lab)
    ax.axvspan(0.87, 0.94, color="#F5B7B1", alpha=0.6, zorder=0)
    ax.set_xlim(0.3, 1.0); ax.set_ylim(822, 940)
    ax.set_xlabel("$f_S^{1/2}$"); ax.set_ylabel("Temperature (K)"); ax.set_title("$T$ versus $f_S^{1/2}$ (shaded: Kou window)", pad=14)
    h, l = ax.get_legend_handles_labels(); legend_below(ax, h, l, ncol=2, gap=0.17, fontsize=10.5); panel(ax, "a", dx=-0.13)
    ax = axs[0, 1]
    for mg, c in zip((0.1, 0.4, 1.0), ("#2874A6", "#C0392B", "#117A65")):
        g = grid[grid.Mg == mg].sort_values("Si")
        ax.plot(g.Si, g.kou, "-o", color=c, label=f"{mg} wt.% Mg", markersize=6.5)
    s10 = grid[(grid.Si == 10) & (grid.Mg == 0.4)].iloc[0]
    ax.scatter([10], [s10.kou], s=230, marker="*", color="gold", edgecolor="k", zorder=7, label="AlSi10Mg")
    ax.set_xlabel("Si content (wt.%)"); ax.set_ylabel("Kou index $|\\mathrm{d}T/\\mathrm{d}f_S^{1/2}|_{\\max}$ (K)")
    ax.set_title("Kou cracking index", pad=14); ax.set_xlim(0, 14.7); pad_limits(ax, "y", 0.05)
    legend_below(ax, ncol=2, gap=0.17); panel(ax, "b", dx=-0.15)
    ax = axs[1, 0]
    for mg, c in zip((0.1, 0.4, 1.0), ("#2874A6", "#C0392B", "#117A65")):
        g = grid[grid.Mg == mg].sort_values("Si")
        ax.plot(g.Si, g.csc, "-s", color=c, label=f"{mg} wt.% Mg", markersize=6.5)
    ax.set_xlabel("Si content (wt.%)"); ax.set_ylabel("Clyne\u2013Davies CSC ($t_V/t_R$)")
    ax.set_title("Clyne\u2013Davies cracking coefficient", pad=14); ax.set_xlim(0, 14.7)
    legend_below(ax, ncol=2, gap=0.17); panel(ax, "c", dx=-0.15)
    ax = axs[1, 1]
    piv = grid.pivot(index="Mg", columns="Si", values="kou")
    X, Y = np.meshgrid(piv.columns.values, piv.index.values)
    vmax = float(np.ceil(piv.values.max() / 100.0) * 100.0)
    cf = ax.contourf(X, Y, piv.values, levels=np.linspace(0, vmax, 14), cmap="YlOrRd")
    ax.scatter([10], [0.4], marker="*", s=300, color="#1F3A93", edgecolor="white", zorder=6, label="AlSi10Mg")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Kou index (K)")
    ax.set_xlabel("Si content (wt.%)"); ax.set_ylabel("Mg content (wt.%)")
    ax.set_title("Kou index over the Si\u2013Mg plane", pad=14)
    legend_below(ax, ncol=1, gap=0.17); panel(ax, "d", dx=-0.17)
    save(fig, "Fig05_hot_cracking_indices")


# =============================================================== per-alloy SI figures
def fig_alloy_panels(curves):
    apply_style()
    for (k, lab, si, mg), c in zip(ALLOYS, ALLOY_COLORS):
        d = curves[k]; r = d["res"]; smy = d["smy"]
        Te, fe = _eq_fs(si, mg, 780, 960)
        fig, axs = plt.subplots(2, 2, figsize=(13.0, 11.6))
        fig.subplots_adjust(hspace=0.62, wspace=0.3)
        ax = axs[0, 0]
        ax.plot(r["fS"], r["T"], color=c, label="Scheil"); ax.plot(fe, Te, "k--", lw=2.0, label="Equilibrium")
        ax.set_xlim(0, 1); ax.set_ylim(smy["TS"] - 12, smy["TL"] + 12)
        ax.set_xlabel("Solid fraction, $f_S$"); ax.set_ylabel("Temperature (K)")
        ax.set_title("Solidification path", pad=14); legend_below(ax, ncol=2, gap=0.17); panel(ax, "a", dx=-0.13)
        ax = axs[0, 1]
        for p in ("FCC_A1", "DIAMOND_A4", "MG2SI"):
            ax.plot(r["T"], r["ph"][p], color=PHC[p], label=PHL[p])
        ax.set_xlim(smy["TL"] + 6, smy["TS"] - 6); ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Temperature (K), cooling \u2192"); ax.set_ylabel("Cumulative solid (mole fraction)")
        ax.set_title("Scheil phase evolution", pad=14); legend_below(ax, ncol=1, gap=0.17); panel(ax, "b", dx=-0.13)
        ax = axs[1, 0]
        ok = r["fL"] > 1e-3
        l1, = ax.plot(r["fS"][ok], r["xl"]["SI"][ok] * 100, color="#1E8449", label="$X_{\\mathrm{Si}}^{L}$")
        ax.set_xlabel("Solid fraction, $f_S$"); ax.set_ylabel("Liquid Si (at.%)", color="#1E8449"); ax.tick_params(axis="y", labelcolor="#1E8449")
        ax2 = ax.twinx(); ax2.grid(False)
        l2, = ax2.plot(r["fS"][ok], r["xl"]["MG"][ok] * 100, color="#7D3C98", ls="--", label="$X_{\\mathrm{Mg}}^{L}$")
        ax2.set_ylabel("Liquid Mg (at.%)", color="#7D3C98"); ax2.tick_params(axis="y", labelcolor="#7D3C98")
        ax.set_title("Liquid enrichment", pad=14)
        legend_below(ax, [l1, l2], [l1.get_label(), l2.get_label()], ncol=2, gap=0.17); panel(ax, "c", dx=-0.15)
        ax = axs[1, 1]
        Ts = np.linspace(430, 960, 266); f = thermo.eq_fractions(si, mg, Ts)
        for p in PHASES:
            ax.plot(Ts, f[p], color=PHC[p], label=PHL[p])
        ax.set_xlim(430, 960); ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Temperature (K)"); ax.set_ylabel("Equilibrium phase mole fraction")
        ax.set_title("Equilibrium step diagram", pad=14); legend_below(ax, ncol=2, gap=0.17); panel(ax, "d", dx=-0.13)
        fig.suptitle(f"{lab}   ($T_L$ = {smy['TL']:.1f} K, $T_S^{{Scheil}}$ = {smy['TS']:.1f} K, Kou = {smy['kou']:.0f} K)",
                     fontsize=16, fontweight="bold", y=0.955)
        save(fig, f"FigS_alloy_{k}")


# =============================================================== tables
def table_scheil_summary(curves):
    rows = []
    for k, lab, si, mg in ALLOYS:
        s = curves[k]["smy"]; tp = curves[k]["tp"]
        rows.append({"Alloy": lab, "Si (wt.%)": si, "Mg (wt.%)": mg, "T_L (K)": round(s["TL"], 1), "T_S,Scheil (K)": round(s["TS"], 1),
                     "dT_Scheil (K)": round(s["dT"], 1), "Kou index (K)": round(s["kou"], 0), "CSC (-)": round(s["csc"], 2),
                     "f_alpha (mol.%)": round(100 * s["f_alpha"], 1), "f_Si (mol.%)": round(100 * s["f_Si"], 1),
                     "f_Mg2Si (mol.%)": round(100 * s["f_Mg2Si"], 2), "L_f (kJ/kg)": round(tp["Lf"], 0)})
    return _tab(pd.DataFrame(rows), "Table_scheil_summary",
                "CALPHAD (Scheil\u2013Gulliver) solidification descriptors of the eight Al\u2013Si\u2013Mg alloys.")
