"""Five simulation animations (GIF). Each is rendered frame-by-frame with Matplotlib + Pillow."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from . import thermo, thermal, pipeline, figs_ml
from .config import ANI, FIG, REF_PROC, REF_KEY, ALLOYS, DATA
from .style import apply_style, panel, legend_below, qa_check as _qa, declutter_ticks, QA_LOG


def qa_check(fig, name):
    declutter_ticks(fig)
    return _qa(fig, name)

PHC = {"LIQUID": "#C0392B", "FCC_A1": "#1F618D", "DIAMOND_A4": "#1E8449", "MG2SI": "#7D3C98"}


def _frame(fig):
    declutter_ticks(fig)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    return Image.frombuffer("RGBA", (w, h), fig.canvas.buffer_rgba()).convert("RGB")


def write_gif(frames, name, fps=8, key=(0.0, 0.5, 1.0)):
    frames = [f.quantize(colors=200, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(ANI / f"{name}.gif", save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    # key-frame strip for the manuscript / SI
    idx = [min(len(frames) - 1, int(round(k * (len(frames) - 1)))) for k in key]
    rgb = [frames[i].convert("RGB") for i in idx]
    w = max(f.size[0] for f in rgb)
    strip = Image.new("RGB", (w, sum(f.size[1] for f in rgb) + 12 * (len(rgb) - 1)), "white")
    y = 0
    for f in rgb:
        strip.paste(f, (0, y)); y += f.size[1] + 12
    strip.save(FIG / f"FigS_{name}_keyframes.png", dpi=(200, 200))


# ------------------------------------------------------------------ A1  Gibbs energy / common tangent
def anim_gibbs(n=28):
    apply_style(12)
    x0 = thermo.wt_to_x(10.0, 0.0001)[0]
    Ts = np.linspace(930.0, 820.0, n)
    allg = [thermo.gm_curve(ph, T) for T in (930.0, 820.0) for ph in ("LIQUID", "FCC_A1")]
    ylo = min(g.min() for _, g in allg) - 1.0; yhi = max(g.max() for _, g in allg) + 1.0
    Tfine = np.linspace(930, 820, 111); fr = thermo.binary_fractions(x0, Tfine)
    frames = []
    for i, T in enumerate(Ts):
        fig, axs = plt.subplots(1, 2, figsize=(14.0, 6.6)); fig.subplots_adjust(bottom=0.3, wspace=0.28, top=0.88)
        ax = axs[0]
        for ph, lab in (("LIQUID", "Liquid"), ("FCC_A1", r"$\alpha$-Al")):
            x, g = thermo.gm_curve(ph, T); ax.plot(x, g, color=PHC[ph], label=lab)
        ma, ms = thermo.binary_eq_mu(x0, T); xx = np.linspace(0, 0.30, 50)
        ax.plot(xx, (1 - xx) * ma + xx * ms, "k--", lw=2.2, label="Equilibrium tangent")
        ax.axvline(x0, color="#1E8449", ls=":", lw=2.4, label="AlSi10Mg")
        ax.set_xlim(0, 0.30); ax.set_ylim(ylo, yhi); ax.set_xlabel("Si mole fraction, $X_{\\mathrm{Si}}$"); ax.set_ylabel("$G_m$ (kJ/mol)")
        ax.set_title(f"Gibbs energy at T = {T:.0f} K", pad=10); legend_below(ax, ncol=2, gap=0.2)
        ax = axs[1]
        sel = Tfine >= T - 1e-9
        for ph, lab in (("LIQUID", "Liquid"), ("FCC_A1", r"$\alpha$-Al"), ("DIAMOND_A4", "Si")):
            ax.plot(Tfine[sel], fr[ph][sel], color=PHC[ph], label=lab)
        ax.axvline(T, color="#555555", lw=1.6)
        ax.set_xlim(930, 820); ax.set_ylim(-0.03, 1.05); ax.set_xlabel("Temperature (K), cooling \u2192"); ax.set_ylabel("Phase mole fraction")
        ax.set_title("Equilibrium phase evolution", pad=10); legend_below(ax, ncol=3, gap=0.2)
        if i == n // 2:
            qa_check(fig, "Anim1_gibbs_midframe")
        frames.append(_frame(fig)); plt.close(fig)
    write_gif(frames, "Anim1_gibbs_tangent_cooling")


# ------------------------------------------------------------------ A2  Scheil path
def anim_scheil(curves, n=36):
    apply_style(12)
    r = curves[REF_KEY]["res"]; N = len(r["T"]); i0 = max(int(np.argmax(r["fS"] > 1e-4)), 1)
    idx = np.unique(np.linspace(i0, N - 1, n).astype(int))
    frames = []
    for i in idx:
        fig, axs = plt.subplots(1, 3, figsize=(17.5, 6.6)); fig.subplots_adjust(bottom=0.3, wspace=0.36, top=0.86)
        ax = axs[0]; ax.plot(r["fS"][: i + 1], r["T"][: i + 1], color="#C0392B", label="Scheil path")
        ax.scatter([r["fS"][i]], [r["T"][i]], s=110, color="#111111", zorder=5, label="Current state")
        ax.set_xlim(0, 1); ax.set_ylim(822, 872); ax.set_xlabel("Solid fraction, $f_S$"); ax.set_ylabel("Temperature (K)")
        ax.set_title("Solidification path", pad=10); legend_below(ax, ncol=1, gap=0.22)
        ax = axs[1]
        vals = [r["ph"]["FCC_A1"][i], r["ph"]["DIAMOND_A4"][i], r["ph"]["MG2SI"][i]]
        bars = ax.bar([r"$\alpha$-Al", "Si", r"Mg$_2$Si"], vals, color=[PHC["FCC_A1"], PHC["DIAMOND_A4"], PHC["MG2SI"]], edgecolor="#222222")
        for b_, v_ in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v_ + 0.025, f"{v_:.3f}", ha="center", va="bottom", fontsize=13)
        ax.set_ylim(0, 1.12); ax.set_ylabel("Cumulative solid (mole fraction)"); ax.set_title(f"T = {r['T'][i]:.1f} K,  $f_L$ = {r['fL'][i]:.2f}", pad=10)
        ax.set_xlabel("Solid phase")
        ax = axs[2]; ok = (r["fL"] > 1e-3); m = ok & (np.arange(N) <= i)
        ax.plot(r["fS"][m], r["xl"]["SI"][m] * 100, color="#1E8449", label="Liquid Si (at.%)")
        ax.plot(r["fS"][m], r["xl"]["MG"][m] * 100, color="#7D3C98", ls="--", label="Liquid Mg (at.%)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 13.5); ax.set_xlabel("Solid fraction, $f_S$"); ax.set_ylabel("Liquid composition (at.%)")
        ax.set_title("Residual-liquid enrichment", pad=10); legend_below(ax, ncol=1, gap=0.22)
        if i == idx[len(idx) // 2]:
            qa_check(fig, "Anim2_scheil_midframe")
        frames.append(_frame(fig)); plt.close(fig)
    write_gif(frames, "Anim2_scheil_solidification")


# ------------------------------------------------------------------ A3  ternary liquid-fraction map
def _liq_grid(Tlist, force=False):
    f = DATA / "liquid_fraction_maps.npz"
    if f.exists() and not force:
        z = np.load(f); return z["si"], z["mg"], z["T"], z["fl"]
    si = np.linspace(0.5, 14, 28); mg = np.linspace(0.1, 1.0, 10)
    fl = np.zeros((len(Tlist), len(mg), len(si)))
    for a, m in enumerate(mg):
        for b, s_ in enumerate(si):
            fl[:, a, b] = thermo.eq_fractions(s_, m, Tlist)["LIQUID"]
    np.savez(f, si=si, mg=mg, T=Tlist, fl=fl)
    return si, mg, Tlist, fl


def anim_ternary():
    apply_style(12)
    Ts = np.linspace(945.0, 825.0, 25)
    si, mg, T, fl = _liq_grid(Ts); fl = np.clip(fl, 0.0, 1.0)
    frames = []
    for k, Tk in enumerate(T):
        fig, ax = plt.subplots(figsize=(10.4, 7.2)); fig.subplots_adjust(bottom=0.24, right=0.88, top=0.9)
        cf = ax.contourf(si, mg, fl[k], levels=np.linspace(0, 1.0001, 11), cmap="RdYlBu_r", vmin=0, vmax=1)
        ax.scatter([10], [0.4], marker="*", s=420, color="white", edgecolor="black", zorder=6, label="AlSi10Mg")
        cax = fig.add_axes([0.9, 0.24, 0.03, 0.66]); fig.colorbar(cf, cax=cax).set_label("Liquid mole fraction")
        ax.set_xlabel("Si content (wt.%)"); ax.set_ylabel("Mg content (wt.%)"); ax.set_title(f"Equilibrium liquid fraction at {Tk:.0f} K ({Tk - 273.15:.0f} \u00b0C)", pad=10)
        legend_below(ax, ncol=1, gap=0.2)
        if k == len(T) // 2:
            qa_check(fig, "Anim3_ternary_midframe")
        frames.append(_frame(fig)); plt.close(fig)
    write_gif(frames, "Anim3_ternary_liquid_fraction", fps=6)


# ------------------------------------------------------------------ A4  moving melt pool
def anim_melt_pool(curves, n=40):
    apply_style(12)
    s = curves[REF_KEY]["smy"]; P, v, T0 = REF_PROC["P"], REF_PROC["v"], REF_PROC["T0"]
    x = np.linspace(-0.25e-3, 1.45e-3, 340); y = np.linspace(-0.3e-3, 0.3e-3, 120); X, Y = np.meshgrid(x, y)
    xm = 0.8e-3; tt = np.linspace(0, 1.4e-3 / (v * 1e-3), 400)      # monitoring point history
    Th = thermal.temperature_field(xm, 0.0, v * 1e-3 * tt, P, v, T0)
    Th = np.minimum(Th, 2400.0)
    frames = []
    for i, xs in enumerate(np.linspace(0.0, 1.2e-3, n)):
        fig, axs = plt.subplots(1, 2, figsize=(15.5, 6.8)); fig.subplots_adjust(bottom=0.3, wspace=0.3, top=0.88)
        ax = axs[0]
        Tf = np.minimum(thermal.temperature_field(X, Y, xs, P, v, T0), 1800.0)
        cf = ax.contourf(X * 1e3, Y * 1e3, Tf, levels=np.linspace(T0, 1800, 19), cmap="inferno")
        c1 = ax.contour(X * 1e3, Y * 1e3, Tf, levels=[s["TL"]], colors="cyan", linewidths=2.6)
        c2 = ax.contour(X * 1e3, Y * 1e3, Tf, levels=[s["TS"]], colors="white", linewidths=2.6, linestyles="--")
        ax.scatter([xs * 1e3], [0], s=120, color="#00FF7F", edgecolor="black", zorder=7)
        ax.scatter([xm * 1e3], [0], s=110, marker="s", color="white", edgecolor="black", zorder=7)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Surface temperature (K)")
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_title(f"Laser at x = {xs * 1e3:.2f} mm", pad=10); ax.grid(False)
        hs = [Line2D([0], [0], color="cyan", lw=2.6, label=f"$T_L$ = {s['TL']:.0f} K"), Line2D([0], [0], color="#888888", lw=2.6, ls="--", label=f"$T_S$ = {s['TS']:.0f} K"),
              Line2D([0], [0], marker="o", color="w", mfc="#00FF7F", mec="k", ms=11, label="Laser"), Line2D([0], [0], marker="s", color="w", mfc="white", mec="k", ms=10, label="Monitor point")]
        legend_below(ax, hs, [h.get_label() for h in hs], ncol=2, gap=0.2)
        ax = axs[1]; tms = tt * 1e3; k = int(np.searchsorted(tt, xs / (v * 1e-3)))
        ax.plot(tms[: k + 1], Th[: k + 1], color="#C0392B", label="Monitor-point history")
        ax.axhline(s["TL"], color="#1B4F72", ls="-.", lw=2.0, label="$T_L$"); ax.axhline(s["TS"], color="#555555", ls=":", lw=2.4, label="$T_S$")
        ax.set_xlim(0, tms[-1]); ax.set_ylim(T0 - 20, 2450); ax.set_xlabel("Time (ms)"); ax.set_ylabel("Temperature (K)")
        ax.set_title(f"Thermal cycle at x = {xm * 1e3:.1f} mm", pad=10); legend_below(ax, ncol=3, gap=0.2)
        fig.suptitle(f"AlSi10Mg, P = {P:.0f} W, v = {v:.0f} mm/s, T$_0$ = {T0:.0f} K", fontsize=15, fontweight="bold", y=0.985)
        if i == n // 2:
            qa_check(fig, "Anim4_meltpool_midframe")
        frames.append(_frame(fig)); plt.close(fig)
    write_gif(frames, "Anim4_moving_melt_pool", fps=8)


# ------------------------------------------------------------------ A5  rotating 3-D ML surface
def anim_rotate(finals, n=36):
    apply_style(12)
    Pg, vg = np.linspace(100, 400, 40), np.linspace(400, 2000, 40)
    PP, VV, g = figs_ml._grid_df(10.0, 0.4, Pg, vg, REF_PROC["h"], REF_PROC["t"], REF_PROC["T0"])
    Z = figs_ml.predict(finals["lam"], g).reshape(PP.shape)
    frames = []
    for i, az in enumerate(np.linspace(-150, 210, n, endpoint=False)):
        fig = plt.figure(figsize=(9.6, 7.4)); ax = fig.add_subplot(111, projection="3d"); fig.subplots_adjust(left=0.02, right=0.86, bottom=0.05, top=0.92)
        sf = ax.plot_surface(PP, VV, Z, cmap="magma_r", linewidth=0, antialiased=True)
        ax.view_init(24, az); ax.set_xlabel("P (W)", labelpad=14); ax.set_ylabel("v (mm/s)", labelpad=14); ax.set_zlabel("\u03bb (\u00b5m)", labelpad=12)
        ax.tick_params(labelsize=11); ax.set_title("ML-predicted cell spacing, AlSi10Mg", pad=2)
        cax = fig.add_axes([0.89, 0.2, 0.03, 0.6]); fig.colorbar(sf, cax=cax).set_label("\u03bb (\u00b5m)")
        if i == n // 2:
            qa_check(fig, "Anim5_rotate_midframe")
        frames.append(_frame(fig)); plt.close(fig)
    write_gif(frames, "Anim5_rotating_ml_surface", fps=10)
