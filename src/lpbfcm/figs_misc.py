"""Figure 1 (workflow schematic)."""
import textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from .style import apply_style, save


def fig_workflow(n_comp=120, n_samples=3000):
    apply_style()
    fig, ax = plt.subplots(figsize=(16.5, 7.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off"); ax.grid(False)
    C = dict(io="#EAECEE", th="#D6EAF8", hm="#FDEBD0", ml="#D5F5E3", xai="#E8DAEF", out="#FADBD8")
    W, H = 22.0, 17.5
    xs = [1.5, 26.5, 51.5, 76.5]
    boxes = [
        (xs[0], 25, "io", "1  Inputs", f"Al\u2013Si\u2013Mg alloys: Si 0.5\u201314 wt.%, Mg 0.1\u20131.0 wt.% ({n_comp} compositions). LPBF settings: P, v, h, t, T$_0$."),
        (xs[1], 25, "th", "2  CALPHAD layer", "pycalphad equilibrium and Scheil\u2013Gulliver runs on a simplified Al\u2013Si\u2013Mg database: T$_L$, T$_S$, \u0394T, Kou index, CSC, phase amounts."),
        (xs[2], 25, "hm", "3  Thermal layer", "Rosenthal point-source model: mushy-zone cooling rate, melt-pool width, lack-of-fusion area, cell spacing \u03bb = A$\\dot T^{-n}$."),
        (xs[3], 25, "io", "4  Dataset", f"{n_samples} Latin-hypercube samples; 7 inputs; 5 targets (\u03bb, W, LOF, Kou, log $\\dot T$) plus physics descriptors."),
        (xs[3], 3, "ml", "5  Machine learning", "Eight algorithms plus physics-informed XGBoost; 5-fold CV, hold-out and range-extrapolation tests; tuned XGBoost."),
        (xs[2], 3, "io", "6  Validation", "Literature checks (T$_L$, T$_S$, L$_f$), anchors versus checks, parameter sensitivity, learning curves."),
        (xs[1], 3, "xai", "7  Explainability", "SHAP summaries, dependence and interaction maps; waterfall for the AlSi10Mg reference case."),
        (xs[0], 3, "out", "8  Deliverables", "2-D and 3-D process maps, per-alloy windows, five animations, tables, GitHub-ready code."),
    ]
    for x, y, k, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.25,rounding_size=1.2", fc=C[k], ec="#222222", lw=2.0))
        ax.text(x + W / 2, y + H - 2.2, title, ha="center", va="center", fontsize=16, fontweight="bold")
        lines = textwrap.wrap(body, 27)
        ax.text(x + 1.2, y + H - 5.0, "\n".join(lines), ha="left", va="top", fontsize=13.2, linespacing=1.45)
    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=30, lw=3.0, color="#1B2631", shrinkA=0, shrinkB=0))
    for i in range(3):
        arrow((xs[i] + W + 0.4, 33.7), (xs[i + 1] - 0.4, 33.7))
    arrow((xs[3] + W / 2, 25 - 0.4), (xs[3] + W / 2, 3 + H + 0.4))
    for i in (3, 2, 1):
        arrow((xs[i] - 0.4, 11.7), (xs[i - 1] + W + 0.4, 11.7))
    save(fig, "Fig01_research_workflow")
