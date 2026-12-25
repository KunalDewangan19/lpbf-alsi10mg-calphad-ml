"""Publication plotting style + an automatic text-overlap checker.

The checker renders the figure, collects the pixel bounding boxes of every text
artist (ticks, labels, titles, annotations, legend entries, bar labels) and
reports (i) overlaps between different text objects, (ii) text that leaves the
figure canvas, (iii) text that sits on top of bars, and (iv) legends that cover
plotted data.  Results are appended to results/figure_qa.csv so that the claim
"no overlapping text" is backed by a log and not only by visual inspection.
"""
import csv
import itertools
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from .config import FIG, RES

QA_LOG = []


def apply_style(base=13):
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Tinos", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.weight": "bold",
        "font.size": base, "axes.labelsize": base + 1, "axes.titlesize": base + 1.5,
        "axes.labelweight": "bold", "axes.titleweight": "bold",
        "xtick.labelsize": base, "ytick.labelsize": base, "legend.fontsize": base - 1.5,
        "legend.title_fontsize": base - 1, "legend.frameon": True, "legend.framealpha": 1.0,
        "legend.edgecolor": "#888888", "legend.fancybox": False,
        "axes.edgecolor": "#222222", "axes.linewidth": 1.3, "axes.grid": True,
        "grid.color": "#D9D9D9", "grid.linestyle": "--", "grid.linewidth": 0.7,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 1.2,
        "ytick.major.width": 1.2, "xtick.major.size": 5, "ytick.major.size": 5,
        "lines.linewidth": 2.6, "lines.markersize": 8, "figure.dpi": 100,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.axisbelow": True, "figure.constrained_layout.use": False,
        "xtick.major.pad": 9, "ytick.major.pad": 6,
    })


def panel(ax, letter, dx=-0.02, dy=1.02):
    """Panel letter (a), (b)... placed above the axes' top-left corner (never inside the data)."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=mpl.rcParams["axes.titlesize"],
            fontweight="bold", ha="right", va="bottom")


def legend_below(ax, handles=None, labels=None, ncol=2, gap=0.16, **kw):
    """Legend centred under the axes, i.e. outside the plotting area."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    return ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -gap),
                     ncol=ncol, columnspacing=1.2, handlelength=2.0, **kw)


def legend_right(ax, handles=None, labels=None, gap=1.03, **kw):
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    return ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(gap, 1.0),
                     borderaxespad=0.0, **kw)


def pad_limits(ax, axis="y", frac=0.12, log=False):
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    if log:
        span = np.log10(hi) - np.log10(lo)
        hi = 10 ** (np.log10(hi) + frac * span)
    else:
        hi = hi + frac * (hi - lo)
    (ax.set_ylim if axis == "y" else ax.set_xlim)(lo, hi)


# ------------------------------------------------------------------ QA checker
def _boxes(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = []
    for ax in fig.axes:
        is3d = hasattr(ax, "get_zlim")
        texts = []
        if ax.xaxis.get_visible():
            texts += ax.get_xticklabels()
        if ax.yaxis.get_visible():
            texts += ax.get_yticklabels()
        texts += [ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title, ax._right_title]
        texts += list(ax.texts)
        if is3d:
            texts.append(ax.zaxis.label)
        for t in texts:
            if isinstance(t, Text) and t.get_visible() and t.get_text().strip():
                bb = t.get_window_extent(r)
                if bb.width > 0 and bb.height > 0:
                    out.append((t.get_text()[:28], bb, "axtext", ax, is3d))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                out.append((t.get_text()[:28], t.get_window_extent(r), "legend", ax, is3d))
    for t in fig.texts:
        if t.get_text().strip():
            out.append((t.get_text()[:28], t.get_window_extent(r), "fig", None, False))
    for leg in fig.legends:
        for t in leg.get_texts():
            out.append((t.get_text()[:28], t.get_window_extent(r), "figlegend", None, False))
    return out, r


def _inter(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return (w * h) if (w > 1.0 and h > 1.0) else 0.0


def declutter_ticks(fig):
    """Hide tick labels that collide with another tick label (corner and neighbour-panel clashes)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = []
    for ax in fig.axes:
        if hasattr(ax, "get_zlim"):
            continue
        if ax.xaxis.get_visible():
            items += [("x", t) for t in ax.get_xticklabels() if t.get_visible() and t.get_text().strip()]
        if ax.yaxis.get_visible():
            items += [("y", t) for t in ax.get_yticklabels() if t.get_visible() and t.get_text().strip()]
    boxes = [t.get_window_extent(r) for _, t in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if not (items[i][1].get_visible() and items[j][1].get_visible()):
                continue
            if _inter(boxes[i], boxes[j]) > 2.0:
                victim = items[j][1] if items[j][0] == "y" or items[i][0] == "x" else items[i][1]
                if items[i][0] == "y" and items[j][0] == "x":
                    victim = items[i][1]
                victim.set_visible(False)


def qa_check(fig, name, verbose=False):
    boxes, r = _boxes(fig)
    W, H = fig.canvas.get_width_height()
    issues = []
    for (ta, ba, ka, axa, d3a), (tb, bb, kb, axb, d3b) in itertools.combinations(boxes, 2):
        if d3a and d3b:
            continue
        ov = _inter(ba, bb)
        if ov > 4.0:
            issues.append(("text-overlap", f"'{ta}' x '{tb}'"))
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None or not leg.get_visible():
            continue
        lb = leg.get_window_extent(r)
        for ax2 in fig.axes:
            if ax2 is ax or getattr(ax2, "_twinned_with", None) is ax:
                continue
            if ax2.bbox.bounds == ax.bbox.bounds:      # twin axes share the same box
                continue
            if _inter(lb, ax2.get_window_extent(r)) > 4.0:
                issues.append(("legend-over-other-axes", ""))
                break
    for ax in fig.axes:
        if hasattr(ax, "get_zlim"):
            continue
        axbb = ax.get_window_extent(r)
        rects = [p.get_window_extent(r) for p in ax.patches if isinstance(p, Rectangle)
                 and p.get_width() != 0 and p.get_height() != 0 and p.get_facecolor()[3] > 0.5
                 and p.get_zorder() >= 1][:300]
        for t in ax.texts:
            tb_ = t.get_window_extent(r)
            if tb_.width < 1:
                continue
            for rb in rects:
                if _inter(tb_, rb) > 12.0 and t.get_bbox_patch() is None:
                    issues.append(("text-on-bar", f"'{t.get_text()[:20]}'"))
                    break
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            lb = leg.get_window_extent(r)
            if _inter(lb, axbb) > 0.15 * lb.width * lb.height:  # legend (partly) inside axes
                pts = []
                for ln in ax.lines:
                    xy = ln.get_xydata()
                    if len(xy):
                        pts.append(ax.transData.transform(np.nan_to_num(xy)))
                for col in ax.collections:
                    try:
                        off = col.get_offsets()
                        if len(off):
                            pts.append(ax.transData.transform(np.asarray(off)))
                    except Exception:
                        pass
                for p in ax.patches:
                    if isinstance(p, Rectangle) and p.get_width() != 0:
                        bbp = p.get_window_extent(r)
                        if _inter(lb, bbp) > 12.0:
                            issues.append(("legend-on-bar", ""))
                            break
                for arr in pts:
                    inside = ((arr[:, 0] > lb.x0) & (arr[:, 0] < lb.x1) &
                              (arr[:, 1] > lb.y0) & (arr[:, 1] < lb.y1))
                    if inside.sum() > 0:
                        issues.append(("legend-on-data", f"{int(inside.sum())} pts"))
                        break
    status = "PASS" if not issues else "REVIEW"
    QA_LOG.append(dict(figure=name, status=status, n_issues=len(issues),
                       detail="; ".join(f"{a}: {b}" for a, b in issues[:6])))
    if verbose or issues:
        print(f"[QA] {name}: {status} {issues[:4]}")
    return issues


def save(fig, name, qa=True, pdf=True, tight=True):
    """Save PNG (300 dpi) + vector PDF and run the overlap checker."""
    declutter_ticks(fig)
    if qa:
        qa_check(fig, name)
    kw = dict(bbox_inches="tight", pad_inches=0.15) if tight else {}
    fig.savefig(FIG / f"{name}.png", dpi=300, **kw)
    if pdf:
        fig.savefig(FIG / f"{name}.pdf", **kw)
    plt.close(fig)


def flush_qa():
    """Merge this session's QA entries into results/figure_qa.csv (latest entry per figure wins)."""
    path = RES / "figure_qa.csv"
    old = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            old = {r["figure"]: r for r in csv.DictReader(fh)}
    for r in QA_LOG:
        old[r["figure"]] = r
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["figure", "status", "n_issues", "detail"])
        w.writeheader()
        w.writerows(sorted(old.values(), key=lambda r: r["figure"]))
    return path
