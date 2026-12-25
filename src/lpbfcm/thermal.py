"""Reduced-order thermal model (Rosenthal moving point source) and microstructure scales."""
import numpy as np
from .config import MAT, SPACING, D_SOLID_SI


def cooling_rate_mushy(P, v_mm, T0, TL, TS, eta=None, k=None):
    """Mean cooling rate across the mushy zone, thick-plate Rosenthal solution (K/s).

    dT/dt = 2 pi k v (T-T0)^2 / (eta P) on the centre line; integrating from T_L to T_S gives
    Tdot = 2 pi k v (T_L-T0)(T_S-T0)/(eta P).
    """
    eta = MAT["eta"] if eta is None else eta
    k = MAT["k"] if k is None else k
    return 2.0 * np.pi * k * (v_mm * 1e-3) * (TL - T0) * (TS - T0) / (eta * P)


def melt_pool(P, v_mm, T0, TL, eta=None, k=None, alpha=None, nx=160, iters=45):
    """Width, depth and length (um) of the T_L isotherm; vectorised over samples.

    The semi-infinite Rosenthal field is axisymmetric about the scan line, so the
    cross-section is a semicircle and depth = width/2.
    """
    eta = MAT["eta"] if eta is None else eta
    k = MAT["k"] if k is None else k
    alpha = MAT["alpha"] if alpha is None else alpha
    P, v_mm, T0, TL = (np.atleast_1d(np.asarray(a, float)) for a in (P, v_mm, T0, TL))
    P, v_mm, T0, TL = np.broadcast_arrays(P, v_mm, T0, TL)
    v_ms = v_mm * 1e-3
    q = eta * P / (2 * np.pi * k)                    # K*m
    dT = TL - T0
    Rmax = q / dT                                    # g(R) <= q/R
    xs = np.linspace(0.0, 1.0, nx)[None, :] * (1.3 * Rmax)[:, None] + 1e-9   # |x| behind source
    g = lambda R: q[:, None] / R * np.exp(-v_ms[:, None] * (R - xs) / (2 * alpha))
    lo = xs.copy()
    hi = np.maximum(Rmax[:, None] * np.ones_like(xs), xs * 1.0001)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = g(mid) >= dT[:, None]
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    R = 0.5 * (lo + hi)
    melted = g(xs) >= dT[:, None]                    # on-axis point inside pool
    r = np.sqrt(np.maximum(R ** 2 - xs ** 2, 0.0)) * melted
    width = 2.0 * r.max(axis=1) * 1e6
    length = (xs * melted).max(axis=1) * 1e6
    return width, width / 2.0, length


def lack_of_fusion_percent(W, D, h, t, ny=41):
    """Unmelted area fraction (%) of the repeating hatch-layer cell.

    Each track is a semi-elliptical pool of width W and depth D below the surface of its
    own powder layer. The new layer occupies depth 0..t below that surface; the part of it
    not reached by any pool (neighbouring tracks j = -1..2) is counted as lack of fusion.
    """
    W, D, h, t = (np.atleast_1d(np.asarray(a, float)) for a in (W, D, h, t))
    y = np.linspace(0.0, 1.0, ny)[None, :] * h[:, None]
    depth = np.zeros_like(y)
    for j in (-1, 0, 1, 2):
        u = (y - j * h[:, None]) / (W[:, None] / 2.0)
        depth = np.maximum(depth, D[:, None] * np.sqrt(np.clip(1.0 - u ** 2, 0.0, None)))
    unmelted = np.clip(t[:, None] - np.minimum(depth, t[:, None]), 0.0, None)
    frac = np.trapezoid(unmelted, y, axis=1) / (h * t)
    return 100.0 * frac


def spacing(Tdot, A=None, n=None):
    A = SPACING["A"] if A is None else A
    n = SPACING["n"] if n is None else n
    return A * np.asarray(Tdot, float) ** (-n)


def back_diffusion_alpha(Tdot, dT_freeze, lam_um, Ds=D_SOLID_SI):
    """Brody-Flemings parameter alpha = 4 Ds t_f / lambda^2 (t_f = freezing range / Tdot)."""
    tf = dT_freeze / np.asarray(Tdot, float)
    return 4.0 * Ds * tf / (np.asarray(lam_um, float) * 1e-6) ** 2


def ved(P, v_mm, h_um, t_um):
    """Volumetric energy density, J/mm3."""
    return P / (v_mm * (h_um * 1e-3) * (t_um * 1e-3))


def temperature_field(x, y, xs, P, v_mm, T0, eta=None, k=None, alpha=None):
    """Rosenthal surface (z=0) temperature (K) in the lab frame for a source at x = xs (m)."""
    eta = MAT["eta"] if eta is None else eta
    k = MAT["k"] if k is None else k
    alpha = MAT["alpha"] if alpha is None else alpha
    xi = x - xs
    R = np.sqrt(xi ** 2 + y ** 2) + 1e-7
    return T0 + eta * P / (2 * np.pi * k * R) * np.exp(-(v_mm * 1e-3) * (R + xi) / (2 * alpha))
