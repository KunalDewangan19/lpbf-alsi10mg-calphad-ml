"""Fast sanity tests (no CALPHAD runs). Run with:  pytest -q"""
import numpy as np
import pytest

from src.lpbfcm import thermal, thermo
from src.lpbfcm.mlkit import design, inverse_target, transform_target


def test_wt_to_x_sums_to_one():
    xs, xm, mavg = thermo.wt_to_x(10.0, 0.4)
    assert 0 < xs < 0.2 and 0 < xm < 0.01
    assert 26.9 < mavg < 27.5            # mostly Al, slightly raised by Si


def test_kou_index_on_known_curve():
    fS = np.linspace(0, 1, 400)
    T = 900 - 100 * np.sqrt(fS)           # dT/d sqrt(fS) = -100 everywhere
    assert thermo.kou_index(T, fS) == pytest.approx(100.0, rel=1e-3)


def test_cooling_rate_scales_inversely_with_power_and_linearly_with_speed():
    a = thermal.cooling_rate_mushy(200, 1000, 308.15, 867, 828)
    assert thermal.cooling_rate_mushy(400, 1000, 308.15, 867, 828) == pytest.approx(a / 2)
    assert thermal.cooling_rate_mushy(200, 2000, 308.15, 867, 828) == pytest.approx(a * 2)


def test_melt_pool_grows_with_power_and_shrinks_with_speed():
    w_lo = thermal.melt_pool(150, 1000, 308.15, 867)[0][0]
    w_hi = thermal.melt_pool(300, 1000, 308.15, 867)[0][0]
    w_fast = thermal.melt_pool(300, 1800, 308.15, 867)[0][0]
    assert w_hi > w_lo > 0 and w_fast < w_hi


def test_lack_of_fusion_zero_for_wide_pool_and_positive_for_narrow_pool():
    assert thermal.lack_of_fusion_percent([200], [100], [100], [40])[0] == pytest.approx(0.0, abs=1e-9)
    assert thermal.lack_of_fusion_percent([60], [30], [150], [60])[0] > 10


def test_spacing_decreases_with_cooling_rate():
    assert thermal.spacing(1e7) < thermal.spacing(1e5)


def test_target_transforms_round_trip():
    y = np.array([0.0, 0.5, 12.0, 60.0])
    assert inverse_target("LOF", transform_target("LOF", y)) == pytest.approx(y)
