import numpy as np
import pytest

from chemlab.processing import (
    savgol_smooth, subtract_constant_baseline, subtract_polynomial_baseline,
)


def test_constant_baseline_removes_offset():
    x = np.linspace(400, 800, 401)
    y = np.exp(-0.5 * ((x - 500) / 20) ** 2) + 0.05
    corrected = subtract_constant_baseline(x, y, region=(700, 800))
    assert corrected[x >= 700].mean() == pytest.approx(0, abs=1e-6)
    assert corrected.max() == pytest.approx(1.0, abs=1e-3)


def test_constant_baseline_empty_region():
    with pytest.raises(ValueError):
        subtract_constant_baseline([1, 2, 3], [1, 2, 3], region=(10, 20))


def test_polynomial_baseline_removes_slope():
    x = np.linspace(400, 800, 401)
    peak = np.exp(-0.5 * ((x - 600) / 15) ** 2)
    y = peak + 0.001 * (x - 400) + 0.02  # doğrusal eğimli zemin
    corrected, base = subtract_polynomial_baseline(x, y, [(400, 500), (700, 800)], degree=1)
    np.testing.assert_allclose(corrected, peak, atol=1e-6)


def test_savgol_reduces_noise_keeps_peak():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 100, 501)
    clean = np.exp(-0.5 * ((x - 50) / 5) ** 2)
    noisy = clean + rng.normal(0, 0.02, x.size)
    smooth = savgol_smooth(noisy, window=15, polyorder=3)
    assert np.std(smooth - clean) < np.std(noisy - clean)
    assert smooth.max() == pytest.approx(1.0, abs=0.03)


def test_savgol_short_signal_and_even_window():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = savgol_smooth(y, window=10, polyorder=2)  # pencere sinyalden uzun
    assert out.shape == y.shape


# ---------- kalite kontrolü ----------
from chemlab.processing import mask_to_ranges, unreliable_mask  # noqa: E402


def test_unreliable_mask_flags_noise_and_saturation():
    a = np.array([5.0, 0.1, 4.8, 0.3, 2.0, 1.2, 0.8, 0.5, 0.40, 0.38, 0.36, 0.35])
    m = unreliable_mask(a, pad=0)
    assert m[:5].all()          # zıplayan ve A > 3 olan noktalar
    assert not m[7:].any()      # düzgün azalan kısım güvenilir


def test_unreliable_mask_smooth_band_is_ok():
    x = np.arange(200.0, 701.0)
    a = 2.9 * np.exp(-(x - 200) / 8) + 0.5 * np.exp(-0.5 * ((x - 394) / 20) ** 2)
    assert not unreliable_mask(a).any()  # dik ama düzgün yükseliş gürültü değil


def test_mask_to_ranges():
    x = np.arange(10.0)
    m = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 1], bool)
    assert mask_to_ranges(x, m) == [(0.0, 1.0), (4.0, 4.0), (8.0, 9.0)]
