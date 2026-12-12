import numpy as np
import pytest

from chemlab.analysis import (
    concentration_uncertainty, detect_peaks, find_lambda_max,
    linear_calibration, predict_concentration,
)


# ---------- pikler ----------
def _two_peaks():
    x = np.arange(400.0, 701.0, 1.0)  # nm
    y = 1.0 * np.exp(-0.5 * ((x - 450) / 10) ** 2) + 0.5 * np.exp(-0.5 * ((x - 600) / 10) ** 2)
    return x, y


def test_detect_peaks_positions_and_fwhm():
    x, y = _two_peaks()
    peaks = detect_peaks(x, y)
    assert peaks["position"].tolist() == [450, 600]  # yüksekliğe göre sıralı
    # Gauss için FWHM = 2·sqrt(2·ln2)·σ ≈ 2.355·σ
    assert peaks["fwhm"].iloc[0] == pytest.approx(2.355 * 10, rel=0.03)


def test_detect_peaks_none():
    x = np.linspace(0, 10, 50)
    assert detect_peaks(x, np.zeros_like(x)).empty


def test_find_lambda_max_with_window():
    x, y = _two_peaks()
    assert find_lambda_max(x, y) == (450.0, pytest.approx(1.0))
    assert find_lambda_max(x, y, window=(550, 700))[0] == 600.0


# ---------- kalibrasyon ----------
EPS = 2400.0  # L/mol/cm
C = np.array([2e-5, 5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4])  # mol/L


def test_perfect_beer_lambert():
    cal = linear_calibration(C, EPS * 1.0 * C, path_length_cm=1.0)
    assert cal.slope == pytest.approx(EPS)
    assert cal.intercept == pytest.approx(0, abs=1e-12)
    assert cal.r_squared == pytest.approx(1.0)
    assert cal.molar_absorptivity == pytest.approx(EPS)


def test_path_length_changes_epsilon():
    # b = 0.5 cm küvet: aynı eğim ⇒ ε iki katı
    cal = linear_calibration(C, EPS * C, path_length_cm=0.5)
    assert cal.molar_absorptivity == pytest.approx(2 * EPS)


def test_lod_loq_formula():
    rng = np.random.default_rng(1)
    a = EPS * C + rng.normal(0, 0.004, C.size)
    cal = linear_calibration(C, a)
    assert cal.lod_mol_L == pytest.approx(3.3 * cal.s_yx / cal.slope)
    assert cal.loq_mol_L == pytest.approx(10 * cal.s_yx / cal.slope)
    assert cal.loq_mol_L > cal.lod_mol_L


def test_lod_uses_blank_sd_when_given():
    blank = np.array([0.001, 0.003, -0.002, 0.000, 0.002, -0.001, 0.001, 0.004, -0.003, 0.000])
    cal = linear_calibration(C, EPS * C + 0.001 * np.sin(C * 1e4), blank_absorbance=blank)
    sd = np.std(blank, ddof=1)  # örneklem std. sapması (n-1)
    assert cal.sigma_source == "blank"
    assert cal.lod_mol_L == pytest.approx(3.3 * sd / cal.slope)
    assert not any("Kör" in w for w in cal.warnings)  # 10 ölçüm: uyarı yok


def test_without_blank_falls_back_to_syx_with_warning():
    cal = linear_calibration(C, EPS * C + 0.001 * np.sin(C * 1e4))
    assert cal.sigma_source == "s_yx"
    assert cal.sigma == pytest.approx(cal.s_yx)
    assert any("Kör ölçümü verilmedi" in w for w in cal.warnings)


def test_few_blank_replicates_warning():
    cal = linear_calibration(C, EPS * C, blank_absorbance=[0.001, -0.001, 0.002])
    assert any("3 kez" in w for w in cal.warnings)


def test_r2_threshold():
    rng = np.random.default_rng(5)
    a = EPS * C + rng.normal(0, 0.03, C.size)  # gürültülü ⇒ R² ~0.98
    cal = linear_calibration(C, a)
    assert 0.900 < cal.r_squared < 0.995
    assert not any("R²" in w for w in cal.warnings)  # varsayılan eşik 0.900
    strict = linear_calibration(C, a, r2_threshold=0.995)
    assert any("R²" in w for w in strict.warnings)


def test_warning_high_absorbance():
    c = np.array([1e-4, 3e-4, 6e-4])
    cal = linear_calibration(c, EPS * c)  # A en fazla 1.44
    assert any("Beer-Lambert" in w for w in cal.warnings)


def test_too_few_points():
    with pytest.raises(ValueError):
        linear_calibration([1e-5, 2e-5], [0.02, 0.04])


def test_predict_concentration_roundtrip():
    cal = linear_calibration(C, EPS * C + 0.01)
    assert predict_concentration(cal, EPS * 1.23e-4 + 0.01) == pytest.approx(1.23e-4)


def test_uncertainty_smallest_near_centroid_and_shrinks_with_replicates():
    rng = np.random.default_rng(2)
    cal = linear_calibration(C, EPS * C + rng.normal(0, 0.004, C.size))
    a_mid = cal.slope * C.mean() + cal.intercept
    a_edge = cal.slope * C.max() + cal.intercept
    s_mid = concentration_uncertainty(cal, C, a_mid)
    assert s_mid < concentration_uncertainty(cal, C, a_edge)
    assert concentration_uncertainty(cal, C, a_mid, n_replicates=3) < s_mid


def test_lambda_max_ignores_edge_rise():
    # NiCl₂ benzeri: 200 nm'de yüksek kuyruk (A = 2.9) + 394 nm'de gerçek bant
    x = np.arange(200.0, 701.0)
    y = 2.9 * np.exp(-(x - 200) / 8) + 0.55 * np.exp(-0.5 * ((x - 394) / 20) ** 2)
    assert find_lambda_max(x, y)[0] == 394.0


def test_lambda_max_ignores_noise_with_valid_mask():
    from chemlab.processing import unreliable_mask
    rng = np.random.default_rng(0)
    x = np.arange(200.0, 701.0)
    y = 0.17 * np.exp(-0.5 * ((x - 525) / 20) ** 2)
    y[:45] = rng.uniform(0, 5, 45)  # 200–245 nm: detektör gürültüsü (0–5 arası zıplama)
    wl, a = find_lambda_max(x, y, valid=~unreliable_mask(y))
    assert wl == 525.0


def test_lambda_max_monotonic_falls_back_to_max():
    x = np.arange(400.0, 501.0)
    assert find_lambda_max(x, 1 - (x - 400) / 200)[0] == 400.0


def test_lambda_max_ignores_point_next_to_unreliable_region():
    x = np.arange(200.0, 301.0)
    y = 0.05 - 0.0001 * (x - 200)       # monoton azalan zemin
    y[60] += 0.02                        # 260 nm'de gerçek (küçük) pik
    y[60 - 1] += 0.01; y[60 + 1] += 0.01
    valid = np.ones_like(x, bool); valid[:40] = False
    y[39] = -1.0                         # güvenilmez bölgenin son noktası düşük
    assert find_lambda_max(x, y, valid=valid, min_prominence=0.005)[0] == 260.0
