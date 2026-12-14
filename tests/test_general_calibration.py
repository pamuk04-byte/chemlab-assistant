"""Genel kalibrasyon: lineer/log modeller, Mandel, standart katma, birimler, hazır ayarlar, sayfa."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chemlab.analysis.general_calibration import (
    added_concentration, calibrate, check_linearity, convert, mandel_test, nernst_slope_mV,
    standard_addition,
)
from chemlab.presets import PRESETS
from chemlab.report import ReportInfo
from chemlab.report.general_pdf import build_general_report

ROOT = Path(__file__).resolve().parent.parent


def _std(c, y):
    return pd.DataFrame({"concentration": c, "signal": y})


# ---------- yardımcılar ----------
def test_nernst_slope():
    assert nernst_slope_mV(-1, 25) == pytest.approx(-59.16, abs=0.01)
    assert nernst_slope_mV(2, 25) == pytest.approx(29.58, abs=0.01)


def test_unit_conversion():
    assert convert(98, "mg/L", "mg/mL") == pytest.approx(0.098)
    assert convert(1, "ppm", "µg/L") == pytest.approx(1000)
    with pytest.raises(ValueError):
        convert(1, "mol/L", "ppm")


# ---------- doğrusallık ----------
def test_mandel_linear_vs_curved():
    rng = np.random.default_rng(0)
    c = np.linspace(0, 10, 8)
    assert mandel_test(c, 2 * c + rng.normal(0, 0.05, c.size))[1] > 0.05
    assert mandel_test(c, 2 * c - 0.15 * c ** 2 + rng.normal(0, 0.05, c.size))[1] < 0.05
    assert mandel_test(c, 2 * c)[1] == 1.0  # kusursuz doğru: eğrilik yok


def test_linear_range_suggestion():
    rng = np.random.default_rng(1)
    c = np.array([0, 1, 2, 3, 4, 5, 8, 12, 16.0])
    y = np.where(c <= 5, 10 * c, 50 + 4 * (c - 5)) + rng.normal(0, 0.05, c.size)  # 5'ten sonra bükülme
    lin = check_linearity(c, y)
    assert not lin.is_linear and lin.suggested_max_conc == 5


# ---------- lineer model: seyreltme, % hata, durum ----------
def test_linear_with_dilution_and_percent_error():
    c = np.array([1, 2, 3, 4, 5.0])
    smp = pd.DataFrame({"name": ["Cola"] * 2, "signal": [2.0 * 1.9] * 2, "dilution": 50, "reference": 0.098})
    r = calibrate("Caffeine", _std(c, 2 * c), smp, conc_unit="ppm", out_unit="mg/mL")
    s = r.samples.iloc[0]
    assert s["c_measured"] == pytest.approx(1.9)
    assert s["c_original"] == pytest.approx(1.9 * 50 / 1000)       # ppm × 50 → mg/mL
    assert s["pct_error"] == pytest.approx(abs(0.095 - 0.098) / 0.098 * 100)
    assert s["status"] == "OK"


def test_linear_status_above_range():
    c = np.array([1, 2, 3, 4.0])
    r = calibrate("X", _std(c, c), pd.DataFrame({"name": ["S"], "signal": [9.0]}))
    assert r.samples.iloc[0]["status"] == "Aralık dışı (yüksek)"


def test_exclude_above_marks_unused():
    c = np.array([0, 1, 2, 3, 10.0])
    r = calibrate("X", _std(c, [0, 1, 2, 3, 6.0]), exclude_above=3)
    assert r.n == 4 and not r.standards.loc[r.standards["concentration"] == 10, "used"].iloc[0]
    assert r.slope == pytest.approx(1.0)


# ---------- log modeli (ISE) ----------
def test_log_model_fluoride_percent_ww():
    c = np.array([0, 2.5, 5, 10, 20, 40, 80.0])
    E = 110 - 59.16 * np.log10(np.where(c > 0, c, 1))
    smp = pd.DataFrame({"name": ["Paste"], "signal": [110 - 59.16 * np.log10(4.0)]})
    r = calibrate("F", _std(c, E), smp, model="log", z=-1, sample_mass_mg=200, flask_volume_mL=250)
    assert r.n == 6                                             # 0 ppm dışarıda
    assert r.nernst_percent == pytest.approx(100, abs=0.1)
    s = r.samples.iloc[0]
    assert s["c_measured"] == pytest.approx(4.0, rel=1e-6)
    assert s["pct_ww"] == pytest.approx(4.0 * 0.250 / 200 * 100)  # mg/L × L / mg × 100
    assert any(m.key == "gen.log_zero" for m in r.warnings)


def test_log_model_below_range_and_sub_nernstian_warning():
    c = np.array([1, 10, 100.0])
    r = calibrate("F", _std(c, 100 - 45 * np.log10(c)), pd.DataFrame({"name": ["S"], "signal": [100 - 45 * np.log10(0.5)]}),
                  model="log", z=-1)
    assert r.samples.iloc[0]["status"] == "Aralık dışı (düşük)"
    assert any(m.key == "gen.nernst_off" for m in r.warnings)


# ---------- standart katma ----------
def test_standard_addition_recovers_and_detects_matrix():
    added = added_concentration([0, 1, 2, 4, 8], c_std=10, v_flask_mL=50)
    true_flask = 0.4
    sig = 0.05 * (added + true_flask)
    sa = standard_addition(added, sig, v_sample_mL=25, v_flask_mL=50, external_slope=0.065)
    assert sa.c_in_flask == pytest.approx(true_flask)
    assert sa.c_sample == pytest.approx(0.8)
    assert sa.matrix_ratio == pytest.approx(0.05 / 0.065)
    assert any(m.key == "gen.matrix_effect" for m in sa.warnings)


def test_standard_addition_needs_points():
    with pytest.raises(ValueError):
        standard_addition([0, 1], [0.1, 0.2])


# ---------- hazır ayarlar ve rapor ----------
@pytest.mark.parametrize("key", list(PRESETS))
def test_presets_run_and_report(key):
    pypdf = pytest.importorskip("pypdf")
    p = PRESETS[key]
    res = [calibrate(a, p.standards[p.standards["analyte"] == a], p.samples[p.samples["analyte"] == a],
                     model=p.model, conc_unit=p.conc_unit, out_unit=p.out_unit, z=p.z,
                     sample_mass_mg=p.sample_mass_mg, flask_volume_mL=p.flask_volume_mL)
           for a in dict.fromkeys(p.standards["analyte"])]
    sa = None
    if p.std_addition is not None:
        sa = standard_addition(added_concentration(p.std_addition["added_mL"], p.sa_c_std, p.sa_v_flask_mL),
                               p.std_addition["signal"], p.sa_v_sample_mL, p.sa_v_flask_mL, res[0].slope)
    pdf = build_general_report(res, p.signal_en, ReportInfo(language="en"), sa=sa)
    txt = "".join(pg.extract_text() for pg in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    assert "Calibration Analysis Report" in txt and "Method" in txt


def test_preset_expected_values():
    p = PRESETS["exp9"]
    r = calibrate("Caffeine", p.standards, p.samples, out_unit="mg/mL")
    assert r.samples["pct_error"].max() < 6
    p = PRESETS["exp7"]
    r = calibrate("F⁻", p.standards, p.samples, model="log", sample_mass_mg=200, flask_volume_mL=250)
    assert r.samples.iloc[0]["status"] == "Aralık dışı (düşük)"   # manueldeki seriyle numune aralık altında
    assert r.samples.iloc[0]["pct_ww"] == pytest.approx(0.145, rel=0.05)


def test_calibration_page_runs_all_presets():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    for key in PRESETS:
        at = AppTest.from_file(str(ROOT / "views" / "calibration.py"), default_timeout=120).run()
        at.selectbox[0].set_value(key).run()
        assert not at.exception, key
        [b for b in at.button if b.label == "PDF oluştur"][0].click().run()
        assert at.session_state[f"gen_pdf_{key}"].startswith(b"%PDF"), key
