"""Kromatografi: formüller, tanımlama, koşul analizi, yorum, rapor ve arayüz."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chemlab.analysis import (
    analyze_conditions, identify_peaks, interpret_conditions, plate_number,
    resolution_baseline, resolution_half_height, retention_factor,
)
from chemlab.analysis.chromatography import simulate_chromatogram
from chemlab.io import read_retention_table, read_separation_table
from chemlab.report import ReportInfo, build_gc_report

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "data" / "examples"


def test_resolution_formulas_agree_for_gaussian():
    # Gauss pikte taban genişliği w = 4σ, yarı yükseklik w½ = 2.355σ
    s1, s2 = 0.006, 0.007
    rb = resolution_baseline(1.5, 1.55, 4 * s1, 4 * s2)
    rh = resolution_half_height(1.5, 1.55, 2.3548 * s1, 2.3548 * s2)
    assert rh == pytest.approx(rb, rel=0.005)


def test_whiteboard_values_reproduced():
    # Tahtadaki örnek: 160 °C, 3 mL/min → Rs = 0.965
    assert resolution_half_height(1.465, 1.492, 0.015, 0.018) == pytest.approx(0.965, abs=5e-4)


def test_plate_number_and_retention_factor():
    assert plate_number(1.0, 0.01) == pytest.approx(8 * np.log(2) * 1e4)
    assert retention_factor(3.0, 1.0) == pytest.approx(2.0)


def test_identify_peaks_with_tolerance():
    ref = {"Toluen": 1.397, "p-Ksilen": 1.463, "o-Ksilen": 1.495}
    out = identify_peaks([1.465, 1.492, 1.700], ref, tolerance_min=0.01)
    assert [n for _, n, _ in out] == ["p-Ksilen", "o-Ksilen", None]


def test_example_tables_and_reported_rs():
    sep = read_separation_table(EX / "gc_xylene_conditions.csv")
    res = analyze_conditions(sep, t_m=1.0, column_length_m=30)
    assert (res["Rs_diff"].abs() < 1e-3).all()              # elle hesaplananlarla aynı
    assert res["baseline_separated"].sum() == 3
    assert {"k1", "k2", "alpha", "H1_mm"} <= set(res.columns)
    assert (res["alpha"] > 1).all()


def test_interpretation_trends():
    sep = read_separation_table(EX / "gc_xylene_conditions.csv")
    ret = read_retention_table(EX / "gc_identification.csv")
    text = " ".join(interpret_conditions(analyze_conditions(sep), ret))
    assert "120 °C, 3 mL/min" in text           # en iyi koşul
    assert "van Deemter" in text                  # ara akışta optimum
    assert "kaynama noktası sırasıyla aynı" in text


def test_reference_relative_retention_flow_independent():
    sep = read_separation_table(EX / "gc_xylene_conditions.csv")
    res = analyze_conditions(sep)
    at140 = res[res["temperature_C"] == 140]
    raw = at140["delta_tR"] / at140[["tR1", "tR2"]].mean(axis=1)
    assert raw.max() / raw.min() > 1.4                          # ham oran akışla çok değişiyor
    assert at140["r_ref"].max() / at140["r_ref"].min() < 1.05   # referanslı oran ~sabit
    text = " ".join(interpret_conditions(res))
    assert "akıştan neredeyse bağımsız" in text


def test_no_reference_column_means_no_r_ref():
    sep = read_separation_table(EX / "gc_xylene_conditions.csv").drop(columns="tRef")
    assert "r_ref" not in analyze_conditions(sep)


def test_gaussian_area_matches_numeric_integral():
    from chemlab.analysis.chromatography import gaussian_area
    t = np.linspace(0, 2, 200001)
    y = 5000 * simulate_chromatogram([("A", 1.0, 0.02)], t)
    from scipy.integrate import trapezoid  # np.trapz NumPy 2.4te kaldırıldı
    assert gaussian_area(5000, 0.02) == pytest.approx(trapezoid(y, t), rel=1e-4)


def test_area_ratio_and_interpretation():
    res = analyze_conditions(read_separation_table(EX / "gc_xylene_conditions.csv"))
    assert res["area_ratio"].mean() == pytest.approx(1.36, abs=0.01)
    text = " ".join(interpret_conditions(res))
    assert "Alan oranı" in text and "kütle kesri ≈ 0.58" in text


def test_no_heights_no_area():
    sep = read_separation_table(EX / "gc_xylene_conditions.csv").drop(columns=["h1", "h2"])
    assert "area_ratio" not in analyze_conditions(sep)


def test_simulated_peak_has_correct_fwhm():
    t = np.linspace(0, 2, 20001)
    y = simulate_chromatogram([("A", 1.0, 0.02)], t)
    above = t[y >= 0.5]
    assert above.max() - above.min() == pytest.approx(0.02, abs=2e-4)  # ızgara adımı 1e-4 min


def test_missing_columns_error(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("temperature_C,flow_mL_min\n140,3\n")
    with pytest.raises(ValueError, match="Eksik"):
        read_separation_table(f)


def test_gc_report():
    pypdf = pytest.importorskip("pypdf")
    sep = analyze_conditions(read_separation_table(EX / "gc_xylene_conditions.csv"))
    ret = read_retention_table(EX / "gc_identification.csv")
    pdf = build_gc_report(sep, interpret_conditions(sep, ret), ("p-Ksilen", "o-Ksilen"), ret,
                          {"Enjektör sıcaklığı": "250 °C"}, ReportInfo(title="GC Raporu"))
    text = "".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    for s in ["GC Raporu", "250 °C", "2.180", "Toluen", "Sonuç ve yorum", "bağıl alıkonma", "1.195"]:
        assert s in text


def test_chromatography_page_runs():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "views" / "chromatography.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("Rs değerleri elle hesaplananlarla uyumlu" in s.value for s in at.success)
