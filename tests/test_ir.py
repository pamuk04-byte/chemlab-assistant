"""IR: dönüşümler, okuma, pik atama, özet, rapor ve arayüz."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chemlab.analysis import analyze_ir, find_ir_peaks, ir_band_candidates, summarize_functional_groups
from chemlab.io import guess_y_kind, read_ir_spectrum
from chemlab.processing import absorbance_to_transmittance, transmittance_to_absorbance
from chemlab.report import ReportInfo, build_ir_report

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "data" / "examples"


# ---------- dönüşümler ----------
def test_transmittance_absorbance_roundtrip():
    assert transmittance_to_absorbance([100, 10, 1]) == pytest.approx([0, 1, 2])
    a = np.array([0.0, 0.3, 1.5])
    np.testing.assert_allclose(transmittance_to_absorbance(absorbance_to_transmittance(a)), a)


def test_zero_transmittance_is_clipped():
    assert np.isfinite(transmittance_to_absorbance([0.0, -1.0])).all()


# ---------- okuma ----------
@pytest.mark.parametrize("y, expected", [
    (np.array([95, 90, 20, 93]), "percent_t"),
    (np.array([0.95, 0.9, 0.2, 0.93]), "fraction_t"),
    (np.array([0.02, 0.05, 0.9, 0.03]), "absorbance"),
])
def test_guess_y_kind(y, expected):
    assert guess_y_kind(y) == expected


def test_read_ir_percent_t_descending_axis(tmp_path):
    f = tmp_path / "ir.csv"
    f.write_text("Wavenumber (cm-1),%T\n4000,95\n3000,50\n2000,10\n")
    df, kind = read_ir_spectrum(f)
    assert kind == "percent_t"
    assert df["wavenumber_cm-1"].tolist() == [2000, 3000, 4000]  # artan sıraya çevrildi
    assert df["absorbance"].iloc[0] == pytest.approx(1.0)        # %T = 10 → A = 1


def test_read_ir_headerless_names_and_override(tmp_path):
    f = tmp_path / "ir.txt"
    f.write_text("x;y\n1000;0,5\n1100;0,2\n")  # sütun adları tanınmıyor, 2 sütun
    df, kind = read_ir_spectrum(f, y_kind="absorbance")
    assert kind == "absorbance"
    assert df["transmittance_pct"].iloc[0] == pytest.approx(100 * 10 ** -0.5)


# ---------- atamalar ----------
def test_band_candidates_priority_and_shape():
    assert ir_band_candidates(1742)[0].group == "Ester C=O"
    assert ir_band_candidates(1240)[0].group.startswith("Alkol / eter / ester")
    # Keskin 2984 pik: geniş asit O–H'ye atanmaz
    assert all(not c.broad for c in ir_band_candidates(2984, fwhm_cm1=25))
    # Geniş 3000 bant: asit O–H önde
    assert ir_band_candidates(3000, fwhm_cm1=400)[0].group == "Karboksilik asit O–H"


def _synthetic(bands, x=np.arange(400.0, 4001.0, 2.0)):
    a = sum(h / (1 + ((x - x0) / (w / 2)) ** 2) for x0, w, h in bands)
    return x, a


def test_find_ir_peaks_positions_and_intensity():
    x, a = _synthetic([(1740, 20, 1.5), (2960, 20, 0.4), (1240, 30, 1.0)])
    p = find_ir_peaks(x, a)
    assert p["wavenumber_cm-1"].tolist() == [2960, 1740, 1240]  # azalan sırada
    assert p.set_index("wavenumber_cm-1").loc[1740, "intensity"] == "güçlü"
    assert p.set_index("wavenumber_cm-1").loc[1240, "region"] == "parmak izi"


def test_summary_ester_vs_acid():
    ester = find_ir_peaks(*_synthetic([(1742, 20, 1.5), (1240, 30, 1.2), (2980, 20, 0.4)]))
    assert any("Ester" in s for s in summarize_functional_groups(ester))
    acid = find_ir_peaks(*_synthetic([(2950, 450, 0.5), (1690, 25, 1.4), (1290, 30, 0.9)]))
    out = summarize_functional_groups(acid)
    assert any("Karboksilik asit" in s for s in out)
    assert not any("Ester" in s for s in out)


def test_summary_aryl_ketone():
    p = find_ir_peaks(*_synthetic([(1685, 22, 1.5), (3060, 25, 0.2), (1598, 14, 0.5),
                                   (1449, 16, 0.4), (1265, 28, 1.0)]))
    assert any("aril keton" in s for s in summarize_functional_groups(p))


def test_no_peaks_on_flat_spectrum():
    x = np.arange(400.0, 4001.0, 2.0)
    assert find_ir_peaks(x, np.zeros_like(x)).empty
    assert summarize_functional_groups(find_ir_peaks(x, np.zeros_like(x))) == []


# ---------- örnek dosyalar, rapor ----------
@pytest.mark.parametrize("fname, expect", [
    ("ir_ethyl_acetate.csv", "Ester"),
    ("ir_benzoic_acid.csv", "Karboksilik asit"),
])
def test_examples_identified(fname, expect):
    df, kind = read_ir_spectrum(EX / fname)
    assert any(expect in s for s in analyze_ir(df, kind).summary)


def test_ir_report():
    pypdf = pytest.importorskip("pypdf")
    df, kind = read_ir_spectrum(EX / "ir_ethyl_acetate.csv")
    pdf = build_ir_report(analyze_ir(df, kind), ReportInfo(title="IR Raporu", analyte="Etil asetat"))
    text = "".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    for expected in ["IR Raporu", "Etil asetat", "1742", "Ester", "parmak izi"]:
        assert expected in text


def test_ir_page_runs():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "views" / "ir.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 3
    at.selectbox[0].set_value("Benzoik asit (aromatik karboksilik asit)").run()
    assert not at.exception
    assert any("Karboksilik" in m.value for m in at.markdown)
