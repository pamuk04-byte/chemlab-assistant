import io

import numpy as np
import pandas as pd
import pytest

from chemlab.analysis import run_uvvis_analysis
from chemlab.report import ReportInfo, build_uvvis_report, fmt_sci, fmt_with_uncertainty


# ---------- biçimlendirme ----------
@pytest.mark.parametrize("x, expected", [
    (1.234e-4, "1.23 × 10⁻⁴"),
    (2406.8, "2.41 × 10³"),
    (0.482, "0.482"),
    (0, "0"),
    (float("nan"), "—"),
])
def test_fmt_sci(x, expected):
    assert fmt_sci(x) == expected


def test_fmt_with_uncertainty():
    assert fmt_with_uncertainty(1.2233e-4, 9.7e-7) == "(1.2233 ± 0.0097) × 10⁻⁴"
    assert fmt_with_uncertainty(6.8e-6, 1.1e-6) == "(6.8 ± 1.1) × 10⁻⁶"
    assert fmt_with_uncertainty(5.0, 0.12) == "(5.00 ± 0.12)"
    assert fmt_with_uncertainty(0.3742, 0.0098) == "(0.3742 ± 0.0098)"


# ---------- PDF ----------
def _analysis():
    c = np.array([2e-5, 5e-5, 1e-4, 2e-4, 3e-4])
    rng = np.random.default_rng(0)
    wl = np.arange(400.0, 701.0)
    return run_uvvis_analysis(
        spectrum=pd.DataFrame({"wavelength_nm": wl,
                               "absorbance": 0.5 * np.exp(-0.5 * ((wl - 525) / 20) ** 2)}),
        standards=pd.DataFrame({"concentration_mol_L": c,
                                "absorbance": 2400 * c + rng.normal(0, 0.002, c.size)}),
        blank_absorbance=rng.normal(0, 0.002, 10),
        samples=pd.DataFrame({"name": ["Örnek-1"] * 2, "absorbance": [0.30, 0.31]}),
        baseline_region_nm=(650, 700),
    )


def _pdf_text(pdf: bytes) -> str:
    pypdf = pytest.importorskip("pypdf")
    return "".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)


def test_pdf_is_valid_and_contains_sections():
    pdf = build_uvvis_report(_analysis(), ReportInfo(experiment="Test deneyi", author="Ğüşİöç"))
    assert pdf.startswith(b"%PDF")
    text = _pdf_text(pdf)
    for expected in ["Yöntem", "Absorpsiyon spektrumu", "Kalibrasyon", "Numune sonuçları",
                     "LOD", "Ğüşİöç", "Örnek-1", "λ"]:
        assert expected in text


def test_pdf_without_spectrum_or_samples():
    res = _analysis()
    res.wavelength_nm, res.samples = None, []
    text = _pdf_text(build_uvvis_report(res))
    assert "Absorpsiyon spektrumu" not in text
    assert "Numune sonuçları" not in text
    assert "Kalibrasyon" in text
