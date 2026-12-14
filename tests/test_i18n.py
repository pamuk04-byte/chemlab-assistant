"""İki dilli metinler ve İngilizce raporlar."""
import io
import pickle
from pathlib import Path

import numpy as np
import pytest

from chemlab.analysis import (
    analyze_conditions, analyze_ir, analyze_spectrum_set, find_ir_peaks, interpret_conditions,
    linear_calibration, run_uvvis_analysis, summarize_functional_groups,
)
from chemlab.i18n import MESSAGES, Msg, localize, status_text, text
from chemlab.io import (
    read_calibration, read_ir_spectrum, read_replicates, read_retention_table, read_samples,
    read_separation_table, read_spectrum_set, read_uvvis_spectrum,
)
from chemlab.report import (
    ReportInfo, build_gc_report, build_ir_report, build_spectrum_set_report, build_uvvis_report,
)

EX = Path(__file__).resolve().parent.parent / "data" / "examples"
# İngilizce raporda görünmemesi gereken Türkçe kelimeler / harfler
TURKISH_MARKERS = ["Yöntem", "Kalibrasyon", "Tablo ", "Şekil", "Numune", "Uyarı", "ğ", "ş", "ı"]


def _pdf_text(pdf: bytes) -> str:
    pypdf = pytest.importorskip("pypdf")
    return "".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)


def _assert_english(txt: str, allowed: tuple[str, ...] = ()):
    for word in TURKISH_MARKERS:
        if word in allowed:
            continue
        assert word not in txt, f"İngilizce raporda Türkçe ifade: {word!r}"


# ---------- katalog ----------
def test_every_message_has_both_languages_and_same_placeholders():
    import string
    for key, (tr, en) in MESSAGES.items():
        assert tr and en, key
        fields = lambda s: {f for _, f, _, _ in string.Formatter().parse(s) if f}  # noqa: E731
        assert fields(tr) == fields(en), key


def test_msg_behaves_like_turkish_str_and_renders_english():
    m = Msg("cal.low_r2", r2=0.85, thr=0.9)
    assert isinstance(m, str) and "doğrusallık" in m
    assert "linearity" in m.render("en")
    assert localize(m, "en") == m.render("en")
    assert localize("düz metin", "en") == "düz metin"
    assert pickle.loads(pickle.dumps(m)).render("en") == m.render("en")


def test_status_text():
    assert status_text("Aralık dışı (yüksek)", "en") == "above range"
    assert status_text("OK", "tr") == "OK"


def test_calibration_warnings_are_msgs():
    c = np.array([1e-4, 3e-4, 6e-4])
    cal = linear_calibration(c, 2400 * c)
    assert all(isinstance(w, Msg) for w in cal.warnings)
    assert any("Beer–Lambert" in w.render("en") for w in cal.warnings)


# ---------- IR: salisilik asit (CHEM 335 Exp 6) ----------
def test_salicylic_acid_intramolecular_hbond():
    x = np.arange(400.0, 4001.0, 2.0)
    bands = [(3230, 120, 0.5), (2900, 450, 0.4), (1655, 22, 1.5), (1610, 14, 0.5), (1483, 14, 0.4),
             (1295, 25, 0.9), (1210, 22, 0.7), (760, 15, 0.8)]
    a = sum(h / (1 + ((x - x0) / (w / 2)) ** 2) for x0, w, h in bands)
    summary = summarize_functional_groups(find_ir_peaks(x, a))
    keys = [m.key for m in summary]
    assert "ir.acid" in keys and "ir.acid_hbond" in keys
    assert any("salicylic" in m.render("en") for m in summary)


# ---------- İngilizce raporlar ----------
def test_uvvis_report_english():
    res = run_uvvis_analysis(read_uvvis_spectrum(EX / "kmno4_spectrum.csv"),
                             read_calibration(EX / "kmno4_calibration.csv"),
                             read_replicates(EX / "kmno4_blank.csv"), read_samples(EX / "kmno4_samples.csv"),
                             baseline_region_nm=(650, 700))
    txt = _pdf_text(build_uvvis_report(res, ReportInfo(language="en", purpose="To determine KMnO4.",
                                                       notes="The results agree.")))
    for s in ["UV-Vis Spectrophotometric Analysis Report", "Purpose", "Method", "Calibration",
              "Sample results", "above range", "Discussion", "Page 1"]:
        assert s in txt, s
    _assert_english(txt, allowed=("Numune",))  # "Numune A/B/C" örnek verideki numune adları


def test_spectrum_set_report_english_has_epsilon_table():
    recs, _ = read_spectrum_set(sorted((EX / "spectrum_set").glob("*.txt")))
    res = analyze_spectrum_set(recs)
    assert set(res.cross["analyte"]) == {"KMNO4", "NICL2"} and len(res.cross) == 4
    eps = res.cross.set_index(["analyte", "wavelength_nm"])["epsilon"]
    assert eps[("NICL2", res.analytes["NICL2"].wavelength_nm)] == pytest.approx(5.1, rel=0.02)
    txt = _pdf_text(build_spectrum_set_report(res, ReportInfo(language="en")))
    for s in ["Calibration at both wavelengths", "Molar absorptivity", "Mixture analysis", "Vierordt"]:
        assert s in txt, s
    _assert_english(txt)


def test_ir_report_english():
    df, k = read_ir_spectrum(EX / "ir_benzoic_acid.csv")
    txt = _pdf_text(build_ir_report(analyze_ir(df, k), ReportInfo(language="en", analyte="Benzoic acid")))
    for s in ["IR Spectroscopy Analysis Report", "Carboxylic acid", "fingerprint", "strong"]:
        assert s in txt, s
    _assert_english(txt)


def test_gc_report_english():
    sep = analyze_conditions(read_separation_table(EX / "gc_xylene_conditions.csv"))
    ret = read_retention_table(EX / "gc_identification.csv")
    txt = _pdf_text(build_gc_report(sep, interpret_conditions(sep, ret), ("p-Xylene", "o-Xylene"),
                                    ret.assign(name=["DCM", "Toluene", "p-Xylene", "o-Xylene"]),
                                    {"Enjektör sıcaklığı": "250 °C"}, ReportInfo(language="en")))
    for s in ["Gas Chromatography Analysis Report", "Injector temperature", "van Deemter",
              "Best separation", "Resolution"]:
        assert s in txt, s
    _assert_english(txt)


def test_text_helper():
    assert text("plot.wavelength", "en") == "Wavelength (nm)"
