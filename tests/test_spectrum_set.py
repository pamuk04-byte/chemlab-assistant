"""Spektrum seti: dosya adı çözümleme, karışım çözümü, uçtan uca analiz ve rapor."""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chemlab.analysis import absorbance_at, analyze_spectrum_set, solve_mixture
from chemlab.io import parse_sample_name, pretty_analyte, read_spectrum_set
from chemlab.report import build_spectrum_set_report

ROOT = Path(__file__).resolve().parent.parent
SET_DIR = ROOT / "data" / "examples" / "spectrum_set"


# ---------- dosya adları ----------
@pytest.mark.parametrize("name, expected", [
    ("2E-4KMNO4.txt", ("standard", "KMNO4", 2e-4)),
    ("1E-1NICL2", ("standard", "NICL2", 0.1)),
    ("1e-1_NiCl2.csv", ("standard", "NICL2", 0.1)),
    ("0.05M NiCl2", ("standard", "NICL2", 0.05)),     # uzantısız, noktalı ad
    ("0,1 M CuSO4.txt", ("standard", "CUSO4", 0.1)),   # ondalık virgül
    ("1E-4MGCL2.txt", ("standard", "MGCL2", 1e-4)),    # M harfi analite ait, birim değil
    ("KMNO4UNK.txt", ("unknown", "KMNO4", None)),
    ("KMnO4_unknown2.txt", ("unknown", "KMNO4", None)),
    ("MIXTUREUNK.txt", ("unknown", "MIXTURE", None)),
])
def test_parse_sample_name(name, expected):
    kind, analyte, c = parse_sample_name(name)
    assert (kind, analyte) == expected[:2]
    assert c == (pytest.approx(expected[2]) if expected[2] is not None else None)


def test_parse_sample_name_invalid():
    with pytest.raises(ValueError, match="okunamadı"):
        parse_sample_name("spektrum.txt")


def test_pretty_analyte():
    assert pretty_analyte("KMNO4") == "KMnO₄"
    assert pretty_analyte("XYZ") == "XYZ"


def test_read_spectrum_set_skips_bad_files(tmp_path):
    (tmp_path / "1E-4KMNO4.txt").write_text("Wavelength nm.,Abs.\n500,0.1\n501,0.2\n")
    (tmp_path / "rastgele.txt").write_text("Wavelength nm.,Abs.\n500,0.1\n")
    recs, errs = read_spectrum_set(sorted(tmp_path.iterdir()))
    assert [r.name for r in recs] == ["1E-4KMNO4"]
    assert len(errs) == 1 and "rastgele" in errs[0]


# ---------- karışım ----------
def test_absorbance_at_interpolates():
    assert absorbance_at([500, 502], [0.1, 0.3], 501) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        absorbance_at([500, 502], [0.1, 0.3], 600)


def test_solve_mixture_exact_two_component():
    # Sütunlar: KMnO₄, NiCl₂; satırlar: 525 nm, 394 nm
    S = np.array([[2400.0, 0.1], [150.0, 5.1]])
    c_true = np.array([6e-5, 0.12])
    res = solve_mixture(S, S @ c_true, ["KMNO4", "NICL2"], [525, 394])
    np.testing.assert_allclose(res.concentrations_mol_L, c_true, rtol=1e-10)
    assert res.condition_number < 2  # ölçekten bağımsız, spektrumlar farklı
    assert not res.warnings


def test_solve_mixture_warns_on_similar_spectra_and_negative():
    S = np.array([[1.0, 1.0], [1.0, 1.01]])  # neredeyse aynı spektrumlar
    res = solve_mixture(S, np.array([1.0, 0.99]), ["A", "B"], [400, 500])
    assert any("Koşul sayısı" in w for w in res.warnings)
    assert any("negatif" in w for w in res.warnings)


def test_solve_mixture_needs_enough_wavelengths():
    with pytest.raises(ValueError):
        solve_mixture(np.ones((1, 2)), [1.0], ["A", "B"], [400])


# ---------- uçtan uca (sentetik örnek set) ----------
@pytest.fixture(scope="module")
def example_set():
    if not SET_DIR.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_example_data.py")], check=True)
    recs, errs = read_spectrum_set(sorted(SET_DIR.glob("*.txt")))
    assert not errs
    return recs


def test_example_set_recovers_true_values(example_set):
    res = analyze_spectrum_set(example_set)
    k, n = res.analytes["KMNO4"], res.analytes["NICL2"]
    assert k.wavelength_nm == pytest.approx(525, abs=2)
    assert n.wavelength_nm == pytest.approx(394, abs=2)
    assert k.calibration.molar_absorptivity == pytest.approx(2400, rel=0.02)
    assert n.calibration.molar_absorptivity == pytest.approx(5.1, rel=0.02)
    assert k.unknowns[0].concentration_mol_L == pytest.approx(8.0e-5, rel=0.02)
    assert n.unknowns[0].concentration_mol_L == pytest.approx(0.15, rel=0.02)
    (mix,) = res.mixtures
    c = dict(zip(mix.analytes, mix.concentrations_mol_L))
    assert c["KMNO4"] == pytest.approx(6.0e-5, rel=0.03)
    assert c["NICL2"] == pytest.approx(0.12, rel=0.03)


def test_manual_wavelength_override(example_set):
    res = analyze_spectrum_set(example_set, wavelengths_nm={"KMNO4": 545})
    assert res.analytes["KMNO4"].wavelength_nm == 545
    assert not res.analytes["KMNO4"].wavelength_auto
    assert res.analytes["NICL2"].wavelength_auto


def test_noise_region_excluded_from_lambda(example_set):
    res = analyze_spectrum_set(example_set)
    for s in res.spectra:
        if s.record.analyte == "KMNO4":
            assert s.unreliable[s.wavelength_nm <= 245].all()  # gürültülü bölge işaretli


def test_mixture_requires_two_analytes(example_set):
    only_k = [r for r in example_set if r.analyte in ("KMNO4", "MIXTURE")]
    res = analyze_spectrum_set(only_k)
    assert not res.mixtures
    assert any("en az 2" in w for w in res.warnings)


def test_spectrum_set_report(example_set):
    pypdf = pytest.importorskip("pypdf")
    pdf = build_spectrum_set_report(analyze_spectrum_set(example_set))
    text = "".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    for expected in ["KMnO₄", "NiCl₂", "Karışım analizi", "Vierordt", "MIXTUREUNK"]:
        assert expected in text
