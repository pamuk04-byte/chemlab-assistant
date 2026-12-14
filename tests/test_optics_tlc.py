"""CHEM 335 Exp 2 (fiber optik), Exp 6 (IR karşılaştırma), Exp 10 (TLC)."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chemlab.analysis import analyze_ir
from chemlab.analysis.optics import band_stats, compare_peak_lists, read_xy, rf_table, transmittance
from chemlab.io import read_ir_spectrum

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "data" / "examples"


def test_read_xy_ocean_optics_format():
    txt = ("OOIBase32 Version 2.0.6.5 Data File\n++++\nIntegration Time (usec): 100000\n"
           ">>>>>Begin Processed Spectral Data<<<<<\n400.00\t10.5\n400.50\t11.0\n401.00\t12.5\n"
           ">>>>>End Processed Spectral Data<<<<<\n")
    df = read_xy(io.BytesIO(txt.encode()))
    assert df["x"].tolist() == [400.0, 400.5, 401.0] and df["y"].iloc[2] == 12.5


def test_read_xy_decimal_comma_tab():
    df = read_xy(io.BytesIO("500,0\t1,5\n501,0\t2,5\n502,0\t3,5\n".encode()))
    assert df["y"].tolist() == [1.5, 2.5, 3.5]


def test_transmittance_and_dark():
    t, a = transmittance([510, 260], [1010, 1010], i_dark=10)
    assert t == pytest.approx([0.5, 0.25]) and a == pytest.approx([0.30103, 0.60206], abs=1e-5)
    t, _ = transmittance([5, 500], [1, 1000])          # I₀ çok düşük → güvenilmez
    assert np.isnan(t[0])


def test_band_stats_gaussian_fwhm():
    x = np.arange(400, 700, 0.5)
    b = band_stats(x, np.exp(-0.5 * ((x - 530) / 18) ** 2))
    assert b["lambda_max_nm"] == 530 and b["ebw_nm"] == pytest.approx(2.3548 * 18, rel=0.01)


def test_rf_table_and_validation():
    rf = rf_table(pd.DataFrame({"compound": ["A"], "solvent": ["Methanol"], "spot_cm": [3.0], "front_cm": [6.0]}))
    r = rf.iloc[0]
    assert (r["Rf"], r["k"], r["CV"], r["polarity_index"]) == pytest.approx((0.5, 1.0, 2.0, 5.1))
    with pytest.raises(ValueError):
        rf_table(pd.DataFrame({"compound": ["A"], "solvent": ["x"], "spot_cm": [7.0], "front_cm": [6.0]}))


def test_manual_tlc_example_eq():
    # Manuel Tablo 10.1: t = 4.9 CV → k = 3.9 → R_f = 1/(1 + k) = 0.204
    rf = rf_table(pd.DataFrame({"compound": ["DY"], "solvent": ["hexane"], "spot_cm": [1.5], "front_cm": [7.3]}))
    assert 1 / (1 + rf.iloc[0]["k"]) == pytest.approx(rf.iloc[0]["Rf"])


def test_compare_peak_lists():
    cmp = compare_peak_lists([1686, 1602, 708], [1654, 1610, 760], tol_cm1=35)
    row = cmp[cmp["wn_a"] == 1686].iloc[0]
    assert row["wn_b"] == 1654 and row["shift_cm-1"] == -32
    assert cmp["wn_a"].isna().sum() == 1 and cmp["wn_b"].isna().sum() == 1   # 708 ve 760 eşleşmez


def test_salicylic_example_detects_hbond():
    df, k = read_ir_spectrum(EX / "ir_salicylic_acid.csv")
    keys = [m.key for m in analyze_ir(df, k).summary]
    assert "ir.acid" in keys and "ir.acid_hbond" in keys


def test_tools_page_example_results():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "views" / "tools.py"), default_timeout=120).run()
    assert not at.exception
    assert any("KMNO4UNK" in s.value and "10⁻⁵" in s.value for s in at.success)
    filt = next(df.value for df in at.dataframe if "Filtre" in df.value.columns)
    green = filt[filt["Filtre"] == "filter_green"].iloc[0]
    assert green["Tür"] == "bant geçiren" and float(green["EBW (nm)"]) == pytest.approx(42.4, abs=3)
    assert filt[filt["Filtre"] == "filter_red"].iloc[0]["Tür"].startswith("kesme")


def test_ir_compare_tab():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(ROOT / "views" / "ir.py"), default_timeout=120).run()
    at.selectbox[0].set_value("Benzoik asit (aromatik karboksilik asit)").run()
    at.selectbox(key="ir_b_ex").set_value("Salisilik asit (o-hidroksibenzoik asit)").run()
    assert not at.exception and "🔀 Karşılaştırma" in [t.label for t in at.tabs]
    cmp = next(df.value for df in at.dataframe if "Kayma (cm⁻¹)" in df.value.columns)
    assert "-32" in cmp["Kayma (cm⁻¹)"].tolist()     # C=O: 1686 → 1654
