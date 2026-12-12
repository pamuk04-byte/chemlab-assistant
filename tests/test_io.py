import io

import pytest

from chemlab.io import read_calibration, read_replicates, read_samples, read_uvvis_spectrum


def test_read_samples_with_names(tmp_path):
    f = tmp_path / "n.csv"
    f.write_text("Numune;Abs\nA;0.1\nA;0.11\n B ;0.2\n")
    df = read_samples(f)
    assert list(df.columns) == ["name", "absorbance"]
    assert df["name"].tolist() == ["A", "A", "B"]  # boşluklar kırpılır


def test_read_samples_without_names(tmp_path):
    f = tmp_path / "n.csv"
    f.write_text("Absorbance\n0.1\n0.2\n")
    assert read_samples(f)["name"].unique().tolist() == ["Numune 1"]


def test_read_replicates(tmp_path):
    f = tmp_path / "b.csv"
    f.write_text("Replicate,Absorbance\n1,0.001\n2,-0.002\n3,x\n")
    assert read_replicates(f).tolist() == [0.001, -0.002]


def test_read_spectrum_comma_and_sorting(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("Wavelength (nm),Absorbance\n500,0.2\n400,0.1\n600,0.3\n")
    df = read_uvvis_spectrum(f)
    assert list(df.columns) == ["wavelength_nm", "absorbance"]
    assert df["wavelength_nm"].tolist() == [400, 500, 600]  # artan sırada


def test_read_spectrum_semicolon_and_alias(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("nm;Abs\n400;0.1\n401;0.2\n")
    df = read_uvvis_spectrum(f)
    assert df["absorbance"].tolist() == [0.1, 0.2]


def test_read_spectrum_drops_non_numeric(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("wavelength,absorbance\n400,0.1\n401,ERR\n402,0.3\n")
    assert len(read_uvvis_spectrum(f)) == 2


def test_read_spectrum_missing_column(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("x,y\n1,2\n")
    with pytest.raises(ValueError, match="Dalga boyu"):
        read_uvvis_spectrum(f)


def test_read_calibration(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("Concentration (mol/L),Absorbance\n1e-5,0.024\n2e-5,0.048\n")
    df = read_calibration(f)
    assert list(df.columns) == ["concentration_mol_L", "absorbance"]
    assert df["concentration_mol_L"].iloc[0] == pytest.approx(1e-5)


# ---------- gerçek cihaz formatları ----------
SHIMADZU = (
    '"RawData - 2E-1NICL2.spc"\r\n'
    '"Wavelength nm.","Abs."\r\n'
    "200.0,2.90582\r\n201.0,2.58505\r\n202.0,2.21507\r\n"
    "203.0, \r\n204.0, \r\n"  # ölçülmemiş dalga boyları: boş değer
)


def test_read_shimadzu_uvprobe_format(tmp_path):
    f = tmp_path / "x.txt"
    f.write_bytes(SHIMADZU.encode())
    df = read_uvvis_spectrum(f)
    assert df["wavelength_nm"].tolist() == [200.0, 201.0, 202.0]  # boş satırlar atıldı
    assert df["absorbance"].iloc[0] == pytest.approx(2.90582)


def test_read_from_uploaded_bytes():
    # Streamlit yüklemesi BytesIO gibi davranır
    df = read_uvvis_spectrum(io.BytesIO(SHIMADZU.encode()))
    assert len(df) == 3


def test_read_decimal_comma_and_cp1254(tmp_path):
    f = tmp_path / "tr.txt"
    f.write_bytes("Ölçüm: deneme\nDalga boyu (nm);Absorbans\n400;0,123\n401;0,130\n".encode("cp1254"))
    df = read_uvvis_spectrum(f)
    assert df["absorbance"].tolist() == [0.123, 0.130]


def test_single_column_decimal_comma(tmp_path):
    # Hata kaydı: tek sütunlu, ondalık virgüllü kör dosyası "-0" ve "0012" diye bölünüyordu.
    f = tmp_path / "kor.csv"
    f.write_text("Absorbans\n-0,00123\n0,00210\n0,00045\n")
    assert read_replicates(f).tolist() == pytest.approx([-0.00123, 0.0021, 0.00045])


def test_single_column_decimal_point(tmp_path):
    f = tmp_path / "kor.csv"
    f.write_text("Absorbance\n0.0012\n-0.0005\n")
    assert read_replicates(f).tolist() == pytest.approx([0.0012, -0.0005])
