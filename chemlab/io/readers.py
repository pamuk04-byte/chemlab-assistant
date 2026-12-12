"""Cihaz çıktısı dosyalarını okuyup standart pandas DataFrame'lerine çeviren fonksiyonlar.

Standart sütun adları birimi içerir:
    UV-Vis spektrumu : wavelength_nm (nm), absorbance (birimsiz, A = log10(I0/I))
    Kalibrasyon      : concentration_mol_L (mol/L), absorbance
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import IO, Union

import numpy as np
import pandas as pd

Source = Union[str, Path, IO]

# Cihazlar sütunlara farklı adlar verir. Karşılaştırma, _normalize() ile yalnızca harf ve
# rakamlar bırakılarak yapılır: "Wavelength nm." → "wavelengthnm", "Abs." → "abs".
_WAVELENGTH_ALIASES = {"wavelength", "wavelengthnm", "lambda", "lambdanm", "nm", "wl",
                       "dalgaboyu", "dalgaboyunm"}
_ABSORBANCE_ALIASES = {"absorbance", "abs", "a", "absorbanceau", "absau", "absorbans"}
_NAME_ALIASES = {"name", "numune", "sample", "örnek", "samplename", "numuneadı"}
_CONCENTRATION_ALIASES = {"concentration", "concentrationmoll", "conc", "c", "cmoll",
                          "konsantrasyon", "konsantrasyonmoll", "derişim", "derişimmoll"}


def _normalize(name: object) -> str:
    """Sütun adını karşılaştırma için sadeleştirir: küçük harf, yalnızca harf/rakam."""
    return re.sub(r"[^0-9a-zçğıöşü]", "", str(name).strip().lower())


def _find_column(df: pd.DataFrame, aliases: set[str], what: str) -> str:
    """Verilen takma adlardan biriyle eşleşen sütunun gerçek adını döndürür.

    Args:
        df: Aranacak DataFrame.
        aliases: Kabul edilen başlıklar (normalize edilmiş biçimde).
        what: Hata mesajı için okunabilir açıklama.

    Raises:
        ValueError: Hiçbir sütun eşleşmezse.
    """
    for col in df.columns:
        if _normalize(col) in aliases:
            return col
    raise ValueError(f"{what} sütunu bulunamadı. Mevcut sütunlar: {list(df.columns)}")


def _read_text(src: Source) -> str:
    """Dosya yolu veya dosya nesnesinden metni okur.

    Önce UTF-8 denenir; olmazsa Türkçe Windows (cp1254) kodlaması kullanılır.
    """
    if hasattr(src, "getvalue"):          # Streamlit yüklemesi, BytesIO
        raw = src.getvalue()
    elif hasattr(src, "read"):
        raw = src.read()
    else:
        raw = Path(src).read_bytes()
    if isinstance(raw, str):
        return raw
    for enc in ("utf-8-sig", "cp1254"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _is_number(text: str) -> bool:
    try:
        float(text.strip().strip('"').replace(",", "."))
        return True
    except ValueError:
        return False


def _read_table(src: Source) -> pd.DataFrame:
    """Cihaz çıktısı CSV/TXT dosyasını okur.

    Gerçek cihaz dosyalarındaki farklılıkları tolere eder:
      * Başlıktan önce açıklama satırları (ör. Shimadzu: ``"RawData - X.spc"``):
        ilk sayısal satırın hemen üstündeki dolu satır başlık kabul edilir.
      * Ayırıcı: virgül, noktalı virgül veya sekme (başlık satırından tespit edilir).
      * Ondalık virgül (``0,553;...``): ayırıcı noktalı virgül/sekme ise ya da dosya
        tek sütunluysa (``Absorbans`` / ``-0,0012``) tanınır.
      * Boş değerli satırlar (ör. ölçülmemiş dalga boyları) okuyan fonksiyonlarda atılır.

    Args:
        src: Dosya yolu ya da açık dosya nesnesi (ör. Streamlit yüklemesi).
    """
    lines = _read_text(src).splitlines()
    # Veri satırı: alanlarından en az biri sayı olan ilk satır (numune adı gibi metin
    # sütunları olabileceği için yalnızca ilk alana bakılmaz).
    first_data = next((i for i, l in enumerate(lines)
                       if any(_is_number(f) for f in re.split(r"[,;\t]", l) if f.strip())),
                      None)
    if first_data is None:
        raise ValueError("Dosyada sayısal veri satırı bulunamadı.")
    header = next((i for i in range(first_data - 1, -1, -1) if lines[i].strip()), None)
    if header is None:
        raise ValueError("Sütun başlığı satırı bulunamadı (ör. 'Wavelength (nm),Absorbance').")

    # Ayırıcı BAŞLIK satırından belirlenir: veri satırında virgül hem ayırıcı hem ondalık
    # işareti olabilir ("-0,0012" tek sütunlu bir değerdir, iki sütun değil).
    head, sample = lines[header], lines[first_data]
    sep = next((c for c in ("\t", ";", ",") if c in head), None)
    if sep is None:
        # Tek sütun: başlıkta ayırıcı yok. Verideki virgül ondalık işaretidir.
        sep, decimal = "\x1f", ("," if "," in sample and "." not in sample else ".")
    else:
        decimal = "," if sep != "," and "," in sample else "."
    body = "\n".join(lines[header:])
    df = pd.read_csv(io.StringIO(body), sep=sep, decimal=decimal, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_uvvis_spectrum(path: Source) -> pd.DataFrame:
    """UV-Vis spektrum dosyasını okur.

    Args:
        path: İki sütunlu CSV/TXT (dalga boyu, absorbans) dosyasının yolu.

    Returns:
        ``wavelength_nm`` (nm) ve ``absorbance`` sütunlu, dalga boyuna göre
        artan sırada sıralanmış DataFrame. Sayıya çevrilemeyen satırlar atılır.
    """
    raw = _read_table(path)
    wl = _find_column(raw, _WAVELENGTH_ALIASES, "Dalga boyu (nm)")
    ab = _find_column(raw, _ABSORBANCE_ALIASES, "Absorbans")
    df = pd.DataFrame({
        "wavelength_nm": pd.to_numeric(raw[wl], errors="coerce"),
        "absorbance": pd.to_numeric(raw[ab], errors="coerce"),
    }).dropna()
    return df.sort_values("wavelength_nm").reset_index(drop=True)


def read_replicates(path: Source) -> np.ndarray:
    """Tekrar ölçümlerin absorbanslarını okur (ör. kör veya bilinmeyen numune).

    Args:
        path: Absorbans sütunu içeren CSV/TXT dosyası (başka sütunlar yok sayılır).

    Returns:
        Absorbans değerleri dizisi (sayıya çevrilemeyenler atılır).
    """
    raw = _read_table(path)
    ab = _find_column(raw, _ABSORBANCE_ALIASES, "Absorbans")
    return pd.to_numeric(raw[ab], errors="coerce").dropna().to_numpy(float)


def read_samples(path: Source) -> pd.DataFrame:
    """Numune ölçümleri tablosunu okur.

    Beklenen sütunlar: numune adı (``Numune``, ``Sample``, ``Name``) ve absorbans.
    Aynı ada sahip satırlar aynı numunenin tekrar ölçümleridir. Ad sütunu yoksa
    tüm satırlar tek bir numunenin ("Numune 1") tekrarları kabul edilir.

    Args:
        path: CSV/TXT dosyası (yol veya açık dosya nesnesi).

    Returns:
        ``name`` ve ``absorbance`` sütunlu DataFrame.
    """
    raw = _read_table(path)
    ab = _find_column(raw, _ABSORBANCE_ALIASES, "Absorbans")
    try:
        names = raw[_find_column(raw, _NAME_ALIASES, "Numune adı")].astype(str).str.strip()
    except ValueError:
        names = pd.Series(["Numune 1"] * len(raw))
    df = pd.DataFrame({"name": names, "absorbance": pd.to_numeric(raw[ab], errors="coerce")})
    return df.dropna().reset_index(drop=True)


def read_calibration(path: Source) -> pd.DataFrame:
    """Kalibrasyon standartları tablosunu okur.

    Args:
        path: Konsantrasyon (mol/L) ve absorbans sütunlu CSV/TXT dosyası.
            Aynı konsantrasyon için birden fazla satır (tekrar ölçüm) olabilir.

    Returns:
        ``concentration_mol_L`` (mol/L) ve ``absorbance`` sütunlu DataFrame.
    """
    raw = _read_table(path)
    c = _find_column(raw, _CONCENTRATION_ALIASES, "Konsantrasyon (mol/L)")
    ab = _find_column(raw, _ABSORBANCE_ALIASES, "Absorbans")
    df = pd.DataFrame({
        "concentration_mol_L": pd.to_numeric(raw[c], errors="coerce"),
        "absorbance": pd.to_numeric(raw[ab], errors="coerce"),
    }).dropna()
    return df.reset_index(drop=True)
