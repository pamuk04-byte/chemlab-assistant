"""Birden fazla spektrum dosyasını (standartlar + bilinmeyenler) okuma.

Laboratuvarda sık kullanılan düzen: her çözelti ayrı bir dosya, konsantrasyon dosya
adında yazılı. Örnekler (konsantrasyon birimi mol/L varsayılır):

    2E-4KMNO4.txt   → standart, KMnO₄, 2 × 10⁻⁴ mol/L
    1e-1_NiCl2.csv  → standart, NiCl₂, 0.1 mol/L
    0.05M NiCl2.txt → standart, NiCl₂, 0.05 mol/L
    KMNO4UNK.txt    → bilinmeyen, KMnO₄
    MIXTUREUNK.txt  → bilinmeyen, "MIXTURE" (hiçbir standart analite uymaz → karışım)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from chemlab.io.readers import Source, read_uvvis_spectrum

# Dosya adındaki formülleri okunaklı yazmak için (bilinmeyenler olduğu gibi kalır).
_PRETTY = {
    "KMNO4": "KMnO₄", "NICL2": "NiCl₂", "CUSO4": "CuSO₄", "COCL2": "CoCl₂",
    "K2CR2O7": "K₂Cr₂O₇", "FECL3": "FeCl₃", "NI(NO3)2": "Ni(NO₃)₂", "CU(NO3)2": "Cu(NO₃)₂",
    "MIXTURE": "Karışım", "MIX": "Karışım",
}

# Standart: sayı (bilimsel gösterim olabilir) + isteğe bağlı "M" + ayırıcı + analit.
# "M" yalnızca arkasından ayırıcı geliyorsa birimdir ("1E-4MGCL2" → MgCl₂, M değil).
_STANDARD_RE = re.compile(
    r"^(?P<num>\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)\s*(?:M(?=[\s_\-]))?[\s_\-]*(?P<analyte>.+)$")
# Bilinmeyen: analit + UNK/UNKNOWN/BILINMEYEN/NUMUNE (sonda)
_UNKNOWN_RE = re.compile(r"^(?P<analyte>.+?)[\s_\-]*(?:UNK|UNKNOWN|BILINMEYEN|BİLİNMEYEN|NUMUNE)\d*$",
                         re.IGNORECASE)


@dataclass
class SpectrumRecord:
    """Setteki tek bir spektrum."""

    name: str                       # dosya adı (uzantısız)
    kind: str                       # "standard" veya "unknown"
    analyte: str                    # normalize analit kodu, ör. "KMNO4"
    concentration_mol_L: float | None  # standartlar için, mol/L
    spectrum: pd.DataFrame          # wavelength_nm, absorbance


_EXTENSIONS = {".txt", ".csv", ".spc", ".dat", ".asc", ".tsv"}


def _stem(name: str) -> str:
    """Dosya adından klasörü ve bilinen uzantıyı atar.

    ``Path.stem`` kullanılmaz: "0.05M NiCl2" gibi uzantısız adlarda ".05M NiCl2"
    kısmını uzantı sanar.
    """
    base = Path(str(name)).name.strip()
    root, dot, ext = base.rpartition(".")
    return root if dot and f".{ext.lower()}" in _EXTENSIONS else base


def pretty_analyte(code: str) -> str:
    """Analit kodunu okunaklı formüle çevirir: "KMNO4" → "KMnO₄"."""
    return _PRETTY.get(code.upper(), code)


def parse_sample_name(name: str) -> tuple[str, str, float | None]:
    """Dosya adından numune türünü, analiti ve konsantrasyonu çıkarır.

    Args:
        name: Dosya adı (uzantılı veya uzantısız).

    Returns:
        (tür, analit kodu, konsantrasyon mol/L) — tür "standard" veya "unknown";
        bilinmeyenler için konsantrasyon None.

    Raises:
        ValueError: Ad hiçbir kalıba uymuyorsa.
    """
    stem = _stem(name)
    m = _UNKNOWN_RE.match(stem)
    if m:
        return "unknown", m.group("analyte").strip().upper(), None
    m = _STANDARD_RE.match(stem)
    if m and m.group("analyte").strip():
        c = float(m.group("num").replace(",", "."))
        return "standard", m.group("analyte").strip().upper(), c
    raise ValueError(
        f"'{stem}' adından konsantrasyon/analit okunamadı. Beklenen: '2E-4KMNO4' "
        "(standart) veya 'KMNO4UNK' (bilinmeyen).")


def read_spectrum_set(sources: list[Source]) -> tuple[list[SpectrumRecord], list[str]]:
    """Birden fazla spektrum dosyasını okur ve adlarından sınıflandırır.

    Args:
        sources: Dosya yolları veya ``.name`` özelliği olan dosya nesneleri
            (ör. Streamlit yüklemeleri).

    Returns:
        (kayıtlar, hata mesajları) ikilisi. Okunamayan veya adı çözülemeyen
        dosyalar atlanır ve hata listesine yazılır; diğerleri işlenmeye devam eder.
        Kayıtlar önce analit, sonra konsantrasyona göre sıralıdır.
    """
    records, errors = [], []
    for src in sources:
        fname = getattr(src, "name", str(src))
        try:
            kind, analyte, c = parse_sample_name(fname)
            spec = read_uvvis_spectrum(src)
            records.append(SpectrumRecord(_stem(fname), kind, analyte, c, spec))
        except Exception as e:  # tek dosya hatası tüm seti durdurmasın
            errors.append(f"{Path(fname).name}: {e}")
    records.sort(key=lambda r: (r.kind != "standard", r.analyte, r.concentration_mol_L or 0))
    return records, errors
