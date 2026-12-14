"""Optik ölçümler (CHEM 335 Exp 2) ve TLC (Exp 10) hesapları.

Exp 2 — fiber optik spektrometre ham ışık şiddeti (sayım) verir:
    Geçirgenlik:  T = (I − I_dark) / (I₀ − I_dark)      (I₀: kör/referans, I: numune)
    Absorbans:    A = −log10(T)
    Filtre geçirgenlik bandı: maksimum dalga boyu ve etkin bant genişliği
    EBW = yarı maksimumdaki tam genişlik (FWHM), nm.

Exp 10 — ince tabaka kromatografisi:
    R_f = lekenin aldığı yol / çözücü cephesinin aldığı yol
    Kolon eşdeğeri:  k = (1 − R_f) / R_f ,  CV = 1 / R_f   (manuel eq 1–3)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from chemlab.io.readers import Source, _read_text

# Snyder polarite indeksi (P'); TLC yorumunda kullanılır.
POLARITY_INDEX = {"methanol": 5.1, "metanol": 5.1, "ethanol": 4.3, "etanol": 4.3,
                  "n-propanol": 4.0, "propanol": 4.0, "acetone": 5.1, "aseton": 5.1,
                  "ethyl acetate": 4.4, "etil asetat": 4.4, "hexane": 0.1, "hekzan": 0.1,
                  "dichloromethane": 3.1, "diklorometan": 3.1, "water": 10.2, "su": 10.2}


def read_xy(src: Source) -> pd.DataFrame:
    """İki sütunlu sayısal veriyi, başlık/açıklama satırlarını yok sayarak okur.

    Ocean Optics (OOIBase32/SpectraSuite) metin çıktıları gibi, sütun başlığı olmayan veya
    ``>>>>>Begin Spectral Data<<<<<`` gibi işaret satırları içeren dosyalar içindir.
    Ayırıcı: sekme, boşluk, noktalı virgül veya virgül. Ayırıcı virgül değilse ondalık
    virgül de tanınır.

    Returns:
        ``x``, ``y`` sütunlu DataFrame (x'e göre artan).
    """
    rows = []
    for line in _read_text(src).splitlines():
        line = line.strip()
        if not line:
            continue
        if "\t" in line or ";" in line or re.search(r"\d\s+-?\d", line):
            parts = re.split(r"[\t;]+|\s+", line)
            parts = [p.replace(",", ".") for p in parts if p]
        else:
            parts = [p for p in line.split(",") if p]
        try:
            vals = [float(p) for p in parts[:2]]
        except ValueError:
            continue
        if len(vals) == 2:
            rows.append(vals)
    if len(rows) < 3:
        raise ValueError("Dosyada iki sütunlu sayısal veri bulunamadı.")
    df = pd.DataFrame(rows, columns=["x", "y"]).sort_values("x")
    return df.drop_duplicates("x").reset_index(drop=True)


def transmittance(i_sample: np.ndarray, i_ref: np.ndarray, i_dark: np.ndarray | float = 0.0,
                  min_ref_fraction: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Ham şiddetlerden geçirgenlik ve absorbans hesaplar.

    Referans şiddetinin maksimumunun ``min_ref_fraction`` kesrinden düşük olduğu
    dalga boylarında (kaynak ışığı yok denecek kadar az) sonuç güvenilmezdir → NaN.

    Args:
        i_sample: Numune şiddeti I (sayım).
        i_ref: Referans/kör şiddeti I₀ (aynı dalga boyu ızgarasında).
        i_dark: Karanlık sayım (ışık kapalıyken); yoksa 0.
        min_ref_fraction: Güvenilir kabul edilen en düşük I₀ / max(I₀).

    Returns:
        (T, A) dizileri.
    """
    i_s = np.asarray(i_sample, float) - i_dark
    i_r = np.asarray(i_ref, float) - i_dark
    ok = i_r > min_ref_fraction * np.nanmax(i_r)
    t = np.where(ok, i_s / np.where(ok, i_r, 1.0), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(t > 0, -np.log10(t), np.nan)
    return t, a


def band_stats(wavelength_nm: np.ndarray, y: np.ndarray) -> dict:
    """Bir bandın (filtre geçirgenliği veya emisyon) maksimumu ve yarı yükseklik genişliği.

    Yarı yükseklik noktaları doğrusal interpolasyonla bulunur.

    Returns:
        ``lambda_max_nm``, ``y_max``, ``ebw_nm`` (FWHM), ``lo_nm``, ``hi_nm``.
    """
    x = np.asarray(wavelength_nm, float)
    v = np.asarray(y, float)
    ok = np.isfinite(v)
    x, v = x[ok], v[ok]
    i = int(np.argmax(v))
    half = v[i] / 2
    lo_i = i
    while lo_i > 0 and v[lo_i] > half:
        lo_i -= 1
    hi_i = i
    while hi_i < len(v) - 1 and v[hi_i] > half:
        hi_i += 1
    interp = lambda a, b: x[a] + (half - v[a]) * (x[b] - x[a]) / (v[b] - v[a]) if v[b] != v[a] else x[a]  # noqa: E731
    lo = interp(lo_i, lo_i + 1) if v[lo_i] <= half else x[0]
    hi = interp(hi_i - 1, hi_i) if v[hi_i] <= half else x[-1]
    return {"lambda_max_nm": float(x[i]), "y_max": float(v[i]), "ebw_nm": float(hi - lo),
            "lo_nm": float(lo), "hi_nm": float(hi)}


def rf_table(df: pd.DataFrame) -> pd.DataFrame:
    """TLC R_f tablosu.

    Args:
        df: ``compound``, ``solvent``, ``spot_cm`` (lekenin başlangıç çizgisinden uzaklığı),
            ``front_cm`` (çözücü cephesinin başlangıç çizgisinden uzaklığı) sütunları.

    Returns:
        Girdi + ``Rf``, ``k`` = (1 − R_f)/R_f, ``CV`` = 1/R_f, ``polarity_index``.

    Raises:
        ValueError: Leke cepheden ileride ise (R_f > 1) veya uzaklık negatifse.
    """
    out = df.copy()
    spot = pd.to_numeric(out["spot_cm"], errors="coerce")
    front = pd.to_numeric(out["front_cm"], errors="coerce")
    if (spot < 0).any() or (front <= 0).any():
        raise ValueError("Uzaklıklar pozitif olmalı (cephe > 0).")
    if (spot > front).any():
        raise ValueError("Leke, çözücü cephesinden ileride olamaz (R_f ≤ 1).")
    out["Rf"] = spot / front
    out["k"] = np.where(out["Rf"] > 0, (1 - out["Rf"]) / out["Rf"].where(out["Rf"] > 0), np.inf)
    out["CV"] = np.where(out["Rf"] > 0, 1 / out["Rf"].where(out["Rf"] > 0), np.inf)
    out["polarity_index"] = out["solvent"].astype(str).str.strip().str.lower().map(POLARITY_INDEX)
    return out


def compare_peak_lists(wn_a: np.ndarray, wn_b: np.ndarray, tol_cm1: float = 15.0) -> pd.DataFrame:
    """İki IR pik listesini eşleştirir (ör. benzoik ve salisilik asit, KBr ve ATR).

    Her pik en yakın karşılığıyla (± ``tol_cm1``) eşleşir; eşleşmeyenler "yalnız A/B".

    Returns:
        ``wn_a``, ``wn_b``, ``shift_cm-1`` (B − A) sütunlu, dalga sayısına göre azalan tablo.
    """
    a = sorted(np.asarray(wn_a, float), reverse=True)
    b = list(np.asarray(wn_b, float))
    rows = []
    for x in a:
        if b:
            j = int(np.argmin([abs(x - y) for y in b]))
            if abs(x - b[j]) <= tol_cm1:
                rows.append({"wn_a": x, "wn_b": b[j], "shift_cm-1": b[j] - x})
                b.pop(j)
                continue
        rows.append({"wn_a": x, "wn_b": np.nan, "shift_cm-1": np.nan})
    rows += [{"wn_a": np.nan, "wn_b": y, "shift_cm-1": np.nan} for y in b]
    df = pd.DataFrame(rows)
    df["_key"] = df[["wn_a", "wn_b"]].max(axis=1)
    return df.sort_values("_key", ascending=False).drop(columns="_key").reset_index(drop=True)
