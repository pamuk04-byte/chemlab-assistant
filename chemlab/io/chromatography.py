"""Kromatografi tablolarını okuma (süreler min).

Tanımlama tablosu:   name, bp_C (isteğe bağlı), tR_min
Ayırma koşulları:    temperature_C, flow_mL_min, tR1_min, wh1_min, tR2_min, wh2_min,
                     Rs_reported, tRef_min (referans pikin t_R'si, ör. çözücü),
                     h1_pA, h2_pA (pik yükseklikleri) — hepsi isteğe bağlı
"""
from __future__ import annotations

import pandas as pd

from chemlab.io.readers import Source, _read_table

_CONDITION_COLS = {"tR1_min": "tR1", "wh1_min": "wh1", "tR2_min": "tR2", "wh2_min": "wh2",
                   "tRef_min": "tRef", "h1_pA": "h1", "h2_pA": "h2"}
_REQUIRED = ["temperature_C", "flow_mL_min", "tR1", "wh1", "tR2", "wh2"]


def read_retention_table(src: Source) -> pd.DataFrame:
    """Saf maddelerin alıkonma sürelerini (tanımlama tablosu) okur.

    Returns:
        ``name``, ``tR`` (min) ve varsa ``bp_C`` (°C) sütunlu DataFrame.
    """
    df = _read_table(src).rename(columns={"tR_min": "tR"})
    missing = {"name", "tR"} - set(df.columns)
    if missing:
        raise ValueError(f"Eksik sütun(lar): {missing}. Beklenen: name, tR_min, (bp_C)")
    return df


def read_separation_table(src: Source) -> pd.DataFrame:
    """İki bileşenli ayırma deneylerinin tablosunu okur.

    Returns:
        ``temperature_C``, ``flow_mL_min``, ``tR1``, ``wh1``, ``tR2``, ``wh2`` (min) ve
        varsa ``Rs_reported`` sütunlu DataFrame.
    """
    df = _read_table(src).rename(columns=_CONDITION_COLS)
    missing = set(_REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Eksik sütun(lar): {missing}")
    return df
