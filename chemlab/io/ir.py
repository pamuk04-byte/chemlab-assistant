"""IR spektrumu okuma (CSV/TXT; FTIR cihaz metin çıktıları).

Standart çıktı sütunları:
    wavenumber_cm-1   (cm⁻¹, artan sırada)
    transmittance_pct (%T, 0–100)
    absorbance        (A = 2 − log₁₀(%T))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chemlab.io.readers import _ABSORBANCE_ALIASES, Source, _normalize, _read_table
from chemlab.processing.ir import absorbance_to_transmittance, transmittance_to_absorbance

_WAVENUMBER_ALIASES = {"wavenumber", "wavenumbers", "wavenumbercm1", "wavenumberscm1", "cm1",
                       "1cm", "dalgasayısı", "dalgasayısıcm1", "x"}
_TRANSMITTANCE_ALIASES = {"t", "transmittance", "transmittancepct", "percentt", "pctt",
                          "transmisyon", "geçirgenlik", "transmittancepercent"}

Y_KINDS = ("percent_t", "fraction_t", "absorbance")


def guess_y_kind(y: np.ndarray) -> str:
    """Y değerlerinin türünü değer aralığından tahmin eder.

    * max > 5                      → %T (0–100)
    * max ≤ 1.05 ve medyan > 0.5   → T kesri (0–1): IR'de çoğu nokta bant dışıdır,
                                     yani geçirgenlik 1'e yakındır
    * aksi halde                   → absorbans (çoğu nokta 0'a yakın)

    Args:
        y: Y değerleri.

    Returns:
        "percent_t", "fraction_t" veya "absorbance".
    """
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if y.max() > 5:
        return "percent_t"
    if y.max() <= 1.05 and np.median(y) > 0.5:
        return "fraction_t"
    return "absorbance"


def read_ir_spectrum(src: Source, y_kind: str | None = None) -> tuple[pd.DataFrame, str]:
    """IR spektrum dosyasını okur.

    Args:
        src: Dosya yolu veya dosya nesnesi.
        y_kind: Y sütununun türü ("percent_t", "fraction_t", "absorbance").
            None ise önce sütun adından, olmazsa değer aralığından tahmin edilir.

    Returns:
        (DataFrame, kullanılan y_kind) ikilisi. DataFrame dalga sayısına göre artan sıralı.

    Raises:
        ValueError: Sütunlar bulunamazsa veya y_kind geçersizse.
    """
    raw = _read_table(src)
    cols = {_normalize(c): c for c in raw.columns}
    x_col = next((cols[k] for k in cols if k in _WAVENUMBER_ALIASES), None)
    t_col = next((cols[k] for k in cols if k in _TRANSMITTANCE_ALIASES), None)
    a_col = next((cols[k] for k in cols if k in _ABSORBANCE_ALIASES), None)
    if x_col is None:
        if len(raw.columns) != 2:
            raise ValueError(f"Dalga sayısı (cm⁻¹) sütunu bulunamadı: {list(raw.columns)}")
        x_col = raw.columns[0]
    y_col = t_col or a_col or next(c for c in raw.columns if c != x_col)

    x = pd.to_numeric(raw[x_col], errors="coerce")
    y = pd.to_numeric(raw[y_col], errors="coerce")
    ok = x.notna() & y.notna()
    x, y = x[ok].to_numpy(float), y[ok].to_numpy(float)

    if y_kind is None:
        if t_col is not None:
            y_kind = "percent_t" if y.max() > 5 else "fraction_t"
        elif a_col is not None:
            y_kind = "absorbance"
        else:
            y_kind = guess_y_kind(y)
    if y_kind not in Y_KINDS:
        raise ValueError(f"Geçersiz y_kind: {y_kind}. Seçenekler: {Y_KINDS}")

    if y_kind == "absorbance":
        a, pt = y, absorbance_to_transmittance(y)
    else:
        pt = y * 100.0 if y_kind == "fraction_t" else y
        a = transmittance_to_absorbance(pt)

    order = np.argsort(x)
    df = pd.DataFrame({"wavenumber_cm-1": x[order], "transmittance_pct": pt[order],
                       "absorbance": a[order]})
    return df.reset_index(drop=True), y_kind
