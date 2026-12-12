"""IR spektrumu dönüşümleri: geçirgenlik (%T) ↔ absorbans.

Tanımlar:
    T  = I / I₀            (geçirgenlik, 0–1)
    %T = 100 · T
    A  = −log₁₀(T) = 2 − log₁₀(%T)

Pik bulma ve kantitatif işlemler absorbans üzerinde yapılır, çünkü absorbans
konsantrasyonla doğrusaldır (Beer-Lambert) ve pikler "yukarı" bakar. Geleneksel
IR grafiği ise %T ile çizilir (bantlar aşağı doğru).
"""
from __future__ import annotations

import numpy as np

# %T ≤ 0 için log tanımsız; bu değerin altı bu değere kırpılır (A ≤ 4).
MIN_PERCENT_T = 1e-2


def transmittance_to_absorbance(percent_t: np.ndarray) -> np.ndarray:
    """%T'yi absorbansa çevirir: A = 2 − log₁₀(%T).

    Args:
        percent_t: Yüzde geçirgenlik (0–100). ≤ 0 değerler (gürültü) %0.01'e kırpılır.

    Returns:
        Absorbans (birimsiz).
    """
    t = np.clip(np.asarray(percent_t, float), MIN_PERCENT_T, None)
    return 2.0 - np.log10(t)


def absorbance_to_transmittance(absorbance: np.ndarray) -> np.ndarray:
    """Absorbansı %T'ye çevirir: %T = 100 · 10^(−A).

    Args:
        absorbance: Absorbans.

    Returns:
        Yüzde geçirgenlik.
    """
    return 100.0 * np.power(10.0, -np.asarray(absorbance, float))
