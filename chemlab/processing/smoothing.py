"""Gürültü azaltma (smoothing)."""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def savgol_smooth(y: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky–Golay filtresiyle sinyali yumuşatır.

    Her noktanın çevresindeki ``window`` noktaya ``polyorder`` dereceli polinom
    uydurulur ve ortadaki değer alınır. Basit hareketli ortalamaya göre pik
    yüksekliğini ve konumunu çok daha iyi korur. Bu yüzden spektroskopide standarttır.

    Dikkat: Pencere, pikin genişliğine yaklaşırsa pik basıklaşır. Genel kural:
    pencere < pik yarı yükseklik genişliği (FWHM) olacak kadar nokta.

    Args:
        y: Sinyal.
        window: Pencere uzunluğu (tek sayı, nokta sayısı). Çift verilirse 1 artırılır.
        polyorder: Polinom derecesi (< window).

    Returns:
        Yumuşatılmış sinyal (aynı uzunlukta).
    """
    y = np.asarray(y, float)
    if window % 2 == 0:
        window += 1
    if window > len(y):
        # Veri pencereden kısaysa, sığan en büyük tek pencereyi kullan.
        window = len(y) if len(y) % 2 == 1 else len(y) - 1
    if window <= polyorder:
        return y.copy()
    return savgol_filter(y, window_length=window, polyorder=polyorder)
