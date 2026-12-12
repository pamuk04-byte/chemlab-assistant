"""Tek bir spektrum için standart ön işleme zinciri.

Sıra önemlidir:
  1. Güvenilmez noktalar HAM veride bulunur (smoothing sıçramaları gizler).
  2. Baseline yalnızca güvenilir noktalardan hesaplanır.
  3. Smoothing'den önce güvenilmez noktalar komşulardan interpolasyonla doldurulur,
     böylece gürültü güvenilir bölgeye yayılmaz.
"""
from __future__ import annotations

import numpy as np

from chemlab.processing.quality import unreliable_mask
from chemlab.processing.smoothing import savgol_smooth


def preprocess_spectrum(
    wavelength_nm: np.ndarray,
    absorbance_raw: np.ndarray,
    baseline_region_nm: tuple[float, float] | None = None,
    smoothing_window: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Ham spektrumu analiz için hazırlar.

    Args:
        wavelength_nm: Dalga boyu (nm).
        absorbance_raw: Ham absorbans.
        baseline_region_nm: Analitin absorplamadığı bölge (nm); bu bölgenin
            ortalaması çıkarılır. None = baseline düzeltmesi yok.
        smoothing_window: Savitzky–Golay pencere (nokta); ≤ 3 ise smoothing yok.

    Returns:
        (işlenmiş absorbans, güvenilmez nokta maskesi) ikilisi.

    Raises:
        ValueError: Baseline bölgesinde güvenilir nokta yoksa.
    """
    wl = np.asarray(wavelength_nm, float)
    a = np.asarray(absorbance_raw, float).copy()
    # Smoothing gürültüyü pencere/2 kadar yayar; maske o kadar genişletilir.
    bad = unreliable_mask(a, pad=max(3, smoothing_window // 2 + 1))

    if baseline_region_nm is not None:
        m = (wl >= min(baseline_region_nm)) & (wl <= max(baseline_region_nm)) & ~bad
        if not m.any():
            raise ValueError(f"Baseline bölgesi {baseline_region_nm} nm içinde güvenilir nokta yok.")
        a = a - a[m].mean()

    if smoothing_window > 3:
        if bad.any() and (~bad).sum() >= 2:
            a[bad] = np.interp(wl[bad], wl[~bad], a[~bad])
        a = savgol_smooth(a, window=smoothing_window, polyorder=3)
    return a, bad
