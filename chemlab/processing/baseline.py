"""Baseline (taban çizgisi) düzeltme.

Neden gerekli? Gerçek spektrumlarda küvet yansıması, saçılma (bulanıklık) veya
cihaz kayması yüzünden absorbans sıfırın üstünde bir "zemin" üzerine oturur.
Beer-Lambert'te kullanılan absorbansın yalnızca analitten gelmesi için bu zemin çıkarılır.
"""
from __future__ import annotations

import numpy as np


def subtract_constant_baseline(
    x: np.ndarray, y: np.ndarray, region: tuple[float, float]
) -> np.ndarray:
    """Analitin absorplamadığı bir bölgenin ortalamasını tüm sinyalden çıkarır.

    Varsayım: ``region`` aralığında (ör. 700–800 nm) analit absorplamaz, oradaki
    sinyal tamamen zemindir ve zemin tüm spektrum boyunca sabittir.

    Args:
        x: Eksen değerleri (ör. dalga boyu, nm).
        y: Sinyal (ör. absorbans).
        region: (alt, üst) sınırlar, ``x`` ile aynı birimde.

    Returns:
        Düzeltilmiş sinyal (y - zemin ortalaması).

    Raises:
        ValueError: Bölgede hiç nokta yoksa.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = (x >= min(region)) & (x <= max(region))
    if not mask.any():
        raise ValueError(f"Baseline bölgesi {region} içinde veri noktası yok.")
    return y - y[mask].mean()


def subtract_polynomial_baseline(
    x: np.ndarray,
    y: np.ndarray,
    regions: list[tuple[float, float]],
    degree: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Analitin absorplamadığı bölgelere polinom uydurup tüm sinyalden çıkarır.

    Eğimli zeminler (ör. saçılmadan gelen, kısa dalga boyuna doğru yükselen zemin)
    için sabit düzeltmeden daha iyidir. ``degree=1`` doğrusal zemin demektir.

    Args:
        x: Eksen değerleri.
        y: Sinyal.
        regions: Zeminin ölçüleceği (alt, üst) aralıkların listesi.
        degree: Polinom derecesi (genelde 1 veya 2 yeterli; yüksek derece
            pikleri de "zemin" sanıp silebilir).

    Returns:
        (düzeltilmiş sinyal, hesaplanan zemin) ikilisi.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.zeros_like(x, dtype=bool)
    for lo, hi in regions:
        mask |= (x >= min(lo, hi)) & (x <= max(lo, hi))
    if mask.sum() <= degree:
        raise ValueError("Polinom uydurmak için baseline bölgelerinde yeterli nokta yok.")
    coeffs = np.polyfit(x[mask], y[mask], degree)
    baseline = np.polyval(coeffs, x)
    return y - baseline, baseline
