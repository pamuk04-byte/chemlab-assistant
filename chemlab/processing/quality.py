"""Ölçüm kalitesi: spektrumun güvenilmez bölgelerini bulma.

İki durumda absorbans gerçek değeri yansıtmaz:
  1. Çok yüksek absorbans (A > ~3, yani %0.1'den az ışık geçiyor): kaçak ışık baskın
     olur, cihaz doyar. Ör. Shimadzu doyduğunda sabit A = 5.000 yazar.
  2. Detektöre neredeyse hiç ışık ulaşmayan bölge (ör. küvet/çözücü kesmesinin altı):
     sinyal noktadan noktaya rastgele zıplar. Gerçek bantlarda 1 nm adımda absorbans
     en fazla birkaç yüzdelik değişir; burada 0'dan 5'e sıçrar.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

MAX_RELIABLE_ABSORBANCE = 3.0  # absorbans
MAX_POINT_JUMP = 0.5           # komşu iki nokta arasındaki izin verilen en büyük fark


def unreliable_mask(
    absorbance: np.ndarray,
    max_absorbance: float = MAX_RELIABLE_ABSORBANCE,
    max_jump: float = MAX_POINT_JUMP,
    pad: int = 3,
) -> np.ndarray:
    """Güvenilmez noktaları True olarak işaretleyen maske döndürür.

    Ham (smoothing uygulanmamış) veri üzerinde kullanılmalıdır; smoothing
    sıçramaları yayarak gizler.

    Args:
        absorbance: Ham absorbans dizisi.
        max_absorbance: Bunun üstü güvenilmez.
        max_jump: Bir komşusuyla farkı bundan büyük olan nokta güvenilmez.
        pad: İşaretli bölgeler her iki yana bu kadar nokta genişletilir
            (bölge sınırındaki ve smoothing ile etkilenen noktalar için).

    Returns:
        ``absorbance`` ile aynı uzunlukta bool dizi.
    """
    a = np.asarray(absorbance, float)
    mask = ~np.isfinite(a) | (a > max_absorbance)
    jump = np.abs(np.diff(a)) > max_jump
    mask[1:] |= jump
    mask[:-1] |= jump
    if pad > 0 and mask.any():
        mask = binary_dilation(mask, iterations=pad)
    return mask


def mask_to_ranges(x: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Maskedeki ardışık True bloklarını (başlangıç, bitiş) x aralıklarına çevirir.

    Args:
        x: Eksen (ör. dalga boyu, nm).
        mask: Bool maske.

    Returns:
        ``[(x_başlangıç, x_bitiş), ...]`` listesi.
    """
    x, mask = np.asarray(x, float), np.asarray(mask, bool)
    ranges, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if start is not None and (not m or i == len(mask) - 1):
            end = i if m else i - 1
            ranges.append((float(x[start]), float(x[end])))
            start = None
    return ranges
