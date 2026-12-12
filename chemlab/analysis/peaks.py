"""Pik tespiti."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

from chemlab.processing.quality import MAX_RELIABLE_ABSORBANCE


def detect_peaks(
    x: np.ndarray,
    y: np.ndarray,
    min_height: float | None = None,
    min_prominence: float = 0.01,
) -> pd.DataFrame:
    """Sinyaldeki pikleri bulur.

    "Prominence" (belirginlik): pikin, çevresindeki en yüksek "vadiye" göre ne
    kadar yükseldiğidir. Gürültü tepeciklerini elemek için yükseklikten daha
    güvenilir bir ölçüttür.

    Args:
        x: Eksen (ör. dalga boyu, nm). Eşit aralıklı olduğu varsayılır (FWHM hesabı için).
        y: Sinyal (ör. absorbans).
        min_height: Bu değerin altındaki pikler atılır (None = sınır yok).
        min_prominence: Minimum belirginlik (``y`` biriminde).

    Returns:
        ``position``, ``height``, ``prominence``, ``fwhm`` sütunlu DataFrame
        (``position`` ve ``fwhm`` ``x`` biriminde), yüksekliğe göre azalan sırada.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx, props = find_peaks(y, height=min_height, prominence=min_prominence)
    cols = ["position", "height", "prominence", "fwhm"]
    if len(idx) == 0:
        return pd.DataFrame(columns=cols)
    # FWHM: pikin yarı yüksekliğindeki genişliği (nokta sayısı -> x birimine çevrilir).
    widths_pts = peak_widths(y, idx, rel_height=0.5)[0]
    dx = float(np.mean(np.diff(x)))
    df = pd.DataFrame({
        "position": x[idx],
        "height": y[idx],
        "prominence": props["prominences"],
        "fwhm": widths_pts * dx,
    })
    return df.sort_values("height", ascending=False).reset_index(drop=True)


def find_lambda_max(
    wavelength_nm: np.ndarray,
    absorbance: np.ndarray,
    window: tuple[float, float] | None = None,
    valid: np.ndarray | None = None,
    max_reliable_absorbance: float = MAX_RELIABLE_ABSORBANCE,
    min_prominence: float = 0.01,
) -> tuple[float, float]:
    """Absorpsiyon bandının maksimumunu (λmax) bulur.

    Kantitatif analiz genelde λmax'ta yapılır: hem duyarlılık (ε) en yüksektir,
    hem de tepe düz olduğu için küçük dalga boyu hatalarından az etkilenir.

    λmax, spektrumun en yüksek *noktası* değil, en yüksek gerçek *pikidir*:
      * Spektrumun kenarındaki yükseliş (ör. 200 nm'de çözücü/yük aktarım
        absorpsiyonunun kuyruğu) bir bant maksimumu değildir; pik sayılmaz.
      * A > ``max_reliable_absorbance`` olan noktalar dışlanır: orada geçen ışık
        çok azdır (A = 3 → %0.1 T), kaçak ışık baskındır ve cihaz doyar
        (ör. Shimadzu'da A = 5.000 sabit değeri).
    Hiç pik yoksa (ör. monoton spektrum) güvenilir bölgedeki en yüksek nokta döner.

    Args:
        wavelength_nm: Dalga boyu (nm).
        absorbance: Absorbans.
        window: Yalnızca bu (alt, üst) nm aralığında ara.
        valid: Kullanılabilir noktalar için bool maske (ör. ``~unreliable_mask(ham_A)``).
            Gürültülü bölgedeki rastgele sıçramaların pik sanılmasını önler.
        max_reliable_absorbance: Bunun üstündeki absorbanslar dikkate alınmaz.
        min_prominence: Pik sayılmak için minimum belirginlik (absorbans).

    Returns:
        (λmax [nm], A(λmax)) ikilisi.
    """
    wl, ab = np.asarray(wavelength_nm, float), np.asarray(absorbance, float)
    ok = np.ones(len(wl), bool) if valid is None else np.asarray(valid, bool)
    if window is not None:
        m = (wl >= min(window)) & (wl <= max(window))
        if not m.any():
            raise ValueError(f"{window} nm aralığında veri yok.")
        wl, ab, ok = wl[m], ab[m], ok[m]
    reliable = (ab <= max_reliable_absorbance) & ok
    if not reliable.any():
        raise ValueError("Güvenilir veri noktası yok (A çok yüksek veya sinyal gürültülü).")
    # Pikler orijinal veride aranır (kenar noktaları find_peaks'te zaten pik sayılmaz),
    # sonra güvenilmez yükseklikteki pikler elenir.
    idx, _ = find_peaks(ab, prominence=min_prominence)
    # Pik ve iki komşusu güvenilir olmalı: güvenilmez bölgenin hemen bitişindeki nokta,
    # spektrum kenarı gibi davranır ve gerçek bir bant maksimumu değildir.
    idx = idx[reliable[idx] & reliable[idx - 1] & reliable[np.minimum(idx + 1, len(ab) - 1)]]
    if len(idx) > 0:
        i = int(idx[np.argmax(ab[idx])])
    else:
        i = int(np.argmax(np.where(reliable, ab, -np.inf)))
    return float(wl[i]), float(ab[i])
