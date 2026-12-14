"""Doğrusal kalibrasyon (Beer-Lambert), LOD/LOQ ve bilinmeyen numune hesabı.

Beer-Lambert yasası:   A = ε · b · c
    A : absorbans (birimsiz)
    ε : molar absorptivite (L·mol⁻¹·cm⁻¹)
    b : optik yol uzunluğu (cm), standart küvet = 1 cm
    c : konsantrasyon (mol/L)

Kalibrasyon doğrusu A = S·c + a  ⇒  eğim S = ε·b,  ε = S / b.
İdealde kesim noktası a ≈ 0'dır (kör ile sıfırlanmış cihaz).

Varsayımlar:
    * Yasa yalnızca seyreltik çözeltilerde ve yaklaşık A < 1.0 aralığında doğrusaldır
      (yüksek A'da kaçak ışık ve molekül etkileşimleri sapma yaratır).
    * LOD/LOQ için σ olarak kör (blank) ölçümlerinin standart sapması kullanılır
      (ICH Q2: "standard deviation of the blank"). Kör ölçümü verilmezse yedek olarak
      regresyonun artık standart sapması s_y/x kullanılır ve uyarı eklenir.
      Kör için en az ~10 tekrar ölçüm önerilir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from chemlab.i18n import Msg

# Beer-Lambert'in güvenilir doğrusal olduğu kabul edilen üst absorbans sınırı.
LINEAR_ABSORBANCE_LIMIT = 1.0
# Bunun altındaki R² için uyarı verilir. Öğrenci labı koşulları için 0.900 seçildi;
# validasyonlu analitik yöntemlerde genelde ≥ 0.995 beklenir.
DEFAULT_R2_THRESHOLD = 0.900
# Kör ölçümünden σ hesaplamak için önerilen minimum tekrar sayısı.
MIN_BLANK_REPLICATES = 10


@dataclass
class CalibrationResult:
    """Doğrusal kalibrasyon sonucu. Tüm konsantrasyonlar mol/L cinsindendir."""

    slope: float               # S, L/mol (A birimsiz olduğundan)
    intercept: float           # a, absorbans
    r_squared: float           # belirleme katsayısı R²
    slope_stderr: float        # eğimin standart hatası
    intercept_stderr: float    # kesim noktasının standart hatası
    s_yx: float                # artık standart sapması, absorbans
    n: int                     # nokta sayısı
    lod_mol_L: float           # 3.3·σ / S
    loq_mol_L: float           # 10·σ / S
    sigma: float               # LOD/LOQ'da kullanılan σ, absorbans
    sigma_source: str          # "blank" veya "s_yx"
    molar_absorptivity: float  # ε = S / b, L·mol⁻¹·cm⁻¹
    path_length_cm: float      # b, cm
    warnings: list[str]


def linear_calibration(
    concentration_mol_L: np.ndarray,
    absorbance: np.ndarray,
    path_length_cm: float = 1.0,
    blank_absorbance: np.ndarray | None = None,
    r2_threshold: float = DEFAULT_R2_THRESHOLD,
    check_absorbance_limit: bool = True,
) -> CalibrationResult:
    """Standartlardan A = S·c + a doğrusunu en küçük kareler yöntemiyle uydurur.

    Args:
        concentration_mol_L: Standartların konsantrasyonu (mol/L).
        absorbance: Ölçülen absorbanslar.
        path_length_cm: Küvet yol uzunluğu b (cm).
        blank_absorbance: Kör (blank) çözeltinin tekrar ölçümlerindeki absorbanslar.
            LOD/LOQ'daki σ bunların örneklem standart sapmasıdır (n-1 ile).
            Verilmezse yedek olarak s_y/x kullanılır.
        r2_threshold: Bu değerin altındaki R² için uyarı verilir.
        check_absorbance_limit: A > 1 için Beer-Lambert uyarısı verilsin mi (sinyal absorbans
            değilse, ör. floresans şiddeti veya pik alanı, False olmalı).

    Returns:
        :class:`CalibrationResult`.

    Raises:
        ValueError: 3'ten az nokta varsa veya eğim sıfır/negatifse.
    """
    c = np.asarray(concentration_mol_L, float)
    a = np.asarray(absorbance, float)
    n = len(c)
    if n < 3:
        raise ValueError("Kalibrasyon için en az 3 standart gerekir.")

    fit = stats.linregress(c, a)
    if fit.slope <= 0:
        raise ValueError("Eğim sıfır veya negatif: kalibrasyon anlamsız.")

    # s_y/x = sqrt( Σ(yi - ŷi)² / (n - 2) ). Serbestlik derecesi n-2'dir (eğim + kesim).
    residuals = a - (fit.slope * c + fit.intercept)
    s_yx = float(np.sqrt(np.sum(residuals**2) / (n - 2)))

    warnings: list[str] = []
    if blank_absorbance is not None:
        blank = np.asarray(blank_absorbance, float)
        if blank.size < 2:
            raise ValueError("Kör standart sapması için en az 2 ölçüm gerekir.")
        # Örneklem standart sapması: s = sqrt( Σ(xi - x̄)² / (n - 1) )  → ddof=1
        sigma, sigma_source = float(np.std(blank, ddof=1)), "blank"
        if blank.size < MIN_BLANK_REPLICATES:
            warnings.append(Msg("cal.few_blanks", n=blank.size, min_n=MIN_BLANK_REPLICATES))
    else:
        sigma, sigma_source = s_yx, "s_yx"
        warnings.append(Msg("cal.no_blank"))

    # LOD = 3.3·σ/S ve LOQ = 10·σ/S (ICH Q2(R1)).
    lod = 3.3 * sigma / fit.slope
    loq = 10.0 * sigma / fit.slope

    r2 = float(fit.rvalue**2)
    if r2 < r2_threshold:
        warnings.append(Msg("cal.low_r2", r2=r2, thr=r2_threshold))
    if check_absorbance_limit and a.max() > LINEAR_ABSORBANCE_LIMIT:
        warnings.append(Msg("cal.high_abs", amax=float(a.max()), lim=LINEAR_ABSORBANCE_LIMIT))
    # Kesim noktası 0'dan istatistiksel olarak farklı mı? |a| > 2·SE(a) kaba kontrolü (~%95).
    # Kusursuz veride SE ≈ 0 ve kesim noktası yuvarlama kalıntısıdır; uyarı verilmez.
    negligible = abs(fit.intercept) <= 1e-9 * max(np.max(np.abs(a)), 1e-300)
    if not negligible and abs(fit.intercept) > 2 * fit.intercept_stderr:
        warnings.append(Msg("cal.intercept", a=float(fit.intercept)))

    return CalibrationResult(
        slope=float(fit.slope),
        intercept=float(fit.intercept),
        r_squared=r2,
        slope_stderr=float(fit.stderr),
        intercept_stderr=float(fit.intercept_stderr),
        s_yx=s_yx,
        n=n,
        lod_mol_L=float(lod),
        loq_mol_L=float(loq),
        sigma=sigma,
        sigma_source=sigma_source,
        molar_absorptivity=float(fit.slope / path_length_cm),
        path_length_cm=path_length_cm,
        warnings=warnings,
    )


def predict_concentration(cal: CalibrationResult, absorbance: float | np.ndarray) -> np.ndarray:
    """Bilinmeyen numunenin absorbansından konsantrasyonunu hesaplar.

    Kalibrasyon doğrusunu ters çevirir:  c = (A - a) / S

    Args:
        cal: :func:`linear_calibration` sonucu.
        absorbance: Numune absorbansı (tek değer veya dizi).

    Returns:
        Konsantrasyon(lar), mol/L.
    """
    return (np.asarray(absorbance, float) - cal.intercept) / cal.slope


def concentration_uncertainty(
    cal: CalibrationResult,
    concentration_mol_L: np.ndarray,
    absorbance_sample: float,
    n_replicates: int = 1,
) -> float:
    """Kalibrasyondan hesaplanan konsantrasyonun standart sapmasını (s_x0) verir.

    Formül (Miller & Miller, Statistics and Chemometrics for Analytical Chemistry):
        s_x0 = (s_y/x / S) · sqrt( 1/m + 1/n + (ȳ0 - ȳ)² / (S² · Σ(xi - x̄)²) )
    m = numunenin tekrar sayısı, n = standart sayısı, ȳ0 = numune ortalama absorbansı,
    ȳ = standartların ortalama absorbansı.

    Args:
        cal: Kalibrasyon sonucu.
        concentration_mol_L: Kalibrasyonda kullanılan standart konsantrasyonları (mol/L).
        absorbance_sample: Numunenin (ortalama) absorbansı.
        n_replicates: Numunenin kaç kez ölçüldüğü (m).

    Returns:
        s_x0, mol/L.
    """
    x = np.asarray(concentration_mol_L, float)
    y_mean = cal.slope * x.mean() + cal.intercept  # doğru (x̄, ȳ) noktasından geçer
    sxx = np.sum((x - x.mean()) ** 2)
    term = 1 / n_replicates + 1 / cal.n + (absorbance_sample - y_mean) ** 2 / (cal.slope**2 * sxx)
    return float(cal.s_yx / cal.slope * np.sqrt(term))
