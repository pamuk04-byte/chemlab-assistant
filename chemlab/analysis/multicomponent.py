"""Çok bileşenli (karışım) analiz.

Absorbanslar toplanabilir (her bileşen birbirinden bağımsız absorplar):

    A_karışım(λ) = Σᵢ εᵢ(λ) · b · cᵢ = Σᵢ Sᵢ(λ) · cᵢ

Sᵢ(λ) = εᵢ(λ)·b, i bileşeninin λ dalga boyundaki kalibrasyon eğimidir.
n bileşen için n dalga boyunda ölçüm → n denklem, n bilinmeyen (Vierordt yöntemi):

    | A(λ₁) |   | S₁(λ₁)  S₂(λ₁) | | c₁ |
    | A(λ₂) | = | S₁(λ₂)  S₂(λ₂) | | c₂ |

Dalga boyu sayısı bileşen sayısından fazlaysa en küçük kareler çözümü kullanılır.

Varsayımlar:
    * Bileşenler birbiriyle etkileşmez (kompleks oluşumu, tepkime yok).
    * Kalibrasyonlar kör düzeltmeli, yani kesim noktaları ≈ 0; kesim noktaları
      denkleme katılmaz (her biri ayrı kör ofseti içerir, toplanmaları yanlış olur).
    * En iyi dalga boyları: her bileşenin kendi λmax'ı, diğerinin az absorpladığı yer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MixtureResult:
    """Karışım analizinin sonucu."""

    name: str
    analytes: list[str]
    wavelengths_nm: list[float]
    absorbances: list[float]          # karışımın seçilen dalga boylarındaki absorbansı
    concentrations_mol_L: list[float]
    condition_number: float           # S matrisinin koşul sayısı (büyükse çözüm hassas)
    warnings: list[str]


def absorbance_at(wavelength_nm: np.ndarray, absorbance: np.ndarray, target_nm: float) -> float:
    """Spektrumdan belirli bir dalga boyundaki absorbansı okur (doğrusal interpolasyon).

    Args:
        wavelength_nm: Dalga boyu (nm), artan sırada.
        absorbance: Absorbans.
        target_nm: İstenen dalga boyu (nm).

    Raises:
        ValueError: Hedef, spektrum aralığının dışındaysa.
    """
    wl = np.asarray(wavelength_nm, float)
    if not wl.min() <= target_nm <= wl.max():
        raise ValueError(f"{target_nm} nm, spektrum aralığının ({wl.min():g}–{wl.max():g} nm) dışında.")
    return float(np.interp(target_nm, wl, np.asarray(absorbance, float)))


def solve_mixture(
    slopes: np.ndarray,
    mixture_absorbance: np.ndarray,
    analytes: list[str],
    wavelengths_nm: list[float],
    name: str = "Karışım",
) -> MixtureResult:
    """Karışımdaki bileşenlerin konsantrasyonlarını çözer.

    Args:
        slopes: S matrisi, şekil (dalga boyu sayısı × bileşen sayısı); S[j, i] =
            i bileşeninin j dalga boyundaki kalibrasyon eğimi (L/mol, b dahil).
        mixture_absorbance: Karışımın her dalga boyundaki absorbansı.
        analytes: Bileşen adları (S sütun sırasıyla).
        wavelengths_nm: Dalga boyları (S satır sırasıyla).
        name: Numune adı.

    Returns:
        :class:`MixtureResult`.

    Raises:
        ValueError: Dalga boyu sayısı bileşen sayısından azsa.
    """
    S = np.asarray(slopes, float)
    A = np.asarray(mixture_absorbance, float)
    n_wl, n_comp = S.shape
    if n_wl < n_comp:
        raise ValueError(f"{n_comp} bileşen için en az {n_comp} dalga boyu gerekir.")
    # n_wl == n_comp ise lstsq tam çözümü verir; fazlaysa en küçük kareler.
    c, *_ = np.linalg.lstsq(S, A, rcond=None)
    # Koşul sayısı sütunlar normalize edilerek hesaplanır: bileşenlerin eğimleri çok farklı
    # büyüklükte olabilir (KMnO₄ ~10³, NiCl₂ ~1 L/mol). Normalize edilmezse yalnızca bu
    # ölçek farkı yüzünden büyük çıkar ve spektrumların benzerliğini ölçmez.
    norms = np.linalg.norm(S, axis=0)
    cond = float(np.linalg.cond(S / np.where(norms == 0, 1, norms)))

    warnings = []
    if cond > 50:
        warnings.append(
            f"Koşul sayısı yüksek ({cond:.0f}): bileşenlerin spektrumları seçilen dalga "
            "boylarında birbirine çok benziyor, küçük ölçüm hataları sonuçları büyük ölçüde "
            "değiştirebilir. Bileşenlerin farklı absorpladığı dalga boyları seçin.")
    for a_name, ci in zip(analytes, c):
        if ci < 0:
            warnings.append(f"{a_name} için negatif konsantrasyon: bu bileşen muhtemelen yok "
                            "veya tayin sınırının altında.")
    return MixtureResult(name, list(analytes), list(wavelengths_nm), A.tolist(),
                         c.tolist(), cond, warnings)
