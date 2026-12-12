"""UV-Vis analizinin tamamını tek çağrıda yapan iş akışı.

spektrum → baseline → smoothing → λmax
standartlar + kör → kalibrasyon (Beer-Lambert, LOD/LOQ)
numuneler → konsantrasyon ± belirsizlik, aralık kontrolleri

Demo betiği, Streamlit uygulaması ve PDF raporu bu modülü kullanır; böylece
hesaplar tek bir yerde yapılır.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from chemlab.analysis.calibration import (
    DEFAULT_R2_THRESHOLD, CalibrationResult, concentration_uncertainty,
    linear_calibration, predict_concentration,
)
from chemlab.analysis.peaks import find_lambda_max
from chemlab.processing import preprocess_spectrum


@dataclass
class SampleResult:
    """Bir numunenin sonucu. Konsantrasyonlar mol/L."""

    name: str
    n_replicates: int
    mean_absorbance: float
    sd_absorbance: float          # tekrar ölçümlerin std. sapması (n<2 ise NaN)
    concentration_mol_L: float
    uncertainty_mol_L: float      # s_x0 (kalibrasyondan gelen std. sapma)
    status: str                   # "OK", "< LOD", "LOD–LOQ arası", "Aralık dışı (yüksek)"


@dataclass
class UVVisAnalysis:
    """UV-Vis analizinin tüm çıktıları."""

    wavelength_nm: np.ndarray | None = None
    absorbance_raw: np.ndarray | None = None
    absorbance_processed: np.ndarray | None = None
    unreliable: np.ndarray | None = None            # True = güvenilmez nokta (gürültü/doyma)
    lambda_max: tuple[float, float] | None = None   # (nm, A)
    calibration: CalibrationResult | None = None
    standards: pd.DataFrame | None = None           # concentration_mol_L, absorbance
    samples: list[SampleResult] = field(default_factory=list)
    settings: dict = field(default_factory=dict)


def classify_sample(c: float, cal: CalibrationResult, c_max_standard: float) -> str:
    """Numune konsantrasyonunu güvenilirlik açısından sınıflandırır.

    * c < LOD          → "< LOD"  (analit tespit edilemedi)
    * LOD ≤ c < LOQ    → "LOD–LOQ arası" (var ama güvenilir sayısal değer verilemez)
    * c > en yüksek standart → "Aralık dışı (yüksek)": ekstrapolasyon yapılmaz,
      numune seyreltilip tekrar ölçülmelidir.
    * aksi halde       → "OK"

    Args:
        c: Hesaplanan konsantrasyon (mol/L).
        cal: Kalibrasyon sonucu.
        c_max_standard: En derişik standardın konsantrasyonu (mol/L).
    """
    if c < cal.lod_mol_L:
        return "< LOD"
    if c < cal.loq_mol_L:
        return "LOD–LOQ arası"
    if c > c_max_standard:
        return "Aralık dışı (yüksek)"
    return "OK"


def analyze_samples(
    cal: CalibrationResult, standards_c: np.ndarray, samples: pd.DataFrame
) -> list[SampleResult]:
    """Numune tablosundaki her numunenin konsantrasyonunu hesaplar.

    Args:
        cal: Kalibrasyon sonucu.
        standards_c: Standart konsantrasyonları (mol/L), belirsizlik hesabı için.
        samples: ``name`` ve ``absorbance`` sütunlu tablo. Aynı ada sahip satırlar
            aynı numunenin tekrar ölçümleri sayılır (ortalaması alınır).

    Returns:
        Her numune için :class:`SampleResult` listesi (tablodaki sıra korunur).
    """
    results = []
    standards_c = np.asarray(standards_c, float)
    for name, grp in samples.groupby("name", sort=False):
        a = grp["absorbance"].to_numpy(float)
        a_mean = float(a.mean())
        c = float(predict_concentration(cal, a_mean))
        s = concentration_uncertainty(cal, standards_c, a_mean, n_replicates=len(a))
        results.append(SampleResult(
            name=str(name),
            n_replicates=len(a),
            mean_absorbance=a_mean,
            sd_absorbance=float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
            concentration_mol_L=c,
            uncertainty_mol_L=s,
            status=classify_sample(c, cal, standards_c.max()),
        ))
    return results


def run_uvvis_analysis(
    spectrum: pd.DataFrame | None = None,
    standards: pd.DataFrame | None = None,
    blank_absorbance: np.ndarray | None = None,
    samples: pd.DataFrame | None = None,
    path_length_cm: float = 1.0,
    baseline_region_nm: tuple[float, float] | None = None,
    smoothing_window: int = 11,
    lambda_window_nm: tuple[float, float] | None = None,
    r2_threshold: float = DEFAULT_R2_THRESHOLD,
) -> UVVisAnalysis:
    """UV-Vis analizini yapar. Her girdi isteğe bağlıdır; olan kısımlar hesaplanır.

    Args:
        spectrum: ``wavelength_nm``, ``absorbance`` sütunlu spektrum.
        standards: ``concentration_mol_L``, ``absorbance`` sütunlu standartlar.
        blank_absorbance: Kör tekrar ölçümleri (LOD/LOQ için σ).
        samples: ``name``, ``absorbance`` sütunlu numune ölçümleri.
        path_length_cm: Küvet yol uzunluğu (cm).
        baseline_region_nm: Analitin absorplamadığı bölge (nm); None = düzeltme yok.
        smoothing_window: Savitzky–Golay pencere (nokta); ≤ 3 ise smoothing yapılmaz.
        lambda_window_nm: λmax'ın aranacağı aralık (nm); None = tüm spektrum.
        r2_threshold: R² uyarı eşiği.

    Returns:
        :class:`UVVisAnalysis`.
    """
    res = UVVisAnalysis(settings={
        "path_length_cm": path_length_cm,
        "baseline_region_nm": baseline_region_nm,
        "smoothing_window": smoothing_window,
        "lambda_window_nm": lambda_window_nm,
        "r2_threshold": r2_threshold,
    })

    if spectrum is not None and len(spectrum) > 0:
        wl = spectrum["wavelength_nm"].to_numpy(float)
        a_raw = spectrum["absorbance"].to_numpy(float)
        a, bad = preprocess_spectrum(wl, a_raw, baseline_region_nm, smoothing_window)
        res.wavelength_nm, res.absorbance_raw, res.absorbance_processed = wl, a_raw, a
        res.unreliable = bad
        res.lambda_max = find_lambda_max(wl, a, window=lambda_window_nm, valid=~bad)

    if standards is not None and len(standards) > 0:
        res.standards = standards.reset_index(drop=True)
        res.calibration = linear_calibration(
            standards["concentration_mol_L"], standards["absorbance"],
            path_length_cm=path_length_cm,
            blank_absorbance=blank_absorbance,
            r2_threshold=r2_threshold,
        )
        if samples is not None and len(samples) > 0:
            res.samples = analyze_samples(
                res.calibration, standards["concentration_mol_L"], samples)

    return res
