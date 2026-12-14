"""Spektrum seti analizi: her standart ve numune ayrı bir spektrum dosyası.

Akış:
  1. Her spektrum aynı şekilde ön işlenir (güvenilmez bölge, baseline, smoothing).
  2. Her analit için analiz dalga boyu seçilir. Varsayılan: en derişik standardın
     λmax'ı (en yüksek sinyal/gürültü oranı orada).
  3. O dalga boyundaki absorbanslardan kalibrasyon (A = S·c + a) kurulur.
  4. Aynı analitin bilinmeyenleri kalibrasyondan hesaplanır.
  5. Analiti hiçbir standarda uymayan bilinmeyenler (ör. "MIXTURE") karışım kabul
     edilir ve tüm analitlerin dalga boylarında Vierordt yöntemiyle çözülür.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from chemlab.i18n import Msg
from chemlab.analysis.calibration import (
    DEFAULT_R2_THRESHOLD, CalibrationResult, linear_calibration,
)
from chemlab.analysis.multicomponent import MixtureResult, absorbance_at, solve_mixture
from chemlab.analysis.peaks import find_lambda_max
from chemlab.analysis.uvvis import SampleResult, analyze_samples
from chemlab.io.spectrum_set import SpectrumRecord, pretty_analyte
from chemlab.processing import preprocess_spectrum

MIN_STANDARDS = 3


@dataclass
class ProcessedSpectrum:
    """Ön işlenmiş tek spektrum."""

    record: SpectrumRecord
    wavelength_nm: np.ndarray
    absorbance: np.ndarray        # işlenmiş
    unreliable: np.ndarray        # bool maske
    lambda_max: tuple[float, float] | None


@dataclass
class AnalyteResult:
    """Bir analitin kalibrasyonu ve bilinmeyenleri."""

    analyte: str                  # kod, ör. "KMNO4"
    wavelength_nm: float          # analiz dalga boyu
    wavelength_auto: bool         # otomatik mi seçildi
    standards: pd.DataFrame       # name, concentration_mol_L, absorbance
    calibration: CalibrationResult | None
    unknowns: list[SampleResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return pretty_analyte(self.analyte)


@dataclass
class SpectrumSetAnalysis:
    """Spektrum seti analizinin tüm çıktıları."""

    spectra: list[ProcessedSpectrum]
    analytes: dict[str, AnalyteResult]
    mixtures: list[MixtureResult]
    warnings: list[str]
    settings: dict
    # Çapraz kalibrasyon: her analit × her analiz dalga boyu (Exp 1, Data Analysis 1–2).
    # Sütunlar: analyte, wavelength_nm, slope, intercept, r_squared, epsilon (L·mol⁻¹·cm⁻¹)
    cross: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Çapraz kalibrasyon noktaları (grafik için): analyte, wavelength_nm, concentration_mol_L, absorbance
    cross_points: pd.DataFrame = field(default_factory=pd.DataFrame)


def _process(rec: SpectrumRecord, baseline_region_nm, smoothing_window, lambda_window_nm):
    wl = rec.spectrum["wavelength_nm"].to_numpy(float)
    a, bad = preprocess_spectrum(wl, rec.spectrum["absorbance"].to_numpy(float),
                                 baseline_region_nm, smoothing_window)
    try:
        lm = find_lambda_max(wl, a, window=lambda_window_nm, valid=~bad)
    except ValueError:
        lm = None
    return ProcessedSpectrum(rec, wl, a, bad, lm)


def _read_at(ps: ProcessedSpectrum, wl_nm: float, warnings: list[str]) -> float:
    """İşlenmiş spektrumdan λ'daki absorbansı okur; güvenilmez bölgedeyse uyarır."""
    i = int(np.argmin(np.abs(ps.wavelength_nm - wl_nm)))
    if ps.unreliable[i]:
        warnings.append(Msg("set.unreliable_wl", name=ps.record.name, wl=wl_nm))
    return absorbance_at(ps.wavelength_nm, ps.absorbance, wl_nm)


def analyze_spectrum_set(
    records: list[SpectrumRecord],
    wavelengths_nm: dict[str, float] | None = None,
    path_length_cm: float = 1.0,
    baseline_region_nm: tuple[float, float] | None = None,
    smoothing_window: int = 11,
    lambda_window_nm: tuple[float, float] | None = None,
    r2_threshold: float = DEFAULT_R2_THRESHOLD,
    mixture_use_intercepts: bool = False,
) -> SpectrumSetAnalysis:
    """Standart ve bilinmeyen spektrumlarından kalibrasyon ve konsantrasyonları hesaplar.

    Args:
        records: :func:`chemlab.io.read_spectrum_set` çıktısı.
        wavelengths_nm: Analit kodu → analiz dalga boyu (nm). Verilmeyen analitler için
            en derişik standardın λmax'ı kullanılır.
        path_length_cm: Küvet yol uzunluğu (cm).
        baseline_region_nm: Baseline bölgesi (nm); None = düzeltme yok.
        smoothing_window: Savitzky–Golay pencere (nokta).
        lambda_window_nm: Otomatik λmax'ın aranacağı aralık (nm).
        r2_threshold: R² uyarı eşiği.
        mixture_use_intercepts: Karışımda kalibrasyon kesim noktaları da kullanılsın mı.
            False (varsayılan): A_karışım(λ) = Σ Sᵢ(λ)·cᵢ, kör düzeltmeli ideal durum.
            True: A_karışım(λ) − Σ aᵢ(λ) = Σ Sᵢ(λ)·cᵢ. Kesim noktaları kör ofseti değil,
            sistematik sapma içeriyorsa (ör. düşük derişimde doğrusallıktan sapma) daha iyi.

    Returns:
        :class:`SpectrumSetAnalysis`.
    """
    wavelengths_nm = dict(wavelengths_nm or {})
    spectra = [_process(r, baseline_region_nm, smoothing_window, lambda_window_nm) for r in records]
    std = [s for s in spectra if s.record.kind == "standard"]
    unk = [s for s in spectra if s.record.kind == "unknown"]
    warnings: list[str] = []
    analytes: dict[str, AnalyteResult] = {}

    for code in sorted({s.record.analyte for s in std}):
        stds = sorted([s for s in std if s.record.analyte == code],
                      key=lambda s: s.record.concentration_mol_L)
        auto = code not in wavelengths_nm
        if auto:
            top = stds[-1]  # en derişik standart: en iyi sinyal/gürültü
            if top.lambda_max is None:
                warnings.append(Msg("set.no_lmax", analyte=pretty_analyte(code)))
                continue
            wavelengths_nm[code] = round(top.lambda_max[0])
        wl_nm = wavelengths_nm[code]

        res = AnalyteResult(code, wl_nm, auto, pd.DataFrame(), None)
        rows = [{"name": s.record.name, "concentration_mol_L": s.record.concentration_mol_L,
                 "absorbance": _read_at(s, wl_nm, res.warnings)} for s in stds]
        res.standards = pd.DataFrame(rows)
        if len(stds) < MIN_STANDARDS:
            res.warnings.append(Msg("set.few_standards", min_n=MIN_STANDARDS, n=len(stds)))
        else:
            res.calibration = linear_calibration(
                res.standards["concentration_mol_L"], res.standards["absorbance"],
                path_length_cm=path_length_cm, r2_threshold=r2_threshold)
            mine = [u for u in unk if u.record.analyte == code]
            if mine:
                samples = pd.DataFrame({"name": [u.record.name for u in mine],
                                        "absorbance": [_read_at(u, wl_nm, res.warnings)
                                                       for u in mine]})
                res.unknowns = analyze_samples(res.calibration,
                                               res.standards["concentration_mol_L"], samples)
        analytes[code] = res

    # --- Çapraz kalibrasyon: her analitin standartları, HER analitin dalga boyunda ---
    # A = S·c + a doğrusu, ε = S / b. Karışım analizinin S matrisi bu tablodan kurulur.
    calibrated = [a for a in analytes.values() if a.calibration is not None]
    wls = [a.wavelength_nm for a in calibrated]
    S = np.zeros((len(wls), len(calibrated)))
    intercept_sum = np.zeros(len(wls))
    cross_rows, point_rows = [], []
    for i, a in enumerate(calibrated):
        stds = [s for s in std if s.record.analyte == a.analyte]
        c = np.array([s.record.concentration_mol_L for s in stds])
        for j, wl_nm in enumerate(wls):
            A = np.array([absorbance_at(s.wavelength_nm, s.absorbance, wl_nm) for s in stds])
            # Doğrudan polyfit: çapraz eğim ~0 veya hafif negatif olabilir (normal),
            # linear_calibration ise negatif eğimde hata verir.
            slope, a0 = np.polyfit(c, A, 1)
            S[j, i] = slope
            intercept_sum[j] += a0
            r2 = float(np.corrcoef(c, A)[0, 1] ** 2) if np.ptp(A) > 0 else float("nan")
            cross_rows.append({"analyte": a.analyte, "wavelength_nm": wl_nm, "slope": float(slope),
                               "intercept": float(a0), "r_squared": r2,
                               "epsilon": float(slope / path_length_cm)})
            point_rows += [{"analyte": a.analyte, "wavelength_nm": wl_nm,
                            "concentration_mol_L": ci, "absorbance": ai} for ci, ai in zip(c, A)]

    # --- Karışımlar: analiti hiçbir standarda uymayan bilinmeyenler ---
    mixtures: list[MixtureResult] = []
    for u in [u for u in unk if u.record.analyte not in analytes]:
        if len(calibrated) < 2:
            warnings.append(Msg("set.mix_needs_two", name=u.record.name))
            continue
        A_mix = np.array([_read_at(u, wl_nm, warnings) for wl_nm in wls])
        if mixture_use_intercepts:
            A_mix = A_mix - intercept_sum
        mixtures.append(solve_mixture(S, A_mix, [a.analyte for a in calibrated], wls,
                                      name=u.record.name))

    return SpectrumSetAnalysis(spectra, analytes, mixtures, warnings, cross=pd.DataFrame(cross_rows),
                               cross_points=pd.DataFrame(point_rows), settings={
        "path_length_cm": path_length_cm,
        "baseline_region_nm": baseline_region_nm,
        "smoothing_window": smoothing_window,
        "lambda_window_nm": lambda_window_nm,
        "r2_threshold": r2_threshold,
        "mixture_use_intercepts": mixture_use_intercepts,
    })
