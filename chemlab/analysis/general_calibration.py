"""Genel kalibrasyon: herhangi bir sinyal (floresans, AAS absorbansı, emisyon, mV, pik alanı).

CHEM 335'te Exp 3 (floresans), 4 (AAS + standart katma), 5 (alev fotometresi),
7 (ISE, Nernst) ve 9 (HPLC) aynı mantığa dayanır: standartlardan sinyal–konsantrasyon
ilişkisi kurulur, bilinmeyen bu ilişkiden bulunur.

Modeller:
    linear :  y = S·c + a                         (LOD = 3.3σ/S, LOQ = 10σ/S)
    log    :  E = E⁰ + S·log10(c)                 (iyon seçici elektrot)
              Teorik (Nernst) eğim, 25 °C:  S = 2.303·R·T/(z·F) = 59.16/z mV/dekat
              (F⁻ için z = −1 → −59.16 mV/dekat; manuel: E = L − 0.0592·log a_F)

Doğrusallık (Mandel testi): doğrusal ve ikinci derece fitlerin artık kareler toplamı
karşılaştırılır:  F = [SS_lin − SS_quad] / [SS_quad / (n − 3)],  F ~ F(1, n − 3).
p < 0.05 ise eğrilik anlamlıdır (ör. floresansta iç filtre etkisi / kendi kendini söndürme).

Standart katma (y = m·x + b; x = numuneye eklenen standart konsantrasyonu, balon içinde):
    Balondaki analit:  c_E = b / m
    Belirsizlik (Miller & Miller):  s_E = (s_y/x / m)·√(1/n + ȳ² / (m²·Σ(xᵢ − x̄)²))
    Orijinal numune:   c = c_E · V_balon / V_numune
Matriks etkisi: m_katma / S_dış ≈ 1 ise yok; belirgin farklıysa var.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from chemlab.analysis.calibration import DEFAULT_R2_THRESHOLD, linear_calibration
from chemlab.i18n import Msg

R_GAS = 8.314462618   # J·mol⁻¹·K⁻¹
FARADAY = 96485.33212  # C·mol⁻¹
MANDEL_ALPHA = 0.05

# Kütle-bazlı birimlerin mg/L karşılığı (dönüşüm için). mol/L kütle-bazlı değildir.
UNIT_TO_MG_L = {"ppm": 1.0, "mg/L": 1.0, "µg/L": 1e-3, "ppb": 1e-3, "mg/mL": 1000.0, "g/L": 1000.0}


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Kütle-bazlı konsantrasyon birimleri arasında dönüşüm (ör. ppm → mg/mL).

    Raises:
        ValueError: Birimlerden biri kütle-bazlı değilse ve birimler farklıysa.
    """
    if from_unit == to_unit:
        return value
    if from_unit not in UNIT_TO_MG_L or to_unit not in UNIT_TO_MG_L:
        raise ValueError(f"{from_unit} → {to_unit} dönüşümü desteklenmiyor.")
    return value * UNIT_TO_MG_L[from_unit] / UNIT_TO_MG_L[to_unit]


def nernst_slope_mV(z: int, temperature_C: float = 25.0) -> float:
    """Teorik Nernst eğimi (mV / dekat): S = 1000·ln(10)·R·T / (z·F).

    Args:
        z: İyon yükü (F⁻ için −1, Na⁺ için +1, Ca²⁺ için +2).
        temperature_C: Sıcaklık (°C).
    """
    return 1000 * np.log(10) * R_GAS * (temperature_C + 273.15) / (z * FARADAY)


# ---------------------------------------------------------------- doğrusallık
@dataclass
class LinearityResult:
    """Mandel doğrusallık testi sonucu."""

    f_stat: float
    p_value: float
    is_linear: bool
    suggested_max_conc: float | None  # doğrusal kalan en yüksek standart (eğrilik varsa)
    n_used: int


def mandel_test(c: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mandel testi: (F, p). En az 4 nokta gerekir."""
    c, y = np.asarray(c, float), np.asarray(y, float)
    n = len(c)
    if n < 4:
        return float("nan"), float("nan")
    ss_lin = np.sum((y - np.polyval(np.polyfit(c, y, 1), c)) ** 2)
    ss_quad = np.sum((y - np.polyval(np.polyfit(c, y, 2), c)) ** 2)
    # Sayısal tolerans: kusursuz doğrusal veride artıklar yuvarlama düzeyindedir (~1e-30);
    # bunlar "eğrilik" sayılmamalı.
    if ss_lin <= 1e-20 * max(np.sum((y - y.mean()) ** 2), 1e-300):
        return 0.0, 1.0
    if ss_quad <= 0:
        return float("inf"), 0.0
    f = (ss_lin - ss_quad) / (ss_quad / (n - 3))
    return float(f), float(stats.f.sf(f, 1, n - 3))


def check_linearity(c: np.ndarray, y: np.ndarray, alpha: float = MANDEL_ALPHA) -> LinearityResult:
    """Kalibrasyonun doğrusallığını test eder; eğrilik varsa doğrusal aralığı önerir.

    Öneri: en derişik standartlar birer birer çıkarılır (konsantrasyon seviyesi bazında),
    Mandel testi anlamsız (p ≥ alpha) olana kadar. En az 4 nokta kalmalıdır.
    """
    c, y = np.asarray(c, float), np.asarray(y, float)
    f, p = mandel_test(c, y)
    if np.isnan(p) or p >= alpha:
        return LinearityResult(f, p, True, None, len(c))
    levels = np.unique(c)
    for k in range(len(levels) - 1, 0, -1):
        m = c <= levels[k - 1]
        if m.sum() < 4:
            break
        _, pk = mandel_test(c[m], y[m])
        if pk >= alpha:
            return LinearityResult(f, p, False, float(levels[k - 1]), int(m.sum()))
    return LinearityResult(f, p, False, None, len(c))


# ---------------------------------------------------------------- sonuç yapıları
@dataclass
class GeneralCalResult:
    """Bir analitin genel kalibrasyon sonucu (konsantrasyonlar ``conc_unit`` cinsinden)."""

    analyte: str
    model: str                       # "linear" veya "log"
    conc_unit: str
    standards: pd.DataFrame          # concentration, signal, used
    slope: float
    intercept: float
    slope_se: float
    intercept_se: float
    r_squared: float
    s_yx: float
    n: int
    lod: float = float("nan")
    loq: float = float("nan")
    sigma_source: str = ""
    linearity: LinearityResult | None = None
    nernst_theory_mV: float | None = None   # yalnızca log modeli
    nernst_percent: float | None = None
    samples: pd.DataFrame = field(default_factory=pd.DataFrame)
    warnings: list = field(default_factory=list)
    out_unit: str = ""                      # orijinal numune sonuç birimi


def calibrate(
    analyte: str,
    standards: pd.DataFrame,
    samples: pd.DataFrame | None = None,
    model: str = "linear",
    conc_unit: str = "ppm",
    out_unit: str | None = None,
    blank_signal: np.ndarray | None = None,
    z: int = -1,
    temperature_C: float = 25.0,
    r2_threshold: float = DEFAULT_R2_THRESHOLD,
    check_linear: bool = True,
    exclude_above: float | None = None,
    sample_mass_mg: float | None = None,
    flask_volume_mL: float | None = None,
) -> GeneralCalResult:
    """Standartlardan kalibrasyon kurar ve numuneleri hesaplar.

    Args:
        analyte: Analit adı.
        standards: ``concentration``, ``signal`` sütunlu tablo (tekrarlar ayrı satır).
        samples: ``name``, ``signal`` ve isteğe bağlı ``dilution`` (seyreltme faktörü, ≥ 1),
            ``reference`` (``out_unit`` cinsinden kabul edilen değer) sütunlu tablo.
            Aynı ada sahip satırlar tekrar ölçüm sayılır.
        model: "linear" veya "log" (E = E⁰ + S·log c, iyon seçici elektrot).
        conc_unit: Standart konsantrasyon birimi (ör. "ppm", "mg/L", "mol/L").
        out_unit: Orijinal numune sonucu için birim (ör. "mg/mL"); None = ``conc_unit``.
        blank_signal: Kör tekrar ölçümleri (lineer modelde LOD/LOQ için σ).
        z: İyon yükü (log modeli, Nernst eğimi için).
        temperature_C: Sıcaklık (°C), Nernst eğimi için.
        r2_threshold: R² uyarı eşiği.
        check_linear: Mandel doğrusallık testi yapılsın mı (lineer model).
        exclude_above: Bu konsantrasyonun üstündeki standartlar kalibrasyona katılmaz
            (doğrusal aralığa daraltmak için).
        sample_mass_mg, flask_volume_mL: Katı numune (ör. diş macunu) için: numune kütlesi ve
            çözüldüğü balon hacmi; verilirse % (w/w) hesaplanır (yalnızca kütle-bazlı birimlerde).

    Returns:
        :class:`GeneralCalResult`.
    """
    out_unit = out_unit or conc_unit
    std = standards[["concentration", "signal"]].apply(pd.to_numeric, errors="coerce").dropna().copy()
    std["used"] = True
    warnings: list = []
    if exclude_above is not None:
        std.loc[std["concentration"] > exclude_above, "used"] = False
    if model == "log":
        nonpos = std["concentration"] <= 0
        if nonpos.any():
            std.loc[nonpos, "used"] = False
            warnings.append(Msg("gen.log_zero", n=int(nonpos.sum())))
    used = std[std["used"]]
    if len(used) < 3:
        raise ValueError("Kalibrasyon için en az 3 kullanılabilir standart gerekir.")
    c, y = used["concentration"].to_numpy(float), used["signal"].to_numpy(float)

    if model == "log":
        x = np.log10(c)
        fit = stats.linregress(x, y)
        resid = y - (fit.slope * x + fit.intercept)
        s_yx = float(np.sqrt(np.sum(resid ** 2) / (len(x) - 2)))
        theory = nernst_slope_mV(z, temperature_C)
        pct = 100 * fit.slope / theory
        res = GeneralCalResult(analyte, model, conc_unit, std, float(fit.slope), float(fit.intercept),
                               float(fit.stderr), float(fit.intercept_stderr), float(fit.rvalue ** 2),
                               s_yx, len(x), nernst_theory_mV=float(theory), nernst_percent=float(pct))
        if not 90 <= pct <= 105:
            warnings.append(Msg("gen.nernst_off", pct=pct, theory=theory))
        if res.r_squared < r2_threshold:
            warnings.append(Msg("cal.low_r2", r2=res.r_squared, thr=r2_threshold))
    else:
        cal = linear_calibration(c, y, blank_absorbance=blank_signal, r2_threshold=r2_threshold,
                                 check_absorbance_limit=False)
        res = GeneralCalResult(analyte, model, conc_unit, std, cal.slope, cal.intercept, cal.slope_stderr,
                               cal.intercept_stderr, cal.r_squared, cal.s_yx, cal.n, cal.lod_mol_L,
                               cal.loq_mol_L, cal.sigma_source)
        warnings += list(cal.warnings)
        if check_linear:
            res.linearity = check_linearity(c, y)
            if not res.linearity.is_linear:
                if res.linearity.suggested_max_conc is not None:
                    warnings.append(Msg("gen.nonlinear_range", p=res.linearity.p_value,
                                        cmax=res.linearity.suggested_max_conc, unit=conc_unit))
                else:
                    warnings.append(Msg("gen.nonlinear", p=res.linearity.p_value))

    # ---------------- numuneler ----------------
    if samples is not None and len(samples):
        smp = samples.copy()
        smp["signal"] = pd.to_numeric(smp["signal"], errors="coerce")
        smp = smp.dropna(subset=["signal"])
        for col, default in (("dilution", 1.0), ("reference", np.nan)):
            if col not in smp:
                smp[col] = default
            smp[col] = pd.to_numeric(smp[col], errors="coerce")
        smp["dilution"] = smp["dilution"].fillna(1.0)
        rows = []
        cmin, cmax = c.min(), c.max()
        for name, g in smp.groupby("name", sort=False):
            yv = g["signal"].to_numpy(float)
            y0, m = float(yv.mean()), len(yv)
            if model == "log":
                x = np.log10(c)
                x0 = (y0 - res.intercept) / res.slope
                sxx = np.sum((x - x.mean()) ** 2)
                ybar = res.slope * x.mean() + res.intercept
                s_x0 = res.s_yx / abs(res.slope) * np.sqrt(1 / m + 1 / res.n + (y0 - ybar) ** 2
                                                           / (res.slope ** 2 * sxx))
                conc = 10 ** x0
                s_c = conc * np.log(10) * s_x0
            else:
                conc = (y0 - res.intercept) / res.slope
                sxx = np.sum((c - c.mean()) ** 2)
                ybar = res.slope * c.mean() + res.intercept
                s_c = res.s_yx / abs(res.slope) * np.sqrt(1 / m + 1 / res.n + (y0 - ybar) ** 2
                                                          / (res.slope ** 2 * sxx))
            if model == "linear" and conc < res.lod:
                status = "< LOD"
            elif model == "linear" and conc < res.loq:
                status = "LOD–LOQ arası"
            elif conc > cmax * 1.0001:
                status = "Aralık dışı (yüksek)"
            elif model == "log" and conc < cmin * 0.9999:
                status = "Aralık dışı (düşük)"
            else:
                status = "OK"
            df_ = float(g["dilution"].iloc[0])
            try:
                c_orig = convert(conc * df_, conc_unit, out_unit)
                s_orig = convert(s_c * df_, conc_unit, out_unit)
            except ValueError:
                c_orig, s_orig = conc * df_, s_c * df_
            ref = float(g["reference"].iloc[0])
            pct_err = abs(c_orig - ref) / ref * 100 if np.isfinite(ref) and ref != 0 else np.nan
            pct_ww = np.nan
            if sample_mass_mg and flask_volume_mL and conc_unit in UNIT_TO_MG_L:
                mg_per_L = convert(conc * df_, conc_unit, "mg/L")
                pct_ww = mg_per_L * flask_volume_mL / 1000 / sample_mass_mg * 100
            rows.append({"name": str(name), "n": m, "mean_signal": y0, "c_measured": float(conc),
                         "s_c": float(s_c), "dilution": df_, "c_original": float(c_orig),
                         "s_original": float(s_orig), "reference": ref, "pct_error": pct_err,
                         "pct_ww": pct_ww, "status": status})
        res.samples = pd.DataFrame(rows)
    res.warnings = warnings
    res.out_unit = out_unit
    return res


# ---------------------------------------------------------------- standart katma
@dataclass
class StandardAdditionResult:
    """Standart katma sonucu (konsantrasyonlar ``conc_unit`` cinsinden)."""

    added: np.ndarray            # balonda eklenen konsantrasyon
    signal: np.ndarray
    slope: float
    intercept: float
    r_squared: float
    s_yx: float
    c_in_flask: float            # x-ekseni kesişimi (mutlak değer)
    s_c_in_flask: float
    dilution_factor: float       # V_balon / V_numune
    c_sample: float
    s_c_sample: float
    matrix_ratio: float | None   # m_katma / S_dış
    warnings: list


def added_concentration(v_std_mL: np.ndarray, c_std: float, v_flask_mL: float) -> np.ndarray:
    """Eklenen standart hacminden balondaki eklenen konsantrasyon: c = V_std·c_std / V_balon."""
    return np.asarray(v_std_mL, float) * c_std / v_flask_mL


def standard_addition(
    added: np.ndarray,
    signal: np.ndarray,
    v_sample_mL: float | None = None,
    v_flask_mL: float | None = None,
    external_slope: float | None = None,
) -> StandardAdditionResult:
    """Standart katma yöntemiyle numunedeki analit konsantrasyonunu bulur.

    Args:
        added: Her balona eklenen standardın balondaki konsantrasyonu (0, ...).
        signal: Ölçülen sinyaller.
        v_sample_mL: Her balona konan numune hacmi (mL).
        v_flask_mL: Balon hacmi (mL). İkisi de verilirse orijinal numune konsantrasyonu hesaplanır.
        external_slope: Dış (sulu standart) kalibrasyonun eğimi; matriks etkisi karşılaştırması için.

    Returns:
        :class:`StandardAdditionResult`.
    """
    x, y = np.asarray(added, float), np.asarray(signal, float)
    if len(x) < 3:
        raise ValueError("Standart katma için en az 3 nokta gerekir.")
    fit = stats.linregress(x, y)
    m, b = float(fit.slope), float(fit.intercept)
    if m <= 0:
        raise ValueError("Standart katma eğimi pozitif olmalı.")
    n = len(x)
    s_yx = float(np.sqrt(np.sum((y - (m * x + b)) ** 2) / (n - 2)))
    c_e = b / m
    s_e = s_yx / m * np.sqrt(1 / n + y.mean() ** 2 / (m ** 2 * np.sum((x - x.mean()) ** 2)))
    dfac = (v_flask_mL / v_sample_mL) if (v_sample_mL and v_flask_mL) else 1.0
    warnings: list = []
    ratio = None
    if external_slope:
        ratio = m / external_slope
        if abs(ratio - 1) > 0.10:
            warnings.append(Msg("gen.matrix_effect", ratio=ratio))
        else:
            warnings.append(Msg("gen.no_matrix_effect", ratio=ratio))
    if not (v_sample_mL and v_flask_mL):
        warnings.append(Msg("gen.sa_no_volume"))
    if c_e < 0:
        warnings.append(Msg("gen.sa_negative"))
    return StandardAdditionResult(x, y, m, b, float(fit.rvalue ** 2), s_yx, float(c_e), float(s_e),
                                  float(dfac), float(c_e * dfac), float(s_e * dfac), ratio, warnings)
