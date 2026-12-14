"""CHEM 335 (Enstrümental Analiz Lab) deneyleri için genel kalibrasyon hazır ayarları.

Konsantrasyon serileri lab manuelindekilerle aynıdır; sinyal değerleri SENTETİK örnek
veridir (uygulamayı denemek için). Gerçek ölçümler tablolara girilerek kullanılır.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_rng = np.random.default_rng(335)


@dataclass
class Preset:
    """Bir deneyin genel kalibrasyon ayarları ve örnek verisi."""

    key: str
    title_tr: str
    title_en: str
    signal_tr: str
    signal_en: str
    conc_unit: str
    out_unit: str
    model: str = "linear"
    z: int = -1
    standards: pd.DataFrame = field(default_factory=pd.DataFrame)   # analyte, concentration, signal
    samples: pd.DataFrame = field(default_factory=pd.DataFrame)     # analyte, name, signal, dilution, reference
    sample_mass_mg: float | None = None
    flask_volume_mL: float | None = None
    std_addition: pd.DataFrame | None = None                         # added_mL, signal
    sa_c_std: float | None = None
    sa_v_flask_mL: float | None = None
    sa_v_sample_mL: float | None = None
    note_tr: str = ""
    note_en: str = ""


def _std(analyte: str, conc, signal) -> pd.DataFrame:
    return pd.DataFrame({"analyte": analyte, "concentration": conc, "signal": np.round(signal, 4)})


def _exp3() -> Preset:
    # Fluoresein: yüksek derişimde iç filtre etkisi / kendi kendini söndürme → eğrilme.
    c = np.array([0, 50, 100, 200, 300, 400, 500, 600, 700, 800.0])
    f = lambda x: 950 * x / (1 + x / 900)  # noqa: E731
    std = _std("Fluorescein", c, f(c) + _rng.normal(0, 2500, c.size).clip(-5000, 5000) * (c > 0))
    smp = pd.DataFrame({"analyte": "Fluorescein", "name": ["Unknown"] * 3,
                        "signal": np.round(f(250) + _rng.normal(0, 2500, 3), 1), "dilution": 1.0,
                        "reference": np.nan})
    return Preset("exp3", "Exp 3 · Floresans: fluoresein", "Exp 3 · Fluorescence: fluorescein",
                  "Floresans şiddeti (a.u.)", "Fluorescence intensity (a.u.)", "ppm", "ppm",
                  standards=std, samples=smp,
                  note_tr="Manuel 100–800 ppm standart kullanıyor; floresansta bu derişimlerde kalibrasyon "
                          "genellikle eğrilir (iç filtre etkisi). Mandel testi ve doğrusal aralık önerisine bakın.",
                  note_en="The manual uses 100–800 ppm standards; at such concentrations fluorescence calibrations "
                          "usually curve (inner-filter effect). See Mandel's test and the suggested linear range.")


def _exp4() -> Preset:
    c = np.array([0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    std = _std("Cu", c, 0.0652 * c + _rng.normal(0, 0.002, c.size))
    # Musluk suyu, gerçek 0.80 mg/L; 25 mL numune + V mL 10 ppm Cu → 50 mL; matriks eğimi düşürür (×0.85).
    added_mL = np.array([0, 0.5, 1.0, 2.0, 5.0, 10.0])
    added_c = added_mL * 10 / 50
    sa = pd.DataFrame({"added_mL": added_mL,
                       "signal": np.round(0.0652 * 0.85 * (added_c + 0.80 * 25 / 50)
                                          + _rng.normal(0, 0.002, added_mL.size), 4)})
    smp = pd.DataFrame({"analyte": "Cu", "name": ["Tap water"] * 3,
                        "signal": np.round(0.0652 * 0.85 * 0.80 + _rng.normal(0, 0.002, 3), 4),
                        "dilution": 1.0, "reference": np.nan})
    return Preset("exp4", "Exp 4 · Alevli AAS: musluk suyunda Cu", "Exp 4 · Flame AAS: Cu in tap water",
                  "Absorbans", "Absorbance", "mg/L", "mg/L", standards=std, samples=smp,
                  std_addition=sa, sa_c_std=10.0, sa_v_flask_mL=50.0, sa_v_sample_mL=25.0,
                  note_tr="Manuel, standart katma balonlarına konan musluk suyu hacmini belirtmiyor; "
                          "örnekte 25 mL varsayıldı, kendi değerinizi girin.",
                  note_en="The manual does not state the tap-water volume placed in the standard-addition "
                          "flasks; 25 mL is assumed in the example, enter your own value.")


def _exp5() -> Preset:
    c = np.array([0, 10, 20, 30, 40, 50.0])
    parts, smp = [], []
    for el, k, true in [("Na", 1.9, 18.0), ("K", 1.6, 3.2), ("Ca", 0.45, 42.0)]:
        parts.append(_std(el, c, k * c + _rng.normal(0, 0.4, c.size).clip(0, None) * (c > 0)))
        smp.append(pd.DataFrame({"analyte": el, "name": ["Drinking water"] * 3,
                                 "signal": np.round(k * true + _rng.normal(0, 0.4, 3), 2),
                                 "dilution": 1.0, "reference": np.nan}))
    return Preset("exp5", "Exp 5 · Alev fotometresi: Na, K, Ca", "Exp 5 · Flame photometry: Na, K, Ca",
                  "Emisyon şiddeti", "Emission intensity", "ppm", "ppm",
                  standards=pd.concat(parts, ignore_index=True), samples=pd.concat(smp, ignore_index=True))


def _exp7() -> Preset:
    c = np.array([0, 2.5, 5, 10, 20, 40, 60, 80.0])
    E = lambda x: 112.0 - 57.8 * np.log10(x)  # noqa: E731
    sig = np.where(c > 0, E(np.where(c > 0, c, 1)), 187.0) + _rng.normal(0, 0.4, c.size)
    std = _std("F⁻", c, sig)
    # Diş macunu ~1450 ppm F; 200 mg → 250 mL → 1.16 mg/L (en düşük standart 2.5 ppm'in altında!)
    smp = pd.DataFrame({"analyte": "F⁻", "name": ["Toothpaste"] * 3,
                        "signal": np.round(E(1.16) + _rng.normal(0, 0.4, 3), 1), "dilution": 1.0,
                        "reference": np.nan})
    return Preset("exp7", "Exp 7 · ISE: diş macununda florür", "Exp 7 · ISE: fluoride in toothpaste",
                  "Potansiyel (mV)", "Potential (mV)", "ppm", "ppm", model="log", z=-1,
                  standards=std, samples=smp, sample_mass_mg=200.0, flask_volume_mL=250.0,
                  note_tr="Tipik diş macunu (~1450 ppm F) manueldeki hazırlamayla ~1.2 ppm verir; bu, en düşük "
                          "standardın (2.5 ppm) altındadır. Daha düşük derişimli standart eklemeyi tartışın.",
                  note_en="A typical toothpaste (~1450 ppm F) gives ~1.2 ppm with the manual's preparation, below "
                          "the lowest standard (2.5 ppm). Consider adding lower-concentration standards.")


def _exp9() -> Preset:
    c = np.array([1, 2, 3, 4, 5.0])
    std = _std("Caffeine", c, 24850 * c + 310 + _rng.normal(0, 350, c.size))
    smp = []
    for name, mgL in [("Coca-Cola Original Taste", 98.0), ("Coca-Cola Zero Sugar", 96.0)]:
        diluted = mgL / 50  # 0.50 mL → 25.0 mL
        smp.append(pd.DataFrame({"analyte": "Caffeine", "name": [name] * 2,
                                 "signal": np.round(24850 * diluted * 0.97 + 310 + _rng.normal(0, 350, 2), 0),
                                 "dilution": 50.0, "reference": mgL / 1000}))
    return Preset("exp9", "Exp 9 · HPLC: kolada kafein", "Exp 9 · HPLC: caffeine in cola",
                  "Pik alanı", "Peak area", "ppm", "mg/mL", standards=std, samples=pd.concat(smp, ignore_index=True),
                  note_tr="Seyreltme: 0.50 mL kola → 25.0 mL (faktör 50). Referans: Coca-Cola Türkiye (manuel Tablo 1).",
                  note_en="Dilution: 0.50 mL cola → 25.0 mL (factor 50). Reference: Coca-Cola Türkiye (manual Table 1).")


def _custom() -> Preset:
    return Preset("custom", "Özel (kendi verin)", "Custom (your own data)", "Sinyal", "Signal", "ppm", "ppm",
                  standards=pd.DataFrame({"analyte": "Analyte", "concentration": [0, 1, 2, 4, 8.0],
                                          "signal": [0.0, 0.1, 0.2, 0.4, 0.8]}),
                  samples=pd.DataFrame({"analyte": "Analyte", "name": ["Sample 1"], "signal": [0.3],
                                        "dilution": 1.0, "reference": np.nan}))


PRESETS: dict[str, Preset] = {p.key: p for p in (_exp3(), _exp4(), _exp5(), _exp7(), _exp9(), _custom())}
