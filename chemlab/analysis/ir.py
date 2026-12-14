"""IR pik bulma ve fonksiyonel grup önerisi.

Korelasyon tablosu, standart ders kitabı aralıklarından derlenmiştir (Pavia, Lampman,
Kriz & Vyvyan, *Introduction to Spectroscopy*; Silverstein, *Spectrometric
Identification of Organic Compounds*). Aralıklar yaklaşıktır ve örtüşür. Sonuçlar
**aday** atamalardır, kesin tanımlama değildir:
  * 1500 cm⁻¹ altı "parmak izi" bölgesidir: çok sayıda örtüşen titreşim vardır,
    tek başına grup tanımlamak için güvenilmezdir.
  * Bir grubun varlığı için genellikle birden fazla bant birlikte aranır
    (ör. ester: ~1740 C=O + 1000–1300 C–O).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

from chemlab.i18n import Msg

FINGERPRINT_BELOW_CM1 = 1500.0
BROAD_FWHM_CM1 = 100.0  # bundan geniş bant "geniş" sayılır (ör. H-bağlı O–H)
SHARP_FWHM_CM1 = 40.0   # bundan dar pik, tipik olarak geniş bir banda atanmaz


@dataclass(frozen=True)
class IRBand:
    """Korelasyon tablosundaki tek satır."""

    lo_cm1: float
    hi_cm1: float
    group: str
    vibration: str
    note: str = ""
    broad: bool = False  # bu bant tipik olarak geniş mi


# (alt, üst cm⁻¹, grup, titreşim, not, geniş mi)
CORRELATION_TABLE: tuple[IRBand, ...] = (
    IRBand(3200, 3550, "Alkol / fenol O–H", "O–H gerilme (H-bağlı)", "geniş, güçlü", True),
    IRBand(3580, 3670, "Alkol O–H (serbest)", "O–H gerilme", "keskin, seyreltik çözelti"),
    IRBand(2500, 3300, "Karboksilik asit O–H", "O–H gerilme", "çok geniş, C=O ile birlikte", True),
    IRBand(3300, 3500, "Amin / amid N–H", "N–H gerilme", "orta; 1° amin iki bant"),
    IRBand(3260, 3330, "Terminal alkin ≡C–H", "C–H gerilme", "keskin, güçlü"),
    IRBand(3000, 3100, "Alken / aromatik =C–H", "sp² C–H gerilme", "orta-zayıf"),
    IRBand(2850, 3000, "Alkan C–H", "sp³ C–H gerilme", "güçlü"),
    IRBand(2690, 2850, "Aldehit C–H", "C–H gerilme (Fermi ikilisi ~2720 ve ~2820)", "zayıf-orta"),
    IRBand(2210, 2260, "Nitril C≡N", "C≡N gerilme", "orta, keskin"),
    IRBand(2100, 2260, "Alkin C≡C", "C≡C gerilme", "zayıf (simetrikse görünmez)"),
    IRBand(2330, 2370, "Atmosferik CO₂", "O=C=O asimetrik gerilme", "örnekten değil, arka plan"),
    IRBand(1800, 1830, "Anhidrit / asit klorür C=O", "C=O gerilme", "güçlü; anhidritte ikinci bant ~1760"),
    IRBand(1735, 1750, "Ester C=O", "C=O gerilme", "güçlü; C–O bantları 1000–1300"),
    IRBand(1720, 1740, "Aldehit C=O", "C=O gerilme", "güçlü; C–H ~2720/2820 ile doğrula"),
    IRBand(1705, 1725, "Keton C=O", "C=O gerilme", "güçlü"),
    IRBand(1700, 1725, "Karboksilik asit C=O", "C=O gerilme", "güçlü; geniş O–H ile doğrula"),
    IRBand(1680, 1700, "Konjuge / aromatik C=O", "C=O gerilme", "konjugasyon frekansı düşürür"),
    IRBand(1650, 1680, "Karboksilik asit C=O (H-bağlı)", "C=O gerilme (molekül içi H-bağı)",
           "ör. salisilik asit ~1655; geniş O–H ile doğrula"),
    IRBand(1630, 1690, "Amid C=O (amid I)", "C=O gerilme", "güçlü"),
    IRBand(1620, 1680, "Alken C=C", "C=C gerilme", "orta-zayıf"),
    IRBand(1450, 1610, "Aromatik halka C=C", "halka gerilme (~1600 ve ~1475)", "orta, çoğu kez çift"),
    IRBand(1550, 1640, "Amin N–H", "N–H bükülme", "orta"),
    IRBand(1500, 1560, "Nitro N–O", "N–O asimetrik gerilme", "güçlü; ikinci bant 1300–1370"),
    IRBand(1430, 1470, "Alkan CH₂ / CH₃", "C–H bükülme", "orta"),
    IRBand(1365, 1385, "Alkan CH₃", "C–H simetrik bükülme", "orta"),
    IRBand(1300, 1370, "Nitro N–O", "N–O simetrik gerilme", "güçlü"),
    IRBand(1000, 1300, "Alkol / eter / ester / asit C–O", "C–O gerilme", "güçlü"),
    IRBand(1020, 1250, "Amin C–N", "C–N gerilme", "orta"),
    IRBand(900, 960, "Karboksilik asit O–H", "O–H düzlem dışı bükülme (dimer)", "geniş, orta", True),
    IRBand(675, 900, "Aromatik =C–H", "düzlem dışı bükülme (yer değiştirme deseni)", "güçlü"),
    IRBand(600, 800, "Alkil klorür C–Cl", "C–Cl gerilme", "güçlü"),
)


# Rapor İngilizce istendiğinde kullanılan karşılıklar (Türkçe ad → İngilizce ad).
GROUP_EN = {
    "Alkol / fenol O–H": "Alcohol / phenol O–H", "Alkol O–H (serbest)": "Alcohol O–H (free)",
    "Karboksilik asit O–H": "Carboxylic acid O–H", "Amin / amid N–H": "Amine / amide N–H",
    "Terminal alkin ≡C–H": "Terminal alkyne ≡C–H", "Alken / aromatik =C–H": "Alkene / aromatic =C–H",
    "Alkan C–H": "Alkane C–H", "Aldehit C–H": "Aldehyde C–H", "Nitril C≡N": "Nitrile C≡N",
    "Alkin C≡C": "Alkyne C≡C", "Atmosferik CO₂": "Atmospheric CO₂",
    "Anhidrit / asit klorür C=O": "Anhydride / acid chloride C=O", "Ester C=O": "Ester C=O",
    "Aldehit C=O": "Aldehyde C=O", "Keton C=O": "Ketone C=O", "Karboksilik asit C=O": "Carboxylic acid C=O",
    "Konjuge / aromatik C=O": "Conjugated / aromatic C=O",
    "Karboksilik asit C=O (H-bağlı)": "Carboxylic acid C=O (H-bonded)",
    "Amid C=O (amid I)": "Amide C=O (amide I)", "Alken C=C": "Alkene C=C",
    "Aromatik halka C=C": "Aromatic ring C=C", "Amin N–H": "Amine N–H", "Nitro N–O": "Nitro N–O",
    "Alkan CH₂ / CH₃": "Alkane CH₂ / CH₃", "Alkan CH₃": "Alkane CH₃",
    "Alkol / eter / ester / asit C–O": "Alcohol / ether / ester / acid C–O", "Amin C–N": "Amine C–N",
    "Aromatik =C–H": "Aromatic =C–H", "Alkil klorür C–Cl": "Alkyl chloride C–Cl",
}
VIBRATION_EN = {
    "O–H gerilme (H-bağlı)": "O–H stretch (H-bonded)", "O–H gerilme": "O–H stretch",
    "N–H gerilme": "N–H stretch", "C–H gerilme": "C–H stretch", "sp² C–H gerilme": "sp² C–H stretch",
    "sp³ C–H gerilme": "sp³ C–H stretch",
    "C–H gerilme (Fermi ikilisi ~2720 ve ~2820)": "C–H stretch (Fermi doublet ~2720 and ~2820)",
    "C≡N gerilme": "C≡N stretch", "C≡C gerilme": "C≡C stretch",
    "O=C=O asimetrik gerilme": "O=C=O asymmetric stretch", "C=O gerilme": "C=O stretch",
    "C=O gerilme (molekül içi H-bağı)": "C=O stretch (intramolecular H-bond)", "C=C gerilme": "C=C stretch",
    "halka gerilme (~1600 ve ~1475)": "ring stretch (~1600 and ~1475)", "N–H bükülme": "N–H bend",
    "N–O asimetrik gerilme": "N–O asymmetric stretch", "C–H bükülme": "C–H bend",
    "C–H simetrik bükülme": "C–H symmetric bend", "N–O simetrik gerilme": "N–O symmetric stretch",
    "C–O gerilme": "C–O stretch", "C–N gerilme": "C–N stretch",
    "O–H düzlem dışı bükülme (dimer)": "O–H out-of-plane bend (dimer)",
    "düzlem dışı bükülme (yer değiştirme deseni)": "out-of-plane bend (substitution pattern)",
    "C–Cl gerilme": "C–Cl stretch",
}


def ir_band_candidates(wavenumber_cm1: float, fwhm_cm1: float | None = None) -> list[IRBand]:
    """Bir pik konumuna uyan korelasyon tablosu satırlarını döndürür.

    Sıralama: önce bant şekli uyumu, sonra tablodaki sıra. Tablo, aynı bölgede daha
    yaygın görülen grup önce gelecek şekilde düzenlenmiştir (ör. 1240 cm⁻¹ için C–O,
    C–N'den önce). Tipik olarak geniş olan bir bant (ör. H-bağlı O–H), çok keskin bir
    pike (FWHM < 40 cm⁻¹) aday gösterilmez.

    Args:
        wavenumber_cm1: Pik konumu (cm⁻¹).
        fwhm_cm1: Pik yarı yükseklik genişliği (cm⁻¹); verilirse genişlik uyumu dikkate alınır.
    """
    hits = [(i, b) for i, b in enumerate(CORRELATION_TABLE)
            if b.lo_cm1 <= wavenumber_cm1 <= b.hi_cm1]
    if fwhm_cm1 is not None and fwhm_cm1 < SHARP_FWHM_CM1:
        hits = [(i, b) for i, b in hits if not b.broad]
    is_broad = fwhm_cm1 is not None and fwhm_cm1 > BROAD_FWHM_CM1

    def key(item):
        i, b = item
        shape_mismatch = fwhm_cm1 is not None and (b.broad != is_broad)
        return (shape_mismatch, i)

    return [b for _, b in sorted(hits, key=key)]


def find_ir_peaks(
    wavenumber_cm1: np.ndarray,
    absorbance: np.ndarray,
    rel_prominence: float = 0.03,
    max_peaks: int = 25,
) -> pd.DataFrame:
    """IR spektrumunda (absorbans) pikleri bulur ve fonksiyonel grup adayları önerir.

    Args:
        wavenumber_cm1: Dalga sayısı (cm⁻¹), artan sırada.
        absorbance: Absorbans (pikler yukarı bakar).
        rel_prominence: Minimum belirginlik, absorbans aralığının kesri olarak
            (0.03 = en güçlü bant aralığının %3'ü). Gürültü tepeciklerini eler.
        max_peaks: En belirgin bu kadar pik döndürülür.

    Returns:
        Sütunlar: ``wavenumber_cm-1``, ``absorbance``, ``transmittance_pct``,
        ``fwhm_cm-1``, ``intensity`` (güçlü/orta/zayıf, en güçlü bandın oranına göre),
        ``region`` (fonksiyonel grup / parmak izi), ``assignment`` (en olası aday),
        ``alternatives`` (diğer adaylar). Dalga sayısına göre azalan sırada (IR geleneği).
    """
    x = np.asarray(wavenumber_cm1, float)
    a = np.asarray(absorbance, float)
    span = float(np.nanmax(a) - np.nanmin(a)) or 1.0
    idx, props = find_peaks(a, prominence=rel_prominence * span)
    cols = ["wavenumber_cm-1", "absorbance", "transmittance_pct", "fwhm_cm-1", "intensity",
            "region", "assignment", "alternatives", "assignment_en", "alternatives_en"]
    if len(idx) == 0:
        return pd.DataFrame(columns=cols)
    keep = np.argsort(props["prominences"])[::-1][:max_peaks]
    idx = np.sort(idx[keep])
    widths = peak_widths(a, idx, rel_height=0.5)[0] * float(np.mean(np.diff(x)))
    strongest = a[idx].max() - np.nanmin(a)

    rows = []
    for i, w in zip(idx, widths):
        rel = (a[i] - np.nanmin(a)) / strongest if strongest > 0 else 0
        cands = ir_band_candidates(x[i], w)
        rows.append({
            "wavenumber_cm-1": round(float(x[i])),
            "absorbance": float(a[i]),
            "transmittance_pct": float(100 * 10 ** (-a[i])),
            "fwhm_cm-1": float(w),
            "intensity": "güçlü" if rel > 0.6 else ("orta" if rel > 0.25 else "zayıf"),
            "region": "parmak izi" if x[i] < FINGERPRINT_BELOW_CM1 else "fonksiyonel grup",
            "assignment": f"{cands[0].group} ({cands[0].vibration})" if cands else "—",
            "alternatives": "; ".join(c.group for c in cands[1:3]),
            "assignment_en": (f"{GROUP_EN.get(cands[0].group, cands[0].group)} "
                              f"({VIBRATION_EN.get(cands[0].vibration, cands[0].vibration)})") if cands else "—",
            "alternatives_en": "; ".join(GROUP_EN.get(c.group, c.group) for c in cands[1:3]),
        })
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("wavenumber_cm-1", ascending=False).reset_index(drop=True)


def summarize_functional_groups(peaks: pd.DataFrame) -> list[Msg]:
    """Pik tablosundan, birden fazla bantla desteklenen grup yorumlarını çıkarır.

    Yalnızca tanısal (diagnostic) kombinasyonlara bakılır; parmak izi bölgesindeki
    tek bantlar yorum olarak verilmez.

    Args:
        peaks: :func:`find_ir_peaks` çıktısı.

    Returns:
        Okunabilir yorum cümleleri listesi.
    """
    if peaks.empty:
        return []
    x = peaks["wavenumber_cm-1"].to_numpy(float)
    w = peaks["fwhm_cm-1"].to_numpy(float)
    strong = peaks["intensity"].isin(["güçlü", "orta"]).to_numpy()
    has = lambda lo, hi, broad=None, need_strong=False: bool(np.any(
        (x >= lo) & (x <= hi)
        & ((w > BROAD_FWHM_CM1) if broad else True)
        & (strong if need_strong else True)))

    out: list[Msg] = []
    carbonyl = has(1650, 1830, need_strong=True)
    # Asit C=O alt sınırı 1650: salisilik asitte molekül içi H-bağı C=O'yu ~1655 cm⁻¹'e düşürür.
    acid = has(2500, 3300, broad=True) and has(1650, 1725, need_strong=True)
    if acid:
        out.append(Msg("ir.acid"))
        low_co = x[(x >= 1650) & (x < 1675) & strong]
        if low_co.size:
            out.append(Msg("ir.acid_hbond", wn=float(low_co.max())))
    elif has(3200, 3550, broad=True):
        out.append(Msg("ir.oh"))
    if acid:
        pass  # C=O zaten asit yorumunda
    elif has(1735, 1750, need_strong=True) and has(1000, 1300, need_strong=True):
        out.append(Msg("ir.ester"))
    elif has(1665, 1700, need_strong=True) and has(3000, 3100) and has(1450, 1610):
        out.append(Msg("ir.aryl_ketone"))
    elif carbonyl and has(2690, 2850) and has(1720, 1740):
        out.append(Msg("ir.aldehyde"))
    elif carbonyl:
        out.append(Msg("ir.carbonyl"))
    if has(3000, 3100) and has(1450, 1600):
        out.append(Msg("ir.aromatic"))
    if has(2850, 3000, broad=False) and np.any((x >= 2850) & (x <= 3000) & (w < SHARP_FWHM_CM1)):
        out.append(Msg("ir.aliphatic"))
    if has(2210, 2260, need_strong=True):
        out.append(Msg("ir.nitrile"))
    if has(3300, 3500) and not has(3200, 3550, broad=True):
        out.append(Msg("ir.nh"))
    if has(2330, 2370):
        out.append(Msg("ir.co2"))
    return out


@dataclass
class IRAnalysis:
    """IR analizinin tüm çıktıları."""

    spectrum: pd.DataFrame        # wavenumber_cm-1, transmittance_pct, absorbance (ham)
    absorbance_smoothed: np.ndarray
    y_kind: str                   # dosyadaki y türü: percent_t / fraction_t / absorbance
    peaks: pd.DataFrame
    summary: list[str]
    settings: dict


def analyze_ir(
    spectrum: pd.DataFrame,
    y_kind: str = "percent_t",
    smoothing_window: int = 9,
    rel_prominence: float = 0.03,
    max_peaks: int = 25,
) -> IRAnalysis:
    """IR spektrumunda pikleri bulur, aday atamaları ve grup özetini çıkarır.

    Args:
        spectrum: :func:`chemlab.io.read_ir_spectrum` çıktısı.
        y_kind: Dosyadaki y türü (yalnızca raporlama için).
        smoothing_window: Savitzky–Golay pencere (nokta); ≤ 3 ise smoothing yok.
        rel_prominence: Minimum pik belirginliği (absorbans aralığının kesri).
        max_peaks: En fazla pik sayısı.

    Returns:
        :class:`IRAnalysis`.
    """
    from chemlab.processing import savgol_smooth

    a = spectrum["absorbance"].to_numpy(float)
    a_s = savgol_smooth(a, window=smoothing_window, polyorder=3) if smoothing_window > 3 else a
    peaks = find_ir_peaks(spectrum["wavenumber_cm-1"], a_s, rel_prominence, max_peaks)
    return IRAnalysis(spectrum, a_s, y_kind, peaks, summarize_functional_groups(peaks), settings={
        "smoothing_window": smoothing_window, "rel_prominence": rel_prominence,
        "max_peaks": max_peaks,
    })
