"""data/examples/ altına sentetik (ama gerçekçi) UV-Vis örnek verileri üretir.

Model sistem: sulu KMnO₄. Görünür bölgede ~525 nm'de ana bant, ~546 ve ~506 nm'de omuzlar.
ε(525 nm) ≈ 2.4 × 10³ L·mol⁻¹·cm⁻¹ (literatür değeri ~2.2–2.5 × 10³), b = 1 cm.
Gerçek veri gibi görünsün diye küçük sabit zemin ve rastgele gürültü eklenir.

Çalıştırma:  python scripts/make_example_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "examples"
EPSILON = 2400.0        # L·mol⁻¹·cm⁻¹ (525 nm'de)
PATH_CM = 1.0           # cm
BASELINE = 0.012        # sabit zemin (absorbans)
rng = np.random.default_rng(42)


def band_shape(wl: np.ndarray) -> np.ndarray:
    """Normalize bant şekli (525 nm'de 1). İki Gauss toplamı: ana bant + omuz."""
    g = lambda mu, sd, h: h * np.exp(-0.5 * ((wl - mu) / sd) ** 2)
    shape = g(525, 18, 1.0) + g(546, 8, 0.30) + g(506, 8, 0.20)
    return shape / shape[np.argmin(np.abs(wl - 525))]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wl = np.arange(400.0, 701.0, 1.0)  # nm, 1 nm adım

    # 1) Tek bir spektrum, c = 2.0e-4 mol/L
    c = 2.0e-4
    a = EPSILON * PATH_CM * c * band_shape(wl) + BASELINE + rng.normal(0, 0.003, wl.size)
    pd.DataFrame({"Wavelength (nm)": wl, "Absorbance": a.round(4)}).to_csv(
        OUT / "kmno4_spectrum.csv", index=False)

    # 2) Kalibrasyon standartları, 525 nm'de ölçülmüş, her biri 3 tekrar
    rows = []
    for c in [2e-5, 5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4]:
        for _ in range(3):
            rows.append({"Concentration (mol/L)": c,
                         "Absorbance": round(EPSILON * PATH_CM * c + rng.normal(0, 0.004), 4)})
    pd.DataFrame(rows).to_csv(OUT / "kmno4_calibration.csv", index=False)

    # 3) Numuneler, her biri 3 tekrar. Gerçek konsantrasyonlar (mol/L):
    #    A = 1.23e-4 (aralık içinde), B = 6.0e-6 (LOD–LOQ arası), C = 4.0e-4 (en yüksek
    #    standart 3e-4'ün üstünde → seyreltilmeli).
    rows = []
    for name, c in [("Numune A", 1.23e-4), ("Numune B", 6.0e-6), ("Numune C", 4.0e-4)]:
        for _ in range(3):
            rows.append({"Numune": name,
                         "Absorbance": round(EPSILON * PATH_CM * c + rng.normal(0, 0.002), 4)})
    pd.DataFrame(rows).to_csv(OUT / "kmno4_samples.csv", index=False)
    # 4) Kör (yalnızca çözücü, ör. distile su), 10 tekrar, 525 nm. Kör ile sıfırlanmış
    #    cihazda ortalama ~0, saçılım yalnızca cihaz gürültüsü.
    pd.DataFrame({"Replicate": range(1, 11),
                  "Absorbance": rng.normal(0, 0.002, 10).round(4)}).to_csv(
        OUT / "kmno4_blank.csv", index=False)
    make_spectrum_set(OUT / "spectrum_set")
    make_ir_examples(OUT)
    make_salicylic_and_fiber_optic(OUT)
    print(f"Örnek veriler yazıldı: {OUT}")


# ---------------------------------------------------------------------------
# Spektrum seti: her çözelti ayrı dosya, Shimadzu UVProbe metin formatında
# (ilk satır başlık, "Wavelength nm.","Abs.", 701–800 nm boş). Model sistem:
#   KMnO₄  : 525 nm bandı (ε ≈ 2400) + ~311 nm UV bandı (ε ≈ 1200, yaklaşık)
#   NiCl₂  : [Ni(H₂O)₆]²⁺ — 394 nm (ε ≈ 5.1) ve 656/720 nm (ε ≈ 2) bantları,
#            200 nm'ye doğru dik yükselen UV kuyruğu (yaklaşık model)
# KMnO₄ standartlarında 200–245 nm'de detektör gürültüsü (0–5 arası zıplama) taklit edilir.
# ---------------------------------------------------------------------------
NI_EPS = 5.1  # L·mol⁻¹·cm⁻¹, 394 nm


def kmno4_spectrum(wl: np.ndarray, c: float) -> np.ndarray:
    """Sentetik KMnO₄ spektrumu (A), c mol/L, b = 1 cm."""
    uv = 0.5 * np.exp(-0.5 * ((wl - 311) / 22) ** 2)
    return EPSILON * PATH_CM * c * (band_shape(wl) + uv)


def nicl2_spectrum(wl: np.ndarray, c: float) -> np.ndarray:
    """Sentetik NiCl₂ spektrumu (A), c mol/L, b = 1 cm."""
    g = lambda mu, sd, h: h * np.exp(-0.5 * ((wl - mu) / sd) ** 2)
    shape = g(394, 20, 1.0) + g(656, 30, 0.38) + g(725, 30, 0.42) + 6.0 * np.exp(-(wl - 200) / 8)
    return NI_EPS * PATH_CM * c * shape


def _write_shimadzu(path: Path, wl: np.ndarray, a: np.ndarray) -> None:
    lines = [f'"RawData - {path.stem}.spc"', '"Wavelength nm.","Abs."']
    lines += [f"{w:.1f},{v:.5f}" for w, v in zip(wl, a)]
    lines += [f"{w:.1f}, " for w in np.arange(701.0, 801.0)]
    path.write_text("\r\n".join(lines) + "\r\n")


def make_spectrum_set(folder: Path) -> None:
    """data/examples/spectrum_set/ altına sentetik standart, bilinmeyen ve karışım dosyaları yazar."""
    folder.mkdir(parents=True, exist_ok=True)
    wl = np.arange(200.0, 701.0)
    noise = lambda: rng.normal(0, 0.002, wl.size)

    def with_uv_noise(a):
        a = a.copy()
        a[wl <= 245] = rng.choice([0.0, 5.0], (wl <= 245).sum()) * rng.uniform(0.2, 1, (wl <= 245).sum())
        return a

    for c, tag in [(1e-5, "1E-5"), (2e-5, "2E-5"), (5e-5, "5E-5"), (1e-4, "1E-4"), (2e-4, "2E-4")]:
        _write_shimadzu(folder / f"{tag}KMNO4.txt", wl, with_uv_noise(kmno4_spectrum(wl, c) + noise()))
    for c, tag in [(0.05, "5E-2"), (0.1, "1E-1"), (0.2, "2E-1"), (0.3, "3E-1")]:
        _write_shimadzu(folder / f"{tag}NICL2.txt", wl, np.minimum(nicl2_spectrum(wl, c) + noise(), 5.0))
    # Bilinmeyenler — gerçek değerler: KMnO₄ 8.0e-5, NiCl₂ 0.15 mol/L;
    # karışım: KMnO₄ 6.0e-5 + NiCl₂ 0.12 mol/L
    _write_shimadzu(folder / "KMNO4UNK.txt", wl, with_uv_noise(kmno4_spectrum(wl, 8.0e-5) + noise()))
    _write_shimadzu(folder / "NICL2UNK.txt", wl, np.minimum(nicl2_spectrum(wl, 0.15) + noise(), 5.0))
    mix = kmno4_spectrum(wl, 6.0e-5) + nicl2_spectrum(wl, 0.12) + noise()
    _write_shimadzu(folder / "MIXTUREUNK.txt", wl, np.minimum(mix, 5.0))


# ---------------------------------------------------------------------------
# IR örnekleri (sentetik; bant konumları literatüre yakın, şiddetler yaklaşık).
# Bantlar absorbans uzayında Lorentz eğrisi olarak toplanır, sonra %T'ye çevrilir.
#   Etil asetat: 2984/2940 C–H, 1742 C=O (ester), 1447/1373 CH bükülme,
#                1240 ve 1047 C–O, 938, 848.
#   Benzoik asit: 2500–3300 çok geniş O–H (dimer), 3070 aromatik C–H, 1685 C=O
#                (konjuge asit), 1602/1584/1454 halka, 1292 C–O, 935 O–H oop, 708 ar. C–H.
# ---------------------------------------------------------------------------
def _lorentz(x: np.ndarray, x0: float, fwhm: float, a: float) -> np.ndarray:
    return a / (1 + ((x - x0) / (fwhm / 2)) ** 2)


def make_ir_examples(folder: Path) -> None:
    """data/examples/ altına iki IR örneği yazar (biri %T, biri T kesri formatında)."""
    x = np.arange(4000.0, 399.0, -2.0)  # cm⁻¹, cihazlar gibi azalan sırada
    ethyl = [(2984, 25, 0.35), (2940, 25, 0.2), (1742, 22, 1.6), (1447, 20, 0.3),
             (1373, 18, 0.55), (1240, 35, 1.5), (1047, 25, 0.8), (938, 15, 0.25), (848, 15, 0.2)]
    benzoic = [(2950, 450, 0.45), (3070, 30, 0.15), (1685, 30, 1.4), (1602, 14, 0.4),
               (1584, 12, 0.3), (1454, 16, 0.5), (1292, 30, 0.9), (935, 45, 0.45), (708, 14, 0.9)]
    for name, bands, fmt in [("ir_ethyl_acetate.csv", ethyl, "pct"),
                             ("ir_benzoic_acid.csv", benzoic, "frac")]:
        a = 0.03 + sum(_lorentz(x, *b) for b in bands) + rng.normal(0, 0.004, x.size)
        t = 100 * 10 ** (-a)
        if fmt == "pct":
            pd.DataFrame({"Wavenumber (cm-1)": x, "%T": t.round(3)}).to_csv(folder / name, index=False)
        else:
            pd.DataFrame({"cm-1": x, "Transmittance": (t / 100).round(5)}).to_csv(folder / name, index=False)


# ---------------------------------------------------------------------------
# CHEM 335 Exp 6 ve Exp 2 için ek örnekler (ayrı RNG: mevcut örnek dosyalar değişmesin).
#   Salisilik asit IR: H-bağlı fenol O–H ~3230, asit O–H 2500–3300, C=O ~1655 (molekül içi
#   H-bağı), halka 1610/1483, C–O 1295/1210, 760 (orto-disübstitüe).
#   Fiber optik (Ocean Optics benzeri metin): halojen lamba (sürekli), yeşil ve kırmızı filtre,
#   kör (su) ve KMnO₄ standartları (I = I₀·10^(−εbc)); KMnO₄ ε(525) ≈ 2400, b = 1 cm.
# ---------------------------------------------------------------------------
def _ooi(path: Path, wl: np.ndarray, counts: np.ndarray) -> None:
    head = ["OOIBase32 Version 2.0.6.5 Data File", "++++++++++++++++++++++++++++++++++++",
            "Integration Time (usec): 100000", "Spectrometers: USB2000", ">>>>>Begin Processed Spectral Data<<<<<"]
    body = [f"{w:.2f}\t{c:.2f}" for w, c in zip(wl, counts)]
    path.write_text("\n".join(head + body + [">>>>>End Processed Spectral Data<<<<<"]) + "\n")


def make_salicylic_and_fiber_optic(folder: Path) -> None:
    r = np.random.default_rng(2026)
    x = np.arange(4000.0, 399.0, -2.0)
    sal = [(3230, 140, 0.5), (2900, 420, 0.35), (1655, 22, 1.5), (1610, 14, 0.55), (1483, 14, 0.45),
           (1445, 14, 0.4), (1295, 25, 0.8), (1210, 22, 0.75), (1155, 14, 0.3), (890, 20, 0.3), (760, 15, 0.85)]
    a = 0.03 + sum(_lorentz(x, *b) for b in sal) + r.normal(0, 0.004, x.size)
    pd.DataFrame({"Wavenumber (cm-1)": x, "%T": (100 * 10 ** (-a)).round(3)}).to_csv(
        folder / "ir_salicylic_acid.csv", index=False)

    fo = folder / "fiber_optic"
    fo.mkdir(exist_ok=True)
    wl = np.arange(350.0, 850.0, 0.5)
    lamp = 3400 * np.exp(-0.5 * ((wl - 640) / 130) ** 2) + 60          # halojen sürekli spektrum
    noise = lambda: r.normal(0, 12, wl.size)                             # noqa: E731
    _ooi(fo / "lamp.txt", wl, lamp + noise())
    green = 0.85 * np.exp(-0.5 * ((wl - 530) / 18) ** 2)                 # FWHM ≈ 42 nm
    red = 0.80 / (1 + np.exp(-(wl - 610) / 6))                           # kesme (long-pass) filtre
    _ooi(fo / "filter_green.txt", wl, lamp * green + 60 + noise())
    _ooi(fo / "filter_red.txt", wl, lamp * red + 60 + noise())
    water = lamp * 0.96
    _ooi(fo / "blank.txt", wl, water + noise())
    shape = band_shape(wl) + 0.5 * np.exp(-0.5 * ((wl - 311) / 22) ** 2)
    for c, tag in [(2e-5, "2E-5"), (4e-5, "4E-5"), (6e-5, "6E-5"), (8e-5, "8E-5"), (1e-4, "1E-4")]:
        _ooi(fo / f"{tag}KMNO4.txt", wl, water * 10 ** (-EPSILON * c * shape) + noise())
    _ooi(fo / "KMNO4UNK.txt", wl, water * 10 ** (-EPSILON * 5.3e-5 * shape) + noise())


if __name__ == "__main__":
    main()
