"""Exp 2 (optik), Exp 6 (IR karşılaştırma) ve Exp 10 (TLC) grafikleri."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from chemlab.plotting.chromatography import SECOND_COLOR
from chemlab.plotting.uvvis import DATA_COLOR, FIT_COLOR, TEXT_COLOR, _style_axes

# Kategorik sıra: sabit (seriler döngüyle değil, sırayla renk alır).
CATEGORICAL = [DATA_COLOR, SECOND_COLOR, "#2e9e6b", "#8e5bd6", "#c2410c", "#0e7490"]


def plot_intensity_spectra(spectra: dict[str, pd.DataFrame], title: str, lang: str = "tr",
                           bands: dict[str, dict] | None = None) -> Figure:
    """Ham şiddet (sayım) spektrumları; ``bands`` verilirse λmax ve EBW sınırları işaretlenir."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for (name, df), color in zip(spectra.items(), CATEGORICAL):
        ax.plot(df["x"], df["y"], color=color, linewidth=1.2, label=name)
        if bands and name in bands:
            b = bands[name]
            ax.axvspan(b["lo_nm"], b["hi_nm"], color=color, alpha=0.08, linewidth=0)
    ax.set_xlabel("Wavelength (nm)" if lang == "en" else "Dalga boyu (nm)")
    ax.set_ylabel("Intensity (counts)" if lang == "en" else "Şiddet (sayım)")
    ax.set_title(title, loc="left", color=TEXT_COLOR)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_absorbance_spectra(wl: np.ndarray, spectra: dict[str, np.ndarray], wavelength_nm: float | None,
                            lang: str = "tr") -> Figure:
    """I/I₀'dan hesaplanan absorbans spektrumları (koyu ton = derişik); analiz λ'sı işaretli."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cmap = plt.get_cmap("Blues")
    for (name, a), shade in zip(spectra.items(), np.linspace(0.4, 1.0, max(len(spectra), 1))):
        ax.plot(wl, a, color=cmap(shade) if "UNK" not in name.upper() else "#3c4043",
                linestyle="--" if "UNK" in name.upper() else "-", linewidth=1.2, label=name)
    if wavelength_nm:
        ax.axvline(wavelength_nm, color=FIT_COLOR, linestyle=":", linewidth=0.9)
    ax.set_xlabel("Wavelength (nm)" if lang == "en" else "Dalga boyu (nm)")
    ax.set_ylabel("A = −log(I/I₀)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_ir_compare(a: tuple[str, np.ndarray, np.ndarray], b: tuple[str, np.ndarray, np.ndarray],
                    offset: float = 0.0, lang: str = "tr") -> Figure:
    """İki IR spektrumunu (%T) üst üste çizer; ``offset`` ile ikincisi yukarı kaydırılabilir."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(400, 1500, color="#f3f3f3", linewidth=0)
    for (name, x, t), color, off in ((a, DATA_COLOR, 0.0), (b, SECOND_COLOR, offset)):
        ax.plot(x, np.asarray(t) + off, color=color, linewidth=1.1, label=name)
    ax.set_xlim(4000, 400)
    ax.set_xlabel("Wavenumber (cm⁻¹)" if lang == "en" else "Dalga sayısı (cm⁻¹)")
    ax.set_ylabel("Transmittance (%T)" if lang == "en" else "Geçirgenlik (%T)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_rf(rf: pd.DataFrame, lang: str = "tr") -> Figure:
    """TLC R_f değerleri: çözücülere göre gruplanmış çubuklar (her madde sabit bir renk)."""
    compounds = list(dict.fromkeys(rf["compound"]))
    solvents = list(dict.fromkeys(rf["solvent"]))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.8 / max(len(compounds), 1)
    xs = np.arange(len(solvents))
    for i, (comp, color) in enumerate(zip(compounds, CATEGORICAL)):
        vals = [rf[(rf["compound"] == comp) & (rf["solvent"] == s)]["Rf"].mean() for s in solvents]
        bars = ax.bar(xs + (i - (len(compounds) - 1) / 2) * width, vals, width * 0.92, color=color, label=comp)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center",
                        fontsize=7.5, color=TEXT_COLOR)
    ax.set_xticks(xs)
    ax.set_xticklabels(solvents)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("R_f")
    ax.set_xlabel("Mobile phase" if lang == "en" else "Hareketli faz")
    ax.legend(frameon=False, fontsize=8, ncol=len(compounds), loc="upper center", bbox_to_anchor=(0.5, -0.15))
    _style_axes(ax)
    fig.tight_layout()
    return fig
