"""UV-Vis grafikleri (Matplotlib). Rapor kalitesinde sade bir stil kullanılır."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # Ekran gerektirmeyen arka uç (sunucu/PDF/test için)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from chemlab.analysis.calibration import CalibrationResult
from chemlab.i18n import text
from chemlab.processing.quality import mask_to_ranges

# Tek veri serisi rengi ve yardımcı (fit doğrusu, eksen) için nötr ton.
DATA_COLOR = "#2a6fdb"
FIT_COLOR = "#5f6368"
TEXT_COLOR = "#202124"


def _style_axes(ax) -> None:
    """Eksenleri sadeleştirir: üst/sağ çerçeve yok, silik ızgara."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e0e0e0", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_COLOR)


def plot_spectrum(
    wavelength_nm: np.ndarray,
    absorbance: np.ndarray,
    lambda_max: tuple[float, float] | None = None,
    title: str | None = None,
    unreliable: np.ndarray | None = None,
    lang: str = "tr",
) -> Figure:
    """Absorbans–dalga boyu spektrumunu çizer.

    Args:
        wavelength_nm: Dalga boyu (nm).
        absorbance: Absorbans.
        lambda_max: (λmax [nm], A) verilirse pik işaretlenir ve etiketlenir.
        title: Grafik başlığı.
        unreliable: Güvenilmez noktalar için bool maske. Bu bölgeler gri gölgelenir,
            eğri orada çizilmez ve y ekseni yalnızca güvenilir veriye göre ölçeklenir.

    Returns:
        Matplotlib Figure (``fig.savefig(...)`` ile kaydedilebilir).
    """
    wl = np.asarray(wavelength_nm, float)
    a = np.asarray(absorbance, float)
    fig, ax = plt.subplots(figsize=(7, 4))
    if unreliable is not None and np.any(unreliable):
        x_span = wl.max() - wl.min()
        for lo, hi in mask_to_ranges(wl, unreliable):
            ax.axvspan(lo, hi, color="#e8e8e8", linewidth=0)
            if hi - lo > 0.04 * x_span:  # yeterince genişse bölgenin içine etiket yaz
                ax.text((lo + hi) / 2, 0.97, text("plot.unreliable", lang),
                        transform=ax.get_xaxis_transform(), ha="center", va="top",
                        rotation=90, fontsize=7.5, color="#777777")
        a = np.where(unreliable, np.nan, a)
    ax.plot(wl, a, color=DATA_COLOR, linewidth=1.5)
    finite = a[np.isfinite(a)]
    if finite.size:
        span = finite.max() - min(finite.min(), 0)
        ax.set_ylim(min(finite.min(), 0) - 0.03 * span, finite.max() + 0.15 * span)
    if lambda_max is not None:
        lm_wl, lm_a = lambda_max
        ax.plot([lm_wl], [lm_a], "o", color=DATA_COLOR, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        # Etiket pikin sağına ve biraz yukarısına konur ki eğriyle çakışmasın.
        ax.annotate(f"λmax = {lm_wl:.0f} nm\nA = {lm_a:.3f}", (lm_wl, lm_a),
                    xytext=(40, 4), textcoords="offset points",
                    va="center", color=TEXT_COLOR, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=FIT_COLOR, linewidth=0.8))
    ax.set_xlabel(text("plot.wavelength", lang))
    ax.set_ylabel(text("plot.absorbance", lang))
    ax.set_title(title or text("plot.uvvis_title", lang), loc="left", color=TEXT_COLOR)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_calibration(
    concentration_mol_L: np.ndarray,
    absorbance: np.ndarray,
    cal: CalibrationResult,
    title: str | None = None,
    lang: str = "tr",
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Figure:
    """Kalibrasyon noktalarını ve uydurulan doğruyu, denklem ve R² ile çizer.

    Args:
        concentration_mol_L: Standart konsantrasyonları (mol/L).
        absorbance: Ölçülen absorbanslar.
        cal: :func:`chemlab.analysis.linear_calibration` sonucu.
        title: Grafik başlığı.

    Returns:
        Matplotlib Figure.
    """
    c = np.asarray(concentration_mol_L, float)
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.linspace(0, c.max() * 1.05, 100)
    ax.plot(xs, cal.slope * xs + cal.intercept, color=FIT_COLOR,
            linewidth=1.2, label=text("plot.fit", lang))
    ax.plot(c, absorbance, "o", color=DATA_COLOR, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label=text("plot.standards", lang))
    eq = (f"A = {cal.slope:.4g}·c {'+' if cal.intercept >= 0 else '−'} {abs(cal.intercept):.4f}\n"
          f"R² = {cal.r_squared:.4f}")
    ax.text(0.03, 0.97, eq, transform=ax.transAxes, va="top", fontsize=9, color=TEXT_COLOR)
    ax.set_xlabel(xlabel or text("plot.concentration", lang))
    ax.set_ylabel(ylabel or text("plot.absorbance", lang))
    ax.set_title(title or text("plot.cal_title", lang), loc="left", color=TEXT_COLOR)
    ax.legend(loc="lower right", frameon=False)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_spectra_overlay(
    spectra: list,
    analysis_wavelength_nm: float | None = None,
    title: str | None = None,
    lang: str = "tr",
) -> Figure:
    """Bir analitin standart ve bilinmeyen spektrumlarını üst üste çizer.

    Standartlar tek renk tonunun açıktan koyuya skalasıyla çizilir (koyu = derişik),
    bilinmeyenler kesikli koyu gri. Güvenilmez bölgeler (tüm spektrumların birleşimi)
    gri gölgelenir, eğriler orada çizilmez.

    Args:
        spectra: :class:`chemlab.analysis.ProcessedSpectrum` listesi.
        analysis_wavelength_nm: Verilirse dikey kesikli çizgiyle işaretlenir.
        title: Grafik başlığı.

    Returns:
        Matplotlib Figure.
    """
    from chemlab.io.spectrum_set import pretty_analyte  # döngüsel içe aktarmayı önler

    fig, ax = plt.subplots(figsize=(8, 4.2))
    stds = sorted([s for s in spectra if s.record.kind == "standard"],
                  key=lambda s: s.record.concentration_mol_L)
    unks = [s for s in spectra if s.record.kind != "standard"]
    if not spectra:
        return fig
    wl = spectra[0].wavelength_nm
    bad = np.zeros(len(wl), bool)
    for s in spectra:
        if len(s.unreliable) == len(bad):
            bad |= s.unreliable
    for lo, hi in mask_to_ranges(wl, bad):
        ax.axvspan(lo, hi, color="#e8e8e8", linewidth=0)

    cmap = plt.get_cmap("Blues")
    shades = np.linspace(0.4, 1.0, max(len(stds), 1))
    from chemlab.report.formatting import fmt_sci
    for s, shade in zip(stds, shades):
        ax.plot(s.wavelength_nm, np.where(s.unreliable, np.nan, s.absorbance),
                color=cmap(shade), linewidth=1.3,
                label=f"{fmt_sci(s.record.concentration_mol_L)} mol/L")
    for s in unks:
        ax.plot(s.wavelength_nm, np.where(s.unreliable, np.nan, s.absorbance),
                color="#3c4043", linewidth=1.4, linestyle="--", label=s.record.name)
    if analysis_wavelength_nm is not None:
        ax.axvline(analysis_wavelength_nm, color=FIT_COLOR, linewidth=0.9, linestyle=":")
        ax.text(analysis_wavelength_nm, 0.98, f" {analysis_wavelength_nm:g} nm",
                transform=ax.get_xaxis_transform(), va="top", fontsize=8.5, color=TEXT_COLOR)

    vals = np.concatenate([np.where(s.unreliable, np.nan, s.absorbance) for s in spectra])
    vals = vals[np.isfinite(vals)]
    if vals.size:
        span = vals.max() - min(vals.min(), 0)
        ax.set_ylim(min(vals.min(), 0) - 0.03 * span, vals.max() + 0.1 * span)
    ax.set_xlabel(text("plot.wavelength", lang))
    ax.set_ylabel(text("plot.absorbance", lang))
    ax.set_title(title or text("plot.spectra_title", lang), loc="left", color=TEXT_COLOR)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_ir_spectrum(
    wavenumber_cm1: np.ndarray,
    transmittance_pct: np.ndarray,
    peaks=None,
    n_labels: int = 10,
    title: str | None = None,
    lang: str = "tr",
) -> Figure:
    """IR spektrumunu geleneksel biçimde çizer: x ekseni ters (4000 → 400 cm⁻¹), y = %T.

    Args:
        wavenumber_cm1: Dalga sayısı (cm⁻¹).
        transmittance_pct: Yüzde geçirgenlik.
        peaks: :func:`chemlab.analysis.find_ir_peaks` çıktısı; verilirse en güçlü
            ``n_labels`` pik konumuyla etiketlenir (hepsi değil: grafik okunaklı kalsın).
        n_labels: Etiketlenecek en fazla pik sayısı.
        title: Grafik başlığı.

    Returns:
        Matplotlib Figure.
    """
    x = np.asarray(wavenumber_cm1, float)
    t = np.asarray(transmittance_pct, float)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(400, 1500, color="#f3f3f3", linewidth=0)
    ax.text(950, 0.98, text("plot.fingerprint", lang), transform=ax.get_xaxis_transform(),
            fontsize=8, color="#777777", ha="center", va="top")
    ax.plot(x, t, color=DATA_COLOR, linewidth=1.1)
    if peaks is not None and len(peaks):
        top = peaks.nsmallest(n_labels, "transmittance_pct")
        for _, p in top.iterrows():
            ax.annotate(f"{p['wavenumber_cm-1']:.0f}", (p["wavenumber_cm-1"], p["transmittance_pct"]),
                        xytext=(0, -4), textcoords="offset points", rotation=90,
                        ha="center", va="top", fontsize=7.5, color=TEXT_COLOR)
    # Altta etiketler için yer bırak (derin bantların etiketi eksenin altına taşmasın);
    # %T ekseninde yalnızca 0–100 arası işaretler gösterilir.
    ax.set_ylim(np.nanmin(t) - 18, min(108.0, np.nanmax(t) + 10))
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xlim(max(x.max(), 4000) if x.max() > 3500 else x.max(), min(x.min(), 400) if x.min() < 600 else x.min())
    ax.set_xlabel(text("plot.wavenumber", lang))
    ax.set_ylabel(text("plot.transmittance", lang))
    ax.set_title(title or text("plot.ir_title", lang), loc="left", color=TEXT_COLOR)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_cross_calibration(points, cross, lang: str = "tr") -> Figure:
    """Her analitin her analiz dalga boyundaki kalibrasyon doğrusu (küçük çoklu grafikler).

    Satırlar analit, sütunlar dalga boyu. Köşegen dışı paneller (bir maddenin diğerinin
    λmax'ındaki eğimi) karışım analizinde bileşenlerin birbirine katkısını gösterir.

    Args:
        points: ``SpectrumSetAnalysis.cross_points``.
        cross: ``SpectrumSetAnalysis.cross``.
        lang: "tr" veya "en".
    """
    from chemlab.io.spectrum_set import pretty_analyte  # döngüsel içe aktarmayı önler

    analytes = list(dict.fromkeys(cross["analyte"]))
    wls = list(dict.fromkeys(cross["wavelength_nm"]))
    fig, axes = plt.subplots(len(analytes), len(wls), figsize=(3.6 * len(wls), 2.8 * len(analytes)),
                             squeeze=False)
    for i, an in enumerate(analytes):
        for j, wl in enumerate(wls):
            ax = axes[i][j]
            pts = points[(points["analyte"] == an) & (points["wavelength_nm"] == wl)]
            row = cross[(cross["analyte"] == an) & (cross["wavelength_nm"] == wl)].iloc[0]
            xs = np.linspace(0, pts["concentration_mol_L"].max() * 1.05, 50)
            ax.plot(xs, row["slope"] * xs + row["intercept"], color=FIT_COLOR, linewidth=1)
            ax.plot(pts["concentration_mol_L"], pts["absorbance"], "o", color=DATA_COLOR, markersize=5,
                    markeredgecolor="white", markeredgewidth=1)
            ax.set_title(f"{pretty_analyte(an)} @ {wl:g} nm", loc="left", fontsize=9, color=TEXT_COLOR)
            ax.text(0.03, 0.95, f"ε = {row['epsilon']:.4g}\nR² = {row['r_squared']:.4f}",
                    transform=ax.transAxes, va="top", fontsize=7.5, color=TEXT_COLOR)
            ax.tick_params(labelsize=7)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
            if i == len(analytes) - 1:
                ax.set_xlabel(text("plot.concentration", lang), fontsize=8)
            if j == 0:
                ax.set_ylabel(text("plot.absorbance", lang), fontsize=8)
            _style_axes(ax)
    fig.tight_layout()
    return fig
