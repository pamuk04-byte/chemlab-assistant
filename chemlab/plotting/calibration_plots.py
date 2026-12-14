"""Genel kalibrasyon grafikleri: logaritmik (ISE) ve standart katma."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from chemlab.plotting.uvvis import DATA_COLOR, FIT_COLOR, TEXT_COLOR, _style_axes

EXCLUDED_COLOR = "#b8bcc2"


def plot_general_calibration(res, signal_label: str, lang: str = "tr", title: str | None = None) -> Figure:
    """Genel kalibrasyon grafiği (lineer veya log modeli).

    Kalibrasyona katılmayan standartlar (ör. log modelinde 0 ppm veya doğrusal aralık
    dışı) içi boş gri noktayla gösterilir. Log modelinde x ekseni logaritmiktir.

    Args:
        res: :class:`chemlab.analysis.general_calibration.GeneralCalResult`.
        signal_label: y ekseni etiketi (ör. "Potansiyel (mV)").
        lang: "tr" veya "en".
        title: Başlık (None = analit adı).
    """
    std = res.standards
    used, excl = std[std["used"]], std[~std["used"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    cu = used["concentration"].to_numpy(float)
    if res.model == "log":
        xs = np.logspace(np.log10(cu.min()) - 0.1, np.log10(cu.max()) + 0.1, 100)
        ax.plot(xs, res.slope * np.log10(xs) + res.intercept, color=FIT_COLOR, linewidth=1.2,
                label="E = E⁰ + S·log c")
        ax.set_xscale("log")
        eq = (f"S = {res.slope:.2f} mV/{'decade' if lang == 'en' else 'dekat'}"
              f"  ({res.nernst_percent:.0f}% Nernst)\nR² = {res.r_squared:.4f}")
        excl = excl[excl["concentration"] > 0]  # log eksende 0 çizilemez
    else:
        xs = np.linspace(0, cu.max() * 1.05, 100)
        ax.plot(xs, res.slope * xs + res.intercept, color=FIT_COLOR, linewidth=1.2,
                label="Linear fit" if lang == "en" else "Doğrusal fit")
        eq = (f"y = {res.slope:.4g}·c {'+' if res.intercept >= 0 else '−'} {abs(res.intercept):.4g}\n"
              f"R² = {res.r_squared:.4f}")
    ax.plot(used["concentration"], used["signal"], "o", color=DATA_COLOR, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label="Standards" if lang == "en" else "Standartlar")
    if len(excl):
        ax.plot(excl["concentration"], excl["signal"], "o", markerfacecolor="none", markeredgecolor=EXCLUDED_COLOR,
                markersize=7, label="Excluded" if lang == "en" else "Dışarıda bırakılan")
    ax.text(0.03, 0.97, eq, transform=ax.transAxes, va="top", fontsize=9, color=TEXT_COLOR)
    ax.set_xlabel(f"{'Concentration' if lang == 'en' else 'Konsantrasyon'} ({res.conc_unit})")
    ax.set_ylabel(signal_label)
    ax.set_title(title or res.analyte, loc="left", color=TEXT_COLOR)
    ax.legend(loc="lower right" if res.slope > 0 else "upper right", frameon=False, fontsize=8)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_standard_addition(sa, conc_unit: str, signal_label: str, lang: str = "tr",
                           title: str | None = None) -> Figure:
    """Standart katma grafiği: doğru x eksenine uzatılır, kesişim (−c_E) işaretlenir.

    Args:
        sa: :class:`chemlab.analysis.general_calibration.StandardAdditionResult`.
        conc_unit: Konsantrasyon birimi.
        signal_label: y ekseni etiketi.
        lang: "tr" veya "en".
        title: Başlık.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    x0 = -sa.c_in_flask
    xs = np.linspace(min(x0, 0) * 1.15, sa.added.max() * 1.05, 100)
    ax.axhline(0, color="#d0d0d0", linewidth=0.8)
    ax.axvline(0, color="#d0d0d0", linewidth=0.8)
    ax.plot(xs, sa.slope * xs + sa.intercept, color=FIT_COLOR, linewidth=1.2, linestyle="--")
    ax.plot(sa.added, sa.signal, "o", color=DATA_COLOR, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    ax.plot([x0], [0], "s", color=TEXT_COLOR, markersize=6)
    ax.annotate(f"−{sa.c_in_flask:.3g} {conc_unit}", (x0, 0), xytext=(4, 10), textcoords="offset points",
                fontsize=9, color=TEXT_COLOR)
    ax.text(0.03, 0.97, f"y = {sa.slope:.4g}·x + {sa.intercept:.4g}\nR² = {sa.r_squared:.4f}",
            transform=ax.transAxes, va="top", fontsize=9, color=TEXT_COLOR)
    ax.set_xlabel(f"{'Added concentration' if lang == 'en' else 'Eklenen konsantrasyon'} ({conc_unit})")
    ax.set_ylabel(signal_label)
    ax.set_title(title or ("Standard addition" if lang == "en" else "Standart katma"), loc="left", color=TEXT_COLOR)
    _style_axes(ax)
    fig.tight_layout()
    return fig
