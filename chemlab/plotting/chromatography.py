"""Kromatografi grafikleri."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from chemlab.analysis.chromatography import BASELINE_RS, simulate_chromatogram
from chemlab.i18n import text
from chemlab.plotting.uvvis import DATA_COLOR, FIT_COLOR, TEXT_COLOR, _style_axes

SECOND_COLOR = "#d9730d"  # ikinci bileşen (mavi ile renk körlüğünde ayırt edilebilir turuncu)


def plot_simulated_pair(row: pd.Series, names: tuple[str, str] = ("1", "2"), ax=None,
                        lang: str = "tr") -> Figure:
    """Bir koşuldaki iki pikin Gauss simülasyonunu (ayrı + toplam) çizer.

    Args:
        row: ``tR1``, ``wh1``, ``tR2``, ``wh2``, ``Rs``, ``temperature_C``, ``flow_mL_min``.
        names: Bileşen adları.
        ax: Var olan eksen (küçük çoklu grafikler için); None ise yeni figür.
    """
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 3))
    pad = 4 * max(row["wh1"], row["wh2"])
    t = np.linspace(row["tR1"] - pad, row["tR2"] + pad, 600)
    # Yükseklik verilmişse gerçek oranla, yoksa eşit yükseklikle çiz.
    h1, h2 = (row["h1"], row["h2"]) if "h1" in row and pd.notna(row.get("h1")) else (1.0, 1.0)
    p1 = simulate_chromatogram([(names[0], row["tR1"], row["wh1"])], t, [h1])
    p2 = simulate_chromatogram([(names[1], row["tR2"], row["wh2"])], t, [h2])
    # Toplam (dedektörün göreceği) sinyal arkada açık gri; bileşenler üstte renkli.
    ax.plot(t, p1 + p2, color="#b8bcc2", linewidth=3, label=text("plot.total_signal", lang))
    ax.plot(t, p1, color=DATA_COLOR, linewidth=1.2, label=names[0])
    ax.plot(t, p2, color=SECOND_COLOR, linewidth=1.2, label=names[1])
    ok = row["Rs"] >= BASELINE_RS
    ax.set_title(f"{row['temperature_C']:g} °C, {row['flow_mL_min']:g} mL/min: "
                 f"Rs = {row['Rs']:.2f} {'✓' if ok else ''}", loc="left", fontsize=9,
                 color=TEXT_COLOR)
    ax.set_yticks([])
    ax.set_xlabel("t (min)", fontsize=8)
    ax.tick_params(labelsize=7)
    _style_axes(ax)
    ax.spines["left"].set_visible(False)
    return fig or ax.figure


def plot_conditions_grid(df: pd.DataFrame, names: tuple[str, str], lang: str = "tr") -> Figure:
    """Her koşul için simüle kromatogram: küçük çoklu grafikler (aynı ölçek değil, her biri
    kendi t aralığında; karşılaştırma Rs ve örtüşme şekli üzerinden)."""
    n = len(df)
    cols = 3 if n > 4 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.5 * rows), squeeze=False)
    for ax, (_, r) in zip(axes.flat, df.iterrows()):
        plot_simulated_pair(r, names, ax=ax, lang=lang)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def plot_resolution_trends(df: pd.DataFrame, lang: str = "tr") -> Figure:
    """Rs'nin sıcaklık (sabit akış) ve akış hızı (sabit sıcaklık) ile değişimi.

    Tek eksende iki farklı ölçek kullanılmaz; iki ayrı panel çizilir. Rs = 1.5 çizgisi
    taban çizgisine kadar ayrılma sınırıdır.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    flow_mode = df["flow_mL_min"].mode().iloc[0]
    temp_mode = df["temperature_C"].mode().iloc[0]
    by_t = df[df["flow_mL_min"] == flow_mode].sort_values("temperature_C")
    by_f = df[df["temperature_C"] == temp_mode].sort_values("flow_mL_min")
    for ax, sub, x, xlabel, title in [
        (a1, by_t, "temperature_C", text("plot.col_temp", lang), text("plot.at_flow", lang, F=flow_mode)),
        (a2, by_f, "flow_mL_min", text("plot.flow_rate", lang), text("plot.at_temp", lang, T=temp_mode)),
    ]:
        ax.axhline(BASELINE_RS, color=FIT_COLOR, linewidth=0.9, linestyle=":")
        ax.plot(sub[x], sub["Rs"], "-o", color=DATA_COLOR, linewidth=1.5, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
        for xv, rs in zip(sub[x], sub["Rs"]):
            ax.annotate(f"{rs:.2f}", (xv, rs), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT_COLOR)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT_COLOR)
        ax.set_xticks(sub[x])
        _style_axes(ax)
    # Sınır çizgisinin etiketi grafik alanının dışında (veri etiketleriyle çakışmasın).
    a2.text(1.02, BASELINE_RS, text("plot.rs_line", lang), transform=a2.get_yaxis_transform(),
            va="center", ha="left", fontsize=7.5, color=FIT_COLOR)
    a1.set_ylabel(text("plot.resolution", lang))
    a1.set_ylim(0, max(df["Rs"].max() * 1.2, BASELINE_RS * 1.3))
    fig.tight_layout()
    return fig


def plot_bp_vs_retention(ident: pd.DataFrame, lang: str = "tr") -> Figure:
    """Kaynama noktası – alıkonma süresi ilişkisi (apolar kolonda elüsyon sırası ≈ kn sırası).

    Args:
        ident: ``name``, ``bp_C``, ``tR`` sütunları.
    """
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ident["bp_C"], ident["tR"], "o", color=DATA_COLOR, markersize=8,
            markeredgecolor="white", markeredgewidth=1.5)
    for _, r in ident.iterrows():
        ax.annotate(r["name"], (r["bp_C"], r["tR"]), xytext=(6, -3), textcoords="offset points",
                    fontsize=8.5, color=TEXT_COLOR)
    ax.set_xlabel(text("plot.bp", lang))
    ax.set_ylabel(text("plot.tr", lang))
    ax.set_title(text("plot.bp_title", lang), loc="left", color=TEXT_COLOR)
    ax.set_xlim(ident["bp_C"].min() - 10, ident["bp_C"].max() + 30)
    _style_axes(ax)
    fig.tight_layout()
    return fig
