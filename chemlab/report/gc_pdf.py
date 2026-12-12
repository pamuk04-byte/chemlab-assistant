"""Kromatografi (GC/HPLC) sonuçlarından PDF lab raporu."""
from __future__ import annotations

import io
from datetime import date

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from chemlab.analysis.chromatography import BASELINE_RS
from chemlab.plotting import plot_bp_vs_retention, plot_conditions_grid, plot_resolution_trends
from chemlab.report.pdf import (
    HEADER_BG, ReportInfo, _fig_image, _footer, _register_fonts, _styles, _table,
)


def build_gc_report(
    conditions: pd.DataFrame,
    interpretation: list[str],
    names: tuple[str, str],
    retention: pd.DataFrame | None = None,
    fixed_conditions: dict[str, str] | None = None,
    info: ReportInfo | None = None,
) -> bytes:
    """Kromatografik ayırma deneyinin PDF raporunu üretir.

    Args:
        conditions: :func:`chemlab.analysis.analyze_conditions` çıktısı.
        interpretation: :func:`chemlab.analysis.interpret_conditions` çıktısı.
        names: Ayrılan iki bileşenin adı (erken, geç).
        retention: Tanımlama tablosu (``name``, ``tR``, isteğe bağlı ``bp_C``).
        fixed_conditions: Sabit deney koşulları, ör. {"Enjektör": "250 °C"}.
        info: Başlık bilgileri.

    Returns:
        PDF baytları.
    """
    _register_fonts()
    info = info or ReportInfo(title="Gaz Kromatografisi Analiz Raporu")
    st = _styles()
    story: list = [Paragraph(info.title, st["title"])]
    meta = [("Deney", info.experiment), ("Numune", info.analyte), ("Hazırlayan", info.author),
            ("Cihaz", info.instrument)] + list((fixed_conditions or {}).items()) + [
            ("Tarih", info.report_date or date.today().strftime("%d.%m.%Y"))]
    meta = [[k, v] for k, v in meta if v]
    t = _table(meta, [3.5, 13.5], st, header=False)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), HEADER_BG)]))
    story += [t, Spacer(1, 6)]

    story.append(Paragraph("1. Yöntem", st["h2"]))
    for m in [
        "Çözünürlük, yarı yükseklik genişlikleriyle hesaplanmıştır: "
        "<b>Rs = 1.18·(t<sub>R2</sub> − t<sub>R1</sub>) / (w<sub>½,1</sub> + w<sub>½,2</sub>)</b> "
        "(Gauss pik varsayımı; taban genişliğiyle eşdeğeri Rs = 2·Δt<sub>R</sub> / (w<sub>1</sub> + w<sub>2</sub>)).",
        "Teorik tabaka sayısı: <b>N = 5.54·(t<sub>R</sub> / w<sub>½</sub>)²</b>.",
        *(["Ölü süre (t<sub>M</sub>) ölçülmediğinden, seçiciliğin göstergesi olarak aynı "
           "kromatogramdaki çözücü pikine göre bağıl alıkonma kullanılmıştır: "
           "<b>r = (t<sub>R2</sub> − t<sub>ref</sub>) / (t<sub>R1</sub> − t<sub>ref</sub>)</b>. Çözücü "
           "tamamen tutunmasız olmadığından r, α'ya eşit değildir; ancak koşulları karşılaştırmak "
           "için uygundur ve akıştan bağımsız sabit gecikmeleri yok eder."]
          if "r_ref" in conditions else []),
        f"Rs ≥ {BASELINE_RS} taban çizgisine kadar ayrılma kabul edilmiştir. Tüm süreler dakikadır (min).",
        "Simüle kromatogramlar ölçülen t<sub>R</sub>, w<sub>½</sub> ve (varsa) pik yüksekliklerinden "
        "Gauss piklerle çizilmiştir; yalnızca örtüşmeyi göstermek içindir.",
        *(["Pik alanları, entegrasyon yerine Gauss yaklaşımıyla tahmin edilmiştir: "
           "<b>A ≈ 1.0645·h·w<sub>½</sub></b> (h: pik yüksekliği). Yükseklikler kromatogram "
           "ekranından okunduğu için alan oranı yaklaşık bir değerdir."]
          if "area_ratio" in conditions else []),
    ]:
        story.append(Paragraph(m, st["body"]))

    sec, fig_no, tab_no = 2, 1, 1
    if retention is not None and len(retention):
        story.append(Paragraph(f"{sec}. Tanımlama (saf maddelerin alıkonma süreleri)", st["h2"]))
        has_bp = "bp_C" in retention and retention["bp_C"].notna().all()
        rows = [["Madde"] + (["Kaynama noktası (°C)"] if has_bp else []) + ["t_R (min)"]]
        for _, r in retention.sort_values("tR").iterrows():
            rows.append([r["name"]] + ([f"{r['bp_C']:g}"] if has_bp else []) + [f"{r['tR']:.3f}"])
        story.append(KeepTogether([Paragraph(f"Tablo {tab_no}. Alıkonma süreleri.", st["small"]),
                                   _table(rows, [5, 4, 4] if has_bp else [6, 4], st)]))
        tab_no += 1
        if has_bp:
            story.append(KeepTogether([
                _fig_image(plot_bp_vs_retention(retention), 11),
                Paragraph(f"Şekil {fig_no}. Kaynama noktası ile alıkonma süresi.", st["small"])]))
            fig_no += 1
        sec += 1

    has_rep = "Rs_reported" in conditions and conditions["Rs_reported"].notna().any()
    has_r = "r_ref" in conditions
    rows = [["T (°C)", "Akış (mL/min)", f"t_R / w½ {names[0]}", f"t_R / w½ {names[1]}", "Rs"]
            + (["Rs (elle)"] if has_rep else []) + (["r (ref.)"] if has_r else []) + ["N₁", "N₂"]]
    for _, r in conditions.iterrows():
        rows.append([f"{r['temperature_C']:g}", f"{r['flow_mL_min']:g}",
                     f"{r['tR1']:.3f} / {r['wh1']:.3f}", f"{r['tR2']:.3f} / {r['wh2']:.3f}",
                     f"<b>{r['Rs']:.3f}</b>" if r["Rs"] >= BASELINE_RS else f"{r['Rs']:.3f}"]
                    + ([f"{r['Rs_reported']:.3f}"] if has_rep else [])
                    + ([f"{r['r_ref']:.3f}"] if has_r else [])
                    + [f"{r['N1']:,.0f}".replace(",", " "), f"{r['N2']:,.0f}".replace(",", " ")])
    widths = ([1.3, 1.7, 2.8, 2.8, 1.4] + ([1.5] if has_rep else []) + ([1.4] if has_r else [])
              + [1.9, 1.9])
    story.append(KeepTogether([
        Paragraph(f"{sec}. {names[0]} / {names[1]} ayırma koşulları", st["h2"]),
        Paragraph(f"Tablo {tab_no}. Ayırma sonuçları (kalın: Rs ≥ {BASELINE_RS}).", st["small"]),
        _table(rows, widths, st)]))
    tab_no += 1
    story.append(KeepTogether([
        _fig_image(plot_resolution_trends(conditions), 16),
        Paragraph(f"Şekil {fig_no}. Rs'nin kolon sıcaklığı ve akış hızıyla değişimi.", st["small"])]))
    fig_no += 1
    story.append(KeepTogether([
        _fig_image(plot_conditions_grid(conditions, names), 17),
        Paragraph(f"Şekil {fig_no}. Her koşul için simüle kromatogram (t_R ve w½'den).", st["small"])]))
    sec += 1

    story.append(Paragraph(f"{sec}. Sonuç ve yorum", st["h2"]))
    story += [Paragraph(f"• {x}", st["body"]) for x in interpretation]
    if info.notes:
        story.append(Paragraph(f"{sec + 1}. Notlar", st["h2"]))
        story.append(Paragraph(info.notes.replace("\n", "<br/>"), st["body"]))

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=2 * cm, title=info.title, author=info.author
                      ).build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
