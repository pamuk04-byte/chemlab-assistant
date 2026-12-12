"""IR analizinden PDF lab raporu."""
from __future__ import annotations

import io
from datetime import date

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from chemlab.analysis.ir import FINGERPRINT_BELOW_CM1, IRAnalysis
from chemlab.plotting import plot_ir_spectrum
from chemlab.processing.ir import absorbance_to_transmittance
from chemlab.report.pdf import (
    HEADER_BG, ReportInfo, _fig_image, _footer, _register_fonts, _styles, _table,
)

_Y_KIND_TEXT = {"percent_t": "%T", "fraction_t": "T (0–1)", "absorbance": "absorbans"}


def build_ir_report(analysis: IRAnalysis, info: ReportInfo | None = None) -> bytes:
    """IR analiz sonucundan PDF lab raporu üretir.

    Bölümler: deney bilgileri, yöntem, spektrum, pik tablosu ve aday atamalar,
    fonksiyonel grup yorumu.

    Args:
        analysis: :func:`chemlab.analysis.analyze_ir` sonucu.
        info: Başlık bilgileri.

    Returns:
        PDF baytları.
    """
    _register_fonts()
    info = info or ReportInfo(title="IR Spektroskopisi Analiz Raporu")
    st = _styles()
    s = analysis.settings
    story: list = [Paragraph(info.title, st["title"])]

    meta = [("Deney", info.experiment), ("Numune", info.analyte), ("Hazırlayan", info.author),
            ("Cihaz", info.instrument),
            ("Tarih", info.report_date or date.today().strftime("%d.%m.%Y"))]
    meta = [[k, v] for k, v in meta if v]
    if meta:
        t = _table(meta, [3.5, 13.5], st, header=False)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), HEADER_BG)]))
        story += [t, Spacer(1, 6)]

    story.append(Paragraph("1. Yöntem", st["h2"]))
    method = [
        f"Spektrum dosyasındaki y değerleri {_Y_KIND_TEXT.get(analysis.y_kind, analysis.y_kind)} "
        "olarak okunmuş; pik bulma absorbans üzerinde yapılmıştır: "
        "<b>A = 2 − log<sub>10</sub>(%T)</b>.",
        f"Savitzky–Golay smoothing ({s['smoothing_window']} nokta, 3. derece). Pik eşiği: "
        f"belirginlik ≥ absorbans aralığının %{100 * s['rel_prominence']:.0f}'i.",
        "Aday atamalar standart IR korelasyon tablolarından (Pavia; Silverstein) yapılmıştır. "
        f"{FINGERPRINT_BELOW_CM1:.0f} cm⁻¹ altı parmak izi bölgesidir; buradaki atamalar "
        "tek başına tanımlama için kullanılmamalıdır. Şiddet sınıfı, en güçlü banda göredir "
        "(güçlü &gt; %60, orta %25–60, zayıf &lt; %25).",
    ]
    story += [Paragraph(m, st["body"]) for m in method]

    df = analysis.spectrum
    fig = plot_ir_spectrum(df["wavenumber_cm-1"], absorbance_to_transmittance(analysis.absorbance_smoothed),
                           analysis.peaks, title=f"{info.analyte} IR spektrumu".strip())
    story.append(KeepTogether([
        Paragraph("2. Spektrum", st["h2"]),
        _fig_image(fig, 17),
        Paragraph("Şekil 1. IR spektrumu (smoothing uygulanmış). Gri alan: parmak izi bölgesi; "
                  "en güçlü bantlar dalga sayısıyla etiketlenmiştir.", st["small"]),
    ]))

    story.append(Paragraph("3. Pikler ve aday atamalar", st["h2"]))
    rows = [["ν̃ (cm⁻¹)", "%T", "Şiddet", "FWHM (cm⁻¹)", "Olası atama", "Diğer adaylar"]]
    for _, p in analysis.peaks.iterrows():
        rows.append([f"{p['wavenumber_cm-1']:.0f}", f"{p['transmittance_pct']:.1f}", p["intensity"],
                     f"{p['fwhm_cm-1']:.0f}",
                     p["assignment"] + (" <i>(parmak izi)</i>" if p["region"] == "parmak izi" else ""),
                     p["alternatives"] or "—"])
    story.append(Paragraph("Tablo 1. Tespit edilen pikler (yüksek dalga sayısından düşüğe).", st["small"]))
    story.append(_table(rows, [1.8, 1.4, 1.6, 1.9, 6.0, 4.3], st))

    story.append(Paragraph("4. Fonksiyonel grup yorumu", st["h2"]))
    if analysis.summary:
        story += [Paragraph(f"• {x}", st["body"]) for x in analysis.summary]
    else:
        story.append(Paragraph("Tanısal bant kombinasyonu bulunamadı.", st["body"]))
    story.append(Paragraph("Bu yorumlar otomatik önerilerdir; kesin yapı tayini için diğer "
                           "verilerle (erime noktası, NMR, MS, referans spektrum) "
                           "desteklenmelidir.", st["small"]))
    if info.notes:
        story.append(Paragraph("5. Notlar", st["h2"]))
        story.append(Paragraph(info.notes.replace("\n", "<br/>"), st["body"]))

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=2 * cm, title=info.title, author=info.author
                      ).build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
