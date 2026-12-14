"""IR analizinden PDF lab raporu (TR/EN)."""
from __future__ import annotations

from reportlab.platypus import KeepTogether, Paragraph

from chemlab.analysis.ir import FINGERPRINT_BELOW_CM1, IRAnalysis
from chemlab.i18n import localize, text, tr_en
from chemlab.plotting import plot_ir_spectrum
from chemlab.processing.ir import absorbance_to_transmittance
from chemlab.report.pdf import (
    ReportInfo, _fig_image, _register_fonts, _styles, _table, build_pdf, discussion_story,
    header_story,
)

_Y_KIND_TEXT = {"percent_t": ("%T", "%T"), "fraction_t": ("T (0–1)", "T (0–1)"),
                "absorbance": ("absorbans", "absorbance")}


def build_ir_report(analysis: IRAnalysis, info: ReportInfo | None = None) -> bytes:
    """IR analiz sonucundan PDF lab raporu üretir.

    Bölümler: (Purpose), yöntem, spektrum, pik tablosu ve aday atamalar, fonksiyonel grup
    yorumu, (Discussion).

    Args:
        analysis: :func:`chemlab.analysis.analyze_ir` sonucu.
        info: Başlık bilgileri; ``info.language`` rapor dilini belirler.

    Returns:
        PDF baytları.
    """
    _register_fonts()
    info = info or ReportInfo()
    lang = info.language
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    st = _styles()
    s = analysis.settings
    story = header_story(info, st, ("IR Spektroskopisi Analiz Raporu", "IR Spectroscopy Analysis Report"))

    story.append(Paragraph(T("1. Yöntem", "1. Method"), st["h2"]))
    ykind = T(*_Y_KIND_TEXT.get(analysis.y_kind, (analysis.y_kind, analysis.y_kind)))
    method = [
        T(f"Spektrum dosyasındaki y değerleri {ykind} olarak okunmuş; pik bulma absorbans üzerinde "
          "yapılmıştır: <b>A = 2 − log<sub>10</sub>(%T)</b>.",
          f"The y values in the spectrum file were read as {ykind}; peak picking was performed on "
          "absorbance: <b>A = 2 − log<sub>10</sub>(%T)</b>."),
        T(f"Savitzky–Golay smoothing ({s['smoothing_window']} nokta, 3. derece). Pik eşiği: belirginlik ≥ "
          f"absorbans aralığının %{100 * s['rel_prominence']:.0f}'i.",
          f"Savitzky–Golay smoothing ({s['smoothing_window']} points, 3rd order). Peak threshold: prominence ≥ "
          f"{100 * s['rel_prominence']:.0f}% of the absorbance range."),
        T("Aday atamalar standart IR korelasyon tablolarından (Pavia; Silverstein) yapılmıştır. "
          f"{FINGERPRINT_BELOW_CM1:.0f} cm⁻¹ altı parmak izi bölgesidir; buradaki atamalar tek başına tanımlama "
          "için kullanılmamalıdır. Şiddet sınıfı en güçlü banda göredir (güçlü &gt; %60, orta %25–60, zayıf &lt; %25).",
          "Candidate assignments are based on standard IR correlation tables (Pavia; Silverstein). The region "
          f"below {FINGERPRINT_BELOW_CM1:.0f} cm⁻¹ is the fingerprint region; assignments there should not be "
          "used alone for identification. Intensity classes are relative to the strongest band "
          "(strong &gt; 60%, medium 25–60%, weak &lt; 25%)."),
    ]
    story += [Paragraph(m, st["body"]) for m in method]

    df = analysis.spectrum
    fig = plot_ir_spectrum(df["wavenumber_cm-1"], absorbance_to_transmittance(analysis.absorbance_smoothed),
                           analysis.peaks, title=f"{info.analyte} {T('IR spektrumu', 'IR spectrum')}".strip(),
                           lang=lang)
    story.append(KeepTogether([
        Paragraph(T("2. Spektrum", "2. Spectrum"), st["h2"]),
        _fig_image(fig, 17),
        Paragraph(T("Şekil 1. IR spektrumu (smoothing uygulanmış). Gri alan: parmak izi bölgesi; en güçlü "
                    "bantlar dalga sayısıyla etiketlenmiştir.",
                    "Figure 1. IR spectrum (smoothed). Grey area: fingerprint region; the strongest bands are "
                    "labelled with their wavenumbers."), st["small"]),
    ]))

    story.append(Paragraph(T("3. Pikler ve aday atamalar", "3. Peaks and candidate assignments"), st["h2"]))
    rows = [["ν̃ (cm⁻¹)", "%T", T("Şiddet", "Intensity"), "FWHM (cm⁻¹)",
             T("Olası atama", "Likely assignment"), T("Diğer adaylar", "Other candidates")]]
    fp = T("parmak izi", "fingerprint")
    for _, p in analysis.peaks.iterrows():
        assign = p["assignment_en"] if lang == "en" else p["assignment"]
        alts = p["alternatives_en"] if lang == "en" else p["alternatives"]
        rows.append([f"{p['wavenumber_cm-1']:.0f}", f"{p['transmittance_pct']:.1f}",
                     text(f"ir.intensity.{p['intensity']}", lang), f"{p['fwhm_cm-1']:.0f}",
                     assign + (f" <i>({fp})</i>" if p["region"] == "parmak izi" else ""), alts or "—"])
    story.append(Paragraph(T("Tablo 1. Tespit edilen pikler (yüksek dalga sayısından düşüğe).",
                             "Table 1. Detected peaks (from high to low wavenumber)."), st["small"]))
    story.append(_table(rows, [1.8, 1.4, 1.6, 1.9, 6.0, 4.3], st))

    story.append(Paragraph(T("4. Fonksiyonel grup yorumu", "4. Functional group interpretation"), st["h2"]))
    if analysis.summary:
        story += [Paragraph(f"• {localize(x, lang)}", st["body"]) for x in analysis.summary]
    else:
        story.append(Paragraph(T("Tanısal bant kombinasyonu bulunamadı.",
                                 "No diagnostic band combination was found."), st["body"]))
    story.append(Paragraph(T("Bu yorumlar otomatik önerilerdir; kesin yapı tayini için diğer verilerle "
                             "(erime noktası, NMR, MS, referans spektrum) desteklenmelidir.",
                             "These interpretations are automatic suggestions; a definitive structure assignment "
                             "should be supported by other data (melting point, NMR, MS, reference spectrum)."),
                           st["small"]))
    story += discussion_story(info, st, 5)
    return build_pdf(story, info, info.title or T("IR Raporu", "IR Report"))
