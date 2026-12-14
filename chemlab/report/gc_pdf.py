"""Kromatografi (GC/HPLC) sonuçlarından PDF lab raporu (TR/EN)."""
from __future__ import annotations

import pandas as pd
from reportlab.platypus import KeepTogether, Paragraph

from chemlab.analysis.chromatography import BASELINE_RS
from chemlab.i18n import localize, tr_en
from chemlab.plotting import plot_bp_vs_retention, plot_conditions_grid, plot_resolution_trends
from chemlab.report.pdf import (
    ReportInfo, _fig_image, _register_fonts, _styles, _table, build_pdf, discussion_story,
    header_story,
)

# Sabit koşul etiketlerinin İngilizcesi (sayfadan Türkçe gelir).
_FIXED_EN = {"Enjektör sıcaklığı": "Injector temperature", "Dedektör sıcaklığı": "Detector temperature",
             "Kolon": "Column", "Taşıyıcı gaz": "Carrier gas", "Dedektör": "Detector"}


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
        fixed_conditions: Sabit deney koşulları, ör. {"Enjektör sıcaklığı": "250 °C"}.
        info: Başlık bilgileri; ``info.language`` rapor dilini belirler.

    Returns:
        PDF baytları.
    """
    _register_fonts()
    info = info or ReportInfo()
    lang = info.language
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    st = _styles()
    fixed = [((_FIXED_EN.get(k, k) if lang == "en" else k), v) for k, v in (fixed_conditions or {}).items()]
    story = header_story(info, st, ("Gaz Kromatografisi Analiz Raporu", "Gas Chromatography Analysis Report"),
                         extra_meta=fixed)

    story.append(Paragraph(T("1. Yöntem", "1. Method"), st["h2"]))
    method = [
        T("Çözünürlük, yarı yükseklik genişlikleriyle hesaplanmıştır: ",
          "Resolution was calculated from the peak widths at half height: ")
        + "<b>Rs = 1.18·(t<sub>R2</sub> − t<sub>R1</sub>) / (w<sub>½,1</sub> + w<sub>½,2</sub>)</b> "
        + T("(Gauss pik varsayımı; taban genişliğiyle eşdeğeri ",
            "(Gaussian peaks; equivalent to the baseline-width form ")
        + "Rs = 2·Δt<sub>R</sub> / (w<sub>1</sub> + w<sub>2</sub>)).",
        T("Teorik tabaka sayısı: ", "Number of theoretical plates: ")
        + "<b>N = 5.54·(t<sub>R</sub> / w<sub>½</sub>)²</b>.",
    ]
    if "r_ref" in conditions:
        method.append(T(
            "Ölü süre (t<sub>M</sub>) ölçülmediğinden, seçiciliğin göstergesi olarak aynı kromatogramdaki çözücü "
            "pikine göre bağıl alıkonma kullanılmıştır: <b>r = (t<sub>R2</sub> − t<sub>ref</sub>) / "
            "(t<sub>R1</sub> − t<sub>ref</sub>)</b>. Çözücü tamamen tutunmasız olmadığından r, α'ya eşit değildir; "
            "ancak koşulları karşılaştırmak için uygundur ve akıştan bağımsız sabit gecikmeleri yok eder.",
            "Since the dead time (t<sub>M</sub>) was not measured, the retention relative to the solvent peak in "
            "the same chromatogram was used as a measure of selectivity: <b>r = (t<sub>R2</sub> − t<sub>ref</sub>) "
            "/ (t<sub>R1</sub> − t<sub>ref</sub>)</b>. Because the solvent is not completely unretained, r is not "
            "equal to α, but it is suitable for comparing conditions and cancels constant, flow-independent delays."))
    method += [
        T(f"Rs ≥ {BASELINE_RS} taban çizgisine kadar ayrılma kabul edilmiştir. Tüm süreler dakikadır (min).",
          f"Rs ≥ {BASELINE_RS} was taken as baseline separation. All times are in minutes (min)."),
        T("Simüle kromatogramlar ölçülen t<sub>R</sub>, w<sub>½</sub> ve (varsa) pik yüksekliklerinden Gauss "
          "piklerle çizilmiştir; yalnızca örtüşmeyi göstermek içindir.",
          "Simulated chromatograms were drawn as Gaussian peaks from the measured t<sub>R</sub>, w<sub>½</sub> and "
          "(if available) peak heights; they only illustrate peak overlap."),
    ]
    if "area_ratio" in conditions:
        method.append(T(
            "Pik alanları, entegrasyon yerine Gauss yaklaşımıyla tahmin edilmiştir: <b>A ≈ 1.0645·h·w<sub>½</sub></b> "
            "(h: pik yüksekliği). Yükseklikler kromatogram ekranından okunduğu için alan oranı yaklaşık bir değerdir.",
            "Peak areas were estimated with the Gaussian approximation instead of integration: "
            "<b>A ≈ 1.0645·h·w<sub>½</sub></b> (h: peak height). Because heights were read from the chromatogram "
            "display, the area ratio is approximate."))
    story += [Paragraph(m, st["body"]) for m in method]

    sec, fig_no, tab_no = 2, 1, 1
    if retention is not None and len(retention):
        story.append(Paragraph(f"{sec}. {T('Tanımlama (saf maddelerin alıkonma süreleri)', 'Identification (retention times of pure compounds)')}", st["h2"]))
        has_bp = "bp_C" in retention and retention["bp_C"].notna().all()
        rows = [[T("Madde", "Compound")] + ([T("Kaynama noktası (°C)", "Boiling point (°C)")] if has_bp else [])
                + ["t_R (min)"]]
        for _, r in retention.sort_values("tR").iterrows():
            rows.append([r["name"]] + ([f"{r['bp_C']:g}"] if has_bp else []) + [f"{r['tR']:.3f}"])
        story.append(KeepTogether([Paragraph(T(f"Tablo {tab_no}. Alıkonma süreleri.",
                                               f"Table {tab_no}. Retention times."), st["small"]),
                                   _table(rows, [5, 4, 4] if has_bp else [6, 4], st)]))
        tab_no += 1
        if has_bp:
            story.append(KeepTogether([
                _fig_image(plot_bp_vs_retention(retention, lang=lang), 11),
                Paragraph(T(f"Şekil {fig_no}. Kaynama noktası ile alıkonma süresi.",
                            f"Figure {fig_no}. Boiling point vs. retention time."), st["small"])]))
            fig_no += 1
        sec += 1

    has_rep = "Rs_reported" in conditions and conditions["Rs_reported"].notna().any()
    has_r = "r_ref" in conditions
    rows = [["T (°C)", T("Akış (mL/min)", "Flow (mL/min)"), f"t_R / w½ {names[0]}", f"t_R / w½ {names[1]}", "Rs"]
            + ([T("Rs (elle)", "Rs (manual)")] if has_rep else []) + (["r (ref.)"] if has_r else []) + ["N₁", "N₂"]]
    for _, r in conditions.iterrows():
        rows.append([f"{r['temperature_C']:g}", f"{r['flow_mL_min']:g}",
                     f"{r['tR1']:.3f} / {r['wh1']:.3f}", f"{r['tR2']:.3f} / {r['wh2']:.3f}",
                     f"<b>{r['Rs']:.3f}</b>" if r["Rs"] >= BASELINE_RS else f"{r['Rs']:.3f}"]
                    + ([f"{r['Rs_reported']:.3f}"] if has_rep else [])
                    + ([f"{r['r_ref']:.3f}"] if has_r else [])
                    + [f"{r['N1']:,.0f}".replace(",", " "), f"{r['N2']:,.0f}".replace(",", " ")])
    widths = [1.3, 1.7, 2.8, 2.8, 1.4] + ([1.5] if has_rep else []) + ([1.4] if has_r else []) + [1.9, 1.9]
    story.append(KeepTogether([
        Paragraph(f"{sec}. {names[0]} / {names[1]} {T('ayırma koşulları', 'separation conditions')}", st["h2"]),
        Paragraph(T(f"Tablo {tab_no}. Ayırma sonuçları (kalın: Rs ≥ {BASELINE_RS}).",
                    f"Table {tab_no}. Separation results (bold: Rs ≥ {BASELINE_RS})."), st["small"]),
        _table(rows, widths, st)]))
    tab_no += 1
    story.append(KeepTogether([
        _fig_image(plot_resolution_trends(conditions, lang=lang), 16),
        Paragraph(T(f"Şekil {fig_no}. Rs'nin kolon sıcaklığı ve akış hızıyla değişimi.",
                    f"Figure {fig_no}. Variation of Rs with column temperature and flow rate."), st["small"])]))
    fig_no += 1
    story.append(KeepTogether([
        _fig_image(plot_conditions_grid(conditions, names, lang=lang), 17),
        Paragraph(T(f"Şekil {fig_no}. Her koşul için simüle kromatogram (t_R ve w½'den).",
                    f"Figure {fig_no}. Simulated chromatogram for each condition (from t_R and w½)."), st["small"])]))
    sec += 1

    story.append(Paragraph(f"{sec}. {T('Sonuç ve yorum', 'Results and interpretation')}", st["h2"]))
    story += [Paragraph(f"• {localize(x, lang)}", st["body"]) for x in interpretation]
    story += discussion_story(info, st, sec + 1)
    return build_pdf(story, info, info.title or T("GC Raporu", "GC Report"))
