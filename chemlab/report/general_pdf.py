"""Genel kalibrasyon (floresans, AAS, alev fotometresi, ISE, HPLC) PDF raporu (TR/EN)."""
from __future__ import annotations

import numpy as np
from reportlab.platypus import KeepTogether, Paragraph, Spacer

from chemlab.analysis.general_calibration import GeneralCalResult, StandardAdditionResult
from chemlab.i18n import localize, status_text, tr_en
from chemlab.plotting.calibration_plots import plot_general_calibration, plot_standard_addition
from chemlab.report.formatting import fmt_sci, fmt_with_uncertainty
from chemlab.report.pdf import (
    ReportInfo, _fig_image, _register_fonts, _styles, _table, build_pdf, discussion_story,
    header_story,
)


def _num(x: float, d: int = 4) -> str:
    return "—" if x is None or not np.isfinite(x) else fmt_sci(x, d)


def build_general_report(
    results: list[GeneralCalResult],
    signal_label: str,
    info: ReportInfo | None = None,
    sa: StandardAdditionResult | None = None,
    sa_analyte: str | None = None,
) -> bytes:
    """Genel kalibrasyon sonuçlarından PDF lab raporu üretir.

    Args:
        results: Her analit için :func:`chemlab.analysis.general_calibration.calibrate` sonucu.
        signal_label: Sinyal adı ve birimi (rapor dilinde), ör. "Peak area".
        info: Başlık bilgileri; ``info.language`` rapor dilini belirler.
        sa: Varsa standart katma sonucu.
        sa_analyte: Standart katmanın ait olduğu analit.

    Returns:
        PDF baytları.
    """
    _register_fonts()
    info = info or ReportInfo()
    lang = info.language
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    st = _styles()
    story = header_story(info, st, ("Kalibrasyon Analiz Raporu", "Calibration Analysis Report"))
    unit = results[0].conc_unit

    # --- Yöntem ---
    story.append(Paragraph(T("1. Yöntem", "1. Method"), st["h2"]))
    method = []
    if any(r.model == "linear" for r in results):
        method.append(T(
            f"Standartlardan en küçük kareler yöntemiyle <b>y = S·c + a</b> doğrusu uydurulmuştur (y: {signal_label}). "
            "Tayin ve ölçüm sınırları (ICH Q2): <b>LOD = 3.3·σ/S</b>, <b>LOQ = 10·σ/S</b>. Doğrusallık Mandel "
            "testiyle (doğrusal ve ikinci derece fitlerin karşılaştırılması, α = 0.05) kontrol edilmiştir.",
            f"A straight line <b>y = S·c + a</b> was fitted to the standards by least squares (y: {signal_label}). "
            "Limits of detection and quantification (ICH Q2): <b>LOD = 3.3·σ/S</b>, <b>LOQ = 10·σ/S</b>. Linearity was "
            "checked with Mandel's test (linear vs. quadratic fit, α = 0.05)."))
    if any(r.model == "log" for r in results):
        r0 = next(r for r in results if r.model == "log")
        method.append(T(
            "İyon seçici elektrot yanıtı Nernst denklemine göre değerlendirilmiştir: <b>E = E⁰ + S·log c</b>. "
            f"Teorik eğim S = 2.303·RT/(zF) = {r0.nernst_theory_mV:.1f} mV/dekat. c ≤ 0 olan standartlar "
            "logaritmik kalibrasyona katılmamıştır.",
            "The ion-selective electrode response was evaluated with the Nernst equation: <b>E = E⁰ + S·log c</b>. "
            f"Theoretical slope S = 2.303·RT/(zF) = {r0.nernst_theory_mV:.1f} mV/decade. Standards with c ≤ 0 were "
            "excluded from the logarithmic calibration."))
    method.append(T(
        "Numune konsantrasyonlarının belirsizliği s<sub>x0</sub> = (s<sub>y/x</sub>/|S|)·√(1/m + 1/n + "
        "(ȳ₀ − ȳ)²/(S²·Σ(xᵢ − x̄)²)) ile hesaplanmış, seyreltme faktörüyle orijinal numuneye çevrilmiştir. "
        "Yüzde hata: |C<sub>deney</sub> − C<sub>referans</sub>| / C<sub>referans</sub> × 100.",
        "The uncertainty of sample concentrations was calculated as s<sub>x0</sub> = (s<sub>y/x</sub>/|S|)·√(1/m + "
        "1/n + (ȳ₀ − ȳ)²/(S²·Σ(xᵢ − x̄)²)) and converted to the original sample with the dilution factor. "
        "Percent error: |C<sub>exp</sub> − C<sub>ref</sub>| / C<sub>ref</sub> × 100."))
    if sa is not None:
        method.append(T(
            "Standart katma: y = m·x + b doğrusunun x-ekseni kesişimi balondaki analit konsantrasyonunu verir "
            "(c<sub>E</sub> = b/m); s<sub>E</sub> = (s<sub>y/x</sub>/m)·√(1/n + ȳ²/(m²·Σ(xᵢ − x̄)²)). Orijinal numune: "
            "c = c<sub>E</sub>·V<sub>balon</sub>/V<sub>numune</sub>. Matriks etkisi, standart katma ve dış kalibrasyon "
            "eğimlerinin oranıyla değerlendirilmiştir.",
            "Standard addition: the x-intercept of y = m·x + b gives the analyte concentration in the flask "
            "(c<sub>E</sub> = b/m); s<sub>E</sub> = (s<sub>y/x</sub>/m)·√(1/n + ȳ²/(m²·Σ(xᵢ − x̄)²)). Original sample: "
            "c = c<sub>E</sub>·V<sub>flask</sub>/V<sub>sample</sub>. The matrix effect was assessed from the ratio of "
            "the standard-addition and external-calibration slopes."))
    story += [Paragraph(m, st["body"]) for m in method]

    sec, fig_no, tab_no = 2, 1, 1
    for r in results:
        story.append(KeepTogether([
            Paragraph(f"{sec}. {r.analyte}", st["h2"]),
            _fig_image(plot_general_calibration(r, signal_label, lang=lang), 11),
            Paragraph(T(f"Şekil {fig_no}. {r.analyte} kalibrasyonu.", f"Figure {fig_no}. {r.analyte} calibration."),
                      st["small"]),
        ]))
        fig_no += 1
        slope_unit = "mV/dekat" if r.model == "log" and lang != "en" else ("mV/decade" if r.model == "log" else
                                                                         f"{T('sinyal', 'signal')}/{unit}")
        params = [[T("Parametre", "Parameter"), T("Değer", "Value"), T("Birim", "Unit")],
                  [T("Eğim, S", "Slope, S"), fmt_with_uncertainty(r.slope, r.slope_se), slope_unit],
                  [T("Kesim noktası", "Intercept") + (" (E⁰)" if r.model == "log" else ", a"),
                   fmt_with_uncertainty(r.intercept, r.intercept_se), "mV" if r.model == "log" else "—"],
                  ["R²", f"{r.r_squared:.5f}", "—"],
                  ["s<sub>y/x</sub>", _num(r.s_yx), "—"],
                  [T("Kullanılan standart sayısı, n", "Standards used, n"), str(r.n), "—"]]
        if r.model == "log":
            params.append([T("Nernst eğiminin yüzdesi", "Percent of Nernstian slope"), f"{r.nernst_percent:.1f}", "%"])
        else:
            params += [["LOD", _num(r.lod), unit], ["LOQ", _num(r.loq), unit]]
            if r.linearity is not None and np.isfinite(r.linearity.p_value):
                params.append([T("Mandel testi p", "Mandel test p"), f"{r.linearity.p_value:.3g}",
                               T("doğrusal" if r.linearity.is_linear else "doğrusal değil",
                                 "linear" if r.linearity.is_linear else "not linear")])
        story.append(KeepTogether([
            Paragraph(T(f"Tablo {tab_no}. {r.analyte} kalibrasyon parametreleri (± standart hata).",
                        f"Table {tab_no}. {r.analyte} calibration parameters (± standard error)."), st["small"]),
            _table(params, [6, 6, 4], st)]))
        tab_no += 1
        rows = [[f"c ({unit})", signal_label, T("Kullanıldı", "Used")]]
        rows += [[f"{row['concentration']:g}", f"{row['signal']:.4g}", "✓" if row["used"] else "—"]
                 for _, row in r.standards.iterrows()]
        story += [Spacer(1, 4), KeepTogether([
            Paragraph(T(f"Tablo {tab_no}. {r.analyte} standartları.", f"Table {tab_no}. {r.analyte} standards."),
                      st["small"]),
            _table(rows, [4, 5, 3], st)])]
        tab_no += 1

        if len(r.samples):
            smp = r.samples
            has_ref = smp["reference"].notna().any()
            has_ww = smp["pct_ww"].notna().any()
            has_df = (smp["dilution"] != 1).any()
            head = [T("Numune", "Sample"), "n", T("Ort. sinyal", "Mean signal"), f"c ({unit})"]
            if has_df:
                head += [T("Seyreltme", "Dilution"), T("Orijinal numune", "Original sample") + f" ({r.out_unit})"]
            if has_ref:
                head += [T("Referans", "Reference") + f" ({r.out_unit})", T("% hata", "% error")]
            if has_ww:
                head += ["% (w/w)"]
            head += [T("Durum", "Status")]
            rows = [head]
            for _, s in smp.iterrows():
                row = [s["name"], str(int(s["n"])), f"{s['mean_signal']:.4g}",
                       fmt_with_uncertainty(s["c_measured"], s["s_c"])]
                if has_df:
                    row += [f"×{s['dilution']:g}", fmt_with_uncertainty(s["c_original"], s["s_original"])]
                if has_ref:
                    row += [_num(s["reference"]), f"{s['pct_error']:.1f}" if np.isfinite(s["pct_error"]) else "—"]
                if has_ww:
                    row += [f"{s['pct_ww']:.3f}" if np.isfinite(s["pct_ww"]) else "—"]
                row += [status_text(s["status"], lang)]
                rows.append(row)
            width = 17.0 / len(head)
            story += [Spacer(1, 6), KeepTogether([
                Paragraph(T(f"Tablo {tab_no}. {r.analyte} numune sonuçları (c ± s<sub>x0</sub>).",
                            f"Table {tab_no}. {r.analyte} sample results (c ± s<sub>x0</sub>)."), st["small"]),
                _table(rows, [width] * len(head), st)])]
            tab_no += 1
        for w in r.warnings:
            story.append(Paragraph(f"• {localize(w, lang)}", st["small"]))
        sec += 1

    if sa is not None:
        rows = [[T("Parametre", "Parameter"), T("Değer", "Value")],
                [T("Eğim, m", "Slope, m"), _num(sa.slope)], [T("Kesim, b", "Intercept, b"), _num(sa.intercept)],
                ["R²", f"{sa.r_squared:.5f}"],
                [T(f"Balondaki analit, c_E ({unit})", f"Analyte in flask, c_E ({unit})"),
                 fmt_with_uncertainty(sa.c_in_flask, sa.s_c_in_flask)],
                [T("Seyreltme faktörü (V_balon/V_numune)", "Dilution factor (V_flask/V_sample)"), f"{sa.dilution_factor:g}"],
                [T(f"Orijinal numune ({unit})", f"Original sample ({unit})"),
                 fmt_with_uncertainty(sa.c_sample, sa.s_c_sample)]]
        if sa.matrix_ratio is not None:
            rows.append([T("Eğim oranı m/S (matriks etkisi)", "Slope ratio m/S (matrix effect)"), f"{sa.matrix_ratio:.3f}"])
        story.append(KeepTogether([
            Paragraph(f"{sec}. {T('Standart katma', 'Standard addition')}" + (f" ({sa_analyte})" if sa_analyte else ""),
                      st["h2"]),
            _fig_image(plot_standard_addition(sa, unit, signal_label, lang=lang), 11),
            Paragraph(T(f"Şekil {fig_no}. Standart katma doğrusu ve x-ekseni kesişimi.",
                        f"Figure {fig_no}. Standard-addition line and its x-intercept."), st["small"]),
            Spacer(1, 4),
            Paragraph(T(f"Tablo {tab_no}. Standart katma sonuçları.", f"Table {tab_no}. Standard-addition results."),
                      st["small"]),
            _table(rows, [9, 7], st)]))
        for w in sa.warnings:
            story.append(Paragraph(f"• {localize(w, lang)}", st["small"]))
        sec += 1

    story += discussion_story(info, st, sec)
    return build_pdf(story, info, info.title or T("Kalibrasyon Raporu", "Calibration Report"))
