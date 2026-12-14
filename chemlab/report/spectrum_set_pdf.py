"""Spektrum seti analizinden (çoklu standart + bilinmeyen + karışım) PDF lab raporu (TR/EN)."""
from __future__ import annotations

from reportlab.platypus import KeepTogether, Paragraph, Spacer

from chemlab.analysis.spectrum_set import SpectrumSetAnalysis
from chemlab.i18n import localize, status_text, tr_en
from chemlab.io.spectrum_set import pretty_analyte
from chemlab.plotting import plot_calibration, plot_cross_calibration, plot_spectra_overlay
from chemlab.report.formatting import fmt_sci, fmt_with_uncertainty
from chemlab.report.pdf import (
    ReportInfo, _fig_image, _register_fonts, _styles, _table, build_pdf, discussion_story,
    header_story,
)


def build_spectrum_set_report(analysis: SpectrumSetAnalysis, info: ReportInfo | None = None) -> bytes:
    """Spektrum seti analizinden PDF lab raporu üretir.

    Bölümler: (Purpose), yöntem, her analit için (spektrumlar, kalibrasyon, bilinmeyenler),
    çapraz kalibrasyon / molar absorptivite tablosu (CHEM 335 Exp 1, Data Analysis 1–2),
    karışım analizi, uyarılar, (Discussion).

    Args:
        analysis: :func:`chemlab.analysis.analyze_spectrum_set` sonucu.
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
    if not info.analyte:
        info.analyte = ", ".join(a.label for a in analysis.analytes.values())
    story = header_story(info, st, ("UV-Vis Spektrofotometrik Analiz Raporu",
                                    "UV-Vis Spectrophotometric Analysis Report"))

    # --- Yöntem ---
    story.append(Paragraph(T("1. Yöntem", "1. Method"), st["h2"]))
    method = [
        T("Her standart ve numune ayrı spektrum olarak ölçülmüştür; konsantrasyonlar (mol/L) dosya "
          "adlarından okunmuştur. Her analit için analiz dalga boyunda okunan absorbanslarla Beer-Lambert "
          "kalibrasyonu (<b>A = ε·b·c</b>, A = S·c + a, ε = S/b) kurulmuştur.",
          "Each standard and sample was recorded as a separate spectrum; concentrations (mol/L) were read "
          "from the file names. For each analyte a Beer–Lambert calibration (<b>A = ε·b·c</b>, A = S·c + a, "
          "ε = S/b) was built from the absorbances at the analytical wavelength."),
        T(f"Optik yol uzunluğu b = {s['path_length_cm']:g} cm.",
          f"Optical path length b = {s['path_length_cm']:g} cm."),
        T("Analiz dalga boyu, aksi belirtilmedikçe en derişik standardın λ<sub>max</sub> değeridir "
          "(en yüksek sinyal/gürültü oranı).",
          "Unless stated otherwise, the analytical wavelength is the λ<sub>max</sub> of the most "
          "concentrated standard (highest signal-to-noise ratio)."),
        T("A &gt; 3 olan veya noktadan noktaya ani sıçrama gösteren bölgeler güvenilmez kabul edilmiş, "
          "grafiklerde gri gösterilmiş ve hesaplara katılmamıştır.",
          "Regions with A &gt; 3 or abrupt point-to-point jumps were treated as unreliable, shaded grey "
          "in the figures and excluded from the calculations."),
    ]
    if s.get("baseline_region_nm"):
        lo, hi = s["baseline_region_nm"]
        method.append(T(f"Baseline düzeltmesi: {lo:g}–{hi:g} nm bölgesinin ortalaması çıkarılmıştır.",
                        f"Baseline correction: the mean of the {lo:g}–{hi:g} nm region was subtracted."))
    if s.get("smoothing_window", 0) > 3:
        method.append(T(f"Savitzky–Golay smoothing ({s['smoothing_window']} nokta, 3. derece).",
                        f"Savitzky–Golay smoothing ({s['smoothing_window']} points, 3rd order)."))
    method.append(T("LOD = 3.3·σ/S, LOQ = 10·σ/S (ICH Q2). Kör ölçümü olmadığından σ olarak regresyonun "
                    "artık standart sapması s<sub>y/x</sub> kullanılmıştır.",
                    "LOD = 3.3·σ/S, LOQ = 10·σ/S (ICH Q2). Since no blank replicates were available, the "
                    "residual standard deviation of the regression, s<sub>y/x</sub>, was used as σ."))
    if analysis.mixtures:
        eq = ("A<sub>mix</sub>(λ) − Σ a<sub>i</sub>(λ) = Σ S<sub>i</sub>(λ)·c<sub>i</sub>"
              if s.get("mixture_use_intercepts") else "A<sub>mix</sub>(λ) = Σ S<sub>i</sub>(λ)·c<sub>i</sub>")
        method.append(
            T(f"Karışım analizi (Vierordt yöntemi): absorbansların toplanabilirliği varsayımıyla {eq}; her "
              "analitin analiz dalga boyunda bir denklem kurulup doğrusal sistem çözülmüştür. Bileşenlerin "
              "birbiriyle etkileşmediği varsayılmıştır.",
              f"Mixture analysis (Vierordt method): assuming additivity of absorbances, {eq}; one equation was "
              "written at the analytical wavelength of each analyte and the linear system was solved. The "
              "components were assumed not to interact.")
            + ("" if s.get("mixture_use_intercepts") else
               T(" Kalibrasyon kesim noktaları sıfır kabul edilmiştir (kör düzeltmeli ölçüm).",
                 " Calibration intercepts were taken as zero (blank-corrected measurements).")))
    story += [Paragraph(m, st["body"]) for m in method]

    # --- Analitler ---
    sec, fig_no, tab_no = 2, 1, 1
    for code, a in analysis.analytes.items():
        spectra = [p for p in analysis.spectra if p.record.analyte == code]
        auto = T(" (otomatik: en derişik standardın λ<sub>max</sub>)",
                 " (automatic: λ<sub>max</sub> of the most concentrated standard)") if a.wavelength_auto else ""
        story.append(KeepTogether([
            Paragraph(f"{sec}. {a.label}", st["h2"]),
            _fig_image(plot_spectra_overlay(spectra, a.wavelength_nm,
                                            title=f"{a.label} {T('spektrumları', 'spectra')}", lang=lang), 16),
            Paragraph(T(f"Şekil {fig_no}. {a.label} standart ve numune spektrumları (koyu ton = derişik). "
                        f"Analiz dalga boyu {a.wavelength_nm:g} nm{auto}.",
                        f"Figure {fig_no}. {a.label} standard and sample spectra (darker = more concentrated). "
                        f"Analytical wavelength {a.wavelength_nm:g} nm{auto}."), st["small"]),
        ]))
        fig_no += 1
        cal = a.calibration
        rows = [[T("Standart", "Standard"), "c (mol/L)", f"A ({a.wavelength_nm:g} nm)"]]
        rows += [[r["name"], fmt_sci(r["concentration_mol_L"]), f"{r['absorbance']:.4f}"]
                 for _, r in a.standards.iterrows()]
        std_table = [Paragraph(T(f"Tablo {tab_no}. {a.label} standartları.",
                                 f"Table {tab_no}. {a.label} standards."), st["small"]),
                     _table(rows, [5, 4, 4], st)]
        tab_no += 1
        if cal is None:
            story += [Spacer(1, 6), KeepTogether(std_table)]
        else:
            params = [
                [T("Parametre", "Parameter"), T("Değer", "Value"), T("Birim", "Unit")],
                [T("Eğim, S", "Slope, S"), fmt_with_uncertainty(cal.slope, cal.slope_stderr), "L·mol⁻¹"],
                [T("Kesim noktası, a", "Intercept, a"),
                 fmt_with_uncertainty(cal.intercept, cal.intercept_stderr), "—"],
                ["R²", f"{cal.r_squared:.5f}", "—"],
                [T("Molar absorptivite, ε", "Molar absorptivity, ε"), fmt_sci(cal.molar_absorptivity, 4),
                 "L·mol⁻¹·cm⁻¹"],
                ["LOD", fmt_sci(cal.lod_mol_L), "mol/L"],
                ["LOQ", fmt_sci(cal.loq_mol_L), "mol/L"],
            ]
            story.append(KeepTogether([
                _fig_image(plot_calibration(a.standards["concentration_mol_L"], a.standards["absorbance"], cal,
                                            title=f"{a.label} {T('kalibrasyonu', 'calibration')}, "
                                                  f"{a.wavelength_nm:g} nm", lang=lang), 11),
                Paragraph(T(f"Şekil {fig_no}. {a.label} kalibrasyon doğrusu.",
                            f"Figure {fig_no}. {a.label} calibration curve."), st["small"]),
            ]))
            fig_no += 1
            story += [Spacer(1, 4), KeepTogether(std_table), Spacer(1, 6), KeepTogether([
                Paragraph(T(f"Tablo {tab_no}. {a.label} kalibrasyon parametreleri (± standart hata).",
                            f"Table {tab_no}. {a.label} calibration parameters (± standard error)."), st["small"]),
                _table(params, [5, 6, 4], st)])]
            tab_no += 1
        if a.unknowns:
            rows = [[T("Numune", "Sample"), f"A ({a.wavelength_nm:g} nm)", "c (mol/L)", T("Durum", "Status")]]
            for u in a.unknowns:
                c_txt = (f"< {fmt_sci(cal.lod_mol_L)}" if u.status == "< LOD"
                         else fmt_with_uncertainty(u.concentration_mol_L, u.uncertainty_mol_L))
                rows.append([u.name, f"{u.mean_absorbance:.4f}", c_txt, status_text(u.status, lang)])
            story += [Spacer(1, 6), KeepTogether([
                Paragraph(T(f"Tablo {tab_no}. {a.label} bilinmeyen numune(ler) (c ± s<sub>x0</sub>).",
                            f"Table {tab_no}. {a.label} unknown sample(s) (c ± s<sub>x0</sub>)."), st["small"]),
                _table(rows, [4, 3, 5.5, 4.5], st)])]
            tab_no += 1
        for w in list(a.warnings) + (list(cal.warnings) if cal else []):
            story.append(Paragraph(f"• {localize(w, lang)}", st["small"]))
        sec += 1

    # --- Çapraz kalibrasyon / ε tablosu (Exp 1, Data Analysis 1–2) ---
    if len(analysis.cross) and analysis.cross["analyte"].nunique() >= 2:
        cr = analysis.cross
        wls = list(dict.fromkeys(cr["wavelength_nm"]))
        rows = [[T("Analit", "Analyte")] + [f"ε @ {w:g} nm" for w in wls] + [f"R² @ {w:g} nm" for w in wls]]
        for an in dict.fromkeys(cr["analyte"]):
            sub = cr[cr["analyte"] == an].set_index("wavelength_nm")
            rows.append([pretty_analyte(an)] + [fmt_sci(sub.loc[w, "epsilon"], 4) for w in wls]
                        + [f"{sub.loc[w, 'r_squared']:.4f}" for w in wls])
        width = 17 / len(rows[0])
        story.append(KeepTogether([
            Paragraph(f"{sec}. {T('Her iki dalga boyunda kalibrasyon ve molar absorptivite', 'Calibration at both wavelengths and molar absorptivities')}", st["h2"]),
            _fig_image(plot_cross_calibration(analysis.cross_points, cr, lang=lang), 15),
            Paragraph(T(f"Şekil {fig_no}. Her analitin her analiz dalga boyundaki kalibrasyon doğrusu. Köşegen "
                        "dışı paneller, bir bileşenin diğerinin dalga boyundaki katkısını gösterir.",
                        f"Figure {fig_no}. Calibration curve of each analyte at each analytical wavelength. "
                        "Off-diagonal panels show the contribution of one component at the other's wavelength."),
                      st["small"]),
            Spacer(1, 4),
            Paragraph(T(f"Tablo {tab_no}. Molar absorptivite (L·mol⁻¹·cm⁻¹), ε = S/b.",
                        f"Table {tab_no}. Molar absorptivities (L·mol⁻¹·cm⁻¹), ε = S/b."), st["small"]),
            _table(rows, [width] * len(rows[0]), st),
        ]))
        fig_no += 1
        tab_no += 1
        sec += 1

    # --- Karışımlar ---
    if analysis.mixtures:
        heading = Paragraph(f"{sec}. {T('Karışım analizi', 'Mixture analysis')}", st["h2"])
        for k, m in enumerate(analysis.mixtures):
            rows = [[T("Bileşen", "Component"), T("Analiz λ (nm)", "Analytical λ (nm)"),
                     T("A karışım", "A mixture"), "c (mol/L)"]]
            for an, wl, A, c in zip(m.analytes, m.wavelengths_nm, m.absorbances, m.concentrations_mol_L):
                rows.append([pretty_analyte(an), f"{wl:g}", f"{A:.4f}", fmt_sci(c)])
            story.append(KeepTogether(([heading] if k == 0 else []) + [
                Paragraph(T(f"Tablo {tab_no}. {m.name} karışımının bileşimi. Koşul sayısı {m.condition_number:.2f} "
                            "(≈1 ideal; büyük değer = bileşen spektrumları benzer, sonuç hassas).",
                            f"Table {tab_no}. Composition of {m.name}. Condition number {m.condition_number:.2f} "
                            "(≈1 ideal; a large value means similar component spectra and a sensitive result)."),
                          st["small"]),
                _table(rows, [4, 3.5, 3.5, 5], st)]))
            tab_no += 1
            for w in m.warnings:
                story.append(Paragraph(f"• {localize(w, lang)}", st["small"]))
        sec += 1

    if analysis.warnings:
        story.append(Paragraph(f"{sec}. {T('Uyarılar', 'Remarks')}", st["h2"]))
        story += [Paragraph(f"• {localize(w, lang)}", st["body"]) for w in analysis.warnings]
        sec += 1
    story += discussion_story(info, st, sec)
    return build_pdf(story, info, info.title or T("UV-Vis Raporu", "UV-Vis Report"))
