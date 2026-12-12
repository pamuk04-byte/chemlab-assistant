"""Spektrum seti analizinden (çoklu standart + bilinmeyen + karışım) PDF lab raporu."""
from __future__ import annotations

import io
from datetime import date

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from chemlab.analysis.spectrum_set import SpectrumSetAnalysis
from chemlab.io.spectrum_set import pretty_analyte
from chemlab.plotting import plot_calibration, plot_spectra_overlay
from chemlab.report.formatting import fmt_sci, fmt_with_uncertainty
from chemlab.report.pdf import (
    HEADER_BG, ReportInfo, _fig_image, _footer, _register_fonts, _styles, _table,
)


def build_spectrum_set_report(analysis: SpectrumSetAnalysis, info: ReportInfo | None = None) -> bytes:
    """Spektrum seti analizinden PDF lab raporu üretir.

    Bölümler: deney bilgileri, yöntem, her analit için (spektrumlar, kalibrasyon,
    bilinmeyenler), karışım analizi, uyarılar.

    Args:
        analysis: :func:`chemlab.analysis.analyze_spectrum_set` sonucu.
        info: Başlık bilgileri.

    Returns:
        PDF baytları.
    """
    _register_fonts()
    info = info or ReportInfo()
    st = _styles()
    s = analysis.settings
    story: list = [Paragraph(info.title, st["title"])]

    meta = [("Deney", info.experiment), ("Analit(ler)", info.analyte or ", ".join(
        a.label for a in analysis.analytes.values())), ("Hazırlayan", info.author),
        ("Cihaz", info.instrument),
        ("Tarih", info.report_date or date.today().strftime("%d.%m.%Y"))]
    meta = [[k, v] for k, v in meta if v]
    if meta:
        t = _table(meta, [3.5, 13.5], st, header=False)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), HEADER_BG)]))
        story += [t, Spacer(1, 6)]

    # --- Yöntem ---
    story.append(Paragraph("1. Yöntem", st["h2"]))
    method = [
        "Her standart ve numune ayrı spektrum olarak ölçülmüştür; konsantrasyonlar (mol/L) "
        "dosya adlarından okunmuştur. Her analit için analiz dalga boyunda okunan absorbanslarla "
        "Beer-Lambert kalibrasyonu (<b>A = ε·b·c</b>, A = S·c + a, ε = S/b) kurulmuştur.",
        f"Optik yol uzunluğu b = {s['path_length_cm']:g} cm.",
        "Analiz dalga boyu, aksi belirtilmedikçe en derişik standardın λ<sub>max</sub> değeridir "
        "(en yüksek sinyal/gürültü oranı).",
        "A &gt; 3 olan veya noktadan noktaya ani sıçrama gösteren bölgeler güvenilmez kabul "
        "edilmiş, grafiklerde gri gösterilmiş ve hesaplara katılmamıştır.",
    ]
    if s.get("baseline_region_nm"):
        lo, hi = s["baseline_region_nm"]
        method.append(f"Baseline düzeltmesi: {lo:g}–{hi:g} nm bölgesinin ortalaması çıkarılmıştır.")
    if s.get("smoothing_window", 0) > 3:
        method.append(f"Savitzky–Golay smoothing ({s['smoothing_window']} nokta, 3. derece).")
    method.append("LOD = 3.3·σ/S, LOQ = 10·σ/S (ICH Q2). Kör ölçümü olmadığından σ olarak "
                  "regresyonun artık standart sapması s<sub>y/x</sub> kullanılmıştır.")
    if analysis.mixtures:
        eq = ("A<sub>karışım</sub>(λ) − Σ a<sub>i</sub>(λ) = Σ S<sub>i</sub>(λ)·c<sub>i</sub>"
              if s.get("mixture_use_intercepts") else
              "A<sub>karışım</sub>(λ) = Σ S<sub>i</sub>(λ)·c<sub>i</sub>")
        method.append(
            f"Karışım analizi (Vierordt yöntemi): absorbansların toplanabilirliği varsayımıyla "
            f"{eq}; her analitin analiz dalga boyunda bir denklem kurulup doğrusal sistem "
            "çözülmüştür. Bileşenlerin birbiriyle etkileşmediği varsayılmıştır."
            + ("" if s.get("mixture_use_intercepts") else
               " Kalibrasyon kesim noktaları sıfır kabul edilmiştir (kör düzeltmeli ölçüm)."))
    story += [Paragraph(m, st["body"]) for m in method]

    # --- Analitler ---
    sec, fig_no, tab_no = 2, 1, 1
    for code, a in analysis.analytes.items():
        spectra = [p for p in analysis.spectra if p.record.analyte == code]
        story.append(KeepTogether([
            Paragraph(f"{sec}. {a.label}", st["h2"]),
            _fig_image(plot_spectra_overlay(spectra, a.wavelength_nm, title=f"{a.label} spektrumları"), 16),
            Paragraph(f"Şekil {fig_no}. {a.label} standart ve numune spektrumları "
                      f"(koyu ton = derişik). Analiz dalga boyu {a.wavelength_nm:g} nm"
                      f"{' (otomatik: en derişik standardın λ<sub>max</sub>)' if a.wavelength_auto else ''}.",
                      st["small"]),
        ]))
        fig_no += 1
        cal = a.calibration
        rows = [["Standart", "c (mol/L)", f"A ({a.wavelength_nm:g} nm)"]]
        rows += [[r["name"], fmt_sci(r["concentration_mol_L"]), f"{r['absorbance']:.4f}"]
                 for _, r in a.standards.iterrows()]
        std_table = [Paragraph(f"Tablo {tab_no}. {a.label} standartları.", st["small"]),
                     _table(rows, [5, 4, 4], st)]
        tab_no += 1
        if cal is None:
            story += [Spacer(1, 6), KeepTogether(std_table)]
        else:
            params = [
                ["Parametre", "Değer", "Birim"],
                ["Eğim, S", fmt_with_uncertainty(cal.slope, cal.slope_stderr), "L·mol⁻¹"],
                ["Kesim noktası, a", fmt_with_uncertainty(cal.intercept, cal.intercept_stderr), "—"],
                ["R²", f"{cal.r_squared:.5f}", "—"],
                ["Molar absorptivite, ε", fmt_sci(cal.molar_absorptivity, 4), "L·mol⁻¹·cm⁻¹"],
                ["LOD", fmt_sci(cal.lod_mol_L), "mol/L"],
                ["LOQ", fmt_sci(cal.loq_mol_L), "mol/L"],
            ]
            story.append(KeepTogether([
                _fig_image(plot_calibration(a.standards["concentration_mol_L"],
                                            a.standards["absorbance"], cal,
                                            title=f"{a.label} kalibrasyonu, {a.wavelength_nm:g} nm"), 11),
                Paragraph(f"Şekil {fig_no}. {a.label} kalibrasyon doğrusu.", st["small"]),
            ]))
            fig_no += 1
            story += [Spacer(1, 4), KeepTogether(std_table), Spacer(1, 6), KeepTogether([
                Paragraph(f"Tablo {tab_no}. {a.label} kalibrasyon parametreleri "
                          "(± standart hata).", st["small"]),
                _table(params, [5, 6, 4], st)])]
            tab_no += 1
        if a.unknowns:
            rows = [["Numune", f"A ({a.wavelength_nm:g} nm)", "c (mol/L)", "Durum"]]
            for u in a.unknowns:
                c_txt = (f"< {fmt_sci(cal.lod_mol_L)}" if u.status == "< LOD"
                         else fmt_with_uncertainty(u.concentration_mol_L, u.uncertainty_mol_L))
                rows.append([u.name, f"{u.mean_absorbance:.4f}", c_txt, u.status])
            story += [Spacer(1, 6), KeepTogether([
                Paragraph(f"Tablo {tab_no}. {a.label} bilinmeyen numune(ler) "
                          "(c ± s<sub>x0</sub>).", st["small"]),
                _table(rows, [4, 3, 5.5, 4.5], st)])]
            tab_no += 1
        for w in a.warnings + (cal.warnings if cal else []):
            story.append(Paragraph(f"• {w}", st["small"]))
        sec += 1

    # --- Karışımlar ---
    if analysis.mixtures:
        story.append(Paragraph(f"{sec}. Karışım analizi", st["h2"]))
        for m in analysis.mixtures:
            rows = [["Bileşen", "Analiz λ (nm)", "A karışım", "c (mol/L)"]]
            for an, wl, A, c in zip(m.analytes, m.wavelengths_nm, m.absorbances,
                                    m.concentrations_mol_L):
                rows.append([pretty_analyte(an), f"{wl:g}", f"{A:.4f}", fmt_sci(c)])
            story.append(KeepTogether([
                Paragraph(f"Tablo {tab_no}. {m.name} karışımının bileşimi. Koşul sayısı "
                          f"{m.condition_number:.2f} (≈1 ideal; büyük değer = bileşen "
                          "spektrumları benzer, sonuç hassas).", st["small"]),
                _table(rows, [4, 3.5, 3.5, 5], st)]))
            tab_no += 1
            for w in m.warnings:
                story.append(Paragraph(f"• {w}", st["small"]))
        sec += 1

    if analysis.warnings:
        story.append(Paragraph(f"{sec}. Uyarılar", st["h2"]))
        story += [Paragraph(f"• {w}", st["body"]) for w in analysis.warnings]
        sec += 1
    if info.notes:
        story.append(Paragraph(f"{sec}. Notlar", st["h2"]))
        story.append(Paragraph(info.notes.replace("\n", "<br/>"), st["body"]))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title=info.title, author=info.author)
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
