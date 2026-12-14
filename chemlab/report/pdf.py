"""UV-Vis analizinden lab raporu formatında PDF üretir (reportlab)."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from datetime import date

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from chemlab.analysis.uvvis import UVVisAnalysis
from chemlab.i18n import localize, status_text, tr_en
from chemlab.plotting import plot_calibration, plot_spectrum
from chemlab.processing import mask_to_ranges
from chemlab.report.formatting import fmt_sci, fmt_with_uncertainty

FONT, FONT_BOLD = "DejaVuSans", "DejaVuSans-Bold"
GRID = colors.HexColor("#d0d0d0")
HEADER_BG = colors.HexColor("#eef2f8")


@dataclass
class ReportInfo:
    """Raporun başlık bilgileri.

    ``language``: "tr" veya "en" (dersler İngilizce olduğu için raporlar İngilizce de
    üretilebilir). ``purpose`` doluysa rapor bir "Purpose / Amaç" bölümüyle başlar;
    ``notes`` son bölüm olan "Discussion / Tartışma" olarak basılır.
    """

    title: str = ""
    experiment: str = ""
    analyte: str = ""
    author: str = ""
    instrument: str = ""
    report_date: str = ""
    notes: str = ""
    purpose: str = ""
    language: str = "tr"


def _register_fonts() -> None:
    """Türkçe ve Yunan harflerini, üst simgeleri destekleyen DejaVu Sans'ı kaydeder."""
    if FONT in pdfmetrics.getRegisteredFontNames():
        return
    ttf = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont(FONT, os.path.join(ttf, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, os.path.join(ttf, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT_BOLD)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName=FONT, fontSize=9.5, leading=13)
    return {
        "title": ParagraphStyle("t", parent=body, fontName=FONT_BOLD, fontSize=16,
                                leading=20, alignment=TA_CENTER, spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=body, fontName=FONT_BOLD, fontSize=12,
                             leading=15, spaceBefore=10, spaceAfter=5,
                             keepWithNext=1),  # başlık sayfa sonunda yalnız kalmasın
        "body": body,
        "small": ParagraphStyle("s", parent=body, fontSize=8, leading=10,
                                textColor=colors.HexColor("#555555")),
        "cell": ParagraphStyle("c", parent=body, fontSize=8.5, leading=11),
    }


def _fig_image(fig: Figure, width_cm: float) -> Image:
    """Matplotlib figürünü PNG olarak belleğe yazar ve PDF'e uygun Image döndürür."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    w, h = fig.get_size_inches()
    return Image(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def _table(rows: list[list], col_widths: list[float], st: dict, header: bool = True) -> Table:
    """Hücreleri Paragraph'a çevirip (satır kaydırma için) biçimli tablo üretir."""
    data = [[Paragraph(str(c), st["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in col_widths], repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEADER_BG))
    t.setStyle(TableStyle(style))
    return t


def _footer_for(lang: str):
    """Sayfa alt bilgisini istenen dilde çizen fonksiyonu döndürür."""
    def _footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(2 * cm, 1.2 * cm, tr_en(lang, "ChemLab Assistant ile oluşturuldu",
                                                  "Generated with ChemLab Assistant"))
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{tr_en(lang, 'Sayfa', 'Page')} {doc.page}")
        canvas.restoreState()
    return _footer


_footer = _footer_for("tr")  # geriye dönük uyumluluk


def _today(lang: str) -> str:
    return date.today().strftime("%d %B %Y" if lang == "en" else "%d.%m.%Y")


def header_story(info: ReportInfo, st: dict, default_title: tuple[str, str],
                 extra_meta: list[tuple[str, str]] | None = None) -> list:
    """Başlık, bilgi tablosu ve (varsa) Purpose bölümü."""
    lang = info.language
    story: list = [Paragraph(info.title or tr_en(lang, *default_title), st["title"])]
    meta = [(tr_en(lang, "Deney", "Experiment"), info.experiment),
            (tr_en(lang, "Analit / numune", "Analyte / sample"), info.analyte),
            (tr_en(lang, "Hazırlayan", "Prepared by"), info.author),
            (tr_en(lang, "Cihaz", "Instrument"), info.instrument)]
    meta += list(extra_meta or [])
    meta.append((tr_en(lang, "Tarih", "Date"), info.report_date or _today(lang)))
    rows = [[k, v] for k, v in meta if v]
    if rows:
        t = _table(rows, [3.8, 13.2], st, header=False)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), HEADER_BG)]))
        story += [t, Spacer(1, 6)]
    if info.purpose:
        story.append(Paragraph(tr_en(lang, "Amaç", "Purpose"), st["h2"]))
        story.append(Paragraph(info.purpose.replace("\n", "<br/>"), st["body"]))
    return story


def discussion_story(info: ReportInfo, st: dict, sec: int) -> list:
    """Son bölüm: kullanıcının tartışma/notları."""
    if not info.notes:
        return []
    return [Paragraph(f"{sec}. {tr_en(info.language, 'Tartışma ve notlar', 'Discussion')}", st["h2"]),
            Paragraph(info.notes.replace("\n", "<br/>"), st["body"])]


def build_pdf(story: list, info: ReportInfo, title: str) -> bytes:
    """Hikâyeyi A4 PDF'e dönüştürür."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm, title=title, author=info.author)
    footer = _footer_for(info.language)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def build_uvvis_report(analysis: UVVisAnalysis, info: ReportInfo | None = None) -> bytes:
    """UV-Vis analiz sonucundan PDF lab raporu üretir (Türkçe veya İngilizce).

    Bölümler: (Purpose), yöntem, absorpsiyon spektrumu, kalibrasyon, numune sonuçları,
    uyarılar, (Discussion). Analizde olmayan kısımlar atlanır.

    Args:
        analysis: :func:`chemlab.analysis.run_uvvis_analysis` sonucu.
        info: Başlık bilgileri; ``info.language`` rapor dilini belirler.

    Returns:
        PDF dosyasının baytları.
    """
    _register_fonts()
    info = info or ReportInfo()
    lang = info.language
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    st = _styles()
    s = analysis.settings
    story = header_story(info, st, ("UV-Vis Spektrofotometrik Analiz Raporu",
                                    "UV-Vis Spectrophotometric Analysis Report"))

    # --- Yöntem ---
    story.append(Paragraph(T("1. Yöntem", "1. Method"), st["h2"]))
    method = [
        T("Kantitatif analiz Beer-Lambert yasasına dayanır: <b>A = ε · b · c</b> "
          "(A: absorbans, ε: molar absorptivite / L·mol⁻¹·cm⁻¹, b: yol uzunluğu / cm, "
          "c: konsantrasyon / mol·L⁻¹). Standartlardan en küçük kareler yöntemiyle "
          "A = S·c + a doğrusu uydurulmuş, ε = S / b olarak hesaplanmıştır.",
          "Quantitative analysis is based on the Beer–Lambert law, <b>A = ε · b · c</b> "
          "(A: absorbance, ε: molar absorptivity / L·mol⁻¹·cm⁻¹, b: path length / cm, "
          "c: concentration / mol·L⁻¹). A straight line A = S·c + a was fitted to the standards "
          "by least squares and ε was calculated as ε = S / b."),
        T(f"Optik yol uzunluğu b = {s.get('path_length_cm', 1.0):g} cm.",
          f"Optical path length b = {s.get('path_length_cm', 1.0):g} cm."),
    ]
    if s.get("baseline_region_nm"):
        lo, hi = s["baseline_region_nm"]
        method.append(T(f"Baseline düzeltmesi: {lo:g}–{hi:g} nm bölgesinin ortalama absorbansı "
                        "(analitin absorplamadığı varsayılan bölge) spektrumdan çıkarılmıştır.",
                        f"Baseline correction: the mean absorbance of the {lo:g}–{hi:g} nm region "
                        "(assumed to contain no analyte absorption) was subtracted from the spectrum."))
    if analysis.unreliable is not None and analysis.unreliable.any():
        rngs = ", ".join(f"{lo:g}–{hi:g} nm" for lo, hi in
                         mask_to_ranges(analysis.wavelength_nm, analysis.unreliable))
        method.append(T(f"Güvenilmez bölgeler ({rngs}): A > 3 veya komşu noktalar arasında "
                        "ani sıçrama (detektöre yetersiz ışık / doyma). Bu bölgeler grafikte "
                        "gri gösterilmiş ve λ<sub>max</sub> aramasına dahil edilmemiştir.",
                        f"Unreliable regions ({rngs}): A > 3 or abrupt point-to-point jumps "
                        "(insufficient light at the detector / saturation). These regions are shaded "
                        "grey and were excluded from the λ<sub>max</sub> search."))
    if s.get("smoothing_window", 0) > 3:
        method.append(T(f"Gürültü azaltma: Savitzky–Golay filtresi ({s['smoothing_window']} nokta, "
                        "3. derece polinom).",
                        f"Noise reduction: Savitzky–Golay filter ({s['smoothing_window']} points, "
                        "3rd-order polynomial)."))
    cal = analysis.calibration
    if cal is not None:
        src = (T("kör çözeltinin tekrar ölçümlerinin standart sapması",
                 "the standard deviation of replicate blank measurements")
               if cal.sigma_source == "blank" else
               T("regresyonun artık standart sapması (s<sub>y/x</sub>)",
                 "the residual standard deviation of the regression (s<sub>y/x</sub>)"))
        method.append(T(f"Tayin ve ölçüm sınırları (ICH Q2): <b>LOD = 3.3·σ/S</b>, "
                        f"<b>LOQ = 10·σ/S</b>; σ = {src}.",
                        f"Limits of detection and quantification (ICH Q2): <b>LOD = 3.3·σ/S</b>, "
                        f"<b>LOQ = 10·σ/S</b>, where σ is {src}."))
        method.append(T("Numune konsantrasyonlarının belirsizliği kalibrasyon doğrusundan "
                        "s<sub>x0</sub> = (s<sub>y/x</sub>/S)·√(1/m + 1/n + (ȳ₀ − ȳ)² / (S²·Σ(xᵢ − x̄)²)) "
                        "ile hesaplanmıştır (m: numune tekrar sayısı, n: standart sayısı).",
                        "The uncertainty of sample concentrations was obtained from the calibration line as "
                        "s<sub>x0</sub> = (s<sub>y/x</sub>/S)·√(1/m + 1/n + (ȳ₀ − ȳ)² / (S²·Σ(xᵢ − x̄)²)) "
                        "(m: number of sample replicates, n: number of standards)."))
    story += [Paragraph(m, st["body"]) for m in method]

    # --- Spektrum ---
    sec, fig_no, tab_no = 2, 1, 1
    if analysis.wavelength_nm is not None:
        fig = plot_spectrum(analysis.wavelength_nm, analysis.absorbance_processed,
                            lambda_max=analysis.lambda_max, unreliable=analysis.unreliable,
                            title=f"{info.analyte} {T('UV-Vis spektrumu', 'UV-Vis spectrum')}".strip(),
                            lang=lang)
        lm = analysis.lambda_max
        story.append(KeepTogether([
            Paragraph(f"{sec}. {T('Absorpsiyon spektrumu', 'Absorption spectrum')}", st["h2"]),
            _fig_image(fig, 15),
            Paragraph(T(f"Şekil {fig_no}. İşlenmiş absorpsiyon spektrumu. ",
                        f"Figure {fig_no}. Processed absorption spectrum. ")
                      + f"λ<sub>max</sub> = {lm[0]:.0f} nm, A = {lm[1]:.3f}.", st["small"]),
        ]))
        sec += 1
        fig_no += 1

    # --- Kalibrasyon ---
    if cal is not None:
        std = analysis.standards
        fig = plot_calibration(std["concentration_mol_L"], std["absorbance"], cal, lang=lang)
        story.append(KeepTogether([
            Paragraph(f"{sec}. {T('Kalibrasyon', 'Calibration')}", st["h2"]),
            _fig_image(fig, 11),
            Paragraph(T(f"Şekil {fig_no}. Kalibrasyon standartları ve doğrusal regresyon.",
                        f"Figure {fig_no}. Calibration standards and linear regression."), st["small"]),
        ]))
        story.append(Spacer(1, 6))
        params = [
            [T("Parametre", "Parameter"), T("Değer", "Value"), T("Birim", "Unit")],
            [T("Eğim, S", "Slope, S"), fmt_with_uncertainty(cal.slope, cal.slope_stderr), "L·mol⁻¹"],
            [T("Kesim noktası, a", "Intercept, a"), fmt_with_uncertainty(cal.intercept, cal.intercept_stderr), "—"],
            ["R²", f"{cal.r_squared:.5f}", "—"],
            ["s<sub>y/x</sub>", fmt_sci(cal.s_yx), T("absorbans", "absorbance")],
            [T("Molar absorptivite, ε", "Molar absorptivity, ε"), fmt_sci(cal.molar_absorptivity, 4),
             "L·mol⁻¹·cm⁻¹"],
            [f"σ ({T('kör', 'blank') if cal.sigma_source == 'blank' else 's<sub>y/x</sub>'})",
             fmt_sci(cal.sigma), T("absorbans", "absorbance")],
            ["LOD", fmt_sci(cal.lod_mol_L), "mol/L"],
            ["LOQ", fmt_sci(cal.loq_mol_L), "mol/L"],
            [T("Standart sayısı, n", "Number of standards, n"), str(cal.n), "—"],
        ]
        story.append(KeepTogether([
            Paragraph(T(f"Tablo {tab_no}. Kalibrasyon parametreleri (± değerler standart hatadır).",
                        f"Table {tab_no}. Calibration parameters (± values are standard errors)."), st["small"]),
            _table(params, [5, 6, 4], st),
        ]))
        g = std.groupby("concentration_mol_L")["absorbance"]
        rows = [["c (mol/L)", "n", T("Ortalama A", "Mean A"), T("Std. sapma A", "SD of A")]]
        for c, grp in g:
            rows.append([fmt_sci(c), str(len(grp)), f"{grp.mean():.4f}",
                         f"{grp.std(ddof=1):.4f}" if len(grp) > 1 else "—"])
        story += [Spacer(1, 6), KeepTogether([
            Paragraph(T(f"Tablo {tab_no + 1}. Kalibrasyon standartları.",
                        f"Table {tab_no + 1}. Calibration standards."), st["small"]),
            _table(rows, [4, 2, 4, 4], st),
        ])]
        sec += 1
        tab_no += 2

    # --- Numuneler ---
    if analysis.samples:
        rows = [[T("Numune", "Sample"), "n", T("Ortalama A", "Mean A"), "c (mol/L)", T("Durum", "Status")]]
        for r in analysis.samples:
            c_txt = (f"< {fmt_sci(cal.lod_mol_L)}" if r.status == "< LOD"
                     else fmt_with_uncertainty(r.concentration_mol_L, r.uncertainty_mol_L))
            rows.append([r.name, str(r.n_replicates), f"{r.mean_absorbance:.4f}", c_txt,
                         status_text(r.status, lang)])
        story.append(KeepTogether([
            Paragraph(f"{sec}. {T('Numune sonuçları', 'Sample results')}", st["h2"]),
            Paragraph(T(f"Tablo {tab_no}. Numune sonuçları.", f"Table {tab_no}. Sample results."), st["small"]),
            _table(rows, [3.5, 1.2, 2.6, 5.4, 4.3], st),
            Spacer(1, 3),
            Paragraph(T("c ± s<sub>x0</sub>. Durum: “LOD–LOQ arası” = analit tespit edildi ancak "
                        "güvenilir sayısal değer verilemez; “Aralık dışı” = en derişik standardın "
                        "üstünde, numune seyreltilip tekrar ölçülmelidir.",
                        "c ± s<sub>x0</sub>. Status: “between LOD and LOQ” = analyte detected but not "
                        "reliably quantifiable; “above range” = above the most concentrated standard, the "
                        "sample should be diluted and re-measured."), st["small"]),
        ]))
        sec += 1

    # --- Uyarılar ---
    warnings = list(cal.warnings) if cal else []
    if warnings:
        story.append(Paragraph(f"{sec}. {T('Uyarılar', 'Remarks')}", st["h2"]))
        story += [Paragraph(f"• {localize(w, lang)}", st["body"]) for w in warnings]
        sec += 1

    story += discussion_story(info, st, sec)
    return build_pdf(story, info, info.title or T("UV-Vis Raporu", "UV-Vis Report"))
