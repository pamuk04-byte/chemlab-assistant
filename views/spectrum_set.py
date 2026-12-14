"""Sayfa: "Spektrum seti": her standart/numune ayrı spektrum dosyası.

Dosya adları konsantrasyonu içerir: 2E-4KMNO4.txt (standart, mol/L), KMNO4UNK.txt
(bilinmeyen), MIXTUREUNK.txt (karışım). Hesaplar chemlab.analysis.analyze_spectrum_set'te.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from chemlab.analysis import analyze_spectrum_set
from chemlab.io import pretty_analyte, read_spectrum_set
from chemlab.plotting import plot_calibration, plot_cross_calibration, plot_spectra_overlay
from chemlab.i18n import tr_en
from chemlab.report import ReportInfo, build_spectrum_set_report, fmt_sci, fmt_with_uncertainty

EXAMPLE_SET = Path(__file__).resolve().parent.parent / "data" / "examples" / "spectrum_set"

st.title("📚 Spektrum seti")
st.caption("Her standart ve numune ayrı bir spektrum dosyası. Konsantrasyon dosya adından "
           "okunur: **2E-4KMNO4.txt** → 2 × 10⁻⁴ mol/L KMnO₄ standardı, **KMNO4UNK.txt** → "
           "bilinmeyen, **MIXTUREUNK.txt** → karışım.")

# ---------------- Kenar çubuğu ----------------
with st.sidebar:
    st.header("1. Dosyalar")
    uploads = st.file_uploader("Spektrum dosyaları (hepsini birlikte seç)", type=["txt", "csv"],
                               accept_multiple_files=True)
    use_example = st.toggle("Örnek seti kullan (KMnO₄ + NiCl₂)", value=True,
                            help="Hiç dosya yüklemediğinde sentetik örnek set gösterilir.")
    st.header("2. Ayarlar")
    path_cm = st.number_input(
        "Yol uzunluğu b (cm)", 0.01, 10.0, 1.0, 0.1,
        help="Ölçümde kullanılan küvetin optik yol uzunluğu. Yalnızca molar absorptivite "
             "ε = S / b değerini değiştirir. Grafikler ve numune konsantrasyonları değişmez: "
             "standartlar ve numuneler aynı küvetle ölçüldüğü için b sonuçtan sadeleşir.")
    smooth = st.slider("Smoothing penceresi (nokta, 0 = kapalı)", 0, 51, 11, 2)
    do_baseline = st.checkbox("Baseline düzeltmesi", value=False,
                              help="Seçilen bölgenin ortalaması her spektrumdan çıkarılır. "
                                   "Tüm analitlerin absorplamadığı bir bölge seçilmeli.")
    bl = st.slider("Baseline bölgesi (nm)", 190, 1100, (680, 700), disabled=not do_baseline)
    r2_thr = st.number_input("R² uyarı eşiği", 0.0, 1.0, 0.900, 0.005, format="%.3f")
    use_int = st.checkbox(
        "Karışımda kesim noktalarını kullan", value=False,
        help="Kapalı: A = Σ Sᵢ·cᵢ (kör düzeltmeli ideal durum). Açık: kalibrasyon kesim "
             "noktaları karışım absorbansından çıkarılır; kesim noktaları sıfırdan belirgin "
             "farklıysa daha uygun olabilir.")

sources = list(uploads) if uploads else (sorted(EXAMPLE_SET.glob("*.txt")) if use_example else [])
if not sources:
    st.info("Soldan spektrum dosyalarını yükle (Cmd/Ctrl ile çoklu seçim) ya da örnek seti aç.")
    st.stop()

records, errors = read_spectrum_set(sources)
for e in errors:
    st.warning(f"Atlandı: {e}")
if not records:
    st.error("Okunabilen spektrum yok.")
    st.stop()

settings = dict(path_length_cm=path_cm, smoothing_window=smooth,
                baseline_region_nm=bl if do_baseline else None, r2_threshold=r2_thr,
                mixture_use_intercepts=use_int)
try:
    auto = analyze_spectrum_set(records, **settings)
except ValueError as e:
    st.error(f"Analiz yapılamadı: {e}")
    st.stop()

# ---------------- Dosya özeti ----------------
with st.expander(f"Okunan dosyalar ({len(records)})", expanded=False):
    st.dataframe(pd.DataFrame([{
        "Dosya": p.record.name,
        "Tür": "Standart" if p.record.kind == "standard" else "Bilinmeyen",
        "Analit": pretty_analyte(p.record.analyte),
        "c (mol/L)": fmt_sci(p.record.concentration_mol_L) if p.record.concentration_mol_L else "—",
        "λmax (nm)": f"{p.lambda_max[0]:.0f}" if p.lambda_max else "—",
    } for p in auto.spectra]), hide_index=True, width="stretch")

codes = list(auto.analytes)
tab_names = [pretty_analyte(c) for c in codes]
if auto.mixtures:
    tab_names.append("🧪 Karışım")
has_cross = len(auto.cross) > 0 and auto.cross["analyte"].nunique() >= 2
if has_cross:
    tab_names.append("📐 ε (iki λ)")
tab_names.append("📄 Rapor")
tabs = st.tabs(tab_names)

# Önce her sekmede dalga boyu girişi; sonra analiz bu değerlerle yeniden yapılır.
file_sig = "|".join(sorted(r.name for r in records))
overrides = {}
for code, tab in zip(codes, tabs):
    a = auto.analytes[code]
    with tab:
        wl = st.number_input(
            f"Analiz dalga boyu (nm): otomatik değer {a.wavelength_nm:g} nm "
            "(en derişik standardın λmax'ı)",
            min_value=100.0, max_value=1200.0, value=float(a.wavelength_nm), step=1.0,
            key=f"wl_{code}_{file_sig}")
        if wl != a.wavelength_nm:
            overrides[code] = wl

res = analyze_spectrum_set(records, wavelengths_nm=overrides, **settings) if overrides else auto

# ---------------- Analit sekmeleri ----------------
for code, tab in zip(codes, tabs):
    a = res.analytes[code]
    cal = a.calibration
    with tab:
        spectra = [p for p in res.spectra if p.record.analyte == code]
        st.pyplot(plot_spectra_overlay(spectra, a.wavelength_nm, title=f"{a.label} spektrumları"),
                  clear_figure=True)
        c1, c2 = st.columns([3, 2])
        if cal is not None:
            c1.pyplot(plot_calibration(a.standards["concentration_mol_L"], a.standards["absorbance"],
                                       cal, title=f"{a.label} kalibrasyonu, {a.wavelength_nm:g} nm"),
                      clear_figure=True)
            c2.dataframe(pd.DataFrame({
                "Parametre": ["Eğim S (L·mol⁻¹)", "Kesim a", "R²", "ε (L·mol⁻¹·cm⁻¹)",
                              "LOD (mol/L)", "LOQ (mol/L)"],
                "Değer": [fmt_with_uncertainty(cal.slope, cal.slope_stderr),
                          fmt_with_uncertainty(cal.intercept, cal.intercept_stderr),
                          f"{cal.r_squared:.5f}", fmt_sci(cal.molar_absorptivity, 4),
                          fmt_sci(cal.lod_mol_L), fmt_sci(cal.loq_mol_L)],
            }), hide_index=True, width="stretch")
        c2.dataframe(a.standards.assign(
            concentration_mol_L=a.standards["concentration_mol_L"].map(fmt_sci),
            absorbance=a.standards["absorbance"].round(4),
        ).rename(columns={"name": "Standart", "concentration_mol_L": "c (mol/L)",
                          "absorbance": f"A ({a.wavelength_nm:g} nm)"}),
            hide_index=True, width="stretch")
        if a.unknowns:
            st.subheader("Bilinmeyen numune(ler)")
            st.dataframe(pd.DataFrame([{
                "Numune": u.name, f"A ({a.wavelength_nm:g} nm)": round(u.mean_absorbance, 4),
                "c (mol/L)": (f"< {fmt_sci(cal.lod_mol_L)}" if u.status == "< LOD"
                              else fmt_with_uncertainty(u.concentration_mol_L, u.uncertainty_mol_L)),
                "Durum": u.status,
            } for u in a.unknowns]), hide_index=True, width="stretch")
        for w in a.warnings + (cal.warnings if cal else []):
            st.warning(w)

# ---------------- Karışım ----------------
if res.mixtures:
    with tabs[len(codes)]:
        st.markdown(
            "**Vierordt yöntemi:** absorbanslar toplanabilir, "
            "A(λ) = Σ Sᵢ(λ)·cᵢ. Her analitin analiz dalga boyunda bir denklem kurulur ve "
            "doğrusal sistem çözülür. Dalga boylarını analit sekmelerinden değiştirebilirsin.")
        for m in res.mixtures:
            st.subheader(m.name)
            cols = st.columns(len(m.analytes))
            for col, an, c in zip(cols, m.analytes, m.concentrations_mol_L):
                col.metric(pretty_analyte(an), f"{fmt_sci(c)} mol/L")
            st.dataframe(pd.DataFrame({
                "Bileşen": [pretty_analyte(x) for x in m.analytes],
                "Analiz λ (nm)": m.wavelengths_nm,
                "A karışım": [round(x, 4) for x in m.absorbances],
                "c (mol/L)": [fmt_sci(x) for x in m.concentrations_mol_L],
            }), hide_index=True, width="stretch")
            st.caption(f"Koşul sayısı: {m.condition_number:.2f} (≈1 ideal; büyükse bileşen "
                       "spektrumları seçilen dalga boylarında birbirine benziyor, sonuç hassas).")
            for w in m.warnings:
                st.warning(w)
            mix_spec = [p for p in res.spectra if p.record.name == m.name]
            st.pyplot(plot_spectra_overlay(mix_spec, title=f"{m.name} spektrumu"), clear_figure=True)
for w in res.warnings:
    st.warning(w)

# ---------------- Çapraz kalibrasyon / ε tablosu (CHEM 335 Exp 1, Data Analysis 1–2) ----------------
if has_cross and len(res.cross):
    with tabs[-2]:
        st.markdown("Her maddenin **her iki analiz dalga boyundaki** kalibrasyon doğrusu ve molar "
                    "absorptivitesi (ε = S/b). Köşegen dışı değerler, bir maddenin diğerinin λmax'ındaki "
                    "katkısıdır; karışım hesabı bu tabloyla yapılır.")
        st.pyplot(plot_cross_calibration(res.cross_points, res.cross), clear_figure=True)
        cr = res.cross.assign(
            Analit=res.cross["analyte"].map(pretty_analyte),
            **{"λ (nm)": res.cross["wavelength_nm"],
               "Eğim S (L·mol⁻¹)": res.cross["slope"].map(lambda v: fmt_sci(v, 4)),
               "Kesim a": res.cross["intercept"].round(4),
               "R²": res.cross["r_squared"].round(5),
               "ε (L·mol⁻¹·cm⁻¹)": res.cross["epsilon"].map(lambda v: fmt_sci(v, 4))})
        st.dataframe(cr[["Analit", "λ (nm)", "Eğim S (L·mol⁻¹)", "Kesim a", "R²", "ε (L·mol⁻¹·cm⁻¹)"]],
                     hide_index=True, width="stretch")

# ---------------- Rapor ----------------
# Fragment: "PDF oluştur"a basınca yalnızca bu bölüm yeniden çalışır. Böylece sayfa baştan
# çizilmez, açık sekme ilk sekmeye dönmez ve sunucuda işlem daha hızlı biter.
@st.fragment
def _report_section(res, codes):
    st.subheader("PDF lab raporu")
    lang = "en" if st.radio("Rapor dili / Report language", ["English", "Türkçe"], horizontal=True,
                            key="set_lang") == "English" else "tr"
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    c1, c2 = st.columns(2)
    info = ReportInfo(
        experiment=c1.text_input(T("Deney adı", "Experiment"), T("UV-Vis ile tek ve iki bileşenli tayin", "Single- and two-component determination by UV-Vis spectrophotometry")),
        analyte=c2.text_input(T("Analit(ler)", "Analyte(s)"), ", ".join(pretty_analyte(c) for c in codes)),
        author=c1.text_input(T("Hazırlayan", "Prepared by")),
        instrument=c2.text_input(T("Cihaz", "Instrument"), T("UV-Vis spektrofotometre, 1 cm küvet", "UV-Vis spectrophotometer, 1 cm cuvette")),
        report_date=c1.date_input(T("Tarih", "Date"), date.today()).strftime("%d %B %Y" if lang == "en" else "%d.%m.%Y"),
        purpose=st.text_area(T("Amaç (isteğe bağlı)", "Purpose (optional)")),
        notes=st.text_area(T("Tartışma / notlar (isteğe bağlı)", "Discussion (optional)")),
        language=lang,
    )
    if st.button("PDF oluştur", type="primary"):
        with st.spinner("Rapor hazırlanıyor… (grafikler çiziliyor, birkaç saniye sürebilir)"):
            st.session_state["set_pdf"] = build_spectrum_set_report(res, info)
    if "set_pdf" in st.session_state:
        st.success("PDF hazır ✓ Aşağıdaki düğmeyle indir. Verileri veya bilgileri "
                   "değiştirirsen tekrar ‘PDF oluştur’a bas.")
        st.download_button("📥 PDF raporu indir", st.session_state["set_pdf"],
                           file_name="spektrum_seti_rapor.pdf", mime="application/pdf", on_click="ignore")


with tabs[-1]:
    _report_section(res, codes)
