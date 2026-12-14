"""Sayfa: "IR": FTIR spektrumu, pik bulma ve fonksiyonel grup önerileri."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from chemlab.analysis import analyze_ir
from chemlab.io import read_ir_spectrum
from chemlab.plotting import plot_ir_spectrum
from chemlab.processing import absorbance_to_transmittance
from chemlab.i18n import tr_en
from chemlab.report import ReportInfo, build_ir_report

EXAMPLES = Path(__file__).resolve().parent.parent / "data" / "examples"
EXAMPLE_FILES = {"Etil asetat (ester)": "ir_ethyl_acetate.csv",
                 "Benzoik asit (aromatik karboksilik asit)": "ir_benzoic_acid.csv"}
Y_LABELS = {"Otomatik": None, "%T (0–100)": "percent_t", "T (0–1)": "fraction_t",
            "Absorbans": "absorbance"}

st.title("🌈 IR spektroskopisi")
st.caption("Dalga sayısı (cm⁻¹) ve %T / T / absorbans sütunlu CSV/TXT. Pikler bulunur, standart "
           "korelasyon tablosundan fonksiyonel grup **adayları** önerilir.")

with st.sidebar:
    st.header("1. Dosya")
    upload = st.file_uploader("IR spektrumu", type=["csv", "txt"])
    example = st.selectbox("…veya örnek", list(EXAMPLE_FILES), disabled=upload is not None)
    y_choice = st.selectbox("Y ekseni türü", list(Y_LABELS),
                            help="Otomatik: sütun adından, olmazsa değer aralığından tahmin edilir.")
    st.header("2. Pik bulma")
    smooth = st.slider("Smoothing penceresi (nokta, 0 = kapalı)", 0, 31, 9, 2)
    prom = st.slider("Pik eşiği (absorbans aralığının %'si)", 1, 20, 3) / 100
    max_peaks = st.slider("En fazla pik", 5, 40, 25)
    n_labels = st.slider("Grafikte etiketlenecek pik", 0, 25, 10)

src = upload if upload is not None else EXAMPLES / EXAMPLE_FILES[example]
try:
    spectrum, y_kind = read_ir_spectrum(src, y_kind=Y_LABELS[y_choice])
except Exception as e:
    st.error(f"Dosya okunamadı: {e}")
    st.stop()

res = analyze_ir(spectrum, y_kind, smoothing_window=smooth, rel_prominence=prom, max_peaks=max_peaks)
name = getattr(src, "name", Path(str(src)).name)
st.caption(f"**{name}**: {len(spectrum)} nokta, "
           f"{spectrum['wavenumber_cm-1'].min():.0f}–{spectrum['wavenumber_cm-1'].max():.0f} cm⁻¹, "
           f"y ekseni: **{[k for k, v in Y_LABELS.items() if v == y_kind][0]}**")

tab_spec, tab_peaks, tab_rep = st.tabs(["📈 Spektrum", "📋 Pikler ve atamalar", "📄 Rapor"])

with tab_spec:
    st.pyplot(plot_ir_spectrum(spectrum["wavenumber_cm-1"],
                               absorbance_to_transmittance(res.absorbance_smoothed),
                               res.peaks, n_labels=n_labels, title=name), clear_figure=True)
    if res.summary:
        st.subheader("Fonksiyonel grup yorumu")
        for x in res.summary:
            st.markdown(f"- {x}")
        st.caption("Otomatik öneri. Kesin yapı tayini için referans spektrum ve diğer "
                   "yöntemlerle doğrula.")

with tab_peaks:
    if res.peaks.empty:
        st.info("Pik bulunamadı; pik eşiğini düşürmeyi dene.")
    else:
        st.dataframe(pd.DataFrame({
            "ν̃ (cm⁻¹)": res.peaks["wavenumber_cm-1"],
            "%T": res.peaks["transmittance_pct"].round(1),
            "Şiddet": res.peaks["intensity"],
            "FWHM (cm⁻¹)": res.peaks["fwhm_cm-1"].round(0),
            "Bölge": res.peaks["region"],
            "Olası atama": res.peaks["assignment"],
            "Diğer adaylar": res.peaks["alternatives"],
        }), hide_index=True, width="stretch")
        st.caption("1500 cm⁻¹ altı parmak izi bölgesidir: atamalar tek başına güvenilir değildir.")

# ---------------- Rapor ----------------
# Fragment: "PDF oluştur"a basınca yalnızca bu bölüm yeniden çalışır. Böylece sayfa baştan
# çizilmez, açık sekme ilk sekmeye dönmez ve sunucuda işlem daha hızlı biter.
@st.fragment
def _report_section(res, default_name):
    st.subheader("PDF lab raporu")
    lang = "en" if st.radio("Rapor dili / Report language", ["English", "Türkçe"], horizontal=True,
                            key="ir_lang") == "English" else "tr"
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    c1, c2 = st.columns(2)
    info = ReportInfo(
        experiment=c1.text_input(T("Deney adı", "Experiment"), T("IR ile fonksiyonel grup tayini", "Functional group identification by IR spectroscopy")),
        analyte=c2.text_input(T("Numune", "Sample"), default_name),
        author=c1.text_input(T("Hazırlayan", "Prepared by")),
        instrument=c2.text_input(T("Cihaz", "Instrument"), T("FTIR spektrometre (ATR)", "FTIR spectrometer (ATR)")),
        report_date=c1.date_input(T("Tarih", "Date"), date.today()).strftime("%d %B %Y" if lang == "en" else "%d.%m.%Y"),
        purpose=st.text_area(T("Amaç (isteğe bağlı)", "Purpose (optional)")),
        notes=st.text_area(T("Tartışma / notlar (isteğe bağlı)", "Discussion (optional)")),
        language=lang,
    )
    if st.button("PDF oluştur", type="primary"):
        with st.spinner("Rapor hazırlanıyor… (grafikler çiziliyor, birkaç saniye sürebilir)"):
            st.session_state["ir_pdf"] = build_ir_report(res, info)
    if "ir_pdf" in st.session_state:
        st.success("PDF hazır ✓ Aşağıdaki düğmeyle indir. Verileri veya bilgileri "
                   "değiştirirsen tekrar ‘PDF oluştur’a bas.")
        st.download_button("📥 PDF raporu indir", st.session_state["ir_pdf"],
                           file_name="ir_rapor.pdf", mime="application/pdf", on_click="ignore")


with tab_rep:
    _report_section(res, example.split(" (")[0] if upload is None else "")
