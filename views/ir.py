"""Sayfa: "IR": FTIR spektrumu, pik bulma ve fonksiyonel grup önerileri."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from chemlab.analysis import analyze_ir
from chemlab.io import read_ir_spectrum
from chemlab.analysis.optics import compare_peak_lists
from chemlab.plotting import plot_ir_spectrum
from chemlab.plotting.tools_plots import plot_ir_compare
from chemlab.processing import absorbance_to_transmittance
from chemlab.i18n import tr_en
from chemlab.report import ReportInfo, build_ir_report

EXAMPLES = Path(__file__).resolve().parent.parent / "data" / "examples"
EXAMPLE_FILES = {"Etil asetat (ester)": "ir_ethyl_acetate.csv",
                 "Benzoik asit (aromatik karboksilik asit)": "ir_benzoic_acid.csv",
                 "Salisilik asit (o-hidroksibenzoik asit)": "ir_salicylic_acid.csv"}
NO_COMPARE = "(karşılaştırma yok)"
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
    st.header("3. Karşılaştırma (Exp 6)")
    upload_b = st.file_uploader("İkinci IR spektrumu", type=["csv", "txt"], key="ir_b",
                                help="Ör. benzoik ve salisilik asit, ya da aynı madde için KBr ve ATR.")
    example_b = st.selectbox("…veya örnek", [NO_COMPARE] + list(EXAMPLE_FILES), index=0,
                             disabled=upload_b is not None, key="ir_b_ex")
    tol = st.slider("Pik eşleştirme toleransı (cm⁻¹)", 5, 60, 35)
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

src_b = upload_b if upload_b is not None else (EXAMPLES / EXAMPLE_FILES[example_b]
                                                 if example_b != NO_COMPARE else None)
tab_list = ["📈 Spektrum", "📋 Pikler ve atamalar"] + (["🔀 Karşılaştırma"] if src_b is not None else []) + ["📄 Rapor"]
tabs = st.tabs(tab_list)
tab_spec, tab_peaks, tab_rep = tabs[0], tabs[1], tabs[-1]

if src_b is not None:
    with tabs[2]:
        try:
            spec_b, kind_b = read_ir_spectrum(src_b, y_kind=Y_LABELS[y_choice])
            res_b = analyze_ir(spec_b, kind_b, smoothing_window=smooth, rel_prominence=prom, max_peaks=max_peaks)
            name_b = getattr(src_b, "name", Path(str(src_b)).name)
            offset = st.slider("İkinci spektrumu yukarı kaydır (%T)", 0, 60, 0, 5)
            st.pyplot(plot_ir_compare((name, spectrum["wavenumber_cm-1"], absorbance_to_transmittance(res.absorbance_smoothed)),
                                      (name_b, spec_b["wavenumber_cm-1"], absorbance_to_transmittance(res_b.absorbance_smoothed)),
                                      offset=offset), clear_figure=True)
            cmp = compare_peak_lists(res.peaks["wavenumber_cm-1"], res_b.peaks["wavenumber_cm-1"], tol)
            look = lambda peaks, wn: (peaks.set_index("wavenumber_cm-1")["assignment"].get(wn, "—")  # noqa: E731
                                      if np.isfinite(wn) else "—")
            st.dataframe(pd.DataFrame({
                f"{name} (cm⁻¹)": cmp["wn_a"].map(lambda v: f"{v:.0f}" if np.isfinite(v) else "—"),
                f"{name_b} (cm⁻¹)": cmp["wn_b"].map(lambda v: f"{v:.0f}" if np.isfinite(v) else "—"),
                "Kayma (cm⁻¹)": cmp["shift_cm-1"].map(lambda v: f"{v:+.0f}" if np.isfinite(v) else "yalnız birinde"),
                "Atama (1. spektrum)": [look(res.peaks, w) for w in cmp["wn_a"]],
                "Atama (2. spektrum)": [look(res_b.peaks, w) for w in cmp["wn_b"]],
            }), hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            c1.markdown(f"**{name}**\n" + "\n".join(f"- {x}" for x in res.summary))
            c2.markdown(f"**{name_b}**\n" + "\n".join(f"- {x}" for x in res_b.summary))
            st.caption("Eşleşen piklerdeki kayma, yapısal farkları gösterir: ör. salisilik asitte molekül içi "
                       "H-bağı C=O bandını benzoik aside göre ~30 cm⁻¹ düşürür. KBr ve ATR karşılaştırmasında "
                       "ATR'de bağıl şiddetler düşük dalga sayısına doğru artar (nüfuz derinliği λ ile artar).")
        except Exception as e:
            st.error(f"İkinci spektrum okunamadı: {e}")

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
