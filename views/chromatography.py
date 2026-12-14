"""Sayfa: "GC / HPLC": alıkonma süreleri, çözünürlük, tabaka sayısı, koşul karşılaştırması.

Veriler tablolara elle girilir (ya da CSV yüklenir); tablolar örnek GC deneyiyle dolu açılır.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from chemlab.analysis import analyze_conditions, identify_peaks, interpret_conditions
from chemlab.analysis.chromatography import BASELINE_RS
from chemlab.io import read_retention_table, read_separation_table
from chemlab.plotting import plot_bp_vs_retention, plot_conditions_grid, plot_resolution_trends
from chemlab.i18n import tr_en
from chemlab.report import ReportInfo, build_gc_report

EX = Path(__file__).resolve().parent.parent / "data" / "examples"

st.title("⚗️ GC / HPLC: ayırma analizi")
st.caption("Alıkonma süresi (t_R) ve yarı yükseklik genişliği (w½) değerlerinden çözünürlük, "
           "teorik tabaka sayısı ve koşul karşılaştırması. Tüm süreler **dakika**.")

with st.sidebar:
    st.header("Deney koşulları")
    injector = st.text_input("Enjektör sıcaklığı", "250 °C")
    detector = st.text_input("Dedektör sıcaklığı", "300 °C")
    name1 = st.text_input("Erken çıkan bileşen", "p-Ksilen")
    name2 = st.text_input("Geç çıkan bileşen", "o-Ksilen")
    st.header("İsteğe bağlı")
    t_m = st.number_input("Ölü süre t_M (min)", 0.0, 100.0, 0.0, 0.001, format="%.3f",
                          help="Tutunmayan maddenin (GC'de ör. metan, hava) çıkış süresi. Verilirse "
                               "k ve α hesaplanır. Not: çözücü (DCM) tutunmayan madde değildir.")
    col_len = st.number_input("Kolon uzunluğu (m)", 0.0, 200.0, 0.0, 0.5,
                              help="Verilirse tabaka yüksekliği H = L/N (mm) hesaplanır.")
    st.header("CSV'den yükle")
    up_ret = st.file_uploader("Tanımlama tablosu (name, bp_C, tR_min)", type=["csv", "txt"])
    up_sep = st.file_uploader("Ayırma tablosu (temperature_C, flow_mL_min, tR1_min, …)",
                              type=["csv", "txt"])

ret0 = read_retention_table(up_ret or EX / "gc_identification.csv")
sep0 = read_separation_table(up_sep or EX / "gc_xylene_conditions.csv")

tab_id, tab_sep, tab_chrom, tab_rep = st.tabs(
    ["🔎 Tanımlama", "📊 Ayırma koşulları", "📈 Simüle kromatogramlar", "📄 Rapor"])

with tab_id:
    st.caption("Saf maddelerin aynı koşullarda ölçülen alıkonma süreleri. Satır ekleyip düzenleyebilirsin.")
    ret = st.data_editor(
        ret0.rename(columns={"name": "Madde", "bp_C": "Kaynama noktası (°C)", "tR": "t_R (min)"}),
        num_rows="dynamic", width="stretch", key="ret_editor",
    ).rename(columns={"Madde": "name", "Kaynama noktası (°C)": "bp_C", "t_R (min)": "tR"}).dropna(
        subset=["name", "tR"])
    if len(ret) and "bp_C" in ret and ret["bp_C"].notna().all():
        st.pyplot(plot_bp_vs_retention(ret), clear_figure=True)
    peaks_file = EX / "gc_mixture_peaks.csv"
    if up_ret is None and peaks_file.exists():
        st.subheader("Karışım kromatogramlarındaki tüm pikler (t_R, min)")
        allp = pd.read_csv(peaks_file).rename(columns=lambda c: c.replace("_min", ""))
        st.dataframe(allp.rename(columns={"temperature_C": "T (°C)", "flow_mL_min": "Akış (mL/min)"}),
                     hide_index=True, width="stretch")
        st.caption("Her koşulda elüsyon sırası aynı: DCM < Toluen < p-Ksilen < o-Ksilen. "
                   "Sıcaklık düştükçe veya akış azaldıkça tüm pikler geç çıkar.")
    st.subheader("Bilinmeyen pikleri tanımla")
    obs = st.text_input("Gözlenen t_R değerleri (min, virgülle)", "1.465, 1.492")
    tol = st.number_input("Tolerans (min)", 0.001, 0.5, 0.01, 0.001, format="%.3f")
    try:
        values = [float(v) for v in obs.replace(";", ",").split(",") if v.strip()]
        matches = identify_peaks(values, dict(zip(ret["name"], ret["tR"])), tol)
        st.dataframe(pd.DataFrame([{
            "t_R (min)": t, "Eşleşen madde": n or "— (tolerans dışında)",
            "Fark (min)": f"{d:+.3f}" if d is not None else "—"} for t, n, d in matches]),
            hide_index=True, width="stretch")
        st.caption("Tanımlama yalnızca referanslarla **aynı kolon, sıcaklık ve akışta** geçerlidir.")
    except ValueError:
        st.error("t_R değerlerini sayı olarak gir, ör. 1.465, 1.492")

with tab_sep:
    st.caption(f"{name1} / {name2} çiftinin farklı koşullardaki t_R ve w½ değerleri. "
               "‘Rs (elle)’: elle hesapladığın Rs'yi kontrol etmek için. ‘t_R referans’: aynı "
               "kromatogramdaki çözücü pikinin süresi; verilirse bağıl alıkonma "
               "(t_R2 − t_ref)/(t_R1 − t_ref) hesaplanır (t_M yokken seçiciliğin göstergesi).")
    labels = {"temperature_C": "T (°C)", "flow_mL_min": "Akış (mL/min)",
              "tR1": f"t_R {name1}", "wh1": f"w½ {name1}", "tR2": f"t_R {name2}",
              "wh2": f"w½ {name2}", "Rs_reported": "Rs (elle)", "tRef": "t_R referans (çözücü)",
              "h1": f"Yükseklik {name1} (pA)", "h2": f"Yükseklik {name2} (pA)"}
    sep = st.data_editor(sep0.rename(columns=labels), num_rows="dynamic", width="stretch",
                         key="sep_editor").rename(columns={v: k for k, v in labels.items()})
    sep = sep.dropna(subset=["temperature_C", "flow_mL_min", "tR1", "wh1", "tR2", "wh2"])
    if sep.empty:
        st.info("Tabloya en az bir koşul gir.")
        st.stop()
    res = analyze_conditions(sep, t_m=t_m or None, column_length_m=col_len or None)

    show = {"temperature_C": "T (°C)", "flow_mL_min": "Akış (mL/min)", "delta_tR": "Δt_R (min)",
            "Rs": "Rs", "Rs_reported": "Rs (elle)", "r_ref": "Bağıl alıkonma (ref.)",
            "area_ratio": f"Alan oranı {name2}/{name1}",
            "N1": f"N {name1}", "N2": f"N {name2}",
            "k1": f"k {name1}", "k2": f"k {name2}", "alpha": "α",
            "H1_mm": f"H {name1} (mm)", "H2_mm": f"H {name2} (mm)"}
    table = res[[c for c in show if c in res]].rename(columns=show)
    st.dataframe(table.style.format(precision=3).format(
        {f"N {name1}": "{:,.0f}", f"N {name2}": "{:,.0f}"}).apply(
        lambda r: ["font-weight: bold" if res.loc[r.name, "Rs"] >= BASELINE_RS else "" for _ in r],
        axis=1), hide_index=True, width="stretch")
    if "Rs_diff" in res and (res["Rs_diff"].abs() > 0.01).any():
        st.warning("Bazı satırlarda hesaplanan Rs, elle girilen değerden 0.01'den fazla farklı. "
                   "Hesabı veya okunan değerleri kontrol et.")
    elif "Rs_diff" in res:
        st.success("Hesaplanan Rs değerleri elle hesaplananlarla uyumlu.")
    if len(res) >= 2:
        st.pyplot(plot_resolution_trends(res), clear_figure=True)
    interp = interpret_conditions(res, ret if len(ret) else None)
    st.subheader("Yorum")
    for x in interp:
        st.markdown(f"- {x}")

with tab_chrom:
    st.caption("t_R, w½ ve (girildiyse) yüksekliklerden Gauss piklerle çizilmiştir: "
               "örtüşmeyi gösterir, kantitatif değildir.")
    st.pyplot(plot_conditions_grid(res, (name1, name2)), clear_figure=True)

# ---------------- Rapor ----------------
# Fragment: "PDF oluştur"a basınca yalnızca bu bölüm yeniden çalışır. Böylece sayfa baştan
# çizilmez, açık sekme ilk sekmeye dönmez ve sunucuda işlem daha hızlı biter.
@st.fragment
def _report_section(res, interp, names, ret, fixed):
    st.subheader("PDF lab raporu")
    lang = "en" if st.radio("Rapor dili / Report language", ["English", "Türkçe"], horizontal=True,
                            key="gc_lang") == "English" else "tr"
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    c1, c2 = st.columns(2)
    info = ReportInfo(
        experiment=c1.text_input(T("Deney adı", "Experiment"), T(f"{names[0]}/{names[1]} ayrılmasına sıcaklık ve akışın etkisi", f"Effect of temperature and flow rate on the separation of {names[0]} and {names[1]}")),
        analyte=c2.text_input(T("Numune", "Sample"), T(f"{names[0]} + {names[1]} karışımı", f"{names[0]} + {names[1]} mixture")),
        author=c1.text_input(T("Hazırlayan", "Prepared by")),
        instrument=c2.text_input(T("Cihaz", "Instrument"), T("Gaz kromatografi", "Gas chromatograph")),
        report_date=c1.date_input(T("Tarih", "Date"), date.today()).strftime("%d %B %Y" if lang == "en" else "%d.%m.%Y"),
        purpose=st.text_area(T("Amaç (isteğe bağlı)", "Purpose (optional)")),
        notes=st.text_area(T("Tartışma / notlar (isteğe bağlı)", "Discussion (optional)")),
        language=lang,
    )
    if st.button("PDF oluştur", type="primary"):
        with st.spinner("Rapor hazırlanıyor… (grafikler çiziliyor, birkaç saniye sürebilir)"):
            st.session_state["gc_pdf"] = build_gc_report(res, interp, names, ret, fixed, info)
    if "gc_pdf" in st.session_state:
        st.success("PDF hazır ✓ Aşağıdaki düğmeyle indir. Verileri veya bilgileri "
                   "değiştirirsen tekrar ‘PDF oluştur’a bas.")
        st.download_button("📥 PDF raporu indir", st.session_state["gc_pdf"],
                           file_name="gc_rapor.pdf", mime="application/pdf", on_click="ignore")


with tab_rep:
    _report_section(res, interp, (name1, name2), ret if len(ret) else None,
                    {"Enjektör sıcaklığı": injector, "Dedektör sıcaklığı": detector})
