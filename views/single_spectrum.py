"""ChemLab Assistant: Streamlit web arayüzü.

Sayfa: "Tek spektrum". Uygulamayı başlatmak için proje kökünden:  streamlit run app.py

Bu dosya yalnızca arayüzdür: hesapların hepsi chemlab paketinde yapılır
(chemlab.analysis.run_uvvis_analysis), PDF chemlab.report ile üretilir.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from chemlab.analysis import run_uvvis_analysis
from chemlab.io import read_calibration, read_replicates, read_samples, read_uvvis_spectrum
from chemlab.plotting import plot_calibration, plot_spectrum
from chemlab.processing import mask_to_ranges
from chemlab.i18n import tr_en
from chemlab.report import ReportInfo, build_uvvis_report, fmt_sci, fmt_with_uncertainty

EXAMPLES = Path(__file__).resolve().parent.parent / "data" / "examples"

st.title("🧪 Tek spektrum + kalibrasyon tablosu")
st.caption("Spektrum → kalibrasyon (Beer-Lambert) → numune konsantrasyonu → PDF lab raporu")


def _load(reader, upload, example_name: str, use_example: bool):
    """Yüklenen dosyayı (yoksa ve isteniyorsa örnek dosyayı) okur. Hata olursa None döner."""
    src = upload if upload is not None else (EXAMPLES / example_name if use_example else None)
    if src is None:
        return None
    try:
        return reader(src)
    except Exception as e:  # kullanıcıya okunabilir hata göster
        st.sidebar.error(f"{getattr(src, 'name', src)} okunamadı: {e}")
        return None


# ---------------- Kenar çubuğu: veri ----------------
with st.sidebar:
    st.header("1. Veriler")
    use_example = st.toggle("Örnek veriyi kullan (KMnO₄)", value=True,
                            help="Hiç dosya yüklemediğinde örnek veri gösterilir.")
    up_spec = st.file_uploader("Spektrum (dalga boyu nm, absorbans)", type=["csv", "txt"])
    up_std = st.file_uploader("Kalibrasyon standartları (c mol/L, absorbans)", type=["csv", "txt"])
    up_blank = st.file_uploader("Kör ölçümleri (absorbans, ≥10 tekrar önerilir)", type=["csv", "txt"])
    up_samp = st.file_uploader("Numuneler (numune adı, absorbans)", type=["csv", "txt"])
    # Kendi dosyanı yüklediysen örnek veri hiç kullanılmaz (verilerin karışmaması için).
    if use_example and any(u is not None for u in (up_spec, up_std, up_blank, up_samp)):
        use_example = False
        st.caption("Dosya yüklendiği için örnek veri kapatıldı.")

    st.header("2. Ayarlar")
    path_cm = st.number_input(
        "Yol uzunluğu b (cm)", 0.01, 10.0, 1.0, 0.1,
        help="Ölçümde kullanılan küvetin optik yol uzunluğu. Yalnızca molar absorptivite "
             "ε = S / b değerini değiştirir. Grafikler ve numune konsantrasyonları değişmez: "
             "standartlar ve numuneler aynı küvetle ölçüldüğü için b sonuçtan sadeleşir.")
    do_baseline = st.checkbox("Baseline düzeltmesi", value=use_example,
                              help="Seçilen bölgenin ortalaması tüm spektrumdan çıkarılır.")
    bl = st.slider("Baseline bölgesi (nm): analitin absorplamadığı aralık",
                   190, 1100, (650, 700), disabled=not do_baseline)
    smooth = st.slider("Smoothing penceresi (nokta, 0 = kapalı)", 0, 51, 11, 2)
    lw = st.slider("λmax arama aralığı (nm)", 190, 1100, (190, 1100),
                   help="Ör. kısa dalga boyundaki çözücü kesmesini dışlamak için daralt.")
    r2_thr = st.number_input("R² uyarı eşiği", 0.0, 1.0, 0.900, 0.005, format="%.3f")

spectrum = _load(read_uvvis_spectrum, up_spec, "kmno4_spectrum.csv", use_example)
standards = _load(read_calibration, up_std, "kmno4_calibration.csv", use_example)
blank = _load(read_replicates, up_blank, "kmno4_blank.csv", use_example)
samples = _load(read_samples, up_samp, "kmno4_samples.csv", use_example)

if spectrum is None and standards is None:
    st.info("Başlamak için soldan dosya yükle veya **Örnek veriyi kullan** seçeneğini aç.")
    st.stop()

tab_spec, tab_cal, tab_samp, tab_rep = st.tabs(
    ["📈 Spektrum", "📏 Kalibrasyon", "🧫 Numuneler", "📄 Rapor"])

# Numuneler sekmesinde tablo düzenlenebilir; analizden önce düzenlenmiş hali alınır.
with tab_samp:
    st.subheader("Numune ölçümleri")
    st.caption("Tabloyu düzenleyebilir, satır ekleyebilirsin. Aynı ada sahip satırlar "
               "aynı numunenin tekrar ölçümleri sayılır.")
    base = samples if samples is not None else pd.DataFrame({"name": ["Numune 1"], "absorbance": [None]})
    edited = st.data_editor(
        base.rename(columns={"name": "Numune", "absorbance": "Absorbans"}),
        num_rows="dynamic", width="stretch", key="samples_editor")
    samples_edited = (edited.rename(columns={"Numune": "name", "Absorbans": "absorbance"})
                      .dropna(subset=["absorbance"]))
    samples_edited["absorbance"] = pd.to_numeric(samples_edited["absorbance"], errors="coerce")
    samples_edited = samples_edited.dropna()

try:
    res = run_uvvis_analysis(
        spectrum=spectrum, standards=standards, blank_absorbance=blank,
        samples=samples_edited, path_length_cm=path_cm,
        baseline_region_nm=bl if do_baseline else None,
        smoothing_window=smooth, lambda_window_nm=lw, r2_threshold=r2_thr,
    )
except ValueError as e:
    st.error(f"Analiz yapılamadı: {e}")
    st.stop()
cal = res.calibration

# ---------------- Spektrum ----------------
with tab_spec:
    if res.wavelength_nm is None:
        st.info("Spektrum dosyası yok.")
    else:
        c1, c2 = st.columns([3, 1])
        c1.pyplot(plot_spectrum(res.wavelength_nm, res.absorbance_processed, res.lambda_max,
                                unreliable=res.unreliable),
                  clear_figure=True)
        c2.metric("λmax", f"{res.lambda_max[0]:.0f} nm")
        c2.metric("A(λmax)", f"{res.lambda_max[1]:.3f}")
        c2.caption("İşlenmiş spektrum (baseline + smoothing). Kalibrasyonu λmax'ta yapman önerilir.")
        if res.unreliable is not None and res.unreliable.any():
            rngs = ", ".join(f"{lo:g}–{hi:g} nm" for lo, hi in
                             mask_to_ranges(res.wavelength_nm, res.unreliable))
            st.warning(f"Güvenilmez bölge: {rngs}. A > 3 veya noktadan noktaya ani sıçrama var "
                       "(detektöre yeterli ışık ulaşmıyor). Bu bölge grafikte gri gösterildi ve "
                       "λmax aramasına katılmadı.")
        with st.expander("Ham ve işlenmiş veri tablosu"):
            st.dataframe(pd.DataFrame({
                "Dalga boyu (nm)": res.wavelength_nm,
                "A (ham)": res.absorbance_raw,
                "A (işlenmiş)": res.absorbance_processed,
            }), width="stretch", height=250)

# ---------------- Kalibrasyon ----------------
with tab_cal:
    if cal is None:
        st.info("Kalibrasyon dosyası yok.")
    else:
        c1, c2 = st.columns([3, 2])
        c1.pyplot(plot_calibration(res.standards["concentration_mol_L"],
                                   res.standards["absorbance"], cal), clear_figure=True)
        c2.dataframe(pd.DataFrame({
            "Parametre": ["Eğim S (L·mol⁻¹)", "Kesim a", "R²", "ε (L·mol⁻¹·cm⁻¹)",
                          f"σ ({'kör' if cal.sigma_source == 'blank' else 's_y/x'})",
                          "LOD (mol/L)", "LOQ (mol/L)", "n"],
            "Değer": [fmt_with_uncertainty(cal.slope, cal.slope_stderr),
                      fmt_with_uncertainty(cal.intercept, cal.intercept_stderr),
                      f"{cal.r_squared:.5f}", fmt_sci(cal.molar_absorptivity, 4),
                      fmt_sci(cal.sigma), fmt_sci(cal.lod_mol_L), fmt_sci(cal.loq_mol_L),
                      str(cal.n)],
        }), hide_index=True, width="stretch")
        for w in cal.warnings:
            st.warning(w)

# ---------------- Numune sonuçları ----------------
with tab_samp:
    st.subheader("Sonuçlar")
    if cal is None:
        st.info("Sonuç için kalibrasyon gerekli.")
    elif not res.samples:
        st.info("Numune ölçümü yok.")
    else:
        st.dataframe(pd.DataFrame([{
            "Numune": r.name, "n": r.n_replicates, "Ortalama A": round(r.mean_absorbance, 4),
            "c (mol/L)": (f"< {fmt_sci(cal.lod_mol_L)}" if r.status == "< LOD"
                          else fmt_with_uncertainty(r.concentration_mol_L, r.uncertainty_mol_L)),
            "Durum": r.status,
        } for r in res.samples]), hide_index=True, width="stretch")
        st.caption("c ± s_x0. “LOD–LOQ arası”: tespit edildi ama güvenilir sayısal değer verilemez. "
                   "“Aralık dışı”: en derişik standardın üstünde, seyreltip tekrar ölç.")

# ---------------- Rapor ----------------
# Fragment: "PDF oluştur"a basınca yalnızca bu bölüm yeniden çalışır. Böylece sayfa baştan
# çizilmez, açık sekme ilk sekmeye dönmez ve sunucuda işlem daha hızlı biter.
@st.fragment
def _report_section(res, use_example):
    st.subheader("PDF lab raporu")
    lang = "en" if st.radio("Rapor dili / Report language", ["English", "Türkçe"], horizontal=True,
                            key="uvvis_lang") == "English" else "tr"
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    c1, c2 = st.columns(2)
    info = ReportInfo(
        experiment=c1.text_input(T("Deney adı", "Experiment"), T("KMnO₄ tayini", "Determination of KMnO₄") if use_example else ""),
        analyte=c2.text_input(T("Analit", "Analyte"), "KMnO₄" if use_example else ""),
        author=c1.text_input(T("Hazırlayan", "Prepared by")),
        instrument=c2.text_input(T("Cihaz", "Instrument"), T("UV-Vis spektrofotometre, 1 cm küvet", "UV-Vis spectrophotometer, 1 cm cuvette")),
        report_date=c1.date_input(T("Tarih", "Date"), date.today()).strftime("%d %B %Y" if lang == "en" else "%d.%m.%Y"),
        purpose=st.text_area(T("Amaç (isteğe bağlı)", "Purpose (optional)")),
        notes=st.text_area(T("Tartışma / notlar (isteğe bağlı)", "Discussion (optional)")),
        language=lang,
    )
    if st.button("PDF oluştur", type="primary"):
        with st.spinner("Rapor hazırlanıyor… (grafikler çiziliyor, birkaç saniye sürebilir)"):
            st.session_state["uvvis_pdf"] = build_uvvis_report(res, info)
    if "uvvis_pdf" in st.session_state:
        st.success("PDF hazır ✓ Aşağıdaki düğmeyle indir. Verileri veya bilgileri "
                   "değiştirirsen tekrar ‘PDF oluştur’a bas.")
        st.download_button("📥 PDF raporu indir", st.session_state["uvvis_pdf"],
                           file_name="uvvis_rapor.pdf", mime="application/pdf", on_click="ignore")


with tab_rep:
    _report_section(res, use_example)
