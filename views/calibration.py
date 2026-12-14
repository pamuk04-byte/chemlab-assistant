"""Sayfa: "Genel kalibrasyon": floresans, AAS, alev fotometresi, ISE, HPLC (CHEM 335 Exp 3, 4, 5, 7, 9).

Hazır ayar seçilince birimler, model ve örnek veri dolar; tablolar düzenlenerek kendi
ölçümleriniz girilir. Hesaplar chemlab.analysis.general_calibration'da.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from chemlab.analysis.general_calibration import (
    UNIT_TO_MG_L, added_concentration, calibrate, standard_addition,
)
from chemlab.i18n import localize, status_text, tr_en
from chemlab.plotting.calibration_plots import plot_general_calibration, plot_standard_addition
from chemlab.presets import PRESETS
from chemlab.report import ReportInfo, fmt_sci, fmt_with_uncertainty
from chemlab.report.general_pdf import build_general_report

st.title("📏 Genel kalibrasyon")
st.caption("Herhangi bir sinyal–konsantrasyon kalibrasyonu: floresans, AAS, alev fotometresi, "
           "iyon seçici elektrot (Nernst), HPLC pik alanı. Standart katma, seyreltme, % hata, % (w/w).")

UNITS = ["ppm", "mg/L", "µg/L", "mg/mL", "g/L", "mol/L"]

with st.sidebar:
    st.header("1. Deney")
    key = st.selectbox("Hazır ayar (CHEM 335)", list(PRESETS), format_func=lambda k: PRESETS[k].title_tr)
    p = PRESETS[key]
    st.header("2. Model ve birimler")
    model = st.radio("Model", ["linear", "log"], index=0 if p.model == "linear" else 1, horizontal=True,
                     format_func=lambda m: "Doğrusal: y = S·c + a" if m == "linear" else "Log (ISE): E = E⁰ + S·log c",
                     key=f"model_{key}")
    signal_tr = st.text_input("Sinyal adı (rapor TR)", p.signal_tr, key=f"sig_tr_{key}")
    signal_en = st.text_input("Signal name (report EN)", p.signal_en, key=f"sig_en_{key}")
    conc_unit = st.selectbox("Standart konsantrasyon birimi", UNITS, index=UNITS.index(p.conc_unit), key=f"cu_{key}")
    out_opts = UNITS if conc_unit in UNIT_TO_MG_L else [conc_unit]
    out_unit = st.selectbox("Orijinal numune sonuç birimi", out_opts,
                            index=out_opts.index(p.out_unit) if p.out_unit in out_opts else 0, key=f"ou_{key}")
    z, temp = -1, 25.0
    if model == "log":
        z = int(st.number_input("İyon yükü z (F⁻: −1, Ca²⁺: +2)", -3, 3, p.z, 1, key=f"z_{key}"))
        temp = st.number_input("Sıcaklık (°C)", 0.0, 60.0, 25.0, 0.5, key=f"t_{key}")
    r2_thr = st.number_input("R² uyarı eşiği", 0.0, 1.0, 0.900, 0.005, format="%.3f", key=f"r2_{key}")
    st.header("3. İsteğe bağlı")
    blank_txt = st.text_input("Kör sinyalleri (virgülle, LOD/LOQ için)", "", key=f"blank_{key}",
                              help="Boş bırakılırsa σ olarak s_y/x kullanılır.")
    solid = st.checkbox("Katı numune: % (w/w) hesapla", value=p.sample_mass_mg is not None, key=f"solid_{key}")
    mass = vol = None
    if solid:
        mass = st.number_input("Numune kütlesi (mg)", 0.0, 1e6, p.sample_mass_mg or 200.0, key=f"mass_{key}")
        vol = st.number_input("Çözüldüğü balon hacmi (mL)", 0.0, 1e5, p.flask_volume_mL or 250.0, key=f"vol_{key}")

if p.note_tr:
    st.info(p.note_tr)

try:
    blank = np.array([float(v) for v in blank_txt.replace(";", ",").split(",") if v.strip()]) if blank_txt else None
except ValueError:
    st.error("Kör sinyallerini sayı olarak gir, ör. 0.001, 0.002, -0.001")
    blank = None

has_sa = p.std_addition is not None or st.sidebar.checkbox("Standart katma bölümünü göster", key=f"sa_on_{key}")
tabs = st.tabs(["📋 Veri", "📊 Sonuçlar"] + (["➕ Standart katma"] if has_sa else []) + ["📄 Rapor"])

with tabs[0]:
    st.markdown(f"**Standartlar** · konsantrasyon **{conc_unit}**, sinyal: {signal_tr}")
    std_df = st.data_editor(
        p.standards.rename(columns={"analyte": "Analit", "concentration": "c", "signal": "Sinyal"}),
        num_rows="dynamic", width="stretch", key=f"std_{key}",
    ).rename(columns={"Analit": "analyte", "c": "concentration", "Sinyal": "signal"})
    st.markdown(f"**Numuneler** · aynı ada sahip satırlar tekrar ölçümdür; seyreltme faktörü ≥ 1; "
                f"referans ve sonuç birimi **{out_unit}**")
    smp_df = st.data_editor(
        p.samples.rename(columns={"analyte": "Analit", "name": "Numune", "signal": "Sinyal",
                                  "dilution": "Seyreltme faktörü", "reference": "Referans"}),
        num_rows="dynamic", width="stretch", key=f"smp_{key}",
    ).rename(columns={"Analit": "analyte", "Numune": "name", "Sinyal": "signal",
                      "Seyreltme faktörü": "dilution", "Referans": "reference"})

std_df = std_df.dropna(subset=["analyte", "concentration", "signal"])
analytes = list(dict.fromkeys(std_df["analyte"].astype(str)))
if not analytes:
    st.warning("Standart tablosuna en az 3 satır gir.")
    st.stop()

# Doğrusal aralık üst sınırları (önce girişler, sonra hesap).
with tabs[1]:
    limits = {}
    if model == "linear":
        cols = st.columns(len(analytes))
        for col, an in zip(cols, analytes):
            cmax = float(std_df.loc[std_df["analyte"].astype(str) == an, "concentration"].max())
            v = col.number_input(f"{an}: doğrusal aralık üst sınırı ({conc_unit})", 0.0, cmax * 10, cmax,
                                 key=f"lim_{key}_{an}", help="Bu değerin üstündeki standartlar kalibrasyona katılmaz.")
            limits[an] = v if v < cmax else None

results, errors = [], []
for an in analytes:
    try:
        results.append(calibrate(
            an, std_df[std_df["analyte"].astype(str) == an],
            smp_df[smp_df["analyte"].astype(str) == an].dropna(subset=["name", "signal"]),
            model=model, conc_unit=conc_unit, out_unit=out_unit, blank_signal=blank, z=z, temperature_C=temp,
            r2_threshold=r2_thr, exclude_above=limits.get(an), sample_mass_mg=mass, flask_volume_mL=vol))
    except ValueError as e:
        errors.append(f"{an}: {e}")

with tabs[1]:
    for e in errors:
        st.error(e)
    for r in results:
        st.subheader(r.analyte)
        c1, c2 = st.columns([3, 2])
        c1.pyplot(plot_general_calibration(r, signal_tr), clear_figure=True)
        rows = [("Eğim S", fmt_with_uncertainty(r.slope, r.slope_se)),
                ("Kesim noktası", fmt_with_uncertainty(r.intercept, r.intercept_se)),
                ("R²", f"{r.r_squared:.5f}"), ("n", str(r.n))]
        if r.model == "log":
            rows += [("Teorik Nernst eğimi (mV/dekat)", f"{r.nernst_theory_mV:.2f}"),
                     ("Nernst eğiminin %'si", f"{r.nernst_percent:.1f}")]
        else:
            rows += [(f"LOD ({conc_unit})", fmt_sci(r.lod)), (f"LOQ ({conc_unit})", fmt_sci(r.loq))]
            if r.linearity is not None and np.isfinite(r.linearity.p_value):
                rows.append(("Mandel testi p", f"{r.linearity.p_value:.3g} "
                                               f"({'doğrusal' if r.linearity.is_linear else 'doğrusal değil'})"))
        c2.dataframe(pd.DataFrame(rows, columns=["Parametre", "Değer"]), hide_index=True, width="stretch")
        if len(r.samples):
            s = r.samples
            show = pd.DataFrame({
                "Numune": s["name"], "n": s["n"], "Ort. sinyal": s["mean_signal"].map(lambda v: f"{v:.4g}"),
                f"c ({conc_unit})": [fmt_with_uncertainty(a, b) for a, b in zip(s["c_measured"], s["s_c"])],
                "Seyreltme": s["dilution"].map(lambda v: f"×{v:g}"),
                f"Orijinal ({out_unit})": [fmt_with_uncertainty(a, b) for a, b in zip(s["c_original"], s["s_original"])],
            })
            if s["reference"].notna().any():
                show[f"Referans ({out_unit})"] = s["reference"].map(lambda v: fmt_sci(v) if np.isfinite(v) else "—")
                show["% hata"] = s["pct_error"].map(lambda v: f"{v:.1f}" if np.isfinite(v) else "—")
            if s["pct_ww"].notna().any():
                show["% (w/w)"] = s["pct_ww"].map(lambda v: f"{v:.3f}" if np.isfinite(v) else "—")
            show["Durum"] = s["status"]
            st.dataframe(show, hide_index=True, width="stretch")
        for w in r.warnings:
            st.warning(w)

sa = sa_an = None
if has_sa:
    with tabs[2]:
        st.markdown("Numuneye artan miktarda standart eklenir; doğrunun x-eksenini kestiği nokta numunedeki "
                    "analit konsantrasyonudur. Matriks etkisi varsa dış kalibrasyondan daha güvenilirdir.")
        base = p.std_addition if p.std_addition is not None else pd.DataFrame({"added_mL": [0, 1, 2, 4.0],
                                                                                "signal": [np.nan] * 4})
        c1, c2, c3 = st.columns(3)
        c_std = c1.number_input(f"Eklenen standardın konsantrasyonu ({conc_unit})", 0.0, 1e6,
                                p.sa_c_std or 10.0, key=f"sa_cstd_{key}")
        v_flask = c2.number_input("Balon hacmi (mL)", 0.0, 1e4, p.sa_v_flask_mL or 50.0, key=f"sa_vf_{key}")
        v_sample = c3.number_input("Her balondaki numune hacmi (mL)", 0.0, 1e4, p.sa_v_sample_mL or 25.0,
                                   key=f"sa_vs_{key}")
        sa_df = st.data_editor(base.rename(columns={"added_mL": "Eklenen standart (mL)", "signal": "Sinyal"}),
                               num_rows="dynamic", width="stretch", key=f"sa_{key}").dropna()
        sa_an = st.selectbox("Dış kalibrasyonla karşılaştırılacak analit", [r.analyte for r in results], key=f"sa_an_{key}")
        ext = next((r for r in results if r.analyte == sa_an), None)
        try:
            sa = standard_addition(added_concentration(sa_df["Eklenen standart (mL)"], c_std, v_flask),
                                   sa_df["Sinyal"], v_sample or None, v_flask or None,
                                   external_slope=ext.slope if ext is not None and ext.model == "linear" else None)
            c1, c2 = st.columns([3, 2])
            c1.pyplot(plot_standard_addition(sa, conc_unit, signal_tr), clear_figure=True)
            c2.dataframe(pd.DataFrame([
                ("Eğim m", fmt_sci(sa.slope, 4)), ("R²", f"{sa.r_squared:.5f}"),
                (f"Balondaki c ({conc_unit})", fmt_with_uncertainty(sa.c_in_flask, sa.s_c_in_flask)),
                ("Seyreltme faktörü", f"{sa.dilution_factor:g}"),
                (f"Orijinal numune ({conc_unit})", fmt_with_uncertainty(sa.c_sample, sa.s_c_sample)),
                ("Eğim oranı m/S", f"{sa.matrix_ratio:.3f}" if sa.matrix_ratio else "—"),
            ], columns=["Parametre", "Değer"]), hide_index=True, width="stretch")
            if ext is not None and len(ext.samples):
                st.caption(f"Karşılaştırma: dış kalibrasyonla {ext.samples['name'].iloc[0]} = "
                           f"{fmt_with_uncertainty(ext.samples['c_original'].iloc[0], ext.samples['s_original'].iloc[0])} "
                           f"{out_unit}")
            for w in sa.warnings:
                st.warning(w)
        except ValueError as e:
            st.error(f"Standart katma hesaplanamadı: {e}")
            sa = None


@st.fragment
def _report_section(results, sa, sa_an, p):
    st.subheader("PDF lab raporu")
    lang = "en" if st.radio("Rapor dili / Report language", ["English", "Türkçe"], horizontal=True,
                            key="gen_lang") == "English" else "tr"
    T = lambda tr, en: tr_en(lang, tr, en)  # noqa: E731
    c1, c2 = st.columns(2)
    info = ReportInfo(
        experiment=c1.text_input(T("Deney adı", "Experiment"), T(p.title_tr, p.title_en)),
        analyte=c2.text_input(T("Analit / numune", "Analyte / sample"), ", ".join(r.analyte for r in results)),
        author=c1.text_input(T("Hazırlayan", "Prepared by")),
        instrument=c2.text_input(T("Cihaz", "Instrument")),
        report_date=c1.date_input(T("Tarih", "Date"), date.today()).strftime("%d %B %Y" if lang == "en" else "%d.%m.%Y"),
        purpose=st.text_area(T("Amaç (isteğe bağlı)", "Purpose (optional)")),
        notes=st.text_area(T("Tartışma / notlar (isteğe bağlı)", "Discussion (optional)")),
        language=lang,
    )
    if st.button("PDF oluştur", type="primary"):
        with st.spinner("Rapor hazırlanıyor…"):
            st.session_state[f"gen_pdf_{p.key}"] = build_general_report(
                results, signal_en if lang == "en" else signal_tr, info, sa=sa, sa_analyte=sa_an)
    if f"gen_pdf_{p.key}" in st.session_state:
        st.success("PDF hazır ✓ Aşağıdaki düğmeyle indir. Verileri veya bilgileri değiştirirsen tekrar "
                   "‘PDF oluştur’a bas.")
        st.download_button("📥 PDF raporu indir", st.session_state[f"gen_pdf_{p.key}"], file_name=f"{p.key}_rapor.pdf",
                           mime="application/pdf", on_click="ignore")


with tabs[-1]:
    if results:
        _report_section(results, sa, sa_an, p)
    else:
        st.info("Rapor için en az bir analitin kalibrasyonu gerekli.")
