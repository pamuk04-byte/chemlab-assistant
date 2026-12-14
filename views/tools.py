"""Sayfa: "Optik & TLC": CHEM 335 Exp 2 (fiber optik spektrometre) ve Exp 10 (TLC R_f)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from chemlab.analysis.general_calibration import calibrate
from chemlab.analysis.optics import band_stats, read_xy, rf_table, transmittance
from chemlab.io import parse_sample_name
from chemlab.plotting.calibration_plots import plot_general_calibration
from chemlab.processing import savgol_smooth
from chemlab.plotting.tools_plots import plot_absorbance_spectra, plot_intensity_spectra, plot_rf
from chemlab.report import fmt_sci, fmt_with_uncertainty

FO = Path(__file__).resolve().parent.parent / "data" / "examples" / "fiber_optic"

st.title("🔦 Optik & TLC")
tab2, tab10 = st.tabs(["Exp 2 · Fiber optik: T, A, EBW", "Exp 10 · TLC: R_f"])

# =============================================================== Exp 2
with tab2:
    st.caption("Ocean Optics gibi cihazların ham şiddet (sayım) dosyaları. T = I/I₀, A = −log T; "
               "filtreler için maksimum geçirgenlik dalga boyu ve etkin bant genişliği (EBW = FWHM).")
    use_ex = st.toggle("Örnek veriyi kullan", value=True, key="fo_ex")
    c1, c2 = st.columns(2)
    up_lamp = c1.file_uploader("Kaynak (lamba) spektrumu", type=["txt", "csv"], key="fo_lamp")
    up_filters = c1.file_uploader("Filtreli spektrumlar (birden fazla)", type=["txt", "csv"],
                                  accept_multiple_files=True, key="fo_filters")
    up_blank = c2.file_uploader("Kör (I₀, ör. su dolu küvet)", type=["txt", "csv"], key="fo_blank")
    up_std = c2.file_uploader("Standartlar + bilinmeyen (ad: 2E-5KMNO4.txt, KMNO4UNK.txt)",
                              type=["txt", "csv"], accept_multiple_files=True, key="fo_std")
    up_dark = c2.file_uploader("Karanlık sayım (isteğe bağlı)", type=["txt", "csv"], key="fo_dark")

    def _src(upload, name):
        return upload if upload is not None else (FO / name if use_ex else None)

    lamp_src = _src(up_lamp, "lamp.txt")
    filt_src = list(up_filters) or ([FO / "filter_green.txt", FO / "filter_red.txt"] if use_ex else [])
    blank_src = _src(up_blank, "blank.txt")
    std_src = list(up_std) or (sorted(FO.glob("*KMNO4*.txt")) if use_ex else [])
    dark = read_xy(up_dark) if up_dark is not None else None
    name_of = lambda s: Path(getattr(s, "name", str(s))).stem  # noqa: E731

    try:
        # --- 1) kaynak ve filtreler ---
        if lamp_src is not None:
            lamp = read_xy(lamp_src)
            grid = lamp["x"].to_numpy()
            dk = np.interp(grid, dark["x"], dark["y"]) if dark is not None else 0.0
            spectra = {name_of(lamp_src): lamp}
            rows, bands = [], {}
            for f in filt_src:
                df = read_xy(f)
                spectra[name_of(f)] = df
                t, _ = transmittance(np.interp(grid, df["x"], df["y"]), lamp["y"], dk)
                # Gürültülü tek noktalar (lambanın zayıf olduğu kenarlar) maksimum sanılmasın:
                ok = np.isfinite(t)
                if ok.sum() > 25:
                    t[ok] = savgol_smooth(t[ok], window=21, polyorder=3)
                b = band_stats(grid, t)
                bands[name_of(f)] = b
                # Yarı yükseklik sınırlarından biri ölçüm aralığının kenarındaysa band değil kesme filtresidir.
                edge = b["hi_nm"] >= grid.max() - 1 or b["lo_nm"] <= grid.min() + 1
                rows.append({"Filtre": name_of(f),
                             "Tür": "kesme (long/short-pass)" if edge else "bant geçiren",
                             "λmax (nm)": f"{b['lambda_max_nm']:.1f}",
                             "T_max (%)": f"{100 * b['y_max']:.1f}",
                             "EBW (nm)": "— (bant değil)" if edge else f"{b['ebw_nm']:.1f}",
                             "Yarı yükseklik aralığı (nm)": f"{b['lo_nm']:.0f}–{b['hi_nm']:.0f}"})
            lb = band_stats(grid, lamp["y"] - dk)
            st.subheader("1. Kaynak ve filtreler")
            st.pyplot(plot_intensity_spectra(spectra, "Emisyon / geçen ışık şiddeti", bands=bands), clear_figure=True)
            st.caption(f"Kaynak: en yüksek şiddet {lb['lambda_max_nm']:.0f} nm'de; yarı yükseklik genişliği "
                       f"{lb['ebw_nm']:.0f} nm (sürekli kaynak).")
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption("Filtre geçirgenliği T(λ) = I_filtreli / I_kaynak. EBW: geçirgenliğin maksimumun "
                           "yarısına düştüğü iki dalga boyu arasındaki fark. Kesme (long-pass) filtrelerde "
                           "üst sınır ölçüm aralığının sonudur.")

        # --- 2) KMnO4 kalibrasyonu ---
        if blank_src is not None and std_src:
            st.subheader("2. Geçirgenlik, absorbans ve kalibrasyon")
            blank = read_xy(blank_src)
            grid = blank["x"].to_numpy()
            dk = np.interp(grid, dark["x"], dark["y"]) if dark is not None else 0.0
            a_spec, std_rows, unk_rows = {}, [], []
            for f in std_src:
                kind, analyte, c = parse_sample_name(getattr(f, "name", str(f)))
                df = read_xy(f)
                _, a = transmittance(np.interp(grid, df["x"], df["y"]), blank["y"], dk)
                a_spec[name_of(f)] = a
                (std_rows if kind == "standard" else unk_rows).append((name_of(f), c, a))
            top = max(std_rows, key=lambda r: r[1])[2] if std_rows else None
            auto = float(grid[np.nanargmax(np.where((grid > 400) & (grid < 700), top, np.nan))]) if top is not None else 525.0
            wl = st.number_input("Analiz dalga boyu (nm): otomatik = en derişik standardın maksimumu",
                                 float(grid.min()), float(grid.max()), float(round(auto)), 1.0, key="fo_wl")
            win = st.slider("Ortalama penceresi (± nm)", 0, 10, 2, key="fo_win")
            m = np.abs(grid - wl) <= max(win, 0.25)
            st.pyplot(plot_absorbance_spectra(grid, a_spec, wl), clear_figure=True)
            stds = pd.DataFrame({"concentration": [r[1] for r in std_rows],
                                 "signal": [float(np.nanmean(r[2][m])) for r in std_rows]})
            smp = pd.DataFrame({"name": [r[0] for r in unk_rows],
                                "signal": [float(np.nanmean(r[2][m])) for r in unk_rows]})
            res = calibrate("KMnO₄" if std_rows else "?", stds, smp, conc_unit="mol/L", out_unit="mol/L",
                            check_linear=True)
            c1, c2 = st.columns([3, 2])
            c1.pyplot(plot_general_calibration(res, f"A ({wl:g} nm)"), clear_figure=True)
            c2.dataframe(pd.DataFrame([
                ("Eğim S = ε·b (L/mol)", fmt_with_uncertainty(res.slope, res.slope_se)),
                ("ε (L·mol⁻¹·cm⁻¹), b = 1 cm", fmt_sci(res.slope, 4)),
                ("Kesim noktası", fmt_with_uncertainty(res.intercept, res.intercept_se)),
                ("R²", f"{res.r_squared:.5f}")], columns=["Parametre", "Değer"]), hide_index=True, width="stretch")
            tbl = pd.DataFrame({"Çözelti": [r[0] for r in std_rows] + [r[0] for r in unk_rows],
                                "c (mol/L)": [fmt_sci(r[1]) for r in std_rows] + ["?"] * len(unk_rows),
                                f"T ({wl:g} nm)": [f"{10 ** -v:.4f}" for v in list(stds['signal']) + list(smp['signal'])],
                                f"A ({wl:g} nm)": [f"{v:.4f}" for v in list(stds['signal']) + list(smp['signal'])]})
            st.dataframe(tbl, hide_index=True, width="stretch")
            for _, s in res.samples.iterrows():
                st.success(f"**{s['name']}**: c = {fmt_with_uncertainty(s['c_measured'], s['s_c'])} mol/L "
                           f"(regresyon denklemiyle) · durum: {s['status']}")
            for w in res.warnings:
                st.warning(w)
            st.download_button("📥 Tabloyu CSV olarak indir", tbl.to_csv(index=False).encode("utf-8"),
                               "exp2_kmno4.csv", "text/csv", on_click="ignore")
    except ValueError as e:
        st.error(f"Dosya okunamadı veya hesaplanamadı: {e}")

# =============================================================== Exp 10
with tab10:
    st.caption("R_f = lekenin aldığı yol / çözücü cephesinin aldığı yol (ikisi de başlangıç çizgisinden, cm). "
               "Manueldeki eşitlikler: k = (1 − R_f)/R_f, CV = 1/R_f.")
    example = pd.DataFrame({
        "compound": ["Methyl yellow"] * 3 + ["Methyl red"] * 3 + ["Bromocresol green"] * 3,
        "solvent": ["methanol", "ethanol", "n-propanol"] * 3,
        "spot_cm": [5.6, 4.9, 4.1, 4.4, 3.5, 2.6, 2.9, 2.1, 1.3],
        "front_cm": [7.1, 6.9, 6.6, 7.0, 6.8, 6.7, 7.2, 6.9, 6.5],
    })
    st.markdown("Tabloyu kendi ölçümlerinle değiştir (örnek değerler sentetiktir).")
    df = st.data_editor(example.rename(columns={"compound": "Madde", "solvent": "Hareketli faz",
                                                "spot_cm": "Leke (cm)", "front_cm": "Çözücü cephesi (cm)"}),
                        num_rows="dynamic", width="stretch", key="tlc").rename(
        columns={"Madde": "compound", "Hareketli faz": "solvent", "Leke (cm)": "spot_cm",
                 "Çözücü cephesi (cm)": "front_cm"}).dropna()
    try:
        rf = rf_table(df)
        st.pyplot(plot_rf(rf), clear_figure=True)
        show = rf.assign(Rf=rf["Rf"].round(3), k=rf["k"].round(2), CV=rf["CV"].round(2)).rename(columns={
            "compound": "Madde", "solvent": "Hareketli faz", "spot_cm": "Leke (cm)",
            "front_cm": "Cephe (cm)", "polarity_index": "Polarite indeksi P'"})
        st.dataframe(show, hide_index=True, width="stretch")
        # Eğilim yorumu: silika (polar sabit faz) üzerinde daha polar eluent → leke daha çok ilerler.
        if rf["polarity_index"].notna().all() and rf["solvent"].nunique() >= 2:
            lines = []
            for comp, g in rf.groupby("compound", sort=False):
                g = g.sort_values("polarity_index")
                trend = np.corrcoef(g["polarity_index"], g["Rf"])[0, 1] if len(g) > 1 else 0
                word = "arttı" if trend > 0.5 else ("azaldı" if trend < -0.5 else "belirgin değişmedi")
                lines.append(f"- **{comp}**: eluent polaritesi arttıkça R_f {word} "
                             f"({g['Rf'].min():.2f}–{g['Rf'].max():.2f}).")
            st.markdown("**Yorum** (silika = polar sabit faz; polar eluent maddeyi sabit fazdan daha "
                        "kolay sürükler, R_f'yi artırır):\n" + "\n".join(lines))
            st.caption("Polarite indeksi P' (Snyder): metanol 5.1, etanol 4.3, n-propanol 4.0.")
        st.download_button("📥 R_f tablosunu CSV olarak indir", show.to_csv(index=False).encode("utf-8"),
                           "exp10_rf.csv", "text/csv", on_click="ignore")
    except ValueError as e:
        st.error(str(e))
