"""Türkçe / İngilizce metinler (rapor dili seçimi için).

Analiz fonksiyonları uyarı ve yorumları :class:`Msg` olarak döndürür. ``Msg`` normal bir
``str`` gibi davranır (varsayılan Türkçe metin), ama ``.render("en")`` ile aynı mesaj
İngilizce üretilebilir. Böylece uygulama Türkçe gösterirken rapor İngilizce yazılabilir.

Yeni metin eklemek: ``MESSAGES`` sözlüğüne ``anahtar: (türkçe, ingilizce)`` ekle;
şablonlar ``str.format`` sözdizimini kullanır (ör. ``{r2:.4f}``).
"""
from __future__ import annotations

LANGS = ("tr", "en")

MESSAGES: dict[str, tuple[str, str]] = {
    # ---------------- Kalibrasyon ----------------
    "cal.few_blanks": (
        "Kör yalnızca {n} kez ölçülmüş (önerilen ≥ {min_n}): LOD/LOQ tahmini kaba olabilir.",
        "The blank was measured only {n} times (≥ {min_n} recommended): the LOD/LOQ estimate may be rough."),
    "cal.no_blank": (
        "Kör ölçümü verilmedi: LOD/LOQ için σ olarak s_y/x kullanıldı.",
        "No blank measurements given: s_y/x was used as σ for LOD/LOQ."),
    "cal.low_r2": (
        "R² = {r2:.4f} < {thr}: doğrusallık zayıf olabilir.",
        "R² = {r2:.4f} < {thr}: linearity may be poor."),
    "cal.high_abs": (
        "En yüksek absorbans {amax:.3f} > {lim}: Beer-Lambert doğrusallığından sapma olabilir, seyreltmeyi düşünün.",
        "Highest absorbance {amax:.3f} > {lim}: deviation from Beer–Lambert linearity is possible; consider diluting."),
    "cal.intercept": (
        "Kesim noktası ({a:.4f}) sıfırdan anlamlı farklı: kör düzeltmesini veya baseline'ı kontrol edin.",
        "The intercept ({a:.4f}) differs significantly from zero: check the blank correction or baseline."),
    # ---------------- Karışım / spektrum seti ----------------
    "mix.cond": (
        "Koşul sayısı yüksek ({cond:.0f}): bileşenlerin spektrumları seçilen dalga boylarında birbirine çok "
        "benziyor, küçük ölçüm hataları sonuçları büyük ölçüde değiştirebilir. Bileşenlerin farklı absorpladığı "
        "dalga boyları seçin.",
        "High condition number ({cond:.0f}): the component spectra are very similar at the chosen wavelengths, "
        "so small measurement errors can change the results strongly. Choose wavelengths where the components "
        "absorb differently."),
    "mix.negative": (
        "{name} için negatif konsantrasyon: bu bileşen muhtemelen yok veya tayin sınırının altında.",
        "Negative concentration for {name}: this component is probably absent or below the detection limit."),
    "set.unreliable_wl": (
        "{name}: {wl:g} nm güvenilmez bölgede (gürültü/A > 3).",
        "{name}: {wl:g} nm lies in an unreliable region (noise / A > 3)."),
    "set.no_lmax": (
        "{analyte}: λmax bulunamadı, dalga boyunu elle girin.",
        "{analyte}: no λmax found; enter the wavelength manually."),
    "set.few_standards": (
        "Kalibrasyon için en az {min_n} standart gerekir ({n} var).",
        "At least {min_n} standards are needed for calibration ({n} given)."),
    "set.mix_needs_two": (
        "{name}: karışım analizi için en az 2 kalibre edilmiş analit gerekir.",
        "{name}: mixture analysis needs at least 2 calibrated analytes."),
    # ---------------- Genel kalibrasyon ----------------
    "gen.log_zero": (
        "{n} standart (c ≤ 0) logaritmik kalibrasyondan çıkarıldı: log 0 tanımsızdır.",
        "{n} standard(s) with c ≤ 0 were excluded from the logarithmic calibration: log 0 is undefined."),
    "gen.nernst_off": (
        "Eğim teorik Nernst eğiminin %{pct:.0f}'i (teorik {theory:.1f} mV/dekat). %90–105 dışı: elektrot "
        "yanıtı ideal değil (kondisyonlama, iyonik şiddet, girişim veya sıcaklık kontrol edilmeli).",
        "The slope is {pct:.0f}% of the theoretical Nernstian slope ({theory:.1f} mV/decade). Outside 90–105%: "
        "the electrode response is non-ideal (check conditioning, ionic strength, interferences or temperature)."),
    "gen.nonlinear_range": (
        "Mandel testi kalibrasyonun doğrusal olmadığını gösteriyor (p = {p:.3g}). Doğrusal aralık ≤ {cmax:g} "
        "{unit} görünüyor; yüksek derişimli standartları dışarıda bırakmayı düşünün.",
        "Mandel's test indicates that the calibration is not linear (p = {p:.3g}). The linear range appears to "
        "be ≤ {cmax:g} {unit}; consider excluding the high-concentration standards."),
    "gen.nonlinear": (
        "Mandel testi kalibrasyonun doğrusal olmadığını gösteriyor (p = {p:.3g}).",
        "Mandel's test indicates that the calibration is not linear (p = {p:.3g})."),
    "gen.matrix_effect": (
        "Standart katma eğimi dış kalibrasyon eğiminin {ratio:.2f} katı: matriks etkisi var; numune için standart "
        "katma sonucu daha güvenilirdir.",
        "The standard-addition slope is {ratio:.2f} times the external-calibration slope: a matrix effect is "
        "present, so the standard-addition result is more reliable for the sample."),
    "gen.no_matrix_effect": (
        "Standart katma ve dış kalibrasyon eğimleri benzer (oran {ratio:.2f}): belirgin matriks etkisi yok.",
        "The standard-addition and external-calibration slopes are similar (ratio {ratio:.2f}): no significant "
        "matrix effect."),
    "gen.sa_no_volume": (
        "Numune ve balon hacmi girilmedi: sonuç balondaki konsantrasyondur, orijinal numune için seyreltme "
        "faktörüyle çarpılmalıdır.",
        "Sample and flask volumes were not given: the result is the concentration in the flask and must be "
        "multiplied by the dilution factor for the original sample."),
    "gen.sa_negative": (
        "x-ekseni kesişimi negatif yönde değil: numunede analit tespit edilemedi.",
        "The x-intercept is not on the negative side: no analyte detected in the sample."),
    # ---------------- Numune durumu ----------------
    "status.OK": ("OK", "OK"),
    "status.<LOD": ("< LOD", "< LOD"),
    "status.LOD-LOQ": ("LOD–LOQ arası", "between LOD and LOQ"),
    "status.high": ("Aralık dışı (yüksek)", "above range"),
    "status.low": ("Aralık dışı (düşük)", "below range"),
    # ---------------- GC yorumları ----------------
    "gc.best": (
        "En iyi ayrılma: {T:g} °C, {F:g} mL/min (Rs = {Rs:.2f}).",
        "Best separation: {T:g} °C, {F:g} mL/min (Rs = {Rs:.2f})."),
    "gc.n_baseline": (
        "{n} koşulun {k} tanesinde taban çizgisine kadar ayrılma (Rs ≥ 1.5) sağlandı.",
        "Baseline separation (Rs ≥ 1.5) was achieved in {k} of {n} conditions."),
    "gc.temp_down": (
        "{F:g} mL/min akışta kolon sıcaklığı {Tmax:g} → {Tmin:g} °C düşürüldükçe Rs {rs_hi:.2f} → {rs_lo:.2f} "
        "arttı: düşük sıcaklıkta analitler sabit fazda daha uzun kalır (k artar), ayrılma iyileşir; bedeli daha "
        "uzun analiz süresidir.",
        "At {F:g} mL/min, lowering the column temperature from {Tmax:g} to {Tmin:g} °C increased Rs from "
        "{rs_hi:.2f} to {rs_lo:.2f}: at lower temperature the analytes spend longer in the stationary phase "
        "(k increases) and separation improves, at the cost of a longer analysis time."),
    "gc.rref_temp": (
        "Referansa göre bağıl alıkonma da sıcaklık düştükçe arttı ({hi:.3f} → {lo:.3f}): düşük sıcaklıkta "
        "seçicilik de iyileşiyor.",
        "The relative retention (vs. the reference peak) also increased as the temperature decreased "
        "({hi:.3f} → {lo:.3f}): selectivity improves at lower temperature as well."),
    "gc.temp_up": (
        "Sıcaklık arttıkça Rs arttı; bu beklenmeyen bir eğilimdir, verileri kontrol edin.",
        "Rs increased with temperature; this is an unexpected trend, please check the data."),
    "gc.vd_mid": (
        "{T:g} °C'de en yüksek Rs ara bir akışta ({F:g} mL/min) elde edildi. Bu, van Deemter davranışıyla uyumlu: "
        "çok yavaş akışta boyuna difüzyon, çok hızlı akışta kütle aktarımı direnci pikleri genişletir.",
        "At {T:g} °C the highest Rs was obtained at an intermediate flow rate ({F:g} mL/min). This agrees with "
        "van Deemter behaviour: longitudinal diffusion broadens peaks at very low flow, and resistance to mass "
        "transfer broadens them at high flow."),
    "gc.vd_edge": (
        "{T:g} °C'de en yüksek Rs {F:g} mL/min'de; denenen aralıkta optimum akışın kenarda olması, aralığın "
        "genişletilmesi gerektiğini gösterebilir.",
        "At {T:g} °C the highest Rs was at {F:g} mL/min, at the edge of the tested range; the optimum flow may "
        "lie outside it."),
    "gc.flow_rref": (
        "Ham Δt_R / t_R oranı {T:g} °C'de akışla %{raw_pct:.0f} değişiyor; ancak referans pike göre bağıl "
        "alıkonma ({rmin:.3f}–{rmax:.3f}) yalnızca %{r_pct:.0f} değişiyor. Yani seçicilik, teorinin öngördüğü gibi "
        "akıştan neredeyse bağımsız. Ham orandaki fark, alıkonma sürelerinin akışla ters orantılı ölçeklenmemesinden "
        "geliyor (akış {fr:.0f} kat azalınca referans pikin süresi yalnızca {tr:.2f} kat uzadı, beklenenin "
        "%{scale_pct:.0f}'i): akıştan bağımsız sabit bir gecikme (enjektör/bağlantı ölü hacmi) veya gerçek akışın "
        "ayarlanandan farklı olması olası nedenlerdir.",
        "At {T:g} °C the raw Δt_R / t_R ratio changes by {raw_pct:.0f}% with flow rate, whereas the relative "
        "retention vs. the reference peak ({rmin:.3f}–{rmax:.3f}) changes by only {r_pct:.0f}%. Selectivity is "
        "therefore almost independent of flow, as theory predicts. The variation of the raw ratio comes from "
        "retention times not scaling inversely with flow (a {fr:.0f}-fold decrease in flow lengthened the reference "
        "peak time only {tr:.2f}-fold, {scale_pct:.0f}% of the expected value): a constant, flow-independent delay "
        "(injector/connection dead volume) or an actual flow differing from the set value are possible causes."),
    "gc.flow_raw": (
        "Not: izotermal koşulda k ve α akış hızından bağımsız olduğundan Δt_R / t_R oranı akışla değişmemeli; "
        "burada {rmin:.3f}–{rmax:.3f} arasında değişiyor (yaklaşık %{pct:.0f}). Okuma hassasiyeti (0.001 min) bu "
        "kadar farkı açıklamaz. Her koşulda bir referans pikin (ör. çözücü) t_R'si girilirse nedeni ayrıştırılabilir.",
        "Note: under isothermal conditions k and α do not depend on flow rate, so Δt_R / t_R should stay constant; "
        "here it ranges from {rmin:.3f} to {rmax:.3f} (about {pct:.0f}%). The reading precision (0.001 min) cannot "
        "explain this. Entering the t_R of a reference peak (e.g. the solvent) for each run would reveal the cause."),
    "gc.area_ratio": (
        "Alan oranı (geç/erken pik, A ≈ 1.0645·h·w½): {m:.2f} ± {sd:.2f} (n = {n}). Yükseklik oranı koşula göre "
        "{hmin:.2f}–{hmax:.2f} arasında değişirken alan oranının koşuldan bağımsız olması beklenir, çünkü numune "
        "aynıdır (dar pik daha yüksek görünür ama alanı aynıdır).",
        "Area ratio (later/earlier peak, A ≈ 1.0645·h·w½): {m:.2f} ± {sd:.2f} (n = {n}). While the height ratio "
        "varies between {hmin:.2f} and {hmax:.2f} with conditions, the area ratio is expected to be independent of "
        "conditions because the sample is the same (a narrower peak is taller but has the same area)."),
    "gc.isomer_fid": (
        "Bileşenler izomerse (aynı karbon sayısı) FID yanıt faktörleri neredeyse eşittir; bu durumda alan oranı "
        "kütle oranına yaklaşık eşittir: geç çıkan bileşenin kütle kesri ≈ {frac:.2f}. Yükseklikler entegrasyon "
        "yerine okunduğundan bu bir tahmindir; kesin değer için cihazın entegrasyon alanları kullanılmalıdır.",
        "If the components are isomers (same carbon number), their FID response factors are nearly equal, so the "
        "area ratio approximates the mass ratio: mass fraction of the later-eluting component ≈ {frac:.2f}. Because "
        "heights were read rather than integrated, this is an estimate; use the instrument's integrated areas for "
        "an exact value."),
    "gc.bp_order": (
        "Elüsyon sırası kaynama noktası sırasıyla aynı ({order}): ayrılma büyük ölçüde uçuculuğa dayanıyor, "
        "apolar/az polar kolonla uyumlu.",
        "The elution order follows the boiling-point order ({order}): separation is governed mainly by volatility, "
        "consistent with a non-polar/low-polarity column."),
    "gc.bp_mismatch": (
        "Elüsyon sırası kaynama noktası sırasından farklı: polarite/özgül etkileşimler de rol oynuyor olabilir.",
        "The elution order differs from the boiling-point order: polarity/specific interactions may also play a role."),
    # ---------------- IR özetleri ----------------
    "ir.acid": (
        "Karboksilik asit olası: çok geniş O–H (2500–3300) + C=O (1650–1725 cm⁻¹).",
        "Carboxylic acid likely: very broad O–H (2500–3300) + C=O (1650–1725 cm⁻¹)."),
    "ir.acid_hbond": (
        "C=O ~{wn:.0f} cm⁻¹ (normal asit C=O'sundan düşük): molekül içi hidrojen bağı olası "
        "(ör. salisilik asitte orto-OH ile C=O arasında).",
        "C=O at ~{wn:.0f} cm⁻¹ (lower than a typical acid C=O): an intramolecular hydrogen bond is likely "
        "(e.g. between the ortho-OH and C=O in salicylic acid)."),
    "ir.oh": (
        "Geniş O–H bandı (3200–3550 cm⁻¹): alkol/fenol veya su (nem) olası.",
        "Broad O–H band (3200–3550 cm⁻¹): alcohol/phenol or water (moisture) likely."),
    "ir.ester": (
        "Ester olası: C=O ~1740 + güçlü C–O (1000–1300 cm⁻¹).",
        "Ester likely: C=O ~1740 + strong C–O (1000–1300 cm⁻¹)."),
    "ir.aryl_ketone": (
        "Konjuge (aromatik) karbonil olası: C=O 1665–1700 cm⁻¹ (konjugasyon frekansı düşürür) + aromatik halka; "
        "asit O–H ve aldehit C–H yoksa aril keton (ör. asetofenon) en olası.",
        "Conjugated (aromatic) carbonyl likely: C=O 1665–1700 cm⁻¹ (conjugation lowers the frequency) + aromatic "
        "ring; with no acid O–H or aldehyde C–H, an aryl ketone (e.g. acetophenone) is most likely."),
    "ir.aldehyde": (
        "Aldehit olası: C=O ~1730 + aldehit C–H (2700–2850 cm⁻¹).",
        "Aldehyde likely: C=O ~1730 + aldehyde C–H (2700–2850 cm⁻¹)."),
    "ir.carbonyl": (
        "Karbonil (C=O) grubu var (1650–1830 cm⁻¹); tür için çevre bantlara bakın.",
        "A carbonyl (C=O) group is present (1650–1830 cm⁻¹); check neighbouring bands for its type."),
    "ir.aromatic": (
        "Aromatik halka olası: =C–H (3000–3100) + halka C=C (1450–1600 cm⁻¹).",
        "Aromatic ring likely: =C–H (3000–3100) + ring C=C (1450–1600 cm⁻¹)."),
    "ir.aliphatic": (
        "Alifatik (sp³) C–H var (2850–3000 cm⁻¹).",
        "Aliphatic (sp³) C–H present (2850–3000 cm⁻¹)."),
    "ir.nitrile": ("Nitril (C≡N) olası: 2210–2260 cm⁻¹.", "Nitrile (C≡N) likely: 2210–2260 cm⁻¹."),
    "ir.nh": ("N–H olası (3300–3500 cm⁻¹, keskin): amin/amid.",
              "N–H likely (3300–3500 cm⁻¹, sharp): amine/amide."),
    "ir.co2": (
        "~2350 cm⁻¹: atmosferik CO₂ (arka plan düzeltmesi eksik olabilir), örneğe ait değil.",
        "~2350 cm⁻¹: atmospheric CO₂ (background correction may be incomplete), not from the sample."),
    "ir.intensity.güçlü": ("güçlü", "strong"),
    "ir.intensity.orta": ("orta", "medium"),
    "ir.intensity.zayıf": ("zayıf", "weak"),
    "ir.region.parmak izi": ("parmak izi", "fingerprint"),
    "ir.region.fonksiyonel grup": ("fonksiyonel grup", "functional group"),
    # ---------------- Grafik etiketleri ----------------
    "plot.wavelength": ("Dalga boyu (nm)", "Wavelength (nm)"),
    "plot.absorbance": ("Absorbans", "Absorbance"),
    "plot.concentration": ("Konsantrasyon (mol/L)", "Concentration (mol/L)"),
    "plot.uvvis_title": ("UV-Vis spektrumu", "UV-Vis spectrum"),
    "plot.cal_title": ("Kalibrasyon doğrusu", "Calibration curve"),
    "plot.spectra_title": ("Spektrumlar", "Spectra"),
    "plot.unreliable": ("güvenilmez\n(gürültü / A > 3)", "unreliable\n(noise / A > 3)"),
    "plot.fit": ("Doğrusal fit", "Linear fit"),
    "plot.standards": ("Standartlar", "Standards"),
    "plot.wavenumber": ("Dalga sayısı (cm⁻¹)", "Wavenumber (cm⁻¹)"),
    "plot.transmittance": ("Geçirgenlik (%T)", "Transmittance (%T)"),
    "plot.fingerprint": ("parmak izi bölgesi", "fingerprint region"),
    "plot.ir_title": ("IR spektrumu", "IR spectrum"),
    "plot.total_signal": ("Toplam sinyal", "Total signal"),
    "plot.col_temp": ("Kolon sıcaklığı (°C)", "Column temperature (°C)"),
    "plot.flow_rate": ("Akış hızı (mL/min)", "Flow rate (mL/min)"),
    "plot.at_flow": ("Akış {F:g} mL/min", "Flow {F:g} mL/min"),
    "plot.at_temp": ("Kolon {T:g} °C", "Column {T:g} °C"),
    "plot.resolution": ("Çözünürlük, Rs", "Resolution, Rs"),
    "plot.rs_line": ("Rs = 1.5\n(taban\nayrılması)", "Rs = 1.5\n(baseline\nseparation)"),
    "plot.bp": ("Kaynama noktası (°C)", "Boiling point (°C)"),
    "plot.tr": ("Alıkonma süresi, t_R (min)", "Retention time, t_R (min)"),
    "plot.bp_title": ("Kaynama noktası ve alıkonma süresi", "Boiling point vs. retention time"),
}


def text(key: str, lang: str = "tr", **params) -> str:
    """Kataloğdan bir metni istenen dilde üretir.

    Args:
        key: ``MESSAGES`` anahtarı.
        lang: "tr" veya "en".
        **params: Şablon parametreleri.
    """
    tr, en = MESSAGES[key]
    return (en if lang == "en" else tr).format(**params)


class Msg(str):
    """İki dilli mesaj: ``str`` olarak Türkçe davranır, ``render(lang)`` ile dil seçilir."""

    def __new__(cls, key: str, **params):
        obj = super().__new__(cls, text(key, "tr", **params))
        obj.key, obj.params = key, params
        return obj

    def render(self, lang: str = "tr") -> str:
        return text(self.key, lang, **self.params)

    def __reduce__(self):  # pickle/kopyalama için
        return (_rebuild_msg, (self.key, self.params))


def _rebuild_msg(key, params):
    return Msg(key, **params)


_STATUS_KEY = {"OK": "status.OK", "< LOD": "status.<LOD", "LOD–LOQ arası": "status.LOD-LOQ",
               "Aralık dışı (yüksek)": "status.high", "Aralık dışı (düşük)": "status.low"}


def status_text(status: str, lang: str = "tr") -> str:
    """Numune durum etiketini (``classify_sample`` çıktısı) istenen dilde verir."""
    key = _STATUS_KEY.get(status)
    return text(key, lang) if key else status


def tr_en(lang: str, tr: str, en: str) -> str:
    """Kısa satır içi çeviri: ``tr_en(lang, "Tablo", "Table")``."""
    return en if lang == "en" else tr


def localize(s: object, lang: str = "tr") -> str:
    """``Msg`` ise istenen dilde, düz metinse olduğu gibi döndürür."""
    return s.render(lang) if isinstance(s, Msg) else str(s)
