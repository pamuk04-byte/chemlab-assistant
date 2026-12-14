# ChemLab Assistant

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chemlab-assistant.streamlit.app)

**Canlı uygulama:** https://chemlab-assistant.streamlit.app

Laboratuvar cihazlarından (UV-Vis, IR, HPLC, GC) alınan verileri analiz eden ve
lab raporu formatında PDF üreten Python aracı.

## Durum

| Modül | İçerik | Durum |
|---|---|---|
| `chemlab.io` | CSV/TXT okuma, otomatik ayırıcı ve sütun adı tanıma | ✅ UV-Vis |
| `chemlab.processing` | Sabit/polinom baseline düzeltme, Savitzky–Golay smoothing | ✅ |
| `chemlab.analysis` | Pik bulma (FWHM), λmax, Beer-Lambert kalibrasyonu, LOD/LOQ, belirsizlik | ✅ UV-Vis |
| `chemlab.plotting` | Spektrum ve kalibrasyon grafikleri | ✅ UV-Vis |
| `chemlab.analysis.uvvis` | Tüm UV-Vis iş akışı tek fonksiyonda, numune durum sınıflandırması (< LOD, LOD–LOQ, aralık dışı) | ✅ |
| `chemlab.report` | PDF lab raporu (reportlab): yöntem, spektrum, kalibrasyon, numuneler, uyarılar | ✅ UV-Vis |
| `app.py` | Streamlit arayüzü: dosya yükleme, ayarlar, numune tablosu düzenleme, PDF indirme | ✅ UV-Vis |
| `chemlab.io.spectrum_set` | Klasör dolusu spektrum: konsantrasyon dosya adından (2E-4KMNO4.txt) | ✅ |
| `chemlab.analysis.spectrum_set` | Spektrum setinden kalibrasyon, bilinmeyenler, **iki bileşenli karışım (Vierordt)** | ✅ |
| `chemlab.processing.quality` | Güvenilmez bölge tespiti (A > 3, detektör gürültüsü) | ✅ |
| `chemlab.io.ir`, `chemlab.analysis.ir` | IR: %T/T/A otomatik tanıma, pik bulma, korelasyon tablosundan fonksiyonel grup adayları | ✅ |
| `views/` | Streamlit sayfaları: Spektrum seti, Tek spektrum, IR (+ karşılaştırma), GC / HPLC, Genel kalibrasyon, Optik & TLC | ✅ |
| `chemlab.analysis.chromatography` | GC/HPLC: Rs (taban ve yarı yükseklik), N, k, α, H, t_R ile tanımlama, koşul karşılaştırması ve otomatik yorum | ✅ |
| `chemlab.analysis.general_calibration` | Genel kalibrasyon (floresans, AAS, alev fotometresi, ISE/Nernst, HPLC): Mandel doğrusallık testi, standart katma ve matriks etkisi, seyreltme, % hata, % (w/w) | ✅ |
| `chemlab.presets` | CHEM 335 Exp 3, 4, 5, 7, 9 hazır ayarları | ✅ |
| `chemlab.i18n` | Türkçe / İngilizce raporlar | ✅ |
| `chemlab.analysis.optics` | Exp 2: ham şiddetten T ve A, filtre λmax ve EBW · Exp 6: IR pik karşılaştırma · Exp 10: TLC R_f, k, CV | ✅ |
| Kromatogram dosyasından pik bulma ve alan integrasyonu | | ⏳ |

## Kurulum

```bash
git clone https://github.com/pamuk04-byte/chemlab-assistant.git
cd chemlab-assistant
conda env create -f environment-dev.yml
conda activate chemlab
streamlit run app.py
```

## Kullanım

```bash
python scripts/make_example_data.py   # örnek KMnO₄ verisi üret
python scripts/demo_uvvis.py          # tek spektrum + kalibrasyon tablosu → output/ (PNG + PDF)
python scripts/demo_spectrum_set.py   # spektrum seti (örnek) → output/spectrum_set_report.pdf
python scripts/demo_spectrum_set.py ~/klasörüm --lambda KMNO4=525   # kendi verin
streamlit run app.py                  # web arayüzü → http://localhost:8501
pytest                                # testler
```

Örnek çıktı:
```
λmax = 524 nm, A = 0.482
S = 2406.8 L/mol, a = 0.0004, R² = 0.99976
ε = 2407 L·mol⁻¹·cm⁻¹, σ (kör) = 0.0018
LOD = 2.41 × 10⁻⁶ mol/L, LOQ = 7.31 × 10⁻⁶ mol/L
Numune A: c = (1.2233 ± 0.0097) × 10⁻⁴ mol/L  [OK]
Numune B: c = (6.8 ± 1.1) × 10⁻⁶ mol/L  [LOD–LOQ arası]
Numune C: c = (3.985 ± 0.014) × 10⁻⁴ mol/L  [Aralık dışı (yüksek)]
```

## Dosya formatları (CSV veya TXT; virgül, noktalı virgül ya da sekme)

| Dosya | Sütunlar |
|---|---|
| Spektrum | `Wavelength (nm)`, `Absorbance` |
| Standartlar | `Concentration (mol/L)`, `Absorbance` (tekrarlar ayrı satır) |
| Kör | `Absorbance` (≥ 10 tekrar önerilir) |
| Numuneler | `Numune`, `Absorbance` (aynı ad = tekrar ölçüm) |

Örnekler: `data/examples/`

### Spektrum seti (her çözelti ayrı dosya)

Desteklenen dosya: Shimadzu UVProbe metin çıktısı ve benzerleri (başlıktan önce açıklama
satırı olabilir; `Wavelength nm.`, `Abs.` gibi sütun adları tanınır). Dosya adları:

| Dosya adı | Anlamı |
|---|---|
| `2E-4KMNO4.txt`, `1e-1_NiCl2.csv`, `0.05M NiCl2.txt` | Standart (konsantrasyon mol/L) |
| `KMNO4UNK.txt` | Bilinmeyen KMnO₄ numunesi |
| `MIXTUREUNK.txt` | Analiti hiçbir standarda uymayan bilinmeyen → karışım analizi |

## CHEM 335 (Enstrümental Analiz Lab) kapsamı

| Deney | Sayfa |
|---|---|
| 1 · Beer yasası, KMnO₄ + NiCl₂ karışımı | Spektrum seti (ε tablosu, Vierordt) |
| 2 · Fiber optik spektrometre | Optik & TLC → Exp 2 |
| 3 · Floresans (fluoresein) | Genel kalibrasyon → Exp 3 |
| 4 · Alevli AAS, Cu, standart katma | Genel kalibrasyon → Exp 4 |
| 5 · Alev fotometresi, Na/K/Ca | Genel kalibrasyon → Exp 5 |
| 6 · IR, benzoik / salisilik asit | IR (+ karşılaştırma sekmesi) |
| 7 · ISE, florür | Genel kalibrasyon → Exp 7 (log / Nernst) |
| 8 · GC, ksilenler | GC / HPLC |
| 9 · HPLC, kafein | Genel kalibrasyon → Exp 9 |
| 10 · TLC | Optik & TLC → Exp 10 |

Bütün PDF raporları Türkçe veya İngilizce üretilebilir.

## Kullanılan formüller

- **Beer-Lambert:** A = ε·b·c → kalibrasyon eğimi S = ε·b
- **LOD = 3.3·σ/S**, **LOQ = 10·σ/S** (ICH Q2), σ = kör ölçümlerinin örneklem std. sapması (≥ 10 tekrar önerilir); kör yoksa yedek olarak regresyon artık std. sapması s_y/x
- **Doğrusallık uyarıları:** R² < 0.900 veya A > 1.0
- **Doğrusallık (Mandel):** F = (SS_lin − SS_quad)/(SS_quad/(n − 3)), F(1, n − 3)
- **Standart katma:** c_E = b/m, s_E = (s_y/x/m)·√(1/n + ȳ²/(m²·Σ(x − x̄)²)), c = c_E·V_balon/V_numune
- **ISE (Nernst):** E = E⁰ + S·log c, S_teorik = 2.303·RT/(zF) = 59.16/z mV/dekat (25 °C)
- **Optik (Exp 2):** T = (I − I_dark)/(I₀ − I_dark), A = −log T, EBW = FWHM
- **TLC:** R_f = leke/cephe, k = (1 − R_f)/R_f, CV = 1/R_f
- **Kromatografi:** Rs = 1.18·Δt_R/(w½,₁ + w½,₂) = 2·Δt_R/(w₁ + w₂); N = 5.54·(t_R/w½)²; k = (t_R − t_M)/t_M; α = k₂/k₁
- **IR:** A = 2 − log₁₀(%T); atamalar Pavia / Silverstein korelasyon tablolarından (aday öneri, kesin tanımlama değil)
- **İki bileşenli karışım (Vierordt):** A(λⱼ) = Σᵢ Sᵢ(λⱼ)·cᵢ, her analitin λmax'ında bir denklem
- **Konsantrasyon belirsizliği:** s_x0 = (s_y/x / S)·√(1/m + 1/n + (ȳ₀ − ȳ)² / (S²·Σ(xᵢ − x̄)²))
