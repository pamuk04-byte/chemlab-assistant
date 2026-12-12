# ChemLab Assistant

## Proje hakkında
Laboratuvar cihazlarından (UV-Vis, IR, HPLC, GC) alınan verileri analiz eden ve
lab raporu formatında PDF çıktı üreten bir web uygulaması. CV ve GitHub portfolyosu için.

## Ben kimim
- Kimya 3. sınıf öğrencisiyim. Kimya bilgim iyi, Python seviyem başlangıç-orta.
- Kodu sen yazıyorsun, ama ben her parçasını anlamak istiyorum.

## Teknik kurallar
- Python 3.11, conda ortamı: chemlab
- Kütüphaneler: pandas, NumPy, SciPy, Matplotlib, Streamlit, reportlab
- Modüler yapı: io (veri okuma), processing (baseline, smoothing),
  analysis (peak, calibration, istatistik), plotting, report, app
- Her fonksiyon için docstring ve pytest testi yaz.
- Kimyasal formülleri ve varsayımları kod içinde yorum olarak belirt
  (örneğin Beer-Lambert, LOD = 3.3σ/S).
- Birimleri her zaman açıkça belirt (nm, cm⁻¹, mol/L, min).

## Çalışma şekli
- Büyük değişikliklerden önce planı göster ve onayımı bekle.
- Her aşama sonunda: ne yaptığını kısaca özetle, nasıl çalıştıracağımı söyle,
  bir git commit mesajı öner.
- Kimyasal açıdan emin olmadığın bir varsayım yaparsan bana sor.

## Kod konvansiyonları
- DataFrame sütun adları birimi içerir: `wavelength_nm`, `absorbance`,
  `concentration_mol_L`, `wavenumber_cm-1`, `time_min`.
- Her modül başında `from __future__ import annotations` (sistem Python'u ile de test edilebilsin diye).
- Testler: `pytest` (proje kökünden).

## Onaylanmış kimyasal kararlar
- LOD/LOQ: σ = kör ölçümlerinin std. sapması (yoksa yedek: s_y/x). LOD = 3.3σ/S, LOQ = 10σ/S.
- R² uyarı eşiği: 0.900.
- Baseline (KMnO₄ örneği): 650–700 nm.
- Dosya adındaki konsantrasyonlar mol/L (2E-4KMNO4 = 2×10⁻⁴ mol/L).
- Karışım analizi (Vierordt): kalibrasyon kesim noktaları sıfır kabul edilir (kör düzeltmeli).
- Güvenilmez bölge: A > 3 veya komşu noktalar arası |ΔA| > 0.5.
