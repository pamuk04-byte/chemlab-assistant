"""Kromatografi (GC / HPLC) hesapları. Tüm süreler dakika (min).

Formüller (Gauss pik varsayımı):
    Çözünürlük, taban genişliği:      Rs = 2·(t_R2 − t_R1) / (w₁ + w₂)
    Çözünürlük, yarı yükseklik:        Rs = 1.18·(t_R2 − t_R1) / (w½,₁ + w½,₂)
        (Gauss pikte w = 4σ ve w½ = 2.355σ → w = 1.699·w½ → 2 / 1.699 ≈ 1.18)
    Teorik tabaka sayısı:              N = 5.54·(t_R / w½)²  = 16·(t_R / w)²
        (5.54 = 8·ln 2)
    Tabaka yüksekliği:                 H = L / N
    Alıkonma faktörü:                  k = (t_R − t_M) / t_M      (t_M: tutunmayan madde süresi)
    Seçicilik:                         α = k₂ / k₁   (k₂ > k₁)
    Gauss pik alanı (yükseklikten):    A ≈ h·w½·√(2π)/(2√(2 ln 2)) = 1.0645·h·w½
    Bağıl alıkonma (referans pike göre): r = (t_R2 − t_ref) / (t_R1 − t_ref)
        t_M bilinmiyorsa, erken çıkan ve az tutunan bir pik (ör. çözücü) referans alınır.
        Referans tamamen tutunmasız değilse r ≠ α, ama aynı türden bir oran olduğu için
        koşulları karşılaştırmaya yarar; t_M'ye eklenen sabit gecikmeleri de yok eder.

Yorum: Rs ≥ 1.5 → taban çizgisine kadar ayrılma (Gauss piklerde örtüşme < %0.15).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASELINE_RS = 1.5
_LN2 = np.log(2)


def resolution_half_height(t1: float, t2: float, wh1: float, wh2: float) -> float:
    """Yarı yükseklik genişlikleriyle çözünürlük: Rs = 1.18·Δt_R / (w½,₁ + w½,₂).

    Args:
        t1, t2: Alıkonma süreleri (min).
        wh1, wh2: Yarı yükseklikteki pik genişlikleri (min).
    """
    return 1.18 * abs(t2 - t1) / (wh1 + wh2)


def resolution_baseline(t1: float, t2: float, w1: float, w2: float) -> float:
    """Taban genişlikleriyle çözünürlük: Rs = 2·Δt_R / (w₁ + w₂).

    Args:
        t1, t2: Alıkonma süreleri (min).
        w1, w2: Tabandaki pik genişlikleri (teğetlerin kestiği, min).
    """
    return 2.0 * abs(t2 - t1) / (w1 + w2)


def plate_number(t_r: float, w_half: float) -> float:
    """Teorik tabaka sayısı (yarı yükseklik): N = 5.54·(t_R / w½)².

    Args:
        t_r: Alıkonma süresi (min).
        w_half: Yarı yükseklik genişliği (min).
    """
    return 8 * _LN2 * (t_r / w_half) ** 2


def plate_height_mm(column_length_m: float, n: float) -> float:
    """Tabaka yüksekliği H = L / N, mm cinsinden.

    Args:
        column_length_m: Kolon uzunluğu (m).
        n: Teorik tabaka sayısı.
    """
    return column_length_m * 1000.0 / n


def retention_factor(t_r: float, t_m: float) -> float:
    """Alıkonma faktörü k = (t_R − t_M) / t_M.

    Args:
        t_r: Alıkonma süresi (min).
        t_m: Ölü süre: tutunmayan bir maddenin (GC'de ör. metan) çıkış süresi (min).
    """
    return (t_r - t_m) / t_m


def gaussian_area(height: float, w_half: float) -> float:
    """Gauss pikin alanı: A = h·σ·√(2π), σ = w½ / (2√(2 ln 2)) → A ≈ 1.0645·h·w½.

    Entegrasyon yerine yalnızca yükseklik ve yarı yükseklik genişliği biliniyorsa
    kullanılır; kuyruklanan piklerde alanı biraz düşük tahmin eder.

    Args:
        height: Pik yüksekliği (sinyal birimi, ör. pA).
        w_half: Yarı yükseklik genişliği (min).

    Returns:
        Alan (sinyal birimi × min).
    """
    return height * w_half * np.sqrt(2 * np.pi) / (2 * np.sqrt(2 * _LN2))


def identify_peaks(
    observed_min: list[float],
    reference: dict[str, float],
    tolerance_min: float = 0.01,
) -> list[tuple[float, str | None, float | None]]:
    """Gözlenen pikleri, aynı koşullarda ölçülmüş referans alıkonma süreleriyle eşleştirir.

    Yalnızca **aynı kolon, sıcaklık ve akış hızında** geçerlidir; koşul değişince
    t_R değişir.

    Args:
        observed_min: Gözlenen alıkonma süreleri (min).
        reference: Madde adı → referans t_R (min).
        tolerance_min: Kabul edilen en büyük fark (min).

    Returns:
        Her pik için (t_R, eşleşen madde veya None, fark veya None).
    """
    out = []
    for t in observed_min:
        name, ref = min(reference.items(), key=lambda kv: abs(kv[1] - t))
        diff = t - ref
        out.append((t, name, diff) if abs(diff) <= tolerance_min else (t, None, None))
    return out


def analyze_conditions(df: pd.DataFrame, t_m: float | None = None,
                       column_length_m: float | None = None) -> pd.DataFrame:
    """İki bileşenli ayırma deneylerini (farklı sıcaklık/akış) karşılaştırır.

    Args:
        df: Sütunlar ``temperature_C``, ``flow_mL_min``, ``tR1``, ``wh1``, ``tR2``, ``wh2``
            (süreler min); isteğe bağlı ``Rs_reported`` (elle hesaplanmış Rs, kontrol için)
            ve ``tRef`` (aynı kromatogramdaki referans pikin t_R'si, ör. çözücü),
            ``h1``, ``h2`` (pik yükseklikleri, ör. pA).
        t_m: Ölü süre (min); verilirse k₁, k₂, α hesaplanır.
        column_length_m: Kolon uzunluğu (m); verilirse H (mm) hesaplanır.

    Returns:
        Girdi + ``delta_tR``, ``Rs``, ``N1``, ``N2``, ``baseline_separated`` ve
        (varsa) ``r_ref`` (referansa göre bağıl alıkonma), ``area1``, ``area2``,
        ``area_ratio`` (A₂/A₁, Gauss yaklaşımıyla yükseklik × genişlikten), ``k1``, ``k2``, ``alpha``,
        ``H1_mm``, ``H2_mm``, ``Rs_diff``.
    """
    out = df.copy()
    out["delta_tR"] = out["tR2"] - out["tR1"]
    out["Rs"] = [resolution_half_height(a, b, c, d)
                 for a, b, c, d in out[["tR1", "tR2", "wh1", "wh2"]].to_numpy()]
    out["N1"] = plate_number(out["tR1"], out["wh1"])
    out["N2"] = plate_number(out["tR2"], out["wh2"])
    out["baseline_separated"] = out["Rs"] >= BASELINE_RS
    if "Rs_reported" in out and out["Rs_reported"].notna().any():
        out["Rs_diff"] = out["Rs"] - out["Rs_reported"]
    if "tRef" in out and out["tRef"].notna().all():
        out["r_ref"] = (out["tR2"] - out["tRef"]) / (out["tR1"] - out["tRef"])
    if {"h1", "h2"} <= set(out) and out[["h1", "h2"]].notna().all().all():
        out["area1"] = gaussian_area(out["h1"], out["wh1"])
        out["area2"] = gaussian_area(out["h2"], out["wh2"])
        out["area_ratio"] = out["area2"] / out["area1"]
    if t_m:
        out["k1"] = retention_factor(out["tR1"], t_m)
        out["k2"] = retention_factor(out["tR2"], t_m)
        out["alpha"] = out["k2"] / out["k1"]
    if column_length_m:
        out["H1_mm"] = plate_height_mm(column_length_m, out["N1"])
        out["H2_mm"] = plate_height_mm(column_length_m, out["N2"])
    return out


def simulate_chromatogram(peaks: list[tuple[str, float, float]], t_min: np.ndarray,
                          heights: list[float] | None = None) -> np.ndarray:
    """t_R ve w½ değerlerinden Gauss piklerle kromatogram çizer (görselleştirme için).

    σ = w½ / (2·√(2 ln 2)) = w½ / 2.355. Gerçek pik alanları bilinmiyorsa yükseklikler
    eşit alınır; bu yalnızca örtüşmeyi göstermek içindir, kantitatif değildir.

    Args:
        peaks: (ad, t_R, w½) listesi (min).
        t_min: Zaman ekseni (min).
        heights: Pik yükseklikleri (varsayılan hepsi 1).

    Returns:
        Toplam sinyal (keyfi birim).
    """
    heights = heights or [1.0] * len(peaks)
    y = np.zeros_like(np.asarray(t_min, float))
    for (_, tr, wh), h in zip(peaks, heights):
        sigma = wh / (2 * np.sqrt(2 * _LN2))
        y += h * np.exp(-0.5 * ((t_min - tr) / sigma) ** 2)
    return y


def interpret_conditions(res: pd.DataFrame, retention: pd.DataFrame | None = None) -> list[str]:
    """Ayırma sonuçlarından otomatik yorum cümleleri üretir.

    Kurallar (kimyasal gerekçe yorumda verilir):
      * Sabit akışta sıcaklık düşünce Rs artıyorsa: düşük sıcaklıkta analitler sabit
        fazda daha uzun kalır (k artar), ayrılma iyileşir.
      * Sabit sıcaklıkta en yüksek Rs'nin olduğu akış: van Deemter eğrisinde optimuma
        en yakın nokta (çok yavaş akışta boyuna difüzyon, çok hızlıda kütle aktarımı
        direnci pikleri genişletir).
      * Elüsyon sırası kaynama noktası sırasını izliyorsa: apolar kolonda ayrılma
        büyük ölçüde uçuculuğa dayanır.

    Args:
        res: :func:`analyze_conditions` çıktısı.
        retention: İsteğe bağlı tanımlama tablosu (``name``, ``tR``, ``bp_C``).
    """
    out = []
    best = res.loc[res["Rs"].idxmax()]
    out.append(f"En iyi ayrılma: {best['temperature_C']:g} °C, {best['flow_mL_min']:g} mL/min "
               f"(Rs = {best['Rs']:.2f}).")
    n_ok = int(res["baseline_separated"].sum())
    out.append(f"{len(res)} koşulun {n_ok} tanesinde taban çizgisine kadar ayrılma (Rs ≥ 1.5) sağlandı.")

    flow_mode = res["flow_mL_min"].mode().iloc[0]
    by_t = res[res["flow_mL_min"] == flow_mode].sort_values("temperature_C")
    if len(by_t) >= 2:
        rs = by_t["Rs"].to_numpy()
        if np.all(np.diff(rs) < 0):
            out.append(f"{flow_mode:g} mL/min akışta kolon sıcaklığı "
                       f"{by_t['temperature_C'].max():g} → {by_t['temperature_C'].min():g} °C "
                       f"düşürüldükçe Rs {rs[-1]:.2f} → {rs[0]:.2f} arttı: düşük sıcaklıkta "
                       "analitler sabit fazda daha uzun kalır (k artar), ayrılma iyileşir; "
                       "bedeli daha uzun analiz süresidir.")
            if "r_ref" in by_t:
                rr = by_t["r_ref"].to_numpy()
                if np.all(np.diff(rr) < 0):
                    out.append(f"Referansa göre bağıl alıkonma da sıcaklık düştükçe arttı "
                               f"({rr[-1]:.3f} → {rr[0]:.3f}): düşük sıcaklıkta seçicilik de iyileşiyor.")
        elif np.all(np.diff(rs) > 0):
            out.append("Sıcaklık arttıkça Rs arttı; bu beklenmeyen bir eğilimdir, verileri kontrol edin.")

    temp_mode = res["temperature_C"].mode().iloc[0]
    by_f = res[res["temperature_C"] == temp_mode].sort_values("flow_mL_min")
    if len(by_f) >= 3:
        i = int(by_f["Rs"].to_numpy().argmax())
        f_best = by_f["flow_mL_min"].iloc[i]
        if 0 < i < len(by_f) - 1:
            out.append(f"{temp_mode:g} °C'de en yüksek Rs ara bir akışta ({f_best:g} mL/min) "
                       "elde edildi. Bu, van Deemter davranışıyla uyumlu: çok yavaş akışta "
                       "boyuna difüzyon, çok hızlı akışta kütle aktarımı direnci pikleri genişletir.")
        else:
            out.append(f"{temp_mode:g} °C'de en yüksek Rs {f_best:g} mL/min'de; denenen aralıkta "
                       "optimum akışın kenarda olması, aralığın genişletilmesi gerektiğini gösterebilir.")
        # Teoride k ve α akıştan bağımsızdır → Δt_R / t_R sabit kalmalı.
        rel = (by_f["delta_tR"] / by_f[["tR1", "tR2"]].mean(axis=1)).to_numpy()
        if "r_ref" in by_f and rel.max() / rel.min() > 1.2:
            r = by_f["r_ref"].to_numpy()
            fl = by_f["flow_mL_min"].to_numpy()
            tref = by_f["tRef"].to_numpy()
            scale = (tref.max() / tref.min()) / (fl.max() / fl.min())
            out.append(
                f"Ham Δt_R / t_R oranı {temp_mode:g} °C'de akışla %{100 * (rel.max() / rel.min() - 1):.0f} "
                f"değişiyor; ancak referans pike göre bağıl alıkonma ({r.min():.3f}–{r.max():.3f}) "
                f"yalnızca %{100 * (r.max() / r.min() - 1):.0f} değişiyor. Yani seçicilik, teorinin "
                "öngördüğü gibi akıştan neredeyse bağımsız. Ham orandaki fark, alıkonma sürelerinin "
                f"akışla ters orantılı ölçeklenmemesinden geliyor (akış {fl.max() / fl.min():.0f} kat "
                f"azalınca referans pikin süresi yalnızca {tref.max() / tref.min():.2f} kat uzadı, "
                f"beklenenin %{100 * scale:.0f}'i): akıştan bağımsız sabit bir gecikme (enjektör/"
                "bağlantı ölü hacmi) veya gerçek akışın ayarlanandan farklı olması olası nedenlerdir.")
        elif rel.max() / rel.min() > 1.2:
            out.append("Not: izotermal koşulda k ve α akış hızından bağımsız olduğundan "
                       "Δt_R / t_R oranı akışla değişmemeli; burada "
                       f"{rel.min():.3f}–{rel.max():.3f} arasında değişiyor (yaklaşık "
                       f"%{100 * (rel.max() / rel.min() - 1):.0f}). Okuma hassasiyeti (0.001 min) "
                       "bu kadar farkı açıklamaz. Her koşulda bir referans pikin (ör. çözücü) "
                       "t_R'si girilirse nedeni ayrıştırılabilir.")

    if "area_ratio" in res:
        ar = res["area_ratio"].to_numpy()
        hr = (res["h2"] / res["h1"]).to_numpy()
        m, sd = ar.mean(), ar.std(ddof=1) if len(ar) > 1 else 0.0
        out.append(
            f"Alan oranı (geç/erken pik, A ≈ 1.0645·h·w½): {m:.2f} ± {sd:.2f} (n = {len(ar)}). "
            f"Yükseklik oranı koşula göre {hr.min():.2f}–{hr.max():.2f} arasında değişirken alan "
            "oranının koşuldan bağımsız olması beklenir, çünkü numune aynıdır (dar pik daha yüksek "
            "görünür ama alanı aynıdır).")
        out.append(
            f"Bileşenler izomerse (aynı karbon sayısı) FID yanıt faktörleri neredeyse eşittir; "
            f"bu durumda alan oranı kütle oranına yaklaşık eşittir: geç çıkan bileşenin kütle "
            f"kesri ≈ {m / (1 + m):.2f}. Yükseklikler entegrasyon yerine okunduğundan bu bir "
            "tahmindir; kesin değer için cihazın entegrasyon alanları kullanılmalıdır.")
    if retention is not None and "bp_C" in retention and retention["bp_C"].notna().all():
        order_bp = retention.sort_values("bp_C")["name"].tolist()
        order_tr = retention.sort_values("tR")["name"].tolist()
        if order_bp == order_tr:
            out.append("Elüsyon sırası kaynama noktası sırasıyla aynı (" + " < ".join(order_tr)
                       + "): ayrılma büyük ölçüde uçuculuğa dayanıyor, apolar/az polar kolonla uyumlu.")
        else:
            out.append("Elüsyon sırası kaynama noktası sırasından farklı: polarite/özgül "
                       "etkileşimler de rol oynuyor olabilir.")
    return out
