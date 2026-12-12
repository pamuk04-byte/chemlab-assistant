"""Rapor için sayı biçimlendirme yardımcıları."""
from __future__ import annotations

import math

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_sci(x: float, digits: int = 3) -> str:
    """Sayıyı rapor stili bilimsel gösterimde yazar: 1.23 × 10⁻⁴.

    Args:
        x: Sayı.
        digits: Anlamlı basamak sayısı.

    Returns:
        Biçimlendirilmiş metin. 0.01 ≤ |x| < 1000 ise düz ondalık yazılır.
        NaN için "—" döner.
    """
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e3:
        return f"{x:.{digits}g}"
    mantissa, exp = f"{x:.{digits - 1}e}".split("e")
    return f"{mantissa} × 10{str(int(exp)).translate(_SUPERSCRIPT)}"


def fmt_with_uncertainty(value: float, sd: float, digits: int = 2) -> str:
    """Değeri belirsizliğiyle ortak üs kullanarak yazar: (1.222 ± 0.010) × 10⁻⁴.

    Ondalık basamak sayısı, belirsizliğin ``digits`` anlamlı basamağına göre seçilir
    (raporlamada yaygın kural: belirsizlik 1–2 anlamlı basamak, değer aynı basamağa kadar).

    Args:
        value: Değer.
        sd: Belirsizlik (standart sapma), aynı birimde.
        digits: Belirsizliğin anlamlı basamak sayısı.
    """
    if value == 0 or math.isnan(value) or math.isnan(sd) or sd <= 0:
        return fmt_sci(value)
    # fmt_sci ile tutarlı: 0.01 ≤ |x| < 1000 ise üs kullanılmaz (0.374 ± 0.010).
    exp = 0 if 1e-2 <= abs(value) < 1e3 else math.floor(math.log10(abs(value)))
    scale = 10.0 ** exp
    v, s = value / scale, sd / scale
    decimals = max(0, digits - 1 - math.floor(math.log10(s)))
    body = f"({v:.{decimals}f} ± {s:.{decimals}f})"
    return body if exp == 0 else f"{body} × 10{str(exp).translate(_SUPERSCRIPT)}"
