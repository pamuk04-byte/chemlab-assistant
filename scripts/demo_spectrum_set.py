"""Bir klasördeki spektrum setini (standartlar + bilinmeyenler + karışım) analiz eder.

Dosya adları konsantrasyonu içermelidir: 2E-4KMNO4.txt (standart), KMNO4UNK.txt (bilinmeyen),
MIXTUREUNK.txt (karışım). Konsantrasyon birimi mol/L varsayılır.

Çalıştırma (proje kökünden):
    python scripts/demo_spectrum_set.py                       # örnek sentetik set
    python scripts/demo_spectrum_set.py ~/Desktop/grup9-10    # kendi klasörün
    python scripts/demo_spectrum_set.py KLASÖR --lambda KMNO4=525 --lambda NICL2=394
Çıktı: output/spectrum_set_report.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

from chemlab.analysis import analyze_spectrum_set
from chemlab.io import read_spectrum_set
from chemlab.report import ReportInfo, build_spectrum_set_report, fmt_sci, fmt_with_uncertainty

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(ROOT / "data" / "examples" / "spectrum_set"))
    ap.add_argument("--lambda", dest="lambdas", action="append", default=[],
                    help="Analiz dalga boyu, ör. KMNO4=525 (birden fazla verilebilir)")
    ap.add_argument("--intercepts", action="store_true",
                    help="Karışım analizinde kalibrasyon kesim noktalarını da kullan")
    args = ap.parse_args()

    folder = Path(args.folder).expanduser()
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".txt", ".csv"})
    records, errors = read_spectrum_set(files)
    for e in errors:
        print("ATLANDI:", e)
    wls = {k.upper(): float(v) for k, v in (x.split("=") for x in args.lambdas)}
    res = analyze_spectrum_set(records, wavelengths_nm=wls, mixture_use_intercepts=args.intercepts)

    for a in res.analytes.values():
        c = a.calibration
        print(f"\n{a.label} @ {a.wavelength_nm:g} nm: {len(a.standards)} standart", end="")
        if c:
            print(f", ε = {c.molar_absorptivity:.4g} L·mol⁻¹·cm⁻¹, R² = {c.r_squared:.4f}, "
                  f"LOD = {fmt_sci(c.lod_mol_L)} mol/L")
        for u in a.unknowns:
            print(f"  {u.name}: c = {fmt_with_uncertainty(u.concentration_mol_L, u.uncertainty_mol_L)}"
                  f" mol/L [{u.status}]")
    for m in res.mixtures:
        parts = ", ".join(f"{a} = {fmt_sci(c)} mol/L" for a, c in zip(m.analytes, m.concentrations_mol_L))
        print(f"\n{m.name} (karışım): {parts}")

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    pdf = build_spectrum_set_report(res, ReportInfo(experiment=f"Spektrum seti: {folder.name}"))
    (out / "spectrum_set_report.pdf").write_bytes(pdf)
    print(f"\nRapor: {out / 'spectrum_set_report.pdf'}")


if __name__ == "__main__":
    main()
