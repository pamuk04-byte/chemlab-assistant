"""UV-Vis iş akışını baştan sona çalıştıran demo (komut satırı).

okuma → baseline → smoothing → λmax → kalibrasyon → numuneler → grafikler + PDF rapor

Çalıştırma (proje kökünden):  python scripts/demo_uvvis.py
Çıktılar: output/ klasörü
"""
from __future__ import annotations

from pathlib import Path

from chemlab.analysis import run_uvvis_analysis
from chemlab.io import read_calibration, read_replicates, read_samples, read_uvvis_spectrum
from chemlab.plotting import plot_calibration, plot_spectrum
from chemlab.report import ReportInfo, build_uvvis_report, fmt_sci, fmt_with_uncertainty

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "examples"
OUT = ROOT / "output"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    res = run_uvvis_analysis(
        spectrum=read_uvvis_spectrum(DATA / "kmno4_spectrum.csv"),
        standards=read_calibration(DATA / "kmno4_calibration.csv"),
        blank_absorbance=read_replicates(DATA / "kmno4_blank.csv"),
        samples=read_samples(DATA / "kmno4_samples.csv"),
        path_length_cm=1.0,
        # KMnO₄ 650–700 nm'de pratikte absorplamaz → zemin bölgesi.
        baseline_region_nm=(650, 700),
        smoothing_window=11,
        lambda_window_nm=(450, 650),
    )
    cal = res.calibration
    print(f"λmax = {res.lambda_max[0]:.0f} nm, A = {res.lambda_max[1]:.3f}")
    print(f"S = {cal.slope:.1f} L/mol, a = {cal.intercept:.4f}, R² = {cal.r_squared:.5f}")
    print(f"ε = {cal.molar_absorptivity:.0f} L·mol⁻¹·cm⁻¹, σ (kör) = {cal.sigma:.4f}")
    print(f"LOD = {fmt_sci(cal.lod_mol_L)} mol/L, LOQ = {fmt_sci(cal.loq_mol_L)} mol/L")
    for w in cal.warnings:
        print("UYARI:", w)
    for r in res.samples:
        print(f"{r.name}: c = {fmt_with_uncertainty(r.concentration_mol_L, r.uncertainty_mol_L)}"
              f" mol/L  [{r.status}]")

    plot_spectrum(res.wavelength_nm, res.absorbance_processed, res.lambda_max, unreliable=res.unreliable,
                  title="KMnO₄ (2.0 × 10⁻⁴ mol/L), b = 1 cm").savefig(OUT / "spectrum.png", dpi=200)
    plot_calibration(res.standards["concentration_mol_L"], res.standards["absorbance"], cal,
                     title="KMnO₄ kalibrasyonu, 525 nm").savefig(OUT / "calibration.png", dpi=200)

    pdf = build_uvvis_report(res, ReportInfo(
        experiment="KMnO₄ tayini (örnek veri)", analyte="KMnO₄",
        instrument="UV-Vis spektrofotometre, 1 cm kuvars küvet"))
    (OUT / "uvvis_report.pdf").write_bytes(pdf)
    print(f"Çıktılar: {OUT}")


if __name__ == "__main__":
    main()
