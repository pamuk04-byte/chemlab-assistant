import numpy as np
import pandas as pd
import pytest

from chemlab.analysis import classify_sample, linear_calibration, run_uvvis_analysis

EPS = 2400.0  # L/mol/cm
C = np.array([2e-5, 5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4])  # mol/L
BLANK = np.array([0.001, 0.003, -0.002, 0.000, 0.002, -0.001, 0.001, 0.004, -0.003, 0.000])


def _standards():
    rng = np.random.default_rng(3)
    return pd.DataFrame({"concentration_mol_L": C, "absorbance": EPS * C + rng.normal(0, 0.002, C.size)})


def _spectrum():
    wl = np.arange(400.0, 701.0)
    return pd.DataFrame({"wavelength_nm": wl,
                         "absorbance": 0.5 * np.exp(-0.5 * ((wl - 525) / 20) ** 2) + 0.02})


def test_classify_sample():
    cal = linear_calibration(C, EPS * C, blank_absorbance=BLANK)
    assert classify_sample(cal.lod_mol_L / 2, cal, C.max()) == "< LOD"
    assert classify_sample((cal.lod_mol_L + cal.loq_mol_L) / 2, cal, C.max()) == "LOD–LOQ arası"
    assert classify_sample(1e-4, cal, C.max()) == "OK"
    assert classify_sample(5e-4, cal, C.max()) == "Aralık dışı (yüksek)"


def test_full_workflow():
    samples = pd.DataFrame({"name": ["A", "A", "A", "B"],
                            "absorbance": [EPS * 1e-4] * 3 + [EPS * 5e-4]})
    res = run_uvvis_analysis(spectrum=_spectrum(), standards=_standards(),
                             blank_absorbance=BLANK, samples=samples,
                             baseline_region_nm=(650, 700), smoothing_window=11)
    assert res.lambda_max[0] == pytest.approx(525, abs=1)
    assert res.lambda_max[1] == pytest.approx(0.5, abs=0.01)  # 0.02 zemin çıkarıldı
    a, b = res.samples
    assert (a.name, a.n_replicates, a.status) == ("A", 3, "OK")
    assert a.concentration_mol_L == pytest.approx(1e-4, rel=0.02)
    assert b.status == "Aralık dışı (yüksek)"
    assert np.isnan(b.sd_absorbance)  # tek ölçüm


def test_workflow_partial_inputs():
    only_spec = run_uvvis_analysis(spectrum=_spectrum())
    assert only_spec.calibration is None and only_spec.lambda_max is not None
    only_cal = run_uvvis_analysis(standards=_standards())
    assert only_cal.wavelength_nm is None and only_cal.calibration is not None


def test_workflow_no_smoothing_keeps_raw():
    res = run_uvvis_analysis(spectrum=_spectrum(), smoothing_window=0)
    np.testing.assert_array_equal(res.absorbance_processed, res.absorbance_raw)
