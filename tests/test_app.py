"""Streamlit arayüzü için duman testleri: sayfalar örnek veriyle hatasız açılıyor mu?"""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = Path(__file__).resolve().parent.parent
SINGLE = str(ROOT / "views" / "single_spectrum.py")
SET = str(ROOT / "views" / "spectrum_set.py")


def test_router_runs():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception


def test_single_page_with_example_data():
    at = AppTest.from_file(SINGLE, default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("λmax" in m.label for m in at.metric)


def test_single_page_without_data_shows_info():
    at = AppTest.from_file(SINGLE, default_timeout=60).run()
    at.toggle[0].set_value(False).run()
    assert not at.exception
    assert any("Başlamak için" in i.value for i in at.info)


def test_set_page_with_example_set():
    at = AppTest.from_file(SET, default_timeout=60).run()
    assert not at.exception
    labels = [t.label for t in at.tabs]
    assert labels[:2] == ["KMnO₄", "NiCl₂"] and "🧪 Karışım" in labels
    assert {m.label for m in at.metric} >= {"KMnO₄", "NiCl₂"}  # karışım sonuçları


def test_set_page_wavelength_override():
    at = AppTest.from_file(SET, default_timeout=60).run()
    # Sıra numarasıyla değil etiketle seç: ana alandaki girişler kenar çubuğundakilerden önce gelir.
    wl_inputs = [n for n in at.number_input if n.label.startswith("Analiz dalga boyu")]
    assert [n.value for n in wl_inputs] == [pytest.approx(525, abs=2), pytest.approx(394, abs=2)]
    wl_inputs[0].set_value(545.0).run()  # KMnO₄
    assert not at.exception
    assert any("545 nm" in str(df.value.columns.tolist()) for df in at.dataframe)


def test_set_page_without_data():
    at = AppTest.from_file(SET, default_timeout=60).run()
    at.toggle[0].set_value(False).run()
    assert any("yükle" in i.value for i in at.info)
