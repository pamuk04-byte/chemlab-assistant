"""ChemLab Assistant: Streamlit web arayüzü (giriş noktası).

Çalıştırma (proje kökünden):  streamlit run app.py

Bu dosya yalnızca sayfaları tanımlar; her sayfanın kodu views/ klasöründedir.
Hesapların hepsi chemlab paketinde yapılır.
"""
import streamlit as st

st.set_page_config(page_title="ChemLab Assistant", page_icon="🧪", layout="wide")

nav = st.navigation([
    st.Page("views/spectrum_set.py", title="Spektrum seti", icon="📚", default=True),
    st.Page("views/single_spectrum.py", title="Tek spektrum", icon="📈"),
    st.Page("views/ir.py", title="IR", icon="🌈"),
    st.Page("views/chromatography.py", title="GC / HPLC", icon="⚗️"),
    st.Page("views/calibration.py", title="Genel kalibrasyon", icon="📏"),
    st.Page("views/tools.py", title="Optik & TLC", icon="🔦"),
])
nav.run()
