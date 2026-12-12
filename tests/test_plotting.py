import numpy as np

from chemlab.analysis import linear_calibration
from chemlab.plotting import plot_calibration, plot_spectrum


def test_plot_spectrum_saves(tmp_path):
    x = np.arange(400.0, 701.0)
    y = np.exp(-0.5 * ((x - 525) / 20) ** 2)
    fig = plot_spectrum(x, y, lambda_max=(525.0, 1.0))
    fig.savefig(tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 0
    assert fig.axes[0].get_xlabel() == "Dalga boyu (nm)"


def test_plot_calibration_saves(tmp_path):
    c = np.array([1e-5, 2e-5, 4e-5, 8e-5])
    a = 2400 * c
    fig = plot_calibration(c, a, linear_calibration(c, a))
    fig.savefig(tmp_path / "c.png")
    assert fig.axes[0].get_xlabel() == "Konsantrasyon (mol/L)"
