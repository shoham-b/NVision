"""The Compare page's claimed-sigma curve: one computation for lab and simulated cases."""

from __future__ import annotations

import re

import numpy as np
import pytest

from nvision.cli.api_server import _STATIC_ASSET_NAMES
from nvision.cli.compare_api import lab_case, sim_case
from nvision.gui.report import _STATIC_DIR
from nvision.metrics.compare_curves import claimed_sigma_curve


def test_curve_is_the_median_and_quartiles_up_to_the_shortest_run():
    sigmas = [np.full(20, 1.0), np.full(20, 2.0), np.full(8, 3.0)]
    out = claimed_sigma_curve([np.arange(1, s.size + 1) for s in sigmas], sigmas)
    assert out["n"][0] == 1
    assert out["n"][-1] == 8  # never summarised over only the runs still going
    assert out["median"] == pytest.approx([2.0] * len(out["n"]))
    assert (out["q25"][0], out["q75"][0]) == pytest.approx((1.5, 2.5))
    assert (out["n_runs"], out["shortest_run"], out["longest_run"]) == (3, 8, 20)


def test_curve_rejects_unordered_steps():
    with pytest.raises(ValueError, match="ascending"):
        claimed_sigma_curve([np.array([2, 1])], [np.array([1.0, 1.0])])


def test_a_lab_and_a_simulated_case_with_the_same_runs_give_the_same_curve():
    sigmas_mhz = [np.linspace(2.0, 0.5, 30), np.linspace(3.0, 1.0, 30)]
    lab = lab_case({"curves": {"50": {"runs": [{"std_mhz": s.tolist()} for s in sigmas_mhz]}}}, 50)
    rows = [
        {
            "series": {"step": list(range(1, 31)), "claimed_sigma": (s * 1e6).tolist()},
            "compare": {"fwhm_phys": 1.82e6, "window_phys": 50e6},
        }
        for s in sigmas_mhz
    ]
    sim = sim_case(rows)
    assert sim["n"] == lab["n"]
    assert sim["median"] == pytest.approx(lab["median"])
    assert (sim["fwhm_mhz"], sim["window_mhz"]) == pytest.approx((1.82, 50.0))


def test_a_lab_study_without_per_run_histories_says_so():
    with pytest.raises(ValueError, match="only summary lines"):
        lab_case({"curves": {"100": {"runs": None}}}, 100)


def test_a_simulated_run_without_a_series_fails():
    with pytest.raises(ValueError, match="no stored"):
        sim_case([{"series": None}])


def test_the_server_serves_every_script_the_page_loads():
    page = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert set(re.findall(r'<script src="([^"]+)"', page)) <= set(_STATIC_ASSET_NAMES)
