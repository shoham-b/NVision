"""The claimed-sigma curve of one case of the Compare page, computed the same way for every source.

A case is a set of repeated runs (a lab window, a replayed recording, or a simulated signal and locator). Each run's
claimed sigma is the std of its posterior of the line position. The curve is the median and quartiles over the runs at
each measurement count that **every** run reached, so a case whose runs stop early is never summarised over the runs
that happen to still be going.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from nvision.metrics import claims

GRID_POINTS = 120


def claimed_sigma_curve(steps: Sequence[np.ndarray], sigmas_mhz: Sequence[np.ndarray]) -> dict[str, Any]:
    """Median and quartiles over runs of the claimed sigma.

    ``steps[i]``, ``sigmas_mhz[i]``: shape (m_i,), the stored measurement counts of run ``i`` (ascending) and its
    claimed sigma there in MHz. Between stored counts a run is interpolated linearly (:func:`claims.value_matrix`).
    Returns ``n`` (n_grid,), ``median``, ``q25``, ``q75`` (n_grid,) in MHz, ``n_runs``, and ``shortest_run`` /
    ``longest_run``, the last measurement count of the shortest and longest run; ``n`` ends at ``shortest_run``.
    """
    if not len(steps) or len(steps) != len(sigmas_mhz):
        raise ValueError("steps and sigmas_mhz must list the same non-empty set of runs")
    ends = []
    for i, s in enumerate(steps):
        s = np.asarray(s, dtype=np.float64)
        if s.ndim != 1 or s.size == 0 or not np.all(np.diff(s) > 0):
            raise ValueError(f"run {i}: steps must be a non-empty, strictly ascending 1-D array")
        ends.append(int(s[-1]))
    grid = claims.step_grid(min(ends), points=GRID_POINTS)
    starts = max(float(np.asarray(s)[0]) for s in steps)
    grid = grid[grid >= starts]  # before a run's first stored count there is no value to interpolate
    mat = claims.value_matrix(steps, sigmas_mhz, grid)  # shape: (n_runs, n_grid), MHz
    q25, med, q75 = np.percentile(mat, [25, 50, 75], axis=0)
    return {
        "n": grid.astype(int).tolist(),
        "median": med.tolist(),
        "q25": q25.tolist(),
        "q75": q75.tolist(),
        "n_runs": len(ends),
        "shortest_run": min(ends),
        "longest_run": max(ends),
    }
