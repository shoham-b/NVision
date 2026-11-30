"""``/api/compare/claimed-sigma``: one case of the Compare page, lab or simulated, through one computation
(:func:`nvision.metrics.compare_curves.claimed_sigma_curve`).

Read-only: a lab case reads the per-run histories of a lab study, a simulated case the stored per-step series that the
``/api/scan-fields`` handler serves. Raw recordings run through SBED are not offered: their stored series is not
established to be the line position's uncertainty.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException

from nvision.metrics.compare_curves import claimed_sigma_curve
from nvision.metrics.lab_process import run_trace
from nvision.metrics.lab_study import discover_labs, lab_mat_dir, lab_study_payload


def lab_case(payload: dict, window: int) -> dict[str, Any]:
    """The curve of one drive_freq window (MHz) of a lab study (``lab_study_payload``)."""
    curves = payload["curves"].get(str(window))
    if curves is None:
        raise ValueError(f"the study has no {window} MHz window")
    runs = curves["runs"]
    if runs is None:
        raise ValueError(
            "this study saved only summary lines, not each run's uncertainty, so it cannot be computed like the "
            "other cases (re-import it with nv matlab)"
        )
    sigmas = [np.asarray(r["std_mhz"], dtype=np.float64) for r in runs]  # each shape: (n_steps_of_run,), MHz
    return claimed_sigma_curve([np.arange(1, s.size + 1) for s in sigmas], sigmas)


def _lab_fwhm_mhz(folder: Path, files: list[str]) -> tuple[float | None, str | None]:
    """The linewidth the lab's program assumed in these runs, or ``(None, why)``."""
    widths = set()
    for name in files:
        try:
            model = run_trace(folder / f"{name}.mat")["model"]
        except (ValueError, OSError) as exc:
            return None, f"the linewidth is unknown: run file {name} could not be read ({exc})"
        if model["shape_final_only"]:
            return None, "the linewidth is unknown: the lab's program inferred it and saved only its final value"
        widths.add(float(model["fwhm_mhz"]))
    if len(widths) != 1:
        return None, f"the runs assumed different linewidths: {sorted(widths)} MHz"
    return widths.pop(), None


def sim_case(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The curve of one simulated signal and locator, from its ``/api/scan-fields`` rows (series in Hz)."""
    steps, sigmas = [], []
    for row in rows:
        series = row.get("series") or {}
        s, u = series.get("step"), series.get("claimed_sigma")
        if not s or not u:
            raise ValueError("a run has no stored step/claimed_sigma series (recorded before it: re-run)")
        keep = [i for i, v in enumerate(u) if v is not None]
        steps.append(np.array([s[i] for i in keep], dtype=np.float64))
        sigmas.append(np.array([u[i] for i in keep], dtype=np.float64) / 1e6)  # Hz -> MHz
    out = claimed_sigma_curve(steps, sigmas)
    for key, stored in (("fwhm_mhz", "fwhm_phys"), ("window_mhz", "window_phys")):
        values = {(r.get("compare") or {}).get(stored) for r in rows}
        value = values.pop() if len(values) == 1 else None
        out[key] = None if value is None else value / 1e6
    return out


def add_compare_route(
    app: FastAPI, lab_dirs: list[Path], scan_fields: Callable[[str, str], list[dict[str, Any]]]
) -> None:
    """Register ``GET /api/compare/claimed-sigma``: ``kind=lab&study&window``, or ``kind=sim`` with
    ``generator&noise&strategy``."""

    @app.get("/api/compare/claimed-sigma")
    def compare_claimed_sigma(
        kind: str,
        study: str | None = None,
        window: int | None = None,
        generator: str | None = None,
        noise: str | None = None,
        strategy: str | None = None,
    ) -> dict:
        try:
            if kind == "lab" and study is not None and window is not None:
                labs = discover_labs(lab_dirs)
                if study not in labs:
                    raise HTTPException(status_code=404, detail=f"No lab named {study!r}")
                payload = lab_study_payload(labs[study])
                out = lab_case(payload, window)
                files = [r["file"] for r in payload["curves"][str(window)]["runs"]]
                fwhm, why = _lab_fwhm_mhz(lab_mat_dir(labs[study]), files)
                return {**out, "fwhm_mhz": fwhm, "fwhm_unavailable": why, "window_mhz": float(window)}
            if kind == "sim" and generator and noise and strategy:
                if generator.startswith("MATLAB:"):
                    raise ValueError("raw recordings run through SBED cannot be compared yet")
                rows = [r for r in scan_fields(generator, noise) if r["strategy"] == strategy]
                if not rows:
                    raise HTTPException(status_code=404, detail=f"No {strategy} runs for {generator} at {noise}")
                return {**sim_case(rows), "fwhm_unavailable": None}
        except (ValueError, OSError) as exc:  # say what the case is missing, do not draw something else
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        raise HTTPException(
            status_code=422, detail="need kind=lab with study and window, or kind=sim with generator, noise, strategy"
        )
