"""Preset generators, noises, and constants for NVision simulations.

This module replaces the generator/noise definitions that used to live in
``nvision.sim.cases`` so they can be imported without pulling in the
``RunCase`` / ``RunGroup`` machinery.
"""

from __future__ import annotations

import math

from nvision.models.noise import (
    CompositeNoise,
    CompositeOverFrequencyNoise,
)
from nvision.noises import (
    OverFrequencyGaussianNoise,
)
from nvision.noises.drift import DriftProcess, DriftSpec
from nvision.sim.defaults import (
    NVISION_DEFAULT_LOC_MAX_STEPS,
)

from .gen.nv_center_generator import (
    DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
    DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
    NVCenterCoreGenerator,
)

# Single source for ``nvision run`` / ``nvision render`` defaults.
DEFAULT_LOC_MAX_STEPS = NVISION_DEFAULT_LOC_MAX_STEPS


def _fmt_width(hz: float) -> str:
    return f"w{hz / 1e6:.2f}MHz"


def _fmt_contrast(c: float) -> str:
    return f"c{c:.2f}"


# Generators: NV Center variants
# Now using core architecture with TrueSignal and explicit SignalModels
def generators_basic() -> list[tuple[str, object]]:
    from nvision.sim.defaults import (
        NVISION_SIGNAL_CONTRAST,
        NVISION_SIGNAL_HWHM,
        NVISION_SIGNAL_SWEEP_MAX,
        NVISION_SIGNAL_SWEEP_MIN,
        NVISION_SIGNAL_SWEEP_PARAM,
        NVISION_SIGNAL_SWEEP_STEPS,
    )

    if NVISION_SIGNAL_SWEEP_PARAM in ("width", "contrast"):
        import numpy as np

        if NVISION_SIGNAL_SWEEP_MIN is None or NVISION_SIGNAL_SWEEP_MAX is None:
            raise ValueError(
                "NVISION_SIGNAL_SWEEP_MIN and NVISION_SIGNAL_SWEEP_MAX must be set "
                f"when NVISION_SIGNAL_SWEEP_PARAM={NVISION_SIGNAL_SWEEP_PARAM!r}"
            )
        sweep_values = np.linspace(NVISION_SIGNAL_SWEEP_MIN, NVISION_SIGNAL_SWEEP_MAX, NVISION_SIGNAL_SWEEP_STEPS)

        generators: list[tuple[str, object]] = []
        for value in sweep_values:
            value = float(value)
            if NVISION_SIGNAL_SWEEP_PARAM == "width":
                hwhm, contrast_total = value, NVISION_SIGNAL_CONTRAST
            else:
                hwhm, contrast_total = NVISION_SIGNAL_HWHM, value
            name = "NVCenter-lorentzian"
            if hwhm is not None:
                name += f"-{_fmt_width(hwhm)}"
            if contrast_total is not None:
                name += f"-{_fmt_contrast(contrast_total)}"
            generators.append(
                (
                    name,
                    NVCenterCoreGenerator(
                        drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                        drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                        variant="lorentzian",
                        hwhm=hwhm,
                        contrast_total=contrast_total,
                    ),
                )
            )
        return generators

    if NVISION_SIGNAL_HWHM is not None or NVISION_SIGNAL_CONTRAST is not None:
        name = "NVCenter-lorentzian"
        if NVISION_SIGNAL_HWHM is not None:
            name += f"-{_fmt_width(NVISION_SIGNAL_HWHM)}"
        if NVISION_SIGNAL_CONTRAST is not None:
            name += f"-{_fmt_contrast(NVISION_SIGNAL_CONTRAST)}"
        return [
            (
                name,
                NVCenterCoreGenerator(
                    drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                    drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                    variant="lorentzian",
                    hwhm=NVISION_SIGNAL_HWHM,
                    contrast_total=NVISION_SIGNAL_CONTRAST,
                ),
            )
        ]

    return [
        # NV Center generators - different variants
        (
            "NVCenter-lorentzian",
            NVCenterCoreGenerator(
                drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                variant="lorentzian",
            ),
        ),
        (
            "NVCenter-voigt",
            NVCenterCoreGenerator(
                drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                variant="voigt",
            ),
        ),
        # Selectable inhomogeneous-broadening levels on the Voigt model. inhom-0 is
        # pure Lorentzian (lorentz_frac=1.0 -> zero Gaussian/inhomogeneous width);
        # inhom-low/high add increasing inhomogeneous broadening, which tends to wash
        # any hyperfine fine structure into a single unresolved dip.
        (
            "NVCenter-inhom-0",
            NVCenterCoreGenerator(
                drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                variant="voigt",
                lorentz_frac=1.0,
            ),
        ),
        (
            "NVCenter-inhom-low",
            NVCenterCoreGenerator(
                drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                variant="voigt",
                lorentz_frac=0.85,
            ),
        ),
        (
            "NVCenter-inhom-high",
            NVCenterCoreGenerator(
                drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                variant="voigt",
                lorentz_frac=0.55,
            ),
        ),
    ]


def param_grid_generators(variant: str = "lorentzian") -> list[tuple[str, object]]:
    """Full width x contrast Cartesian grid of named (lorentzian/voigt) generators.

    Not used by the SBED run-groups by default anymore (see
    :func:`saturation_voigt_param_grid_generators`); kept for direct/manual
    lorentzian studies. Independent of ``generators_basic()``/the
    ``NVISION_SIGNAL_*`` single-axis sweep used by ad-hoc ``nvision run``
    flags, so it doesn't change plain-run behavior.
    """
    import numpy as np

    from nvision.sim.defaults import (
        NVISION_SBED_CONTRAST_MAX,
        NVISION_SBED_CONTRAST_MIN,
        NVISION_SBED_CONTRAST_STEPS,
        NVISION_SBED_WIDTH_MAX,
        NVISION_SBED_WIDTH_MIN,
        NVISION_SBED_WIDTH_STEPS,
    )

    widths = np.linspace(NVISION_SBED_WIDTH_MIN, NVISION_SBED_WIDTH_MAX, NVISION_SBED_WIDTH_STEPS)
    contrasts = np.linspace(NVISION_SBED_CONTRAST_MIN, NVISION_SBED_CONTRAST_MAX, NVISION_SBED_CONTRAST_STEPS)

    generators: list[tuple[str, object]] = []
    for width in widths:
        for contrast in contrasts:
            width, contrast = float(width), float(contrast)
            name = f"NVCenter-{variant}-{_fmt_width(width)}-{_fmt_contrast(contrast)}"
            generators.append(
                (
                    name,
                    NVCenterCoreGenerator(
                        drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                        drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                        variant=variant,
                        hwhm=width,
                        contrast_total=contrast,
                        # Preserve this grid's historical 6-dip Voigt behavior: a ¹⁴N
                        # hyperfine triplet resolved per Zeeman group, with hyperfine_shift/k_np
                        # drawn per repeat and inferred. Every other generator now
                        # defaults to hyperfine="unresolved" (the lines merge into one
                        # dip), so this grid has to ask for the triplet explicitly --
                        # combinations.py's strategies_for() sets the matching
                        # belief-side override for this grid's name pattern.
                        hyperfine="n14" if variant == "voigt" else "unresolved",
                        infer_hyperfine=(variant == "voigt"),
                    ),
                )
            )
    return generators


def _fmt_sigma_inhom(hz: float) -> str:
    return f"si{hz / 1e6:.2f}MHz"


def _fmt_hyperfine(hyperfine: str) -> str:
    return f"hf{hyperfine}"


def voigt_sigma_inhom_param_grid_generators() -> list[tuple[str, object]]:
    """Full width x contrast x sigma_inhom x hyperfine Cartesian grid of named plain-Voigt generators.

    Unlike :func:`param_grid_generators` (variant="voigt"), which sweeps only
    width x contrast and leaves the inhomogeneous (Gaussian) broadening either
    fixed or randomized per repeat, this grid makes ``sigma_inhom`` (the same
    physical Hz-scale inhomogeneous width :func:`saturation_voigt_param_grid_generators`
    sweeps) an explicit, selectable third axis, passed straight through as
    ``NVCenterVoigtModel``'s own ``sigma_inhom`` parameter (see
    :class:`~nvision.sim.gen.nv_center_generator.NVCenterCoreGenerator`).
    Reuses the same ``NVISION_SBED_SIGMA_INHOM_*`` range as the saturation-Voigt
    grid so the two lineshapes' inhomogeneous-broadening axis is directly
    comparable.

    ``hyperfine`` (``NVISION_SBED_HYPERFINE_VALUES``, default
    ``unresolved``/``n14``/``n15``) is a fourth, categorical axis: which nitrogen
    isotope's hyperfine structure the true signal resolves. It's encoded in the
    generator name (``-hf<value>``) rather than left to the class default, so
    each isotope gets its own selectable set of generators instead of silently
    always using ``NVCenterCoreGenerator``'s ``"unresolved"`` default --
    ``CombinationGrid.strategies_for()`` parses it back out of the name to keep
    the locator's belief in sync (see that function's docstring for why a
    generator/belief hyperfine mismatch is a real, silent bug and not a
    cosmetic detail). ``infer_hyperfine`` stays ``False``: like sigma_inhom and
    contrast, the isotope is a fixed, known grid coordinate here, not something
    the locator has to infer per repeat.
    """
    import numpy as np

    from nvision.sim.defaults import (
        NVISION_SBED_CONTRAST_MAX,
        NVISION_SBED_CONTRAST_MIN,
        NVISION_SBED_CONTRAST_STEPS,
        NVISION_SBED_HYPERFINE_VALUES,
        NVISION_SBED_SIGMA_INHOM_MAX,
        NVISION_SBED_SIGMA_INHOM_MIN,
        NVISION_SBED_SIGMA_INHOM_STEPS,
        NVISION_SBED_WIDTH_MAX,
        NVISION_SBED_WIDTH_MIN,
        NVISION_SBED_WIDTH_STEPS,
    )

    widths = np.linspace(NVISION_SBED_WIDTH_MIN, NVISION_SBED_WIDTH_MAX, NVISION_SBED_WIDTH_STEPS)
    contrasts = np.linspace(NVISION_SBED_CONTRAST_MIN, NVISION_SBED_CONTRAST_MAX, NVISION_SBED_CONTRAST_STEPS)
    sigma_inhoms = np.linspace(
        NVISION_SBED_SIGMA_INHOM_MIN, NVISION_SBED_SIGMA_INHOM_MAX, NVISION_SBED_SIGMA_INHOM_STEPS
    )

    generators: list[tuple[str, object]] = []
    for width in widths:
        for contrast in contrasts:
            for sigma_inhom in sigma_inhoms:
                width, contrast, sigma_inhom = float(width), float(contrast), float(sigma_inhom)
                for hyperfine in NVISION_SBED_HYPERFINE_VALUES:
                    name = (
                        f"NVCenter-voigt-{_fmt_width(width)}-{_fmt_contrast(contrast)}-"
                        f"{_fmt_sigma_inhom(sigma_inhom)}-{_fmt_hyperfine(hyperfine)}"
                    )
                    generators.append(
                        (
                            name,
                            NVCenterCoreGenerator(
                                drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                                drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                                variant="voigt",
                                hwhm=width,
                                contrast_total=contrast,
                                sigma_inhom=sigma_inhom,
                                hyperfine=hyperfine,
                            ),
                        )
                    )
    return generators


def _fmt_span(span: float) -> str:
    return f"span{span:g}"


def _fmt_gaussian_share(share: float) -> str:
    return f"gs{share:g}"


def voigt_snr_window_param_grid_generators() -> list[tuple[str, object]]:
    """Window-in-FWHM x Gaussian-share x isotope grid of named plain-Voigt generators (the SNR study's signals).

    One thing changes per axis:

    * **Window span** (``span<x>`` in the name): the window as a multiple ``x`` of the width one dip group covers
      (its hyperfine lines' FWHM intervals, overlap counted once). ONE total FWHM (``NVISION_SBED_FWHM``) is shared by
      every signal, so the covered width is that FWHM times the lines it spans and the window is ``x`` times that width:
      the same span is a different absolute window per isotope, and the same share of signal in view
      (occupancy ``1 / x``, which is what the results record; the UI shows ``x`` as the window size).
      The truth's Zeeman shift is drawn uniformly over ``x * covered`` (the prior range, a round number of linewidths),
      and the drive window ``[D, D + x * covered + 2 pad]`` adds one edge pad on each side
      (:func:`~nvision.spectra.nv_center.zeeman_shift_edge_pad`). Fixing the FWHM rather than
      stretching the window is what keeps everything with a physical scale (hyperfine offsets, the absolute convergence
      thresholds, the candidate step) meaningful across the axis.
    * **Gaussian share** (``gs<g>`` in the name): the Gaussian part of that total FWHM, 0 = pure Lorentzian. The
      Lorentzian HWHM and ``sigma_inhom`` are chosen so the total FWHM stays ``NVISION_SBED_FWHM``
      (``fwhm = 2 * hwhm_lorentz + 2 sqrt(2 ln 2) * sigma_inhom``), so the share changes the shape, not the width.
    * **Isotope** (``hf<iso>`` in the name): which nitrogen isotope's hyperfine structure the true signal resolves
      (``NVISION_SBED_HYPERFINE_VALUES``, default ``unresolved``/``n14``/``n15``). The pads sit outside the prior
      range, so every span fits every isotope.
    * **SNR** is not a generator axis: every generator carries the same ``contrast_total``
      (``NVISION_SBED_SNR_CONTRAST``) and a run is named ``SNR(x)`` (:func:`snr_study_noises`).
    """
    from nvision.sim.defaults import (
        NVISION_SBED_FWHM,
        NVISION_SBED_GAUSSIAN_SHARES,
        NVISION_SBED_HYPERFINE_VALUES,
        NVISION_SBED_SNR_CONTRAST,
        NVISION_SBED_WINDOW_SPANS,
    )
    from nvision.spectra.nv_center import (
        _SATURATION_VOIGT_SQRT2LOG2,
        MIN_HWHM,
        NV_LINE_JITTER_STEP_FWHM,
        NV_ZERO_FIELD_SPLITTING_HZ,
        _voigt_reparam_scalar,
        hyperfine_covered_width,
        hyperfine_geometry,
        zeeman_shift_edge_pad,
    )

    generators: list[tuple[str, object]] = []
    for span in NVISION_SBED_WINDOW_SPANS:
        if span < 1.0:
            raise ValueError(f"Window span must be >= 1 signal width, got {span}")
        for share in NVISION_SBED_GAUSSIAN_SHARES:
            if not 0.0 <= share < 1.0:
                raise ValueError(f"Gaussian share must be in [0, 1), got {share}")
            hwhm_lorentz = (1.0 - share) * NVISION_SBED_FWHM / 2.0
            if hwhm_lorentz < MIN_HWHM:
                raise ValueError(
                    f"Gaussian share {share} leaves a Lorentzian HWHM of {hwhm_lorentz:g} Hz, below the belief's "
                    f"lower bound {MIN_HWHM:g} Hz (total FWHM {NVISION_SBED_FWHM:g} Hz)."
                )
            sigma_inhom = share * NVISION_SBED_FWHM / (2.0 * _SATURATION_VOIGT_SQRT2LOG2)
            fwhm_total, _ = _voigt_reparam_scalar(hwhm_lorentz, sigma_inhom)

            for hyperfine in NVISION_SBED_HYPERFINE_VALUES:
                # The truth's Zeeman shift is drawn uniformly over span x the covered width (the prior range,
                # a round number of linewidths); the drive window adds one edge pad on each side so a dip drawn at
                # either end of that range is still seen whole.
                prior_range = hyperfine_covered_width(fwhm_total, hyperfine) * span
                pad = zeeman_shift_edge_pad(fwhm_total, hyperfine_geometry(hyperfine)[0])
                window = prior_range + 2.0 * pad
                name = f"NVCenter-voigt-{_fmt_span(span)}-{_fmt_gaussian_share(share)}-{_fmt_hyperfine(hyperfine)}"
                generators.append(
                    (
                        name,
                        NVCenterCoreGenerator(
                            drive_freq_min_phys=NV_ZERO_FIELD_SPLITTING_HZ,
                            drive_freq_max_phys=NV_ZERO_FIELD_SPLITTING_HZ + window,
                            variant="voigt",
                            hwhm=hwhm_lorentz,
                            contrast_total=NVISION_SBED_SNR_CONTRAST,
                            sigma_inhom=sigma_inhom,
                            hyperfine=hyperfine,
                            window_fwhm=prior_range / NVISION_SBED_FWHM,
                            line_walk_step_phys=NV_LINE_JITTER_STEP_FWHM * fwhm_total,
                        ),
                    )
                )
    return generators


# The lab's Bayesian ESR (articles/sections/results.tex, lab section): one 15N-polarized NV line, CW ODMR, contrast
# C = 0.14 and the width held fixed at a calibrated value, swept windows of 5-150 MHz. Two widths were used, FWHM
# 3.5 MHz (first set, 40/100/150 MHz) and 1.82 MHz (second set, 5-100 MHz). Units: Hz, contrast dimensionless
# (C = the dip depth = contrast_total / 2, see line_contrast).
LAB_MIRROR_CONTRAST: float = 0.14
LAB_MIRROR_FWHMS_PHYS: tuple[float, ...] = (1.82e6, 3.5e6)
LAB_MIRROR_WINDOWS_PHYS: tuple[float, ...] = (5e6, 10e6, 20e6, 50e6, 100e6, 150e6)
LAB_MIRROR_SNR: float = 5.0

# Tracking: the article's claim is for a prior narrower than the line (sigma_0 <~ Gamma); these straddle it, in a
# window wide enough (TRACKING_SPAN FWHMs) that a global search would cost far more than the refine.
TRACKING_PRIOR_STD_FWHMS: tuple[float, ...] = (0.25, 0.5, 1.0)
TRACKING_SPAN: float = 20.0


def tracking_walk_step_fwhm(prior_std_fwhm: float) -> float:
    """Tracking's random-walk step per measurement, in FWHM, for a starting prior of std ``prior_std_fwhm`` FWHM.

    That std is the random walk accumulated since the line was last measured, a gap of one run's measurement budget,
    so one step is ``prior_std_fwhm / sqrt(gap)`` and the line keeps drifting at that rate during the run.
    """
    from nvision.sim.defaults import NVISION_MAX_MEASUREMENTS

    return prior_std_fwhm / math.sqrt(NVISION_MAX_MEASUREMENTS)


def _window_grid_lorentzian(window_phys: float, fwhm_phys: float, contrast_total: float, **extra) -> object:
    """A pure-Lorentzian single-line window-grid signal: drive window ``[D, D + window_phys]`` (Hz), the dip drawn
    uniformly over the window less a half-FWHM edge pad on each side (the article grid's convention)."""
    from nvision.spectra.nv_center import (
        NV_LINE_JITTER_STEP_FWHM,
        NV_ZERO_FIELD_SPLITTING_HZ,
        hyperfine_geometry,
        zeeman_shift_edge_pad,
    )

    pad = zeeman_shift_edge_pad(fwhm_phys, hyperfine_geometry("unresolved")[0])
    prior_range = window_phys - 2.0 * pad
    if not prior_range > 0.0:
        raise ValueError(f"Window {window_phys:g} Hz leaves no room for a {fwhm_phys:g} Hz line inside its edge pads.")
    extra.setdefault("line_walk_step_phys", NV_LINE_JITTER_STEP_FWHM * fwhm_phys)
    return NVCenterCoreGenerator(
        drive_freq_min_phys=NV_ZERO_FIELD_SPLITTING_HZ,
        drive_freq_max_phys=NV_ZERO_FIELD_SPLITTING_HZ + window_phys,
        variant="voigt",
        hwhm=fwhm_phys / 2.0,
        contrast_total=contrast_total,
        sigma_inhom=0.0,
        hyperfine="unresolved",
        window_fwhm=prior_range / fwhm_phys,
        **extra,
    )


def lab_mirror_generator_name(window_phys: float, fwhm_phys: float) -> str:
    """``NVCenter-voigt-span-lab-w<W>MHz-fwhm<Gamma>MHz``: named by the lab's own window and width (MHz)."""
    return f"NVCenter-voigt-span-lab-w{window_phys / 1e6:g}MHz-fwhm{fwhm_phys / 1e6:g}MHz"


def lab_mirror_generators() -> list[tuple[str, object]]:
    """The simulated mirror of the lab runs: a Lorentzian line of the lab's contrast and widths in its windows.

    The truth is drawn over the window as in the article grid (the lab's line sat at the window centre). Run with
    ``Bayesian-SBED-KnownShape`` it infers only the line position and the noise, as the lab's Bayesian ESR does.
    """
    contrast_total = 2.0 * LAB_MIRROR_CONTRAST
    return [
        (lab_mirror_generator_name(w, g), _window_grid_lorentzian(w, g, contrast_total))
        for g in LAB_MIRROR_FWHMS_PHYS
        for w in LAB_MIRROR_WINDOWS_PHYS
    ]


def tracking_generator_name(prior_std_fwhm: float) -> str:
    """``NVCenter-voigt-span<N>-gs0-hfunresolved-track<s>``: the article-grid signal of span N, tracked with a prior
    of std ``s`` FWHM."""
    return f"NVCenter-voigt-{_fmt_span(TRACKING_SPAN)}-gs0-hfunresolved-track{prior_std_fwhm:g}"


def tracking_generators() -> list[tuple[str, object]]:
    """Tracking: the article grid's pure-Lorentzian signal at ``TRACKING_SPAN``, with an honest Gaussian prior of std
    ``TRACKING_PRIOR_STD_FWHMS`` x FWHM on the line position (``tracking_prior_std_fwhm``).

    The line keeps random-walking during the run at the rate that built that std (:func:`tracking_walk_step_fwhm`),
    and, unlike every other signal, the locators are told the step (``locator_models_line_walk``)."""
    from nvision.sim.defaults import NVISION_SBED_FWHM, NVISION_SBED_SNR_CONTRAST

    window = (TRACKING_SPAN + 1.0) * NVISION_SBED_FWHM  # span x FWHM plus a half-FWHM pad each side
    return [
        (
            tracking_generator_name(s),
            _window_grid_lorentzian(
                window,
                NVISION_SBED_FWHM,
                NVISION_SBED_SNR_CONTRAST,
                tracking_prior_std_fwhm=s,
                line_walk_step_phys=tracking_walk_step_fwhm(s) * NVISION_SBED_FWHM,
                locator_models_line_walk=True,
            ),
        )
        for s in TRACKING_PRIOR_STD_FWHMS
    ]


def window_grid_study_fields() -> dict[str, dict[str, object]]:
    """``{generator name: grid_* fields}`` naming the study of the window-grid signals outside the search grid.

    The lab mirror and tracking signals record the same ``grid_*`` metrics as the search grid, so the results UI
    cannot tell them apart from the cache alone. Keys: ``grid_study`` ("lab_mirror" or "tracking") and that study's
    own axes: ``grid_lab_window`` and ``grid_lab_fwhm`` (Hz), or ``grid_tracking_prior_std`` (in FWHM).
    """
    fields: dict[str, dict[str, object]] = {
        lab_mirror_generator_name(w, g): {"grid_study": "lab_mirror", "grid_lab_window": w, "grid_lab_fwhm": g}
        for g in LAB_MIRROR_FWHMS_PHYS
        for w in LAB_MIRROR_WINDOWS_PHYS
    }
    for s in TRACKING_PRIOR_STD_FWHMS:
        fields[tracking_generator_name(s)] = {"grid_study": "tracking", "grid_tracking_prior_std": s}
    return fields


def saturation_voigt_param_grid_generators() -> list[tuple[str, object]]:
    """Full contrast x sigma_inhom grid of named saturation-Voigt generators.

    Default generator set for the SBED run-groups in ``run_groups.py``.

    Sweeps target **contrast** directly (the same ``NVISION_SBED_CONTRAST_*`` range
    ``param_grid_generators()`` uses for lorentzian/voigt, so all three lineshape
    study grids move contrast by the same amount per step and are directly
    comparable) and ``sigma_inhom`` (independent inhomogeneous/Gaussian width,
    uncoupled from contrast). ``saturation`` is *solved* per grid point from the
    target contrast by inverting the saturation law ``C = c_max * s/(1+s)``:
    ``s = C / (c_max - C)``, with ``c_max`` held fixed at
    :data:`NVISION_SBED_C_MAX`. This replaces an earlier design that swept
    ``saturation`` linearly: because ``s/(1+s)`` saturates quickly, most of a
    linear ``saturation`` grid barely moved contrast at all (78% of the total
    contrast change happened in the first of 5 steps). Sweeping contrast directly
    makes every grid point move the signal by a comparable, intended amount.

    ``c_max`` is not passed to :class:`NVCenterCoreGenerator` (no such field --
    see its docstring): it's a fixed model constant
    (:data:`~nvision.spectra.nv_center.NV_SATURATION_C_MAX`), not a per-repeat
    value, and it reads the identical ``NVISION_SBED_C_MAX`` env var/default so
    the two can never drift apart.
    """
    import numpy as np

    from nvision.sim.defaults import (
        NVISION_SBED_C_MAX,
        NVISION_SBED_CONTRAST_MAX,
        NVISION_SBED_CONTRAST_MIN,
        NVISION_SBED_CONTRAST_STEPS,
        NVISION_SBED_SIGMA_INHOM_MAX,
        NVISION_SBED_SIGMA_INHOM_MIN,
        NVISION_SBED_SIGMA_INHOM_STEPS,
    )

    if NVISION_SBED_CONTRAST_MAX >= NVISION_SBED_C_MAX:
        raise ValueError(
            f"NVISION_SBED_CONTRAST_MAX ({NVISION_SBED_CONTRAST_MAX}) must be strictly less "
            f"than NVISION_SBED_C_MAX ({NVISION_SBED_C_MAX}) -- contrast can only approach "
            "c_max asymptotically (C = c_max*s/(1+s)), never reach or exceed it."
        )

    contrasts = np.linspace(NVISION_SBED_CONTRAST_MIN, NVISION_SBED_CONTRAST_MAX, NVISION_SBED_CONTRAST_STEPS)
    sigma_inhoms = np.linspace(
        NVISION_SBED_SIGMA_INHOM_MIN, NVISION_SBED_SIGMA_INHOM_MAX, NVISION_SBED_SIGMA_INHOM_STEPS
    )

    generators: list[tuple[str, object]] = []
    for contrast in contrasts:
        for sigma_inhom in sigma_inhoms:
            contrast, sigma_inhom = float(contrast), float(sigma_inhom)
            saturation = contrast / (NVISION_SBED_C_MAX - contrast)
            name = f"NVCenter-saturation_voigt-{_fmt_contrast(contrast)}-{_fmt_sigma_inhom(sigma_inhom)}"
            generators.append(
                (
                    name,
                    NVCenterCoreGenerator(
                        drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                        drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                        variant="saturation_voigt",
                        saturation=saturation,
                        sigma_inhom=sigma_inhom,
                    ),
                )
            )
    return generators


# Noise tiers


def noises_single_each() -> list[tuple[str, CompositeNoise | None]]:
    import numpy as np

    from nvision.sim.defaults import (
        NVISION_NOISE_GAUSS_STEPS,
        NVISION_NOISE_MAX_GAUSS,
    )

    noises = []
    if NVISION_NOISE_GAUSS_STEPS > 1:
        sigmas = np.linspace(0.0, NVISION_NOISE_MAX_GAUSS, NVISION_NOISE_GAUSS_STEPS)
    elif NVISION_NOISE_GAUSS_STEPS == 1:
        sigmas = [NVISION_NOISE_MAX_GAUSS]
    else:
        sigmas = []

    for sigma in sigmas:
        sigma_val = float(round(sigma, 4))
        noises.append(
            (
                f"Gauss({sigma_val})",
                CompositeNoise(
                    over_frequency_noise=CompositeOverFrequencyNoise([OverFrequencyGaussianNoise(sigma_val)])
                ),
            )
        )

    return noises


# The article's SNR = C / sigma (Eq. snr) divides by the per-line contrast C. ``contrast_total`` is the depth summed
# over both Zeeman groups (each carries half of it), so C = LINE_CONTRAST_FRACTION * contrast_total. This is the ONE
# place the factor lives; the Python (sigma <-> SNR) and the UI (static/bootstrap.js) both use it.
LINE_CONTRAST_FRACTION: float = 0.5


def line_contrast(contrast_total: float) -> float:
    """The per-line contrast C of the article: ``contrast_total`` (summed over both Zeeman groups) / 2."""
    return LINE_CONTRAST_FRACTION * float(contrast_total)


def sigma_for_contrast_snr(contrast_total: float, snr: float) -> float:
    """Per-shot Gaussian sigma of an SNR = C / sigma on a signal of this ``contrast_total``: ``C / snr``."""
    if not snr > 0:
        raise ValueError(f"SNR must be positive, got {snr}")
    return line_contrast(contrast_total) / snr


def snr_for_contrast_sigma(contrast_total: float, sigma: float) -> float:
    """SNR = C / sigma of a signal of this ``contrast_total`` under Gaussian noise ``sigma`` (inf for sigma 0)."""
    return line_contrast(contrast_total) / sigma if sigma > 0 else float("inf")


def snr_noise_name(snr: float, drift_label: str | None = None) -> str:
    """The name of the noise level of a given SNR: ``SNR(20)`` (``SNR(20)+Drift(label)`` with a drift scenario)."""
    name = f"SNR({snr:g})"
    return name if drift_label is None else f"{name}+Drift({drift_label})"


def snr_study_noises() -> list[tuple[str, CompositeNoise | None]]:
    """Noise grid of the SNR studies: one ``SNR(x)`` per level of ``NVISION_SBED_SNR_VALUES``.

    A run is identified by its SNR; the Gaussian sigma (``C / SNR``, C = ``contrast_total`` / 2) is derived per signal
    when the combination is resolved (``CombinationGrid.resolve``), so the objects returned here are at the reference
    contrast ``NVISION_SBED_SNR_CONTRAST``, only for listing. The ``drive-control`` group uses the same levels, where
    the SNR is nominal: the contrast of a drive-controlled signal comes from the drive.
    """
    from nvision.sim.defaults import NVISION_SBED_SNR_CONTRAST, NVISION_SBED_SNR_VALUES

    noises = []
    for snr in NVISION_SBED_SNR_VALUES:
        if snr <= 0:
            raise ValueError(f"SNR levels must be positive, got {snr}")
        noises.append(
            (snr_noise_name(snr), gauss_with_drift(sigma_for_contrast_snr(NVISION_SBED_SNR_CONTRAST, snr), None))
        )
    return noises


# Drift scenarios
#
# Assumed duration of one simulated shot. It turns the physical timescales below into
# shots, so a strategy that takes more shots is exposed to proportionally more drift
# (SBED at 200 shots spans ~100 s; a sweep at thousands of shots, ~80 min). Not part
# of the noise name, so changing it would silently reuse cached results: add a scenario
# instead.
DRIFT_SHOT_DURATION_S = 0.5

# NdFeB remanence temperature coefficient (about -0.12 %/K): a permanent magnet's field,
# and so the Zeeman splitting, tracks the same temperature that moves the center.
_NDFEB_TEMPCO_PER_K = -0.0012


def drift_scenarios() -> list[DriftSpec]:
    """Named drift scenarios, from negligible to deliberately beyond realistic.

    Center shift is -74 kHz/K; splitting shift is 2.8 kHz/mG, plus -0.12 %/K of the
    splitting for a permanent magnet. The simulated splitting is drawn from 0-60 MHz
    (B up to ~21 G), so at a mid-range 30 MHz, 1 K moves a permanent magnet's splitting
    ~36 kHz — about half the center's shift.
    """
    dt = DRIFT_SHOT_DURATION_S
    return [
        # Temperature-controlled mount, laser long warmed up, permanent magnet.
        # Center wander ~1.5 kHz, splitting ~1.5-2 kHz: a near-zero control.
        DriftSpec(
            label="stable",
            shot_duration_s=dt,
            temperature_k=DriftProcess(ou_sigma=0.02, ou_tau_s=1800.0),
            field_mg=DriftProcess(ou_sigma=0.5, ou_tau_s=600.0),
            magnet_tempco_per_k=_NDFEB_TEMPCO_PER_K,
        ),
        # Uncontrolled room: slow wander plus a 20-minute air-conditioning cycle, occasional
        # small field jumps from nearby equipment. Center ~20-40 kHz, splitting ~10-20 kHz.
        DriftSpec(
            label="lab",
            shot_duration_s=dt,
            temperature_k=DriftProcess(ou_sigma=0.3, ou_tau_s=1200.0, periodic_amplitude=0.2, periodic_period_s=1200.0),
            field_mg=DriftProcess(ou_sigma=2.0, ou_tau_s=600.0, step_rate_per_s=1 / 1800, step_sigma=3.0),
            magnet_tempco_per_k=_NDFEB_TEMPCO_PER_K,
        ),
        # Measuring before thermal equilibrium (laser/microwave just switched on): the
        # sample warms 4 K with a 5-minute time constant. Center -300 kHz at full warm-up
        # (~-85 kHz within an SBED-length run); a 30 MHz permanent-magnet splitting -145 kHz.
        DriftSpec(
            label="warmup",
            shot_duration_s=dt,
            temperature_k=DriftProcess(warmup_amplitude=4.0, warmup_tau_s=300.0, ou_sigma=0.1, ou_tau_s=1200.0),
            field_mg=DriftProcess(ou_sigma=0.5, ou_tau_s=600.0),
            magnet_tempco_per_k=_NDFEB_TEMPCO_PER_K,
        ),
        # Electromagnet: coils heat and the field sags 40 mG (0.4% of 10 G) over 15 minutes,
        # with supply wander and switching jumps. Splitting -110 kHz at full sag; center ~7 kHz.
        DriftSpec(
            label="electromagnet",
            shot_duration_s=dt,
            temperature_k=DriftProcess(ou_sigma=0.1, ou_tau_s=1200.0),
            field_mg=DriftProcess(
                warmup_amplitude=-40.0,
                warmup_tau_s=900.0,
                ou_sigma=4.0,
                ou_tau_s=300.0,
                step_rate_per_s=1 / 900,
                step_sigma=5.0,
            ),
            magnet_tempco_per_k=0.0,
        ),
        # Beyond realistic, to find where each strategy breaks: 15 K warm-up (center
        # -1.1 MHz), 200 mG field sag (splitting -560 kHz), frequent field jumps.
        DriftSpec(
            label="stress",
            shot_duration_s=dt,
            temperature_k=DriftProcess(
                warmup_amplitude=15.0,
                warmup_tau_s=300.0,
                ou_sigma=1.0,
                ou_tau_s=600.0,
                periodic_amplitude=1.0,
                periodic_period_s=600.0,
            ),
            field_mg=DriftProcess(
                warmup_amplitude=-200.0,
                warmup_tau_s=300.0,
                ou_sigma=20.0,
                ou_tau_s=300.0,
                step_rate_per_s=1 / 300,
                step_sigma=30.0,
            ),
            magnet_tempco_per_k=_NDFEB_TEMPCO_PER_K,
        ),
    ]


def drift_scenario(label: str) -> DriftSpec | None:
    for spec in drift_scenarios():
        if spec.label == label:
            return spec
    return None


def drift_noise_name(snr: float, label: str) -> str:
    return snr_noise_name(snr, label)


def drift_study_noises() -> list[tuple[str, CompositeNoise | None]]:
    """A no-drift control plus every drift scenario, all at one SNR (``NVISION_DRIFT_SNR``).

    Named ``SNR(x)`` / ``SNR(x)+Drift(label)``; as in :func:`snr_study_noises` the sigma is derived per signal at
    resolve time and the objects here are at the reference contrast.
    """
    from nvision.sim.defaults import NVISION_DRIFT_SNR, NVISION_SBED_SNR_CONTRAST

    if NVISION_DRIFT_SNR <= 0:
        raise ValueError(f"NVISION_DRIFT_SNR must be positive, got {NVISION_DRIFT_SNR}")
    sigma = sigma_for_contrast_snr(NVISION_SBED_SNR_CONTRAST, NVISION_DRIFT_SNR)
    noises: list[tuple[str, CompositeNoise | None]] = [
        (snr_noise_name(NVISION_DRIFT_SNR), gauss_with_drift(sigma, None))
    ]
    for spec in drift_scenarios():
        noises.append((drift_noise_name(NVISION_DRIFT_SNR, spec.label), gauss_with_drift(sigma, spec)))
    return noises


def gauss_with_drift(sigma: float, drift: DriftSpec | None) -> CompositeNoise:
    return CompositeNoise(
        over_frequency_noise=CompositeOverFrequencyNoise([OverFrequencyGaussianNoise(sigma)]),
        drift=drift,
    )


def drive_controlled_generators() -> list[tuple[str, object]]:
    """Generators whose microwave drive is a per-measurement setting (CW and pulsed ODMR).

    Sweeps over nitrogen isotopes in ``NVISION_SBED_HYPERFINE_VALUES``; the drive physics lives in
    :mod:`nvision.spectra.nv_center_drive`. Locators that do not choose the drive measure at the
    generator's baseline drive; ``Bayesian-SBED-Drive`` chooses it per step.
    """
    from nvision.sim.defaults import NVISION_SBED_FWHM, NVISION_SBED_HYPERFINE_VALUES
    from nvision.spectra.nv_center import NV_LINE_JITTER_STEP_FWHM

    generators: list[tuple[str, object]] = []
    for mode, variant in (("cw", "cw_drive"), ("pulsed", "pulsed_drive")):
        for hyperfine in NVISION_SBED_HYPERFINE_VALUES:
            name = f"NVCenter-{mode}-drive-{_fmt_hyperfine(hyperfine)}"
            generators.append(
                (
                    name,
                    NVCenterCoreGenerator(
                        drive_freq_min_phys=DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
                        drive_freq_max_phys=DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
                        variant=variant,
                        hyperfine=hyperfine,
                        line_walk_step_phys=NV_LINE_JITTER_STEP_FWHM * NVISION_SBED_FWHM,
                    ),
                )
            )
    return generators
