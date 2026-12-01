"""NVision: Bayesian experimental design for NV-centre resonance search.

The names below are re-exported from their submodules lazily (PEP 562), so ``import nvision`` and the ``nv`` CLI
start without loading numba, scipy and the SMC belief until a name is actually used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# name -> the submodule that defines it
_LAZY: dict[str, str] = {
    "SMCMarginalDistribution": "nvision.belief.smc_marginal",
    "stable_config_hash": "nvision.cache.hashing",
    "locator_combination_cache_config": "nvision.cache.locator_keys",
    "LocatorResultsRepository": "nvision.cache.locator_repository",
    "app": "nvision.cli.app_instance",
    "CoreExperiment": "nvision.models.experiment",
    "Locator": "nvision.models.locator",
    "CompositeNoise": "nvision.models.noise",
    "CompositeOverFrequencyNoise": "nvision.models.noise",
    "Observer": "nvision.models.observer",
    "RunResult": "nvision.models.observer",
    "OverFrequencyGaussianNoise": "nvision.noises",
    "run_loop": "nvision.runner.executor",
    "measurement_repeat_key": "nvision.runner.repeat_keys",
    "repeat_seed_int": "nvision.runner.repeat_keys",
    "signal_repeat_key": "nvision.runner.repeat_keys",
    "clear_signal_experiment_cache": "nvision.runner.signal_cache",
    "get_shared_core_experiment": "nvision.runner.signal_cache",
    "DataBatch": "nvision.sim.batch",
    "CombinationGrid": "nvision.sim.combinations",
    "DEFAULT_NV_DRIVE_FREQ_MAX_PHYS": "nvision.sim.gen",
    "DEFAULT_NV_DRIVE_FREQ_MIN_PHYS": "nvision.sim.gen",
    "GAUSSIAN": "nvision.sim.gen",
    "LORENTZIAN": "nvision.sim.gen",
    "NVCenterCoreGenerator": "nvision.sim.gen",
    "PeakSpec": "nvision.sim.gen",
    "nv_center_lorentzian_bounds_for_domain": "nvision.sim.gen",
    "nv_center_smc_belief": "nvision.sim.locs.bayesian.belief_builders",
    "GenericSweepLocator": "nvision.sim.locs.coarse",
    "GaussianModel": "nvision.spectra.gaussian",
    "GaussianSpectrum": "nvision.spectra.gaussian",
    "likelihood_from_observation_model": "nvision.spectra.likelihood",
    "LorentzianModel": "nvision.spectra.lorentzian",
    "LorentzianSpectrum": "nvision.spectra.lorentzian",
    "TrueSignal": "nvision.spectra.signal",
    "UnitCubeSignalModel": "nvision.spectra.unit_cube",
    "VoigtZeemanModel": "nvision.spectra.voigt_zeeman",
    "backfill_scan_plot_data_if_missing": "nvision.viz.measurements",
    "compute_scan_plot_data": "nvision.viz.measurements",
    "plot_data_from_scan_figure": "nvision.viz.measurements",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'nvision' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_LAZY])


if TYPE_CHECKING:  # pragma: no cover - static analysers see the real names
    from nvision.belief.smc_marginal import SMCMarginalDistribution
    from nvision.cache.hashing import stable_config_hash
    from nvision.cache.locator_keys import locator_combination_cache_config
    from nvision.cache.locator_repository import LocatorResultsRepository
    from nvision.cli.app_instance import app
    from nvision.models.experiment import CoreExperiment
    from nvision.models.locator import Locator
    from nvision.models.noise import CompositeNoise, CompositeOverFrequencyNoise
    from nvision.models.observer import Observer, RunResult
    from nvision.noises import OverFrequencyGaussianNoise
    from nvision.runner.executor import run_loop
    from nvision.runner.repeat_keys import measurement_repeat_key, repeat_seed_int, signal_repeat_key
    from nvision.runner.signal_cache import clear_signal_experiment_cache, get_shared_core_experiment
    from nvision.sim.batch import DataBatch
    from nvision.sim.combinations import CombinationGrid
    from nvision.sim.gen import (
        DEFAULT_NV_DRIVE_FREQ_MAX_PHYS,
        DEFAULT_NV_DRIVE_FREQ_MIN_PHYS,
        GAUSSIAN,
        LORENTZIAN,
        NVCenterCoreGenerator,
        PeakSpec,
        nv_center_lorentzian_bounds_for_domain,
    )
    from nvision.sim.locs.bayesian.belief_builders import nv_center_smc_belief
    from nvision.sim.locs.coarse import GenericSweepLocator
    from nvision.spectra.gaussian import GaussianModel, GaussianSpectrum
    from nvision.spectra.likelihood import likelihood_from_observation_model
    from nvision.spectra.lorentzian import LorentzianModel, LorentzianSpectrum
    from nvision.spectra.signal import TrueSignal
    from nvision.spectra.unit_cube import UnitCubeSignalModel
    from nvision.spectra.voigt_zeeman import VoigtZeemanModel
    from nvision.viz.measurements import (
        backfill_scan_plot_data_if_missing,
        compute_scan_plot_data,
        plot_data_from_scan_figure,
    )


def install_rich_tracebacks() -> None:
    """Configure rich traceback to show relevant stack frames only."""
    import concurrent.futures
    import multiprocessing

    import typer
    from rich.traceback import install

    try:
        import numba

        suppress = [typer, multiprocessing, concurrent.futures, numba]
    except ImportError:
        suppress = [typer, multiprocessing, concurrent.futures]

    install(show_locals=False, suppress=suppress, width=100, word_wrap=True)


# Note: We don't call it here to avoid early import side-effects.
# The CLI entrypoints will call it as needed.

__all__ = [
    "DEFAULT_NV_DRIVE_FREQ_MAX_PHYS",
    "DEFAULT_NV_DRIVE_FREQ_MIN_PHYS",
    "EXPONENTIAL",
    "GAUSSIAN",
    "LORENTZIAN",
    # Combinations & CLI
    "CombinationGrid",
    "CompositeNoise",
    "CompositeOverFrequencyNoise",
    # Models
    "CoreExperiment",
    "DataBatch",
    "GaussianModel",
    "GaussianSpectrum",
    "GenericSweepLocator",
    # Locators
    "Locator",
    "LocatorResultsRepository",
    "LorentzianModel",
    "LorentzianSpectrum",
    # Generators
    "NVCenterCoreGenerator",
    "Observer",
    "OverFrequencyGaussianNoise",
    "Parameter",
    # Peak specs
    "PeakSpec",
    "RunResult",
    # Belief
    "SMCMarginalDistribution",
    "TrueSignal",
    "UnitCubeSignalModel",
    "VoigtZeemanModel",
    "app",
    "backfill_scan_plot_data_if_missing",
    "clear_signal_experiment_cache",
    # Viz
    "compute_scan_plot_data",
    "get_shared_core_experiment",
    "install_rich_tracebacks",
    # Spectra
    "likelihood_from_observation_model",
    # Cache
    "locator_combination_cache_config",
    # Runner
    "measurement_repeat_key",
    "nv_center_lorentzian_bounds_for_domain",
    "nv_center_smc_belief",
    "plot_data_from_scan_figure",
    "repeat_seed_int",
    "run_loop",
    "signal_repeat_key",
    # Cache
    "stable_config_hash",
]
