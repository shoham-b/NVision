from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import multiprocessing
import os
import queue
import re
import struct
import sys
import time
from datetime import UTC, datetime
from logging.handlers import QueueHandler, QueueListener
from multiprocessing import shared_memory
from pathlib import Path
from typing import Annotated, Any
from zoneinfo import ZoneInfo

import polars as pl
import typer
from rich.console import Console
from rich.logging import RichHandler

from nvision.cache import CacheBridge
from nvision.cli import defaults as cli_defaults
from nvision.cli import options as cli_options
from nvision.cli import run_history
from nvision.cli.app_instance import app
from nvision.cli.monitor import MonitorErrorHandler, MonitorLogHandler, ProgressMonitor
from nvision.cli.run_history import parse_started_combos_from_log as _parse_started_combos_from_log
from nvision.models.task import LocatorTask
from nvision.runner import TaskListBuildConfig, build_task_list, graph_queue, run_task
from nvision.sim import run_groups as sim_run_groups
from nvision.sim.grid_enums import GeneratorName, NoiseName
from nvision.tools import stall_watch
from nvision.tools.artifacts import (
    merge_locator_results_with_existing,
    prepare_artifact_tree,
    write_locator_results,
    write_run_status,
)
from nvision.tools.log_context import CombinationLogFilter
from nvision.tools.paths import ARTIFACTS_ROOT, LOGS_ROOT, ensure_out_dir
from nvision.tools.utils import NVISION_RNG_SEED

log = logging.getLogger("nvision")


def _maybe_autostart_server(out_dir: Path, open_browser: bool) -> None:
    """Start `nv serve` in the background so progress can be watched live while this
    run executes, instead of only after it finishes.

    Safe to call unconditionally: `serve()` no-ops (just reuses/opens the browser) if
    a healthy server is already answering on the target port, and never blocks or
    raises into the caller — a UI-convenience feature must not take down a run.
    """
    if not open_browser:
        return
    try:
        from nvision.cli.serve import serve as _serve_cmd

        _serve_cmd(directory=out_dir, port=None, no_open=False, background=True)
    except Exception:
        log.warning("Could not auto-start the results server; continuing without it.", exc_info=True)


console = Console()


def _thread_budget(runners: int, n_tasks: int | None = None) -> tuple[int, int]:
    """Split the core budget into (n_processes, threads_per_process).

    Cores are worth far more as processes than as threads here: tasks are fully
    independent (no synchronization, near-linear scaling), whereas the intra-task
    kernels run over ~1k-particle arrays where numba's fork/join barrier overhead is
    a large fraction of the work, and much of the per-step cost is Python-level
    orchestration that does not thread at all. So we keep the requested process count
    and hand each worker only the leftover cores, rather than the reverse.

    Never spawns more workers than there are tasks -- on Windows each worker pays a
    fresh ~1s interpreter+import startup, so idle workers are pure cost.
    """
    cores = os.cpu_count() or 1
    n_proc = max(1, int(runners))
    if n_tasks is not None:
        n_proc = max(1, min(n_proc, int(n_tasks)))
    threads = max(1, cores // n_proc)
    return n_proc, threads


def _worker_init(
    log_queue: multiprocessing.Queue,
    log_level: int,
    shm_name: str | None = None,
    shm_lock: Any | None = None,
    sweep_shm_name: str | None = None,
    sweep_shm_lock: Any | None = None,
    threads_per_worker: int = 1,
) -> None:
    """Initialize worker process: set up logging and shared signal/sweep caches."""
    # Cap intra-process threading BEFORE numba/numpy are imported here. Each worker
    # otherwise defaults to one thread per core for both numba's `parallel=True`
    # kernels and numpy's BLAS (the EIG `M @ w` matvecs), so N runners x C cores
    # oversubscribes the machine N-fold. Numba's threading layer busy-waits at
    # parallel-region barriers, so oversubscription actively burns cycles rather
    # than merely failing to help. The parent picks the split (see
    # `_thread_budget`); tasks are independent, so cores are better spent on
    # processes than on threads inside 1k-particle kernels.
    _t = str(max(1, int(threads_per_worker)))
    for _var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_var] = _t

    from nvision.runner.signal_cache import initialize_shared_cache
    from nvision.runner.sweep_cache import initialize_shared_sweep_cache
    from nvision.tools.log_context import CombinationLogFilter

    initialize_shared_cache(shm_name, shm_lock)
    initialize_shared_sweep_cache(sweep_shm_name, sweep_shm_lock)

    # Defensive: by the time this runs, numba has typically already been imported
    # (as a side effect of unpickling this very initializer's module) and cached
    # NUMBA_NUM_THREADS from the pre-worker-init environment, before the loop above
    # set it. reload_config() re-reads the env now, while the threading layer is
    # still unlaunched, so it updates the cached value instead of conflicting with
    # it. Without this, set_num_threads() below would launch the thread pool at the
    # stale cached count and mark the threading layer initialized, and the first
    # real numba compile's own reload_config() call would then raise trying to
    # reconcile the env value against that already-launched, now-immutable count.
    with contextlib.suppress(Exception):
        from numba.core import config as _numba_config

        _numba_config.reload_config()

        import numba

        numba.set_num_threads(max(1, int(threads_per_worker)))

    root = logging.getLogger()
    root.setLevel(log_level)
    # Clear any existing handlers inherited from the parent or defaults
    for h in root.handlers[:]:
        root.removeHandler(h)

    _combo_filter = CombinationLogFilter()
    _queue_handler = QueueHandler(log_queue)
    _queue_handler.addFilter(_combo_filter)
    root.addHandler(_queue_handler)

    # Silence verbose third-party loggers
    for noisy_logger in ["numba", "llvmlite", "matplotlib"]:
        logging.getLogger(noisy_logger).setLevel(logging.INFO)


def _split_oversized_tasks(tasks: list[LocatorTask], runners: int, min_chunk: int = 3) -> list[LocatorTask]:
    """Split tasks with many repeats across multiple sub-tasks.

    Small tasks (``repeats <= runners * min_chunk``) are kept intact so that all
    repeats of the same combination stay in one process — the sweep and signal
    caches benefit from process-local reuse.

    Large tasks are split into sub-tasks so that idle workers can help process
    repeats from the same combination.  Each sub-task carries a ``repeat_offset``
    so the executor knows which global repeat indices it owns, and the original
    ``task_id`` so that progress tracking aggregates correctly across sub-tasks.

    Parameters
    ----------
    tasks:
        The original task list from ``build_task_list``.
    runners:
        Number of runner processes available.
    min_chunk:
        Minimum repeats per chunk.  Tasks with ``repeats <= runners * min_chunk``
        are never split.  Default 3.
    """
    split: list[LocatorTask] = []
    for task in tasks:
        repeats = task.repeats
        if repeats <= runners * min_chunk:
            split.append(task)
            continue

        n_chunks = min(runners, repeats)
        base, extra = divmod(repeats, n_chunks)
        offset = 0
        for i in range(n_chunks):
            chunk_size = base + (1 if i < extra else 0)
            sub = LocatorTask(
                combination=task.combination,
                repeats=chunk_size,
                seed=task.seed,
                slug=task.slug,
                out_dir=task.out_dir,
                scans_dir=task.scans_dir,
                bayes_dir=task.bayes_dir,
                loc_max_steps=task.loc_max_steps,
                sweep_max_steps=task.sweep_max_steps,
                loc_timeout_s=task.loc_timeout_s,
                use_cache=task.use_cache,
                cache_dir=task.cache_dir,
                log_queue=task.log_queue,
                log_level=task.log_level,
                ignore_cache_strategy=task.ignore_cache_strategy,
                require_cache=task.require_cache,
                dry_run=task.dry_run,
                progress_queue=task.progress_queue,
                task_id=task.task_id,
                repeat_offset=offset,
                repeat_total=task.repeat_total,
                defer_graphs=task.defer_graphs,
            )
            split.append(sub)
            offset += chunk_size

    return split


def _maybe_archive_combo(task: LocatorTask, cache_bridge: CacheBridge | None, log: logging.Logger) -> None:
    """Best-effort: move a finished combination to its Parquet archive.

    See ``nvision/cache/parquet_archive.py`` -- once a combination reaches its full
    repeat target it stops being written to, so its SQLite rows are pure dead weight
    in a live, point-access store; archiving is transparent to every read path above
    ``CategoryDataStore``, so this never changes what the results UI or a later resumed
    run sees. Never raises: archiving is a disk-space optimization, never allowed to
    break a run. Callers must only invoke this once ALL of a combination's sub-tasks
    (see ``_split_oversized_tasks``) are confirmed done, not from within a single
    sub-task's own completion -- a sibling sub-task could still be writing to the same
    combination.
    """
    if task.dry_run or not task.use_cache:
        return
    bridge = cache_bridge
    owns_bridge = False
    try:
        if bridge is None:
            if not task.cache_dir:
                return
            bridge = CacheBridge(task.cache_dir, shard_suffix=task.shard_index)
            owns_bridge = True
        from nvision.sim.combinations import CombinationGrid

        category = CombinationGrid.generator_category(task.generator_name)
        repo = bridge.get_cache_for_category(category)
        repo.archive_if_complete(
            generator=task.generator_name,
            noise=task.noise_name,
            strategy=task.strategy_name,
            seed=task.seed,
            max_steps=task.loc_max_steps,
            timeout_s=task.loc_timeout_s,
            target_repeats=task.repeat_total or task.repeats,
            log=log,
        )
    except Exception:
        log.debug("Post-completion archive check failed for %s (non-fatal)", task.slug, exc_info=True)
    finally:
        if owns_bridge and bridge is not None:
            bridge.close()


def _graph_worker_entry(
    log_queue: Any,
    log_level: int,
    spool: str,
    cache_dir: str,
    shard_index: str | None,
) -> None:
    """Graph-worker process entry point (module level so ``spawn`` can import it)."""
    _worker_init(log_queue, log_level, threads_per_worker=1)
    graph_queue.run_worker_loop(Path(spool), Path(cache_dir), shard_index)


class _GraphWorkers:
    """Graph-worker processes that build a combination's graphs once it is complete.

    Started lazily -- on the first combination handed over -- so a run with nothing to graph
    never spawns one. See ``nvision/runner/graph_queue.py`` for the queue protocol.
    """

    def __init__(
        self,
        n_workers: int,
        cache_dir: Path,
        shard_index: str | None,
        log_level: int,
        handlers: list[logging.Handler],
    ) -> None:
        self.n_workers = n_workers
        self.cache_dir = cache_dir
        self.spool = graph_queue.spool_dir(cache_dir)
        self.shard_index = shard_index
        self.log_level = log_level
        self._handlers = handlers
        self._procs: list[Any] = []
        self._log_queue: Any = None
        self._listener: QueueListener | None = None
        graph_queue.prepare_spool(self.spool)

    def hand_over(self, slug: str) -> None:
        """A combination is complete and has queued graph inputs: mark it ready, start workers."""
        graph_queue.mark_ready(self.spool, slug)
        if not self._procs:
            ctx = multiprocessing.get_context("spawn")
            self._log_queue = ctx.Queue()
            self._listener = QueueListener(self._log_queue, *self._handlers)
            self._listener.start()
            for _ in range(self.n_workers):
                proc = ctx.Process(
                    target=_graph_worker_entry,
                    args=(
                        self._log_queue,
                        self.log_level,
                        str(self.spool),
                        str(self.cache_dir),
                        self.shard_index,
                    ),
                    daemon=True,
                )
                proc.start()
                self._procs.append(proc)
            log.info("Started %s graph worker(s).", self.n_workers)

    def finish(self, should_abort: Any) -> None:
        """No more combinations are coming: let the workers drain the queue, then stop."""
        graph_queue.mark_producers_done(self.spool)
        last_report = 0.0
        while any(p.is_alive() for p in self._procs):
            if should_abort():
                log.warning(
                    "Stopping before all graphs were built; run `nv graphs` to finish them (queue: %s).", self.spool
                )
                return
            now = time.monotonic()
            if now - last_report >= 10.0:
                combos, repeats = graph_queue.pending_counts(self.spool)
                log.info("Waiting for graph workers: %s combination(s), %s repeat(s) left.", combos, repeats)
                last_report = now
            time.sleep(0.5)

    def close(self) -> None:
        for proc in self._procs:
            if proc.is_alive():
                proc.terminate()
        for proc in self._procs:
            proc.join(timeout=5.0)
        self._procs = []
        if self._listener is not None:
            _stop_listener_with_timeout(self._listener, timeout=3.0)
            self._listener = None


def _finish_combo(
    task: LocatorTask,
    cache_bridge: CacheBridge | None,
    log: logging.Logger,
    graph_workers: _GraphWorkers | None,
) -> None:
    """All of a combination's sub-tasks are done: graph it, then archive it.

    With graph workers and queued graph inputs, the combination is handed to them -- they build
    all its graphs and archive it afterwards, so it is never archived before its graphs exist.
    Otherwise (no deferral, or nothing was queued: cache hits, skipped plots) archive right away.
    """
    if graph_workers is not None and graph_queue.has_state(graph_workers.spool, task.slug):
        graph_workers.hand_over(task.slug)
        return
    _maybe_archive_combo(task, cache_bridge, log)


def _harvest_partial_results_from_cache(
    tasks: list[LocatorTask],
    cache_bridge: CacheBridge | None,
    df_rows: list[dict],
    plot_manifest: list[dict[str, object]],
    log: logging.Logger,
) -> None:
    """Query cache database for completed repeats of tasks and append to results."""
    if not tasks:
        return

    # Track existing repeats to avoid duplicates
    existing_repeats = set()
    for row in df_rows:
        key = (
            row.get("generator"),
            row.get("noise"),
            row.get("strategy"),
            row.get("seed"),
            row.get("attempt"),
        )
        existing_repeats.add(key)

    # If cache_bridge is not provided, open a temporary one using the first task's cache_dir
    bridge = cache_bridge
    owns_bridge = False
    if bridge is None:
        cache_dir = tasks[0].cache_dir
        if cache_dir:
            try:
                bridge = CacheBridge(cache_dir, shard_suffix=tasks[0].shard_index)
                owns_bridge = True
            except Exception as exc:
                log.warning("Failed to open temporary CacheBridge for harvesting: %s", exc)
                return
        else:
            return

    from nvision.runner.executor import _TaskRunner

    try:
        for locator_task in tasks:
            try:
                runner = _TaskRunner(locator_task, cache_bridge=bridge)
                try:
                    partial_results, _ = runner._restore_cached_results(allow_gaps=True)
                    harvested_count = 0
                    for entries, main_result_row in partial_results:
                        key = (
                            main_result_row.get("generator"),
                            main_result_row.get("noise"),
                            main_result_row.get("strategy"),
                            main_result_row.get("seed"),
                            main_result_row.get("attempt"),
                        )
                        if key not in existing_repeats:
                            plot_manifest.extend(entries)
                            df_rows.append(main_result_row)
                            existing_repeats.add(key)
                            harvested_count += 1
                    if harvested_count > 0:
                        log.info(
                            "Harvested %s partial repeat(s) from cache for %s (offset %s)",
                            harvested_count,
                            locator_task.slug,
                            locator_task.repeat_offset,
                        )
                finally:
                    runner._saver_pool.shutdown(wait=False)
            except Exception as exc:
                log.warning("Failed to harvest partial results from cache for %s: %s", locator_task.slug, exc)
    finally:
        if owns_bridge and bridge is not None:
            bridge.close()


def _run_tasks_process_pool(
    tasks: list[object],
    *,
    runners: int,
    cache_bridge: CacheBridge | None,
    progress_queue: Any,
    log_queue: Any,
    log_level: int,
    log: logging.Logger,
    run_log_path: Path,
    monitor: ProgressMonitor | None = None,
    out_dir: Path | None = None,
    started_at: str | None = None,
    min_runners: int = 1,
    shm_name: str | None = None,
    shm_lock: Any | None = None,
    sweep_shm_name: str | None = None,
    sweep_shm_lock: Any | None = None,
    graph_workers: _GraphWorkers | None = None,
) -> tuple[list[dict[str, object]], list[dict], list[Exception], int, bool]:
    """Run tasks in a process pool and aggregate results in the parent process.

    Workers should have `log_queue=None` and `progress_queue=None` so they don't attempt
    to share Rich/UI queues.

    If a task fails with ``MemoryError`` it is retried with one fewer runner.
    The old pool is allowed to finish its remaining work before the new,
    smaller pool is started.
    """
    plot_manifest: list[dict[str, object]] = []
    df_rows: list[dict] = []
    errors: list[Exception] = []
    completed_count = 0
    total_count = len(tasks)
    pending_tasks = list(tasks)
    current_runners = runners
    interrupted = False

    def _update_status(status: str) -> None:
        if out_dir is not None:
            with contextlib.suppress(Exception):
                write_run_status(
                    out_dir,
                    status,
                    total_tasks=total_count,
                    completed_tasks=completed_count,
                    started_at=started_at,
                )

    # Split tasks with many repeats so idle workers can help.
    # Tasks with few repeats are kept intact for cache locality.
    pending_tasks = _split_oversized_tasks(pending_tasks, runners)
    total_repeats_after = sum(t.repeats for t in pending_tasks)
    if len(pending_tasks) > total_count:
        log.info(
            "Split %s tasks into %s sub-tasks (%s total repeats) across %s runner(s).",
            total_count,
            len(pending_tasks),
            total_repeats_after,
            runners,
        )
    total_count = len(pending_tasks)

    # Track per-combination sub-task completion so a combination can be moved to its
    # Parquet archive (see _maybe_archive_combo) the moment ALL of its sub-tasks are
    # confirmed done -- never from a single sub-task's own completion, which would race
    # against siblings still writing to the same combination. Built once from the full
    # post-split task list so it stays correct across MemoryError retry passes below
    # (retried sub-tasks keep their original task_id and re-enter this same tracking).
    archive_progress: dict[Any, dict[str, Any]] = {}
    for t in pending_tasks:
        entry = archive_progress.setdefault(t.task_id, {"expected": 0, "completed": 0, "failed": False})
        entry["expected"] += 1

    while pending_tasks and current_runners > 0:
        # Recomputed each pass: `current_runners` shrinks on retry, and the surviving
        # workers should pick up the freed cores as threads rather than leave them idle.
        n_workers, threads_per_worker = _thread_budget(current_runners, len(pending_tasks))
        log.info(
            "Core budget: %s worker(s) x %s thread(s) on %s logical CPU(s).",
            n_workers,
            threads_per_worker,
            os.cpu_count() or 1,
        )
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_worker_init,
            initargs=(
                log_queue,
                log_level,
                shm_name,
                shm_lock,
                sweep_shm_name,
                sweep_shm_lock,
                threads_per_worker,
            ),
        )
        future_to_task: dict[concurrent.futures.Future, object] = {}
        retry_tasks: list[object] = []
        shutdown_called = False

        try:
            future_to_task = {
                executor.submit(run_task, task, cache_bridge=cache_bridge): task for task in pending_tasks
            }
            pending_tasks = []

            # If no task completes for NVISION_STALL_DUMP_S seconds, dump this (parent) process's
            # thread stacks to logs/stall-pool-<pid>.txt; re-armed after every completion below.
            stall_watch.arm("pool", "first task completion")
            for future in concurrent.futures.as_completed(future_to_task):
                stall_watch.arm("pool", f"next task completion ({completed_count} done)")
                # Check if user requested exit via 'q' key
                if monitor is not None and monitor.exit_requested:
                    for pending_future in future_to_task:
                        if not pending_future.done():
                            pending_future.cancel()
                    if not shutdown_called:
                        executor.shutdown(wait=False, cancel_futures=True)
                        shutdown_called = True
                    # Only tasks still running (not yet completed, and not successfully
                    # cancelled before ever starting) could have new cache entries from
                    # this run — harvesting the rest is a guaranteed-empty or already-merged
                    # cache lookup, and with hundreds of tasks that scan is what makes Ctrl-C
                    # feel like it hangs.
                    still_running_tasks = [t for f, t in future_to_task.items() if not f.done()]
                    _harvest_partial_results_from_cache(still_running_tasks, cache_bridge, df_rows, plot_manifest, log)
                    return plot_manifest, df_rows, errors, completed_count, True

                locator_task = future_to_task[future]
                _sub_task_done = True
                _sub_task_failed = False
                try:
                    results_for_task = future.result()
                    # Progress is now handled by workers via the shared queue;
                    # we only need to aggregate result rows here.
                    for entries, main_result_row in results_for_task:
                        plot_manifest.extend(entries)
                        df_rows.append(main_result_row)
                except concurrent.futures.CancelledError:
                    # Expected during shutdown - don't log as error
                    _sub_task_failed = True
                except KeyboardInterrupt:
                    raise  # Let outer handler deal with Ctrl+C
                except MemoryError:
                    if current_runners > min_runners:
                        log.warning(
                            "MemoryError in task %s — will retry with fewer runners (%s -> %s)",
                            locator_task.slug,
                            current_runners,
                            max(min_runners, current_runners - 1),
                        )
                        retry_tasks.append(locator_task)
                        _sub_task_done = False
                    else:
                        log.error(
                            "MemoryError in task %s at minimum runner count (%s); failing permanently",
                            locator_task.slug,
                            current_runners,
                        )
                        errors.append(
                            MemoryError(
                                f"Task {locator_task.slug} failed with memory exhaustion at {current_runners} runner(s)"
                            )
                        )
                        _sub_task_failed = True
                except Exception as exc:
                    # Log clean error to console (via monitor), full traceback to file only
                    log.error(
                        "Task failed with error (combination=%s): %s",
                        locator_task.slug,
                        type(exc).__name__,
                    )
                    log.debug(
                        "Task failed with error (combination=%s)",
                        locator_task.slug,
                        exc_info=True,
                    )
                    errors.append(
                        RuntimeError(
                            f"{locator_task.slug}: {type(exc).__name__}: {exc} "
                            f"(traceback: {run_log_path.resolve().as_uri()})"
                        )
                    )
                    _sub_task_failed = True
                    if len(errors) > 5:
                        log.error("Too many errors (>5), terminating...")
                        for pending_future in future_to_task:
                            pending_future.cancel()
                        executor.shutdown(wait=False, cancel_futures=True)
                        shutdown_called = True
                        interrupted = True
                        break
                finally:
                    completed_count += 1
                    _update_status("running")

                if _sub_task_done:
                    entry = archive_progress.get(locator_task.task_id)
                    if entry is not None:
                        entry["completed"] += 1
                        if _sub_task_failed:
                            entry["failed"] = True
                        if entry["completed"] >= entry["expected"] and not entry["failed"] and not interrupted:
                            _finish_combo(locator_task, cache_bridge, log, graph_workers)

                if interrupted:
                    break

        except KeyboardInterrupt:
            log.warning("Cancelling pending tasks due to interruption...")
            # Cancel all pending futures first
            for pending_future in future_to_task:
                pending_future.cancel()
            # Shutdown without waiting - terminate processes immediately
            if not shutdown_called:
                executor.shutdown(wait=False, cancel_futures=True)
                shutdown_called = True
            # On Windows, forcibly kill child processes if needed
            try:
                import psutil

                parent = psutil.Process()
                for child in parent.children(recursive=True):
                    with contextlib.suppress(psutil.NoSuchProcess):
                        child.terminate()
                # Give processes a moment to terminate gracefully
                time.sleep(0.5)
                # Kill any remaining
                for child in parent.children(recursive=True):
                    with contextlib.suppress(psutil.NoSuchProcess):
                        child.kill()
            except ImportError:
                pass  # psutil not available

            # Ensure they are gone before we return and potentially kill the Manager
            if not shutdown_called:
                executor.shutdown(wait=True)
            else:
                # We already did a wait=False, but we need to be sure on Windows
                if sys.platform == "win32":
                    time.sleep(0.5)

            # See the exit_requested branch above: only harvest tasks that were actually
            # running (not done/cancelled) when we interrupted, to avoid a slow full-grid
            # cache scan on Ctrl-C.
            still_running_tasks = [t for f, t in future_to_task.items() if not f.done()]
            _harvest_partial_results_from_cache(still_running_tasks, cache_bridge, df_rows, plot_manifest, log)
            return plot_manifest, df_rows, errors, completed_count, True
        finally:
            stall_watch.disarm()
            # If we didn't terminate early, wait for workers to finish.
            try:
                if not shutdown_called:
                    executor.shutdown(wait=True)
                else:
                    # If we did wait=False earlier, we still want to give them a moment
                    # to exit before we return to the Manager shutdown in the parent.
                    if sys.platform == "win32":
                        time.sleep(0.2)
            except (KeyboardInterrupt, Exception):
                # User hit Ctrl+C again or some other error during shutdown - force terminate
                with contextlib.suppress(Exception):
                    executor.shutdown(wait=False, cancel_futures=True)

        if interrupted:
            break

        # If any tasks failed with MemoryError, reduce runners and retry them.
        if retry_tasks:
            current_runners = max(min_runners, current_runners - 1)
            pending_tasks = retry_tasks
            if pending_tasks and current_runners >= min_runners:
                log.info(
                    "Retrying %s task(s) with %s runner(s) after MemoryError",
                    len(pending_tasks),
                    current_runners,
                )

    # If we ran out of runners but still have pending tasks, record final errors.
    if pending_tasks:
        log.error(
            "Could not complete %s task(s) due to repeated MemoryErrors (runners exhausted)",
            len(pending_tasks),
        )
        for task in pending_tasks:
            slug = getattr(task, "slug", str(task))
            errors.append(MemoryError(f"Task {slug} failed repeatedly due to memory exhaustion"))
            completed_count += 1
            _update_status("running")

    return plot_manifest, df_rows, errors, completed_count, interrupted


def _stop_listener_with_timeout(listener: QueueListener, timeout: float = 3.0) -> None:
    """Call listener.stop() without blocking the main thread forever."""
    import threading

    t = threading.Thread(target=listener.stop, daemon=True)
    t.start()
    t.join(timeout=timeout)


def _prune_run_logs(logs_dir: Path, *, max_runs: int = 2) -> None:
    """Drop legacy single-file logs; keep at most ``max_runs - 1`` prior session files (this run adds one)."""
    for legacy in logs_dir.glob("nvision-run.log*"):
        try:
            legacy.unlink(missing_ok=True)
        except OSError:
            # On Windows another process may temporarily hold the file.
            continue
    session_logs = sorted(
        logs_dir.glob("nvision-run-*.log"),
        key=lambda p: p.stat().st_mtime,
    )
    while len(session_logs) >= max_runs:
        old = session_logs.pop(0)
        try:
            old.unlink(missing_ok=True)
        except OSError:
            # Best-effort cleanup; keep running if a stale log is locked.
            continue


def _rich_handler(console: Console, suppress: list[object]) -> RichHandler:
    return RichHandler(
        console=console,
        rich_tracebacks=True,
        show_time=True,
        log_time_format="%Y-%m-%d %H:%M:%S",
        tracebacks_show_locals=False,
        tracebacks_suppress=tuple(suppress),
    )


_MEMORY_ERROR_LOG_RE = re.compile(r"MemoryError after \d+/\d+ repeats for (\S+)\s*[—–-]")


def _parse_memory_error_combos_from_log(log_path: Path) -> list[tuple[str, str, str]]:
    found: set[tuple[str, str, str]] = set()
    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _MEMORY_ERROR_LOG_RE.search(line)
            if m:
                parts = m.group(1).split("/", 2)
                if len(parts) == 3:
                    found.add((parts[0], parts[1], parts[2]))
    return sorted(found)


def _int_env(name: str) -> int | None:
    """Parse an integer env var, returning None if unset or unparseable."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _apply_retry_failed_filter(
    combination_names: list[tuple[str, str, str]] | None,
    logs_root: Path | None,
    console: Console,
) -> list[tuple[str, str, str]]:
    """Return the subset of *combination_names* that failed with MemoryError in the latest log.

    If *combination_names* is None (no group/filter restricting scope), returns all
    MemoryError failures found in the log.  Prints the detected log path and failed
    combinations to *console*.
    """
    from nvision.tools.paths import LOGS_ROOT as _DEFAULT_LOGS_ROOT

    effective_logs_root = logs_root if logs_root is not None else _DEFAULT_LOGS_ROOT
    candidates = sorted(effective_logs_root.glob("nvision-run-*.log"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        console.print("[yellow]--retry-failed: no run logs found.[/yellow]")
        return []

    log_path = candidates[-1]
    console.print(f"[dim]--retry-failed: scanning {log_path.name}[/dim]")
    failed = _parse_memory_error_combos_from_log(log_path)

    if not failed:
        return []

    if combination_names is not None:
        allowed = set(combination_names)
        failed = [c for c in failed if c in allowed]

    if failed:
        console.print(f"[bold]--retry-failed: {len(failed)} combination(s) to retry:[/bold]")
        for gen, noise, strat in failed:
            console.print(f"  {gen}/{noise}/{strat}")

    return failed


def _find_latest_session_log(logs_root: Path | None) -> Path | None:
    """Find the most recent run log that recorded actual task executions."""
    from nvision.tools.paths import LOGS_ROOT as _DEFAULT_LOGS_ROOT

    effective_logs_root = logs_root if logs_root is not None else _DEFAULT_LOGS_ROOT
    candidates = sorted(effective_logs_root.glob("nvision-run-*.log"), key=lambda p: p.stat().st_mtime)
    for cand in reversed(candidates):
        try:
            with cand.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if "Running task:" in line:
                        return cand
        except Exception:
            continue
    return candidates[-1] if candidates else None


def _combos_written_since(bridge: CacheBridge, since: str) -> set[tuple[str, str, str]]:
    """Combinations with cached results written at or after ``since`` (local time, ISO format).

    The cache stamps ``updated_at`` in UTC (``%Y-%m-%d %H:%M:%S``), so ``since`` is converted to UTC.
    """
    try:
        local = datetime.fromisoformat(since)
    except ValueError as exc:
        raise typer.BadParameter(f"--resume-since must be an ISO date/time like '2026-10-20 20:00': {exc}") from exc
    since_utc = local.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
    return {
        (c["generator"], c["noise"], c["strategy"])
        for c in bridge.list_combinations_with_updated_at()
        if c.get("updated_at", "") >= since_utc
    }


@app.command()
def run(  # noqa: C901
    run_group: Annotated[
        str | None,
        typer.Option(
            "--run-group",
            rich_help_panel="Select what to run",
            help="Run group name to use for preset combinations (overrides the other filters; --filter-signal, "
            "--filter-strategy, --snr and --signal-occupancy still narrow it). Without any selection the default "
            "group runs.",
        ),
    ] = None,
    filter_strategy: Annotated[
        str | None,
        typer.Option(
            "--filter-strategy",
            rich_help_panel="Select what to run",
            help="Filter by locator strategy (or substring match).",
        ),
    ] = None,
    filter_signal: Annotated[
        str | None,
        typer.Option(
            "--filter-signal",
            rich_help_panel="Select what to run",
            help="Filter by signal type/variant substring in generator name (e.g., 'voigt', 'lorentzian').",
        ),
    ] = None,
    snr: Annotated[
        list[float] | None,
        typer.Option(
            "--snr",
            rich_help_panel="Select what to run",
            help="Only the noise levels of this SNR (C / noise sigma, C = contrast_total / 2) in the run group. "
            "Repeat for "
            "several, e.g. --snr 10 --snr 20.",
        ),
    ] = None,
    signal_occupancy: Annotated[
        list[float] | None,
        typer.Option(
            "--signal-occupancy",
            rich_help_panel="Select what to run",
            help="Only the signals whose dip group covers this share of the drive-frequency window, in the run "
            "group. Repeat for several, e.g. --signal-occupancy 0.2 --signal-occupancy 0.1.",
        ),
    ] = None,
    filter_generator: Annotated[
        GeneratorName | None,
        typer.Option(
            "--filter-generator",
            rich_help_panel="Select what to run",
            help="Restrict to one registered generator name (see GeneratorName).",
        ),
    ] = None,
    filter_noise: Annotated[
        NoiseName | None,
        typer.Option(
            "--filter-noise",
            rich_help_panel="Select what to run",
            help="Restrict to one registered noise name (see NoiseName).",
        ),
    ] = None,
    filter_category: Annotated[
        str | None,
        typer.Option(
            "--filter-category",
            rich_help_panel="Select what to run",
            help="Filter by generator category (NVCenter, TwoPeak).",
        ),
    ] = None,
    all_experiments: Annotated[
        bool,
        typer.Option(
            "--all", rich_help_panel="Select what to run", help="Run all experiments (disables default filtering)"
        ),
    ] = cli_defaults.DEFAULT_RUN_ALL,
    single_run: Annotated[
        bool,
        typer.Option(
            "--single-run",
            rich_help_panel="Select what to run",
            help="Run a single combination of generator, noise, and strategy (overrides other filters)",
        ),
    ] = False,
    combination_slugs: Annotated[
        list[str] | None,
        typer.Option(
            "--combination",
            rich_help_panel="Select what to run",
            hidden=True,
            help="Explicit combination slug 'generator/noise/strategy'. Repeat for multiple.",
        ),
    ] = None,
    repeats: cli_options.RepeatsOption = cli_defaults.DEFAULT_REPEATS,
    loc_timeout_s: cli_options.LocTimeoutOption = cli_defaults.DEFAULT_LOC_TIMEOUT_S,
    resume: cli_options.ResumeOption = False,
    resume_since: cli_options.ResumeSinceOption = None,
    resume_run: cli_options.ResumeRunOption = None,
    retry_failed: Annotated[
        bool,
        typer.Option(
            "--retry-failed",
            rich_help_panel="Resume",
            help=(
                "Only run combinations that failed with MemoryError in the most recent run log. "
                "When combined with --run-group or a group shorthand, restricts to failures "
                "within that group."
            ),
        ),
    ] = False,
    no_cache: cli_options.NoCacheOption = False,
    purge: cli_options.PurgeOption = False,
    dry_run: cli_options.DryRunOption = False,
    ignore_cache_strategy: Annotated[
        str | None,
        typer.Option(
            "--ignore-cache-strategy",
            rich_help_panel="Cache",
            help="Ignore cache for a specific strategy (e.g., 'NVCenter-SimpleSequential')",
        ),
    ] = None,
    require_cache: Annotated[
        bool,
        typer.Option("--require-cache", rich_help_panel="Cache", help="Skip simulation if cache is missing"),
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", rich_help_panel="Machine and output", help="Output directory")
    ] = Path(cli_defaults.DEFAULT_OUT) if cli_defaults.DEFAULT_OUT else None,
    logs_root: Annotated[
        Path | None,
        typer.Option(
            "--logs-root", rich_help_panel="Machine and output", help="Custom logs directory (default: logs/ under out)"
        ),
    ] = Path(cli_defaults.DEFAULT_LOGS_ROOT) if cli_defaults.DEFAULT_LOGS_ROOT else None,
    runners: cli_options.RunnersOption = cli_defaults.DEFAULT_RUNNERS,
    open_browser: cli_options.OpenBrowserOption = cli_defaults.DEFAULT_OPEN_BROWSER,
    no_progress: cli_options.NoProgressOption = False,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            rich_help_panel="Machine and output",
            help="Set the logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
            case_sensitive=False,
        ),
    ] = cli_defaults.DEFAULT_LOG_LEVEL,
    shard_index: cli_options.ShardIndexOption = None,
    shard_count: cli_options.ShardCountOption = None,
    max_noise_std: Annotated[
        float | None,
        typer.Option(
            "--max-noise-std",
            rich_help_panel="Custom grid (without a run group)",
            help="Custom maximum Gaussian noise standard deviation level",
        ),
    ] = None,
    noise_steps: Annotated[
        int | None,
        typer.Option(
            "--noise-steps",
            rich_help_panel="Custom grid (without a run group)",
            help="Number of standard deviation steps to split the Gaussian range into",
        ),
    ] = None,
    width: Annotated[
        float | None,
        typer.Option(
            "--width",
            rich_help_panel="Custom grid (without a run group)",
            help="Fix the NV signal hwhm (HWHM, Hz) instead of randomizing it per repeat.",
        ),
    ] = None,
    contrast: Annotated[
        float | None,
        typer.Option(
            "--contrast",
            rich_help_panel="Custom grid (without a run group)",
            help="Fix the NV signal contrast (contrast_total) instead of randomizing it per repeat.",
        ),
    ] = None,
    sweep_param: Annotated[
        str | None,
        typer.Option(
            "--sweep-param",
            rich_help_panel="Custom grid (without a run group)",
            help="Sweep this parameter across the generator axis: 'width', 'contrast', or 'noise' (default).",
        ),
    ] = None,
    sweep_min: Annotated[
        float | None,
        typer.Option(
            "--sweep-min",
            rich_help_panel="Custom grid (without a run group)",
            help="Lower bound for --sweep-param (ignored for 'noise').",
        ),
    ] = None,
    sweep_max: Annotated[
        float | None,
        typer.Option(
            "--sweep-max",
            rich_help_panel="Custom grid (without a run group)",
            help="Upper bound for --sweep-param (ignored for 'noise').",
        ),
    ] = None,
    sweep_steps: Annotated[
        int | None,
        typer.Option(
            "--sweep-steps",
            rich_help_panel="Custom grid (without a run group)",
            help="Number of steps for --sweep-param (ignored for 'noise').",
        ),
    ] = None,
) -> int:
    """Run simulations: a run group or the filtered scenario grid, cached as they finish.

    Pick what to run with --run-group (see `nv groups list`) and narrow it with the filters.
    Every finished repeat is cached, so an interrupted run resumes with --resume.
    `nv status` shows where a run stands; `nv serve` shows its results while it runs.
    """
    console = Console()

    defaulted_category = False
    defaulted_strategy = False
    defaulted_generator = False
    defaulted_noise = False
    combination_names: list[tuple[str, str, str]] | None = None
    extra_generators: dict[str, object] | None = None

    # Apply noise-grid CLI overrides early (before any resolution that might read them).
    # Note: --run-group's noise axis is driven by its own config (NVISION_SBED_SNR_VALUES for voigt-grid,
    # NVISION_SBED_NOISE_* for drive-control; see sim.run_groups), not these generic globals — these only
    # affect the plain (non-grouped) `nvision run` path below.
    import nvision.sim.defaults as sim_defaults

    if max_noise_std is not None:
        sim_defaults.NVISION_NOISE_MAX_GAUSS = max_noise_std
        console.print(f"[dim]Overriding max Gaussian noise standard deviation to {max_noise_std}[/dim]")
    if noise_steps is not None:
        sim_defaults.NVISION_NOISE_GAUSS_STEPS = noise_steps
        console.print(f"[dim]Overriding Gaussian noise steps to {noise_steps}[/dim]")

    if combination_slugs:
        parsed = [tuple(s.split("/", 2)) for s in combination_slugs if len(s.split("/", 2)) == 3]
        combination_names = parsed or None  # type: ignore[assignment]

    # Add support for "single-run" mode
    if single_run:
        combination_names = [(filter_generator, filter_noise, filter_strategy)]
        log.info("Running in single-run mode with combination: %s", combination_names)

    # The plain path (random hwhm / contrast per repeat, a Gauss-sigma noise grid) only runs when asked for with
    # its own flags; otherwise the default group's SNR x window signals run, narrowed by the --snr/--signal-occupancy
    # flags and the filters below.
    plain_path_selected = bool(
        all_experiments
        or single_run
        or combination_slugs
        or filter_category is not None
        or filter_generator is not None
        or filter_noise is not None
        or max_noise_std is not None
        or noise_steps is not None
        or width is not None
        or contrast is not None
        or sweep_param is not None
    )
    if purge and (resume or resume_since is not None or resume_run is not None):
        # --purge deletes the cached repeats of every selected combination before the tasks start, so combined
        # with --resume it erases exactly what --resume promised to reuse ("0 loaded from cache").
        raise typer.BadParameter(
            "--purge cannot be combined with --resume/--resume-since/--resume-run: the purge deletes the "
            "cached repeats that resuming would reuse. Drop --purge to resume."
        )
    if (snr or signal_occupancy) and plain_path_selected and run_group is None:
        raise typer.BadParameter("--snr/--signal-occupancy select points of a run group; drop the plain-path flags.")
    if run_group is None and not plain_path_selected:
        run_group = sim_run_groups.default_run_group().name
        console.print(f"[dim]No selection given: running the default group {run_group!r} (see `nv groups list`).[/dim]")

    # Ensure the new locator is included in run_group logic
    if run_group is not None:
        sim_run_groups.clear_run_group_cache()  # defensive: pick up any env changes since last resolve
        group = sim_run_groups.get_run_group(run_group)
        combination_names = group.combinations()
        # --filter-signal / --filter-strategy narrow a group the same way they narrow the plain grid:
        # a substring of the generator name, and comma-separated strategy patterns (regex or substring).
        if filter_signal is not None:
            combination_names = [c for c in combination_names if filter_signal in c[0]]
        if filter_strategy is not None:
            from nvision.sim.combinations import _strategy_matches

            patterns = [p.strip() for p in filter_strategy.split(",")]
            combination_names = [c for c in combination_names if any(_strategy_matches(p, c[2]) for p in patterns)]
        if snr or signal_occupancy:
            combination_names = sim_run_groups.select_snr_window(
                combination_names, group.extra_generators or {}, snr=snr, signal_occupancy=signal_occupancy
            )
        if not combination_names:
            raise typer.BadParameter(
                f"--filter-signal/--filter-strategy/--snr/--signal-occupancy leave nothing in group {run_group!r}."
            )
        extra_generators = group.extra_generators
        log.info(
            "Running group: %s (%s combinations: %s generators, %s noises, %s strategies)",
            run_group,
            len(combination_names),
            len(group.generator_names),
            len(group.noise_names),
            len(group.strategy_names),
        )
    elif not all_experiments:
        # Backward-compatible default: NVCenter category (old default_run_case behaviour)
        if filter_category is None:
            filter_category = "NVCenter"
            defaulted_category = True
        # Old default_run_case did not set a default strategy or generator,
        # so we leave them open (all strategies / all generators in the category).

    if retry_failed:
        combination_names = _apply_retry_failed_filter(combination_names, logs_root, console)
        if not combination_names:
            console.print("[yellow]--retry-failed: no MemoryError failures found — nothing to retry.[/yellow]")
            return 0

    # Cross-pod sharding: slice the fully-resolved combination list so each shard
    # runs a disjoint subset. Applied last so it composes with --run-group,
    # --combination, --single-run, filters, and --retry-failed above.
    effective_shard_index = shard_index if shard_index is not None else _int_env("CLOUD_RUN_TASK_INDEX")
    effective_shard_count = shard_count if shard_count is not None else _int_env("CLOUD_RUN_TASK_COUNT")
    shard_index_str: str | None = None
    if effective_shard_count and effective_shard_count > 1:
        if combination_names is None:
            console.print(
                "[bold red]Error:[/bold red] sharding requires --run-group, --combination, or "
                "--single-run (an explicit combination list) — plain filter-based runs can't be "
                "sliced deterministically."
            )
            raise typer.Exit(1)
        if effective_shard_index is None:
            console.print(
                "[bold red]Error:[/bold red] --shard-count given without --shard-index "
                "(and CLOUD_RUN_TASK_INDEX not set)."
            )
            raise typer.Exit(1)
        combination_names = combination_names[effective_shard_index::effective_shard_count]
        shard_index_str = str(effective_shard_index)
        log.info(
            "Shard %s/%s: %s combination(s) after slicing",
            effective_shard_index,
            effective_shard_count,
            len(combination_names),
        )

    log_level_value = getattr(logging, log_level.upper(), logging.INFO)
    suppress_list: list[object] = [typer]
    try:
        import numba

        suppress_list.append(numba)
    except ImportError:
        pass

    progress_queue: Any
    log_queue: Any
    manager: multiprocessing.Manager | None = None

    if runners > 1:
        manager = multiprocessing.Manager()
        progress_queue = manager.Queue()
        log_queue = manager.Queue(-1)
    else:
        progress_queue = queue.Queue()
        log_queue = queue.Queue(-1)

    log_display_queue: queue.Queue = queue.Queue()
    error_display_queue: queue.Queue = queue.Queue()
    monitor = ProgressMonitor(
        console,
        progress_queue,
        log_incoming=log_display_queue if not no_progress else None,
        error_incoming=error_display_queue if not no_progress else None,
        live_mode=not no_progress,
    )

    if no_progress:
        _console_handler = _rich_handler(console, suppress_list)
        _console_handler.setLevel(log_level_value)
        stream_handlers: list[logging.Handler] = [_console_handler]
    else:
        _monitor_log_handler = MonitorLogHandler(
            log_display_queue,
            formatter=logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"),
        )
        _monitor_log_handler.setLevel(log_level_value)
        stream_handlers = [
            _monitor_log_handler,
            MonitorErrorHandler(
                error_display_queue,
                formatter=logging.Formatter(
                    "%(asctime)s %(levelname)s %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                ),
            ),
        ]

    if out is None:
        out = ARTIFACTS_ROOT
    ensure_out_dir(out)

    # Use custom logs root if provided, otherwise default to LOGS_ROOT
    effective_logs_root = logs_root if logs_root is not None else LOGS_ROOT
    ensure_out_dir(effective_logs_root)

    _prune_run_logs(effective_logs_root, max_runs=2)
    run_log_path = (
        effective_logs_root
        / f"nvision-run-{datetime.now(tz=ZoneInfo('Asia/Jerusalem')).strftime('%Y-%m-%d_%H-%M-%S')}.log"
    )
    file_handler = logging.FileHandler(run_log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)  # Always capture full tracebacks in file
    _combo_filter = CombinationLogFilter()
    file_handler.addFilter(_combo_filter)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(combo_prefix)s%(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    stream_handlers.append(file_handler)

    listener = QueueListener(log_queue, *stream_handlers)
    listener.start()
    try:
        _queue_handler = QueueHandler(log_queue)
        _queue_handler.addFilter(_combo_filter)
        logging.basicConfig(
            level=logging.DEBUG,  # Allow all messages through; handlers filter by level
            format="%(message)s",
            datefmt="[%X]",
            handlers=[_queue_handler],
            force=True,
        )
        # Silence verbose third-party loggers when root is at DEBUG
        for noisy_logger in ["numba", "llvmlite", "matplotlib"]:
            logging.getLogger(noisy_logger).setLevel(logging.INFO)

        logging.getLogger("nvision").setLevel(logging.DEBUG)  # File handler always gets debug
        log.info("Session log: %s (up to two run logs kept under logs/)", run_log_path.resolve())

        filter_category_str = filter_category if filter_category is not None else None
        filter_strategy_str = filter_strategy if filter_strategy is not None else None
        filter_generator_str = (
            getattr(filter_generator, "value", filter_generator) if filter_generator is not None else None
        )
        filter_noise_str = getattr(filter_noise, "value", filter_noise) if filter_noise is not None else None
        if not all_experiments and filter_noise_str is None:
            filter_noise_str = "Gauss,NoNoise"
            defaulted_noise = True
        filter_signal_str = filter_signal if filter_signal is not None else None

        if defaulted_category:
            log.info(
                "Defaulting to category %r. Use --all to run everything.",
                filter_category,
            )
        if defaulted_strategy:
            log.info(
                "Defaulting to strategy %r for %s. Use --all or --filter-strategy to change.",
                filter_strategy,
                filter_category,
            )
        if defaulted_generator and filter_generator:
            log.info(
                "Defaulting to generator %r (matches Bayesian UI scope). Use --all or --filter-generator to change.",
                filter_generator,
            )
        if defaulted_noise:
            log.info(
                "Defaulting to noises %r. Use --all or --filter-noise to change.",
                filter_noise_str,
            )

        out_dir: Path = out
        tree = prepare_artifact_tree(out_dir, clear_cache=False)
        _maybe_autostart_server(out_dir, open_browser)

        ran_in_resume_session: set[tuple[str, str, str]] | None = None
        chain_bridge = CacheBridge(tree.cache_dir, shard_suffix=shard_index_str)
        chain_store = chain_bridge.nv_center
        runs = run_history.load_runs(chain_store)
        history_changed = run_history.finalize_runs(runs, effective_logs_root)
        resumed_from: str | None = None
        if resume or resume_since is not None or resume_run is not None:
            inherited: set[tuple[str, str, str]] = set()
            try:
                base = run_history.find_run(runs, resume_run or "latest") if (runs or resume_run) else None
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from exc
            if base is not None:
                resumed_from = base["id"]
                inherited |= {tuple(c) for c in base["chain"]}
            elif resume_since is None:
                # Legacy fallback: no recorded runs yet, use the latest session log.
                session_log = _find_latest_session_log(logs_root)
                if session_log is not None:
                    inherited |= _parse_started_combos_from_log(session_log)
            if resume_since is not None:
                inherited |= _combos_written_since(chain_bridge, resume_since)
            if inherited:
                ran_in_resume_session = inherited
                console.print(
                    f"[bold cyan]--resume: reusing results of {len(inherited)} combination(s)"
                    f"{f' (continuing run {resumed_from})' if resumed_from else ''}.[/bold cyan]"
                )
            else:
                console.print("[yellow]--resume: nothing recorded to resume from.[/yellow]")
        if not dry_run:
            run_history.record_run(
                runs,
                run_id=run_log_path.stem.removeprefix("nvision-run-"),
                group=run_group,
                repeats=repeats,
                log_name=run_log_path.name,
                resumed_from=resumed_from,
                inherited=ran_in_resume_session or set(),
            )
            history_changed = True
        if history_changed:
            run_history.save_runs(chain_store, runs)
        chain_store.close()

        # Apply remaining signal-parameter CLI overrides (noise-grid overrides were
        # already applied above, before --run-group resolution).
        if width is not None:
            sim_defaults.NVISION_SIGNAL_HWHM = width
            log.info("Fixing NV signal hwhm to %s Hz", width)
        if contrast is not None:
            sim_defaults.NVISION_SIGNAL_CONTRAST = contrast
            log.info("Fixing NV signal contrast to %s", contrast)
        if sweep_param is not None and sweep_param != "noise":
            if sweep_param not in ("width", "contrast"):
                console.print("[bold red]Error:[/bold red] --sweep-param must be 'width', 'contrast', or 'noise'")
                raise typer.Exit(1)
            sim_defaults.NVISION_SIGNAL_SWEEP_PARAM = sweep_param
            if sweep_min is not None:
                sim_defaults.NVISION_SIGNAL_SWEEP_MIN = sweep_min
            if sweep_max is not None:
                sim_defaults.NVISION_SIGNAL_SWEEP_MAX = sweep_max
            if sweep_steps is not None:
                sim_defaults.NVISION_SIGNAL_SWEEP_STEPS = sweep_steps
            log.info(
                "Sweeping signal parameter %r over [%s, %s] in %s steps",
                sweep_param,
                sim_defaults.NVISION_SIGNAL_SWEEP_MIN,
                sim_defaults.NVISION_SIGNAL_SWEEP_MAX,
                sim_defaults.NVISION_SIGNAL_SWEEP_STEPS,
            )

        log.debug("Starting simulations...")

        worker_log_queue = log_queue
        worker_progress_queue = progress_queue

        # Deferred graph generation: runners save results right away and leave each repeat's plot
        # inputs for graph-worker processes (started lazily, see _GraphWorkers). Sized off this
        # invocation's own runner count (not a flat default) so a single graph worker doesn't
        # fall permanently behind several runners producing finished repeats -- see
        # graph_workers_for's docstring.
        n_graph_workers = cli_defaults.graph_workers_for(runners)
        defer_graphs = n_graph_workers > 0 and not dry_run
        graph_workers: _GraphWorkers | None = (
            _GraphWorkers(
                n_graph_workers,
                tree.cache_dir,
                shard_index_str,
                log_level_value,
                stream_handlers,
            )
            if defer_graphs
            else None
        )

        tasks, _ = build_task_list(
            TaskListBuildConfig(
                repeats=repeats,
                seed=NVISION_RNG_SEED,
                out_dir=out_dir,
                scans_dir=tree.scans_dir,
                bayes_dir=tree.bayes_dir,
                cache_dir=tree.cache_dir,
                log_queue=worker_log_queue,
                progress_queue=worker_progress_queue,
                log_level_value=log_level_value,
                loc_max_steps=cli_defaults.DEFAULT_LOC_MAX_STEPS,
                sweep_max_steps=None,
                loc_timeout_s=loc_timeout_s,
                no_cache=no_cache,
                ran_in_resume_session=ran_in_resume_session,
                dry_run=dry_run,
                ignore_cache_strategy=ignore_cache_strategy,
                require_cache=require_cache,
                filter_category=filter_category_str,
                filter_strategy=filter_strategy_str,
                filter_generator=filter_generator_str,
                filter_noise=filter_noise_str,
                filter_signal=filter_signal_str,
                combination_names=combination_names,
                extra_generators=extra_generators,
                shard_index=shard_index_str,
                defer_graphs=defer_graphs,
            ),
            monitor=monitor,
        )

        if purge and dry_run:
            log.info("--purge requested but skipped: --dry-run doesn't make destructive changes.")
        elif purge and run_group is not None:
            # Strategy-scoped purge for named groups: an exact (generator, noise, strategy)
            # purge can never catch cache entries left over from an old generator-naming
            # scheme the group no longer produces (see purge_cache_and_artifacts_for_strategies).
            from nvision.tools.artifacts import purge_cache_and_artifacts_for_strategies

            purge_strategies = set(group.strategy_names)
            log.info(
                "Purging existing cache entries for group %r by strategy (%s) before starting...",
                run_group,
                ", ".join(sorted(purge_strategies)),
            )
            purged_count = purge_cache_and_artifacts_for_strategies(out_dir, purge_strategies, log)
            log.info("Purged %s existing cache entr%s.", purged_count, "y" if purged_count == 1 else "ies")
        elif purge:
            from nvision.tools.artifacts import purge_cache_and_artifacts_for_combinations

            purge_combos = {(t.generator_name, t.noise_name, t.strategy_name) for t in tasks}
            log.info("Purging existing cache entries for %s combination(s) before starting...", len(purge_combos))
            purged_count = purge_cache_and_artifacts_for_combinations(out_dir, purge_combos, log)
            log.info("Purged %s existing cache entr%s.", purged_count, "y" if purged_count == 1 else "ies")

        plot_manifest: list[dict[str, object]] = []
        df_rows: list[dict] = []
        errors: list[Exception] = []
        interrupted = False
        started_at = datetime.now(tz=ZoneInfo("Asia/Jerusalem")).isoformat()
        total_tasks = len(tasks)
        completed_tasks = 0

        def _update_run_status(status: str) -> None:
            with contextlib.suppress(Exception):
                write_run_status(
                    out_dir,
                    status,
                    total_tasks=total_tasks,
                    completed_tasks=completed_tasks,
                    started_at=started_at,
                )

        # Write initial scheduled status so the UI knows a run is queued
        _update_run_status("scheduled")

        # One bridge for the whole run avoids opening/closing SQLite per task (200+ tasks on `cases run all`).
        # For process-based parallelism we intentionally do not construct it in the parent.
        cache_bridge: CacheBridge | None = None
        if not no_cache and runners == 1:
            cache_bridge = CacheBridge(tree.cache_dir, shard_suffix=shard_index_str)

        shm: shared_memory.SharedMemory | None = None
        shm_lock: Any | None = None
        sweep_shm: shared_memory.SharedMemory | None = None
        sweep_shm_lock: Any | None = None

        if runners > 1:
            shm_size = 20 * 1024 * 1024  # 20 MiB
            shm = shared_memory.SharedMemory(create=True, size=shm_size)
            from nvision.runner.signal_cache import HEADER_SIZE as SIGNAL_HEADER_SIZE

            shm.buf[:12] = struct.pack("<III", 0, SIGNAL_HEADER_SIZE, 0)

            sweep_shm_size = 50 * 1024 * 1024  # 50 MiB
            sweep_shm = shared_memory.SharedMemory(create=True, size=sweep_shm_size)
            from nvision.runner.sweep_cache import HEADER_SIZE as SWEEP_HEADER_SIZE

            sweep_shm.buf[:12] = struct.pack("<III", 0, SWEEP_HEADER_SIZE, 0)

            if manager is not None:
                shm_lock = manager.Lock()
                sweep_shm_lock = manager.Lock()

        log.info(f"Found {len(tasks)} tasks")
        already_harvested = False
        try:
            with monitor:
                # Tasks are now actually executing
                _update_run_status("running")
                if runners > 1:
                    log.info("Parallel execution enabled with %s runner(s).", runners)
                    plot_manifest, df_rows, errors, completed_tasks, _pool_interrupted = _run_tasks_process_pool(
                        tasks,
                        runners=runners,
                        cache_bridge=cache_bridge,
                        progress_queue=progress_queue,
                        log_queue=log_queue,
                        log_level=log_level_value,
                        log=log,
                        run_log_path=run_log_path,
                        monitor=monitor,
                        out_dir=out_dir,
                        started_at=started_at,
                        min_runners=cli_defaults.MIN_RUNNERS,
                        shm_name=shm.name if shm else None,
                        shm_lock=shm_lock,
                        sweep_shm_name=sweep_shm.name if sweep_shm else None,
                        sweep_shm_lock=sweep_shm_lock,
                        graph_workers=graph_workers,
                    )
                    if _pool_interrupted:
                        # _run_tasks_process_pool already harvested partial results
                        # internally before returning; doing it again here over the
                        # full, unfiltered task list would be pure duplicate work.
                        already_harvested = True
                        raise KeyboardInterrupt("User requested exit")
                else:
                    for locator_task in tasks:
                        # Check if user requested exit via 'q' key
                        if monitor.exit_requested:
                            raise KeyboardInterrupt("User requested exit")
                        try:
                            results_for_task = run_task(locator_task, cache_bridge=cache_bridge)
                            for entries, main_result_row in results_for_task:
                                plot_manifest.extend(entries)
                                df_rows.append(main_result_row)
                            # Single-runner mode never splits tasks (_split_oversized_tasks
                            # is only called in the multi-runner pool path below), so each
                            # task here already represents a whole combination -- safe to
                            # archive-check right after its own success.
                            _finish_combo(locator_task, cache_bridge, log, graph_workers)
                        except Exception as exc:
                            # Log clean error to console (via monitor), full traceback to file only
                            log.error(
                                "Task failed with error (combination=%s): %s",
                                locator_task.slug,
                                type(exc).__name__,
                            )
                            log.debug("Task failed with error (combination=%s)", locator_task.slug, exc_info=True)
                            errors.append(
                                RuntimeError(
                                    f"{locator_task.slug}: {type(exc).__name__}: {exc} "
                                    f"(traceback: {run_log_path.resolve().as_uri()})"
                                )
                            )
                            if len(errors) > 5:
                                log.error("Too many errors (>5), terminating...")
                                break
                        finally:
                            completed_tasks += 1
                            _update_run_status("running")
                if graph_workers is not None:
                    # All results are saved; let the graph workers finish their queue (the runners'
                    # cores are free now) before the run reports completion.
                    graph_workers.finish(lambda: monitor.exit_requested)
        except KeyboardInterrupt:
            interrupted = True
            if graph_workers is not None:
                log.warning("Graph workers stopped; run `nv graphs` to build the graphs still queued.")
            # Stop monitor immediately to clean up UI
            monitor.stop()
            console.print("\n[yellow]Interrupted by user. Saving partial results and generating UI...[/yellow]")
            log.warning("Run interrupted by user (Ctrl-C). Saving partial results...")
            if not already_harvested:
                _harvest_partial_results_from_cache(tasks, cache_bridge, df_rows, plot_manifest, log)
        finally:
            if graph_workers is not None:
                graph_workers.close()
            if cache_bridge is not None:
                cache_bridge.close()
            if shm:
                shm.close()
                shm.unlink()
            if sweep_shm:
                sweep_shm.close()
                sweep_shm.unlink()

        if errors and not interrupted:
            # The tasks that did succeed still get their results written below; the exit code is 1.
            console.print("\n[bold red]Errors occurred during execution:[/bold red]")
            for i, err in enumerate(errors, 1):
                console.print(f"{i}. {err}")
    finally:
        # Drain the log queue before stopping the listener to avoid losing messages
        try:
            while not log_queue.empty():
                try:
                    log_queue.get_nowait()
                except queue.Empty:
                    break
        except Exception:
            pass
        _stop_listener_with_timeout(listener, timeout=3.0)
        if manager is not None:
            manager.shutdown()

    # Failed tasks do not stop the successful ones from being written (and shown); they set the status and exit code.
    failed = bool(errors)
    exit_code = 1 if failed else 0

    logging.basicConfig(
        level=log_level_value,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[_rich_handler(console, suppress_list), file_handler],
        force=True,
    )
    logging.getLogger("nvision").setLevel(log_level_value)

    # Generate UI even with partial results after interruption
    final_status = "error" if failed else "partial" if interrupted else "complete"
    if not df_rows:
        _update_run_status(final_status)
        if interrupted:
            console.print("[yellow]No results collected before interruption.[/yellow]")
        else:
            console.print("[yellow]No results to display.[/yellow]")
        if failed:
            raise typer.Exit(code=1)
        return 0

    _update_run_status(final_status)
    if interrupted:
        console.print(f"[cyan]Processing {len(df_rows)} partial result(s)...[/cyan]")

    if dry_run:
        log.info("Dry-run complete. Bypassed saving results to cache database and writing permanent artifacts to disk.")
        if failed:
            raise typer.Exit(code=1)
        return 0

    df_loc = pl.from_dicts(df_rows, infer_schema_length=None)
    df_loc = merge_locator_results_with_existing(df_loc, out_dir, log)
    out_path = write_locator_results(df_loc, out_dir)
    log.info(f"Wrote locator results to: {out_path}")

    # No summary plots or plots_manifest.json are written anymore: `nv serve`'s
    # API computes both live from the cache on request (nvision/cli/api_server.py).
    # `nv render` remains the explicit tool for producing a static file export.

    log.info(f"Wrote locator results to: {out_dir}")
    log.info(f"View results: uv run python -m nvision serve --dir {out_dir}")

    # On Windows, ProcessPoolExecutor and multiprocessing.Manager may leave
    # threads alive that prevent clean process exit even after all work is done.
    if runners > 1 and sys.platform == "win32":
        os._exit(exit_code)

    if failed:
        raise typer.Exit(code=1)
    return 0
