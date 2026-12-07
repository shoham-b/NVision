"""``nv status`` summary (nvision.cli.status_cmd.summarize_run): progress over the run group, not just the log."""

from __future__ import annotations

from datetime import UTC, datetime

from nvision.cli.status_cmd import RUNNING_IDLE_S, summarize_run

NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def _run(**over):
    run = {
        "id": "2026-12-01_12-00-00",
        "started_at": "2026-12-01 11:00:00",
        "group": "article",
        "repeats": 50,
        "log": "nvision-run.log",
        "resumed_from": None,
        "inherited": [],
        "started": None,
        "chain": None,
    }
    run.update(over)
    return run


A, B, C, D = (("g", "SNR(5)", s) for s in ("SBED", "sweep", "known", "other"))


def test_group_progress_counts_combinations_the_run_skipped_as_cached():
    s = summarize_run(
        _run(),
        started=[A],
        achieved={A: 50, B: 50, C: 9},
        planned=[A, B, C, D],
        log_age_s=10.0,
        now_utc=NOW,
    )
    assert s["scope"] == "group"
    assert s["combinations"] == {"total": 4, "done": 2, "partial": 1, "missing": 1, "executed_by_this_run": 1}
    assert s["repeats"] == {"done": 109, "target": 200}
    assert [r["strategy"] for r in s["below_target"]] == ["other", "known"]  # fewest repeats first
    assert s["running"] is True
    assert s["elapsed_s"] == 3600


def test_repeats_beyond_the_target_do_not_hide_another_combinations_gap():
    s = summarize_run(_run(), started=[], achieved={A: 120, B: 0}, planned=[A, B], log_age_s=None, now_utc=NOW)
    assert s["repeats"] == {"done": 50, "target": 100}


def test_without_a_group_progress_is_over_the_started_combinations():
    s = summarize_run(_run(group=None), started=[A, B], achieved={A: 50}, planned=None, log_age_s=None, now_utc=NOW)
    assert s["scope"] == "started"
    assert s["combinations"]["total"] == 2
    assert s["combinations"]["missing"] == 1
    assert "scope_note" not in s


def test_a_finished_or_idle_run_is_not_running():
    finished = summarize_run(_run(started=[]), started=[], achieved={}, planned=None, log_age_s=1.0, now_utc=NOW)
    assert finished["running"] is False
    idle = summarize_run(_run(), started=[], achieved={}, planned=None, log_age_s=RUNNING_IDLE_S + 1, now_utc=NOW)
    assert idle["running"] is False
