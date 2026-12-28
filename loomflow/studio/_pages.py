"""The pages of the Studio web app: one function per page, plain strings,
every value escaped (the modules named here hold them). No template
engine."""

from __future__ import annotations

from ._html import bad_db, empty_db, first_line, form_error, layout, not_found
from ._pages_agents import agents_page
from ._pages_compare import compare_problem, compare_runs_page
from ._pages_evals import (
    compare_page,
    dataset_jsonl,
    dataset_page,
    datasets_page,
    eval_form,
    experiment_page,
    experiments_page,
    safe_name,
    starting_page,
)
from ._pages_run import added_notice, chosen_step, steps_to_read, trace_page
from ._pages_runs import SORT_LABELS, traces_page
from ._pages_threads import thread_page, threads_choice_page
from ._trends import RANGES

__all__ = [
    "RANGES",
    "SORT_LABELS",
    "added_notice",
    "agents_page",
    "bad_db",
    "chosen_step",
    "compare_page",
    "compare_problem",
    "compare_runs_page",
    "dataset_jsonl",
    "dataset_page",
    "datasets_page",
    "empty_db",
    "eval_form",
    "experiment_page",
    "experiments_page",
    "first_line",
    "form_error",
    "layout",
    "not_found",
    "safe_name",
    "starting_page",
    "steps_to_read",
    "thread_page",
    "threads_choice_page",
    "trace_page",
    "traces_page",
]
