"""The pages of the Studio web app: one function per page, plain strings,
every value escaped (the modules named here hold them). No template
engine."""

from __future__ import annotations

from ._html import bad_db, empty_db, first_line, form_error, href, layout, not_found
from ._pages_agents import agents_page
from ._pages_compare import compare_page
from ._pages_compare_runs import compare_problem, compare_runs_page
from ._pages_datasets import (
    dataset_jsonl,
    dataset_page,
    datasets_page,
    delete_dataset_page,
    new_dataset_page,
    safe_name,
)
from ._pages_evals import (
    MAX_REPEATS,
    check_page,
    delete_experiment_page,
    eval_form,
    experiment_page,
    experiments_page,
    long_expected_warning,
    starting_page,
)
from ._pages_run import added_notice, chosen_step, steps_to_preview, steps_to_read, trace_page
from ._pages_runs import SORT_LABELS, traces_page
from ._pages_threads import thread_page, threads_choice_page
from ._trends import RANGES

__all__ = [
    "MAX_REPEATS",
    "RANGES",
    "SORT_LABELS",
    "added_notice",
    "agents_page",
    "bad_db",
    "check_page",
    "chosen_step",
    "compare_page",
    "compare_problem",
    "compare_runs_page",
    "dataset_jsonl",
    "dataset_page",
    "datasets_page",
    "delete_dataset_page",
    "delete_experiment_page",
    "empty_db",
    "eval_form",
    "experiment_page",
    "experiments_page",
    "first_line",
    "form_error",
    "href",
    "layout",
    "long_expected_warning",
    "new_dataset_page",
    "not_found",
    "safe_name",
    "starting_page",
    "steps_to_preview",
    "steps_to_read",
    "thread_page",
    "threads_choice_page",
    "trace_page",
    "traces_page",
]
