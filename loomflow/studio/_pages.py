"""The pages of the Studio web app: one function per page, plain strings,
every value escaped (the modules named here hold them). No template
engine."""

from __future__ import annotations

from ._html import empty_db, first_line, form_error, layout, not_found
from ._pages_agents import agents_page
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
from ._pages_runs import RANGES, added_notice, trace_page, traces_page

__all__ = [
    "RANGES",
    "added_notice",
    "agents_page",
    "compare_page",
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
    "trace_page",
    "traces_page",
]
