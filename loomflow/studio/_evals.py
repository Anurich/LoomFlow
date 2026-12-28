"""Running evals from the web app.

``loom studio --agent app.agents:billing`` (or ``create_app(agents=)``)
names the agents the page may run. The web app process imports them, so
an eval runs with the real agent: its tools, guardrails and keys. An
eval started from the page runs on the app's event loop, records to the
file the page shows, and appears as an experiment while it runs. One
runs at a time.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import anyio

from ..core._guard import RunGuard, ToolRequest, guarded
from . import _state
from ._catalog import agent_identity
from ._content import clean

_LOG = logging.getLogger("loomflow.studio")

METRICS = {
    "contains": "Contains the expected answer (any case)",
    "exact": "Matches the expected answer exactly",
    "judge": "LLM judge",
}


@dataclass(frozen=True)
class Target:
    """An agent the web app may run evals on."""

    key: str
    name: str
    spec: str | None
    agent: Any
    # What was changed on the page, for a version that's in nobody's code.
    changed: str | None = None


def targets(agents: Iterable[Any] | Mapping[str, Any]) -> dict[str, Target]:
    """``create_app(agents=)`` as targets keyed by catalog key: Agent
    objects, or ``module:attribute`` names to import (a mapping's keys
    are only labels for the error messages)."""
    from ..agent.api import Agent

    items = list(agents.values()) if isinstance(agents, Mapping) else list(agents)
    out: dict[str, Target] = {}
    for item in items:
        spec = item if isinstance(item, str) else None
        agent = _load(item) if spec is not None else item
        if not isinstance(agent, Agent):
            raise ValueError(
                f"{spec or agent!r} is a {type(agent).__name__}, not an Agent: Studio runs agents (workflows aren't"
                " supported yet)"
            )
        key, name = agent_identity(agent)
        if key in out:
            raise ValueError(f"two agents are both named {name!r}; give them different name= values")
        out[key] = Target(key=key, name=name, spec=spec, agent=agent)
    return out


def _load(spec: str) -> Any:
    """The object ``spec`` names. Importing it runs the user's module,
    so anything can go wrong; the message says what, and where."""
    from .._targets import load_target

    try:
        return load_target(spec)
    except Exception as exc:
        kind = ImportError if isinstance(exc, ImportError) else ValueError
        raise kind(f"couldn't load {spec}: {load_problem(exc)}") from exc


def load_problem(exc: BaseException) -> str:
    what = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ValueError) else str(exc)
    if isinstance(exc, SyntaxError):
        return what  # names its file and line itself
    # The last line of the user's own code it went through.
    import site
    import sysconfig
    import traceback

    ours = str(Path(__file__).resolve().parent.parent)
    library = (sysconfig.get_path("stdlib"), *site.getsitepackages(), site.getusersitepackages(), ours, "<frozen")
    frame = next((f for f in reversed(traceback.extract_tb(exc.__traceback__)) if not f.filename.startswith(library)), None)
    return what if frame is None else f"{what} ({frame.filename}, line {frame.lineno})"


# ---------------------------------------------------------------------------
# What an agent can do
# ---------------------------------------------------------------------------

LIST_TOOLS_TIMEOUT = 8.0

ToolCheck = Literal["runs", "asks", "refused", "policy"]


@dataclass(frozen=True)
class ToolUse:
    """A tool an eval may call, and what the agent's permissions make
    of a call: it ``runs``, ``asks`` the approval handler, is
    ``refused``, or a ``policy`` of the user's own decides.
    ``asked`` is set when the policy itself said to ask."""

    name: str
    destructive: bool
    check: ToolCheck
    asked: bool = False


@dataclass(frozen=True)
class AgentTools:
    """One agent's tools. ``problem`` says why the list may be
    incomplete (an MCP server that can't be reached, say)."""

    agent: str
    tools: tuple[ToolUse, ...] = ()
    problem: str | None = None


@dataclass(frozen=True)
class Abilities:
    """The tools of an agent and of every agent under it."""

    agents: tuple[AgentTools, ...]

    @property
    def tools(self) -> list[ToolUse]:
        return [t for a in self.agents for t in a.tools]

    @property
    def dangerous(self) -> list[ToolUse]:
        """The destructive tools that an eval could really call."""
        return [t for t in self.tools if t.destructive and t.check != "refused"]

    @property
    def problems(self) -> list[AgentTools]:
        return [a for a in self.agents if a.problem]

    @property
    def needs_ok(self) -> bool:
        return bool(self.dangerous or self.problems)


async def abilities(agent: Any) -> Abilities:
    """What an eval of ``agent`` may call, its sub-agents included."""
    found: list[AgentTools] = []
    seen: set[int] = set()
    queue = [agent]
    while queue:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        found.append(await _tools_of(current))
        declared = getattr(getattr(current, "_architecture", None), "declared_workers", None)
        if callable(declared):
            queue.extend(declared().values())
    return Abilities(tuple(found))


async def _tools_of(agent: Any) -> AgentTools:
    _, name = agent_identity(agent)
    host = getattr(agent, "_tool_host", None)
    if host is None:
        return AgentTools(name)
    problem: str | None = None
    defs: list[Any] = []
    try:
        with anyio.fail_after(LIST_TOOLS_TIMEOUT):
            defs = await host.list_tools()
    except TimeoutError:
        problem = f"listing them took longer than {LIST_TOOLS_TIMEOUT:g} seconds"
    except Exception as exc:  # noqa: BLE001 — shown on the page
        problem = f"{type(exc).__name__}: {exc}"
    # An MCP registry leaves out the servers it can't reach.
    inner = host
    while problem is None and inner is not None:
        if down := getattr(inner, "unavailable", None):
            problem = f"can't reach {', '.join(sorted(down))}"
        inner = getattr(inner, "_base", None)
    tools = [
        ToolUse(d.name, bool(getattr(d, "destructive", False)), *await _check(agent, d))
        for d in sorted(defs, key=lambda d: (not getattr(d, "destructive", False), d.name))
    ]
    return AgentTools(name, tuple(tools), problem)


async def _check(agent: Any, tool: Any) -> tuple[ToolCheck, bool]:
    from ..core.types import ToolCall
    from ..eval import EVAL_USER_ID
    from ..security.permissions import AllowAll, PerUserPermissions, StandardPermissions

    policy = getattr(agent, "_permissions", None)
    # Loomflow's own policies only look at the call; another's might do more.
    if type(policy) is PerUserPermissions:
        policy = policy._policies.get(EVAL_USER_ID, policy._default)
    if policy is None or type(policy) not in (AllowAll, StandardPermissions):
        return "policy", False
    destructive = bool(getattr(tool, "destructive", False))
    decision = await policy.check(ToolCall(tool=tool.name, destructive=destructive), context={}, user_id=EVAL_USER_ID)
    if decision.allow:
        return "runs", False
    if decision.ask and getattr(agent, "_approval_handler", None) is not None:
        return "asks", True
    return "refused", bool(decision.ask)


def check_model_name(name: str) -> str:
    """``name`` from a form, unless it holds an address: some providers
    behind LiteLLM take one there, and would send it the run and a key."""
    if "//" in name or re.search(r"https?:", name, re.IGNORECASE):
        raise ValueError("a model name can't hold a web address here. Set the address in your code")
    return name


def build_metrics(names: Iterable[str], judge_model: str | None) -> list[Any]:
    """The metrics the form picked. Raises ``ValueError`` with a message
    for the page when a choice can't be used."""
    from ..eval import Contains, ExactMatch

    chosen = [n for n in names if n in METRICS]
    if not chosen:
        raise ValueError("Pick at least one way to score the cases.")
    metrics: list[Any] = []
    if "contains" in chosen:
        metrics.append(Contains(case_sensitive=False))
    if "exact" in chosen:
        metrics.append(ExactMatch())
    if "judge" in chosen:
        if not judge_model:
            raise ValueError("Name a model for the LLM judge, for example gpt-5-mini.")
        from ..agent.api import _resolve_model
        from ..eval.judge import LLMJudge

        try:
            metrics.append(LLMJudge(_resolve_model(check_model_name(judge_model))))
        except Exception as exc:  # noqa: BLE001 — a bad model name is the user's to fix
            raise ValueError(f"The judge model {judge_model!r} can't be used: {exc}") from None
    return metrics


def read_cases(text: str) -> list[Any]:
    """The cases in pasted JSONL. Raises ``ValueError`` naming the first
    line that isn't one, in words for the page."""
    from pydantic import ValidationError

    from ..eval.dataset import Case

    cases = []
    for number, line in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {number} isn't valid JSON: {exc.msg}, at character {exc.pos + 1}.") from None
        if not isinstance(data, dict) or not isinstance(data.get("input"), str) or not data["input"].strip():
            raise ValueError(f'Line {number} has no "input" text. A case looks like {{"input": "...", "expected": "..."}}.')
        try:
            cases.append(Case.model_validate(_cleaned(data)))
        except ValidationError as exc:
            problem = exc.errors()[0]
            where = ".".join(str(p) for p in problem["loc"])
            raise ValueError(f'Line {number}: "{where}" is wrong: {problem["msg"]}.') from None
    if not cases:
        raise ValueError("There are no cases in that text.")
    return cases


def _cleaned(value: Any) -> Any:
    """JSON data without half characters (an escaped lone surrogate),
    which no file can store."""
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, dict):
        return {clean(k): _cleaned(v) for k, v in value.items()}
    return [_cleaned(v) for v in value] if isinstance(value, list) else value


def _only(names: Collection[str] | None) -> Callable[[ToolRequest], Awaitable[str | None]]:
    """Lets an eval call these destructive tools and no others."""
    async def approve(request: ToolRequest) -> str | None:
        tool = request.call.tool
        if names is None or tool in names:
            return None
        _LOG.warning("an eval from Studio was refused %s: it's marked destructive and wasn't on the list to approve"
                     " before the start", tool)
        return ("Studio didn't run it: it's marked destructive, and it wasn't on the list that was approved before the"
                " eval started. To run it for real, run the eval from your code")

    return approve


def recording_settings(path: Path, project: str) -> _state.Settings:
    """How runs the web app starts are recorded: to the file the page
    shows, all of them, with the redaction and content choices the
    agent's own module made (``studio.enable(redact=...)``)."""
    chosen = _state.get_global() or _state.settings_from_env() or _state.Settings()
    same_file = chosen.path.expanduser().resolve() == path.expanduser().resolve()
    return replace(chosen, path=path, project=project, sample_rate=1.0,
                   keep_days=chosen.keep_days if same_file else None)


@dataclass
class Run:
    """An eval the web app started."""

    id: str
    name: str
    target: Target
    dataset: str
    total: int
    repeats: int = 1
    task: asyncio.Task[None] | None = field(default=None, repr=False)
    # Why it was cancelled, for its page.
    stop_reason: str = "Cancelled"
    project: str = ""
    started: bool = False

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()


class Runner:
    """The evals one web app has started, at most one running."""

    def __init__(self, db_path: Path, targets: Mapping[str, Target]) -> None:
        self.db_path = db_path
        self.targets = dict(targets)
        self.runs: dict[str, Run] = {}

    def busy(self) -> Run | None:
        return next((r for r in self.runs.values() if r.running), None)

    def start(
        self,
        *,
        target: Target,
        dataset: str,
        project: str,
        total: int,
        metrics: list[Any],
        name: str,
        concurrency: int,
        max_cost_usd: float | None,
        repeats: int = 1,
        may_run: Collection[str] | None = (),
    ) -> Run:
        """Start an eval on the running event loop; returns at once.
        ``may_run`` names the destructive tools it may call for real
        (``None``: any). Others are refused: an agent inside a tool may
        have some that nobody was shown."""
        run = Run(
            id="exp_" + uuid.uuid4().hex[:20], name=name, target=target, dataset=dataset, total=total, project=project,
            repeats=repeats,
        )
        self.runs[run.id] = run
        run.task = asyncio.get_running_loop().create_task(
            self._run(run, project=project, metrics=metrics, concurrency=concurrency, max_cost_usd=max_cost_usd,
                      may_run=may_run),
            name=f"loomflow-studio-eval-{run.id}",
        )
        run.task.add_done_callback(lambda task: self._never_started(run, task))
        return run

    def _never_started(self, run: Run, task: asyncio.Task[None]) -> None:
        """A task cancelled before its first step never runs its body,
        so record that it stopped here."""
        if task.cancelled() and not run.started:
            self._record_stop(run, run.stop_reason, created=False)

    def _record_stop(self, run: Run, reason: str, *, created: bool) -> None:
        recorder = _state.recorder_for(recording_settings(self.db_path, run.project))
        if not created:
            # Stopped before the harness recorded the experiment: its
            # page still needs a row to say so.
            recorder.submit(("experiment_start", {
                "id": run.id, "project": run.project, "name": run.name, "dataset": run.dataset, "agent": None,
                "started_at": time.time(), "metadata": {"cases": run.total, "repeats": run.repeats},
            }))
        recorder.submit(("experiment_finish", run.id, time.time(), {"stopped": reason}))

    async def _run(
        self,
        run: Run,
        *,
        project: str,
        metrics: list[Any],
        concurrency: int,
        max_cost_usd: float | None,
        may_run: Collection[str] | None,
    ) -> None:
        from ..eval import EvalHarness
        from . import dataset as load_dataset

        run.started = True
        settings = recording_settings(self.db_path, project)
        recorder = _state.recorder_for(settings)
        # Only this task's context: the eval and its runs record to the
        # file the page shows, under the id the page already links to.
        about = {"studio.changed": run.target.changed} if run.target.changed else {}
        _state.scope_var.set(_state.Scope(enabled=True, project=project, settings=settings, metadata=about))
        _state.next_experiment_var.set(run.id)

        def stopped(reason: str) -> None:
            # The harness takes the preset id when it records the start.
            self._record_stop(run, reason, created=_state.next_experiment_var.get() != run.id)

        try:
            cases = load_dataset(run.dataset, project=project, path=self.db_path)
            harness = EvalHarness(run.target.agent, metrics, concurrency=concurrency)
            # The harness checks the limit before each run; the guard also
            # stops a run (or an agent under it) that passes it midway.
            guard = RunGuard(approve=_only(may_run), answers_policies=False, max_cost_usd=max_cost_usd)
            with guarded(guard):
                await harness.run(cases, experiment=run.name, max_cost_usd=max_cost_usd, repeats=run.repeats)
        except asyncio.CancelledError:
            stopped(run.stop_reason)
            raise
        except Exception as exc:  # noqa: BLE001 — shown on the experiment's page
            _LOG.exception("Studio eval %s failed", run.id)
            stopped(f"Failed: {type(exc).__name__}: {exc}")
        # The run counts as running until its results are on disk, so
        # its page never sees it ended but unsaved.
        await anyio.to_thread.run_sync(recorder.flush)

    def cancel(self, run_id: str) -> bool:
        run = self.runs.get(run_id)
        if run is None or not run.running or run.task is None:
            return False
        run.task.cancel()
        return True

    def forget(self, run_id: str) -> None:
        """Its experiment was deleted."""
        run = self.runs.get(run_id)
        if run is not None and not run.running:
            del self.runs[run_id]

    async def aclose(self) -> None:
        """Cancel the running eval (the server is stopping)."""
        running = [r for r in self.runs.values() if r.task is not None and not r.task.done()]
        tasks = [r.task for r in running if r.task is not None]
        for run in running:
            run.stop_reason = "Studio was stopped"
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(BaseException):
                await task
