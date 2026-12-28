"""The Studio web app: browse recorded traces, agents and experiments.

``create_app(path)`` returns a plain ASGI-3 callable, like
:func:`loomflow.serve.create_app`: no web framework, run it under any
ASGI server. ``loom studio`` runs it with uvicorn on 127.0.0.1.

The app reads recorded runs and changes only what people add on its
pages: scores, and cases in datasets (``read_only=True`` turns that
off). Every recorded value is HTML-escaped, and the pages carry a
Content-Security-Policy that runs only the app's own script file, never
one inside a page, and lets no other site frame them.

It has no accounts. Traces hold prompts, replies and tool payloads, and
with ``agents=`` anyone who can open the page can run your agents on
your keys. So keep it on localhost, put it behind your own
authentication, or give it a token everyone who may use it shares
(``access_token=``, ``loom studio --token``): the page asks for it once,
then a cookie stands for it. ``loom studio`` told to listen beyond this
computer without a token runs no agents. ``create_app`` can't know where
your own server listens, so an app you mount runs its ``agents`` for
whoever reaches it, unless you pass that address as ``host=`` or set a
token.

Forms post back with a token only this app's pages carry, and a
request is refused unless its ``Host`` is a name the app answers to
(``allowed_hosts``, default the loopback names), so another site open
in your browser can neither post to it nor, by pointing its own name
at 127.0.0.1, read it.

Routes (``GET``): ``/traces`` (filter with ``q``, ``agent``, ``user``,
``model``, ``status``, ``problems``, ``unscored``, ``session``,
``version``, ``range`` or ``from`` and ``to``, ``project``; ``sort``,
``page``), ``/traces/{id}`` (``?span=`` selects a step, ``?view=all``
shows every step, ``?list=`` is the list it was opened from),
``/traces/{id}.json``, ``/threads/{session id}``, ``/compare?a=&b=``
(two runs), ``/agents``,
``/agents/{key}``, ``/experiments``, ``/experiments/{id}``,
(``?show=all|problems|errored|sometimes``),
``/experiments/compare?a=&b=&show=all|changed|regressed|improved|single``,
``/datasets``, ``/datasets/new``, ``/datasets/{id}``,
``/datasets/{id}.jsonl``, ``/evals/new``, ``/health``; ``/delete``
after an experiment or dataset asks before it goes. ``POST``:
``/traces/{id}/scores``, ``/traces/{id}/datasets``,
``/scores/{n}/delete``, ``/evals``, ``/experiments/{id}/cancel``,
``/experiments/{id}/delete``, ``/datasets``, ``/datasets/{id}/cases``
(add a case, or change the one named by ``case``),
``/datasets/{id}/cases/delete``, ``/datasets/{id}/import``,
``/datasets/{id}/rename``, ``/datasets/{id}/delete``.

With ``agents=``, the page can run those agents: evals on a dataset
(:mod:`loomflow.studio._evals`), a chat (``/try?agent=``,
``/try/{id}``), and a recorded run again, as it was or with other
instructions or another model (``/traces/{id}/rerun``;
:mod:`loomflow.studio._live`). They ``POST`` to ``/try``,
``/try/{id}/messages``, ``/stop``, ``/end``, ``/evaluate`` and
``/approvals/{call}``, and to ``/traces/{id}/rerun``. A tool marked
destructive waits for the person at the page, in sub-agents too.
"""

from __future__ import annotations

import hmac
import html
import json
import logging
import math
import re
import secrets
import sqlite3
import time
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, MutableMapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

import anyio
import anyio.from_thread

from ..serve.auth import is_loopback_host, route_path
from . import _access, _evals, _fonts, _pages_try, _trends, _try
from . import _pages as pages
from ._assets import CSS
from ._catalog import agent_identity
from ._content import clean
from ._live import Live
from ._outcomes import experiment_state, is_long_expected
from ._queries_runs import SORTS, dumps_strict, replace_page_score
from ._script import JS
from ._state import DEFAULT_PATH
from ._store import StudioStore

__all__ = ["create_app"]

_LOG = logging.getLogger("loomflow.studio")

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

PAGE_SIZE = 50
MAX_FORM = 1_000_000
"""Bytes accepted in one form post."""
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
_HTML = "text/html; charset=utf-8"
_TEXT = "text/plain; charset=utf-8"
_ID = r"[A-Za-z0-9_-]{1,80}"
_CSP = ("default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; script-src 'self'; "
        "font-src 'self'; connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
# A root-relative URL in a link, stylesheet, image or form attribute. Text
# from runs never matches: pages escape it, so its quotes are ``&quot;``.
_ROOT_RELATIVE = re.compile(rb'(\s(?:href|src|action)=")/(?!/)')


class _Response:
    def __init__(
        self,
        body: str | bytes,
        *,
        status: int = 200,
        content_type: str = _HTML,
        headers: list[tuple[bytes, bytes]] | None = None,
        then: Callable[[], _Response] | None = None,
    ) -> None:
        self.body = clean(body).encode("utf-8") if isinstance(body, str) else body
        self.status = status
        self.content_type = content_type
        self.headers = headers or []
        # Work that has to run on the event loop (starting or cancelling
        # an eval); its response is the one sent.
        self.then = then


def create_app(
    path: str | Path | None = None,
    *,
    read_only: bool = False,
    allowed_hosts: Collection[str] | None = None,
    agents: Iterable[Any] | Mapping[str, Any] = (),
    access_token: str | None = None,
    host: str | None = None,
) -> ASGIApp:
    """The Studio web app over the database at ``path`` (default
    ``.loomflow/studio.db``, the file :func:`loomflow.studio.enable`
    writes by default).

    ``agents`` are the agents the page may run: ``Agent``
    objects, or ``"module:attribute"`` names to import. The app runs
    them in its own process, so their models need keys here.
    ``read_only=True`` hides the forms and refuses every change.
    ``allowed_hosts`` are the host names the app answers to (default:
    ``localhost``, ``127.0.0.1``, ``::1`` and ``*.localhost``); pass
    the name you reach it by when it runs elsewhere, or ``["*"]`` to
    answer to any.

    ``access_token`` (12 characters or more) puts the whole app behind a
    login form that asks for it; use HTTPS when it crosses a network.
    ``host`` is the address your server will listen on, if you want the
    check ``loom studio`` makes: when other computers can reach it and
    there is no ``access_token``, the ``agents`` aren't loaded, and the
    page says why it won't run them. Leave it out for an app you mount
    behind your own authentication.
    """
    from .. import __version__

    db_path = Path(path).expanduser() if path is not None else DEFAULT_PATH
    shown_path = str(db_path.absolute())
    token = secrets.token_urlsafe(24)
    form_token = None if read_only else token
    hosts = {h.lower().strip("[]") for h in (allowed_hosts if allowed_hosts is not None else LOOPBACK_HOSTS)}
    access = _access.Access(access_token) if access_token is not None else None
    # Why this Studio runs no agents though it was given some.
    runs_off: str | None = None
    if not is_loopback_host(host) and access is None and (specs := list(agents)):
        runs_off = (f"{len(specs)} {'agent' if len(specs) == 1 else 'agents'} named, none loaded: other computers can reach "
                    f"this Studio ({host}) without a token, so anyone who opens this page could run them "
                    f"with your keys. Start it with --token (or {_access.TOKEN_ENV} set), or for this computer only.")
        agents = ()
    targets = _evals.targets(agents)
    runner = _evals.Runner(db_path, targets) if targets and not read_only else None
    live_runs = Live(db_path, targets) if runner is not None else None
    trying = _try.Try(live_runs, runner, token) if live_runs is not None and runner is not None else None

    def host_ok(headers: dict[str, str]) -> bool:
        host = headers.get("host")
        if host is None or "*" in hosts:
            return True
        name = _host_name(host)
        return name in hosts or (allowed_hosts is None and name.endswith(".localhost"))

    def page(
        title: str, active: str, body: str, project: str | None, store: StudioStore | None,
        live: int | None = None, reload: bool = True,
    ) -> str:
        projects = store.projects() if store is not None else []
        return pages.layout(
            title=title, active=active, body=body, project=project,
            projects=projects, db_path=shown_path, version=__version__, live=live, reload=reload,
            can_try=trying is not None,
        )

    def shown(answer: _try.Answer, store: StudioStore | None) -> _Response:
        """An answer of the pages that run agents, as a response."""
        if (then := answer.then) is not None:
            return _Response(b"", then=lambda: shown(then(), store))
        if answer.goto is not None:
            return _redirect(answer.goto)
        return _Response(page(answer.title, answer.active, answer.body, answer.project, store, live=answer.live,
                              reload=answer.reload), status=answer.status)

    def recorded() -> StudioStore | None:
        """The file, once there is something in it to read: a run that
        is just starting makes the file first and its tables after."""
        if not db_path.is_file() or not db_path.stat().st_size:
            return None
        store = StudioStore(db_path, readonly=True)
        return None if store.is_blank() else store

    def runs_nothing(title: str) -> _Response:
        """Why this Studio runs no agents."""
        why = ("This Studio is read-only." if read_only and targets else html.escape(runs_off) if runs_off else
               "Start Studio with the agents it may run, for example "
               "<span class=\"mono\">loom studio --agent app.agents:billing</span>, or list them under "
               "<span class=\"mono\">[tool.loomflow.studio] agents</span> in pyproject.toml.")
        return _Response(page(title, "agents", _pages_try.cannot_run_page(title, why), None, recorded()))

    def respond(path_info: str, query: dict[str, list[str]]) -> _Response:
        def arg(name: str) -> str | None:
            values = query.get(name)
            return values[0].strip() or None if values else None

        if path_info == "/":
            return _Response(b"", status=302, headers=[(b"location", b"/traces")])
        if path_info == "/static/studio.css":
            return _Response(CSS, content_type="text/css; charset=utf-8",
                             headers=[(b"cache-control", b"max-age=300")])
        if path_info == "/static/studio.js":
            return _Response(JS, content_type="text/javascript; charset=utf-8",
                             headers=[(b"cache-control", b"max-age=300")])
        if path_info in _fonts.PATHS and (font := _fonts.read(path_info.removeprefix("/static/fonts/"))) is not None:
            return _Response(font, content_type="font/woff2", headers=[(b"cache-control", b"max-age=604800")])
        if path_info == "/health":
            return _Response(json.dumps({"ok": True, "db": shown_path, "exists": db_path.exists()}),
                             content_type="application/json")
        project = arg("project")
        if path_info == "/try" or path_info.startswith("/try/"):
            if trying is None:
                return runs_nothing("Try an agent")
            answer = trying.page(path_info, arg)
            if answer is not None:
                return shown(answer, recorded())
        loaded = _pages_try.loaded_html(trying.loadable(None)) if trying is not None else ""
        if not db_path.is_file():
            return _Response(page("No runs yet", "traces", pages.empty_db(shown_path) + loaded, None, None))
        store = StudioStore(db_path, readonly=True)
        try:
            labels = store.agent_labels()
        except sqlite3.DatabaseError as exc:
            if "locked" in str(exc) or "busy" in str(exc):
                raise
            if "no such table" in str(exc) and store.is_blank():
                return _Response(page("No runs yet", "traces", pages.empty_db(shown_path, exists=True) + loaded, None, None))
            return _Response(page("Can't read the file", "traces", pages.bad_db(shown_path, str(exc)), None, None),
                             status=500)

        if path_info == "/traces":
            body, live = _traces(store, query, arg, project, labels)
            return _Response(page("Traces", "traces", body, project, store, live=live))
        if path_info == "/compare":
            return compare_runs(store, arg("a"), arg("b"), project, labels)
        if path_info.startswith("/threads/"):
            return thread(store, path_info[len("/threads/"):] or arg("id") or "", arg, project, labels)
        if path_info.startswith("/traces/"):
            trace_id = path_info[len("/traces/"):]
            again = trace_id.endswith("/rerun")
            trace_id = trace_id.removesuffix("/rerun")
            as_json = trace_id.endswith(".json") and not again
            whole = arg("view") == "all"
            trace = store.get_trace(trace_id.removesuffix(".json"), contents=as_json)
            if trace is None:
                return _Response(page("Not found", "traces", pages.not_found("Trace"), project, store), status=404)
            if as_json:
                return _Response(dumps_strict(trace), content_type="application/json")
            if again:
                return (shown(trying.rerun_page(trace, store, arg), store) if trying is not None
                        else runs_nothing("Run it again"))
            structure = None
            if trace.get("agent_key") and trace.get("agent_version"):
                definition = store.version_definition(trace["project"], trace["agent_key"], trace["agent_version"])
                structure = (definition or {}).get("structure")
            notice = None
            if arg("saved") == "score":
                notice = "Score saved."
            elif arg("saved") == "previous":
                notice = "Score saved. This is the next run."
            elif arg("added"):
                added = store.get_dataset(arg("added") or "")
                if added is not None:
                    notice = pages.added_notice(added, updated=arg("updated") == "1")
            steps = ([s["span_id"] for s in trace["spans"]] if whole
                     else [*dict.fromkeys(pages.steps_to_read(trace, pages.chosen_step(trace, arg("span")))
                                       + pages.steps_to_preview(trace))])
            body = pages.trace_page(
                trace, selected=arg("span"), contents=store.span_contents(trace["trace_id"], steps),
                agent_labels=labels, structure=structure, token=form_token,
                notice=notice, score_keys=store.score_keys(trace["project"]),
                datasets=[d["name"] for d in sorted(store.list_datasets(trace["project"]),
                                                    key=lambda d: d.get("updated_at") or 0, reverse=True)],
                around=_around(store, trace["trace_id"], arg("list")), whole=whole,
                keep={"list": arg("list"), "text": "plain" if arg("text") == "plain" else None,
                      "then": "next" if arg("then") == "next" else None},
                can_rerun=trying is not None and trace.get("agent_key") in targets,
                about=_try.rerun_note(trace, store.reruns_of(trace["trace_id"])),
            )
            return _Response(page(pages.first_line(trace.get("input"), 60) or "Trace", "traces", body,
                                  trace["project"], store, live=_live(trace)))
        if path_info == "/agents" or path_info.startswith("/agents/"):
            agents = store.list_agents(project)
            key = path_info[len("/agents/"):] or None if path_info.startswith("/agents/") else None
            # The server decoded the path once; a client may have encoded it twice.
            selected = next((a for k in (key, unquote(key)) for a in agents if a["agent_key"] == k), None) if key else (
                agents[0] if agents else None)
            if key and selected is None:
                return _Response(page("Not found", "agents", pages.not_found("Agent"), project, store), status=404)
            versions = store.agent_versions(selected["project"], selected["agent_key"]) if selected else []
            body = pages.agents_page(
                agents, selected=selected, versions=versions, project=project, shown_version=_int(arg("version")),
                evaluable=runner is not None and selected is not None and selected["agent_key"] in runner.targets,
            )
            if trying is not None:
                body += _pages_try.loaded_html(trying.loadable(store))
            return _Response(page("Agents", "agents", body, project, store))
        if path_info == "/experiments" or path_info.startswith("/experiments/"):
            return experiments(path_info, arg, project, store)
        if path_info == "/evals/new":
            return new_eval(arg, project, store)
        if path_info == "/datasets" or path_info.startswith("/datasets/"):
            return datasets(path_info, arg, project, store)
        return _Response(page("Not found", "traces", pages.not_found("Page"), project, store), status=404)

    def experiments(
        path_info: str, arg: Callable[[str], str | None], project: str | None, store: StudioStore
    ) -> _Response:
        def missing() -> _Response:
            return _Response(page("Not found", "experiments", pages.not_found("Experiment"), project, store), status=404)

        busy = runner.busy() if runner is not None else None
        if path_info == "/experiments":
            body = pages.experiments_page(
                store.list_experiments(project), project=project, can_run=runner is not None,
                running=busy.id if busy else None, writable=form_token is not None,
                has_cases=any(d["cases"] for d in store.list_datasets(project)),
                notice="Deleted the experiment and its runs." if arg("deleted") else None,
            )
            return _Response(page("Experiments", "experiments", body, project, store))
        if path_info == "/experiments/compare":
            a, b = store.get_experiment(arg("a") or ""), store.get_experiment(arg("b") or "")
            if a is None or b is None:
                return missing()
            body = pages.compare_page(a, b, show=arg("show") or "all", page=max(_int(arg("page")) or 0, 0))
            return _Response(page("Compare", "experiments", body, b["project"], store))
        exp_id, _, action = path_info[len("/experiments/"):].partition("/")
        exp = store.get_experiment(exp_id)
        run = runner.runs.get(exp_id) if runner is not None else None
        if exp is None and run is not None:
            body = pages.starting_page({"name": run.name, "agent": run.target.name, "dataset": run.dataset})
            return _Response(page(run.name, "experiments", body, project, store))
        if exp is None or action not in ("", "delete") or (action and form_token is None):
            return missing()
        if action:
            body = pages.delete_experiment_page(exp, token=token)
            return _Response(page(f"Delete {exp['name']}", "experiments", body, exp["project"], store))
        # Until the file says it ended: one this app started is about to.
        alive = None if run is None else True
        refresh = None
        if experiment_state(exp, alive=alive).key == "running":
            refresh = 5 if run is None else 3 if run.running else 1
        found = store.find_datasets(exp["dataset"], exp["project"])
        dataset = store.get_dataset(found[0]["id"]) if found else None
        again = None
        ran = run.target.key if run is not None else exp.get("agent_key")
        if runner is not None and dataset is not None and ran in runner.targets:
            again = pages.href("/evals/new", dataset=dataset["id"], agent=ran,
                               repeats=exp["metadata"].get("repeats"))
        body = pages.experiment_page(
            exp, token=form_token, cancellable=run is not None and run.running, alive=alive,
            previous=store.previous_experiment(exp), refresh=refresh, show=arg("show") or "all",
            page=max(_int(arg("page")) or 0, 0), dataset=dataset, run_again=again,
        )
        return _Response(page(exp["name"], "experiments", body, exp["project"], store))

    def target_info(target: _evals.Target, project: str | None, store: StudioStore) -> dict[str, Any]:
        """What the eval pages say about an agent. Listing its tools can
        mean calling an MCP server, on the app's event loop."""
        return {
            "key": target.key, "name": target.name, "spec": target.spec,
            "cost": store.average_cost(project, agent_identity(target.agent)[0]) if project else None,
            "abilities": anyio.from_thread.run(_evals.abilities, target.agent),
        }

    def new_eval(arg: Callable[[str], str | None], project: str | None, store: StudioStore) -> _Response:
        if runner is None:
            return runs_nothing("Run an eval")
        found = store.list_datasets(None)
        chosen = next((d for d in found if d["id"] == arg("dataset")), None) or next(
            (d for d in found if d.get("cases")), None)
        info = [target_info(t, chosen["project"] if chosen else project, store) for t in list(runner.targets.values())]
        busy = runner.busy()
        body = pages.eval_form(
            info, found, token=token, dataset_id=chosen["id"] if chosen else None, agent_key=arg("agent"),
            metrics=_evals.METRICS, busy={"id": busy.id, "name": busy.name} if busy else None,
            repeats=min(max(_int(arg("repeats")) or 1, 1), pages.MAX_REPEATS),
        )
        return _Response(page("Run an eval", "experiments", body, project, store))

    def datasets(
        path_info: str, arg: Callable[[str], str | None], project: str | None, store: StudioStore
    ) -> _Response:
        if path_info == "/datasets":
            body = pages.datasets_page(
                store.list_datasets(project), project=project, writable=form_token is not None,
                notice="Deleted the dataset." if arg("deleted") else None,
            )
            return _Response(page("Datasets", "datasets", body, project, store))
        if path_info == "/datasets/new" and form_token is not None:
            body = pages.new_dataset_page(projects=store.projects(), project=project, token=token)
            return _Response(page("New dataset", "datasets", body, project, store))
        dataset_id, _, action = path_info[len("/datasets/"):].partition("/")
        dataset = store.get_dataset(dataset_id.removesuffix(".jsonl"))
        if dataset is None or action not in ("", "delete") or (action and form_token is None):
            return _Response(page("Not found", "datasets", pages.not_found("Dataset"), project, store), status=404)
        if action:
            body = pages.delete_dataset_page(dataset, token=token)
            return _Response(page(f"Delete {dataset['name']}", "datasets", body, dataset["project"], store))
        if dataset_id.endswith(".jsonl"):
            return _Response(
                pages.dataset_jsonl(dataset),
                content_type="application/jsonl; charset=utf-8",
                headers=[(b"content-disposition",
                          f'attachment; filename="{pages.safe_name(dataset["name"])}.jsonl"'.encode("latin-1"))],
            )
        notice = {
            "made": "Made the dataset.", "added": "Added the case.", "changed": "Saved. Evals from now on use the new text.",
            "removed": "Removed the case.", "renamed": "Renamed.",
        }.get(arg("saved") or "")
        if arg("saved") == "import":
            added, changed = _int(arg("new")) or 0, _int(arg("changed")) or 0
            made = [f"{word} {n} case{'' if n == 1 else 's'}" for word, n in (("added", added), ("updated", changed)) if n]
            notice = " and ".join(made or ["added no cases"]).capitalize() + "."
            if arg("tools"):
                notice += (" Studio datasets don't keep expected_tools; run the file with loom eval's own metrics "
                           "for those.")
        body = pages.dataset_page(
            dataset, token=form_token, can_run=runner is not None, editing=arg("edit"), notice=notice,
        )
        return _Response(page(dataset["name"], "datasets", body, dataset["project"], store))

    def save_dataset(
        path_info: str, field: Callable[[str, int], str], reader: StudioStore
    ) -> _Response | None:
        """The posts that change datasets; ``None`` for any other."""

        def add_cases(dataset_id: str, text: str) -> str:
            """Add pasted JSONL to a dataset; returns what the page says."""
            cases = _evals.read_cases(text)
            changed = 0
            with StudioStore(db_path).write() as conn:
                have = {(c["input"], c["expected"]) for c in (reader.get_dataset(dataset_id) or {"cases": []})["cases"]}
                for case in cases:
                    named = "id" in case.model_fields_set
                    if not named and (case.input, case.expected) in have:
                        changed += 1  # pasted again: it's there already
                        continue
                    have.add((case.input, case.expected))
                    changed += StudioStore.save_case(
                        conn, dataset_id, input=case.input, expected=case.expected, case_id=case.id if named else None,
                    )
            tools = "&tools=1" if any(c.expected_tools for c in cases) else ""
            return f"saved=import&new={len(cases) - changed}&changed={changed}{tools}"

        if path_info == "/datasets":
            name, project, text = field("name", 100), field("project", 100), field("jsonl", MAX_FORM)
            error = None
            if not name or not project:
                error = "A dataset needs a name and a project."
            elif reader.find_datasets(name, project):
                error = f"There's already a dataset named {name} in {project}."
            elif text:
                try:
                    _evals.read_cases(text)
                except ValueError as exc:
                    error = str(exc)
            if error:
                body = pages.new_dataset_page(projects=reader.projects(), project=project or None, token=token,
                                              error=error, name=name, text=text)
                return _Response(page("New dataset", "datasets", body, None, reader), status=400)
            with StudioStore(db_path).write() as conn:
                dataset_id = StudioStore.add_dataset(conn, project, name)
            return _redirect(f"/datasets/{quote(dataset_id)}?{add_cases(dataset_id, text) if text else 'saved=made'}")
        match = re.fullmatch(rf"/datasets/({_ID})/(cases|cases/delete|import|rename|delete)", path_info)
        # The path the first version posted a case's removal to.
        old = re.fullmatch(rf"/datasets/({_ID})/cases/({_ID})/delete", path_info)
        found = match or old
        if found is None:
            return None
        dataset = reader.get_dataset(found[1])
        if dataset is None:
            return _form_error("That dataset doesn't exist.", "/datasets", status=404)
        back, action = f"/datasets/{quote(dataset['id'])}", match[2] if match else "cases/delete"
        case_id = old[2] if old else field("case", 1000)
        if action == "cases":
            text = field("input", 100_000)
            if not text:
                return _form_error("A case needs an input.", back)
            if case_id and all(c["id"] != case_id for c in dataset["cases"]):
                return _form_error("That case isn't in the dataset any more.", back, status=404)
            with StudioStore(db_path).write() as conn:
                StudioStore.save_case(conn, dataset["id"], input=text, expected=field("expected", 100_000) or None,
                                      case_id=case_id or None)
            return _redirect(f"{back}?saved={'changed' if case_id else 'added'}")
        if action == "cases/delete":
            with StudioStore(db_path).write() as conn:
                StudioStore.delete_dataset_case(conn, dataset["id"], case_id)
            return _redirect(f"{back}?saved=removed")
        if action == "import":
            text = field("jsonl", MAX_FORM)
            try:
                return _redirect(f"{back}?{add_cases(dataset['id'], text)}")
            except ValueError as exc:
                body = pages.dataset_page(dataset, token=token, can_run=runner is not None, pasted=text,
                                          error=f"Nothing was added. {exc}")
                return _Response(page(dataset["name"], "datasets", body, dataset["project"], reader), status=400)
        if action == "rename":
            name = field("name", 100)
            if not name:
                return _form_error("A dataset needs a name.", back)
            if name != dataset["name"]:
                with StudioStore(db_path).write() as conn:
                    if not StudioStore.rename_dataset(conn, dataset["id"], name):
                        return _form_error(f"There's already a dataset named {name} in {dataset['project']}.", back)
            return _redirect(f"{back}?saved=renamed")
        with StudioStore(db_path).write() as conn:
            StudioStore.delete_dataset(conn, dataset["id"])
        return _redirect("/datasets?deleted=1")

    def thread(
        store: StudioStore, session: str, arg: Callable[[str], str | None], project: str | None, labels: dict[str, str]
    ) -> _Response:
        """One conversation. The same session id can exist in several
        projects; without ``project`` the page asks which."""
        found = store.thread_projects(session)
        if project is not None:
            found = [p for p in found if p["project"] == project]
        if not found:
            return _Response(page("Not found", "traces", pages.not_found("Conversation"), project, store), status=404)
        if len(found) > 1:
            return _Response(page("Conversation", "traces", pages.threads_choice_page(session, found), None, store))
        data = store.get_thread(session, found[0]["project"], limit=50, offset=_page(arg("page")) * 50,
                                around=arg("run") if not arg("page") else None)
        keep = {"text": "plain" if arg("text") == "plain" else None}
        body = pages.thread_page(data, agent_labels=labels, keep=keep, here=arg("run"))
        live = min((n for n in map(_live, data["traces"]) if n), default=None)
        return _Response(page(f"Conversation {session[:40]}", "traces", body, data["project"], store, live=live))

    def compare_runs(
        store: StudioStore, a: str | None, b: str | None, project: str | None, labels: dict[str, str]
    ) -> _Response:
        if not a or not b:
            body = pages.compare_problem("Choose the two runs first.")
            return _Response(page("Compare", "traces", body, project, store), status=400)
        run_a, run_b = store.get_trace(a), store.get_trace(b)
        if run_a is None or run_b is None:
            body = pages.compare_problem("One of these runs isn't recorded (any more).")
            return _Response(page("Not found", "traces", body, project, store), status=404)
        return _Response(page("Compare", "traces", pages.compare_runs_page(run_a, run_b, agent_labels=labels),
                              run_b["project"], store))

    def respond_post(path_info: str, form: dict[str, list[str]]) -> _Response:
        def field(name: str, limit: int) -> str:
            values = form.get(name)
            # A browser sends a text box's line breaks as CRLF.
            return values[0].replace("\r\n", "\n").strip()[:limit] if values else ""

        if not hmac.compare_digest(field("token", 200).encode("utf-8", "replace"), token.encode("ascii")):
            return _form_error("This page is out of date (Studio restarted since it loaded). Reload it and try "
                               "again.", "/traces", status=403)
        there = recorded()
        if trying is not None and (answer := trying.post(path_info, field, there)) is not None:
            return shown(answer, there)
        if there is None:
            return _form_error("There's no Studio file to save to yet.", "/traces", status=404)
        reader = there
        if match := re.fullmatch(rf"/traces/({_ID})/rerun", path_info):
            trace = reader.get_trace(match[1])
            if trace is None:
                return _form_error("That run isn't recorded any more.", "/traces", status=404)
            if trying is None:
                return _form_error("This Studio can't run agents: start it with --agent.", _run_url(trace["trace_id"], field),
                                   status=404)
            return shown(trying.rerun(trace, reader, field), reader)
        if match := re.fullmatch(rf"/traces/({_ID})/scores", path_info):
            trace = reader.get_trace(match[1])
            if trace is None:
                return _form_error("That run isn't recorded any more.", "/traces", status=404)
            back = _run_url(trace["trace_id"], field)
            key = field("key", 64) or "review"
            verdict = field("verdict", 10)
            value: bool | float | str
            if verdict in ("good", "bad"):
                value = verdict == "good"
            else:
                raw = field("value", 200)
                if not raw:
                    return _form_error("Enter a value to score with: a number or a label.", back)
                try:
                    value = float(raw)
                except ValueError:
                    value = raw
                else:
                    if not math.isfinite(value):
                        return _form_error(f"{raw} isn't a number a score can have. Enter an ordinary number, "
                                           "such as 4 or 0.8, or a label.", back)
            from ._hooks import _score_row

            went = field("then", 10) == "next"
            around = _around(reader, trace["trace_id"], field("list", 4000)) if went else None
            row = _score_row(trace.get("run_id"), key, value, field("comment", 2000) or None, "ui")
            with StudioStore(db_path).write() as conn:
                replace_page_score(conn, trace["trace_id"], key)
                StudioStore.add_score(conn, {**row, "trace_id": trace["trace_id"]})
            if around and around["next"]:
                return _redirect(_run_url(around["next"], field, span=None, then="next", saved="previous"))
            return _redirect(_run_url(trace["trace_id"], field, saved="score"))
        if match := re.fullmatch(rf"/traces/({_ID})/datasets", path_info):
            trace = reader.get_trace(match[1])
            if trace is None:
                return _form_error("That run isn't recorded any more.", "/traces", status=404)
            back = _run_url(trace["trace_id"], field)
            name, case_input = field("dataset", 100), field("input", 100_000)
            if not name or not case_input:
                return _form_error("A case needs a dataset name and an input.", back)
            known = any(
                c["trace_id"] == trace["trace_id"]
                for d in reader.find_datasets(name, trace["project"])
                for c in (reader.get_dataset(d["id"]) or {"cases": []})["cases"]
            )
            with StudioStore(db_path).write() as conn:
                dataset_id = StudioStore.add_dataset_case(
                    conn, project=trace["project"], dataset=name, input=case_input,
                    expected=field("expected", 100_000) or None, trace_id=trace["trace_id"],
                )
            return _redirect(_run_url(trace["trace_id"], field, added=dataset_id, updated="1" if known else None))
        if match := re.fullmatch(r"/scores/(\d{1,18})/delete", path_info):
            trace_id = reader.score_trace(int(match[1]))
            with StudioStore(db_path).write() as conn:
                StudioStore.delete_score(conn, int(match[1]))
            return _redirect(_run_url(trace_id, field) if trace_id else "/traces")
        if path_info == "/evals":
            return start_eval(form, field, reader)
        if match := re.fullmatch(rf"/experiments/({_ID})/cancel", path_info):
            exp_id = match[1]

            def cancel() -> _Response:
                if runner is not None:
                    runner.cancel(exp_id)
                return _redirect(f"/experiments/{quote(exp_id)}")

            return _Response(b"", then=cancel)
        if match := re.fullmatch(rf"/experiments/({_ID})/delete", path_info):
            exp = reader.get_experiment(match[1])
            back = f"/experiments/{quote(match[1])}"
            if exp is None:
                return _form_error("That experiment isn't recorded any more.", "/experiments", status=404)
            run = runner.runs.get(exp["id"]) if runner is not None else None
            if experiment_state(exp, alive=run.running if run is not None else None).key == "running":
                return _form_error("It's still running. Cancel it, or wait for it to finish, before you delete it.",
                                   back, status=409)
            with StudioStore(db_path).write() as conn:
                StudioStore.delete_experiment(conn, exp["id"])
            if runner is not None:
                runner.forget(exp["id"])
            return _redirect("/experiments?deleted=1")
        if (saved := save_dataset(path_info, field, reader)) is not None:
            return saved
        return _Response("Not found.", status=404, content_type=_TEXT)

    def start_eval(
        form: dict[str, list[str]], field: Callable[[str, int], str], reader: StudioStore
    ) -> _Response:
        if runner is None:
            return _form_error("This Studio can't run evals: start it with --agent.", "/experiments", status=404)
        target = runner.targets.get(field("agent", 200))
        dataset = reader.get_dataset(field("dataset", 100))
        back = "/evals/new" + (f"?dataset={quote(dataset['id'])}" if dataset else "")
        if target is None:
            return _form_error("Pick one of the agents Studio was started with.", back)
        if dataset is None or not dataset["cases"]:
            return _form_error("Pick a dataset that has cases.", back)
        try:
            metrics = _evals.build_metrics(form.get("metrics", []), field("judge_model", 100) or None)
        except ValueError as exc:
            return _form_error(str(exc), back)
        try:
            concurrency = min(max(int(field("concurrency", 3) or 4), 1), 8)
        except ValueError:
            concurrency = 4
        raw_cap = field("max_cost_usd", 12).lstrip("$")
        try:
            cap = float(raw_cap) if raw_cap else None
        except ValueError:
            cap = -1.0
        if cap is not None and not cap > 0:
            return _form_error("The spending limit has to be an amount above 0, or empty for no limit.", back)
        raw_repeats = field("repeats", 6) or "1"
        repeats = int(raw_repeats) if raw_repeats.isascii() and raw_repeats.isdigit() else 0
        if not 1 <= repeats <= pages.MAX_REPEATS:
            return _form_error(f"Runs per case has to be a whole number from 1 to {pages.MAX_REPEATS}.", back)
        # Stop to check when the agent's tools may do harm, or when the
        # scores would say little.
        info = target_info(target, dataset["project"], reader)
        long = sum(1 for c in dataset["cases"] if is_long_expected(c["expected"]))
        text_metric = {"contains", "exact"} & set(form.get("metrics", []))
        warning = pages.long_expected_warning(dataset["name"], long, len(dataset["cases"])) if long and text_metric else None
        checked, ok = field("checked", 1) == "1", field("tools_ok", 1) == "1"
        found = info["abilities"]
        if (found.needs_ok and not ok) or (warning and not checked):
            body = pages.check_page(
                target=info, dataset={"name": dataset["name"], "cases": len(dataset["cases"])},
                fields=[(k, v) for k, vs in form.items() if k not in ("token", "checked", "tools_ok") for v in vs],
                repeats=repeats, cap=cap, warning=warning, token=token, missed=checked,
                back=back + ("&" if "?" in back else "?") + f"agent={quote(target.key)}&repeats={repeats}",
            )
            return _Response(page("Check before you start", "experiments", body, dataset["project"], reader),
                             status=400 if checked else 200)
        name = field("name", 100) or f"{target.name} {time.strftime('%b %d %H:%M')}"

        def start() -> _Response:
            busy = runner.busy()
            if busy is not None:
                return _form_error(f"An eval is already running ({busy.name}). Wait for it, or cancel it, first.",
                                   f"/experiments/{quote(busy.id)}", status=409)
            run = runner.start(
                target=target, dataset=dataset["name"], project=dataset["project"], total=len(dataset["cases"]),
                metrics=metrics, name=name, concurrency=concurrency, max_cost_usd=cap, repeats=repeats,
                may_run=() if not ok else None if found.problems else {t.name for t in found.dangerous},
            )
            return _redirect(f"/experiments/{quote(run.id)}")

        return _Response(b"", then=start)

    def log_in(scope: Scope, form: dict[str, list[str]]) -> _Response:
        assert access is not None
        client = scope.get("client") or ("",)
        next_path = _access.safe_next((form.get("next") or ["/traces"])[0])
        if (wait := access.wait(str(client[0]))) > 0:
            return _Response(_access.login_page(next_path, error=f"Too many wrong tokens. Wait {math.ceil(wait)} "
                                                f"second{'s' if wait > 1 else ''}, then try again."), status=429)
        session = access.enter(str(client[0]), (form.get("access") or [""])[0].strip())
        if session is None:
            return _Response(_access.login_page(next_path, error="That isn't the token."), status=401)
        response = _redirect(next_path)
        response.headers.append((b"set-cookie", _access.set_cookie(
            cookie(scope), session, path=quote(str(scope.get("root_path") or "").rstrip("/"), safe="/"),
            secure=scope.get("scheme") == "https",
        )))
        return response

    def cookie(scope: Scope) -> str:
        return _access.cookie_name((scope.get("server") or (None, None))[1])

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    if runner is not None:
                        await runner.aclose()
                    if live_runs is not None:
                        await live_runs.aclose()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        method = scope.get("method", "GET")
        path = route_path(scope) or "/"  # below the mount point, if mounted
        root = str(scope.get("root_path") or "").rstrip("/")
        request = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        allowed = b"GET, HEAD" if read_only else b"GET, HEAD, POST"
        if not host_ok(request):
            response = _Response("Studio doesn't answer to this host name. Open it at http://127.0.0.1, or start "
                                 "it with the name you use.", status=421, content_type=_TEXT)
        elif access is not None and method == "POST" and path == "/login":
            response = await _post(path, receive, request, lambda _, form: _Response(b"", then=lambda: log_in(scope, form)))
        elif access is not None and path != "/static/studio.css" and path not in _fonts.PATHS and not access.allows(request, cookie(scope)):
            if path == "/health":
                response = _Response(json.dumps({"ok": True}), content_type="application/json")
            else:
                asked = quote(path, safe="/%") + "?" + scope.get("query_string", b"").decode("latin-1")
                next_path = _access.safe_next(asked.rstrip("?")) if method == "GET" else "/traces"
                response = _Response(_access.login_page(next_path), status=401)
        elif method == "POST" and not read_only:
            response = await _post(path, receive, request, respond_post)
        elif method not in ("GET", "HEAD"):
            response = _Response("Studio is read-only." if read_only else "Method not allowed.", status=405,
                                 content_type=_TEXT, headers=[(b"allow", allowed)])
        else:
            query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            try:
                response = await anyio.to_thread.run_sync(respond, path, query)
            except Exception:  # noqa: BLE001 — one bad page mustn't take the app down
                _LOG.exception("Studio page failed: %s", path)
                response = _Response("Studio couldn't render this page; see the server log.", status=500,
                                     content_type=_TEXT)
        if root:
            response = _under(root, response)
        headers = [
            (b"content-type", response.content_type.encode("latin-1")),
            (b"content-length", str(len(response.body)).encode("latin-1")),
            (b"content-security-policy", _CSP.encode("latin-1")),
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
            *([(b"cache-control", b"no-store")] if access is not None and not path.startswith("/static/") else []),
            *response.headers,
        ]
        await send({"type": "http.response.start", "status": response.status, "headers": headers})
        await send({"type": "http.response.body", "body": b"" if method == "HEAD" else response.body})

    return app


async def _post(
    path: str,
    receive: Receive,
    headers: dict[str, str],
    handle: Callable[[str, dict[str, list[str]]], _Response],
) -> _Response:
    """Check and read a form post, then hand it to ``handle``."""
    # A browser says where a request comes from; refuse other sites.
    if headers.get("sec-fetch-site") == "cross-site":
        return _Response("Studio only accepts forms from its own pages.", status=403, content_type=_TEXT)
    origin = headers.get("origin")
    if origin and origin != "null" and urlsplit(origin).netloc.lower() != headers.get("host", "").lower():
        return _Response("Studio only accepts forms from its own pages.", status=403, content_type=_TEXT)
    if headers.get("content-type", "").split(";")[0].strip().lower() != "application/x-www-form-urlencoded":
        return _Response("Studio only accepts its own forms.", status=415, content_type=_TEXT)
    body = b""
    more = True
    while more:
        message = await receive()
        if message["type"] == "http.disconnect":
            return _Response("", status=400, content_type=_TEXT)
        body += message.get("body", b"")
        more = bool(message.get("more_body"))
        if len(body) > MAX_FORM:
            return _Response("That's too much to save at once.", status=413, content_type=_TEXT)
    form = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
    try:
        response = await anyio.to_thread.run_sync(handle, path, form)
        return response.then() if response.then is not None else response
    except Exception:  # noqa: BLE001 — one bad form mustn't take the app down
        _LOG.exception("Studio couldn't save: %s", path)
        return _Response("Studio couldn't save that; see the server log.", status=500, content_type=_TEXT)


def _under(root: str, response: _Response) -> _Response:
    """``response`` from an app mounted at ``root`` (``/studio``, or the
    prefix a proxy strips): its links, forms and redirects point under
    ``root``, where the browser reaches them. Pages and handlers write
    root-relative URLs (``/traces``); this is the one place that adds
    the prefix, so a page can't miss it."""
    prefix = quote(root, safe="/").encode("ascii")  # nothing in it to HTML-escape
    if response.content_type.startswith("text/html"):
        response.body = _ROOT_RELATIVE.sub(lambda m: m[1] + prefix + b"/", response.body)
    response.headers = [
        (key, prefix + value if key == b"location" and value.startswith(b"/") and not value.startswith(b"//")
         else value)
        for key, value in response.headers
    ]
    return response


def _redirect(location: str) -> _Response:
    return _Response(b"", status=303, headers=[(b"location", location.encode("utf-8"))])


def _form_error(message: str, back: str, *, status: int = 400) -> _Response:
    return _Response(pages.form_error(message, back), status=status)


def _host_name(host: str) -> str:
    """``host`` (a ``Host`` header) without its port."""
    host = host.strip().lower()
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _int(value: str | None) -> int | None:
    """``value`` as an integer SQLite can hold; a larger one is the
    largest, which matches nothing."""
    try:
        return min(max(int(value), -(2**63)), 2**63 - 1) if value else None
    except ValueError:
        return None


def _page(value: str | None) -> int:
    return min(max(_int(value) or 0, 0), 10_000_000)


def _live(trace: Mapping[str, Any]) -> int | None:
    """How often a run's page looks for news, in seconds: a long one is
    more work to build. One that stopped reporting might come back."""
    if trace.get("status") != "running":
        return None
    if trace.get("stopped"):
        return 30
    return 2 if len(trace.get("spans") or ()) < 500 else 5


def _run_url(trace_id: str, field: Callable[[str, int], str], **changes: str | None) -> str:
    """A run's address after a form on its page: on the same step, and
    still in the list it was opened from."""
    kept: dict[str, str | None] = {"span": field("span", 80), "list": field("list", 4000), "text": field("text", 10),
                                   **changes}
    clean = {k: v for k, v in kept.items() if v}
    return f"/traces/{quote(trace_id)}" + (f"?{urlencode(clean)}" if clean else "")


def _filters(arg: Callable[[str], str | None]) -> dict[str, Any]:
    """The runs list's parameters, as its links write them back: the
    unknown ones dropped, the defaults left out."""
    start, end = _trends.parse_time(arg("from")), _trends.parse_time(arg("to"))
    given = {
        "q": arg("q"), "agent": arg("agent"), "user": arg("user"), "model": arg("model"),
        "status": arg("status"), "problems": "1" if arg("problems") == "1" else None,
        "unscored": "1" if arg("unscored") == "1" else None,
        "session": arg("session"), "version": _int(arg("version")),
        "range": arg("range") if arg("range") in pages.RANGES and arg("range") != "all" else None,
        "from": arg("from") if start is not None else None, "to": arg("to") if end is not None else None,
        "sort": arg("sort") if arg("sort") in SORTS and arg("sort") != "newest" else None,
        "compare": arg("compare"),
    }
    return {k: v for k, v in given.items() if v not in (None, "")}


def _matching(filters: Mapping[str, Any], project: str | None, win: _trends.Window) -> dict[str, Any]:
    """:func:`_filters` as the store's queries take them."""
    return {
        "project": project, "search": filters.get("q"), "agent": filters.get("agent"), "user": filters.get("user"),
        "model": filters.get("model"), "session": filters.get("session"), "status": filters.get("status"),
        "version": filters.get("version"), "problems": bool(filters.get("problems")),
        "unscored": bool(filters.get("unscored")), "since": win.since, "until": win.until,
    }


def _window(filters: Mapping[str, Any], now: float) -> _trends.Window:
    return _trends.window(filters.get("range") or "all", _trends.parse_time(filters.get("from")),
                          _trends.parse_time(filters.get("to")), now)


def _around(store: StudioStore, trace_id: str, came_from: str | None) -> dict[str, Any] | None:
    """The run's place in the list it was opened from (``came_from``:
    that list's query string)."""
    if not came_from:
        return None
    query = parse_qs(came_from)

    def arg(name: str) -> str | None:
        values = query.get(name)
        return values[0].strip() or None if values else None

    filters = _filters(arg)
    return store.neighbours(trace_id, sort=filters.get("sort", "newest"),
                            **_matching(filters, arg("project"), _window(filters, time.time())))


def _traces(
    store: StudioStore,
    query: dict[str, list[str]],
    arg: Callable[[str], str | None],
    project: str | None,
    labels: dict[str, str],
) -> tuple[str, int | None]:
    """The runs list, and how often it looks for news."""
    now = time.time()
    filters = _filters(arg)
    win = _window(filters, now)
    data = store.list_traces(
        sort=filters.get("sort", "newest"), limit=PAGE_SIZE, offset=_page(arg("page")) * PAGE_SIZE,
        edges=_trends.cutter(win, now), previous=win.previous, **_matching(filters, project, win),
    )
    if not data["total"] and not filters and not store.projects():
        return pages.empty_db(str(store.path.absolute()), exists=True), None
    picking = None
    if filters.get("compare") not in (None, "pick"):
        first = store.get_trace(filters["compare"], contents=False)
        if first is not None:
            picking = {"trace": first, "same": store.same_input(first)}
        else:
            filters["compare"] = "pick"
    body = pages.traces_page(
        data, filters=filters, options=store.filter_options(project), project=project, page_size=PAGE_SIZE,
        agent_labels=labels, window=win, picking=picking, shapes=store.shapes([t["trace_id"] for t in data["traces"]]),
    )
    running = any(t["status"] == "running" and not t["stopped"] for t in data["traces"])
    return body, 5 if running and not data["offset"] else None
