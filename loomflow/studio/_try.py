"""The web app's routes that run an agent: ``/try`` and
``/traces/{id}/rerun``. Only agents Studio was started with run here;
from the page come a message, instructions, a model name and settings,
never code, import paths or tools.

Methods return an :class:`Answer`; :mod:`loomflow.studio.web` puts it in
a page and has already checked a post's origin and form token.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import anyio.from_thread

from . import _evals, _state
from . import _pages_try as pages
from ._catalog import describe_agent
from ._html import e, first_line, fmt_ts, href, plural
from ._live import (
    DEFAULT_LIMIT,
    SESSION,
    THROWAWAY,
    Busy,
    Conversation,
    Live,
    changes_between,
)
from ._store import StudioStore

MAX_MESSAGE = 1_000_000
_CUT = re.compile(r"… \[\d+ more characters\]\Z")
_CHANGED = "changed:"
_MAX_CHANGED = 10
"""Changed versions kept to run evals on."""

Field = Callable[[str, int], str]
Arg = Callable[[str], str | None]


@dataclass
class Answer:
    """A page (``body``), or somewhere to go (``goto``)."""

    title: str = ""
    body: str = ""
    status: int = 200
    goto: str | None = None
    active: str = "agents"
    project: str | None = None
    live: int | None = None
    # Whether a browser without scripts reloads a live page.
    reload: bool = True
    # Runs on the event loop; its answer is the one sent.
    then: Callable[[], Answer] | None = None


@dataclass
class Settings:
    """What a form asked for."""

    ask_all: bool
    limit: float | None
    error: str | None = None


def _settings(field: Field) -> Settings:
    raw = field("limit", 20).lstrip("$").strip()
    ask_all = field("ask_all", 1) == "1"
    if not raw:
        return Settings(ask_all, None)
    try:
        limit = float(raw)
    except ValueError:
        limit = -1.0
    if not (limit > 0 and math.isfinite(limit)):
        return Settings(ask_all, None, "The spending limit has to be an amount above 0, or empty for no limit.")
    return Settings(ask_all, limit)


def _lines(text: str) -> str:
    """Text from a form, with the line ends it had on the server."""
    return text.replace("\r\n", "\n").strip()


def _model_name(agent: Any) -> str:
    return str(getattr(agent.model, "name", "") or "")


class Try:
    """The routes, over the app's conversations and its eval runner."""

    def __init__(self, live: Live, runner: _evals.Runner, token: str) -> None:
        self.live = live
        self.runner = runner
        self.token = token

    # ---- what the pages say about an agent ------------------------------

    def _about(self, target: _evals.Target, agent: Any = None) -> dict[str, Any]:
        agent = agent if agent is not None else target.agent
        found = anyio.from_thread.run(_evals.abilities, agent)
        handler = getattr(agent, "_approval_handler", None)
        own = handler is not None and not getattr(handler, "_loomflow_pauses_run", False)
        return {"key": target.key, "name": target.name, "tools": pages.tools_html(target.name, found, own_handler=own)}

    def loadable(self, store: StudioStore | None) -> list[dict[str, Any]]:
        """The loaded agents with no recorded run."""
        seen = {a["agent_key"] for a in store.list_agents(None)} if store is not None else set()
        return [{"key": t.key, "name": t.name} for t in self.live.targets.values() if t.key not in seen]

    def _project(self, target: _evals.Target, store: StudioStore | None) -> str:
        """Where a run from the chat is recorded: with the agent's other
        runs, else where its module says, else with the latest runs."""
        agents = store.list_agents(None) if store is not None else []
        for agent in agents:
            if agent["agent_key"] == target.key:
                return str(agent["project"])
        chosen = _state.get_global() or _state.settings_from_env()
        if chosen is not None and chosen.project:
            return chosen.project
        return str(agents[0]["project"]) if agents else _state.default_project()

    # ---- GET -----------------------------------------------------------

    def page(self, path: str, arg: Arg) -> Answer | None:
        """The answer to ``GET path``, or ``None`` when it isn't ours."""
        if path == "/try":
            wanted = arg("agent")
            target = self.live.targets.get(wanted) if wanted else next(iter(self.live.targets.values()))
            if target is None:
                return self._not_loaded(wanted or "")
            return self._start_page(target, {"limit": f"{DEFAULT_LIMIT:.2f}"})
        # A page that answered a post is fetched again from its own address.
        if match := re.fullmatch(r"/try/([a-z0-9]{1,40})(?:/messages)?", path):
            conversation = self.live.conversations.get(match[1])
            return self._ended(match[1]) if conversation is None else self._conversation(conversation)
        return None

    def _start_page(self, target: _evals.Target, values: Mapping[str, Any], error: str | None = None) -> Answer:
        others = [{"key": t.key, "name": t.name} for t in self.live.targets.values() if t is not target]
        body = pages.start_page(self._about(target), others=others, values=values, token=self.token, error=error)
        return Answer(f"Try {target.name}", body, status=400 if error else 200)

    @staticmethod
    def _not_loaded(name: str) -> Answer:
        return Answer("Not loaded", pages.cannot_run_page("This agent isn't loaded", (
            f"Studio can only run the agents it was started with, and {e(name) or 'this one'} isn't one of them. Start it "
            'with <span class="mono">loom studio --agent module:agent</span>, naming the agent in your code.')), status=404)

    @staticmethod
    def _ended(conversation_id: str) -> Answer:
        return Answer("Conversation ended", pages.cannot_run_page("This conversation has ended", (
            "A conversation lasts until you start a new one or Studio stops. Its runs are still recorded: "
            f'<a href="/threads/{e(quote(SESSION + conversation_id))}">see what was said</a>, or '
            '<a href="/try">start a new one</a>.')), status=404)

    def _conversation(self, c: Conversation, *, said: str = "", error: str | None = None, status: int = 200) -> Answer:
        versions = None
        if c.changed:
            versions = {"old": c.target.agent._own_instructions, "new": c.agent._own_instructions,
                        "old_model": _model_name(c.target.agent), "new_model": _model_name(c.agent)}
        if c.tools is None:
            c.tools = str(self._about(c.target, c.agent)["tools"])
        body = pages.conversation_page(c, token=self.token, tools=c.tools, said=said, error=error, versions=versions)
        last = c.last
        waiting = last is not None and last.running and bool(last.waiting)
        title = f"Run again: {first_line(c.turns[0].message, 50)}" if c.rerun_of and c.turns else f"Try {c.target.name}"
        return Answer(title, body, status=status, active="traces" if c.rerun_of else "agents", project=c.project,
                      live=1 if c.running else None, reload=not waiting and not said)

    # ---- a recorded run, again ------------------------------------------

    def rerun_page(self, trace: Mapping[str, Any], store: StudioStore, arg: Arg) -> Answer:
        target = self.live.targets.get(trace.get("agent_key") or "")
        if target is None:
            return self._not_loaded(str(trace.get("name") or ""))
        agent, like = target.agent, self.live.conversations.get(arg("like") or "")
        shown = like.agent if like is not None and like.target is target else agent
        return self._rerun_form(trace, store, target, {
            "message": self._recorded(trace, store)[0], "ask_all": True, "limit": f"{DEFAULT_LIMIT:.2f}",
            "instructions": shown._own_instructions, "model": _model_name(shown),
        }, change=arg("change") == "1")

    @staticmethod
    def _recorded(trace: Mapping[str, Any], store: StudioStore) -> tuple[str, str | None]:
        """The run's message, and why it may not be the whole one."""
        root = next((s for s in trace["spans"] if s["parent_id"] is None and s["kind"] == "agent"), None)
        content = store.span_contents(trace["trace_id"], [root["span_id"]]).get(root["span_id"], {}) if root else {}
        text = content.get("input")
        if not isinstance(text, str) or not text:
            return "", "The run's message wasn't recorded. Write it here."
        if _CUT.search(text):
            return _CUT.sub("", text), ("Studio keeps the first 32,000 characters of a message, and this one was longer. "
                                        "Add the rest, or run it as it is.")
        chosen = _state.get_global() or _state.settings_from_env()
        if chosen is not None and chosen.redact is not None:
            return text, ("Your app removes private text before Studio records it, so this may not be the message "
                          "word for word. Put back what matters.")
        return text, None

    def _rerun_form(
        self, trace: Mapping[str, Any], store: StudioStore, target: _evals.Target, values: Mapping[str, Any], *,
        change: bool, error: str | None = None, status: int | None = None,
    ) -> Answer:
        why_edit = self._recorded(trace, store)[1]
        notes = [why_edit] if why_edit else []
        version = trace.get("agent_version")
        recorded = store.version_definition(trace["project"], trace["agent_key"], version) if version else None
        now = anyio.from_thread.run(describe_agent, target.agent)["definition"]
        if changes := changes_between(recorded, now):
            notes.append(f"The agent Studio loaded isn't the version that made this run (v{version}): {changes} "
                         "So a different answer may come from that.")
        session = trace.get("session_id")
        if session and (earlier := store.earlier_turns(trace)):
            notes.append(f"This was message {earlier + 1} of a conversation. The new run starts without the "
                         f"{'message' if earlier == 1 else plural(earlier, 'message')} before it.")
        if trace.get("user_id") and not str(trace["user_id"]).startswith(THROWAWAY):
            notes.append(f"It ran for the user {trace['user_id']}. The new run uses a throwaway user, erased afterwards, "
                         "so it doesn't have what the agent remembers of them.")
        named = bool(getattr(target.agent, "name", None))
        body = pages.rerun_page(
            trace, self._about(target), values=values, notes=notes, editable=why_edit is not None, change=change,
            named=named, sections=bool(target.agent._added_instructions()), token=self.token, error=error,
        )
        return Answer("Run again", body, status=status or (400 if error else 200), active="traces", project=trace["project"])

    def rerun(self, trace: Mapping[str, Any], store: StudioStore, field: Field) -> Answer:
        target = self.live.targets.get(trace.get("agent_key") or "")
        if target is None:
            return self._not_loaded(str(trace.get("name") or ""))
        recorded, may_edit = self._recorded(trace, store)
        message = _lines(field("message", MAX_MESSAGE)) if may_edit else recorded
        agent = target.agent
        # Missing fields (an agent without a name) change nothing.
        instructions = _lines(field("instructions", MAX_MESSAGE)) if getattr(agent, "name", None) else ""
        model = field("model", 200) if getattr(agent, "name", None) else ""
        settings = _settings(field)
        values = {"message": message, "ask_all": settings.ask_all, "limit": field("limit", 20),
                  "instructions": instructions, "model": model}
        change: dict[str, Any] = {}
        if getattr(agent, "name", None):
            if instructions != _lines(agent._own_instructions):
                change["instructions"] = instructions
            if model and model != _model_name(agent):
                change["model"] = model

        def again(error: str, status: int = 400) -> Answer:
            return self._rerun_form(trace, store, target, values, change=bool(change), error=error, status=status)

        if not message:
            return again("Write the message to send.")
        if settings.error:
            return again(settings.error)
        version = agent
        if change:
            try:
                _evals.check_model_name(change.get("model", ""))
                version = agent.variant(**change)
            except Exception as exc:  # noqa: BLE001 — a model name that can't be used is theirs to fix
                return again(f"The model {model!r} can't be used: {exc}")
        full = again("Studio is running as many agents as it may at once. Stop one, or wait for one to finish.", 409)

        def start() -> Answer:
            try:
                conversation = self.live.open(
                    target, project=trace["project"], ask_all=settings.ask_all, limit=settings.limit, agent=version,
                    rerun_of=trace["trace_id"], changed=tuple(change),
                )
                self.live.say(conversation, message)
            except Busy:
                return full
            return Answer(goto=f"/try/{conversation.id}")

        return Answer(then=start)

    # ---- POST ----------------------------------------------------------

    def post(self, path: str, field: Field, store: StudioStore | None) -> Answer | None:
        if path == "/try":
            return self._open(field, store)
        match = re.fullmatch(r"/try/([a-z0-9]{1,40})/(?:(messages|stop|end|evaluate)|approvals/([a-z0-9]{1,40}))", path)
        if match is None:
            return None
        conversation = self.live.conversations.get(match[1])
        if conversation is None:
            return self._ended(match[1])
        if match[3]:
            return self._answer(conversation, match[3], field)
        if match[2] == "messages":
            return self._say(conversation, field)
        here = f"/try/{conversation.id}"
        if match[2] == "stop":
            number = field("turn", 10)

            def stop() -> Answer:
                # A late click must not stop the next message's run.
                last = conversation.last
                if last is not None and str(last.number) == number:
                    self.live.stop(last)
                return Answer(goto=here)

            return Answer(then=stop)
        if match[2] == "end":
            def end() -> Answer:
                self.live.end(conversation)
                return Answer(goto=f"/try?agent={quote(conversation.target.key)}")

            return Answer(then=end)
        return self._evaluate(conversation)

    def _open(self, field: Field, store: StudioStore | None) -> Answer:
        target = self.live.targets.get(field("agent", 400))
        if target is None:
            return self._not_loaded(field("agent", 400))
        settings = _settings(field)
        message, user = _lines(field("message", MAX_MESSAGE)), field("user", 200)
        values = {"message": message, "user": user, "ask_all": settings.ask_all, "limit": field("limit", 20)}
        if not message:
            return self._start_page(target, values, "Write a message first.")
        if settings.error:
            return self._start_page(target, values, settings.error)
        if user.startswith(THROWAWAY):
            return self._start_page(target, {**values, "user": ""}, f"User IDs that start with {THROWAWAY} are Studio's own. "
                                    "Leave the field empty for a throwaway user.")
        project = self._project(target, store)
        full = self._start_page(target, values, "Studio is running as many agents as it may at once. Stop one, or wait for "
                                "one to finish.")
        full.status = 409

        def start() -> Answer:
            try:
                conversation = self.live.open(target, project=project, user_id=user or None, ask_all=settings.ask_all,
                                              limit=settings.limit)
                self.live.say(conversation, message)
            except Busy:
                return full
            return Answer(goto=f"/try/{conversation.id}")

        return Answer(then=start)

    def _say(self, conversation: Conversation, field: Field) -> Answer:
        message, turn = _lines(field("message", MAX_MESSAGE)), field("turn", 10)
        if conversation.rerun_of:
            return self._conversation(conversation, status=409)
        if not message:
            return self._conversation(conversation, error="Write a message first.", status=400)

        def refused(why: str) -> Answer:
            return self._conversation(conversation, said=message, error=why, status=409)

        # Made here: pages are made in a worker thread, not on the loop.
        moved = refused("This conversation went on in another tab. Read what was said, then send yours if it still fits.")
        busy = refused("The agent is still working on the last message. Yours is kept here: send it when it's done.")

        def start() -> Answer:
            if turn != str(len(conversation.turns)):
                return moved
            try:
                self.live.say(conversation, message)
            except Busy:
                return busy
            return Answer(goto=f"/try/{conversation.id}")

        return Answer(then=start)

    def _answer(self, conversation: Conversation, approval_id: str, field: Field) -> Answer:
        decision, reason = field("decision", 20), field("reason", 500)
        here = f"/try/{conversation.id}"
        if decision not in ("approve", "approve_rest", "refuse"):
            return Answer("Not answered", pages.cannot_run_page("Nothing was answered", (
                f'Choose Approve or Refuse. <a href="{here}">Go back</a>')), status=400)

        def settle() -> Answer:
            for turn in conversation.turns:
                before = next((a.state for a in turn.approvals if a.id == approval_id), None)
                if before is None:
                    continue
                approval = self.live.answer(turn, approval_id, decision, reason)  # type: ignore[arg-type]
                assert approval is not None
                wanted = "refused" if decision == "refuse" else "approved"
                if before == "waiting" or before == wanted:
                    return Answer(goto=here)
                what = {"approved": "It was already approved, so it ran.", "refused": "It was already refused, so it didn't run.",
                        "expired": "Nobody answered in time, so it didn't run.",
                        "stopped": "The run was stopped before you answered, so it didn't run."}[before]
                return Answer("Already settled", pages.cannot_run_page("Your answer came too late", (
                    f'{what} <a href="{here}">Back to the conversation</a>')), status=409)
            return Answer("Not found", pages.cannot_run_page("There's no such request", (
                f'This conversation has no tool call waiting under that number. <a href="{here}">Go back</a>')), status=404)

        return Answer(then=settle)

    def _evaluate(self, conversation: Conversation) -> Answer:
        """Let the eval form run this changed version."""
        if not conversation.changed:
            return Answer(goto=f"/evals/new?agent={quote(conversation.target.key)}")
        key = _CHANGED + conversation.id
        what = " and ".join(conversation.changed)

        def keep() -> Answer:
            targets = self.runner.targets
            changed = [k for k in targets if k.startswith(_CHANGED) and k != key]
            for old in changed[:max(len(changed) - _MAX_CHANGED + 1, 0)]:
                del targets[old]
            targets[key] = _evals.Target(key=key, name=f"{conversation.target.name} (your {what})", spec=None,
                                         agent=conversation.agent, changed=", ".join(conversation.changed))
            return Answer(goto=f"/evals/new?agent={quote(key)}")

        return Answer(then=keep)


def _changed(metadata: Mapping[str, Any] | None) -> str:
    """``other instructions and model``, or ``""`` for the same agent."""
    what = (metadata or {}).get("studio.changed")
    return f"other {e(str(what).replace(', ', ' and '))}" if what else ""


def rerun_note(trace: Mapping[str, Any], again: Sequence[Mapping[str, Any]]) -> str:
    """What a run's page says of the run it repeats (metadata
    ``studio.rerun_of``), and of the runs that repeat it."""
    here, parts = trace["trace_id"], []
    if original := (trace.get("metadata") or {}).get("studio.rerun_of"):
        changed = _changed(trace["metadata"])
        parts.append(f'<p>This is <a href="{href("/traces/" + quote(str(original)))}">an earlier run</a> run again'
                     f'{f" with {changed}" if changed else ""}. <a href="{href("/compare", a=original, b=here)}">Compare the two</a></p>')
    if again:
        links = ", ".join(
            f'<a href="{href("/compare", a=here, b=r["trace_id"])}">{e(fmt_ts(r["started_at"]))}'
            f'{" with " + _changed(r["metadata"]) if _changed(r["metadata"]) else ""}</a>' for r in again)
        parts.append(f"<p>Run again {plural(len(again), 'time')}. Compare with the run of {links}</p>")
    return f'<div class="soft try-small">{"".join(parts)}</div>' if parts else ""
