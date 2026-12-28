"""How Studio shows recorded runs: the list, one run, conversations,
two runs compared, and agents. The databases are written by hand."""

from __future__ import annotations

import html
import json
import random
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlencode

import pytest

from loomflow.studio import _markdown, _show, _trends
from loomflow.studio._store import StudioStore
from loomflow.studio.web import create_app

pytestmark = pytest.mark.anyio

NOW = time.time()
LIVE: dict[str, Any] = {"status": "running", "ended_at": None, "duration_ms": None}


class Db:
    """A Studio file to fill, and the app that shows it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.store = StudioStore(path)
        self.conn = self.store.writer()
        self.store.prepare_search(self.conn)
        self.app = create_app(path)
        self.count = 0

    def run(self, spans: Sequence[Mapping[str, Any]] = (), **fields: Any) -> str:
        self.count += 1
        trace_id = f"{self.count:032x}"
        started = fields.pop("started_at", NOW - 1000 + self.count)
        row = {
            "trace_id": trace_id, "run_id": None, "project": "shop", "name": "support", "kind": "agent",
            "status": "ok", "started_at": started, "ended_at": started + 1, "duration_ms": 1000.0,
            "input": "hello", "output": "hi", "error": None, "user_id": "ana", "session_id": None, "model": "m-1",
            "agent_key": "support", "agent_version": 1, "tokens_in": 10, "tokens_out": 5, "cost_usd": 0.01,
            "tags": None, "metadata": None, "experiment_id": None, "case_key": None, "cached_tokens": 0,
            "tool_errors": 0, "steps": len(spans), "heartbeat_at": started, **fields,
        }
        steps = [
            {
                "span_id": s["id"], "trace_id": trace_id, "parent_id": s.get("parent"), "name": s.get("name", "step"),
                "kind": s.get("kind", "tool"), "run_id": None, "started_at": s.get("at", started + i / 100),
                "ended_at": s.get("end", started + 1), "duration_ms": s.get("ms", 1000.0),
                "status": s.get("status", "ok"), "error": s.get("error"), "attributes": s.get("attributes") or {},
                "content": s.get("content") or {},
            }
            for i, s in enumerate(spans)
        ]
        with self.conn:
            self.store.write_trace(self.conn, row, steps, [])
        return trace_id

    def sql(self, statement: str, *args: Any) -> list[tuple[Any, ...]]:
        with self.conn:
            return [tuple(r) for r in self.conn.execute(statement, args).fetchall()]

    def score(self, trace_id: str, key: str, score: float, source: str) -> None:
        with self.conn:
            self.store.add_score(self.conn, {"trace_id": trace_id, "key": key, "score": score, "source": source})

    async def ask(
        self, url: str, form: Mapping[str, str] | None = None, app: Any = None
    ) -> tuple[int, dict[str, str], str]:
        path, _, query = url.partition("?")
        headers = [(b"host", b"127.0.0.1:7631")]
        if form is not None:
            headers.append((b"content-type", b"application/x-www-form-urlencoded"))
        out: dict[str, Any] = {}

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": urlencode(form or {}).encode(), "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                out["status"] = message["status"]
                out["headers"] = {k.decode(): v.decode() for k, v in message["headers"]}
            else:
                out["body"] = out.get("body", b"") + message.get("body", b"")

        scope = {"type": "http", "method": "GET" if form is None else "POST", "path": unquote(path),
                 "raw_path": path.encode(), "query_string": query.encode(), "headers": headers}
        await (app or self.app)(scope, receive, send)
        return out["status"], out["headers"], out["body"].decode(errors="replace")

    async def page(self, url: str) -> str:
        status, _, body = await self.ask(url)
        assert status == 200, (url, _text(body)[:300])
        return body

    async def post(self, page: str, url: str, **form: str) -> tuple[int, dict[str, str], str]:
        """Send ``form`` with the token of ``page``'s own forms."""
        found = re.search(r'name="token" value="([^"]+)"', await self.page(page))
        assert found is not None
        return await self.ask(url, {"token": found[1], **form})


@pytest.fixture
def db(tmp_path: Path) -> Any:
    made = Db(tmp_path / "studio.db")
    yield made
    made.conn.close()


def _text(body: str) -> str:
    """What the main part of a page says."""
    main = body[body.index("<main") :] if "<main" in body else body
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", main))).strip()


def _listed(body: str) -> list[str]:
    """The ids of the runs in the list, in order."""
    found = re.search(r'<table class="runs.*?<tbody.*?>(.*?)</tbody>', body, re.S)
    return re.findall(r'class="c-input"[^>]*>.*?<a href="/traces/([0-9a-f]{32})', found[1]) if found else []


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------


async def test_sorting_keeps_the_filters(db: Db) -> None:
    a = db.run(duration_ms=50.0, cost_usd=0.3, tokens_in=5)
    b = db.run(duration_ms=900.0, cost_usd=0.1, tokens_in=99)
    c = db.run(duration_ms=300.0, cost_usd=0.2, tokens_in=50)
    db.run(duration_ms=9999.0, agent_key="other")
    assert _listed(await db.page("/traces?agent=support")) == [c, b, a]
    for sort, order in {
        "oldest": [a, b, c], "slowest": [b, c, a], "fastest": [a, c, b], "costliest": [a, c, b],
        "cheapest": [b, c, a], "most-tokens": [b, c, a], "fewest-tokens": [a, c, b], "nonsense": [c, b, a],
    }.items():
        body = await db.page(f"/traces?agent=support&sort={sort}")
        assert _listed(body) == order, sort
        assert "agent=support&amp;" in body  # the column headings' links


async def test_a_failed_tool_call_shows_on_a_run_that_ended_ok(db: Db) -> None:
    db.run()
    bad = db.run(tool_errors=1)
    text = _text(await db.page("/traces"))
    assert "1 with failed tool calls" in text and "tool failed" in text
    assert _listed(await db.page("/traces?problems=1")) == [bad]
    assert _listed(await db.page("/traces?status=tool-errors")) == [bad]


async def test_running_and_stopped_runs(db: Db) -> None:
    now = time.time()
    old = db.run(**LIVE, started_at=now - 3700, heartbeat_at=None)
    stopped = db.run(**LIVE, started_at=now - 80, heartbeat_at=now - 31)
    running = db.run(**LIVE, started_at=now - 70, heartbeat_at=now - 2)
    young = db.run(**LIVE, started_at=now - 60, heartbeat_at=None)
    assert _listed(await db.page("/traces?status=stopped")) == [stopped, old]
    assert _listed(await db.page("/traces?problems=1")) == [stopped, old]
    assert _listed(await db.page("/traces?status=running")) == [young, running]


async def test_totals_are_of_every_run_not_the_newest_1000(db: Db) -> None:
    with db.conn:
        db.conn.executemany(
            "INSERT INTO traces (trace_id, project, name, kind, status, started_at, duration_ms)"
            " VALUES (?, 'shop', 'a', 'agent', 'ok', ?, ?)",
            [(f"{i:032x}", NOW - 5000 + i, 10.0 if i < 1500 else 9000.0) for i in range(2500)],
        )
    found = db.store.list_traces(limit=50)
    assert (found["total"], found["median_ms"], found["p95_ms"]) == (2500, 10.0, 9000.0)


async def test_the_user_filter_reaches_every_user(db: Db) -> None:
    """The menu offers 200; past them a name can be typed."""
    for i in range(230):
        db.run(user_id=f"user-{i:03}")
    assert len(_listed(await db.page("/traces?user=user-229"))) == 1
    assert len(_listed(await db.page("/traces?user=user-22"))) == 10  # a part of ten names
    assert _listed(await db.page("/traces?user=user%25")) == []  # % stands for itself


@pytest.mark.parametrize("page", ["99", "9" * 40, "-1", "0", "x"])
async def test_a_page_number_that_isnt_there(db: Db, page: str) -> None:
    for _ in range(3):
        db.run()
    assert len(_listed(await db.page(f"/traces?page={page}"))) == 3


async def test_search_finds_chinese_and_japanese_inside_a_sentence(db: Db) -> None:
    kettle = db.run(input="20日前に買ったやかんを返品できますか")
    db.run(input="nothing here")
    for term, expected in {"返品": [kettle], "やかん": [kettle], "払戻": []}.items():
        assert _listed(await db.page(f"/traces?q={quote(term)}")) == expected, term


async def test_search_without_an_index_takes_wildcards_as_text(db: Db) -> None:
    coupon = db.run(input="a 50%_off coupon")
    db.run(input="a 50 euro note")
    db.sql("UPDATE meta SET value = 'off' WHERE key = 'search'")
    assert _listed(await db.page(f"/traces?q={quote('50%_off')}")) == [coupon]
    assert _listed(await db.page(f"/traces?q={quote('5%o')}")) == []


async def test_trends_say_how_the_period_before_was(db: Db) -> None:
    now = time.time()
    for i in range(20):
        db.run(started_at=now - 3600 * (1 + i), status="error" if i < 5 else "ok")
        db.run(started_at=now - 3600 * (25 + i), status="error" if i < 1 else "ok")
    body = await db.page("/traces?range=24h")
    text = _text(body)
    assert re.search(r"25\.0% ?, up from 5\.0%", text) and "As a table" in text
    # The bars of runs lead to those runs, each to its own.
    svg = body[body.index("<svg", body.index("trend-cols")) :]
    links = [html.unescape(u) for u in re.findall(r'<a [^>]*href="([^"]+)"', svg[: svg.index("</svg>")])]
    seen = [run for link in links for run in _listed(await db.page(link))]
    assert len(seen) == len(set(seen)) == 20


def test_trend_bars_are_local_days() -> None:
    start, end = datetime(2026, 3, 1, 15, 30).timestamp(), datetime(2026, 3, 9, 9, 0).timestamp()
    cuts = _trends.edges(start, end)
    days = [datetime.fromtimestamp(c) for c in cuts[1:-1]]
    assert len(days) >= 7 and all((d.hour, d.minute) == (0, 0) for d in days)
    assert all(b.date() - a.date() == timedelta(days=1) for a, b in zip(days, days[1:], strict=False))
    assert cuts[0] <= start and cuts[-1] >= end


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def _model(span_id: str, parent: str, attributes: Mapping[str, Any] | None = None, **content: Any) -> dict[str, Any]:
    return {
        "id": span_id, "parent": parent, "kind": "model", "name": "chat m-1", "content": content,
        "attributes": {"model": "m-1", "gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 7,
                       "cost_usd": 0.02, **(attributes or {})},
    }


def _shipping(db: Db, **fields: Any) -> str:
    """An agent that asks for a tool twice; the second call fails."""
    return db.run([
        {"id": "root", "kind": "agent", "name": "support", "content": {"input": "hello", "output": "**hi**"}},
        {"id": "t1", "parent": "root", "kind": "turn", "name": "turn 1"},
        _model("m1", "t1", messages=[{"role": "system", "content": "Be kind. " * 200},
                                     {"role": "user", "content": "hello"}],
               reply="", reasoning="Check both.",
               tool_calls=[{"tool": "ship", "args": {"to": "NO"}}, {"tool": "ship", "args": {"to": "SE"}}]),
        {"id": "a1", "parent": "t1", "name": "ship", "content": {"args": {"to": "NO"}, "result": '{"days":3}'}},
        {"id": "a2", "parent": "t1", "name": "ship", "status": "error", "error": "KeyError",
         "content": {"args": {"to": "SE"}, "error": "KeyError: 'SE'", "traceback": "Traceback\n  File x.py"}},
        _model("m2", "root", reply="Hi", messages=[]),
    ], tool_errors=1, **fields)


def _detail(body: str) -> str:
    return _text(body[body.index('id="detail"') - 40 :])


async def test_a_model_call_shows_its_reply_first_and_each_result_by_its_call(db: Db) -> None:
    trace = _shipping(db)
    detail = _detail(await db.page(f"/traces/{trace}?span=m1"))
    assert detail.index("Tools it called") < detail.index("Messages sent (2)")
    places = [detail.index(x) for x in ('ship(to="NO")', '"days": 3', 'ship(to="SE")', "KeyError: 'SE'")]
    assert places == sorted(places)
    assert "1,800 characters" in detail and "Reasoning" in detail
    failed = _detail(await db.page(f"/traces/{trace}?span=a2"))
    assert "KeyError: 'SE'" in failed and "File x.py" in failed


async def test_parents_sum_their_steps_and_the_first_problem_is_linked(db: Db) -> None:
    body = await db.page(f"/traces/{_shipping(db)}")
    rows = re.findall(r'tl-tokens">([^<]*)<', body)
    assert "214" in rows and rows.count("107") == 2  # the run; both model calls (a turn has no row)
    assert "$0.040" in _text(body)
    assert "1 tool call failed, though the run ended ok" in _text(body)
    assert re.search(r'<a href="[^"]*span=a2[^"]*">Go to the first problem', body)


async def test_what_newer_recordings_add_to_a_model_call(db: Db) -> None:
    said = [{"role": "system", "content": "first"}, {"role": "user", "content": "second"},
            {"role": "user", "content": "the last one"}]
    trace = db.run([{"id": "r", "kind": "agent"}, _model(
        "m", "r", {"ttft_ms": 812.0, "attempts": 3, "settings": {"temperature": 0.25}},
        messages=said, messages_total=15, messages_omitted=12, messages_head=2, reply="ok",
    )])
    for url in (f"/traces/{trace}?span=m", f"/traces/{trace}?view=all"):
        text = _text(await db.page(url))
        assert text.index("second") < text.index("12 earlier messages not kept") < text.index("the last one")
        assert "Messages sent (15)" in text and "0.25" in text
    detail = _detail(await db.page(f"/traces/{trace}?span=m"))
    assert "First word after 812 ms" in detail and "Attempts 3" in detail


def test_messages_the_call_before_had_are_counted_not_repeated() -> None:
    def said(n: int) -> list[dict[str, Any]]:
        return [{"role": "user", "content": f"message {i}."} for i in range(n)]

    def cut(n: int) -> dict[str, Any]:  # the 2 first and 3 last of ``n``
        return {"messages": said(n)[:2] + said(n)[-3:], "messages_head": 2, "messages_omitted": n - 5}

    view = _show.View(whole=True)
    grown = _show.messages_html({"messages": said(6)}, view, before={"messages": said(4)})
    assert "The 4 messages the call before had" in grown and "message 4." in grown and "message 3." not in grown
    long = _show.messages_html(cut(22), view, before=cut(20))
    assert "The 20 messages the call before had" in long
    assert "message 20." in long and "message 21." in long and "message 19." not in long
    rewritten = _show.messages_html({"messages": [{"role": "user", "content": "a summary"}]}, view,
                                    before={"messages": said(9)})
    assert "a summary" in rewritten and "call before" not in rewritten


async def test_the_whole_run_on_one_page(db: Db) -> None:
    body = await db.page(f"/traces/{_shipping(db)}?view=all")
    text = _text(body)
    assert len(re.findall(r'<section class="step[ "]', body)) == 6
    assert ("Be kind. " * 200).strip() in text  # nothing folded
    assert "Check both." in text and "File x.py" in text and "KeyError: 'SE'" in text


async def test_a_run_going_on_is_followed_until_it_ends(db: Db) -> None:
    now = time.time()
    trace = db.run([{"id": "r", "kind": "agent", "status": "running", "end": None, "ms": None}],
                   **LIVE, started_at=now - 12, heartbeat_at=now)
    live = r'<main[^>]* data-live="\d+"'
    reload = r'<noscript><meta http-equiv="refresh"'
    body = await db.page(f"/traces/{trace}")
    assert re.search(r"Running for 1[2-9] s", _text(body))
    assert re.search(live, body) and re.search(reload, body)

    db.sql("UPDATE traces SET heartbeat_at = ?", now - 40)
    body = await db.page(f"/traces/{trace}")
    assert "Stopped reporting." in _text(body) and "Running for" not in body
    assert ' data-live="30"' in body  # looked at now and then: a paused process may go on

    db.sql("UPDATE traces SET status = 'ok', duration_ms = 5, heartbeat_at = ?", now)
    body = await db.page(f"/traces/{trace}")
    assert "Running for" not in body and "Stopped reporting" not in body
    assert not re.search(live, body) and not re.search(reload, body)


async def test_a_dataset_case_starts_from_the_whole_text(db: Db) -> None:
    """The run's own row keeps only the first 2,000 characters."""
    question, answer = "why " * 900, "because " * 900
    trace = db.run([{"id": "r", "kind": "agent", "content": {"input": question, "output": answer}},
                    {"id": "x", "parent": "r"}], input=question[:2000], output=answer[:2000])
    body = await db.page(f"/traces/{trace}?span=x")
    assert re.findall(r"<textarea[^>]*>([^<]*)</textarea>", body) == [question, answer]
    assert "Keep only the few words an answer must have" in _text(body)


async def test_a_reply_can_be_read_as_plain_text(db: Db) -> None:
    trace = db.run([{"id": "r", "kind": "agent", "content": {"output": "**bold** <i>x</i>"}}])
    body = await db.page(f"/traces/{trace}")
    assert "<strong>bold</strong> &lt;i&gt;x&lt;/i&gt;" in body and "Show plain text" in body
    assert "**bold** &lt;i&gt;x&lt;/i&gt;" in await db.page(f"/traces/{trace}?text=plain")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


async def test_scoring_goes_through_the_list_it_was_opened_from(db: Db) -> None:
    first, second, third = db.run(), db.run(), db.run()
    db.run(user_id="bo")
    listed = "user=ana&unscored=1"
    page = f"/traces/{third}?list={quote(listed, safe='')}"
    assert "1 of 3 in your list" in _text(await db.page(page))
    # Once scored, ``third`` is out of that list and still knows what's next.
    status, headers, _ = await db.post(page, f"/traces/{third}/scores", key="review", verdict="good", list=listed,
                                       then="next")
    assert status == 303 and headers["location"].startswith(f"/traces/{second}?")
    body = await db.page(headers["location"])
    assert "This is the next run." in body and "1 of 2 in your list" in _text(body)
    assert re.search(rf'<a href="/traces/{first}\?[^"]*"[^>]*>Next run', body)
    assert re.search(r'name="then" value="next" checked', body)


async def test_scoring_keeps_the_step_and_replaces_the_page_s_own_score(db: Db) -> None:
    trace = _shipping(db)
    db.score(trace, "review", 0.5, "online")
    for verdict in ("good", "bad"):
        status, headers, _ = await db.post(f"/traces/{trace}?span=m1", f"/traces/{trace}/scores", key="review",
                                           verdict=verdict, span="m1")
        assert status == 303 and "span=m1" in headers["location"]
    assert db.sql("SELECT source FROM scores ORDER BY id") == [("online",), ("ui",)]
    text = _text(await db.page("/traces"))
    assert "review: no" in text and "review: yes" not in text


@pytest.mark.parametrize("value", ["inf", "-Infinity", "nan", "1e999"])
async def test_a_score_must_be_a_finite_number(db: Db, value: str) -> None:
    trace = db.run()
    status, _, body = await db.post(f"/traces/{trace}", f"/traces/{trace}/scores", key="q", value=value)
    assert status == 400 and "number" in _text(body)
    assert db.sql("SELECT * FROM scores") == []


async def test_an_infinite_score_already_stored_leaves_the_json_valid(db: Db) -> None:
    trace = db.run()
    db.score(trace, "q", float("inf"), "code")

    def refuse(name: str) -> Any:
        raise AssertionError(f"{name} isn't JSON")

    json.loads(await db.page(f"/traces/{trace}.json"), parse_constant=refuse)
    await db.page(f"/traces/{trace}")


async def test_odd_requests_get_an_answer(db: Db) -> None:
    trace = db.run()
    status, _, _ = await db.ask(f"/traces/{trace}/scores", {"token": "é中", "key": "q", "value": "1"})
    assert status == 403
    assert _listed(await db.page(f"/traces?agent=support&version={'9' * 30}")) == []
    status, _, _ = await db.ask(f"/agents/support?project=shop&version={'9' * 30}")
    assert status in (200, 404)


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("session", ["conv 1", "a/b?c=1#d%20e", "<b>\"'&", "会話", ".."])
async def test_a_conversation_whatever_its_id(db: Db, session: str) -> None:
    first = db.run([
        {"id": "r", "kind": "agent", "content": {"input": "where is it?", "output": "On its way."}},
        {"id": "x", "parent": "r", "name": "track", "content": {"args": {"n": 1}, "result": "van"}},
    ], session_id=session, input="where is it?", output="On its way.")
    db.run(session_id=session, input="thanks", experiment_id="exp")  # an eval's run is counted and shown too
    page = await db.page(f"/traces/{first}")
    found = re.search(r'href="(/threads/[^"]+)"', page)
    assert found is not None and "(2 runs)" in _text(page)
    body = await db.page(html.unescape(found[1]))
    text = _text(body)
    assert text.index("where is it?") < text.index("track") < text.index("On its way.") < text.index("thanks")
    assert body.count(">Open run<") == 2 and "<b>\"'&" not in body


async def test_one_conversation_id_in_two_projects(db: Db) -> None:
    db.run(session_id="s", project="one", input="from one")
    db.run(session_id="s", project="two", input="from two")
    text = _text(await db.page("/threads/s"))
    assert "2 projects have a conversation with this id" in text and "from one" not in text
    text = _text(await db.page("/threads/s?project=two"))
    assert "from two" in text and "from one" not in text
    assert (await db.ask("/threads/nope"))[0] == 404


# ---------------------------------------------------------------------------
# Two runs compared
# ---------------------------------------------------------------------------


async def test_comparing_two_runs(db: Db) -> None:
    def record(city: str, reply: str, **fields: Any) -> str:
        return db.run([
            {"id": f"r{city}", "kind": "agent", "name": "support", "content": {"input": "ship it", "output": reply}},
            {"id": f"x{city}", "parent": f"r{city}", "name": "ship", "content": {"args": {"to": city}, "result": "ok"}},
        ], input="ship it", output=reply, **fields)

    a = record("NO", "It arrives in <b>three</b> days")
    b = record("SE", "It arrives in <b>four</b> days", duration_ms=500.0)
    body = await db.page(f"/compare?a={a}&b={b}")
    marked = [html.unescape(m) for m in re.findall(r"<mark>(.*?)</mark>", body)]
    assert marked == ["<b>three</b>", "<b>four</b>"]
    text = _text(body)
    assert "Their replies differ." in text and "B took 500 ms less (50%)." in text
    assert "The steps first differ at ship : different arguments." in text
    assert "Input the same in both" in text
    assert "They took the same steps." in _text(await db.page(f"/compare?a={a}&b={a}"))
    # Picking the second run: from a run, then from the list.
    assert f"compare={a}" in await db.page(f"/traces/{a}")
    assert f"/compare?a={a}&amp;b={b}" in await db.page(f"/traces?compare={a}")
    for query in ("", f"?a={a}", f"?a={a}&b={'0' * 32}"):
        status, _, body = await db.ask(f"/compare{query}")
        assert status < 500 and "Pick two runs from the list" in body


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


async def test_the_agents_page_keeps_datasets_apart_and_describes_tools(db: Db) -> None:
    db.run()
    parameters = {"type": "object", "required": ["to"],
                  "properties": {"to": {"type": "string", "description": "a country code"}}}
    definition = {"model": "m-1", "instructions": "Be kind.", "tools": [
        {"name": "ship", "destructive": False, "description": "Ship an <order>.", "parameters": parameters}]}
    with db.conn:
        db.store.upsert_agent(db.conn, "shop", {"key": "support", "name": "support", "kind": "agent",
                                                "fingerprint": "f1", "definition": definition}, NOW)
    for dataset, score in (("easy", 1.0), ("hard", 0.25)):
        db.sql("INSERT INTO experiments (id, project, name, dataset, agent_key, agent_version, started_at)"
               " VALUES (?, 'shop', ?, ?, 'support', 1, ?)", dataset, dataset, dataset, NOW)
        db.score(db.run(experiment_id=dataset), "contains", score, "eval")
    body = await db.page("/agents/support?project=shop")
    text = _text(body)
    assert "1 run this week" in text and not re.search(r"\b1 runs", text)
    assert "Dataset easy" in text and "Dataset hard" in text and "0.25" in text and "0.62" not in text
    assert "Ship an <order>." in text and "a country code" in text and "<order>" not in body


# ---------------------------------------------------------------------------
# Every page
# ---------------------------------------------------------------------------


async def test_a_skip_link_and_projects_that_stay_in_their_section(db: Db) -> None:
    db.run()
    db.run(project="other")
    for section in ("traces", "agents", "experiments", "datasets"):
        body = await db.page(f"/{section}")
        assert re.search(r'<a [^>]*href="#main"', body) and '<main id="main"' in body
        assert f'href="/{section}?project=other"' in body


async def test_a_path_without_a_file_is_named_in_full(
    db: Db, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    missing = Path.cwd() / "typo.db"
    _, _, body = await db.ask("/traces", app=create_app("typo.db"))
    assert f"There is no file at {missing}" in _text(body)


async def test_a_file_that_isnt_a_database(db: Db, tmp_path: Path) -> None:
    (tmp_path / "notes.db").write_text("just some notes, long enough to be read as a header")
    _, _, body = await db.ask("/traces", app=create_app(tmp_path / "notes.db"))
    assert "Studio can't read this file" in _text(body)


async def test_a_file_without_the_newer_columns(db: Db) -> None:
    trace = db.run([{"id": "r", "kind": "agent"}], session_id="s")
    db.sql("DROP INDEX traces_for_trends")
    for column in ("cached_tokens", "tool_errors", "steps", "heartbeat_at"):
        db.sql(f"ALTER TABLE traces DROP COLUMN {column}")
    for url in ("/traces?range=24h", "/traces?problems=1", "/traces?status=stopped", "/traces?status=tool-errors",
                f"/traces/{trace}", f"/traces/{trace}?view=all", "/threads/s", "/agents",
                f"/compare?a={trace}&b={trace}"):
        await db.page(url)
    with sqlite3.connect(db.path) as conn:  # looking at it changed nothing
        assert "tool_errors" not in [r[1] for r in conn.execute("PRAGMA table_info(traces)")]


# ---------------------------------------------------------------------------
# Markdown from a model
# ---------------------------------------------------------------------------


class _Checked(HTMLParser):
    """Collects whatever the renderer must never write."""

    tags = frozenset("p h4 h5 h6 hr blockquote ul ol li pre code table thead tbody tr th td div a em strong del br".split())

    def __init__(self) -> None:
        super().__init__()
        self.wrong: list[str] = []
        self.open: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self.tags:
            self.wrong.append(tag)
        for key, value in attrs:
            if (tag, key) not in {("a", "href"), ("a", "target"), ("a", "rel"), ("div", "class"), ("ol", "start")}:
                self.wrong.append(f"{tag} {key}")
            if key == "href" and not re.match("https?://", value or ""):
                self.wrong.append(f"href {value}")
        if tag not in ("br", "hr"):
            self.open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.open or self.open.pop() != tag:
            self.wrong.append(f"/{tag}")


def test_hostile_markdown_stays_text() -> None:
    pieces = [
        "<script>alert(1)</script>", "[x](javascript:alert(1))", "[x](JaVaScRiPt:alert(1))", "![a](http://e.x/a.png)",
        '[a](https://e.x/"onmouseover=alert(1))', "[x](data:text/html,x)", "&#106;avascript:", "<img src=x onerror=1>",
        "*", "**", "_", "~~", "`", "```", "\n", "\n\n", "|", "---", "|---|---|\n", "> ", "- ", "1. ", "    ", "# ",
        "[", "]", "(", ")", "](", "https://a.b/c", "\\", "word ", "\t", "\r", "\0", "' onclick='x",
    ]
    pick = random.Random(4)
    for _ in range(3000):
        source = "".join(pick.choices(pieces, k=pick.randint(1, 25)))
        checked = _Checked()
        checked.feed(_markdown.render(source))
        checked.close()
        assert not checked.wrong and not checked.open, (source, checked.wrong, checked.open)


def test_markdown_renders_what_models_write() -> None:
    out = _markdown.render(
        "## Plan\n\n1. **Open** the [portal](https://a.b/c)\n2. Pick `one`\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    for expected in ("<strong>Open</strong>", 'href="https://a.b/c"', "<code>one</code>", "2</td>", "<ol>"):
        assert expected in out, expected
    assert "<img" not in _markdown.render("![cat](https://a.b/cat.png)")


@pytest.mark.parametrize("piece", ["[a](", "*a ", "> ", "`a``", "[", "![a "])
def test_markdown_is_quick_on_awkward_text(piece: str) -> None:
    started = time.perf_counter()
    _markdown.render(piece * 30_000)
    assert time.perf_counter() - started < 3  # it took 6 s, and more with every bracket
