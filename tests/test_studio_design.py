"""The picture of a run, the runs list around it, and the page frame."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from loomflow import Agent
from loomflow.studio import _weave
from loomflow.studio.web import create_app

from .test_studio_runs import NOW, Db, _text, db  # noqa: F401

pytestmark = pytest.mark.anyio


def _span(span_id: str, kind: str, start: float, end: float | None, parent: str | None = None, **more: Any) -> dict[str, Any]:
    return {"span_id": span_id, "parent_id": parent, "name": more.pop("name", span_id), "kind": kind, "started_at": start,
            "ended_at": end, "status": "ok", "duration_ms": None if end is None else (end - start) * 1000, **more}


def _team() -> list[dict[str, Any]]:
    """lead asks its model, hands over to billing, and answers."""
    return [
        _span("lead", "agent", 0, 10), _span("t", "turn", 0, 9, "lead"), _span("m1", "model", 0, 1, "t"),
        _span("d", "tool", 1, 8, "t", name="delegate"), _span("billing", "agent", 1, 8, "d"),
        _span("m2", "model", 1, 2, "billing"), _span("x", "tool", 2, 4, "billing"), _span("y", "tool", 2, 5, "billing"),
        _span("z", "tool", 5, 6, "billing", status="error"), _span("m3", "model", 9, 10, "lead"),
    ]


def _large(spans: list[dict[str, Any]], **kw: Any) -> str:
    return _weave.large(spans, chosen=kw.get("chosen"), start=0.0, end=10.0, name=lambda s: s["name"],
                        waited=kw.get("waited", lambda s: 0.0), link=lambda span: f"?span={span}")


def test_each_agent_is_a_thread_and_a_hand_off_crosses_between_them() -> None:
    found, crossings = _weave.threads(_team())
    assert [t.name for t in found] == ["lead", "billing"]
    assert [s["span_id"] for s in found[0].calls] == ["m1", "d", "m3"]  # the turn draws nothing
    assert found[0].held == {"d"}  # it only waited for billing
    assert [(s["span_id"], a, b) for s, a, b in crossings] == [("billing", "lead", "billing")]
    picture = _large(_team(), chosen="x")
    assert picture.count('class="cross"') == 2  # there and back
    assert re.search(r'class="k-tool on"[^>]*href="\?span=x#s-x"[^>]*style="left:20.00%;width:20.00%', picture)
    # x and y ran at the same time: beside each other, not on top.
    tops = [re.search(rf'span={s}#[^>]*top:(\d+)px', picture)[1] for s in ("x", "y")]  # type: ignore[index]
    assert tops[0] != tops[1]
    assert "Failed" in picture and "Waited for approval" not in picture


def test_odd_runs_can_be_drawn() -> None:
    loop = [_span("a", "tool", 0, 1, "b"), _span("b", "tool", 0, 1, "a")]
    orphan = [_span("a", "model", 5, None, "gone", status="running")]
    nothing = [_span("a", "agent", 3, 3)]
    for spans in (loop, orphan, nothing, []):
        _weave.small(spans, 6.0)
        _large(spans)
    evil = _large([_span("a", "agent", 0, 1, name='<b title="x">')]) + _weave.small([_span("a", "agent", 0, 1, name="<b>")], 1)
    assert "<b" not in evil


def test_the_small_picture_stays_small() -> None:
    many = [_span("root", "agent", 0, 5000)] + [
        _span(f"s{i}", "tool" if i % 2 else "model", i, i + 0.9, "root") for i in range(5000)]
    drawn = _weave.small(many, 5000.0)
    assert drawn.count("<rect") <= _weave.SMALL_WIDTH + 1
    assert "2,500 model calls, 2,500 tool calls" in drawn


@pytest.mark.parametrize(("window", "labels"), [
    (0.0004, ["0", "0.1 ms", "0.2 ms", "0.3 ms"]), (7.1, ["0", "2 s", "4 s", "6 s"]), (30.0, ["0", "5 s", "10 s", "15 s", "20 s", "25 s"]),
    (600.0, ["0", "2 m 0 s", "4 m 0 s", "6 m 0 s", "8 m 0 s"]),
])
def test_the_time_axis_counts_in_round_numbers(window: float, labels: list[str]) -> None:
    ticks = _weave.ticks(window)
    assert [label for _, label in ticks] == labels
    assert all(0 <= at < 0.96 for at, _ in ticks)


def test_ticks_end_for_any_length() -> None:
    for power in range(-7, 9):
        assert 1 <= len(_weave.ticks(3.0 * 10**power)) <= 12


async def test_the_list_says_the_day_once_and_only_what_needs_a_look(db: Db) -> None:  # noqa: F811
    db.run(input="fine one", started_at=NOW - 2 * 86400)
    db.run(input="bad one", started_at=NOW - 2 * 86400 + 60, status="error", error="boom")
    db.run(input="new one", started_at=NOW)
    body = await db.page("/traces")
    rows = re.findall(r"<tr class=\"(day|link)\".*?</tr>", body, re.S)
    assert rows == ["day", "link", "day", "link", "link"]
    assert len(re.findall('<span class="status error">', body)) == 1
    # Sorted by something else the days would jump about, so the rows say them.
    assert 'class="day"' not in await db.page("/traces?sort=slowest")


async def test_each_row_draws_its_run(db: Db) -> None:  # noqa: F811
    db.run([{"id": "r", "kind": "agent"}, {"id": "a", "parent": "r"}, {"id": "b", "parent": "r"}])
    assert 'aria-label="0 model calls, 2 tool calls"' in await db.page("/traces")


async def test_a_runs_question_is_not_repeated_under_its_title(db: Db) -> None:  # noqa: F811
    def of(asked: str) -> str:
        return db.run([{"id": asked[:3], "kind": "agent", "content": {"input": asked, "output": "fine"}}], input=asked)

    short, long = of("one line"), of("two\nlines")
    detail = (await db.page(f"/traces/{short}")).split('id="detail"')[1]
    assert "<h3>Reply</h3>" in detail and "<h3>Input</h3>" not in detail
    assert "<h3>Input</h3>" in (await db.page(f"/traces/{long}")).split('id="detail"')[1]
    assert "<h3>Input</h3>" in await db.page(f"/traces/{short}?view=all")


async def test_only_the_step_at_fault_quotes_the_error(db: Db) -> None:  # noqa: F811
    failed: dict[str, Any] = {"status": "error", "error": "overloaded"}
    trace = db.run([
        {"id": "r", "kind": "agent", **failed}, {"id": "t", "parent": "r", "kind": "turn", "name": "turn 1", **failed},
        {"id": "m", "parent": "t", "kind": "model", "name": "chat m-1", **failed},
    ], status="error", error="overloaded")
    body = await db.page(f"/traces/{trace}")
    assert body.count("<span class=said>overloaded</span>") == 1
    assert 'id="s-t"' not in body and 'id="s-t"' in await db.page(f"/traces/{trace}?span=t")


async def test_the_top_bar_offers_a_chat_only_with_agents_to_talk_to(db: Db, tmp_path: Path) -> None:  # noqa: F811
    db.run()
    assert "Try an agent" not in await db.page("/traces")
    _, _, body = await db.ask("/try", app=create_app(tmp_path / "other.db", agents=[Agent("x", name="x", model="echo")]))
    assert "Try an agent" in body


async def test_a_chat_page_while_the_file_has_no_tables_yet(db: Db, tmp_path: Path) -> None:  # noqa: F811
    """The first run ever makes the file, and its tables a moment later."""
    path = tmp_path / "new.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.close()
    assert path.stat().st_size
    app = create_app(path, agents=[Agent("x", name="x", model="echo")])
    for url in ("/try", "/try?agent=nobody", "/traces", "/traces/x/rerun"):
        assert (await db.ask(url, app=app))[0] < 500, url


def test_colours_can_be_told_apart() -> None:
    """Text has 4.5 to 1 against what it lies on, marks have 3 to 1."""
    from loomflow.studio._assets import CSS

    def light(colour: str) -> float:
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    themes = re.findall(r":root[^{]*\{(.*?)\n\s*\}", CSS, re.S)[:2]
    assert len(themes) == 2
    for theme in themes:
        colour = dict(re.findall(r"--([a-z-]+): (#[0-9a-f]{6})", theme))

        def ratio(a: str, b: str, colour: dict[str, str] = colour) -> float:
            high, low = sorted((light(colour[a]), light(colour[b])), reverse=True)
            return (high + 0.05) / (low + 0.05)

        for ground in ("bg", "surface", "selected"):
            for ink in ("ink", "body", "soft", "faint", "link"):
                assert ratio(ink, ground) >= 4.5, (ink, ground, ratio(ink, ground))
        for ground in ("bg", "surface"):
            assert ratio("madder", ground) >= 4.5 and ratio("weld-ink", ground) >= 4.5
            assert min(ratio(dye, ground) for dye in ("indigo", "weld", "madder", "control")) >= 3, ground
        assert ratio("on-accent", "indigo") >= 4.5 and ratio("on-accent", "madder") >= 4.5


async def test_studio_brings_its_own_font(db: Db, tmp_path: Path) -> None:  # noqa: F811
    from loomflow.studio import _fonts

    db.run()
    _, headers, css = await db.ask("/static/studio.css")
    named = re.findall(r'url\("([^"]+)"\)', css)
    assert {f"fonts/{name}" for name in _fonts.NAMES} == set(named) and len(named) == 4
    assert "http" not in " ".join(re.findall(r"url\([^)]*\)", css))
    _, headers, page = await db.ask("/traces")
    assert "font-src 'self'" in headers["content-security-policy"]
    assert re.findall(r'rel="preload" href="/static/fonts/([^"]+)"', page) == [_fonts.FIRST]
    for name in _fonts.NAMES:
        assert (_fonts.read(name) or b"").startswith(b"wOF2"), name
    # Behind a token the login page has the font as well, and nothing else opens.
    locked = create_app(db.path, access_token="a-long-enough-token")
    assert (await db.ask(f"/static/fonts/{_fonts.FIRST}", app=locked))[0] == 200
    for other in ("nope.woff2", "../web.py", "..%2fweb.py", "OFL-atkinson-hyperlegible-next.txt", ""):
        assert (await db.ask(f"/static/fonts/{other}", app=locked))[0] == 401, other
        assert (await db.ask(f"/static/fonts/{other}"))[0] == 404, other
        assert _fonts.read(other) is None


def test_the_fonts_licence_is_shipped_with_them() -> None:
    from loomflow.studio import _fonts

    for part in ("next", "mono"):
        text = (Path(_fonts.__file__).parent / "fonts" / f"OFL-atkinson-hyperlegible-{part}.txt").read_text()
        assert "SIL OPEN FONT LICENSE Version 1.1" in text


def test_the_box_around_a_team_fits_in_the_picture() -> None:
    from loomflow.studio._diagram import render

    drawn = render({"nodes": [{"id": "a", "label": "lead", "kind": "agent"}, {"id": "b", "label": "billing", "kind": "agent"}],
                    "edges": [{"source": "a", "target": "b"}],
                    "subgraphs": [{"id": "g", "label": "workers", "members": ["b"]}]}, uid="x", title="lead")
    height = float(re.search(r'<svg[^>]* height="(\d+)"', drawn)[1])  # type: ignore[index]
    y, h = map(float, re.search(r'dg-group"><rect[^>]* y="([\d.]+)"[^>]* height="([\d.]+)"', drawn).groups())  # type: ignore[union-attr]
    assert y + h < height
