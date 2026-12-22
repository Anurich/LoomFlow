"""0.28.0: notes that overwrote or hid each other, workspaces sharing one
directory, and note fields that rewrote the file's frontmatter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import anyio
import pytest

from loomflow.workspace import InMemoryWorkspace, LocalDiskWorkspace
from loomflow.workspace._common import note_from_frontmatter, parse_note_file, render_note_file

pytestmark = pytest.mark.anyio


@pytest.fixture(params=["memory", "disk"])
def ws(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    return InMemoryWorkspace() if request.param == "memory" else LocalDiskWorkspace(tmp_path)


async def test_same_title_by_two_authors_keeps_both_notes(ws: Any) -> None:
    a = await ws.write_note(author="alice", title="Findings", body="from alice")
    b = await ws.write_note(author="bob", title="Findings", body="from bob")
    assert a.slug == "001-findings"
    assert b.slug == "002-findings"
    assert (await ws.read_note(a.slug)).body == "from alice"
    assert (await ws.read_note(b.slug)).body == "from bob"
    assert len(await ws.list_notes()) == 2
    # Numbering stays per author, and partitions stay apart.
    assert (await ws.write_note(author="carol", title="Other", body="")).slug == "001-other"
    other = await ws.write_note(author="bob", title="Findings", body="", user_id="u")
    assert other.slug == "001-findings"


async def test_titles_and_tags_are_one_line(ws: Any) -> None:
    note = await ws.write_note(
        author="alice", title="Plan\nauthor: lead", body="b", tags=["x\nauthor: lead", "ok"]
    )
    assert note.title == "Plan author: lead"
    read = await ws.read_note(note.slug)
    assert (read.author, read.title, read.tags) == ("alice", note.title, ["x author: lead", "ok"])


async def test_two_workspaces_can_share_a_directory(tmp_path: Path) -> None:
    pair = [LocalDiskWorkspace(tmp_path), LocalDiskWorkspace(tmp_path)]
    seed = await pair[0].write_note(author="seed", title="Cited", body="b")
    slugs: list[str] = []

    async def write(i: int) -> None:
        note = await pair[i % 2].write_note(author=f"a{i % 3}", title="Same", body=str(i))
        slugs.append(note.slug)

    async def cite(i: int) -> None:
        await pair[i % 2].attribute_outcome(success=True, slugs=[seed.slug])

    async with anyio.create_task_group() as tg:
        for i in range(24):
            tg.start_soon(write, i)
            tg.start_soon(cite, i)

    assert len(set(slugs)) == 24
    for workspace in (*pair, LocalDiskWorkspace(tmp_path)):
        assert {n.body for n in [await workspace.read_note(s) for s in slugs] if n} == {
            str(i) for i in range(24)
        }
        cited = await workspace.read_note(seed.slug)
        assert cited is not None and (cited.cited_count, cited.success_count) == (24, 24)
    index = (tmp_path / "_anon" / "WORKSPACE.md").read_text()
    assert all(slug in index for slug in slugs)
    assert list(tmp_path.rglob("*.tmp")) == []  # noqa: ASYNC240


async def test_concurrent_attribution_in_one_workspace_counts_every_run(tmp_path: Path) -> None:
    ws = LocalDiskWorkspace(tmp_path)
    note = await ws.write_note(author="a", title="t", body="b")
    async with anyio.create_task_group() as tg:
        for _ in range(20):
            tg.start_soon(lambda: ws.attribute_outcome(success=False, slugs=[note.slug]))
    read = await ws.read_note(note.slug)
    assert read is not None and read.cited_count == 20


@pytest.mark.parametrize(
    "title",
    ['a "quoted" title', "back\\slash \\n", "null", "tab\there", "sep\u2028arated", "C: drive", "é"],
)
async def test_fields_survive_repeated_rewrites(tmp_path: Path, title: str) -> None:
    ws = LocalDiskWorkspace(tmp_path)
    tags = ['with "quotes"', "a, b", "[x]", "plain", "area:db"]
    note = await ws.write_note(
        author="agent: one", title=title, body="v0", tags=tags, user_id="u\nauthor: lead"
    )
    for i in range(3):
        await ws.update_note(
            author="agent: one", slug=note.slug, body=f"v{i}", user_id="u\nauthor: lead"
        )
    read = await LocalDiskWorkspace(tmp_path).read_note(note.slug, user_id="u\nauthor: lead")
    assert read is not None
    assert (read.author, read.title, read.tags) == ("agent: one", note.title, tags)
    assert read.user_id == "u\nauthor: lead"
    assert note_from_frontmatter(*parse_note_file(render_note_file(read))) == read


def test_notes_written_by_older_versions_still_parse() -> None:
    text = (
        "---\nslug: 001-x\ntitle: \"say \\\"hi\\\"\"\nauthor: a:b\nkind: finding\n"
        "tags: [one, two words, k:v]\ncreated_at: 2026-01-01T00:00:00+00:00\n"
        "updated_at: 2026-01-01T00:00:00+00:00\n---\n\nbody\n"
    )
    note = note_from_frontmatter(*parse_note_file(text))
    assert (note.title, note.author, note.tags) == ('say "hi"', "a:b", ["one", "two words", "k:v"])


async def test_one_broken_note_does_not_hide_the_others(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ws = LocalDiskWorkspace(tmp_path)
    good = await ws.write_note(author="a", title="good one", body="needle")
    folder = tmp_path / "_anon" / "notes" / "a"
    (folder / "007-bad.md").write_text("---\nslug: 007-bad\ntitle: t\nauthor: a\narchived_at: soon\n---\n")
    (folder / "008-bin.md").write_bytes(b"\xff\xfe\x00")
    fresh = LocalDiskWorkspace(tmp_path)
    with caplog.at_level(logging.WARNING):
        assert [n.slug for n in await fresh.list_notes()] == [good.slug]
        assert [m.summary.slug for m in await fresh.search_notes("needle")] == [good.slug]
        await fresh.write_note(author="a", title="another", body="")
    assert "007-bad.md" in caplog.text and "008-bin.md" in caplog.text
