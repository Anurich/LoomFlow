"""``Agent.variant``: the same agent with other instructions or model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from loomflow import Agent, Tuning, tool
from loomflow.core.errors import ConfigError
from loomflow.governance.retry import RetryPolicy
from loomflow.model.retrying import RetryingModel
from loomflow.model.scripted import ScriptedModel, ScriptedTurn
from loomflow.security.secrets import DictSecrets
from loomflow.studio._catalog import describe_agent

pytestmark = pytest.mark.anyio


@tool
def look() -> str:
    """Look."""
    return "seen"


def scripted(*texts: str) -> ScriptedModel:
    return ScriptedModel([ScriptedTurn(text=t) for t in texts])


async def test_other_instructions_leave_the_original_alone() -> None:
    model = scripted("one", "two")
    agent = Agent("Be long.", name="a", model=model, tools=[look])
    before = dict(vars(agent))
    short = agent.variant(instructions="Be short.")
    assert (await short.run("hi", user_id="u")).output == "one"
    assert (await agent.run("hi", user_id="u")).output == "two"
    assert [c.messages[0].content.splitlines()[0] for c in model.calls] == ["Be short.", "Be long."]
    assert vars(agent) == before
    assert short.name == "a" and short.memory is agent.memory and short.tool_host is agent.tool_host
    # A version of the same agent, for Studio.
    mine, other = await describe_agent(agent), await describe_agent(short)
    assert mine["key"] == other["key"] and mine["fingerprint"] != other["fingerprint"]


async def test_sections_loomflow_adds_stay(tmp_path: Path) -> None:
    skill = tmp_path / "greet"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: greet\ndescription: How to greet.\n---\nSay hello.")
    agent = Agent("Old text.\n", model=scripted("ok"), skills=[skill], workspace="inmemory", living_plan=True)
    new = agent.variant(instructions="New text.").variant(instructions="Newer text.")
    assert "Old text." not in new.instructions and "New text." not in new.instructions
    assert new.instructions == agent.instructions.replace("Old text.", "Newer text.")
    assert "greet" in new.instructions
    plain = Agent("Old.", model="echo")
    assert plain.variant(instructions="New.\n").instructions == "New.\n"
    assert plain.variant(instructions="").instructions == ""


async def test_another_model_is_the_one_called() -> None:
    old, new = scripted("old"), scripted("new")
    agent = Agent("x", model=old, effort="high")
    assert (await agent.variant(model=new).run("hi")).output == "new"
    assert old.calls == [] and new.calls[0].effort == "high"
    assert agent.model is old and (await agent.run("hi")).output == "old"
    assert agent.variant(model={"name": "echo", "effort": "low"})._default_effort == "low"
    assert agent._default_effort == "high"


def test_a_model_name_uses_the_agents_secrets_and_its_own_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = Agent("x", model="echo", auto_compact_at_tokens="auto",
                  tuning=Tuning(secrets=DictSecrets({"OPENAI_API_KEY": "sk-from-the-vault"})))
    assert not isinstance(agent._wrapped_model, RetryingModel) and agent._auto_compact_at_tokens is None
    other = agent.variant(model="gpt-4o")
    assert isinstance(other._wrapped_model, RetryingModel) and other._wrapped_model._inner is other.model
    assert other._auto_compact_at_tokens and other._auto_compact_summariser is other.model
    assert other._compact_summariser is not None
    assert agent._auto_compact_at_tokens is None and agent._compact_summariser is None
    assert not isinstance(other.variant(model="echo")._wrapped_model, RetryingModel)
    # A policy you chose is kept.
    mine = Agent("x", model="echo", tuning=Tuning(retry_policy=RetryPolicy(max_attempts=7)))
    assert mine.variant(model=scripted())._retry_policy.max_attempts == 7


@pytest.mark.parametrize(("change", "error", "message"), [
    ({}, ValueError, "needs something to change"),
    ({"instructions": 3}, TypeError, "must be a string, not int"),
    ({"model": "no-such"}, ConfigError, "unknown model spec"),
    ({"model": "gpt-4o"}, ConfigError, "OPENAI_API_KEY is not set"),
    ({"model": {"name": "echo", "effort": "hgih"}}, ValueError, "unknown effort"),
])
def test_what_it_refuses(change: dict[str, Any], error: type[Exception], message: str,
                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(error, match=message):
        Agent("x", model="echo").variant(**change)
