<p align="center">
  <a href="https://loomflow.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Anurich/LoomFlow/main/.github/assets/loomflow-logo-dark.svg">
      <img alt="Loomflow" src="https://raw.githubusercontent.com/Anurich/LoomFlow/main/.github/assets/loomflow-logo-light.svg" width="320">
    </picture>
  </a>
</p>

<p align="center">
  Build AI agents and workflows in Python, and run them for real users.
</p>

<p align="center">
  <a href="https://github.com/Anurich/LoomFlow/actions/workflows/ci.yml"><img src="https://github.com/Anurich/LoomFlow/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/loomflow/"><img src="https://img.shields.io/pypi/v/loomflow.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/loomflow/"><img src="https://img.shields.io/pypi/pyversions/loomflow.svg" alt="Python versions"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="https://discord.gg/62bZrjpnFY"><img src="https://img.shields.io/badge/discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://loomflow.app/docs">Docs</a> ·
  <a href="https://github.com/Anurich/LoomFlow/tree/main/examples">Examples</a> ·
  <a href="https://github.com/Anurich/LoomFlow/blob/main/CHANGELOG.md">Changelog</a> ·
  <a href="https://github.com/Anurich/LoomFlow/discussions">Discussions</a> ·
  <a href="https://discord.gg/62bZrjpnFY">Discord</a>
</p>

---

Loomflow is a Python library for building AI agents. An agent is a
language model that can call your Python functions ("tools") until it
has an answer. Loomflow runs that loop for you, and adds what you need
once real people use it: memory for each user, answers in the shape
you ask for, retries when the model's API fails, spending limits, and
a record of everything that happened.

It works with Claude, GPT, Gemini, DeepSeek, Mistral and about 100 other
providers. Switching models means changing one string.

<p align="center">
  <a href="https://loomflow.app/docs/studio">
    <img alt="Loomflow Studio showing one run on a time axis: one agent hands a customer to another, which waits for approval of a refund. The steps and the reply are below." src="https://raw.githubusercontent.com/Anurich/LoomFlow/main/.github/assets/studio-run.png" width="820">
  </a>
</p>
<p align="center"><em>Loomflow Studio: open any run and see every step. It runs on your own computer, with no account.</em></p>

## Install

```bash
pip install "loomflow[anthropic]"   # to use Claude
pip install "loomflow[openai]"      # to use GPT
```

You need Python 3.11 or newer. Add extras for the parts you use:

| Extra | What it adds |
|---|---|
| `litellm` | about 100 more model providers |
| `postgres`, `redis`, `chroma`, `neo4j` | memory and storage in those databases |
| `loader` | reading PDF, Word, PowerPoint, Excel and HTML files |
| `vectorstore` | vector stores for searching your documents |
| `mcp` | tools from MCP servers |
| `serve`, `studio` | the HTTP server and the Studio viewer |
| `otel` | OpenTelemetry tracing |

For example: `pip install "loomflow[anthropic,postgres,loader]"`.

## Your first agent

```python
import asyncio
from loomflow import Agent, tool

@tool
async def get_weather(city: str) -> str:
    """Look up the current weather."""
    return f"It's sunny and 22°C in {city}."

async def main():
    agent = Agent(
        "You are a travel assistant.",
        model="claude-opus-5-6",
        tools=[get_weather],
    )
    result = await agent.run("What's the weather like in Tokyo?")
    print(result.output)

asyncio.run(main())
```

Set `ANTHROPIC_API_KEY` before you run it, or use
`model="gpt-6-luna"` with `OPENAI_API_KEY`.

No key yet? `model="echo"` is a stand-in model that repeats your
message back, so you can try everything else first. And if you'd
rather not write `async` code, `agent.run_sync(...)` does the same
thing and simply waits for the answer:

```python
agent = Agent("You are a travel assistant.", model="echo")
print(agent.run_sync("Plan a day in Kyoto.").output)   # Echo: Plan a day in Kyoto.
```

## What you can do with it

### Get answers in a fixed shape

Describe the answer as a Pydantic model. Loomflow asks the model for
it, checks the reply, and asks again if it doesn't fit.

```python
from pydantic import BaseModel

class Invoice(BaseModel):
    customer: str
    total: float

result = await agent.run("Bill ACME Corp $1,200 for October.", output_schema=Invoice)
invoice = result.parsed          # an Invoice object, already checked
```

### Keep each user's data separate

Pass a `user_id` and each user's memory stays separate, even though
they all share one agent. Spending limits, permissions and logs can be
set per user too. Pass the same `session_id` again to continue a
conversation.

```python
agent = Agent("You are a helpful assistant.", model="claude-opus-5-6",
              memory="sqlite:./memory.db")

await agent.run("My name is Alice.", user_id="alice", session_id="chat-1")
result = await agent.run("What's my name?", user_id="alice", session_id="chat-1")
# A run with user_id="bob" can't see anything Alice said.
```

### Choose how the agent works through a problem

The default agent thinks, calls tools, and repeats. For harder tasks
you can switch to another approach with one argument: plan first and
then do the steps, try several ideas and keep the best, or review and
improve its own answer.

```python
from loomflow.architecture import PlanAndExecute, Reflexion

planner = Agent("...", model="claude-opus-5-6", architecture=PlanAndExecute())
reviewer = Agent("...", model="claude-opus-5-6", architecture=Reflexion())
```

There are twelve of these, including several for teams of agents.

### Put agents on a team

One agent hands work to others and puts their answers together.

```python
from loomflow.team import Team

researcher = Agent("Find sources and sum up what they say.", model="claude-opus-5-6")
writer = Agent("Write a clear article from the notes you get.", model="claude-opus-5-6")

team = Team.supervisor(
    workers={"researcher": researcher, "writer": writer},
    instructions="Research the topic first, then have it written up.",
    model="claude-opus-5-6",
)
result = await team.run("Write a short article about the Jacquard loom.")
```

Teams can also pass control between agents, send each question to the
right specialist, or have agents debate and a judge decide.

### Lay out the steps yourself

When you know the steps in advance, use a `Workflow`: you decide the
order, and agents or plain functions do each step.

```python
from loomflow import Workflow

summarise = Agent("Summarise the text in three sentences.", model="claude-opus-5-6")
translate = Agent("Translate the text into German.", model="claude-opus-5-6")

workflow = Workflow.chain([summarise, translate])
result = await workflow.run(long_article)
```

Workflows can also branch, run steps in parallel, loop, and pause
until a person approves a step.

### Pick up where it stopped after a crash

Give the agent a SQLite (or Postgres) runtime. If the process dies in
the middle of a run, run the same call again with the same
`session_id`: tools that already finished are not called a second
time, so an invoice that went out isn't sent again.

```python
from loomflow.runtime import SqliteRuntime

agent = Agent("You send invoices.", model="claude-opus-5-6",
              tools=[send_invoice], runtime=SqliteRuntime("runs.db"))

await agent.run("Send this month's invoices.", session_id="invoices-2026-12")
```

### Test it without an API key

`ScriptedModel` plays back the replies you write, so your tests run
offline and always give the same result.

```python
from loomflow import Agent, ScriptedModel, ScriptedTurn, ToolCall

model = ScriptedModel([
    ScriptedTurn(tool_calls=[ToolCall(tool="get_weather", args={"city": "Tokyo"})]),
    ScriptedTurn(text="It's sunny in Tokyo."),
])
agent = Agent("You are a travel assistant.", model=model, tools=[get_weather])

result = agent.run_sync("What's the weather in Tokyo?")
assert result.output == "It's sunny in Tokyo."
```

### See what your agents did

Turn on Studio and every run is saved on your machine. Open it in the
browser to see each step: what the model was sent and what it
replied, which tools ran, how long it took and what it cost. A run
with several agents is drawn on a time axis, one line for each agent.

```python
import loomflow.studio
loomflow.studio.enable()
```

```bash
pip install "loomflow[studio]"
loom studio        # opens http://127.0.0.1:7600
```

Name an agent and you can also chat with it there. Tools marked
`destructive=True` wait for your approval, and any recorded run can be
repeated with other instructions or another model:

```bash
loom studio --agent app.agents:billing
```

### Also included

- **Tools from anywhere:** plain Python functions, or any
  [MCP](https://modelcontextprotocol.io) server.
- **Memory:** kept in memory, SQLite, Postgres, Redis or Chroma, and
  facts that remember when something was true.
- **Search your documents (RAG):** loaders for PDF, Word, PowerPoint,
  Excel and web pages, text splitting, and vector stores.
- **Safety:** decide which tools need a person's approval, block
  tools, check inputs and outputs, run tools in a sandbox, and keep a
  tamper-evident log.
- **Limits:** caps on cost and tokens for each user, and on turns and
  run time.
- **Neo4j:** let an agent answer from a graph database, and build
  knowledge graphs from your documents.
- **Serve it over HTTP:** `loom serve` gives you `/run` and
  `/stream` endpoints.
- **Measure quality:** run a test set through an agent and score it
  with `loom eval`. It can test agents built with other libraries too.
- **Tracing:** OpenTelemetry for Honeycomb, Datadog or any other
  backend.

## Learn more

- [Documentation](https://loomflow.app/docs): guides for every part
  of the library
- [LangGraph vs Pydantic AI vs LoomFlow](https://medium.com/@nautiyalanupam98/langgraph-vs-pydantic-ai-vs-loomflow-the-same-ai-agent-in-all-three-3f606acbb390):
  the same agent built in all three, 20 runs each
- [Examples](https://github.com/Anurich/LoomFlow/tree/main/examples):
  35 scripts you can run, from a basic agent to RAG and teams
- [API reference](https://loomflow.app/docs/api-reference)
- [Changelog](https://github.com/Anurich/LoomFlow/blob/main/CHANGELOG.md):
  what changed in each release

## Project status

Loomflow is before version 1.0 and changes quickly; read the changelog
before you upgrade. The test suite runs offline (no API key needed),
and type checks (`mypy --strict`) and lint (`ruff`) run on every
change.

## Contributing

Bug reports, questions and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/Anurich/LoomFlow/blob/main/CONTRIBUTING.md)
to set up the project and run the checks, or ask in
[Discussions](https://github.com/Anurich/LoomFlow/discussions) or on
[Discord](https://discord.gg/62bZrjpnFY).
To report a security problem privately, see
[SECURITY.md](https://github.com/Anurich/LoomFlow/blob/main/SECURITY.md).

## License

Apache 2.0
