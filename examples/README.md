# Examples

Thirty-five end-to-end examples that exercise Loom's own
primitives — loader, vector store, retriever-as-tool pattern,
multi-agent architectures, multi-user / session-continuity
primitives, the workflow + agent composition story, observability
sinks, the reasoning-effort dial, TOML / dict-form declarative
config, the shared-notebook workspace for multi-agent coordination,
provider-aware prompt caching, the TodoWrite-style living plan
primitive, the workspace lifecycle / self-improvement surface, and
the v0.11 wave (tool search, code mode, durable resume, rich HITL,
guardrails, evals, fallback chains, rate limiting, graph memory,
token-budgeted injection, per-role model routing). Nothing pulled in
from outside the framework.

## Agent + retrieval + memory

| File | What it shows |
|---|---|
| [`01_rag_pdf.py`](01_rag_pdf.py) | Single-agent RAG over a folder of PDFs. Loader → `RecursiveChunker` → `ChromaVectorStore` → `@tool` retriever → `Agent`. Picks the PDF backend with `--backend` (`pdfminer` by default, or `docling` / `unstructured`), one Chroma collection per backend. |
| [`02_specialist_debate.py`](02_specialist_debate.py) | Five domain specialists (IT / physics / medicine / finance / law), each with their own folder of PDFs and their own Chroma collection, composed via `Team.debate(...)` with a synthesising judge agent. |
| [`03_multi_user_sessions.py`](03_multi_user_sessions.py) | Multi-user namespacing + conversation continuity on **one** shared `Agent` + `InMemoryMemory`. Demonstrates that `user_id` is a hard partition (Alice's history never surfaces in Bob's recall) and that reusing `session_id` rehydrates prior turns as real chat history. Also shows tools reading scope via `get_run_context()`. |
| [`04_structured_outputs.py`](04_structured_outputs.py) | Type-safe structured outputs. Define a Pydantic `BaseModel`, pass it as `output_schema=`, get a validated typed instance back on `result.parsed`. Demonstrates schema-driven extraction (a `MeetingSummary` with nested `ActionItem`s, ISO dates, sentiment enum) from a raw meeting transcript. |
| [`05_memory_showcase.py`](05_memory_showcase.py) | Every memory backend behind one parameter. Walks through `inmemory` / `sqlite` / `chroma` / `postgres` / `redis` (Postgres/Redis skip gracefully without a DSN), demonstrates `profile(user_id=)` / `forget(user_id=)` / `export(user_id=)` GDPR ops, and shows the `Consolidator` extracting structured facts from raw chat episodes. The `memory=` parameter is the only thing that changes between backends. |

## Workflow primitives

Each file is small (50–200 lines) and demonstrates one workflow
pattern in isolation. Read them in order — each builds on the
previous one's vocabulary.

| File | What it shows | Needs OpenAI? |
|---|---|---|
| [`06_workflow_chain.py`](06_workflow_chain.py) | Linear `Workflow.chain([...])` of plain async functions. The simplest possible workflow shape — no LLM involved, no API key required. Touches `RunContext` propagation, `WorkflowResult.visited`, `per_step` introspection. | No |
| [`07_workflow_route.py`](07_workflow_route.py) | `Workflow.route(classifier, {"a": agent_a, ...})` — classify the question with a tiny model, dispatch to a specialist Agent. Demonstrates "Agent as a workflow node" composition with developer-controlled branching. | Yes |
| [`08_workflow_loop.py`](08_workflow_loop.py) | Refinement loop with cycles: `draft → review → judge → (revise → review → ... → END)`. Shows `add_router` with `END` sentinels, `max_visits_per_node` safety cap, and graceful cap-exceeded handling via `try/except RuntimeError` + the in-place state dict. | Yes |
| [`09_workflow_as_tool.py`](09_workflow_as_tool.py) | `wf.as_tool()` — the opposite composition direction. An open-ended customer-support `Agent` has a deterministic refund workflow available as a tool. The agent's audit log records the workflow call as a `tool_call` / `tool_result` pair under one `user_id` (give the workflow its own `audit_log=` to log each step too). | Yes |
| [`10_workflow_architecture.py`](10_workflow_architecture.py) | Agent with `architecture="self-refine"` inside a workflow chain. Demonstrates that workflow shape and agent architecture are orthogonal axes — the architecture is encapsulated inside the agent step; the workflow doesn't see the internal draft → critique → refine iteration. | Yes |
| [`11_workflow_custom_step.py`](11_workflow_custom_step.py) | Agent wrapped in a custom `async def` step. For when "just call agent.run(prev_output)" isn't enough — multi-field prompt formatting, capturing `RunResult` metadata (tokens, turns) into workflow state, post-processing the agent's output. | Yes |

## Observability

| File | What it shows | Needs OpenAI? |
|---|---|---|
| [`12_audit_log.py`](12_audit_log.py) | `InMemoryAuditLog` + `FileAuditLog` — HMAC-signed audit entries written from both Agents (`run_started` / `tool_call` / `tool_result`) and Workflows (`step_started` / `step_completed`). Demonstrates tamper detection via `verify_signature` and seq-counter recovery across process restart. | No |
| [`13_telemetry.py`](13_telemetry.py) | `InMemoryTelemetry` + `ConsoleTelemetry` + `FileTelemetry` + `MultiTelemetry` — four "no collector required" sinks. Inspect the full trace tree (`loom.run` → `loom.turn` → `loom.model.complete` + `loom.tool`) via `.spans()` / `.metrics()`, see them live in stderr, append structured JSONL to disk for `jq` queries, or fan-out across all of them at once. Production path swaps in `OTelTelemetry` with no other code changes. | No |

## Model-tuning knobs

| File | What it shows | Needs API key? |
|---|---|---|
| [`14_effort_dial.py`](14_effort_dial.py) | One enum, every provider's reasoning-effort shape. Runs the same question at each effort tier on Claude Opus 4.7 (the only regime that takes the full `low → xhigh → max` range), shows the agent-default + per-call override pattern, and demonstrates `strict_effort=True` raising `EffortNotSupportedError` when wired to a model that can't honour it. | Anthropic |

## Declarative config

| File | What it shows | Needs API key? |
|---|---|---|
| [`15_config_file.py`](15_config_file.py) | `Agent.from_config("agent.toml")` and `Agent.from_dict({...})` — wire memory, runtime, telemetry, audit log, permissions, budget, architecture, skills, and MCP servers in one declarative file. Each backend block goes through the same resolver Agent uses for its kwargs, so anything you can build inline you can also declare in TOML / YAML / settings. Kwargs override matching cfg entries for things TOML can't express (callable tools, hooks, custom secret stores). | No |

## Multi-agent coordination

| File | What it shows | Needs API key? |
|---|---|---|
| [`16_shared_workspace.py`](16_shared_workspace.py) | `Workspace` — a shared notebook for multi-agent teams. Four specialists run in parallel, each writing one findings note without seeing the others' transcripts; a synthesizer then reads the notes (`list_notes` / `read_note`) and writes the recommendation into the same notebook. Notes are attributed to each agent's role automatically, and `WORKSPACE.md` is regenerated on disk as they arrive. Uses `gpt-4.1-mini`. | OpenAI |

## Persistent subagents and sandbox

| File | What it shows | Needs API key? |
|---|---|---|
| [`20_persistent_subagents.py`](20_persistent_subagents.py) | Every `Team.*` builder gives each worker a persistent id and a stable session per user, so workers remember earlier delegations across `run()` calls without one user's worker session leaking into another's. Inspects what the builder stamps on the coordinator, with the default registry and with the `persistent_subagents=False` opt-out. Runs on `EchoModel`. | No |
| [`21_sandbox_os.py`](21_sandbox_os.py) | `OSSandbox` — each tool call runs in a child process under the platform's kernel isolation (Seatbelt on macOS, Bubblewrap on Linux, a `FilesystemSandbox(SubprocessSandbox)` fallback elsewhere), so a tool can't touch files outside its roots or reach the network, and gets a minimal environment without the parent's API keys. Run it as a module: `python -m examples.21_sandbox_os`. | No |

## Cost optimization

| File | What it shows | Needs API key? |
|---|---|---|
| [`17_prompt_caching.py`](17_prompt_caching.py) | `Agent(prompt_caching=True)` — one boolean enables provider-aware prompt caching. **OpenAI**: parses `cached_tokens` from response, applies 0.5x discount automatically. **Anthropic**: injects `cache_control:{type:"ephemeral"}` on the last system block + last tool definition (2 of 4 breakpoints), parses `cache_read_input_tokens` / `cache_creation_input_tokens` from response, applies 0.1x read discount + 1.25x write premium (5m TTL) or 2x (1h TTL). Dict form for advanced: `{"enabled": True, "ttl": "1h", "cache_key": "user_42"}`. Live demo runs the same prompt twice and shows the cache-hit cost drop in `result.cached_tokens_in` + `result.cost_usd`. | OpenAI or Anthropic |

## Living plan (TodoWrite-style structured plan)

| File | What it shows | Needs API key? |
|---|---|---|
| [`18_living_plan.py`](18_living_plan.py) | `Agent(living_plan=True)` — wires `plan_write` + `plan_read` tools that maintain a structured `LivingPlan` the agent atomically rewrites each turn. Steps have `{description, status, finding}` where status is `todo`/`doing`/`done`/`blocked`/`skipped`. The plan tool returns the rendered plan back as markdown so it becomes load-bearing in the conversation — drift becomes structurally hard. When `workspace=` is also wired, the plan mirrors to a `kind="plan"` note and `recall_past_plans(query)` is auto-added for cross-run plan lineage. Plan auto-inherits the workspace via ambient when an `Agent` doesn't set its own. Per-run state via contextvar (concurrent runs on the same Agent have isolated plans). Example uses `ScriptedModel` so it runs offline — no API key needed. | No |

## Workspace lifecycle + self-improvement

| File | What it shows | Needs API key? |
|---|---|---|
| [`19_workspace_lifecycle.py`](19_workspace_lifecycle.py) | The workspace v0.10 lifecycle surface — eight features in one offline run. **Namespacing** (sub-buckets in one workspace; `list_notes` sees all by default). **Versioning** (every `update_note` snapshots `.history`; `list_versions` / `read_version` walk it). **Archive** (`archive_note` soft-hides; still readable by slug). **Questions** (`ask_question` / `answer_question` / `list_open_questions`, opt-in via `questions=True`; cross-author `mark_answered` carve-out). **Semantic search** (optional `embedder=` on the backend; `mode="semantic"|"hybrid"` with RRF). **Citation tracking** (`read_note` logs into a per-run set; `attribute_outcome(success=)` updates `cited_count` / `success_count` / `last_cited_at`). **Relevance-aware search** (`search_notes(boost_relevance=True)` ranks proven notes higher). **Retention** (`prune()` citation-aware GC — keeps what's been *used*, not just what's *recent*). Uses `InMemoryWorkspace` + a deterministic stub embedder, so no API key. Where 16 shows the workspace as multi-agent COORDINATION, 19 shows it as the substrate an agent gets smarter on, run over run. | No |
| [`22_run_until_goal.py`](22_run_until_goal.py) | `Agent(run_until=...)` — the run-until-done loop (the `/goal` pattern). After each architecture pass a small, fast **checker model** (`run_until={"checker": ...}`, falls back to the main model) judges whether a *measurable* stop condition holds; if not, the agent is re-prompted and runs again. Wraps any architecture by hanging a `GoalStopHook` off the existing framework stop-hook loop. Three first-class guardrails — `max_iterations`, `max_no_progress` (bail when N passes change nothing), and `max_cost_usd` — because an unbounded run-until loop is the #1 autonomous-agent failure mode. The hook records why it stopped under `session.metadata["run_until.exit"]` (`condition_met` / `max_iterations` / `no_progress` / `cost_cap` / `budget:*`). Accepts a `str` condition or a dict; also TOML-expressible via `from_config`. Runs offline with `ScriptedModel` worker + checker. | No |
| [`23_index_document.py`](23_index_document.py) | RAG ingest in one line: `index_document(path, store)` loads a file, chunks it, embeds + adds it to any vector store — the LangChain-parity ergonomic (`Chroma.from_documents`). The store is built ONCE with its `embedder=`; `index_document` / `store.add` reuse it (no embedder repeat). Contrast the `from_texts` / `from_chunks` *factories*, which build a fresh store each call. Runs offline with `HashEmbedder` + `InMemoryVectorStore`; swap in `OpenAIEmbedder` + `ChromaVectorStore(persist_directory=...)` for a real persistent index. | No |

The PDF examples (01, 02) read small sample PDFs from
`examples/data/`, which ship with the repo; a missing one is generated
again with `reportlab`. The on-disk Chroma indices are cached, so
later runs only re-execute the agent loop against OpenAI.

## v0.11 release features

Eight examples covering the v0.11 capability wave. All run **offline**
(no API key) against `ScriptedModel` / `EchoModel` / in-memory
backends. If an older loomflow is pip-installed, run them against the
working tree: `pip install -e .` (or `PYTHONPATH=. python examples/NN_....py`).

| File | What it shows | Needs API key? |
|---|---|---|
| [`24_tool_search_code_mode.py`](24_tool_search_code_mode.py) | **Tool search / deferred loading** — `Tuning(tool_search=True)` ships name+one-liner stubs instead of 30 fat schemas (prints the token estimate before/after, >70% drop); called tools hydrate to full schemas next turn; `keep_tools=` stays always-full. Then **code mode** — `make_code_mode_tools()` gives the model `search_api` + `run_code`, so it computes over a huge tool result in code and only the computed answer enters context. | No |
| [`25_durable_resume.py`](25_durable_resume.py) | **Durable checkpoint/resume** — `Tuning(checkpoint=True)` + `SqliteRuntime` snapshots the transcript each pass; a simulated crash mid-task, then `agent.resume(session_id=...)` continues from the checkpoint (no re-billing of prior turns), `list_checkpoints()` walks history, and resuming an *older* checkpoint id forks a new session. | No |
| [`26_hitl_approvals.py`](26_hitl_approvals.py) | **Rich human-in-the-loop** — the approval handler returns `ApprovalDecision` instead of a bare bool: `deny` with a reason, `edit` (tool runs with corrected args; audit logs `tool_call_edited` with the original), and `remember_allow` (asked once, cached for the rest of the run). Plain `bool` handlers still work. | No |
| [`27_guardrails.py`](27_guardrails.py) | **Guardrails** — `Agent(guardrails=[...])` at three stages: `PIIGuard` redacts an email + Luhn-valid card from the *input*, `InjectionGuard` wraps a poisoned *tool output* in untrusted-data delimiters (and flags the "ignore previous instructions" heuristic), `RegexGuard` blocks a topic outright — the run returns `interrupted` with `guardrail:<name>` and the model is never called. | No |
| [`28_eval_harness.py`](28_eval_harness.py) | **Eval harness** — `Dataset` (JSONL round-trip) + `EvalHarness` running cases concurrently; `ExactMatch`, `ToolSelectionAccuracy`, and an `LLMJudge` (scripted judge, `score:` line discipline); `report.summary()` + `assert_thresholds({...})` as a CI release gate (one passing, one deliberately failing). | No |
| [`29_resilience_governance.py`](29_resilience_governance.py) | **Model fallback + per-tenant rate limiting** — `FallbackModel([primary, backup])` fails over when the primary raises a 429 (never on auth/content-filter); `TokenBucketRateLimiter(rps=5, burst=2)` paces one user's burst with a stopwatch while a second user's independent bucket stays instant. Mentions `request_timeout_s=` per-request wall clocks. | No |
| [`30_graph_memory_and_budget.py`](30_graph_memory_and_budget.py) | **Graph memory + token-budgeted injection** — `recall_graph()` answers a 2-hop question ("where does alice's employer operate?") over bi-temporal facts, with **point-in-time** traversal: after a job change the current query walks the new edge while `valid_at=<March>` still finds the old employer's city. Then `Tuning(memory_token_budget=400, memory_decay_half_life_days=30)` shrinks a 29k-char recalled block to ~1.6k, relevance×recency-ranked, working blocks pinned. | No |
| [`31_model_routing.py`](31_model_routing.py) | **Per-role model routing** — "plan expensive, execute cheap" inside ONE agent: `PlanAndExecute(planner_model=<frontier>, executor_model=<cheap>)` and `TreeOfThoughts(evaluator_model=<cheap>)`. Recording fakes prove which model served which call (planner 1 call, executor N calls, scorer calls all rerouted). Also covers the between-agents version via `Team` workers each carrying their own `model=`. Same kwargs on `ReWOO`/`Reflexion`/`SelfRefine`. | No |

## Later additions

| File | What it shows | Needs API key? |
|---|---|---|
| [`32_decisions.py`](32_decisions.py) | **System One decisions** (`loomflow.decisions`) — typed probabilistic judgments (`Choice`/`Score`/`Noul`) instead of generated text, backed by TypeSafe's Jev (`JevModel`), any LLM (`LLMDecisionModel`), or a scripted fake. Demos all four seams: `Team.router(decider=...)` classification, `run_until={"decider": ...}` goal checks with uncertain-band fallback, `DecisionApprovalPolicy` (allow / escalate / deny by calibrated risk), and `DecisionGuard` semantic guardrails. Runs on scripted decisions. | No |
| [`33_decisions_images.py`](33_decisions_images.py) | Decisions about an image: is something there, where is it (`Box`), what colour, how much of the image it covers. Scripted by default; runs on real Jev when `TYPESAFE_API_KEY` is set. | No (optional TypeSafe) |
| [`34_studio.py`](34_studio.py) | **Studio** — records a small support bot (two versions of an agent, an approval, a redaction, an error, a workflow, two eval runs) and browses it with `loom studio --db .loomflow/studio-demo.db`. | No |
| [`35_neo4j_graphrag.py`](35_neo4j_graphrag.py) | **Neo4j: vector store + knowledge graph + graph tools** — one `Neo4jGraph` connection backs a `Neo4jVectorStore` (filters, hybrid search), `graph.add_triples()` (no APOC) linked to the source chunks, a `retrieval_query=` that returns each vector hit with its one-hop entities (GraphRAG), and an agent using `await graph.tools()` — a schema tool plus a read-only Cypher tool that refuses writes. Needs a running Neo4j. | OpenAI + Neo4j |

## Run

```bash
# .env should contain OPENAI_API_KEY=sk-...
python examples/01_rag_pdf.py
python examples/02_specialist_debate.py
```

## What's wired up

```
01_rag_pdf.py
─────────────
  examples/data/general/
    company_handbook.pdf
    engineering_guide.pdf
    security_policy.pdf
    support_runbook.pdf
        │
        ▼  load_pdf(pdf, backend=...)
    Document(content=<markdown>)
        │
        ▼  RecursiveChunker(chunk_size=600).split(...)
    list[Chunk]
        │
        ▼  ChromaVectorStore.add(chunks)   (persisted on disk)
    indexed collection 'general_docs_<backend>'
        │
        ▼  @tool search_docs(query): wraps store.search(query, k=4)
    Agent(model="gpt-4.1-mini", tools=[search_docs])

02_specialist_debate.py
───────────────────────
  examples/data/it/         examples/data/physics/    ...
    it_runbook.pdf            physics_notes.pdf       ...
        │                         │
        ▼                         ▼
  Chroma 'it_docs'         Chroma 'physics_docs'      ...
        │                         │
        ▼                         ▼
  search_it_docs           search_physics_docs        ...
        │                         │
        ▼                         ▼
  Agent (IT tech)          Agent (Physicist)         ...

  Team.debate(
    debaters=[it, phys, med, fin, law],
    judge=Agent("...synthesis judge..."),
    rounds=1,
  )
```
