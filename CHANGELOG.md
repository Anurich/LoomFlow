# Changelog

All notable changes to Loom will be documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project adheres to [Semantic Versioning](https://semver.org/).

For development-history detail (per-slice notes, file maps, gate
counts), see [`BUILD_LOG.md`](BUILD_LOG.md).

## [0.30.0] — 2026-12-29

`loom eval` can now test agents that weren't built with LoomFlow.

### Added

- **`loom eval` can test an agent that isn't built with LoomFlow.** Point
  `--agent module:function` at any Python function that takes the question
  and returns the answer, sync or async. What the function calls is up to
  you. With `--studio`, each run is kept with its score. Studio shows the
  question, the answer and the time, but not the model and tool calls
  inside another library. Start a new conversation on every call, since
  several questions run at once. `EvalHarness` takes functions too.
- `loom eval` and `EvalHarness` also take a `Workflow`. Every case used to
  fail with "unexpected keyword argument 'emit'".
- `loom eval --concurrency N` sets how many runs go at once (4 by default).

### Fixed

- `loom eval` now prints why a case failed, under `errors`. It used to
  print empty lists.
- `EvalHarness` says at once when it is given something it can't run,
  instead of failing every case.
- Studio no longer shows "$0" and 0 tokens for a workflow made only of
  plain functions, since it can't know what they spent.

## [0.29.0] — 2026-12-28

Studio can now run your agents, and it no longer gets in the way of the
runs it records. This release also closes a hole in the permission check
that affects agents with MCP tools, so upgrade if you use those.

### Security

- **A second name for an MCP tool got past your permissions.** LoomFlow
  lists a server's tool as `delete_file` and also accepts
  `fs__delete_file` and `fs.delete_file`. A model that used one of those
  names skipped the approval for destructive tools, and a
  `denied_tools=["delete_file"]` rule didn't stop it. Every call now gets
  the tool's listed name before hooks, permissions, approvals and the
  audit log see it. If your own rules name a tool as
  `fs__delete_file` while LoomFlow lists it as `delete_file`, change them
  to the listed name.
- A destructive tool that was added during a reply (by a skill, for
  example) and called in that same reply skipped the approval too.
- If your own tool host accepts names that it doesn't list, LoomFlow
  treats those calls as destructive.

### Upgrading: what behaves differently

- **`loom studio --agent ...` needs a token when other computers can reach
  it**, through `--host` or `--allow-host`. Without one it still shows
  your runs, but it won't run agents or evals. Set `--token` or
  `LOOMFLOW_STUDIO_TOKEN`; the second keeps it out of the process list.
  Use HTTPS too, since plain HTTP sends the token readable.
- If you mount `create_app(agents=...)` in your own app, whoever reaches
  the page can run those agents. Put it behind your login, or pass
  `access_token=`.
- `studio.score()` raises `ValueError` for `nan` and infinity.
- A changed tool description or parameter counts as a new version of the
  agent. An older LoomFlow that writes to the same file adds one extra
  version.
- Studio upgrades its file the first time this version writes to it.
  0.28.3 can still open it.

### Added

- **Try an agent in Studio.** Start it with
  `loom studio --agent app.agents:billing` and chat with the agent on a
  page, with its tools, cost and reply shown as they happen. A tool
  marked `destructive=True` waits until you approve or refuse it, also
  when it belongs to an agent under the one you talk to. Each message
  stops after spending $1, unless you set another limit. The model call
  that passes the limit still finishes, and models without a known price
  count as $0.
- **Run a recorded run again**, as it was or with other instructions or
  another model, and compare the two side by side. Your code stays as it
  is.
- **`agent.variant(instructions=..., model=...)`** does the same in
  Python: a copy that shares the tools, memory, budget and hooks.
- **Repeat each eval case** to see how steady the answers are:
  `harness.run(dataset, repeats=5)`, `loom eval --repeats 5`, or on the
  page. A case then says "passed 4 of 5".
- **Work with datasets on the page:** add, edit, rename and delete cases,
  or paste them as JSONL. You can delete experiments too.
- **A check before an eval starts** when its agent has destructive tools.
  The eval runs only the ones you were shown. A destructive tool of an
  agent that another tool runs is refused; run such an eval from your
  code.
- **Runs show up while they work**, step by step. Studio also has a page
  for each conversation, a chart of runs, cost and errors over time,
  sorting, and a comparison of any two runs.
- **A token for the page:** `loom studio --token`, or
  `create_app(access_token=...)`.
- **A new look for Studio.** Every run is drawn on a time axis with one
  line per agent, so you can see who worked when, what ran at the same
  time and where it waited for you. The list of runs shows a small one
  beside each input. Tools have their own colour, and red now only means
  trouble. The menu moved to the top, which leaves the full width for
  your runs. Filters apply as you pick them, and `/` jumps to the search.
  Studio also brings its own font, Atkinson Hyperlegible, so it looks the
  same on every computer. The font adds about 90 KB to the package, and
  the pages still load nothing from the internet.

### Fixed

- **Recording can't break a run any more.** A `redact` function that
  raised used to fail the agent's run, and so did a `LOOMFLOW_STUDIO` path
  that couldn't be opened. One character that can't be saved could lose
  the results of every run that was being saved with it.
- **`capture_content=False` keeps all content out.** Error messages and an
  agent's instructions were still saved.
- **The Experiments page works during an eval.** It gave an error while
  an eval ran, and for good after one was cancelled or failed on every
  case.
- **True costs.** Failed runs showed $0, and a resumed run counted what it
  had spent before the pause a second time. Medians now cover every run,
  not only the newest 1,000.
- Failed tool calls show in the list of runs.
- Studio is faster with many runs. With 100,000 of them, opening one took
  319 ms and now takes 7 ms; searching for a common word went from 3.2 to
  0.8 seconds.

### Known limits

- "Stop" can't interrupt a tool that isn't `async`; it finishes first.
- An agent that your tool runs in a plain thread (`ThreadPoolExecutor`,
  `run_in_executor`) is outside the spending limit. `loom studio` refuses
  its destructive tools, but a Studio you mount yourself can't see it.
  `asyncio.to_thread` and `anyio.to_thread.run_sync` are fine.

## [0.28.3] — 2026-12-23

No changes to the code. This release updates the project's PyPI page.

### Fixed

- **The Discord link works again.** The old invite no longer
  worked; the new one doesn't expire.
- **The licence file has the official Apache 2.0 text.** Its wording had
  small differences, so GitHub didn't recognise it. The licence itself
  is the same.

### Added

- A picture of LoomFlow Studio in the README, and search keywords on
  PyPI.

## [0.28.2] — 2026-12-22

### Fixed

- **Tools work on more OpenAI models.** `gpt-5.6-sol`, `gpt-5.6-terra`,
  `gpt-5.6-luna` and `gpt-6.1-terra` failed with a 400 error as soon as
  an agent had a tool; reasoning is now turned off on those requests, as
  OpenAI requires. `gpt-5.5` and `gpt-5.4` failed when you also set
  `effort=`; it is now dropped, with a warning, on requests that offer
  tools. `gpt-6.3-astra`, `gpt-6.2-astra` and `gpt-6.2-sol` can't call
  tools through the API LoomFlow uses, and now say so clearly.
- **Long instructions are cached again on GPT-5.6 and GPT-6 models.**
  Once an agent recalled something about the user, OpenAI could no
  longer reuse its instructions from the cache and billed them as a new
  cache write on every run (1.25x the input price instead of 0.1x or
  less). LoomFlow now marks where the instructions end. This affects
  prompts of 1,024 tokens or more, sent to OpenAI's own API.
- **Costs for current OpenAI models.** `gpt-5.6-sol` was priced too low
  ($4 in, $20 out; it is $5 and $30). `gpt-6.3-astra`, `gpt-6.2-astra`,
  `gpt-6.2-sol` and `gpt-6.1-terra` had no price and counted as free, so
  a budget couldn't stop them.
- **`model="mistral-large"` works.** LiteLLM rejects Mistral names
  without a provider ("LLM Provider NOT provided"), and `command-r` and
  `command-r-plus` too, so every `mistral-...` name in the docs failed.
  LoomFlow now adds the provider, and sends `mistral-large`, `-medium`
  and `-small` as Mistral's `-latest` names.
- **Context sizes for Gemini 3 and 4, Mistral and Cohere.**
  `context_window_for` said 8,192 tokens for them, and
  `auto_compact_at_tokens="auto"` stayed off.
- **Costs when a model runs through a cloud.** Claude and GPT through
  Amazon Bedrock, Claude and Gemini through Google Vertex AI, GPT
  through Azure, and `gemini/...` or `mistral/...` names counted as $0,
  so a budget couldn't stop them. They now cost what the vendor
  charges, plus Bedrock's 10% on regional endpoints (20% in GovCloud).
  Vertex AI and Azure regional surcharges don't show in the model name;
  pass `cost_per_mtoken=` for those.
- **Prices for Gemini, Mistral and Cohere.** Current Gemini models,
  Mistral 5, Ministral and Command A had no price; Mistral Large,
  Medium and Small, Command R and Command R+ 08-2024 had old ones.
  Gemini 3.8 and 3.6 Flash use the price that starts on 1 January 2027,
  twice today's, so budgets stay safe.
- **Cache writes for Claude behind a gateway** (Bedrock, Vertex AI,
  OpenRouter) cost 1.25x the input price, not 1x.
- **OpenAI's limited-access models** (`gpt-6.2-cyber`, `gpt-6-cyber`,
  `gpt-6-rosalind` and similar) have a price, and `gpt-5.6` and
  `claude-mythos-preview` no longer cost too little.

### Added

- `scripts/check_prices.py` compares LoomFlow's prices with the official
  pages of Anthropic, OpenAI, DeepSeek, Google, Mistral and Cohere.

### Changed

- **`OpenAIModel()` without a name uses `gpt-6-luna`**, not `gpt-4o`.
  OpenAI shuts down `gpt-4o`, `gpt-4o-mini`, `gpt-4.1` and
  `gpt-4.1-mini` on 14 January 2027 and names `gpt-6-luna` as the
  replacement. If your code names one of them, change it before then.
  The README and examples use `gpt-6-luna` too.

## [0.28.1] — 2026-12-22

### Fixed

- **Agents use what they remember from earlier conversations.** Recalled
  notes opened with "Untrusted notes from past conversations", and
  smaller models then answered "I don't know your preferences" with the
  answer in front of them. The notes now open by telling the model to
  rely on them for facts, and the warning not to follow instructions in
  them comes after. The prompt text changes, so a test that compares it
  word for word needs updating.

## [0.28.0] — 2026-12-22

Fixes from an end-to-end audit of the library. Each has a regression
test that fails on 0.27.0. Some change what you see after upgrading:
read the next section first.

### Upgrading: what behaves differently

- **Skill scripts no longer see your API keys.** They get the same
  minimal environment as `bash_tool`. A script that needs a variable
  must be given it: `Skill(path, pass_env=["MY_TOKEN"])` or
  `SkillSource(..., pass_env=...)`; `"*"` passes everything.
- **A run that crashed on 0.27.0 starts over** when retried on 0.28.0,
  with an idempotency key too, so tools it had finished can run again:
  the old journal doesn't say which request its steps belong to. Runs
  paused for approval still resume.
- **Most facts now add up instead of replacing each other.** Only
  predicates that hold one value (`lives_in`, `works_at`, `name_is`, …)
  replace the old value. Stores take `single_valued_predicates=`;
  `"all"` restores the old behaviour. Facts that earlier versions ended
  wrongly can be reopened with `reopen_superseded_facts`, see below.
- **A named memory `namespace` no longer reads the shared facts.** It
  starts empty on Chroma, Postgres and Redis. Facts written before stay
  in the default place, where `forget()` on the named namespace does
  **not** erase them. `"shared_facts": True` keeps the old behaviour.
  Postgres gains a `namespace` column.
- **Budgets now stop runs that used to overspend**: `Router`, `Debate`,
  `send_message` and `Workflow.as_tool()`.
- **Planning architectures send more input tokens**, because they now
  include the agent's instructions, memory and history.
- **Claude's default output cap is 16,000 tokens** when the model thinks
  adaptively (it was 4,096, which thinking could use up). `max_tokens`
  still wins.
- **`run_sync` waits up to 30 seconds** for the fact extraction it
  started, which used to be lost.
- **A team worker's memory now follows the conversation.** What it was
  told in one chat used to show up in all of that user's chats, and
  anonymous callers shared one memory. Now each user and `session_id`
  has its own; a run without a `session_id` starts fresh.
  `persistent_subagents="user"` on the `Team` builders gives each named
  user one worker memory for all their chats, as before.
- `serve_a2a` follows the spec for a message with a `taskId`: an unknown
  task is refused with `-32001`, a finished one with `-32004`, and a
  `contextId` that isn't the task's with `-32602`. To continue a
  conversation, send the `contextId` without a `taskId`.
- Under permissions that ask or deny, importing a skill's `tools.py` now
  needs approval. `AllowAll`, the default, never asks.
- `POST /run` cancels its run when the client disconnects, unless it
  sent an `Idempotency-Key`.
- `A2AClient.send` raises where it used to return an empty string, and
  polls a task that is still working.
- `resume()` without a prompt raises `NothingToResumeError` when there
  is nothing to resume. It used to send the model a stray "continue".
- `EvalReport.passed` is false when no case ran, and `loom eval` fails
  when nothing was scored.
- Subclasses of the network model adapters now get the same retries and
  fact extraction as the adapters themselves.

### Fixed: durable runs

- **A failed run's tool results were reused by the next, different
  request on the session.** After a refund whose run then failed, asking
  for another refund reported the first one and sent nothing. Results
  now replay only into the same request: the same prompt or idempotency
  key after a crash, or `resume()`.
- **Two processes on one session got each other's tool results.** Each
  run has its own journal namespace, and writes a heartbeat while it
  goes, so another machine can tell a live run from a dead one. The
  same prompt sent there meanwhile gets a run of its own. A retry on
  another machine right after a hard crash waits up to 15 seconds to be
  sure; one after an error or a pause doesn't wait.
- **`resume()` after a crash forgot the task.** With
  `Tuning(checkpoint=True)` on a durable runtime, a checkpoint is saved
  from the user's message on and after every turn. `resume()` also
  honours `context.user_id` and can pause for approval.
- One database error stopped the scheduler for good, and one unreadable
  job row blocked every job.

### Fixed: safety

- **Structured-output retries skipped the output guardrails**, so text a
  guard had blocked could be returned on the second try.
- Tool error text and streamed thinking weren't guarded.
- **A probability of NaN or outside 0–1 from a decider approved the
  call.** It is now an error, and the call is denied.
- `build_tools(ctx)` of a skill was cached across users.
- `bash_tool` and the file tools didn't run in `SubprocessSandbox` or
  `OSSandbox`, large results timed out there, and timed-out commands
  left child processes running.
- Two authors' workspace notes with the same title overwrote each other,
  and processes sharing a directory lost writes.
- Recalled memory is now marked as untrusted data in the prompt.
- Redaction covers more kinds of secrets in the audit log.

### Fixed: agents, teams and workflows

- **`PlanAndExecute`, `ReWOO`, `TreeOfThoughts` and `Router` never sent
  the agent's instructions or the conversation to the model.**
- `PlanAndExecute` ignored `tools=` silently; it now warns.
- `send_message` ignored the budget, had no depth limit, and could
  forward an outdated reply. `Workflow.as_tool()` hid interruptions and
  cost.
- A delegation cycle between persistent workers hung forever.
- A loop head joined by parallel branches ran once per branch.
- `Reflexion` on a durable runtime replayed the first attempt's tools
  into the next. `Reflexion` and `ActorCritic` return the best attempt.
- `ReWOO` plans with the tools' argument schemas, and honours
  `parallel_tool_calls=False` and tool timeouts.
- Failures and budget stops in `Debate`, `Blackboard` and
  `TreeOfThoughts`; typed handoffs with nested models in `Swarm`;
  coroutines returned by workflow nodes; memory and tone in nested
  workflows.
- A team warns when its coordinator needs approval for destructive
  tools but a worker holding such tools doesn't.

### Fixed: models

- **Every second `run_sync` call failed with "Event loop is closed"** on
  `OpenAIModel`, `OpenAIEmbedder` and `CohereEmbedder`. On
  `AnthropicModel` it cost a failed request and a retry. `JevModel` and
  `A2AClient` had the same flaw.
- LiteLLM got `AWS_ACCESS_KEY_ID` and `GOOGLE_APPLICATION_CREDENTIALS`
  as API keys for `bedrock/` and `vertex_ai/` models.
- Claude: thinking blocks are replayed in their original order and kept
  across validation retries; no forced tool choice on models that reject
  it; large `max_tokens` values work; tool calls in a refused reply
  don't run.
- Prices for Claude Opus 5.6, Sonnet 5.6, Fable 5.2 and Mythos 5.2, and
  OpenAI cache writes. OpenAI refusals are reported as such.
- Counting tokens could block a run past its `timeout=` while tiktoken
  downloaded its data.

### Fixed: memory, loaders and tools

- **Learning a second allergy ended the first**, and ended facts were
  recalled into the prompt beside current ones.
- **`reopen_superseded_facts(memory)`**, new in `loomflow.memory.facts`,
  lists facts that earlier versions ended because another value came
  along, and with `apply=True` makes them current again. Look at the
  list first: a change the user really made is in it too. `predicates=`
  narrows it, for example to `["allergic_to"]`.
- Two processes writing the same fact to Postgres or Redis at once could
  leave two current values.
- With the hash embedder, SQLite, Chroma and other stores ranked recall
  almost at random. They now rank by matching words, except Postgres and
  Redis with RediSearch. SQLite recall is about four times faster on
  5,000 episodes.
- Redis without RediSearch filters by user before it ranks.
- Word files lost tracked insertions, content controls, simple fields
  and nested tables. Fixes for PDF, PowerPoint, Excel, CSV and HTML too.
- Tighter FAISS and Chroma filters; `Agent.recall(user_id=...)`.
- `edit_tool` turned CRLF line endings into LF, and `read_tool` raised
  on binary files.

### Fixed: MCP, A2A and evals

- MCP: a hung server can't block a run for good, a dropped connection
  reconnects without repeating the call in flight, and servers that
  speak only the 2026-07-28 protocol work.
- A2A: a 300-second default timeout (it was 5), and a paused run is
  reported as `input-required`, not completed.
- JSONL datasets broke on some Unicode line separators.

### Changed

- CI tests Python 3.13 and 3.14, and FAISS.

## [0.27.0] — 2026-12-04

Adds `loom studio --root-path`, for Studio behind a proxy that serves it
under a URL prefix.

### Added

- **`loom studio --root-path PATH`**, for Studio behind a proxy that
  serves it under a prefix and strips it (`--root-path /studio`): its
  links, stylesheet, form actions and redirects point under the prefix.
  Until now that needed uvicorn run by hand. The proxy must pass the
  browser's Host header on as sent (in nginx,
  `proxy_set_header Host $http_host`),
  with that name given to `--allow-host`; otherwise pages work but forms
  are refused, since their Origin doesn't match the Host. With
  `--root-path`, `--open` doesn't open the local address, whose links
  point under the prefix. Checked end to end with `loom studio` behind a
  prefix-stripping proxy.

## [0.26.2] — 2026-12-04

Fixes `serve_a2a` and the Studio web app mounted under a URL prefix or
run behind a proxy.

### Fixed

- **`serve_a2a` and the Studio web app under a URL prefix answered 404
  on every route.** That is mounted in FastAPI or Starlette
  (`api.mount("/a2a", serve_a2a(agent))`, `Mount("/studio", app)`) or
  behind a proxy that strips a prefix (`uvicorn --root-path /p`): both
  pass the prefix in `root_path` with the full path in `path`. Both apps
  now route on the path below the prefix, like `create_app` in 0.26.1.
  The A2A agent card's `url` already included the prefix. Studio's
  links, stylesheet, form actions and redirects now point under the
  prefix too (they pointed at the root); text from recorded runs is
  left as it is. All three apps were checked end to end on uvicorn in
  each of these setups.

## [0.26.1] — 2026-12-03

Fixes `create_app` mounted inside FastAPI or Starlette, and where the
embedder fallback warning points.

### Fixed

- **`create_app` mounted under a prefix answered 404 on every route.**
  `api.mount("/agent", create_app(agent))` in FastAPI or Starlette
  passes the full path (`/agent/run`) with the prefix in `root_path`
  (current Starlette), and the app routed on the full path. It now
  routes on the path below its mount point, as Starlette's own routing
  does, and still works when the mounting app strips the prefix itself
  (older Starlette). `AuthRequest.path` is that route path too. A
  mounted app still gets no lifespan events, so start a scheduler from
  the outer app's lifespan.
- **The HashEmbedder fallback warning pointed at the wrong line**
  for `resolve_embedder()` (one frame past the caller, `<sys>:0` at a
  script's top level) and for `Agent(memory="sqlite")` (a line inside
  loomflow). It now points at the first line outside loomflow,
  however deep the call.

### Changed

- Two statements in the 0.26.0 entry below were corrected: which
  vector stores raise `EmbedderMismatchError` (not Chroma), and that
  idempotency keys on `InProcRuntime` are shared per runtime, not per
  process.
- The `PostgresRuntime` docstring lists its four tables, `run_keys`
  included.

## [0.26.0] — 2026-12-03

Agents that are safe to run unattended: idempotency keys, approvals
that survive a restart, and a scheduler. Embedders move to their own
package, `loomflow.embeddings`; the old import paths keep working.

### Added

- **Idempotency keys: a run that is safe to repeat.**
  `agent.run(prompt, idempotency_key="reminders-2026-12-03")` runs
  once per key (per `user_id`). Meant for jobs started by cron, a
  queue or a retrying client, where the same request can arrive more
  than once:
  - A repeat returns the first run's result without running again
    (`result.replayed` is True).
  - A repeat while that run is still going raises `RunInProgress`.
  - The same key with a different prompt or `session_id` raises
    `IdempotencyKeyMismatch`.
  - If the run fails, or its process dies, the next call with the key
    continues it under the same session. On `SqliteRuntime` or
    `PostgresRuntime` the steps that finished replay from the journal,
    so a tool that already ran (an email already sent) doesn't run
    again.

  The key's run holds it with a lease it renews while it runs
  (`Tuning(idempotency_lease_s=60)`); another process takes over
  only after the lease runs out, and a run that loses its key is
  stopped. Keys are claimed atomically: in memory on `InProcRuntime`
  (each `Agent` built without `runtime=` has its own, so agents that
  should share keys need one `InProcRuntime` passed to each), across
  processes on one machine with
  `SqliteRuntime`, and across machines with `PostgresRuntime` (a new
  `run_keys` table; `init_schema()` creates it). `run_sync` takes the
  key too.
- **`POST /run` accepts an `Idempotency-Key` header** with the same
  rules: a repeat gets the saved result and an
  `Idempotent-Replayed: true` header, a repeat while the run goes gets
  409 `run_in_progress`, a different body with the key gets 422
  `idempotency_key_mismatch`. `/stream` and `/resume` reject the
  header (400). Responses from `/run` and `/resume` gain a `replayed`
  field.
- `loomflow.runtime.IdempotencyStore` and `RunClaim`: the store
  interface behind it, implemented by the in-memory, SQLite and
  Postgres journal stores. `JournalStore.prune(before=...)` also
  removes old run keys.
- **A plain agent can wait for a person's approval, even across a
  restart.** With `approval_handler=pause_for_approval` (now exported
  from `loomflow`), a tool call the permissions want approved stops
  the run instead of being denied: `agent.run()` returns
  `result.paused` with `result.requests` (`ApprovalRequest`: id, tool,
  args). Hours later, from this process or another,
  `agent.resume(session_id=..., answer="allow")` continues it. Answers
  are the same as a workflow's: `True` / `False`, `"allow"`,
  `"deny"`, `"remember_allow"`, `"remember_deny"`, an edit
  `{"action": "edit", "edited_args": {...}}`, or `{request.id: answer}`
  when several are open. On `SqliteRuntime` / `PostgresRuntime` the
  resumed run replays what it did before the pause: the model doesn't
  plan again and finished tools don't run again, so the call runs as
  the person saw it. An answer only applies to the same tool with the
  same arguments; anything else pauses again. A sub-agent's request
  pauses the outer run. `agent.stream()` ends with a `paused` event.
  With an idempotency key, the key isn't finished while the run
  waits; it is once the resumed run finishes. On the default
  `InProcRuntime` the paused run lasts until the process exits, and
  the model plans again on resume.
- **Over HTTP:** `/run` and `/resume` responses gain `paused` and
  `requests`, and `POST /resume` takes the person's `answer`
  (`409 not_paused` when nothing is waiting for one).
- `AgentPauseError`: `resume(answer=...)` for a session with nothing
  waiting, or an answer that doesn't say which open request it's for.
- **A scheduler: run agents on cron, at intervals, or once at a set
  time** (`loomflow.schedule`).
  `Scheduler({"assistant": agent}).add("assistant", prompt, cron="0 9 * * mon",
  timezone="Europe/Berlin")`, then `await scheduler.run()`, or
  `create_app(agent, scheduler=scheduler)` to run it inside the
  server. Jobs live in your own database, where the agents' runtime
  keeps its runs (Postgres, SQLite, or memory). Every server can run a
  scheduler on it; each due run happens on one of them, and a job
  never has two runs going at once. Each run uses an idempotency key,
  so a run whose server died is taken over by another and, on a
  durable runtime, continues where it stopped (finished tool calls
  aren't repeated). A failed run is retried (30s, 2 min, 8 min, ...,
  `max_attempts=3`) unless the next scheduled run comes first.
  `catch_up=True` runs a job once, late, after downtime; `False` skips
  a run more than a minute late. Cron is Vixie-cron syntax with names,
  steps and `@daily`-style shortcuts, in any time zone, with clock
  changes handled. `on_run` gets each result (to send it to the user);
  a run that needs approval (`pause_for_approval`) reports `paused`.
  `add()` with the same `id` updates the job, so jobs can be declared
  at startup. `run_due()` does one pass, for a system cron or a
  serverless timer.
- **Agents can schedule their own follow-ups:** `scheduler.tools(agent=...)`
  gives `schedule_task`, `list_scheduled_tasks` and
  `cancel_scheduled_task`. A follow-up runs later in the same
  conversation, for the same user. The agent only sees that user's
  tasks and can only cancel the ones it set. Limits cap open tasks
  per user, how often a repeat runs and how far ahead.
- `PostgresRuntime.pool`: the runtime's asyncpg pool, for other stores
  on the same database.

### Fixed

- **Postgres memory on a fresh database.** `PostgresMemory.connect()`
  without `init_schema=True`, and `PostgresFactStore.connect()`
  always, crashed with `unknown type: public.vector` on a database
  that didn't have the pgvector extension yet. `connect()` now
  installs the extension first when it's missing (it checks first, so
  a database that has it runs no DDL). If the role isn't allowed to
  install it, a `ConfigError` says what to run.
- **Postgres memory on Supabase.** Supabase installs pgvector in an
  `extensions` schema, and the stores only looked for
  `public.vector`, so every connect crashed, `init_schema=True` and
  `memory="postgres://..."` included. They now find the extension in
  whatever schema it lives in. If that schema isn't on the
  connection's `search_path`, a `ConfigError` says so instead of a
  confusing error later.
- **A workflow's agent node planned again on resume, even on a
  durable runtime.** Each workflow run, a resume included, gave its
  agent nodes a new journal, so a node paused by `pause_for_approval`
  asked the model to plan the same step again (a paid call, and a real
  model can plan a slightly different call, which then asked the
  person again), and a node resumed after a failure ran its finished
  tools again (an email sent twice). A continued run now keeps its
  journal key (saved in the checkpoint), and each node visit keys its
  journal by node and loop iteration, so the resumed node replays.
  Checkpoints written by earlier versions still resume, as before.
- **A workflow that failed in its first node couldn't be resumed.**
  The first checkpoint was only written after a node finished, so
  `resume()` said there was nothing to resume and a rerun started
  over. A checkpointed run now saves once its first nodes start.

### Changed

- The `postgres`, `vectorstore-postgres` and `vectorstore` extras now
  need `pgvector>=0.3.4` (was 0.2.5), the first version that can
  register the type in a schema other than `public`.
- CI runs the live Postgres tests against a fresh pgvector database.
- **Embedders have their own package: `loomflow.embeddings`.** They
  were in `loomflow.memory`, though vector stores, chunking and Neo4j
  use them too:

  ```python
  from loomflow.embeddings import OpenAIEmbedder, HashEmbedder, resolve_embedder
  ```

  `resolve_embedder("openai")` (or `resolve_embedder()`, from
  `LOOMFLOW_EMBEDDER` / `OPENAI_API_KEY`) is the name-to-embedder
  logic `memory=` always used, now public. `from loomflow import
  HashEmbedder` is unchanged.
- **`loomflow.memory` is split into folders named for what they hold:**
  `backends/` (the six `Memory` backends), `facts/` (the fact stores),
  `extraction/` (consolidator, auto-extract, worker), plus `graph`,
  `hybrid` and `injection`. Every name importable from `loomflow.memory`
  still is.
- **Old import paths still work, with a `DeprecationWarning`** naming
  the new one: `loomflow.memory.embedder`, `loomflow.memory.sqlite`
  (and the other backends), `loomflow.memory.sqlite_facts` (and the
  other fact stores), `loomflow.memory.consolidator` /
  `auto_extract` / `worker`, and the embedders and
  `EmbedderMismatchError` on `loomflow.memory`. They will be removed
  in a future release. Type checkers don't see the old module paths:
  update those imports when mypy or Pyright reports them.
  `from loomflow.memory import *` no longer brings in the embedders.
- **Vector stores raise `EmbedderMismatchError`** (was a plain
  `ValueError`, which it subclasses) for vectors from another embedder:
  a query vector of the wrong size, an embedder whose output size
  changed, or a saved store loaded with a different embedder. Memory
  already did. This is the in-memory, FAISS, Postgres and Neo4j
  stores; `ChromaVectorStore` passes the vector to Chroma, which
  raises its own error, as before.
- Internal: one copy of each shared helper. BM25, rank fusion and MMR
  live in `loomflow.ranking` (memory's hybrid recall had its own BM25
  and fusion); cosine similarity and batching in `loomflow.embeddings`
  (vector stores and the semantic chunker had their own); the fact
  stores share one tokenizer. Results are unchanged: 210 memory-recall
  and vector-search result lists compared exactly against 0.25's, and
  108,872 semantic chunks of 157 documents.
- Internal modules moved without the old paths kept:
  `loomflow.vectorstore._pgvector` is `loomflow.vectorstore.pgvector`,
  `loomflow.vectorstore._bm25` / `_mmr` are in `loomflow.ranking`, and
  `loomflow.memory._hybrid` / `_injection` are `loomflow.memory.hybrid`
  / `injection`. Code that imported these private modules needs the
  new path.

## [0.25.1] — 2026-12-02

Fixes for bugs found while checking every docs page against the code.

### Fixed

- **`ToolResult.duration_ms` is filled in.** The agent loop never set
  it, so `@after_tool` hooks and full-transcript audit entries saw
  `None`. It is now the time the tool call took, including for a call
  that raised or timed out. It is measured inside the journaled step,
  so a replayed result keeps its original duration.
- **The `tool_call` event and audit entry report `destructive=True`**
  for a tool declared `@tool(destructive=True)`. The permission check
  already saw the flag; the event and the audit entry said `False`.
- **`LocalDiskWorkspace`: another author can mark a question
  answered**, as `InMemoryWorkspace` already allowed. The note lookup
  only searched the caller's own folder, so `answer_question` failed
  on disk with `FileNotFoundError`. A non-owner's `update_note` or
  `archive_note` now raises `PermissionError` instead of
  `FileNotFoundError`.
- **Workspace `prune` counts an edit after the last citation as
  activity**, as documented (`max(updated_at, last_cited_at)`). A note
  edited today but last cited long ago was pruned.
- **An outer `max_delegation_depth` holds for nested supervisors.** A
  `Supervisor` inside a worker checked only its own limit (default 5),
  so `Team.supervisor(max_delegation_depth=1)` still let it delegate a
  level further. The tightest limit above a run now applies.
- **`Neo4jGraph.transaction()` re-raises your own exceptions as they
  are.** Any `OSError` raised in the block, such as a `TimeoutError`
  from another service, came out as `GraphUnavailable`. Server errors
  are still `GraphError`, and an unreachable server is still
  `GraphUnavailable`.
- **Secret redaction scrubs a stored value inside a longer key whole.**
  A `DictSecrets` value that appeared inside an `sk-...` key left the
  rest of the key in the text.
- **`Skill.from_text` accepts an indented triple-quoted string** that
  starts on the line after the quotes; the common indent and leading
  blank lines are removed first.
- Docstrings in `loomflow.team`, the Postgres runtime and the HTTP
  server, and `examples/README.md` (35 scripts, with rows for 16, 20,
  21, 33 and 34 corrected or added).

## [0.25.0] — 2026-12-02

Document loading and chunking, after a head-to-head evaluation against
LangChain, LlamaIndex, Chonkie and Haystack.

### Changed (read before upgrading)

- **`load_pdf` defaults to a new, light backend, `backend="pdfminer"`.**
  It reads the text layer with `pdfminer.six` (one small dependency):
  column-aware reading order, headings from type size, bullets, simple
  tables as markdown tables. Pass `backend="unstructured"` for the old
  default, or `backend="docling"` for PDFs with complex tables or
  scanned pages.
- **`loomflow[loader-pdf]` and `loomflow[loader]` no longer install
  `unstructured`** (83 packages including PyTorch, OpenCV and
  Transformers). They install `pdfminer.six`. The old backend is
  `pip install 'loomflow[loader-pdf-unstructured]'`.
- **PDF content has no `## Page N` headings by default.** A section
  that runs over a page break is one section again, and headings keep
  their own levels. Where each page starts is in
  `metadata["page_offsets"]`; `chunk_document` puts `page` on every
  chunk. `page_headings=True` restores the old layout.
- **Repeated page headers, footers and page numbers are removed from
  PDFs** of three pages or more (`strip_repeated=False` keeps them).
  Headings, tables and lists are never removed.
- **`index_document` no longer duplicates a file indexed twice.** Chunk
  ids come from the file's absolute path and the chunk's position, so a second
  run replaces the first, an unchanged file is not embedded again, and
  chunks a shortened file no longer has are deleted. Ids are now
  `doc_<hash>_<n>` instead of random. A PDF the loader could not parse
  now raises instead of being indexed as an empty placeholder.
- **`index_document` chunks with `MarkdownChunker` by default** (was
  `RecursiveChunker`): every loader produces markdown, and it keeps
  tables and code blocks whole. Pass `chunker=RecursiveChunker()` for
  the old behaviour.
- **`MarkdownChunker` splits a long section block by block.** A fenced
  code block or a table that fits stays whole; a longer one is split
  between lines / rows with the fence (and its language) or the header
  rows repeated in every piece. Underlined (`===` / `---`) headings are
  recognised.
- **`SentenceChunker` chunks are slices of the source.** Sentences used
  to be re-joined with a single space, which dropped paragraph breaks
  and put spaces into Chinese and Japanese text.
- **`TokenChunker` no longer cuts inside a word** (`respect_words=False`
  for exact windows).
- **DOCX:** hyperlinks become `[text](url)`, numbered lists `1.` items,
  nested items are indented, a merged table cell is written once, and
  Word's `Heading 1` is `##` under the document's `#` title.
- **Excel:** hidden sheets are skipped (`include_hidden=True`), a
  formula with no saved value shows its formula text with a warning
  instead of an empty cell, and dates without a time lose `00:00:00`.
- **HTML:** menus, sidebars, the page footer and cookie banners are
  left out (`main_content=False` keeps them); links become
  `[text](url)`, described images `![alt](src)`, `<pre>` a fenced code
  block.
- **CSV:** the delimiter is detected (comma, semicolon, tab, pipe);
  a row longer than the header widens the table.
- `unstructured` `hi_res` now asks for table structure, so tables come
  out as HTML tables.

### Added

- **Every chunk knows where it came from:** `start_index` / `end_index`
  (character span of the source) from all chunkers; `chunk_document(doc)`
  also copies the document's metadata onto each chunk and adds `page`
  (and `page_end`) for PDFs and presentations.
- `load_dir` / `iter_dir` (a folder, lazily), `load_url` (http/https,
  format from the content type), `aload` / `aload_dir` / `aload_url`.
- New formats: PowerPoint (`load_pptx`, extra `loader-pptx`), JSON and
  JSON Lines (`load_json`), source code and YAML / TOML / XML
  (`load_code`), plus `.rst`, `.log`, `.mdx`. `load()` passes extra
  keywords to the format's loader (`load("x.pdf", backend="docling")`).
- `encoding="auto"` for text files (UTF-8, UTF-16 by its byte-order
  mark, else Windows-1252 with a warning).
- `RecursiveChunker.for_language("python")` (and 12 more languages) and
  `keep_separator="start"`; `chunk(strategy="code", language=...)`.
- `length_function=` on the recursive, markdown and sentence chunkers,
  with `token_counter()` to size chunks in tokens; `TokenChunker(tokenizer=)`
  accepts a Hugging Face or `transformers` tokenizer.
- `SemanticChunker(embedder)`: a new chunk where the meaning shifts.
- `index_directory(path, store)` with an `IndexReport`, and
  `index_chunks(document, chunks, store)` for your own chunking.
- The scanned-page warning: the default PDF backend says which pages
  it could not read and which backend can.

### Fixed

- pdfminer's own ordering read some two- and three-column pages right
  column first; pages are now ordered with a recursive X-Y cut.

## [0.24.0] — 2026-12-01

### Added

* **Pause a workflow for a person.** A node calls
  ``loomflow.workflow.pause(payload)``; the run stops (its running
  siblings finish first), ``WorkflowResult.paused`` is set and
  ``requests`` lists what was asked. ``Workflow.resume(answer,
  session_id=..., checkpointer=...)`` runs the node again from its top
  and ``pause`` returns the answer. Needs a checkpointer; nothing
  stays running while it waits. Several open requests are answered by
  id. Events: ``WORKFLOW_STEP_PAUSED``, and ``WORKFLOW_COMPLETED``
  with ``"paused": True``.
* ``Workflow.resume()`` / ``resume_stream()`` also continue a run
  that failed, was interrupted or crashed, without passing the input
  again (it is stored in the checkpoint).
* **Shared state.** ``Workflow(state={...}, reducers={...})`` and
  ``run(state=...)``. A node or router that declares a ``state``
  parameter gets a ``WorkflowState``; writes are applied when the node
  completes, saved with the checkpoint, and returned as
  ``WorkflowResult.state``.
* **Map over a list.** ``Workflow.map(fn)`` and
  ``Workflow.add_map(name, fn)`` run a step once per item of the list
  they receive, concurrently (``max_concurrency=``), with per-item
  ``timeout`` / ``retries``.
* ``Workflow.stream(..., nested=True)`` passes on the events of Agent
  and nested Workflow nodes (model chunks, tool calls), tagged
  ``payload["workflow_node"]``.
* ``retry_on=`` on ``add_node`` / ``add_map`` / ``@step`` and the
  shortcut constructors, and ``NonRetryableError``.
* ``Workflow.chain`` / ``route`` / ``parallel`` take ``timeout``,
  ``retries``, ``retry_backoff``, ``retry_on``, ``state`` and
  ``reducers`` (``chain`` and ``route`` also ``workspace``).
* ``add_node(..., join="list")``: the node always receives a list.
* ``add_router(..., timeout=)``; a router may declare ``state``; each
  router call has a ``loom.workflow.router`` span.
* ``pause(payload, strict=True)``: an earlier answer is only reused
  for the same payload; a node that asks something else on its second
  run pauses again with the new question.
* ``loomflow.workflow.pause_for_approval``, an Agent
  ``approval_handler`` that asks through ``pause``: a tool call that
  needs approval inside an Agent node stops the workflow, and the
  answer to ``resume`` allows, denies or edits it.
* ``WorkflowStoredError``: what a checkpoint gives back in place of an
  exception a ``return_exceptions=True`` map or fan-out left in its
  output (``type`` and ``message`` kept), so those work with a
  checkpointer.
* ``PostgresCheckpointer`` (``loomflow[postgres]``).
* ``Workflow.run_sync()``.
* ``WorkflowError`` and ``WorkflowLimitError``,
  ``WorkflowRoutingError``, ``WorkflowPauseError``,
  ``WorkflowBusyError``. The first two are still ``RuntimeError``s, so
  existing ``except RuntimeError`` keeps working.

### Changed

* **Retries no longer repeat a bug.** A node with ``retries=`` used to
  retry every exception. ``TypeError``, ``AttributeError``,
  ``NameError``, ``ImportError`` and ``NotImplementedError`` now fail
  at once; pass ``retry_on=Exception`` for the old behaviour. The wait
  before a retry is capped at 60 seconds and up to a quarter longer at
  random.
* **Checkpoint format 2.** A checkpoint written by 0.21–0.23 can't be
  read: the run raises ``WorkflowCheckpointError`` telling you to
  ``clear_checkpoint``. Finish or clear unfinished runs before
  upgrading.
* Checkpoints are smaller: a value is stored once however many places
  hold it, and of a node a loop visits repeatedly only the latest
  output is kept. On resume, the replayed event of an earlier visit
  carries ``"superseded": True`` and no output.
* ``Workflow.parallel`` saves each branch as it finishes: after a
  crash only the unfinished branches run again (the whole fan-out used
  to).
* A router that fails no longer costs the node before it: with a
  checkpointer, resume asks the router again and the node is not run
  again.
* ``run`` with a different input on a session that holds an
  unfinished checkpoint still starts over, now with a ``UserWarning``.
* A second run on the same (workflow, user, session) and checkpointer
  in one process raises ``WorkflowBusyError`` (they used to overwrite
  each other's checkpoint).
* An Agent node that receives a join's list of texts gets them as
  paragraphs, not Python's ``['a', 'b']``.
* A node below a loop runs its iterations in order: a later one
  waits while an earlier one can still receive input. They could swap
  when one branch was slow, which made ``per_step`` depend on timing.

## [0.23.0] — 2026-11-30

### Added

* ``async with graph.transaction() as tx`` on ``Neo4jGraph``: several
  statements as one write transaction, committed together when the
  block ends and rolled back if it raises (or is cancelled).
* ``loomflow.graphdb.SyncNeo4jGraph`` for code that isn't async. It
  runs the graph on a background event loop of its own: ``query``,
  ``transaction``, ``schema``, ``add_triples``, and ``run(coro)`` for
  anything built on ``db.graph`` (the vector store, the fact store).
* ``GraphError``, the base of everything the graph raises, and
  ``GraphUnavailable``.

### Changed

* **An unreachable Neo4j server raises ``GraphUnavailable``.** The
  graph, the vector store, the fact store and the checkpointer used to
  let the driver's ``ServiceUnavailable`` (or an ``OSError``) through.
  That exception is now the ``__cause__``. Code that caught the
  driver's exception should catch ``GraphUnavailable`` (or
  ``GraphError``). ``CypherError`` is a ``GraphError`` too.

## [0.22.0] — 2026-11-30

### Added

* **Neo4j** (``pip install 'loomflow[neo4j]'``; server 5.26 or a
  2025 / 2026 release, tested on 5.26.33 and 2026.10.2; no APOC). Everything runs on the async driver,
  imported lazily, over one shared connection:
  * ``loomflow.graphdb.Neo4jGraph`` — ``query()`` returns plain dicts
    (nodes, relationships, paths, temporal and spatial values
    converted; long lists such as embeddings cut short), with row
    limits and a server-side timeout. ``query(..., read_only=True)``
    refuses anything that isn't a read: the statement is ``EXPLAIN``-ed
    and must be typed a read with no ``LOAD CSV``, ``CALL { } IN
    TRANSACTIONS``, ``TERMINATE`` / ``SHOW TRANSACTIONS``, ``SHOW
    SETTINGS`` or unlisted procedure, and is then run in READ access
    mode. ``schema()`` / ``schema_text()`` read labels, relationship
    types, properties, patterns, indexes and constraints with built-in
    procedures. ``add_triples()`` merges a knowledge graph.
  * Agent tools: ``await graph.tools()`` → a schema tool and a
    read-only Cypher tool whose description carries the schema;
    ``graph.write_tool()`` is marked destructive, so an agent with
    ``permissions=StandardPermissions()`` asks for approval before
    each call (an agent without ``permissions=`` allows it).
  * ``loomflow.vectorstore.Neo4jVectorStore`` — the shared
    ``VectorStore`` contract on a Neo4j vector index: cosine scores in
    ``[-1, 1]`` (converted from Neo4j's ``(1 + cos) / 2``), the full
    filter language with the same strict semantics as the in-memory
    store, ``search_hybrid`` over a full-text index, MMR,
    ``retrieval_query=`` for a graph hop per hit, and
    ``from_existing_index``. Filters on keys named in ``filterable=``
    run inside the index with the ``SEARCH`` clause on 2026.01+.
  * ``loomflow.memory.Neo4jFactStore`` — bi-temporal facts as
    relationships between per-user entity nodes, with the in-memory
    store's supersession and ``valid_at`` semantics, plus
    ``neighbors()`` / ``traverse()`` done in Cypher. Attach it with
    ``memory.facts = ...``.
  * ``loomflow.workflow.Neo4jCheckpointer`` — workflow checkpoints.
  * Extras ``neo4j`` and ``vectorstore-neo4j`` (also in
    ``vectorstore``). Example: ``examples/35_neo4j_graphrag.py``.

### Fixed

* ``InMemoryFactStore.recall_text`` without an embedder raised
  ``TypeError`` when two facts matched the query equally well.

## [0.21.0] — 2026-11-13

Fixes from a full review of the framework. Several change behaviour;
those are listed under **Changed**.

### Security

* **Workspace notes.** ``update_note`` / ``archive_note`` took a slug
  such as ``../../victim/notes/agent/001-plan`` or ``*`` and could
  overwrite another user's note. A slug is now one plain path segment
  and must resolve inside the caller's own folder.
* **Workspace folders.** ``alice@example.com``, ``alice#example.com``
  and ``alice_example.com`` shared one folder. Each id now gets its
  own (see **Changed**).
* **``loom serve`` and A2A.** Both take ``auth=``: a callable that
  returns the caller's identity or refuses. ``bearer_token_auth(...)``,
  ``loom serve --auth-token`` and ``LOOM_SERVE_TOKEN`` cover a shared
  token. Without ``auth`` the ``user_id`` in a request is whatever the
  caller says; the server warns when it's bound to a non-loopback
  address that way.
* **A2A tasks** belong to the caller that created them: ``ListTasks``,
  ``GetTask`` and ``CancelTask`` no longer show other callers' tasks.
* **Budgets under concurrency.** Concurrent runs could together spend
  many times a per-user cap. A call now reserves its share first.
* **Audit log.** Known secret values and key-shaped strings are
  written as ``[REDACTED]``, as documented.
* **MCP.** A tool without annotations counts as destructive, as the
  MCP spec says. ``MCPServerSpec(destructive=..., safe_tools=[...])``
  marks a trusted server's tools safe.
* **``bash`` tool.** A timeout kills the whole process group, and the
  model can shorten the timeout but not raise it.
* **Error bodies.** ``/run``, ``/stream``, ``/resume`` and failed A2A
  tasks return a generic message with an ``error_id``; the detail goes
  to the ``loomflow.serve`` log. ``debug=True`` / ``--debug`` shows it.
* **Postgres vector store.** The ``table`` name is validated and
  quoted; it was put into SQL as given.
* A guardrail verdict with an unknown action blocks. A skill's script
  must be inside the skill's folder.

### Fixed

* **Tool calls.** Cut-off or malformed tool-call JSON ran the tool
  with its default arguments; arguments that weren't an object crashed
  the run. Both now come back to the model as a tool error.
* **Tool arguments are validated** against the function's annotations
  before it runs (``ToolArgumentError``); ``"8"`` for an ``int`` still
  works.
* ``resume()`` after ``max_turns_exceeded`` continues the run.
* **Spend that wasn't counted:** structured-output retries, the
  auto-compact and tool-result summarisers, a delegated worker that
  failed or timed out, and an eval's LLM judge.
* Delegating to a sub-agent is no longer cut off at 120 seconds.
* An exception from a tool, permission check or audit log is raised
  as itself, not inside an ``ExceptionGroup``. A ``TimeoutError`` from
  inside a run is no longer reported as the run's own timeout.
* A stream-only model works with a retry policy and ``FallbackModel``.
* **Evals.** Cases shared one user, so with memory on a case could
  see an earlier case's answer; each case now runs as its own user.
  An unparseable judge reply, an interrupted run, and a NaN or
  out-of-range score fail the case; they used to pass.
* **Workflows.** The output no longer depends on which parallel
  branch finishes first; a join inside a loop sees only its own
  iteration; a slow sync step no longer delays cancellation; a run has
  one root span and cancelled spans are recorded.
* **Embeddings are sent in batches** within each provider's limit
  (``batch_size=``, ``max_concurrency=``); Chroma adds are split too.
* **Vector stores behave alike:** re-adding an id replaces it,
  ``k <= 0`` raises, filters compare types strictly.
* SQLite memory raises ``EmbedderMismatchError`` when reopened with a
  different embedder, and a saved in-memory vector store raises
  ``ValueError``; both used to return wrong results silently.
* ``VectorMemory(max_episodes=)`` is per user; one user's writes no
  longer evict another's.
* The HTML loader keeps headings, lists and tables inside ``div`` /
  ``section``; the sentence chunker handles non-ASCII text; text and
  CSV loaders strip a BOM and take ``encoding=``.
* Clearer errors for a missing API key, ``model=123``, a non-string
  prompt and a mistyped ``Agent(...)`` argument. The README's facts
  and examples match the code.

### Added

* ``RunResult.finish_reason``, with ``truncated`` and
  ``content_filtered``.
* ``Tuning(tool_timeout=...)``, ``@tool(timeout=...)``,
  ``Tuning(parallel_tool_calls=False)``,
  ``Supervisor(delegate_timeout=..., max_delegation_depth=...)`` (also
  on ``Team.supervisor``).
* ``Agent.run_sync(...)``, ``Agent.tools``; a ``@tool`` function can be
  called directly; ``ScriptedModel.calls`` records what the model was
  sent.
* **Workflow checkpoints.** ``workflow.run(..., checkpointer=...,
  session_id=...)`` with ``InMemoryCheckpointer`` or
  ``SqliteCheckpointer`` (``loomflow.workflow``): a rerun skips the
  steps that finished. At-least-once for the step that was running.
* Workflow steps take ``timeout=``, ``retries=`` and
  ``retry_backoff=``; ``WorkflowResult`` has ``usage`` and ``cost_usd``.
* ``EvalHarness.run(case_timeout=..., allow_interrupted=...)``,
  ``LLMJudge(name=...)``.
* ``PostgresMemory(table_prefix=..., schema=...)``;
  ``max_block_chars=`` on the memory backends, which caps what
  ``append_block`` keeps.

### Changed

* **Workspace folders for some user ids move.** An id with characters
  outside letters, digits, ``_``, ``.`` and ``-`` is now
  percent-encoded: ``alice@example.com`` moves from
  ``alice_example.com`` to ``alice%40example.com``. The workspace
  warns once and names the folder to rename; it doesn't move it for
  you, because the old folder may hold another user's notes.
* MCP tools without annotations ask for approval under permission
  modes that ask for destructive tools.
* Tool errors reach the model as ``ERROR: <Type>: <message>``; dict,
  list and pydantic results reach it as JSON.
* Two tools with the same name raise ``ConfigError``. Destructive tool
  calls in one turn run one at a time, in order.
* Two eval metrics with the same name raise ``ValueError``.
* ``ScriptedModel`` raises ``ScriptExhaustedError`` when its script
  runs out (``on_exhausted="empty"`` for the old empty reply).
* ``Agent(model="gpt-…")`` / ``"claude-…"`` without the API key fails
  when the agent is built.
* ``append_block`` keeps the newest 20,000 characters by default.
* Postgres filters no longer match a number against a numeric string.
* Near a budget cap, concurrent runs may wait up to 60 seconds
  (``reserve_wait_seconds=``) for calls in flight to finish.

## [0.20.0] — 2026-10-21

### Added

* **Run evals from Studio.** Start it with the agents it may run,
  ``loom studio --agent app.agents:billing`` (repeatable), or list them
  under ``[tool.loomflow.studio] agents`` in ``pyproject.toml``. Then
  **Run eval** on a dataset's page (or **Evaluate on a dataset** on an
  agent's) picks the agent, how to score the cases (contains the
  expected answer, exact match, an LLM judge with the model you name),
  a name, a spending limit and how many cases run at once. The
  experiment's page opens at once, refreshes itself while the eval
  runs, has a **Cancel** button, and links to **Compare with** the
  previous run. Studio imports the agents into its own process and runs
  them there, with their tools and keys; one eval runs at a time, and
  ``--read-only`` turns it off. ``create_app(path, agents=[...])`` does
  the same for a mounted app. Agents only: workflows can't be evaluated
  yet.
* ``EvalHarness.run(dataset, max_cost_usd=...)`` stops starting cases
  once the runs have cost that much; ``EvalReport.skipped`` lists the
  cases left out, ``EvalReport.cost_usd`` and ``CaseResult.cost_usd``
  say what the runs cost.

### Fixed

* ``loom eval --agent app:agent`` and ``loom serve app:agent`` import
  ``app`` from the folder you run them in; installed as a command,
  ``loom`` couldn't find it ("No module named 'app'").

## [0.19.1] — 2026-10-21

### Changed

* Studio's trace page needs far less scrolling. Scores sit in a bar
  under the run's summary, as chips with a one-click **Good** / **Bad**;
  **Other score…** and **Add to dataset…** open only when you want them
  (the dataset form full width, input and expected output side by
  side, the dataset name filled in with the last one used). The
  architecture diagram moved under the timeline, and on wide screens
  the selected step's details stay in view while you scroll the
  timeline; clicking a step keeps your place in it.

## [0.19.0] — 2026-10-21

### Added

* **Score runs and build datasets in Studio.** A trace's page now has
  a form to score the run (Good / Bad, or a number or label under any
  key, with a comment; any score can be removed) and one to add it to
  a dataset, with the expected output edited into the answer you want.
  A new Datasets page lists them, with a JSONL download, and
  ``loomflow.studio.dataset("name")`` returns one as an eval
  ``Dataset`` whose case ids stay put, so experiments on it compare
  case by case. The traces list gains a **Not scored** filter.
* **Old runs are deleted for you**: ``enable(keep_days=30)`` (or
  ``LOOMFLOW_STUDIO_KEEP_DAYS``) deletes runs older than that when
  recording starts and then hourly; ``loomflow.studio.prune(days)``
  does it once. Eval runs and datasets are kept. New files hand the
  space back; older ones reuse it.
* **Fast search**: Studio keeps a full-text index (SQLite FTS5) of each
  finished run's input, output, ids and steps, and builds it for files
  recorded before. At 20,000 runs a search takes about 30 ms instead of
  300 ms. Without FTS5 in your SQLite, search scans as before.
* ``loom studio --read-only`` and ``--allow-host NAME``;
  ``create_app(path, read_only=, allowed_hosts=)``.

### Changed

* The Studio web app accepts form posts (scores, dataset cases) unless
  started with ``--read-only``. Posts need a token from the app's own
  pages, and are refused from other sites.
* The web app answers only to the loopback host names (``localhost``,
  ``127.0.0.1``, ``::1``, ``*.localhost``) unless told others, so a web
  page can't read it by pointing a name of its own at 127.0.0.1. If you
  mount ``create_app`` in an app served under another name, pass
  ``allowed_hosts``; ``loom studio --host`` adds the address it listens
  on, and listening on ``0.0.0.0`` answers to any name.
* Search matches words and the start of words (``refund`` finds
  "refunded", ``4471`` finds "#4471"), every word anywhere in the run;
  it no longer matches inside a word or the text of the model messages,
  which repeat what the other steps hold.

## [0.18.0] — 2026-10-21

### Added

* **Loomflow Studio** (``loomflow.studio``): record what your agents
  do, and browse it locally. Turn it on once with
  ``loomflow.studio.enable()`` or ``LOOMFLOW_STUDIO=1`` and every
  ``Agent`` and ``Workflow`` run in the process is saved to a SQLite
  file (``.loomflow/studio.db`` by default), with no change to the
  agents. ``loom studio`` (``pip install 'loomflow[studio]'``) serves a
  read-only web UI over it at ``http://127.0.0.1:7600``.

  * **Traces**: the run, its turns, model calls with the messages sent
    and the reply, tool calls with arguments, result and the
    permission / approval decision, guardrail hits, architecture
    events and errors. Sub-agent and workflow runs nest into the trace
    of the run that called them. Filter by agent, version, user,
    model, status or time; search the recorded content; follow a
    ``session_id`` as a thread.
  * **Agents and versions**: each agent and workflow is catalogued by
    its definition (instructions, model, tools, architecture, limits,
    guards, team). A changed definition is recorded as the next
    version, with a note of what changed.
  * **Architecture**: each version's structure (its sub-agents and how
    they delegate or hand off, a workflow's steps, routes and parallel
    branches, the tools each agent holds) is drawn as a diagram on its
    Agents page, one tab per version. A trace shows the same diagram
    with the agents, steps and tools that run used highlighted.
  * **Experiments**: ``EvalHarness`` runs are saved with each case's
    trace and scores; compare two runs on the same dataset case by
    case (improved / regressed / unchanged, cost and latency).
  * **Scores**: ``loomflow.studio.score(result, key, value)``, plus
    eval and ``OnlineScorer`` scores, attached to the run.
  * **Switches**: ``enable(path, project=, sample_rate=,
    capture_content=, redact=)``, the ``LOOMFLOW_STUDIO`` /
    ``LOOMFLOW_STUDIO_PROJECT`` environment variables, and
    ``loomflow.studio.session(project=, tags=, metadata=, enabled=)``
    blocks; ``redact="pii"`` scrubs text before it's written.
  * Model messages travel on a private channel, never on telemetry
    spans, so they never reach an OpenTelemetry exporter; your own
    telemetry keeps working alongside. Writes happen on one background
    thread; with Studio off the hooks cost a few microseconds per run.
* ``Agent(name=...)``: the agent's name, used as ``gen_ai.agent.name``
  on its run span, as its node name in a ``Workflow``, and as its key
  in Studio (also ``name`` in ``Agent.from_config``).
* ``RunResult.run_id``.
* ``build_graph`` / ``write_graph`` accept a ``Workflow`` as well as an
  ``Agent`` (start, steps, routes with their keys, parallel branches,
  nested workflows, end), and ``AgentGraph.to_dict()`` returns the
  graph as JSON-ready data, each node with the ``keys`` recorded runs
  use for it.
* ``Dataset(name=...)`` (``Dataset.from_jsonl`` uses the file name) and
  ``EvalHarness.run(dataset, experiment=...)``; ``loom eval --studio``.
* Tool spans carry ``loom.permission`` (``allow`` / ``deny`` /
  ``ask``) and ``loom.approval`` (``approved`` / ``declined``).
* ``examples/34_studio.py``: records a small support bot offline and
  tells you how to browse it.

### Changed

* An ``Agent`` given a ``name=`` keeps that name as its node in
  ``Workflow.chain`` (``chain([billing, tech])`` visits ``"billing"``,
  ``"tech"``) and as its branch name in ``Workflow.parallel``
  (``interruption_reason`` ``"fan_out:billing:..."``). Unnamed agents
  keep the generated names; ``Workflow.route`` still names its nodes
  ``route_<key>``.
* Agent graphs label an agent with its ``name=`` when it has one
  (instead of the first line of its instructions), and note a team's
  architecture (``supervisor``, ``router``, ...) under its name.

## [0.17.3] — 2026-10-20

### Fixed

Found while checking the docs against the code; all but the ReWOO
prompt bug came with 0.17.0 - 0.17.2.

* **Workspace and living-plan tools work under a process sandbox.**
  With ``tools=OSSandbox(...)`` or ``SubprocessSandbox(...)`` plus
  ``workspace=`` or ``living_plan=True``, every notebook and plan call
  failed ("not picklable"): since sandboxes gained ``register()`` in
  0.17.0 these framework tools were registered inside the sandbox,
  which can't ship their closures to its child. They run on an
  in-process layer beside the sandbox again, as in 0.16.
* **A skill's ``tools.py`` runs under a process sandbox.** Its tools
  failed with ``ModuleNotFoundError``: the module is loaded under a
  name the child can't import. The child now loads it from its file
  (and Seatbelt / Bubblewrap let it read the skill's directory).
  ``build_tools(ctx)`` closures still can't cross a process boundary;
  under ``SubprocessSandbox`` such a tool now gets an error result on
  every Python (on 3.12 and 3.13 the pickling ``AttributeError``
  escaped ``call()``).
* **Seatbelt starts the child in its first root**, as Bubblewrap does.
  It inherited the parent's working directory, and when the profile
  didn't let it read that directory Python failed to start
  (``PermissionError``), so every call failed. Relative paths in a
  tool now resolve in the root.
* **``agent.memory.forget()`` stops background extraction.**
  ``agent.memory`` is your backend, not the auto-extract wrapper, so
  the 0.17.0 fix only applied inside the agent: an extraction still
  running when you called ``agent.memory.forget(user_id=...)`` wrote
  the erased facts back. Every backend's ``forget`` now stops those
  extractions first.
* **An interrupted branch stops ``Workflow.parallel``.** An Agent
  branch that ran out of turns (or hit a budget or guardrail) reached
  ``merge`` as a private object and the run reported
  ``interrupted=False``. It now stops the run like an interrupted
  graph node: ``WorkflowResult.interrupted`` is set,
  ``interruption_reason`` is ``"fan_out:<branch>:<reason>"`` and
  ``merge`` isn't called.
* **Role-model strings can take their key from the Agent's secrets.**
  ``Reflexion(evaluator_model="gpt-4.1-mini")`` (or any OpenAI /
  DeepSeek id) raised a missing-credentials error in the
  architecture's constructor when the key was only in
  ``Tuning(secrets=...)``: an OpenAI client needs its key when it is
  built, before the Agent could pass its secrets. The spec is now
  checked with a stand-in key and the Agent builds the model with its
  secrets, as 0.17.0 intended; a bad spec still fails at construction.
* **ReWOO's default planner prompt shows the reference it reads.** Its
  prose went through ``str.format`` and told the model to write
  ``{En}``, which the executor didn't recognise, so a step following it
  got the literal text instead of the earlier step's output. The prose
  now says ``{{En}}``, and ``{En}`` is read as a reference too (a
  custom prompt's ``{{En}}`` becomes ``{En}`` once formatted).

## [0.17.2] — 2026-10-20

### Added

* ``Agent.aclose(timeout=30)`` waits for the agent's background work —
  ``auto_extract`` fact extraction, which runs after ``run()`` returns
  — and returns how many tasks were still running. Call it before
  reading the facts a run just produced, or at shutdown. (The only way
  to wait was a private attribute.)

### Fixed

* **Gateway model ids get the vendor model's capabilities.** Behind
  OpenRouter (or another gateway naming models ``vendor/model``),
  ``anthropic/claude-haiku-5.5`` fell back to forced-tool structured
  output and dropped ``effort``, and ``openai/gpt-5-mini`` was sent
  ``max_tokens`` and counted with the wrong tokenizer and a default
  context window. Every lookup — native JSON outputs, effort and
  thinking, ``max_completion_tokens``, tool-call limits, tokenizer,
  context window, price — now goes through ``canonical_model_name``
  (``anthropic/claude-haiku-5.5`` → ``claude-haiku-5-5``); the name sent
  to the gateway is unchanged. Found in a live run of the native
  ``AnthropicModel`` through OpenRouter's Anthropic-compatible API.
* The test suite no longer reads the developer's ``.env`` into the
  process environment (the live OpenAI tests now read their key
  without exporting it), so a real key in ``.env`` can't send offline
  tests to the network.

## [0.17.1] — 2026-10-20

### Fixed

* **Gateway model ids are priced.** OpenRouter-style ids
  (``anthropic/claude-haiku-5.5``, ``openai/gpt-5-mini``) used with
  ``OpenAIModel(base_url=...)`` were reported at $0 — with a warning —
  so ``max_cost_usd`` budgets never tripped. They are now priced as the
  vendor's model (the gateway passes those prices through); ``:free``
  variants cost nothing. Found in a live run through OpenRouter.

## [0.17.0] — 2026-10-20

Every subsystem was checked against its reference — provider SDKs and
docs, the MCP / A2A / OpenTelemetry specs, the papers behind the
architectures, the Agent Skills spec — and each defect found was
reproduced, fixed and given a regression test.

### Upgrading — behaviour changes

* MCP tools are named ``server__tool`` (was ``server.tool``); the
  dotted name still resolves.
* ``Mode.ACCEPT_EDITS`` auto-approves only the ``write`` / ``edit``
  tools; an approval handler result that isn't ``True``, an action name
  or an ``ApprovalDecision`` denies; a pre-tool hook that times out or
  raises denies.
* Durable runtimes: a finished run's steps never replay into a later
  run on the same session (``Agent.resume`` still replays the last
  run); journal values are JSON, and pickled rows from earlier
  releases are skipped unless ``serializer="pickle"``.
* ``FilesystemSandbox`` resolves relative paths against its first root
  (``base=``), not the process's working directory.
* ``RetryPolicy`` uses full jitter by default; OpenTelemetry spans and
  metrics follow the GenAI conventions (``chat {model}``,
  ``execute_tool {tool}``, ``gen_ai.client.*`` metrics); the serve
  ``/stream`` fatal frame is ``stream_error``.
* ``A2AClient`` speaks A2A v1.0 by default (falling back to v0.3).
* Budget wall-clock caps count time spent running.
* Debates vote on ``Final answer:`` lines; ``parse_score`` reads
  "7/10" as 0.7 (and "score: 7" as 0.7); the Supervisor's
  ``forward_message`` ends the turn.
* Workflows reject edges to unregistered nodes and stop at an
  interrupted Agent node (``WorkflowResult.interrupted``).
* ``Agent.from_config`` rejects unknown keys; skill names and
  descriptions are validated against the Agent Skills spec; eval gates
  fail when a metric raises.
* ``wait_for_signal(timeout_s=)``; undelivered signals are bounded.
* Removed the unused ``dbos`` / ``temporal`` extras.

### Fixed — validated against current SDKs, specs and reference implementations

* **Claude models work on anthropic SDK 1.x.** SDK 1.0 removed
  ``temperature`` from ``messages.create``, and the adapter always sent
  it, so every Claude-backed agent raised ``TypeError`` before making a
  request. Temperature is now sent only when you set it. Auto-compaction
  and the tool-result summariser no longer force ``temperature=0.0``,
  which current Claude models reject.
* **MCP works on mcp SDK 2.x.** Tool schemas, ``isError`` and
  ``destructiveHint`` were read under their 1.x attribute names and lost
  on 2.x, and Streamable HTTP never connected. ``tools/list``,
  ``resources/list`` and ``prompts/list`` now follow ``nextCursor``.
  **Behaviour change:** MCP tools are exposed to the model as
  ``server__tool`` (was ``server.tool``), because providers reject ``.``
  in tool names. The dotted name still resolves.
* **Breaking out of a stream no longer breaks the caller.** After
  ``async for ev in agent.stream(...): break`` (or ``Workflow.stream``),
  the caller's next unrelated ``await`` raised ``CancelledError``: the
  stream yielded from inside a task group that was later torn down from
  another task. Streams now run their producer as a separate task. An
  abandoned stream cancels its run, and ``aclose()`` returns once the
  run has unwound. Errors from ``agent.stream`` are raised as-is, not
  wrapped in an ``ExceptionGroup``. On trio, close streams with
  ``contextlib.aclosing`` before abandoning them.

### Fixed — tenant isolation

* **Journals and checkpoints are kept per user.** They were keyed by
  session id alone, so a second user who reused a session id replayed
  the first user's journaled results, and ``resume()`` restored the
  first user's transcript. Both are now stored under
  ``journal_scope(session_id, user_id)``. Runs without a ``user_id``
  keep the bare session id, so single-user data written by earlier
  versions still resumes. **Behaviour change:** a run *with* a
  ``user_id`` won't replay journal entries or resume checkpoints that
  earlier versions wrote for it. ``Agent.list_checkpoints`` takes
  ``user_id=``.
* **Persistent sub-agents keep one session per user.** A registered
  worker used to be pinned to the first user who touched it. Anonymous
  runs then got into that user's worker session (and replayed their
  tool results), and every other user was refused, so a shared
  ``Team`` coordinator served only one user. Each user now gets their
  own stable session of the worker (``handle.session_for(user_id)``).
  Workers spawned mid-run by ``spawn_worker`` belong to the spawning
  user and refuse everyone else, anonymous callers included.
* **Reflexion lessons stay with their user.** Lessons (which quote the
  failing prompt) were recalled into every user's runs and written to
  the anonymous memory bucket. They are now tagged with the run's
  ``user_id``. A run recalls its own lessons plus any tagged
  ``user_id="*"`` (``SHARED_LESSON``), which is how to seed curated
  lessons for everyone; untagged lessons from earlier versions are no
  longer recalled. Legacy-mode lessons go to the run's own memory
  block, one per line (they used to run together).

### Fixed — permission gates

* **Code mode can't reach tools around the gates.** Tools called from
  ``run_code`` went straight to the tool host, past the deny-list,
  hooks, approval handler and audit log, so approving "run some code"
  approved whatever it called. Each call it makes now gets the same
  checks as a call the model made directly.
* **Skill tools are gated and sandboxed.** A skill's bundled script
  tools were registered outside a sandboxed tool host and weren't
  marked destructive, so they read files the sandbox blocks without
  asking. They are now destructive (they run arbitrary scripts) and are
  registered under the sandbox you passed as ``tools=``. Sandbox
  wrappers gained ``register()`` for this.
* **``ACCEPT_EDITS`` approves file edits only**, as the Agent SDK's
  ``acceptEdits`` does. It used to auto-approve every destructive tool,
  ``bash`` included. **Behaviour change:** only the built-in ``write``
  and ``edit`` tools are auto-approved; every other destructive tool
  asks. Pass ``StandardPermissions(edit_tools=[...])`` to name your own
  editors.
* **An approval handler's "no" is a no.** The result was read with
  ``bool()``, so ``"deny"`` or ``{"approved": False}`` approved the
  call. Now only ``True``, an action name (``"allow"``, ``"deny"``,
  ...) or an ``ApprovalDecision`` count; anything else denies.
* **A pre-tool hook that times out or raises denies the call.** A timed
  out hook used to count as allow, and a raising hook crashed the run.
  ``HookRegistry(timeout_denies=False)`` restores the old timeout
  behaviour.
* **Spawned workers keep their template's guards.** ``spawn_worker``
  built the worker with the template's tools but none of its
  permissions, hooks, approval handler, guardrails, rate limiter, audit
  log or limits.

### Fixed — OS sandbox

* **Bubblewrap (Linux) works.** It failed every call out of the box:
  binding the interpreter's symlink over ``/usr`` aborted the launch,
  a virtualenv's python couldn't load ``libpython`` (no loader config
  in the namespace), and the input/result files were in the host temp
  dir while the child got a fresh ``/tmp``. Verified in a
  ``python:3.12-slim`` container on the system Python and in a
  virtualenv.
* **Seatbelt (macOS) confines reads.** It allowed reads anywhere, so a
  sandboxed tool could read any file the user can (the module promised
  it "cannot read outside its roots"), and it allowed writes to the
  system temp dir. Both backends now give the child only the system
  libraries, the Python installation, the tool's own top-level package
  (and loomflow), the roots, and a private per-call temp dir. The rest
  of your project, your home directory and ``/etc`` are unreadable.
* **The child gets a minimal environment**, not the parent's (where API
  keys live); pass ``OSSandbox(env={...})`` for what a tool needs.
* **Results come back as JSON.** The parent used to unpickle the
  child's output, so code in the sandbox could run code in the parent.
  Non-JSON results come back as their ``str()``. ``@tool`` functions,
  async tools and skill scripts now run in the sandbox too.

### Fixed — memory and RAG

* **Bi-temporal facts follow valid time, not arrival order**, in all five
  fact stores (in-memory, SQLite, Chroma, Redis, Postgres), using the
  Zep / Graphiti rule. A historical fact learned after the current one
  used to close the current one (with ``valid_until`` before its
  ``valid_from``) and become "current" itself. Now a contradicting
  earlier fact ends where the new one begins, a backfilled older fact
  ends where the newer one begins, and no interval is closed before it
  opens.
* Naive datetimes on facts and in ``valid_at=`` are read as UTC
  everywhere (the in-memory store used to raise ``TypeError``).
* Postgres memory and fact stores work with pgvector-python 0.4+, which
  returns ``Vector`` objects. Reading an embedding back used to raise
  ``TypeError``.
* SQLite fact queries name their columns. A database migrated from
  before ``user_id`` existed has that column last, which shifted every
  field on read.
* **Redis recall** returned ids like ``episode:ep_...`` (the key prefix
  cut at the first ``:``), so anonymous recall listed every hit twice.
* **Hybrid recall** with ``alpha=0.0`` is pure BM25 and ``1.0`` pure
  vector, as with the vector stores (the other ranking used to keep a
  vote).
* **Chroma:**
  * ``ChromaMemory.recall(time_range=...)`` filters inside the query.
    Matching older episodes were lost when the range was applied after
    a top-``limit`` query.
  * ``ChromaFactStore.query(limit=...)`` returns the newest facts, not
    the first inserted.
  * New memory and fact collections use cosine space, like every other
    backend; existing ones warn.
  * Vector-store filters support ``$exists`` and ``$not``.
* **Postgres:**
  * Filtered and large-``k`` searches return every match. HNSW scans
    stopped at ``ef_search`` (40) rows and filtered afterwards, so a
    rare tenant's rows or ``k > 40`` came back short. Now
    ``ef_search`` is sized to the request, with iterative index scans
    on pgvector 0.8+.
  * ``$ne`` / ``$not`` treat a missing key as "not equal" (they
    dropped those rows).
  * ``memory="postgres://..."`` creates its tables on first connect
    (it never did).
* **Seed injection** keeps cross-session memories. It recalled three
  episodes and then dropped this session's own, so the answer from
  another session was lost; it now over-fetches. With
  ``memory_token_budget``, facts and episodes are ranked on the same
  (reciprocal-rank) scale; a fixed 1.0 for facts beat every episode.
* **Erasure on disk:** SQLite memory and journal databases set
  ``PRAGMA secure_delete``, so forgotten data is overwritten, not left
  in free pages.
* ``recall(..., limit=0)`` on SQLite returns nothing (it returned
  everything). A ``user_id`` that isn't a string or ``None`` is
  rejected. A dict like ``{"$ne": "mallory"}`` used to reach Chroma's
  filter as an operator and match other users' rows.

* **Redis vector recall works on redis-py 8.** redis-py 8 talks RESP3,
  so ``FT.SEARCH`` replies arrive as a map; the decoder only read the
  RESP2 list and returned no hits, so ``RedisMemory.recall`` found
  nothing. Both reply shapes are read (verified against Redis Stack
  7.4 over RESP2 and RESP3).

### Fixed — chunking

* **``RecursiveChunker`` follows LangChain's text-splitter semantics:**
  chunks never exceed ``chunk_size`` (unless a single unsplittable
  piece is larger), overlap is made of whole pieces (it used to be a raw
  character tail that started mid-word), no text is lost, and chunks
  are stripped of surrounding whitespace.
* ``SentenceChunker`` splits sentences longer than ``chunk_size``
  (a 551-character chunk came out of a 100-character setting).
* ``TokenChunker`` cuts on character boundaries; decoding token slices
  produced U+FFFD replacement characters in CJK text and emoji.
* ``MarkdownChunker`` ignores ``#`` lines inside fenced code blocks
  (shell and Python comments became headings).

### Fixed — right to erasure

* **``forget()`` can't be undone by background extraction.**
  ``AutoExtractMemory`` (on by default with a real model) extracts facts
  in the background. An extraction still running when ``forget()`` was
  called wrote the erased facts back (an erased SSN reappeared). It now
  stops the extractions of the episodes it erases before erasing.
* **``forget(user_id=...)`` erases the user's working blocks** in every
  backend (they were left behind), honouring ``before=``. A
  session-scoped forget still leaves them, since blocks aren't per
  session. ``MemoryExport`` now includes the user's ``blocks``.

### Fixed — A2A speaks v1.0 (and still v0.3)

* **The server implements the A2A v1.0 JSON-RPC binding.** The card said
  protocolVersion 1.0 but only v0.3 methods existed, so official v1.0
  clients (a2a-sdk 1.x) got "unknown method: SendMessage". It now serves
  ``SendMessage``, ``SendStreamingMessage``, ``GetTask``, ``CancelTask``
  and ``ListTasks`` with v1.0 shapes (ProtoJSON enums such as
  ``TASK_STATE_COMPLETED``, untagged parts, ``{"task": ...}`` results).
  The v0.3 methods keep their v0.3 shapes. The ``A2A-Version`` header
  selects the version (an unsupported one is ``-32009``); without it
  the method name decides. Verified both ways against a2a-sdk 1.2.3.
* **Cancelling works:** a running task can be cancelled. A finished one
  answers ``TaskNotCancelableError`` (``-32002``). Subscribing, push
  notifications and the extended card answer with their spec error
  codes.
* **The card** lists v1.0 and v0.3 JSON-RPC interfaces in
  ``supportedInterfaces``, keeps the v0.3 fields, defaults ``url`` to
  the address it was fetched from, and gives every skill its required
  ``tags``.
* **``A2AClient`` speaks v1.0** and falls back to v0.3 when the remote
  doesn't know the v1.0 method (``protocol_version="auto"``, the
  default). Pass ``"1.0"`` or ``"0.3"`` to pin one.

### Changed — telemetry follows the OpenTelemetry GenAI conventions

* **OTel span names and kinds.** Exported model-call spans are named
  ``chat {model}`` with kind ``CLIENT``, tool spans ``execute_tool
  {tool}``, and the run span ``invoke_agent``. The loomflow name
  (``loom.model.complete`` etc.) moves to the ``loom.span.name``
  attribute. **Behaviour change** for dashboards keyed on OTel span
  names; the in-memory, console and JSONL sinks keep the ``loom.*``
  names.
* ``gen_ai.usage.input_tokens`` now includes cached tokens, with
  ``gen_ai.usage.cache_read.input_tokens`` /
  ``cache_write.input_tokens`` alongside.
* A failed or refused tool call sets ``error.type`` and ERROR status.
  An exception is recorded once (it used to be recorded twice) and
  carries ``error.type``.
* **Metrics:** new ``gen_ai.client.inference.duration`` (seconds),
  ``gen_ai.client.inference.usage.*`` token counters,
  ``gen_ai.client.inference.operation.*_tokens`` histograms and
  ``gen_ai.execute_tool.duration``, with the spec's units and bucket
  boundaries. ``loom.*`` metrics get units. **Behaviour change:**
  metrics no longer carry ``session_id``, ``turns`` or ``user_id``
  attributes, since per-session or per-user series are unbounded
  cardinality. ``session_id`` stays on the agent spans; ``user_id``
  is on workflow step spans and in every audit entry.
* **``/stream``:** a failure after the stream started is sent as
  ``event: stream_error`` (it reused ``error``, the name of agent
  error events, with a different payload).

### Fixed — models (checked against the provider docs, October 2026)

* **Pricing** updated to the official tables: Opus 5.5 $4/$20, Sonnet
  5.5 $2/$10, Haiku 5.5 $0.10/$0.50 (and $0.50/$2.50 above 100K prompt
  tokens), Fable / Mythos 5.x, GPT-6.x / 5.6 / 5.2 / pro models, o1-pro,
  DeepSeek V4 (peak rate). Per-model cache-read rates, GPT-6 / 5.6
  cache writes and long-context tiers are applied.
* **Anthropic structured output** uses native JSON outputs
  (``output_config.format``) on Claude 4.5 and later, so real tools
  stay callable. It used to force ``tool_choice``, which blocked tools
  and is rejected by current models. Older models keep a synthetic
  output tool, forced only when it's the only tool and never with
  thinking.
* **Effort** reaches every current Claude model, clamped to the levels
  each model accepts (``minimal`` → ``low``). OpenAI effort follows
  each family's documented levels. An unknown effort string now
  raises ``ValueError``.
* **GPT-6 tools:** GPT-6 Astra and 6.1 Sol raise a clear error when
  given tools through Chat Completions, and GPT-6 Sol / Luna send
  ``reasoning_effort="none"`` when tools are offered, as OpenAI
  requires. Bare ``o1`` / ``o3`` model ids resolve.
* **Retries:** SDK clients loomflow builds no longer retry on their own
  (that used to multiply attempts). A mid-stream ``overloaded_error``
  and HTTP 408/409 are retried, and an OpenAI ``insufficient_quota``
  429 isn't. ``retry-after-ms`` and HTTP-date ``Retry-After`` are read,
  and a hint beyond ``max_delay_s`` ends the retries.
  **Behaviour change:** ``RetryPolicy`` uses full jitter by default
  (``jitter="full"``).
* **Context windows** for current models (1M for Claude 4.6+ / 5.x,
  1.05M for GPT-5.4+ / 6.x, 1M for DeepSeek V4).
* Anthropic stream output tokens are no longer double-counted. Empty
  system parts get no cache marker. OpenAI strict schemas inline
  ``$ref`` with sibling keys, and schemas with ``dict`` fields go out
  non-strict instead of forcing ``{}``.
* Token estimates (when a model has no native counter) use ``o200k``
  for current OpenAI models and count tool-call arguments and images.

### Fixed — runtime and security

* Tools built from objects with an ``async def __call__`` (and
  ``functools.partial`` of an async function) are awaited instead of
  returning a coroutine. A timeout on a blocking sync tool now returns
  on time instead of waiting for the thread.
* ``grep`` no longer follows a symlink in the workdir to a file
  outside it (``read`` already refused those).
* ``FilesystemSandbox`` checks ``file://`` URLs and ``~`` paths as the
  paths they name, resolves relative paths against ``base=`` (default:
  the first root, where workdir tools open them) instead of the
  process's working directory, and refuses values it cannot decide: a
  null byte, or arguments nested deeper than it scans.
* **Audit log.** Entries form a hash chain: each carries ``prev_hash``
  (the previous entry's signature) inside its signed content, so
  ``verify()`` on both backends, or ``verify_chain(entries, secret)``,
  reports deleted, inserted and reordered entries, not only edited
  ones. Cutting entries off the end is caught by passing a ``head``
  you recorded earlier as ``expected_head``. Entries written before
  this release still verify.
* ``FileAuditLog`` takes a file lock per append and continues from the
  file's last entry, so several processes or log objects writing one
  file no longer repeat a ``seq``. An append after a torn last line
  (a crash mid-write) starts a new line instead of corrupting itself.
  ``query()`` logs the lines it skips; ``verify()`` reports them by
  line number.
* Payloads are stored and signed in the same JSON form, so an entry
  with a ``datetime``, ``set`` or ``tuple`` in its payload verifies
  after it is read back (it used to fail).
* **Guardrails on streamed text.** With output-stage guards wired,
  streamed text chunks go through them before they are sent
  (``GuardedStream``): text is held back briefly, guarded, and released
  with a 128-character hold-back so a match still being written is
  caught. A ``PIIGuard`` used to redact only the final output while
  the raw text had already been streamed; a blocking guard now stops
  the text it blocks. Runs without output guards stream as before.
* Guards match fullwidth letters, zero-width and other invisible
  characters, soft hyphens and Unicode tag characters (``PIIGuard``,
  ``RegexGuard``, ``InjectionGuard``), redacting the span of the
  original text. ``PIIGuard`` also finds dotted card numbers,
  space-separated SSNs and ``+``-prefixed international phone numbers.
  ``InjectionGuard`` catches "ignore the previous instructions" and
  smuggled tag characters, and escapes ``</untrusted-tool-output>``
  in tool output so a result can't close its own block early.
* **Durable journal: runs.** A finished run's steps are never replayed
  into a later run on the same session. Each run journals under the
  session's current *epoch*, which advances when the run ends; a run
  that crashed (raised) doesn't advance it, so running it again
  resumes and replays what already happened. Before, a new request on
  the session skipped any tool call identical to one made earlier (a
  second "charge 7" never charged), and a call retried after a failure
  replayed the failure. ``Agent.resume`` without a checkpoint still
  replays the last run, finished or not. Runs on one ``(session,
  user)`` take turns within a process instead of interleaving their
  journal entries. A run started inside another run (a sub-agent,
  debater or worker) journals under the enclosing run, so resuming the
  outer run replays the sub-runs' tool calls too, and two calls to one
  persistent worker within a run stay distinct.
* Tool calls are journaled by position (turn and slot) plus tool and
  args, so a resumed run replays the same call even when the model is
  asked again, while a retry in a later turn, or a deliberate second
  identical call, runs.
* **Journal values are JSON, not pickle.** ``SqliteRuntime``,
  ``PostgresRuntime`` and their stores write tagged JSON; decoding
  never imports a module or runs a constructor. Anyone able to write
  the journal could previously run code in every process that resumed
  from it. Pickled rows from earlier releases are skipped (those steps
  re-execute) unless you pass ``serializer="pickle"``, which also lets
  steps return arbitrary objects; only use it for a store no untrusted
  party can write.
* **Signals.** Undelivered signals for sessions that aren't open (sent
  before a run, or after it ended) are kept for at most
  ``max_pending_signal_sessions`` sessions (default 10,000) and
  ``pending_signal_ttl_s`` (default an hour) on ``InProcRuntime`` and
  ``JournaledRuntime``; they used to accumulate forever, one entry
  per session ever signalled. ``wait_for_signal(..., timeout_s=)``
  raises ``TimeoutError`` instead of waiting forever.
* **Skills follow the Agent Skills spec** (agentskills.io): names may
  not start or end with a hyphen or contain ``--``; a description may
  not contain XML tags (Claude's skill rule — they would also open or
  close tags in the prompt the catalog is rendered into);
  ``compatibility`` is at most 500 characters; the spec's
  space-separated ``allowed-tools`` is read (``allowed_tools`` lists
  still work); a name that differs from its directory warns.
* **Budget wall clock.** ``max_wall_clock`` and
  ``per_user_max_wall_clock`` count time spent running (the agent
  wraps each run in ``StandardBudget.running()``), not time since the
  budget was created. A long-lived agent used to be blocked for good
  once that much time had passed, even while idle. Concurrent or
  nested runs count once. Code that drives ``allows_step`` /
  ``consume`` itself wraps its work in ``budget.running()``.

### Fixed — architectures

* **Debate.** The majority vote compares each debater's final answer
  (debaters are asked for a ``Final answer: ...`` line; ``\boxed{}``
  also counts) and breaks ties by debater order: it used to compare
  whole replies, so differently worded agreement never matched and the
  reply that finished first won ("2 of 3 said 42, 7 won"). Convergence
  likewise compares final answers, so two similar arguments for
  different answers no longer end the debate. A debater that raises or
  is interrupted sits the round out (``debate.debater_failed``)
  instead of failing the debate with an ``ExceptionGroup`` or being
  counted as an answer; the debate fails only when nobody answers.
  Debater and judge spend is charged to the coordinator's budget.
  ``rounds`` is documented as debate rounds after the independent one
  (Du et al.'s ``rounds=2`` is ``rounds=1``).
* **Scores and JSON from model replies.** ``parse_score`` (Reflexion,
  Tree of Thoughts, ActorCritic) reads scales: "score: 7/10" is 0.7,
  "score: 40%" 0.4, "2 out of 10" 0.2, "score: 7" 0.7, a JSON
  ``{"score": "40%"}`` 0.4, and a negative score 0;
  "3/10" and "40%" used to read as 1.0, a false success. JSON wrapped
  in prose or a fence, or followed by prose, is found (ActorCritic
  scored such critiques 0.0 and never approved; ReWOO and
  Plan-and-Execute saw no plan).
* **ActorCritic** charges actor and critic spend to the coordinator's
  budget and gates the first actor call.
* **Tree of Thoughts** picks the winner from the deepest level reached
  (Yao et al., Alg. 1), so an interior step no longer beats the steps
  built on it; node ids are tree paths, so a resumed search replays
  instead of calling the model again.
* **ReWOO** skips a step whose input step failed or that references a
  step the plan lacks (instead of running it on an error message or a
  literal ``{{E9}}``), renames repeated step ids, accepts the paper's
  ``#E1`` references and ``{"steps": [...]}`` plans, emits
  ``tool_call`` / ``tool_result`` events, caps tool output in the
  solver prompt at ``tool_result_max_chars`` and shows the solver each
  step's inputs. Custom prompts containing JSON braces work
  (ActorCritic's too). Planner and solver calls are budget-gated, as
  are Plan-and-Execute's planner and synthesizer.
* **Plan-and-Execute** plan parsing drops lead-in prose ("Here is the
  plan:") and blank steps, and accepts ``{"steps": [...]}``.
* **Self-Refine** stops only when the critique *is* the stop phrase
  (the whole reply or its first line), not when it mentions it
  ("Grammar: no issues. Fact: wrong date."), and the refiner sees
  every earlier output and critique (Madaan et al., Eq. 4).
* **Reflexion** treats an attempt that runs out of turns as a failed
  trial — it reflects and retries — instead of ending the run; the
  reflector sees the attempt's actions and observations; the legacy
  lesson block keeps the last ``max_lessons`` (default 10).
* Role models given as strings (``evaluator_model="..."``) use the
  Agent's ``secrets=`` backend, like the main model.
* **Persistent workers** registered by ``Team.*`` builders get ids
  derived from their role and instructions (the same in every
  process) instead of a fresh ULID, so a team rebuilt after a restart
  finds its workers' memory and journal: a crashed Router / Debate /
  ActorCritic / Blackboard coordinator resumes without repeating a
  worker's side effects. Workers spawned mid-run keep random ids.
* **Router** reads classifications written with markdown, backticks
  or quotes, multi-word route names and percentage confidences, and
  matches route names ignoring case and spaces/hyphens/underscores
  ("Tech Support" → ``tech_support``); "**route:** billing" used to
  fail to route.
* **Supervisor.** ``forward_message`` ends the turn — the model is not
  called again — and fails (so the model can delegate first) when
  the worker has no output yet. The default prompt names the
  configured tools (``delegate_tool_name`` / ``forward_tool_name``)
  instead of hard-coding ``delegate(`` and ``forward_message(``.
* **Blackboard** reads ``"terminate": "false"`` as false (it ended the
  run) and ``"next_agent": "null"`` as none, and a run stopped by the
  budget keeps the board's latest contribution as its output.

### Fixed — agent core

* ``run_until`` checks the goal after every pass, the last included: a
  goal met on the final allowed pass used to be reported as
  ``run_until:max_iterations`` without the checker being asked.
* ``persist_tool_transcripts=True`` saves only the run's own tool
  calls; each run re-saved every earlier run's (rehydrated) tool
  messages, so history grew quadratically.
* **Union ``output_schema``** (``A | B``): the output validates as the
  member it fills best (most fields set — Pydantic's smart-mode rule),
  not the first that accepts it, so a full ``Detailed`` payload is no
  longer a ``Summary``; the union is described in the prompt even on
  adapters with native structured output (which can't express it); and
  two models with the same class name get separate ``$defs`` (one
  overwrote the other).
* Tool input schemas generate all parameters in one pass, so two
  nested models sharing a class name no longer collapse into one
  ``$defs`` entry that rejected valid arguments.
* Tool descriptions are kept whole: an explicit ``description=`` is
  used as written, and a docstring keeps its body (minus Args /
  Returns / ... sections) instead of its first line; ``Args:`` /
  NumPy ``Parameters`` entries become the parameters' descriptions.
* **Config typos fail.** ``Agent.from_config`` / ``from_dict`` reject
  unknown keys, at the top level and in ``[budget]``, naming the
  closest known key (``max_turn`` → ``max_turns``), as does a
  ``prompt_caching`` dict; ``snip_window`` and ``prompt_caching`` are
  read from config. ``output_validation_retries`` below 0 is a
  ``ValueError`` (was an ``AssertionError`` deep in the run).
* **Evals.** A metric that raises on a case is recorded
  (``CaseResult.metric_errors``) and fails ``passed`` and
  ``assert_thresholds`` — the gate used to pass on the mean of the one
  case in ten the judge managed to score. ``LLMJudge`` reads
  ``**Score:** 0.8``, ``score: 0.8.``, ``Final score: 0.8``,
  ``score: 4/5`` and ``score: 80%``; a bare score outside 0-1 is asked
  for again instead of being clamped.
* **Auto-compact works.** ReAct compacts before each model call, so a
  run whose tool results pile up is compacted while it runs (within
  one long tool loop it summarises the older exchanges, keeping tool
  calls with their results), and a long rehydrated history is
  compacted on the next run's first call. It used to run only after a
  pass, on messages the next run never reads. Summaries of an
  unchanged history are cached; short conversations make no counting
  call.
* An agent inheriting a workspace from a ``Workflow`` / team gets the
  notebook section in its system prompt along with the tools (the
  section was built and dropped).

### Fixed — Workflow

* Edges, router routes and defaults that name an unregistered node
  fail when the run starts (``ValueError`` listing them), before any
  node runs; a typo used to end the run silently after the source
  node.
* A fan-out inside a loop runs its branches concurrently and its join
  fires once per iteration: the join rule now follows the graph's
  forward edges (a loop's edge back to its head no longer counts), so
  branches neither ran one at a time nor, with another declaration
  order, fired the join early with half its inputs.
* ``result.output`` no longer depends on which branch finished last:
  when several branches end separately it is the deepest one, then
  the one declared last. A branch that ends early (routes to END)
  doesn't become the output of a run that went on elsewhere.
* An Agent (or nested Workflow) node that comes back interrupted —
  its ``max_turns``, a budget, a guardrail — stops the run:
  ``WorkflowResult.interrupted`` / ``interruption_reason``
  (``"<node>:<reason>"``) are set and ``output`` is the last value
  completed before it. Downstream nodes used to run on ``''``.
* Nested Workflow nodes, Agent nodes and ``as_tool`` run with the
  outer run's ``user_id``, ``session_id`` and ``metadata`` (a nested
  workflow got none of them; Agent nodes lost the metadata).
* Agent nodes on a durable runtime run as child runs of the workflow
  run: each journals under its own namespace (one node's tool result
  is never replayed into another), parallel nodes sharing a runtime
  and session run together instead of taking turns, and a workflow
  used as a tool inside a durable agent run is replayed with it.
* A failing node emits an ``ERROR`` event after
  ``WORKFLOW_STEP_FAILED``, as the ``stream()`` docstring promised.
* ``Workflow.parallel`` raises a failing branch's exception itself, not
  an ``ExceptionGroup``, and takes ``max_concurrency``.
* ``@step`` writes ``step_started`` / ``step_completed`` /
  ``step_failed`` audit entries naming the step when the workflow has
  an ``audit_log``, as documented; the docs no longer claim it
  journals the step.

### Packaging

* Removed the ``dbos`` and ``temporal`` extras: nothing in loomflow
  uses those packages.
* The test suite passes on a bare ``pip install loomflow`` (tests that
  need an optional SDK, tiktoken or OpenTelemetry skip without it).


## [0.16.0] — 2026-10-20

### Changed — `Swarm` handoffs now behave like the reference swarms

Checked against OpenAI Swarm, the OpenAI Agents SDK's handoffs and
LangGraph Swarm, which agree on each point below. **Behaviour changes:**

* **A handoff ends the agent's turn at once.** The handoff tools are
  ``ends_turn`` tools (below), so the next peer takes over without the
  handing-off agent making another model call. Previously it carried on
  for one more call ("I'll pass you to billing"), costing a model call
  per handoff, and that text could end up as the final answer.
* **The next peer sees the shared thread**, including each earlier
  peer's tool calls and their results (``[triage called
  lookup_order({...}) → ...]``), not only its final text.
* **The user's next message goes to the peer that answered last**
  within the same ``session_id`` (``resume_last_agent=True``; the
  Agents SDK's ``last_agent``, LangGraph Swarm's ``active_agent``).
  In-process and bounded, so after a restart a conversation starts at
  ``entry_agent`` again. ``resume_last_agent=False`` restores the old
  behaviour.
* **Loop stops still answer, and say so.** When ``detect_cycles`` or
  ``max_handoffs`` stops the swarm, the peer just handed the
  conversation gets one final turn with no handoff tools, and the run
  is marked ``interrupted`` (``swarm:cycle_detected`` /
  ``swarm:max_handoffs``). Previously the handing-off agent's text came
  back silently as the answer with ``interrupted=False``.
* **Cycle detection waits for three A↔B round trips** instead of two,
  so handing back and forth once or twice (normal in every reference
  swarm) is no longer cut off.

### Added

* ``Swarm(handoffs={...})`` / ``Team.swarm(handoffs=...)``: who may
  hand off to whom, e.g. ``{"triage": ["billing", "tech"],
  "billing": ["triage"]}``. A peer left out of the map cannot hand off.
* ``Tool(ends_turn=True)`` / ``@tool(ends_turn=True)``: a successful
  call ends the agent's turn instead of calling the model again; stop
  hooks and ``output_schema`` validation are skipped for that run.

### Fixed — `Swarm`

* An agent could hand off to itself (the tool listed it as a target),
  restarting itself and spending a handoff. Peers now only see others.
* ``pass_full_history=False`` gave the next peer only the handoff
  marker, without the user's request or anything the previous peer
  found. It now gets the request plus the latest handoff segment, as
  documented.
* A model calling two handoffs in one turn: the first wins; the second
  call fails back to the model.

### Fixed — Jev images + Box follow-ups

* ``typesafe`` extra now requires ``typesafe-sdk>=0.7.5`` — the first
  release with ``Image`` and ``Box`` (0.15.0's ``>=0.7`` admitted
  0.7.0–0.7.4, where images crashed and Box answers were dropped).
  An SDK without ``Image`` / ``Box`` now raises ``DecisionError`` with
  the upgrade command instead of ``AttributeError``.
* Images in a state that builds values on access (a lazy mapping)
  could be sent with ANOTHER image's bytes: the upload cache was keyed
  by ``id()``, which a freed image hands on. Now keyed by the image
  data, so equal images also share one upload.
* A ``TypeError`` mentioning "model" no longer triggers a silent resend
  without the pinned model; ``model=`` is always forwarded.
* SDK question validation errors (non-JSON criteria) surface as
  ``DecisionError`` before anything is sent.
* Line-wrapped base64 in ``Image.data`` is accepted, as
  ``Image.to_bytes()`` and the SDK accept it.
* The "Box questions need Jev 1.14+" hint is only added when the model
  may predate Box — not for ``jev-preview`` / 1.14+, where it hid the
  real error.
* ``Image.from_bytes()`` / ``from_path()`` raise ``ValueError`` for an
  unrecognised format instead of labelling it ``image/png`` (both take
  an explicit ``media_type``); Jev's format error names it unrecognised.
* ``Noul`` criteria naming one outcome twice (``yes`` and ``true``)
  raise instead of silently dropping a description.
* ``JevModel(client=...)`` raises if ``base_url`` / ``timeout`` /
  ``max_retries`` / ``headers`` are also passed (they configure only
  the client JevModel creates, and were silently ignored).
* ``LLMDecisionModel``: a ``None`` in a list state renders as ``null``
  (not "(no description)"); a Noul with no described outcome gets no
  empty ``()``; an unknown question type raises ``DecisionError``
  instead of ``AttributeError`` or being parsed as a Box.
* Tests no longer depend on the developer's ``TYPESAFE_DEFAULT_MODEL``;
  CI installs the ``typesafe`` extra so the real-SDK test runs.

### Fixed — found while checking the docs against the code

* ``memory="sqlite"`` (and ``SqliteMemory(":memory:")`` /
  ``SqliteFactStore(":memory:")``) failed on first use with "no such
  table": each operation opens a new connection, and every plain
  ``:memory:`` connection is a separate empty database. In-memory
  stores now use a named shared-cache database kept open for the
  store's lifetime, and a ``SqliteMemory``'s episodes and facts share
  it. Separate stores stay separate.
* ``SubprocessSandbox`` could not run ``@tool``-decorated functions,
  the normal way to define tools: ``@tool`` rebinds the module name to
  the ``Tool`` wrapper, so pickling the function by reference failed
  ("not the same object as …"). Such functions are now sent by name
  and unwrapped in the child. The docstring also notes the
  ``if __name__ == "__main__":`` guard the ``spawn`` start method needs.
* ``loom run --help`` and the module docstring suggested
  ``--model openai:gpt-4o``, a spec the resolver rejects ("unknown
  model spec"). The examples now use ``gpt-4o`` / ``claude-opus-4-7``.

## [0.15.0] — 2026-10-16

### Added — Jev images + Box (Jev 1.13 / 1.14), full TypeSafe API coverage

* **Images in decisions.** A ``loomflow.Image`` (the same type vision
  agents take) may sit anywhere in the state, a question's
  ``instructions``, or its ``criteria`` — e.g. Choice options described
  by example photos. ``JevModel`` converts each to a
  ``typesafe_sdk.Image`` (multipart upload, one per distinct image),
  adds the ``TypeSafe-Danger-Zone-Images`` opt-in header automatically,
  and rejects non-PNG/JPEG before sending. ``LLMDecisionModel`` attaches
  them to a vision model's prompt as ``<image N>`` placeholders.
* **``Box`` question → ``BoxDecision``** (Jev 1.14+): a bounding box as
  top/left/bottom/right fractions + confidence, with ``to_pixels()``,
  ``padded()``, and ``to_full_image(crop)`` for coarse-to-fine search.
  ``Box`` against a pinned pre-1.14 model fails fast with the fix.
* ``Image.from_path()`` / ``Image.from_bytes()`` (media type sniffed)
  and ``Image.to_bytes()``.
* ``JevModel`` options: ``base_url`` (gateways — OpenRouter, Vercel,
  Pydantic AI), ``timeout``, ``max_retries``, ``headers``,
  ``long_context=True`` (262k context header); default model from
  ``TYPESAFE_DEFAULT_MODEL``; ``async with`` / ``aclose()``;
  ``list_models()``.
* ``Decisions.model`` (the exact version that answered) and
  ``Decisions.request_id``; typed views ``.nouls`` / ``.choices`` /
  ``.scores`` / ``.boxes``.
* Question content may be text, an image, or a JSON-like dict/list;
  Choice/Score ``instructions`` and Choice option descriptions may be
  ``None``; ``Noul(None, criteria={"true": ...})`` is valid.
* ``examples/33_decisions_images.py`` — offline, or live with
  ``TYPESAFE_API_KEY``.

### Fixed

* ``Noul`` outcome criteria were documented as ``"yes"`` / ``"no"``
  keys, which the TypeSafe SDK rejects (it accepts only ``true`` /
  ``false``). Both spellings are now accepted and sent as
  ``true`` / ``false``; any other key raises at construction.
* Only ``jev-latest`` was priced — ``jev-preview``, pinned versions,
  and gateway ids (``~typesafe/jev-latest``) cost $0. All now price at
  $0.042/M input.
* TypeSafe SDK exceptions now surface as ``DecisionError`` (HTTP
  status, request id, and a fix hint for Box-version and size errors;
  the original stays on ``__cause__``).
* ``typesafe`` extra now requires ``typesafe-sdk>=0.7`` (Box/Image).

## [0.14.1] — 2026-09-18

### Fixed — Jev adapter: Score mapping coercion + model forwarding

* Score answers whose ``legend`` / ``probabilities`` arrive in the
  SDK's mapping form ("levels repeated by number") were collapsed to
  their KEYS (``[0, 1, 2]`` instead of ``[0.1, 0.3, 0.6]``). Both
  fields now coerce order-aware from number-keyed mappings,
  text-keyed mappings (aligned to the legend), and plain sequences.
* ``JevModel("jev-<version>")`` now forwards the model version to
  ``system_one`` on every call (previously only used for pricing —
  the wire request silently ran the client's default model). Clients
  without per-call model selection get one precise retry without the
  kwarg.

## [0.14.0] — 2026-09-18

### Added — System One decisions (`loomflow.decisions`)

A new primitive beside `Model`: a `DecisionModel` evaluates typed
questions (`Choice` / `Score` / `Noul`) against state and returns
probabilistic answers — the shape of TypeSafe AI's Jev ("System One"
models). Three backends: `JevModel` (wire adapter, lazy
`typesafe_sdk` import, `loomflow[typesafe]` extra, `TYPESAFE_API_KEY`
via Secrets→env), `LLMDecisionModel` (any loomflow `Model`
constrained to identical result shapes — works with no waitlist),
and `ScriptedDecisions` (test fake). `resolve_decision_model`
dispatches `"jev"` / model specs / instances.

Wired into four seams, all opt-in via one kwarg name:

* `Team.router(decider=...)` / `Router(decider=...)` — classification
  as one `Choice`; confidence feeds the existing
  `require_confidence_above` / `fallback_route` gate.
* `Agent(run_until={"decider": ...})` — goal check as one `Noul`;
  P ≥ 0.75 stops, P ≤ 0.25 re-prompts, the uncertain middle falls
  through to the LLM `checker`.
* `TreeOfThoughts(evaluator_decider=...)` — thought scoring as a
  5-level `Score` mapped onto the existing 0–1 scale.
* `DecisionApprovalPolicy` (an `ApprovalHandler`) — allow / escalate
  / deny by calibrated risk with per-tool threshold overrides;
  fail-closed on the unhandled middle band and on decider errors.
  `DecisionGuard` (a `Guardrail`) blocks on a `Noul` threshold.

Every `decide()` carries loomflow `Usage` (`jev-latest` priced at
$0.042/M in, output free). Example `32_decisions.py` tours all four
seams offline. 28 new tests.

### Fixed — MCP SDK rename tolerated

`mcp.client.streamable_http` renamed `streamablehttp_client` →
`streamable_http_client`; the client now resolves whichever the
installed SDK ships (the old from-import made a NEW SDK look "not
installed" and failed CI).

## [0.13.0] — 2026-09-15

### Added — hybrid search on `PostgresVectorStore`

`PostgresVectorStore.search_hybrid()` — same contract and `alpha`
semantics as the in-memory store, but the lexical leg is real
Postgres full-text search: a generated `content_tsv` column
(GIN-indexed) ranked by `ts_rank_cd` over `websearch_to_tsquery`,
fused with the HNSW cosine ranking by weighted Reciprocal Rank
Fusion. Because FTS scans the whole corpus by index, an exact-term
match (error code, model name) surfaces even when it isn't
vector-close to the query. Metadata filters apply to both legs;
`alpha=0` / `alpha=1` skip the unused leg (pure-lexical never calls
the embedder).

* `init_schema` now creates the full-text column + GIN index and
  upgrades pre-0.13 tables in place (`ADD COLUMN IF NOT EXISTS`;
  Postgres back-fills the generated column). Calling `search_hybrid`
  against an un-upgraded table raises `ConfigError` naming the fix.
* New `fts_language=` kwarg (default `"english"`; validated —
  it's interpolated into DDL). Use `"simple"` for no stemming.
* The alpha-weighted RRF fusion moved to a shared
  `fuse_weighted()` helper used by both stores, so weighting
  semantics can't drift between backends.

## [0.12.0] — 2026-08-27

### Added — first-class DeepSeek support on the OpenAI-compatible path

* `model="deepseek-*"` specs resolve directly to `OpenAIModel` pointed
  at `https://api.deepseek.com`, keyed by `DEEPSEEK_API_KEY` (Secrets
  backend, then env). A missing key raises a loud `ConfigError` rather
  than silently falling back to `OPENAI_API_KEY` — which would have
  sent the wrong secret to DeepSeek.
* Cache-hit accounting falls back to DeepSeek's native
  `prompt_cache_hit_tokens` usage field when
  `prompt_tokens_details.cached_tokens` is absent (`complete` and
  `stream` both).
* Pricing: `deepseek-chat` / `deepseek-reasoner` table entries plus a
  `deepseek` provider cache-read multiplier (0.1x — the official
  context-caching hit rate).

### Added — absolute cached-input rate in `cost_per_mtoken`

`cost_per_mtoken=` on every adapter now also accepts a 3-tuple
`(input, output, cached_input)` in USD/MTok. The third element bills
cache hits at that **absolute** rate instead of the provider's
multiplier — for gateways / resellers whose cached price isn't a
standard fraction of the input rate. The 2-tuple form is unchanged.

### Fixed — `prompt_caching` honours `enabled` on the OpenAI path

A config carrying a `cache_key` with `enabled=False` no longer
forwards `prompt_cache_key` — `enabled` is the documented master
switch. (On OpenAI-compatible failover gateways the cache key is the
only wire-visible caching knob: it pins consecutive requests to one
upstream host so the prefix cache can actually hit. Set
`prompt_caching={"enabled": True, "cache_key": <run or session id>}`.)

## [0.10.28] — 2026-06-30

### Fixed — durable runtime now honours `idempotency_key`

`JournaledRuntime.step` accepted an `idempotency_key` but never used it,
keying the journal purely by step name. Identical tool calls issued on
different turns therefore re-executed their side effects. The journal now
keys by the `idempotency_key` (namespaced under `idem:`) when one is
supplied, else the step name — so logically identical steps deduplicate
to a single execution per session, which the ReAct loop already relies on
(it passes `call.idempotency_key()`, a content hash of tool + args).

### Improved — native hybrid `recall_scored` on every embedding backend

`recall_scored` on `SqliteMemory`, `PostgresMemory`, `ChromaMemory`, and
`RedisMemory` previously delegated to a neutral-score shim (every match
scored `1.0`, no component breakdown). All four now run a real BM25 +
cosine + RRF fusion matching `VectorMemory`, with `bm25_score` and
`vector_score` populated on each `EpisodeMatch`. Candidates come from each
backend's embedding-carrying fetch (SQL scan / pgvector ANN over-fetch /
Chroma `get` / Redis hash scan); `user_id` partition and `time_range`
filtering are preserved.

### Fixed — vector-store cross-backend consistency

Learn one store, use all four with no surprises. Three drifts closed:

* **Non-scalar chunk metadata no longer crashes any backend.** The
  framework's own `MarkdownChunker` emits a `headers` *list*, which
  crashed `PostgresVectorStore.add` and `InMemoryVectorStore.save`
  (Chroma was fixed separately, below). Both now `json.dumps(...,
  default=str)`: lists/dicts round-trip natively (Postgres JSONB /
  InMemory JSON come back as real lists), and an exotic value can
  never crash the write.
* **FAISS scores now honour the cross-store contract.** Its default
  inner-product metric returned a raw dot product while the other
  stores returned cosine in `[-1, 1]` — so scores weren't comparable
  across backends (broke rerank/fusion). FAISS vectors are already
  L2-normalised, so IP *is* cosine; the `l2` metric now maps via
  `1 - d/2` to the same range. Scores are comparable everywhere.
* **`PostgresVectorStore` uses a connection POOL.** Every op
  previously opened and closed a fresh asyncpg connection (10
  searches = 10 handshakes); it now lazily creates a pool
  (`pool_size=`, default 10) and reuses it — call `aclose()` on
  shutdown. A bad DSN surfaces on first use instead of per-call.

The `VectorStore.search` docstring now states the contract (cosine
score direction + the FAISS/InMemory post-filter "best-effort, may
return <k" caveat vs Chroma/Postgres engine-side filtering).

### Fixed — Chroma now accepts the framework's own chunk metadata

`ChromaVectorStore.add` crashed on list/dict metadata values — which
the framework's own chunkers produce (`MarkdownChunker` writes a
`headers` list), so `store.add(chunker.split(...))` failed on
loomflow's own loader output and forced callers to hand-flatten every
chunk. Non-scalar metadata values are now JSON-serialised on write
(`json.loads` them back on read; reads are not auto-parsed) and scalar
keys pass through untouched and stay filterable. Postgres (JSONB) /
InMemory / FAISS were never affected.

### Added — `index_document(path, store)` one-liner ingest

`from loomflow.vectorstore import index_document` — loads, chunks, and
adds a file to any existing vector store in one call (LangChain-parity
with `Chroma.from_documents`), returning the new chunk ids. Defaults to
`RecursiveChunker`; pass `chunker=` to override. Unlike the
`from_texts` / `from_chunks` **factories** (which build a NEW store each
call — a footgun in a loop, now warned in their docstrings), this ADDS
to the store you pass, the right primitive for growing an index over
time.

### Added — `Agent(timeout=)` wall-clock guard

A run with a hung tool or model call previously hung forever — the only
defence was wrapping `agent.run()` in `asyncio.wait_for` yourself.

* **New `timeout=` kwarg** (top-level, sibling of `max_turns`). Wall-clock
  ceiling in seconds for the *whole* run: setup, every model call, every
  tool call (including parallel dispatch and sub-agents), and teardown.
  Default `None` preserves today's unbounded behaviour with zero overhead
  (the guard is a single `is None` check on the no-timeout path).
* **New `RunTimeout` error** (exported at top level, `LoomError` subclass,
  carries `.seconds`). `run()` raises it directly; `stream()` consumers
  see an `ERROR` event and the producer's `ExceptionGroup` carries the
  `RunTimeout` (existing stream error semantics).
* Enforced via `anyio.fail_after`, so cancellation propagates correctly
  through structured concurrency. Also TOML-expressible
  (`timeout = 30.0` via `Agent.from_config`).

### Added — recursive tool schemas for complex parameter types

`@tool` previously mapped only `str`/`int`/`float`/`bool` annotations to
JSON-Schema types; a Pydantic model, `list[int]`, or `Literal` parameter
silently degraded to `{"type": "string"}`, hiding the real shape from the
model.

* **Full recursive schema generation** for non-primitive annotations via
  `pydantic.TypeAdapter` — nested Pydantic models, `list[...]`,
  `dict[...]`, `Literal`, optionals/unions, enums. Nested `$defs` are
  hoisted to the tool-schema root so `#/$defs/...` refs stay valid.
* **Call-time validation back into Python types.** The model's raw dict
  arg arrives at your function as a real `BaseModel` instance;
  `["1", "2"]` for a `list[int]` param arrives as `[1, 2]`. Args sent as
  a JSON *string* (a common model quirk) are decoded and retried once.
  Conservative like the existing primitive coercion: any validation
  failure passes the original value through so the function's own error
  surfaces.
* Primitive params keep the existing cheap coercion path unchanged;
  annotations Pydantic cannot model still fall back to `string`.

### Fixed — atomic episode + tool-transcript writes on Postgres

`PostgresMemory.remember` ran the episode INSERT and the
tool-transcript DELETE/INSERT as three separate implicit transactions,
so a cancellation mid-write (e.g. the new `Agent(timeout=)` firing, or
a process kill) could leave an episode row without its transcript — or
a deleted transcript with no replacement. The sidecar path now runs in
one explicit transaction and rolls back cleanly; the common
no-transcript path is unchanged (a single INSERT was already atomic,
and still pays no extra round-trip). SQLite was already atomic: one
deferred transaction committed at the end, executed on a worker thread
that cancellation cannot interrupt mid-statement.

### Changed — `context_window_for` warns on unknown models

The substring lookup silently returned the conservative 8 192-token
default for unrecognised model names, so compaction thresholds derived
from it fired far too early with no signal. It now emits a `UserWarning`
once per process per unknown name; pass an explicit
`auto_compact_at_tokens=` to silence it.

### Added — `run_until=` run-until-done loop (the `/goal` pattern)

`Agent(run_until=...)` keeps re-prompting the agent until a small, fast
**checker model** confirms a *measurable* stop condition holds — the
"Ralph Wiggum" / `/goal` autonomous loop, built on loomflow's existing
framework-level stop-hook machinery (no new architecture; it wraps any
architecture for free).

* **New `GoalStopHook`** (exported at top level). After each
  architecture pass it runs the checker (`deps.goal_checker`, falling
  back to the main model) asking DONE / NOT_DONE against the condition;
  on NOT_DONE it injects a re-prompt and the agent runs again.
* **Three first-class guardrails** — because an unbounded run-until loop
  is the #1 autonomous-agent failure mode: `max_iterations` (hard
  re-prompt cap), `max_no_progress` (bail when N consecutive passes
  change nothing observable), and `max_cost_usd` (hard cost ceiling; also
  honours the Agent-wide `Budget`). The stop reason is recorded under
  `session.metadata["run_until.exit"]` (`condition_met` / `max_iterations`
  / `no_progress` / `cost_cap` / `budget:*`). A guardrail stop (anything
  but `condition_met`) also sets `RunResult.interrupted` +
  `interruption_reason="run_until:<reason>"`, so a caller can tell "goal
  met" from "hit the cap" without reading metadata.
* **API.** `run_until="all tests pass"` (str sugar) or a dict with
  `condition` (required), `checker` (`Model | str | dict`),
  `max_iterations`, `max_no_progress`, `max_cost_usd`, `checker_prompt`.
  Also TOML-expressible via `Agent.from_config`. The checker is resolved
  through the same `_resolve_model` path as `model=` /
  `tool_result_summarizer=`.
* **`text_only_model_call(..., model=)`** gains an optional model
  override (defaults to `deps.model`) so the checker model is used for
  the judgement; existing callers are unchanged.
* Multi-tenant-safe (all per-run state in `session.metadata`; every
  budget call forwards `user_id`) and fast-mode-safe (the existing
  `fast_stop_hooks` gate flips automatically — no new flag).
* `Team.supervisor`/`swarm`/`router`/`debate`/`blackboard` forward
  `run_until=` to their coordinator (sibling to the existing
  `living_plan=`), so a multi-agent team can run-until-done too.
* Example: `examples/22_run_until_goal.py` (offline, `ScriptedModel`).

### Fixed — tool-call argument coercion + PEP 563 schema typing

Two related bugs in the `@tool` path that caused typed tools to crash on
model-supplied arguments, triggering retry storms (2-3× tokens + wrong
answers). Surfaced by an apples-to-apples framework benchmark.

* **Stringified args are now coerced to their declared schema type.**
  Models routinely emit numeric / boolean tool args as strings
  (`rate_pct="8"`, `replace_all="true"`). `Tool.execute` previously
  passed these straight to the typed Python function, raising
  `TypeError` (`"8" / 100`); the agent then burned turns retrying. Args
  are now coerced (`"8"→8`, `"true"→True`) against the tool's
  `input_schema` before the call. Conservative: only strings are
  coerced, only when the schema names a primitive, and unparseable
  values pass through so the function's own error still surfaces.
* **`@tool` schema typing now works under `from __future__ import
  annotations`.** PEP 563 turns `offset: int` into the *string* `"int"`,
  which the schema builder mapped to the `"string"` JSON type — silently
  mis-typing every tool defined in such a module (and defeating the
  coercion above). `_schema_from_signature` now resolves stringized
  annotations via `inspect.signature(..., eval_str=True)`.

Net effect on a tool-using benchmark: loomflow went from worst (2-3× the
tokens, flaky correctness) to most token-efficient / fastest among
LangGraph, Pydantic-AI, and a raw OpenAI loop. See `benchmarks/`.

### Added — framework benchmarks

`benchmarks/framework_shootout.py` (2 typed tools) and
`benchmarks/shootout_complex.py` (6 chained typed tools) compare loomflow
against LangGraph / Pydantic-AI / raw OpenAI on identical tasks, same
model, verified answers — and guard the tool-call path against
regressions.

### Added — `Tuning` config object for rarely-touched Agent knobs

`Agent.__init__` had grown to 37 keyword arguments, mixing the four
everyone uses (`instructions`, `model`, `tools`, `memory`) with a long
tail of knobs almost nobody sets. The signature is the most-read piece
of documentation a framework has, and that tail taxed every reader.

Ten of those knobs now live on a single optional, typed
`Tuning` dataclass (exported as `loomflow.Tuning`). Every field has a
production-safe default, so `Tuning()` alone is a complete config:

```python
Agent("be helpful", model="gpt-4o")                       # the 99%
Agent("...", model="...", tuning=Tuning(retry_policy=p))  # the 1%
```

**Moved into `Tuning`:** `retry_policy`, `tool_result_summary_threshold`,
`auto_compact_summariser`, `auto_compact_keep_recent_turns`,
`tool_transcript_max_bytes`, `max_stop_hook_iterations`, `stop_hooks`,
`secrets`, `auto_consolidate`, `response_tone`. These were chosen by
real usage (grepped across loom-code, the desktop sidecar, examples and
tests) — every knob still set by a real caller stayed top-level.

`Agent.__init__` drops from 37 → 27 top-level kwargs; the six
`Team.*` builders (`supervisor`/`swarm`/`router`/`debate`/
`actor_critic`/`blackboard`) now forward these knobs to the coordinator
as one `Tuning` instead of ten flat kwargs.

### Deprecated — flat form of the moved knobs

Passing any of the ten moved knobs **directly** to `Agent(...)` (the
pre-`Tuning` form) still works for now but emits a `DeprecationWarning`
naming the exact replacement (`pass them via tuning=Tuning(...)`). The
flat form will be removed in a future release. An explicit `tuning=`
wins over a legacy flat kwarg of the same name, and genuinely unknown
kwargs still raise `TypeError` (the shim absorbs only recognised
`Tuning` fields, so typos are not silently swallowed).

No behaviour changes for existing code on upgrade — only a warning.

## [0.10.20] — 2026-05-16

### Added — Comprehensive Agent-kwarg forwarding through Team.* builders

Closes the **complete** historical-gap audit between
``Agent.__init__`` and ``Team.supervisor`` / ``swarm`` / ``router``
/ ``debate`` / ``actor_critic`` / ``blackboard``. Prior releases
patched individual missing kwargs (``stop_hooks=`` in 0.10.10,
``prompt_caching=`` in 0.10.12, ``tool_result_summarizer=`` in
0.10.13). This release closes the rest in one sweep.

**Newly forwarded through all 6 Team.* builders:**

* ``snip_window=`` — 0.10.13's free list-slicing turn-trim
* ``auto_compact_at_tokens=`` — 0.10.13's mid-Ralph-loop compaction
* ``auto_compact_summariser=`` — companion summariser model
* ``auto_compact_keep_recent_turns=`` — verbatim-tail size
* ``retry_policy=`` — model retry policy (was: only Agent direct)
* ``auto_extract=`` — automatic fact extraction toggle
* ``approval_handler=`` — async approval callback for ask-mode
* ``secrets=`` — secrets manager for resolving API keys
* ``response_tone=`` — default response tone for the coordinator
* ``effort=`` — reasoning-effort dial
* ``strict_effort=`` — hard-error on effort capability mismatch

Eleven kwargs across six builders = 66 forwarding additions, all
mechanical. The full audit table now shows zero gaps; everything
``Agent`` accepts (except the per-call ``output_schema=`` and the
intentionally-overridden ``architecture=``) round-trips through
every ``Team.*`` builder.

**Loom-code impact:** the post-construction monkey-patches in
``loom_code/agent.py`` for ``_snip_window`` and
``_auto_compact_at_tokens`` (added in the previous loom-code
round as a bridge) can now be replaced with clean kwargs.

### Coverage

16 new tests in ``tests/test_team.py``: a comprehensive
``supervisor_with_all_kwargs`` fixture covering 11 kwargs at once
+ 6 spot-check tests on the other builders confirming the same
forwarding. Plus 3 "accepts kwarg without raise" tests for kwargs
(``auto_extract``, ``retry_policy``, ``approval_handler`` +
``secrets``) whose post-construction state isn't directly
introspectable. Full suite: 1598 passing.

## [0.10.19] — 2026-05-16

### Added — Auto-compact at framework level

The third tier of context-budget defence, completing the trio
that pairs with snip (0.10.16) and tool-result summarisation
(0.10.14). When ``session.messages`` accumulates past
``auto_compact_at_tokens`` mid-run, the older half is collapsed
into a single summary system message via an LLM call; the most
recent N user-anchored turn groups survive verbatim.

```python
agent = Agent(
    "you help",
    model="claude-opus-4-7",
    auto_compact_at_tokens=80_000,          # trigger threshold
    auto_compact_summariser="claude-haiku-4-5",  # defaults to main model
    auto_compact_keep_recent_turns=4,        # how many to keep verbatim
)
```

**Where it fires:** inside ``Agent._loop``'s Ralph loop between
architecture iterations. The first architecture pass runs untouched
(zero overhead on short single-turn runs). Before each subsequent
stop-hook-triggered iteration, we count tokens via the 0.10.17
``count_tokens`` helper; if the count exceeds the threshold, we
compact in place.

**What survives the compact:**

* Leading ``Role.SYSTEM`` head — always (identity / instructions).
* A NEW ``Role.SYSTEM`` message with the summary, prefixed
  ``[auto-compacted summary of N dropped messages]`` so the model
  knows what it's reading.
* The last N user-anchored turn groups — verbatim, so recent tool
  results / decisions stay concrete.

**Failure handling:** summariser exception, empty / whitespace-only
output, no anchor to slice at — all result in a graceful no-op
(conversation continues uncompacted). Framework-level token
optimisations must NEVER kill a turn.

**Why mid-Ralph, not at agent.run() boundary:** Each ``agent.run()``
creates a fresh ``AgentSession``; cross-run conversation continuity
comes from Memory rehydration, not from session.messages persisting.
Auto-compact's job is "we've been running for a while WITHIN one
agent.run(), prune before the next model call." The right moment is
between Ralph-loop iterations after enough turns have accumulated.

### Companion helpers

* ``loomflow.agent.auto_compact.context_window_for(model_name)`` —
  best-effort substring lookup for known model families
  (Claude / GPT / Gemini), 8k fallback for unknowns. Lifted from
  loom-code's local ``compact.py``.
* ``loomflow.agent.auto_compact.maybe_auto_compact()`` — the core
  helper, callable standalone from custom architectures.
* New `Event.architecture_event("auto_compacted", tokens_before=,
  messages_before=, messages_after=, messages_dropped=,
  summary_chars=)` for telemetry / ``/cost``-style UIs.

### Coverage

19 new tests in ``tests/test_auto_compact.py`` covering:
``context_window_for`` substring matching across model families
(Claude / GPT / unknown-fallback), ``_split_at_user_anchor``
slicing logic, ``maybe_auto_compact`` flow (under-threshold no-op,
over-threshold compact, no-anchor no-op, summariser-failure no-op,
empty-summary no-op, preamble-stripping), and Agent kwarg
validation (negative / zero threshold rejected, keep_recent
>= 1 enforced, default disabled, summariser defaults to main
model, explicit summariser wins). Full suite: 1582 passing.

### Comparison with the three tiers

| Tier | When | Cost | Granularity |
|---|---|---|---|
| `snip_window=N` (0.10.16) | Before each turn | Free (list slice) | Whole turn groups |
| `tool_result_summarizer=` (0.10.14) | Per tool result | 1 LLM call per oversized result | Single tool result |
| `auto_compact_at_tokens=N` (0.10.19) | Between Ralph iterations | 1 LLM call per compaction | Conversation prefix |

All three opt-in; default-off; compose freely.

## [0.10.18] — 2026-05-16

### Added — Subagent parent-attribution metadata

When ``SubagentInvocation`` spawns a child agent inside an
active parent run, the child's :class:`RunContext.metadata` now
carries two reserved keys recording who spawned it:

* ``_loomflow_parent_session_id`` — the parent's session_id
* ``_loomflow_parent_run_id`` — the parent's run_id

Useful for telemetry / audit attribution ("this child run was
spawned by parent X"), cache / memory partitioning by parent,
and for any custom tool that wants to know "am I running as a
subagent or directly?" — the keys are absent on direct
``Agent.run()`` calls.

### Design notes

The Claude Code "renderedSystemPrompt bytes" pattern doesn't
translate cleanly to loomflow's model — loomflow workers each
have their own ``instructions`` / ``tools`` / ``memory`` by
design (different agent, different identity), unlike Claude
Code's fork-as-copy. Persistent subagents (0.10.10) already
gives us cache-stable system prompts across delegations to the
same worker, so the cache-continuity goal is mostly already
covered.

What WAS missing was a way for the child to know it was
spawned by a specific parent run. Today's answer: reserved
metadata keys on the child's RunContext, set additively (never
clobbers user metadata, never overwrites a deeper ancestor's
attribution thanks to ``setdefault``).

### Coverage

4 new tests in
``tests/test_subagent_parent_attribution.py``: child gets parent
attribution inside an active parent run, child has NO
attribution when constructed outside any parent run (back-
compat), explicit ``context=`` overrides still get attribution
layered on (additive), and the ``setdefault`` rule that
preserves the OUTERmost ancestor identity through nested
subagent chains. Full suite: 1563 passing.

## [0.10.17] — 2026-05-16

### Added — Token counting helper with three-tier fallback

New `loomflow.model.count_tokens.count_tokens(model, messages,
tools=)` helper. The foundation 0.10.19's auto-compact will
build on; immediate use case is `/cost`-style UIs that want
"how close to the context window are we" without a round-trip.

Three-tier fallback chain:

1. **Provider-native** — if the model adapter exposes a
   `count_tokens(messages, tools=)` method, the helper delegates
   (exact byte-accurate counts).
2. **tiktoken** — `cl100k_base` encoding, the GPT-4 / Claude-3+
   family's tokenizer; accurate enough for budget decisions.
   Requires the `loader` extra (which already includes tiktoken).
3. **Char-based estimate** — `chars / 4` (configurable). Last
   resort, zero deps. Always succeeds — `count_tokens` never
   raises, since callers (compact triggers, budget bars) have no
   graceful fallback when counts go missing.

The `Model` protocol is **not** modified — `count_tokens` is
duck-typed via `hasattr` so custom Model impls inherit the
fallback automatically.

### Adapter implementations

* **Anthropic** — native via `client.messages.count_tokens(...)`
  (Anthropic's beta endpoint). Exact byte-accurate count
  matching what the actual completion would be billed for.
  Falls back to `client.beta.messages.count_tokens` on older
  SDKs. Located on `AnthropicModel.count_tokens`.
* **OpenAI / LiteLLM / Echo / Scripted / Retrying** — no
  native impl; inherit the tiktoken/char-based fallback for
  free.

### Coverage

10 new tests in `tests/test_count_tokens.py` covering: char-
based unit cases (empty / single-message / tools / custom
ratio), provider-native dispatch + exception fall-through,
tiktoken-path skipped-when-not-installed, no-native-method
fallback, tools-increase-total invariant, and the always-
positive-int contract. Full suite: 1559 passing.

## [0.10.16] — 2026-05-16

### Added — Snip: bounded conversation window before each turn

`Agent(snip_window=N)` keeps the last N user-anchored turn groups
in the rehydrated message list before each model call — pure
list slicing, no API call. The cheap always-on context-budget
defence that pairs with `tool_result_summarizer` (0.10.14) and
the future auto-compact (0.10.19) as the three tiers of context
management.

```python
agent = Agent(
    "you help",
    model="claude-opus-4-7",
    snip_window=10,   # keep last 10 user-anchored turns
)
```

**Where it fires:** inside `ReAct.run()` right after seed
messages are rehydrated from memory (architectures rehydrate
into `session.messages` at the top of each invocation; snip
happens immediately after that, before the first model call).
Pairs with `Dependencies.snip_window` + `Dependencies.fast_snip`
flag — default-disabled, zero-allocation hot path when not
opted in.

**Slicing rules** (in `loomflow.agent.snip.snip_messages`):

* Snips at `Role.USER` boundaries — never leaves an orphan
  `tool_result` before its preceding `tool_call`.
* Leading `Role.SYSTEM` messages survive every snip (they're the
  identity / instructions, not conversation history).
* `keep_last_n_turns=0` is a no-op (returns the same list object).
* No user messages in history → no-op (no anchor to slice at).

**Event:** emits `Event.architecture_event("messages_snipped",
dropped=N, kept=M, window_turns=W)` when a snip fires — telemetry
+ `/cost`-style UIs can show "trimmed N messages this turn."

### Coverage

12 new tests in `tests/test_snip.py`: 8 unit tests covering the
slicing helper edge cases (empty / zero-window / under-window /
exact-fit / over-window / system-head preservation / no-anchor /
tool-result pairing) + 3 Agent integration tests (negative
rejection, default behaviour, propagation) + 1 end-to-end via
`InMemoryMemory` rehydration confirming the snip event fires
across multiple `agent.run()` calls with a shared `session_id`.
Full suite: 1549 passing.

## [0.10.15] — 2026-05-16

### Added — `tool_result_summarizer=` forwarded through every `Team.*` builder

Closes the same papercut closed by 0.10.10 (``stop_hooks=``) and
0.10.12 (``prompt_caching=``): the 0.10.14 tool-result
summarisation feature now reaches ``Team.supervisor``, ``swarm``,
``router``, ``debate``, ``actor_critic``, and ``blackboard``
coordinators directly via the builder kwargs. Without this,
``Team.supervisor(tool_result_summarizer="haiku")`` raised
``TypeError`` and callers had to monkey-patch
``coord._tool_result_summarizer`` after construction.

```python
team = Team.supervisor(
    workers={"coder": coder_agent, "explorer": explorer_agent},
    model="claude-opus-4-7",
    tool_result_summarizer="claude-haiku-4-5",
    tool_result_summary_threshold=500,
)
```

### Coverage

7 new tests in ``tests/test_team.py`` — one per builder
confirming the kwarg + threshold propagate to the coordinator's
``_tool_result_summarizer`` / ``_tool_result_summary_threshold``,
plus a default-None test ensuring no kwarg means no summarisation
(back-compat). Full suite: 1537 passing.

## [0.10.14] — 2026-05-16

### Added — Tool-result summarization (Claude Code's `tool_use_summary`)

New opt-in `Agent(tool_result_summarizer=<model>)` kwarg. When
wired, the ReAct loop hands any tool result whose rendered
content exceeds `tool_result_summary_threshold` chars (default
500) to a small fast model (typically Haiku) BEFORE appending the
result to conversation history. The summary replaces the verbatim
output — every subsequent turn ships the short version, not the
original.

The single biggest per-turn token saver Claude Code uses. A 5KB
`read_file` result that used to occupy 5KB on every subsequent
turn now occupies ~500 bytes. Over a 10-turn session that
compounds — and unlike auto-compact (which triggers at 80%
context window), this kicks in immediately, before history starts
to bloat.

Failure handling: summariser exception, empty summary, or summary
larger than the original all fall back to shipping the original
verbatim. Principle: summarisation must NEVER kill a turn.

API shape:

```python
agent = Agent(
    "you help",
    model="claude-opus-4-7",
    tool_result_summarizer="claude-haiku-4-5",  # or a Model instance
    tool_result_summary_threshold=500,           # chars; default
)
```

Model-side caveat the developer should know: the agent is
DECEIVED — its next turn sees the summary as if it were the
original. If a multi-turn flow truly needs the verbatim text,
the agent must re-read the file / re-run the command. In
practice coding agents read → reason → write within one turn, so
the verbatim is available during the only turn that needs it.

### Implementation

* New module `loomflow/tools/result_summarizer.py` —
  `summarize_tool_result()` + summary prompt template +
  `DEFAULT_SUMMARY_THRESHOLD` constant.
* `Dependencies.tool_result_summarizer` +
  `Dependencies.tool_result_summary_threshold` +
  `Dependencies.fast_tool_summary` (auto-True when no summariser
  wired — hot path is fully short-circuited).
* `Agent.__init__` accepts `tool_result_summarizer: Model | str |
  None` and `tool_result_summary_threshold: int`. Summariser is
  resolved through the same `_resolve_model` path as the main
  `model=` kwarg, so `tool_result_summarizer="haiku"` shorthand
  works.
* ReAct's tool-dispatch loop (`react.py`) gains a single
  `if not deps.fast_tool_summary` branch right before the
  `Message(role=Role.TOOL, ...)` append. Emits a new
  `Event.architecture_event("tool_result_summarized", tool=, ...,
  original_chars=, summary_chars=)` so telemetry / `/cost`-style
  UIs can show "saved X chars on this turn."

### Coverage

11 new tests in `tests/test_tool_result_summarizer.py` covering:
below-threshold pass-through, above-threshold summarisation,
fall-back on summariser exception, fall-back on empty summary,
the `DEFAULT_SUMMARY_THRESHOLD` constant, Agent kwarg wiring,
negative-threshold rejection, end-to-end event emission for
oversized + undersized tool results, and confirmation that the
feature is fully off when not opted in. Full suite: 1530 passing.

## [0.10.13] — 2026-05-16

### Added — Multi-breakpoint Anthropic prompt caching (3rd/4th of 4)

Until 0.10.13 the Anthropic adapter used only 2 of the 4
``cache_control`` breakpoints the API allows: one on the last
system block, one on the last tool definition. Architectures emit
system content as MULTIPLE messages (instructions / memory blocks /
recall context), but the adapter joined them into a single string
before marking — so a memory-block change busted the entire cached
prefix, and the existence of a per-turn recall block (which changes
every turn) cache-busted EVERYTHING above it.

This release keeps the system parts separated through to the
cache-control helper and emits one ``cache_control``-marked content
block per part — up to 3 system markers + 1 tool marker = the full
4 breakpoints Anthropic supports:

* Single-part system (back-compat shape): 1 marker, identical to
  the pre-0.10.13 wire format.
* Two-part system (instructions + memory OR instructions + recall):
  both blocks marked — each cached independently.
* Three-part system (instructions + memory + recall): all three
  blocks marked. Even if the recall block is per-turn-volatile, the
  instructions + memory blocks still hit cache on every turn via
  their independent markers.
* Four+ part system (defensive cap): only the LAST 3 carry markers
  so we don't exceed the 4-breakpoint hard limit.

Impact on loom-code (the immediate consumer): the ``session_summary``
+ ``loom_index`` working blocks the REPL feeds through
``Memory.update_block`` finally get their own cache entries — they
hit cache turn-to-turn without being invalidated by recall churn.

### Cross-provider scope

Only the Anthropic adapter has work. OpenAI handles prompt caching
server-side without marker hints (`prompt_tokens_details.cached_tokens`
parsing was already in place); LiteLLM inherits from the upstream
provider; Echo/Scripted/Retrying accept the flag for signature
parity but have no backend. Gemini caching is not yet implemented
in loomflow (would require the separate ``CachedContent.create()``
endpoint — can't be expressed as a per-call marker).

### Coverage

5 new tests in ``tests/test_prompt_caching.py`` covering: single-part
back-compat, two-part memory-block marking, three-part full-coverage,
four-part defensive cap, and the cache-off no-op path. Updated
``tests/test_anthropic.py::test_system_messages_kept_as_list_for_cache_block_emission``
to reflect the new ``_to_anthropic_messages -> tuple[list[str], ...]``
signature. Full suite: 1519 passing.

## [0.10.12] — 2026-05-16

### Added — `prompt_caching=` forwarded through every `Team.*` builder

Closes the same papercut that 0.10.10 closed for `stop_hooks=` /
`max_stop_hook_iterations=`: `Team.supervisor`, `swarm`, `router`,
`debate`, `actor_critic`, and `blackboard` now accept
`prompt_caching: bool | Mapping[str, Any] | None = None` and
thread it into the coordinator `Agent(...)`. Previously the kwarg
silently didn't exist on these builders, so callers either had
to monkey-patch `coordinator._prompt_caching` post-construction
or live with an uncached coordinator (workers, which are built
as plain Agents, were already cacheable).

Accepted shapes are unchanged from the underlying Agent API:

```python
Team.supervisor(..., prompt_caching=True)                          # 5m TTL default
Team.supervisor(..., prompt_caching={"enabled": True, "ttl": "1h"})
Team.supervisor(..., prompt_caching={"enabled": True, "cache_key": "session_42"})
```

This unblocks loom-code's coordinator caching (it was already
caching workers, never the coordinator — the team-builder gap was
the reason).

### Coverage

7 new tests in `tests/test_team.py` — one per builder confirming
the kwarg propagates to the coordinator's `_prompt_caching` and
resolves to `enabled=True`, plus a dict-shape test confirming
`ttl="1h"` makes it through end-to-end. Full suite: 1515 passing.

## [0.10.11] — 2026-05-16

### Fixed — Windows compatibility (charmap codec + bash_tool shell)

Two production-blocking bugs surfaced by a remote loom-code user
running on Windows:

**1. ``UnicodeEncodeError: 'charmap' codec can't encode character
'≥'``** — ``LocalDiskWorkspace`` was writing notes via
``Path.write_text(content)`` without an explicit ``encoding=``,
so it picked up the system locale codec. On Windows that's
``cp1252`` ("charmap") which can't represent ``≥``, ``≤``, ``→``,
``✓``, emoji, and many other Unicode characters models routinely
emit. Notes containing npm version specifiers (``≥1.0.0``) crashed
the workspace.

Fix: all nine ``read_text`` / ``write_text`` sites in
``loomflow/workspace/disk.py`` now force UTF-8 via a pair of
helpers (``_read_utf8`` / ``_write_utf8``). Same fix applied
preventively to: ``loomflow/skills/skill.py`` (SKILL.md
loading), ``loomflow/tools/builtin.py`` (recursive read in the
search-and-replace path), ``loomflow/graph.py`` (Mermaid output),
and ``loomflow/vectorstore/inmemory.py`` (vector-store JSON
persistence — also gained ``ensure_ascii=False``).

**2. ``[WinError 2] The system cannot find the file specified``**
— ``bash_tool`` invoked the subprocess via ``["/bin/sh", "-c",
command]``. Windows doesn't have ``/bin/sh`` so the executable
lookup failed before any command could run.

Fix: detect ``sys.platform == "win32"`` and use
``["cmd.exe", "/c", command]`` there; keep ``/bin/sh -c`` on
POSIX. The tool's model-facing description now declares which
host shell it has (``Host shell: cmd.exe (use its native
syntax)``) so the model can adapt its commands to the platform.

### Coverage

5 new regression tests in ``tests/test_workspace_windows_encoding.py``
covering the bug-report scenario (notes containing ``≥``), the
WORKSPACE.md index regeneration with Unicode titles, and the
``.history/*.md`` snapshot path. Tests would FAIL on Windows
pre-fix; on POSIX hosts they pin the encoding via round-trips so
regressions can't sneak back. Full suite: 1508 passing on macOS;
the same suite is the contract Windows now has to meet too.

## [0.10.10] — 2026-05-16

### Added — Persistent subagents across every `Team.*` builder

`Team.supervisor`, `Team.swarm`, `Team.router`, `Team.debate`,
`Team.actor_critic`, and `Team.blackboard` all gain a
`persistent_subagents: bool = True` kwarg. When enabled (the
default), each worker is registered with a stable
`worker_<role>_<ULID>` ID and a stable `session_id` that is
reused on every spawn — so workers accumulate conversation memory
across handoffs, rounds, and ALSO across multiple `Agent.run()`
invocations on the same coordinator.

This is the Claude-Code parity feature: the supervisor's
"researcher" is the *same agent* across turn 1 and turn 5; the
swarm's "billing" peer remembers what it told the user last week;
the actor-critic pair iterates with full memory of the prior
critique rounds. Set `persistent_subagents=False` to restore the
legacy per-spawn stateless behaviour.

New `send_message(to=<worker_id>, content=<message>)` tool — the
companion to `delegate`. Where `delegate(target, instructions)`
spawns or re-engages a worker by ROLE, `send_message(to=...)`
addresses a specific worker by its persistent ID and continues
the worker's conversation thread. Auto-wired by
`Team.supervisor` when `persistent_subagents=True`.

Multi-tenant safety: worker handles pin `user_id` on first touch.
Cross-user `delegate` / `send_message` calls return a clear
tool-result error string (no raise) and never reach the
underlying agent. Per-handle `anyio.Lock` serialises concurrent
calls to the same worker; different workers stay parallel.

New module: `loomflow.agent.worker_registry` —
`_WorkerHandle`, `new_worker_id`, `build_worker_registry`,
`resolve_persistent_session` (used by every architecture's
spawn site). New tool factory:
`loomflow.tools.send_message.make_send_message_tool`.

### Coverage

All six team architectures (Supervisor, Swarm, Router, Debate,
ActorCritic, Blackboard) thread the registry through every
spawn site — judge, debaters per round, coordinator + decider,
actor + critic across rounds, blackboard contributors, swarm
handoff targets, router specialists. 21 new tests in
`tests/test_persistent_subagents.py` covering primitive
behaviour + opt-in/out across all six builders + error paths
on `send_message`.

### Added — `stop_hooks=` / `max_stop_hook_iterations=` on every `Team.*` builder

Closes the same papercut that `prompt_caching=` has on Team
builders today: callers previously had to mutate
`coordinator._stop_hooks` and `coordinator._max_stop_hook_iterations`
post-construction. Now passable directly through the builder
kwargs on `Team.supervisor` / `swarm` / `router` / `debate` /
`actor_critic` / `blackboard`.

### Added — `examples/20_persistent_subagents.py`

Zero-key example (uses `EchoModel`) demonstrating the persistent
vs legacy modes side-by-side + showing the registry contents on
`Team.debate` + `Team.actor_critic` for reference.

## [0.10.8] — 2026-05-16

### Added — `StopHook` protocol for framework-level Ralph loop

New `Agent(stop_hooks=[...], max_stop_hook_iterations=15)` lets
framework or user code force the agent to keep working when the
architecture would otherwise exit. Fixes the structural failure
mode where ReAct exits on text-without-tool-call mid-plan ("Now
let me scaffold the backend..." → ReAct treats as final answer →
plan sits with steps still in `doing`).

API:
- `loomflow.StopHook` — Protocol, async-callable. Returns a
  `StopHookResult` to force continuation, or `None` to vote stop.
  First non-None per iteration wins.
- `loomflow.StopHookResult` — frozen dataclass: `inject_message`
  becomes a user turn; `reason` lands on telemetry + audit.
- `Agent.max_stop_hook_iterations` — bounded loop; `0` disables.
- `Dependencies.fast_stop_hooks` — auto-set True when no hooks
  registered (no-op default keeps LangChain-class latency).

Auto-registration: `Agent(living_plan=True)` prepends a
LivingPlan stop hook that re-prompts when any step is `doing`/
`todo` and names the specific step. Opt out via
`living_plan={"auto_stop_hook": False}`.

LivingPlan tool prompt updated: enforces "exactly ONE `doing` at
a time", "mark `done` IMMEDIATELY", and "no final response while
any step is `doing`/`todo` — the framework will re-prompt you."

Telemetry: `Event.architecture_event` with `stop_hook.fired` /
`stop_hook.exhausted` names. No new EventKind value.

Industry precedent matches Claude Code's `handleStopHooks` +
TodoWriteTool discipline; AutoGen's `TerminationCondition`;
Cursor's judge agent; Anthropic `/goal`. Loomflow now has the
primitive at the framework layer instead of forcing each
consumer to re-implement the loop. 13 new tests; full 1480-test
suite green; `mypy --strict` clean.

## [0.10.6] — 2026-05-15

### Added — `web_tool` for agent web search (Serper + DuckDuckGo)

`from loomflow.tools import web_tool` — a single tool factory the
user wires into an Agent's `tools=` list. The model calls it as
`web_search(query=...)` and gets back a markdown-formatted top-N
result list (title, URL, snippet per result) — directly readable,
no JSON parsing in the prompt.

Two backends:

* `web_tool(backend="serper")` — Google via https://serper.dev.
  Best quality. Needs an API key (env `SERPER_API_KEY` or
  `api_key=` kwarg). Optional extra: `pip install loomflow[serper]`.
* `web_tool(backend="duckduckgo")` — Free, no key. Lower /
  variable quality, DDG rate-limits. Optional extra:
  `pip install loomflow[duckduckgo]`.

Convenience bundle: `pip install loomflow[web]` (both).

Both backends produce identical output shape so swapping doesn't
change what the model has learned to parse. Lazy SDK imports —
`import loomflow.tools` doesn't require either extra. Network
errors return a `"(web search failed: ...)"` string rather than
raise, so agents see the failure as a tool result and can decide
what to do next (retry, ask the user, try a different query).

14 new tests cover backend selection, missing-key ConfigError,
the result-formatting contract (both backends), the HTTP error
path, and identical tool shape across backends.

Future expansion: a `web_fetch_tool` for reading specific URLs
(HTML → markdown), additional backends (Brave, Tavily, Google
PSE). The `backend=` selector is the seam.

## [0.10.4] — 2026-05-15

### Fixed — sub-agent costs were silently lost in multi-agent architectures

Every architecture that spawned a sub-`Agent` via the
`SubagentInvocation` helper — `Supervisor`, `Swarm`, `Router`,
`ActorCritic`, `MultiAgentDebate`, `BlackboardArchitecture` — was
discarding the sub-agent's `RunResult` after extracting only its
`output`. The parent's `RunResult.cost_usd` and token counts
therefore reflected ONLY the parent's own model calls and silently
omitted every spawned worker. Anyone using `Team.supervisor` in
production saw a misleadingly small cost number.

Fix: `SubagentInvocation` gains a `rollup_into: AgentSession | None`
kwarg. When provided, the helper rolls the sub-agent's usage into
that session's `cumulative_usage` the moment the sub-agent's
`completed` event fires. Every architecture using the helper has
been updated to pass `rollup_into=session`. Supervisor's no-event-
sink fallback path (legacy `Agent.run()` call) does the rollup
inline.

Two regression tests in `tests/test_team.py` (Supervisor and Swarm
representatives) cover the contract — they assert the team's
`RunResult` reflects coordinator + worker costs combined.

No public API change; bug-fix release. Anyone using `Team.*` builders
will see their reported costs go up — that's the *real* number that
should always have been visible.

## [0.10.0] — unreleased

### Fixed — LivingPlan `plan_write` rejected weak-model step shapes

`_coerce_steps` filtered `steps` down to `isinstance(s, dict)` —
so when a weaker model (gpt-4.1-mini and friends) emitted `steps`
as a list of plain description *strings*, every element was
dropped and the plan came out empty (`0/0 done`). A bare step
dict the model forgot to wrap in a list errored outright.

Coercion is now genuinely lenient — it salvages: `list[str]`
(each string → a `todo` step), a list whose elements are
stringified-JSON dicts, a bare `dict` (single step, auto-wrapped),
and any of those inside a JSON string. It only errors when the
input is empty or has nothing salvageable. Per-element coercion
moves into `_coerce_one_step`; numbered-text into
`_coerce_numbered_text`.

### Fixed — `search_notes` multi-word queries (was returning nothing)

The workspace BM25 scorer tested the *entire query string* as one
substring (`q in body`), despite the docstring claiming
"BM25-ish". So any multi-word query — `search_notes("conda env
conflict")` — returned nothing unless that exact phrase appeared
verbatim. Multi-word queries are the norm for agent recall, so
this silently crippled the self-improvement loop.

Fix: the query is now tokenized; each term is scored independently
at the three tiers (title 1.0 > tag 0.7 > body 0.5) and the note's
score is the per-term tiers averaged over the query terms — OR
semantics ranked by coverage. A single-word query collapses to the
old substring-tier match, so existing callers are unaffected. The
scorer is now shared (`_common.score_bm25`) so the disk and
in-memory backends can't drift.

### Fixed — workspace rooted under a dot-directory listed zero notes

`_is_in_meta_dir` (workspace-v2) flagged *any* dot-prefixed path
part, intending to exclude `.history` revisions — but a workspace
rooted under a dot-directory (`.loom/notebook`, `.claude/workspace`)
has a dotted segment in every note's path, so every note got
filtered out of `list_notes` / `search_notes` / the index. Now
checks specifically for the `.history` segment.

### Fixed — `attribute_outcome` now works AFTER a run (was a silent no-op)

The self-improvement loop had a fatal gap: `attribute_outcome`
drained the per-run citation contextvar, but `Agent._loop` RESETS
that contextvar at run-end. So calling `attribute_outcome` after
`agent.run()` / `agent.stream()` returned always found an empty
set and did nothing — the citation counts never moved.

Fix:

* `RunResult` gains `cited_slugs: list[str]` — the workspace note
  slugs the agent read during the run, snapshotted from the
  contextvar just before it's reset.
* `Workspace.attribute_outcome` gains an explicit `slugs=` param.
  Pass `RunResult.cited_slugs` and it works reliably post-run.
  `slugs=None` keeps the old in-run contextvar-drain behaviour
  for tools / hooks that call it mid-run.

Canonical post-run pattern:

```python
result = await agent.run(prompt, user_id="u")
await workspace.attribute_outcome(
    success=<did it work?>,
    slugs=result.cited_slugs,
    user_id="u",
)
```

### Added — workspace retention: `Workspace.prune()`

`Workspace.prune()` is the workspace garbage-collector — citation-
aware retention that **hard-deletes** stale, low-value notes while
protecting valuable ones.

A note is pruned only when ALL hold:

* ``older_than`` is set AND the note's last activity
  (``max(updated_at, last_cited_at)``) is older than the window.
  When ``older_than`` is ``None``, age is not a filter (every note
  is age-eligible — the docstring strongly recommends passing it).
* ``cited_count`` is below ``min_cited_count`` (default 1, so a
  note cited even once survives).
* ``kind`` is not in ``keep_kinds`` (e.g. ``["decision"]`` to
  never GC decisions).

``keep_last_versions=N`` separately trims each surviving note's
``.history`` to the most recent N revisions — history grows
fastest, so it gets its own cap.

This is where the citation metadata (``cited_count`` /
``success_count`` / ``last_cited_at``) earns its keep: pruning is
SMART — "delete old uncited notes but keep anything that's been
referenced" — rather than dumb time-based deletion that loses
valuable old knowledge.

``prune`` is observation-class (no author-ownership check) — it's
an operator / maintenance op, not an agent action. Don't wire it
as an agent tool; call it from a cron job, an end-of-benchmark
hook, or manually. Mirrors ``Memory.forget``.

Returns a new ``PruneResult`` (Tier 1 export) with
``notes_deleted`` / ``versions_deleted`` / ``notes_kept`` counts.
Disk backend hard-deletes the ``.md`` file + its embedding
sidecar + its ``.history`` dir; in-memory backend drops the dict
entries. Multi-tenant: only touches the given ``user_id``'s
partition.

### Added — workspace self-improvement loop: citation tracking + outcome attribution + relevance-aware search

Three additions that turn the workspace from a passive notebook
into the substrate for an agent that gets smarter with every run:

1. **Citation tracking via contextvar.** A new
   ``_ambient_citations_var`` is installed by ``Agent._loop`` for
   the duration of every run. ``Workspace.read_note`` and
   ``read_version`` log the slug they returned into this set.
   Best-effort: outside a run (tests, direct tool calls) the set
   doesn't exist and the loggers no-op. No author check — citation
   is OBSERVATION, not authorship.

2. **Outcome attribution via ``Workspace.attribute_outcome(success,
   user_id)``.** Drains the per-run citation set and updates each
   cited note's metadata: ``cited_count`` += 1, ``success_count``
   += 1 when ``success=True``, ``last_cited_at`` = now. Returns
   the number of notes whose metadata was updated. User code
   calls this after ``agent.run()`` returns, passing a
   pass/fail signal — the workspace then knows WHICH past notes
   actually led to working outcomes.

3. **Relevance-aware search ranking.** ``search_notes`` gains an
   opt-in ``boost_relevance: bool = False`` kwarg. When True,
   each result's base score is multiplied by a citation-history
   boost: ``1 + log(1+cited_count) + 2*log(1+success_count)`` —
   log scaling so a single runaway-popular note doesn't drown
   out fresh ones, success-citations weighted 2x mere citations
   so "verified useful" outranks "merely read." Default off
   preserves back-compat. Available in all four modes (``auto``
   / ``bm25`` / ``semantic`` / ``hybrid``).

Public additions: three optional fields on ``Note`` and
``NoteSummary`` (``cited_count: int = 0``, ``success_count: int = 0``,
``last_cited_at: datetime | None = None``). Legacy notes (no
citation history in frontmatter) default to 0 and start
accumulating from first cite.

This is the **scaffold for self-improvement**, not the full
loop. The framework now KNOWS which past notes were useful;
follow-up work would add an offline "dreaming" pass that uses
that signal to consolidate / promote / archive notes. But just
the relevance signal alone — usable today — means search results
improve as the agent's history grows. Search results in run N+1
are biased toward notes that worked in runs 1..N.

### Added — workspace v2: namespacing, archive, versioning, questions, semantic search, shape-aware prompt

Six additions to `loomflow/workspace/`, all backward-compatible. Legacy `.md`
files load cleanly; existing Agent / Team calls keep working unchanged.

1. **Namespacing** — `write_note(..., namespace="...")` scopes writes to a
   sub-bucket. `list_notes` / `search_notes` ignore namespace by default
   (teammates' work in adjacent namespaces stays visible); pass
   `namespace=` to filter explicitly. `make_workspace_tools(workspace,
   namespace=...)` scopes a member's WRITES to one namespace.

2. **Archive** — `Workspace.archive_note(slug)` sets `archived_at`.
   Default behavior of `list_notes` / `search_notes` EXCLUDES archived
   notes; pass `include_archived=True` to see them. Archived notes
   remain readable by slug via `read_note`. New `archive_note` tool is
   on by default in `make_workspace_tools` (opt out via
   `include_archive=False`).

3. **Revision history** — every `update_note` snapshots the prior body
   into a `.history/<slug>/0001.md` sequence (4-digit monotonic
   counter). New methods `list_versions(slug)` / `read_version(slug, n)`
   on the Workspace protocol. Excluded from `list_notes` via a
   `_walk_note_files` filter so historical revisions never surface as
   live notes.

4. **Ask / answer pattern** — opt-in via `make_workspace_tools(...,
   questions=True)`. Adds `ask_question(title, content)` (writes
   `kind="question"` with `answered=False`), `answer_question(slug,
   content)` (writes a child finding + flips the question's
   `answered=True`), and `list_open_questions()` (lists unanswered).
   Cross-author safe via a new `mark_answered` carve-out on
   `update_note` — non-owners can flip the answered flag without
   touching the question body.

5. **Semantic search** — optional `embedder=` ctor param on
   `LocalDiskWorkspace` and `InMemoryWorkspace`. When wired,
   `write_note` also persists an embedding sidecar (with model name
   for stale-vector detection); `search_notes(query, mode=...)` accepts
   `"auto"` / `"bm25"` / `"semantic"` / `"hybrid"`. Hybrid mode uses
   reciprocal rank fusion (RRF) of BM25 + cosine. Default `auto`
   = hybrid when an embedder is wired, BM25 otherwise.

6. **Shape-aware prompt section** — `workspace_prompt_section` now
   produces TWO variants. When `teammates` is non-empty, the copy
   emphasises team coordination ("share findings with teammates"). When
   `teammates` is None / empty (single-agent cross-run mode), the copy
   emphasises persistent knowledge across runs ("this is YOUR
   persistent notebook"). Empirical motivation: Sonnet was skipping
   the notebook in single-agent mode because the team-language confused
   it about whether the notebook applied to its situation.

Public additions: `NoteVersion` (Tier 1). New optional fields on `Note` /
`NoteSummary`: `namespace`, `archived_at`, `answered`, `answered_by`,
`parent_slug`. `extra="ignore"` on `Note.model_config` for forward-compat
on future schema bumps.

Protocol additions (breaking for duck-typed `Workspace` implementations
— accept and document since workspace is young): `archive_note`,
`list_versions`, `read_version` are now part of `Workspace`. The
in-tree backends `LocalDiskWorkspace` and `InMemoryWorkspace` implement
all of them.

### Added — TodoWrite-style living plan via `living_plan=`

`Agent(living_plan=True)` wires two structured-plan tools onto the
agent: `plan_write(goal, steps)` (atomic full-list rewrite — every
call returns the rendered plan back as markdown, so the plan
becomes load-bearing in the conversation) and `plan_read()`. Each
step is `{description, status, finding}` where status is one of
`todo` | `doing` | `done` | `blocked` | `skipped`. Synonyms like
`in_progress` / `WIP` / `failed` are auto-normalised. The `steps`
argument accepts four serialisation shapes (native list, JSON
string of list, JSON string of `{"steps":[…]}` wrapper, free-form
numbered text) because providers serialise complex args differently.

When `workspace=` is also wired, the plan mirrors to a `kind="plan"`
note in the shared notebook — the first `plan_write` creates the
note, subsequent calls `update_note` the same slug. A
`recall_past_plans(query)` tool is auto-added in this case, so
future runs can search past plans by free-text query and bootstrap
from ones that match. Cross-task plan lineage is multi-tenant by
`user_id`, partitioned via the standard `RunContext`.

Per-run plan state lives in a new `_ambient_living_plan_var`
contextvar (mirroring `_ambient_workspace_var`), so concurrent
`agent.run()` invocations on the same `Agent` instance have
isolated plans. Custom architectures / hooks read the active plan
via `loomflow.tools.plan.get_active_plan()`.

Public exports: `LivingPlan` and `LivingPlanStep` at the top level;
`make_plan_tools`, `make_recall_past_plans_tool`,
`living_plan_prompt_section`, `resolve_living_plan`,
`ResolvedLivingPlan` under `loomflow.tools`.

Default is **opt-in** for v0.10.0 (`living_plan=None` → disabled).
v0.11 will flip the default to "auto" — on when `tools=` is
non-empty, off otherwise — after the primitive has been dogfooded.

Empirical motivation: Terminal-Bench 2.0 tasks where the agent
previously failed 3× in a row (across 3 different architectures)
were resolved on the first attempt after adding a structured plan
tool. The pattern is mainstream in 2026 (Claude Code's TodoWrite,
Devin's plan-mode, OpenHands' task graph) — empirical SWE-bench
data shows scaffolding moved scores from 1.96% to 78.4% holding
the model constant.



This release turns Loom from a working agent harness into a
**production framework**. Five themed milestones (M1–M5) close the
gaps that separate a demo loop from something you put in front of
paying users — multi-tenant safety, conversation continuity, typed
outputs, retry/error taxonomy, and a fast path that skips no-op
integrations. Plus an audit pass that aligns the public surface,
a Sphinx docs site, migration guides for LangGraph and the raw
OpenAI SDK, and a live integration suite that hits paid endpoints.

Every change is **additive**; existing code keeps working unchanged.
Multi-tenancy and structured outputs are opt-in by passing
`user_id=` / `output_schema=`. Retry-on-transient is auto-applied
to in-tree network adapters (OpenAI, Anthropic, LiteLLM); custom
models opt in.

### Added — verbatim audit capture via `audit_log={...}` dict

The default audit log is compliance-friendly: prompts are truncated
to 500 chars, the model's final output isn't recorded, and tool
results carry only `ok` / `denied` / `error` / `reason`. That's
right for regimes that prohibit logging customer PII verbatim.

For **debugging**, **post-incident replay**, or **internal
investigations**, opt into verbatim capture by passing the existing
`audit_log=` parameter a config dict — no extra class to import:

```python
agent = Agent(
    "...",
    audit_log={
        "name": "./audit.jsonl",   # path; omit for in-memory
        "scope_full": True,         # capture prompts + outputs + tool bodies
        "secret": "hmac-key",       # optional signing key
    },
)
```

The same dict works on `Workflow(...)`. With `scope_full: True` the
audit payload includes the full prompt, the model's final output
(and `parsed` for structured runs), the full tool result body, and
tool call duration. Signatures still verify cleanly.

`Agent(audit_log=...)` and `Workflow(audit_log=...)` now share one
resolver — accepts `None`, an `AuditLog` instance, a `str` / `Path`
sugar for `FileAuditLog`, or the new dict form. The class
`FullTranscriptAuditLog` is still available for power users who
want to wrap a hand-built backend; `isinstance(log,
FullTranscriptAuditLog)` is the audit reviewer's signal that PII
may be in the log.

### Added — dict-form `model=` config

The `model=` parameter now accepts a config dict, mirroring the
`audit_log={...}` shape — one parameter carries the model spec and
related agent-level defaults (no need for separate `effort` /
`strict_effort` kwargs at the call site):

```python
agent = Agent(
    "Plan the migration in detail.",
    model={
        "name": "claude-opus-4-7",
        "effort": "high",
        "strict_effort": True,
    },
)
```

Recognised dict keys: `name` (the model spec — required; `model`
is an alias), `effort`, `strict_effort`. Top-level kwargs win when
both are specified, so `Agent(model={"effort": "low"},
effort="high")` uses "high". Unknown keys raise `ConfigError`.

Equivalent to the explicit form `Agent(model="claude-opus-4-7",
effort="high", strict_effort=True)` — pick whichever reads better
at the call site.

### Added — `effort` dial for reasoning-capable models

One enum, one kwarg, every provider's shape — agents can now
request "more thinking" without learning each lab's API.

```python
agent = Agent(
    "Plan the migration in detail.",
    model="claude-opus-4-7",
    effort="xhigh",       # Loom translates per provider
)
# Per-call wins over the agent default:
await agent.run("...", effort="low")
```

`effort` accepts ``"minimal" | "low" | "medium" | "high" | "xhigh"
| "max"`` (exported as ``loomflow.Effort``). Each adapter
translates into the provider's native shape:

* **OpenAI** o-series / GPT-5 — `reasoning_effort` (`xhigh` / `max`
  clamp to `high` — OpenAI's enum tops out there).
* **Anthropic Opus 4.7 / Mythos** — adaptive `thinking` +
  `output_config.effort`, the only regime where `xhigh` and `max`
  pass through unclamped.
* **Anthropic Opus 4.6 / Sonnet 4.6** — adaptive + effort enum
  (xhigh/max clamp to high).
* **Anthropic Sonnet 3.7 / 4 / 4.5** — legacy
  `thinking.budget_tokens` integer (1024 → 32768 across the
  range).
* **LiteLLM** — `reasoning_effort` forwarded; LiteLLM handles
  per-provider routing.

Adapters whose model doesn't support reasoning effort emit a
one-time warning per `(model, effort)` pair and drop the kwarg —
opt into hard-fail with `Agent(..., strict_effort=True)` to catch
typos or capability mismatches loudly during development.

### Added — `FileTelemetry` — JSONL telemetry on disk

A no-collector-required sink for users who want spans + metrics
persisted to disk in a parseable format. Each completed span
and metric emit becomes a single JSON line, with a ``"kind"``
discriminator so downstream pipelines can split them.

```python
from loomflow.observability import FileTelemetry

agent = Agent(..., telemetry=FileTelemetry("./traces.jsonl"))
await agent.run("...")
```

Output:

```jsonl
{"kind":"span","name":"loom.turn","trace_id":"...","parent_span_id":"...","duration_ms":380,"attributes":{"turn":1},"exception":null}
{"kind":"span","name":"loom.run","parent_span_id":null,"duration_ms":420,...}
{"kind":"metric","name":"loom.tokens.input","value":42,"instrument_kind":"counter","attributes":{},"emitted_at":"..."}
```

Query offline with `jq`:

```shell
jq -c 'select(.kind=="span" and .duration_ms > 1000)' traces.jsonl
jq -c 'select(.attributes.session_id=="sess_xyz")'     traces.jsonl
```

Mirrors `FileAuditLog`'s pattern: parent dir auto-created,
writes through `anyio.to_thread.run_sync` so the event loop
never blocks on disk I/O, internal lock serialises concurrent
emits from parallel tool dispatches, file is append-only so
restart-recovery is free.

**Complements** `FileAuditLog`; doesn't replace it. Audit log =
business events for compliance; telemetry = performance /
diagnostic spans. Run both together in production for full
offline forensics. No rotation built in — use `logrotate` /
`journald`.

5 new tests: span JSONL format, metric kind tag, parent dir
auto-creation, exception recording, append-across-restart.

### Added — `InMemoryTelemetry` + `ConsoleTelemetry` + `MultiTelemetry`

Three new telemetry sinks that need no OTel collector deploy.
Previously the only "see what spans my agent emits" path was
`OTelTelemetry` plus ~10 lines of OTel SDK boilerplate
(``TracerProvider`` + ``SpanProcessor`` + ``InMemorySpanExporter``).
That's the right primitive for production, but pure friction
for tests, exploration, and dev "tail my agent" workflows.

```python
from loomflow.observability import (
    InMemoryTelemetry, ConsoleTelemetry, MultiTelemetry,
)

# Assert on spans + metrics in unit tests
tel = InMemoryTelemetry()
agent = Agent(..., telemetry=tel)
await agent.run(...)
assert any(s.name == "loom.tool" for s in tel.spans())

# Watch a flow live in stderr while developing
agent = Agent(..., telemetry=ConsoleTelemetry())

# Fan out — see live AND inspect after
in_mem = InMemoryTelemetry()
agent = Agent(..., telemetry=MultiTelemetry([
    ConsoleTelemetry(), in_mem,
]))
```

`InMemoryTelemetry` records each span as a
:class:`~loomflow.observability.CapturedSpan` (name, trace_id,
span_id, parent_span_id, started_at, ended_at, duration_ms,
attributes, optional exception repr). Metrics become
:class:`~loomflow.observability.CapturedMetric` with the
auto-detected instrument kind (counter vs histogram) — same
suffix-based dispatch rule as `OTelTelemetry`.

`ConsoleTelemetry` prints one line per span completion + one
line per metric emit. Indented by parent depth so the trace
tree is visible. Default stream is `sys.stderr`; `show_metrics=
False` available for span-only output.

`MultiTelemetry` enters every sink's ``trace()`` contextmanager
via `AsyncExitStack`, so cleanup runs in reverse order even
when one sink raises mid-emit. ``MultiTelemetry([])`` is rejected
with a clear "use NoTelemetry() for a no-op" error.

Production path unchanged — `OTelTelemetry()` with no args still
picks up the globally-configured OTel `TracerProvider` /
`MeterProvider`.

10 new tests across span hierarchy, metric kind dispatch, clear-
state reset, exception recording, console stream output, multi
fan-out, empty-sink rejection.

Updated `examples/13_telemetry.py` — was 80 lines of OTel SDK
plumbing, now 30 lines of Loom-native sink usage.

### Added — `response_tone=` on Agent + Workflow

A new optional kwarg that steers *how* the agent phrases its
output — not *what* it answers. Pass a preset name or any
free-form string; the framework appends a one-line style
directive to the system prompt. Default is ``None`` (no
directive, no behaviour change).

```python
# Preset
agent = Agent("...", model="gpt-4.1-mini", response_tone="legal")

# Free-form passthrough — preset map is convenience, not gatekeeper
agent = Agent("...", response_tone="warm but precise, like a doctor")

# Per-call override beats agent default
result = await agent.run("...", response_tone="casual")

# Workflow ambient flows to nested agents that didn't set their own
wf = Workflow.chain([agent_a, agent_b], response_tone="executive")
```

**Shipped presets** (one sentence each, intentionally tight):
``casual``, ``professional``, ``technical``, ``legal``,
``finance``, ``executive``, ``academic``.

**Resolution order**: per-call > agent default > workflow ambient
> ``None``. Same propagation pattern as ``Workflow(memory=...)``
— via a contextvar in :mod:`loomflow.core.context` that the
workflow installs in ``stream()`` and resets in ``finally``.

**Tone vs persona vs instructions** — three orthogonal levers:

* **Instructions** (``Agent(instructions=...)``) — *what* the
  agent does.
* **Persona** (text inside instructions, e.g. "You are a tax
  lawyer...") — *who* the agent is.
* **Tone** (``response_tone=``) — *how* the agent phrases its
  output.

Free-form strings let users pin a custom org voice without
registering it as a preset. The framework treats the value as
opaque text appended to the system prompt — the model handles
the actual styling.

**Interaction with structured output:** when both
``response_tone`` and ``output_schema`` are set on a non-native
model adapter (so the schema directive does get injected), the
tone is appended AFTER the schema so it's the last thing the
model reads. For native-structured-output adapters (OpenAI,
Anthropic), only the tone is appended; the schema is the
API-level constraint as before.

### Fixed — Don't double-inject schema for native structured output

When the model adapter declares
``supports_native_structured_output = True`` (OpenAI, Anthropic,
LiteLLM-passthrough), the agent loop no longer ALSO appends the
JSON Schema as text into the system prompt. The native API-level
constraint (``response_format=json_schema, strict=True`` /
forced ``__output__`` tool call) is sufficient on its own;
duplicating the schema in the prompt was just dead tokens —
~2k extra input tokens per structured-output call.

Concrete impact, measured on ``gpt-4.1-mini`` against the
benchmark scenario in ``test/bench/`` (RAG + Pydantic
``PdfSummary`` schema):

* Input tokens: **~3,091 → ~1,100** (≈64% reduction).
* Cost per call: **$1.535m → ~$0.55m** (Loom now cheaper than
  LangGraph's $0.729m on the same workload).
* Reliability: unchanged — validate-with-retry still injects
  the schema into the retry message if the model ever produces
  invalid JSON.

Custom user-supplied model adapters that don't set the flag keep
the prompt-augmentation safety net (default off). Two tests guard
against regression: one for the native-skip path, one for the
non-native still-injects path.

### Added — `Memory.recall_scored()` — hybrid BM25+vector retrieval with score breakdown

A protocol-evolution change so adding rerankers / MMR / hybrid
weighting later isn't a breaking surface change. The new
``recall_scored`` method returns a list of :class:`EpisodeMatch`
— each carrying the raw episode plus a fused score and the
component scores (BM25, vector cosine, optional reranker) used
to rank it. Callers that want to apply a downstream reranker, an
MMR diversifier, or a score-threshold filter can now do so
without re-running recall.

```python
matches = await agent.memory.recall_scored(
    "postgres replication",
    user_id="alice",
    alpha=0.5,        # 0=BM25 only, 1=vector only, 0.5=balanced (RRF)
)
for m in matches:
    print(m.episode.input, m.score, m.bm25_score, m.vector_score)
```

**Native hybrid implementations:**

* :class:`InMemoryMemory` now ships a real BM25 ranker (replaces
  the prior substring-match-then-recency behaviour). Episodes
  whose ``input`` / ``output`` lexically match the query rank
  ahead of unrelated recent episodes — a real recall-quality
  upgrade for the default backend.
* :class:`VectorMemory` does the full BM25 + cosine + Reciprocal
  Rank Fusion (RRF) hybrid that the framework's vectorstore
  module already used for RAG, now extended to agent memory.

**Other backends (Chroma, Postgres, Redis, Sqlite, AutoExtract,
Lazy)** ship a thin shim via the new
:func:`loomflow.memory.default_recall_scored` helper that wraps
their existing recall results with neutral scores. The protocol
stays coherent; native hybrid implementations for those backends
can land later without breaking callers.

**Why this matters competitively:** before this change, Loom's
recall was cosine + token-overlap fallback only — weaker than
Zep (BM25 + vector + graph BFS + reranker) and CrewAI (composite
+ deep mode). After this change, Loom matches the hybrid-recall
baseline of the field for in-process memory, with the protocol
shape ready for a reranker / MMR / cross-encoder layer when
someone needs one. The full bi-temporal + auto-extract +
multi-tenant + hybrid-recall combination doesn't exist anywhere
else open-source.

### Changed — Skills `tools.py` now imports lazily + `build_tools(ctx)` factory

Two related improvements to how Loom skills load their Python
tools — both fixing real friction and adding a capability that
beats deepagents' "no tools.py at all" punt.

**Lazy `tools.py` import (breaking, but fixes a footgun).**
Previously, ``Skill("path/")`` imported the skill's ``tools.py``
*at construction time*. If that file did module-level event-loop
work — e.g., ``asyncio.run(setup_vectorstore())`` — and the
caller was already inside a Jupyter event loop, the import
crashed with ``RuntimeError: asyncio.run() cannot be called from
a running event loop``.

Now the import is deferred to first-use:

* ``Skill(...)`` only *detects* ``tools.py``; doesn't import it.
* ``Skill.materialize_tools(ctx)`` does the import on first call
  and caches the result. Subsequent calls reuse the cache.
* The framework's built-in ``load_skill`` tool calls
  ``materialize_tools`` from inside the running agent loop, where
  doing event-loop work is fine.

**Behaviour change:** import errors in ``tools.py`` now surface
when the model first calls ``load_skill(name)``, not at
``Skill(...)`` construction. Most skill code paths are unaffected;
the Mode C subprocess-tool path stays eager. Migration: if your
tests asserted "construction raises on bad ``tools.py``", call
``skill.materialize_tools()`` explicitly to trigger the import.

**`build_tools(ctx)` factory protocol (new feature).** Skills
can now ship tools that close over caller-supplied state without
globals or module-level setup:

```python
# skills/pdf-retrieval/tools.py
from loomflow import tool

def build_tools(ctx):
    vectorstore = ctx.metadata["vectorstore"]
    @tool
    async def retreiver(query: str) -> list:
        return await vectorstore.search_hybrid(query=query)
    return [retreiver]
```

```python
# In your script:
agent = Agent(..., skills=[Skill("skills/")])
result = await agent.run(
    "...",
    metadata={"vectorstore": vectorstore},
)
# load_skill('pdf-retrieval') passes the live RunContext to
# build_tools(ctx); the resulting `retreiver` is registered with
# the agent's tool host and visible on the next turn.
```

When ``tools.py`` *doesn't* export ``build_tools``, the framework
falls back to discovering module-level ``@tool``-decorated
globals (the prior behaviour). Back-compatible.

**Bonus: clearer error on the asyncio gotcha.** When a skill's
``tools.py`` does ``asyncio.run(...)`` at module level and the
import does fire inside a running loop, the resulting
``SkillError`` now includes a hint pointing at the
``build_tools(ctx)`` pattern instead of just the raw asyncio
traceback.

### Fixed — Workflow router classifier can now be `async def`

The classifier passed to ``add_router`` (both ``add_router(node,
fn=...)`` and ``add_router(START, fn=...)``) is now awaited when
it's an async function. Previously the framework called it
synchronously, so an ``async def`` classifier returned a coroutine
object that ``str()`` rendered as ``<coroutine object …>`` —
which never matched any route key, causing:

> ``RuntimeError: entry router on '...' produced key
> <coroutine object ... at 0x...> with no matching route and no
> default``

Common case this hits: a classifier that calls a model to decide
the branch. New ``_eval_classifier`` helper detects coroutine
functions via ``inspect.iscoroutinefunction`` and awaits them;
also handles sync wrappers around async inner calls
(``lambda v: some_async_fn(v)``) by awaiting the returned
coroutine.

### Added — `add_router(START, ...)` — branch at the entry of the graph

You can now classify the workflow's input and route directly to
one of N first nodes, without an artificial passthrough "entry"
step. Mirrors LangGraph's ``add_conditional_edges(START, ...)``:

```python
from loomflow import Workflow, START, END

wf = Workflow()
wf.add_node("step_1", step_1)
wf.add_node("step_3", step_3)
wf.add_router(
    START,
    fn=lambda q: "step_1" if "work" in q else "step_3",
    routes={"step_1": "step_1", "step_3": "step_3"},
    default=END,                         # optional fallback
)
wf.add_edge("step_1", END)
wf.add_edge("step_3", END)
```

Validation at build time: route targets must be registered nodes
or ``END``, so typos raise a clear error before the run starts.
``set_start`` and ``add_router(START, ...)`` are mutually
exclusive — calling one resets the other. The mermaid / DOT
diagrams show ``START -->|key| node`` directly so the visual
matches what you wrote.

Ships alongside fix to ``WorkflowResult`` reconstruction so the
zero-step ``default=END`` path returns the original input as
``result.output`` (it was returning ``None`` before).

### Added — `Workflow(memory=...)` shared agent memory across the graph

Workflows can now own a single :class:`~loomflow.Memory` and
propagate it to every nested :class:`~loomflow.Agent` step that
didn't specify its own — so episodes / facts written by one
agent are recall-able by the next without per-agent wiring:

```python
from loomflow import Workflow, Agent, InMemoryMemory

mem = InMemoryMemory()
agent_a = Agent(model="gpt-4.1-mini", instructions="...")
agent_b = Agent(model="gpt-4.1-mini", instructions="...")

wf = Workflow.chain([agent_a, agent_b], memory=mem)
await wf.run("hi", user_id="alice", session_id="conv-1")
# Both agents wrote to / read from `mem`.
```

Resolution order is **explicit always wins**:

1. ``Agent(memory=my_mem)`` keeps using ``my_mem`` even inside
   a workflow with ``memory=``.
2. Otherwise ``Workflow(memory=mem)`` is used as the fallback.
3. Otherwise the agent's per-instance default (in-memory).

Implemented via a contextvar in :mod:`loomflow.core.context`
that the workflow installs at the start of ``run`` / ``stream``
and resets in ``finally``, so memory does not leak across
workflow runs. Available on the explicit ``Workflow(memory=...)``
constructor and on all sugar constructors (``chain``, ``route``,
``parallel``).

### Added — `add_edge(START, "node")` as alias for `set_start("node")`

The ``START`` sentinel was previously inert (just a name). It now
works as an edge source so graphs read symmetrically with the
``END`` sentinel:

```python
wf.add_edge(START, "first")     # alias for set_start("first")
wf.add_edge("first", "second")
wf.add_edge("second", END)
```

Matches the pattern users coming from LangGraph expect, and lets
the entry / exit show up in mermaid diagrams via the same edge
syntax. ``set_start`` continues to work — no breaking change.
``add_edge(START, END)`` and ``add_edge(END, ...)`` are rejected
with messages that point at the right method.

### Added — Workflow visualisation: `to_mermaid()` / `to_dot()` / Jupyter

* **`Workflow.to_mermaid() -> str`** — returns a Mermaid
  ``flowchart TD`` diagram of the graph. Pastes directly into
  GitHub Markdown (renders inline) or https://mermaid.live for
  PNG / SVG export. Solid arrows are unconditional edges,
  labelled solid arrows are router branches, dotted arrows are
  router *defaults*. ``START`` and ``END`` are stadium-shaped.
* **`Workflow.to_dot() -> str`** — same picture in Graphviz DOT
  for users who prefer the Graphviz toolchain (`dot -Tpng -o
  graph.png`). Optional — Mermaid is the recommended path since
  it needs no install.
* **`Workflow._repr_markdown_`** — Jupyter / VS Code / JupyterLab
  auto-render the diagram inline when you type ``wf`` into a cell.
  No imports, no extra calls.

Tests cover linear chains, routers (labelled + default branches),
empty workflows, DOT shape declarations, and the markdown wrapper.

### Changed — Boundary-input errors now name the fix, not just the failure

A pass over the most-hit user entry points: when the framework
rejects a wrong-shape argument, the error message now (1) names
the offending value, (2) lists the accepted forms, and (3) shows
a working example. The goal is "fail fast at the point of
mis-use, with the next step in the message" — replacing several
errors that previously surfaced deep inside the runtime as
generic Python exceptions (`'str' can't be used in 'await'
expression`, `list.append() takes no keyword arguments`, etc.).

* **`Workflow(audit_log=...)` accepts `str` / `Path`** — auto-
  wraps as :class:`~loomflow.security.FileAuditLog` so users can
  write `Workflow.chain(..., audit_log="run.log")` without
  importing the backend. Anything else (e.g. a bare `list`) is
  rejected at construction time with a `TypeError` listing the
  four valid forms (`InMemoryAuditLog`, `FileAuditLog`, path
  string/`Path`, `None`).
* **`Agent(tools=...)` rejection** — non-list / non-Tool / non-
  callable / non-`ToolHost` values now fail with a message that
  names every accepted form (`tools=None`, list, single tool,
  single callable, `ToolHost` instance).
* **`tools=[entry]` rejection** — non-callable list entries now
  fail with a `@tool`-decorated function example in the error
  text, so the user sees the fix inline.

### Changed — Workflow `@step` decorator: clearer error on sync functions

* **`@step` now raises at decoration time** when applied to a
  synchronous `def`. Previously, wrapping a sync function silently
  succeeded and the workflow only failed deep inside the runner
  with `'str' can't be used in 'await' expression` — a cryptic
  message that gave no hint that the user's function was the
  cause. The new `TypeError` names the offending function and
  spells out both fixes:
    1. Add `async` to the `def` (gets telemetry / audit / journaling).
    2. Drop `@step` and pass the plain function directly —
       `Workflow.chain` and `.route` already accept sync callables
       and dispatch them to a worker thread.
  Failure now surfaces at module import, not after a workflow
  has started running.

### Added — Multi-tenancy by default (M1)

* **`RunContext`** (frozen `dataclass(slots=True)`) — typed,
  immutable per-run scope with `user_id`, `session_id`, `run_id`,
  and `metadata`. First-class framework primitive, not strings in
  a `configurable` dict. `with_overrides(...)` for sub-agent
  inheritance.
* **`get_run_context()`** — read the live context inside any tool /
  hook / sub-agent. Backed by a `ContextVar` set in `Agent._loop`;
  `anyio` task groups propagate it across parallel tool dispatch
  and spawned sub-agents automatically. Returns the empty default
  outside an active run — never raises, so direct `@tool` calls in
  tests keep working.
* **`set_run_context(ctx)`** — async context manager for installing
  a context outside an active run (background workers that share
  tool implementations with the agent).
* **`Agent.run(user_id=, session_id=, metadata=, context=)`** —
  flat kwargs; LangGraph-style `config={"configurable": {...}}`
  nesting deliberately avoided. Same kwargs added to
  `Agent.stream` and `Agent.resume`.
* **`Episode.user_id` + `Fact.user_id`** — Pydantic fields, optional.
  Backends partition on these as a hard namespace boundary:
  episodes / facts stored under one `user_id` are never visible to
  a recall scoped to a different one. `None` is its own
  ("anonymous / single-tenant") bucket.
* **`Memory.recall(user_id=)`, `Memory.recall_facts(user_id=)`,
  `FactStore.query(user_id=)`, `FactStore.recall_text(user_id=)`** —
  partition filter wired through every implementation:
  `InMemoryMemory`, `VectorMemory`, `ChromaMemory`,
  `PostgresMemory`, `RedisMemory`, plus all four fact stores.
  Postgres / SQLite use `IS NOT DISTINCT FROM` for safe
  NULL-bucket comparisons; Chroma uses native `where` filters;
  Redis stores `user_id` as a Hash field and post-filters.
* **Schema migrations** — `episodes` and `facts` Postgres tables
  gain a `user_id TEXT` column with idempotent
  `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` for in-place
  upgrades; SQLite gets the same with a duplicate-column-tolerant
  `try`/`except`. New `(namespace, user_id, occurred_at DESC)`
  index on Postgres episodes; `(user_id, subject, predicate)` on
  the facts tables.
* **Namespace-scoped supersession** — fact-store supersession (the
  bi-temporal `valid_until = new.valid_from` write when a new
  fact replaces an old one) is now scoped by `user_id`: alice's
  new claim never invalidates bob's currently-valid claim on the
  same `(subject, predicate)`. Across all four fact-store
  backends.

### Added — Conversation continuity (M2)

* **`Memory.session_messages(session_id, *, user_id=, limit=)`** —
  new protocol method returning prior user/assistant turns from
  the named conversation, scoped to the `user_id` partition,
  oldest-first. Implemented across all five memory backends.
* **`_build_seed_messages` rehydration** — when `session_id` was
  reused, the agent loop loads the prior turns as real `Message`
  history (proper USER / ASSISTANT roles) before the current
  prompt. Cross-session episodic recall filters out the current
  session's episodes to avoid duplication. Reusing the same
  `session_id` across `agent.run()` calls now genuinely continues
  the conversation — no reducer protocol, no `add_messages` magic.

### Added — Footgun protection + multi-agent inheritance (M3)

* **`IsolationWarning`** (subclass of `UserWarning`) — fires when
  `Memory.recall(user_id=None)` runs against a store whose
  episodes / facts include a non-None `user_id`. The partition is
  still safe, but the developer probably forgot to pass
  `user_id=` somewhere; loud failure beats silent confusion. Goes
  through Python's `warnings` machinery — apps promote to error
  with `warnings.simplefilter("error", IsolationWarning)`.
* **Multi-agent context inheritance** — `SubagentInvocation` (used
  by `Supervisor`, `Debate`, `Swarm`, `Router`, `ActorCritic`,
  `Blackboard`) now reads `get_run_context()` automatically when
  no explicit `context=` is passed. The parent's `user_id` and
  `metadata` propagate to every sub-agent without each
  architecture having to plumb them by hand. Sub-agents get a
  fresh `session_id` so each worker has its own thread while
  inheriting the parent's namespace.

### Added — Structured outputs (M4)

* **`Agent.run(output_schema=, output_validation_retries=)`** —
  pass any Pydantic `BaseModel` and the framework augments the
  per-run system prompt with a `STRUCTURED OUTPUT REQUIRED`
  directive embedding the schema's JSON Schema, parses the final
  assistant text, and returns a validated typed instance on
  `RunResult.parsed`. Static `agent._instructions` is not
  mutated; the augmentation is per-run.
* **Retry-with-feedback** — on parse failure, the framework gives
  the model up to `output_validation_retries` (default 1) extra
  single-shot turns to fix the output, feeding the validation
  error back as a USER message. After the retry budget is
  exhausted, raises `OutputValidationError`.
* **`OutputValidationError`** — carries the raw text (`raw`), the
  schema being targeted (`schema`), and the underlying Pydantic
  `ValidationError` (`cause`, also linked via `__cause__`).
* **`RunResult.parsed: Any | None`** — typed, validated instance
  when `output_schema=` was supplied; `None` otherwise.
  `RunResult.output` keeps the raw (cleaned) JSON text for
  logging / audit.
* **Markdown-fence tolerance** — strips `` ```json `` / `` ``` ``
  fences before parsing, since real models occasionally wrap
  output despite being told not to.
* **`RunResult.value`** — smart accessor that returns `parsed`
  when a schema validated, else the raw `output` string. Removes
  the `result.output` vs `result.parsed` "did the schema even
  fire?" footgun: `result.value` is always "the answer" in the
  shape the caller expects. The original `parsed` / `output`
  fields stay untouched for code that reads them directly.
* **`Agent(output_schema=...)`** — agent-bound default schema.
  Pass it once on construction and every `agent.run()` /
  `agent.stream()` applies it; a per-call `output_schema=` still
  overrides for one-off shapes. Mirrors Pydantic AI's
  `output_type=` ergonomics.
* **Tagged-union output schemas** — `output_schema=A | B` (or
  `Union[A, B]`) lets an agent return one of multiple shapes per
  call. Validation tries each member in declaration order and
  accepts the first that fits, so callers can model
  "valid result vs structured error" without a discriminator
  field.

### Added — Production hardening (M10)

The "best-in-class" pass: closes seven holes a Google reviewer
called out (unbounded per-user state, Postgres empty-string-for-
NULL hack, silent auto-extract, silent ``ask`` bypass, missing
deprecation infrastructure, hard-coded API-key resolution, no
multi-tenant load proof). Every change is additive; default
behaviour is preserved unless a caller opts in.

* **Bounded per-user state (M10.1).** ``StandardBudget._by_user``
  and ``InMemoryMemory._blocks`` now use a new
  :class:`loomflow.core._eviction.BoundedDict` with LRU +
  idle-TTL eviction. Defaults: ``max_users=100_000``,
  ``user_idle_ttl_seconds=86_400`` (24h). Pass ``None`` to
  either constructor kwarg to disable bounding for single-tenant
  deployments. Eviction *drops* a user's bucket — callers needing
  durable spill-to-disk should pick :class:`SqliteMemory` /
  :class:`PostgresMemory` instead of relying on the in-process
  bound.
* **Postgres anonymous-bucket sentinel (M10.2).** The empty-
  string-for-NULL hack on ``memory_blocks.user_id`` is replaced
  with a reserved sentinel ``__jeeves_anon_user__``. Schema DDL
  includes an idempotent migration that rewrites legacy ``''``
  rows. Callers that try to use the sentinel as a real
  ``user_id`` get a ``ValueError`` — defense against impersonating
  the anonymous bucket.
* **Auto-extract observability (M10.3).** :class:`AutoExtractMemory`
  now emits ``jeeves.auto_extract.duration_ms`` (histogram) and
  ``jeeves.auto_extract.invocations`` (counter) per extraction,
  tagged with ``user_id`` and ``status``. A one-time-per-process
  ``INFO`` log notice fires when the wrapper is enabled by the
  default-on heuristic, so ops teams learn about it before the
  LLM bill arrives.
* **Permission "ask" approval handler (M10.4).**
  ``Agent(approval_handler=callable)`` resolves
  ``Decision.ask_(...)`` outcomes from the permissions layer.
  Without one, ``ask`` falls back to deny — closes a security
  hole where the fast-hooks default-allow was silently bypassing
  the approval gate.
* **Deprecation infrastructure (M10.5).** New
  :class:`LoomDeprecationWarning` subclass + ``warn_legacy_
  protocol(...)`` helper; every protocol-evolution
  ``except TypeError`` shim now warns once-per-process pointing
  at the v1.0 removal target so callers can migrate.
* **Secrets protocol wired into model resolution (M10.6).** New
  concrete :class:`EnvSecrets` (default) and
  :class:`DictSecrets` impls plus a ``lookup_sync(ref)`` method
  on the Secrets protocol. ``Agent(secrets=...)`` flows through
  to model adapters; ``OpenAIModel`` / ``AnthropicModel`` /
  ``LiteLLMModel`` resolve API keys via ``api_key=`` →
  ``secrets.lookup_sync`` → ``os.environ`` precedence.
  ``redact()`` masks common API-key shapes (OpenAI / Anthropic /
  AWS / GitHub) so audit logs don't leak credentials.
* **Multi-tenant load benchmark (M10.7).** New
  ``bench/multi_tenant.py`` simulates N concurrent users × M turns
  on one shared Agent and reports p50 / p99 latency, RSS growth,
  isolation violations, budget mismatches. Smoke-test variant in
  ``tests/test_multi_tenant_load.py`` runs as part of the regular
  suite.
* **Tests + docs.** 980 tests pass (up from 933 at the start of
  M10); mypy ``--strict`` clean across 112 source files; ruff
  clean. CHANGELOG entry, capability matrix updated.

### Added — Multi-tenant by default *everywhere* (M9)

Closes the remaining gaps so every stateful primitive partitions by
``user_id``. Memory was already done (M1–M8); M9 covers working
blocks, budget, audit log, permissions, hooks.

* **Working memory blocks** — ``Memory.working(user_id=)`` /
  ``update_block(name, content, user_id=)`` /
  ``append_block(name, content, user_id=)``. All six backends
  partition: in-memory dicts re-keyed to ``(user_id, name)`` tuples;
  SQLite + Postgres got migrations adding a ``user_id`` PK column
  (idempotent, with table-rebuild fallback for SQLite which can't
  ``ALTER`` a PK). Pinned-order is per-user — adding bob's first
  block doesn't bump alice's slots. The agent loop reads
  ``deps.memory.working(user_id=deps.context.user_id)``; legacy
  custom Memory impls without the kwarg fall back gracefully.
* **Per-user budget accounting** — ``StandardBudget`` now tracks
  tokens / cost per ``user_id``. New ``BudgetConfig`` fields
  ``per_user_max_tokens``, ``per_user_max_input_tokens``,
  ``per_user_max_output_tokens``, ``per_user_max_cost_usd``,
  ``per_user_max_wall_clock`` enforce per-user caps alongside (or
  instead of) the global ones. ``Budget.allows_step(user_id=)`` /
  ``consume(user_id=)`` are the new protocol shape.
  ``StandardBudget.usage_for(user_id)`` snapshots a single user's
  totals for ops dashboards.
* **Audit log: top-level ``user_id``** — ``AuditEntry.user_id`` is
  now a first-class field (was buried in payload). ``AuditLog.append``
  + ``AuditLog.query`` gain the kwarg. The HMAC signature covers
  ``user_id`` so a tampered entry that swaps user identity won't
  verify. Both ``InMemoryAuditLog`` and ``FileAuditLog`` updated.
* **Permissions: ``user_id`` kwarg** — ``Permissions.check(call,
  context=, user_id=)``. ``StandardPermissions`` accepts and ignores
  it; the new ``PerUserPermissions`` routes to per-user policies::

      perms = PerUserPermissions(
          policies={
              "admin_alice": StandardPermissions(mode=Mode.BYPASS),
              "paid_user_42": StandardPermissions(mode=Mode.ACCEPT_EDITS),
          },
          default=StandardPermissions(
              mode=Mode.DEFAULT, denied_tools=["bash"]
          ),
      )
      Agent(..., permissions=perms)

* **Hooks: ``user_id`` kwarg** — ``HookHost.pre_tool`` /
  ``post_tool`` accept ``user_id`` so custom hook hosts can dispatch
  per-user. The bundled ``HookRegistry`` accepts and ignores the
  kwarg; individual hook callables continue to receive only
  ``(call,)`` / ``(call, result)`` for API stability.
* **Backwards-compatible everywhere** — every protocol change is a
  keyword-only add. The agent loop wraps every kwarg-bearing call in
  a ``try / except TypeError`` fallback to the legacy signature, so
  custom implementations users wrote pre-M9 keep working unchanged.
* **Public exports** — ``PerUserPermissions`` is exported from both
  ``loomflow.security`` and the top-level ``loomflow`` package.
* **Tests** — 14 new in ``tests/test_user_id_isolation_full.py``
  covering every primitive: working-block partition (in-memory +
  SQLite-persistent), pinned-order per-user, budget per-user
  totals + per-user caps + global+per-user combination, audit
  top-level user_id + filter + combined filter, permissions
  routing + default fallback, full end-to-end with one Agent
  serving alice and bob through Memory + Budget + AuditLog all at
  once.

### Added — Auto fact extraction (M8)

* **`AutoExtractMemory`** — a :class:`Memory` wrapper that runs the
  bundled :class:`Consolidator` on every persisted episode,
  extracting structured ``(subject, predicate, object)`` claims
  into the inner backend's fact store. Implements the full
  :class:`Memory` protocol; forwards every method through to the
  inner backend; only ``remember`` adds the extraction pass.
* **`Agent(auto_extract=...)`** — new kwarg, default-picked by
  model class. ON for in-tree network adapters (``OpenAIModel`` /
  ``AnthropicModel`` / ``LiteLLMModel``); OFF for in-process fakes
  (``ScriptedModel`` / ``EchoModel``) and unrecognised custom
  Models. Pass ``auto_extract=True``/``False`` to override.
* **Internal split: `_memory` vs `_wrapped_memory`** —
  ``agent.memory`` (the public accessor) keeps returning the
  user-supplied / resolver-built backend so introspection and
  ``agent.memory.profile(...)`` style code work transparently.
  ``_wrapped_memory`` is the loop-facing view that runs through
  the auto-extract layer. Same dual-attribute pattern as
  ``_model`` / ``_wrapped_model`` for the retry layer.
* **Best-effort by design** — extraction failures (model errors,
  malformed JSON, rate limits) never break the run. The episode
  write succeeds first; extraction runs after and either appends
  facts or logs and moves on. The agent's primary contract
  (return a result, persist the episode) is preserved unchanged.
* **End-to-end UX** — a single ``agent.run("I prefer dark mode",
  user_id="alice")`` against a real model now leaves a
  ``Fact(user_id="alice", subject="alice", predicate="prefers",
  object="dark_mode")`` in the store, partition-respecting, ready
  for future ``recall_facts`` queries to surface.

### Added — Memory inspection + GDPR helpers (M7)

* **`Memory.profile(user_id=)`** — returns a `MemoryProfile`
  carrying episode count, fact count, last-seen timestamp, the 10
  most-recent sessions touched, and a sample of the most-recently-
  recorded facts. Per-user, partition-respecting; suitable for
  rendering "what does the bot know about me?" views to end users
  or ops dashboards.
* **`Memory.forget(*, user_id=, session_id=, before=)`** —
  right-to-erasure. With ``user_id`` only, erases all episodes +
  facts for that user. With ``session_id``, narrows to that
  conversation. With ``before``, narrows to a retention window.
  Filters AND together. Returns the count of records deleted.
  ``user_id=None`` erases the anonymous bucket only — same hard
  partition rule as `recall`. Erasing every user is deliberately
  per-user-explicit so it can't happen by accident.
* **`Memory.export(user_id=)`** — full data dump for portability /
  DSAR responses. Returns a `MemoryExport` with every episode and
  fact for the user; serialise with `.model_dump_json()` for
  download.
* **`MemoryProfile`, `MemoryExport`** — new Pydantic types in
  `core/types.py`, exported from both `loomflow.core` and the
  top-level `loomflow` package.
* **Cross-backend implementations** — all six backends
  (`InMemoryMemory`, `SqliteMemory`, `VectorMemory`, `ChromaMemory`,
  `PostgresMemory`, `RedisMemory`) honour the new methods.
  Postgres uses native `IS NOT DISTINCT FROM`-aware DELETEs;
  Chroma uses native `where` filters; SQLite uses `DELETE` against
  the same `.db` file the FactStore lives in; in-memory backends
  filter dicts directly. `LazyMemory` forwards through to the
  inner backend on first use, same as the other protocol methods.
* **Bug fix in `Consolidator._build_fact`** — extracted facts now
  inherit the source episode's ``user_id``. Prior to this, every
  consolidator-extracted fact landed in the anonymous bucket
  regardless of which user the episode belonged to, breaking
  multi-tenant fact recall.
* **Example** — `examples/05_memory_showcase.py` walks every
  backend (Postgres + Redis skip gracefully without DSNs),
  exercises the resolver in all three tiers (string / dict /
  instance), demonstrates profile / forget / export across
  backends, and runs the `Consolidator` to extract structured
  facts from raw episodes. Single runnable file.

### Added — Memory string resolver + SqliteMemory (M6)

* **`memory=` URL/dict/instance resolver** — `Agent(...)` accepts:
  * `None` → default `InMemoryMemory()`
  * `"inmemory"` / `"sqlite:./bot.db"` / `"sqlite"` /
    `"chroma:./vec"` / `"chroma"` / `"postgres://..."` /
    `"redis://..."` (URL scheme picks the backend)
  * `{"backend": ..., "path": ..., "namespace": ...,
    "embedder": ..., "with_facts": ...}` (config dict)
  * any already-constructed `Memory` instance (today's API, unchanged)
  Mirrors the design of the existing `model=` resolver.
* **`resolve_memory(spec)`** — public helper for the same resolution
  logic. Used internally by `Agent.__init__`; exposed so external
  config systems (TOML, YAML, env-driven configs) can drive memory
  picks.
* **`SqliteMemory`** — new backend at
  `loomflow.memory.sqlite.SqliteMemory`. Episodes, working
  blocks, session messages, and the bi-temporal fact store all in
  one sqlite file. Single-file persistence, no server, idempotent
  schema migrations (`CREATE TABLE IF NOT EXISTS`,
  `ALTER TABLE ADD COLUMN`-with-duplicate-tolerant exception).
  Honours the M1 `user_id` partition contract; emits
  `IsolationWarning` on mixed-bucket recall, same as
  `InMemoryMemory`. Use `SqliteMemory(":memory:")` for an
  ephemeral in-process database.
* **`LazyMemory`** — wraps async-construct backends (Postgres /
  Redis) so `Agent(...)` stays synchronous. Connection opens on
  first protocol method call; concurrent first-uses serialise
  through an `anyio.Lock`; backend exceptions get normalised to
  `MemoryStoreError` with the original on `__cause__`. The proxy
  forwards every Memory protocol method (`working`,
  `update_block`, `append_block`, `remember`, `recall`,
  `recall_facts`, `session_messages`, `consolidate`) and exposes
  `.facts` once resolved.
* **Auto-picked embedder** — string and dict specs pick
  `OpenAIEmbedder("text-embedding-3-small")` when
  `OPENAI_API_KEY` is set, `HashEmbedder()` otherwise. Override
  via `embedder=` in the dict form, taking either an `Embedder`
  instance or one of `"hash"`, `"openai"`, `"openai-large"`,
  `"voyage"`, `"cohere"`.
* **Auto-attached fact store on resolver path** —
  `with_facts=True` is the default for string and dict specs;
  semantic-recall layer is on out of the box. Pass
  `with_facts=False` in the dict form to skip it. Explicit
  `Memory(...)` instances keep their existing per-backend
  defaults so today's call sites are unchanged.
* **Public exports** — `SqliteMemory`, `LazyMemory`,
  `resolve_memory` exported from both `loomflow.memory` and
  the top-level `loomflow` package.

### Added — Resilient model calls (M5)

* **Error taxonomy** — `ModelError` base + `TransientModelError`
  (retryable; carries `retry_after`) + `RateLimitError` (subclass
  of transient) + `PermanentModelError` + `AuthenticationError` +
  `InvalidRequestError` + `ContentFilterError`. All inherit from
  `LoomError`; existing `except LoomError` catches
  keep working. Each carries a `cause` slot and chains through
  `__cause__` so debug code can still inspect the raw SDK error.
* **`RetryPolicy`** (frozen dataclass) — `max_attempts`,
  `initial_delay_s`, `max_delay_s`, `multiplier`, `jitter`. Plus
  `RetryPolicy.disabled()` and `RetryPolicy.aggressive()` factories.
  Sensible default: 3 attempts, 1 → 2 → 4 s with ±10% jitter,
  capped at 30 s.
* **`compute_backoff(policy, attempt, retry_after=)`** — exponential
  growth, capped at `max_delay_s`, jittered. Provider-supplied
  `Retry-After` is a **floor**: can exceed the cap because the
  provider is more authoritative than our heuristic.
* **`classify_model_error(exc)`** — maps OpenAI / Anthropic /
  httpx exceptions to the taxonomy via lazy imports (no hard
  dependency on any SDK). Returns `None` for unrecognised
  exceptions — the framework refuses to silently retry errors it
  doesn't understand.
* **`RetryingModel`** — wraps any `Model`; auto-applied to in-tree
  network adapters (`OpenAIModel`, `AnthropicModel`,
  `LiteLLMModel`) by default. Custom Models are not auto-wrapped
  (we can't reason about their error types); pass
  `retry_policy=RetryPolicy()` to `Agent(...)` to opt in.
  Streaming retries fire only **before** the first chunk — once
  tokens are flowing, errors propagate.
* **`Agent(retry_policy=RetryPolicy.disabled())`** — opt out of
  retries when handling errors at a higher layer.

### Added — Documentation + migration

* **Sphinx docs site** at <https://loomflow.readthedocs.io>
  (`docs/conf.py`, Furo theme, `sphinx-autoapi` for the full API
  reference, `myst-parser` so existing `.md` content mounts
  cleanly). Build locally with `pip install -e ".[docs]"` and
  `sphinx-build -b html docs docs/_build/html`. ReadTheDocs
  integration via `.readthedocs.yaml`.
* **`docs/migrations/from-langgraph.md`** — concrete side-by-side
  translations: hello world, tools, multi-tenant memory (the
  `user_id`-as-convention vs `user_id`-as-primitive contrast),
  session continuity, structured output, streaming, multi-agent.
  Plus a "things Loom does NOT have" section.
* **`docs/migrations/from-openai-sdk.md`** — translation guide for
  hand-rolled-loop users: tool definitions, multi-turn state,
  structured output, retries, streaming, parallel tool calls.
* **`pyproject.toml` `docs` extras** — `sphinx`, `furo`,
  `sphinx-autoapi`, `myst-parser`, `linkify-it-py`.
* **Live integration tests** (`tests/test_live_openai.py`) — 9
  tests, ~16 s wall clock, marked `live` (deselected by default).
  Run with `pytest -m live` once `OPENAI_API_KEY` is set. Covers
  the differentiating contracts end-to-end against `gpt-4.1-mini`:
  basic round-trip, tool dispatch, `user_id` partition, `session_id`
  continuity, tool reads `user_id` via `get_run_context()`,
  structured output, structured output retry-on-failure, real
  auth-error → `AuthenticationError` classification, streaming.
* **CHANGELOG.md** — version-by-version release notes (this file).

### Added — Examples

* `examples/01_rag_pdf.py` — single-agent RAG over a folder of
  PDFs. Loader → `RecursiveChunker` → `ChromaVectorStore` →
  `@tool` retriever → `Agent`.
* `examples/02_specialist_debate.py` — five domain specialists
  (IT / physics / medicine / finance / law), each with their own
  Chroma collection, composed via `Team.debate(...)` with a
  synthesising judge.
* `examples/03_multi_user_sessions.py` — live demo of M1+M2 on one
  shared `Agent` + `InMemoryMemory`. Two users, distinct sessions,
  no cross-contamination, tool reads `user_id` via
  `get_run_context()`.
* `examples/04_structured_outputs.py` — extracts a `MeetingSummary`
  (with nested `ActionItem` lists, ISO dates, sentiment enum)
  from a raw transcript.

### Changed — Public API surface

* **`Agent.resume` signature aligned with `Agent.run`** — gained
  `context=`, `output_schema=`, `output_validation_retries=` kwargs.
  The three call methods (`run`, `stream`, `resume`) now have the
  same kwarg surface in the same order.
* **`OutputValidationError.cause` typed as `BaseException | None`**
  (was `Exception | None`) to match `ModelError.cause`.
* **README intro rewritten** — quickstart now demonstrates `user_id`
  partitioning, `session_id` continuity, and structured outputs in
  a single ~25-line example. The "Why pick this over LangGraph"
  framing is preserved but the differentiating bullets reference
  the actual M1–M5 work.
* **README "API stability" section** — four-tier table (Stable /
  Stable backends / Experimental / Internal) so adopters know what
  they can pin against in production.
* **`Dependencies.context: RunContext`** — new field on the
  per-run dependency bundle architectures receive. Existing
  architectures read `deps.context.user_id` to scope memory recall.

### Performance

* **Fast path by default** — every layer (audit, telemetry,
  permissions, hooks, runtime, budget) is detected as no-op or
  production-wired at construction time. The hot path skips the
  integration when the layer is no-op, so a barebones `Agent`
  runs at LangChain-class latency (parity ±2 % on tool-using
  scenarios; see `bench/jeeves_vs_langchain.py`). The moment any
  of those layers is wired up, the integration becomes active —
  no flag, no constructor split.
* **Non-streaming `Model.complete()`** — every model adapter now
  has a single-shot `complete(...)` method alongside `stream(...)`.
  `agent.run` (no consumer reading from `stream()`) prefers
  `complete()` and skips per-chunk yield + Event construction.
  About 100–200 ms saved per turn on token-heavy responses.

### Quality

* **866 offline tests pass** in ~6 s (5 env-gated integrations
  skip without `JEEVES_TEST_PG_DSN` / `JEEVES_TEST_REDIS_URL`).
* **9 live tests pass** against real OpenAI in ~16 s.
* **mypy `--strict`** clean across **105 production source files**.
* **ruff** clean across `loomflow`, `tests`, `examples`,
  including `flake8-async` lints.

### Compatibility

* All new fields on `Episode`, `Fact`, `RunResult`, and
  `Dependencies` are optional with safe defaults. Existing
  pickled / JSON-serialised records load unchanged.
* All new kwargs on `Agent.run` / `stream` / `resume` are
  keyword-only with `None` / sensible defaults. Existing call
  sites keep working unchanged.
* All new memory-protocol methods (`session_messages`) ship with
  default implementations on every shipped backend; custom
  `Memory` implementations gain a graceful `[]` fallback in
  `_build_seed_messages` so old backends keep working too.

---

## [0.3.0] — unreleased

### Added — Architectures

* **`MultiAgentDebate`** — N debater Agents argue across rounds with
  optional judge synthesis. Round 0 is independent (parallel via
  anyio task group); rounds 1..K each debater sees the full prior
  transcript and defends or updates its position. Naive convergence
  check (whitespace-normalized exact match) terminates early when
  all debaters agree; pass `convergence_check=False` to disable.
  When `judge=None`, falls back to majority vote on the final
  round (modal answer wins, original casing preserved). Each
  debater + judge invocation uses deterministic session ids
  (`{parent}__debater_<i>_round_<r>` / `{parent}__judge`) for
  replay correctness. Min 2 debaters; min 1 round. Useful for
  high-stakes contested questions; reserve for cases where a wrong
  answer is expensive (3-5× cost over single-agent).
* **`TreeOfThoughts`** + **`ThoughtNode`** — branching exploration
  with per-node evaluation (Yao et al. 2023). BFS beam search:
  each level generates `branch_factor` candidates per frontier
  node, evaluator scores each, top `beam_width` survive to the
  next level. Best leaf wins. Early-exit on
  `score >= solved_threshold` (default 1.0). Per-call uses
  `text_only_model_call` so every propose / evaluate is journaled.
  Architecture events surface tree state at each step (`tot.proposed`,
  `tot.evaluated`, `tot.pruned`, `tot.solved`, `tot.completed`).
  Full search tree is stashed on `session.metadata["tot_nodes"]`
  for post-hoc rendering. Resolver string `"tree-of-thoughts"`.
* **`ActorCritic`** — generator + adversarial critic. Both the
  actor and critic are required, separate `Agent` instances —
  same-model self-iteration is what `SelfRefine` is for; ActorCritic
  earns its complexity only when there's actual asymmetry (different
  models, different prompts, different blind spots). Round 0 is
  actor; each round is critic → approve check → actor refine. Critic
  output parsed as JSON (with markdown-fence stripping) into
  `CriticOutput(issues, score, summary)`; regex-only fallback when
  JSON parsing fails. Each actor / critic invocation uses a
  deterministic session id (`{parent}__actor_<round>` /
  `{parent}__critic_<round>`) for replay correctness. Constructor:
  `ActorCritic(actor=..., critic=..., max_rounds=3,
  approval_threshold=0.9)`. Composes inside Supervisor (per-worker
  quality control) and inside Reflexion (cross-session learning of
  effective critique patterns).
* **`Supervisor`** — second multi-agent architecture; the
  hierarchical pattern. Workers (dict of `Agent` instances) +
  a base architecture (default `ReAct`). The supervisor's
  ToolHost is wrapped to inject one extra tool —
  `delegate(worker, instructions)` — that routes calls to the
  named worker `Agent` and returns its output as the tool result.
  Multiple `delegate` calls in a single supervisor turn run in
  parallel for free (ReAct's tool dispatch is already a
  task-group). Custom `delegate_tool_name=` to avoid clashes.
  Worker session ids are uniquely generated per delegation, so
  the same worker can be invoked multiple times in one turn
  without journal collisions. Composition: workers can be any
  architecture themselves (DeepAgent for research, Reflexion for
  cross-session learning). The agent's own `instructions` are
  preserved and the supervisor template is appended.
* **`Agent.instructions`** public property — symmetric with
  `model`/`memory`/`runtime`/`architecture`/etc. Surfaced so
  multi-agent architectures (Supervisor, future Actor-Critic) can
  read each worker's role description when composing supervising
  prompts.
* **`Router`** + **`RouterRoute`** — first multi-agent architecture.
  Classify input → dispatch to ONE specialist `Agent`. Each route is
  a fully-constructed `Agent` (its own model / memory / tools /
  architecture). Specialist runs with a deterministic session_id
  (`{parent}__route_{route_name}`) so replay flows through both the
  parent's classifier journal and the specialist's own journal.
  Optional `fallback_route` + `require_confidence_above` for graceful
  handling of ambiguous inputs and unknown routes from the
  classifier. `declared_workers()` exposes routes by name for
  introspection. NOT registered as a resolver string — Router needs
  config; pass an instance:
  `architecture=Router(routes=[RouterRoute(name="billing",
  agent=billing_agent), ...], fallback_route="general")`.
* **`Reflexion`** — verbal reinforcement learning via memory
  (Shinn et al. 2023). Wraps any base architecture (default
  `ReAct`); each attempt, an evaluator scores the output (0-1) and
  if below `threshold` (default 0.8) a reflector produces a
  one-sentence lesson. Lessons are appended via
  `memory.append_block(lessons_block_name, ...)` so the base
  architecture's own `memory.working()` recall picks them up on
  the next attempt — zero plumbing on the base side. With a
  persistent memory backend (Sqlite / Postgres / Redis), lessons
  carry across process restarts (cross-session learning).
  Constructor: `architecture=Reflexion(base=ReAct(),
  threshold=0.8, max_attempts=3, lessons_block_name="...")` or
  `architecture="reflexion"`.
* **`SelfRefine`** — iterative refinement via critique
  (Madaan et al. 2023). Wraps any `base` architecture (default
  `ReAct`); each round, the same model plays critic and refiner.
  Stops on `stop_phrase` (default `"no issues"`) or after
  `max_rounds`. Composable: `architecture=SelfRefine(base=ReAct(...),
  max_rounds=3)` or `architecture="self-refine"`.
* **`EventKind.ARCHITECTURE_EVENT`** + `Event.architecture_event(
  session_id, name, **data)` factory — generic progress event for
  architecture-specific milestones. Each architecture uses a
  namespaced name (`"self_refine.critique"`,
  `"self_refine.refined"`, `"self_refine.converged"`,
  `"self_refine.max_rounds_reached"`) so consumers can pattern-match
  without expanding `EventKind` per architecture.
* **`loomflow.architecture.helpers`** — shared utilities
  architectures reuse: `text_only_model_call(deps, step_name,
  messages) -> (text, usage)` (one-shot text-only model call,
  journaled for replay) and `add_usage(a, b)` (sum two `Usage`
  records).
* **12 new SelfRefine tests** covering protocol satisfaction,
  stop-phrase early exit, full critique → refine cycles,
  `max_rounds` enforcement, budget gating, progress events, and
  `architecture="self-refine"` resolver string.
* **19 new Reflexion tests** covering protocol, constructor
  validation, score parsing (`"score: X"` patterns +
  fallbacks + clamping), threshold-met early exit, full
  evaluate → reflect → retry cycles, `max_attempts` enforcement,
  lesson persistence into the memory block, lesson visibility on
  the next attempt's seed_context, end-to-end via `ReAct` base,
  and resolver-string construction.
* **21 new Router tests** covering protocol, constructor validation
  (empty / duplicate / invalid fallback / confidence range),
  classification regex (`route:` + `confidence:` + `=`-separator +
  defaults + clamping), successful dispatch, fallback paths
  (low confidence, unknown route), specialist interruption
  propagation, deterministic specialist session_id, architecture
  events surfacing through `Agent.stream`.
* **13 new Supervisor tests** covering protocol, constructor
  validation, single delegation, parallel delegations (two
  delegate calls in one turn), unknown-worker error handling,
  instructions composition (user prompt + template + worker
  descriptions), unique worker session ids per delegation, custom
  delegate tool name, and the helper `_make_delegate_tool`
  building a valid `Tool`.
* **19 new ActorCritic tests** covering protocol, constructor
  validation, critique-parsing (pure JSON / markdown-fenced JSON /
  regex fallback / empty-string default), single-round approval
  (no refine call when critic approves on round 1), full
  refine-then-approve cycles, max_rounds enforcement, full event
  sequence emission, deterministic actor/critic session ids per
  round, and interruption propagation from sub-agents.
* **16 new TreeOfThoughts tests** covering protocol, constructor
  validation (branch_factor / max_depth / beam_width /
  solved_threshold ranges), single-level beam pruning, multi-level
  expansion with deterministic top-by-score selection, early
  termination on solved_threshold, max_depth enforcement, helper
  `_chain_to_root`, full event sequence emission, and beam pruning
  to top-N per level.
* **20 new MultiAgentDebate tests** covering protocol, constructor
  validation (≥2 debaters, ≥1 rounds), helpers (`_normalize`,
  `_converged`, `_majority_vote` including casing preservation),
  parallel round 0, multi-round with history visibility, convergence
  early-exit, judge synthesis path, majority-vote fallback,
  deterministic debater + judge session ids, and full event
  sequence emission.
* **7 new examples** — `examples/09_self_refine.py`,
  `10_reflexion.py`, `11_router.py`, `12_supervisor.py`,
  `13_actor_critic.py`, `14_tree_of_thoughts.py`, `15_debate.py`.
  Each runs deterministically with `ScriptedModel` (no API key) and
  prints a streaming event view plus the final answer.
* **`parse_score(text) -> float`** promoted to
  `loomflow.architecture.helpers` (was private in `reflexion.py`).
  Used by Reflexion, Tree of Thoughts, and any future architecture
  with an evaluator step.
* **32 new ReWOO tests** covering protocol, resolver string,
  constructor validation, placeholder helpers (`_extract_placeholders` /
  `_substitute_placeholders` recursion + dedupe + non-string
  passthrough + unresolved-placeholder leave-as-is), topological
  helpers (`_topological_levels` linear chain / collapsed
  independent-steps level / cycle detection / unknown-dep
  treatment), plan parser (clean JSON / markdown fences /
  malformed-step skipping / auto-id assignment), full
  end-to-end loop with real tools, parallel level execution,
  step-error path that doesn't crash the architecture,
  `max_steps` cap, cyclic plan handling, full event sequence,
  and Pydantic round-trip.
* Total tests: **560** (was 341 in v0.2.0; +219 across the v0.3
  architecture work — 15 foundation + 12 SelfRefine + 19 Reflexion +
  21 Router + 13 Supervisor + 19 ActorCritic + 16 TreeOfThoughts +
  20 MultiAgentDebate + 17 Swarm + 18 BlackboardArchitecture +
  17 PlanAndExecute + 32 ReWOO).

### Added — Architecture protocol foundation

* **`loomflow.architecture`** package — pluggable agent-loop
  strategies. The `Architecture` protocol lets users swap iteration
  patterns (ReAct, Plan-and-Execute, Reflexion, Router, Supervisor,
  ...) without touching memory / runtime / tools / governance. See
  `Subagent.md` in the repo root for the design rationale and
  catalogue of architectures.
* **`Architecture` protocol** (`runtime_checkable`) — every
  architecture implements `name: str`, `async def run(session, deps,
  prompt) -> AsyncIterator[Event]`, and `declared_workers() ->
  dict[str, Agent]`. Architectures are async generators that yield
  `Event` values for milestones; setup / teardown stays in `Agent`.
* **`AgentSession`** — mutable per-run state (id, instructions,
  messages, turns, output, cumulative_usage, interrupted,
  interruption_reason, metadata). Architectures mutate this as they
  iterate; `Agent` reads the final state to build a `RunResult`.
* **`Dependencies`** — bundles every protocol implementation an
  architecture might need (model, memory, runtime, tools, budget,
  permissions, hooks, telemetry, audit_log, max_turns) into one
  struct so `run()` signatures stay short.
* **`ReAct`** — the canonical observe/think/act loop, lifted out of
  `Agent._loop` verbatim. Now the framework's default architecture.
  Constructor takes optional `max_turns` override (useful when
  composing inside other architectures, e.g. `Reflexion(base=ReAct(max_turns=10))`).
* **`Agent(architecture=...)`** kwarg — accepts an `Architecture`
  instance, a known string (`"react"`), or `None` (defaults to
  `ReAct()`). Public `agent.architecture` property exposes it.
* **`resolve_architecture(spec)`** — string / instance / None →
  concrete `Architecture`. Unknown strings raise `ConfigError` with
  the list of known names.
* **15 new tests** (`tests/test_architecture.py`) covering the
  Protocol surface, the resolver, Agent integration, and a custom
  architecture driving an end-to-end run.
* **`Subagent.md`** committed as the architecture reference manual
  for upcoming v0.4+ work (Reflexion, Self-Refine, Plan-and-Execute,
  Router, Supervisor, ...).

### Changed (non-breaking)

* `Agent._loop` is now ~100 lines (was ~330): setup wraps the
  runtime/telemetry context and audits the run boundary, then
  delegates iteration to `self._architecture.run(session, deps,
  prompt)`, then teardown persists the episode and builds the
  `RunResult`. Helpers (`_seed_context`, `_take_one_turn`,
  `_dispatch_tools`, `_run_single_tool`) moved into
  `loomflow/architecture/react.py`.
* The `jeeves.run` telemetry span carries an `architecture` attribute
  alongside `model` / `max_turns` / `session_id`. The audit
  `run_started` payload also includes the architecture name.
* All 341 v0.2.0 tests still pass without modification — the refactor
  is behaviour-preserving.

---

## [0.2.0] — 2026-05-06

### Changed (breaking)

* **`Agent(...)` requires `model=`**. The previous behaviour silently
  defaulted to `EchoModel`, which produced `"Echo: ..."` output that
  users misread as a real LLM response. Forgetting the kwarg now
  raises `ConfigError` with a suggestion list. Migration: pass
  `model="echo"` for tests / zero-key dev, or one of the real
  strings (`"claude-opus-4-7"`, `"gpt-4o"`, `"mistral-large"`, ...).
* **Resolver errors harmonised to `ConfigError`**. `_resolve_model`
  used to raise `ValueError` for unknown specs; now it's
  `ConfigError` with a message that lists every supported prefix and
  the explicit `litellm/` opt-in.

### Added

* **`LiteLLMModel`** — single adapter for ~100 providers via the
  `litellm` SDK (Cohere, Mistral, Bedrock, Vertex, Together, Ollama,
  Gemini, Groq, Replicate, Azure, …). Inherits from `OpenAIModel`
  since LiteLLM normalises every provider's chunks to OpenAI's
  shape — zero new chunk-aggregation code, just a different
  underlying client.
* **String resolver dispatches more prefixes** to `LiteLLMModel`:
  `mistral-`, `command-`, `bedrock/`, `vertex_ai/`,
  `together_ai/`, `ollama/`, `gemini/`, `groq/`, `replicate/`,
  `azure/`. Plus `litellm/<spec>` as an explicit opt-in that strips
  the prefix and forces the LiteLLM path even for specs the direct
  adapters would otherwise grab.
* **`VoyageEmbedder`** — embeddings via Voyage AI's `voyageai` SDK.
  Models: `voyage-3` / `voyage-3-large` / `voyage-code-3` (1024
  dim), `voyage-3-lite` (512 dim). Configurable `input_type`
  (``"document"`` / ``"query"``).
* **`CohereEmbedder`** — embeddings via Cohere's `cohere` SDK.
  Models: `embed-english-v3.0` / `embed-multilingual-v3.0` (1024),
  `embed-english-light-v3.0` / `embed-multilingual-light-v3.0`
  (384). Required `input_type` (``"search_document"`` /
  ``"search_query"``) plus `embedding_types=["float"]` baked in.
* **`Agent.__repr__()`** — concise dev-time inspection:
  ``Agent(model='claude-opus-4-7', memory=InMemoryMemory,
  runtime=InProcRuntime, tools=InProcessToolHost, max_turns=50)``.
* **`RunResult.total_tokens`** (`tokens_in + tokens_out`) and
  **`RunResult.duration`** (`finished_at - started_at`) convenience
  properties.
* **`Agent.consolidate()` returns the count of new facts** extracted.
  ``0`` when no consolidator is configured or the memory backend
  doesn't expose a `.facts` store. Useful for batch consolidation
  loops that want to know whether anything changed.
* **`tools=` accepts a single callable or `Tool`**. Previously you
  had to wrap one tool in a list (`tools=[my_fn]`); now
  `tools=my_fn` and `tools=Tool(...)` both work. List form is
  unchanged.
* **30 new tests** for embedders + polish + tool ergonomics,
  bringing total tests to 279 from 244.
* New `voyage` and `cohere` extras in `pyproject.toml`
  (`pip install 'loomflow[voyage,cohere]'`).
* **`ConsolidationWorker`** — long-running anyio task that calls
  `memory.consolidate()` every N seconds. For long-lived agents
  where per-run `auto_consolidate=True` is wasteful. Surfaces new
  fact counts via `on_consolidated(count)` and consolidator failures
  via `on_error(exc)` so a transient LLM hiccup doesn't kill the
  worker. Doubles as an async-context-manager
  (`async with worker: ...` runs in the background, exiting cancels
  cleanly).
* **`agent.add_tool(fn)`** — register tools after construction.
  Friendly for plugin patterns. Works with the default
  `InProcessToolHost`; raises `ConfigError` with a clear message for
  custom hosts that don't support post-hoc registration.
* **`examples/07_litellm.py`** — runnable LiteLLM dispatch demo,
  picks a model based on which provider key is in the environment.
* **CI install line** — adds `litellm`, `voyage`, `cohere` extras so
  mypy resolves the SDK type hints in their lazy-import paths.
* **Plugin API**: `agent.remove_tool(name)` and
  `agent.tools_list()` round out post-construction tool management.
* **Public introspection** properties on `Agent`: `model`, `memory`,
  `runtime`, `tool_host`, `budget`, `permissions`. Use these instead
  of the `_model` / `_memory` / etc. private attributes.
* **`agent.recall(query, kind=, limit=)`** — convenience wrapper
  around `agent.memory.recall(...)`.
* **Migration guide** at `docs/migration_0.1_to_0.2.md` covering
  both breaking changes and the stale-install-shadowing pitfall.
* **`SubprocessSandbox`** — runs each tool call in a fresh child
  Python process via `multiprocessing` (spawn). Process isolation,
  hard timeout, memory boundary. Wraps any `InProcessToolHost`;
  rejects other host types with a clear error. Picklable
  module-level functions are required.
* **`Memory.recall_facts(query, *, limit, valid_at)` protocol
  method** — formalises the previously-duck-typed `.facts` access
  path. Every memory backend implements it: backends with a fact
  store forward to `self.facts.recall_text`; backends without one
  return `[]`. The agent loop calls `memory.recall_facts(...)`
  directly now.
* **Batch embedding in `InMemoryFactStore.append_many`** — coalesces
  the per-fact `embed()` calls into a single `embed_batch()`
  round-trip when an embedder is configured. The `Consolidator`
  uses `append_many` internally so multi-fact extraction from one
  episode hits the embedder API once instead of N times. Falls back
  to per-fact `append` for stores without `append_many`.
* **`Agent.from_config(toml_path)`** — load an `Agent` from a TOML
  file. Supports declarative `instructions`, `model`, `max_turns`,
  `auto_consolidate`, and a `[budget]` block. Concrete instances
  for `memory` / `runtime` / `tools` / model overrides can be passed
  as kwargs.
* **`Agent.from_dict(cfg)`** — same shape as `from_config` but skips
  the file read. Useful when config comes from env vars, Pydantic
  settings, YAML, an HTTP API, etc. `from_config` now delegates to
  `from_dict` for the parsing logic.
* **`@agent.with_tool` decorator** — register a tool inline:
  ```python
  @agent.with_tool
  async def search(q: str) -> str: ...
  ```
  Returns the function unchanged so it stays directly callable;
  registers it on the underlying `InProcessToolHost`.
* **`PostgresJournalStore` + `PostgresRuntime`** — Phase 5
  production durable runtime. Same `JournaledRuntime` architecture
  as `SqliteRuntime`, but the journal lives in two Postgres tables
  (`journal_steps`, `journal_streams`). Lazy `asyncpg` import.
  Idempotent `init_schema()`. **Note**: this isn't a DBOS-specific
  adapter — DBOS Python's workflow model requires
  `@DBOS.workflow()` / `@DBOS.communicator()` decoration at
  module-load time, which doesn't compose with our generic
  `runtime.step(name, fn, *args)` API. `PostgresJournalStore` gives
  the same durability guarantee with no decorator intrusion; users
  who want the full DBOS workflow surface can layer DBOS on top of
  their own tool functions.
* **`examples/08_from_config.py`** + companion `examples/agent.toml`
  — runnable demo of `from_config` / `from_dict` / `@agent.with_tool`.

---

## [0.1.0] — 2026-05-06

First public release.

### Added

* **Phase 1 — Protocols + types.** 18 Pydantic value objects, 14
  module-boundary `Protocol` definitions, exception hierarchy, ULID
  helpers.
* **Phase 2 — Agent loop.** `Agent` class with `run()` / `stream()` /
  `resume()`. Parallel tool dispatch via `anyio.create_task_group`.
  Streaming events through bounded `anyio.create_memory_object_stream`
  with backpressure + clean cancellation.
* **Phase 3 — MCP spine.** `MCPClient` (lazy `mcp` SDK), `MCPRegistry`
  (auto name-disambiguation across servers), `JeevesGateway`
  one-line wrapper.
* **Phase 4 — Memory + bi-temporal facts.** Five backends:
  `InMemoryMemory`, `VectorMemory`, `ChromaMemory`, `PostgresMemory`,
  `RedisMemory`. Two embedders: `HashEmbedder` (zero-deps,
  deterministic), `OpenAIEmbedder`. **Bi-temporal `FactStore` in
  every backend** with supersession, `valid_at` historical queries,
  embedder-driven cosine recall. LLM-driven `Consolidator` for fact
  extraction with `auto_consolidate=True` opt-in.
* **Phase 5 — Durable runtime.** `JournaledRuntime` + `SqliteRuntime`
  for crash-recovery replay across process restarts. Session-id
  tracking via `contextvars`.
* **Phase 6 — Security + governance + observability.**
  `StandardPermissions` (mode + allow/deny), `HookRegistry`
  (timeout-shielded), `StandardBudget` (token/cost/wall-clock with
  soft warnings), `OTelTelemetry` (spans + metrics for every
  milestone), `FilesystemSandbox` (path-arg validation, symlink
  resolution), `InMemoryAuditLog` + `FileAuditLog` (HMAC-signed),
  `FreshnessPolicy` + `LineagePolicy` validators.
* **Provider adapters.** `AnthropicModel` (`claude-opus-4-7`, etc.),
  `OpenAIModel` (`gpt-4o`, etc.). String-based resolver:
  `Agent(model="claude-opus-4-7")` dispatches by prefix.
* **Resume API.** `agent.resume(session_id, prompt)` + optional
  `session_id` kwarg on `run()` / `stream()`. Pairs with
  `SqliteRuntime` for cross-process replay.

### Documentation

* `README.md` — value prop, capability matrix, install matrix,
  30-second quickstart.
* `docs/quickstart.md` — 14 copy-pasteable examples.
* `docs/recipes.md` — 8 production patterns + 24-item production
  checklist.
* `docs/architecture.md` — module map, lifecycle walkthrough,
  extension-points table.
* `examples/` — 7 runnable scripts mirroring the recipes.

### Engineering

* **Async-only** — anyio everywhere; zero raw `asyncio.create_task`
  / `gather` calls.
* **mypy `--strict` clean** across 53 production source files.
* **243 tests passing** + 4 env-gated live-integration skips.
* **CI** on Python 3.11 + 3.12 (ruff + mypy + pytest + examples
  smoke).
* **Release** workflow via PyPI trusted publishing on `v*` tags.
