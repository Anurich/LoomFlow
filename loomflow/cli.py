"""``loom`` — the loomflow command line (G12).

Stdlib ``argparse`` only; no click/typer dependency. Wired up via
``[project.scripts]`` in ``pyproject.toml``::

    loom run "summarise this" --model gpt-6-luna
    loom serve my_service:agent --port 8000
    LOOM_SERVE_TOKEN=... loom serve my_service:agent --host 0.0.0.0
    loom eval cases.jsonl --agent my_service:agent --threshold exact_match=0.9
    loom eval cases.jsonl --agent my_service:agent --repeats 5
    loom eval cases.jsonl --agent my_service:answer    # any function: question in, answer out
    loom studio                      # browse recorded runs at http://127.0.0.1:7600
    loom version

``loom serve`` and ``loom studio`` need an ASGI server; install the
extra::

    pip install 'loomflow[serve]'     # or 'loomflow[studio]'
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from typing import Any

import anyio

from . import Agent, __version__

__all__ = ["main"]

_DEFAULT_INSTRUCTIONS = "You are a helpful assistant."

SERVE_TOKEN_ENV = "LOOM_SERVE_TOKEN"
"""Env var holding the bearer token ``loom serve`` requires."""


def _load_target(spec: str) -> Any:
    """Import ``module:attribute`` (from the current folder too) and
    return the attribute."""
    from ._targets import load_target  # noqa: PLC0415

    return load_target(spec)


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"loomflow {__version__}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        agent = Agent(args.instructions, model=args.model)
    except Exception as exc:  # noqa: BLE001 — e.g. an unknown model spec
        return _fail(f"{type(exc).__name__}: {exc}")

    if args.stream:

        async def _stream() -> None:
            async for event in agent.stream(
                args.prompt,
                user_id=args.user_id,
                session_id=args.session_id,
                response_tone=args.tone,
            ):
                print(f"{event.kind.value}\t{event.model_dump_json()}")

        try:
            anyio.run(_stream)
        except Exception as exc:  # noqa: BLE001 — CLI boundary: message, not traceback
            return _fail(f"{type(exc).__name__}: {exc}")
        return 0

    async def _run() -> Any:
        return await agent.run(
            args.prompt,
            user_id=args.user_id,
            session_id=args.session_id,
            response_tone=args.tone,
        )

    try:
        result = anyio.run(_run)
    except Exception as exc:  # noqa: BLE001 — CLI boundary: message, not traceback
        return _fail(f"{type(exc).__name__}: {exc}")
    print(result.output)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    # Lazy import: uvicorn is the optional ``serve`` extra, checked
    # FIRST so the error message doesn't depend on the target module
    # importing cleanly.
    try:
        import uvicorn  # type: ignore[import-not-found]  # noqa: PLC0415
    except ImportError:
        return _fail(
            "uvicorn is not installed; the serve command needs an ASGI "
            "server.\n  pip install 'loomflow[serve]'"
        )

    from .serve import create_app  # deferred: keep `loom version` import-light

    try:
        agent = _load_target(args.target)
    except (ImportError, ValueError) as exc:
        return _fail(str(exc))
    from .serve.auth import (  # noqa: PLC0415
        OPEN_SERVER_WARNING,
        bearer_token_auth,
        is_loopback_host,
    )

    token = args.auth_token or os.environ.get(SERVE_TOKEN_ENV) or None
    auth = bearer_token_auth(token) if token else None
    if auth is None and not is_loopback_host(args.host):
        print(OPEN_SERVER_WARNING.format(host=args.host), file=sys.stderr)
    app = create_app(agent, auth=auth, debug=args.debug)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    try:
        import uvicorn  # type: ignore[import-not-found]  # noqa: PLC0415
    except ImportError:
        return _fail(
            "uvicorn is not installed; the studio command needs an ASGI "
            "server.\n  pip install 'loomflow[studio]'"
        )
    root_path = _root_path(args.root_path)
    if root_path is None:
        return _fail(f"--root-path expects a URL path like /studio, got {args.root_path!r}")

    from .serve.auth import is_loopback_host  # noqa: PLC0415
    from .studio._access import TOKEN_ENV as STUDIO_TOKEN_ENV  # noqa: PLC0415
    from .studio.web import create_app  # deferred: keep `loom version` import-light

    hosts = _studio_hosts(args.host, args.allow_host)
    # Where other computers find it: the address it listens on, or the name
    # a proxy on this computer passes on.
    reach = next((h for h in (args.host, *(args.allow_host or [])) if not is_loopback_host(h)), None)
    specs = list(dict.fromkeys([*(args.agent or []), *_pyproject_studio_agents()]))
    token = args.token if args.token is not None else os.environ.get(STUDIO_TOKEN_ENV) or None
    try:
        app = create_app(args.db, read_only=args.read_only, allowed_hosts=hosts, agents=specs, access_token=token,
                         host=reach)
    except (ImportError, ValueError) as exc:
        return _fail(str(exc))
    runs_off = bool(specs) and not args.read_only and token is None and reach is not None
    url = f"http://{args.host}:{args.port}"
    mode = ", read-only" if args.read_only else ""
    print(f"Loomflow Studio: {url}  (reading {args.db}{mode})", file=sys.stderr)
    if root_path:
        print(f"  Served under {root_path} for a proxy that strips it: open it through the proxy,"
              f" since the links on its pages point under {root_path}.", file=sys.stderr)
    if runs_off:
        print(f"  Not running agents ({', '.join(specs)}): other computers can reach it as {reach}, and there's no token."
              f"\n  Start Studio with --token, or {STUDIO_TOKEN_ENV} set, or for this computer only.", file=sys.stderr)
    elif specs and not args.read_only:
        print(f"  Agents you can run from the page: {', '.join(specs)}", file=sys.stderr)
        if root_path and token is None:
            print("  There's no token: if other computers can open the proxy's address, they can run these agents."
                  "\n  Start Studio with --token to keep them out.", file=sys.stderr)
    if token is not None:
        print("  It asks for your token once. The token crosses the network as typed: use HTTPS beyond this computer."
              if not is_loopback_host(args.host) else "  It asks for your token once.", file=sys.stderr)
    elif "*" in hosts:
        print("  Listening on every address: anyone who can reach this port can read your traces"
              + ("" if args.read_only else " and add scores and dataset cases") + ".", file=sys.stderr)
    if args.open and root_path:
        print("  --open: not opening the local address; open the proxy's.", file=sys.stderr)
    elif args.open:
        import webbrowser  # noqa: PLC0415

        webbrowser.open(url)
    from .core._guard import refuse_unguarded_runs  # noqa: PLC0415

    refuse_unguarded_runs()  # only Studio runs agents in this process
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning", root_path=root_path)
    finally:
        refuse_unguarded_runs(False)
    return 0


def _root_path(value: str) -> str | None:
    """``--root-path`` as uvicorn takes it: ``/studio`` for ``studio``,
    ``/studio`` or ``/studio/``, and ``""`` for ``/``. None when it isn't
    a plain URL path: uvicorn puts it in front of every request's path."""
    path = value.strip("/")
    if not path:
        return ""
    if not path.isascii() or any(c.isspace() or c in "?#%" for c in path):
        return None
    return "/" + path


def _pyproject_studio_agents(path: str = "pyproject.toml") -> list[str]:
    """``[tool.loomflow.studio] agents`` from the current folder's
    pyproject.toml: the agents ``loom studio`` may run evals on."""
    import tomllib  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    try:
        config = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return []
    agents = config.get("tool", {}).get("loomflow", {}).get("studio", {}).get("agents", [])
    return [a for a in agents if isinstance(a, str)] if isinstance(agents, list) else []


def _studio_hosts(host: str, extra: list[str] | None) -> list[str]:
    """The host names ``loom studio`` answers to: the loopback names,
    the ``--host`` it listens on and any ``--allow-host``; any name at
    all when it listens on every address."""
    from .studio.web import LOOPBACK_HOSTS  # noqa: PLC0415

    if host in ("0.0.0.0", "::", ""):
        return ["*"]
    return list(dict.fromkeys([*LOOPBACK_HOSTS, host, *(extra or [])]))


def _cmd_eval(args: argparse.Namespace) -> int:
    from .eval import Contains, Dataset, EvalHarness, ExactMatch  # tier-2 import

    thresholds: dict[str, float] = {}
    for spec in args.threshold or []:
        name, sep, value = spec.partition("=")
        if not sep or not name:
            return _fail(f"--threshold expects name=value, got {spec!r}")
        try:
            thresholds[name] = float(value)
        except ValueError:
            return _fail(f"--threshold value must be a number, got {spec!r}")

    try:
        agent = _load_target(args.agent)
    except (ImportError, ValueError) as exc:
        return _fail(str(exc))
    try:
        dataset = Dataset.from_jsonl(args.dataset)
    except (OSError, ValueError) as exc:
        return _fail(str(exc))

    if args.studio is not None:
        from . import studio  # noqa: PLC0415

        studio.enable(args.studio or None)
    metric = ExactMatch() if args.metric == "exact" else Contains()
    try:
        harness = EvalHarness(agent, metrics=[metric], concurrency=args.concurrency)
    except ValueError as exc:
        return _fail(f"--agent {args.agent}: {exc}")
    try:
        report = anyio.run(functools.partial(harness.run, dataset, repeats=args.repeats))
    except Exception as exc:  # noqa: BLE001 — CLI boundary: message, not traceback
        return _fail(f"{type(exc).__name__}: {exc}")
    if args.studio is not None:
        from . import studio  # noqa: PLC0415

        studio.flush()

    printed: dict[str, Any] = {"passed": report.passed, "metrics": report.summary()}
    if args.repeats > 1:
        # Each case's score in every run, so an unsteady case shows.
        printed["repeats"] = args.repeats
        printed["cases"] = {r.case_id: r.trial_scores(metric.name) for r in report.results}
    errors = {
        r.case_id: "; ".join([*([r.error] if r.error else []), *(f"{k}: {v}" for k, v in r.metric_errors.items())])
        for r in report.results
        if r.error or r.metric_errors
    }
    if errors:
        printed["errors"] = errors
    print(json.dumps(printed, indent=2))
    if not report.results:
        return _fail(f"{args.dataset} has no cases")
    if not report.summary() and report.passed:
        return _fail(
            f"no case in {args.dataset} could be scored: --metric {args.metric} needs 'expected'"
        )
    if thresholds:
        try:
            report.assert_thresholds(thresholds)
        except AssertionError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    return 0 if report.passed else 1


# ---------------------------------------------------------------------------
# Parser + entry point
# ---------------------------------------------------------------------------


def _positive_int(text: str) -> int:
    if not text.isascii() or not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number, 1 or more, got {text!r}")
    return int(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loom", description="loomflow — run, serve, and eval agents."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run a single prompt through an Agent")
    p_run.add_argument("prompt", help="the user prompt")
    p_run.add_argument(
        "--model", default="echo", help="model spec (e.g. gpt-6-luna or claude-opus-4-7; default: echo)"
    )
    p_run.add_argument(
        "--instructions",
        default=_DEFAULT_INSTRUCTIONS,
        help=f"system instructions (default: {_DEFAULT_INSTRUCTIONS!r})",
    )
    p_run.add_argument("--user-id", dest="user_id", default=None, help="tenancy partition")
    p_run.add_argument("--session-id", dest="session_id", default=None)
    p_run.add_argument("--tone", default=None, help="response tone directive")
    p_run.add_argument(
        "--stream", action="store_true", help="print one line per agent event instead"
    )
    p_run.set_defaults(func=_cmd_run)

    p_serve = sub.add_parser("serve", help="serve an Agent over HTTP (ASGI + uvicorn)")
    p_serve.add_argument("target", help="import path of an Agent, as module:attribute")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument(
        "--auth-token",
        dest="auth_token",
        default=None,
        metavar="TOKEN",
        help=(
            "require 'Authorization: Bearer TOKEN' on every request "
            f"(prefer the {SERVE_TOKEN_ENV} env var: flags show up in process "
            "listings). Without a token the server is open and user_id is "
            "self-asserted, so only bind to loopback."
        ),
    )
    p_serve.add_argument(
        "--debug",
        action="store_true",
        help="return exception details to clients (local development only)",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_eval = sub.add_parser("eval", help="run a JSONL dataset through loomflow.eval")
    p_eval.add_argument("dataset", help="path to a JSONL dataset (one Case per line)")
    p_eval.add_argument(
        "--agent",
        required=True,
        metavar="MODULE:ATTR",
        help="what to test: an Agent, a Workflow, or any function that takes the question and returns the answer",
    )
    p_eval.add_argument(
        "--metric",
        choices=("exact", "contains"),
        default="exact",
        help="scoring metric (default: exact)",
    )
    p_eval.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="NAME=MIN",
        help="CI gate, e.g. exact_match=0.9 (repeatable); exit 1 when unmet",
    )
    p_eval.add_argument(
        "--repeats",
        type=_positive_int,
        default=1,
        metavar="N",
        help="run each case N times and score it by the mean, to see how steady the answers are (default: 1)",
    )
    p_eval.add_argument(
        "--concurrency",
        type=_positive_int,
        default=4,
        metavar="N",
        help="how many runs go at once (default: 4); 1 for an agent that can't answer two questions at a time",
    )
    p_eval.add_argument(
        "--studio",
        nargs="?",
        const="",
        default=None,
        metavar="DB",
        help="record the run in Studio as an experiment (optionally at DB; default .loomflow/studio.db)",
    )
    p_eval.set_defaults(func=_cmd_eval)

    p_studio = sub.add_parser("studio", help="browse recorded runs, agents and experiments")
    p_studio.add_argument(
        "--db", default=".loomflow/studio.db", help="the Studio database (default: .loomflow/studio.db)"
    )
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=7600)
    p_studio.add_argument("--open", action="store_true", help="open the page in your browser")
    p_studio.add_argument(
        "--read-only", action="store_true", help="don't allow adding scores or dataset cases from the page"
    )
    p_studio.add_argument(
        "--agent",
        action="append",
        default=[],
        metavar="MODULE:ATTR",
        help="an agent the page may run: try it, run a recorded run again, evals (repeatable; also [tool.loomflow.studio] agents in pyproject.toml)",
    )
    p_studio.add_argument(
        "--token",
        default=None,
        help="ask everyone who opens the page for this token (or set LOOMFLOW_STUDIO_TOKEN, which other users of "
        "this computer can't read); needed to run agents with --host",
    )
    p_studio.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="also answer to this host name, e.g. behind a proxy (repeatable)",
    )
    p_studio.add_argument(
        "--root-path",
        default="",
        metavar="PATH",
        help="the URL prefix a proxy serves Studio under and strips, e.g. /studio: links and redirects carry it",
    )
    p_studio.set_defaults(func=_cmd_studio)

    p_version = sub.add_parser("version", help="print the loomflow version")
    p_version.set_defaults(func=_cmd_version)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``loom`` console script. Returns the exit code."""
    args = _build_parser().parse_args(argv)
    rc: int = args.func(args)
    return rc


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
