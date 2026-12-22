"""Compare loomflow's price table with the providers' official pages.

    python scripts/check_prices.py

Reads the public pricing pages of Anthropic, OpenAI, DeepSeek, Google
Gemini, Mistral and Cohere, prices the same models with ``estimate_cost`` and
lists every difference, including models the table doesn't know. Exits 1
if anything differs or a page can't be read. Needs no API key.
"""

from __future__ import annotations

import html
import re
import sys
import time
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loomflow.model._pricing import estimate_cost  # noqa: E402

# (model, prompt size to price at, {"input" / "output" / "cached" / "write": USD per 1M})
Row = tuple[str, int, dict[str, float]]


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                return str(reply.read().decode("utf-8", "replace"))
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)
    raise AssertionError("unreachable")


def usd(text: str) -> float | None:
    """The last dollar amount: of a price and its announced successor,
    the table carries the later one."""
    found = re.findall(r"\$\s*([\d,]*\.?\d+)", text)
    return float(found[-1].replace(",", "")) if found else None


def rates(**cells: str) -> dict[str, float]:
    return {name: price for name, text in cells.items() if (price := usd(text)) is not None}


def cells(line: str) -> list[str]:
    return [re.sub(r"<sup>.*?</sup>|\]\(.*?\)", "", c).strip() for c in line.split("|")[1:-1]]


def anthropic() -> Iterator[Row]:
    page = fetch("https://platform.claude.com/docs/en/about-claude/pricing.md")
    table = page[page.index("| Base input tokens |") :].split("\n\n")[0]
    for line in table.splitlines():
        name = re.match(r"\| Claude (\w+) ([\d.]+)", line)
        if name is None:
            continue
        model = f"claude-{name[1].lower()}-{name[2].replace('.', '-')}"
        if name[2] == "4":
            model += "-20250514"
        c = cells(line)
        prompt = 150_000 if "over 100,000" in c[0] else 1_000
        yield model, prompt, rates(input=c[1], write=c[2], cached=c[4], output=c[5])


def openai() -> Iterator[Row]:
    page = fetch("https://developers.openai.com/api/docs/pricing.md")
    seen: set[tuple[str, int]] = set()
    # Not chat models; dated ids appear only in the fine-tuning tables.
    skip = re.compile(r"transcribe|audio|realtime|image|tts|-20\d\d-")
    # The standard prices come before the fast and batch ones.
    for line in page.splitlines():
        c = cells(line) if line.startswith("|") else []
        if len(c) < 4:
            continue
        if re.match(r"(gpt-\d|gpt-ros|o\d|chat-)", c[0]):
            model, c = c[0].split(" ")[0], c[1:]
            rows = [(1_000, c[:4])]
            if len(c) >= 8:
                rows.append((300_000, c[5:9]))
        elif re.match(r"(gpt-\d|gpt-ros|chat-)", c[1]):
            model, c, name = c[1].split(" ")[0], c[2:], c[1]
            rows = [(300_000 if "long context" in name else 1_000, c[:4])]
        else:
            continue
        for prompt, r in rows:
            if (model, prompt) in seen or skip.search(model):
                continue
            seen.add((model, prompt))
            found = rates(input=r[0], output=r[1], cached=r[2], write=r[3] if len(r) > 3 else "")
            if "output" in found:
                yield model, prompt, found


def deepseek() -> Iterator[Row]:
    page = re.sub(r"<[^>]+>", " ", fetch("https://api-docs.deepseek.com/quick_start/pricing"))
    page = re.sub(r"\s+", " ", html.unescape(page))
    # Each block reads "OFF-PEAK $a $b PEAK $c $d", one column per model.
    head = re.search(r"MODEL (deepseek-\S+)(?: \(\d\))? (deepseek-\S+)(?: \(\d\))? BASE URL", page)
    peaks = re.findall(r" PEAK (\$[\d.]+) (\$[\d.]+)", page)
    if head is None or len(peaks) < 3:
        raise ValueError("the page layout changed")
    for column in (0, 1):
        hit, miss, out = (p[column] for p in peaks[:3])
        yield head[column + 1], 1_000, rates(cached=hit, input=miss, output=out)


def gemini() -> Iterator[Row]:
    page = fetch("https://ai.google.dev/gemini-api/docs/pricing.md.txt")
    skip = re.compile(r"live|tts|transcribe|image|decision|robotics|embedding|computer-use")
    for section in page.split("\n## ")[1:]:
        ids = re.findall(r"\[`(gemini-[a-z0-9.-]+)`\]", section[:600])
        table = re.search(
            r"Input price(.*?)Output price(.*?)Context caching price(.*?)</tr>", section, re.S
        )
        if table is None or not ids or skip.search(ids[0]):
            continue
        # The paid tier is the last cell of each row.
        paid = [
            re.split(r"<t[dh]>", row.split("</tr>")[0])[-1].splitlines() for row in table.groups()
        ]
        for prompt, long in ((1_000, False), (250_000, True)):
            i, o, c = (
                " ".join(
                    # Text price only; audio may cost more.
                    line.split("(audio")[0].split("(text")[0]
                    for line in cell
                    if "per hour" not in line
                    and "(audio)" not in line
                    and ("prompts > 200k" in line) == long
                )
                for cell in paid
            )
            if usd(i) is not None:
                yield ids[0], prompt, rates(input=i, output=o, cached=c)


def mistral() -> Iterator[Row]:
    base = "https://docs.mistral.ai"
    overview = fetch(f"{base}/models/overview.md").split("## Deprecated")[0]
    pages = sorted(
        set(re.findall(r"/llms/models/(?:mistral|ministral)-[a-z0-9-]+/llms\.txt", overview))
    )
    with ThreadPoolExecutor(8) as pool:
        texts = list(pool.map(lambda path: fetch(base + path), pages))
    for text in texts:
        ids = re.search(r"\*\*API model IDs:\*\* (.*)", text)
        price = {
            m[1]: m[2] for m in re.finditer(r"\| (Input|Cached input|Output) \| (\$[\d.]+)", text)
        }
        if ids is None or "Output" not in price:
            continue
        for model in re.findall(r"`([^`]+)`", ids[1]):
            yield (
                model,
                1_000,
                rates(
                    input=price["Input"],
                    output=price["Output"],
                    cached=price.get("Cached input", ""),
                ),
            )


def cohere() -> Iterator[Row]:
    page = fetch("https://cohere.com/pricing").replace('\\"', '"')
    # The cards name a model, not its API id.
    for name, model in (("Command R", "command-r-08-2024"), ("Command R7B", "command-r7b-12-2024")):
        card = page[page.index(f'"modelName":"{name}"') :]
        price = re.search(r'"inputPrice":([\d.]+).{0,80}?"outputPrice":([\d.]+)', card)
        if price is not None:
            yield model, 1_000, rates(input=f"${price[1]}", output=f"${price[2]}")
    for name, month, cost_in, cost_out in re.findall(
        r"Command (R\+?) (\d\d-\d{4}) pricing is \$([\d.]+)/1M tokens for input"
        r" and \$([\d.]+)/1M tokens for output",
        page,
    ):
        model = f"command-{name.lower().replace('+', '-plus')}"
        if month == "08-2024":
            model += "-08-2024"
        yield model, 1_000, rates(input=f"${cost_in}", output=f"${cost_out}")


def ours(model: str, prompt: int, kind: str) -> float:
    """loomflow's USD per 1M tokens of ``kind`` at this prompt size."""
    if kind == "output":
        return (estimate_cost(model, prompt, 1_000) - estimate_cost(model, prompt, 0)) * 1_000
    if kind == "input":
        return estimate_cost(model, prompt, 0) * 1e6 / prompt
    if kind == "cached":
        return estimate_cost(model, 0, 0, cached_input_tokens=prompt) * 1e6 / prompt
    return estimate_cost(model, 0, 0, cache_write_tokens=prompt) * 1e6 / prompt


SOURCES: dict[str, tuple[Callable[[], Iterator[Row]], int]] = {
    # provider -> (reader, fewest prices a healthy page yields)
    "Anthropic": (anthropic, 15),
    "OpenAI": (openai, 20),
    "DeepSeek": (deepseek, 2),
    "Gemini": (gemini, 6),
    "Mistral": (mistral, 6),
    "Cohere": (cohere, 5),
}


def main() -> int:
    warnings.simplefilter("ignore")
    failed = False
    for provider, (reader, fewest) in SOURCES.items():
        try:
            rows = list(reader())
            if len(rows) < fewest:
                raise ValueError(f"found only {len(rows)} prices; the page layout changed")
        except Exception as exc:
            print(f"{provider}: could not read the page: {exc}")
            failed = True
            continue
        wrong = [
            f"  {model} ({prompt:,}-token prompt) {kind}: official ${price:g}, loomflow ${mine:g}"
            for model, prompt, official in rows
            for kind, price in official.items()
            if abs((mine := ours(model, prompt, kind)) - price) > 1e-6
        ]
        failed = failed or bool(wrong)
        print(f"{provider}: {len(rows)} price rows, {len(wrong)} differences")
        print(*wrong, sep="\n", end="\n" if wrong else "")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
