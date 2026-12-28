"""The web app's one script, served from the app itself. Every page works
without it: it only saves reloading (a run that is still going) and adds
keyboard shortcuts. It never builds HTML from recorded text."""

from __future__ import annotations

_RUNS = ""

# A running eval's page brings itself up to date without closing the cases
# you opened, and the eval form says what your choices will run and cost.
_EVALS = """
(() => {
  const poll = () => {
    const marker = document.getElementById("live-eval");
    if (!marker) return;
    setTimeout(async () => {
      if (!document.hidden) {
        try {
          const reply = await fetch(location.href, { cache: "no-store" });
          const next = new DOMParser().parseFromString(await reply.text(), "text/html").querySelector("main");
          if (reply.ok && next) {
            // Parsed without scripting, so its <noscript> reload would be live.
            for (const el of next.querySelectorAll("noscript")) el.remove();
            const main = document.querySelector("main");
            for (const old of main.querySelectorAll("details[open][id]")) {
              const now = next.querySelector("#" + CSS.escape(old.id));
              if (now) now.open = true;
            }
            const focused = document.activeElement.closest("main details[id]");
            main.replaceWith(next);
            if (focused) document.getElementById(focused.id)?.querySelector("summary")?.focus({ preventScroll: true });
          }
        } catch { /* Studio was stopped; keep what's shown. */ }
      }
      poll();
    }, 1000 * marker.dataset.every);
  };
  poll();

  const form = document.getElementById("eval-form");
  if (!form) return;
  const money = (n) => "$" + (n >= 1 ? n.toFixed(2) : n >= 0.01 ? n.toFixed(3) : n >= 0.0001 ? n.toFixed(4) : n.toFixed(6));
  const count = (n, word) => n.toLocaleString("en-US") + " " + word + (n === 1 ? "" : "s");
  const update = () => {
    const agent = form.elements.agent.selectedOptions[0], dataset = form.elements.dataset.selectedOptions[0];
    const picked = [...form.querySelectorAll("input[name=metrics]:checked")].map((box) => box.value);
    for (const el of form.querySelectorAll("[data-for-agent]")) el.hidden = el.dataset.forAgent !== agent.value;
    for (const el of form.querySelectorAll("[data-for-dataset]"))
      el.hidden = el.dataset.forDataset !== dataset.value || !(picked.includes("contains") || picked.includes("exact"));
    const cases = Number(dataset.dataset.cases), repeats = Math.floor(Number(form.elements.repeats.value));
    const line = document.getElementById("e-estimate").firstElementChild;
    if (!(repeats >= 1)) { line.textContent = "Runs per case has to be 1 or more."; return; }
    const cost = Number(agent.dataset.cost), runs = cases * repeats, cap = Number(form.elements.max_cost_usd.value);
    let text = (repeats > 1 ? count(cases, "case") + " \u00d7 " + count(repeats, "run") + " each = " : "") + count(runs, "run");
    text += cost ? ", about " + money(cost * runs) + " at " + money(cost) + " a run"
      : ". No recorded run of this agent has a cost to estimate from";
    if (picked.includes("judge")) text += ", and what the judge costs";
    text += ".";
    if (cost && cap > 0 && cost * runs > cap) text += " That is more than your limit, so it would stop early.";
    line.textContent = text;
  };
  form.addEventListener("input", update);
  update();
})();
"""

_TRY = ""

JS = _RUNS + _EVALS + _TRY
