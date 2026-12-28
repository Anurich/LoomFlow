"""The web app's one script, served from the app itself. Every page works
without it: it only saves reloading (a run that is still going) and adds
keyboard shortcuts. It never builds HTML from recorded text."""

from __future__ import annotations

# * A page with ``data-live`` is fetched again every that many seconds and
#   its ``data-part`` elements that changed are swapped in; the page that
#   comes back says whether to go on. Picking a step on a run's page swaps
#   the same way. The HTML is Studio's own page, already escaped.
# * Choosing a filter of the runs list applies it.
# * Clicking anywhere on a row of the runs list opens its run.
# * Keys: j / k through rows or steps, / to search the list, and whatever ``data-key`` names.
_RUNS = """
(function () {
  "use strict";
  var doc = document;
  doc.documentElement.classList.add("js");
  var timer = 0, asked = 0;
  function main() { return doc.getElementById("main"); }

  // What was open or scrolled inside a part stays so.
  function swap(old, fresh, keep) {
    var open = [], tops = [], focused = old.contains(doc.activeElement) ? doc.activeElement.id : "";
    old.querySelectorAll("details").forEach(function (d) { open.push(d.open); });
    old.querySelectorAll("pre, .scroll").forEach(function (p) { tops.push(p.scrollTop); });
    var top = old.scrollTop;
    // What someone is typing in it stays too.
    var typed = [];
    old.querySelectorAll("input[id], textarea[id]").forEach(function (f) {
      if (f.value !== f.defaultValue) typed.push([f.id, f.value]);
    });
    var caret = focused && doc.activeElement.selectionStart;
    old.replaceWith(fresh);
    typed.forEach(function (t) { var f = doc.getElementById(t[0]); if (f && fresh.contains(f)) f.value = t[1]; });
    if (keep) {
      fresh.querySelectorAll("details").forEach(function (d, i) { if (open[i]) d.open = true; });
      fresh.querySelectorAll("pre, .scroll").forEach(function (p, i) { if (tops[i]) p.scrollTop = tops[i]; });
      if (fresh.matches("details")) fresh.open = old.open;
      fresh.scrollTop = top;
    }
    if (focused && doc.getElementById(focused)) {
      var back = doc.getElementById(focused);
      back.focus({ preventScroll: true });
      if (typeof caret === "number" && back.setSelectionRange) back.setSelectionRange(caret, caret);
    }
  }

  function load(url, keep, done) {
    var mine = ++asked;
    fetch(url, { headers: { accept: "text/html" }, credentials: "same-origin" }).then(function (r) {
      if (!r.ok) throw new Error(String(r.status));
      return r.text();
    }).then(function (html) {
      if (mine !== asked) return;
      var next = new DOMParser().parseFromString(html, "text/html");
      var olds = main().querySelectorAll("[data-part]"), news = next.querySelectorAll("#main [data-part]");
      var names = function (list) { return Array.prototype.map.call(list, function (x) { return x.dataset.part; }).join(); };
      if (names(olds) !== names(news)) {  // the page has other parts now: take all of it
        location.replace(url);
        return;
      }
      olds.forEach(function (old, i) { if (old.outerHTML !== news[i].outerHTML) swap(old, doc.adoptNode(news[i]), keep); });
      doc.title = next.title;
      var live = next.getElementById("main").dataset.live;
      if (live) main().dataset.live = live; else delete main().dataset.live;
      if (done) done(next);
      follow();
    }).catch(function () { if (mine === asked) { if (done && !keep) location.href = url; else follow(15); } });
  }

  function follow(wait) {
    clearTimeout(timer);
    var every = main() && Number(main().dataset.live);
    if (every) timer = setTimeout(function () {
      if (doc.hidden) follow(1); else load(location.href.split("#")[0], true);
    }, 1000 * (wait || every));
  }
  follow();

  // A step of a run, without leaving the page.
  function pick(row, push) {
    var url = row.href;
    load(url.split("#")[0], false, function (next) {
      var here = main().querySelector(".trace-split"), there = next.querySelector(".trace-split");
      if (here && there) here.className = there.className;
      if (push) history.pushState({ step: true }, "", url);
      swapKept(next);
      var now = doc.querySelector('.tl-row[aria-current="true"]');
      if (now) { now.focus({ preventScroll: true }); now.scrollIntoView({ block: "nearest" }); }
      var detail = doc.querySelector(".detail");
      if (detail) detail.scrollTop = 0;
    });
  }
  // The forms and links around the steps name the chosen one.
  function swapKept(next) {
    ["#scores", ".steps-as"].forEach(function (what) {
      var old = doc.querySelector(what), fresh = next.querySelector(what);
      if (old && fresh && !old.contains(doc.activeElement) && !old.querySelector(".drawer:target")) old.replaceWith(doc.adoptNode(fresh));
    });
  }
  addEventListener("popstate", function () { if (doc.querySelector(".trace-split")) location.reload(); });

  function modified(event) { return event.metaKey || event.ctrlKey || event.shiftKey || event.altKey; }

  doc.addEventListener("click", function (event) {
    if (event.defaultPrevented || event.button || !event.target.closest) return;
    var menu = doc.querySelector(".menu[open]");
    if (menu && !menu.contains(event.target)) menu.open = false;
    var step = event.target.closest("a.tl-row, a[data-step]");
    if (step && !modified(event)) { event.preventDefault(); pick(step, true); return; }
    var row = event.target.closest(".runs tr.link");
    if (!row || event.target.closest("a, button, input")) return;
    if (String(getSelection())) return;  // they're selecting text
    var link = row.querySelector("a");
    if (event.metaKey || event.ctrlKey) open(link.href, "_blank", "noopener"); else location.href = link.href;
  });

  // Choosing a filter applies it.
  doc.addEventListener("change", function (event) {
    var form = event.target.closest(".run-filters");
    if (form && event.target.matches("select, input[type=checkbox], input[type=text]")) form.requestSubmit();
  });

  doc.addEventListener("keydown", function (event) {
    var menu = event.key === "Escape" && doc.querySelector(".menu[open]");
    if (menu) { menu.open = false; menu.querySelector("summary").focus(); return; }
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.target.closest("input:not([type=checkbox]):not([type=radio]), textarea, select, [contenteditable]")) return;
    var key = event.key, move = key === "j" ? 1 : key === "k" ? -1 : 0;
    if (move) {
      var whole = Array.prototype.slice.call(doc.querySelectorAll(".whole .step"));
      if (whole.length) {  // the next step below the top edge, or the one above
        var tops = whole.map(function (s) { return s.getBoundingClientRect().top; });
        var there = move > 0 ? tops.findIndex(function (t) { return t > 12; }) :
          tops.filter(function (t) { return t < -4; }).length - 1;
        if (whole[there]) whole[there].scrollIntoView({ block: "start" });
        event.preventDefault();
        return;
      }
      var steps = Array.prototype.slice.call(doc.querySelectorAll("a.tl-row"));
      if (steps.length) {
        var at = steps.findIndex(function (s) { return s.getAttribute("aria-current"); });
        var to = steps[at + move];
        if (to) { steps[at] && steps[at].removeAttribute("aria-current"); to.setAttribute("aria-current", "true"); pick(to, true); }
      } else {
        var rows = Array.prototype.slice.call(doc.querySelectorAll(".runs tr.link .c-input a, .turn-head > a"));
        var next = rows[Math.max(rows.indexOf(doc.activeElement) + move, 0)];
        if (next) next.focus();
      }
      if (steps.length || rows && rows.length) event.preventDefault();
      return;
    }
    var search = key === "/" && doc.getElementById("f-q");
    if (search) { event.preventDefault(); search.focus(); search.select(); return; }
    if (!/^[a-z]$/.test(key)) return;
    var named = doc.querySelector('[data-key="' + key + '"]');
    if (named) { event.preventDefault(); named.click(); }
  });
})();
"""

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

# The chat page: Enter sends, the newest line stays in view while you are
# at the bottom, and a changed prompt can be copied. _RUNS refreshes it.
_TRY = """
(() => {
  const box = document.getElementById("try-say");
  const form = document.getElementById("try-form");
  if (box && form) {
    box.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
      event.preventDefault();
      const send = document.querySelector('[type="submit"][form="try-form"], #try-form [type="submit"]');
      if (send && !send.disabled && box.value.trim()) form.requestSubmit(send);
    });
  }
  const copy = document.querySelector("[data-copy]");
  if (copy && navigator.clipboard) {
    copy.hidden = false;
    copy.addEventListener("click", async () => {
      await navigator.clipboard.writeText(document.getElementById(copy.dataset.copy).value);
      copy.textContent = "Copied";
    });
  }
  const turns = document.querySelector(".try-turns");
  if (!turns) return;
  const page = document.scrollingElement;
  let following = true;
  const bottom = () => { if (following) page.scrollTop = page.scrollHeight; };
  addEventListener("scroll", () => { following = page.scrollHeight - page.scrollTop - innerHeight < 80; }, { passive: true });
  new MutationObserver(bottom).observe(document.getElementById("main"), { childList: true, subtree: true });
  bottom();
})();
"""

JS = _RUNS + _EVALS + _TRY
