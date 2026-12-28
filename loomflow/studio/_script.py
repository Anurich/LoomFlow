"""The web app's one script, served from the app itself. Every page works
without it: it only saves reloading (a run that is still going) and adds
keyboard shortcuts. It never builds HTML from recorded text."""

from __future__ import annotations

# * A page with ``data-live`` is fetched again every that many seconds and
#   its ``data-part`` elements that changed are swapped in; the page that
#   comes back says whether to go on. Picking a step on a run's page swaps
#   the same way. The HTML is Studio's own page, already escaped.
# * Clicking anywhere on a row of the runs list opens its run.
# * Keys: j / k through rows or steps, and whatever ``data-key`` names.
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
    old.replaceWith(fresh);
    if (keep) {
      fresh.querySelectorAll("details").forEach(function (d, i) { if (open[i]) d.open = true; });
      fresh.querySelectorAll("pre, .scroll").forEach(function (p, i) { if (tops[i]) p.scrollTop = tops[i]; });
      if (fresh.matches("details")) fresh.open = old.open;
      fresh.scrollTop = top;
    }
    if (focused && doc.getElementById(focused)) doc.getElementById(focused).focus({ preventScroll: true });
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
    var step = event.target.closest("a.tl-row");
    if (step && !modified(event)) { event.preventDefault(); pick(step, true); return; }
    var row = event.target.closest(".runs tr.link");
    if (!row || event.target.closest("a, button, input")) return;
    if (String(getSelection())) return;  // they're selecting text
    var link = row.querySelector("a");
    if (event.metaKey || event.ctrlKey) open(link.href, "_blank", "noopener"); else location.href = link.href;
  });

  doc.addEventListener("keydown", function (event) {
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
    if (!/^[a-z]$/.test(key)) return;
    var named = doc.querySelector('[data-key="' + key + '"]');
    if (named) { event.preventDefault(); named.click(); }
  });
})();
"""

_TRY = ""

JS = _RUNS + _TRY
