/* Exercise 2 page: code + test execution. */
const { h, api, notify, tag, fmtMs, fmtS, codeBlock } = Kit;
const $ = id => document.getElementById(id);
const AGENT_COLOR = { coder: "blue", tester: "teal", arbiter: "magenta", runner: "gray", grader: "green" };

const S = { tasks: {}, order: [], selected: null, follow: true, calls: 0, tokens: 0, retries: 0,
  lastT: null, lastAt: 0, mode: "", running: false, options: null, working: {} };

const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem("ex2." + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("ex2." + k, JSON.stringify(v)); } catch { /* ignore */ } },
};
const SLIDERS = ["rounds", "max-tests", "retries"];
const MODEL_FIELDS = ["coder", "tester", "arbiter"];

// ------------------------------------------------------------------ settings panel
function modelLabel(m) {
  const est = m.estimate && m.estimate.ok ? ` · ≈${(m.estimate.total / 1024).toFixed(1)} GB` : "";
  return `${m.id}  (${m.status}${est})`;
}

function fillSettings(o) {
  const llms = o.models.filter(m => m.type === "llm" || m.type === "vlm");
  const d = o.options.defaults;
  for (const id of MODEL_FIELDS) {
    const want = store.get(id, d[id]);
    $(id).replaceChildren(...llms.map(m => h("option", { value: m.id, selected: m.id === want }, modelLabel(m))));
    if (!llms.length) $(id).append(h("option", { value: "" }, "no LLM models - create one first"));
  }
  $("rounds").value = store.get("rounds", d.rounds);
  $("max-tests").value = store.get("max-tests", d.max_tests);
  $("retries").value = store.get("retries", d.retries);
  $("disputes").checked = store.get("disputes", d.disputes);
  const picked = store.get("tasks", o.options.tasks.map(t => t.id));
  $("task-list").replaceChildren(...o.options.tasks.map(t =>
    h("label", { class: "cds-checkbox", title: t.spec }, h("input", { type: "checkbox", value: t.id, checked: picked.includes(t.id) }), t.id)));
  syncSettings();
}

function syncSettings() {
  $("arbiter-item").hidden = !$("disputes").checked;
  for (const s of SLIDERS) { $(s + "-out").value = $(s).value; store.set(s, +$(s).value); }
  for (const id of MODEL_FIELDS) store.set(id, $(id).value);
  store.set("disputes", $("disputes").checked);
  store.set("tasks", [...document.querySelectorAll("#task-list input:checked")].map(i => i.value));
  const ids = [...new Set([$("coder").value, $("tester").value, $("disputes").checked ? $("arbiter").value : null].filter(Boolean))];
  const models = (S.options?.models || []).filter(m => ids.includes(m.id));
  const gb = models.reduce((s, m) => s + (m.estimate?.ok ? m.estimate.total : 0), 0) / 1024;
  $("vram-note").textContent = models.length ? `${ids.length} distinct model(s), ≈${gb.toFixed(1)} GB VRAM together. Unloaded ones are loaded automatically (if they fit).` : "";
}

function readConfig() {
  return { coder: $("coder").value, tester: $("tester").value, arbiter: $("arbiter").value,
    disputes: $("disputes").checked, rounds: +$("rounds").value, max_tests: +$("max-tests").value,
    retries: +$("retries").value, tasks: [...document.querySelectorAll("#task-list input:checked")].map(i => i.value) };
}

function applyConfig(c) {
  for (const id of MODEL_FIELDS) if (c[id]) $(id).value = c[id];
  $("rounds").value = c.rounds; $("max-tests").value = c.max_tests; $("retries").value = c.retries;
  $("disputes").checked = !!c.disputes; $("arbiter-item").hidden = !c.disputes;
  for (const s of SLIDERS) $(s + "-out").value = $(s).value;
  document.querySelectorAll("#task-list input").forEach(i => { i.checked = (c.tasks || []).includes(i.value); });
}

// ------------------------------------------------------------------ events -> state
const CLEARS = { message: "coder", triage: "coder", tests_written: "tester", ruling: "arbiter", run_results: "runner", hidden: "grader" };

function onEvent(ev) {
  const t = ev.task && S.tasks[ev.task];
  if (typeof ev.t === "number") { S.lastT = ev.t; S.lastAt = Date.now(); }
  switch (ev.type) {
    case "run_start":
      Object.assign(S, { tasks: {}, order: ev.config.tasks, selected: ev.config.tasks[0], follow: true,
        calls: 0, tokens: 0, retries: 0, mode: ev.mode, working: {} });
      for (const n of S.order) S.tasks[n] = { status: "pending", events: [], spec: "", row: null, quality: null };
      $("notifications").replaceChildren();
      break;
    case "status": notify($("notifications"), "info", "Status:", ev.message, { id: "status" }); break;
    case "task_start":
      t.status = "running"; t.spec = ev.spec; S.working = {};
      if (S.follow) S.selected = ev.task;
      document.querySelector('[data-nid="status"]')?.remove();
      break;
    case "working": case "working2": S.working[ev.agent] = ev; break;
    case "message": case "tests_written": case "triage": case "ruling":
      t.events.push(ev); S.calls++; S.tokens += ev.tokens || 0; delete S.working[CLEARS[ev.type]]; break;
    case "run_results": case "hidden":
      t.events.push(ev); delete S.working[CLEARS[ev.type]]; break;
    case "quality": t.quality = ev; t.events.push(ev); break;
    case "retry": t.events.push(ev); S.retries++; break;
    case "warning":
      if (t) t.events.push(ev); else notify($("notifications"), "warning", "Warning:", ev.message);
      break;
    case "error":
      if (ev.transient) { notify($("notifications"), "error", "Connection:", ev.message, { id: "conn" }); return; }
      if (t) { t.events.push(ev); t.status = "error"; } else notify($("notifications"), "error", "Error:", ev.message);
      break;
    case "task_done":
      t.row = ev.row; t.status = ev.row.status === "error" ? "error" : "done"; S.working = {}; break;
    case "run_done":
      S.working = {};
      document.querySelector('[data-nid="status"]')?.remove();
      if (ev.summary) {
        const s = ev.summary;
        notify($("notifications"), s.errors ? "warning" : "success", "Run finished:",
          `${s.passed}/${s.total} hidden tests (${s.pct}%) · ${s.tests_wrong}/${s.tests_written} tester tests were wrong · ` +
          `arbiter ${s.rulings_right}/${s.rulings_judged} · ${s.retries} retries · ${s.llm_calls} LLM calls · ${fmtS(s.seconds)}`);
      }
      loadHistory();
      break;
  }
  document.querySelector('[data-nid="conn"]')?.remove();
  render();
}

// ------------------------------------------------------------------ rendering
function render() { renderKpis(); renderProgress(); renderTimeline(); renderResults(); }

function renderKpis() {
  const ts = Object.values(S.tasks);
  const hidden = ts.flatMap(t => t.events.filter(e => e.type === "hidden"));
  const p = hidden.reduce((s, e) => s + e.passed, 0), n = hidden.reduce((s, e) => s + e.total, 0);
  $("k-tests").textContent = n ? `${Math.round(100 * p / n)}%` : "–";
  $("k-tests-sub").textContent = n ? `${p} of ${n} tests` : " ";
  const q = ts.map(t => t.quality).filter(Boolean);
  const written = q.reduce((s, x) => s + x.tests_written, 0), wrong = q.reduce((s, x) => s + x.tests_wrong, 0);
  $("k-wrong").textContent = written ? `${wrong}/${written}` : "–";
  const judged = q.reduce((s, x) => s + x.rulings_judged, 0), right = q.reduce((s, x) => s + x.rulings_right, 0);
  $("k-arb").textContent = S.mode === "fix-all" ? "n/a" : judged ? `${right}/${judged}` : "–";
  $("k-arb-sub").textContent = S.mode === "fix-all" ? "disputes disabled" : judged ? "rulings matching the reference" : "no disputes yet";
  $("k-retries").textContent = S.order.length ? S.retries : "–";
  $("k-calls").textContent = S.calls || "–";
  $("k-tokens").textContent = S.tokens ? `${S.tokens.toLocaleString()} tokens generated` : " ";
  $("k-mode").textContent = S.mode ? (S.mode === "disputes" ? "with arbiter" : "fix-all mode") : " ";
  updateClock();
}

function updateClock() {
  if (S.lastT === null) return;
  $("k-time").textContent = fmtS(S.lastT + (S.running ? (Date.now() - S.lastAt) / 1000 : 0));
}

function renderProgress() {
  const ICON = { pending: "○", running: "◐", done: "●", error: "⚠" };
  $("progress").replaceChildren(...S.order.map(n => {
    const t = S.tasks[n];
    const active = Object.values(S.working).filter(w => w.task === n).map(w => w.action);
    const sub = t.row ? `${t.row.hidden_passed}/${t.row.hidden_total} hidden` : t.status === "running" ? (active[0] || "working…") : t.status;
    return h("div", { class: `cds-progress__step ${t.status === "running" ? "current" : t.status === "done" ? "complete" : t.status}` + (S.selected === n ? " selected" : ""),
      role: "listitem", tabindex: 0, onclick: () => { S.selected = n; S.follow = t.status === "running"; render(); } },
      h("span", { class: "ico" }, ICON[t.status]), n, h("span", { class: "sub" }, sub));
  }));
}

const expectText = c => c.expect === "raises" ? `raises ${c.expected}` : c.expected;

function head(ev, agent, title, extra = []) {
  const meta = [ev.model, ev.ms ? fmtMs(ev.ms) : "", ev.tokens ? `${ev.tokens} tok` : ""].filter(Boolean).join(" · ");
  return h("div", { class: "event__head" }, tag(agent, AGENT_COLOR[agent] || "gray"),
    h("span", { class: "event__title" }, title), ...extra, h("span", { class: "event__meta" }, meta));
}

function casesTable(rows, withResult) {
  return h("div", { class: "cds-table-wrap" }, h("table", { class: "cds-table" },
    h("thead", {}, h("tr", {}, withResult ? h("th", {}, "") : null, h("th", {}, "ID"), h("th", {}, "Call"),
      h("th", {}, "Expected"), withResult ? h("th", {}, "Actual") : h("th", {}, "Purpose"))),
    h("tbody", {}, rows.map(c => h("tr", {},
      withResult ? h("td", {}, h("span", { class: c.ok ? "ok-ico" : "bad-ico" }, c.ok ? "✓" : "✕")) : null,
      h("td", {}, c.id), h("td", {}, h("code", {}, c.call)), h("td", {}, h("code", {}, expectText(c))),
      withResult ? h("td", {}, h("code", { style: c.ok ? "" : "color:var(--support-error)" }, c.actual)) : h("td", { class: "label-01" }, c.purpose))))));
}

function eventCard(ev) {
  switch (ev.type) {
    case "message":
      return h("div", { class: "event event--coder" }, head(ev, "coder", ev.round === 0 ? "First draft" : `Fix after round ${ev.round}`),
        codeBlock(ev.content, { open: isLast(ev, "message"), label: `${ev.content.split("\n").length} lines of Python` }));
    case "tests_written":
      return h("div", { class: "event event--tester" }, head(ev, "tester", `Wrote ${ev.cases.length} test cases`,
        ev.rejected.length ? [tag(`${ev.rejected.length} rejected as malformed`, "warm")] : []),
        casesTable(ev.cases, false),
        ev.rejected.length ? h("details", { class: "code" }, h("summary", {}, "rejected by validation"),
          h("ul", {}, ev.rejected.map(r => h("li", { class: "label-01" }, r)))) : null);
    case "run_results": {
      const ok = ev.results.filter(r => r.ok).length;
      return h("div", { class: "event event--runner" }, head(ev, "runner", `${ev.final ? "Final check" : `Round ${ev.round}`} · ${ok}/${ev.results.length} tests pass`,
        [tag(ok === ev.results.length ? "all pass" : `${ev.results.length - ok} failing`, ok === ev.results.length ? "green" : "red")]),
        casesTable(ev.results, true));
    }
    case "triage":
      return h("div", { class: "event event--coder" }, head(ev, "coder", `Triage · round ${ev.round}`),
        ev.decisions.map(d => h("div", { class: "issue" },
          h("div", {}, tag(d.decision === "fix_code" ? "my bug" : "test is wrong", d.decision === "fix_code" ? "blue" : "magenta")),
          h("div", {}, h("div", {}, h("code", {}, d.test)), h("div", { class: "issue__fix" }, d.reason)))));
    case "ruling":
      return h("div", { class: "event event--arbiter" }, head(ev, "arbiter", `Ruling · round ${ev.round}`),
        ev.rulings.map(r => h("div", { class: "issue" },
          h("div", {}, tag(r.ruling === "test_is_wrong" ? "test dropped" : "test upheld", r.ruling === "test_is_wrong" ? "magenta" : "teal")),
          h("div", {}, h("div", {}, h("code", {}, r.test)), h("div", { class: "issue__fix" }, r.reason)))));
    case "retry":
      return h("div", { class: "event event--retry" }, h("div", { class: "event__head" },
        tag(`retry ${ev.attempt}/${ev.limit - 1}`, "warm"), tag(ev.agent, AGENT_COLOR[ev.agent] || "gray"),
        h("span", { class: "event__title" }, `${ev.what}: answer unusable, asking again`), h("span", { class: "event__meta" }, ev.model)),
        h("div", { class: "label-01" }, ev.message));
    case "hidden":
      return h("div", { class: "event event--grader" }, head(ev, "grader", `Hidden tests · ${ev.passed}/${ev.total}`,
        [tag(ev.passed === ev.total ? "all pass" : `${ev.total - ev.passed} failing`, ev.passed === ev.total ? "green" : "red")]),
        h("div", {}, ev.results.map(r => h("div", { class: "test-row" }, h("span", { class: r.ok ? "ok-ico" : "bad-ico" }, r.ok ? "✓" : "✕"),
          h("span", {}, r.test), r.ok ? null : h("span", { class: "err" }, r.error)))));
    case "quality":
      return h("div", { class: "event event--grader" }, h("div", { class: "event__head" }, tag("ground truth", "green"),
        h("span", { class: "event__title" }, `${ev.tests_wrong}/${ev.tests_written} tester tests were wrong` +
          (ev.rulings_judged ? ` · arbiter right on ${ev.rulings_right}/${ev.rulings_judged}` : ""))),
        ev.wrong_tests.length ? h("ul", { style: "margin:0;padding-left:20px" }, ev.wrong_tests.map(w => h("li", {}, h("code", {}, w)))) :
          h("div", { class: "label-01" }, "Every tester test agreed with the reference solution."));
    case "warning":
      return h("div", { class: "event event--warning" }, h("div", { class: "event__head" }, tag("warning", "warm"), h("span", { class: "event__title" }, ev.message)));
    case "error":
      return h("div", { class: "event event--error" }, h("div", { class: "event__head" }, tag("error", "red"), h("span", { class: "event__title" }, ev.message)),
        ev.trace ? h("details", { class: "code" }, h("summary", {}, "traceback"), h("pre", { class: "code-block" }, ev.trace)) : null);
  }
  return h("div");
}

function isLast(ev, type) { return S.tasks[ev.task].events.filter(e => e.type === type).at(-1) === ev; }

function renderTimeline() {
  const t = S.tasks[S.selected];
  $("empty").hidden = !!t; $("task-detail").hidden = !t;
  if (!t) return;
  $("task-title").textContent = S.selected;
  $("task-spec").textContent = t.spec || "waiting to start…";
  const cards = t.events.map(eventCard);
  if (S.running) for (const w of Object.values(S.working).filter(w => w.task === S.selected))
    cards.push(h("div", { class: "working" }, h("span", { class: "cds-loading" }), tag(w.agent, AGENT_COLOR[w.agent] || "gray"),
      `${w.action}…`, h("span", { class: "event__meta" }, w.model)));
  const open = [...$("timeline").querySelectorAll("details")].map(d => d.open);
  $("timeline").replaceChildren(...cards);
  $("timeline").querySelectorAll("details").forEach((d, i) => { if (i < open.length) d.open = open[i]; });
}

function renderResults() {
  const rows = S.order.map(n => S.tasks[n].row).filter(Boolean);
  if (!rows.length) return;
  $("results").tBodies[0].replaceChildren(...rows.map(r => h("tr", {},
    h("td", {}, r.task),
    h("td", {}, tag(r.status, r.status === "ok" ? "green" : r.status === "error" ? "red" : "warm"), r.note ? h("div", { class: "helper" }, r.note) : null),
    h("td", { class: "num" }, `${r.hidden_passed}/${r.hidden_total}`),
    h("td", {}, r.agent_tests ? tag(r.agent_tests_pass ? `${r.agent_tests} pass` : "failing", r.agent_tests_pass ? "green" : "red") : "–"),
    h("td", { class: "num" }, `${r.tests_wrong ?? 0}/${r.tests_written ?? 0}`),
    h("td", { class: "num" }, r.disputes ?? 0),
    h("td", { class: "num" }, r.rulings_judged ? `${r.rulings_right}/${r.rulings_judged}` : "–"),
    h("td", { class: "num" }, r.retries ?? 0), h("td", { class: "num" }, r.llm_calls ?? 0),
    h("td", { class: "num" }, fmtS(r.wall_seconds || 0)),
    h("td", {}, r.transcript ? h("a", { href: `/api/transcript/${encodeURIComponent(r.transcript)}`, target: "_blank" }, "open") : "–"))));
}

async function loadHistory() {
  try {
    const rows = await api("/api/history");
    const body = $("history").tBodies[0];
    if (!rows.length) { body.replaceChildren(h("tr", {}, h("td", { colspan: 11, class: "label-01" }, "No runs yet."))); return; }
    body.replaceChildren(...rows.map(r => h("tr", {},
      h("td", {}, r.time), h("td", {}, tag(r.mode, r.mode === "disputes" ? "magenta" : "gray")),
      h("td", {}, r.coder), h("td", {}, r.tester), h("td", {}, r.arbiter || "–"),
      h("td", {}, h("div", { style: "display:flex;align-items:center;gap:8px" },
        h("div", { class: "bar", style: "width:120px" }, h("span", { style: `width:${r.pct}%` })), `${r.pct}% (${r.passed}/${r.total})`)),
      h("td", { class: "num" }, `${r.tests_wrong}/${r.tests_written}`),
      h("td", { class: "num" }, r.rulings_judged ? `${r.rulings_right}/${r.rulings_judged}` : "–"),
      h("td", { class: "num" }, r.retries), h("td", { class: "num" }, r.llm_calls), h("td", { class: "num" }, fmtS(r.seconds)))));
  } catch { /* history is optional */ }
}

// ------------------------------------------------------------------ wiring
const runner = new Kit.Runner({
  onEvent,
  onState(running, config) {
    S.running = running;
    if (running && config) applyConfig(config);
    $("run-btn").hidden = running; $("stop-btn").hidden = !running;
    document.querySelectorAll(".side-panel select, .side-panel input").forEach(el => el.disabled = running);
    $("app-dot").className = "status-dot " + (running ? "busy" : "ok");
    render();
  },
});

$("run-btn").addEventListener("click", async () => {
  const cfg = readConfig();
  if (!cfg.tasks.length) return notify($("notifications"), "warning", "Nothing to run:", "select at least one task.");
  if (!cfg.coder || !cfg.tester) return notify($("notifications"), "error", "No model:", "create an LLM model in LLM Inference Manager first.");
  try { await runner.start(cfg); } catch (e) { notify($("notifications"), "error", "Could not start:", e.message); }
});
$("stop-btn").addEventListener("click", () => runner.stop().catch(e => notify($("notifications"), "error", "Stop failed:", e.message)));
document.querySelector(".side-panel").addEventListener("change", syncSettings);
for (const s of SLIDERS) $(s).addEventListener("input", () => { $(s + "-out").value = $(s).value; });
setInterval(() => { if (S.running) updateClock(); }, 500);
setInterval(async () => { if (!S.running) { const o = await Kit.appStatus($("app-dot"), $("app-text")); if (o) S.options = o; } }, 5000);

(async function init() {
  const o = await Kit.appStatus($("app-dot"), $("app-text"));
  if (!o) return notify($("notifications"), "error", "Practice server offline:", "start it with  uv run python examples/multi_agent_coding/02_code_test_exec/ui.py", { closable: false });
  S.options = o;
  if (o.app_error) notify($("notifications"), "error", "LLM Inference Manager:", o.app_error + " Then reload this page.");
  fillSettings(o);
  await runner.attach().catch(() => {});
  loadHistory();
})();
