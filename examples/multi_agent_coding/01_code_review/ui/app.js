/* Exercise 1 page: code with review. */
const { h, api, notify, tag, fmtMs, fmtS, codeBlock } = Kit;
const $ = id => document.getElementById(id);
const SEV_COLOR = { critical: "red", major: "magenta", minor: "gray" };
const AGENT_COLOR = { coder: "blue", reviewer: "purple", grader: "green" };

const S = { tasks: {}, order: [], selected: null, follow: true, calls: 0, tokens: 0,
  lastT: null, lastAt: 0, mode: "", running: false, options: null, working: null };

const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem("ex1." + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("ex1." + k, JSON.stringify(v)); } catch { /* ignore */ } },
};

// ------------------------------------------------------------------ settings panel
function modelLabel(m) {
  const est = m.estimate && m.estimate.ok ? ` · ≈${(m.estimate.total / 1024).toFixed(1)} GB` : "";
  return `${m.id}  (${m.status}${est})`;
}

function fillSettings(o) {
  const llms = o.models.filter(m => m.type === "llm" || m.type === "vlm");
  for (const [id, def] of [["coder", o.options.defaults.coder], ["reviewer", o.options.defaults.reviewer]]) {
    const sel = $(id), want = store.get(id, def);
    sel.replaceChildren(...llms.map(m => h("option", { value: m.id, selected: m.id === want }, modelLabel(m))));
    if (!llms.length) sel.append(h("option", { value: "" }, "no LLM models - create one in LLM Inference Manager"));
  }
  $("rounds").value = store.get("rounds", o.options.defaults.rounds); $("rounds-out").value = $("rounds").value;
  $("retries").value = store.get("retries", o.options.defaults.retries ?? 2); $("retries-out").value = $("retries").value;
  $("use-reviewer").checked = store.get("useReviewer", true);
  const picked = store.get("tasks", o.options.tasks.map(t => t.id));
  $("task-list").replaceChildren(...o.options.tasks.map(t =>
    h("label", { class: "cds-checkbox", title: t.spec }, h("input", { type: "checkbox", value: t.id, checked: picked.includes(t.id) }), t.id)));
  syncSettings();
}

function syncSettings() {
  const rev = $("use-reviewer").checked;
  $("reviewer-item").hidden = !rev; $("rounds-item").hidden = !rev;
  $("rounds-out").value = $("rounds").value; $("retries-out").value = $("retries").value;
  store.set("retries", +$("retries").value);
  const ids = [...new Set([$("coder").value, rev ? $("reviewer").value : null].filter(Boolean))];
  const models = (S.options?.models || []).filter(m => ids.includes(m.id));
  const gb = models.reduce((s, m) => s + (m.estimate?.ok ? m.estimate.total : 0), 0) / 1024;
  $("vram-note").textContent = models.length ? `These models need ≈${gb.toFixed(1)} GB VRAM together. Unloaded ones are loaded automatically.` : "";
  store.set("coder", $("coder").value); store.set("reviewer", $("reviewer").value);
  store.set("rounds", +$("rounds").value); store.set("useReviewer", rev);
  store.set("tasks", [...document.querySelectorAll("#task-list input:checked")].map(i => i.value));
}

function readConfig() {
  return { coder: $("coder").value, reviewer: $("reviewer").value, rounds: +$("rounds").value,
    baseline: !$("use-reviewer").checked, retries: +$("retries").value,
    tasks: [...document.querySelectorAll("#task-list input:checked")].map(i => i.value) };
}

// ------------------------------------------------------------------ events -> state
function onEvent(ev) {
  const t = ev.task && S.tasks[ev.task];
  if (typeof ev.t === "number") { S.lastT = ev.t; S.lastAt = Date.now(); }  // server-side clock
  switch (ev.type) {
    case "run_start":
      Object.assign(S, { tasks: {}, order: ev.config.tasks, selected: ev.config.tasks[0], follow: true,
        calls: 0, tokens: 0, mode: ev.mode, working: null });
      for (const n of S.order) S.tasks[n] = { status: "pending", events: [], spec: "", row: null };
      $("notifications").replaceChildren();
      break;
    case "status":
      notify($("notifications"), "info", "Status:", ev.message, { id: "status" });
      break;
    case "task_start":
      t.status = "running"; t.spec = ev.spec;
      if (S.follow) S.selected = ev.task;
      document.querySelector('[data-nid="status"]')?.remove();
      break;
    case "working": S.working = ev; break;
    case "message": case "review":
      t.events.push(ev); S.calls++; S.tokens += ev.tokens || 0; S.working = null; break;
    case "tests": t.events.push(ev); S.working = null; break;
    case "retry": t.events.push(ev); break;
    case "warning":
      if (t) t.events.push(ev); else notify($("notifications"), "warning", "Warning:", ev.message);
      break;
    case "error":
      if (ev.transient) { notify($("notifications"), "error", "Connection:", ev.message, { id: "conn" }); return; }
      if (t) { t.events.push(ev); t.status = "error"; }
      else notify($("notifications"), "error", "Error:", ev.message, { closable: true });
      S.working = null;
      break;
    case "task_done":
      t.row = ev.row; t.status = ev.row.status === "error" ? "error" : "done"; S.working = null; break;
    case "run_done":
      S.working = null;
      document.querySelector('[data-nid="status"]')?.remove();
      if (ev.summary) notify($("notifications"), ev.summary.errors ? "warning" : "success", "Run finished:",
        `${ev.summary.passed}/${ev.summary.total} hidden tests (${ev.summary.pct}%) · ${ev.summary.llm_calls} LLM calls · ${fmtS(ev.summary.seconds)}` +
        (ev.summary.errors ? ` · ${ev.summary.errors} task(s) failed - see the timeline` : ""));
      loadHistory();
      break;
  }
  document.querySelector('[data-nid="conn"]')?.remove();  // any real event means we're connected again
  render();
}

// ------------------------------------------------------------------ rendering
function render() {
  renderKpis(); renderProgress(); renderTimeline(); renderResults();
}

function renderKpis() {
  const rows = Object.values(S.tasks);
  const tests = rows.flatMap(t => t.events.filter(e => e.type === "tests"));
  const passed = tests.reduce((s, e) => s + e.passed, 0), total = tests.reduce((s, e) => s + e.total, 0);
  $("k-tests").textContent = total ? `${Math.round(100 * passed / total)}%` : "–";
  $("k-tests-sub").textContent = total ? `${passed} of ${total} tests` : " ";
  const done = rows.filter(t => t.row);
  $("k-approved").textContent = S.mode === "baseline" ? "n/a" : done.length ? `${done.filter(t => t.row.approved).length}/${done.length}` : "–";
  $("k-approved-sub").textContent = S.mode === "baseline" ? "baseline run (no reviewer)" : "tasks approved";
  $("k-calls").textContent = S.calls || "–";
  $("k-tokens").textContent = S.tokens ? `${S.tokens.toLocaleString()} tokens generated` : " ";
  $("k-mode").textContent = S.mode ? `${S.mode} run` : " ";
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
    const sub = t.row ? `${t.row.passed}/${t.row.total} tests` : t.status === "running" ? (S.working?.task === n ? S.working.action : "working…") : t.status;
    return h("div", { class: `cds-progress__step ${t.status === "running" ? "current" : t.status === "done" ? "complete" : t.status}` + (S.selected === n ? " selected" : ""),
      role: "listitem", tabindex: 0, onclick: () => { S.selected = n; S.follow = t.status === "running"; render(); } },
      h("span", { class: "ico" }, ICON[t.status]), n, h("span", { class: "sub" }, sub));
  }));
}

function eventCard(ev) {
  const meta = [ev.ms ? fmtMs(ev.ms) : "", ev.tokens ? `${ev.tokens} tok` : ""].filter(Boolean).join(" · ");
  const head = (agent, title, extra = []) => h("div", { class: "event__head" },
    tag(agent, AGENT_COLOR[agent] || "gray"), h("span", { class: "event__title" }, title), ...extra,
    h("span", { class: "event__meta" }, [ev.model, meta].filter(Boolean).join(" · ")));

  if (ev.type === "message") {
    return h("div", { class: "event event--coder" },
      head("coder", ev.round === 0 ? "First draft" : `Revision after round ${ev.round}`),
      codeBlock(ev.content, { open: ev.round === 0 || isLastCode(ev), label: `${ev.content.split("\n").length} lines of Python` }));
  }
  if (ev.type === "review") {
    const verdictTag = ev.approved ? tag("approved", "green") : tag("changes requested", "red");
    return h("div", { class: "event event--reviewer" },
      head("reviewer", `Review · round ${ev.round}`, [verdictTag, ev.contradiction ? tag("verdict contradicted its issues", "warm") : null]),
      h("div", { class: "event__body" }, ev.summary),
      ev.issues.length ? h("div", { style: "margin-top:8px" }, ev.issues.map(i =>
        h("div", { class: "issue" }, h("div", {}, tag(i.severity, SEV_COLOR[i.severity])),
          h("div", {}, h("div", {}, i.problem), i.fix ? h("div", { class: "issue__fix" }, "Fix: ", i.fix) : null)))) : null);
  }
  if (ev.type === "tests") {
    return h("div", { class: "event event--grader" },
      head("grader", `Hidden tests · ${ev.passed}/${ev.total} passed`, [tag(ev.passed === ev.total ? "all pass" : `${ev.total - ev.passed} failing`, ev.passed === ev.total ? "green" : "red")]),
      h("div", {}, ev.results.map(r => h("div", { class: "test-row" },
        h("span", { class: r.ok ? "ok-ico" : "bad-ico" }, r.ok ? "✓" : "✕"), h("span", {}, r.test),
        r.ok ? null : h("span", { class: "err" }, r.error)))));
  }
  if (ev.type === "retry") return h("div", { class: "event event--retry" }, h("div", { class: "event__head" },
    tag(`retry ${ev.attempt}/${ev.limit - 1}`, "warm"), tag(ev.agent, AGENT_COLOR[ev.agent] || "gray"),
    h("span", { class: "event__title" }, `${ev.what}: answer unusable, asking again`), h("span", { class: "event__meta" }, ev.model)),
    h("div", { class: "label-01" }, ev.message));
  if (ev.type === "warning") return h("div", { class: "event event--warning" }, h("div", { class: "event__head" }, tag("warning", "warm"), h("span", { class: "event__title" }, ev.message)));
  if (ev.type === "error") return h("div", { class: "event event--error" }, h("div", { class: "event__head" }, tag("error", "red"), h("span", { class: "event__title" }, ev.message)),
    ev.trace ? h("details", { class: "code" }, h("summary", {}, "traceback"), h("pre", { class: "code-block" }, ev.trace)) : null);
  return h("div");
}

function isLastCode(ev) {
  const t = S.tasks[ev.task];
  return t.events.filter(e => e.type === "message").at(-1) === ev;
}

function renderTimeline() {
  const t = S.tasks[S.selected];
  $("empty").hidden = !!t; $("task-detail").hidden = !t;
  if (!t) return;
  $("task-title").textContent = S.selected;
  $("task-spec").textContent = t.spec || "waiting to start…";
  const cards = t.events.map(eventCard);
  if (S.running && S.working && S.working.task === S.selected)
    cards.push(h("div", { class: "working" }, h("span", { class: "cds-loading" }), tag(S.working.agent, AGENT_COLOR[S.working.agent] || "gray"),
      `${S.working.action}…`, h("span", { class: "event__meta" }, S.working.model)));
  // keep open/closed state of <details> across re-renders
  const open = [...$("timeline").querySelectorAll("details")].map(d => d.open);
  $("timeline").replaceChildren(...cards);
  $("timeline").querySelectorAll("details").forEach((d, i) => { if (i < open.length) d.open = open[i]; });
}

function renderResults() {
  const rows = S.order.map(n => S.tasks[n].row).filter(Boolean);
  const body = $("results").tBodies[0];
  if (!rows.length) return;
  body.replaceChildren(...rows.map(r => h("tr", {},
    h("td", {}, r.task),
    h("td", {}, tag(r.status, r.status === "ok" ? "green" : r.status === "error" ? "red" : "warm"), r.note ? h("div", { class: "helper" }, r.note) : null),
    h("td", { class: "num" }, `${r.passed}/${r.total}`),
    h("td", { class: "num" }, r.rounds), h("td", {}, S.mode === "baseline" ? "–" : r.approved ? "yes" : "no"),
    h("td", { class: "num" }, r.llm_calls ?? 0), h("td", { class: "num" }, fmtS(r.wall_seconds || 0)),
    h("td", {}, r.transcript ? h("a", { href: `/api/transcript/${encodeURIComponent(r.transcript)}`, target: "_blank" }, "open") : "–"))));
}

async function loadHistory() {
  try {
    const rows = await api("/api/history");
    const body = $("history").tBodies[0];
    if (!rows.length) { body.replaceChildren(h("tr", {}, h("td", { colspan: 8, class: "label-01" }, "No runs yet."))); return; }
    body.replaceChildren(...rows.map(r => h("tr", {},
      h("td", {}, r.time), h("td", {}, tag(r.mode, r.mode === "baseline" ? "gray" : "purple")),
      h("td", {}, r.coder), h("td", {}, r.reviewer || "–"), h("td", { class: "num" }, r.mode === "baseline" ? "–" : r.rounds),
      h("td", {}, h("div", { style: "display:flex;align-items:center;gap:8px" },
        h("div", { class: "bar", style: "width:120px" }, h("span", { style: `width:${r.pct}%` })), `${r.pct}% (${r.passed}/${r.total})`)),
      h("td", { class: "num" }, r.llm_calls), h("td", { class: "num" }, fmtS(r.seconds)))));
  } catch (e) { /* history is optional */ }
}

// ------------------------------------------------------------------ wiring
const runner = new Kit.Runner({
  onEvent,
  onState(running, config) {
    S.running = running;
    if (running && config) {  // show the settings of the run actually executing (e.g. after a reload)
      $("coder").value = config.coder; $("reviewer").value = config.reviewer;
      $("rounds").value = config.rounds; $("rounds-out").value = config.rounds;
      $("retries").value = config.retries ?? 2; $("retries-out").value = $("retries").value;
      $("use-reviewer").checked = !config.baseline;
      document.querySelectorAll("#task-list input").forEach(i => { i.checked = (config.tasks || []).includes(i.value); });
      $("reviewer-item").hidden = !!config.baseline; $("rounds-item").hidden = !!config.baseline;
    }
    $("run-btn").hidden = running; $("stop-btn").hidden = !running;
    document.querySelectorAll(".side-panel select, .side-panel input").forEach(el => el.disabled = running);
    $("app-dot").className = "status-dot " + (running ? "busy" : "ok");
    render();
  },
});

$("run-btn").addEventListener("click", async () => {
  const cfg = readConfig();
  if (!cfg.tasks.length) return notify($("notifications"), "warning", "Nothing to run:", "select at least one task.");
  if (!cfg.coder) return notify($("notifications"), "error", "No model:", "create an LLM model in LLM Inference Manager first.");
  try { await runner.start(cfg); }
  catch (e) { notify($("notifications"), "error", "Could not start:", e.message); }
});
$("stop-btn").addEventListener("click", () => runner.stop().catch(e => notify($("notifications"), "error", "Stop failed:", e.message)));
document.querySelector(".side-panel").addEventListener("change", syncSettings);
$("rounds").addEventListener("input", () => { $("rounds-out").value = $("rounds").value; });
$("retries").addEventListener("input", () => { $("retries-out").value = $("retries").value; });
setInterval(() => { if (S.running) updateClock(); }, 500);
setInterval(async () => { if (!S.running) { const o = await Kit.appStatus($("app-dot"), $("app-text")); if (o) S.options = o; } }, 5000);

(async function init() {
  const o = await Kit.appStatus($("app-dot"), $("app-text"));
  if (!o) return notify($("notifications"), "error", "Practice server offline:", "start it with  uv run python examples/multi_agent_coding/01_code_review/ui.py", { closable: false });
  S.options = o;
  if (o.app_error) notify($("notifications"), "error", "LLM Inference Manager:", o.app_error + " Then reload this page.");
  fillSettings(o);
  await runner.attach().catch(() => {});
  loadHistory();
})();
