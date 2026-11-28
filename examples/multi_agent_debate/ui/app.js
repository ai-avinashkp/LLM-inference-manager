/* Multi-agent debate page: chat view. */
const { h, api, notify, tag, fmtMs, fmtS } = Kit;
const $ = id => document.getElementById(id);
const COLORS = ["#0f62fe", "#d02670", "#009d9a", "#8a3ffc", "#ff832b", "#24a148"];
const MOD_COLOR = "#393939";
const SLIDERS = ["turns", "max-words", "searches", "retries"];

const S = { debates: [], selected: 0, follow: true, working: {}, running: false, options: null,
  lastT: null, lastAt: 0, calls: 0, colors: {}, roles: {}, names: [], topic: "", startWall: Date.now(),
  view: "chat", waCount: -1 };

const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem("ex3." + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("ex3." + k, JSON.stringify(v)); } catch { /* ignore */ } },
};

// ------------------------------------------------------------------ settings
function llmModels() { return (S.options?.models || []).filter(m => m.type === "llm" || m.type === "vlm"); }
function modelOptions(selected) {
  const ms = llmModels();
  const opts = ms.map(m => h("option", { value: m.id, selected: m.id === selected },
    `${m.id} (${m.status}${m.estimate?.ok ? ` · ≈${(m.estimate.total / 1024).toFixed(1)} GB` : ""})`));
  if (selected && !ms.some(m => m.id === selected)) opts.unshift(h("option", { value: selected, selected: true }, `${selected} (not created yet)`));
  return opts;
}

function renderPersonas(personas) {
  $("personas").replaceChildren(...personas.map((p, i) => h("details", { class: "persona-card" },
    h("summary", {}, h("span", { class: "avatar", style: `background:${COLORS[i % COLORS.length]};width:24px;height:24px;font-size:11px` }, p.name.slice(0, 2)),
      h("span", {}, h("b", {}, p.name), " · ", h("span", { class: "label-01" }, p.role))),
    h("input", { class: "cds-input", "data-k": "name", "data-i": i, value: p.name, "aria-label": "name" }),
    h("input", { class: "cds-input", "data-k": "role", "data-i": i, value: p.role, "aria-label": "role" }),
    h("textarea", { class: "cds-input", "data-k": "character", "data-i": i, rows: 3, "aria-label": "character" }, p.character),
    h("select", { class: "cds-select", "data-k": "model", "data-i": i, "aria-label": "model" }, modelOptions(p.model)))));
}

function readPersonas() {
  const out = [];
  document.querySelectorAll("#personas [data-k]").forEach(el => {
    const i = +el.dataset.i; out[i] = out[i] || {}; out[i][el.dataset.k] = el.value.trim();
  });
  return out.filter(p => p && p.name);
}

function fillSettings(o) {
  const d = o.options.defaults;
  $("topic").value = store.get("topic", d.topic);
  $("preset").replaceChildren(...o.options.presets.map(p => h("option", { value: p.id }, p.label)), h("option", { value: "custom" }, "Custom (edit personas below)"));
  $("preset").value = store.get("preset", "x4");
  renderPersonas(store.get("personas", d.personas));
  $("judge").replaceChildren(...modelOptions(store.get("judge", d.judge_model)));
  $("turns").value = store.get("turns", d.turns); $("max-words").value = store.get("max-words", d.max_words);
  $("searches").value = store.get("searches", d.search_budget); $("retries").value = store.get("retries", d.retries);
  $("sweep-on").checked = store.get("sweep-on", false); $("sweep").value = store.get("sweep", "1,2,3,4");
  $("free-vram").checked = store.get("free-vram", true);
  syncSettings();
}

function applyPreset(id) {
  const p = S.options.options.presets.find(x => x.id === id);
  if (!p) return;
  const ps = readPersonas().map((x, i) => ({ ...x, model: p.models[i % p.models.length] }));
  renderPersonas(ps);
  $("judge").replaceChildren(...modelOptions(p.judge));
}

function currentMode() {
  const p = S.options?.options.presets.find(x => x.id === $("preset").value);
  return p ? p.mode : store.get("custom-mode", "parallel");
}

function syncSettings() {
  for (const s of SLIDERS) $(s + "-out").value = $(s).value;
  $("sweep").disabled = !$("sweep-on").checked; $("turns").disabled = $("sweep-on").checked;
  const p = S.options?.options.presets.find(x => x.id === $("preset").value);
  $("preset-help").textContent = p ? (p.mode === "parallel"
    ? "Parallel: in each round all agents speak at once, answering what was said in the previous rounds."
    : "Sequential: agents speak one after another and see everything said before them.")
    : "Custom: models as chosen per persona below.";
  store.set("topic", $("topic").value); store.set("preset", $("preset").value); store.set("personas", readPersonas());
  store.set("judge", $("judge").value); store.set("turns", +$("turns").value); store.set("max-words", +$("max-words").value);
  store.set("searches", +$("searches").value); store.set("retries", +$("retries").value);
  store.set("sweep-on", $("sweep-on").checked); store.set("sweep", $("sweep").value); store.set("free-vram", $("free-vram").checked);
}

function readConfig() {
  return { topic: $("topic").value.trim(), mode: currentMode(), personas: readPersonas(), judge_model: $("judge").value,
    turns: +$("turns").value, max_words: +$("max-words").value, search_budget: +$("searches").value, retries: +$("retries").value,
    free_vram: $("free-vram").checked,
    sweep: $("sweep-on").checked ? $("sweep").value.split(",").map(x => parseInt(x, 10)).filter(x => x > 0) : [] };
}

function applyConfig(c) {
  $("topic").value = c.topic; renderPersonas(c.personas); $("judge").replaceChildren(...modelOptions(c.judge_model));
  $("turns").value = c.turns; $("max-words").value = c.max_words; $("searches").value = c.search_budget; $("retries").value = c.retries;
  $("sweep-on").checked = (c.sweep || []).length > 0; if (c.sweep?.length) $("sweep").value = c.sweep.join(",");
  $("free-vram").checked = !!c.free_vram;
  for (const s of SLIDERS) $(s + "-out").value = $(s).value;
}

// ------------------------------------------------------------------ events -> state
const OUTPUT_TYPES = new Set(["message", "notes", "closing", "verdict"]);

function onEvent(ev) {
  if (typeof ev.t === "number") { S.lastT = ev.t; S.lastAt = Date.now(); }
  const d = ev.debate !== undefined ? S.debates[ev.debate] : null;
  switch (ev.type) {
    case "run_start":
      S.debates = ev.plan.map((turns, i) => ({ idx: i, turns, events: [], sources: {}, verdict: null, row: null, status: "pending" }));
      S.selected = 0; S.follow = true; S.working = {}; S.calls = 0;
      S.colors = Object.fromEntries(ev.config.personas.map((p, i) => [p.name, COLORS[i % COLORS.length]]));
      S.colors.Moderator = MOD_COLOR;
      S.roles = Object.fromEntries(ev.config.personas.map(p => [p.name, p.role]));
      S.names = ev.config.personas.map(p => p.name);
      S.topic = ev.config.topic; S.startWall = Date.now() - (ev.t || 0) * 1000; S.waCount = -1;
      $("notifications").replaceChildren();
      break;
    case "status": notify($("notifications"), "info", "Status:", ev.message, { id: "status" }); break;
    case "debate_start":
      d.status = "running"; d.mode = ev.mode; d.events.push(ev);
      if (S.follow) S.selected = ev.debate;
      document.querySelector('[data-nid="status"]')?.remove();
      break;
    case "working": S.working[`${ev.debate}:${ev.agent}`] = ev; break;
    case "search": for (const r of ev.results) d.sources[r.id] = r; d.events.push(ev); break;
    case "error":
      if (ev.transient) { notify($("notifications"), "error", "Connection:", ev.message, { id: "conn" }); return; }
      if (d) d.events.push(ev); else notify($("notifications"), "error", "Error:", ev.message);
      break;
    case "warning": case "retry": case "notes": case "message": case "closing":
      if (!d) { notify($("notifications"), "warning", "Warning:", ev.message); break; }
      d.events.push(ev);
      if (OUTPUT_TYPES.has(ev.type)) { S.calls++; delete S.working[`${ev.debate}:${ev.agent}`]; }
      break;
    case "verdict": d.verdict = ev; S.calls++; delete S.working[`${ev.debate}:Moderator`]; break;
    case "debate_done": d.row = ev.row; d.status = "done";
      for (const k of Object.keys(S.working)) if (k.startsWith(`${ev.debate}:`)) delete S.working[k];
      break;
    case "run_done":
      S.working = {}; document.querySelector('[data-nid="status"]')?.remove();
      if (ev.summary?.rows?.length) {
        const r = ev.summary.rows;
        notify($("notifications"), "success", "Done:", r.length > 1
          ? `${r.length} debates · conclusions: ${r.map(x => `${x.turns} arg → ${x.answer}`).join(", ")}`
          : `conclusion: ${r[0].answer.toUpperCase()} (${r[0].confidence} confidence) · ${fmtS(ev.summary.seconds)}`);
      }
      loadHistory();
      break;
  }
  document.querySelector('[data-nid="conn"]')?.remove();
  render();
}

// ------------------------------------------------------------------ rendering
function render() { renderKpis(); renderTabs(); renderChat(); renderVerdict(); renderSources(); renderCompare(); renderWA(); }

// ------------------------------------------------------------------ view switcher (Chat / Analysis / History)
const VIEW_TITLES = { chat: "Debate chat", analysis: "Debate analysis", history: "History" };
function setView(v) {
  S.view = v;
  store.set("view", v);
  document.querySelectorAll(".cds-switcher button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.view === v)));
  for (const k of Object.keys(VIEW_TITLES)) $("view-" + k).hidden = k !== v;
  $("view-title").textContent = VIEW_TITLES[v];
  if (v === "history") loadHistory();
  if (v === "chat") { S.waCount = -1; renderWA(); }
}

// ------------------------------------------------------------------ WhatsApp-style group chat
const waClock = t => new Date(S.startWall + (t || 0) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

function waRich(text) {
  return text.split(/(@\w+|\[S\d+\])/g).map(p => /^@\w+$/.test(p) ? h("span", { class: "mention" }, p)
    : /^\[S\d+\]$/.test(p) ? h("span", { class: "wa-cite" }, p) : p);
}

function copyLabel(c) {
  if (!c) return null;
  const pct = Math.round(c.similarity * 100) + "%";
  return c.self ? `↪ Repeats own R${c.round} · ${pct}` : `↪ Same as ${c.agent} · R${c.round} · ${pct}`;
}

function waBubble(ev, first, kids, out = false) {
  const copied = ev.copied ? h("span", { class: "wa-copied", title: "Mostly copied from an earlier message" }, copyLabel(ev.copied)) : null;
  return h("div", { class: "wa-row" + (out ? " out" : "") + (first ? " first" : "") }, h("div", { class: "wa-bubble" + (copied ? " is-copy" : "") },
    out ? null : h("div", { class: "wa-sender", style: "color:" + (S.colors[ev.agent] || "#667781") },
      h("span", { class: "wa-sender__name" }, ev.agent, h("span", {}, "~ " + (S.roles[ev.agent] || ""))), copied),
    kids, h("span", { class: "wa-meta" }, waClock(ev.t), h("b", {}, "✓✓"))));
}

function waItems(d) {
  const out = [];
  let last = null, round = 0, closing = false, research = false;
  const sep = (cls, ...kids) => { out.push(h("div", { class: cls }, ...kids)); last = null; };
  for (const ev of d.events) {
    if (ev.type === "debate_start") {
      sep("wa-chip", "Debate started · " + ev.turns + " argument" + (ev.turns > 1 ? "s" : "") + " each · " + ev.mode);
      sep("wa-pill", "🔒 " + S.names.join(", ") + " and the Moderator joined. Everyone argues from their own character; nobody was given a side.");
    } else if (ev.type === "search") {
      if (!research) { sep("wa-chip", "Research"); research = true; }
      sep("wa-pill", h("details", {}, h("summary", {}, "🔎 " + ev.agent + " searched Wikipedia for “" + ev.query + "” · " + ev.results.length + " result(s)"),
        h("ul", {}, ev.results.map(r => h("li", {}, r.id + " " + r.title)))));
    } else if (ev.type === "notes") {
      sep("wa-pill", h("details", {}, h("summary", {}, "📝 " + ev.agent + " finished their research"),
        h("div", { style: "text-align:left;margin-top:4px" }, "Initial view: ", ev.initial_view)));
    } else if (ev.type === "message") {
      if (ev.round !== round) { round = ev.round; sep("wa-chip", "Round " + round + " of " + d.turns); }
      const kids = [];
      // Quote a reply only if the addressee had actually spoken before (round 1 openings have nothing to quote).
      const spokeBefore = d.events.slice(0, d.events.indexOf(ev)).some(e2 => e2.type === "message" && e2.agent === ev.addressing
        && (d.mode !== "parallel" || e2.round < ev.round));
      if (ev.rebuts && spokeBefore) kids.push(h("div", { class: "wa-quote", style: "--q:" + (S.colors[ev.addressing] || "#06cf9c") },
        h("b", {}, ev.addressing), h("span", {}, ev.rebuts.replace(/^@\w+[,:]?\s*/, ""))));
      kids.push(h("div", { class: "wa-text" }, waRich(ev.message)));
      if (ev.cites.length) kids.push(h("div", { class: "wa-attach" }, "📎 ", ev.cites.map(c => c + " " + ((d.sources[c] || {}).title || "")).join(" · ")));
      out.push(waBubble(ev, last !== ev.agent, kids)); last = ev.agent;
    } else if (ev.type === "closing") {
      if (!closing) { closing = true; sep("wa-chip", "Closing statements"); }
      out.push(waBubble(ev, last !== ev.agent, [
        h("div", {}, h("span", { class: "wa-badge" }, "📌 Final position"),
          h("span", { class: "wa-badge" }, ev.changed_mind ? "🔄 changed mind" : "✋ kept position"),
          h("span", { class: "wa-badge" }, ev.most_convincing === "nobody" ? "convinced by nobody" : "👏 " + ev.most_convincing)),
        h("div", { class: "wa-text" }, waRich(ev.final_position))])); last = ev.agent;
    } else if (ev.type === "retry") {
      sep("wa-pill warn", "⟳ " + ev.agent + " rewrote " + ev.what + ": " + ev.message.replace(/^.*?: /, "").slice(0, 90));
    } else if (ev.type === "warning" || ev.type === "error") {
      sep("wa-pill warn", "⚠️ " + ev.message.slice(0, 160));
    }
  }
  const v = d.verdict;
  if (v) {
    const icon = { yes: "✅", no: "❌", "it depends": "⚖️" }[v.answer] || "⚖️";
    sep("wa-chip", "Moderator's verdict");
    out.push(waBubble(v, true, [
      h("div", { class: "wa-sender", style: "color:#00a884" }, h("span", { class: "wa-sender__name" }, "Moderator", h("span", {}, "~ neutral judge"))),
      h("div", { class: "wa-verdict-title" }, icon + " Verdict: " + v.answer.toUpperCase() + " · " + v.confidence + " confidence"),
      h("div", { class: "wa-text" }, v.conclusion),
      v.consensus.length ? [h("div", { style: "margin-top:6px;font-weight:600" }, "🤝 Agreed"), h("ul", {}, v.consensus.map(c => h("li", {}, c)))] : null,
      v.disagreements.length ? [h("div", { style: "font-weight:600" }, "⚡ Still disputed"), h("ul", {}, v.disagreements.map(c => h("li", {}, c)))] : null,
      h("div", {}, "🏆 Strongest argument: ", h("b", { style: "color:" + (S.colors[v.strongest_argument.agent] || "inherit") }, v.strongest_argument.agent),
        " — ", v.strongest_argument.why)], true));
  }
  if (S.running) for (const w of Object.values(S.working).filter(w => w.debate === d.idx)) {
    const mod = w.agent === "Moderator";
    out.push(h("div", { class: "wa-row" + (mod ? " out" : "") + " first" }, h("div", { class: "wa-bubble", title: w.action },
      h("div", { class: "wa-sender", style: "color:" + (S.colors[w.agent] || "#00a884") }, w.agent),
      h("span", { class: "wa-typing" }, h("i"), h("i"), h("i")))));
  }
  return out;
}

function renderWA() {
  if (S.view !== "chat") return;
  const d = S.debates[S.selected];
  const box = $("wa-messages");
  if (!d) return;
  $("wa-title").textContent = S.topic + (S.debates.length > 1 ? "  ·  " + d.turns + " argument" + (d.turns > 1 ? "s" : "") + " each" : "");
  const typing = S.running ? Object.values(S.working).filter(w => w.debate === d.idx).map(w => w.agent) : [];
  $("wa-sub").textContent = typing.length ? typing.join(", ") + (typing.length > 1 ? " are" : " is") + " typing…" : [...S.names, "Moderator"].join(", ");
  $("wa-sub").className = "wa-head__sub" + (typing.length ? " typing" : "");
  const near = box.scrollHeight - box.scrollTop - box.clientHeight < 160;
  const open = [...box.querySelectorAll("details")].map(x => x.open);
  box.replaceChildren(...waItems(d));
  box.querySelectorAll("details").forEach((x, i) => { if (i < open.length) x.open = open[i]; });
  const count = d.events.length + typing.length + (d.verdict ? 1 : 0);
  if (S.waCount === -1 || (near && count !== S.waCount)) box.scrollTop = box.scrollHeight;
  S.waCount = count;
}

function renderKpis() {
  const d = S.debates[S.selected];
  const msgs = d ? d.events.filter(e => e.type === "message") : [];
  const v = d?.verdict;
  $("k-answer").textContent = v ? v.answer : "–";
  $("k-conf").textContent = v ? `${v.confidence} confidence` : " ";
  $("k-msgs").textContent = d ? `${msgs.length}` : "–";
  $("k-words").textContent = msgs.length ? `${msgs.reduce((s, m) => s + m.message.split(/\s+/).length, 0)} words` : " ";
  $("k-cites").textContent = d ? msgs.reduce((s, m) => s + m.cites.length, 0) : "–";
  $("k-sources").textContent = d ? `${Object.keys(d.sources).length} sources found` : " ";
  const closings = d ? d.events.filter(e => e.type === "closing") : [];
  $("k-minds").textContent = closings.length ? `${closings.filter(c => c.changed_mind).length}/${closings.length}` : "–";
  const retries = d ? d.events.filter(e => e.type === "retry").length : 0;
  const fixes = msgs.filter(m => m.fixed).length;
  $("k-retries").textContent = d ? `${retries} · ${fixes}` : "–";
  $("k-calls").textContent = S.calls ? `${S.calls} LLM replies` : " ";
  updateClock();
}

function updateClock() {
  if (S.lastT === null) return;
  $("k-time").textContent = fmtS(S.lastT + (S.running ? (Date.now() - S.lastAt) / 1000 : 0));
}

function renderTabs() {
  if (S.debates.length <= 1) { $("debates").replaceChildren(); return; }
  const ICON = { pending: "○", running: "◐", done: "●" };
  $("debates").replaceChildren(...S.debates.map(d => h("div", {
    class: `cds-progress__step ${d.status === "running" ? "current" : d.status === "done" ? "complete" : ""}` + (S.selected === d.idx ? " selected" : ""),
    role: "tab", tabindex: 0, onclick: () => { S.selected = d.idx; S.follow = d.status === "running"; S.waCount = -1; render(); } },
    h("span", { class: "ico" }, ICON[d.status]), `${d.turns} argument${d.turns > 1 ? "s" : ""} / agent`,
    h("span", { class: "sub" }, d.verdict ? `${d.verdict.answer} · ${d.verdict.confidence}` : d.status))));
}

function avatar(name) {
  return h("div", { class: "avatar", style: `background:${S.colors[name] || "#6f6f6f"}`, "aria-hidden": "true" }, name.slice(0, 2));
}

/* @mentions and [S#] citations become highlighted spans / links - built from text nodes, never innerHTML */
function richText(text, dIdx) {
  const parts = text.split(/(@\w+|\[S\d+\])/g);
  return parts.map(p => {
    if (/^@\w+$/.test(p)) return h("span", { class: "mention" }, p);
    const m = p.match(/^\[(S\d+)\]$/);
    if (m) return h("a", { class: "cite", href: `#src-${dIdx}-${m[1]}` }, p);
    return p;
  });
}

function bubble(ev, dIdx, extra) {
  const meta = [ev.model, ev.ms ? fmtMs(ev.ms) : "", ev.tokens ? `${ev.tokens} tok` : ""].filter(Boolean).join(" · ");
  return h("div", { class: "chat-row" }, avatar(ev.agent),
    h("div", { class: "bubble", style: `--bubble:${S.colors[ev.agent] || "#6f6f6f"}` }, extra(meta)));
}

function chatItem(ev, d) {
  switch (ev.type) {
    case "search": {
      const list = ev.results.map(r => h("li", {}, h("a", { class: "cite", href: `#src-${d.idx}-${r.id}` }, `[${r.id}]`), " ", r.title));
      return h("div", { class: "sys-line" }, "🔎", h("b", {}, ev.agent), `searched Wikipedia for “${ev.query}”`,
        ev.error ? tag(ev.error, "red") : h("details", {}, h("summary", {}, `${ev.results.length} result(s)`), h("ul", {}, list)));
    }
    case "notes":
      return h("div", { class: "sys-line" }, "📝", h("details", {}, h("summary", {}, `${ev.agent}'s private research notes`),
        h("div", { class: "label-01", style: "margin-top:4px" }, "Initial view: ", ev.initial_view),
        h("ul", {}, ev.key_points.map(k => h("li", { class: "label-01" }, richText(k, d.idx))))));
    case "message":
      return bubble(ev, d.idx, meta => [
        h("div", { class: "bubble__head" }, h("span", { class: "bubble__name" }, ev.agent), h("span", { class: "bubble__role" }, ev.role),
          h("span", { class: "bubble__to" }, `→ @${ev.addressing}`), ev.fixed ? tag("fixed by moderator", "warm") : null,
          h("span", { class: "bubble__meta" }, meta),
          ev.copied ? tag(copyLabel(ev.copied), "red") : null),
        ev.rebuts ? h("div", { class: "bubble__rebuts" }, `rebuts: ${ev.rebuts}`) : null,
        h("div", { class: "bubble__text" }, richText(ev.message, d.idx)),
        ev.stance ? h("div", { class: "bubble__stance" }, `stance: ${ev.stance}`) : null]);
    case "closing":
      return bubble(ev, d.idx, meta => [
        h("div", { class: "bubble__head" }, h("span", { class: "bubble__name" }, ev.agent), h("span", { class: "bubble__role" }, "closing statement"),
          ev.changed_mind ? tag("changed mind", "purple") : tag("kept position", "gray"),
          ev.most_convincing !== "nobody" ? tag(`most convincing: ${ev.most_convincing}`, "teal") : tag("convinced by nobody", "warm"),
          h("span", { class: "bubble__meta" }, meta)),
        h("div", { class: "bubble__text" }, ev.final_position),
        ev.why ? h("div", { class: "bubble__stance" }, ev.why) : null]);
    case "retry":
      return h("div", { class: "sys-line" }, tag(`retry ${ev.attempt}/${ev.limit - 1}`, "warm"), h("b", {}, ev.agent), `${ev.what}: ${ev.message}`);
    case "warning":
      return h("div", { class: "sys-line" }, tag("warning", "warm"), ev.message);
    case "error":
      return h("div", { class: "sys-line" }, tag("error", "red"), ev.message);
  }
  return null;
}

function renderChat() {
  const d = S.debates[S.selected];
  $("empty").hidden = !!d; $("debate-view").hidden = !d;
  if (!d) return;
  const items = [];
  let lastRound = 0, closingShown = false, researchShown = false;
  for (const ev of d.events) {
    if (!researchShown && (ev.type === "search" || ev.type === "notes")) { items.push(h("div", { class: "round-divider" }, "Research")); researchShown = true; }
    if (ev.type === "message" && ev.round !== lastRound) { lastRound = ev.round; items.push(h("div", { class: "round-divider" }, `Round ${ev.round} of ${d.turns}`)); }
    if (ev.type === "closing" && !closingShown) { closingShown = true; items.push(h("div", { class: "round-divider" }, "Closing statements")); }
    const it = chatItem(ev, d);
    if (it) items.push(it);
  }
  if (S.running) for (const w of Object.values(S.working).filter(w => w.debate === d.idx))
    items.push(h("div", { class: "typing" }, h("span", { class: "cds-loading" }), h("b", {}, w.agent), `is ${w.action}…`));
  if (!items.length) items.push(h("div", { class: "label-01" }, "Waiting for the agents…"));
  const chat = $("chat");
  // Auto-follow only when the Analysis view is actually on screen and the user is already at its end.
  // (While hidden, its rect is 0 and looked like "at bottom", so the whole page jumped on every update.)
  const visible = S.view === "analysis" && chat.offsetParent !== null;
  const atBottom = visible && chat.getBoundingClientRect().bottom <= window.innerHeight + 80;
  const open = [...chat.querySelectorAll("details")].map(x => x.open);
  chat.replaceChildren(...items);
  chat.querySelectorAll("details").forEach((x, i) => { if (i < open.length) x.open = open[i]; });
  if (S.running && S.follow && atBottom) window.scrollTo({ top: document.body.scrollHeight });
}

function renderVerdict() {
  const d = S.debates[S.selected];
  const v = d?.verdict;
  if (!v) { $("verdict").replaceChildren(); return; }
  const color = { yes: "green", no: "red", "it depends": "purple" }[v.answer] || "gray";
  $("verdict").replaceChildren(h("div", { class: "verdict" },
    h("div", { style: "display:flex;gap:8px;align-items:center;flex-wrap:wrap" }, avatar("Moderator"),
      h("div", {}, h("div", { class: "label-01" }, "Final conclusion of the moderator"), h("div", { class: "label-01" }, v.model)),
      tag(`${v.confidence} confidence`, "gray")),
    h("div", { class: "verdict__answer" }, tag(v.answer, color), " "),
    h("p", { class: "bubble__text", style: "font-size:16px" }, v.conclusion),
    h("div", { class: "verdict__grid" },
      h("div", {}, h("b", {}, "Consensus"), h("ul", {}, v.consensus.map(c => h("li", {}, c)))),
      h("div", {}, h("b", {}, "Still disputed"), h("ul", {}, v.disagreements.map(c => h("li", {}, c)))),
      h("div", {}, h("b", {}, "Strongest argument"), h("p", {}, tag(v.strongest_argument.agent, "blue"), " ", v.strongest_argument.why))),
    h("details", { class: "code", style: "margin-top:16px" }, h("summary", {}, "Moderator's summary of the debate"), h("p", {}, v.summary))));
}

function renderSources() {
  const d = S.debates[S.selected];
  const src = d ? Object.values(d.sources) : [];
  if (!src.length) { $("sources").replaceChildren(h("div", { class: "label-01" }, "No sources yet.")); return; }
  $("sources").replaceChildren(...src.sort((a, b) => +a.id.slice(1) - +b.id.slice(1)).map(s => h("div", { class: "source", id: `src-${d.idx}-${s.id}` },
    h("b", {}, `[${s.id}] `), /^https?:\/\//.test(s.url) ? h("a", { href: s.url, target: "_blank", rel: "noopener noreferrer" }, s.title) : s.title,
    h("span", { class: "label-01" }, ` · found by ${s.found_by}`), h("div", { class: "label-01" }, s.snippet))));
}

function renderCompare() {
  const rows = S.debates.map(d => d.row).filter(Boolean);
  if (!rows.length) {  // a new run starts clean: never show the previous run's rows
    $("compare").tBodies[0].replaceChildren(h("tr", {}, h("td", { colspan: 13, class: "label-01" },
      S.running ? "Waiting for the first debate to finish…" : "Run a debate, or a sweep, to compare.")));
    return;
  }
  const color = a => ({ yes: "green", no: "red", "it depends": "purple" }[a] || "gray");
  $("compare").tBodies[0].replaceChildren(...rows.map(r => h("tr", {},
    h("td", { class: "num" }, r.turns), h("td", {}, tag(r.answer, color(r.answer))), h("td", {}, r.confidence),
    h("td", { class: "num" }, r.consensus), h("td", { class: "num" }, r.disagreements), h("td", { class: "num" }, r.words),
    h("td", { class: "num" }, r.citations), h("td", { class: "num" }, r.mind_changes), h("td", {}, r.strongest),
    h("td", { class: "num" }, `${r.retries} / ${r.rule_fixes}`), h("td", { class: "num" }, r.copies ?? 0),
    h("td", { class: "num" }, fmtS(r.seconds)),
    h("td", {}, r.transcript ? h("a", { href: `/api/transcript/${encodeURIComponent(r.transcript)}`, target: "_blank" }, "open") : "–"))));
}

async function loadHistory() {
  try {
    const rows = await api("/api/history?limit=40");
    const body = $("history").tBodies[0];
    if (!rows.length) { body.replaceChildren(h("tr", {}, h("td", { colspan: 9, class: "label-01" }, "No debates yet."))); return; }
    const color = a => ({ yes: "green", no: "red", "it depends": "purple" }[a] || "gray");
    body.replaceChildren(...rows.map(r => h("tr", {},
      h("td", {}, r.time), h("td", { title: r.topic }, r.topic.length > 60 ? r.topic.slice(0, 58) + "…" : r.topic),
      h("td", {}, r.mode), h("td", {}, (r.models || []).join(", ")), h("td", { class: "num" }, r.turns),
      h("td", {}, tag(r.answer, color(r.answer))), h("td", {}, r.confidence), h("td", { class: "num" }, r.mind_changes),
      h("td", { class: "num" }, fmtS(r.seconds)))));
  } catch { /* optional */ }
}

// ------------------------------------------------------------------ wiring
const runner = new Kit.Runner({
  onEvent,
  onState(running, config) {
    S.running = running;
    if (running && config) applyConfig(config);
    $("run-btn").hidden = running; $("stop-btn").hidden = !running;
    document.querySelectorAll(".side-panel select, .side-panel input, .side-panel textarea").forEach(el => el.disabled = running);
    if (!running) syncSettings();
    $("app-dot").className = "status-dot " + (running ? "busy" : "ok");
    render();
  },
});

document.querySelectorAll(".cds-switcher button").forEach(b => b.addEventListener("click", () => setView(b.dataset.view)));

$("run-btn").addEventListener("click", async () => {
  const cfg = readConfig();
  if (cfg.topic.length < 10) return notify($("notifications"), "warning", "Topic:", "write a debatable question (at least a few words).");
  if (cfg.personas.length < 2) return notify($("notifications"), "warning", "Personas:", "at least two personas need a name and a model.");
  if ($("sweep-on").checked && !cfg.sweep.length) return notify($("notifications"), "warning", "Sweep:", "enter turn limits like 1,2,3.");
  try { await runner.start(cfg); } catch (e) { notify($("notifications"), "error", "Could not start:", e.message); }
});
$("stop-btn").addEventListener("click", () => runner.stop().catch(e => notify($("notifications"), "error", "Stop failed:", e.message)));
$("preset").addEventListener("change", () => { applyPreset($("preset").value); syncSettings(); });
document.querySelector(".side-panel").addEventListener("change", e => {
  if (e.target.dataset?.k === "model") $("preset").value = "custom";
  if (e.target.dataset?.k === "name" || e.target.dataset?.k === "role") renderPersonas(readPersonas());
  syncSettings();
});
for (const s of SLIDERS) $(s).addEventListener("input", () => { $(s + "-out").value = $(s).value; });
setInterval(() => { if (S.running) updateClock(); }, 500);
setInterval(async () => { if (!S.running) { const o = await Kit.appStatus($("app-dot"), $("app-text")); if (o) S.options = o; } }, 5000);

(async function init() {
  const o = await Kit.appStatus($("app-dot"), $("app-text"));
  if (!o) return notify($("notifications"), "error", "Practice server offline:", "start it with  uv run python examples/multi_agent_debate/ui.py", { closable: false });
  S.options = o;
  if (o.app_error) notify($("notifications"), "error", "LLM Inference Manager:", o.app_error + " Then reload this page.");
  fillSettings(o);
  setView(store.get("view", "chat"));
  await runner.attach().catch(() => {});
  loadHistory();
})();
