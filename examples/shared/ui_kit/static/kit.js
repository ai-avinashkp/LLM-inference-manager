/* Practice UI kit: tiny helpers shared by every exercise page (no framework, no build). */
const Kit = (() => {
  async function api(path, { method = "GET", body } = {}) {
    const init = { method, headers: {} };
    if (body !== undefined) { init.headers["Content-Type"] = "application/json"; init.body = JSON.stringify(body); }
    let r;
    try { r = await fetch(path, init); }
    catch (e) { throw new Error("practice server not reachable - is the ui.py window still running?"); }
    let data = null;
    try { data = await r.json(); } catch { /* not json */ }
    if (!r.ok) throw new Error((data && (data.detail || data.message)) || `HTTP ${r.status}`);
    return data;
  }

  /* h("div", {class: "x", onclick: fn}, "text", child, [children]) - text is always escaped */
  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else if (k === "class") el.className = v;
      else if (k === "dataset") Object.assign(el.dataset, v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    const add = c => {
      if (c === undefined || c === null || c === false) return;
      if (Array.isArray(c)) c.forEach(add);
      else el.append(c instanceof Node ? c : document.createTextNode(String(c)));
    };
    children.forEach(add);
    return el;
  }

  function notify(container, kind, title, message, { closable = true, id } = {}) {
    if (id) container.querySelector(`[data-nid="${id}"]`)?.remove();
    const n = h("div", { class: `cds-notification cds-notification--${kind}`, role: kind === "error" ? "alert" : "status", dataset: id ? { nid: id } : undefined },
      h("div", {}, h("span", { class: "cds-notification__title" }, title), message),
      closable ? h("button", { class: "cds-notification__close", "aria-label": "close", onclick: () => n.remove() }, "✕") : null);
    container.prepend(n);
    return n;
  }

  const tag = (text, color = "gray") => h("span", { class: `cds-tag cds-tag--${color}` }, text);
  const fmtMs = ms => ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`;
  const fmtS = s => s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${(+s).toFixed(1)}s`;
  const codeBlock = (code, { open = true, label = "code" } = {}) =>
    h("details", { class: "code", open }, h("summary", {}, label), h("pre", { class: "code-block" }, h("code", {}, code)));

  /* Start / stop / poll a run on the exercise server; survives page reloads. */
  class Runner {
    constructor({ onEvent, onState }) { this.onEvent = onEvent; this.onState = onState; this.seq = 0; this.running = false; this.timer = null; }
    async attach() {               // replay the current/last run after a reload
      const d = await api("/api/run?after=0");
      if (!d.id) return;
      this.seq = 0; this._handle(d);
      if (!d.done) this._loop();
    }
    async start(config) {
      await api("/api/run", { method: "POST", body: config });
      this.seq = 0; this.running = true; this.onState(true, config); this._loop();
    }
    async stop() { await api("/api/stop", { method: "POST" }); }
    _handle(d) {
      for (const ev of d.events) { this.onEvent(ev); this.seq = ev.seq; }
      const running = !d.done;
      if (running !== this.running) { this.running = running; this.onState(running, d.config); }
    }
    _loop() {
      clearTimeout(this.timer);
      const tick = async () => {
        try { const d = await api(`/api/run?after=${this.seq}`); this._handle(d); if (d.done) return; }
        catch (e) { this.onEvent({ type: "error", message: e.message, seq: this.seq, transient: true }); }
        this.timer = setTimeout(tick, 600);
      };
      tick();
    }
  }

  async function appStatus(dotEl, textEl) {
    try {
      const o = await api("/api/options");
      dotEl.className = "status-dot " + (o.app_error ? "bad" : "ok");
      textEl.textContent = o.app_error ? "LLM Inference Manager offline" : `LLM Inference Manager · ${o.models.filter(m => m.status === "loaded").length} loaded`;
      return o;
    } catch (e) { dotEl.className = "status-dot bad"; textEl.textContent = "practice server offline"; return null; }
  }

  return { api, h, notify, tag, fmtMs, fmtS, codeBlock, Runner, appStatus };
})();
