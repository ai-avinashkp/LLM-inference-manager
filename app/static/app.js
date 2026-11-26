/* llamaServe UI (Alpine.js component) */

async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: {} };
  if (opts.body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.body);
  }
  const r = await fetch(path, init);
  let data = null;
  try { data = await r.json(); } catch { /* empty */ }
  if (!r.ok) {
    const d = data && data.detail;
    const msg = typeof d === "string" ? d : Array.isArray(d) ? d.map(x => x.msg || x).join("; ") : `HTTP ${r.status}`;
    throw new Error(msg);
  }
  return data;
}

const emptyDraft = () => ({ id: "", type: "llm", model_path: "", mmproj_path: "", args: {}, extra_args: "", load_on_startup: false, notes: "" });

function llamaServe() {
  return {
    tabs: [
      { id: "dashboard", label: "Dashboard" },
      { id: "library", label: "Library" },
      { id: "logs", label: "Logs" },
      { id: "settings", label: "Settings" },
    ],
    tab: "dashboard",
    meta: { model_types: {}, presets: [], common_fields: {}, locked: {} },
    settings: {}, sform: {},
    router: {}, gpu: { gpus: [] }, llama: {},
    models: [], library: [], libraryMs: 0,
    catalogArgs: [], catalogMap: {},
    busy: { router: false, save: false, settings: false }, tests: {},
    toast: { msg: "", kind: "" },
    // editor
    draft: emptyDraft(), original: null, oldId: null, pv: {}, pvTab: "cmd", presetId: "", flagQuery: "",
    // confirmation dialog
    dlg: { open: false, kind: "info", title: "", message: "", changes: [], notes: [], confirmText: "OK", cancelText: "Cancel", resolve: null },
    // logs
    logLines: [], logSeq: 0, logSrc: "", logSources: [], logFollow: true, logFilter: "",

    async init() {
      this.meta = await api("/api/meta");
      await Promise.all([this.loadSettings(), this.loadCatalog(), this.refresh(), this.loadLibrary()]);
      setInterval(() => this.refresh(), 2000);
      setInterval(() => { if (this.tab === "logs") this.pollLogs(); }, 1000);
      let t = null;
      this.$watch("draft", () => {
        if (this.tab !== "editor") return;
        clearTimeout(t);
        t = setTimeout(() => this.preview(), 250);
      });
      const saved = (() => { try { return localStorage.getItem("ls.tab"); } catch { return null; } })();
      if (saved && saved !== "editor") this.tab = saved;
      // deep links: #library, #logs, #settings, #edit/<id>, #new
      const h = decodeURIComponent(location.hash.slice(1));
      if (h.startsWith("edit/")) this.editProfile(h.slice(5));
      else if (h === "new") this.newProfile();
      else if (this.tabs.some(t => t.id === h)) this.go(h);
    },

    async go(t, { force = false } = {}) {
      if (!force && this.tab === "editor" && t !== "editor" && this.isDirty()) {
        const ok = await this.ask({
          kind: "warning", title: "Discard unsaved changes?",
          message: `Your edits to "${this.draft.id || "the new model"}" have not been saved.`,
          changes: this.profileDiff(this.original, this.draft),
          notes: [{ kind: "info", text: "Nothing has been sent to the router yet; leaving now just throws the draft away." }],
          confirmText: "Discard changes", cancelText: "Keep editing", danger: true,
        });
        if (!ok) return;
      }
      this.tab = t;
      try { localStorage.setItem("ls.tab", t); } catch { /* ignore */ }
      if (t === "logs") this.pollLogs();
      if (t === "library") this.loadLibrary();
      if (t === "settings") this.resetSform();
    },

    // ------------------------------------------------------------ confirmation dialog
    /** Show a modal; resolves true on confirm. opts: kind (info|warning|danger), title, message,
     *  changes [{field, from, to}], notes [{kind, text}], confirmText, cancelText, danger */
    ask(opts) {
      if (this.dlg.resolve) this.dlg.resolve(false);
      return new Promise(resolve => {
        this.dlg = { open: true, kind: "info", message: "", changes: [], notes: [], confirmText: "OK",
          cancelText: "Cancel", danger: false, ...opts, resolve };
        this.$nextTick(() => this.$refs.dlgConfirm && this.$refs.dlgConfirm.focus());
      });
    },
    closeDlg(result) {
      const r = this.dlg.resolve;
      this.dlg = { ...this.dlg, open: false, resolve: null };
      if (r) r(result);
    },
    fmtVal(v) {
      if (v === undefined || v === null || v === "") return "—";
      if (v === true) return "on";
      if (v === false) return "off";
      const s = String(v);
      return s.length > 70 ? "…" + s.slice(-68) : s;
    },
    profileDiff(a, b) {
      if (!b) return [];
      a = a || { args: {} };
      const out = [];
      const labels = { id: "name", type: "type", model_path: "model file", mmproj_path: "mmproj", load_on_startup: "autostart",
        extra_args: "raw extra args", notes: "notes" };
      for (const [k, label] of Object.entries(labels)) {
        if (String(a[k] ?? "") !== String(b[k] ?? "")) out.push({ field: label, from: a[k], to: b[k] });
      }
      const keys = new Set([...Object.keys(a.args || {}), ...Object.keys(b.args || {})]);
      for (const k of keys) {
        const x = (a.args || {})[k], y = (b.args || {})[k];
        if (String(x ?? "") !== String(y ?? "")) out.push({ field: "--" + k, from: x, to: y });
      }
      return out;
    },
    isDirty() { return this.original !== null && this.profileDiff(this.original, this.draft).length > 0; },
    modelOf(id) { return this.models.find(m => m.id === id); },
    isLive(id) { const m = this.modelOf(id); return !!m && ["loaded", "loading", "sleeping"].includes(m.status); },
    liveModels() { return this.models.filter(m => ["loaded", "loading", "sleeping"].includes(m.status)); },
    vramNote(est, extraFree = 0) {
      if (!est || !est.ok || !this.gpuTotal()) return null;
      const free = this.gpuFree() + extraFree;
      const reserve = this.settings.vram_reserve_mb || 0;
      if (est.total + reserve > free) return { kind: "warning", text: `Needs ≈${this.mb(est.total)} VRAM (+${this.mb(reserve)} safety reserve) but only ${this.mb(free)} is free. It will spill into system RAM (much slower), or llama.cpp will shrink the context / offload layers to CPU.` };
      return { kind: "info", text: `Needs ≈${this.mb(est.total)} VRAM; ${this.mb(free)} is free.` };
    },

    notify(msg, kind = "ok") {
      this.toast = { msg, kind };
      clearTimeout(this._tt);
      this._tt = setTimeout(() => (this.toast.msg = ""), kind === "err" ? 7000 : 3000);
    },

    // ------------------------------------------------------------ data
    async refresh() {
      if (this._refreshing) return;  // never stack polls if the backend/router is slow
      this._refreshing = true;
      try {
        const [st, models] = await Promise.all([api("/api/state"), api("/api/models")]);
        this.router = st.router; this.gpu = st.gpu; this.llama = st.llama;
        this.models = models;
      } catch (e) { this.router = { ...this.router, running: false, last_error: "llamaServe backend not reachable" }; }
      finally { this._refreshing = false; }
    },
    async loadSettings() { this.settings = await api("/api/settings"); this.resetSform(); },
    resetSform() { this.sform = { ...this.settings, model_dirs_text: (this.settings.model_dirs || []).join("\n") }; },
    async loadCatalog() {
      const c = await api("/api/catalog");
      this.catalogArgs = c.args || [];
      const map = {};
      for (const a of this.catalogArgs) {
        map[a.key] = a;
        for (const n of [...a.names, ...a.neg_names]) { const k = n.replace(/^-+/, ""); if (!map[k]) map[k] = a; }
      }
      this.catalogMap = map;
    },
    async loadLibrary() {
      try { const d = await api("/api/library"); this.library = d.files; this.libraryMs = d.scan_ms; }
      catch (e) { this.notify(e.message, "err"); }
    },

    // ------------------------------------------------------------ router / models
    async routerAction(action) {
      if (action === "stop" || action === "restart") {
        const live = this.liveModels().map(m => m.id);
        const notes = [];
        if (live.length) notes.push({ kind: "warning", text: `${live.length} loaded model(s) will be unloaded: ${live.join(", ")}. Requests in progress will fail.` });
        else notes.push({ kind: "info", text: "No models are loaded right now." });
        if (action === "stop") notes.push({ kind: "info", text: `Clients using ${this.router.base_url} get "connection refused" until the router is started again.` });
        else {
          const pending = this.router.restart_needed || [];
          if (pending.length) notes.push({ kind: "info", text: `Applies changed settings: ${pending.join(", ")}.` });
          notes.push({ kind: "info", text: "Models marked autostart load again automatically; others stay unloaded until loaded or requested." });
        }
        const ok = await this.ask({
          kind: live.length ? "warning" : "info",
          title: action === "stop" ? "Stop the router?" : "Restart the router?",
          message: action === "stop" ? "This stops llama-server and every model it is serving." : "The router stops and starts again with the current settings.",
          notes, confirmText: action === "stop" ? "Stop router" : "Restart router", danger: action === "stop" && live.length > 0,
        });
        if (!ok) return;
      }
      this.busy.router = true;
      try { this.router = await api(`/api/router/${action}`, { method: "POST" }); this.notify(`Router: ${action} ok`); }
      catch (e) { this.notify(e.message, "err"); }
      finally { this.busy.router = false; this.refresh(); }
    },
    async loadModel(m) {
      const vn = this.vramNote(m.estimate);
      if (vn && vn.kind === "warning") {
        const live = this.liveModels();
        const ok = await this.ask({
          kind: "warning", title: `Load ${m.id}? It may not fit in VRAM`, message: vn.text,
          changes: live.map(x => ({ field: x.id, from: "loaded", to: x.estimate && x.estimate.ok ? "≈" + this.mb(x.estimate.total) : "?" })),
          notes: [
            { kind: "info", text: "Tip: unload one of the models listed above first, or use the 'Low VRAM' / 'Partial offload' preset for this model." },
            ...(this.settings.models_max && live.length >= this.settings.models_max
              ? [{ kind: "info", text: `Max ${this.settings.models_max} models: the least recently used one will be unloaded automatically.` }] : []),
          ],
          confirmText: "Load anyway",
        });
        if (!ok) return;
      }
      await this.enqueueLoad(m, !!(vn && vn.kind === "warning"));
    },
    async enqueueLoad(m, force = false) {
      this.busy[m.id] = true;
      try {
        const r = await api(`/api/models/${encodeURIComponent(m.id)}/load?force=${force}`, { method: "POST" });
        if (r.queued > 1) this.notify(`${m.id} queued (#${r.queued}) - models load one at a time`);
      }
      catch (e) { this.notify(e.message, "err"); }
      finally { this.busy[m.id] = false; this.refresh(); }
    },
    async loadAnyway(m) {
      const ok = await this.ask({
        kind: "warning", title: `Force-load ${m.id}?`, message: m.queue.message,
        notes: [{ kind: "warning", text: "If VRAM overflows, Windows moves the overflow to system RAM: everything on the GPU (all loaded models) gets much slower. With 'Prefer No Sysmem Fallback' set in the NVIDIA control panel, the load fails instead." }],
        confirmText: "Load anyway",
      });
      if (ok) this.enqueueLoad(m, true);
    },
    async cancelLoad(m) {
      try { await api(`/api/models/${encodeURIComponent(m.id)}/cancel`, { method: "POST" }); this.notify(`Cancelled ${m.id}`); }
      catch (e) { this.notify(e.message, "err"); }
      finally { this.refresh(); }
    },
    async dismiss(m) { await api(`/api/models/${encodeURIComponent(m.id)}/dismiss`, { method: "POST" }); this.refresh(); },
    qstate(m) { return (m.queue && m.queue.state) || ""; },
    isBusyLoading(m) { return ["queued", "loading"].includes(this.qstate(m)) || m.status === "loading"; },
    queueMsg(m) {
      const q = m.queue || {};
      return ["blocked", "failed", "timeout"].includes(q.state) ? q.message : "";
    },
    async unloadModel(m) {
      const notes = [];
      if (m.estimate && m.estimate.ok) notes.push({ kind: "info", text: `Frees ≈${this.mb(m.estimate.total)} of VRAM.` });
      notes.push(this.settings.models_autoload
        ? { kind: "info", text: `Auto-load is on: the next request for "${m.id}" will load it again (clients wait while it loads).` }
        : { kind: "warning", text: `Auto-load is off: requests for "${m.id}" will fail until you load it again.` });
      if (m.status === "loading") notes.push({ kind: "warning", text: "It is still loading; loading will be cancelled." });
      const ok = await this.ask({
        kind: "info", title: `Unload ${m.id}?`, message: "Stops this model's server process. Your settings are kept.",
        notes, confirmText: "Unload",
      });
      if (!ok) return;
      this.busy[m.id] = true;
      try { await api(`/api/models/${encodeURIComponent(m.id)}/unload`, { method: "POST" }); }
      catch (e) { this.notify(e.message, "err"); }
      finally { this.busy[m.id] = false; this.refresh(); }
    },
    async testModel(m) {
      this.busy[m.id] = true;
      this.tests[m.id] = { ok: true, text: "testing…" };
      try {
        const r = await api(`/api/models/${encodeURIComponent(m.id)}/test`, { method: "POST" });
        this.tests[m.id] = r.ok ? { ok: true, text: `✓ ${r.summary} (${r.ms} ms)` } : { ok: false, text: `✖ ${r.error}` };
      } catch (e) { this.tests[m.id] = { ok: false, text: "✖ " + e.message }; }
      finally { this.busy[m.id] = false; }
    },
    showLogs(id) { this.logSrc = id; this.resetLogs(); this.go("logs"); },

    // ------------------------------------------------------------ logs
    resetLogs() { this.logLines = []; this.logSeq = 0; this.pollLogs(); },
    async pollLogs() {
      try {
        const q = new URLSearchParams({ after: this.logSeq, limit: 1500 });
        if (this.logSrc) q.set("src", this.logSrc);
        const d = await api("/api/logs?" + q);
        this.logSources = d.sources;
        if (d.lines.length) {
          this.logLines = this.logLines.concat(d.lines).slice(-3000);
          this.logSeq = d.lines[d.lines.length - 1].seq;
          if (this.logFollow) this.$nextTick(() => { const b = this.$refs.logbox; if (b) b.scrollTop = b.scrollHeight; });
        }
      } catch { /* backend restarting */ }
    },
    filteredLogs() {
      const f = this.logFilter.toLowerCase();
      return f ? this.logLines.filter(l => l.text.toLowerCase().includes(f)) : this.logLines;
    },
    logClass(l) {
      const t = l.text;
      if (/\b(E|error|failed|exception)\b/i.test(t.slice(0, 40)) || / E /.test(t.slice(0, 20))) return "l-err";
      if (/ W /.test(t.slice(0, 20)) || /warn/i.test(t.slice(0, 30))) return "l-warn";
      return l.src === "app" ? "l-app" : "";
    },

    // ------------------------------------------------------------ settings
    async saveSettings() {
      const body = { ...this.sform, model_dirs: this.sform.model_dirs_text.split(/\r?\n/).map(s => s.trim()).filter(Boolean) };
      delete body.model_dirs_text;
      const labels = { llama_server_path: "llama-server path", model_dirs: "model folders", router_host: "router host",
        router_port: "router port", api_key: "API key", models_max: "max loaded models", models_autoload: "auto-load",
        sleep_idle_seconds: "idle unload (s)", router_extra_args: "router extra args", ui_port: "UI port",
        autostart_router: "start router on open", stop_router_on_exit: "stop router on close",
        vram_reserve_mb: "VRAM reserve (MB)", load_timeout_s: "load timeout (s)", stop_timeout_s: "stop timeout (s)" };
      const changes = [];
      for (const [k, label] of Object.entries(labels)) {
        const a = Array.isArray(this.settings[k]) ? this.settings[k].join("; ") : this.settings[k];
        const b = Array.isArray(body[k]) ? body[k].join("; ") : body[k];
        if (String(a ?? "") !== String(b ?? "")) {
          const secret = k === "api_key";
          changes.push({ field: label, from: secret ? (a ? "••••" : "") : a, to: secret ? (b ? "••••" : "") : b, key: k });
        }
      }
      if (!changes.length) return this.notify("No changes to save");
      const routerKeys = changes.filter(c => (this.meta.router_fields || []).includes(c.key));
      const notes = [];
      if (routerKeys.length && this.router.running) {
        const live = this.liveModels().map(m => m.id);
        notes.push({ kind: "warning", text: `Router settings changed (${routerKeys.map(c => c.field).join(", ")}). They apply after a router restart` +
          (live.length ? `, which unloads: ${live.join(", ")}.` : ".") + " You'll get a 'Restart router' button." });
      } else if (routerKeys.length) notes.push({ kind: "info", text: "Router settings apply the next time the router starts." });
      if (changes.some(c => c.key === "router_port")) notes.push({ kind: "warning", text: `Clients must switch to http://127.0.0.1:${body.router_port}/v1.` });
      if (body.router_host === "0.0.0.0" && !body.api_key) notes.push({ kind: "warning", text: "Host 0.0.0.0 exposes your models to the whole network without an API key." });
      if (changes.some(c => c.key === "api_key")) notes.push({ kind: "info", text: body.api_key ? "Clients must send this key as 'Authorization: Bearer …'." : "Authentication will be turned off." });
      if (changes.some(c => c.key === "ui_port")) notes.push({ kind: "info", text: "UI port takes effect the next time llamaServe is opened." });
      if (changes.some(c => c.key === "model_dirs")) notes.push({ kind: "info", text: "The library will be rescanned." });
      if (changes.some(c => c.key === "llama_server_path")) notes.push({ kind: "info", text: "The flag catalog will be rebuilt from the new llama-server --help." });
      const ok = await this.ask({
        kind: notes.some(n => n.kind === "warning") ? "warning" : "info", title: "Save settings?",
        message: `${changes.length} setting(s) will change.`, changes, notes, confirmText: "Save settings",
      });
      if (!ok) return;
      this.busy.settings = true;
      try {
        const r = await api("/api/settings", { method: "PUT", body });
        this.settings = r.settings; this.router = r.router; this.resetSform();
        await this.loadCatalog(); this.loadLibrary();
        this.notify("Settings saved");
      } catch (e) { this.notify(e.message, "err"); }
      finally { this.busy.settings = false; }
    },

    // ------------------------------------------------------------ editor
    newProfile(prefill = {}) {
      const type = prefill.type || "llm";
      this.draft = { ...emptyDraft(), type, args: { ...(this.meta.model_types[type]?.defaults || {}) }, ...prefill };
      this.original = JSON.parse(JSON.stringify(this.draft));
      this.oldId = null; this.presetId = ""; this.pv = {};
      this.tab = "editor"; this.preview();
    },
    async editProfile(id) {
      const list = await api("/api/profiles");
      const p = list.find(x => x.id === id);
      if (!p) return this.notify("profile not found", "err");
      this.draft = JSON.parse(JSON.stringify(p));
      this.original = JSON.parse(JSON.stringify(p));
      this.oldId = id; this.presetId = ""; this.pv = {};
      this.tab = "editor"; this.preview();
    },
    profileFromFile(f) {
      let base = f.path.split(/[\\/]/).pop().replace(/\.gguf$/i, "").replace(/-\d{5}-of-\d{5}$/, "");
      base = base.replace(/[-_.](UD-)?(I?Q\d(_[0-9A-Z]+)*|BF16|F16|F32)$/i, "").toLowerCase().replace(/[^a-z0-9._-]+/g, "-").slice(0, 48);
      const kind = f.kind === "mmproj" ? "llm" : f.kind;
      const args = { ...(this.meta.model_types[kind]?.defaults || {}) };
      if (kind === "embedding" && /qwen|gte|e5-mistral|bge-multilingual-gemma/i.test(f.name + f.arch)) args.pooling = "last";
      if (f.ctx_train && args["ctx-size"] && f.ctx_train < args["ctx-size"]) args["ctx-size"] = f.ctx_train;
      this.newProfile({ id: base, type: kind, model_path: f.path, mmproj_path: f.mmproj[0] || "", args });
    },
    onTypeChange() {
      const t = this.draft.type;
      const a = { ...this.draft.args };
      delete a.embeddings; delete a.reranking;
      if (t !== "embedding") { delete a.pooling; delete a["embd-normalize"]; }
      for (const [k, v] of Object.entries(this.meta.model_types[t]?.defaults || {})) if (a[k] === undefined) a[k] = v;
      this.draft.args = a;
      this.presetId = "";
    },
    onModelPicked() {
      const f = this.library.find(x => this.samePath(x.path, this.draft.model_path));
      if (!f) return;
      if (!this.draft.id) this.draft.id = f.name.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").slice(0, 48);
      if (f.mmproj.length && !this.draft.mmproj_path) this.draft.mmproj_path = f.mmproj[0];
      if (f.kind !== this.draft.type && f.kind !== "mmproj" && !this.oldId) { this.draft.type = f.kind; this.onTypeChange(); }
    },
    async preview() {
      try { this.pv = await api("/api/preview", { method: "POST", body: { profile: this.draft, old_id: this.oldId } }); }
      catch (e) { this.pv = { problems: [e.message] }; }
    },
    async saveProfile() {
      await this.preview();  // make sure problems / warnings / estimate match the current draft
      const isNew = !this.oldId;
      const changes = this.profileDiff(isNew ? null : this.original, this.draft);
      if (!isNew && !changes.length) { this.notify("No changes to save"); return this.go("dashboard", { force: true }); }
      const id = this.draft.id;
      const live = !isNew && this.isLive(this.oldId);
      const renamed = !isNew && this.oldId !== id;
      const notes = [];
      for (const p of this.pv.problems || []) notes.push({ kind: "danger", text: p });
      if ((this.pv.problems || []).length) notes.push({ kind: "warning", text: "The model is saved but left out of the router until these problems are fixed." });
      for (const w of this.pv.warnings || []) notes.push({ kind: "warning", text: w });
      if (isNew) notes.push({ kind: "info", text: `Adds "${id}" to the router right away (no restart). It is not loaded until you click Load` +
        (this.settings.models_autoload ? " or a request names it." : ".") });
      if (live) notes.push({ kind: "warning", text: `"${this.oldId}" is loaded: the router will unload it and load it again with the new settings. Requests in progress will fail and new ones wait until it is ready.` });
      else if (!isNew) notes.push({ kind: "info", text: "The model is not loaded, so nothing is interrupted. New settings apply the next time it loads." });
      if (renamed) notes.push({ kind: "warning", text: `Renamed: clients must send model="${id}" instead of "${this.oldId}".` });
      const vn = this.vramNote(this.pv.estimate);
      if (vn && (vn.kind === "warning" || live || isNew)) notes.push(vn);
      const level = notes.some(n => n.kind === "danger") ? "danger" : notes.some(n => n.kind === "warning") ? "warning" : "info";
      const ok = await this.ask({
        kind: level, title: isNew ? `Create model "${id}"?` : `Save changes to "${this.oldId}"?`,
        message: isNew ? "This model will be created with these settings:" : `${changes.length} change(s) will be written to the router preset and applied immediately.`,
        changes: isNew ? changes.filter(c => c.to !== undefined && c.to !== "" && c.to !== false) : changes,
        notes, confirmText: live ? "Save & reload model" : "Save & apply",
      });
      if (!ok) return;
      this.busy.save = true;
      try {
        const r = await api("/api/profiles", { method: "POST", body: { profile: this.draft, old_id: this.oldId } });
        this.notify(`Saved ${r.profile.id}` + (r.reloading.length ? " — reloading with new settings" : r.reloaded ? " — router updated" : ""));
        this.oldId = r.profile.id;
        this.original = JSON.parse(JSON.stringify(this.draft));
        await this.refresh(); this.loadLibrary();
        this.go("dashboard", { force: true });
      } catch (e) { this.notify(e.message, "err"); }
      finally { this.busy.save = false; }
    },
    async deleteProfile() {
      const id = this.oldId;
      const m = this.modelOf(id);
      const notes = [];
      if (this.isLive(id)) notes.push({ kind: "warning", text: `"${id}" is loaded: it will be unloaded now and requests in progress will fail.` });
      notes.push({ kind: "warning", text: `Clients requesting model="${id}" will get "model not found".` });
      notes.push({ kind: "info", text: `The model file stays on disk: ${this.original?.model_path || m?.model_path || ""}` });
      if (this.isDirty()) notes.push({ kind: "info", text: "Your unsaved edits will be discarded too." });
      const ok = await this.ask({
        kind: "danger", title: `Delete model "${id}"?`, message: "Removes this model's settings from llamaServe and from the router. This cannot be undone.",
        notes, confirmText: "Delete model", danger: true,
      });
      if (!ok) return;
      try {
        await api(`/api/profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
        this.notify(`Deleted ${id}`); this.original = null;
        this.go("dashboard", { force: true }); this.refresh();
      } catch (e) { this.notify(e.message, "err"); }
    },
    async duplicateProfile() {
      const notes = [{ kind: "info", text: "The copy gets a new name (e.g. -2), has autostart turned off, and is not loaded." }];
      if (this.isDirty()) notes.unshift({ kind: "warning", text: "The copy is made from the SAVED settings; your unsaved edits here are discarded." });
      const ok = await this.ask({ kind: this.isDirty() ? "warning" : "info", title: `Duplicate "${this.oldId}"?`,
        message: "Useful for running the same model twice with different settings (e.g. two context sizes).", notes, confirmText: "Duplicate" });
      if (!ok) return;
      try {
        const p = await api(`/api/profiles/${encodeURIComponent(this.oldId)}/duplicate`, { method: "POST" });
        this.original = null;
        await this.editProfile(p.id); this.notify(`Created ${p.id}`);
      } catch (e) { this.notify(e.message, "err"); }
    },

    presetsFor(t) { return this.meta.presets.filter(p => p.types.includes(t)); },
    presetObj() { return this.meta.presets.find(p => p.id === this.presetId); },
    applyPreset() {
      const p = this.presetObj(); if (!p) return;
      this.draft.args = { ...this.draft.args, ...p.args };
      this.notify(`Applied "${p.label}"`);
    },

    fieldsFor(t) {
      const locked = Object.keys(this.meta.locked[t] || {});
      return (this.meta.common_fields[t] || []).filter(k => this.catalogMap[k] && !locked.includes(k));
    },
    extraKeys() {
      const common = this.meta.common_fields[this.draft.type] || [];
      const locked = Object.keys(this.meta.locked[this.draft.type] || {});
      return Object.keys(this.draft.args).filter(k => !common.includes(k) && !locked.includes(k));
    },
    arg(k) { return this.catalogMap[k]; },
    argKind(k) { if (k === "n-gpu-layers") return "string"; const a = this.arg(k); return a ? a.kind : "string"; },
    argChoices(k) { return this.arg(k)?.choices || []; },
    argHelp(k) { return this.arg(k)?.help || "flag not found in this llama-server build"; },
    argDefault(k) { const d = (this.arg(k)?.default || "").split(/[,;]/)[0].trim(); return d && d.length <= 24 ? d : ""; },
    argPlaceholder(k) { const d = this.argDefault(k); return d ? "default " + d : (this.arg(k)?.metavar || ""); },
    setArg(k, v) {
      const a = { ...this.draft.args };
      if (v === "" || v === null) delete a[k];
      else {
        const kind = this.argKind(k);
        a[k] = (kind === "int" && /^-?\d+$/.test(v)) ? parseInt(v, 10) : (kind === "float" && /^-?\d*\.?\d+$/.test(v)) ? parseFloat(v) : v;
      }
      this.draft.args = a;
    },
    boolVal(k) { const v = this.draft.args[k]; return v === undefined ? "" : String(v === true || v === "true"); },
    setBool(k, v) { this.setArg(k, v === "" ? "" : v === "true"); },
    removeArg(k) { const a = { ...this.draft.args }; delete a[k]; this.draft.args = a; },
    flagMatch() { const q = this.flagQuery.trim().replace(/^-+/, ""); return q ? this.catalogMap[q] : null; },
    addFlag() {
      const a = this.flagMatch();
      if (!a) return this.notify("Unknown flag — type it in Raw extra arguments instead", "err");
      if (a.router_owned) return this.notify(`--${a.key} is managed by the router`, "err");
      if (this.draft.args[a.key] === undefined) this.setArg(a.key, a.kind === "bool" ? true : (a.choices[0] || a.default.split(/[ ,;]/)[0] || ""));
      if (this.draft.args[a.key] === undefined) this.draft.args = { ...this.draft.args, [a.key]: "" };
      this.flagQuery = "";
    },

    libraryFor(t) {
      const want = t === "vlm" ? ["vlm", "llm"] : [t];
      const files = this.library.filter(f => f.kind !== "mmproj");
      return [...files.filter(f => want.includes(f.kind)), ...files.filter(f => !want.includes(f.kind))];
    },
    samePath(a, b) { return (a || "").replace(/\\/g, "/").toLowerCase() === (b || "").replace(/\\/g, "/").toLowerCase(); },

    // ------------------------------------------------------------ display helpers
    typeLabel(t) { return { llm: "LLM", vlm: "VLM", embedding: "Embedding", rerank: "Reranker", external: "cache" }[t] || t; },
    statusText(m) {
      const q = m.queue || {};
      if (q.state === "queued") return `⧗ queued #${q.position}`;
      if (q.state === "loading" && m.status !== "loaded") return `◌ loading… ${q.elapsed}s`;
      if (m.failed) return `failed (exit ${m.exit_code})`;
      return { loaded: "● ready", loading: "◌ loading…", unloaded: "○ unloaded", sleeping: "☾ sleeping", offline: "router off", "not-listed": "not in router" }[m.status] || m.status;
    },
    routerLabel() {
      if (this.router.running) return "Router running · :" + (this.settings.router_port || "");
      if (this.router.external) return "External server on :" + (this.settings.router_port || "");
      return "Router stopped";
    },
    routerClass() { return this.router.running ? "on" : this.router.external ? "ext" : "off"; },
    endpointFor(m) {
      const ep = (this.meta.model_types[m.type]?.endpoints || ["/v1/chat/completions"])[0];
      return (this.router.url || "") + ep;
    },
    modelBase(m) { return `${location.origin}/m/${encodeURIComponent(m.id)}/v1`; },
    snippet(m) {
      const base = m.profile ? this.modelBase(m) : this.router.base_url, key = this.settings.api_key || "not-needed";
      const head = `from openai import OpenAI\nclient = OpenAI(base_url="${base}", api_key="${key}")\n`;
      if (m.type === "embedding") return head + `vec = client.embeddings.create(model="${m.id}", input=["hello world"]).data[0].embedding\nprint(len(vec))`;
      if (m.type === "rerank") return `import httpx\nr = httpx.post("${base}/rerank", json={ "query": "what is a cat?", "documents": ["a feline", "a city"]})\nprint(r.json()["results"])`;
      return head + `r = client.chat.completions.create(model="${m.id}", messages=[{"role": "user", "content": "Hello!"}])\nprint(r.choices[0].message.content)`;
    },
    gpuTotal() { return this.gpu.gpus?.[0]?.total_mb || 0; },
    gpuFree() {
      const g = this.gpu.gpus?.[0]; if (!g) return 0;
      let free = g.total_mb - g.used_mb;
      // when editing a loaded model, its own memory will be released on reload
      const cur = this.tab === "editor" && this.models.find(m => m.id === this.oldId && ["loaded", "loading", "sleeping"].includes(m.status));
      if (cur && cur.estimate && cur.estimate.ok) free += cur.estimate.total;
      return Math.max(0, free);
    },
    unloadedEstimate() {
      return this.models.filter(m => m.profile && ["unloaded", "not-listed"].includes(m.status) && m.estimate && m.estimate.ok)
        .reduce((s, m) => s + m.estimate.total, 0);
    },
    pct(a, b) { return b ? Math.min(100, Math.round((a / b) * 100)) : 0; },
    mb(v) { if (v === undefined || v === null) return "?"; return v >= 1024 ? (v / 1024).toFixed(1) + " GB" : v + " MB"; },
    gb(b) { return b ? (b / 2 ** 30).toFixed(2) + " GB" : ""; },
    fmtDur(s) { s = s || 0; const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60); return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`; },
    async copy(text) {
      try { await navigator.clipboard.writeText(text); }
      catch {
        const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select();
        document.execCommand("copy"); ta.remove();
      }
      this.notify("Copied");
    },
    async openUrl(url) { try { await api("/api/open", { method: "POST", body: { url } }); } catch (e) { this.notify(e.message, "err"); } },
  };
}
