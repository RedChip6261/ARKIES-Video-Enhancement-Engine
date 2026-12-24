/* ARKIES AVEE V1 - frontend controller */
const $ = (id) => document.getElementById(id);
const state = {
  sys: null, input: null, analysis: null, plan: null,
  jobs: [], selected: null, events: {}, subPaths: [], subFilesMeta: [], previewT: 25,
};

const SLIDERS = [
  ["denoise", "Noise reduction"],
  ["deblock", "Deblocking"],
  ["deband", "Debanding"],
  ["deblur", "Controlled deblur"],
  ["detail", "Detail enhancement"],
  ["sharpen", "Sharpness"],
  ["temporal", "Temporal consistency"],
  ["refine", "Anime refinement"],
  ["contrast", "Local contrast"],
  ["color", "Cinematic color / grade"],
  ["grain", "Film grain"],
];

function toast(msg, kind = "") {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast " + kind;
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.add("hidden"), 4200);
}

async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = r.statusText;
    try { const j = await r.json(); detail = j.detail || JSON.stringify(j); } catch (e) {}
    throw new Error(detail);
  }
  return r.json();
}

function fmtBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB"]; let i = 0; while (n >= 1024 && i < 3) { n /= 1024; i++; }
  return n.toFixed(1) + " " + u[i];
}
function fmtTime(s) {
  if (s === null || s === undefined) return "--";
  s = Math.max(0, Math.round(s));
  const m = Math.floor(s / 60), r = s % 60;
  return m > 0 ? `${m}m ${String(r).padStart(2, "0")}s` : `${r}s`;
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  buildSliders();
  bindEvents();
  try {
    state.sys = await api("/api/system");
    applySystem();
  } catch (e) { toast("Server not reachable: " + e.message, "err"); }
  await refreshJobs();
}

function applySystem() {
  const s = state.sys, hw = s.hardware;
  const chips = [];
  chips.push(`<span class="chip ${hw.best_device === "cpu" ? "" : "ok"}">Device: ${hw.best_device.toUpperCase()}</span>`);
  chips.push(`<span class="chip">${hw.cpu.logical_cores} cores · ${Math.round(hw.ram.total_mb / 1024)} GB RAM</span>`);
  chips.push(`<span class="chip ${hw.torch.cuda ? "ok" : ""}">CUDA: ${hw.torch.cuda ? "yes" : "no"}</span>`);
  chips.push(`<span class="chip ${hw.torch.mps ? "ok" : "warn"}">MPS: ${hw.torch.mps ? "yes" : "no"}</span>`);
  const modelsOk = Object.values(s.models.models).filter(m => m.available).length;
  chips.push(`<span class="chip ${modelsOk ? "ok" : "warn"}">Models verified: ${modelsOk}/${Object.keys(s.models.models).length}</span>`);
  if (s.models.anime4k.available) chips.push(`<span class="chip ok">Anime4KCPP found</span>`);
  $("sysChips").innerHTML = chips.join("");

  const modeSel = $("mode");
  modeSel.innerHTML = Object.entries(s.modes).map(([k, v]) =>
    `<option value="${k}" ${k === "balanced" ? "selected" : ""}>${v.label}</option>`).join("");
  const resSel = $("res");
  resSel.innerHTML = s.res_options.map((r, i) =>
    `<option value="${r}" ${r === "1080p" ? "selected" : ""}>${r === "custom" ? "Custom size…" : r + (r === "4K" ? " (2160p)" : "")}</option>`).join("");
  const fpsSel = $("fps");
  fpsSel.innerHTML = s.fps_options.map(f =>
    `<option value="${f}" ${f === 0 ? "selected" : ""}>${f === 0 ? "Keep original FPS" : f + " FPS" + (f > 30 ? " (RIFE)" : "")}</option>`).join("");
  $("codec").value = "h264";
  $("crf").value = 16;
  $("tileSize").value = 0;
  $("segmentFrames").value = 0;
  updateModeSummary();
  updateDeviceAvailability();
}

function updateDeviceAvailability() {
  const hw = state.sys.hardware;
  const d = $("device");
  Array.from(d.options).forEach(o => {
    if (o.value === "cuda") o.disabled = !hw.torch.cuda;
    if (o.value === "mps") o.disabled = !hw.torch.mps;
  });
}

function updateModeSummary() {
  const s = state.sys; if (!s) return;
  const m = s.modes[$("mode").value];
  let txt = `<b>${m.label}:</b> ${m.summary}`;
  if ($("mode").value === "custom") txt += " Every stage uses your slider values (uncheck Auto).";
  const profKey = $("profile").value;
  if (profKey !== "auto" && s.profiles[profKey]) txt += `<br><b>${s.profiles[profKey].label}:</b> ${s.profiles[profKey].description}`;
  $("modeSummary").innerHTML = txt;
  if ($("res").value === "4K") $("mode").value = "cinematic4k" === $("mode").value ? "cinematic4k" : $("mode").value;
}

function buildSliders() {
  const wrap = $("sliders");
  wrap.innerHTML = SLIDERS.map(([key, label]) => `
    <div class="slider-row" data-key="${key}">
      <label class="name" for="sl_${key}">${label}</label>
      <input type="range" id="sl_${key}" min="0" max="100" step="1" value="50" disabled>
      <span class="val" id="val_${key}"></span>
      <label class="auto" title="Use the mode/profile default"><input type="checkbox" id="auto_${key}" checked>auto</label>
    </div>`).join("");
  SLIDERS.forEach(([key]) => {
    const cb = $("auto_" + key), sl = $("sl_" + key), val = $("val_" + key);
    const sync = () => {
      sl.disabled = cb.checked;
      val.textContent = cb.checked ? "" : (sl.value / 100).toFixed(2);
    };
    cb.addEventListener("change", sync);
    sl.addEventListener("input", sync);
    sync();
  });
}

function resetSliders() {
  SLIDERS.forEach(([key]) => {
    $("auto_" + key).checked = true;
    $("sl_" + key).value = 50;
    $("auto_" + key).dispatchEvent(new Event("change"));
  });
}

/* ------------------------------------------------------------------ input */
function bindEvents() {
  const dz = $("dropzone"), fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fi.click(); });
  fi.addEventListener("change", () => { if (fi.files[0]) handleFile(fi.files[0]); });
  ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => { const f = e.dataTransfer.files && e.dataTransfer.files[0]; if (f) handleFile(f); });

  $("btnAnalyze").addEventListener("click", analyzeInput);
  $("btnClear").addEventListener("click", clearInput);
  $("btnStart").addEventListener("click", startJob);
  $("btnResetSettings").addEventListener("click", () => { resetSliders(); $("profile").value = "auto"; $("contentClass").value = "auto"; updateModeSummary(); });
  $("mode").addEventListener("change", () => {
    const target = state.sys.modes[$("mode").value].target;
    if (["1080p", "1440p", "4K"].includes(target)) $("res").value = target;
    updateModeSummary();
  });
  $("profile").addEventListener("change", updateModeSummary);
  $("res").addEventListener("change", () => {
    $("customResRow").classList.toggle("hidden", $("res").value !== "custom");
  });
  $("fps").addEventListener("change", () => {
    if (parseFloat($("fps").value) > 0 && !$("chkInterp").checked) $("chkInterp").checked = true;
    if (parseFloat($("fps").value) === 0) $("chkInterp").checked = false;
  });
  $("subFiles").addEventListener("change", uploadSubtitles);
  $("btnRefreshJobs").addEventListener("click", refreshJobs);

  // preview tabs
  document.querySelectorAll("#previewTabs .tab").forEach(tab => tab.addEventListener("click", () => {
    document.querySelectorAll("#previewTabs .tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".tabpane").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    $("tab-" + tab.dataset.tab).classList.add("active");
    if (tab.dataset.tab === "sync") syncVideos();
  }));
  setupSliderCompare();
  setupVideoSync();
}

async function handleFile(file) {
  const fd = new FormData();
  fd.append("file", file);
  $("dropzone").querySelector(".dz-title").textContent = "Uploading " + file.name + "…";
  try {
    const r = await api("/api/upload", { method: "POST", body: fd });
    state.input = { path: r.input_path, name: r.name, size: r.size };
    $("inputInfo").classList.remove("hidden");
    $("inputInfo").innerHTML = `<b>${escapeHtml(r.name)}</b> · ${fmtBytes(r.size)}<br><span style="color:var(--muted)">${escapeHtml(r.input_path)}</span>`;
    $("dropzone").querySelector(".dz-title").textContent = "Drop a video here or tap to choose";
    $("btnAnalyze").disabled = false; $("btnClear").disabled = false; $("btnStart").disabled = false;
    $("analysisBox").classList.add("hidden");
    state.analysis = null; state.plan = null;
    toast("Video loaded: " + r.name, "ok");
    analyzeInput();
  } catch (e) {
    $("dropzone").querySelector(".dz-title").textContent = "Drop a video here or tap to choose";
    toast("Upload failed: " + e.message, "err");
  }
}

function clearInput() {
  state.input = null; state.analysis = null; state.plan = null;
  $("fileInput").value = ""; $("inputInfo").classList.add("hidden"); $("analysisBox").classList.add("hidden");
  $("btnAnalyze").disabled = true; $("btnClear").disabled = true; $("btnStart").disabled = true;
}

async function uploadSubtitles() {
  const files = Array.from($("subFiles").files || []);
  state.subPaths = []; state.subFilesMeta = [];
  if (!files.length) return;
  for (const f of files) {
    try {
      const fd = new FormData(); fd.append("file", f);
      const r = await api("/api/upload", { method: "POST", body: fd });
      state.subPaths.push(r.input_path); state.subFilesMeta.push(r.name);
    } catch (e) { toast("Subtitle upload failed: " + e.message, "err"); }
  }
  toast(`Added ${state.subPaths.length} subtitle file(s): ${state.subFilesMeta.join(", ")}`, "ok");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ------------------------------------------------------------------ settings */
function collectSettings() {
  const cam = $("res").value;
  const settings = {
    mode: $("mode").value, profile: $("profile").value,
    output_res: cam === "custom" ? "custom" : cam,
    target_width: parseInt($("customW").value || 0, 10), target_height: parseInt($("customH").value || 0, 10),
    target_fps: parseFloat($("fps").value || 0),
    use_interpolation: $("chkInterp").checked,
    use_temporal: $("chkTemporal").checked, use_restoration: $("chkRestoration").checked,
    use_refinement: $("chkRefinement").checked, use_finishing: $("chkFinishing").checked,
    use_anime4k: $("chkAnime4k").checked,
    subtitle_protect: $("chkSubProtect").checked,
    keep_audio: $("chkAudio").checked, keep_subtitles: $("chkSubs").checked,
    subtitle_files: state.subPaths.slice(),
    device: $("device").value, tile_size: parseInt($("tileSize").value || 0, 10),
    segment_frames: parseInt($("segmentFrames").value || 0, 10),
    content_override: $("contentClass").value,
    codec: $("codec").value, crf: parseFloat($("crf").value || 16),
    qc_enabled: $("chkQc").checked, qc_retries: 2, resume: true,
  };
  SLIDERS.forEach(([key]) => {
    settings[key] = $("auto_" + key).checked ? -1 : parseFloat($("sl_" + key).value) / 100;
  });
  return settings;
}

async function analyzeInput() {
  if (!state.input) { toast("Import a video first", "err"); return; }
  $("btnAnalyze").disabled = true; $("btnAnalyze").textContent = "Analyzing…";
  try {
    const r = await api("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input_path: state.input.path, settings: collectSettings() }) });
    state.analysis = r.analysis; state.plan = r.plan;
    renderAnalysis(r.analysis, r.plan);
    toast("Analysis complete: " + r.analysis.content.class + " content", "ok");
  } catch (e) { toast("Analysis failed: " + e.message, "err"); }
  $("btnAnalyze").disabled = false; $("btnAnalyze").textContent = "Analyze video";
}

function renderAnalysis(a, plan) {
  const v = a.video, q = a.quality, c = a.content, sub = a.subtitles.burned_in, f = a.faces;
  const est = plan.estimate;
  const box = $("analysisBox");
  box.classList.remove("hidden");
  box.innerHTML = `
    <h3>Analysis · Agent 1</h3>
    <div class="grid">
      <span class="k">Source</span><span>${v.width}×${v.height} · ${v.fps.toFixed(3)} fps · ${v.codec.toUpperCase()} · ${v.bitrate_mbps} Mbps · ${v.duration.toFixed(2)}s · ${v.nb_frames} frames</span>
      <span class="k">Format</span><span>${v.orientation} · ${v.resolution_label} · ${v.aspect_ratio}:1</span>
      <span class="k">Content</span><span><b>${c.class}</b> (confidence ${c.confidence}) · anime ${c.scores.anime}, realistic ${c.scores.realistic}</span>
      <span class="k">Artifacts</span><span>compression <b>${q.compression_label}</b> (${q.compression}) · blockiness ${q.blockiness} · noise ${q.noise} · banding ${q.banding} · blur ${q.blur}</span>
      <span class="k">Motion</span><span>mean flow ${a.motion.mean_flow_px} px · fast-motion ${a.motion.fast_motion_ratio} · estimated cuts ${a.scenes.estimated_cuts}</span>
      <span class="k">Faces</span><span>${f.frames_with_face}/${f.sampled_frames} sampled frames · max ${f.max_faces} · ${f.detector}</span>
      <span class="k">Subtitles</span><span>burned-in <b>${sub.detected ? "yes" : "no"}</b>${sub.detected ? ` (band ${Math.round(sub.band[0] * 100)}–${Math.round(sub.band[1] * 100)}% of height, conf ${sub.confidence})` : ""} · soft tracks ${a.subtitles.streams.length}</span>
      <span class="k">Audio</span><span>${a.audio.streams.length ? a.audio.streams.map(s => `${s.codec} ${s.channels}ch ${s.sample_rate}Hz${s.language ? " [" + s.language + "]" : ""}`).join(", ") : "no audio stream"}</span>
    </div>
    <div class="plan">
      <b>Selected plan · ${plan.mode_label}</b><br>
      Profile: ${plan.profile_label} · SR model: <b>${plan.sr.model}</b> (×${plan.sr.native_scale}, ${plan.sr.passes} pass${plan.sr.passes > 1 ? "es" : ""}) on ${plan.sr.device.toUpperCase()} · tile ${plan.sr.tile_size}/${plan.sr.overlap}<br>
      Output: <b>${plan.target.width}×${plan.target.height}</b> @ ${plan.target.fps} fps · scale ×${plan.target.scale_x.toFixed(2)}${plan.interpolation.enabled ? ` · RIFE ${plan.interpolation.model} ×${plan.interpolation.ratio}` : ""}<br>
      Estimated time: <b>${fmtTime(est.total_seconds)}</b> (~${est.seconds_per_frame}s per output frame, ${est.frames} frames)
    </div>`;
}

/* ------------------------------------------------------------------ jobs */
async function startJob() {
  if (!state.input) { toast("Import a video first", "err"); return; }
  $("btnStart").disabled = true;
  try {
    const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input_path: state.input.path, settings: collectSettings() }) });
    toast("Job queued: " + job.id, "ok");
    await refreshJobs();
    subscribe(job.id);
    selectJob(job.id);
  } catch (e) { toast("Cannot start job: " + e.message, "err"); }
  $("btnStart").disabled = false;
}

async function refreshJobs() {
  try {
    const r = await api("/api/jobs");
    state.jobs = r.jobs;
    renderQueue();
    state.jobs.forEach(j => { if (["queued", "running", "paused"].includes(j.status) && !state.events[j.id]) subscribe(j.id); });
  } catch (e) { /* ignore */ }
}

function subscribe(id) {
  if (state.events[id]) return;
  try {
    const es = new EventSource(`/api/jobs/${id}/events`);
    state.events[id] = es;
    es.onmessage = (ev) => {
      try {
        const job = JSON.parse(ev.data);
        const i = state.jobs.findIndex(j => j.id === job.id);
        if (i >= 0) state.jobs[i] = job; else state.jobs.unshift(job);
        renderQueue();
        if (state.selected === job.id) {
          $("previewJobLabel").textContent = `${job.name} · ${job.id} · ${(job.status || "").replace(/_/g, " ")}`;
          if (["completed", "completed_with_warnings"].includes(job.status)) loadPreviewForJob(job);
        }
      } catch (e) {}
    };
    es.addEventListener("end", () => { es.close(); delete state.events[id]; refreshJobs(); });
    es.onerror = () => { es.close(); delete state.events[id]; };
  } catch (e) {}
}

function renderQueue() {
  const list = $("queueList");
  if (!state.jobs.length) { list.innerHTML = `<div class="empty">No jobs yet. Import a video to begin.</div>`; return; }
  list.innerHTML = state.jobs.map(job => {
    const p = job.progress || {};
    const st = job.status || "queued";
    const pct = Math.max(0, Math.min(100, p.percent || (st.startsWith("completed") ? 100 : 0)));
    const terminal = ["completed", "completed_with_warnings"].includes(st);
    const barCls = terminal ? "done" : (st === "paused" ? "paused" : (st === "failed" ? "failed" : ""));
    const mem = p.memory || {};
    const stats = [];
    if (p.out_frames_done !== undefined) stats.push(`<span><b>${p.out_frames_done}</b>/${p.out_frames_total ?? "?"} output frames</span>`);
    if (p.segments_total) stats.push(`<span>segment <b>${Math.min((p.segment ?? 0) + 1, p.segments_total)}</b>/${p.segments_total}</span>`);
    if (p.fps) stats.push(`<span><b>${Number(p.fps).toFixed(2)}</b> fps</span>`);
    if (p.eta_seconds !== undefined && p.eta_seconds !== null && !terminal) stats.push(`<span>ETA <b>${fmtTime(p.eta_seconds)}</b></span>`);
    if (mem.rss_mb) stats.push(`<span>RAM <b>${Math.round(mem.rss_mb)}</b> MB</span>`);
    if (job.timing) stats.push(`<span>total <b>${fmtTime(job.timing.total_seconds)}</b></span>`);
    if (job.output) stats.push(`<span>out <b>${job.output.width}×${job.output.height}</b> @ ${job.output.fps}</span>`);
    const acts = [];
    if (st === "running") acts.push(`<button class="btn small warn" data-act="pause" data-id="${job.id}">Pause</button>`);
    if (st === "paused") acts.push(`<button class="btn small good" data-act="resume" data-id="${job.id}">Resume</button>`);
    if (["running", "paused", "queued"].includes(st)) acts.push(`<button class="btn small danger" data-act="cancel" data-id="${job.id}">Cancel</button>`);
    if (["cancelled", "failed", "interrupted"].includes(st)) acts.push(`<button class="btn small good" data-act="resume" data-id="${job.id}">Resume</button>`);
    if (terminal) acts.push(`<button class="btn small" data-act="select" data-id="${job.id}">View compare</button>`);
    if (job.has_output) acts.push(`<a class="btn small good" href="/api/jobs/${job.id}/file/output" download>Download output</a>`);
    if (job.has_comparison) acts.push(`<a class="btn small" href="/api/jobs/${job.id}/file/comparison" download>Comparison video</a>`);
    if (terminal) acts.push(`<a class="btn small ghost" href="/api/jobs/${job.id}/file/report" target="_blank">QC report</a>`);
    if (!["running", "paused", "queued"].includes(st)) acts.push(`<button class="btn small danger" data-act="delete" data-id="${job.id}">Delete</button>`);
    const logs = (job.logs || []).slice(-4).map(l => `[${l.time || ""}] ${escapeHtml(l.message || "")}`).join("\n");
    const err = job.error ? `<div class="job-meta" style="color:#ff9a9a">${escapeHtml(job.error)}</div>` : "";
    return `<div class="job ${state.selected === job.id ? "selected" : ""}" data-id="${job.id}">
      <div class="job-head">
        <div><div class="job-name">${escapeHtml(job.name || job.input_path)}</div>
          <div class="job-meta">${escapeHtml((job.mode || "").toUpperCase())} · ${escapeHtml(job.output_res || "default")} · job ${job.id}</div></div>
        <span class="badge ${st}">${st.replace(/_/g, " ")}</span>
      </div>
      <div class="bar ${barCls}"><div style="width:${pct}%"></div></div>
      <div class="job-stats">${stats.join("") || `<span>waiting in queue…</span>`}</div>
      ${err}
      <div class="job-actions">${acts.join("")}</div>
      ${logs ? `<div class="job-logs">${logs}</div>` : ""}
    </div>`;
  }).join("");
  list.querySelectorAll("button[data-act]").forEach(b => b.addEventListener("click", () => jobAction(b.dataset.act, b.dataset.id)));
}

async function jobAction(act, id) {
  try {
    if (act === "select") { selectJob(id); return; }
    if (act === "delete") {
      if (!confirm("Remove this job from the list? Files stay in the output folder.")) return;
      await api(`/api/jobs/${id}`, { method: "DELETE" });
    } else {
      await api(`/api/jobs/${id}/${act}`, { method: "POST" });
      if (act === "resume" || act === "pause") subscribe(id);
    }
    await refreshJobs();
  } catch (e) { toast("Action failed: " + e.message, "err"); }
}

/* ------------------------------------------------------------------ preview */
function selectJob(id) {
  const job = state.jobs.find(j => j.id === id);
  if (!job) return;
  state.selected = id;
  renderQueue();
  $("previewJobLabel").textContent = `${job.name} · ${job.id} · ${job.status.replace(/_/g, " ")}`;
  loadPreviewForJob(job);
}

function loadPreviewForJob(job) {
  if (!job) return;
  const o = job.output || {};
  const dur = o.duration || 1;
  const t = (state.previewT / 100) * Math.max(0.01, dur - 0.05);
  const hasOut = job.has_output;
  $("sliderRange").disabled = !hasOut;
  $("previewTime").disabled = !hasOut;
  $("btnLoadPreview").disabled = !hasOut;
  if (hasOut) {
    const tag = `t=${t.toFixed(3)}&r=${Date.now()}`;
    $("imgBefore").src = `/api/jobs/${job.id}/preview/before?${tag}`;
    $("imgAfter").src = `/api/jobs/${job.id}/preview/after?${tag}`;
    $("comparePlaceholder").classList.add("hidden");
    $("sliderLine").classList.remove("hidden");
    $("vidBefore").src = `/api/jobs/${job.id}/file/source`;
    $("vidAfter").src = `/api/jobs/${job.id}/file/output?r=${Date.now()}`;
    $("vidCmp").src = job.has_comparison ? `/api/jobs/${job.id}/file/comparison?r=${Date.now()}` : "";
  } else {
    $("vidBefore").removeAttribute("src"); $("vidAfter").removeAttribute("src"); $("vidCmp").removeAttribute("src");
    $("comparePlaceholder").classList.remove("hidden");
    $("comparePlaceholder").textContent = "This job has no output yet. When it completes, the comparison appears here.";
    $("sliderLine").classList.add("hidden");
  }
}

function setupSliderCompare() {
  const range = $("sliderRange"), line = $("sliderLine"), clip = $("afterClip"), frame = $("compareFrame");
  const setPos = (pct) => {
    pct = Math.max(0, Math.min(100, pct));
    range.value = pct;
    clip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    line.style.left = pct + "%";
  };
  range.addEventListener("input", () => setPos(parseFloat(range.value)));
  let dragging = false;
  const fromEvent = (e) => {
    const r = frame.getBoundingClientRect();
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
    // account for letterboxing: image is object-fit contain
    return (x / r.width) * 100;
  };
  const start = (e) => { if (range.disabled) return; dragging = true; setPos(fromEvent(e)); e.preventDefault(); };
  const move = (e) => { if (dragging) { setPos(fromEvent(e)); e.preventDefault(); } };
  const end = () => { dragging = false; };
  line.addEventListener("mousedown", start); line.addEventListener("touchstart", start, { passive: false });
  frame.addEventListener("mousedown", start); frame.addEventListener("touchstart", start, { passive: false });
  window.addEventListener("mousemove", move); window.addEventListener("touchmove", move, { passive: false });
  window.addEventListener("mouseup", end); window.addEventListener("touchend", end);
  setPos(50);

  $("previewTime").addEventListener("input", () => {
    state.previewT = parseFloat($("previewTime").value);
    $("previewTimeLabel").textContent = state.previewT + "%";
  });
  $("previewTime").addEventListener("change", () => {
    const job = state.jobs.find(j => j.id === state.selected);
    if (job) loadPreviewForJob(job);
  });
  $("btnLoadPreview").addEventListener("click", () => {
    const job = state.jobs.find(j => j.id === state.selected);
    if (job) loadPreviewForJob(job);
  });
}

function setupVideoSync() {
  const a = $("vidBefore"), b = $("vidAfter");
  let lock = false;
  const sync = (src, dst) => {
    if (lock) return;
    lock = true;
    try {
      if (src.paused !== dst.paused) { if (src.paused) dst.pause(); else dst.play().catch(() => {}); }
      if (Math.abs(src.currentTime - dst.currentTime) > 0.08 && isFinite(src.currentTime)) dst.currentTime = src.currentTime;
    } finally { setTimeout(() => { lock = false; }, 60); }
  };
  [["a", a], ["b", b]].forEach(([k, v]) => {
    v.addEventListener("play", () => { const o = k === "a" ? b : a; o.currentTime = v.currentTime; o.play().catch(() => {}); });
    v.addEventListener("pause", () => { const o = k === "a" ? b : a; o.pause(); });
    v.addEventListener("seeking", () => { const o = k === "a" ? b : a; o.currentTime = v.currentTime; });
    v.addEventListener("timeupdate", () => sync(v, k === "a" ? b : a));
    v.addEventListener("ratechange", () => { const o = k === "a" ? b : a; o.playbackRate = v.playbackRate; });
  });
  window._syncPreviewVideos = () => { if (b.src) { b.currentTime = a.currentTime; b.muted = a.muted; } };
}

document.addEventListener("DOMContentLoaded", boot);
