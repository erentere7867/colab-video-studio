/* Cloud Video Studio – front-end (no external dependencies) */
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const DEFAULTS = {
  speed: 1, fps: "60", resolution: "original", stabilization: "off", interpolation: true, rife_model: "4.25",
  rife_scale: "auto", scene_detect: true, scene_sensitivity: "normal", motion_blur: true, shutter: 0.5,
  upscale_ai: true, upscale_model: "general", ai_detail: 0.8, ai_denoise: 0.5, denoise: "off", sharpen: 0,
  stab_border: "zoom", stab_max_crop: 12, stab_tripod: false, stab_engine: "gpu", codec: "h264", quality: "high", encoder: "auto",
  audio: "keep", hdr: "keep", trim_start: 0, trim_end: 0, output_name: "", save_to_drive: false,
};
const S = { status: null, media: [], sel: null, job: null, jobLogN: 0, upload: null, planTimer: null, lastPlan: null };

/* ------------------------------------------------------------------ API */
async function api(path, opts = {}) {
  const o = { method: opts.method || "GET", headers: { "X-Studio-Request": "1" }, credentials: "same-origin" };
  if (opts.body !== undefined) { o.body = JSON.stringify(opts.body); o.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, o);
  let data = null;
  try { data = await r.json(); } catch { data = null; }
  if (r.status === 401 && path !== "/api/login") { showLogin(); throw new Error("Session expired – please sign in again"); }
  if (!r.ok) throw new Error((data && (data.error || data.detail)) || `HTTP ${r.status}`);
  return data;
}
function toast(msg, bad = false) {
  const t = $("#toast"); t.textContent = msg; t.classList.toggle("bad", bad); t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), bad ? 6000 : 3000);
}
const fmtBytes = (b) => { if (!b && b !== 0) return "–"; const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; while (b >= 1024 && i < 4) { b /= 1024; i++; } return `${b.toFixed(b < 10 && i ? 1 : 0)} ${u[i]}`; };
const fmtDur = (s) => { if (s == null || !isFinite(s)) return "–"; if (s < 60) return `${s.toFixed(s < 10 ? 2 : 1)} s`; const m = Math.floor(s / 60), r = s - m * 60; return `${m}:${r.toFixed(0).padStart(2, "0")}`; };
const fmtFps = (f) => (f == null ? "–" : (+(+f).toFixed(3)).toString());
const fmtEta = (s) => { if (s == null || !isFinite(s)) return "–"; s = Math.round(s); if (s < 60) return `${s}s`; const m = Math.floor(s / 60); if (m < 60) return `${m}m ${s % 60}s`; return `${Math.floor(m / 60)}h ${m % 60}m`; };

/* ------------------------------------------------------------------ Login */
function showLogin() { $("#app").classList.add("hidden"); $("#login").classList.remove("hidden"); $("#lu").focus(); }
function showApp() { $("#login").classList.add("hidden"); $("#app").classList.remove("hidden"); }
$("#loginForm").addEventListener("submit", async (e) => {
  e.preventDefault(); $("#loginErr").textContent = "";
  const btn = $("#loginForm button"); btn.disabled = true;
  try { await api("/api/login", { method: "POST", body: { username: $("#lu").value.trim(), password: $("#lp").value } }); $("#lp").value = ""; boot(); }
  catch (err) { $("#loginErr").textContent = err.message; }
  finally { btn.disabled = false; }
});
$("#logoutBtn").addEventListener("click", async () => { try { await api("/api/logout", { method: "POST" }); } catch {} location.reload(); });

/* ------------------------------------------------------------------ Status */
async function refreshStatus() {
  try {
    const st = await api("/api/status"); S.status = st;
    const g = st.gpu, live = st.gpu_live || {};
    $("#chipGpu").innerHTML = `<i class="dot ${g.cuda ? "" : "warn"}"></i><span><b>${esc(g.name)}</b>${g.cuda ? ` · ${g.vram_gb} GB` : ""}</span>`;
    $("#chipGpu").title = `CUDA ${g.cuda_version || "–"} · PyTorch ${g.torch || "–"} · compute ${g.capability || "–"} · profile ${st.profile.name}`;
    const tot = live.mem_total_gb || g.vram_gb, used = live.mem_used_gb;
    $("#chipVram .bar span").style.width = tot && used != null ? `${Math.min(100, (used / tot) * 100)}%` : "0";
    $("#chipVram .val").textContent = used != null ? `${used}/${tot} GB${live.util != null ? ` · ${live.util}%` : ""}` : "–";
    $("#chipEnc").innerHTML = st.nvenc ? `Encoder <b>NVENC</b>` : `Encoder <b>CPU</b>`;
    $("#chipEnc").title = st.nvenc ? "GPU video encoder available" : "No NVENC on this GPU (e.g. A100) – x264/x265 on CPU";
    $("#chipDisk").innerHTML = `Disk <b>${st.disk_free_gb} GB</b> free`;
    const busy = st.busy;
    $("#chipState").innerHTML = `<i class="dot ${busy ? "busy" : "idle"}"></i><span>${busy ? "Processing" : st.queue ? `${st.queue} queued` : "Idle"}</span>`;
    $("#limitHint").textContent = `max ${st.limits.max_upload_gb} GB · ${st.limits.max_duration_min} min`;
    $("#driveBtn").classList.toggle("hidden", !st.drive_in);
    $("#driveSaveField").classList.toggle("hidden", !st.drive_out);
    fillModelSelects(st);
    if (busy && st.running_job && (!S.job || S.job.id !== st.running_job)) attachJob(st.running_job);
  } catch (e) { /* ignore transient errors */ }
}
function fillModelSelects(st) {
  const r = $("#optRifeModel"), u = $("#optUpModel");
  if (!r.options.length) {
    for (const [k, v] of Object.entries(st.rife_models)) r.add(new Option(`RIFE ${k}`, k, false, k === getSettings().rife_model));
    r.title = Object.values(st.rife_models).join(" / ");
    for (const [k, v] of Object.entries(st.upscale_models)) { const o = new Option(v + (st.models["sr-" + k] ? "" : " (not installed)"), k); o.disabled = !st.models["sr-" + k]; u.add(o); }
    applySettings(loadSettings());
  }
}

/* ------------------------------------------------------------------ Settings */
function loadSettings() { try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("cvs.settings") || "{}") }; } catch { return { ...DEFAULTS }; } }
function saveSettings(s) { try { localStorage.setItem("cvs.settings", JSON.stringify(s)); } catch {} }
function chipValue(setId, customId) {
  const c = customId && $(customId);
  if (c && c.classList.contains("on") && c.value) return c.value;
  const on = $(`${setId} button.on`); return on ? on.dataset.v : null;
}
function getSettings() {
  const blur = $("#optBlur").value === "on", scene = $("#optScene").value;
  return {
    speed: parseFloat(chipValue("#speedSet", "#speedCustom") || 1),
    fps: chipValue("#fpsSet", "#fpsCustom") || "60",
    resolution: chipValue("#resSet"), stabilization: chipValue("#stabSet"),
    interpolation: $("#optInterp").checked, rife_model: $("#optRifeModel").value || "4.25", rife_scale: $("#optRifeScale").value,
    scene_detect: scene !== "off", scene_sensitivity: scene === "off" ? "normal" : scene,
    motion_blur: blur, shutter: parseFloat($("#optShutter").value),
    upscale_ai: $("#optUpAI").checked, upscale_model: $("#optUpModel").value || "general",
    ai_detail: parseFloat($("#optDetail").value), ai_denoise: parseFloat($("#optAiDn").value),
    denoise: $("#optDenoise").value, sharpen: parseFloat($("#optSharpen").value),
    stab_border: $("#optBorder").value, stab_max_crop: parseFloat($("#optCrop").value), stab_tripod: $("#optTripod").value === "1", stab_engine: $("#optStabEngine").value,
    codec: $("#optCodec").value, quality: $("#optQuality").value, encoder: $("#optEncoder").value,
    audio: $("#optAudio").value, hdr: $("#optHdr").value,
    trim_start: parseFloat($("#optTrimS").value) || 0, trim_end: parseFloat($("#optTrimE").value) || 0,
    output_name: $("#optName").value.trim(), save_to_drive: $("#optDriveSave").checked,
  };
}
function setChip(setId, customId, v) {
  const btns = $$(`${setId} button`); let hit = false;
  btns.forEach((b) => { const on = String(b.dataset.v) === String(v) || (!isNaN(+v) && +b.dataset.v === +v && b.dataset.v !== "source"); b.classList.toggle("on", on && !hit); if (on) hit = true; });
  if (customId) { const c = $(customId); c.classList.toggle("on", !hit); if (!hit) c.value = v; else c.value = ""; }
}
function applySettings(s) {
  setChip("#speedSet", "#speedCustom", s.speed); setChip("#fpsSet", "#fpsCustom", s.fps);
  setChip("#resSet", null, s.resolution); setChip("#stabSet", null, s.stabilization);
  $("#optInterp").checked = !!s.interpolation; if ($("#optRifeModel").options.length) $("#optRifeModel").value = s.rife_model;
  $("#optRifeScale").value = s.rife_scale; $("#optScene").value = s.scene_detect ? s.scene_sensitivity : "off";
  $("#optBlur").value = s.motion_blur ? "on" : "off"; $("#optShutter").value = s.shutter;
  $("#optUpAI").checked = !!s.upscale_ai; if ($("#optUpModel").options.length) $("#optUpModel").value = s.upscale_model;
  $("#optDetail").value = s.ai_detail; $("#optAiDn").value = s.ai_denoise; $("#optDenoise").value = s.denoise; $("#optSharpen").value = s.sharpen;
  $("#optBorder").value = s.stab_border; $("#optCrop").value = s.stab_max_crop; $("#optTripod").value = s.stab_tripod ? "1" : "0"; $("#optStabEngine").value = s.stab_engine || "gpu";
  $("#optCodec").value = s.codec; $("#optQuality").value = s.quality; $("#optEncoder").value = s.encoder;
  $("#optAudio").value = s.audio; $("#optHdr").value = s.hdr; $("#optTrimS").value = s.trim_start; $("#optTrimE").value = s.trim_end;
  $("#optName").value = s.output_name || ""; $("#optDriveSave").checked = !!s.save_to_drive;
  syncLabels();
}
function syncLabels() {
  const s = getSettings();
  $("#speedVal").textContent = `${+s.speed}×`;
  $("#fpsVal").textContent = s.fps === "source" ? "source fps" : `${fmtFps(s.fps)} fps`;
  $("#detailOut").textContent = (+s.ai_detail).toFixed(2); $("#aidnOut").textContent = (+s.ai_denoise).toFixed(2);
  $("#sharpOut").textContent = (+s.sharpen).toFixed(1); $("#shutterOut").textContent = (+s.shutter).toFixed(2);
  $("#cropOut").textContent = `${s.stab_max_crop}%`;
  $("#upSub").classList.toggle("off", !s.upscale_ai); $("#dnField").classList.toggle("hidden", s.upscale_model !== "general");
  $("#optRifeModel").disabled = !s.interpolation;
}
function onSettingsChanged() { syncLabels(); saveSettings(getSettings()); schedulePlan(); }

function wireChips(setId, customId) {
  $(setId).addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $$(`${setId} button`).forEach((x) => x.classList.toggle("on", x === b));
    if (customId) { $(customId).classList.remove("on"); $(customId).value = ""; }
    onSettingsChanged();
  });
  if (customId) {
    const c = $(customId);
    c.addEventListener("input", () => { if (c.value) { $$(`${setId} button`).forEach((x) => x.classList.remove("on")); c.classList.add("on"); } onSettingsChanged(); });
  }
}
wireChips("#speedSet", "#speedCustom"); wireChips("#fpsSet", "#fpsCustom"); wireChips("#resSet"); wireChips("#stabSet");
$$("#side input, #side select").forEach((el) => { if (!el.closest(".chipset") && el.id !== "fileInput") el.addEventListener(el.type === "range" || el.type === "text" || el.type === "number" ? "input" : "change", onSettingsChanged); });
$("#resetBtn").addEventListener("click", () => { applySettings(DEFAULTS); onSettingsChanged(); toast("Settings reset"); });

/* ------------------------------------------------------------------ Plan */
function schedulePlan() { clearTimeout(S.planTimer); S.planTimer = setTimeout(updatePlan, 250); }
async function updatePlan() {
  const m = S.media.find((x) => x.id === S.sel);
  const ready = m && m.state === "ready";
  $("#startBtn").disabled = !ready; $("#previewBtn").disabled = !ready;
  if (!m || !m.meta) { $("#planText").textContent = "Select a video to see the processing plan."; ["#pDur", "#pFrames", "#pFps", "#pAi", "#pRes"].forEach((i) => ($(i).textContent = "–")); $("#planWarn").innerHTML = ""; return; }
  try {
    const p = await api("/api/plan", { method: "POST", body: { media_id: m.id, settings: getSettings() } });
    S.lastPlan = p; renderPlan(p, m);
  } catch (e) {
    $("#planText").innerHTML = `<span class="error-text">${esc(e.message)}</span>`; $("#planWarn").innerHTML = ""; $("#startBtn").disabled = true;
  }
}
function renderPlan(p, m) {
  $("#pDur").textContent = `${fmtDur(p.src_duration)} → ${fmtDur(p.out_duration)}`;
  $("#pFrames").textContent = `${p.src_frames} → ${p.out_frames}`;
  $("#pFps").textContent = `${fmtFps(p.src_fps)} → ${fmtFps(p.target_fps)}`;
  $("#pAi").textContent = p.temporal === "rife" ? `${p.ai_frames}` : p.temporal === "blend" ? "blend" : "0";
  $("#pRes").textContent = `${p.width}×${p.height}`;
  const how = {
    rife: `<em>RIFE AI</em> generates ${p.ai_frames} of ${p.out_frames} frames (${p.step < 1 ? `${fmtFps(1 / p.step)}× temporal density` : "fractional sampling"})`,
    blend: `fast-forward: each output frame <em>blends ~${Math.max(1, Math.round(p.step * getSettings().shutter))} real frames</em> (motion blur, conventional)`,
    passthrough: `every output frame is a <em>real source frame</em> – no interpolation needed`,
    decimate: `every ${fmtFps(p.step)}th source frame is used (no blur)`,
    nearest: `in-between frames are <em>repeated</em> (AI interpolation off)`,
  }[p.temporal];
  const parts = [`Speed <em>${+p.speed}×</em>: ${how}.`];
  if (p.stabilization !== "off") parts.push(`Stabilisation <em>${p.stabilization}</em> (${p.stab_engine === "vidstab" ? "classic vidstab, CPU" : "fast, GPU warp"}).`);
  if (p.upscale) parts.push(p.ai_upscale ? `Upscale with <em>Real-ESRGAN</em> ${p.upscale_first ? "before" : "after"} interpolation.` : "Upscale with Lanczos (conventional).");
  if (p.downscale) parts.push("Downscale with Lanczos.");
  parts.push(`Encode <em>${esc(p.encoder)}</em>${p.high_bit ? " 10-bit" : ""}${p.hdr ? " HDR" : ""}, audio ${p.audio ? "tempo-matched" : "none"}.`);
  $("#planText").innerHTML = parts.join(" ");
  $("#planWarn").innerHTML = p.warnings.map((w) => `<li>${esc(w)}</li>`).join("");
}

/* ------------------------------------------------------------------ Media */
async function refreshMedia() {
  try {
    const { media } = await api("/api/media"); S.media = media;
    if (!S.sel && media.length) S.sel = media[0].id;
    if (S.sel && !media.find((m) => m.id === S.sel)) S.sel = media[0]?.id || null;
    renderMedia();
  } catch {}
}
function renderMedia() {
  const list = $("#mediaList");
  list.innerHTML = S.media.map((m) => {
    const meta = m.meta;
    let line = m.state === "ready" || meta ? (meta ? `${meta.width}×${meta.height} · ${fmtFps(meta.fps)}fps · ${fmtDur(meta.duration)}` : "") : "";
    if (m.state === "importing") line = `Copying from Drive… ${Math.round((m.progress || 0) * 100)}%`;
    else if (m.state === "probing") line = "Reading…";
    else if (m.state === "error") line = `⚠ ${m.error || "error"}`;
    return `<div class="media ${m.id === S.sel ? "sel" : ""}" data-id="${m.id}">
      <div class="th">${m.has_thumb ? `<img alt="" loading="lazy" src="/api/media/${m.id}/thumb">` : "…"}</div>
      <div class="minw0"><div class="nm" title="${esc(m.name)}">${esc(m.name)}</div><div class="mt">${esc(line)}</div></div>
      <button class="x" data-del="${m.id}" title="Remove">✕</button></div>`;
  }).join("");
  renderOriginal();
  schedulePlan();
}
$("#mediaList").addEventListener("click", async (e) => {
  const del = e.target.closest("[data-del]");
  if (del) {
    e.stopPropagation();
    if (!confirm("Remove this video from the studio?")) return;
    try { await api(`/api/media/${del.dataset.del}`, { method: "DELETE" }); if (S.sel === del.dataset.del) S.sel = null; refreshMedia(); } catch (err) { toast(err.message, true); }
    return;
  }
  const card = e.target.closest(".media"); if (!card) return;
  S.sel = card.dataset.id; renderMedia(); showPane("preview");
});
let _origShown = null;
function renderOriginal() {
  const m = S.media.find((x) => x.id === S.sel);
  const scr = $("#origScreen");
  if (!m) { scr.innerHTML = `<div class="empty">Upload or select a video</div>`; $("#origMeta").innerHTML = ""; $("#origLine").textContent = "No video selected"; _origShown = null; return; }
  const key = `${m.id}:${m.has_preview}:${m.has_thumb}`;
  if (_origShown !== key) {
    _origShown = key;
    if (m.has_preview) scr.innerHTML = `<video controls playsinline preload="metadata" src="/api/media/${m.id}/preview"></video>`;
    else if (m.has_thumb) scr.innerHTML = `<img alt="" src="/api/media/${m.id}/thumb"><div class="empty note">Preparing preview…</div>`;
    else scr.innerHTML = `<div class="empty">${m.state === "error" ? esc(m.error) : "Preparing…"}</div>`;
  }
  const mm = m.meta;
  $("#origLine").textContent = m.name;
  if (!mm) { $("#origMeta").innerHTML = ""; return; }
  const rows = [
    ["Resolution", `${mm.width}×${mm.height}${mm.rotation ? ` (rot ${mm.rotation}°)` : ""}`],
    ["Frame rate", `${fmtFps(mm.fps)} fps${mm.vfr ? " VFR" : ""}`], ["Duration", fmtDur(mm.duration)], ["Frames", mm.frames],
    ["Codec", `${mm.codec} ${mm.bit_depth}-bit${mm.hdr ? " HDR" : ""}`], ["Audio", mm.has_audio ? `${mm.audio_codec} ${mm.audio_rate / 1000}kHz ${mm.audio_channels}ch` : "none"],
    ["Bitrate", mm.bitrate ? `${(mm.bitrate / 1e6).toFixed(1)} Mb/s` : "–"], ["Size", fmtBytes(m.size_bytes)],
  ];
  if (mm.gyro_streams && mm.gyro_streams.length) rows.push(["Gyro data", mm.gyro_streams.join(", ")]);
  $("#origMeta").innerHTML = rows.map(([k, v]) => `<div><dt>${k}</dt><dd title="${esc(v)}">${esc(v)}</dd></div>`).join("");
}

/* ------------------------------------------------------------------ Upload (chunked + resumable) */
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) uploadFile(f); });
drop.addEventListener("click", (e) => { if (S.upload || e.target.closest("button")) { e.preventDefault(); return; } });
$("#fileInput").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) uploadFile(f); e.target.value = ""; });
$("#upCancel").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); if (S.upload) S.upload.cancel = true; });

function putChunk(url, blob, onProgress, ctl) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest(); ctl.xhr = x;
    x.open("PUT", url); x.setRequestHeader("X-Studio-Request", "1"); x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = (e) => onProgress(e.loaded);
    x.onload = () => { let d = {}; try { d = JSON.parse(x.responseText); } catch {} resolve({ status: x.status, data: d }); };
    x.onerror = () => reject(new Error("network error")); x.onabort = () => reject(new Error("aborted"));
    x.send(blob);
  });
}
async function uploadFile(file) {
  if (S.upload) return toast("An upload is already running", true);
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  const lim = S.status?.limits?.max_upload_gb;
  if (lim && file.size > lim * 1024 ** 3) return toast(`File is larger than ${lim} GB – use the Google Drive input`, true);
  const ctl = (S.upload = { cancel: false });
  $("#upProg").classList.remove("hidden"); $("#upName").textContent = file.name; $("#upBar").style.width = "0";
  const t0 = performance.now();
  try {
    const init = await api("/api/upload/init", { method: "POST", body: { name: file.name, size: file.size } });
    ctl.id = init.id;
    // Adaptive chunk size: aim for ~15 s per request (Cloudflare drops requests after ~100 s),
    // between 4 MB and the server maximum (well below Cloudflare's 100 MB body limit).
    const MAXC = init.chunk_bytes || 32 * 1024 * 1024, MINC = 4 * 1024 * 1024;
    let CH = 8 * 1024 * 1024;
    let off = 0;
    while (off < file.size) {
      if (ctl.cancel) throw new Error("Upload cancelled");
      const blob = file.slice(off, Math.min(off + CH, file.size));
      const tc = performance.now(), off0 = off;
      let attempt = 0;
      for (;;) {
        try {
          const r = await putChunk(`/api/upload/${init.id}?offset=${off}`, blob, (n) => {
            const done = off + n, pct = (done / file.size) * 100, sec = (performance.now() - t0) / 1000;
            $("#upBar").style.width = `${pct}%`; $("#upPct").textContent = `${pct.toFixed(1)}%`;
            $("#upSpeed").textContent = `${fmtBytes(done)} / ${fmtBytes(file.size)} · ${fmtBytes(done / Math.max(sec, 0.1))}/s`;
          }, ctl);
          if (r.status === 409 && r.data.received != null) { off = r.data.received; break; }
          if (r.status === 401) { showLogin(); throw new Error("Session expired"); }
          if (r.status < 200 || r.status >= 300) throw new Error(r.data.error || `HTTP ${r.status}`);
          off = r.data.received;
          const bps = (off - off0) / Math.max(0.05, (performance.now() - tc) / 1000);
          CH = Math.max(MINC, Math.min(MAXC, Math.round((bps * 15) / MINC) * MINC));
          break;
        } catch (err) {
          if (ctl.cancel || /expired/.test(err.message) || ++attempt > 6) throw err;
          CH = MINC;
          $("#upSpeed").textContent = `Connection problem – retrying (${attempt})…`;
          await sleep(1000 * 2 ** Math.min(attempt, 4));
          try { const st = await api(`/api/upload/${init.id}`); off = st.received; } catch {}
        }
      }
    }
    $("#upSpeed").textContent = "Checking video…";
    const m = await api(`/api/upload/${init.id}/finish`, { method: "POST" });
    S.sel = m.id; toast("Upload complete"); await refreshMedia();
  } catch (err) {
    toast(err.message, true);
    if (ctl.id) api(`/api/upload/${ctl.id}`, { method: "DELETE" }).catch(() => {});
  } finally {
    S.upload = null; $("#upProg").classList.add("hidden");
  }
}

/* ------------------------------------------------------------------ Drive */
$("#driveBtn").addEventListener("click", async () => {
  const box = $("#driveList");
  if (!box.classList.contains("hidden")) { box.classList.add("hidden"); return; }
  try {
    const d = await api("/api/drive");
    box.innerHTML = d.files.length ? d.files.map((f) => `<div class="drive-item" data-name="${esc(f.name)}"><span>${esc(f.name)}</span><span>${fmtBytes(f.size)}</span></div>`).join("")
      : `<div class="drive-item"><span class="muted">No videos in MyDrive/${esc((d.folder || "").replace(/^MyDrive\//, ""))}</span></div>`;
    box.classList.remove("hidden");
  } catch (err) { toast(err.message, true); }
});
$("#driveList").addEventListener("click", async (e) => {
  const it = e.target.closest("[data-name]"); if (!it) return;
  try { const m = await api("/api/drive/import", { method: "POST", body: { name: it.dataset.name } }); S.sel = m.id; $("#driveList").classList.add("hidden"); toast("Importing from Drive…"); refreshMedia(); }
  catch (err) { toast(err.message, true); }
});

/* ------------------------------------------------------------------ Jobs */
async function startJob(preview) {
  const m = S.media.find((x) => x.id === S.sel); if (!m) return;
  const s = getSettings();
  if (preview) { s.trim_end = Math.min((s.trim_start || 0) + 5, m.meta.duration); s.output_name = s.output_name ? `${s.output_name}_test` : ""; }
  $("#startBtn").disabled = true;
  try {
    const j = await api("/api/jobs", { method: "POST", body: { media_id: m.id, settings: s } });
    toast(preview ? "5-second test started" : "Processing started");
    attachJob(j.id); showPane("output");
  } catch (err) { toast(err.message, true); }
  finally { $("#startBtn").disabled = false; }
}
$("#startBtn").addEventListener("click", () => startJob(false));
$("#previewBtn").addEventListener("click", () => startJob(true));
$("#cancelBtn").addEventListener("click", async () => { if (S.job && confirm("Cancel this job?")) { try { await api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }); } catch (err) { toast(err.message, true); } } });

function attachJob(id) {
  S.job = { id }; S.jobLogN = 0; $("#log").textContent = ""; $("#errorBox").classList.add("hidden");
  setTab("log"); pollJob();
}
async function pollJob() {
  if (!S.job) return;
  const id = S.job.id;
  try {
    const j = await api(`/api/jobs/${id}?since=${S.jobLogN}`);
    if (!S.job || S.job.id !== id) return;
    j._mediaSynced = S.job._mediaSynced; S.job = j; renderJob(j);
    if (j.status === "queued" || j.status === "running") setTimeout(pollJob, 1000);
    else { refreshHistory(); refreshStatus(); }
  } catch (e) { setTimeout(pollJob, 3000); }
}
function logClass(l) { return /ERROR|FAILED|Traceback/.test(l) ? "e" : /Note:|memory low|\bwarning\b/i.test(l) ? "w" : /Check .*: OK|Done in/.test(l) ? "ok" : ""; }
function renderJob(j) {
  const run = j.status === "running", q = j.status === "queued";
  $("#stageText").textContent = q ? `Queued${j.queue_position ? ` (#${j.queue_position})` : ""}` : j.status === "done" ? "Finished" : j.status === "failed" ? "Failed" : j.status === "cancelled" ? "Cancelled" : (j.stage || "Working");
  $("#stageSub").textContent = j.media_name ? `· ${j.media_name}` : "";
  $("#stageDot").className = `dot ${run || q ? "busy" : j.status === "done" ? "" : j.status === "failed" ? "bad" : "idle"}`;
  const pct = Math.round((j.progress || 0) * 1000) / 10;
  const bar = $("#progBar"); bar.style.width = `${j.status === "done" ? 100 : pct}%`; bar.classList.toggle("run", run);
  const st = j.stats || {};
  $("#pStats").innerHTML = run || j.status === "done" ? [
    `<span><b>${j.status === "done" ? 100 : pct}%</b></span>`,
    st.out_total ? `<span>frame <b>${st.out_frame || 0}</b>/${st.out_total}</span>` : st.stab_total ? `<span>analysed <b>${st.stab_frame || 0}</b>/${st.stab_total}</span>` : "",
    st.fps != null ? `<span><b>${st.fps}</b> fps</span>` : "",
    run && st.eta != null ? `<span>ETA <b>${fmtEta(st.eta)}</b></span>` : "",
    st.vram_gb != null ? `<span>VRAM <b>${st.vram_gb} GB</b></span>` : "",
    st.ai_frames ? `<span>AI <b>${st.ai_frames}</b></span>` : "",
  ].join("") : "";
  $("#cancelBtn").classList.toggle("hidden", !(run || q));
  if (j.logs && j.logs.length) {
    const log = $("#log"), atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    const frag = document.createDocumentFragment();
    for (const l of j.logs) { const d = document.createElement("div"); d.textContent = l; const c = logClass(l); if (c) d.className = c; frag.appendChild(d); }
    log.appendChild(frag); S.jobLogN = j.log_total;
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  const eb = $("#errorBox");
  if (j.status === "failed" && j.error) { eb.textContent = j.error; eb.classList.remove("hidden"); } else eb.classList.add("hidden");
  if (j.media_id && !S.job._mediaSynced && S.media.some((m) => m.id === j.media_id)) {
    S.job._mediaSynced = true;
    if (S.sel !== j.media_id) { S.sel = j.media_id; renderMedia(); }
  }
  if (j.status === "done") { renderResult(j); setTab("result"); }
}
function renderResult(j) {
  const r = j.result || {}, v = r.validation || {}, p = j.plan || {};
  const scr = $("#outScreen");
  const want = `/api/jobs/${j.id}/preview`;
  if (!scr.querySelector(`video[src="${want}"]`)) scr.innerHTML = `<video controls playsinline preload="metadata" src="${want}"></video>`;
  $("#outLine").textContent = j.output_name;
  const rows = [["Resolution", `${p.width}×${p.height}`], ["Frame rate", `${fmtFps(v.fps)} fps`], ["Duration", fmtDur(v.video_duration)],
    ["Frames", v.frames], ["Codec", `${v.codec}${p.high_bit ? " 10-bit" : ""}`], ["Size", fmtBytes(v.size_bytes)], ["Time", `${r.seconds}s`],
    ["AI frames", (r.stats || {}).ai ?? 0]];
  $("#outMeta").innerHTML = rows.map(([k, val]) => `<div><dt>${k}</dt><dd>${esc(val)}</dd></div>`).join("");
  const checks = (v.checks || []).map((c) => `<div class="check ${c.ok ? "ok" : "bad"}"><i>${c.ok ? "✓" : "✕"}</i><div>${esc(c.name)}<small>${esc(c.detail)}</small></div></div>`).join("");
  const drive = S.status?.drive_out;
  $("#result").innerHTML = `<div class="row"><b>${esc(j.output_name)}</b><span class="muted">${v.ok ? "All checks passed" : "Some checks failed – see below"}</span></div>
    <div class="checks">${checks}</div>
    <div class="result-actions">
      <a class="btn primary" href="/api/jobs/${j.id}/download" download>⬇ Download (${fmtBytes(v.size_bytes)})</a>
      ${drive ? `<button class="btn ghost" id="toDrive">${j.saved_to_drive ? "Saved to Drive ✓" : "Save to Google Drive"}</button>` : ""}
      <button class="btn ghost" id="showLog">View log</button>
    </div>`;
  $("#showLog").onclick = () => setTab("log");
  const td = $("#toDrive");
  if (td) td.onclick = async () => { td.disabled = true; try { const d = await api(`/api/jobs/${j.id}/drive`, { method: "POST" }); td.textContent = "Saved to Drive ✓"; toast(`Saved to ${d.path}`); } catch (err) { toast(err.message, true); td.disabled = false; } };
}

async function refreshHistory() {
  try {
    const { jobs } = await api("/api/jobs");
    $("#history").innerHTML = jobs.length ? jobs.map((j) => {
      const p = j.plan || {};
      return `<div class="job" data-id="${j.id}"><div class="nm">${esc(j.output_name)}</div><span class="st ${j.status}">${j.status}</span>
        <div class="mt">${esc(j.media_name)} · ${+p.speed}× · ${fmtFps(p.target_fps)} fps · ${p.width}×${p.height} · ${new Date(j.created * 1000).toLocaleTimeString()}
        ${j.status !== "running" && j.status !== "queued" ? ` · <button class="link" data-jdel="${j.id}">delete</button>` : ""}</div></div>`;
    }).join("") : `<p class="muted">No jobs yet.</p>`;
  } catch {}
}
$("#history").addEventListener("click", async (e) => {
  const d = e.target.closest("[data-jdel]");
  if (d) { e.stopPropagation(); if (!confirm("Delete this job and its output file?")) return; try { await api(`/api/jobs/${d.dataset.jdel}`, { method: "DELETE" }); refreshHistory(); } catch (err) { toast(err.message, true); } return; }
  const it = e.target.closest(".job"); if (it) { $("#outScreen").innerHTML = ""; attachJob(it.dataset.id); }
});

/* ------------------------------------------------------------------ Tabs */
function setTab(t) {
  $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === t));
  $$(".tab-body [data-t]").forEach((el) => el.classList.toggle("hidden", el.dataset.t !== t));
  if (t === "history") refreshHistory();
}
$("#tabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setTab(b.dataset.t); });
function showPane(name) {
  if (!window.matchMedia("(max-width: 720px)").matches) return;
  $$("#mobileTabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$("[data-pane]").forEach((el) => el.classList.toggle("show", el.dataset.pane === name));
  window.scrollTo({ top: 0 });
}
$("#mobileTabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) showPane(b.dataset.tab); });
$$("[data-pane]").forEach((el) => el.classList.toggle("show", el.dataset.pane === "source"));

/* ------------------------------------------------------------------ Boot */
let _booted = false;
async function boot() {
  showApp();
  applySettings(loadSettings());
  await refreshStatus();
  await refreshMedia();
  refreshHistory();
  if (!_booted) {
    _booted = true;
    setInterval(refreshStatus, 4000);
    setInterval(() => { if (S.media.some((m) => (m.state !== "ready" && m.state !== "error") || m.preview_state === "pending")) refreshMedia(); }, 2000);
  }
  if (!S.job) {
    try { const { jobs } = await api("/api/jobs"); const j = jobs.find((x) => x.status === "running" || x.status === "queued") || jobs[0]; if (j) attachJob(j.id); } catch {}
  }
}
(async () => {
  try { const s = await (await fetch("/api/session", { credentials: "same-origin" })).json(); if (s.authenticated) boot(); else showLogin(); }
  catch { showLogin(); }
})();
