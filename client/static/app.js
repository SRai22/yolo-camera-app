"use strict";
// Plain JS, no libraries. All server-provided text is inserted with textContent, never parsed as markup.
const els = {
  video: document.getElementById("video"),
  noVideo: document.getElementById("no-video"),
  pillServer: document.getElementById("pill-server"),
  pillCamera: document.getElementById("pill-camera"),
  fps: document.getElementById("fps"),
  rtt: document.getElementById("rtt"),
  banner: document.getElementById("banner"),
  frameSize: document.getElementById("frame-size"),
  timings: document.getElementById("timings"),
  total: document.getElementById("total"),
  counts: document.getElementById("counts"),
  dets: document.getElementById("dets"),
  noDets: document.getElementById("no-dets"),
  toggle: document.getElementById("toggle"),
  camera: document.getElementById("camera"),
  boxConf: document.getElementById("box-conf"),
  boxConfVal: document.getElementById("box-conf-val"),
  classConf: document.getElementById("class-conf"),
  classConfVal: document.getElementById("class-conf-val"),
  nmsIou: document.getElementById("nms-iou"),
  nmsIouVal: document.getElementById("nms-iou-val"),
  perClass: document.getElementById("per-class"),
};

let running = true;
const lastEdit = {};         // control key -> time of the user's last change; the status poll must not overwrite it for a while
const HOLD_MS = 1500;

function recentlyEdited(key) { return Date.now() - (lastEdit[key] || 0) < HOLD_MS; }

async function post(body) {
  const r = await fetch("/api/settings", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const js = await r.json().catch(() => ({}));
  if (!r.ok) { showBanner(js.error || ("Request failed: " + r.status)); return null; }
  return js;
}

function showBanner(text) {
  els.banner.textContent = text;
  els.banner.hidden = !text;
}

function setPill(el, ok, text) {
  el.textContent = text;
  el.className = "pill " + (ok ? "ok" : "bad");
}

function renderDetections(dets, counts) {
  els.total.textContent = String(dets.length);
  els.counts.replaceChildren(...Object.entries(counts).map(([label, n]) => {
    const li = document.createElement("li");
    li.textContent = label + " × " + n;
    return li;
  }));
  els.dets.replaceChildren(...dets.map((d) => {
    const tr = document.createElement("tr");
    for (const text of [d.label, Math.round(d.confidence * 100) + "%", [d.x, d.y, d.w, d.h].join(", ")]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.appendChild(td);
    }
    return tr;
  }));
  els.noDets.hidden = dets.length > 0;
}

function applyStatus(s) {
  running = s.running;
  setPill(els.pillServer, s.server_ok, "Server: " + (s.server_ok ? "ok" : "down"));
  const cam = s.camera;
  const camOk = cam.opened && !cam.error;
  setPill(els.pillCamera, camOk, "Camera: " + (camOk ? "ok" : (cam.ended ? "ended" : "missing")));
  els.fps.textContent = s.fps.toFixed(1);
  els.rtt.textContent = String(Math.round(s.rtt_ms));
  els.noVideo.textContent = camOk ? "Waiting for frames…" : "No camera signal";

  let banner = "";
  if (!camOk && !cam.ended) banner = "Camera not available" + (cam.error ? ": " + cam.error : "") + ". Retrying…";
  else if (cam.ended) banner = "The video file has ended.";
  else if (!s.server_ok) banner = "Inference server not reachable" + (s.server_error ? " (" + s.server_error + ")" : "") + ". Retrying…";
  else if (!s.running) banner = "Detection is paused.";
  showBanner(banner);

  els.toggle.textContent = s.running ? "Pause detection" : "Resume detection";
  els.toggle.classList.toggle("paused", !s.running);
  els.frameSize.textContent = s.frame ? s.frame.width + " × " + s.frame.height : "–";
  const t = s.timings || {};
  els.timings.textContent = s.frame
    ? "decode " + Math.round(t.decode_ms || 0) + " · pre " + Math.round(t.preprocess_ms || 0) + " · engine " + Math.round(t.inference_ms || 0) + " · post " + Math.round(t.postprocess_ms || 0) + " ms"
    : "–";
  renderDetections(s.detections, s.counts);

  const st = s.settings;
  syncSlider(els.boxConf, els.boxConfVal, "box_conf", st.box_conf, 0.5);
  syncSlider(els.classConf, els.classConfVal, "class_conf", st.class_conf, 0.4);
  syncSlider(els.nmsIou, els.nmsIouVal, "nms_iou", st.nms_iou, 0.5);
  if (!recentlyEdited("check_class_id")) els.perClass.checked = st.check_class_id === true;
  if (cam.index !== null && !recentlyEdited("camera") && document.activeElement !== els.camera) els.camera.value = String(cam.index);
  els.camera.disabled = !cam.live;
}

function syncSlider(input, output, key, value, fallback) {
  if (document.activeElement === input || recentlyEdited(key)) return;
  setSlider(input, output, value, fallback);
}

function setSlider(input, output, value, fallback) {
  const v = value === null || value === undefined ? fallback : value;
  input.value = String(v);
  output.textContent = Number(v).toFixed(2);
}

async function poll() {
  try {
    const r = await fetch("/api/status", { cache: "no-store" });
    applyStatus(await r.json());
  } catch (e) {
    setPill(els.pillServer, false, "UI: disconnected");
    showBanner("Lost connection to the camera app. Is it still running?");
  }
}

async function loadCameras() {
  try {
    const js = await (await fetch("/api/cameras", { cache: "no-store" })).json();
    els.camera.replaceChildren(...js.cameras.map((c) => {
      const o = document.createElement("option");
      o.value = String(c.index);
      o.textContent = c.name;
      return o;
    }));
    if (js.current !== null) els.camera.value = String(js.current);
  } catch (e) { /* the status poll reports connection problems */ }
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

function wireSlider(input, output, key) {
  const send = debounce((v) => post({ [key]: v }), 120);
  input.addEventListener("input", () => {
    const v = Number(input.value);          // captured now: the poll must never change what gets sent
    lastEdit[key] = Date.now();
    output.textContent = v.toFixed(2);
    send(v);
  });
}

wireSlider(els.boxConf, els.boxConfVal, "box_conf");
wireSlider(els.classConf, els.classConfVal, "class_conf");
wireSlider(els.nmsIou, els.nmsIouVal, "nms_iou");
els.perClass.addEventListener("change", () => { lastEdit.check_class_id = Date.now(); post({ check_class_id: els.perClass.checked }); });
els.toggle.addEventListener("click", () => post({ running: !running }));
els.camera.addEventListener("change", () => { lastEdit.camera = Date.now(); post({ camera: Number(els.camera.value) }); });

// the MJPEG <img> stops if the connection drops (e.g. the app restarted): reconnect
els.video.addEventListener("error", () => { setTimeout(() => { els.video.src = "/stream.mjpg?t=" + Date.now(); }, 1000); });

loadCameras();
poll();
setInterval(poll, 250);
