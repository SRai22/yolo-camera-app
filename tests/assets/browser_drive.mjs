// Drives the real page in headless Chromium over the DevTools protocol (Node 22 built-in WebSocket; no packages).
// usage: node browser_drive.mjs DEBUG_PORT UI_PORT   -> prints one JSON object with observations
const [debugPort, uiPort] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const base = `http://127.0.0.1:${debugPort}`;
let tab;
for (let i = 0; i < 60 && !tab; i++) {
  try { tab = await (await fetch(`${base}/json/new?http://127.0.0.1:${uiPort}/`, { method: "PUT" })).json(); } catch { await sleep(250); }
}
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0; const pending = new Map(); const problems = [];
ws.addEventListener("message", (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
  if (d.method === "Runtime.exceptionThrown") problems.push("exception: " + JSON.stringify(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
  if (d.method === "Log.entryAdded" && d.params.entry.level === "error") problems.push("console error: " + d.params.entry.text + " " + (d.params.entry.url || ""));
});
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result.result.value;
await send("Runtime.enable"); await send("Log.enable");
await sleep(2500);
const status = () => ev(`fetch('/api/status').then(r=>r.json()).then(s=>({running:s.running,box:s.settings.box_conf,cls:s.settings.class_conf,nms:s.settings.nms_iou,perclass:s.settings.check_class_id,dets:s.detections.length,camera:s.camera.index,viewers:s.viewers}))`);
const click = (id) => ev(`document.getElementById('${id}').click()`);
const text = (id) => ev(`document.getElementById('${id}').textContent`);
const setRange = (id, v) => ev(`(()=>{const e=document.getElementById('${id}'); e.value='${v}'; e.dispatchEvent(new Event('input',{bubbles:true}));})()`);
const out = {};
out.videoLoaded = await ev(`document.getElementById('video').naturalWidth`);
out.pills = [await text("pill-server"), await text("pill-camera")];
out.initial = await status(); out.toggle0 = await text("toggle");
await click("toggle"); await sleep(800);
out.paused = await status(); out.toggle1 = await text("toggle"); out.bannerPaused = await text("banner");
await click("toggle"); await sleep(1200);
out.resumed = await status();
await setRange("box-conf", 0.8); await setRange("class-conf", 0.25); await setRange("nms-iou", 0.3); await sleep(1800);   // longer than the poll hold time
out.sliders = await status();
out.sliderLabels = [await text("box-conf-val"), await text("class-conf-val"), await text("nms-iou-val")];
out.sliderPositions = await ev(`['box-conf','class-conf','nms-iou'].map(i=>document.getElementById(i).value).join(',')`);
await click("per-class"); await sleep(700); out.perClassOn = (await status()).perclass;
await click("per-class"); await sleep(700); out.perClassOff = (await status()).perclass;
out.cameraOptions = await ev(`Array.from(document.getElementById('camera').options).map(o=>o.value+':'+o.textContent).join('|')`);
await ev(`(()=>{const c=document.getElementById('camera'); c.value='2'; c.dispatchEvent(new Event('change',{bubbles:true}));})()`); await sleep(1500);
out.cameraAfter = (await status()).camera;
out.table = await ev(`document.getElementById('dets').innerText.replace(/\\s+/g,' ').trim()`);
out.counts = await ev(`document.getElementById('counts').innerText.replace(/\\s+/g,' ').trim()`);
out.xssFlag = await ev(`typeof window.__xss`);
out.imgInTable = await ev(`document.querySelectorAll('#dets img, #counts img').length`);
out.problems = problems;
console.log(JSON.stringify(out));
ws.close();
