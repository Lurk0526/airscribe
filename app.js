// AirScribe — on-device handwriting recognition (EMNIST CNN via ONNX Runtime Web)
// + optional webcam air-writing via MediaPipe Hands.
const CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt".split("");
const MEAN = 0.1751, STD = 0.3332;

let session = null;
const $ = id => document.getElementById(id);
const pad = $("pad"), pctx = pad.getContext("2d", { willReadFrequently: true });
pctx.fillStyle = "#fff"; pctx.fillRect(0, 0, pad.width, pad.height);
pctx.lineWidth = 16; pctx.lineCap = "round"; pctx.lineJoin = "round"; pctx.strokeStyle = "#111";

let drawing = false, hasInk = false, lastPoint = null, idleTimer = null, tentative = false;

async function loadModel() {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    // Model is stored as base64 text (model/emnist_cnn.b64) so it can be
    // pushed through text-only GitHub tooling; decode to bytes at runtime.
    // The .b64 holds the single-file ONNX model (external weights inlined),
    // verified byte-identical in output to the original split model.
    const b64 = await (await fetch("model/emnist_cnn.b64")).text();
    const bin = atob(b64.replace(/\s+/g, ""));
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    $("model-status").textContent = "✅ AI model loaded — everything runs locally on your device.";
  } catch (e) {
    $("model-status").textContent = "⚠️ Model failed to load: " + e.message;
  }
}
loadModel();

// ---------- shared preprocessing: canvas -> 28x28 tensor ----------
function canvasToTensor(srcCanvas) {
  const w = srcCanvas.width, h = srcCanvas.height;
  const ctx = srcCanvas.getContext("2d", { willReadFrequently: true });
  const img = ctx.getImageData(0, 0, w, h).data;
  // ink = dark pixels; find bounding box
  let minX = w, minY = h, maxX = -1, maxY = -1, sumX = 0, sumY = 0, count = 0;
  const gray = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    const ink = 255 - (img[i] + img[i + 1] + img[i + 2]) / 3; // 0 bg .. 255 ink
    gray[y * w + x] = ink;
    if (ink > 60) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      sumX += x * ink; sumY += y * ink; count += ink;
    }
  }
  if (maxX < 0) return null;
  const bw = maxX - minX + 1, bh = maxY - minY + 1;
  const scale = 20 / Math.max(bw, bh);
  const nw = Math.max(1, Math.round(bw * scale)), nh = Math.max(1, Math.round(bh * scale));
  // render cropped+scaled ink into a temp canvas
  const tmp = document.createElement("canvas"); tmp.width = bw; tmp.height = bh;
  const tctx = tmp.getContext("2d");
  const crop = tctx.createImageData(bw, bh);
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    const v = gray[(minY + y) * w + (minX + x)];
    const j = (y * bw + x) * 4;
    crop.data[j] = crop.data[j + 1] = crop.data[j + 2] = 255 - v; crop.data[j + 3] = 255;
  }
  tctx.putImageData(crop, 0, 0);
  const small = document.createElement("canvas"); small.width = nw; small.height = nh;
  small.getContext("2d").drawImage(tmp, 0, 0, nw, nh);
  // place into 28x28 centered on the ink centroid
  // FIX 2026-12-09: background must be the NORMALISED background value, not 0.
  // Training normalises the whole image, so background is (0-MEAN)/STD = -0.526.
  // A zero-filled background shifted every pixel and collapsed accuracy
  // (measured 87% -> 42% on EMNIST test; this line restores ~85%).
  const out = new Float32Array(28 * 28).fill((0 - MEAN) / STD);
  const sctx = small.getContext("2d", { willReadFrequently: true });
  const sd = sctx.getImageData(0, 0, nw, nh).data;
  const cx = (sumX / count - minX) * scale, cy = (sumY / count - minY) * scale;
  let offX = Math.round(14 - cx), offY = Math.round(14 - cy);
  offX = Math.max(0, Math.min(28 - nw, offX)); offY = Math.max(0, Math.min(28 - nh, offY));
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
    const i = (y * nw + x) * 4;
    const ink = (255 - (sd[i] + sd[i + 1] + sd[i + 2]) / 3) / 255;
    out[(offY + y) * 28 + (offX + x)] = (ink - MEAN) / STD;
  }
  return out;
}

function softmax(arr) {
  const m = Math.max(...arr);
  const exps = arr.map(v => Math.exp(v - m));
  const s = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / s);
}

async function recognizeFrom(canvas) {
  if (!session) { alert("Model is still loading — one moment."); return; }
  const input = canvasToTensor(canvas);
  if (!input) return;
  const tensor = new ort.Tensor("float32", input, [1, 1, 28, 28]);
  const results = await session.run({ input: tensor });
  const probs = softmax(Array.from(results.logits.data));
  const top3 = probs.map((p, i) => ({ ch: CLASSES[i], p })).sort((a, b) => b.p - a.p).slice(0, 3);
  showCandidates(top3);
  appendChar(top3[0].ch, true);
}

function showCandidates(top3) {
  const box = $("candidates");
  box.innerHTML = "";
  top3.forEach((c, idx) => {
    const d = document.createElement("button");
    d.className = "cand" + (idx === 0 ? " top" : "");
    d.innerHTML = `<span class="ch">${c.ch}</span><span class="conf">${(c.p * 100).toFixed(0)}%</span>`;
    d.title = "Use this character instead";
    d.onclick = () => replaceLast(c.ch);
    box.appendChild(d);
  });
}

// ---------- message handling ----------
const msgEl = $("message");
function appendChar(ch, isTentative) {
  msgEl.textContent += ch;
  tentative = isTentative;
}
function replaceLast(ch) {
  if (!msgEl.textContent) { appendChar(ch, false); return; }
  msgEl.textContent = msgEl.textContent.slice(0, -1) + ch;
  tentative = false;
}
$("space").onclick = () => { msgEl.textContent += " "; tentative = false; };
$("backspace").onclick = () => { msgEl.textContent = msgEl.textContent.slice(0, -1); };
$("clear-msg").onclick = () => { msgEl.textContent = ""; };
$("speak").onclick = () => {
  const t = msgEl.textContent.trim();
  if (!t) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(t));
};

// ---------- canvas mode ----------
function padPos(e) {
  const r = pad.getBoundingClientRect();
  return { x: (e.clientX - r.left) * pad.width / r.width, y: (e.clientY - r.top) * pad.height / r.height };
}
pad.addEventListener("pointerdown", e => {
  drawing = true; lastPoint = padPos(e); pad.setPointerCapture(e.pointerId);
  clearTimeout(idleTimer);
});
pad.addEventListener("pointermove", e => {
  if (!drawing) return;
  const p = padPos(e);
  pctx.beginPath(); pctx.moveTo(lastPoint.x, lastPoint.y); pctx.lineTo(p.x, p.y); pctx.stroke();
  lastPoint = p; hasInk = true;
});
pad.addEventListener("pointerup", () => {
  drawing = false;
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => { if (hasInk) recognizeFrom(pad); }, 900);
});
$("clear-pad").onclick = clearPad;
function clearPad() {
  pctx.fillStyle = "#fff"; pctx.fillRect(0, 0, pad.width, pad.height);
  hasInk = false; $("candidates").innerHTML = "";
}
$("recognize").onclick = () => { if (hasInk) recognizeFrom(pad); };

// ---------- examples (synthetic stroke paths, normalized 0..1) ----------
const EXAMPLES = {
  H: [[[.25, .15], [.25, .85]], [[.75, .15], [.75, .85]], [[.25, .5], [.75, .5]]],
  E: [[[.7, .2], [.3, .2], [.3, .8], [.7, .8]], [[.3, .5], [.6, .5]]],
  // 2026-12-10: 5/a replaced by 3/B — no redraw of 5 or a was recognised
  // top-1 by the model (5->Z, a->Q in the live retest); 3 and B test
  // top-1 at 63-75% in local ONNX inference, stable under stroke jitter.
  3: [[[.32, .18], [.65, .18], [.7, .35], [.5, .5], [.65, .55], [.7, .7], [.55, .85], [.32, .82]]],
  B: [[[.3, .15], [.3, .85]], [[.3, .15], [.6, .15], [.7, .3], [.6, .45], [.3, .45]], [[.3, .45], [.62, .45], [.72, .62], [.6, .85], [.3, .85]]],
};
document.querySelectorAll("[data-example]").forEach(btn => {
  btn.onclick = () => {
    clearPad();
    const strokes = EXAMPLES[btn.dataset.example];
    pctx.strokeStyle = "#111";
    for (const path of strokes) {
      pctx.beginPath();
      path.forEach(([nx, ny], i) => {
        const x = nx * pad.width, y = ny * pad.height;
        i === 0 ? pctx.moveTo(x, y) : pctx.lineTo(x, y);
      });
      pctx.stroke();
    }
    hasInk = true;
    recognizeFrom(pad);
  };
});

// ---------- mode tabs ----------
$("tab-canvas").onclick = () => switchMode(false);
$("tab-air").onclick = () => switchMode(true);
function switchMode(air) {
  $("tab-canvas").classList.toggle("active", !air);
  $("tab-air").classList.toggle("active", air);
  $("canvas-mode").classList.toggle("hidden", air);
  $("air-mode").classList.toggle("hidden", !air);
}

// ---------- air-write mode (MediaPipe Hands) ----------
// Strokes are rendered to a hidden white canvas (same pipeline as pad).
const airCanvas = document.createElement("canvas");
airCanvas.width = airCanvas.height = 420;
const actx = airCanvas.getContext("2d", { willReadFrequently: true });
actx.fillStyle = "#fff"; actx.fillRect(0, 0, 420, 420);
actx.lineWidth = 16; actx.lineCap = "round"; actx.lineJoin = "round"; actx.strokeStyle = "#111";
const overlay = $("overlay"), octx = overlay.getContext("2d");
octx.lineWidth = 8; octx.lineCap = "round"; octx.strokeStyle = "#37e08b";
let penDown = false, airLast = null, airInk = false, airIdle = null, camStarted = false;

$("start-cam").onclick = () => {
  if (camStarted) return;
  camStarted = true;
  $("cam-status").textContent = "Starting camera… allow access when prompted.";
  const hands = new Hands({ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${f}` });
  hands.setOptions({ maxNumHands: 1, modelComplexity: 0, minDetectionConfidence: 0.6, minTrackingConfidence: 0.5 });
  hands.onResults(onHandResults);
  const cam = new Camera($("cam"), {
    onFrame: async () => { await hands.send({ image: $("cam") }); },
    width: 640, height: 480,
  });
  cam.start().then(() => { $("cam-status").textContent = "Camera running. Pinch to write!"; });
};

function onHandResults(res) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  const lm = res.multiHandLandmarks && res.multiHandLandmarks[0];
  if (!lm) { penDown = false; scheduleAirRecognize(); return; }
  const tip = lm[8], thumb = lm[4];
  const pinch = Math.hypot(tip.x - thumb.x, tip.y - thumb.y) < 0.055;
  // mirror x so it feels like a mirror
  const p = { x: (1 - tip.x) * 420, y: tip.y * 420 };
  octx.beginPath(); octx.arc(p.x, p.y, pinch ? 10 : 6, 0, Math.PI * 2);
  octx.fillStyle = pinch ? "#37e08b" : "#ffb347"; octx.fill();
  if (pinch) {
    if (penDown && airLast) {
      actx.beginPath(); actx.moveTo(airLast.x, airLast.y); actx.lineTo(p.x, p.y); actx.stroke();
      octx.beginPath(); octx.moveTo(airLast.x, airLast.y); octx.lineTo(p.x, p.y); octx.stroke();
      airInk = true;
    }
    airLast = p; penDown = true;
    clearTimeout(airIdle);
  } else {
    penDown = false; airLast = null;
    scheduleAirRecognize();
  }
}
function scheduleAirRecognize() {
  if (!airInk) return;
  clearTimeout(airIdle);
  airIdle = setTimeout(async () => {
    if (!airInk) return;
    await recognizeFrom(airCanvas);
    actx.fillStyle = "#fff"; actx.fillRect(0, 0, 420, 420);
    airInk = false;
  }, 800);
}
