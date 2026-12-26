/* Monitoring Kepatuhan APD — 100% client-side (YOLOv8n ONNX + ArcFace ONNX + face-api landmarks). */
(() => {
  // ---------- Konfigurasi ----------
  const IMGSZ = 640;
  const CLASS_NAMES = ["person", "safety_helmet", "safety_vest", "safety_shoes"];
  const CLASS_CONF_TH = [0.45, 0.45, 0.45, 0.35];
  const IOU_TH = 0.45;
  const FACE_SIM_TH = 0.40;          // ambang cosine similarity ArcFace 512-D
  const FACE_EVERY_N = 5;            // pengenalan wajah setiap 5 frame
  const CONFIRM_FRAMES = 5;
  const MIN_ANALYSIS_MS = 1500;
  const APD_PRESENCE_RATIO = 0.25;
  const COOLDOWN_MS = 15000;
  const STORAGE_EMP_KEY = "pln_apd_employees_arcface_v2";
  const STORAGE_LOG_KEY = "pln_apd_logs_v2";
  const ARC_TEMPLATE = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

  const $ = (id) => document.getElementById(id);
  const video = $("camVideo");
  const overlay = $("camOverlay");
  const octx = overlay.getContext("2d");
  const inferCanvas = Object.assign(document.createElement("canvas"), { width: IMGSZ, height: IMGSZ });
  const ictx = inferCanvas.getContext("2d", { willReadFrequently: true });
  const cropCanvas = document.createElement("canvas");
  const cctx = cropCanvas.getContext("2d", { willReadFrequently: true });
  const alignCanvas = Object.assign(document.createElement("canvas"), { width: 112, height: 112 });
  const actx = alignCanvas.getContext("2d", { willReadFrequently: true });
  const INPUT_BUF = new Float32Array(3 * IMGSZ * IMGSZ);
  const ARC_BUF = new Float32Array(3 * 112 * 112);

  // ---------- State ----------
  let yoloSession = null, arcSession = null, faceReady = false, activeEP = "WASM";
  let stream = null, running = false, busy = false;
  let alertUnknown = true, muted = false, activeFilter = "all", frameCount = 0;
  let employees = loadJSON(STORAGE_EMP_KEY, []); // [{employee_id, name, embeddings: [[512]]}]
  let logs = loadJSON(STORAGE_LOG_KEY, []);
  const tracks = new Map(), lastAudioAt = new Map(), lastLogAt = new Map(), faceCache = new Map();
  let nextTrackId = 1;

  function loadJSON(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key) || "") || fallback; } catch { return fallback; }
  }
  function saveJSON(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); return true; }
    catch (e) { console.warn("Penyimpanan peramban penuh:", e); return false; }
  }
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };

  // ---------- Jam & status mesin ----------
  const tick = () => { $("clockBadge").textContent = new Date().toLocaleTimeString("id-ID", { hour12: false }); };
  setInterval(tick, 1000); tick();
  function setEngine(state, text) { $("engineStatus").dataset.state = state; $("engineText").textContent = text; }

  // ---------- Suara Bahasa Indonesia (Web Speech API) ----------
  function populateVoices() {
    const sel = $("voiceSelect");
    const voices = window.speechSynthesis ? speechSynthesis.getVoices() : [];
    const idVoices = voices.filter((v) => v.lang.toLowerCase().startsWith("id"));
    sel.textContent = "";
    if (!idVoices.length) { sel.appendChild(Object.assign(el("option", null, "Suara bawaan peramban (id-ID)"), { value: "" })); return; }
    idVoices.forEach((v) => sel.appendChild(Object.assign(el("option", null, `${v.name} (${v.lang})`), { value: v.name })));
  }
  if (window.speechSynthesis) { speechSynthesis.onvoiceschanged = populateVoices; populateVoices(); }
  const stopAudio = () => { if (window.speechSynthesis) speechSynthesis.cancel(); };
  window.addEventListener("pagehide", stopAudio);
  function speakID(text, force = false) {
    if ((!force && muted) || !text || !window.speechSynthesis) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "id-ID"; u.rate = 0.98;
    const v = speechSynthesis.getVoices().find((x) => x.name === $("voiceSelect").value);
    if (v) u.voice = v;
    speechSynthesis.speak(u);
  }

  // ---------- Memuat model ----------
  async function createSession(url) {
    if (navigator.gpu) {
      try { const s = await ort.InferenceSession.create(url, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" }); return [s, "WebGPU"]; }
      catch (e) { console.warn("WebGPU tidak tersedia, beralih ke WASM:", e); }
    }
    return [await ort.InferenceSession.create(url, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }), "WASM"];
  }

  async function initModels() {
    try {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      setEngine("loading", "Memuat YOLOv8n");
      [yoloSession, activeEP] = await createSession("models/best.onnx?v=10");
      setEngine("loading", "Memuat ArcFace");
      arcSession = await ort.InferenceSession.create("models/arcface_w600k_mbf.onnx?v=10", { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      setEngine("loading", "Memuat detektor wajah");
      const tf = faceapi.tf;
      let tfOk = false;
      for (const be of ["webgl", "cpu"]) {
        try { if (await tf.setBackend(be)) { await tf.ready(); tfOk = true; break; } } catch (e) { console.warn(`Backend ${be} gagal:`, e); }
      }
      if (!tfOk) throw new Error("Backend TensorFlow.js untuk detektor wajah tidak tersedia.");
      await faceapi.nets.tinyFaceDetector.loadFromUri("models/faceapi");
      await faceapi.nets.faceLandmark68TinyNet.loadFromUri("models/faceapi");
      faceReady = true;
      setEngine("ready", `Siap · ${activeEP}`);
      $("standbyText").textContent = "Model siap. Izinkan akses kamera untuk mulai memantau kepatuhan helm, rompi, dan sepatu keselamatan.";
      $("btnCamOverlayStart").disabled = false;
    } catch (err) {
      console.error(err);
      setEngine("error", "Model gagal dimuat");
      $("standbyText").textContent = "Model gagal dimuat. Periksa koneksi internet lalu muat ulang halaman. Detail: " + err.message;
    }
  }
  initModels();

  // ---------- YOLOv8n ----------
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const ua = Math.max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
    return inter / ua;
  }
  function nms(boxes) {
    boxes.sort((a, b) => b.conf - a.conf);
    const kept = [];
    for (const b of boxes) if (!kept.some((k) => iou(k.bbox, b.bbox) > IOU_TH)) kept.push(b);
    return kept;
  }

  async function detectYOLO(vw, vh) {
    const scale = Math.min(IMGSZ / vw, IMGSZ / vh);
    const nw = Math.round(vw * scale), nh = Math.round(vh * scale);
    const padX = Math.floor((IMGSZ - nw) / 2), padY = Math.floor((IMGSZ - nh) / 2);
    ictx.fillStyle = "#727272"; ictx.fillRect(0, 0, IMGSZ, IMGSZ);
    ictx.drawImage(video, 0, 0, vw, vh, padX, padY, nw, nh);
    const px = ictx.getImageData(0, 0, IMGSZ, IMGSZ).data, plane = IMGSZ * IMGSZ;
    for (let i = 0; i < plane; i++) {
      INPUT_BUF[i] = px[i * 4] / 255; INPUT_BUF[plane + i] = px[i * 4 + 1] / 255; INPUT_BUF[2 * plane + i] = px[i * 4 + 2] / 255;
    }
    const res = await yoloSession.run({ [yoloSession.inputNames[0]]: new ort.Tensor("float32", INPUT_BUF, [1, 3, IMGSZ, IMGSZ]) });
    const out = res[yoloSession.outputNames[0]], data = out.data, n = out.dims[2];
    const per = { person: [], safety_helmet: [], safety_vest: [], safety_shoes: [] };
    for (let i = 0; i < n; i++) {
      let bc = 0, bs = 0;
      for (let c = 0; c < 4; c++) { const s = data[(4 + c) * n + i]; if (s > bs) { bs = s; bc = c; } }
      if (bs < CLASS_CONF_TH[bc]) continue;
      const cx = data[i], cy = data[n + i], bw = data[2 * n + i], bh = data[3 * n + i];
      const x1 = Math.max(0, Math.min(vw - 1, (cx - bw / 2 - padX) / scale));
      const y1 = Math.max(0, Math.min(vh - 1, (cy - bh / 2 - padY) / scale));
      const x2 = Math.max(0, Math.min(vw - 1, (cx + bw / 2 - padX) / scale));
      const y2 = Math.max(0, Math.min(vh - 1, (cy + bh / 2 - padY) / scale));
      per[CLASS_NAMES[bc]].push({ bbox: [x1, y1, x2, y2], conf: bs });
    }
    for (const k of CLASS_NAMES) per[k] = nms(per[k]);
    return per;
  }

  // ---------- ArcFace (InsightFace w600k_mbf, 512-D) ----------
  function similarity(src, dst) {
    let msx = 0, msy = 0, mdx = 0, mdy = 0;
    for (let i = 0; i < 5; i++) { msx += src[i][0]; msy += src[i][1]; mdx += dst[i][0]; mdy += dst[i][1]; }
    msx /= 5; msy /= 5; mdx /= 5; mdy /= 5;
    let num1 = 0, num2 = 0, den = 0;
    for (let i = 0; i < 5; i++) {
      const sx = src[i][0] - msx, sy = src[i][1] - msy, dx = dst[i][0] - mdx, dy = dst[i][1] - mdy;
      num1 += sx * dx + sy * dy; num2 += sx * dy - sy * dx; den += sx * sx + sy * sy;
    }
    const a = num1 / den, b = num2 / den;
    return { a, b, tx: mdx - (a * msx - b * msy), ty: mdy - (b * msx + a * msy) };
  }
  const meanPt = (pts, from, to) => {
    let x = 0, y = 0; for (let i = from; i <= to; i++) { x += pts[i].x; y += pts[i].y; }
    const k = to - from + 1; return [x / k, y / k];
  };

  async function embedFace(source, detOptions) {
    const det = await faceapi.detectSingleFace(source, detOptions).withFaceLandmarks(true);
    if (!det) return null;
    const p = det.landmarks.positions;
    const five = [meanPt(p, 36, 41), meanPt(p, 42, 47), [p[30].x, p[30].y], [p[48].x, p[48].y], [p[54].x, p[54].y]];
    const t = similarity(five, ARC_TEMPLATE);
    actx.setTransform(1, 0, 0, 1, 0, 0); actx.fillStyle = "#000"; actx.fillRect(0, 0, 112, 112);
    actx.setTransform(t.a, t.b, -t.b, t.a, t.tx, t.ty);
    actx.drawImage(source, 0, 0);
    actx.setTransform(1, 0, 0, 1, 0, 0);
    const px = actx.getImageData(0, 0, 112, 112).data, plane = 112 * 112;
    for (let i = 0; i < plane; i++) {
      ARC_BUF[i] = (px[i * 4] - 127.5) / 127.5; ARC_BUF[plane + i] = (px[i * 4 + 1] - 127.5) / 127.5; ARC_BUF[2 * plane + i] = (px[i * 4 + 2] - 127.5) / 127.5;
    }
    const res = await arcSession.run({ [arcSession.inputNames[0]]: new ort.Tensor("float32", ARC_BUF, [1, 3, 112, 112]) });
    const v = Array.from(res[arcSession.outputNames[0]].data);
    const norm = Math.hypot(...v) || 1;
    return v.map((x) => x / norm);
  }
  const cosine = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

  async function recognizePerson(pbox) {
    const unknown = { employee_id: "UNKNOWN", name: "Unknown" };
    if (!faceReady || !arcSession || !employees.length) return unknown;
    const [x1, y1, x2, y2] = pbox;
    const sw = Math.max(24, x2 - x1), sh = Math.max(24, (y2 - y1) * 0.48);
    const up = Math.max(1, 200 / sw);
    cropCanvas.width = Math.round(sw * up); cropCanvas.height = Math.round(sh * up);
    cctx.drawImage(video, x1, y1, sw, sh, 0, 0, cropCanvas.width, cropCanvas.height);
    const emb = await embedFace(cropCanvas, new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.4 }));
    if (!emb) return unknown;
    let best = null, bestSim = -1;
    for (const e of employees) for (const ref of e.embeddings) { const s = cosine(emb, ref); if (s > bestSim) { bestSim = s; best = e; } }
    return best && bestSim >= FACE_SIM_TH ? { employee_id: best.employee_id, name: best.name, sim: bestSim } : unknown;
  }

  // ---------- Logika kepatuhan multi-frame ----------
  function overlapOnItem(item, person) {
    const x1 = Math.max(item[0], person[0]), y1 = Math.max(item[1], person[1]), x2 = Math.min(item[2], person[2]), y2 = Math.min(item[3], person[3]);
    return (Math.max(0, x2 - x1) * Math.max(0, y2 - y1)) / Math.max(1, (item[2] - item[0]) * (item[3] - item[1]));
  }
  function matchZone(item, person, yMin, yMax) {
    const pw = Math.max(1, person[2] - person[0]), ph = Math.max(1, person[3] - person[1]);
    const cx = (item[0] + item[2]) / 2, cy = (item[1] + item[3]) / 2, relY = (cy - person[1]) / ph;
    if (cx >= person[0] - 0.25 * pw && cx <= person[2] + 0.25 * pw && relY >= yMin && relY <= yMax) return true;
    return overlapOnItem(item, person) >= 0.30;
  }
  function resolveTrack(empId, bbox, now) {
    for (const [k, t] of tracks) if (now - t.lastSeen > 3500) tracks.delete(k);
    if (empId !== "UNKNOWN") {
      let t = tracks.get(empId);
      if (!t) { t = { key: empId, bbox, firstSeen: now, lastSeen: now, obs: [] }; tracks.set(empId, t); }
      t.bbox = bbox; t.lastSeen = now; return t;
    }
    let best = null, bestIou = 0.2;
    for (const t of tracks.values()) if (t.key.startsWith("UNKNOWN_T")) { const v = iou(t.bbox, bbox); if (v > bestIou) { bestIou = v; best = t; } }
    if (best) { best.bbox = bbox; best.lastSeen = now; return best; }
    const nt = { key: `UNKNOWN_T${nextTrackId++}`, bbox, firstSeen: now, lastSeen: now, obs: [] };
    tracks.set(nt.key, nt); return nt;
  }
  const joinID = (a) => a.length === 1 ? a[0] : a.length === 2 ? `${a[0]} dan ${a[1]}` : `${a.slice(0, -1).join(", ")}, dan ${a[a.length - 1]}`;

  function evaluate(dets, identities, vh) {
    const now = Date.now();
    return dets.person.map((p, idx) => {
      const id = identities[idx] || { employee_id: "UNKNOWN", name: "Unknown" };
      const base = { employee_id: id.employee_id, name: id.name, bbox: p.bbox };
      if (!alertUnknown && id.employee_id === "UNKNOWN") return { ...base, status: "DIABAIKAN", helmet: null, vest: null, shoes: null, missing: [] };

      const hNow = dets.safety_helmet.some((b) => matchZone(b.bbox, p.bbox, -0.20, 0.45));
      const vNow = dets.safety_vest.some((b) => matchZone(b.bbox, p.bbox, 0.12, 0.85));
      const sNow = dets.safety_shoes.some((b) => matchZone(b.bbox, p.bbox, 0.55, 1.20));
      // Kaki dianggap teramati bila tepi bawah tubuh tidak menyentuh batas frame, atau sepatu memang terdeteksi.
      const feet = p.bbox[3] < vh - 12 || sNow;
      const tr = resolveTrack(id.employee_id, p.bbox, now);
      tr.obs.push({ h: hNow, v: vNow, s: sNow, f: feet });
      if (tr.obs.length > 20) tr.obs.shift();
      const n = tr.obs.length, ratio = (k) => tr.obs.filter((o) => o[k]).length / n;
      const hUsed = ratio("h") >= APD_PRESENCE_RATIO, vUsed = ratio("v") >= APD_PRESENCE_RATIO, sUsed = ratio("s") >= APD_PRESENCE_RATIO, fVis = ratio("f") >= 0.5;
      base.track_key = tr.key;

      if (!(n >= CONFIRM_FRAMES && now - tr.firstSeen >= MIN_ANALYSIS_MS)) {
        return { ...base, status: "ANALISIS", helmet: hNow || hUsed, vest: vNow || vUsed, shoes: feet ? (sNow || sUsed) : null, missing: [] };
      }
      const missing = [];
      if (!hUsed) missing.push("helm keselamatan");
      if (!vUsed) missing.push("rompi keselamatan");
      if (fVis && !sUsed) missing.push("sepatu keselamatan");
      if (missing.length) {
        const who = id.name !== "Unknown" ? `karyawan bernama ${id.name}` : "karyawan";
        return { ...base, status: "TIDAK_PATUH", helmet: hUsed, vest: vUsed, shoes: fVis ? sUsed : null, missing,
          audio: `Terdeteksi ${who} tidak menggunakan ${joinID(missing)}. Harap segera melengkapi alat pelindung diri untuk keselamatan Anda.` };
      }
      if (!fVis) return { ...base, status: "BELUM_TERVERIFIKASI", helmet: true, vest: true, shoes: null, missing: [] };
      return { ...base, status: "PATUH", helmet: true, vest: true, shoes: true, missing: [] };
    });
  }

  // ---------- Overlay gaya Ultralytics ----------
  const STATUS_COLOR = { PATUH: "#16a34a", TIDAK_PATUH: "#dc2626", BELUM_TERVERIFIKASI: "#d97706", ANALISIS: "#0891b2", DIABAIKAN: "#64748b" };
  const STATUS_LABEL = { PATUH: "PATUH APD", TIDAK_PATUH: "TIDAK PATUH", BELUM_TERVERIFIKASI: "BELUM VERIFIKASI", ANALISIS: "MENGANALISIS", DIABAIKAN: "DIABAIKAN" };
  function drawBox(x1, y1, x2, y2, color, label) {
    const W = overlay.width, H = overlay.height, lw = Math.max(Math.round(((W + H) / 2) * 0.003), 1.5);
    octx.strokeStyle = color; octx.lineWidth = lw; octx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (!label) return;
    const fs = Math.max(10, Math.round(lw * 5));
    octx.font = `500 ${fs}px "IBM Plex Sans", Arial, sans-serif`;
    const tw = octx.measureText(label).width + 6, th = fs + 4, ty = y1 - th >= 0 ? y1 - th : y1;
    octx.fillStyle = color; octx.fillRect(x1 - lw / 2, ty, tw, th);
    octx.fillStyle = "#fff"; octx.textBaseline = "top"; octx.fillText(label, x1 + 3 - lw / 2, ty + 2);
  }
  function renderOverlay(dets, persons, vw, vh) {
    if (overlay.width !== vw || overlay.height !== vh) { overlay.width = vw; overlay.height = vh; }
    octx.clearRect(0, 0, vw, vh);
    dets.safety_helmet.forEach((b) => drawBox(...b.bbox, "#ff701f", `helm ${b.conf.toFixed(2)}`));
    dets.safety_vest.forEach((b) => drawBox(...b.bbox, "#e8a317", `rompi ${b.conf.toFixed(2)}`));
    dets.safety_shoes.forEach((b) => drawBox(...b.bbox, "#cb38ff", `sepatu ${b.conf.toFixed(2)}`));
    persons.forEach((p) => drawBox(...p.bbox, STATUS_COLOR[p.status], `${p.name} | ${STATUS_LABEL[p.status]}`));
  }
  function snapshot(vw, vh) {
    const c = document.createElement("canvas");
    c.width = 480; c.height = Math.round((vh / vw) * 480) || 360;
    const x = c.getContext("2d"); x.drawImage(video, 0, 0, c.width, c.height); x.drawImage(overlay, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.72);
  }

  // ---------- Loop real-time ----------
  async function loop() {
    if (!running) return;
    if (!busy && yoloSession && video.readyState >= 2) {
      busy = true;
      const t0 = performance.now();
      try {
        const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
        const dets = await detectYOLO(vw, vh);
        frameCount++;
        const ids = [];
        for (let i = 0; i < dets.person.length; i++) {
          const k = `p_${i}`;
          if (frameCount % FACE_EVERY_N === 1 || !faceCache.has(k)) faceCache.set(k, await recognizePerson(dets.person[i].bbox));
          ids.push(faceCache.get(k));
        }
        const persons = evaluate(dets, ids, vh);
        renderOverlay(dets, persons, vw, vh);
        const ms = Math.round(performance.now() - t0);
        $("latPill").textContent = `${ms} ms · ${ms > 0 ? (1000 / ms).toFixed(1) : "0.0"} FPS · ${activeEP}`;

        const now = Date.now();
        let anyBad = false;
        for (const p of persons) {
          if (p.status !== "TIDAK_PATUH") continue;
          anyBad = true;
          if (now - (lastAudioAt.get(p.track_key) || 0) >= COOLDOWN_MS) { lastAudioAt.set(p.track_key, now); speakID(p.audio); }
          if (now - (lastLogAt.get(p.track_key) || 0) >= COOLDOWN_MS) {
            lastLogAt.set(p.track_key, now);
            const d = new Date(), pad = (x) => String(x).padStart(2, "0");
            logs.unshift({
              timestamp: `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`,
              employee_id: p.employee_id, name: p.name, missing_apd: p.missing.join(", "), audio_message: p.audio, snapshot: snapshot(vw, vh),
            });
            if (logs.length > 60) logs.length = 60;
            saveJSON(STORAGE_LOG_KEY, logs);
            renderLogs();
          }
        }
        if (!anyBad && persons.some((p) => p.status === "PATUH")) stopAudio();
        renderDashboard(persons);
      } catch (e) { console.warn("Kesalahan loop:", e); }
      finally { busy = false; }
    }
    requestAnimationFrame(loop);
  }

  // ---------- Dashboard ----------
  const ICON = { idle: "#i-camera", info: "#i-eye", ok: "#i-check", bad: "#i-alert", warn: "#i-alert" };
  function setAlert(tone, title, desc) {
    $("alertBanner").dataset.tone = tone;
    $("alertIcon").firstElementChild.setAttribute("href", ICON[tone]);
    $("alertTitle").textContent = title; $("alertDesc").textContent = desc;
  }
  function figure(p) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 46 64"); svg.setAttribute("class", "figure"); svg.setAttribute("aria-hidden", "true");
    const z = (v) => v === true ? "ok" : v === false ? "bad" : "unk";
    const parts = [
      ["path", { d: "M14 12a9 9 0 0 1 18 0v2H14z", class: `z ${z(p.helmet)}` }],             // helm
      ["circle", { cx: 23, cy: 18, r: 5.5, class: "base" }],                                // kepala
      ["path", { d: "M12 26h22l-2 18H14z", class: `z ${z(p.vest)}` }],                      // rompi/torso
      ["path", { d: "M15 45h6v12h-6zM25 45h6v12h-6z", class: "base" }],                      // kaki
      ["path", { d: "M12 57h10v5H12zM24 57h10v5H24z", class: `z ${z(p.shoes)}` }],          // sepatu
    ];
    for (const [tag, attrs] of parts) { const n = document.createElementNS(ns, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); svg.appendChild(n); }
    return svg;
  }
  const STATE_UI = { PATUH: ["ok", "Patuh"], TIDAK_PATUH: ["bad", "Tidak patuh"], BELUM_TERVERIFIKASI: ["warn", "Belum terverifikasi"], ANALISIS: ["info", "Menganalisis"], DIABAIKAN: ["mute", "Diabaikan"] };

  function renderDashboard(persons) {
    const count = (s) => persons.filter((p) => p.status === s).length;
    $("kpiTotal").textContent = persons.length;
    $("kpiCompliant").textContent = count("PATUH");
    $("kpiNonCompliant").textContent = count("TIDAK_PATUH");
    $("kpiUnverified").textContent = count("BELUM_TERVERIFIKASI");
    $("kpiLogs").textContent = logs.length;
    $("personCountPill").textContent = `${persons.length} orang`;

    const bad = persons.find((p) => p.status === "TIDAK_PATUH");
    const unv = persons.find((p) => p.status === "BELUM_TERVERIFIKASI");
    const ok = persons.find((p) => p.status === "PATUH");
    const ana = persons.find((p) => p.status === "ANALISIS");
    if (bad) setAlert("bad", "Karyawan tidak patuh APD", `${bad.name}: tidak menggunakan ${joinID(bad.missing)}.`);
    else if (unv) setAlert("warn", "Belum terverifikasi", `${unv.name}: pastikan sepatu keselamatan terlihat oleh kamera.`);
    else if (ok) setAlert("ok", "Karyawan patuh APD", `${ok.name}: helm, rompi, dan sepatu keselamatan terdeteksi lengkap.`);
    else if (ana) setAlert("info", "Menganalisis APD", "Mengumpulkan bukti selama 1,5 detik sebelum menentukan status.");
    else setAlert(running ? "info" : "idle", running ? "Memantau area kerja" : "Sistem siaga", running ? "Belum ada orang di depan kamera." : "Nyalakan kamera untuk memulai pemantauan kepatuhan APD.");

    const list = $("personList"); list.textContent = "";
    if (!persons.length) { list.appendChild(el("li", "empty", "Belum ada orang terdeteksi di area pantau.")); return; }
    for (const p of persons) {
      const li = el("li", "person");
      li.appendChild(figure(p));
      const body = el("div");
      const top = el("div", "person-top");
      const who = el("div");
      who.append(el("div", "person-name", p.name), el("div", "person-id num", p.employee_id));
      const [tone, label] = STATE_UI[p.status];
      top.append(who, el("span", `state ${tone}`, label));
      const apd = el("div", "apd");
      for (const [lbl, v] of [["Helm", p.helmet], ["Rompi", p.vest], ["Sepatu", p.shoes]]) {
        apd.appendChild(el("span", v === true ? "ok" : v === false ? "bad" : "unk", `${lbl}: ${v === true ? "digunakan" : v === false ? "tidak" : "tidak teramati"}`));
      }
      body.append(top, apd);
      li.appendChild(body);
      list.appendChild(li);
    }
  }

  function renderLogs() {
    $("kpiLogs").textContent = logs.length;
    const q = ($("logSearch").value || "").toLowerCase().trim();
    const rows = logs.filter((r) => {
      if (q && !`${r.employee_id} ${r.name} ${r.missing_apd}`.toLowerCase().includes(q)) return false;
      return activeFilter === "all" || (r.missing_apd || "").toLowerCase().includes(activeFilter);
    });
    const tb = $("logTableBody"); tb.textContent = "";
    if (!rows.length) {
      const tr = el("tr"), td = el("td", "empty", logs.length ? "Tidak ada log yang cocok dengan filter." : "Belum ada pelanggaran tercatat.");
      td.colSpan = 5; tr.appendChild(td); tb.appendChild(tr); return;
    }
    for (const r of rows) {
      const tr = el("tr");
      tr.append(el("td", "num", r.timestamp), el("td", "num", r.employee_id), el("td", null, r.name));
      const tdm = el("td"), miss = el("span", "miss");
      (r.missing_apd || "").split(", ").filter(Boolean).forEach((m) => miss.appendChild(el("span", null, m)));
      tdm.appendChild(miss); tr.appendChild(tdm);
      const tdb = el("td", "t-right");
      if (r.snapshot) {
        const b = el("button", "btn btn-quiet", "Lihat"); b.type = "button";
        b.addEventListener("click", () => { $("snapModalTitle").textContent = `Bukti: ${r.name} · ${r.timestamp}`; $("snapModalImg").src = r.snapshot; $("snapModal").showModal(); });
        tdb.appendChild(b);
      } else tdb.textContent = "-";
      tr.appendChild(tdb); tb.appendChild(tr);
    }
  }

  // ---------- Ekspor Excel 5 sheet ----------
  async function exportExcel() {
    if (typeof ExcelJS === "undefined") { alert("Pustaka ExcelJS belum termuat. Periksa koneksi internet."); return; }
    const wb = new ExcelJS.Workbook();
    const ws = wb.addWorksheet("Ringkasan");
    const has = (k) => logs.filter((r) => r.missing_apd.includes(k)).length;
    ws.addRows([
      ["LAPORAN KEPATUHAN APD, PT PLN (PERSERO) UP3 KOTA SUKABUMI"], ["Tanggal ekspor", new Date().toLocaleString("id-ID")], [],
      ["Kategori pelanggaran", "Jumlah kejadian"], ["Total kejadian pelanggaran", logs.length],
      ["Tidak menggunakan helm keselamatan", has("helm")], ["Tidak menggunakan rompi keselamatan", has("rompi")], ["Tidak menggunakan sepatu keselamatan", has("sepatu")],
    ]);
    ws.getRow(1).font = { bold: true, size: 13 }; ws.getRow(4).font = { bold: true };
    ws.columns = [{ width: 44 }, { width: 22 }];
    const sheet = (name, subset) => {
      const s = wb.addWorksheet(name);
      s.addRow(["No", "Waktu", "ID Karyawan", "Nama", "Pelanggaran APD", "Foto Bukti"]).font = { bold: true };
      s.columns = [{ width: 6 }, { width: 21 }, { width: 15 }, { width: 22 }, { width: 36 }, { width: 24 }];
      subset.forEach((r, i) => {
        const row = s.addRow([i + 1, r.timestamp, r.employee_id, r.name, r.missing_apd, ""]);
        if (r.snapshot && r.snapshot.startsWith("data:image/jpeg;base64,")) {
          row.height = 68;
          s.addImage(wb.addImage({ base64: r.snapshot.split(",")[1], extension: "jpeg" }), { tl: { col: 5, row: i + 1 }, ext: { width: 120, height: 85 } });
        }
      });
    };
    sheet("Semua Log", logs);
    sheet("Helm", logs.filter((r) => r.missing_apd.includes("helm")));
    sheet("Rompi", logs.filter((r) => r.missing_apd.includes("rompi")));
    sheet("Sepatu", logs.filter((r) => r.missing_apd.includes("sepatu")));
    const blob = new Blob([await wb.xlsx.writeBuffer()], { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: `Laporan_Kepatuhan_APD_${new Date().toISOString().slice(0, 10)}.xlsx` });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  // ---------- Kamera ----------
  async function startCamera() {
    if (!yoloSession) return;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
      video.srcObject = stream; await video.play();
      running = true;
      $("standbyOverlay").hidden = true; $("livePill").hidden = false; $("latPill").hidden = false;
      $("camBtnLabel").textContent = "Matikan kamera";
      setEngine("live", `Memantau · ${activeEP}`);
      requestAnimationFrame(loop);
    } catch (err) {
      $("standbyText").textContent = "Akses kamera ditolak atau kamera tidak ditemukan. Izinkan kamera pada pengaturan peramban lalu coba lagi.";
      console.warn(err);
    }
  }
  function stopCamera() {
    running = false; stopAudio();
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    video.srcObject = null; octx.clearRect(0, 0, overlay.width, overlay.height);
    $("standbyOverlay").hidden = false; $("livePill").hidden = true; $("latPill").hidden = true;
    $("camBtnLabel").textContent = "Nyalakan kamera";
    setEngine("ready", `Siap · ${activeEP}`);
    renderDashboard([]);
  }
  $("btnCamToggle").addEventListener("click", () => (running ? stopCamera() : startCamera()));
  $("btnCamOverlayStart").addEventListener("click", startCamera);

  // ---------- Kontrol ----------
  function setMode(area) {
    alertUnknown = area;
    $("btnModeArea").setAttribute("aria-pressed", String(area));
    $("btnModeReg").setAttribute("aria-pressed", String(!area));
    $("modeHint").textContent = area
      ? "Semua orang di depan kamera wajib memakai helm, rompi, dan sepatu keselamatan."
      : "Hanya karyawan terdaftar yang dinilai. Orang tidak dikenal diabaikan tanpa alarm dan tanpa log.";
  }
  $("btnModeArea").addEventListener("click", () => setMode(true));
  $("btnModeReg").addEventListener("click", () => setMode(false));
  $("btnAudioToggle").addEventListener("click", () => {
    muted = !muted; if (muted) stopAudio();
    $("btnAudioToggle").setAttribute("aria-pressed", String(!muted));
    $("audioIcon").firstElementChild.setAttribute("href", muted ? "#i-mute" : "#i-speaker");
    $("audioLabel").textContent = muted ? "Suara mati" : "Suara aktif";
  });
  const testVoice = () => speakID("Pengujian suara peringatan keselamatan kerja berhasil dijalankan.", true);
  $("btnAudioTest").addEventListener("click", testVoice);
  $("btnModalTestVoice").addEventListener("click", testVoice);

  // ---------- Karyawan ----------
  function formMsg(text, tone = "") { const m = $("empFormMsg"); m.textContent = text; m.dataset.tone = tone; }
  function renderEmployees() {
    $("empCountBadge").textContent = employees.length;
    $("modalEmpCount").textContent = `${employees.length} orang`;
    const ul = $("empListContainer"); ul.textContent = "";
    if (!employees.length) { ul.appendChild(el("li", "empty", "Belum ada karyawan terdaftar.")); return; }
    employees.forEach((e, i) => {
      const li = el("li");
      const info = el("span"); info.append(el("strong", null, e.name), document.createTextNode(` · ${e.employee_id} · ${e.embeddings.length} foto`));
      const del = el("button", "btn btn-quiet btn-danger", "Hapus"); del.type = "button";
      del.addEventListener("click", () => { employees.splice(i, 1); saveJSON(STORAGE_EMP_KEY, employees); renderEmployees(); });
      li.append(info, del); ul.appendChild(li);
    });
  }
  async function fileToCanvas(file) {
    const img = await createImageBitmap(file);
    const s = Math.min(1, 800 / Math.max(img.width, img.height));
    const c = Object.assign(document.createElement("canvas"), { width: Math.round(img.width * s), height: Math.round(img.height * s) });
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    return c;
  }
  $("empForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!faceReady || !arcSession) { formMsg("Model pengenalan wajah masih dimuat. Tunggu sebentar.", "bad"); return; }
    const empId = $("empIdInput").value.trim().toUpperCase(), name = $("empNameInput").value.trim();
    const files = Array.from($("empPhotosInput").files);
    if (!empId || !name || !files.length) return;
    formMsg(`Mengekstrak embedding ArcFace dari ${files.length} foto...`);
    const embs = [];
    for (const f of files) {
      try { const emb = await embedFace(await fileToCanvas(f), new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.35 })); if (emb) embs.push(emb.map((x) => +x.toFixed(5))); }
      catch (err) { console.warn(err); }
    }
    if (!embs.length) { formMsg("Wajah tidak terdeteksi. Gunakan foto wajah tampak depan yang jelas dan terang.", "bad"); return; }
    const ex = employees.find((x) => x.employee_id === empId);
    if (ex) { ex.name = name; ex.embeddings.push(...embs); } else employees.push({ employee_id: empId, name, embeddings: embs });
    faceCache.clear();
    formMsg(saveJSON(STORAGE_EMP_KEY, employees) ? `${name} terdaftar dengan ${embs.length} dari ${files.length} foto valid.` : "Penyimpanan peramban penuh. Hapus sebagian data lalu coba lagi.", "ok");
    $("empForm").reset(); renderEmployees();
  });
  $("btnExportEmp").addEventListener("click", () => {
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([JSON.stringify(employees)], { type: "application/json" })), download: "data_wajah_karyawan_pln.json" });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  });
  $("btnImportEmp").addEventListener("click", () => $("importEmpFile").click());
  $("importEmpFile").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try {
      const data = JSON.parse(await f.text());
      if (!Array.isArray(data) || !data.every((x) => x.employee_id && Array.isArray(x.embeddings))) throw new Error("format");
      employees = data; saveJSON(STORAGE_EMP_KEY, employees); faceCache.clear(); renderEmployees();
      formMsg(`${employees.length} data wajah karyawan berhasil diimpor.`, "ok");
    } catch { formMsg("Berkas tidak valid. Gunakan berkas hasil Ekspor data wajah dari aplikasi ini.", "bad"); }
    e.target.value = "";
  });
  $("btnManageEmp").addEventListener("click", () => { renderEmployees(); formMsg(""); $("empModal").showModal(); });

  // ---------- Log ----------
  $("btnExportExcel").addEventListener("click", exportExcel);
  $("btnResetLogs").addEventListener("click", () => {
    if (!confirm("Hapus seluruh riwayat pelanggaran dan foto bukti?")) return;
    logs = []; saveJSON(STORAGE_LOG_KEY, logs); renderLogs();
  });
  $("logSearch").addEventListener("input", renderLogs);
  document.querySelectorAll(".filter-btn").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".filter-btn").forEach((x) => x.setAttribute("aria-pressed", "false"));
    b.setAttribute("aria-pressed", "true"); activeFilter = b.dataset.filter; renderLogs();
  }));

  renderEmployees(); renderLogs(); renderDashboard([]);
})();
