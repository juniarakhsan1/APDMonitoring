/* 100% Client-Side Real-Time APD Monitoring & Face Recognition (Vercel Static) */
(() => {
  // ---- Config ----
  const IMGSZ = 640;
  const CLASS_CONF_TH = [0.45, 0.45, 0.45, 0.35]; // person, helmet, vest, shoes (lebih sensitif utk sepatu kecil)
  const IOU_TH = 0.45;
  const INPUT_BUF = new Float32Array(3 * IMGSZ * IMGSZ);
  const FACE_DIST_TH = 0.55; // Euclidean distance threshold for 128-D face-api
  const CONFIRM_FRAMES = 5;
  const MIN_ANALYSIS_MS = 1500;
  const APD_PRESENCE_RATIO = 0.25;
  const COOLDOWN_MS = 15000;
  const STORAGE_EMP_KEY = "pln_apd_employees_v1";
  const STORAGE_LOG_KEY = "pln_apd_logs_v1";
  const CLASS_NAMES = ["person", "safety_helmet", "safety_vest", "safety_shoes"];

  // ---- DOM ----
  const video = document.getElementById("camVideo");
  const overlay = document.getElementById("camOverlay");
  const octx = overlay.getContext("2d");
  const inferCanvas = document.createElement("canvas");
  inferCanvas.width = IMGSZ; inferCanvas.height = IMGSZ;
  const ictx = inferCanvas.getContext("2d", { willReadFrequently: true });
  const faceCanvas = document.createElement("canvas");
  const fctx = faceCanvas.getContext("2d", { willReadFrequently: true });

  const modelStatusBar = document.getElementById("modelStatusBar");
  const modelStatusText = document.getElementById("modelStatusText");
  const modelReadyTag = document.getElementById("modelReadyTag");

  const statusBadge = document.getElementById("statusBadge");
  const livePill = document.getElementById("livePill");
  const latPill = document.getElementById("latPill");
  const standbyOverlay = document.getElementById("standbyOverlay");
  const camStatusText = document.getElementById("camStatusText");
  const btnCamToggle = document.getElementById("btnCamToggle");
  const btnCamOverlayStart = document.getElementById("btnCamOverlayStart");
  const btnModeArea = document.getElementById("btnModeArea");
  const btnModeReg = document.getElementById("btnModeReg");
  const btnAudioToggle = document.getElementById("btnAudioToggle");
  const btnAudioTest = document.getElementById("btnAudioTest");
  const fpsBadge = document.getElementById("fpsBadge");
  const clockBadge = document.getElementById("clockBadge");

  const kpiTotal = document.getElementById("kpiTotal");
  const kpiCompliant = document.getElementById("kpiCompliant");
  const kpiNonCompliant = document.getElementById("kpiNonCompliant");
  const kpiUnverified = document.getElementById("kpiUnverified");
  const kpiLogs = document.getElementById("kpiLogs");
  const empCountBadge = document.getElementById("empCountBadge");

  const alertBanner = document.getElementById("alertBanner");
  const alertTitle = document.getElementById("alertTitle");
  const alertDesc = document.getElementById("alertDesc");
  const personList = document.getElementById("personList");
  const personCountPill = document.getElementById("personCountPill");

  const logTableBody = document.getElementById("logTableBody");
  const logSearch = document.getElementById("logSearch");
  const btnExportExcel = document.getElementById("btnExportExcel");
  const btnResetLogs = document.getElementById("btnResetLogs");

  const empModal = document.getElementById("empModal");
  const btnManageEmp = document.getElementById("btnManageEmp");
  const btnCloseEmpModal = document.getElementById("btnCloseEmpModal");
  const voiceSelect = document.getElementById("voiceSelect");
  const btnModalTestVoice = document.getElementById("btnModalTestVoice");
  const empForm = document.getElementById("empForm");
  const empFormMsg = document.getElementById("empFormMsg");
  const empListContainer = document.getElementById("empListContainer");
  const modalEmpCount = document.getElementById("modalEmpCount");
  const btnExportEmp = document.getElementById("btnExportEmp");
  const btnImportEmp = document.getElementById("btnImportEmp");
  const importEmpFile = document.getElementById("importEmpFile");

  const snapModal = document.getElementById("snapModal");
  const snapModalTitle = document.getElementById("snapModalTitle");
  const snapModalImg = document.getElementById("snapModalImg");
  const btnCloseSnapModal = document.getElementById("btnCloseSnapModal");

  // ---- State ----
  let ortSession = null;
  let faceReady = false;
  let stream = null;
  let running = false;
  let busy = false;
  let alertUnknown = true;
  let muted = false;
  let activeFilter = "all";
  let frameCount = 0;

  let employees = loadJSON(STORAGE_EMP_KEY, []); // [{employee_id, name, descriptors: [[...128]]}]
  let logs = loadJSON(STORAGE_LOG_KEY, []);      // [{timestamp, employee_id, name, missing_apd, audio_message, snapshot}]
  const tracks = new Map();                      // track_key -> {bbox, firstSeen, lastSeen, obs: []}
  const lastAudioAt = new Map();
  const lastLogAt = new Map();
  const faceCache = new Map();
  let nextTrackId = 1;

  function loadJSON(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key) || "") || fallback; } catch { return fallback; }
  }
  function saveJSON(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); } catch (e) { console.warn("Storage penuh:", e); }
  }

  // ---- Clock ----
  setInterval(() => {
    clockBadge.textContent = new Date().toLocaleTimeString("id-ID", { hour12: false });
  }, 1000);
  clockBadge.textContent = new Date().toLocaleTimeString("id-ID", { hour12: false });

  // ---- Indonesian Speech Synthesis ----
  function populateVoices() {
    const voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
    const idVoices = voices.filter((v) => v.lang.toLowerCase().startsWith("id"));
    const list = idVoices.length ? idVoices : voices.slice(0, 8);
    voiceSelect.textContent = "";
    if (!list.length) {
      const opt = document.createElement("option");
      opt.value = ""; opt.textContent = "Suara Default Browser (id-ID)";
      voiceSelect.appendChild(opt);
      return;
    }
    list.forEach((v) => {
      const opt = document.createElement("option");
      opt.value = v.name;
      opt.textContent = `${v.name} (${v.lang})`;
      voiceSelect.appendChild(opt);
    });
  }
  if (window.speechSynthesis) {
    window.speechSynthesis.onvoiceschanged = populateVoices;
    populateVoices();
  }

  function stopAudio() {
    if (window.speechSynthesis) window.speechSynthesis.cancel();
  }
  window.addEventListener("pagehide", stopAudio);

  function speakID(text, force = false) {
    if ((!force && muted) || !text || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "id-ID";
    u.rate = 0.98;
    const chosen = window.speechSynthesis.getVoices().find((v) => v.name === voiceSelect.value);
    if (chosen) u.voice = chosen;
    window.speechSynthesis.speak(u);
  }

  // ---- Load ONNX + Face-API Models ----
  async function initModels() {
    try {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      modelStatusText.textContent = "Memuat model YOLOv8n (models/best.onnx, 640x640)...";
      let activeEP = "WASM";
      if (navigator.gpu) {
        try {
          ortSession = await ort.InferenceSession.create("models/best.onnx?v=4", {
            executionProviders: ["webgpu"],
            graphOptimizationLevel: "all",
          });
          activeEP = "WebGPU";
        } catch (gpuErr) {
          console.warn("WebGPU tidak tersedia, fallback ke WASM:", gpuErr);
        }
      }
      if (!ortSession) {
        ortSession = await ort.InferenceSession.create("models/best.onnx?v=4", {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        activeEP = "WASM";
      }

      modelStatusText.textContent = "Memuat model Face Recognition (models/faceapi/)...";
      await faceapi.nets.tinyFaceDetector.loadFromUri("models/faceapi");
      await faceapi.nets.faceLandmark68TinyNet.loadFromUri("models/faceapi");
      await faceapi.nets.faceRecognitionNet.loadFromUri("models/faceapi");
      faceReady = true;

      modelStatusBar.classList.add("ready");
      modelStatusText.textContent = `Model YOLOv8n ONNX (640x640, ${activeEP}) dan Face Recognition siap digunakan secara real-time di browser.`;
      modelReadyTag.textContent = `SIAP (${activeEP})`;
    } catch (err) {
      modelStatusText.textContent = "Gagal memuat model AI: " + err.message;
      modelReadyTag.textContent = "ERROR";
      console.error(err);
    }
  }
  initModels();

  // ---- YOLOv8n ONNX Inference ----
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const areaA = Math.max(1, (a[2] - a[0]) * (a[3] - a[1]));
    const areaB = Math.max(1, (b[2] - b[0]) * (b[3] - b[1]));
    return inter / Math.max(1, areaA + areaB - inter);
  }

  function nms(boxes, iouTh) {
    boxes.sort((a, b) => b.conf - a.conf);
    const kept = [];
    for (const box of boxes) {
      if (!kept.some((k) => iou(k.bbox, box.bbox) > iouTh)) kept.push(box);
    }
    return kept;
  }

  async function detectYOLO(vw, vh) {
    const scale = Math.min(IMGSZ / vw, IMGSZ / vh);
    const nw = Math.round(vw * scale), nh = Math.round(vh * scale);
    const padX = Math.floor((IMGSZ - nw) / 2), padY = Math.floor((IMGSZ - nh) / 2);

    ictx.fillStyle = "#727272";
    ictx.fillRect(0, 0, IMGSZ, IMGSZ);
    ictx.drawImage(video, 0, 0, vw, vh, padX, padY, nw, nh);

    const imgData = ictx.getImageData(0, 0, IMGSZ, IMGSZ).data;
    const plane = IMGSZ * IMGSZ;
    for (let i = 0; i < plane; i++) {
      INPUT_BUF[i] = imgData[i * 4] / 255.0;
      INPUT_BUF[plane + i] = imgData[i * 4 + 1] / 255.0;
      INPUT_BUF[2 * plane + i] = imgData[i * 4 + 2] / 255.0;
    }

    const tensor = new ort.Tensor("float32", INPUT_BUF, [1, 3, IMGSZ, IMGSZ]);
    const inputName = ortSession.inputNames[0];
    const results = await ortSession.run({ [inputName]: tensor });
    const outTensor = results[ortSession.outputNames[0]];
    const output = outTensor.data; // (1, 8, numBoxes)
    const numBoxes = outTensor.dims[2];

    const perClass = { person: [], safety_helmet: [], safety_vest: [], safety_shoes: [] };
    for (let i = 0; i < numBoxes; i++) {
      let bestC = 0, bestScore = 0;
      for (let c = 0; c < 4; c++) {
        const sc = output[(4 + c) * numBoxes + i];
        if (sc > bestScore) { bestScore = sc; bestC = c; }
      }
      if (bestScore < CLASS_CONF_TH[bestC]) continue;

      const cx = output[0 * numBoxes + i];
      const cy = output[1 * numBoxes + i];
      const bw = output[2 * numBoxes + i];
      const bh = output[3 * numBoxes + i];

      const x1 = Math.max(0, Math.min(vw - 1, (cx - bw / 2 - padX) / scale));
      const y1 = Math.max(0, Math.min(vh - 1, (cy - bh / 2 - padY) / scale));
      const x2 = Math.max(0, Math.min(vw - 1, (cx + bw / 2 - padX) / scale));
      const y2 = Math.max(0, Math.min(vh - 1, (cy + bh / 2 - padY) / scale));

      perClass[CLASS_NAMES[bestC]].push({ bbox: [x1, y1, x2, y2], conf: bestScore });
    }
    for (const k of CLASS_NAMES) perClass[k] = nms(perClass[k], IOU_TH);
    return perClass;
  }

  // ---- Face Recognition on Head Crop ----
  function euclidean(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
    return Math.sqrt(s);
  }

  async function recognizePersonHead(pbox, vw, vh) {
    if (!faceReady || !employees.length) return { employee_id: "UNKNOWN", name: "Unknown" };
    const [x1, y1, x2, y2] = pbox;
    const cw = Math.max(32, Math.round(x2 - x1));
    const ch = Math.max(32, Math.round((y2 - y1) * 0.48));
    faceCanvas.width = cw; faceCanvas.height = ch;
    fctx.drawImage(video, x1, y1, cw, ch, 0, 0, cw, ch);

    const det = await faceapi
      .detectSingleFace(faceCanvas, new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.4 }))
      .withFaceLandmarks(true)
      .withFaceDescriptor();
    if (!det) return { employee_id: "UNKNOWN", name: "Unknown" };

    let bestEmp = null, bestDist = 999;
    for (const emp of employees) {
      for (const desc of emp.descriptors) {
        const d = euclidean(det.descriptor, desc);
        if (d < bestDist) { bestDist = d; bestEmp = emp; }
      }
    }
    if (bestEmp && bestDist <= FACE_DIST_TH) {
      return { employee_id: bestEmp.employee_id, name: bestEmp.name };
    }
    return { employee_id: "UNKNOWN", name: "Unknown" };
  }

  // ---- Compliance & Multi-Frame Logic ----
  function overlapOnItem(item, person) {
    const x1 = Math.max(item[0], person[0]), y1 = Math.max(item[1], person[1]);
    const x2 = Math.min(item[2], person[2]), y2 = Math.min(item[3], person[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const area = Math.max(1, (item[2] - item[0]) * (item[3] - item[1]));
    return inter / area;
  }

  function matchZone(item, person, yMin, yMax) {
    const pw = Math.max(1, person[2] - person[0]);
    const ph = Math.max(1, person[3] - person[1]);
    const cx = (item[0] + item[2]) / 2, cy = (item[1] + item[3]) / 2;
    const relY = (cy - person[1]) / ph;
    const inX = cx >= person[0] - 0.25 * pw && cx <= person[2] + 0.25 * pw;
    if (inX && relY >= yMin && relY <= yMax) return true;
    return overlapOnItem(item, person) >= 0.30;
  }

  function resolveTrack(empId, bbox, now) {
    for (const [k, t] of tracks.entries()) {
      if (now - t.lastSeen > 3500) tracks.delete(k);
    }
    if (empId !== "UNKNOWN") {
      let t = tracks.get(empId);
      if (!t) { t = { key: empId, bbox, firstSeen: now, lastSeen: now, obs: [] }; tracks.set(empId, t); }
      t.bbox = bbox; t.lastSeen = now; return t;
    }
    let best = null, bestIou = 0.2;
    for (const t of tracks.values()) {
      if (!t.key.startsWith("UNKNOWN_T")) continue;
      const v = iou(t.bbox, bbox);
      if (v > bestIou) { bestIou = v; best = t; }
    }
    if (best) { best.bbox = bbox; best.lastSeen = now; return best; }
    const key = `UNKNOWN_T${nextTrackId++}`;
    const nt = { key, bbox, firstSeen: now, lastSeen: now, obs: [] };
    tracks.set(key, nt);
    return nt;
  }

  function formatMissingIndo(arr) {
    if (arr.length === 1) return arr[0];
    if (arr.length === 2) return `${arr[0]} dan ${arr[1]}`;
    return `${arr.slice(0, -1).join(", ")}, dan ${arr[arr.length - 1]}`;
  }

  function evaluateCompliance(dets, identities, vw, vh) {
    const now = Date.now();
    const results = [];
    dets.person.forEach((p, idx) => {
      const idObj = identities[idx] || { employee_id: "UNKNOWN", name: "Unknown" };
      if (!alertUnknown && idObj.employee_id === "UNKNOWN") {
        results.push({
          employee_id: "UNKNOWN", name: "Unknown", bbox: p.bbox,
          helmet: false, vest: false, shoes: false, status: "DIABAIKAN", missing_apd: [],
        });
        return;
      }

      const hNow = dets.safety_helmet.some((b) => matchZone(b.bbox, p.bbox, -0.20, 0.45));
      const vNow = dets.safety_vest.some((b) => matchZone(b.bbox, p.bbox, 0.12, 0.85));
      const sNow = dets.safety_shoes.some((b) => matchZone(b.bbox, p.bbox, 0.55, 1.20));
      const feetVisible = p.bbox[3] < vh - 12;

      const tr = resolveTrack(idObj.employee_id, p.bbox, now);
      tr.obs.push({ h: hNow, v: vNow, s: sNow, fv: feetVisible });
      if (tr.obs.length > 20) tr.obs.shift();

      const n = tr.obs.length;
      const hUsed = tr.obs.filter((o) => o.h).length / n >= APD_PRESENCE_RATIO;
      const vUsed = tr.obs.filter((o) => o.v).length / n >= APD_PRESENCE_RATIO;
      const sUsed = tr.obs.filter((o) => o.s).length / n >= APD_PRESENCE_RATIO;
      const fvUsed = tr.obs.filter((o) => o.fv).length / n >= 0.50;

      const ready = n >= CONFIRM_FRAMES && (now - tr.firstSeen) >= MIN_ANALYSIS_MS;
      if (!ready) {
        results.push({
          employee_id: idObj.employee_id, name: idObj.name, bbox: p.bbox, track_key: tr.key,
          helmet: hNow || hUsed, vest: vNow || vUsed, shoes: feetVisible ? (sNow || sUsed) : null,
          status: "ANALYZING", missing_apd: [],
        });
        return;
      }

      const missing = [];
      if (!hUsed) missing.push("helm keselamatan");
      if (!vUsed) missing.push("rompi keselamatan");
      if (fvUsed && !sUsed) missing.push("sepatu keselamatan");

      if (missing.length > 0) {
        const who = idObj.name !== "Unknown" ? `karyawan bernama ${idObj.name}` : "karyawan";
        const msg = `Terdeteksi ${who} tidak menggunakan ${formatMissingIndo(missing)}. Harap segera melengkapi alat pelindung diri untuk keselamatan Anda.`;
        results.push({
          employee_id: idObj.employee_id, name: idObj.name, bbox: p.bbox, track_key: tr.key,
          helmet: hUsed, vest: vUsed, shoes: fvUsed ? sUsed : null,
          status: "TIDAK_PATUH", missing_apd: missing, audio_message: msg,
        });
      } else if (!fvUsed && !sUsed) {
        results.push({
          employee_id: idObj.employee_id, name: idObj.name, bbox: p.bbox, track_key: tr.key,
          helmet: hUsed, vest: vUsed, shoes: null,
          status: "TIDAK_TERVERIFIKASI", missing_apd: [],
        });
      } else {
        results.push({
          employee_id: idObj.employee_id, name: idObj.name, bbox: p.bbox, track_key: tr.key,
          helmet: true, vest: true, shoes: true,
          status: "PATUH", missing_apd: [],
        });
      }
    });
    return results;
  }

  // ---- Drawing & Snapshot ----
  // Gaya bounding box mengikuti Ultralytics YOLO (garis tipis proporsional + label kecil di atas box)
  function drawBox(ctx2d, x1, y1, x2, y2, color, label) {
    const W = ctx2d.canvas.width, H = ctx2d.canvas.height;
    const lw = Math.max(Math.round(((W + H) / 2) * 0.003), 1.5);
    ctx2d.strokeStyle = color;
    ctx2d.lineWidth = lw;
    ctx2d.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (label) {
      const fs = Math.max(10, Math.round(lw * 5));
      ctx2d.font = `${fs}px Arial, sans-serif`;
      const padX = 3, padY = 2;
      const tw = ctx2d.measureText(label).width + padX * 2;
      const th = fs + padY * 2;
      const outside = y1 - th >= 0;
      const ty = outside ? y1 - th : y1;
      ctx2d.fillStyle = color;
      ctx2d.fillRect(x1 - lw / 2, ty, tw, th);
      ctx2d.fillStyle = "#FFFFFF";
      ctx2d.textBaseline = "top";
      ctx2d.fillText(label, x1 + padX - lw / 2, ty + padY);
    }
  }

  function renderOverlay(dets, persons, vw, vh) {
    if (overlay.width !== vw || overlay.height !== vh) {
      overlay.width = vw; overlay.height = vh;
    }
    octx.clearRect(0, 0, vw, vh);
    // Palet warna default Ultralytics YOLO
    dets.safety_helmet.forEach((b) => drawBox(octx, ...b.bbox, "#FF701F", `helm ${b.conf.toFixed(2)}`));
    dets.safety_vest.forEach((b) => drawBox(octx, ...b.bbox, "#FFB21D", `rompi ${b.conf.toFixed(2)}`));
    dets.safety_shoes.forEach((b) => drawBox(octx, ...b.bbox, "#CB38FF", `sepatu ${b.conf.toFixed(2)}`));
    persons.forEach((p) => {
      let color = "#0EA5E9", tag = "MENGANALISIS";
      if (p.status === "PATUH") { color = "#16A34A"; tag = "PATUH APD"; }
      else if (p.status === "TIDAK_PATUH") { color = "#DC2626"; tag = "TIDAK PATUH"; }
      else if (p.status === "TIDAK_TERVERIFIKASI") { color = "#D97706"; tag = "BELUM VERIFIKASI"; }
      else if (p.status === "DIABAIKAN") { color = "#64748B"; tag = "DIABAIKAN"; }
      drawBox(octx, ...p.bbox, color, `${p.name} | ${tag}`);
    });
  }

  function captureSnapshotDataURL(vw, vh) {
    const sc = document.createElement("canvas");
    sc.width = 480; sc.height = Math.round((vh / vw) * 480) || 360;
    const sctx = sc.getContext("2d");
    sctx.drawImage(video, 0, 0, sc.width, sc.height);
    sctx.drawImage(overlay, 0, 0, sc.width, sc.height);
    return sc.toDataURL("image/jpeg", 0.72);
  }

  // ---- Main Real-Time Loop ----
  async function loop() {
    if (!running) return;
    if (!busy && ortSession && video.readyState >= 2) {
      busy = true;
      const t0 = performance.now();
      try {
        const vw = video.videoWidth || 640;
        const vh = video.videoHeight || 480;
        const dets = await detectYOLO(vw, vh);

        frameCount++;
        const runFace = frameCount % 5 === 1;
        const identities = [];
        for (let i = 0; i < dets.person.length; i++) {
          const slot = `p_${i}`;
          if (runFace || !faceCache.has(slot)) {
            faceCache.set(slot, await recognizePersonHead(dets.person[i].bbox, vw, vh));
          }
          identities.push(faceCache.get(slot));
        }

        const persons = evaluateCompliance(dets, identities, vw, vh);
        renderOverlay(dets, persons, vw, vh);

        const ms = Math.round(performance.now() - t0);
        const fps = ms > 0 ? (1000 / ms).toFixed(1) : "0.0";
        fpsBadge.textContent = `${fps} FPS`;
        latPill.textContent = `${ms} ms (${fps} FPS)`;

        // Audio & Log triggers
        const now = Date.now();
        let anyBad = false;
        for (const p of persons) {
          if (p.status === "TIDAK_PATUH") {
            anyBad = true;
            const prevA = lastAudioAt.get(p.track_key) || 0;
            if (now - prevA >= COOLDOWN_MS) {
              lastAudioAt.set(p.track_key, now);
              speakID(p.audio_message);
            }
            const prevL = lastLogAt.get(p.track_key) || 0;
            if (now - prevL >= COOLDOWN_MS) {
              lastLogAt.set(p.track_key, now);
              const ts = new Date().toISOString().replace("T", " ").slice(0, 19);
              logs.unshift({
                timestamp: ts,
                employee_id: p.employee_id,
                name: p.name,
                missing_apd: p.missing_apd.join(", "),
                audio_message: p.audio_message,
                snapshot: captureSnapshotDataURL(vw, vh),
              });
              if (logs.length > 60) logs = logs.slice(0, 60);
              saveJSON(STORAGE_LOG_KEY, logs);
              renderLogs();
            }
          }
        }
        if (!anyBad && persons.some((p) => p.status === "PATUH")) stopAudio();

        renderDashboard(persons);
      } catch (e) {
        console.warn("Loop error:", e);
      } finally {
        busy = false;
      }
    }
    requestAnimationFrame(loop);
  }

  function renderDashboard(persons) {
    kpiTotal.textContent = persons.length;
    kpiCompliant.textContent = persons.filter((p) => p.status === "PATUH").length;
    kpiNonCompliant.textContent = persons.filter((p) => p.status === "TIDAK_PATUH").length;
    kpiUnverified.textContent = persons.filter((p) => p.status === "TIDAK_TERVERIFIKASI").length;
    kpiLogs.textContent = logs.length;
    personCountPill.textContent = `${persons.length} orang`;

    const bad = persons.find((p) => p.status === "TIDAK_PATUH");
    const unver = persons.find((p) => p.status === "TIDAK_TERVERIFIKASI");
    const ok = persons.find((p) => p.status === "PATUH");
    if (bad) {
      alertBanner.className = "alert-banner danger";
      alertTitle.textContent = "KARYAWAN TIDAK PATUH APD";
      alertDesc.textContent = `Nama: ${bad.name} | Pelanggaran: Tidak menggunakan ${bad.missing_apd.join(", ")}.`;
    } else if (unver) {
      alertBanner.className = "alert-banner warn";
      alertTitle.textContent = "BELUM TERVERIFIKASI";
      alertDesc.textContent = `Nama: ${unver.name} | Pastikan sepatu keselamatan terlihat oleh kamera.`;
    } else if (ok) {
      alertBanner.className = "alert-banner ok";
      alertTitle.textContent = "KARYAWAN PATUH APD";
      alertDesc.textContent = `Nama: ${ok.name} | Seluruh APD wajib (helm, rompi, sepatu) terdeteksi lengkap.`;
    } else {
      alertBanner.className = "alert-banner standby";
      alertTitle.textContent = "Memantau Area Kerja";
      alertDesc.textContent = "Menunggu karyawan terdeteksi di depan kamera.";
    }

    personList.textContent = "";
    if (!persons.length) {
      const p = document.createElement("p"); p.className = "muted-empty";
      p.textContent = "Belum ada karyawan terdeteksi di area pantau.";
      personList.appendChild(p);
      return;
    }
    persons.forEach((pr) => {
      const card = document.createElement("div"); card.className = "person-card";
      const head = document.createElement("div"); head.className = "person-head";
      const nm = document.createElement("strong"); nm.textContent = `${pr.name} (${pr.employee_id})`;
      const st = document.createElement("span"); st.className = "pill"; st.textContent = pr.status;
      head.append(nm, st); card.appendChild(head);
      [["Helm keselamatan", pr.helmet], ["Rompi keselamatan", pr.vest], ["Sepatu keselamatan", pr.shoes]].forEach(([lbl, val]) => {
        const row = document.createElement("div"); row.className = "apd-row";
        const s1 = document.createElement("span"); s1.textContent = lbl;
        const s2 = document.createElement("strong");
        s2.textContent = val === true ? "Digunakan" : (val === null ? "Tidak teramati" : "Tidak digunakan");
        row.append(s1, s2); card.appendChild(row);
      });
      personList.appendChild(card);
    });
  }

  function renderLogs() {
    kpiLogs.textContent = logs.length;
    const q = (logSearch.value || "").toLowerCase().trim();
    const filtered = logs.filter((r) => {
      const t = `${r.employee_id} ${r.name} ${r.missing_apd}`.toLowerCase();
      if (q && !t.includes(q)) return false;
      if (activeFilter !== "all" && !(r.missing_apd || "").toLowerCase().includes(activeFilter)) return false;
      return true;
    });
    logTableBody.textContent = "";
    if (!filtered.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td"); td.colSpan = 5; td.className = "muted-empty";
      td.textContent = "Belum ada pelanggaran tercatat."; tr.appendChild(td); logTableBody.appendChild(tr);
      return;
    }
    filtered.forEach((r) => {
      const tr = document.createElement("tr");
      [r.timestamp, r.employee_id, r.name, r.missing_apd].forEach((val) => {
        const td = document.createElement("td"); td.textContent = val || "-"; tr.appendChild(td);
      });
      const tdBtn = document.createElement("td");
      if (r.snapshot) {
        const b = document.createElement("button"); b.className = "btn btn-outline"; b.type = "button"; b.textContent = "Lihat";
        b.addEventListener("click", () => {
          snapModalTitle.textContent = `Bukti: ${r.name} (${r.timestamp})`;
          snapModalImg.src = r.snapshot;
          snapModal.classList.remove("hidden");
        });
        tdBtn.appendChild(b);
      } else tdBtn.textContent = "-";
      tr.appendChild(tdBtn); logTableBody.appendChild(tr);
    });
  }

  // ---- Excel 5-Sheet Export (ExcelJS) ----
  async function exportExcel() {
    if (typeof ExcelJS === "undefined") { alert("ExcelJS belum termuat."); return; }
    const wb = new ExcelJS.Workbook();

    const wsSum = wb.addWorksheet("Ringkasan");
    wsSum.addRow(["LAPORAN RINGKASAN KEPATUHAN APD — PT PLN (PERSERO) UP3 KOTA SUKABUMI"]);
    wsSum.addRow(["Tanggal Ekspor", new Date().toLocaleString("id-ID")]);
    wsSum.addRow([]);
    wsSum.addRow(["Kategori Pelanggaran", "Jumlah Kejadian"]);
    const cHelm = logs.filter((r) => r.missing_apd.includes("helm")).length;
    const cRompi = logs.filter((r) => r.missing_apd.includes("rompi")).length;
    const cSepatu = logs.filter((r) => r.missing_apd.includes("sepatu")).length;
    wsSum.addRow(["Total Kejadian Pelanggaran", logs.length]);
    wsSum.addRow(["Tidak Menggunakan Helm Keselamatan", cHelm]);
    wsSum.addRow(["Tidak Menggunakan Rompi Keselamatan", cRompi]);
    wsSum.addRow(["Tidak Menggunakan Sepatu Keselamatan", cSepatu]);
    wsSum.columns = [{ width: 42 }, { width: 22 }];

    const addLogSheet = (name, subset) => {
      const ws = wb.addWorksheet(name);
      ws.addRow(["No", "Waktu", "ID Karyawan", "Nama", "Pelanggaran APD", "Foto Bukti"]);
      ws.columns = [{ width: 6 }, { width: 22 }, { width: 15 }, { width: 20 }, { width: 32 }, { width: 24 }];
      subset.forEach((r, idx) => {
        const row = ws.addRow([idx + 1, r.timestamp, r.employee_id, r.name, r.missing_apd, ""]);
        if (r.snapshot && r.snapshot.startsWith("data:image/jpeg;base64,")) {
          row.height = 68;
          const imgId = wb.addImage({ base64: r.snapshot.split(",")[1], extension: "jpeg" });
          ws.addImage(imgId, { tl: { col: 5, row: idx + 1 }, ext: { width: 120, height: 85 } });
        }
      });
    };

    addLogSheet("Semua Log", logs);
    addLogSheet("Helm", logs.filter((r) => r.missing_apd.includes("helm")));
    addLogSheet("Rompi", logs.filter((r) => r.missing_apd.includes("rompi")));
    addLogSheet("Sepatu", logs.filter((r) => r.missing_apd.includes("sepatu")));

    const buf = await wb.xlsx.writeBuffer();
    const blob = new Blob([buf], { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `Laporan_Kepatuhan_APD_${new Date().toISOString().slice(0, 10)}.xlsx`;
    a.click();
  }

  // ---- Camera Controls ----
  async function startCamera() {
    if (!ortSession) { alert("Model YOLOv8n ONNX masih dimuat, tunggu sebentar."); return; }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
      });
      video.srcObject = stream;
      await video.play();
      running = true;
      standbyOverlay.classList.add("hidden");
      livePill.style.display = "inline-block";
      latPill.style.display = "inline-block";
      btnCamToggle.textContent = "Matikan Kamera";
      statusBadge.textContent = "\u2022 ONLINE";
      statusBadge.className = "pill pill-online";
      camStatusText.textContent = "Monitoring aktif (YOLOv8n ONNX Web + Face Recognition)";
      requestAnimationFrame(loop);
    } catch (err) {
      alert("Gagal mengakses kamera: " + err.message);
    }
  }

  function stopCamera() {
    running = false; stopAudio();
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    video.srcObject = null;
    octx.clearRect(0, 0, overlay.width, overlay.height);
    standbyOverlay.classList.remove("hidden");
    livePill.style.display = "none"; latPill.style.display = "none";
    btnCamToggle.textContent = "Nyalakan Kamera";
    statusBadge.textContent = "\u2022 STANDBY"; statusBadge.className = "pill pill-standby";
    camStatusText.textContent = "Kamera nonaktif. Klik 'Nyalakan Kamera' untuk memulai pemantauan.";
  }

  btnCamToggle.addEventListener("click", () => (running ? stopCamera() : startCamera()));
  btnCamOverlayStart.addEventListener("click", startCamera);

  btnModeArea.addEventListener("click", () => {
    alertUnknown = true; btnModeArea.classList.add("active"); btnModeReg.classList.remove("active");
  });
  btnModeReg.addEventListener("click", () => {
    alertUnknown = false; btnModeReg.classList.add("active"); btnModeArea.classList.remove("active");
  });

  btnAudioToggle.addEventListener("click", () => {
    muted = !muted;
    if (muted) stopAudio();
    btnAudioToggle.textContent = muted ? "Audio MUTE" : "Audio ON";
  });
  const doTestVoice = () => speakID("Pengujian suara peringatan keselamatan kerja Bahasa Indonesia berhasil dijalankan.", true);
  btnAudioTest.addEventListener("click", doTestVoice);
  btnModalTestVoice.addEventListener("click", doTestVoice);

  // ---- Employee Enrollment + Export/Import JSON ----
  function renderEmployees() {
    empCountBadge.textContent = employees.length;
    modalEmpCount.textContent = `${employees.length} orang`;
    empListContainer.textContent = "";
    if (!employees.length) {
      const p = document.createElement("p"); p.className = "muted-empty";
      p.textContent = "Belum ada karyawan terdaftar. Tambahkan lewat form di atas atau klik Impor Wajah (.json).";
      empListContainer.appendChild(p); return;
    }
    employees.forEach((e, idx) => {
      const row = document.createElement("div"); row.className = "emp-row";
      const sp = document.createElement("span"); sp.textContent = `${e.employee_id} - ${e.name} (${e.descriptors.length} foto)`;
      const del = document.createElement("button"); del.className = "btn btn-danger-outline"; del.type = "button"; del.textContent = "Hapus";
      del.addEventListener("click", () => {
        employees.splice(idx, 1); saveJSON(STORAGE_EMP_KEY, employees); renderEmployees();
      });
      row.append(sp, del); empListContainer.appendChild(row);
    });
  }

  empForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!faceReady) { empFormMsg.textContent = "Model Face Recognition masih dimuat..."; return; }
    const empId = document.getElementById("empIdInput").value.trim().toUpperCase();
    const name = document.getElementById("empNameInput").value.trim();
    const files = Array.from(document.getElementById("empPhotosInput").files);
    if (!empId || !name || !files.length) return;

    empFormMsg.textContent = `Mengekstrak fitur wajah dari ${files.length} foto...`;
    const descriptors = [];
    for (const file of files) {
      const img = await faceapi.bufferToImage(file);
      const det = await faceapi
        .detectSingleFace(img, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.35 }))
        .withFaceLandmarks(true)
        .withFaceDescriptor();
      if (det) descriptors.push(Array.from(det.descriptor));
    }
    if (!descriptors.length) {
      empFormMsg.textContent = "Wajah tidak terdeteksi pada foto yang diunggah. Gunakan foto wajah tampak depan yang jelas.";
      return;
    }
    const existing = employees.find((x) => x.employee_id === empId);
    if (existing) { existing.name = name; existing.descriptors.push(...descriptors); }
    else employees.push({ employee_id: empId, name, descriptors });
    saveJSON(STORAGE_EMP_KEY, employees);
    empFormMsg.textContent = `Berhasil mendaftarkan ${name} (${descriptors.length} foto wajah valid).`;
    empForm.reset();
    renderEmployees();
  });

  btnExportEmp.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(employees, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = "data_wajah_karyawan_pln.json"; a.click();
  });
  btnImportEmp.addEventListener("click", () => importEmpFile.click());
  importEmpFile.addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try {
      const parsed = JSON.parse(await f.text());
      if (Array.isArray(parsed)) {
        employees = parsed; saveJSON(STORAGE_EMP_KEY, employees); renderEmployees();
        empFormMsg.textContent = `Berhasil mengimpor ${employees.length} data wajah karyawan.`;
      }
    } catch { empFormMsg.textContent = "File JSON tidak valid."; }
    importEmpFile.value = "";
  });

  btnManageEmp.addEventListener("click", () => { empModal.classList.remove("hidden"); renderEmployees(); });
  btnCloseEmpModal.addEventListener("click", () => empModal.classList.add("hidden"));
  btnCloseSnapModal.addEventListener("click", () => snapModal.classList.add("hidden"));

  btnExportExcel.addEventListener("click", exportExcel);
  btnResetLogs.addEventListener("click", () => {
    if (!confirm("Hapus seluruh riwayat log pelanggaran dan foto bukti?")) return;
    logs = []; saveJSON(STORAGE_LOG_KEY, logs); renderLogs();
  });
  logSearch.addEventListener("input", renderLogs);
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active"); activeFilter = btn.dataset.filter; renderLogs();
    });
  });

  renderEmployees();
  renderLogs();
})();
