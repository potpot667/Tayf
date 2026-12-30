// Tayf dashboard. Plain JS + canvas, no build step.
"use strict";

const $ = (id) => document.getElementById(id);
const api = async (path, opts = {}) => {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" }, ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(data.detail || res.statusText), { data });
  return data;
};

// ---------- formatting ----------
function fmtHz(hz, digits = 3) {
  const a = Math.abs(hz);
  if (a >= 1e9) return (hz / 1e9).toFixed(digits) + " GHz";
  if (a >= 1e6) return (hz / 1e6).toFixed(digits) + " MHz";
  if (a >= 1e3) return (hz / 1e3).toFixed(digits) + " kHz";
  return hz.toFixed(0) + " Hz";
}
const fmtRate = (fs) => (fs / 1e6).toFixed(3) + " MS/s";
const fmtDur = (s) => s >= 60 ? `${Math.floor(s / 60)} min ${(s % 60).toFixed(0)} s` : s.toFixed(2) + " s";
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------- colormap (viridis-like) ----------
const LUT = (() => {
  const stops = [[0, 68, 1, 84], [0.25, 59, 82, 139], [0.5, 33, 145, 140], [0.75, 94, 201, 98], [1, 253, 231, 37]];
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, r0, g0, b0] = stops[k], [t1, r1, g1, b1] = stops[k + 1];
    const u = (t - t0) / (t1 - t0);
    lut[3 * i] = r0 + u * (r1 - r0); lut[3 * i + 1] = g0 + u * (g1 - g0); lut[3 * i + 2] = b0 + u * (b1 - b0);
  }
  return lut;
})();

// ---------- state ----------
const S = {
  status: null,         // latest session status from the server
  frame: null,          // latest spectrum frame {offset, f0, df, rbw, power}
  auto: { lo: -100, hi: -20, init: false },
  overview: null,       // {canvas, meta}
  ws: null,
  antennas: [],         // antenna registry, for range warnings
  drag: null,           // live drag-to-tune / scan selection state
  presets: [],          // band presets (Lebanon, ITU Region 1)
  hold: null,           // peak-hold trace {f0, df, power, t}
  smooth: null,         // smoothed trace {f0, df, lin, power}
  zoom: null,           // display zoom {c, w}: centre and width in Hz; null = whole span
  sel: null,            // scan: selected frequency {hz}
  lastScan: null,       // scan settings to return to after "Open live here"
  carriers: [],         // the HackRF's own carriers, from the receiver profile
  det: null,            // detections: {boxes, tracks} from the server
  selTrack: null,       // track picked in the candidate table
};
const M = { left: 52, right: 12, top: 8, bottom: 22 };   // plot margins (CSS px)

// ---------- canvas helpers ----------
function fitCanvas(cv) {
  const r = window.devicePixelRatio || 1;
  const w = Math.round(cv.clientWidth * r), h = Math.round(cv.clientHeight * r);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; return true; }
  return false;
}
function plotBox(cv) {
  const r = window.devicePixelRatio || 1;
  return { r, x: M.left * r, y: M.top * r, w: cv.width - (M.left + M.right) * r, h: cv.height - (M.top + M.bottom) * r };
}
function dbRange() {
  const lo = parseFloat($("db-min").value), hi = parseFloat($("db-max").value);
  const r = [isNaN(lo) ? S.auto.lo : lo, isNaN(hi) ? S.auto.hi : hi];
  syncDbSliders(r);
  return r;
}
function spanOf(frame) {
  const n = frame.power.length;
  return [frame.f0 - frame.df / 2, frame.f0 + frame.df * (n - 0.5)];
}
const loOf = (frame) => frame.f0 + frame.df * frame.power.length / 2;   // center bin = LO
// The span the data covers. While a retune is pending (dragging, wheel, click) it
// is already the new span, so the view follows the mouse without waiting for the
// radio; the old spectrum slides along until new data arrives.
function baseSpan() {
  const [lo, hi] = spanOf(S.frame);
  if (S.pending == null) return [lo, hi];
  const half = (hi - lo) / 2;
  return [S.pending.lo - half, S.pending.lo + half];
}
// The frequency window on screen: the whole span, or the zoomed part of it.
// Spectrum, waterfall and every mouse action use this one window.
function viewSpan() {
  const [lo, hi] = baseSpan();
  if (!S.zoom) return [lo, hi];
  const w = Math.min(S.zoom.w, hi - lo);
  const c = Math.min(Math.max(S.zoom.c, lo + w / 2), hi - w / 2);
  return [c - w / 2, c + w / 2];
}
// Zoom by `factor` (< 1 = in) keeping the frequency `anchor` under the mouse.
function zoomAt(anchor, factor) {
  const [bLo, bHi] = baseSpan(), [vLo, vHi] = viewSpan();
  const minW = 32 * S.frame.df;                     // closer than ~32 bins shows only blocks
  const w = Math.min(bHi - bLo, Math.max(minW, (vHi - vLo) * factor));
  if (w >= (bHi - bLo) * 0.999) { S.zoom = null; }
  else {
    const c = (vLo + vHi) / 2;
    S.zoom = { c: anchor - (anchor - c) * w / (vHi - vLo), w };
  }
  showZoom();
  scheduleDraw();
}
function showZoom() {
  const [bLo, bHi] = S.frame ? baseSpan() : [0, 1];
  const z = S.zoom ? (bHi - bLo) / Math.min(S.zoom.w, bHi - bLo) : 1;
  $("ro-zoom").textContent = S.zoom ? `${z.toFixed(1)}× (view ${fmtHz(S.zoom.w, 1)})` : "full span";
  $("btn-zoom-reset").disabled = !S.zoom;
  syncZoomSlider();
  $("btn-zoom").disabled = !(S.zoom && S.status?.mode === "scan");
}
// Frequency labels need more digits the closer you zoom.
const axisDigits = (span) => Math.min(6, Math.max(3, Math.ceil(-Math.log10(span / 8 / 1e6)) + 1));
// Resample a frame into `cols` pixel columns covering [vLo, vHi], max-hold so narrow
// signals stay visible. Columns with no data (outside the frame) are NaN.
function resample(frame, vLo, vHi, cols) {
  const out = new Float32Array(cols), n = frame.power.length, p = frame.power;
  const binOf = (hz) => Math.floor((hz - frame.f0) / frame.df + 0.5);
  for (let c = 0; c < cols; c++) {
    let a = binOf(vLo + (vHi - vLo) * c / cols), b = binOf(vLo + (vHi - vLo) * (c + 1) / cols);
    if (b <= a) b = a + 1;
    if (b <= 0 || a >= n) { out[c] = NaN; continue; }
    a = Math.max(0, a); b = Math.min(n, b);
    let m = -Infinity;
    for (let i = a; i < b; i++) if (p[i] > m) m = p[i];
    out[c] = m === -Infinity ? NaN : m;          // only empty bins (NaN) here
  }
  return out;
}
function median(arr) {
  const s = Float32Array.from(arr).filter((v) => !isNaN(v)).sort();
  return s[s.length >> 1];
}

// ---------- spectrum ----------
function drawSpectrum() {
  const cv = $("cv-spectrum"); fitCanvas(cv);
  const ctx = cv.getContext("2d"), b = plotBox(cv), f = S.frame;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!f) return;
  const [lo, hi] = dbRange(), [fLo, fHi] = viewSpan();
  const yOf = (db) => b.y + b.h * (1 - (db - lo) / (hi - lo));
  const xOf = (hz) => b.x + b.w * (hz - fLo) / (fHi - fLo);
  const css = getComputedStyle(document.documentElement);
  ctx.font = `${11 * b.r}px system-ui`;

  // grid + labels
  ctx.strokeStyle = css.getPropertyValue("--grid"); ctx.fillStyle = css.getPropertyValue("--muted");
  ctx.lineWidth = 1;
  const dbStep = (hi - lo) > 60 ? 20 : 10;
  for (let db = Math.ceil(lo / dbStep) * dbStep; db <= hi; db += dbStep) {
    const y = yOf(db);
    ctx.beginPath(); ctx.moveTo(b.x, y); ctx.lineTo(b.x + b.w, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(db + "", b.x - 6 * b.r, y + 4 * b.r);
  }
  ctx.save(); ctx.translate(12 * b.r, b.y + b.h / 2); ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center"; ctx.fillText(S.status?.mode === "scan" ? "dB / bin" : "dBFS / bin", 0, 0); ctx.restore();
  const digits = axisDigits(fHi - fLo);
  for (let i = 0; i <= 8; i++) {
    const hz = fLo + (fHi - fLo) * i / 8, x = xOf(hz);
    ctx.beginPath(); ctx.moveTo(x, b.y); ctx.lineTo(x, b.y + b.h); ctx.stroke();
    ctx.textAlign = i === 0 ? "left" : i === 8 ? "right" : "center";
    ctx.fillText((hz / 1e6).toFixed(digits), x, b.y + b.h + 15 * b.r);
  }

  // annotations (truth for synthetic scenes, labels in SigMF files)
  if ($("chk-truth").checked && S.status?.annotations) {
    // only the labels that cover the moment shown (a file may label every packet)
    const fsr = S.status.sample_rate_hz, now = (S.status.position_s ?? 0) * fsr, seen = new Set();
    for (const a of S.status.annotations) {
      const lo2 = a["core:freq_lower_edge"], hi2 = a["core:freq_upper_edge"];
      if (lo2 == null || hi2 == null) continue;
      const s0 = a["core:sample_start"] ?? 0, n0 = a["core:sample_count"];
      if (n0 != null && (now < s0 - 0.05 * fsr || now > s0 + n0 + 0.05 * fsr)) continue;
      const key = `${lo2}|${hi2}|${a["core:label"]}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const x0 = xOf(lo2), x1 = Math.max(xOf(hi2), x0 + 2 * b.r);
      ctx.fillStyle = css.getPropertyValue("--truth"); ctx.fillRect(x0, b.y, x1 - x0, b.h);
      ctx.fillStyle = css.getPropertyValue("--truth-line"); ctx.textAlign = "center";
      ctx.fillText(a["core:label"] || "", (x0 + x1) / 2, b.y + 12 * b.r);
    }
  }

  ctx.save(); ctx.beginPath(); ctx.rect(b.x, b.y, b.w, b.h); ctx.clip();
  if ($("chk-bands").checked) drawBands(ctx, b, xOf, fLo, fHi, css);
  // The HackRF's own carriers (receiver profile), so they are not taken for signals
  if ($("chk-spurs").checked) {
    ctx.strokeStyle = ctx.fillStyle = css.getPropertyValue("--spur");
    ctx.lineWidth = 1 * b.r; ctx.setLineDash([2 * b.r, 3 * b.r]); ctx.textAlign = "left";
    for (const c of S.carriers) {
      if (c.freq_hz < fLo || c.freq_hz > fHi) continue;
      const x = xOf(c.freq_hz);
      ctx.beginPath(); ctx.moveTo(x, b.y + 20 * b.r); ctx.lineTo(x, b.y + b.h); ctx.stroke();
      ctx.fillText("HackRF spur", x + 3 * b.r, b.y + 30 * b.r);
    }
    ctx.setLineDash([]);
  }
  // Scan: the selected frequency
  if (S.status?.mode === "scan" && S.sel) {
    ctx.strokeStyle = css.getPropertyValue("--tuned");
    ctx.lineWidth = 1.5 * b.r; ctx.setLineDash([4 * b.r, 3 * b.r]);
    const x = xOf(S.sel.hz); ctx.beginPath(); ctx.moveTo(x, b.y); ctx.lineTo(x, b.y + b.h); ctx.stroke();
    ctx.setLineDash([]);
  }
  const cols = Math.max(1, Math.floor(b.w));
  const line = (vals, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width;
    ctx.beginPath();
    let pen = false;
    for (let c = 0; c < cols; c++) {
      if (isNaN(vals[c])) { pen = false; continue; }      // no data here yet
      const x = b.x + c * b.w / cols, y = yOf(vals[c]);
      pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      pen = true;
    }
    ctx.stroke();
  };
  // peak hold (drawn under the trace), with a marker on its highest point in view
  if (holdMode() !== "off" && S.hold) {
    const h = resample(S.hold, fLo, fHi, cols);
    line(h, css.getPropertyValue("--hold"), 1 * b.r);
    let k = -1;
    for (let c = 0; c < cols; c++) if (!isNaN(h[c]) && (k < 0 || h[c] > h[k])) k = c;
    if (k >= 0) {
      const x = b.x + (k + 0.5) * b.w / cols, y = yOf(h[k]);
      ctx.fillStyle = css.getPropertyValue("--hold");
      ctx.beginPath(); ctx.moveTo(x, y - 2 * b.r); ctx.lineTo(x - 5 * b.r, y - 10 * b.r); ctx.lineTo(x + 5 * b.r, y - 10 * b.r); ctx.fill();
      $("ro-peak").textContent = `${fmtHz(fLo + (k + 0.5) * (fHi - fLo) / cols, digits + 1)}, ${h[k].toFixed(1)} dB`;
    }
  }
  // trace (smoothed if smoothing is on)
  line(resample(S.smooth && smoothAlpha() < 1 ? S.smooth : f, fLo, fHi, cols), css.getPropertyValue("--trace"), 1.2 * b.r);
  // detections: a box from the floor to just above the peak, labelled with the track number
  if (S.det?.on && $("chk-detect").checked) {
    for (const d of S.det.boxes) {
      if (d.f_hi_hz < fLo || d.f_lo_hz > fHi) continue;
      const x0 = xOf(d.f_lo_hz), x1 = Math.max(xOf(d.f_hi_hz), x0 + 3 * b.r);
      const yTop = Math.max(b.y + 2 * b.r, yOf(d.peak_dbfs + 2)), yBot = b.y + b.h;
      const col = d.spur ? css.getPropertyValue("--spur") : css.getPropertyValue("--det");
      ctx.fillStyle = css.getPropertyValue("--det-fill"); ctx.fillRect(x0, yTop, x1 - x0, yBot - yTop);
      ctx.strokeStyle = col; ctx.lineWidth = (d.track === S.selTrack ? 2 : 1) * b.r;
      ctx.setLineDash(d.confirmed ? [] : [3 * b.r, 3 * b.r]);
      ctx.strokeRect(x0, yTop, x1 - x0, yBot - yTop);
      ctx.setLineDash([]);
      if (d.confirmed) { ctx.fillStyle = col; ctx.textAlign = "center"; ctx.fillText(`#${d.track}${d.at_edge ? " ⟷ continues past the edge" : ""}`, (x0 + x1) / 2, yTop - 3 * b.r); }
    }
  }
  if (S.cursorHz != null) {
    ctx.strokeStyle = css.getPropertyValue("--accent"); ctx.lineWidth = 1;
    const x = xOf(S.cursorHz); ctx.beginPath(); ctx.moveTo(x, b.y); ctx.lineTo(x, b.y + b.h); ctx.stroke();
  }
  // Low sample rates: the HackRF's filter can't go below 1.75 MHz, so the span's edges may hold
  // folded-in (aliased) signals: shade them
  if (S.status?.mode !== "scan" && S.frame && edgeUnreliable()) {
    const lo = loOf(S.frame), half = S.status.sample_rate_hz / 2, inner = 0.8 * half;
    ctx.fillStyle = "rgba(139,148,161,0.10)";
    for (const [a, z] of [[lo - half, lo - inner], [lo + inner, lo + half]]) {
      const x0 = xOf(a), x1 = xOf(z);
      if (x1 > b.x && x0 < b.x + b.w) ctx.fillRect(x0, b.y, x1 - x0, b.h);
    }
    ctx.fillStyle = "rgba(139,148,161,0.7)"; ctx.textAlign = "left";
    ctx.fillText("edge: may alias", Math.max(b.x + 2 * b.r, xOf(lo - half) + 3 * b.r), b.y + b.h - 4 * b.r);
  }
  // The Signal Inspector's target (orange while armed)
  const it = S.status?.mode !== "scan" && inspTarget();
  if (S.previewing && S.hoverSel && S.status?.mode !== "scan") {     // what a click would select
    const h = S.hoverSel, x0 = xOf(h.hz - h.bw / 2), x1 = Math.max(xOf(h.hz + h.bw / 2), x0 + 2 * b.r);
    ctx.fillStyle = "rgba(45,212,191,0.10)"; ctx.fillRect(x0, b.y, x1 - x0, b.h);
  }
  if (it) {
    const x0 = xOf(it.f_hz - it.bw_hz / 2), x1 = Math.max(xOf(it.f_hz + it.bw_hz / 2), x0 + 2 * b.r);
    const col = S.armed ? "255,138,92" : "255,196,77";
    ctx.fillStyle = `rgba(${col},0.10)`; ctx.fillRect(x0, b.y, x1 - x0, b.h);
    ctx.strokeStyle = `rgba(${col},0.9)`; ctx.lineWidth = 1 * b.r; ctx.setLineDash([2 * b.r, 2 * b.r]);
    ctx.strokeRect(x0, b.y, x1 - x0, b.h); ctx.setLineDash([]);
    ctx.fillStyle = `rgb(${col})`; ctx.textAlign = "left";
    ctx.fillText(S.armed ? "armed" : "selected", x1 + 3 * b.r, b.y + 12 * b.r);
  }
  drawStations(ctx, b, xOf, fLo, fHi, css);
  drawListenMarker(ctx, b, xOf, css);
  // Live: the frequency you tuned to (the LO sits offset_hz away from it)
  if (S.status?.mode === "live") {
    const tuned = S.pending ? S.pending.tuned : S.status.tuned_hz;
    ctx.strokeStyle = css.getPropertyValue("--tuned"); ctx.lineWidth = 1.5 * b.r; ctx.setLineDash([4 * b.r, 3 * b.r]);
    const x = xOf(tuned); ctx.beginPath(); ctx.moveTo(x, b.y); ctx.lineTo(x, b.y + b.h); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.restore();
}

// Band presets as labelled strips along the top of the spectrum.
function drawBands(ctx, b, xOf, fLo, fHi, css) {
  for (const band of S.presets) {
    if (band.id === "all" || band.hi_hz < fLo || band.lo_hz > fHi) continue;
    const x0 = Math.max(b.x, xOf(band.lo_hz)), x1 = Math.min(b.x + b.w, xOf(band.hi_hz));
    ctx.fillStyle = css.getPropertyValue("--band"); ctx.fillRect(x0, b.y, Math.max(x1 - x0, 2 * b.r), b.h);
    ctx.fillStyle = css.getPropertyValue("--band-line"); ctx.fillRect(x0, b.y, Math.max(x1 - x0, 2 * b.r), 3 * b.r);
    const label = band.name, w = ctx.measureText(label).width;
    if (x1 - x0 > w + 6 * b.r || (x1 - x0 > 30 * b.r)) {
      ctx.textAlign = "left";
      ctx.fillText(x1 - x0 > w + 6 * b.r ? label : band.id, x0 + 3 * b.r, b.y + 15 * b.r);
    }
  }
}

// ---------- waterfall ----------
// The waterfall keeps its rows as data (each frame's own frequencies and powers),
// not as a picture. It is drawn for whatever window the spectrum shows, so zoom,
// pan and retunes keep every past row sharp and at its true frequency (like SDR++).
// Only a new row is drawn on its own; a change of view or colours redraws them all.
const WF = { canvas: document.createElement("canvas"), rows: [], key: "", newRows: 0, view: null, sharpAt: 0, movedAt: 0 };
function resetWaterfall() {
  WF.rows = []; WF.key = ""; WF.newRows = 0; WF.view = null;
  drawWaterfall();
}
function pushWaterfallRow(frame) {
  WF.rows.unshift(frame);
  if (WF.rows.length > Math.max(WF.canvas.height, 50)) WF.rows.pop();
  WF.newRows++;
}
// Which bins fall in each pixel column (same rule as resample). Rows on the same
// frequency grid share one map, so a full redraw stays fast while zooming.
function columnMap(row, vLo, vHi, w) {
  const n = row.power.length, a = new Int32Array(w), b = new Int32Array(w);
  const binOf = (hz) => Math.floor((hz - row.f0) / row.df + 0.5);
  for (let c = 0; c < w; c++) {
    let i = binOf(vLo + (vHi - vLo) * c / w), j = binOf(vLo + (vHi - vLo) * (c + 1) / w);
    if (j <= i) j = i + 1;
    if (j <= 0 || i >= n) { a[c] = b[c] = 0; continue; }
    a[c] = Math.max(0, i); b[c] = Math.min(n, j);
  }
  return [a, b];
}
function paintRows(img, w, from, to, vLo, vHi, lo, hi) {
  const maps = new Map(), d = img.data, scale = 255 / (hi - lo);
  for (let r = from; r < to; r++) {
    const row = WF.rows[r], base = 4 * (r - from) * w;
    if (!row) { for (let i = 0; i < w; i++) d[base + 4 * i + 3] = 255; continue; }   // black
    const key = `${row.f0}|${row.df}|${row.power.length}`;
    if (!maps.has(key)) maps.set(key, columnMap(row, vLo, vHi, w));
    const [A, B] = maps.get(key), p = row.power;
    for (let c = 0; c < w; c++) {
      const o = base + 4 * c;
      let m = -Infinity;
      for (let i = A[c]; i < B[c]; i++) if (p[i] > m) m = p[i];       // max-hold, like the spectrum
      d[o + 3] = 255;
      if (m === -Infinity) { d[o] = d[o + 1] = d[o + 2] = 0; continue; }
      const k = Math.max(0, Math.min(255, Math.round((m - lo) * scale)));
      d[o] = LUT[3 * k]; d[o + 1] = LUT[3 * k + 1]; d[o + 2] = LUT[3 * k + 2];
    }
  }
}
// A full redraw (every row) costs tens of ms. While the view is moving (zoom, pan,
// tuning) the last image is only stretched and slid into place, which is instant;
// the sharp redraw follows when the mouse rests, and at least every WF_SHARP_MS
// during a long drag so the waterfall never looks frozen.
const WF_REST_MS = 150, WF_SHARP_MS = 300;
let wfRestTimer = null;
function renderWaterfall(w, h) {
  const c = WF.canvas.getContext("2d");
  if (WF.canvas.width !== w || WF.canvas.height !== h) { WF.canvas.width = w; WF.canvas.height = h; WF.key = ""; }
  if (!S.frame) return;
  const [vLo, vHi] = viewSpan(), now = performance.now();
  // Colours follow the dB range; rounded so the slowly moving auto range does not
  // force a full redraw on every frame.
  const [lo, hi] = dbRange().map((v) => Math.round(v * 2) / 2);
  if (!WF.seen || WF.seen[0] !== vLo || WF.seen[1] !== vHi) { WF.seen = [vLo, vHi]; WF.movedAt = now; }
  const key = `${vLo}|${vHi}|${lo}|${hi}|${w}|${h}`;
  if (key !== WF.key) {
    const onlyMoved = WF.view && WF.db[0] === lo && WF.db[1] === hi && WF.size === `${w}|${h}`;
    if (onlyMoved && now - WF.movedAt < WF_REST_MS && now - WF.sharpAt < WF_SHARP_MS) {
      clearTimeout(wfRestTimer);
      wfRestTimer = setTimeout(scheduleDraw, WF_REST_MS);   // sharpen once the mouse rests
      return;
    }
    const img = c.createImageData(w, h);
    paintRows(img, w, 0, h, vLo, vHi, lo, hi);
    c.putImageData(img, 0, 0);
    Object.assign(WF, { key, view: [vLo, vHi], db: [lo, hi], size: `${w}|${h}`, sharpAt: performance.now(), newRows: 0 });
    return;
  }
  if (WF.newRows > 0) {
    const n = Math.min(WF.newRows, h);
    c.drawImage(WF.canvas, 0, 0, w, h - n, 0, n, w, h - n);   // scroll the old rows down
    const img = c.createImageData(w, n);
    paintRows(img, w, 0, n, vLo, vHi, lo, hi);
    c.putImageData(img, 0, 0);
    WF.newRows = 0;
  }
}
function drawWaterfall() {
  const cv = $("cv-waterfall");
  fitCanvas(cv);
  const ctx = cv.getContext("2d"), b = plotBox(cv);
  const w = Math.max(1, Math.floor(b.w)), h = Math.max(1, Math.floor(cv.height - b.y - 4 * b.r));
  renderWaterfall(w, h);
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.save(); ctx.beginPath(); ctx.rect(b.x, b.y, b.w, h); ctx.clip();
  ctx.fillStyle = "#000"; ctx.fillRect(b.x, b.y, b.w, h);
  // The image covers WF.view; place it inside the current view (stretched while moving).
  let x = b.x, iw = b.w;
  if (S.frame && WF.view) {
    const [vLo, vHi] = viewSpan();
    x = b.x + (WF.view[0] - vLo) / (vHi - vLo) * b.w;
    iw = (WF.view[1] - WF.view[0]) / (vHi - vLo) * b.w;
  }
  ctx.imageSmoothingEnabled = iw > b.w * 1.5;           // smooth only while stretched a lot
  ctx.drawImage(WF.canvas, x, b.y, iw, h);
  ctx.restore();
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--muted");
  ctx.font = `${11 * b.r}px system-ui`; ctx.textAlign = "right";
  ctx.fillText("now", b.x - 6 * b.r, b.y + 10 * b.r);
  ctx.fillText("older", b.x - 6 * b.r, b.y + WF.canvas.height - 4 * b.r);
}

// ---------- overview / timeline ----------
async function loadOverview() {
  const o = await api("/api/session/overview?rows=400&nfft=1024");
  const bytes = Uint8Array.from(atob(o.data_b64), (c) => c.charCodeAt(0));
  const img = document.createElement("canvas");
  img.width = o.rows; img.height = o.cols;          // x = time, y = frequency
  const c = img.getContext("2d"), d = c.createImageData(o.rows, o.cols);
  for (let r = 0; r < o.rows; r++) {
    for (let col = 0; col < o.cols; col++) {
      const k = bytes[r * o.cols + col], p = 4 * ((o.cols - 1 - col) * o.rows + r);
      d.data[p] = LUT[3 * k]; d.data[p + 1] = LUT[3 * k + 1]; d.data[p + 2] = LUT[3 * k + 2]; d.data[p + 3] = 255;
    }
  }
  c.putImageData(d, 0, 0);
  S.overview = { canvas: img, meta: o };
  drawOverview();
}
function drawOverview() {
  const cv = $("cv-overview"); fitCanvas(cv);
  const ctx = cv.getContext("2d"), r = window.devicePixelRatio || 1;
  const b = { x: M.left * r, y: 4 * r, w: cv.width - (M.left + M.right) * r, h: cv.height - 20 * r };
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!S.overview || !S.status?.active) return;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(S.overview.canvas, b.x, b.y, b.w, b.h);
  const dur = S.status.duration_s, pos = S.frame ? S.frame.offset : S.status.position_s;
  const x = b.x + b.w * Math.min(1, pos / dur);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5 * r;
  ctx.beginPath(); ctx.moveTo(x, b.y); ctx.lineTo(x, b.y + b.h); ctx.stroke();
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--muted");
  ctx.font = `${11 * r}px system-ui`;
  for (let i = 0; i <= 5; i++) {
    ctx.textAlign = i === 0 ? "left" : i === 5 ? "right" : "center";
    ctx.fillText((dur * i / 5).toFixed(1) + " s", b.x + b.w * i / 5, b.y + b.h + 14 * r);
  }
  S.overviewBox = b;
}

// ---------- frames from the server ----------
function onFrame(buf) {
  const h = new Float64Array(buf, 0, 4);
  const frame = { offset: h[0], f0: h[1], df: h[2], rbw: h[3], power: new Float32Array(buf, 32) };
  S.frame = frame;
  updateHold(frame);
  updateSmooth(frame);
  // The retune we asked for has arrived: stop showing the predicted view.
  if (S.pending && !S.drag && !S.pending.unsent && Math.abs(loOf(frame) - S.pending.lo) < 2 * frame.df) S.pending = null;
  if (S.pending && performance.now() - S.pending.t > 2000 && !S.drag) S.pending = null;   // give up waiting
  // Auto dB range: floor (median) - 10 dB up to peak + 5 dB, smoothed so it doesn't jump.
  const floor = median(frame.power);
  let peak = -Infinity; for (const v of frame.power) if (v > peak) peak = v;
  const lo = floor - 10, hi = Math.max(peak + 5, floor + 30);
  if (!S.auto.init) { S.auto = { lo, hi, init: true }; }
  else { S.auto.lo += 0.05 * (lo - S.auto.lo); S.auto.hi += 0.05 * (hi - S.auto.hi); }

  $("ro-time").textContent = frame.offset.toFixed(3) + " s";
  $("ro-rbw").textContent = fmtHz(frame.rbw, 1);
  $("ro-floor").textContent = `${floor.toFixed(1)} dB/bin · ${(floor - 10 * Math.log10(frame.rbw)).toFixed(1)} /Hz`;
  if (S.status?.playing) pushWaterfallRow(frame);
  scheduleDraw();
}
// Peak hold and smoothing keep one value per bin. After a retune the bins move to
// new frequencies: shift the kept values by whole bins so each stays at its true
// frequency (as the waterfall does). A new bin width (FFT size, rate, scan bin) starts over.
function regrid(state, frame, key) {
  const n = frame.power.length;
  if (!state || state.df !== frame.df || state[key].length !== n) return null;
  const shift = Math.round((frame.f0 - state.f0) / frame.df);
  if (shift === 0) return state;
  const out = new Float32Array(n).fill(NaN), old = state[key];
  for (let i = Math.max(0, -shift); i < Math.min(n, n - shift); i++) out[i] = old[i + shift];
  return { ...state, f0: state.f0 + shift * frame.df, [key]: out };
}
const holdMode = () => $("sel-hold").value;              // off | hold | decay
const HOLD_DECAY_DB_S = 10;
function updateHold(frame) {
  if (holdMode() === "off") { S.hold = null; return; }
  const now = performance.now(), p = frame.power;
  S.hold = regrid(S.hold, frame, "power");
  if (!S.hold) { S.hold = { f0: frame.f0, df: frame.df, power: Float32Array.from(p), t: now }; return; }
  const h = S.hold.power, fall = holdMode() === "decay" ? HOLD_DECAY_DB_S * (now - S.hold.t) / 1000 : 0;
  for (let i = 0; i < p.length; i++) {
    const v = h[i] - fall;                               // decay: old peaks sink slowly
    h[i] = isNaN(p[i]) ? v : !(v >= p[i]) ? p[i] : v;
  }
  S.hold.t = now;
}
// Smoothing: each bin's power (linear, not dB) is a running average over recent
// frames. Steady signals stand out of a calmer floor; short bursts get flattened.
const SMOOTH = { off: 1, light: 0.5, medium: 0.2, heavy: 0.07 };
const smoothAlpha = () => SMOOTH[$("sel-smooth").value];
function updateSmooth(frame) {
  const a = smoothAlpha(), p = frame.power;
  if (a >= 1) { S.smooth = null; return; }
  S.smooth = regrid(S.smooth, frame, "lin");
  if (!S.smooth) S.smooth = { f0: frame.f0, df: frame.df, lin: new Float32Array(p.length).fill(NaN), power: new Float32Array(p.length) };
  const L = S.smooth.lin, out = S.smooth.power;
  for (let i = 0; i < p.length; i++) {
    const x = 10 ** (p[i] / 10);
    L[i] = isNaN(L[i]) ? x : isNaN(x) ? L[i] : L[i] + a * (x - L[i]);
    out[i] = 10 * Math.log10(L[i]);
  }
}
let drawPending = false;
function scheduleDraw() {
  if (drawPending) return;
  drawPending = true;
  requestAnimationFrame(() => { drawPending = false; drawSpectrum(); drawWaterfall(); drawOverview(); });
}

function connectWs() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/spectrum`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const m = JSON.parse(ev.data);
      if (m.type === "status") setStatus(m);
      else if (m.type === "det") { S.det = m; showCandidates(); scheduleDraw(); }
    }
    else onFrame(ev.data);
  };
  ws.onclose = () => setTimeout(connectWs, 1000);
  S.ws = ws;
}

function setStatus(st) {
  const prevId = S.status?.session_id;
  S.status = st;
  showListen(st.listen);
  loadStations(st.stations_rev);
  const badge = $("session-badge");
  badge.textContent = st.active ? `Session ${st.session_id}: ${st.mode}` : "No session";
  badge.classList.toggle("on", !!st.active);
  // a simulated radio or a synthetic recording must never pass for real signals
  const fake = st.active && /Simulated|synthetic/i.test(`${st.settings?.hardware || ""} ${st.name || ""}`);
  $("session-badge2").textContent = st.active ? st.mode + (fake ? (st.mode === "recording" ? " · synthetic" : " · simulated") : "") : "";
  $("session-badge2").classList.toggle("sim", !!fake);
  $("session-badge2").dataset.tip = fake ? "Not a real radio: the Simulated HackRF (used when no HackRF is found) or a synthetic test recording. Its signals are made up." : "";
  if (st.active && st.mode !== "scan" && !$("insp-f").value) setInspTarget(st.mode === "live" ? st.tuned_hz : st.center_freq_hz, null, false);
  $("gain-total").textContent = st.active && st.gains && st.mode !== "recording" ? `${st.gains.total_db} dB total` : "";
  if (!st.active) return;
  const live = st.mode === "live", scan = st.mode === "scan";
  $("analysis").classList.toggle("mode-live", live);
  $("analysis").classList.toggle("mode-scan", scan);
  $("analysis").classList.toggle("mode-recording", st.mode === "recording");
  for (const id of ["cv-spectrum", "cv-waterfall"]) $(id).classList.toggle("tunable", live);
  $("btn-play").textContent = live || scan ? (st.playing ? "Freeze" : "Run") : (st.playing ? "Pause" : "Play");
  $("sel-nfft").value = String(st.nfft);
  if (st.detector) {
    $("chk-detect").checked = st.detector.on;
    if (document.activeElement !== $("in-minsnr")) $("in-minsnr").value = st.detector.min_snr_db;
  }
  $("chk-dc").checked = st.dc_remove;
  showHealth(st);
  showZoom();
  updateRxStatus();
  updateFlow();
  $("an-title").textContent = st.name;
  if (scan) {
    showScan(st);
  } else if (live) {
    $("btn-live-back").classList.toggle("hidden", !S.lastScan);
    if (st.session_id !== prevId) $("check-panel").innerHTML = '<p class="muted">Press <b>Receiver Check</b> in the Gain section.</p>';
    $("btn-check").disabled = !!st.checking || !!st.recording;
    if (document.activeElement !== $("in-freq") && !S.pending) $("in-freq").value = (st.tuned_hz / 1e6).toFixed(4);
    $("sel-rate").value = String(st.sample_rate_hz);
    $("chk-amp").checked = st.gains.amp;
    $("sel-lna").value = String(st.gains.lna_db); $("lna-val").textContent = st.gains.lna_db;
    $("rng-vga").value = st.gains.vga_db; $("vga-val").textContent = st.gains.vga_db;
    $("chk-offset").checked = st.offset_tuning;
    $("chk-agc").checked = st.agc.on;
    $("agc-info").textContent = st.agc.on ? (st.agc.changes ? `${st.agc.changes} change${st.agc.changes > 1 ? "s" : ""}, last: ${st.agc.last}` : "watching the level") : "";
    $("sel-antenna").value = st.antenna_id || "";
    $("ro-tuned").textContent = fmtHz(st.tuned_hz, 4);
    $("ro-lo").textContent = st.offset_hz ? `${fmtHz(st.center_freq_hz, 4)} (+${fmtHz(st.offset_hz, 0)})` : fmtHz(st.center_freq_hz, 4);
    $("ro-ovf").textContent = st.overflows;
    $("ro-ovf").classList.toggle("warn", st.overflows > 0);
    $("an-info").textContent = `${fmtRate(st.sample_rate_hz)} · total gain ${st.gains.total_db} dB`;
    $("ant-warn").textContent = antennaWarning(st.antenna_id, st.tuned_hz);
    showRecording(st);
  } else {
    $("sel-speed").value = String(st.speed);
    if (st.session_id !== prevId) {
      const s = st.settings;
      const gains = s.lna_gain_db == null ? "gains unknown" : `amp ${s.amp_on ? "on" : "off"}, LNA ${s.lna_gain_db} dB, VGA ${s.vga_gain_db} dB`;
      $("an-info").textContent = `${fmtHz(st.center_freq_hz)} · ${fmtRate(st.sample_rate_hz)} · ${fmtDur(st.duration_s)} · ${gains}` +
        (st.comparable ? "" : " · not comparable with history");
    }
  }
}

function showScan(st) {
  const busy = (id) => document.activeElement === $(id);
  if (!busy("scan-lo")) $("scan-lo").value = +(st.f_lo_hz / 1e6).toFixed(3);
  if (!busy("scan-hi")) $("scan-hi").value = +(st.f_hi_hz / 1e6).toFixed(3);
  $("scan-preset").value = st.preset_id || "";
  $("scan-bin").value = String(st.bin_hz);
  $("scan-amp").checked = st.gains.amp;
  $("scan-lna").value = String(st.gains.lna_db); $("scan-lna-val").textContent = st.gains.lna_db;
  $("scan-vga").value = String(st.gains.vga_db); $("scan-vga-val").textContent = st.gains.vga_db;
  $("scan-ant").value = st.antenna_id || "";
  $("ro-range").textContent = `${fmtHz(st.f_lo_hz, 1)} – ${fmtHz(st.f_hi_hz, 1)}`;
  $("ro-sweeps").textContent = `${st.sweeps} (${st.sweep_rate.toFixed(1)} per s)` + (st.error ? ` · stopped: ${st.error}` : "");
  $("ro-sweeps").classList.toggle("warn", !!st.error);
  $("an-info").textContent = `bin ${fmtHz(st.bin_hz, 0)} · total gain ${st.gains.total_db} dB`;
  $("scan-warn").textContent = scanAntennaWarning(st.antenna_id, st.f_lo_hz, st.f_hi_hz);
  $("scan-preset-info").innerHTML = presetNote(S.presets.find((b) => b.id === st.preset_id));
}
function scanAntennaWarning(antennaId, lo, hi) {
  const a = S.antennas.find((x) => x.id === antennaId);
  if (!a) return "No antenna selected";
  if (lo >= a.freq_min_hz && hi <= a.freq_max_hz) return "";
  return `Partly outside antenna range (${fmtHz(a.freq_min_hz, 0)} – ${fmtHz(a.freq_max_hz, 0)})`;
}
function presetNote(band) {
  if (!band) return "";
  const tag = band.verified ? '<span class="tag seen">seen here</span>' : '<span class="tag expected">expected (Region 1 table)</span>';
  return `${tag}${esc(band.expect)}${band.seen ? ` <span class="muted">· ${esc(band.seen)}</span>` : ""}` +
    (band.hint ? ` <span class="muted">· Scan hint: ${esc(band.hint)}</span>` : "");
}

function showHealth(st) {
  const h = st.health || {};
  if (h.level_dbfs == null) return;
  const lvl = $("ro-level"), clip = $("ro-clip");
  const hint = { ok: "", low: " (low: raise the gain)", clipping: " (clipping: lower the gain)" }[h.level_hint];
  lvl.textContent = `${h.level_dbfs.toFixed(1)} dBFS`;
  clip.textContent = `${h.clip_pct.toFixed(2)} %`;
  void hint;
  lvl.classList.toggle("warn", h.level_hint === "low");
  clip.classList.toggle("warn", h.level_hint === "clipping");
}

function showRecording(st) {
  const rec = st.recording, btn = $("btn-rec"), info = $("rec-info");
  btn.classList.toggle("on", !!rec);
  info.classList.toggle("on", !!rec);
  if (rec) {
    btn.innerHTML = "&#9632; Stop";
    info.textContent = `REC ${rec.seconds.toFixed(1)}${rec.limit_s ? " of " + rec.limit_s : ""} s · ${rec.mbytes.toFixed(1)} MB · ` +
      `${rec.segments} segment${rec.segments > 1 ? "s" : ""}` +
      (rec.dropped_samples ? ` · ${rec.dropped_samples} samples lost (disk too slow)` : "") +
      " · changing the sample rate stops the recording";
  } else {
    btn.innerHTML = '<span class="rdot">&#9679;</span> Record';
    const s = st.last_saved;
    info.textContent = s ? `Saved ${s.name} (${s.seconds} s, ${s.mbytes} MB) in ${s.session ? "session " + s.session : "unsorted (no recording session set)"}.` : "";
  }
}

function antennaWarning(antennaId, hz) {
  const a = S.antennas.find((x) => x.id === antennaId);
  if (!a) return "No antenna selected";
  if (hz < a.freq_min_hz || hz > a.freq_max_hz) return `Outside antenna range (${fmtHz(a.freq_min_hz, 0)} – ${fmtHz(a.freq_max_hz, 0)})`;
  return "";
}

// ---------- interactions ----------
async function control(body) {
  try { setStatus(await api("/api/session/control", { method: "POST", body })); }
  catch (e) { alert(e.message); }
}
$("btn-play").onclick = () => control({ playing: !S.status?.playing });
$("sel-speed").onchange = (e) => control({ speed: parseFloat(e.target.value) });
$("sel-nfft").onchange = (e) => control({ nfft: parseInt(e.target.value) });
$("chk-dc").onchange = (e) => control({ dc_remove: e.target.checked });
$("btn-rec").onclick = async () => {
  const on = !S.status?.recording;
  if (on && !(await folderStillRight())) return;
  const seconds = on && parseFloat($("rec-secs").value) || null;
  try { setStatus(await api("/api/session/record", { method: "POST", body: { on, seconds } })); }
  catch (e) { alert(e.message); }
};

// ---------- live tuning ----------
// Every way of tuning (drag, click, wheel, typing) first moves the view to where
// the radio is going (S.pending), then sends the retune. The view follows the mouse
// at once; retunes are rate-limited to what the HackRF can do (~60 ms each).
const RETUNE_MS = 100;
let lastTuneSent = 0, tuneTimer = null;
const clampHz = (hz) => Math.min(6e9 - 2e7, Math.max(1e6, hz));
function setPending(tuned) {
  tuned = clampHz(tuned);
  const offset = S.status.offset_tuning ? S.status.offset_hz : 0;
  S.pending = { tuned, lo: tuned + offset, t: performance.now(), unsent: true };
  $("in-freq").value = (tuned / 1e6).toFixed(4);
  scheduleDraw();
}
function sendPending(now = false) {
  clearTimeout(tuneTimer);
  const wait = now ? 0 : Math.max(0, RETUNE_MS - (performance.now() - lastTuneSent));
  tuneTimer = setTimeout(() => {
    if (!S.pending) return;
    lastTuneSent = performance.now();
    S.pending.unsent = false;
    control({ center_hz: Math.round(S.pending.tuned) });
  }, wait);
}
const tuneTo = (hz) => { setPending(hz); sendPending(true); };
const currentTuned = () => (S.pending ? S.pending.tuned : S.status.tuned_hz);
$("in-freq").onchange = (e) => { const v = parseFloat(e.target.value); if (!isNaN(v)) { tuneTo(v * 1e6); followTo(v * 1e6); } };
$("sel-rate").onchange = (e) => control({ sample_rate_hz: parseFloat(e.target.value) });
$("chk-amp").onchange = (e) => control({ amp: e.target.checked });
$("sel-lna").onchange = (e) => control({ lna_db: parseInt(e.target.value) });
$("rng-vga").oninput = (e) => { $("vga-val").textContent = e.target.value; };
$("sel-lna").oninput = (e) => { $("lna-val").textContent = e.target.value; };
$("scan-lna").oninput = (e) => { $("scan-lna-val").textContent = e.target.value; };
$("scan-vga").oninput = (e) => { $("scan-vga-val").textContent = e.target.value; };
$("rng-vga").onchange = (e) => control({ vga_db: parseInt(e.target.value) });
$("chk-offset").onchange = (e) => control({ offset_tuning: e.target.checked });
$("chk-agc").onchange = (e) => control({ agc: e.target.checked });
$("chk-detect").onchange = (e) => control({ detect: e.target.checked });
$("in-minsnr").onchange = (e) => control({ min_snr_db: parseFloat(e.target.value) });
$("sel-antenna").onchange = (e) => control({ antenna_id: e.target.value });

// Mouse on the spectrum or waterfall (they share one view, so both behave the same):
//  - Ctrl + wheel (or touchpad pinch): zoom around the mouse. In recordings and
//    scans, where the wheel has nothing to tune, the plain wheel zooms too.
//  - drag sideways: the view moves like a map. Live: zoomed in, it pans within what
//    the radio receives and retunes only when you drag past the edge; at full span
//    it retunes as you drag.
//  - click: live = tune there; scan = select the signal (snaps to its peak).
//  - wheel (live): one tuning step per notch (Shift = 10x finer); quick notches add up.
function hzAtMouse(cv, e) {
  const b = plotBox(cv), x = (e.clientX - cv.getBoundingClientRect().left) * b.r;
  const [vLo, vHi] = viewSpan();
  return vLo + (vHi - vLo) * (x - b.x) / b.w;
}
for (const id of ["cv-spectrum", "cv-waterfall"]) {
  const cv = $(id);
  cv.addEventListener("mousedown", (e) => {
    if (!S.status?.active || !S.frame || e.button !== 0) return;
    if (onListenMarker(cv, e)) { S.markDrag = { cv }; e.preventDefault(); return; }
    const [vLo, vHi] = viewSpan();
    S.drag = { cv, x0: e.clientX, moved: false, start: S.status.mode === "live" ? currentTuned() : null,
               c0: (vLo + vHi) / 2, hzPerPx: (vHi - vLo) / plotBox(cv).w * (window.devicePixelRatio || 1) };
    cv.classList.add("dragging");
    e.preventDefault();
  });
  cv.addEventListener("wheel", (e) => {
    if (!S.status?.active || !S.frame) return;
    e.preventDefault();
    const live = S.status.mode === "live";
    if (e.ctrlKey || !live) {
      zoomAt(hzAtMouse(cv, e), Math.exp(e.deltaY * 0.0025));   // one notch ≈ 22 %; a pinch sends many small steps
      return;
    }
    const step = parseFloat($("sel-step").value) / (e.shiftKey ? 10 : 1);
    const base = Math.round(currentTuned() / step) * step;
    setPending(base + (e.deltaY < 0 ? step : -step));
    sendPending();
    followTo(S.pending.tuned);
  }, { passive: false });
}
window.addEventListener("mousemove", (e) => {
  if (S.markDrag) return dragListenMarker(e);
  const d = S.drag;
  if (!d) return;
  const dx = e.clientX - d.x0;
  if (Math.abs(dx) > 3) d.moved = true;
  if (!d.moved) return;
  if (!S.zoom) {
    if (d.start != null) { setPending(d.start - dx * d.hzPerPx); sendPending(); followTo(S.pending.tuned); }   // live, full span: tune
    return;
  }
  // Zoomed: pan the view. Live: if that leaves what the radio receives, retune by the overshoot.
  S.zoom.c = d.c0 - dx * d.hzPerPx;
  if (d.start != null) {
    const [bLo, bHi] = baseSpan(), half = S.zoom.w / 2;
    const over = S.zoom.c + half > bHi ? S.zoom.c + half - bHi : S.zoom.c - half < bLo ? S.zoom.c - half - bLo : 0;
    if (over !== 0) { setPending(currentTuned() + over); sendPending(); }
  } else {
    const [bLo, bHi] = baseSpan();                    // recordings and scans: stay inside the data
    S.zoom.c = Math.min(Math.max(S.zoom.c, bLo + S.zoom.w / 2), bHi - S.zoom.w / 2);
  }
  { const [a, z] = viewSpan(); followTo((a + z) / 2); }
  scheduleDraw();
});
window.addEventListener("mouseup", (e) => {
  if (S.markDrag) { S.markDrag = null; return; }
  const d = S.drag;
  if (!d) return;
  d.cv.classList.remove("dragging");
  S.drag = null;
  if (!d.moved && S.status?.mode !== "scan") {          // a click selects the frequency
    selectAt(hzAtMouse(d.cv, e));
    if (L.on) moveListen(S.lockedVal * 1e6, parseFloat($("insp-bw").value));      // heard: go on there at once
    S.pickMode = false; $("insp-pick").classList.remove("active");
    S.pending = null;
    return;
  }
  if (S.status?.mode === "scan") {
    if (!d.moved) setSelection({ hz: snapToPeak(hzAtMouse(d.cv, e)) });
    return;
  }
  if (d.start == null) return;                        // recordings: drag only pans
  sendPending(true);                                  // live: a drag tuned
});
$("btn-zoom-reset").onclick = () => { S.zoom = null; showZoom(); scheduleDraw(); };
for (const id of ["db-min", "db-max", "chk-truth"]) $(id).oninput = scheduleDraw;
$("cv-overview").onclick = (e) => {
  if (!S.overviewBox || !S.status) return;
  const r = window.devicePixelRatio || 1, cv = e.currentTarget;
  const x = (e.clientX - cv.getBoundingClientRect().left) * r;
  const t = Math.max(0, Math.min(1, (x - S.overviewBox.x) / S.overviewBox.w)) * S.status.duration_s;
  control({ seek_s: t });
};
for (const id of ["cv-spectrum", "cv-waterfall"]) {
  const cv = $(id);
  cv.onmousemove = (e) => {
    if (!S.frame || S.drag || S.markDrag) return;
    cv.classList.toggle("on-marker", onListenMarker(cv, e));
    const hz = hzAtMouse(cv, e), i = Math.round((hz - S.frame.f0) / S.frame.df);
    S.cursorHz = hz;
    previewAt(hz);
    const p = S.frame.power[i];
    $("ro-cursor").textContent = fmtHz(hz, 4) + (p === undefined ? "" : `, ${p.toFixed(1)} dBFS`);
    scheduleDraw();
  };
  cv.onmouseleave = () => { S.cursorHz = null; endPreview(); scheduleDraw(); };
  cv.addEventListener("dblclick", (e) => {                       // live: double-click tunes
    if (S.status?.mode !== "live" || !S.frame) return;
    setPending(hzAtMouse(cv, e)); sendPending(true); followTo(S.pending.tuned);
  });
}
window.addEventListener("resize", scheduleDraw);            // the waterfall redraws from its rows

// ---------- scan: select, zoom, open live ----------
// A click picks the strongest bin within a few pixels, so you land on the signal.
function snapToPeak(hz) {
  const f = S.frame, [vLo, vHi] = viewSpan();
  const reach = 4 * (vHi - vLo) / $("cv-spectrum").clientWidth;
  const a = Math.max(0, Math.floor((hz - reach - f.f0) / f.df));
  const b = Math.min(f.power.length - 1, Math.ceil((hz + reach - f.f0) / f.df));
  let best = null;
  for (let i = a; i <= b; i++) if (!isNaN(f.power[i]) && (best == null || f.power[i] > f.power[best])) best = i;
  return best == null ? hz : f.f0 + best * f.df;
}
function setSelection(sel) {
  S.sel = sel;
  $("scan-actions").classList.toggle("hidden", !sel);
  if (sel) {
    const i = Math.round((sel.hz - S.frame.f0) / S.frame.df), p = S.frame.power[i];
    $("scan-sel").textContent = `Selected ${fmtHz(sel.hz, 4)}` + (p == null || isNaN(p) ? "" : ` (${p.toFixed(1)} dB)`);
  } else {
    $("scan-sel").textContent = "Click a signal to select it. Wheel zooms, drag pans; zoomed in, \"Scan this range\" rescans just that part with finer bins.";
  }
  scheduleDraw();
}
async function scanControl(body) {
  setSelection(null);
  $("scan-sel").textContent = "Restarting the sweep…";
  try {
    setStatus(await api("/api/session/control", { method: "POST", body }));
    S.zoom = null; showZoom(); setSelection(null);
  } catch (e) { $("scan-sel").textContent = e.message; }
}
$("btn-zoom").onclick = () => {
  const [lo, hi] = viewSpan();                        // rescan what is on screen
  // A narrower range can afford finer bins: aim for 1000-4000 bins.
  const bins = S.binWidths.filter((w) => (hi - lo) / w <= 4000);
  const bin = bins.find((w) => (hi - lo) / w >= 1000) ?? bins[bins.length - 1] ?? S.binWidths[0];
  scanControl({ f_lo_hz: Math.floor(lo / 1e5) * 1e5, f_hi_hz: Math.ceil(hi / 1e5) * 1e5, bin_hz: bin });
};
$("btn-go-live").onclick = async () => {
  const st = S.status;
  const back = { radio: st.radio, f_lo_hz: st.f_lo_hz, f_hi_hz: st.f_hi_hz, bin_hz: st.bin_hz, amp: st.gains.amp,
                 lna_db: st.gains.lna_db, vga_db: st.gains.vga_db, antenna_id: st.antenna_id, preset_id: st.preset_id };
  const carry = { hz: S.sel.hz, box: boxAt(S.sel.hz), view: { zoom: S.zoom, sel: S.sel, hold: $("sel-hold").value } };
  const ant = S.goLiveAntenna || st.antenna_id;
  try {
    await openLive({ radio: st.radio, center_hz: Math.round(S.sel.hz / 1e3) * 1e3,
                     sample_rate_hz: parseFloat($("scan-live-rate").value), amp: st.gains.amp,
                     lna_db: st.gains.lna_db, vga_db: st.gains.vga_db, antenna_id: ant });
    S.lastScan = back; S.lastScanView = carry.view; S.goLiveAntenna = null;
    $("btn-live-back").classList.remove("hidden");
    // the Inspector starts on the signal you picked in the scan
    if (carry.box) setInspTarget(carry.box.hz, carry.box.bw, false); else setInspTarget(Math.round(carry.hz / 100) * 100, null, false);
  } catch (e) { $("scan-sel").textContent = e.message; }
};
$("btn-live-back").onclick = async () => {
  const view = S.lastScanView;
  try {
    await openScan(S.lastScan);
    if (view) {            // back where you were: zoom, selection, peak hold
      S.zoom = view.zoom; $("sel-hold").value = view.hold; $("sel-hold").dispatchEvent(new Event("change"));
      if (view.sel) setSelection(view.sel);
      showZoom(); scheduleDraw();
    }
  } catch (e) { alert(e.message); }
};
$("scan-preset").onchange = (e) => {
  const b = S.presets.find((x) => x.id === e.target.value);
  if (b) scanControl({ f_lo_hz: b.scan_lo_hz, f_hi_hz: b.scan_hi_hz, bin_hz: b.bin_hz, preset_id: b.id,
                       lna_db: b.lna_db, vga_db: b.vga_db, antenna_id: b.antenna_id });
};
$("scan-lo").onchange = $("scan-hi").onchange = () => {
  const lo = parseFloat($("scan-lo").value) * 1e6, hi = parseFloat($("scan-hi").value) * 1e6;
  if (lo < hi) scanControl({ f_lo_hz: lo, f_hi_hz: hi });
};
$("scan-bin").onchange = (e) => scanControl({ bin_hz: parseFloat(e.target.value) });
$("scan-amp").onchange = (e) => scanControl({ amp: e.target.checked });
$("scan-lna").onchange = (e) => scanControl({ lna_db: parseInt(e.target.value) });
$("scan-vga").onchange = (e) => scanControl({ vga_db: parseInt(e.target.value) });
$("scan-ant").onchange = (e) => control({ antenna_id: e.target.value });
$("sel-hold").onchange = () => { S.hold = null; $("ro-peak").textContent = "–"; $("ro-peak-wrap").classList.toggle("hidden", holdMode() === "off"); scheduleDraw(); };
$("btn-hold-clear").onclick = () => { S.hold = null; scheduleDraw(); };
$("sel-smooth").onchange = () => { S.smooth = null; scheduleDraw(); };
$("chk-bands").onchange = $("chk-spurs").onchange = scheduleDraw;

// ---------- views ----------
function showView(name) {
  $("home").classList.toggle("hidden", name !== "home");
  $("analysis").classList.toggle("hidden", name !== "analysis");
  document.body.classList.toggle("in-analysis", name === "analysis");
  if (name === "analysis") { S.auto.init = false; S.zoom = null; S.smooth = null; S.det = null; S.selTrack = null; S.inspection = null; showTab("signals"); $("dock").classList.add("collapsed"); $("insp-f").value = ""; resetWaterfall(); showZoom(); showCandidates(true); scheduleDraw(); }
}
async function openLive(body) {
  setStatus(await api("/api/session/live", { method: "POST", body }));
  S.frame = null; S.overview = null; S.pending = null; S.hold = null; S.lastScan = null;
  showView("analysis");
}
async function openScan(body) {
  setStatus(await api("/api/session/scan", { method: "POST", body }));
  S.frame = null; S.overview = null; S.pending = null; S.hold = null; S.lastScan = null;
  showView("analysis");
  setSelection(null);
}
async function loadOptions() {
  const o = await api("/api/radio/options");
  const opts = (vals, fmt, sel) => vals.map((v) => `<option value="${v}"${v === sel ? " selected" : ""}>${fmt(v)}</option>`).join("");
  for (const el of document.querySelectorAll(".sel-rate")) el.innerHTML = opts(o.sample_rates, fmtRate, 2e6);
  for (const el of document.querySelectorAll(".sel-lna")) el.innerHTML = opts(o.lna_steps, String, 16);
  for (const el of document.querySelectorAll(".sel-vga")) el.innerHTML = opts(o.vga_steps, String, 20);
  for (const el of document.querySelectorAll(".sel-bin")) el.innerHTML = opts(o.bin_widths, (w) => fmtHz(w, 0), 25e3);
  $("scan-live-rate").value = "10000000";
  S.binWidths = o.bin_widths;
  S.presets = await api("/api/presets");
  const prof = await api("/api/receiver/profile");
  S.carriers = prof.available ? prof.internal_carriers : [];
  const popts = S.presets.map((b) => `<option value="${esc(b.id)}">${esc(b.name)}${b.verified ? "" : " (to verify)"}</option>`).join("");
  for (const el of document.querySelectorAll(".sel-preset")) el.innerHTML = '<option value="">custom range</option>' + popts;
}
// Scan form on the home page: a preset fills in the range, bin, gains and antenna.
function applyPresetToForm(id) {
  const f = $("scan-form"), b = S.presets.find((x) => x.id === id);
  $("scan-preset-note").innerHTML = presetNote(b);
  if (!b) return;
  f.f_lo_mhz.value = b.scan_lo_hz / 1e6; f.f_hi_mhz.value = b.scan_hi_hz / 1e6;
  f.bin_hz.value = String(b.bin_hz); f.lna_db.value = String(b.lna_db); f.vga_db.value = String(b.vga_db);
  f.amp.value = "0"; f.antenna_id.value = b.antenna_id;
}
$("scan-form").preset.onchange = (e) => applyPresetToForm(e.target.value);
for (const k of ["f_lo_mhz", "f_hi_mhz"]) $("scan-form")[k].addEventListener("input", () => { $("scan-form").preset.value = ""; applyPresetToForm(""); });
$("scan-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  $("scan-msg").textContent = "Starting hackrf_sweep…";
  try {
    await openScan({
      radio: f.get("radio"), f_lo_hz: parseFloat(f.get("f_lo_mhz")) * 1e6, f_hi_hz: parseFloat(f.get("f_hi_mhz")) * 1e6,
      bin_hz: parseFloat(f.get("bin_hz")), amp: f.get("amp") === "1",
      lna_db: parseInt(f.get("lna_db")), vga_db: parseInt(f.get("vga_db")),
      antenna_id: f.get("antenna_id") || null, preset_id: f.get("preset") || null,
    });
    $("scan-msg").textContent = "";
  } catch (err) { $("scan-msg").textContent = err.message; }
};
async function checkDevice() {
  const d = await api("/api/devices");
  const el = $("dev-status");
  if (d.in_use) el.textContent = `${d.radio} is in use by the current session.`;
  else if (d.hackrf.length) el.innerHTML = `<span class="ok">HackRF found</span> (serial ${esc(d.hackrf[0].serial || "?")}).`;
  else el.innerHTML = `<span class="warn">No HackRF found.</span> Plug it in and reload, or use the simulated radio.`;
  if (!d.hackrf.length && !d.in_use) for (const f of ["live-form", "scan-form"]) $(f).radio.value = "sim";
}
async function adviseAntenna() {
  const mhz = parseFloat(document.querySelector("#live-form [name=center_mhz]").value);
  if (isNaN(mhz)) return;
  const fits = await api(`/api/antennas?freq_hz=${mhz * 1e6}`);
  const sel = $("live-antenna"), ok = fits.some((a) => a.id === sel.value);
  $("ant-advice").innerHTML = ok ? "" : fits.length
    ? `<span class="alert-chip">${sel.value ? `Selected antenna is not rated for ${mhz} MHz` : "No antenna selected"}</span> <button type="button" class="mini-btn" id="ant-use">Use ${esc(fits[0].name)}</button>`
    : `<span class="alert-chip">None of your antennas is rated for ${mhz} MHz (you can still go live)</span>`;
  if ($("ant-use")) $("ant-use").onclick = () => { sel.value = fits[0].id; adviseAntenna(); };
}
document.querySelector("#live-form [name=center_mhz]").addEventListener("change", adviseAntenna);
$("live-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  $("live-msg").textContent = "Opening the radio…";
  try {
    await openLive({
      radio: f.get("radio"), center_hz: parseFloat(f.get("center_mhz")) * 1e6,
      sample_rate_hz: parseFloat(f.get("sample_rate_hz")), amp: f.get("amp") === "1",
      lna_db: parseInt(f.get("lna_db")), vga_db: parseInt(f.get("vga_db")),
      antenna_id: f.get("antenna_id") || null,
    });
    $("live-msg").textContent = "";
  } catch (err) { $("live-msg").textContent = err.message; }
};
// ---------- candidate table ----------
// Confirmed tracks from the server; refreshed at most 4 times a second so it stays readable.
let candDrawn = 0;
const fmtTime = (t) => new Date(t * 1000).toLocaleTimeString([], { hour12: false });
const fmtDate = (iso) => new Date(iso).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
const fmtSeen = (s) => !s ? "" : !s.first_seen ? '<span class="hist-new">new</span>'
  : `since ${new Date(s.first_seen).toLocaleDateString([], { day: "numeric", month: "short" })} · ${s.sessions} session${s.sessions === 1 ? "" : "s"}`;
function showCandidates(force = false) {
  const now = performance.now();
  if (!force && now - candDrawn < 250) return;
  candDrawn = now;
  const tr = S.det?.tracks || [], on = S.det?.on;
  $("cand-empty").classList.toggle("hidden", tr.length > 0);
  $("cand-empty").textContent = on ? "No signals yet." : "Detection is off.";
  $("tab-sig-n").textContent = on && tr.length ? tr.length : "";
  showSigMini();
  updateRxStatus();
  $("cand-info").textContent = on ? `${tr.length} now · ${S.det.closed} finished this session · detector ${S.det.cost_ms} ms/frame` : "";
  $("cand-table").querySelector("tbody").innerHTML = tr.map((t) => `
    <tr data-track="${t.id}" class="${t.present ? "" : "gone"}${t.spur ? " spur" : ""}${t.id === S.selTrack ? " sel" : ""}">
      <td><span class="dot"></span>${t.id}</td><td>${fmtHz(t.f_center_hz, 4)}</td><td>${fmtHz(t.bandwidth_hz, 1)}</td>
      <td>${t.present ? t.snr_db.toFixed(1) : "–"} / ${t.max_snr_db.toFixed(1)} dB</td><td>${(100 * t.duty).toFixed(0)} %</td>
      <td>${fmtTime(t.first_seen)}</td><td>${t.present ? "now" : fmtTime(t.last_seen)}</td>
      <td>${fmtSeen(t.seen)}</td>
      <td class="muted">${t.spur ? "HackRF spur" : ""}</td>
      <td>${S.status?.mode === "scan" ? "" : `<button class="small-btn" data-inspect="${t.id}">Inspect</button>`}</td></tr>`).join("");
}
// Click a row: select the signal and zoom the view onto it (step 3 opens the Signal Inspector here).
$("cand-table").onclick = (e) => {
  const ins = e.target.dataset?.inspect;
  if (ins) { S.selTrack = parseInt(ins); runInspect({ track: parseInt(ins) }); showCandidates(true); return; }
  const row = e.target.closest("tr[data-track]");
  if (!row || !S.frame) return;
  const t = (S.det?.tracks || []).find((x) => x.id === parseInt(row.dataset.track));
  if (!t) return;
  S.selTrack = t.id;
  openSelPane();
  const [bLo, bHi] = baseSpan();
  const w = Math.min(bHi - bLo, Math.max(8 * t.bandwidth_hz, 64 * S.frame.df));
  S.zoom = w >= (bHi - bLo) * 0.999 ? null : { c: t.f_center_hz, w };
  if (S.status?.mode === "scan") setSelection({ hz: t.f_center_hz });
  showZoom(); showCandidates(true); scheduleDraw();
};

// ---------- Signal Inspector ----------
// Small canvas plots: lines (x, several y series), an image, a scatter.
function smallPlot(cv, xs, series, opt = {}) {
  fitCanvas(cv);
  const ctx = cv.getContext("2d"), r = window.devicePixelRatio || 1;
  const b = { x: 46 * r, y: 6 * r, w: cv.width - 52 * r, h: cv.height - 26 * r };
  ctx.clearRect(0, 0, cv.width, cv.height);
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (const v of s.y) if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (const h of opt.hlines || []) { lo = Math.min(lo, h); hi = Math.max(hi, h); }
  if (!(hi > lo)) { hi = lo + 1; lo -= 1; }
  const pad = (hi - lo) * 0.05; lo -= pad; hi += pad;
  const x0 = opt.xr ? opt.xr[0] : xs[0], xe = opt.xr ? opt.xr[1] : xs[xs.length - 1], x1 = xe === x0 ? x0 + 1 : xe;
  const X = (x) => b.x + b.w * (x - x0) / (x1 - x0), Y = (v) => b.y + b.h * (1 - (v - lo) / (hi - lo));
  ctx.strokeStyle = "#262c35"; ctx.fillStyle = "#8b94a1"; ctx.font = `${10 * r}px system-ui`; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4, y = Y(v);
    ctx.beginPath(); ctx.moveTo(b.x, y); ctx.lineTo(b.x + b.w, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(opt.yfmt ? opt.yfmt(v) : v.toFixed(1), b.x - 4 * r, y + 3 * r);
  }
  for (let i = 0; i <= 4; i++) {
    const v = x0 + (x1 - x0) * i / 4;
    ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
    ctx.fillText(opt.xfmt ? opt.xfmt(v) : v.toFixed(2), X(v), b.y + b.h + 13 * r);
  }
  if (opt.shade) { ctx.fillStyle = "rgba(255,170,60,0.15)"; ctx.fillRect(X(opt.shade[0]), b.y, X(opt.shade[1]) - X(opt.shade[0]), b.h); }
  for (const h of opt.hlines || []) {
    ctx.strokeStyle = "#ffc44d"; ctx.setLineDash([4 * r, 3 * r]);
    ctx.beginPath(); ctx.moveTo(b.x, Y(h)); ctx.lineTo(b.x + b.w, Y(h)); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.save(); ctx.beginPath(); ctx.rect(b.x, b.y, b.w, b.h); ctx.clip();
  for (const s of series) {
    ctx.strokeStyle = s.color || "#7fe0a0"; ctx.lineWidth = 1 * r; ctx.beginPath();
    s.y.forEach((v, i) => (i ? ctx.lineTo(X(xs[i]), Y(v)) : ctx.moveTo(X(xs[i]), Y(v))));
    ctx.stroke();
  }
  ctx.restore();
  if (opt.label) { ctx.fillStyle = "#8b94a1"; ctx.textAlign = "right"; ctx.fillText(opt.label, b.x + b.w, b.y + 10 * r); }
}
function smallImage(cv, rows, opt = {}) {
  fitCanvas(cv);
  const ctx = cv.getContext("2d"), r = window.devicePixelRatio || 1;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!rows.length) return;
  const h = rows.length, w = rows[0].length, img = document.createElement("canvas");
  img.width = w; img.height = h;
  const c = img.getContext("2d"), d = c.createImageData(w, h);
  const all = rows.flat().filter(isFinite).sort((a, b) => a - b);
  const lo = all[Math.floor(all.length * 0.2)], hi = all[all.length - 1];
  rows.forEach((row, y) => row.forEach((v, x) => {
    const k = Math.max(0, Math.min(255, Math.round(255 * (v - lo) / (hi - lo)))), o = 4 * (y * w + x);
    d.data[o] = LUT[3 * k]; d.data[o + 1] = LUT[3 * k + 1]; d.data[o + 2] = LUT[3 * k + 2]; d.data[o + 3] = 255;
  }));
  c.putImageData(d, 0, 0);
  const b = { x: 46 * r, y: 6 * r, w: cv.width - 52 * r, h: cv.height - 26 * r };
  ctx.imageSmoothingEnabled = false; ctx.drawImage(img, b.x, b.y, b.w, b.h);
  ctx.fillStyle = "#8b94a1"; ctx.font = `${10 * r}px system-ui`;
  ctx.textAlign = "left"; ctx.fillText(fmtHz(opt.flo, 4), b.x, b.y + b.h + 13 * r);
  ctx.textAlign = "right"; ctx.fillText(fmtHz(opt.fhi, 4), b.x + b.w, b.y + b.h + 13 * r);
  ctx.save(); ctx.translate(12 * r, b.y + b.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center";
  ctx.fillText(`time ↓ ${opt.t.toFixed(2)} s`, 0, 0); ctx.restore();
}
function smallScatter(cv, xs, ys, note) {
  fitCanvas(cv);
  const ctx = cv.getContext("2d"), r = window.devicePixelRatio || 1;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#8b94a1"; ctx.font = `${11 * r}px system-ui`;
  if (!xs) {
    ctx.textAlign = "center";
    const lines = [];
    let cur = "";
    for (const w of note.split(" ")) { if ((cur + " " + w).length > 52) { lines.push(cur); cur = w; } else cur = cur ? cur + " " + w : w; }
    lines.push(cur);
    lines.forEach((l, i) => ctx.fillText(l, cv.width / 2, cv.height / 2 + (i - lines.length / 2 + 0.5) * 15 * r));
    return;
  }
  const s = Math.min(cv.width, cv.height) / 2 - 8 * r, cx = cv.width / 2, cy = cv.height / 2, k = s / 1.6;
  ctx.strokeStyle = "#262c35"; ctx.beginPath(); ctx.moveTo(cx - s, cy); ctx.lineTo(cx + s, cy); ctx.moveTo(cx, cy - s); ctx.lineTo(cx, cy + s); ctx.stroke();
  ctx.fillStyle = "rgba(127,224,160,0.6)";
  for (let i = 0; i < xs.length; i++) ctx.fillRect(cx + xs[i] * k - r, cy - ys[i] * k - r, 2 * r, 2 * r);
}
const fmtMs = (v) => v >= 1000 ? (v / 1000).toFixed(2) + " s" : v.toFixed(v < 10 ? 2 : 1) + " ms";
function showInspection(r) {
  S.inspection = r;
  openInspModal();
  showSaveState(r);
  loadSessionList();
  const b = r.bursts, found = r.signal_found;
  setInspTarget(r.requested_hz, r.requested_bw_hz, false);
  $("insp-title").textContent = `Signal Inspector · ${r.track_id ? "#" + r.track_id + " · " : ""}${fmtHz(found ? r.f_center_hz : r.requested_hz, 4)}`;
  const t = r.trigger;
  const trig = !t ? "" : ` Triggered capture: peak ${t.peak_db} dB over the noise (threshold ${t.threshold_db} dB), ` +
    `${fmtMs(t.pre_ms)} kept from before the trigger` + (t.at_s != null ? `, trigger at ${t.at_s.toFixed(3)} s in the recording` : `, after waiting ${t.waited_s} s`) +
    (t.ignored ? `; ${t.ignored} single-window spike${t.ignored === 1 ? "" : "s"} ignored` : "") + ".";
  $("insp-msg").innerHTML = (found ? "" : '<span class="nosignal">No reliable signal. </span>') +
    esc(`${r.mode === "live" ? "Captured live" : "From the recording"} at ${new Date(r.time).toLocaleTimeString([], { hour12: false })}: ` +
      `${r.duration_s} s, channel ${fmtHz(r.fs_channel_hz, 1)} wide, looking at ${fmtHz(r.requested_bw_hz, 1)} around ${fmtHz(r.requested_hz, 5)}.` + trig);
  // Measurements: what was measured directly (no interpretation)
  const m = [];
  if (!found) {
    m.push(["Noise density", `${r.noise_dbfs_hz.toFixed(1)} dBFS/Hz`, "Noise around the requested frequency, per Hz."]);
    if (r.snr_db != null) m.push(["Strongest part over noise", `${r.snr_db.toFixed(1)} dB`, `Below ${6} dB (and no clear bursts) nothing is measured.`]);
  } else {
    m.push(["Centre frequency", fmtHz(r.f_center_hz, 5), "Power-weighted centre of the signal's spectrum."],
      ["Offset", `${r.offset_hz >= 0 ? "+" : ""}${fmtHz(r.offset_hz, 2)}`, "Centre minus the requested frequency."],
      ["Occupied bandwidth (99 %)", ({ "lower bound": "≥ ", approximate: "≈ " }[r.bw_confidence] || "") + fmtHz(r.obw_hz, 1),
        "Width holding 99 % of the signal's power (ITU definition). ≥ = only part of the signal was seen (lower bound); ≈ = weak signal, approximate."],
      ["−26 dB bandwidth", r.bw26_reliable === false ? "not measurable" : fmtHz(r.bw26_hz, 1), "Width where the spectrum is within 26 dB of its peak (emission bandwidth). Not measurable when the peak is less than about 29 dB over the noise, or only part of the signal was seen."],
      ["Power", `${r.power_dbfs.toFixed(1)} dBFS`, "Signal power in the channel, noise removed, averaged over the whole capture (gaps included). dBm needs calibration."],
      ["SNR", `${r.snr_db.toFixed(1)} dB` + (r.on_share != null && r.on_share < 0.9 ? ` while on (${(100 * r.on_share).toPrecision(2)} % of the time)` : ""), "Signal power over the noise in its occupied bandwidth, while the signal is on."],
      ["Noise density", `${r.noise_dbfs_hz.toFixed(1)} dBFS/Hz`, "Noise around the signal, per Hz."],
      ["Activity", b.continuous ? "continuous" : b.unit === "packet"
        ? `${b.count} packet${b.count === 1 ? "" : "s"}, ${(100 * b.duty).toFixed(0)} % airtime`
        : `${b.count} pulse${b.count === 1 ? "" : "s"}, ${(100 * b.duty).toFixed(0)} % on`,
        "Continuous, or bursts found on the envelope of the signal's own band. Noise-like (OFDM) signals are measured per packet: the envelope is smoothed over ~4 µs so fades inside a packet don't split it."]);
    if (!b.continuous && b.unit === "packet") {
      if (b.length_ms.median != null) m.push(["Packet length", `${fmtMs(b.length_ms.median)} (${fmtMs(b.length_ms.min)} – ${fmtMs(b.length_ms.max)})`, "Median (min – max) of complete packets."]);
      if (b.gap_ms.median != null) m.push(["Gap", `${fmtMs(b.gap_ms.median)} (${fmtMs(b.gap_ms.min)} – ${fmtMs(b.gap_ms.max)})`, "Median (min – max) of the silences between packets."]);
      m.push(["Packets per second", (b.count / r.duration_s).toFixed(0), "Packets in the capture divided by its length."]);
      if (b.on_power_dbfs != null) m.push(["Power while on", `${b.on_power_dbfs.toFixed(1)} dBFS`, "Power during the packets only."]);
    }
    if (r.noise_like) {
      m.push(["Spectral flatness", r.spectral_flatness.toFixed(2), "Inside the occupied bandwidth: 1 = perfectly flat (noise, OFDM), lower = peaked (FM, narrow carriers)."]);
      m.push(["Envelope spread", r.envelope_spread.toFixed(2), "Std/mean of |x| while on: about 0.52 for noise-like signals (many subcarriers), near 0 for constant-envelope FM/FSK."]);
    }
    if (!b.continuous && b.unit !== "packet") {
      if (b.length_ms.median != null) m.push(["Pulse length", `${fmtMs(b.length_ms.median)} (${fmtMs(b.length_ms.min)} – ${fmtMs(b.length_ms.max)})`, "Median (min – max) of complete pulses. Two clear widths suggest PWM bits."]);
      if (b.gap_ms.median != null) m.push(["Gap", `${fmtMs(b.gap_ms.median)} (${fmtMs(b.gap_ms.min)} – ${fmtMs(b.gap_ms.max)})`, "Median (min – max) of the silences between pulses (the max is usually the gap between frames)."]);
      if (b.period_ms != null) m.push(["Pulse period", fmtMs(b.period_ms), "Median time from one pulse's start to the next (≈ one bit for PWM/Manchester)."]);
      if (b.on_power_dbfs != null) m.push(["Power while on", `${b.on_power_dbfs.toFixed(1)} dBFS`, "Power during the pulses only."]);
      if (b.packets > 0) {
        m.push(["Frames", `${b.frames_complete} complete` + (b.frames_partial ? ` + ${b.frames_partial} cut by the capture` : "") +
          (b.stray_pulses ? ` · ${b.stray_pulses} stray pulse${b.stray_pulses === 1 ? "" : "s"}` : ""),
          "Groups of pulses separated by silences much longer than the gaps inside them (a key fob repeats its code frame while the button is held). Frames that touch the capture's start or end may be cut and are not measured; isolated pulses between frames are noise spikes."]);
        if (b.packet_ms.median != null) m.push(["Frame length", `${fmtMs(b.packet_ms.median)}` + (b.packet_ms.max - b.packet_ms.min > 1 ? ` (${fmtMs(b.packet_ms.min)} – ${fmtMs(b.packet_ms.max)})` : ""), "Complete frames only: first pulse start to last pulse end."]);
        if (b.packet_period_ms != null) m.push(["Frame period", fmtMs(b.packet_period_ms), "Start to start of frames whose start was captured."]);
        if (b.pulses_per_frame != null) m.push(["Pulses per frame", `${b.pulses_per_frame}`, "Median over complete frames."]);
      }
    }
    m.push(["Carrier", `${(100 * r.carrier_fraction).toFixed(0)} % of the power`, "Share of the signal's power in its strongest single line. AM, OOK/ASK and narrow FM have a carrier; PSK/QAM and wide FM have little or none."]);
    if (r.am_depth != null) m.push(["AM depth", `${(100 * r.am_depth).toFixed(0)} %` + (r.am_audio_hz ? ` at ${fmtHz(r.am_audio_hz, 0)}` : ""),
      "How far the envelope swings around the carrier (sine-equivalent peak, noise removed), and the audio tone if one dominates."]);
    if (r.fsk_levels_hz.length > 1) m.push(["Frequency levels", r.fsk_levels_hz.map((v) => `${v >= 0 ? "+" : ""}${fmtHz(v, 1)}`).join(", "), "Clusters of the instantaneous frequency while on."]);
  }
  $("insp-metrics").innerHTML = m.map(([k, v, tip]) => `<div data-tip="${esc(tip)}"><span>${k}</span><b>${esc(v)}</b></div>`).join("");
  // Hints: interpretations that can be wrong, each with what it rests on
  $("insp-hints").innerHTML = !found ? (r.width_warning ? `<div class="alert-chip wrap">${esc(r.width_warning)}</div>` : "") : (r.width_warning || r.span_warning) ? [r.span_warning, r.width_warning].filter(Boolean).map((w) => `<div class="alert-chip wrap">${esc(w)}</div>`).join("") : r.hints.length
    ? r.hints.map((h) => `<span class="hint" data-tip="A rule-based hint, not a measurement. The Modulation estimate above is what the classifier says."><span class="tag">hint</span><b>${esc(h.name)}: ${esc(h.value)}</b><span class="basis">${esc(h.basis)}</span></span>`).join("")
    : '<span class="muted">No modulation hint (no symbol-rate line, no clear keying pattern).</span>';
  $("insp-notes").textContent = r.notes.join(" ");
  $("insp-listen").classList.toggle("hidden", !found || !listenModeOf(r));
  showModulation(r);
  showHistory(r);
  S.tz = { key: r.series_key, full: r.views.time.full_ms, t0: 0, t1: r.views.time.full_ms, req: 0 };
  S.lastTime = r.views.time;
  drawInspPlots();
}
// Modulation estimate: shows the backend's result as is (tayf.ml.classify; the frontend never decides).
const MOD_STATUS = {
  identified: ["ML estimate", "Frozen XGBoost model, soft vote over burst-aligned 4096-sample windows of the signal's channel."],
  verified: ["verified", "Proved by an independent check - a physical fingerprint of the signal (OFDM cyclic prefix, 802.11b Barker code, BLE packets with a valid CRC) - not by the ML model."],
  family: ["family", "No single class, but its modulation family: the family's classes together pass the 0.6 score / 60 % agreement rule and the signal is like their trained examples."],
  unknown: ["Unknown", "No class is claimed: the model is not sure enough (score < 0.6, windows disagree, < 3 valid windows), or the signal is unlike the trained examples of the class it named (distance check)."],
  rule: ["rule", "Not the ML model: the Inspector's noise-like check (flat spectrum, noise-like envelope). It cannot tell OFDM from DSSS, so neither is claimed."],
  no_signal: ["no signal", "No usable signal to classify."],
  refused: ["refused", "Not classified on purpose: for this input the model's answer would not mean anything (outside what it was trained for, or the LO's DC spike inside the channel)."],
  unavailable: ["unavailable", "The classifier could not run."],
  error: ["failed", "The classifier failed; the measurements are unaffected."],
  off: ["off", "The modulation estimate is switched off."],
};
function showModulation(r) {
  const el = $("insp-mod"), m = r.modulation;
  if (!m) { el.className = "insp-mod off"; el.innerHTML = '<span class="muted">No modulation estimate for this inspection.</span>'; return; }
  const st = m.status || "unknown", [tag, tagTip] = MOD_STATUS[st] || [st, ""];
  const pct = (v) => v == null ? "–" : `${Math.floor(100 * v)} %`;
  const score = (v) => v == null ? "–" : (Math.floor(100 * v) / 100).toFixed(2);   // floor: 0.597 never reads as 0.60
  const title = {
    verified: m.decision, identified: m.decision, family: m.decision, rule: m.decision, unknown: "Unknown",
    no_signal: r.signal_found ? "No usable signal in the analysis windows" : "No usable signal",
    refused: "Not classified", unavailable: "Classifier unavailable", error: "Classification failed", off: "Estimate off",
  }[st] || m.decision || "–";
  let h = `<div class="mod-head"><span class="mod-class">${esc(title)}</span><span class="mod-tag" data-tip="${esc(tagTip)}">${esc(tag)}</span></div>`;
  if (m.n_windows > 0 && m.model_top) {
    h += `<div class="mod-nums">
      <div data-tip="Mean probability the model gives its top class over the valid windows. The model's own estimate, not a verified accuracy; Unknown below 0.6."><span>Model score (est.)</span><b>${score(m.confidence)}</b></div>
      <div data-tip="Share of the valid windows whose own top class is the vote's class (Unknown below 60 %)."><span>Window agreement</span><b>${pct(m.agreement)}</b></div>
      <div data-tip="Valid windows (the signal stands >= 6 dB over the noise in them) of the 4096-sample windows analysed; at least 3 are needed."><span>Valid windows</span><b>${m.n_valid} of ${m.n_windows}</b></div>
    </div>`;
    if (st === "unknown") h += `<div class="mod-why">Model's best guess, not claimed: ${esc(m.model_top)} ${score(m.confidence)}</div>`;
    if (st === "family" || (st === "unknown" && m.family_conf != null && m.mod_family && m.mod_family !== m.model_top))
      h += `<div class="mod-why">${esc(m.mod_family)} family together: score ${score(m.family_conf)}, ${pct(m.family_agreement)} of windows</div>`;
    const o = m.ood;
    if (o && o.checked) h += `<div class="mod-why${o.ok ? "" : " warn"}" data-tip="Relative distance: how far the signal's windows are from the trained ${esc(o.class)} examples, divided by their distance to the closest other class (median over windows; below 1 = nearer ${esc(o.class)}). Above the limit the class is not claimed: the signal is probably something the model never saw.">Like trained ${esc(o.class)} examples: ${o.ok ? "yes" : "no"} (relative distance ${o.distance.toFixed(2)}, limit ${o.threshold.toFixed(2)})</div>`;
    else if (o && o.note) h += `<div class="mod-why muted">${esc(o.note)}</div>`;
  }
  if ((st === "identified" || st === "family") && (r.width_warning || r.span_warning))
    h += `<div class="mod-why warn">Only part of the signal was analysed (see the warning below): treat this estimate with caution.</div>`;
  if (st === "rule") h += `<div class="mod-why">Wideband and noise-like: OFDM or DSSS, not verified as either.</div>`;
  for (const f of m.families || []) h += `<div class="fam"><span class="mod-tag" data-tip="A guess from the modulation, band and width, not a decoded identity.">hypothesis</span><span>${esc(f)}</span></div>`;
  if (m.basis) h += `<div class="mod-why">${esc(m.basis)}</div>`;
  const CK = { pass: ["✓", "pass"], fail: ["✗", "fail"], measured: ["≈", "measured"], present: ["+", "also present"], inconclusive: ["?", "inconclusive"] };
  const shown = (m.checks || []).filter((c) => c.result !== "not_applicable");
  if (shown.length) h += `<div class="checks"><div class="muted small" data-tip="Physical fingerprints checked without the ML model. A pass proves the modulation and outranks the model; a fail changes nothing (a weak or short capture can miss a fingerprint).">Independent checks</div>` +
    shown.map((c) => `<div class="ck ${c.result}"><b>${CK[c.result]?.[0] || "·"}</b><span>${esc(c.check)}</span><span class="muted">${esc(c.evidence || c.result)}</span></div>`).join("") + "</div>";
  const votes = Object.entries(m.votes || {}), tech = [];
  if (m.model) tech.push(["Model", m.model]);
  if (m.runner_up) tech.push(["Runner-up", `${m.runner_up} ${score(m.runner_up_conf)}`]);
  if (m.window_mode) tech.push(["Windows", m.window_mode === "burst" ? "burst-aligned" : "even grid (continuous signal)"]);
  if (m.oversampling) tech.push(["Channel / signal width", `${m.oversampling}×`]);
  for (const c of (m.checks || []).filter((c) => c.result === "not_applicable")) tech.push([c.check, "not applicable: " + c.evidence]);
  if (m.lines_notched_hz?.length) tech.push(["Receiver lines removed", m.lines_notched_hz.map((f) => fmtHz(f, 4)).join(", ")]);
  const ms = m.ms || {};
  if (ms.all_ms != null) tech.push(["Time", `${(ms.all_ms / 1000).toFixed(2)} s (channel ${Math.round(ms.channel_ms)} ms, windows ${Math.round(ms.select_ms)} ms, features ${Math.round(ms.features_ms)} ms, model ${Math.round(ms.model_ms)} ms)`]);
  if (votes.length || tech.length) {
    h += `<details class="fold"><summary>Technical details</summary>`;
    if (votes.length) h += `<div class="muted small">Window votes (share of valid windows · mean probability)</div><div class="votes">` +
      votes.map(([c, v]) => `<div class="vote"><span>${esc(c)}</span><i style="width:${Math.max(2, 100 * v)}%"></i><span>${pct(v)} · ${score(m.mean_proba?.[c] ?? 0)}</span></div>`).join("") + "</div>";
    h += `<div class="tech">${tech.map(([k, v]) => `<span>${esc(k)}</span><b>${esc(v)}</b>`).join("")}</div></details>`;
  }
  el.className = `insp-mod ${st}`;
  el.innerHTML = h;
}
// The plots of the open inspection, at their current size (also after expanding one)
function drawInspPlots() {
  const r = S.inspection;
  if (!r) return;
  const v = r.views, found = r.signal_found, fc = found ? r.f_center_hz : r.requested_hz;
  smallPlot($("iv-spec"), v.spectrum.f_hz, [{ y: v.spectrum.db }], { hlines: [v.spectrum.noise_db], xfmt: (x) => ((x - fc) / 1e3).toFixed(0) + "k",
    shade: found ? [fc - r.obw_hz / 2, fc + r.obw_hz / 2] : [r.requested_hz - r.requested_bw_hz / 2, r.requested_hz + r.requested_bw_hz / 2], label: "dBFS/Hz vs offset" });
  smallImage($("iv-sgram"), v.spectrogram.db, { flo: v.spectrogram.f_lo_hz, fhi: v.spectrogram.f_hi_hz, t: v.spectrogram.t_s });
  smallScatter($("iv-const"), v.constellation?.i, v.constellation?.q, r.notes.find((n) => n.includes("constellation")) || "No constellation.");
  if (S.tz && (S.tz.t0 > 0 || S.tz.t1 < S.tz.full)) requestTime(S.tz.t0, S.tz.t1);   // keep a time zoom
  else drawTime(S.lastTime);
}

// ---------- time zoom (Envelope, I/Q, Instantaneous frequency share one time axis) ----------
// Raw I/Q scatter: equal axes, scaled to the data (99th percentile), dense clouds by low alpha
function rawScatter(cv, sc) {
  fitCanvas(cv);
  const ctx = cv.getContext("2d"), r = window.devicePixelRatio || 1;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!sc || !sc.i.length) return;
  const mags = sc.i.map((v, k) => Math.hypot(v, sc.q[k])).sort((a, b) => a - b);
  const lim = (mags[Math.floor(0.99 * (mags.length - 1))] || 1e-9) * 1.15;
  const s = Math.min(cv.width, cv.height) / 2 - 14 * r, cx = cv.width / 2, cy = cv.height / 2 - 4 * r, k = s / lim;
  if (s <= 0) return;                          // canvas not laid out (window closed while drawing)
  ctx.strokeStyle = "#262c35"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(cx - s, cy); ctx.lineTo(cx + s, cy); ctx.moveTo(cx, cy - s); ctx.lineTo(cx, cy + s); ctx.stroke();
  ctx.beginPath(); ctx.arc(cx, cy, s / 1.15, 0, 2 * Math.PI); ctx.stroke();
  const n = sc.i.length, a = Math.min(0.7, Math.max(0.08, 600 / n)), d = Math.max(1, 1.2 * r);
  ctx.fillStyle = `rgba(79,179,255,${a})`;
  for (let j = 0; j < n; j++) ctx.fillRect(cx + sc.i[j] * k - d / 2, cy - sc.q[j] * k - d / 2, d, d);
  ctx.fillStyle = "#8b94a1"; ctx.font = `${10 * r}px system-ui`; ctx.textAlign = "left";
  ctx.fillText("I →", cx + s - 18 * r, cy - 4 * r); ctx.fillText("Q ↑", cx + 4 * r, cy - s + 10 * r);
  ctx.textAlign = "right";
  ctx.fillText(`${n} samples${sc.every > 1 ? ` (every ${sc.every}th)` : ""} · ring = ${(lim / 1.15).toFixed(3)} FS`, cv.width - 4 * r, cv.height - 4 * r);
}
function drawTime(tv) {
  rawScatter($("iv-raw"), tv.scatter);
  S.tz.t0 = tv.t0_ms; S.tz.t1 = tv.t1_ms;
  const xr = [tv.t0_ms, tv.t1_ms], span = tv.t1_ms - tv.t0_ms;
  const tf = (x) => span < 0.05 ? (x * 1e3).toFixed(1) + " µs" : span < 5 ? x.toFixed(3) + " ms" : fmtMs(x);
  smallPlot($("iv-env"), tv.envelope.t_ms, [{ y: tv.envelope.db }], { hlines: [tv.envelope.on_db], xfmt: tf, label: "dBFS", xr });
  smallPlot($("iv-iq"), tv.iq.t_ms, [{ y: tv.iq.i }, { y: tv.iq.q, color: "#4fb3ff" }], { xfmt: tf, yfmt: (y) => y.toFixed(3), xr });
  smallPlot($("iv-if"), tv.inst_freq.t_ms, [{ y: tv.inst_freq.hz }], { xfmt: tf, yfmt: (y) => fmtHz(y, 0).replace(" ", ""), label: "Hz from centre", xr });
  const whole = span >= tv.full_ms * 0.999;
  $("tz-info").textContent = (whole ? `whole capture, ${fmtMs(tv.full_ms)}` : `${tf(tv.t0_ms)} – ${tf(tv.t1_ms)} of ${fmtMs(tv.full_ms)}`) +
    (tv.decimated ? " (min/max per pixel column: no pulse is skipped)" : ` (every sample, ${tv.sample_us} µs apart)`);
  $("tz-reset").disabled = whole;
}
let tzTimer = null;
function requestTime(t0, t1) {
  const tz = S.tz;
  if (!tz) return;
  const minSpan = 0.02;                                     // 20 µs (the server clamps to whole samples)
  let w = Math.max(t1 - t0, minSpan);
  w = Math.min(w, tz.full);
  t0 = Math.min(Math.max(0, t0), tz.full - w);
  tz.t0 = t0; tz.t1 = t0 + w;
  clearTimeout(tzTimer);
  tzTimer = setTimeout(async () => {
    const req = ++tz.req;
    try {
      const tv = await api(`/api/session/inspect/view?key=${tz.key}&t0_ms=${tz.t0}&t1_ms=${tz.t1}`);
      if (req === tz.req && S.tz === tz) drawTime(tv);
      if (req === tz.req && S.tz === tz) S.lastTime = tv;
    } catch (e) { $("tz-info").textContent = e.message; }
  }, 60);
}
function tAtMouse(cv, e) {
  const r = window.devicePixelRatio || 1, x = (e.clientX - cv.getBoundingClientRect().left) * r;
  const bx = 46 * r, bw = cv.width - 52 * r;
  return S.tz.t0 + (S.tz.t1 - S.tz.t0) * Math.min(1, Math.max(0, (x - bx) / bw));
}
for (const id of ["iv-env", "iv-iq", "iv-if"]) {
  const cv = $(id);
  cv.classList.add("tz");
  cv.addEventListener("wheel", (e) => {
    if (!S.tz) return;
    e.preventDefault();
    const t = tAtMouse(cv, e), k = Math.exp(e.deltaY * 0.0025);
    requestTime(t - (t - S.tz.t0) * k, t + (S.tz.t1 - t) * k);
  }, { passive: false });
  cv.addEventListener("mousedown", (e) => {
    if (!S.tz || e.button !== 0) return;
    const r = window.devicePixelRatio || 1;
    S.tzDrag = { x0: e.clientX, t0: S.tz.t0, t1: S.tz.t1, msPerPx: (S.tz.t1 - S.tz.t0) / ((cv.width - 52 * r) / r) };
    e.preventDefault();
  });
  cv.addEventListener("dblclick", () => S.tz && requestTime(0, S.tz.full));
}
window.addEventListener("mousemove", (e) => {
  const d = S.tzDrag;
  if (!d) return;
  const dt = -(e.clientX - d.x0) * d.msPerPx;
  requestTime(d.t0 + dt, d.t1 + dt);
});
window.addEventListener("mouseup", () => { S.tzDrag = null; });
$("tz-reset").onclick = () => S.tz && requestTime(0, S.tz.full);

// ---------- what to inspect: frequency + bandwidth (typed, picked on the spectrum, or from a Signals row) ----------
function setInspTarget(hz, bw, open = true) {
  if (hz == null) return;
  $("insp-f").value = (hz / 1e6).toFixed(6);
  if (S.previewing) { S.lockedVal = $("insp-f").value; }
  if (bw) {
    const opts = [...$("insp-bw").options].map((o) => parseFloat(o.value));
    $("insp-bw").value = String(opts.find((v) => v >= bw * 0.999) ?? opts[opts.length - 1]);
  }
  scheduleDraw();
}
function inspTarget() {
  const f = parseFloat(S.previewing ? S.lockedVal : $("insp-f").value);
  return isFinite(f) ? { f_hz: f * 1e6, bw_hz: parseFloat($("insp-bw").value) } : null;
}
// Start from the tuned frequency (or the view centre) if none is set
function openInspector() {
  if (!inspTarget() && S.frame) { const [a, b] = viewSpan(); setInspTarget(S.status?.mode === "live" ? S.status.tuned_hz : (a + b) / 2); }
}
$("insp-pick").onclick = () => { S.pickMode = !S.pickMode; $("insp-pick").classList.toggle("active", S.pickMode); };
$("insp-f").oninput = $("insp-bw").onchange = scheduleDraw;
$("insp-go").onclick = () => {
  const t = inspTarget();
  if (!t) { $("insp-msg").innerHTML = '<span class="warn">Enter a frequency (MHz), pick one on the spectrum, or use Inspect on a Signals row.</span>'; return; }
  S.selTrack = null;
  runInspect(t);
};
async function runInspect(body) {
  if (body.track) {
    const t = (S.det?.tracks || []).find((x) => x.id === body.track);
    if (t) setInspTarget(t.f_center_hz, Math.max(t.bandwidth_hz, t.max_bandwidth_hz));
  }
  S.inspectReq = body;
  openSelPane();                                       // the progress bar is in the Selected signal panel
  const secs = parseFloat($("insp-secs").value);
  startProgress(secs);
  try {
    const r = await api("/api/session/inspect", { method: "POST", body: { ...body, seconds: secs } });
    stopProgress();
    showInspection(r);
  }
  catch (e) {
    stopProgress(e.message);
    // Outside the span or at its edge: offer to tune there (live) and inspect once the radio has settled
    const f = body.f_hz ?? (S.det?.tracks || []).find((x) => x.id === body.track)?.f_center_hz;
    if (S.status?.mode === "live" && f && e.message.includes("tune to it first")) {
      $("insp-progress").querySelector(".ptext").insertAdjacentHTML("beforeend", ' <button id="insp-tune" class="mini-btn">Tune there and inspect</button>');
      $("insp-tune").onclick = async () => { tuneTo(f); await new Promise((r) => setTimeout(r, 600)); runInspect(body.track ? body : { ...body }); };
    }
  }
}
$("insp-close").onclick = () => closeInspModal();

// ---------- Arm capture: wait for a burst, capture it whole, inspect it ----------
let armTimer = null;
let armSeen = 0;                       // keep waiting: captures already listed
$("arm-go").onclick = async () => {
  const t = inspTarget();
  if (!t) { $("arm-status").innerHTML = '<span class="warn">Set a frequency first (type it, Pick, or Alt+click the spectrum).</span>'; return; }
  const num = (id) => parseFloat($(id).value);
  try {
    await api("/api/session/arm", { method: "POST", body: { ...t, threshold_db: num("arm-thr"), pre_ms: num("arm-pre"),
      post_ms: num("arm-post"), max_s: num("arm-max"), timeout_s: num("arm-timeout"), repeat: $("arm-repeat").checked } });
  } catch (e) { $("arm-status").innerHTML = `<span class="warn">${esc(e.message)}</span>`; return; }
  $("arm-go").classList.add("active"); $("arm-go").disabled = true; $("arm-cancel").classList.remove("hidden");
  $("arm-cancel").textContent = $("arm-repeat").checked ? "Stop waiting" : "Cancel waiting";
  armSeen = 0;
  pollArm();
};
$("arm-cancel").onclick = async () => { try { await api("/api/session/arm", { method: "DELETE" }); } catch (e) { /* session gone */ } };
async function pollArm() {
  clearTimeout(armTimer);
  let st;
  try { st = await api("/api/session/arm"); } catch (e) { st = { state: "error", error: e.message }; }
  S.armed = ["learning", "armed", "capturing", "measuring"].includes(st.state) ? st : null;
  showArm(st);
  scheduleDraw();
  if (st.repeat && (st.captures || []).length !== armSeen) {      // a new capture was measured: list it
    armSeen = st.captures.length;
    loadSessionList();
  }
  const working = S.armed || (st.repeat && st.measuring_n > 0);    // stopped, but the last ones are still measuring
  if (working) { armTimer = setTimeout(pollArm, 250); return; }
  $("arm-go").classList.remove("active"); $("arm-go").disabled = false; $("arm-cancel").classList.add("hidden");
  if (st.state === "done" && st.result && !st.repeat) showInspection(st.result);
}
function showArm(st) {
  const el = $("arm-status");
  const where = st.f_hz ? `${fmtHz(st.f_hz, 5)} ± ${fmtHz(st.bw_hz / 2, 1)}` : "";
  const lvl = st.level_db == null ? "" : (() => {
    const top = st.threshold_db + 20, w = (v) => Math.max(0, Math.min(100, 100 * v / top));
    return `<span class="lvl" data-tip="Level in the band over its noise (blue) and the trigger threshold (orange)."><i style="width:${w(st.level_db)}%"></i><s style="left:${w(st.threshold_db)}%"></s></span>` +
      `${st.level_db.toFixed(1)} dB (trigger at ${st.threshold_db} dB)`;
  })();
  const more = [st.ignored ? `${st.ignored} spike${st.ignored === 1 ? "" : "s"} ignored` : "",
    st.searched_s != null ? `${st.searched_s} s of the recording searched` : st.state === "learning" || st.state === "armed" ? `${st.elapsed_s} / ${st.timeout_s} s` : ""].filter(Boolean).join(" · ");
  const text = {
    learning: `Measuring the noise at ${where}…`,
    armed: st.busy ? `Armed at ${where}: a transmission is already on; waiting for it to pause, so the capture starts at the beginning of a burst.`
      : `Armed at ${where}: waiting for a burst.`,
    capturing: `Triggered: capturing until ${$("arm-post").value} ms of quiet (peak ${st.peak_db} dB)…`,
    measuring: "Captured: measuring…",
    done: "Captured and inspected (below).",
    timeout: st.error || `Nothing at ${where} within ${st.timeout_s} s.`,
    finished: "Searched to the end of the recording.",
    cancelled: st.repeat ? "Stopped." : "Cancelled.",
    error: st.error || "Error.",
    idle: "",
  }[st.state] ?? st.state;
  let rep = "";
  if (st.repeat) {
    const caps = st.captures || [], found = caps.filter((c) => c.signal_found).length;
    rep = `<div class="arm-count"><b>${st.captured} captured</b>${st.measuring_n ? ` · ${st.measuring_n} measuring` : ""}` +
      `${caps.length ? ` · ${found} with a signal` : ""}${st.skipped_s ? ` · ${st.skipped_s} s skipped (PC busy)` : ""}` +
      `<span class="muted"> · in "This session" below; save the ones you want</span></div>`;
  }
  el.innerHTML = `<b class="${["timeout", "error"].includes(st.state) ? "warn" : ""}">${esc(text)}</b> ${lvl} <span class="muted">${esc(st.repeat ? "" : more)}</span>${rep}`;
}

// History panel: earlier observations of the same signal (matched by frequency and width)
function showHistory(r) {
  const h = r.history, el = $("insp-history");
  if (!h) { el.innerHTML = r.signal_found === false ? '<div class="muted small">No signal was found, so there is nothing to compare or save.</div>' : ""; return; }
  const p = h.profile || { n_observations: 0 }, d = h.detector || { sessions: 0 };
  const label = { new: h.saved ? "New: never seen before" : "New: not in your observations", known: "Known signal", changed: "Changed since last time" }[h.status];
  const tip = { new: "No earlier observation matches this frequency and width. A signal profile was started.",
    known: "Matches an earlier observation and nothing important changed (bandwidth within ±25 %, same burst pattern).",
    changed: "Matches an earlier observation, but something differs (listed)." }[h.status];
  const facts = [
    h.first_seen ? `first seen ${fmtDate(h.first_seen)}` : "never seen before",
    `${p.n_observations} saved observation${p.n_observations === 1 ? "" : "s"}`,
    d.sessions ? `found by the detector in ${d.sessions} session${d.sessions === 1 ? "" : "s"} (last ${fmtDate(d.last_seen)})` : "not yet in any finished detector track",
  ];
  const act = (o) => o.continuous == null ? "" : o.continuous ? "continuous" : `bursts${o.period_ms ? ", every " + fmtMs(o.period_ms) : ""}`;
  const setup = (o) => { const s = o.settings || {}; return `${s.antenna_id || "?"} · LNA ${s.lna_gain_db ?? "?"} / VGA ${s.vga_gain_db ?? "?"}${s.amp_on ? " · amp" : ""}`; };
  const rows = [{ ...h.now, id: r.observation_id, status: h.status, isNow: true }, ...h.previous].map((o) => `
    <tr${o.isNow ? ' class="sel"' : ""}><td>${o.isNow ? "now" : "#" + o.id}</td><td>${fmtDate(o.time)}</td><td>${fmtHz(o.f_center_hz, 5)}</td>
      <td>${fmtHz(o.obw_hz, 1)}</td><td>${o.snr_db.toFixed(1)} dB</td><td>${o.power_dbfs.toFixed(1)} dBFS</td><td>${act(o)}</td>
      <td class="muted">${esc(setup(o))}</td></tr>`).join("");
  el.innerHTML = `<h3>History ${h.saved ? "" : '<span class="hist-preview">(preview: this inspection is not saved)</span>'} <span class="badge ${h.status}" data-tip="${esc(tip)}">${label}</span>
      <span class="muted small">${facts.join(" · ")}</span></h3>
    ${h.changes.length ? `<div class="warn small">${h.changes.map(esc).join("; ")}</div>` : ""}
    <table class="list"><thead><tr><th></th><th>Time</th><th>Centre</th><th data-tip="99 % occupied bandwidth.">OBW</th><th>SNR</th>
      <th data-tip="Only comparable between rows with the same antenna and gains (dBm needs calibration).">Power</th><th>Activity</th><th>Antenna · gains</th></tr></thead>
      <tbody>${rows}</tbody></table>
    <div class="muted small">${r.saved ? `Saved as observation #${r.observation_id} with its I/Q (${fmtHz(r.fs_channel_hz, 1)} channel): ${esc(r.iq_path)}` +
      (r.source ? `<br>Raw samples ${r.source.sample_start} to ${r.source.sample_end} of ${esc(r.source.segment_id)}` : "")
      : "Not saved: it stays in This session until the session ends. ☆ Save observation keeps it, with its I/Q, in your observations and this history."}</div>`;
}
// ---------- Receiver Check ----------
$("btn-check").onclick = async () => {
  const panel = $("check-panel");
  showTab("check");
  panel.innerHTML = "<h3>Receiver Check</h3><p class=\"muted\">Trying 8 gain settings (about 2 seconds)… the spectrum jumps while it runs.</p>";
  $("btn-check").disabled = true;
  try { showCheck(await api("/api/session/check", { method: "POST" })); }
  catch (e) { panel.innerHTML = `<h3>Receiver Check</h3><p class="warn">${esc(e.message)}</p>`; }
  finally { $("btn-check").disabled = false; }
};
function showCheck(r) {
  const s = r.suggestion, cur = S.status.gains;
  const same = s.lna_db === cur.lna_db && s.vga_db === cur.vga_db && s.amp === cur.amp;
  const prof = r.profile
    ? `Compared with the receiver profile measured with the ${esc(r.profile.condition)} (${esc((r.profile.created || "").slice(0, 10))}, fit at ${fmtHz(r.profile.fit_at_hz, 0)}).` +
      (r.profile.condition === "antenna removed" ? " Rerun notebook 02 with the 50 Ω load when it arrives." : "")
    : "No receiver profile yet: run notebook 02.";
  const spurs = r.known_carriers.length
    ? `HackRF spurs in this span (marked on the spectrum): ${r.known_carriers.map((c) => fmtHz(c.freq_hz, 3)).join(", ")}.`
    : "No known HackRF spurs in this span.";
  const ref = r.rows[0].ref_snr_db.length;
  const rows = r.rows.map((x) => {
    const best = x.lna_db === s.lna_db && x.vga_db === s.vga_db;
    return `<tr class="${best ? "best" : x.problems.length ? "bad" : ""}">
      <td>${x.lna_db}</td><td>${x.vga_db}</td><td>${x.level_dbfs.toFixed(1)}</td><td>${x.clip_pct.toFixed(2)}</td>
      <td>${x.floor_dbfs_hz.toFixed(1)}</td><td>${(x.floor_dbfs_hz - x.total_db).toFixed(1)}</td>
      <td>${x.outside_db == null ? "–" : x.outside_db.toFixed(1)}</td>
      ${ref ? `<td>${x.ref_snr_db.map((v) => v.toFixed(0)).join(" / ")}</td>` : ""}
      <td style="text-align:left">${best ? "suggested" : x.problems.join(", ")}</td></tr>`;
  }).join("");
  $("check-panel").innerHTML = `
    <button class="close small-btn" onclick="this.parentElement.classList.add('hidden')">Close</button>
    <h3>Receiver Check at ${fmtHz(r.tuned_hz, 3)} · ${fmtRate(r.sample_rate_hz)} · ${r.seconds} s</h3>
    <div class="suggest">Suggested: <b>LNA ${s.lna_db} dB, VGA ${s.vga_db} dB</b>, amp ${s.amp ? "on" : "off"}
      ${same ? '<span class="ok">(what you have now)</span>' : '<button id="btn-check-apply">Apply</button>'}
      <span class="muted small">Before the check: LNA ${r.before.lna_db}, VGA ${r.before.vga_db} (restored).</span></div>
    <ul>${r.why.map((w) => `<li>${esc(w)}</li>`).join("")}
      <li>${esc(r.floor)}</li><li>${spurs}</li><li class="muted">${prof}</li></ul>
    <details><summary>All settings tried</summary>
      <table><tr><th>LNA</th><th>VGA</th><th>ADC level dBFS</th><th>clip %</th><th>floor dBFS/Hz</th>
        <th title="floor minus total gain: lower = more sensitive">input-referred</th><th title="floor above the HackRF's own (profile)">outside dB</th>
        ${ref ? "<th>SNR of reference signals dB</th>" : ""}<th></th></tr>${rows}</table></details>`;
  const apply = $("btn-check-apply");
  if (apply) apply.onclick = async () => { await control({ amp: s.amp, lna_db: s.lna_db, vga_db: s.vga_db }); showCheck(r); };
}

// ---------- tooltips ----------
// Explanations live on small (i) icons: hover one to read it, or click it to keep it
// open (until you click elsewhere or press Esc). Buttons explain themselves after a
// longer pause. Help → "Hover explanations on every control" shows them everywhere.
let tipTimer = null, tipFor = null, tipPinned = null;
function showTip(el) {
  const tip = $("tip"), r = el.getBoundingClientRect();
  tip.textContent = el.dataset.tip || el.dataset.tipAll;
  tip.classList.remove("hidden");
  const w = tip.offsetWidth, h = tip.offsetHeight;
  const x = Math.min(Math.max(8, r.left), window.innerWidth - w - 8);
  const y = r.bottom + 6 + h > window.innerHeight ? r.top - h - 6 : r.bottom + 6;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { clearTimeout(tipTimer); tipPinned = null; $("tip").classList.add("hidden"); }
document.addEventListener("mouseover", (e) => {
  if (tipPinned) return;                                   // a pinned explanation stays until dismissed
  const el = e.target.closest?.(S.tipsAll ? "[data-tip], [data-tip-all]" : "[data-tip]");
  if (el === tipFor) return;
  tipFor = el;
  clearTimeout(tipTimer);
  $("tip").classList.add("hidden");
  if (!el) return;
  tipTimer = setTimeout(() => showTip(el), el.classList.contains("info") || S.tipsAll ? 200 : 900);
});
// Click an (i): pin its explanation. Capture phase, so the click never reaches the
// control the icon sits in (a checkbox label would otherwise toggle).
document.addEventListener("click", (e) => {
  const i = e.target.closest?.(".info");
  if (!i || i.classList.contains("static")) return;
  e.preventDefault(); e.stopPropagation();
  if (tipPinned === i) { hideTip(); return; }
  clearTimeout(tipTimer);
  tipPinned = i; tipFor = i;
  showTip(i);
}, true);
document.addEventListener("mousedown", (e) => {
  if (e.target.closest?.(".info") || e.target.closest?.("#tip")) return;
  hideTip();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });

// ---------- antenna drawings ----------
// Small illustrations so you can tell which antenna is which. Not to scale.
const ANT_INFO = {
  whip: { mount: "Magnetic base with coax lead", expect: "Works from FM to UHF; best near its design band" },
  telescopic: { mount: "SMA, straight on the HackRF", expect: "Pull it out to a quarter wave for the band you want" },
  mag: { mount: "Magnetic base with coax lead", expect: "Real gain likely 2–5 dBi, not 12" },
  "mag-tall": { mount: "Large magnetic base with coax lead", expect: "Real gain a few dBi: 35 dBi is not possible at this size" },
  duck: { mount: "SMA, tilt-and-swivel joint", expect: "Resonant at 2.4 and 5 GHz; real gain ~2–5 dBi" },
  load: { mount: "SMA, screwed on in place of the antenna", expect: "Only the receiver's own noise and its own lines: anything else seen is a false alarm" },
  generic: { mount: "–", expect: "–" },
};
function antennaKind(a) {
  if (a.id.startsWith("load-")) return "load";
  const id = (a.id + " " + a.name).toLowerCase();
  if (id.includes("35dbi") || id.includes("35 dbi")) return "mag-tall";
  if (id.includes("mag-") || id.includes("magnetic") && !id.includes("whip")) return "mag";
  if (id.includes("whip")) return "whip";
  if (id.includes("telescop")) return "telescopic";
  if (id.includes("duck")) return "duck";
  return "generic";
}
function antennaSvg(a) {
  const metal = "#c9d1d9", rubber = "#3b4149", edge = "#8b94a1", gold = "#d4a84b", base = "#4a5260";
  const magBase = (rx, y) => `<ellipse cx="30" cy="${y + 3}" rx="${rx}" ry="4" fill="${base}" stroke="${edge}"/>
    <rect x="${30 - rx}" y="${y - 2}" width="${2 * rx}" height="5" fill="${base}"/>
    <ellipse cx="30" cy="${y - 2}" rx="${rx}" ry="4" fill="#5d6675" stroke="${edge}"/>
    <path d="M${30 + rx - 2} ${y + 3} q 8 4 ${16 - rx} 6" stroke="${edge}" stroke-width="1.6" fill="none"/>`;
  const sma = (y) => `<rect x="26" y="${y}" width="8" height="7" rx="1" fill="${gold}" stroke="#a07d2c"/>
    <rect x="27" y="${y + 7}" width="6" height="4" fill="${gold}" opacity="0.7"/>`;
  const shapes = {
    load: `<rect x="21" y="38" width="18" height="24" rx="3" fill="${metal}" stroke="${edge}"/>
      <text x="30" y="54" font-size="9" text-anchor="middle" fill="${rubber}">50Ω</text>${sma(63)}`,
    whip: `<line x1="30" y1="5" x2="30" y2="62" stroke="${metal}" stroke-width="1.4"/>
      <circle cx="30" cy="5" r="1.6" fill="${metal}"/>
      <path d="M27 62 h6 M27 60 h6 M27 58 h6 M27 56 h6" stroke="${edge}" stroke-width="1"/>
      ${magBase(11, 69)}`,
    telescopic: `<rect x="28.9" y="4" width="2.2" height="16" fill="${metal}"/>
      <rect x="28.4" y="20" width="3.2" height="14" fill="${metal}" stroke="${edge}" stroke-width="0.4"/>
      <rect x="27.9" y="34" width="4.2" height="14" fill="${metal}" stroke="${edge}" stroke-width="0.4"/>
      <rect x="27.3" y="48" width="5.4" height="14" fill="${metal}" stroke="${edge}" stroke-width="0.4"/>
      <circle cx="30" cy="4" r="2" fill="${metal}"/>
      ${sma(63)}`,
    mag: `<rect x="28" y="6" width="4" height="56" rx="2" fill="${rubber}" stroke="${edge}" stroke-width="0.6"/>
      <rect x="26.5" y="30" width="7" height="10" rx="2" fill="${rubber}" stroke="${edge}" stroke-width="0.6"/>
      <path d="M27 32 h6 M27 35 h6 M27 38 h6" stroke="${edge}" stroke-width="0.6"/>
      ${magBase(12, 69)}`,
    "mag-tall": `<rect x="26.5" y="3" width="7" height="60" rx="3" fill="${rubber}" stroke="${edge}" stroke-width="0.6"/>
      <rect x="25" y="56" width="10" height="7" rx="1.5" fill="#2d3238" stroke="${edge}" stroke-width="0.6"/>
      ${magBase(15, 69)}`,
    duck: `<g transform="rotate(-12 30 60)">
        <path d="M27 14 q3 -6 6 0 l1.6 38 h-9.2 z" fill="${rubber}" stroke="${edge}" stroke-width="0.6"/>
        <path d="M26.5 44 h7 M26.3 47 h7.4" stroke="${edge}" stroke-width="0.5"/>
      </g>
      <circle cx="30" cy="59" r="3.2" fill="#2d3238" stroke="${edge}" stroke-width="0.6"/>
      ${sma(63)}`,
    generic: `<line x1="30" y1="8" x2="30" y2="62" stroke="${metal}" stroke-width="2"/>${sma(63)}`,
  };
  return `<svg viewBox="0 0 60 80" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">${shapes[antennaKind(a)]}</svg>`;
}
// Coverage bar: the antenna's rated range on a log frequency axis, with the band presets marked.
function coverageSvg(a) {
  const W = 360, x0 = 8, x1 = W - 8, lg = (hz) => Math.log10(hz);
  const xOf = (hz) => x0 + (x1 - x0) * (lg(hz) - lg(1e6)) / (lg(6e9) - lg(1e6));
  const ticks = [[1e6, "1M"], [10e6, "10M"], [100e6, "100M"], [1e9, "1G"], [6e9, "6G"]]
    .map(([hz, t]) => `<line x1="${xOf(hz)}" y1="30" x2="${xOf(hz)}" y2="34" stroke="#8b94a1"/>
      <text x="${xOf(hz)}" y="45" fill="#8b94a1" font-size="10" text-anchor="middle">${t}</text>`).join("");
  const bands = S.presets.filter((b) => b.id !== "all").map((b) => {
    const inside = b.lo_hz >= a.freq_min_hz && b.hi_hz <= a.freq_max_hz;
    return `<rect x="${xOf(b.lo_hz)}" y="10" width="${Math.max(2, xOf(b.hi_hz) - xOf(b.lo_hz))}" height="8"
      fill="${inside ? "#7fe0a0" : "#4b525c"}"><title>${esc(b.name)}</title></rect>`;
  }).join("");
  return `<svg viewBox="0 0 ${W} 58" xmlns="http://www.w3.org/2000/svg">
    <rect x="${x0}" y="20" width="${x1 - x0}" height="10" rx="2" fill="#262c35"/>
    <rect x="${xOf(a.freq_min_hz)}" y="20" width="${xOf(a.freq_max_hz) - xOf(a.freq_min_hz)}" height="10" rx="2" fill="#4fb3ff"/>
    ${bands}${ticks}
    <text x="${x0}" y="56" fill="#8b94a1" font-size="9.5">blue: rated range · green: presets it covers · grey: presets it does not</text>
  </svg>`;
}
function showAntennaCard(a, ev) {
  const card = $("ant-card"), info = ANT_INFO[antennaKind(a)];
  const mid = Math.sqrt(a.freq_min_hz * a.freq_max_hz), qw = 75 / (mid / 1e6);
  card.innerHTML = `<div class="pic">${antennaSvg(a)}</div>
    <h3>${esc(a.name)}</h3>
    <dl>
      <dt>Rated range</dt><dd>${fmtHz(a.freq_min_hz, 0)} – ${fmtHz(a.freq_max_hz, 1)}</dd>
      <dt>Claimed gain</dt><dd>${a.gain_dbi == null ? "–" : a.gain_dbi + " dBi"}</dd>
      <dt>Expect</dt><dd>${esc(info.expect)}</dd>
      <dt>Mount</dt><dd>${esc(info.mount)}</dd>
      <dt>Quarter wave</dt><dd>${qw >= 1 ? qw.toFixed(2) + " m" : (qw * 100).toFixed(1) + " cm"} at ${fmtHz(mid, 0)} (mid-range)</dd>
      <dt>Use for</dt><dd>${esc(a.uses || "–")}</dd>
    </dl>
    <div class="cover">${coverageSvg(a)}</div>`;
  card.classList.remove("hidden");
  const w = card.offsetWidth, h = card.offsetHeight;
  let x = ev.clientX + 18, y = ev.clientY + 12;
  if (x + w > window.innerWidth - 8) x = ev.clientX - w - 18;
  if (y + h > window.innerHeight - 8) y = window.innerHeight - h - 8;
  card.style.left = x + "px"; card.style.top = y + "px";
}
$("ant-table").addEventListener("mousemove", (e) => {
  const row = e.target.closest("tr[data-ant]");
  const a = row && S.antennas.find((x) => x.id === row.dataset.ant);
  if (a) showAntennaCard(a, e); else $("ant-card").classList.add("hidden");
});
$("ant-table").addEventListener("mouseleave", () => $("ant-card").classList.add("hidden"));

async function openRecording(id) {
  setStatus(await api("/api/session", { method: "POST", body: { recording_id: id } }));
  S.frame = null; S.overview = null; S.pending = null; S.hold = null;
  showView("analysis");
  loadOverview().catch((e) => console.error(e));
}
$("btn-back").onclick = $("home-link").onclick = async (e) => {
  e.preventDefault();
  if (S.status?.active) setStatus(await api("/api/session", { method: "DELETE" }));
  showView("home"); loadHome();
};

// ---------- Recording session: the folder new recordings and saved captures go into ----------
const DS = { current: null, sessions: [], today: "" };
function slugWords(s) { return (s || "").toLowerCase().match(/[a-z0-9]+/g) || []; }
function dsPreview() {
  const p = slugWords($("ds-place").value).join(""), n = slugWords($("ds-note").value).join("-");
  return p ? `${DS.today}-${p}${n ? "-" + n : ""}` : "";
}
async function loadDataSession() {
  let d;
  try { d = await api("/api/datasession"); } catch (e) { return; }
  Object.assign(DS, d);
  const cur = d.current;
  for (const id of ["ds-chip", "ds-chip2"]) {
    const el = $(id);
    el.innerHTML = cur ? `${ICON("folder")}<span>${esc(cur.id)}</span>` : `${ICON("folder")}<span>No data folder (unsorted)</span>`;
    el.classList.toggle("none", !cur);
  }
  $("ds-today").textContent = d.today;
  $("ds-current").classList.toggle("none", !cur);
  $("ds-current").innerHTML = cur
    ? `New recordings and saved captures go into <b>${esc(cur.id)}</b>` +
      `<div class="muted">place ${esc(cur.place)}${cur.note ? " · " + esc(cur.note) : ""}${cur.antenna ? " · antenna " + esc(cur.antenna) : ""}</div>`
    : 'No session set: new files go into <b>unsorted</b>. Start one below.';
  $("ds-earlier").innerHTML = d.sessions.map((s) => `<option value="${esc(s.id)}">${esc(s.id)} (${s.recordings} rec, ${s.captures} capt)</option>`).join("")
    || "<option value=''>none yet</option>";
  // keep what is chosen; otherwise the antenna in use, or the current folder's
  const ant = $("ds-antenna").value || S.status?.antenna_id || $("live-antenna").value || cur?.antenna || "";
  $("ds-antenna").innerHTML = '<option value="">–</option>' + (S.antennas || []).map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  $("ds-antenna").value = ant;
  if (!$("ds-place").value && cur) $("ds-place").value = cur.place;
  $("ds-preview").textContent = dsPreview() || "–";
}
function toggleDsPop(show) {
  const pop = $("ds-pop");
  pop.classList.toggle("hidden", show === undefined ? !pop.classList.contains("hidden") : !show);
  if (!pop.classList.contains("hidden")) { $("ds-err").textContent = ""; loadDataSession(); }
}
$("ds-chip").onclick = $("ds-chip2").onclick = (e) => { e.stopPropagation(); toggleDsPop(); };
$("ds-close").onclick = () => toggleDsPop(false);
for (const id of ["ds-place", "ds-note"]) $(id).oninput = () => { $("ds-preview").textContent = dsPreview() || "–"; };
async function setDataSession(body) {
  try { await api("/api/datasession", { method: "POST", body }); }
  catch (e) {
    if (!e.data?.similar) { $("ds-err").textContent = e.message; return; }
    const pick = await askUser("Use the folder you already have?", `<p>${esc(e.message)}</p>
      <p class="muted">Training counts every folder as a separate test, so splitting one sitting would make the results look better than they are.
      A new folder is right when the place, the antenna or its position changed.</p>`,
      [...e.data.similar.slice(0, 3).map((id, i) => ({ value: id, label: `Continue ${id}`, primary: i === 0 })), { value: "new", label: "The setup changed: new folder" }]);
    if (!pick) return;
    return setDataSession(pick === "new" ? { ...body, anyway: true } : { id: pick });
  }
  $("ds-note").value = ""; $("ds-remarks").value = "";
  await loadDataSession(); toggleDsPop(false);
}
$("ds-start").onclick = () => !$("ds-antenna").value ? void ($("ds-err").textContent = "Choose the antenna (or the 50 Ω load): it is saved with every file.") : setDataSession({ place: $("ds-place").value, note: $("ds-note").value,
  antenna: $("ds-antenna").value || null, remarks: $("ds-remarks").value });
$("ds-continue").onclick = () => $("ds-earlier").value && setDataSession({ id: $("ds-earlier").value });
$("ds-stop").onclick = async () => { await api("/api/datasession", { method: "DELETE" }); await loadDataSession(); toggleDsPop(false); };

async function loadHome() {
  const [recs, ants, st] = await Promise.all([api("/api/recordings"), api("/api/antennas"), api("/api/status")]);
  $("rec-empty").classList.toggle("hidden", recs.length > 0);
  $("rec-table").querySelector("tbody").innerHTML = recs.map((r) => `
    <tr><td>${esc(r.name)}<div class="muted small">${ICON("folder", "ico ico-s")} ${esc(r.folder || "")} · ${esc(recAbout(r))}${r.named ? "" : ' · <span class="warn">not named yet</span>'}</div>${
      `<div class="rec-acts"><button class="mini-btn" data-open="${r.id}">Analyze</button>${r.editable ? `<button class="mini-btn" data-edit="${r.id}">Edit</button>` : ""}${r.deletable ? `<button class="mini-btn danger" data-del="${r.id}">Delete</button>` : ""}</div>`}</td>
    <td>${fmtHz(r.center_freq_hz)}</td><td>${fmtRate(r.sample_rate_hz)}</td><td>${fmtDur(r.duration_s)}</td>
    <td>${esc(r.datatype)}</td><td>${recQuality(r)}</td>
    </tr>`).join("");
  $("ant-table").querySelector("tbody").innerHTML = ants.map((a) => `
    <tr data-ant="${esc(a.id)}"><td class="ant-thumb">${antennaSvg(a)}</td><td>${esc(a.name)}</td><td>${fmtHz(a.freq_min_hz, 1)} – ${fmtHz(a.freq_max_hz, 1)}</td>
    <td>${a.gain_dbi == null ? "–" : a.gain_dbi + " dBi"}</td><td>${esc(a.uses)}</td><td class="muted">${esc(a.notes)}</td></tr>`).join("");
  S.antennas = ants;
  loadDataSession();
  const antOpts = ants.map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  $("import-antenna").innerHTML = '<option value="">unknown</option>' + antOpts;
  $("sel-antenna").innerHTML = '<option value="">none selected</option>' + antOpts;
  $("live-antenna").innerHTML = '<option value="">none selected</option>' + antOpts;
  $("scan-antenna").innerHTML = '<option value="">none selected</option>' + antOpts;
  $("scan-ant").innerHTML = '<option value="">none selected</option>' + antOpts;
  if (!$("scan-form").f_lo_mhz.value) { $("scan-form").preset.value = "fm"; applyPresetToForm("fm"); }
  adviseAntenna();
  checkDevice().catch(() => { $("dev-status").textContent = "Could not check for a HackRF."; });
  $("sess-table").querySelector("tbody").innerHTML = st.recent_sessions.map((s) => `
    <tr><td>${esc(s.started_at.slice(0, 19).replace("T", " "))}</td><td>${esc(s.mode)}</td>
    <td>${esc(s.recording_name || "")}</td><td>${s.ended_at ? esc(s.ended_at.slice(11, 19)) : "active"}</td></tr>`).join("");
  setStatus(st.session);
}
$("rec-table").onclick = (e) => {
  const id = e.target.dataset?.open;
  if (id) openRecording(parseInt(id)).catch((err) => alert(err.message));
  if (e.target.dataset?.edit) openRecDialog(parseInt(e.target.dataset.edit));
  if (e.target.dataset?.del) deleteRecording(parseInt(e.target.dataset.del));
};
$("btn-synth").onclick = async (e) => {
  e.target.disabled = true; e.target.textContent = "Generating…";
  try { await api("/api/recordings/synthetic", { method: "POST" }); await loadHome(); }
  catch (err) { alert(err.message); }
  finally { e.target.disabled = false; e.target.textContent = "Make synthetic test scene"; }
};
$("btn-synth-am").onclick = async (e) => {
  e.target.disabled = true; e.target.textContent = "Generating…";
  try { await api("/api/recordings/synthetic?scene=am", { method: "POST" }); await loadHome(); }
  catch (err) { alert(err.message); }
  finally { e.target.disabled = false; e.target.textContent = "Make synthetic AM"; }
};
$("btn-synth-wifi").onclick = async (e) => {
  e.target.disabled = true; e.target.textContent = "Generating…";
  try { await api("/api/recordings/synthetic?scene=wifi", { method: "POST" }); await loadHome(); }
  catch (err) { alert(err.message); }
  finally { e.target.disabled = false; e.target.textContent = "Make synthetic Wi-Fi"; }
};
$("import-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target), num = (k) => f.get(k) === "" ? null : parseFloat(f.get(k));
  const body = {
    path: f.get("path"), datatype: f.get("datatype"), description: f.get("description"),
    center_freq_hz: num("fc_mhz") == null ? null : num("fc_mhz") * 1e6,
    sample_rate_hz: num("fs_msps") == null ? null : num("fs_msps") * 1e6,
    antenna_id: f.get("antenna_id") || null,
    amp_on: f.get("amp") === "" ? null : f.get("amp") === "1",
    lna_gain_db: num("lna"), vga_gain_db: num("vga"),
  };
  try { await api("/api/recordings/import", { method: "POST", body }); $("import-msg").textContent = "Imported."; loadHome(); }
  catch (err) { $("import-msg").textContent = err.message; }
};

// ---------- start ----------
(async () => {
  connectWs();
  await loadOptions();
  await loadHome();
  if (S.status?.active) {
    showView("analysis");
    if (S.status.mode === "recording") loadOverview().catch(() => {});
  }
})();

// ================= SDR++-style controls =================
// ---------- tabbed panel under the waterfall ----------
function showTab(name, redraw = true) {
  for (const b of document.querySelectorAll(".tabs button[data-tab]")) b.classList.toggle("active", b.dataset.tab === name);
  const panes = { signals: "pane-signals", check: "check-panel" };
  $("dock").classList.remove("collapsed");
  for (const [k, id] of Object.entries(panes)) $(id).classList.toggle("hidden", k !== name);
  scheduleDraw();
}
for (const b of document.querySelectorAll(".tabs button[data-tab]")) b.onclick = () => (b.dataset.tab === "inspector" ? openInspector() : showTab(b.dataset.tab));
$("dock-hide").onclick = () => { $("dock").classList.toggle("collapsed"); scheduleDraw(); };
$("dock-size").onclick = () => {
  $("dock").classList.remove("collapsed");
  const big = $("dock").classList.toggle("big");
  $("dock-size").innerHTML = big ? "&#x2921;" : "&#x2922;";
  scheduleDraw();
};
$("btn-help").onclick = (e) => { e.stopPropagation(); $("help-pop").classList.toggle("hidden"); };
document.addEventListener("click", (e) => { if (!e.target.closest("#help-pop")) $("help-pop").classList.add("hidden"); });

// ---------- dB range: Max / Min sliders + Auto ----------
function syncDbSliders([lo, hi]) {
  const auto = $("db-min").value === "" && $("db-max").value === "";
  $("btn-db-auto").classList.toggle("active", auto);
  if (document.activeElement !== $("sl-dbmax")) $("sl-dbmax").value = Math.round(hi);
  if (document.activeElement !== $("sl-dbmin")) $("sl-dbmin").value = Math.round(lo);
  $("dbmax-val").textContent = Math.round(hi);
  $("dbmin-val").textContent = Math.round(lo);
}
function setDbFromSliders(which) {
  let hi = parseFloat($("sl-dbmax").value), lo = parseFloat($("sl-dbmin").value);
  if (hi - lo < 10) { if (which === "max") lo = hi - 10; else hi = lo + 10; }   // keep at least 10 dB
  $("db-max").value = hi; $("db-min").value = lo;
  scheduleDraw();
}
$("sl-dbmax").oninput = () => setDbFromSliders("max");
$("sl-dbmin").oninput = () => setDbFromSliders("min");
$("btn-db-auto").onclick = () => { $("db-max").value = ""; $("db-min").value = ""; scheduleDraw(); };

// ---------- Zoom slider (0 = whole span, 100 = closest, ~32 bins) ----------
function zoomLimits() {
  if (!S.frame) return null;
  const [bLo, bHi] = baseSpan();
  return { W: bHi - bLo, minW: Math.min(bHi - bLo, 32 * S.frame.df), bLo, bHi };
}
function syncZoomSlider() {
  const z = zoomLimits(), sl = $("sl-zoom");
  if (!z || document.activeElement === sl) return;
  sl.value = !S.zoom || z.W <= z.minW ? 0 : Math.round(100 * Math.log(z.W / Math.min(S.zoom.w, z.W)) / Math.log(z.W / z.minW));
}
$("sl-zoom").oninput = (e) => {
  const z = zoomLimits();
  if (!z) return;
  const v = parseFloat(e.target.value) / 100;
  if (v <= 0) { S.zoom = null; }
  else {
    const w = z.W * Math.pow(z.minW / z.W, v);
    const [vLo, vHi] = viewSpan(), c0 = (vLo + vHi) / 2;
    const c = Math.min(Math.max(c0, z.bLo + w / 2), z.bHi - w / 2);
    S.zoom = { c, w };
  }
  showZoom();
  scheduleDraw();
};
$("sl-zoom").onchange = () => $("sl-zoom").blur();

// ================= v3: calmer help, selected-frequency panel =================
// Explanations move from whole controls to a small (i) icon: hovering a control no
// longer pops text; hovering the icon does. "Hover explanations" in Help restores both.
function addInfoIcons(root = document) {
  for (const el of root.querySelectorAll(".ctl[data-tip], .chk[data-tip], .stat[data-tip], .tool[data-tip], .big-freq[data-tip], .zoom[data-tip], th[data-tip], .grid-form label[data-tip]")) {
    const tip = el.dataset.tip;
    el.dataset.tipAll = tip;
    el.removeAttribute("data-tip");
    const i = document.createElement("span");
    i.className = "info"; i.textContent = "i"; i.dataset.tip = tip;
    const anchor = el.querySelector(":scope > .k, :scope > .sk");
    if (anchor) anchor.appendChild(i);
    else if (el.matches(".grid-form label")) el.insertBefore(i, el.firstChild.nextSibling);
    else el.appendChild(i);
  }
}
addInfoIcons();
try { S.tipsAll = localStorage.getItem("tayf.tipsAll") === "1"; } catch (e) { S.tipsAll = false; }
$("chk-tips-all").checked = S.tipsAll;
$("chk-tips-all").onchange = (e) => { S.tipsAll = e.target.checked; try { localStorage.setItem("tayf.tipsAll", S.tipsAll ? "1" : "0"); } catch (err) { /* private mode */ } };

// zoom buttons beside the slider
$("btn-zoom-in").onclick = () => { if (S.frame) { const [a, b] = viewSpan(); zoomAt((a + b) / 2, 0.6); } };
$("btn-zoom-out").onclick = () => { if (S.frame) { const [a, b] = viewSpan(); zoomAt((a + b) / 2, 1 / 0.6); } };
// tune the radio to the selected frequency
$("btn-tune-sel").onclick = () => { const t = inspTarget(); if (t) tuneTo(t.f_hz); };

// compact signal list in the right panel (the full table is in the drawer)
function showSigMini() {
  const tr = S.det?.tracks || [];
  const el = $("sig-mini");
  if (!S.det?.on) { el.innerHTML = '<div class="empty">Detection is off (Detect panel).</div>'; return; }
  if (!tr.length) { el.innerHTML = '<div class="empty">No signals yet.</div>'; return; }
  el.innerHTML = tr.slice(0, 12).map((t) => `
    <div class="sig-row${t.present ? "" : " gone"}${t.id === S.selTrack ? " sel" : ""}" data-track="${t.id}">
      <span class="dot"></span><span>${fmtHz(t.f_center_hz, 4)}</span><span class="snr">${t.max_snr_db.toFixed(0)} dB</span>
      ${S.status?.mode === "scan" ? "" : `<button class="mini-btn" data-inspect="${t.id}" title="Inspect" aria-label="Inspect ${fmtHz(t.f_center_hz, 4)}">${ICON("search")}</button>`}</div>`).join("");
  const sel = tr.find((t) => t.id === S.selTrack);
  $("sel-info").innerHTML = sel ? `Signal #${sel.id} · ${fmtHz(sel.bandwidth_hz, 1)} wide · SNR ${sel.max_snr_db.toFixed(1)} dB · ${sel.seen ? fmtSeen(sel.seen) : ""}` : "";
}
$("sig-mini").onclick = (e) => {
  const ins = e.target.closest("[data-inspect]");
  const row = e.target.closest("[data-track]");
  if (!row) return;
  const t = (S.det?.tracks || []).find((x) => x.id === parseInt(row.dataset.track));
  if (!t) return;
  S.selTrack = t.id;
  if (S.status?.mode === "scan") { setSelection({ hz: t.f_center_hz }); }
  else setInspTarget(t.f_center_hz, Math.max(t.bandwidth_hz, t.max_bandwidth_hz), false);
  if (ins) runInspect({ track: t.id });
  showCandidates(true);
  scheduleDraw();
};

// ================= Home: three buttons, one panel at a time =================
// The sidebar picks a group (Live, Scan, Recording, RF Reference); the right pane shows
// one panel: a preview, a setup form, the recording hub, import, library or reference.
// Opening a panel never starts a session: only the forms' Start buttons do.
const HOME_ALIAS = { "home-ant": "home-ref" };       // panel names saved by older versions
function openHomePanel(id) {
  id = HOME_ALIAS[id] || id;
  if (!id || !$(id) || !$(id).classList.contains("home-panel")) id = "home-live-intro";   // fresh entry: Live first
  for (const el of document.querySelectorAll(".home-panel")) el.classList.toggle("hidden", el.id !== id);
  const group = $(id).dataset.group;
  for (const b of document.querySelectorAll("#home button[data-group]")) {
    const on = b.dataset.group === group;
    b.classList.toggle("active", on);
    if (on) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  }
  try { localStorage.setItem("tayf.homePanel", id); } catch (e) { /* private mode */ }
  refreshSetup();
  return $(id);
}
for (const b of document.querySelectorAll("#home [data-open]")) {
  b.onclick = () => {
    const from = document.querySelector("#home .home-panel:not(.hidden)")?.id;
    const panel = openHomePanel(b.dataset.open);
    if (!b.closest(".home-main")) return;            // sidebar: focus stays in the sidebar
    // Back returns focus to the button that opened the panel we left; otherwise the new heading
    const ret = from && panel.querySelector(`[data-open="${from}"]`);
    (b.classList.contains("back") && ret ? ret : panel.querySelector("h1"))?.focus({ preventScroll: true });
  };
}
try { openHomePanel(localStorage.getItem("tayf.homePanel")); } catch (e) { openHomePanel(null); }

// ================= v5: choose by hovering, inspection window, progress =================
// The detected signal under a frequency, if any: a click there takes its centre and width.
function boxAt(hz) {
  const b = (S.det?.boxes || []).find((d) => hz >= d.f_lo_hz && hz <= d.f_hi_hz);
  if (!b) return null;
  const t = (S.det?.tracks || []).find((x) => x.id === b.track);
  return { hz: t ? t.f_center_hz : (b.f_lo_hz + b.f_hi_hz) / 2, bw: t ? Math.max(t.bandwidth_hz, t.max_bandwidth_hz) : b.f_hi_hz - b.f_lo_hz, track: t ? t.id : null };
}
function previewAt(hz) {
  if (S.status?.mode === "scan" || document.activeElement === $("insp-f")) return;
  if (!S.previewing) { S.lockedVal = $("insp-f").value; S.previewing = true; $("insp-f").classList.add("preview"); }
  const b = boxAt(hz);
  S.hoverSel = b || { hz: Math.round(hz / 100) * 100, bw: parseFloat($("insp-bw").value) };
  $("insp-f").value = (S.hoverSel.hz / 1e6).toFixed(6);
}
function endPreview() {
  if (!S.previewing) return;
  $("insp-f").value = S.lockedVal; S.previewing = false; S.hoverSel = null;
  $("insp-f").classList.remove("preview");
}
function selectAt(hz) {
  const b = boxAt(hz);
  S.previewing = false; S.hoverSel = null; $("insp-f").classList.remove("preview");
  if (b) { setInspTarget(b.hz, b.bw, false); S.selTrack = b.track; }
  else { setInspTarget(Math.round(hz / 100) * 100, null, false); S.selTrack = null; }
  S.lockedVal = $("insp-f").value;
  showCandidates(true);
  // keep previewing while the mouse stays on the plot
  S.previewing = true; S.lockedVal = $("insp-f").value; $("insp-f").classList.add("preview");
  openSelPane();
  scheduleDraw();
}
$("insp-f").addEventListener("change", () => { S.lockedVal = $("insp-f").value; S.selTrack = null; scheduleDraw(); });
$("insp-f").addEventListener("focus", endPreview);

// ---------- inspection window ----------
function openInspModal() {
  $("insp-modal").classList.remove("hidden");
  $("btn-last-insp").classList.add("hidden");
  // draw after the window has its size
  requestAnimationFrame(() => drawInspPlots());
}
function closeInspModal() {
  $("insp-modal").classList.add("hidden");
  $("btn-last-insp").classList.toggle("hidden", !S.inspection);
  setExpanded(null);
}
$("btn-last-insp").onclick = () => { if (S.inspection) openInspModal(); };
$("insp-modal").addEventListener("mousedown", (e) => { if (e.target === $("insp-modal")) closeInspModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("insp-modal").classList.contains("hidden")) closeInspModal(); });
$("insp-redo").onclick = () => { if (S.inspectReq) { closeInspModal(); runInspect(S.inspectReq); } };
function setExpanded(id) {
  const views = $("insp-views");
  views.classList.toggle("one", !!id);
  for (const d of views.children) d.classList.toggle("big", d.dataset.plot === id);
  $("plots-all").classList.toggle("hidden", !id);
  requestAnimationFrame(() => drawInspPlots());
}
for (const b of document.querySelectorAll("#insp-views .expand")) b.onclick = () => setExpanded(b.closest("[data-plot]").dataset.plot);
$("plots-all").onclick = () => setExpanded(null);
window.addEventListener("resize", () => { if (!$("insp-modal").classList.contains("hidden")) drawInspPlots(); });

// ---------- progress while inspecting ----------
let progTimer = null;
function startProgress(secs) {
  const el = $("insp-progress"), bar = el.querySelector(".bar"), fill = bar.querySelector("i"), txt = el.querySelector(".ptext");
  el.classList.remove("hidden", "err");
  $("insp-go").disabled = true;
  $("insp-go").innerHTML = '<span class="spin"></span>Inspecting…';
  const live = S.status?.mode === "live", t0 = performance.now();
  clearInterval(progTimer);
  if (live) {            // capture: the bar fills over the capture time, then measuring
    bar.classList.remove("indet"); fill.style.width = "0%";
    txt.textContent = `Capturing ${secs} s of I/Q…`;
    progTimer = setInterval(() => {
      const f = (performance.now() - t0) / 1000 / secs;
      if (f < 1) { fill.style.width = `${(100 * f).toFixed(0)}%`; }
      else { bar.classList.add("indet"); txt.textContent = "Measuring (channel, bandwidth, pulses, hints)…"; clearInterval(progTimer); }
    }, 100);
  } else {
    bar.classList.add("indet");
    txt.textContent = "Reading the recording and measuring…";
  }
}
function stopProgress(error) {
  clearInterval(progTimer);
  $("insp-go").disabled = false;
  $("insp-go").innerHTML = "Inspect";
  const el = $("insp-progress");
  if (error) { el.classList.add("err"); el.querySelector(".bar").classList.remove("indet"); el.querySelector(".ptext").textContent = error; }
  else el.classList.add("hidden");
}

// ================= v6: receiver status, workflow, wideband results =================
const edgeUnreliable = () => S.status && S.status.mode !== "scan" && S.status.sample_rate_hz < 8e6;
// What could make the picture misleading right now: one list, worst first.
// Severity: 0 good, 1 note, 2 warning, 3 problem.
function rxItems() {
  const st = S.status;
  if (!st?.active) return [];
  const it = [], h = st.health || {}, mode = st.mode;
  if (mode !== "scan" && h.level_dbfs != null) {
    if (h.level_hint !== "clipping" && h.clipped_frames_pct > 0 && mode === "live")
      it.push({ s: 3, t: "Possible overload (bursty)", d: `${h.clipped_frames_pct} % of the frames in the last 3 s clipped (up to ${h.clip_recent_pct.toFixed(2)} % of samples at full scale). A strong bursty transmitter nearby (Wi-Fi router, phone) overloads the 8-bit converter during its packets: false lines appear across the band, and those frames are left out of detection. Lower the VGA (then the LNA) until this disappears.` });
    if (h.level_hint === "clipping")
      it.push({ s: 3, t: "Possible overload", d: `${h.clip_pct.toFixed(2)} % of samples are at full scale (ADC ${h.level_dbfs.toFixed(1)} dBFS). Clipping creates false signals across the band. Lower the VGA, then the LNA; keep the amp off.` + (mode === "recording" ? " (This recording was made like that.)" : "") });
    else if (h.level_hint === "low")
      it.push({ s: 2, t: "Gain too low", d: `ADC level ${h.level_dbfs.toFixed(1)} dBFS: below about −35 dBFS the 8-bit converter barely sees the noise, so weak signals disappear. Raise the LNA first, then the VGA, or run Receiver Check.` + (mode === "recording" ? " (This recording was made like that.)" : "") });
  }
  const aw = mode === "live" ? $("ant-warn").textContent : mode === "scan" ? $("scan-warn").textContent : "";
  if (aw) it.push({ s: aw.startsWith("No antenna") ? 1 : 2, t: aw.startsWith("No antenna") ? "No antenna selected" : "Antenna not suited to this frequency",
                    d: aw.startsWith("No antenna") ? "Choose the antenna in the Antenna card: it is saved with recordings and checked against the frequency." : `${aw}. Signals may look weaker than they are; nothing is blocked.` });
  if (S.frame && S.carriers?.length) {
    const [lo, hi] = viewSpan(), inView = S.carriers.filter((c) => c.freq_hz >= lo && c.freq_hz <= hi);
    if (inView.length) it.push({ s: 1, t: "Known receiver spur in view", d: `The HackRF makes its own carrier at ${inView.map((c) => fmtHz(c.freq_hz, 3)).join(", ")} (marked on the spectrum): not a real signal.` });
  }
  if (edgeUnreliable())
    it.push({ s: 1, t: "Span edges may alias", d: `At ${fmtRate(st.sample_rate_hz)} the HackRF's analog filter cannot go narrower than 1.75 MHz, so signals just outside the span fold in near its edges (shaded). Trust the inner part; the HackRF documentation recommends 8 MS/s or more (10 MS/s has the flattest floor here).` });
  const edge = (S.det?.boxes || []).find((d) => d.at_edge && d.wide);
  if (edge) it.push({ s: 2, t: "Signal runs past the span edge", d: `A wide signal (${fmtHz(edge.bandwidth_hz, 1)} visible) continues beyond what the radio captures: its bandwidth will read low. ${mode === "live" ? "Retune to centre it or raise the sample rate." : ""}` });
  return it.sort((a, b) => b.s - a.s);
}
function updateRxStatus() {
  const el = $("rx-status");
  if (!el) return;
  const it = rxItems(), worst = it[0];
  el.className = "rx-pill s" + (worst ? worst.s : 0);
  el.textContent = worst ? `● ${worst.t}${it.length > 1 ? ` (+${it.length - 1})` : ""}` : "● Receiver: good";
  if (!$("rx-pop").classList.contains("hidden")) showRxPop();
}
function showRxPop() {
  const it = rxItems();
  $("rx-pop").innerHTML = (it.length ? it : [{ s: 0, t: "Receiver: good", d: "Level in range, no clipping, antenna suited, no known spur in view." }])
    .map((x) => `<div class="rx-item s${x.s}"><b>${esc(x.t)}</b><span class="muted">${esc(x.d)}</span></div>`).join("") +
    (S.status?.mode === "live" ? '<button id="rx-check" class="mini-btn">Run Receiver Check</button>' : "");
  if ($("rx-check")) $("rx-check").onclick = () => { $("rx-pop").classList.add("hidden"); $("btn-check").click(); };
}
$("rx-status").onclick = (e) => { e.stopPropagation(); const p = $("rx-pop"); p.classList.toggle("hidden"); if (!p.classList.contains("hidden")) showRxPop(); };
document.addEventListener("click", (e) => { if (!e.target.closest("#rx-pop") && e.target !== $("rx-status")) $("rx-pop").classList.add("hidden"); });

// ---------- Explore → Focus → Inspect → Save ----------
function updateFlow() {
  const mode = S.status?.mode, modal = !$("insp-modal").classList.contains("hidden");
  const state = {
    explore: mode === "scan" ? "active" : S.lastScan ? "done" : "",
    focus: mode === "live" || mode === "recording" ? (modal ? "done" : "active") : "",
    inspect: modal ? "active" : S.inspection ? "done" : "",
    save: S.inspection?.observation_id ? "done" : "",
  };
  for (const b of document.querySelectorAll("#flow button")) {
    b.classList.toggle("active", state[b.dataset.step] === "active");
    b.classList.toggle("done", state[b.dataset.step] === "done");
  }
  const f = document.querySelector('#flow [data-step="focus"]');
  if (f) f.textContent = mode === "recording" ? "2 Focus (recording)" : "2 Focus";
}
for (const b of document.querySelectorAll("#flow button")) b.onclick = () => {
  const mode = S.status?.mode, step = b.dataset.step;
  if (step === "explore") { if (mode !== "scan") (S.lastScan ? $("btn-live-back") : $("btn-back")).click(); }
  else if (step === "focus") {
    if (mode === "scan") { if (S.sel) $("btn-go-live").click(); else $("scan-sel").textContent = "Click a signal on the scan first, then Focus opens it live."; }
  } else if (step === "inspect") {
    if (mode === "scan") { $("scan-sel").textContent = "Inspecting needs I/Q: select a signal and open it live (Focus) first."; return; }
    if (S.inspection) openInspModal(); else $("insp-go").click();
  } else if (step === "save") {
    if (S.inspection) { openInspModal(); setTimeout(() => document.querySelector(".hist-fold")?.scrollIntoView({ block: "start" }), 120); }
  }
  updateFlow();
};
const _openModal = openInspModal, _closeModal = closeInspModal;
openInspModal = function () { _openModal(); updateFlow(); };
closeInspModal = function () { _closeModal(); updateFlow(); };

// ---------- scan selection: suggest an antenna for the live view ----------
function suggestAntenna(hz) {
  const cur = S.antennas.find((a) => a.id === S.status?.antenna_id);
  const ok = (a) => a && hz >= a.freq_min_hz && hz <= a.freq_max_hz;
  if (ok(cur)) return null;
  return S.antennas.filter((a) => ok(a) && !a.id.startsWith("load-")).sort((a, b) => (a.freq_max_hz - a.freq_min_hz) - (b.freq_max_hz - b.freq_min_hz))[0] || null;
}
const _setSelection = setSelection;
setSelection = function (sel) {
  _setSelection(sel);
  S.goLiveAntenna = null;
  if (!sel) return;
  openSelPane();
  const sug = suggestAntenna(sel.hz);
  if (sug) {
    $("scan-sel").insertAdjacentHTML("beforeend", `<div class="ant-sug"><span class="alert-chip">Current antenna not rated here</span> <button class="mini-btn" id="use-sug">Use ${esc(sug.name)} for live</button></div>`);
    $("use-sug").onclick = () => { S.goLiveAntenna = sug.id; $("use-sug").textContent = `✓ ${sug.name} for live`; $("use-sug").disabled = true; };
  }
};

// ================= session history + save on demand =================
function showSaveState(r) {
  const b = $("insp-save");
  b.classList.toggle("saved", !!r.saved);
  b.disabled = !r.signal_found || !!r.saved;
  b.innerHTML = r.saved ? `&#10003; Saved as #${r.observation_id}` : r.signal_found ? "&#9734; Save observation" : "Nothing to save";
}
$("insp-save").onclick = async () => {
  const r = S.inspection;
  if (!r || r.saved) return;
  $("insp-save").disabled = true; $("insp-save").textContent = "Saving…";
  try {
    const res = await api(`/api/session/inspections/${r.series_key}/save`, { method: "POST", body: {} });
    Object.assign(r, res);
    showSaveState(r); showHistory(r); loadSessionList(); updateFlow();
  } catch (e) { $("insp-save").disabled = false; $("insp-save").textContent = "☆ Save observation"; alert(e.message); }
};
async function loadSessionList() {
  if (!S.status?.active || S.status.mode === "scan") return;
  let rows = [];
  try { rows = await api("/api/session/inspections"); } catch (e) { return; }
  $("sess-n").textContent = rows.length ? `${rows.length}${rows.some((x) => x.saved) ? ` · ${rows.filter((x) => x.saved).length} saved` : ""}` : "";
  const open = S.inspection?.series_key;
  $("sess-list").innerHTML = rows.length ? rows.map((x) => `
    <div class="sess-row${x.key === open ? " open" : ""}${x.found ? "" : " nosig"}" data-key="${x.key}" title="Open this inspection">
      <span class="st${x.saved ? " saved" : ""}">${x.saved ? "&#10003;" : x.found ? "&#9734;" : "–"}</span>
      <span class="f">${fmtHz(x.f_hz, 4)}${x.trigger ? ` ${ICON("timer")}` : ""}</span>
      <span class="muted">${new Date(x.time).toLocaleTimeString([], { hour12: false })}</span>
      <span class="sub">${x.found ? [x.obw_hz && fmtHz(x.obw_hz, 1), x.activity, ["verified", "identified", "family", "rule"].includes(x.modulation_status) ? x.modulation : x.modulation_status === "unknown" ? "Unknown" : x.hint, x.status && (x.saved ? x.status : x.status + "?")].filter(Boolean).map(esc).join(" · ") : "no signal"}</span>
    </div>`).join("") : '<div class="empty">No inspections yet.</div>';
}
$("sess-list").onclick = async (e) => {
  const row = e.target.closest("[data-key]");
  if (!row) return;
  try { showInspection(await api(`/api/session/inspections/${row.dataset.key}`)); } catch (err) { alert(err.message); }
};

// ================= Presentation (redesign 2026-12): panes, setup, reference, library =================
// Layout and disclosure only: no control request is sent from here except through the
// existing handlers (a rail button or menu only shows controls; it never changes a setting).
function ICON(name, cls = "ico") { return `<svg class="${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`; }

// ---------- home: setup forms ----------
// Gain summary of a collapsed "Gain settings" fold, read from the real amp/LNA/VGA fields
// (they stay in the form, enabled, and are submitted as before); simulated radio named in words.
function refreshSetup() {
  for (const el of document.querySelectorAll(".gain-sum")) {
    const f = $(el.dataset.for);
    if (!f) continue;
    el.textContent = `Amp ${f.amp.value === "1" ? "on" : "off"} · LNA ${f.lna_db.value || "–"} dB · VGA ${f.vga_db.value || "–"} dB`;
  }
  for (const el of document.querySelectorAll(".sim-note")) { const f = $(el.dataset.for); if (f) el.hidden = f.radio.value !== "sim"; }
}
for (const id of ["live-form", "scan-form"]) for (const ev of ["input", "change"]) $(id).addEventListener(ev, refreshSetup);
for (const b of document.querySelectorAll(".fold-btn")) b.addEventListener("click", () => {
  const open = b.getAttribute("aria-expanded") !== "true";
  b.setAttribute("aria-expanded", String(open));
  $(b.getAttribute("aria-controls")).hidden = !open;
});
{ const f = applyPresetToForm; applyPresetToForm = function (id) { f(id); refreshSetup(); }; }
{
  const f = checkDevice;
  checkDevice = async function () {
    try { return await f(); }
    finally {
      refreshSetup();
      const st = $("dev-status");
      st.parentElement.className = "dev-line " + (st.querySelector(".ok") ? "ok" : st.querySelector(".warn") ? "warn" : /in use/.test(st.textContent) ? "busy" : "");
    }
  };
}

// ---------- home: recording library (search and format filter run on the returned rows) ----------
function applyRecFilter() {
  const q = $("rec-search").value.trim().toLowerCase(), fmt = $("rec-format").value;
  const rows = [...$("rec-table").tBodies[0].rows];
  let shown = 0;
  for (const r of rows) {
    const ok = (!q || r.textContent.toLowerCase().includes(q)) && (!fmt || r.cells[4]?.textContent.trim() === fmt);
    r.hidden = !ok;
    shown += ok ? 1 : 0;
  }
  $("rec-nomatch").classList.toggle("hidden", !rows.length || shown > 0);
  $("rec-table").classList.toggle("hidden", !rows.length || shown === 0);
}
function refreshRecFormats() {
  const sel = $("rec-format"), cur = sel.value;
  const fmts = [...new Set([...$("rec-table").tBodies[0].rows].map((r) => r.cells[4]?.textContent.trim()).filter(Boolean))].sort();
  sel.innerHTML = '<option value="">All formats</option>' + fmts.map((f) => `<option${f === cur ? " selected" : ""}>${esc(f)}</option>`).join("");
}
new MutationObserver(() => { refreshRecFormats(); applyRecFilter(); }).observe($("rec-table").tBodies[0], { childList: true });
$("rec-search").addEventListener("input", applyRecFilter);
$("rec-format").addEventListener("change", applyRecFilter);

// ---------- data folder (recording session) popover: placement, focus, Esc ----------
function placePop(pop, anchor, alignRight = false) {
  const r = anchor.getBoundingClientRect();
  pop.style.position = "fixed"; pop.style.right = "auto";
  const w = pop.offsetWidth, h = pop.offsetHeight;
  let x = alignRight ? r.right - w : r.left;
  x = Math.min(Math.max(8, x), window.innerWidth - w - 8);
  let y = r.bottom + 6;
  if (y + h > window.innerHeight - 8) y = Math.max(8, r.top - h - 6);
  pop.style.left = x + "px"; pop.style.top = y + "px";
}
let dsOpener = null;
{
  const f = toggleDsPop;
  toggleDsPop = function (show) {
    const pop = $("ds-pop"), was = !pop.classList.contains("hidden");
    if (show !== false && !was) dsOpener = document.activeElement;
    f(show);
    const now = !pop.classList.contains("hidden");
    for (const id of ["ds-chip", "ds-chip2", "rec-name-session"]) $(id).setAttribute("aria-expanded", String(now));
    if (now && !was) {
      const chips = ["ds-chip", "ds-chip2", "rec-name-session"].map($);
      const a = chips.includes(dsOpener) ? dsOpener : $("analysis").classList.contains("hidden") ? $("ds-chip") : $("ds-chip2");
      placePop(pop, a, !!a.closest(".app-bar"));
      setTimeout(() => $("ds-place").focus(), 0);
    }
    if (!now && was && dsOpener?.isConnected) dsOpener.focus();
  };
}
$("rec-name-session").onclick = (e) => { e.stopPropagation(); toggleDsPop(true); };
const mirrorLoc = () => { $("rec-loc").textContent = $("ds-chip").textContent.trim() || "–"; };
new MutationObserver(mirrorLoc).observe($("ds-chip"), { childList: true, subtree: true, characterData: true });

// ---------- RF reference: antennas, bands, modulation outcome states ----------
function showRefTab(name) {
  for (const t of document.querySelectorAll("[data-reftab]")) {
    const on = t.dataset.reftab === name;
    t.setAttribute("aria-selected", String(on)); t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  }
}
for (const t of document.querySelectorAll("[data-reftab]")) {
  t.onclick = () => showRefTab(t.dataset.reftab);
  t.onkeydown = (e) => {
    const tabs = [...document.querySelectorAll("[data-reftab]")], i = tabs.indexOf(t);
    const j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (j == null) return;
    e.preventDefault();
    const n = tabs[(j + tabs.length) % tabs.length];
    showRefTab(n.dataset.reftab); n.focus();
  };
}
const ANT_ART = { "whip-5dbi": "whip-5dbi.png", "telescopic": "telescopic.png", "mag-12dbi": "mag-12dbi.png", "mag-35dbi": "mag-35dbi.png", "duck-8dbi": "duck-8dbi.png" };
function showAntennaDetail(id) {
  const a = S.antennas.find((x) => x.id === id) || S.antennas[0];
  if (!a) { $("ant-detail").innerHTML = '<p class="muted">No antennas in the registry.</p>'; $("ant-pic").innerHTML = ""; return; }
  $("ant-pick").value = a.id;
  const info = ANT_INFO[antennaKind(a)], mid = Math.sqrt(a.freq_min_hz * a.freq_max_hz), qw = 75 / (mid / 1e6);
  const inside = S.presets.filter((b) => b.id !== "all" && b.lo_hz >= a.freq_min_hz && b.hi_hz <= a.freq_max_hz);
  // Supplied catalogue drawings (illustrative, by exact registry id); the generated drawing otherwise.
  const art = ANT_ART[a.id];
  $("ant-pic").classList.toggle("photo", !!art);
  $("ant-pic").innerHTML = art
    ? `<img src="/static/art/antennas/${art}" alt="Illustrative drawing of the ${esc(a.name)} (shape only; not to scale)">`
    : antennaSvg(a);
  $("ant-detail").innerHTML = `<h2>${esc(a.name)}</h2>
    <dl class="facts">
      <dt>Rated range</dt><dd>${fmtHz(a.freq_min_hz, 0)} – ${fmtHz(a.freq_max_hz, 1)}</dd>
      <dt>Claimed gain</dt><dd>${a.gain_dbi == null ? "–" : a.gain_dbi + " dBi"} <span class="muted small">(maker's figure)</span></dd>
      <dt>Expected performance</dt><dd>${esc(info.expect)}</dd>
      <dt>Mount</dt><dd>${esc(info.mount)}</dd>
      <dt>Quarter wave</dt><dd>${qw >= 1 ? qw.toFixed(2) + " m" : (qw * 100).toFixed(1) + " cm"} at ${fmtHz(mid, 0)} (mid-range)</dd>
      <dt>Use for</dt><dd>${esc(a.uses || "–")}</dd>
      ${a.notes ? `<dt>Notes</dt><dd>${esc(a.notes)}</dd>` : ""}
    </dl>
    <h3>Preset coverage</h3>
    <p class="muted small">Band presets whose allocation lies inside the rated range (from the preset table, not a measurement).</p>
    <div class="cover">${coverageSvg(a)}</div>
    <ul class="cov-list">${inside.map((b) => `<li><span>${esc(b.name)}</span><span class="num">${fmtHz(b.lo_hz, 1)} – ${fmtHz(b.hi_hz, 1)}</span></li>`).join("") || '<li class="muted">No preset band lies fully inside the rated range.</li>'}</ul>`;
}
$("ant-pick").onchange = (e) => showAntennaDetail(e.target.value);
$("ant-table").addEventListener("click", (e) => { const row = e.target.closest("tr[data-ant]"); if (row) showAntennaDetail(row.dataset.ant); });
function bandRuler(b) {
  const lo = Math.min(b.lo_hz, b.scan_lo_hz), hi = Math.max(b.hi_hz, b.scan_hi_hz), pad = (hi - lo) * 0.08;
  const W = 600, x = (hz) => 10 + (W - 20) * (hz - (lo - pad)) / (hi - lo + 2 * pad);
  return `<svg class="ruler" viewBox="0 0 ${W} 74" role="img" aria-label="Allocation ${fmtHz(b.lo_hz, 1)} to ${fmtHz(b.hi_hz, 1)}; scan ${fmtHz(b.scan_lo_hz, 1)} to ${fmtHz(b.scan_hi_hz, 1)}">
    <line x1="10" y1="40" x2="${W - 10}" y2="40" stroke="#344252"/>
    <rect x="${x(b.lo_hz)}" y="14" width="${Math.max(2, x(b.hi_hz) - x(b.lo_hz))}" height="14" fill="none" stroke="#F5B942" stroke-width="1.5"/>
    <text x="${x(b.lo_hz)}" y="10" fill="#AAB8C8" font-size="11">allocation</text>
    <rect x="${x(b.scan_lo_hz)}" y="34" width="${Math.max(2, x(b.scan_hi_hz) - x(b.scan_lo_hz))}" height="12" fill="#27E6E0" fill-opacity="0.55"/>
    <text x="${x(b.scan_lo_hz)}" y="62" fill="#AAB8C8" font-size="11">scan ${esc(fmtHz(b.scan_lo_hz, 1))}</text>
    <text x="${x(b.scan_hi_hz)}" y="62" fill="#AAB8C8" font-size="11" text-anchor="end">${esc(fmtHz(b.scan_hi_hz, 1))}</text>
  </svg>`;
}
function showBand(id) {
  const b = S.presets.find((x) => x.id === id) || S.presets[0];
  if (!b) { $("band-detail").innerHTML = '<p class="muted">No band presets.</p>'; return; }
  $("band-pick").value = b.id;
  const ant = S.antennas.find((a) => a.id === b.antenna_id);
  $("band-detail").innerHTML = `
    <dl class="facts">
      <dt>Allocation</dt><dd>${fmtHz(b.lo_hz, 3)} – ${fmtHz(b.hi_hz, 3)}</dd>
      <dt>Scan bounds</dt><dd>${fmtHz(b.scan_lo_hz, 3)} – ${fmtHz(b.scan_hi_hz, 3)}</dd>
      <dt>Bin width</dt><dd>${fmtHz(b.bin_hz, 0)}</dd>
      <dt>Starting gains</dt><dd>LNA ${b.lna_db} dB · VGA ${b.vga_db} dB <span class="muted small">(preset starting point)</span></dd>
      <dt>Suggested antenna</dt><dd>${esc(ant ? ant.name : b.antenna_id || "–")}</dd>
    </dl>
    ${bandRuler(b)}
    <h3>Expected <span class="tag expected">preset notes, not a measurement</span></h3>
    <p>${esc(b.expect)}</p>
    <h3>Observed here ${b.verified ? '<span class="tag seen">seen in a real scan</span>' : '<span class="tag">not yet confirmed</span>'}</h3>
    <p>${b.seen ? esc(b.seen) : '<span class="muted">No real scan has confirmed this band yet.</span>'}</p>
    ${b.hint ? `<h3>Scan hint <span class="tag">not a confirmation</span></h3><p class="muted">${esc(b.hint)}</p>` : ""}
    <p class="muted small">A preset says what to expect. Inspect a signal to estimate its modulation.</p>
    <button type="button" id="band-use" class="primary">Use in Scan setup <svg class="ico"><use href="#i-arrow-r"/></svg></button>`;
  $("band-use").onclick = () => {
    $("scan-form").preset.value = b.id; applyPresetToForm(b.id);
    openHomePanel("home-scan").querySelector("h1").focus({ preventScroll: true });
  };
}
$("band-pick").onchange = (e) => showBand(e.target.value);
// The classifier's classes and modulation families (a copy of tayf/ml/labels.py: MOD_CLASSES, MOD_FAMILIES).
const MOD_FAMS = [
  ["AM", "fam-am"], ["FM", "fam-fm"], ["FSK", "fam-fsk"], ["OOK", "fam-ook"],
  ["PSK/QAM", "fam-psk"], ["OFDM", "fam-ofdm"], ["Noise", "fam-noise"],
];
const MOD_CLASSES = [
  ["AM", "AM", "Amplitude modulation, double sideband with carrier (voice/audio).", "airband 118–137 MHz", true],
  ["WBFM", "FM", "Wideband FM (broadcast, ~75 kHz deviation, ~180 kHz wide).", "FM broadcast 87.5–108 MHz", true],
  ["NBFM", "FM", "Narrowband FM (voice, 2–5 kHz deviation, ~11 kHz wide).", "PMR446 walkie-talkies (if analogue)", true],
  ["2FSK", "FSK", "Binary frequency-shift keying, continuous phase, rectangular pulses.", "433/868 MHz sensors", false],
  ["GFSK", "FSK", "Gaussian-filtered FSK (BT 0.5, h 0.3–0.6), e.g. Bluetooth LE.", "ESP32-C5 BLE advertising 2402/2426/2480 MHz", true],
  ["GMSK", "FSK", "Gaussian minimum-shift keying (BT 0.3, h 0.5), e.g. GSM.", "GSM 900 downlink (if still on air)", false],
  ["OOK", "OOK", "On-off keying: a carrier switched on and off (bits as pulses).", "car key 314.35 MHz, 433.92 MHz remotes/sensors", true],
  ["BPSK", "PSK/QAM", "Binary phase-shift keying, root-raised-cosine pulses.", "", false],
  ["QPSK", "PSK/QAM", "Quadrature phase-shift keying, root-raised-cosine pulses.", "", false],
  ["16QAM", "PSK/QAM", "16-point quadrature amplitude modulation, root-raised-cosine pulses.", "", false],
  ["OFDM", "OFDM", "Orthogonal frequency-division multiplexing (many subcarriers), e.g. Wi-Fi a/g/n/ac/ax, LTE, DVB-T.", "ESP32-C5 Wi-Fi 2.4/5 GHz (20 MHz), routers", true],
  ["Noise", "Noise", "No signal: receiver and antenna noise only (may hold receiver spurs).", "any empty channel, 50 ohm load", true],
];
{
  const famCls = Object.fromEntries(MOD_FAMS);
  $("mod-fams").innerHTML = MOD_FAMS.map(([f, c]) =>
    `<span class="fam-chip ${c}"><i></i>${esc(f)}<b>${MOD_CLASSES.filter((m) => m[1] === f).length}</b></span>`).join("");
  $("mod-classes").innerHTML = MOD_CLASSES.map(([name, fam, desc, where, real]) => `
    <article class="mod-card ${famCls[fam]}">
      <header><h3>${esc(name)}</h3><span class="fam-tag">${esc(fam)} family</span></header>
      <p>${esc(desc)}</p>
      <footer>
        <span class="tag ${real ? "seen" : ""}">${real ? "real source" : "synthetic only"}</span>
        ${where ? `<span class="where">${real ? "Real source" : "Possible real source"}: ${esc(where)}</span>` : ""}
      </footer>
    </article>`).join("");
}
$("mod-defs").innerHTML = '<dl class="facts mod-list">' + Object.entries(MOD_STATUS).map(([k, [label, d]]) =>
  `<dt><span class="mod-tag st-${k}">${esc(label)}</span></dt><dd>${esc(d)}</dd>`).join("") + "</dl>" +
  '<p class="muted small">Hints in the Inspector are rule-based interpretations with the evidence they rest on; the modulation estimate is what the classifier (or an independent check) says. Unknown is an answer, not a failure: the best guess is then shown as not claimed.</p>';
function refreshReference() {
  const ap = $("ant-pick"), cur = ap.value;
  ap.innerHTML = S.antennas.map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  showAntennaDetail(cur);
  const bp = $("band-pick"), bcur = bp.value || "fm";
  bp.innerHTML = S.presets.map((b) => `<option value="${esc(b.id)}">${esc(b.name)}${b.verified ? "" : " (to verify)"}</option>`).join("");
  showBand(bcur);
}
{ const f = loadHome; loadHome = async function () { const r = await f(); refreshSetup(); try { refreshReference(); } catch (e) { console.error(e); } return r; }; }

// ---------- analysis: rail + one receiver pane, selected-signal pane ----------
const PANE_T = { source: "Source", gain: "Gain", antenna: "Antenna", display: "Display", detect: "Detect" };
let paneOpener = null;
const narrowLayout = () => window.innerWidth < 1280;          // below this only one side pane at a time
function syncPaneButtons() {
  const p = $("rx-pane"), sec = p.hidden ? null : p.dataset.sec, selOpen = !$("sel-pane").hidden;
  for (const b of document.querySelectorAll(".rail-btn")) {
    const on = b.dataset.pane === sec;
    b.classList.toggle("active", on); b.setAttribute("aria-expanded", String(on));
  }
  $("btn-gain-sum").setAttribute("aria-expanded", String(sec === "gain"));
  $("btn-gain-sum").classList.toggle("active", sec === "gain");
  $("btn-selpane").setAttribute("aria-expanded", String(selOpen));
  $("btn-selpane").classList.toggle("active", selOpen);
}
function openRxPane(name, opener) {
  const pane = $("rx-pane");
  pane.dataset.sec = name;
  for (const s of pane.querySelectorAll(".rx-sec")) s.hidden = s.dataset.sec !== name;
  $("rx-pane-t").textContent = PANE_T[name];
  pane.hidden = false;
  if (narrowLayout()) closeSelPane(false);
  if (opener) paneOpener = opener;
  syncPaneButtons(); scheduleDraw();
}
function closeRxPane(focusBack = true) {
  if ($("rx-pane").hidden) return;
  $("rx-pane").hidden = true;
  syncPaneButtons(); scheduleDraw();
  if (focusBack && paneOpener?.isConnected) paneOpener.focus();
}
function toggleRxPane(name, opener) {
  if (!$("rx-pane").hidden && $("rx-pane").dataset.sec === name) closeRxPane(false); else openRxPane(name, opener);
}
for (const b of document.querySelectorAll(".rail-btn")) b.addEventListener("click", () => toggleRxPane(b.dataset.pane, b));
$("btn-gain-sum").addEventListener("click", (e) => toggleRxPane("gain", e.currentTarget));
$("rx-pane-close").onclick = () => closeRxPane();
// Opens on a committed selection (click, Signals row, Inspect), never on hover.
function openSelPane() {
  if (!$("sel-pane").hidden) return;
  $("sel-pane").hidden = false;
  if (narrowLayout()) closeRxPane(false);
  syncPaneButtons(); scheduleDraw();
}
function closeSelPane(focusBack = true) {
  if ($("sel-pane").hidden) return;
  $("sel-pane").hidden = true;
  syncPaneButtons(); scheduleDraw();
  if (focusBack) $("btn-selpane").focus();
}
$("btn-selpane").onclick = () => ($("sel-pane").hidden ? openSelPane() : closeSelPane(false));
$("sel-pane-close").onclick = () => closeSelPane();
// A pane whose section the new mode hides (e.g. Gain in a recording) closes.
new MutationObserver(() => {
  const p = $("rx-pane");
  if (p.hidden) return;
  const b = document.querySelector(`.rail-btn[data-pane="${p.dataset.sec}"]`);
  if (!b || !b.offsetParent) closeRxPane(false);
}).observe($("analysis"), { attributes: true, attributeFilter: ["class"] });
{ const f = showView; showView = function (name) { if (name === "analysis") { $("rx-pane").hidden = true; $("sel-pane").hidden = true; syncPaneButtons(); } f(name); }; }
// Plots redraw (once) after any change of their size: panes, dock, recording line, window.
{
  const ro = new ResizeObserver(() => scheduleDraw());
  for (const el of document.querySelectorAll("#analysis .plot, #pane-timeline")) ro.observe(el);
}
// More readouts: the full list opens above the status bar (no plot resize).
$("stats-more").onclick = () => {
  const on = $("stats").classList.toggle("expanded");
  $("stats-more").setAttribute("aria-expanded", String(on));
  $("stats-more").textContent = on ? "Less" : "More";
};
// aria-expanded for disclosures that the existing code opens and closes by class
function watchClass(el, fn) { new MutationObserver(fn).observe(el, { attributes: true, attributeFilter: ["class"] }); fn(); }
watchClass($("dock"), () => {
  const open = !$("dock").classList.contains("collapsed");
  $("dock-hide").setAttribute("aria-expanded", String(open));
  for (const b of document.querySelectorAll(".tabs button[data-tab]")) b.setAttribute("aria-expanded", String(open && b.classList.contains("active")));
});
watchClass($("help-pop"), () => $("btn-help").setAttribute("aria-expanded", String(!$("help-pop").classList.contains("hidden"))));
watchClass($("rx-pop"), () => $("rx-status").setAttribute("aria-expanded", String(!$("rx-pop").classList.contains("hidden"))));
$("rx-status").addEventListener("click", () => { if (!$("rx-pop").classList.contains("hidden")) placePop($("rx-pop"), $("rx-status"), true); });
$("btn-help").addEventListener("click", () => { if (!$("help-pop").classList.contains("hidden")) placePop($("help-pop"), $("btn-help"), true); });
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || !$("insp-modal").classList.contains("hidden")) return;
  if (!$("ds-pop").classList.contains("hidden")) { toggleDsPop(false); return; }
  if (!$("help-pop").classList.contains("hidden")) { $("help-pop").classList.add("hidden"); $("btn-help").focus(); return; }
  if (!$("rx-pop").classList.contains("hidden")) { $("rx-pop").classList.add("hidden"); $("rx-status").focus(); return; }
  if (e.target.closest?.("#sel-pane")) { closeSelPane(); return; }
  if (!$("rx-pane").hidden) closeRxPane();
});

// ---------- inspection window: decision first, envelope preview, All plots ----------
function setAllPlots(on) {
  $("insp-views").classList.toggle("preview", !on);
  $("insp-modal").classList.toggle("all-plots", on);
  $("btn-all-plots").setAttribute("aria-expanded", String(on));
  $("btn-all-plots").querySelector("span").textContent = on ? "Fewer plots" : "All plots (7)";
  requestAnimationFrame(() => drawInspPlots());
}
$("btn-all-plots").onclick = () => setAllPlots($("insp-views").classList.contains("preview"));
for (const b of document.querySelectorAll("#insp-views .expand")) b.addEventListener("click", () => { if ($("insp-views").classList.contains("preview")) setAllPlots(true); });
let inspOpener = null;
{
  const fo = openInspModal, fc = closeInspModal;
  openInspModal = function () {
    const wasHidden = $("insp-modal").classList.contains("hidden");
    if (wasHidden) { inspOpener = document.activeElement; setAllPlots(false); }
    const st = S.status, fake = st?.active && /Simulated|synthetic/i.test(`${st.settings?.hardware || ""} ${st.name || ""}`);
    $("insp-prov").textContent = fake ? (st.mode === "recording" ? "Synthetic recording: made-up signals" : "Simulated HackRF: made-up signals") : "";
    $("insp-prov").classList.toggle("hidden", !fake);
    fo();
    if (wasHidden) $("insp-close").focus({ preventScroll: true });
  };
  closeInspModal = function () {
    const was = !$("insp-modal").classList.contains("hidden");
    fc();
    if (!was) return;
    const back = [inspOpener, $("btn-last-insp"), $("insp-go")].find((el) => el?.isConnected && el.offsetParent && !el.disabled && el.closest("#sel-pane, #dock, .sess-list"));
    back?.focus({ preventScroll: true });
  };
}
// A refusal for "out of spec" names what can change it (the LO refusal's basis already says).
{
  const f = showModulation;
  showModulation = function (r) {
    f(r);
    const m = r.modulation;
    if (m?.status === "refused" && /out of spec/.test(m.basis || ""))
      $("insp-mod").insertAdjacentHTML("beforeend", `<div class="mod-why fix">What can help: ${r.mode === "live"
        ? "a higher sample rate (Source panel), so the capture is at least 3× the signal's width, then inspect again."
        : "a recording's sample rate is fixed; a new live capture at a higher sample rate (at least 3× the signal's width) can be classified."} On a HackRF (at most 20 MS/s) signals wider than about 6 MHz cannot meet this.</div>`);
  };
}

// ================= Recordings: name after Stop, edit, move, delete =================
// The folder says where and with which setup (chosen once per sitting); each file gets its own name
// when it is finished. The file is complete on disk before the form opens: "Later" loses nothing.
function askUser(title, html, buttons) {
  const d = $("ask-dlg");
  $("ask-title").textContent = title; $("ask-text").innerHTML = html;
  $("ask-btns").innerHTML = '<button type="button" class="mini-btn" data-i="-1">Cancel</button><span class="spacer"></span>' +
    buttons.map((b, i) => `<button type="button" class="${b.primary ? "primary" : b.danger ? "danger" : ""}" data-i="${i}">${esc(b.label)}</button>`).join("");
  return new Promise((done) => {
    d.onclose = () => { const i = parseInt(d.returnValue); done(i >= 0 ? buttons[i].value : null); };
    d.returnValue = "-1";
    for (const b of $("ask-btns").querySelectorAll("button")) b.onclick = () => d.close(b.dataset.i);
    d.showModal();
  });
}

const RD = { id: null, info: null, fresh: false, busy: false };
const SIGNAL_TEXT = { Noise: "Noise only", AM: "AM (airband)", WBFM: "WBFM (FM radio)", NBFM: "NBFM (walkie-talkie)", OOK: "OOK (key fob, remote)", "2FSK": "2-FSK",
  GFSK: "GFSK (Bluetooth LE)", GMSK: "GMSK (GSM)", OFDM: "OFDM (Wi-Fi, LTE, TV)", DSSS: "DSSS (old Wi-Fi 802.11b)", several: "Several different signals" };
const CONDITION_TEXT = { "source on": "Signal on the air", "source off": "Same setup, source switched off", "empty band": "Empty band", "50 ohm load": "50 Ω load, no antenna" };
const recSlug = (s) => ((s || "").toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).join("-").slice(0, 60).replace(/-+$/, "");

function recAbout(r) {
  const d = r.details;
  const auto = (r.description || "").replace(/ \(session [^)]*\)$/, "");
  if (!d) return auto;
  return [d.signal && (SIGNAL_TEXT[d.signal] || d.signal), d.condition && d.condition !== "source on" && CONDITION_TEXT[d.condition], d.source,
    d.distance_m != null && `${d.distance_m} m`, d.remarks].filter(Boolean).join(" · ") || auto;
}
function recQuality(r) {
  const c = r.check;
  if (!c) return '<span class="muted">not checked</span>';
  const why = [...c.reasons, ...c.notes].join("\n");
  return `<span class="q-chip ${c.verdict}" title="${esc(why)}">${c.verdict === "good" ? "good" : "repeat"}</span>`;
}
function showRecCheck(c, error) {
  const el = $("rd-check");
  el.className = "rd-check " + (c ? c.verdict : "");
  el.innerHTML = error ? esc(error) : !c ? "Checking length, clipping, gain and lost samples…"
    : `<b>${c.verdict === "good" ? "Good recording" : RD.fresh ? "Record this one again" : "Weak recording"}</b>` +
      [...c.reasons, ...c.notes].map((t) => `<div>${esc(t)}</div>`).join("") +
      (c.measured.level_dbfs != null ? `<div class="muted small">${c.measured.duration_s} s · level ${c.measured.level_dbfs} dBFS, loudest ${c.measured.level_loudest_dbfs} dBFS · clipped ${c.measured.clip_pct} %</div>` : "");
}
function showRecFile() {
  const w = recSlug($("rd-name").value);
  $("rd-file").textContent = RD.info ? RD.info.prefix + (w ? "_" + w : "") : "";
}
async function openRecDialog(id, fresh = false) {
  let info, choices, folders;
  try { [info, choices, folders] = await Promise.all([api(`/api/recordings/${id}`), api("/api/recordings/choices"), api("/api/datasession")]); }
  catch (e) { alert(e.message); return; }
  Object.assign(RD, { id, info, fresh, busy: false });
  const d = info.details || {};
  $("rd-title").textContent = fresh ? "Name this recording" : "Edit recording";
  $("rd-later").textContent = fresh ? "Later" : "Cancel";
  $("rd-signal").innerHTML = '<option value="">not sure</option>' + choices.signals.map((s) => `<option value="${esc(s)}">${esc(SIGNAL_TEXT[s] || s)}</option>`).join("");
  $("rd-cond").innerHTML = choices.conditions.map((s) => `<option value="${esc(s)}">${esc(CONDITION_TEXT[s] || s)}</option>`).join("");
  $("rd-folder").innerHTML = '<option value="">unsorted</option>' + folders.sessions.map((s) => `<option value="${esc(s.id)}">${esc(s.id)}</option>`).join("");
  $("rd-folder").value = info.folder || "";
  $("rd-name").value = d.name || info.given || "";
  $("rd-signal").value = d.signal || "";
  $("rd-cond").value = d.condition || ((info.antenna_id || "").startsWith("load-") ? "50 ohm load" : "source on");
  $("rd-source").value = d.source || ""; $("rd-dist").value = d.distance_m ?? ""; $("rd-remarks").value = d.remarks || "";
  $("rd-err").textContent = "";
  $("rd-ant").innerHTML = '<option value="">not known</option>' + (S.antennas || []).map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  $("rd-ant").value = info.antenna_id || "";
  recCondition(); showRecFile(); showRecCheck(info.check);
  if (!$("rec-dlg").open) $("rec-dlg").showModal();
  $("rd-name").focus();
  if (!info.check) api(`/api/recordings/${id}/check`, { method: "POST" })
    .then((c) => { if (RD.id === id) { RD.info.check = c; showRecCheck(c); } })
    .catch((e) => { if (RD.id === id) showRecCheck(null, "Could not check the recording: " + e.message); });
}
function recCondition() {
  const empty = ["empty band", "50 ohm load"].includes($("rd-cond").value);
  if (empty) $("rd-signal").value = "Noise";
  $("rd-signal").disabled = empty;
}
$("rd-cond").onchange = recCondition;
$("rd-ant").onchange = () => {              // the load and "signal on the air" exclude each other
  const load = $("rd-ant").value.startsWith("load-");
  if (load !== ($("rd-cond").value === "50 ohm load")) {
    $("rd-cond").value = load ? "50 ohm load" : "source on";
    if (!load && $("rd-signal").value === "Noise") $("rd-signal").value = "";
    recCondition();
  }
};
$("rd-name").oninput = showRecFile;
$("rd-later").onclick = () => $("rec-dlg").close();
$("rd-form").onsubmit = async (e) => {
  e.preventDefault();
  if (RD.busy) return;
  const f = $("rd-folder").value, dist = $("rd-dist").value;
  const body = { details: { name: $("rd-name").value, signal: $("rd-signal").value || null, condition: $("rd-cond").value, source: $("rd-source").value,
    distance_m: dist === "" ? null : parseFloat(dist), remarks: $("rd-remarks").value } };
  if (f !== (RD.info.folder || "")) body.session = f;
  if ($("rd-ant").value !== (RD.info.antenna_id || "")) body.antenna_id = $("rd-ant").value;
  RD.busy = true; $("rd-save").disabled = true; $("rd-err").textContent = "";
  try { await api(`/api/recordings/${RD.id}`, { method: "PATCH", body }); $("rec-dlg").close(); }
  catch (err) { $("rd-err").textContent = err.message; }
  finally { RD.busy = false; $("rd-save").disabled = false; }
};
$("rd-same").onclick = async () => {
  const last = (await api("/api/recordings")).filter((r) => r.id !== RD.id && r.details).sort((a, b) => b.start_time.localeCompare(a.start_time))[0];
  if (!last) { $("rd-err").textContent = "No described recording to copy from yet."; return; }
  const d = last.details;
  $("rd-signal").value = d.signal || ""; $("rd-cond").value = d.condition || "source on"; $("rd-source").value = d.source || "";
  $("rd-dist").value = d.distance_m ?? ""; $("rd-remarks").value = d.remarks || ""; recCondition();
};
$("rd-delete").onclick = () => deleteRecording(RD.id);
$("rec-dlg").addEventListener("close", () => { RD.id = null; if (!$("home").classList.contains("hidden")) loadHome(); else loadDataSession(); });

async function deleteRecording(id) {
  let i;
  try { i = await api(`/api/recordings/${id}`); } catch (e) { alert(e.message); return; }
  const warn = [i.labels ? `It has ${i.labels} label${i.labels > 1 ? "s" : ""} used for training and testing.` : "",
    i.twin_of.length ? `It is the source-off proof of ${i.twin_of.length} other recording${i.twin_of.length > 1 ? "s" : ""}.` : "",
    i.observations.length ? `It holds the raw samples of ${i.observations.length} saved observation${i.observations.length > 1 ? "s" : ""}: ${i.observations.map((o) => "#" + o).join(", ")}.` : ""].filter(Boolean);
  const ok = await askUser("Delete this recording?", `<p><code>${esc(i.file)}</code><br><span class="muted">${i.mbytes} MB, ${i.duration_s.toFixed(1)} s. It goes to the Recycle Bin.</span></p>` +
    warn.map((w) => `<p class="warn">${esc(w)}</p>`).join(""), [{ value: true, label: "Delete", danger: true }]);
  if (!ok) return;
  try { await api(`/api/recordings/${id}`, { method: "DELETE" }); }
  catch (e) { alert(e.message); return; }
  if ($("rec-dlg").open) $("rec-dlg").close(); else loadHome();
}

// Before recording into a folder of another day (or none): it is easy to forget yesterday's folder.
const folderOk = new Set();
async function folderStillRight() {
  await loadDataSession();
  const c = DS.current, key = c ? c.id : "";
  if ((c && c.id.startsWith(DS.today)) || folderOk.has(key)) return true;
  const a = await askUser(c ? "This folder is from another day" : "No data folder chosen",
    c ? `<p>New recordings would go into <b>${esc(c.id)}</b>, but today is ${esc(DS.today)}.</p>` : "<p>The recording would go into <b>unsorted</b>.</p>",
    [{ value: "new", label: "Choose today's folder", primary: true }, { value: "ok", label: "Record there anyway" }]);
  if (a === "ok") { folderOk.add(key); return true; }
  if (a === "new") toggleDsPop(true);
  return false;
}

// However a recording ends (Stop, the timer, a new sample rate, leaving Live), ask for its name once.
{
  const f = setStatus; let was = false;
  setStatus = function (st) {
    f(st);
    if (st.recording) was = true;
    else if (was) { was = false; if (st.last_saved) openRecDialog(st.last_saved.id, true); }
  };
}

// ================= Listening: one signal as sound (tayf.dsp.audio, /ws/audio) =================
const L = { ctx: null, node: null, gain: null, an: null, ws: null, on: false, f: null, at: null, choice: "auto", lock: false, stats: {} };
const LISTENABLE = { WBFM: "WBFM", NBFM: "NBFM", AM: "AM" };
// The sound mode for an inspection's answer; null when the signal carries no analogue sound
function listenModeOf(r) {
  const m = r?.modulation || {}, d = `${m.decision || ""} ${(m.families || []).join(" ")}`;
  if (["identified", "verified"].includes(m.status)) return Object.keys(LISTENABLE).find((k) => new RegExp(`\\b${k}\\b`).test(d)) || null;
  return m.mod_family === "FM" || m.mod_family === "AM" || ["unknown", "family"].includes(m.status) ? "auto" : null;
}
async function listenAudio() {            // must start from a click: browsers block sound otherwise
  if (!L.ctx) {
    L.ctx = new AudioContext({ sampleRate: 48000, latencyHint: "playback" });
    await L.ctx.audioWorklet.addModule("/static/audio-player.js");
    L.node = new AudioWorkletNode(L.ctx, "tayf-player", { numberOfInputs: 0, outputChannelCount: [1], processorOptions: { fsIn: 48000 } });
    L.node.port.onmessage = (e) => { L.stats = e.data; };
    L.an = new AnalyserNode(L.ctx, { fftSize: 2048, smoothingTimeConstant: 0.6, minDecibels: -95, maxDecibels: -25 });
    L.gain = new GainNode(L.ctx, { gain: listenVolume() });
    L.node.connect(L.an).connect(L.gain).connect(L.ctx.destination);
  }
  await L.ctx.resume();
  if (!L.ws || L.ws.readyState > 1) {
    const ws = L.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/audio`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") L.node.port.postMessage(ev.data, [ev.data]);
      else if (ev.data.includes("flush")) L.node.port.postMessage("flush");
    };
    ws.onclose = () => { if (L.on && L.ws === ws) setTimeout(() => L.on && listenAudio(), 1000); };
  }
}
const listenVolume = () => (parseInt($("lb-vol").value) / 100) ** 2 * 1.5;       // squared: even steps to the ear
// choice: "auto", or the type picked by hand (which then stays for every signal)
async function startListen(f_hz, choice, bw_hz) {
  $("listen-bar").classList.remove("hidden");
  listenNote("Starting…", false, 0);
  L.choice = choice || L.choice;
  await sendListen(f_hz, bw_hz, false, listenAudio());
}
// Another signal, without stopping. follow: the tuning moved, the radio may still be on its way there.
const moveListen = (f_hz, bw_hz, follow = false) => sendListen(f_hz, bw_hz, follow);
async function sendListen(f_hz, bw_hz, follow, audio) {
  const n = L.sent = (L.sent || 0) + 1;
  f_hz = fmGrid(f_hz);
  L.f = L.at = f_hz; L.moved = Date.now(); scheduleDraw();
  try {
    const res = await fetch("/api/session/listen", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ f_hz, mode: L.choice === "auto" ? autoMode(f_hz, bw_hz) : L.choice, bw_hz, squelch: $("lb-sq").checked, follow }) });
    const r = await res.json();
    if (!res.ok) throw new Error(typeof r.detail === "string" ? r.detail : "This cannot be listened to");
    if (n !== L.sent) return;                            // moved on in the meantime
    Object.assign(L, { on: true, id: r.id, at: r.f_hz, since: Date.now() });
    showListen(r);
    await audio;
  } catch (e) {
    if (n !== L.sent) return;
    if (L.on) { L.f = L.at = L.last?.f_hz ?? L.f; listenNote(e.message, true, 4000); }        // what was playing goes on
    else drawListenBar({ active: false, ended: e.message, f_hz });
  }
}
const fmGrid = (hz) => (hz >= 87.5e6 && hz <= 108e6 && ["auto", "WBFM"].includes(L.choice) ? Math.round(hz / 1e5) * 1e5 : hz);
// Auto: what the last inspection of this signal said; else the backend's guess from frequency and width
function autoMode(f_hz, bw_hz) {
  const r = S.inspection;
  const m = r?.signal_found && Math.abs(r.f_center_hz - f_hz) < 0.25 * Math.max(bw_hz || 0, r.obw_hz || 0) ? listenModeOf(r) : null;
  return m === "auto" ? null : m;
}
function followTo(hz) {
  if (!L.on || L.lock) return;
  const box = boxAt(hz);                                 // on a signal: its middle, so scrolling lands on stations
  hz = fmGrid(box && box.bw < 3e5 ? box.hz : hz);
  if (Math.abs(hz - L.f) < 1) return;
  L.f = L.at = hz;
  clearTimeout(L.timer);
  L.timer = setTimeout(() => { L.lastFollow = Date.now(); moveListen(L.f, null, true); }, Math.max(20, 150 - (Date.now() - (L.lastFollow || 0))));
}

// --- the marker on the spectrum: what is being heard. Drag it, or click a signal, and the sound goes there.
function drawListenMarker(ctx, b, xOf, css) {
  if (!L.on || !L.at) return;
  const x = xOf(L.at), w = Math.max(2 * b.r, xOf(L.at + (L.last?.width_hz || 2e4) / 2) - x), col = css.getPropertyValue("--accent");
  if (x < b.x || x > b.x + b.w) {                         // not on screen: an arrow at the side it is on
    ctx.fillStyle = col; ctx.textAlign = x < b.x ? "left" : "right";
    ctx.fillText(x < b.x ? "◀ listening" : "listening ▶", x < b.x ? b.x + 4 * b.r : b.x + b.w - 4 * b.r, b.y + b.h - 8 * b.r);
    return;
  }
  ctx.fillStyle = "rgba(39,230,224,0.16)"; ctx.fillRect(x - w, b.y, 2 * w, b.h);
  ctx.strokeStyle = ctx.fillStyle = col; ctx.lineWidth = 2 * b.r;
  ctx.beginPath(); ctx.moveTo(x, b.y); ctx.lineTo(x, b.y + b.h); ctx.stroke();
  ctx.fillRect(x - 13 * b.r, b.y, 26 * b.r, 16 * b.r);
  ctx.fillStyle = css.getPropertyValue("--ink"); ctx.textAlign = "center"; ctx.fillText("♪", x, b.y + 12 * b.r);
}
function onListenMarker(cv, e) {
  if (!L.on || !L.at || !S.frame || cv.id !== "cv-spectrum" || S.status?.mode === "scan") return false;
  const b = plotBox(cv), [vLo, vHi] = viewSpan(), box = cv.getBoundingClientRect();
  const dx = Math.abs((e.clientX - box.left) * b.r - (b.x + b.w * (L.at - vLo) / (vHi - vLo))), y = (e.clientY - box.top) * b.r - b.y;
  return dx < 4 * b.r || (dx < 14 * b.r && y < 18 * b.r);
}
function dragListenMarker(e) {
  const [vLo, vHi] = viewSpan(), hz = Math.min(vHi, Math.max(vLo, hzAtMouse(S.markDrag.cv, e))), box = boxAt(hz);
  const to = fmGrid(box && box.bw < 3e5 ? box.hz : hz);
  if (Math.abs(to - L.f) < 1) return;
  L.f = L.at = to; scheduleDraw();
  clearTimeout(L.timer);
  L.timer = setTimeout(() => { L.lastFollow = Date.now(); moveListen(L.f, box?.bw); }, Math.max(20, 150 - (Date.now() - (L.lastFollow || 0))));
}
// ◀ ▶: the next detected signal or known station; live, past the edge of what is received, the radio moves on
async function seekListen(dir, tries = 0, from = L.f) {
  if (!L.on || !S.frame) return;
  const [lo, hi] = spanOf(S.frame), m = 0.02 * (hi - lo), fm = from >= 87.5e6 && from <= 108e6;
  const all = (S.det?.boxes || []).filter((d) => d.confirmed && !d.spur && (!fm || d.f_hi_hz - d.f_lo_hz > 3e4))
    .map((d) => ({ f: fmGrid((d.f_lo_hz + d.f_hi_hz) / 2), bw: d.f_hi_hz - d.f_lo_hz }))
    .concat((S.stations || []).map((s) => ({ f: s.f_hz, bw: 2e5 })))
    .filter((c) => c.f > lo + m && c.f < hi - m && (c.f - from) * dir > (fm ? 5e4 : Math.max(2e3, c.bw / 2)))
    .sort((a, b) => (a.f - b.f) * dir);
  if (all.length) {
    const t = all[0];
    if (S.zoom) { const [a, z] = viewSpan(); if (t.f < a || t.f > z) S.zoom.c = t.f; }
    setInspTarget(t.f, t.bw, false);
    return moveListen(t.f, t.bw);
  }
  if (S.status?.mode !== "live" || tries > 3) return listenNote("No further signal found", true, 2500);
  listenNote("Looking further…", false, 1500);
  const start = dir > 0 ? hi - m : lo + m;
  setPending(currentTuned() + dir * 0.8 * (hi - lo)); sendPending(true);
  await new Promise((r) => setTimeout(r, 1100));
  if (L.on) seekListen(dir, tries + 1, start);
}
// Names of the stations heard so far, over the spectrum
async function loadStations(rev) {
  if (rev == null || rev === S.stationsRev) return;
  S.stationsRev = rev;
  try { S.stations = await api("/api/stations"); scheduleDraw(); } catch { S.stationsRev = null; }
}
function drawStations(ctx, b, xOf, fLo, fHi, css) {
  ctx.fillStyle = css.getPropertyValue("--info"); ctx.textAlign = "center";
  let free = -1e9;
  for (const s of S.stations || []) {
    if (s.f_hz < fLo || s.f_hz > fHi) continue;
    const x = xOf(s.f_hz), t = s.title.length > 18 ? s.title.slice(0, 17) + "…" : s.title, half = ctx.measureText(t).width / 2;
    if (x - half < free) continue;                       // no room: zoom in to see it
    ctx.fillText(t, x, b.y + b.h - 6 * b.r); free = x + half + 6 * b.r;
  }
}
function listenNote(text, warn, ms) {
  $("lb-state").className = "lb-state" + (warn ? " warn" : ""); $("lb-state").textContent = text;
  L.holdUntil = Date.now() + ms;
}
function endListen() {                                    // sound off in this window
  L.on = false;
  if (L.ws) { const ws = L.ws; L.ws = null; ws.close(); }
  if (L.node) L.node.port.postMessage("flush");
  if (L.ctx) L.ctx.suspend();
}
function stopListen() {
  const was = L.on;
  endListen();
  $("listen-bar").classList.add("hidden");
  listenButton(false);
  if (was) fetch("/api/session/listen", { method: "DELETE" });
}
function listenButton(on) {
  $("btn-listen").classList.toggle("active", on);
  $("btn-listen").textContent = on ? "■ Stop listening" : "▶ Listen";
}
// The backend's state, twice a second. Only the window that started the sound shows it.
function showListen(l) {
  if (!L.on || Date.now() - L.since < 700 && l?.id !== L.id) return;      // a status sent before the start
  if (!l || l.id !== L.id || l.ended === "Stopped") { endListen(); $("listen-bar").classList.add("hidden"); listenButton(false); return; }
  if (!l.active) endListen();
  drawListenBar(l);
}
function drawListenBar(l) {
  $("listen-bar").classList.remove("hidden");
  L.last = l;
  if (l.f_hz && !S.markDrag && Date.now() - (L.moved || 0) > 500) L.at = l.f_hz;
  listenButton(!!l.active);
  $("lb-stop").classList.toggle("hidden", !l.active); $("lb-close").classList.toggle("hidden", !!l.active);
  for (const id of ["lb-prev", "lb-next", "lb-lock", "lb-mode"]) $(id).classList.toggle("hidden", !l.active);
  if (l.f_hz) $("lb-freq").textContent = fmtHz(l.f_hz, l.mode === "WBFM" ? 1 : 4);
  if (l.mode && document.activeElement !== $("lb-mode")) {
    $("lb-mode").options[0].textContent = L.choice === "auto" ? `Auto: ${{ WBFM: "FM broadcast", NBFM: "narrow FM", AM: "AM" }[l.mode]}` : "Auto";
    $("lb-mode").value = L.choice;
  }
  drawListenBody(l);
  if (Date.now() < (L.holdUntil || 0)) return;
  const st = $("lb-state");
  let text, warn = false;
  if (!l.active) { text = l.ended; warn = l.ended !== "End of the recording"; }
  else if (l.paused) text = "Paused";
  else if (l.squelch && !l.open) text = l.mode === "WBFM" ? "No station here" : "Waiting for a transmission", warn = l.mode === "WBFM";
  else { text = { good: "Signal good", fair: "Signal fair", weak: "Signal weak" }[l.quality] || ""; warn = l.quality === "weak"; }
  const lost = L.stats.dropouts || 0;
  if (l.active && l.skipped_s > 0.05) { text += ` · PC too slow: ${l.skipped_s.toFixed(1)} s skipped`; warn = true; }
  if (l.active && l.center_in_channel) text += " · receiver centre line in this channel";
  if (l.active && lost > 2) text += ` · ${lost} short gaps`;
  st.textContent = text; st.className = "lb-state" + (warn ? " warn" : "");
}
// The details: what fits the signal. Written only when it changed, so text can be selected and copied.
function setHtml(id, html) { const e = $(id); if (e._html !== html) { e._html = html; e.innerHTML = html; } }
const row = (k, v) => (v == null || v === "" ? "" : `<tr><th scope="row">${k}</th><td>${v}</td></tr>`);
function drawListenBody(l) {
  const snr = l.snr_db == null || l.active && !l.open ? "" : `${Math.max(0, Math.round(l.snr_db))} dB over the noise`;
  $("lb-spec-ax").lastElementChild.textContent = l.mode === "WBFM" ? "15 kHz" : "4 kHz";
  if (l.mode === "WBFM") {
    const s = l.station, old = (S.stations || []).find((x) => Math.abs(x.f_hz - l.f_hz) < 5e4);
    const has = s && (s.title || s.text), wait = Date.now() - (L.moved || 0) < 15000;
    $("lb-title").textContent = has ? s.title : old ? old.title : "";
    const phones = (has && s.phones.length ? s.phones : old?.phones || []).map((p) => `<span>${esc(p)}</span>`).join("");
    if (has) {
      setHtml("lb-main", `<h4>Station</h4><div class="lb-station">${esc(s.title || s.name)}</div>` +
        (s.name_scrolls || s.name !== s.title ? `<div class="lb-now" title="What the station's name field shows now">${esc(s.name)}</div>` : "") +
        `<div class="lb-text">${esc(s.text || s.partial)}</div>` + (phones ? `<div class="lb-phones">${phones}</div>` : ""));
    } else {
      const why = !l.active ? "" : !l.open && l.squelch ? "No station on this frequency." : wait ? "Looking for the station's name…" : s?.pi ? "The station's data is coming in, but too many errors to read a name yet."
        : "No name received: the station sends none, or it is too weak for it.";
      setHtml("lb-main", `<h4>Station</h4>` + (old ? `<div class="lb-station">${esc(old.title)}</div><div class="lb-text">${esc(old.text)}</div>${phones ? `<div class="lb-phones">${phones}</div>` : ""}<div class="muted">From ${esc(old.last_heard.slice(0, 16).replace("T", " "))}. ${why}</div>` : `<div class="muted">${why}</div>`));
    }
    const log = (s?.log || []).slice(-8).reverse().map((e) => `<li>${esc(e.text)} <span class="muted">${e.n > 1 ? `× ${e.n}` : ""}</span></li>`).join("");
    setHtml("lb-side", `<h4>Received data</h4><table>${row("Signal", snr)}${row("Correct data", s?.blocks_ok_pct == null ? "" : s.blocks_ok_pct + " %")}${row("Programme", esc(s?.programme))}` +
      `${row("Station's clock", s?.clock)}${row("Station code", s?.pi)}</table>` + (log ? `<h4>Texts received</h4><ul class="lb-list">${log}</ul>` : ""));
  } else {
    $("lb-title").textContent = "";
    const h = [...(l.heard || [])].reverse();
    setHtml("lb-main", `<h4>Transmissions</h4>` + (h.length ? `<table><tr><th>Started</th><th>Length</th><th>Strongest</th></tr>${h.map((t) => `<tr><td class="num">${t.at}</td><td class="num">${t.seconds.toFixed(1)} s</td><td class="num">${Math.round(t.snr_db)} dB</td></tr>`).join("")}</table>` : `<div class="muted">Nobody has talked here yet.</div>`));
    setHtml("lb-side", `<h4>Signal</h4><table>${row("Type", esc(l.label))}${row("Strength", snr)}${row("Channel width", l.width_hz ? `${l.width_hz / 1e3} kHz` : "")}</table>`);
  }
}
function drawListen() {
  if (L.on && L.an && !document.hidden) {
    const cv = $("lb-spec"), c = cv.getContext("2d"), d = new Uint8Array(L.an.frequencyBinCount);
    L.an.getByteFrequencyData(d);
    c.clearRect(0, 0, cv.width, cv.height);
    c.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent");
    const bars = 82, top = L.last?.mode === "WBFM" ? 15000 : 4000, hz = L.ctx.sampleRate / L.an.fftSize;
    for (let i = 0; i < bars; i++) {
      let v = 0;
      for (let k = Math.floor(i * top / bars / hz); k <= (i + 1) * top / bars / hz; k++) v = Math.max(v, d[k]);
      const h = Math.max(1, v / 255 * cv.height);
      c.fillRect(i * 4, cv.height - h, 3, h);
    }
  }
}
setInterval(drawListen, 60);
$("btn-listen").onclick = () => {
  const t = inspTarget();
  if (L.on && (!t || Math.abs(fmGrid(t.f_hz) - L.f) < 1)) return stopListen();
  if (!t) { $("sel-info").textContent = "Click a signal first, or type its frequency."; return; }
  startListen(t.f_hz, L.choice, t.bw_hz);
};
$("insp-listen").onclick = () => { const r = S.inspection; startListen(r.f_center_hz, L.choice, r.obw_hz); };
$("lb-stop").onclick = $("lb-close").onclick = stopListen;
$("lb-mode").onchange = () => { L.choice = $("lb-mode").value; $("lb-mode").blur(); if (L.f) startListen(L.f, L.choice); };
$("lb-sq").onchange = () => { if (L.on) startListen(L.f, L.choice); };
$("lb-prev").onclick = () => seekListen(-1);
$("lb-next").onclick = () => seekListen(1);
$("lb-lock").onclick = () => { L.lock = !L.lock; $("lb-lock").setAttribute("aria-pressed", L.lock); };
function foldListen(folded) {
  $("lb-body").classList.toggle("hidden", folded);
  $("lb-fold").setAttribute("aria-expanded", !folded); $("lb-fold").textContent = folded ? "Details ▴" : "Details ▾";
  localStorage.setItem("tayf-panel-folded", folded ? "1" : "");
}
$("lb-fold").onclick = () => foldListen(!$("lb-body").classList.contains("hidden"));
foldListen(localStorage.getItem("tayf-panel-folded") === "1");
$("lb-vol").oninput = () => { if (L.gain) L.gain.gain.setTargetAtTime(listenVolume(), L.ctx.currentTime, 0.02); localStorage.setItem("tayf-volume", $("lb-vol").value); };
$("lb-vol").value = localStorage.getItem("tayf-volume") || "70";
// The panel gets its own space under the analysis screen instead of covering it
new ResizeObserver(() => { $("analysis").style.paddingBottom = $("listen-bar").offsetHeight ? $("listen-bar").offsetHeight + "px" : ""; window.dispatchEvent(new Event("resize")); }).observe($("listen-bar"));
