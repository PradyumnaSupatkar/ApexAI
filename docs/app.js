// ApexAI ghost-lap viewer: a 3D track from real x/y/z, laps racing as ghosts, synced telemetry.
// Data comes from export_viewer.py (data/sessions.json, data/<tag>.json); generated laps use the
// same lap format with source: "generated".
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const COLORS = ["#5ad1c8", "#f2b33d", "#e46aa6", "#9fd65c"];
const MAX_LAPS = 4;
const TRACK_WIDTH = 13;     // metres, drawn ribbon
const Z_EXAG = 2.5;         // elevation exaggeration, so hills read in 3D

const $ = (id) => document.getElementById(id);
const state = { sessions: [], doc: null, selected: [], t: 0, playing: false, rate: 1, last: 0, camMode: "orbit" };
// Showcase mode (docs/, built by build_showcase.py): curated test cases instead of all sessions;
// each case holds the driver's real lap, the teammate's lap and the model's laps, all shown.
const SHOW = document.body.dataset.mode === "showcase";

// ---------------------------------------------------------------- three.js scene
const host = $("scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color("#0d1014");
scene.fog = new THREE.Fog("#0d1014", 2500, 6000);
const camera = new THREE.PerspectiveCamera(45, 1, 1, 20000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;
scene.add(new THREE.HemisphereLight("#cfe3ff", "#1a1f26", 1.1));
const sun = new THREE.DirectionalLight("#ffffff", 1.3);
sun.position.set(800, 1500, 600);
scene.add(sun);
let trackGroup = new THREE.Group();
let lapGroup = new THREE.Group();
scene.add(trackGroup, lapGroup);
let center = { x: 0, y: 0, z: 0 }, extent = 1000;

function world(x, y, z) {
  return new THREE.Vector3(x - center.x, (z - center.z) * Z_EXAG, -(y - center.y));
}

function resize() {
  const r = host.getBoundingClientRect();
  renderer.setSize(r.width, r.height);
  camera.aspect = r.width / Math.max(r.height, 1);
  camera.updateProjectionMatrix();
  drawCharts();
}
window.addEventListener("resize", resize);

function disposeGroup(g) {
  g.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
  scene.remove(g);
}

function buildTrack(ref) {
  disposeGroup(trackGroup);
  trackGroup = new THREE.Group();
  const n = ref.x.length;
  const xs = ref.x, ys = ref.y, zs = ref.z;
  center = {
    x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2, z: Math.min(...zs),
  };
  extent = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  const left = [], right = [];
  for (let i = 0; i < n; i++) {
    const a = (i - 1 + n) % n, b = (i + 1) % n;
    let tx = xs[b] - xs[a], ty = ys[b] - ys[a];
    const len = Math.hypot(tx, ty) || 1; tx /= len; ty /= len;
    const nx = -ty, ny = tx;  // left normal in x/y
    left.push(world(xs[i] + nx * TRACK_WIDTH / 2, ys[i] + ny * TRACK_WIDTH / 2, zs[i]));
    right.push(world(xs[i] - nx * TRACK_WIDTH / 2, ys[i] - ny * TRACK_WIDTH / 2, zs[i]));
  }
  const pos = [];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    for (const p of [left[i], right[i], left[j], right[i], right[j], left[j]]) pos.push(p.x, p.y, p.z);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.computeVertexNormals();
  trackGroup.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: "#2a3038", roughness: 0.9, side: THREE.DoubleSide })));
  for (const edge of [left, right]) {
    const eg = new THREE.BufferGeometry().setFromPoints([...edge, edge[0]].map((p) => p.clone().setY(p.y + 0.15)));
    trackGroup.add(new THREE.Line(eg, new THREE.LineBasicMaterial({ color: "#6b7684" })));
  }
  // start/finish line
  const sf = new THREE.BufferGeometry().setFromPoints([left[0].clone().setY(left[0].y + 0.3), right[0].clone().setY(right[0].y + 0.3)]);
  trackGroup.add(new THREE.Line(sf, new THREE.LineBasicMaterial({ color: "#ffffff" })));
  // ground grid under the track
  const grid = new THREE.GridHelper(extent * 1.6, 32, "#1d242d", "#161c23");
  grid.position.y = -2;
  trackGroup.add(grid);
  scene.add(trackGroup);
  setCamera(state.camMode, true);
}

function buildLaps() {
  disposeGroup(lapGroup);
  lapGroup = new THREE.Group();
  for (const s of state.selected) {
    const L = s.lap;
    const pts = L.x.map((_, i) => world(L.x[i], L.y[i], L.z[i]).setY(world(0, 0, L.z[i]).y + 0.4));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: s.color, transparent: true, opacity: 0.85 }));
    const car = new THREE.Group();
    const body = new THREE.Mesh(new THREE.BoxGeometry(5.4, 1.1, 2.0),
      new THREE.MeshStandardMaterial({ color: s.color, emissive: s.color, emissiveIntensity: 0.55, transparent: true, opacity: 0.9 }));
    body.position.y = 0.8;
    const halo = new THREE.Mesh(new THREE.SphereGeometry(Math.max(9, extent / 70), 16, 12),
      new THREE.MeshBasicMaterial({ color: s.color, transparent: true, opacity: 0.22, depthWrite: false }));
    halo.position.y = 1;
    car.add(body, halo);
    s.pts = pts; s.car = car;
    lapGroup.add(line, car);
  }
  scene.add(lapGroup);
}

// ---------------------------------------------------------------- lap state at time t
function search(arr, v) {                 // last index with arr[i] <= v
  let lo = 0, hi = arr.length - 1;
  if (v <= arr[0]) return 0;
  if (v >= arr[hi]) return hi;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] <= v) lo = m; else hi = m; }
  return lo;
}

function at(lap, t) {                     // fractional point index and interpolated values at time t
  const tt = Math.min(t, lap.t[lap.t.length - 1]);
  const i = search(lap.t, tt);
  const j = Math.min(i + 1, lap.t.length - 1);
  const f = j === i ? 0 : (tt - lap.t[i]) / (lap.t[j] - lap.t[i]);
  const mix = (k) => lap[k][i] + (lap[k][j] - lap[k][i]) * f;
  return { idx: i + f, i, j, f, speed: mix("speed"), gear: lap.gear[f < 0.5 ? i : j], done: t >= lap.t[lap.t.length - 1] };
}

function timeAtIndex(lap, idx) {
  const i = Math.floor(idx), j = Math.min(i + 1, lap.t.length - 1), f = idx - i;
  return lap.t[i] + (lap.t[j] - lap.t[i]) * f;
}

function maxTime() { return Math.max(0, ...state.selected.map((s) => s.lap.lap_time)); }

function update() {
  const rows = [];
  for (const s of state.selected) {
    const a = at(s.lap, state.t);
    const p = s.pts[a.i].clone().lerp(s.pts[a.j], a.f);
    s.car.position.copy(p);
    const ahead = s.pts[Math.min(a.j + 1, s.pts.length - 1)];
    if (ahead.distanceTo(p) > 0.1) s.car.lookAt(ahead.x, p.y, ahead.z);
    s.car.rotateY(-Math.PI / 2);
    s.car.children[1].visible = state.camMode !== "follow";   // glow helps from afar, hides the car up close
    s.state = a;
    rows.push({ s, a });
  }
  rows.sort((r1, r2) => (r2.a.done - r1.a.done) || (r2.a.idx - r1.a.idx));
  const leader = rows[0];
  $("board").innerHTML = rows.map(({ s, a }, k) => {
    let gap = "";
    if (k > 0 && leader) {
      const lt = a.done ? s.lap.lap_time - leader.s.lap.lap_time : state.t - timeAtIndex(leader.s.lap, a.idx);
      gap = `+${Math.max(0, lt).toFixed(3)}`;
    }
    const tag = s.lap.source === "generated" ? '<span class="tag">gen</span>' : "";
    return `<div class="row"><span class="sw" style="background:${s.color};width:10px;height:10px;border-radius:50%"></span>
      <b>${s.lap.short || s.lap.driver}${tag}</b><span class="d">${a.done ? s.lap.lap_time.toFixed(3) : gap}</span>
      <span class="v">${Math.round(a.speed)} km/h G${a.gear}</span></div>`;
  }).join("");
  $("clock").textContent = `${state.t.toFixed(3)} s`;
  const mt = maxTime();
  $("scrub").value = mt ? Math.round(1000 * state.t / mt) : 0;
  if (state.camMode === "follow" && leader) follow(leader.s);
  drawCharts();
}

// ---------------------------------------------------------------- camera
function setCamera(mode, reset = false) {
  state.camMode = mode;
  controls.enabled = mode !== "follow";
  if (mode === "top") {
    camera.position.set(0, extent / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) * 1.1, 1);
    controls.target.set(0, 0, 0);
  } else if (mode === "orbit" && reset) {
    const dist = extent / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) * 1.05;
    camera.position.copy(new THREE.Vector3(0.3, 0.8, 0.52).normalize().multiplyScalar(dist));
    controls.target.set(0, 0, 0);
  }
  controls.update();
}

function follow(s) {
  const p = s.car.position;
  const dir = new THREE.Vector3(1, 0, 0).applyQuaternion(s.car.quaternion);
  camera.position.lerp(p.clone().addScaledVector(dir, -45).add(new THREE.Vector3(0, 18, 0)), 0.15);
  camera.lookAt(p.x, p.y + 2, p.z);
}

// ---------------------------------------------------------------- telemetry charts
const CHARTS = [
  { id: "chart-speed", key: "speed", label: "Speed km/h", min: 50, max: 360 },
  { id: "chart-throttle", key: "throttle", label: "Throttle %", min: 0, max: 100 },
  { id: "chart-brake", key: "brake", label: "Brake %", min: 0, max: 100 },
  { id: "chart-gear", key: "gear", label: "Gear", min: 1, max: 8 },
  { id: "chart-delta", key: "delta", label: "Delta s (vs first lap)", min: null, max: null },
];

function deltaSeries(lap, ref) { return lap.t.map((v, i) => v - ref.t[i]); }

function drawCharts() {
  const sel = state.selected;
  for (const c of CHARTS) {
    const cv = $(c.id);
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) continue;
    if (cv.width !== w * dpr || cv.height !== h * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const padL = 118, padR = 8, padT = 3, padB = 3;
    const series = sel.map((s) => (c.key === "delta" ? deltaSeries(s.lap, sel[0].lap) : s.lap[c.key]));
    let lo = c.min, hi = c.max;
    if (lo === null) {
      const all = series.flat();
      const m = Math.max(0.05, ...all.map(Math.abs));
      lo = -m; hi = m;
    }
    const X = (i, n) => padL + (w - padL - padR) * i / (n - 1);
    const Y = (v) => padT + (h - padT - padB) * (1 - (v - lo) / (hi - lo || 1));
    g.fillStyle = "#8592a3"; g.font = "11px Segoe UI, sans-serif"; g.textBaseline = "middle";
    g.fillText(c.label, 6, h / 2);
    g.strokeStyle = "#1f262f"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(padL, Y(c.key === "delta" ? 0 : lo)); g.lineTo(w - padR, Y(c.key === "delta" ? 0 : lo)); g.stroke();
    series.forEach((arr, k) => {
      g.strokeStyle = sel[k].color; g.lineWidth = 1.3; g.globalAlpha = 0.9;
      g.beginPath();
      arr.forEach((v, i) => (i ? g.lineTo(X(i, arr.length), Y(v)) : g.moveTo(X(i, arr.length), Y(v))));
      g.stroke();
      g.globalAlpha = 1;
      if (sel[k].state) {
        const x = X(sel[k].state.idx, arr.length);
        g.strokeStyle = sel[k].color; g.setLineDash([3, 3]);
        g.beginPath(); g.moveTo(x, padT); g.lineTo(x, h - padB); g.stroke(); g.setLineDash([]);
      }
    });
  }
}

function chartScrub(ev) {
  if (!state.selected.length) return;
  const cv = ev.currentTarget, r = cv.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (ev.clientX - r.left - 118) / (r.width - 126)));
  const lap = state.selected[0].lap;
  state.t = timeAtIndex(lap, frac * (lap.t.length - 1));
  update();
}
for (const c of CHARTS) {
  const cv = $(c.id);
  cv.addEventListener("pointerdown", (e) => { cv.setPointerCapture(e.pointerId); chartScrub(e); });
  cv.addEventListener("pointermove", (e) => { if (e.buttons) chartScrub(e); });
}

// ---------------------------------------------------------------- pickers and lap list
async function loadJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

function fillSelect(sel, values, keep) {
  sel.innerHTML = values.map((v) => `<option>${v}</option>`).join("");
  if (keep && values.includes(keep)) sel.value = keep;
}

function refreshPickers(changed) {
  const S = state.sessions;
  const years = [...new Set(S.map((s) => s.year))].sort();
  if (!changed) fillSelect($("year"), years, years.includes(2025) ? 2025 : years[years.length - 1]);
  const y = +$("year").value;
  const circuits = [...new Set(S.filter((s) => s.year === y).map((s) => s.circuit))].sort();
  if (!changed || changed === "year") fillSelect($("circuit"), circuits, $("circuit").value || "Silverstone");
  const c = $("circuit").value;
  const sessions = S.filter((s) => s.year === y && s.circuit === c).map((s) => s.session);
  fillSelect($("session"), sessions, $("session").value || "Qualifying");
  const tag = S.find((s) => s.year === y && s.circuit === c && s.session === $("session").value)?.tag;
  if (tag) loadSession(tag);
}

function refreshShowcase(changed) {
  const S = state.sessions;
  const pairs = [...new Set(S.map((s) => s.pair))];
  if (!changed) fillSelect($("year"), pairs, pairs[0]);
  const p = $("year").value;
  const circuits = [...new Set(S.filter((s) => s.pair === p).map((s) => s.circuit))];
  if (!changed || changed === "year") fillSelect($("circuit"), circuits, $("circuit").value);
  const c = $("circuit").value;
  fillSelect($("session"), S.filter((s) => s.pair === p && s.circuit === c).map((s) => s.session), $("session").value);
  const cs = S.find((s) => s.pair === p && s.circuit === c && s.session === $("session").value);
  if (cs) loadCase(cs);
}

async function loadCase(cs) {
  state.playing = false; $("play").textContent = "Play";
  const doc = await loadJSON(`data/cases/${cs.file}`);
  state.doc = doc;
  buildTrack(doc.reference);
  state.selected = [];
  setSelection(doc.laps.slice(0, MAX_LAPS));   // fixed colours by role: real, teammate, model, no driver
  renderLapList();
  const e = cs.errors, f = (v) => (v == null ? "n/a" : v.toFixed(2) + " s");
  $("caseNote").innerHTML = `Lap-time error against ${cs.driver}'s real lap in this case: model ${f(e.model)},
    teammate's lap ${f(e.car_only)}${e.no_driver != null ? `, model without the driver ${f(e.no_driver)}` : ""}.`;
}

async function loadSession(tag) {
  state.playing = false; $("play").textContent = "Play";
  const doc = await loadJSON(`data/${tag}.json`);
  // generated ghost laps for this session, if evaluate.py --viewer has written any
  try {
    const gen = await loadJSON(`data/generated/${tag}.json`);
    doc.laps = doc.laps.concat(gen.laps).sort((a, b) => a.lap_time - b.lap_time);
  } catch (e) { /* none for this session */ }
  state.doc = doc;
  buildTrack(doc.reference);
  const keep = new Set(state.selected.map((s) => s.lap.driver));
  let picks = doc.laps.filter((l) => keep.has(l.driver)).slice(0, MAX_LAPS);
  if (picks.length < 2) picks = doc.laps.slice(0, 2);
  setSelection(picks);
  renderLapList();
}

function setSelection(laps) {
  const used = new Map(state.selected.map((s) => [s.lap.id, s.color]));
  const free = COLORS.filter((c) => ![...used.values()].includes(c));
  state.selected = laps.map((lap) => ({ lap, color: used.get(lap.id) || free.shift() || COLORS[0] }));
  state.t = Math.min(state.t, maxTime());
  buildLaps();
  update();
}

function renderLapList() {
  const best = SHOW ? state.doc.laps[0].lap_time : (state.doc.laps[0]?.lap_time || 0);
  $("lapList").innerHTML = state.doc.laps.map((l) => {
    const s = state.selected.find((x) => x.lap.id === l.id);
    const gap = SHOW && l === state.doc.laps[0] ? 0 : l.lap_time - best;
    const tag = l.source === "generated" ? '<span class="tag">generated</span>' : "";
    const time = gap ? (gap > 0 ? "+" : "") + gap.toFixed(3) : l.lap_time.toFixed(3);
    return `<div class="lap ${s ? "on" : ""}" data-id="${l.id}" title="${l.desc || l.team_season}, ${l.source === "generated" ? "generated" : "lap " + l.lap_number}, ${l.compound || "?"}">
      <span class="sw" style="background:${s ? s.color : "transparent"}"></span>
      <span class="drv">${l.driver}${tag}</span><span class="team">${l.desc || l.team}</span>
      <span class="time">${time}</span></div>`;
  }).join("");
  for (const el of $("lapList").querySelectorAll(".lap")) {
    el.onclick = () => {
      const id = el.dataset.id;
      let cur = state.selected.map((s) => s.lap);
      if (cur.some((l) => l.id === id)) cur = cur.filter((l) => l.id !== id);
      else if (cur.length < MAX_LAPS) cur.push(state.doc.laps.find((l) => l.id === id));
      if (!cur.length) return;
      setSelection(cur);
      renderLapList();
    };
  }
}

// ---------------------------------------------------------------- transport and loop
$("play").onclick = () => {
  if (!state.playing && state.t >= maxTime()) state.t = 0;
  state.playing = !state.playing;
  $("play").textContent = state.playing ? "Pause" : "Play";
};
window.addEventListener("keydown", (e) => { if (e.code === "Space" && e.target.tagName !== "SELECT") { e.preventDefault(); $("play").click(); } });
$("rate").onchange = (e) => (state.rate = +e.target.value);
$("scrub").oninput = (e) => { state.t = maxTime() * e.target.value / 1000; update(); };
$("camera").onchange = (e) => setCamera(e.target.value, true);
const refresh = (k) => (SHOW ? refreshShowcase(k) : refreshPickers(k));
$("year").onchange = () => refresh("year");
$("circuit").onchange = () => refresh("circuit");
$("session").onchange = () => refresh("session");

function loop(now) {
  const dt = state.last ? (now - state.last) / 1000 : 0;
  state.last = now;
  if (state.playing) {
    state.t += dt * state.rate;
    if (state.t >= maxTime()) { state.t = maxTime(); state.playing = false; $("play").textContent = "Play"; }
    update();
  }
  if (state.camMode !== "follow") controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}

(async function init() {
  resize();
  state.sessions = await loadJSON(SHOW ? "data/cases.json" : "data/sessions.json");
  if (SHOW) { refreshShowcase(); renderResults(await loadJSON("data/results.json")); } else refreshPickers();
  requestAnimationFrame(loop);
})().catch((e) => {
  $("board").textContent = `Could not load data: ${e.message}. ` +
    (SHOW ? "Run build_showcase.py and serve docs/ over http." : "Run export_viewer.py and serve viewer/ over http.");
});

// ---------------------------------------------------------------- showcase results panel
function renderResults(R) {
  const f = (v, d = 2) => (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(d);
  const ci = (x, d = 2, u = "") => `${f(x.mean, d)}${u} <small>[${f(x.lo, d)}, ${f(x.hi, d)}]</small>`;
  const rows = R.groups.map((g) => `<tr><td>${g.name}</td><td>${g.cases}</td>
    <td>${ci(g.lap_time, 2, " s")}</td><td>${Math.round(100 * g.lap_time.wins)}%</td>
    <td>${ci(g.braking, 1, " m")}</td></tr>`).join("");
  $("results").innerHTML = `<h2>Results on the held-out 2025 transfers</h2>
    <p>${R.intro}</p>
    <table><thead><tr><th>Pair</th><th>Cases</th><th>Lap time, model \u2212 teammate</th><th>Model wins</th>
    <th>Braking point, model \u2212 teammate</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="note">${R.note}</p><button id="closeResults">Watch the laps</button>`;
  $("closeResults").onclick = () => $("results").classList.add("hidden");
  $("showResults").onclick = () => $("results").classList.remove("hidden");
}
