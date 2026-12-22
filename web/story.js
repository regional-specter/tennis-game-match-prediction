// Match story mode: the 3D court plays each point, the sidebar tells the story.
import { createCourt } from "./court.js";

const $ = (id) => document.getElementById(id);
const short = (name) => name.split(" ").slice(-1)[0];
const pct = (p) => `${Math.round(p * 100)}%`;
const POINTS = { 0: 0, 15: 1, 30: 2, 40: 3, AD: 4 };
const ROUNDS = { F: "Final", SF: "Semi-final", QF: "Quarter-final", R16: "Round of 16", R32: "Round of 32", R64: "Round of 64", R128: "First round", RR: "Round robin" };
const SVG = "http://www.w3.org/2000/svg";

const court = createCourt($("court"));

let match = null;
let replay = null;
let frames = []; // state before each point, plus the final state
let games = []; // per game: first frame index, points, server, set
let pos = 0;
let playing = false;
let shown = new Set();
let continueMoment = null;

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg(parent, tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- loading ----------
async function loadIndex() {
  const res = await fetch("/api/matches");
  if (!res.ok) throw new Error(await res.text());
  const matches = await res.json();
  const select = $("match-select");
  const featured = el("optgroup", { label: "Featured" });
  const groups = new Map();
  for (const m of matches) {
    const option = el("option", { value: m.id }, `${short(m.players[0])} v ${short(m.players[1])} · ${m.tournament} ${m.round} ${m.date.slice(0, 4)}`);
    if (m.featured) featured.append(option);
    else {
      const key = `${m.tournament} ${m.date.slice(0, 4)}`;
      if (!groups.has(key)) groups.set(key, el("optgroup", { label: key }));
      groups.get(key).append(option);
    }
  }
  select.append(featured, ...groups.values());
  const wanted = new URLSearchParams(location.search).get("match");
  if (wanted && matches.some((m) => m.id === wanted)) select.value = wanted;
  select.addEventListener("change", () => loadMatch(select.value));
  await loadMatch(select.value);
}

function finishSet(point) {
  const g = [...point.games];
  g[point.won - 1] += 1;
  return g;
}

function buildFrames(data) {
  const points = data.points;
  const out = points.map((p) => ({ ...p, completed: [] }));
  let completed = [];
  for (let i = 0; i < points.length; i++) {
    if (i > 0) {
      const a = points[i - 1];
      const b = points[i];
      if (b.sets[0] + b.sets[1] > a.sets[0] + a.sets[1]) completed = [...completed, finishSet(a)];
    }
    out[i].completed = completed;
  }
  const last = points[points.length - 1];
  const w = data.match.winner;
  out.push({
    n: last.n + 1, final: true, prob: w === 1 ? 1 : 0, completed: [...completed, finishSet(last)],
    sets: [last.sets[0] + (w === 1), last.sets[1] + (w === 2)], games: null, game: null, server: null,
  });
  return out;
}

function buildGames() {
  const out = [];
  frames.forEach((f, i) => {
    if (f.final) return;
    const prev = frames[i - 1];
    const newGame = !prev || f.games[0] !== prev.games[0] || f.games[1] !== prev.games[1] || f.sets[0] !== prev.sets[0] || f.sets[1] !== prev.sets[1];
    if (newGame) out.push({ start: i, points: [], server: f.server, set: f.sets[0] + f.sets[1], tiebreak: f.tiebreak, games: f.games });
    out[out.length - 1].points.push(i);
  });
  return out;
}

async function loadMatch(id) {
  stop();
  const res = await fetch(`/api/matches/${encodeURIComponent(id)}`);
  replay = await res.json();
  match = replay.match;
  frames = buildFrames(replay);
  games = buildGames();
  shown = new Set();
  const params = new URLSearchParams(location.search);
  const start = Number(params.get("point")) || 0;
  const autoplay = params.get("autoplay") === "1";
  history.replaceState(null, "", `?match=${encodeURIComponent(id)}${autoplay ? "&autoplay=1" : ""}`);
  $("analyst-link").href = `/analyst.html?match=${encodeURIComponent(id)}`;
  $("reveal").checked = false;
  $("slider").max = frames.length - 1;
  $("stage-event").textContent = `${match.tournament} · ${ROUNDS[match.round] || match.round} · ${match.surface} · ${match.date.slice(0, 4)}`;
  $("stage-match").textContent = `${match.players[0]} v ${match.players[1]}`;
  const [a, b] = match.players.map(short);
  for (const [id1, id2] of [["fig-name-1", "fig-name-2"], ["leg-1", "leg-2"], ["note-1", "note-2"], ["st-1", "st-2"]]) {
    $(id1).textContent = id1.startsWith("fig") ? match.players[0] : a;
    $(id2).textContent = id2.startsWith("fig") ? match.players[1] : b;
  }
  $("spark-label").textContent = `${a}'s chance, point by point`;
  court.setMatch({ players: match.players, surface: match.surface });
  seek(Math.min(start, frames.length - 1));
  if (autoplay) { $("auto-pause").checked = false; play(); }
}

// ---------- rendering ----------
function deuceSide(f) {
  if (!f.game) return true;
  const [a, b] = f.game.split("-").map((x) => (f.tiebreak ? Number(x) : POINTS[x]));
  return (a + b) % 2 === 0;
}

function render() {
  const f = frames[pos];
  const prev = pos > 0 ? frames[pos - 1] : null;
  const story = f.final ? null : f.story;

  // Statement
  $("headline").textContent = f.final ? `${match.players[match.winner - 1]} wins` : story.headline;
  $("why").textContent = f.final ? `Final score ${match.score}.` : story.why;
  $("stakes").hidden = !story?.stakes;
  $("stakes-text").textContent = story?.stakes || "";

  renderScore(f);
  renderChance(f, prev);

  $("result").textContent = prev ? prev.story.result : "The match is about to start.";
  $("event").textContent = prev && prev.story.event ? prev.story.event : "";
  $("slider").value = pos;
  $("position").textContent = f.final ? "Match over" : `Point ${f.n} / ${frames.length - 1}`;

  drawFlow();
  renderStats();
  renderReport();
  if (!playing) court.ready({ server: f.server || 1, deuce: deuceSide(f) });
}

function renderScore(f) {
  const tv = $("tv");
  tv.replaceChildren();
  const points = f.game ? f.game.split("-") : ["", ""];
  for (const side of [0, 1]) {
    const row = el("tr");
    const name = el("td", { class: "name" });
    name.append(el("span", { class: `dot p${side + 1}` }), match.players[side]);
    name.append(el("span", { class: `ball ${!f.final && f.server === side + 1 ? "" : "off"}`, title: "Serving" }));
    row.append(name);
    for (const set of f.completed) row.append(el("td", { class: "set" }, set[side]));
    if (!f.final) {
      row.append(el("td", { class: "games" }, f.games[side]));
      row.append(el("td", { class: "points" }, points[side]));
    }
    tv.append(row);
  }
  court.setScore({ names: match.players, sets: f.sets, games: f.games, game: f.game, server: f.server, done: f.final });
}

function renderChance(f, prev) {
  const values = [f.prob, 1 - f.prob];
  for (const side of [0, 1]) {
    $(`fig-value-${side + 1}`).textContent = pct(values[side]);
    const delta = $(`fig-delta-${side + 1}`);
    delta.replaceChildren();
    if (prev) {
      const change = (side === 0 ? f.prob - prev.prob : prev.prob - f.prob) * 100;
      if (Math.abs(change) >= 0.05) {
        const up = change > 0;
        delta.append(el("span", { class: up ? "up" : "" }, `${up ? "↑" : "↓"} ${Math.abs(change).toFixed(1)}`), " pts last point");
      } else delta.textContent = "no change";
    } else delta.textContent = "before the first point";
  }
  const lead = f.prob >= 0.5 ? 0 : 1;
  const card = document.querySelector(".chance");
  card.style.setProperty("--glow-x", lead === 0 ? "22%" : "75%");
  card.style.setProperty("--glow", lead === 0 ? "rgba(51,140,237,0.22)" : "rgba(235,98,99,0.22)");
  $("odds").textContent = f.final ? "" : f.story.odds;
  drawSpark();
}

function drawSpark() {
  const box = $("spark");
  const w = box.clientWidth || 380;
  const h = box.clientHeight || 56;
  box.setAttribute("viewBox", `0 0 ${w} ${h}`);
  box.replaceChildren();
  const n = frames.length - 1;
  const x = (i) => 2 + (i / n) * (w - 8);
  const y = (p) => 3 + (1 - p) * (h - 6);
  svg(box, "line", { x1: 0, x2: w, y1: y(0.5), y2: y(0.5), stroke: "#3a3a3a", "stroke-dasharray": "3 4" });
  let d = "";
  for (let i = 0; i <= pos; i++) d += `${i ? "L" : "M"}${x(i).toFixed(1)},${y(frames[i].prob).toFixed(1)}`;
  svg(box, "path", { d: `${d}L${x(pos)},${y(0.5)}L${x(0)},${y(0.5)}Z`, fill: "rgba(51,140,237,0.10)" });
  svg(box, "path", { d, fill: "none", stroke: "var(--p1)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
  svg(box, "circle", { cx: x(pos), cy: y(frames[pos].prob), r: 4, fill: "var(--p1)", stroke: "var(--card)", "stroke-width": 2 });
}

// Match flow: a dot for every point, stacked by game. Above the line: player 1 won it.
function drawFlow() {
  const box = $("flow");
  const w = box.clientWidth || 380;
  const h = box.clientHeight || 210;
  box.setAttribute("viewBox", `0 0 ${w} ${h}`);
  box.replaceChildren();
  const top = 46; // room for set labels and the annotation
  const left = 4;
  const mid = top + (h - top - 8) / 2;
  const colW = (w - left - 4) / games.length;
  const r = Math.max(1.4, Math.min(colW * 0.36, 3.2));
  const step = 2 * r + 1;
  const room = Math.floor((mid - top - 4) / step);
  const played = pos; // frames before pos have been played

  // Set bands, alternately shaded, labelled like an annotated period.
  let start = 0;
  games.forEach((g, i) => {
    const last = i === games.length - 1 || games[i + 1].set !== g.set;
    if (!last) return;
    const x0 = left + start * colW;
    const x1 = left + (i + 1) * colW;
    if (g.set % 2 === 1) svg(box, "rect", { x: x0, y: top - 12, width: x1 - x0, height: h - top + 4, fill: "var(--band)" });
    if (games[start].start <= played) svg(box, "text", { x: x0 + 3, y: top - 2, "font-size": 9, fill: "#6b6b6b", "letter-spacing": "0.08em" }, `SET ${g.set + 1}`);
    start = i + 1;
  });
  svg(box, "line", { x1: left, x2: w - 4, y1: mid, y2: mid, stroke: "#3a3a3a" });

  const current = games.findIndex((g) => g.points.includes(pos));
  if (current >= 0) svg(box, "rect", { x: left + current * colW, y: top - 12, width: colW, height: h - top + 4, fill: "rgba(255,255,255,0.05)" });

  games.forEach((g, gi) => {
    const cx = left + (gi + 0.5) * colW;
    let up = 0;
    let down = 0;
    for (const i of g.points) {
      if (i >= played) break;
      const f = frames[i];
      const big = Boolean(f.story?.stakes) && f.story.stakes !== "Deciding point";
      const p1 = f.won === 1;
      const k = p1 ? up++ : down++;
      if (k >= room) continue;
      const cy = p1 ? mid - 3 - (k + 0.5) * step : mid + 3 + (k + 0.5) * step;
      svg(box, "circle", {
        cx, cy, r, fill: p1 ? "var(--p1)" : "var(--p2)", "fill-opacity": big ? 1 : 0.72,
        stroke: big ? "#f2f2f2" : "none", "stroke-width": big ? 1.2 : 0,
      });
    }
  });

  annotateFlow(box, { left, colW, mid, step, top, w });
}

// One editorial annotation: the latest big moment so far, with a curved arrow.
function annotateFlow(box, { left, colW, mid, step, top, w }) {
  // The final point is left out: the headline already says who won.
  const seen = (replay.moments || []).filter(
    (m) => pos > 0 && m.n <= frames[pos - 1].n && !/wins the match/.test(m.text),
  );
  if (!seen.length) return;
  const m = seen[seen.length - 1];
  const gi = games.findIndex((g) => g.points.some((i) => frames[i].n === m.n));
  if (gi < 0) return;
  const cx = left + (gi + 0.5) * colW;
  const g = games[gi];
  const p1Points = g.points.filter((i) => i < pos && frames[i].won === 1).length;
  const tipY = Math.max(top + 2, mid - 3 - p1Points * step - 4);
  const label = m.title === "Turning point" ? m.text.split(".")[0] : m.title;
  const text = label.length > 34 ? `${label.slice(0, 32)}…` : label;
  const onRight = cx < w / 2;
  const tx = onRight ? Math.min(cx + 46, w - 8) : Math.max(cx - 46, 8);
  const anchor = onRight ? "start" : "end";
  const t = svg(box, "text", { x: tx, y: 12, "text-anchor": anchor, "font-size": 11, fill: "#f2f2f2", "font-weight": 600 }, text);
  // keep the label inside the chart
  const bbox = t.getBBox?.();
  if (bbox && bbox.x < 2) t.setAttribute("x", tx + (2 - bbox.x));
  if (bbox && bbox.x + bbox.width > w - 2) t.setAttribute("x", tx - (bbox.x + bbox.width - w + 2));
  const sx = onRight ? tx - 4 : tx + 4;
  svg(box, "path", {
    d: `M${sx},10 Q${cx},8 ${cx},${tipY - 4}`, fill: "none", stroke: "#bdbdbd", "stroke-width": 1.2,
  });
  svg(box, "path", { d: `M${cx - 3.5},${tipY - 8} L${cx},${tipY - 2} L${cx + 3.5},${tipY - 8}`, fill: "none", stroke: "#bdbdbd", "stroke-width": 1.2 });
}

function flowGameAt(event) {
  const rect = $("flow").getBoundingClientRect();
  const gi = Math.floor(((event.clientX - rect.left) / rect.width) * games.length);
  return Math.max(0, Math.min(games.length - 1, gi));
}

function flowHover(event) {
  const gi = flowGameAt(event);
  const g = games[gi];
  const tip = $("flow-tip");
  if (!g || g.start >= pos) { tip.hidden = true; return; }
  const played = g.points.filter((i) => i < pos);
  const won = [0, 0];
  played.forEach((i) => won[frames[i].won - 1]++);
  const lastFrame = frames[played[played.length - 1]];
  const big = played.map((i) => frames[i].story.stakes).filter((s) => s && s !== "Deciding point");
  tip.replaceChildren(
    el("strong", {}, `Set ${g.set + 1} · ${g.tiebreak ? "Tiebreak" : `${g.games[0]}-${g.games[1]}, ${short(match.players[g.server - 1])} serving`}`),
    el("span", {}, `${short(match.players[0])} won ${won[0]}, ${short(match.players[1])} won ${won[1]}`),
  );
  if (lastFrame.story.event) tip.append(el("br"), el("span", {}, lastFrame.story.event));
  if (big.length) tip.append(el("br"), el("span", { style: "color:var(--amber)" }, `${big.length} big point${big.length > 1 ? "s" : ""}: ${big[0].toLowerCase()}`));
  tip.hidden = false;
  const rect = $("flow").getBoundingClientRect();
  const x = event.clientX - rect.left;
  tip.style.left = `${Math.min(Math.max(x - tip.offsetWidth / 2, 0), rect.width - tip.offsetWidth)}px`;
  tip.style.top = `${event.clientY - rect.top + 14}px`;
}

function renderStats() {
  const s = [0, 1].map(() => ({ aces: 0, df: 0, fsiIn: 0, fsiN: 0, w1: 0, w1N: 0, w2: 0, w2N: 0, bp: 0, bpN: 0, winners: 0, ue: 0, won: 0 }));
  let longest = 0;
  for (let i = 0; i < pos; i++) {
    const f = frames[i];
    const sv = s[f.server - 1];
    const winner = f.won - 1;
    s[winner].won++;
    if (f.rally) longest = Math.max(longest, f.rally);
    if (f.end === "ace") sv.aces++;
    if (f.end === "double_fault") sv.df++;
    if (f.fsi !== null && f.fsi !== undefined) {
      sv.fsiN++;
      if (f.fsi) { sv.fsiIn++; sv.w1N++; if (f.won === f.server) sv.w1++; }
      else { sv.w2N++; if (f.won === f.server) sv.w2++; }
    }
    if (f.end === "winner") s[winner].winners++;
    if (f.end === "unforced_error") s[1 - winner].ue++;
    const stake = f.story?.stakes || "";
    if (stake.startsWith("Break point") && f.story.stakes_holder) {
      const h = s[f.story.stakes_holder - 1];
      h.bpN++;
      if (f.won === f.story.stakes_holder) h.bp++;
    }
  }
  const share = (a, b) => (b ? `${Math.round((a / b) * 100)}%` : "–");
  const rows = [
    ["Points won", s.map((x) => x.won), "high"],
    ["Aces", s.map((x) => x.aces), "high"],
    ["Double faults", s.map((x) => x.df), "low"],
    ["First serves in", s.map((x) => share(x.fsiIn, x.fsiN)), "high", s.map((x) => (x.fsiN ? x.fsiIn / x.fsiN : null))],
    ["Won on 1st serve", s.map((x) => share(x.w1, x.w1N)), "high", s.map((x) => (x.w1N ? x.w1 / x.w1N : null))],
    ["Won on 2nd serve", s.map((x) => share(x.w2, x.w2N)), "high", s.map((x) => (x.w2N ? x.w2 / x.w2N : null))],
    ["Break points won", s.map((x) => `${x.bp}/${x.bpN}`), "high", s.map((x) => x.bp)],
    ["Winners", s.map((x) => x.winners), "high"],
    ["Unforced errors", s.map((x) => x.ue), "low"],
  ];
  const box = $("stats-rows");
  box.replaceChildren();
  for (const [label, shownValues, better, raw] of rows) {
    const values = raw || shownValues;
    const row = el("div", { class: "stat-row" });
    row.append(el("span", {}, label));
    const [a, b] = values;
    const lead = a === null || b === null || a === b ? -1 : (better === "high" ? (a > b ? 0 : 1) : (a < b ? 0 : 1));
    shownValues.forEach((v, i) => row.append(el("span", { class: i === lead ? "lead" : "" }, String(v))));
    box.append(row);
  }
  const row = el("div", { class: "stat-row" });
  row.append(el("span", {}, "Longest rally"), el("span", { class: "lead wide" }, longest ? `${longest} shots` : "–"));
  box.append(row);
}

function renderReport() {
  const body = $("report-body");
  body.replaceChildren();
  const f = frames[pos];
  if (!f.final && !$("reveal").checked) {
    body.append(el("p", { class: "locked" }, "Appears when the match ends, so it doesn't spoil the result."));
    return;
  }
  const report = replay.report;
  const review = replay.review;
  const L = short(match.players[review.loser - 1]);
  const story = el("div", { class: "report-story" });
  report.story.forEach((s) => story.append(el("p", {}, s)));
  body.append(story);

  body.append(el("h4", {}, `What would have changed it for ${L}`));
  if (report.changes.length) {
    for (const c of report.changes) {
      const card = el("div", { class: "change" });
      const text = el("div");
      text.append(el("strong", {}, `${c.text}.`), el("span", {}, c.detail));
      card.append(el("div", { class: "big" }, `+${c.extra}`), text);
      body.append(card);
    }
  } else if (review.chance_given_stats >= 0.5) {
    body.append(el("p", {}, `${L}'s serve was good enough. It was decided on the big points: break points, set points and match points.`));
  } else {
    body.append(el("p", {}, `No single serve stat would have been enough on its own: ${short(match.players[match.winner - 1])} was better across the board.`));
  }

  body.append(el("h4", {}, "Key moments"));
  const best = review.best_moment;
  const bestRow = el("div", { class: "game" });
  const bestText = el("div");
  bestText.append(el("div", {}, `${L}'s best moment: ${pct(best.chance)} to win`), el("div", { class: "sub" }, best.context));
  bestRow.append(bestText, watch(best.n));
  body.append(bestRow);
  for (const g of review.turning_points) {
    const row = el("div", { class: "game" });
    const text = el("div");
    text.append(el("div", {}, g.what.replace(match.players[0], short(match.players[0])).replace(match.players[1], short(match.players[1]))));
    text.append(el("div", { class: "sub" }, `${g.context} · ${L} ${pct(g.peak)} → ${pct(g.end)}`));
    row.append(text, watch(g.n));
    body.append(row);
  }
}

function watch(n) {
  const button = el("button", { type: "button" }, "Watch");
  button.addEventListener("click", () => { stop(); seek(n - 1); play(); });
  return button;
}

// ---------- playback ----------
function seek(i) {
  pos = Math.max(0, Math.min(frames.length - 1, i));
  render();
}

function updatePlay() {
  $("play").textContent = playing ? "Pause" : "Play";
}

function momentsAt(n, when) {
  return (replay.moments || []).filter((m) => m.n === n && m.when === when && !shown.has(`${m.n}${m.when}${m.title}`));
}

async function showMoment(m) {
  shown.add(`${m.n}${m.when}${m.title}`);
  $("moment-title").textContent = m.title;
  $("moment-text").textContent = m.text;
  $("moment").hidden = false;
  if (/championship|match point|set point|takes|breaks|wins/i.test(`${m.title} ${m.text}`)) court.cheer(1.5);
  await new Promise((resolve) => { continueMoment = resolve; });
  $("moment").hidden = true;
}

async function play() {
  if (playing) return;
  if (pos >= frames.length - 1) { seek(0); shown = new Set(); }
  playing = true;
  updatePlay();
  while (playing && pos < frames.length - 1) {
    const f = frames[pos];
    const mode = $("speed").value;
    const pause = $("auto-pause").checked;
    if (pause) for (const m of momentsAt(f.n, "before")) { await showMoment(m); if (!playing) return; }
    if (mode === "skim") await sleep(220);
    else {
      await court.playPoint({
        server: f.server, winner: f.won, rally: f.rally, end: f.end, err: f.err,
        deuce: deuceSide(f), seed: f.n,
      }, mode === "quick" ? 2.2 : 1);
      await sleep(mode === "quick" ? 120 : 350);
    }
    if (!playing) { seek(pos + 1); return; }
    if (f.story.event && mode !== "skim" && /breaks|takes|wins/.test(f.story.event)) court.cheer(1.8);
    seek(pos + 1);
    if (pause) for (const m of momentsAt(f.n, "after")) { await showMoment(m); if (!playing) return; }
  }
  playing = false;
  updatePlay();
}

function stop() {
  playing = false;
  updatePlay();
  if (continueMoment) { $("moment").hidden = true; const go = continueMoment; continueMoment = null; go(); }
}

$("play").addEventListener("click", () => (playing ? stop() : play()));
$("prev").addEventListener("click", () => { stop(); seek(pos - 1); });
$("next").addEventListener("click", () => { stop(); seek(pos + 1); });
$("slider").addEventListener("input", (e) => { stop(); seek(Number(e.target.value)); });
$("reveal").addEventListener("change", renderReport);
$("moment-go").addEventListener("click", () => { if (continueMoment) { const go = continueMoment; continueMoment = null; go(); } });
$("flow").addEventListener("pointermove", flowHover);
$("flow").addEventListener("pointerleave", () => { $("flow-tip").hidden = true; });
$("flow").addEventListener("click", (e) => {
  const g = games[flowGameAt(e)];
  if (g && g.start < pos) { stop(); seek(g.start); }
});
document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT"].includes(e.target.tagName) && e.target.type !== "checkbox") return;
  if (e.key === " ") { e.preventDefault(); playing ? stop() : play(); }
  if (e.key === "ArrowLeft") { stop(); seek(pos - 1); }
  if (e.key === "ArrowRight") { stop(); seek(pos + 1); }
  if (e.key === "Enter" && continueMoment) $("moment-go").click();
});
new ResizeObserver(() => { if (frames.length) { drawFlow(); drawSpark(); } }).observe(document.querySelector(".sidebar"));

loadIndex().catch((err) => {
  $("result").textContent = `Could not load matches: ${err.message}`;
});
