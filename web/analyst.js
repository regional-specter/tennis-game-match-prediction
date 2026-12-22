"use strict";

// ---------- state ----------
const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const DRIVER_LABELS = {
  score: () => "Score",
  strength: () => "Pre-match strength (Elo)",
  p1_serve: (m) => `${short(m.players[0])} serving so far`,
  p2_serve: (m) => `${short(m.players[1])} serving so far`,
  model: () => "Other patterns (breaks, momentum)",
};

let match = null; // replay.match
let review = null; // replay.review
let frames = []; // one per state: before each point, plus the final state
let pos = 0;
let timer = null;

const short = (name) => name.split(" ").slice(-1)[0];
const pct = (p) => `${Math.round(p * 100)}%`;
const pts = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)}`;

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---------- data ----------
async function loadIndex() {
  const res = await fetch("/api/matches");
  if (!res.ok) throw new Error(await res.text());
  const matches = await res.json();
  const select = $("match-select");
  const featured = el("optgroup", { label: "Featured" });
  const byTournament = new Map();
  for (const m of matches) {
    const label = `${m.players[0]} v ${m.players[1]} · ${m.tournament} ${m.round} · ${m.date}`;
    const option = el("option", { value: m.id }, label);
    if (m.featured) featured.append(option);
    else {
      const key = `${m.tournament} ${m.date.slice(0, 4)}`;
      if (!byTournament.has(key)) byTournament.set(key, el("optgroup", { label: key }));
      byTournament.get(key).append(option);
    }
  }
  select.append(featured, ...byTournament.values());
  const wanted = new URLSearchParams(location.search).get("match");
  document.querySelector(".sub a").href = `/${location.search}`;
  if (wanted && matches.some((m) => m.id === wanted)) select.value = wanted;
  select.addEventListener("change", () => loadMatch(select.value));
  await loadMatch(select.value);
}

function buildFrames(replay) {
  const points = replay.points;
  const out = points.map((p) => ({ ...p, completed: [] }));
  // Completed sets: whenever the set count goes up, the previous point won that set.
  let completed = [];
  for (let i = 0; i < points.length; i++) {
    if (i > 0) {
      const a = points[i - 1], b = points[i];
      if (b.sets[0] + b.sets[1] > a.sets[0] + a.sets[1]) completed = [...completed, finishSet(a)];
    }
    out[i].completed = completed;
  }
  const last = points[points.length - 1];
  const winner = replay.match.winner;
  out.push({
    n: last.n + 1, final: true, prob: winner === 1 ? 1 : 0,
    sets: [last.sets[0] + (winner === 1), last.sets[1] + (winner === 2)],
    completed: [...completed, finishSet(last)], games: null, game: null, server: null,
  });
  return out;
}

function finishSet(point) {
  const games = [...point.games];
  games[point.won - 1] += 1;
  return games;
}

async function loadMatch(id) {
  stop();
  const res = await fetch(`/api/matches/${encodeURIComponent(id)}`);
  const replay = await res.json();
  match = replay.match;
  review = replay.review;
  frames = buildFrames(replay);
  $("reveal").checked = false;
  $("slider").max = frames.length - 1;
  $("match-title").textContent = `${match.players[0]} v ${match.players[1]}`;
  $("chart-title").replaceChildren(el("span", { class: "line-key" }), `${match.players[0]} chance of winning`);
  $("hero-p1-name").textContent = match.players[0];
  $("hero-p2-name").textContent = match.players[1];
  $("toward-p2").textContent = `← toward ${short(match.players[1])}`;
  $("toward-p1").textContent = `toward ${short(match.players[0])} →`;
  $("table-view").open = false;
  const start = Number(new URLSearchParams(location.search).get("point")) || 0;
  history.replaceState(null, "", `?match=${encodeURIComponent(id)}`);
  seek(start);
}

// ---------- rendering ----------
function render() {
  const f = frames[pos];
  renderInfo(f);
  renderScoreboard(f);
  renderHero(f);
  drawChart();
  renderDrivers(f);
  renderWhatIf(f);
  renderReview(f);
  $("slider").value = pos;
  $("position").textContent = f.final ? "Match over" : `Point ${f.n} of ${frames.length - 1}`;
  if ($("table-view").open) renderTable();
}

function renderInfo(f) {
  const show = $("reveal").checked || f.final;
  const result = show ? ` · ${match.players[match.winner - 1]} won ${match.score}` : "";
  $("match-info").textContent =
    `${match.tournament} · ${match.round} · ${match.surface} · best of ${match.best_of} · ${match.date}${result}`;
}

function renderScoreboard(f) {
  const head = $("score-head");
  const body = $("score-body");
  const setCount = f.completed.length + (f.final ? 0 : 1);
  head.replaceChildren(el("th"));
  for (let s = 0; s < setCount; s++) head.append(el("th", {}, `Set ${s + 1}`));
  if (!f.final) head.append(el("th", {}, f.tiebreak ? "Tiebreak" : "Game"));

  body.replaceChildren();
  const sides = f.game ? f.game.split("-") : [];
  for (const side of [0, 1]) {
    const row = el("tr");
    const name = el("td", { class: "name" });
    name.append(el("span", { class: `swatch p${side + 1}` }), match.players[side]);
    if (!f.final) name.append(el("span", { class: `serving ${f.server === side + 1 ? "" : "off"}`, title: "Serving" }));
    row.append(name);
    for (const set of f.completed) row.append(el("td", {}, set[side]));
    if (!f.final) {
      row.append(el("td", { class: "current" }, f.games[side]));
      row.append(el("td", { class: "game" }, sides[side]));
    }
    body.append(row);
  }
}

function renderHero(f) {
  $("hero-p1").textContent = pct(f.prob);
  $("hero-p2").textContent = pct(1 - f.prob);
  if (pos === 0) {
    $("hero-delta").textContent = "Before the first point";
  } else {
    const change = f.prob - frames[pos - 1].prob;
    const prev = frames[pos - 1];
    const who = match.players[prev.won - 1];
    const leader = change >= 0 ? short(match.players[0]) : short(match.players[1]);
    $("hero-delta").textContent =
      `${short(who)} won the last point · ${pts(Math.abs(change))} pts for ${leader}`;
  }
}

// Chart geometry, shared with the hover handler.
let geom = null;

function drawChart() {
  const chart = $("chart");
  const width = chart.clientWidth || 800;
  const height = chart.clientHeight || 280;
  const m = { top: 22, right: 96, bottom: 26, left: 40 };
  const n = frames.length - 1;
  const x = (i) => m.left + (i / n) * (width - m.left - m.right);
  const y = (p) => m.top + (1 - p) * (height - m.top - m.bottom);
  geom = { x, y, m, width, height, n };
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  chart.replaceChildren();

  for (const p of [0, 0.25, 0.75, 1]) {
    chart.append(svg("line", { class: p === 0 ? "axis" : "grid", x1: m.left, x2: width - m.right, y1: y(p), y2: y(p) }));
    chart.append(svg("text", { class: "tick", x: m.left - 6, y: y(p) + 4, "text-anchor": "end" }, pct(p)));
  }
  // Set boundaries
  frames.forEach((f, i) => {
    if (i === 0 || f.final) return;
    const prev = frames[i - 1];
    if (f.sets[0] + f.sets[1] > prev.sets[0] + prev.sets[1]) {
      chart.append(svg("line", { class: "grid", x1: x(i), x2: x(i), y1: m.top, y2: height - m.bottom }));
      chart.append(svg("text", { class: "set-label", x: x(i) + 4, y: m.top - 8 }, `Set ${f.sets[0] + f.sets[1] + 1}`));
    }
  });
  chart.append(svg("text", { class: "set-label", x: x(0) + 4, y: m.top - 8 }, "Set 1"));
  // Reference: even
  chart.append(svg("line", { class: "ref", x1: m.left, x2: width - m.right, y1: y(0.5), y2: y(0.5) }));
  chart.append(svg("text", { class: "tick", x: m.left - 6, y: y(0.5) + 4, "text-anchor": "end" }, "50%"));
  chart.append(svg("text", { class: "tick", x: width - m.right + 6, y: y(0.5) + 4 }, "Even, 50%"));

  // The line, up to the current point only: no spoilers.
  const shown = frames.slice(0, pos + 1);
  const d = shown.map((f, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(f.prob).toFixed(1)}`).join("");
  chart.append(svg("path", { class: "wash", d: `${d}L${x(pos)},${y(0.5)}L${x(0)},${y(0.5)}Z` }));
  chart.append(svg("path", { class: "line", d }));
  chart.append(svg("circle", { class: "dot", cx: x(pos), cy: y(frames[pos].prob), r: 4.5 }));
  const labelY = Math.min(Math.max(y(frames[pos].prob) + 4, m.top + 4), height - m.bottom);
  const nearRef = Math.abs(y(frames[pos].prob) - y(0.5)) < 14 && pos > n * 0.9;
  if (!nearRef) {
    chart.append(svg("text", { class: "end-label", x: x(pos) + 9, y: labelY }, `${short(match.players[0])} ${pct(frames[pos].prob)}`));
  }
  chart.append(svg("text", { class: "tick", x: m.left, y: height - 6 }, "Point 1"));
  chart.append(svg("text", { class: "tick", x: width - m.right, y: height - 6, "text-anchor": "end" }, `${n}`));
  chart.append(svg("line", { id: "crosshair", class: "crosshair", x1: 0, x2: 0, y1: m.top, y2: height - m.bottom, visibility: "hidden" }));
}

function hover(event) {
  if (!geom) return;
  const rect = $("chart").getBoundingClientRect();
  const px = ((event.clientX - rect.left) / rect.width) * geom.width;
  let i = Math.round(((px - geom.m.left) / (geom.width - geom.m.left - geom.m.right)) * geom.n);
  i = Math.max(0, Math.min(pos, i)); // only played points
  const f = frames[i];
  const cross = $("crosshair");
  cross.setAttribute("x1", geom.x(i));
  cross.setAttribute("x2", geom.x(i));
  cross.setAttribute("visibility", "visible");
  const tip = $("tooltip");
  const score = f.final ? "Match over" : `Sets ${f.sets.join("-")} · games ${f.games.join("-")} · ${f.game}`;
  tip.replaceChildren(
    el("strong", {}, pct(f.prob)), ` ${short(match.players[0])}`, el("br"),
    el("span", { class: "muted" }, f.final ? score : `Point ${f.n} · ${score}`),
    el("br"), el("span", { class: "muted" }, "Click to jump here"),
  );
  tip.hidden = false;
  const left = (geom.x(i) / geom.width) * rect.width;
  tip.style.left = `${Math.min(left + 12, rect.width - tip.offsetWidth - 4)}px`;
  tip.style.top = `${(geom.y(f.prob) / geom.height) * rect.height + 10}px`;
  return i;
}

function renderDrivers(f) {
  const box = $("drivers");
  box.replaceChildren();
  document.querySelector(".axis-names").hidden = Boolean(f.final);
  if (f.final) {
    box.append(el("p", { class: "empty" }, `Match over: ${match.players[match.winner - 1]} won.`));
    $("shap").replaceChildren();
    return;
  }
  const rows = Object.entries(f.drivers).map(([key, value]) => [DRIVER_LABELS[key](match), value]);
  rows.push(["Total vs 50%", f.prob - 0.5]);
  rows.forEach(([label, value], i) => {
    const total = i === rows.length - 1;
    const row = el("div", { class: `driver${total ? " total" : ""}` });
    const track = el("div", { class: "track" });
    const width = Math.min(Math.abs(value) / 0.5, 1) * 50; // full half = 50 points
    if (Math.abs(value) >= 0.0005) {
      const toward = value >= 0 ? 0 : 1;
      track.append(el("div", {
        class: `bar p${toward + 1}`, style: `width:${width}%`,
        title: `${label}: ${pts(Math.abs(value))} pts toward ${match.players[toward]}`,
      }));
    }
    row.append(el("div", { class: "label" }, label), track, el("div", { class: "value" }, `${pts(value)}`));
    box.append(row);
  });

  const list = $("shap");
  list.replaceChildren();
  for (const [label, value] of f.shap) {
    const toward = value >= 0 ? short(match.players[0]) : short(match.players[1]);
    const item = el("li", {}, label);
    item.append(el("span", {}, `${pts(Math.abs(value))} toward ${toward}`));
    list.append(item);
  }
}

function renderWhatIf(f) {
  const box = $("what-if");
  box.replaceChildren();
  if (f.final) {
    box.append(el("p", { class: "empty" }, "Nothing left to change."));
    return;
  }
  if (!f.what_if.length) {
    box.append(el("p", { class: "empty" }, "The match is decided enough that a good day on serve would barely move it."));
    return;
  }
  for (const w of f.what_if) {
    const card = el("div", { class: "wi" });
    const who = el("div", { class: "who" });
    who.append(el("span", { class: `swatch p${w.player}` }), `${short(w.name)}: ${w.stat}`);
    const so = w.so_far === null ? "too few points so far" : `${pct(w.so_far)} so far`;
    const source = w.uplift_from === "own" ? "their own good days" : "a typical player's good days";
    const detail = el("div", { class: "detail" },
      `${pct(w.expected)} expected → ${pct(w.target)} on a good day (${so}; based on ${source})`);
    const gain = el("div", { class: "gain" });
    gain.append(el("strong", {}, `${pts(w.gain)} pts`), el("span", { class: "muted small" }, `${short(w.name)} win chance`));
    card.append(who, gain, detail);
    box.append(card);
  }
}

function jumpButton(n, text = "Jump there") {
  const button = el("button", { class: "jump", type: "button" }, text);
  button.addEventListener("click", () => { stop(); seek(n - 1); $("chart").scrollIntoView({ behavior: "smooth", block: "center" }); });
  return button;
}

function renderReview(f) {
  const body = $("review-body");
  body.replaceChildren();
  if (!f.final && !$("reveal").checked) {
    body.append(el("p", { class: "locked" }, "Finish the replay, or tick \"Show result\", to see why the match was won and lost."));
    return;
  }
  const L = review.loser;
  const loser = match.players[L - 1];
  const winner = match.players[2 - L];
  const S = short(loser);

  if (review.chance_given_stats !== undefined) {
    const chance = review.chance_given_stats;
    const text = chance >= 0.5
      ? `${loser} served well enough to win. Given both players' serve stats, the model gives ${S} a ${pct(chance)} chance. The match was lost on the big points, below.`
      : `Given how both players served, the model gives ${S} a ${pct(chance)} chance of winning this match.`;
    body.append(el("p", { class: "headline" }, text));
  }

  const best = review.best_moment;
  const peak = el("div", { class: "peak" });
  peak.append(el("span", {}, `${S}'s chance peaked at ${pct(best.chance)} (${best.context}, ${short(match.players[best.server - 1])} serving), and ${S} still lost.`));
  peak.append(jumpButton(best.n));
  body.append(peak);

  if (review.stats.length) {
    body.append(el("h4", {}, `What ${S} needed`));
    body.append(el("p", { class: "muted small" }, `One stat at a time, for the whole match, with everything else as it was.`));
    const table = el("table");
    const head = el("tr");
    for (const h of ["Stat", S, short(winner), "Needed to be favourite", "On a good day", `${S} chance then`]) head.append(el("th", {}, h));
    const thead = el("thead");
    thead.append(head);
    const tbody = el("tbody");
    for (const s of review.stats) {
      const row = el("tr");
      let needed;
      const hurts = s.good_day_chance < review.chance_given_stats - 0.0005;
      if (review.chance_given_stats >= 0.5) needed = "Already enough";
      else if (hurts) needed = `Would not help: won more behind 2nd serves`;
      else if (s.needed === null) needed = "Not enough on its own";
      else needed = `${pct(s.needed)} (${pts(s.needed - s.actual)})`;
      const neededCell = el("td", { class: "num" });
      neededCell.append(s.needed !== null && review.chance_given_stats < 0.5 ? el("strong", {}, needed) : needed);
      row.append(el("td", {}, s.stat[0].toUpperCase() + s.stat.slice(1)), el("td", { class: "num" }, pct(s.actual)),
        el("td", { class: "num" }, pct(s.opponent)), neededCell, el("td", { class: "num" }, pct(s.good_day)),
        el("td", { class: "num" }, pct(s.good_day_chance)));
      tbody.append(row);
    }
    table.append(thead, tbody);
    body.append(el("div", { class: "table-scroll" }, undefined));
    body.lastChild.append(table);
  }

  body.append(el("h4", {}, `Games that cost ${S} the most`));
  body.append(el("p", { class: "muted small" }, `Measured from ${S}'s best moment in each game to its end.`));
  const list = el("div", { class: "turning" });
  for (const g of review.turning_points) {
    const card = el("div", { class: "turn" });
    card.append(el("div", { class: "ctx" }, g.context));
    card.append(el("div", { class: "path" }, `${S} ${pct(g.peak)} → ${pct(g.end)}`));
    card.append(el("div", { class: "swing" }, `${pts(g.swing)} pts`));
    card.append(jumpButton(g.n, "Watch"));
    card.append(el("div", { class: "what" }, g.what));
    list.append(card);
  }
  body.append(list);
  body.append(el("p", { class: "muted small note" },
    `Win chances from serve stats use the Markov model: on unseen matches, whole-match serve stats pick the winner 91% of the time. "Good day" is ${S}'s actual figure plus the gap between their usual and 75th-percentile matches. These are model estimates of association, not proof of cause, and serve stats also depend on the opponent.`));
}

function renderTable() {
  const table = $("points-table");
  const head = el("tr");
  for (const h of ["Point", "Sets", "Games", "Game", "Server", `${short(match.players[0])} win %`, "Point won by"]) head.append(el("th", {}, h));
  const thead = el("thead");
  thead.append(head);
  const tbody = el("tbody");
  for (let i = 0; i <= pos; i++) {
    const f = frames[i];
    const row = el("tr", i === pos ? { class: "current" } : {});
    const cells = f.final
      ? ["End", f.sets.join("-"), "", "", "", pct(f.prob), ""]
      : [f.n, f.sets.join("-"), f.games.join("-"), f.game, short(match.players[f.server - 1]), pct(f.prob), short(match.players[f.won - 1])];
    for (const c of cells) row.append(el("td", {}, c));
    tbody.append(row);
  }
  table.replaceChildren(thead, tbody);
  table.querySelector("tr.current")?.scrollIntoView({ block: "nearest" });
}

// ---------- playback ----------
function seek(i) {
  pos = Math.max(0, Math.min(frames.length - 1, i));
  render();
  if (pos === frames.length - 1) stop();
}

function play() {
  if (pos >= frames.length - 1) seek(0);
  $("play").textContent = "Pause";
  const step = () => {
    seek(pos + 1);
    if (timer !== null) timer = setTimeout(step, Number($("speed").value));
  };
  timer = setTimeout(step, Number($("speed").value));
}

function stop() {
  clearTimeout(timer);
  timer = null;
  $("play").textContent = "Play";
}

function toggle() {
  timer === null ? play() : stop();
}

$("play").addEventListener("click", toggle);
$("first").addEventListener("click", () => { stop(); seek(0); });
$("last").addEventListener("click", () => { stop(); seek(frames.length - 1); });
$("prev").addEventListener("click", () => { stop(); seek(pos - 1); });
$("next").addEventListener("click", () => { stop(); seek(pos + 1); });
$("slider").addEventListener("input", (e) => { stop(); seek(Number(e.target.value)); });
$("reveal").addEventListener("change", () => { renderInfo(frames[pos]); renderReview(frames[pos]); });
$("table-view").addEventListener("toggle", () => { if ($("table-view").open) renderTable(); });
$("chart").addEventListener("pointermove", hover);
$("chart").addEventListener("pointerleave", () => {
  $("tooltip").hidden = true;
  $("crosshair")?.setAttribute("visibility", "hidden");
});
$("chart").addEventListener("click", (e) => { const i = hover(e); if (i !== undefined) { stop(); seek(i); } });
document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) && e.target.type !== "range") return;
  const keys = { " ": toggle, ArrowLeft: () => { stop(); seek(pos - 1); }, ArrowRight: () => { stop(); seek(pos + 1); },
    Home: () => { stop(); seek(0); }, End: () => { stop(); seek(frames.length - 1); } };
  if (keys[e.key] && e.target.type !== "range") { e.preventDefault(); keys[e.key](); }
});
new ResizeObserver(() => { if (frames.length) drawChart(); }).observe($("chart"));

loadIndex().catch((err) => {
  document.querySelector("main").replaceChildren(el("p", { class: "card" }, `Could not load matches: ${err.message}`));
});
