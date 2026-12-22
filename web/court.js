// Low-poly 3D tennis court on a floating island. Plays out each point of the replay.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

// Real court dimensions, in metres. The court's length runs along x, its width along z.
const HALF_LENGTH = 23.77 / 2;
const HALF_SINGLES = 8.23 / 2;
const HALF_DOUBLES = 10.97 / 2;
const SERVICE_LINE = 6.4; // from the net
const NET_HEIGHT = 0.914;

const SURFACES = {
  Clay: { court: 0xc8673f, surround: 0xb85b36, lines: 0xf4efe6 },
  Grass: { court: 0x6fae4c, surround: 0x5f9c40, lines: 0xf7f7f2 },
  Hard: { court: 0x2f6fb5, surround: 0x3d7d5c, lines: 0xf7f7f2 },
  Carpet: { court: 0x7a4fa0, surround: 0x5d4a7a, lines: 0xf7f7f2 },
};
const SHIRTS = [0x257de0, 0xec4647]; // player 1 blue, player 2 red: same as the sidebar

const mat = (color, extra = {}) =>
  new THREE.MeshLambertMaterial({ color, flatShading: true, ...extra });

function seeded(seed) {
  // Small deterministic random generator, so a point always plays out the same way.
  let s = (seed * 2654435761) >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function box(w, h, d, material, x = 0, y = 0, z = 0) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
  mesh.position.set(x, y, z);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function labelSprite(text, color = "#191919") {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.beginPath();
  ctx.roundRect(8, 24, 496, 80, 40);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.font = "600 48px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 256, 66);
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), depthTest: false }),
  );
  sprite.scale.set(3.4, 0.85, 1);
  sprite.renderOrder = 10;
  return sprite;
}

// ---------- players ----------
function makePlayer(shirt) {
  const group = new THREE.Group();
  const skin = mat(0xe0b08a);
  const dark = mat(0x2b2b2b);
  const white = mat(0xf2f2f2);
  const legL = box(0.22, 0.85, 0.22, dark, 0, 0.43, -0.14);
  const legR = box(0.22, 0.85, 0.22, dark, 0, 0.43, 0.14);
  const shorts = box(0.42, 0.28, 0.5, white, 0, 0.92, 0);
  const torso = box(0.38, 0.62, 0.52, mat(shirt), 0, 1.36, 0);
  const head = new THREE.Mesh(new THREE.IcosahedronGeometry(0.2, 0), skin);
  head.position.set(0, 1.86, 0);
  head.castShadow = true;
  // The racket arm pivots at the shoulder.
  const arm = new THREE.Group();
  arm.position.set(0, 1.6, 0.34);
  arm.add(box(0.14, 0.55, 0.14, skin, 0, -0.28, 0));
  const racket = new THREE.Group();
  racket.position.set(0, -0.6, 0);
  racket.add(box(0.05, 0.32, 0.05, dark, 0, -0.1, 0));
  const frame = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.025, 4, 10), mat(0x1d1d1d));
  frame.position.set(0, -0.42, 0);
  frame.rotation.y = Math.PI / 2;
  racket.add(frame);
  arm.add(racket);
  arm.rotation.x = -0.35;
  group.add(legL, legR, shorts, torso, head, arm);
  group.userData = { arm, legL, legR };
  return group;
}

export function createCourt(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 400);
  camera.position.set(-46, 44, 52);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.enablePan = false;
  controls.minZoom = 0.6;
  controls.maxZoom = 3.5;
  controls.maxPolarAngle = Math.PI * 0.42;
  controls.minPolarAngle = Math.PI * 0.12;
  controls.target.set(0, 0, 0);

  scene.add(new THREE.HemisphereLight(0xfff6e8, 0x5a6b4a, 1.6));
  const sun = new THREE.DirectionalLight(0xfff1dc, 2.2);
  sun.position.set(-30, 50, 22);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -45, right: 45, top: 40, bottom: -40, near: 1, far: 140 });
  sun.shadow.bias = -0.0005;
  scene.add(sun);

  // ---------- the island ----------
  const island = new THREE.Group();
  scene.add(island);
  const grass = box(76, 1.2, 50, mat(0x7cb55a), 0, -0.6, 0);
  island.add(grass);
  const soil = new THREE.Mesh(new THREE.BoxGeometry(76, 5, 50), mat(0x8a5a3b));
  soil.position.y = -3.7;
  island.add(soil);
  const rock = new THREE.Mesh(new THREE.BoxGeometry(72, 3, 46), mat(0x6b6b6b));
  rock.position.y = -7.4;
  island.add(rock);

  // Court surround and court, recoloured per surface.
  const surroundMat = mat(SURFACES.Clay.surround);
  const courtMat = mat(SURFACES.Clay.court);
  const lineMat = mat(SURFACES.Clay.lines);
  const surround = box(38, 0.1, 21, surroundMat, 0, 0.05, 0);
  surround.castShadow = false;
  island.add(surround);
  const court = box(HALF_LENGTH * 2 + 0.2, 0.04, HALF_DOUBLES * 2 + 0.2, courtMat, 0, 0.12, 0);
  court.castShadow = false;
  island.add(court);

  const line = (w, d, x, z) => {
    const l = box(w, 0.02, d, lineMat, x, 0.15, z);
    l.castShadow = false;
    island.add(l);
  };
  const W = 0.07;
  for (const s of [-1, 1]) {
    line(W, HALF_DOUBLES * 2, s * HALF_LENGTH, 0); // baselines
    line(HALF_LENGTH * 2, W, 0, s * HALF_DOUBLES); // doubles sidelines
    line(HALF_LENGTH * 2, W, 0, s * HALF_SINGLES); // singles sidelines
    line(W, HALF_SINGLES * 2, s * SERVICE_LINE, 0); // service lines
    line(0.3, W, s * (HALF_LENGTH - 0.15), 0); // centre marks
  }
  line(SERVICE_LINE * 2, W, 0, 0); // centre service line

  // Net: posts, a dark see-through mesh, white tape.
  const netGroup = new THREE.Group();
  for (const s of [-1, 1]) netGroup.add(box(0.12, 1.07, 0.12, mat(0x2d3b2f), 0, 0.53, s * (HALF_DOUBLES + 0.9)));
  const net = new THREE.Mesh(
    new THREE.BoxGeometry(0.03, NET_HEIGHT, (HALF_DOUBLES + 0.9) * 2),
    new THREE.MeshLambertMaterial({ color: 0x1b1b1b, transparent: true, opacity: 0.55 }),
  );
  net.position.y = NET_HEIGHT / 2 + 0.12;
  netGroup.add(net, box(0.06, 0.07, (HALF_DOUBLES + 0.9) * 2, mat(0xffffff), 0, NET_HEIGHT + 0.14, 0));
  island.add(netGroup);

  // Fence around the court: posts and green screens.
  const fenceMat = new THREE.MeshLambertMaterial({ color: 0x23472f, transparent: true, opacity: 0.7 });
  const postMat = mat(0x1f2a22);
  const fence = (length, x, z, alongX) => {
    const panel = new THREE.Mesh(new THREE.BoxGeometry(alongX ? length : 0.06, 2.6, alongX ? 0.06 : length), fenceMat);
    panel.position.set(x, 1.3, z);
    island.add(panel);
    for (let t = -length / 2; t <= length / 2 + 0.01; t += 3.8) {
      island.add(box(0.1, 2.9, 0.1, postMat, alongX ? x + t : x, 1.45, alongX ? z : z + t));
    }
  };
  fence(38, 0, 10.5, true);
  fence(21, -19, 0, false);
  fence(21, 19, 0, false);
  for (const s of [-1, 1]) fence(13, s * 12.5, -10.5, true); // gap in the middle for the stands

  // Stands with spectators along the near side.
  const stands = new THREE.Group();
  const standMat = mat(0x9aa3a8);
  for (let row = 0; row < 5; row++) {
    stands.add(box(30, 0.5, 1.2, standMat, 0, 0.25 + row * 0.55, -12 - row * 1.2));
  }
  stands.add(box(31, 0.2, 7.4, mat(0xe9e4da), 0, 6.2, -14.6)); // roof
  for (const x of [-15, 15]) stands.add(box(0.3, 6.2, 0.3, mat(0x6e767b), x, 3.1, -17.8));
  island.add(stands);

  const fanColors = [0xe5e1d8, 0x4b6584, 0xc44536, 0xf2a65a, 0x3d405b, 0x81b29a, 0xf4f1de, 0x2a9d8f];
  const fanGeo = new THREE.BoxGeometry(0.45, 0.7, 0.4);
  const fanCount = 5 * 44;
  const fans = new THREE.InstancedMesh(fanGeo, mat(0xffffff), fanCount);
  fans.castShadow = true;
  const fanBase = [];
  const rnd = seeded(7);
  const m4 = new THREE.Matrix4();
  let k = 0;
  for (let row = 0; row < 5; row++) {
    for (let i = 0; i < 44; i++, k++) {
      const pos = new THREE.Vector3(-14 + i * 0.65 + (rnd() - 0.5) * 0.1, 0.85 + row * 0.55, -12 - row * 1.2);
      pos.empty = rnd() < 0.18; // some empty seats
      fanBase.push(pos);
      m4.makeTranslation(pos.x, pos.y, pos.z);
      if (pos.empty) m4.makeScale(0, 0, 0);
      fans.setMatrixAt(k, m4);
      fans.setColorAt(k, new THREE.Color(fanColors[Math.floor(rnd() * fanColors.length)]));
    }
  }
  island.add(fans);

  // Clubhouse with a red roof, behind the far baseline.
  const house = new THREE.Group();
  house.add(box(10, 4, 8, mat(0xf1ead9), 0, 2, 0));
  const roof = new THREE.Mesh(new THREE.ConeGeometry(7.4, 3, 4), mat(0xc0392b));
  roof.position.y = 5.5;
  roof.rotation.y = Math.PI / 4;
  roof.scale.set(1, 1, 0.8);
  roof.castShadow = true;
  house.add(roof);
  for (const x of [-3, 0, 3]) house.add(box(1.4, 1.6, 0.1, mat(0x5d8ab5), x, 2.4, 4.02));
  house.position.set(-28, 0, -13);
  house.rotation.y = Math.PI / 2;
  island.add(house);

  // Trees: instanced trunks and two-tier crowns.
  const treeSpots = [];
  const treeRnd = seeded(3);
  for (let i = 0; i < 46; i++) {
    const side = i % 4;
    let x, z;
    if (side === 0) { x = -36 + treeRnd() * 72; z = -22 - treeRnd() * 2.5; }
    else if (side === 1) { x = 22 + treeRnd() * 13; z = -20 + treeRnd() * 40; }
    else if (side === 2) { x = -36 + treeRnd() * 72; z = 21 + treeRnd() * 3; }
    else { x = -36 + treeRnd() * 6; z = -6 + treeRnd() * 26; }
    if (Math.abs(x) < 20 && z < -9 && z > -20) continue; // keep the stands clear
    if (x < -22 && z < -8) continue; // and the clubhouse
    treeSpots.push([x, z, 0.8 + treeRnd() * 0.6]);
  }
  const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.25, 0.3, 1.6, 5), mat(0x6b4a2f), treeSpots.length);
  const crowns = new THREE.InstancedMesh(new THREE.ConeGeometry(1.6, 3.4, 6), mat(0x2f6b3a), treeSpots.length);
  const tops = new THREE.InstancedMesh(new THREE.ConeGeometry(1.1, 2.4, 6), mat(0x3d8048), treeSpots.length);
  treeSpots.forEach(([x, z, s], i) => {
    trunks.setMatrixAt(i, new THREE.Matrix4().compose(new THREE.Vector3(x, 0.8 * s, z), new THREE.Quaternion(), new THREE.Vector3(s, s, s)));
    crowns.setMatrixAt(i, new THREE.Matrix4().compose(new THREE.Vector3(x, 2.9 * s, z), new THREE.Quaternion(), new THREE.Vector3(s, s, s)));
    tops.setMatrixAt(i, new THREE.Matrix4().compose(new THREE.Vector3(x, 4.4 * s, z), new THREE.Quaternion(), new THREE.Vector3(s, s, s)));
  });
  for (const t of [trunks, crowns, tops]) { t.castShadow = true; island.add(t); }

  // Floodlights at the far corners (near ones would block the view of the court).
  for (const [x, z] of [[-19.5, -11], [19.5, -11]]) {
    island.add(box(0.25, 9, 0.25, mat(0x3a3f44), x, 4.5, z));
    island.add(box(1.4, 0.5, 0.8, mat(0xe8e8e8), x, 9.1, z));
  }

  // Scoreboard on two posts behind the far side, showing the live score.
  const boardCanvas = document.createElement("canvas");
  boardCanvas.width = 1024;
  boardCanvas.height = 384;
  const boardTexture = new THREE.CanvasTexture(boardCanvas);
  boardTexture.colorSpace = THREE.SRGBColorSpace;
  const board = new THREE.Group();
  board.add(box(9.2, 3.6, 0.4, mat(0x1d2b22), 0, 0, 0));
  const boardFace = new THREE.Mesh(new THREE.PlaneGeometry(8.8, 3.3), new THREE.MeshBasicMaterial({ map: boardTexture }));
  boardFace.position.z = 0.21;
  board.add(boardFace);
  for (const x of [-3.5, 3.5]) board.add(box(0.25, 5, 0.25, mat(0x3a3f44), x, -4.3, -0.1));
  board.position.set(24, 7.3, -4);
  board.rotation.y = -Math.PI / 3;
  island.add(board);

  // Players and ball.
  const players = [makePlayer(SHIRTS[0]), makePlayer(SHIRTS[1])];
  const labels = [labelSprite("Player 1"), labelSprite("Player 2")];
  players.forEach((p, i) => {
    p.scale.setScalar(1.7);
    p.position.set(i === 0 ? -HALF_LENGTH - 1 : HALF_LENGTH + 1, 0.14, 0);
    p.rotation.y = i === 0 ? 0 : Math.PI;
    labels[i].position.set(0, 2.6, 0);
    p.add(labels[i]);
    island.add(p);
  });
  // Drawn about twice real size, so it can be followed at this distance.
  const ball = new THREE.Mesh(new THREE.IcosahedronGeometry(0.32, 1), new THREE.MeshLambertMaterial({ color: 0xd8f238, emissive: 0x3a4a00 }));
  ball.castShadow = true;
  ball.visible = false;
  island.add(ball);
  const ballShadow = new THREE.Mesh(new THREE.CircleGeometry(0.3, 10), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.25 }));
  ballShadow.rotation.x = -Math.PI / 2;
  ballShadow.visible = false;
  island.add(ballShadow);

  // ---------- animation helpers ----------
  const tasks = new Set();
  let cheerUntil = 0;
  const animate = (duration, step) =>
    new Promise((resolve) => {
      const start = performance.now();
      tasks.add({ start, duration, step, resolve });
    });

  function setBall(p) {
    ball.position.copy(p);
    ballShadow.position.set(p.x, 0.16, p.z);
  }

  function face(player, target) {
    const p = players[player];
    p.rotation.y = Math.atan2(-(target.z - p.position.z), target.x - p.position.x);
  }

  function swing(player, duration) {
    const arm = players[player].userData.arm;
    return animate(duration, (t) => {
      arm.rotation.x = -0.35 - Math.sin(Math.min(t * 1.6, 1) * Math.PI) * 1.6;
    });
  }

  function run(player, to, duration) {
    const p = players[player];
    const from = p.position.clone();
    const { legL, legR } = p.userData;
    return animate(duration, (t) => {
      const e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
      p.position.lerpVectors(from, to, e);
      const stride = Math.sin(t * Math.PI * 6) * 0.5 * (from.distanceTo(to) > 0.3 ? 1 : 0);
      legL.rotation.z = stride;
      legR.rotation.z = -stride;
    });
  }

  function flight(from, to, apex, duration) {
    return animate(duration, (t) => {
      const p = new THREE.Vector3().lerpVectors(from, to, t);
      p.y = from.y + (to.y - from.y) * t + 4 * apex * t * (1 - t);
      setBall(p);
    });
  }

  // ---------- public API ----------
  const api = {};

  api.setMatch = ({ players: names, surface }) => {
    const colors = SURFACES[surface] || SURFACES.Hard;
    courtMat.color.setHex(colors.court);
    surroundMat.color.setHex(colors.surround);
    lineMat.color.setHex(colors.lines);
    names.forEach((name, i) => {
      const old = labels[i];
      const fresh = labelSprite(name.split(" ").slice(-1)[0], i === 0 ? "#1b5fae" : "#b3262a");
      fresh.position.copy(old.position);
      players[i].remove(old);
      old.material.map.dispose();
      players[i].add(fresh);
      labels[i] = fresh;
    });
  };

  api.setScore = ({ names, sets, games, game, server, done }) => {
    const ctx = boardCanvas.getContext("2d");
    ctx.fillStyle = "#14231a";
    ctx.fillRect(0, 0, 1024, 384);
    ctx.font = "600 64px ui-monospace, Menlo, monospace";
    ctx.textBaseline = "middle";
    const points = game ? game.split("-") : ["", ""];
    names.forEach((name, i) => {
      const y = 112 + i * 150;
      ctx.fillStyle = "#f6d55c";
      ctx.fillText(name.split(" ").slice(-1)[0].toUpperCase().slice(0, 10), 40, y);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(String(sets[i]), 560, y);
      ctx.fillText(done ? "" : String(games[i]), 680, y);
      ctx.fillStyle = "#7fe08a";
      ctx.fillText(done ? "" : points[i], 820, y);
      if (!done && server === i + 1) {
        ctx.fillStyle = "#d8f238";
        ctx.beginPath();
        ctx.arc(500, y, 14, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    boardTexture.needsUpdate = true;
  };

  // Where each player stands before a point. deuce: serving from the deuce court.
  api.ready = ({ server, deuce }) => {
    ball.visible = ballShadow.visible = false;
    const s = server - 1;
    const r = 1 - s;
    const sign = (i) => (i === 0 ? -1 : 1); // end of the court for player i
    const serveZ = (deuce ? 1 : -1) * 1.6 * (s === 0 ? 1 : -1);
    players[s].position.set(sign(s) * (HALF_LENGTH + 0.4), 0.14, serveZ);
    players[r].position.set(sign(r) * (HALF_LENGTH + 0.6), 0.14, -serveZ * 1.6);
    face(s, players[r].position);
    face(r, players[s].position);
  };

  /**
   * Play one point. spec: { server, winner, rally (shots incl. serve), end, err, deuce, seed }
   * speed: 1 = normal. Returns a promise that resolves when the point is over.
   */
  api.playPoint = async (spec, speed = 1) => {
    api.ready(spec);
    const rand = seeded(spec.seed || 1);
    const s = spec.server - 1;
    const sign = (i) => (i === 0 ? -1 : 1);
    let shots = spec.rally || 3;
    if (spec.end === "double_fault") shots = 0;
    // Long rallies are shown faster, so a point never takes more than ~7 seconds.
    const shotTime = Math.max(0.32, Math.min(0.62, 6 / Math.max(shots, 1))) / speed;

    ball.visible = ballShadow.visible = true;
    const hitHeight = 1.05;

    if (spec.end === "double_fault") {
      for (let i = 0; i < 2; i++) {
        const from = players[s].position.clone().setY(2.7);
        setBall(from);
        const to = new THREE.Vector3(sign(s) * 0.2, NET_HEIGHT * 0.7, from.z * -0.5);
        await Promise.all([swing(s, shotTime * 0.7), flight(from, to, 0.3, shotTime)]);
        await flight(to, to.clone().setY(0.2), 0, shotTime * 0.4);
      }
      return api.celebrate(1 - s, speed);
    }

    let hitter = s;
    for (let i = 0; i < shots; i++) {
      const receiver = 1 - hitter;
      const last = i === shots - 1;
      const from = players[hitter].position.clone().setY(i === 0 ? 2.7 : hitHeight);
      if (i === 0) setBall(from);
      // Where the ball lands in the receiver's half.
      let land;
      if (i === 0) {
        const boxZ = -Math.sign(players[s].position.z || 1) * (0.8 + rand() * 2.8);
        land = new THREE.Vector3(sign(receiver) * (2 + rand() * (SERVICE_LINE - 2.5)), 0.17, boxZ);
      } else {
        land = new THREE.Vector3(sign(receiver) * (3 + rand() * 8), 0.17, (rand() * 2 - 1) * (HALF_SINGLES - 0.6));
      }
      const error = last && (spec.end === "unforced_error" || spec.end === "forced_error");
      if (error) {
        if (spec.err === "into the net") land = new THREE.Vector3(sign(hitter) * 0.15, NET_HEIGHT * 0.6, land.z * 0.5);
        else if (spec.err === "wide") land.z = Math.sign(land.z || 1) * (HALF_SINGLES + 0.6 + rand());
        else land.x = sign(receiver) * (HALF_LENGTH + 0.6 + rand() * 1.2);
      }
      face(hitter, land);
      const apex = i === 0 ? 0.25 : 1 + rand() * 0.8;
      const toLand = flight(from, land, apex, shotTime * 0.62);
      // The receiver runs towards where they will meet the ball.
      const meet = land.clone().setY(0.14);
      meet.x += sign(receiver) * (2 + rand() * 1.5);
      meet.x = Math.sign(meet.x) * Math.min(Math.abs(meet.x), HALF_LENGTH + 2.5);
      meet.z = Math.max(-HALF_DOUBLES - 1, Math.min(HALF_DOUBLES + 1, meet.z + (rand() - 0.5)));
      const winnerShot = last && !error;
      const chase = winnerShot ? meet.clone().lerp(players[receiver].position, 0.55) : meet;
      await Promise.all([swing(hitter, shotTime * 0.6), toLand, run(receiver, chase, shotTime)]);
      if (error && spec.err === "into the net") {
        await flight(land, land.clone().setY(0.2).setX(land.x * 2), 0.05, shotTime * 0.3);
        break;
      }
      if (winnerShot || error) {
        // Bounces away past the receiver.
        const away = land.clone().add(new THREE.Vector3(sign(receiver) * 7, 0, land.z * 0.4));
        away.x = Math.sign(away.x) * Math.min(Math.abs(away.x), 18.5);
        await flight(land, away.setY(0.17), 0.9, shotTime * 0.7);
        break;
      }
      // Bounce up to the receiver's racket, and they hit it next.
      const contact = players[receiver].position.clone().setY(hitHeight);
      await flight(land, contact, 0.6, shotTime * 0.38);
      hitter = receiver;
    }
    return api.celebrate(spec.winner - 1, speed);
  };

  api.celebrate = async (player, speed = 1) => {
    const p = players[player];
    const arm = p.userData.arm;
    await animate(0.5 / speed, (t) => {
      arm.rotation.x = -0.35 - Math.sin(t * Math.PI) * 2.6;
      p.position.y = 0.14 + Math.sin(t * Math.PI) * 0.25;
    });
    p.position.y = 0.14;
    ball.visible = ballShadow.visible = false;
  };

  api.cheer = (seconds = 2) => {
    cheerUntil = performance.now() + seconds * 1000;
  };

  api.resize = () => {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    const viewHeight = 56;
    const aspect = w / h;
    camera.left = (-viewHeight * aspect) / 2;
    camera.right = (viewHeight * aspect) / 2;
    camera.top = viewHeight / 2 - 1;
    camera.bottom = -viewHeight / 2 - 1;
    camera.zoom = aspect < 1 ? 0.75 : 1;
    camera.updateProjectionMatrix();
  };

  // ---------- render loop ----------
  function frame(now) {
    for (const task of [...tasks]) {
      const t = Math.min((now - task.start) / (task.duration * 1000), 1);
      task.step(t);
      if (t >= 1) {
        tasks.delete(task);
        task.resolve();
      }
    }
    if (now < cheerUntil || fans.userData.jumping) {
      const jumping = now < cheerUntil;
      fans.userData.jumping = jumping;
      fanBase.forEach((base, i) => {
        const hop = jumping ? Math.abs(Math.sin(now / 140 + i * 1.7)) * 0.35 : 0;
        if (base.empty) m4.makeScale(0, 0, 0);
        else m4.makeTranslation(base.x, base.y + hop, base.z);
        fans.setMatrixAt(i, m4);
      });
      fans.instanceMatrix.needsUpdate = true;
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  api.resize();
  new ResizeObserver(api.resize).observe(canvas);
  api.ready({ server: 1, deuce: true });
  requestAnimationFrame(frame);
  return api;
}
