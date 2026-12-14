// Желейка в 3D: мягкое тело на shape matching (Мюллер и др.), без библиотек физики.
// Колокол строится как тело вращения; вершины меша — частицы софт-тела, форма держится
// жёстким преобразованием (поворот + перенос) с полярным разложением 3x3.

import * as THREE from './vendor/three.module.js';

const GRAVITY = -22.0;          // м/с^2 в единицах сцены
const DT = 1 / 240;
const SUBSTEPS = 4;
const ALPHA = 0.22;             // жёсткость формы за кадр
const FLOOR_Y = 0.0;
const RESTITUTION = 0.16;
const FRICTION = 0.82;
const AIR_DAMP = 0.9985;

const PALETTES = [
  0xe8791f, 0x56a08a, 0x5fb0d2, 0xb07ac4, 0xce5860, 0xb0be54,
];

// ---- геометрия колокола ---------------------------------------------------
function bellProfile(M = 16, R = 1.0, H = 0.78, squash = 0.42, flare = 0.12) {
  const pts = [];
  for (let i = 0; i <= M; i++) {
    const th = Math.PI / 2 - (Math.PI * i) / M;      // от низа (π/2) к верху (-π/2)
    const s = Math.sin(th);
    const x = Math.cos(th) * R * (1 + flare * Math.max(s, 0));
    const yScreen = s > 0 ? s * H * squash : s * H;
    pts.push([Math.max(x, 1e-4), -yScreen]);          // экранный y вниз -> вверх
  }
  return pts;
}

function buildBell() {
  const SEG = 40, M = 16;
  const profile = bellProfile(M);
  const pos = [];
  for (let i = 0; i < profile.length; i++) {
    const [r, y] = profile[i];
    for (let j = 0; j < SEG; j++) {
      const phi = (j / SEG) * Math.PI * 2;
      pos.push(r * Math.cos(phi), y, r * Math.sin(phi));
    }
  }
  const idx = [];
  for (let i = 0; i < profile.length - 1; i++) {
    for (let j = 0; j < SEG; j++) {
      const j2 = (j + 1) % SEG;
      const a = i * SEG + j, b = i * SEG + j2;
      const c = (i + 1) * SEG + j, d = (i + 1) * SEG + j2;
      idx.push(a, c, b, b, c, d);
    }
  }
  return { positions: new Float32Array(pos), indices: new Uint16Array(idx) };
}

// ---- полярное разложение 3x3 (Джейкоби-итерации) --------------------------
function polar3(m) {
  // m: array(9), row-major. R <- (R + R^-T)/2, несколько итераций.
  let R = m.slice();
  for (let it = 0; it < 12; it++) {
    const a = R[0], b = R[1], c = R[2], d = R[3], e = R[4], f = R[5], g = R[6], h = R[7], k = R[8];
    const det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
    if (Math.abs(det) < 1e-9) break;
    const id = 1 / det;
    // обратная матрица
    const i0 = (e * k - f * h), i1 = -(b * k - c * h), i2 = (b * f - c * e);
    const i3 = -(d * k - f * g), i4 = (a * k - c * g), i5 = -(a * f - c * d);
    const i6 = (d * h - e * g), i7 = -(a * h - b * g), i8 = (a * e - b * d);
    // обратная транспонированная
    const t = [i0 * id, i3 * id, i6 * id, i1 * id, i4 * id, i7 * id, i2 * id, i5 * id, i8 * id];
    for (let z = 0; z < 9; z++) R[z] = 0.5 * (R[z] + t[z]);
  }
  return R;
}

// ---- мягкое тело ----------------------------------------------------------
class Jelly {
  constructor(center, color, scale = 1.0) {
    const { positions, indices } = buildBell();
    this.n = positions.length / 3;
    this.color = color;
    this.rest = new Float32Array(positions);           // покой (центр в нуле)
    this.pos = new Float32Array(positions);
    this.prev = new Float32Array(positions);
    this.vel = new Float32Array(this.n * 3);

    // центруем форму и масштабируем
    let mx = 0, my = 0, mz = 0;
    for (let i = 0; i < this.n; i++) { mx += this.rest[i * 3]; my += this.rest[i * 3 + 1]; mz += this.rest[i * 3 + 2]; }
    mx /= this.n; my /= this.n; mz /= this.n;
    for (let i = 0; i < this.n; i++) {
      this.rest[i * 3] = (this.rest[i * 3] - mx) * scale;
      this.rest[i * 3 + 1] = (this.rest[i * 3 + 1] - my) * scale;
      this.rest[i * 3 + 2] = (this.rest[i * 3 + 2] - mz) * scale;
      this.pos[i * 3] = this.rest[i * 3] + center.x;
      this.pos[i * 3 + 1] = this.rest[i * 3 + 1] + center.y;
      this.pos[i * 3 + 2] = this.rest[i * 3 + 2] + center.z;
    }
    this.prev.set(this.pos);
    this.scale = scale;

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    geom.setIndex(new THREE.BufferAttribute(indices, 1));
    geom.computeVertexNormals();
    this.geom = geom;

    const mat = new THREE.MeshPhysicalMaterial({
      color, roughness: 0.28, metalness: 0.0, clearcoat: 0.85, clearcoatRoughness: 0.25,
      sheen: 0.4, sheenColor: new THREE.Color(0xffffff), flatShading: false,
    });
    this.mesh = new THREE.Mesh(geom, mat);
    this.mat = mat;
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.grab = -1;
    this.grabTarget = new THREE.Vector3();
    this.blink = 0;
    this.blinkTimer = 1.0 + Math.random() * 3.0;
    this.alive = true;
    this.hopTimer = 1.0 + Math.random() * 3.0;
    this.up = new THREE.Vector3(0, 1, 0);   // «голова» в мировых координатах
    this.headT = 0;                          // сколько секунд стоит на голове
    this.slapCd = 0; this.flash = 0; this.slap = 0;
    this.flips = 0; this.Rprev = null;
    this.landT = -9; this.wasGrounded = true; this.jumpCd = 0; this.bhop = 0;

    // глаза: две вершины на передней верхней части меша
    this.eyeIdx = [this._nearestVertex(-0.30, 0.10, 0.95), this._nearestVertex(0.30, 0.10, 0.95)];
    const eyeGeo = new THREE.SphereGeometry(0.075 * scale, 16, 12);
    const eyeMat = new THREE.MeshStandardMaterial({ color: 0x08090b, roughness: 0.28 });
    this.eyes = this.eyeIdx.map(() => {
      const m = new THREE.Mesh(eyeGeo, eyeMat);
      m.scale.set(1, 1.3, 0.5);
      m.castShadow = false;
      return m;
    });
    // блик в глазу
    const glintGeo = new THREE.SphereGeometry(0.02 * scale, 8, 6);
    const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.glints = this.eyeIdx.map(() => {
      const g = new THREE.Mesh(glintGeo, glintMat);
      return g;
    });
    this.eyeGroup = new THREE.Group();
    this.eyeGroup.add(...this.eyes);
    this.eyeGroup.add(...this.glints);
    this.eyeMatColor = color;
    this._makeAntennae(scale);

    // лапки: два бугорка внизу по бокам
    this.pawIdx = [this._nearestVertex(-0.88, -0.35, 0.30), this._nearestVertex(0.88, -0.35, 0.30)];
    const pawGeo = new THREE.SphereGeometry(0.115 * scale, 14, 10);
    const pawMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(color).multiplyScalar(0.82),
      roughness: 0.3, metalness: 0.0, clearcoat: 0.85, clearcoatRoughness: 0.25,
    });
    this.paws = this.pawIdx.map(() => {
      const m = new THREE.Mesh(pawGeo, pawMat);
      m.scale.set(1.0, 0.55, 1.75);
      m.castShadow = true;
      return m;
    });
    this.eyeGroup.add(...this.paws);
  }

  _nearestVertex(dx, dy, dz) {
    const c = this.centroid();
    let best = 0, bd = Infinity;
    const target = new THREE.Vector3(dx, dy, dz).normalize().multiplyScalar(0.6 * this.scale);
    for (let i = 0; i < this.n; i++) {
      const vx = this.pos[i * 3] - c.x, vy = this.pos[i * 3 + 1] - c.y, vz = this.pos[i * 3 + 2] - c.z;
      const d = (vx - target.x) ** 2 + (vy - target.y) ** 2 + (vz - target.z) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }

  updateEyes(dt = 0, look = null) {
    const c = this.centroid();
    // красная вспышка после наказания
    if (this.flash > 0) {
      this.flash = Math.max(0, this.flash - dt * 4);
      this.mat.emissive.setRGB(0.9 * this.flash, 0.12 * this.flash, 0);
    }
    // моргание
    this.blinkTimer -= dt;
    if (this.blinkTimer <= 0 && this.blink <= 0) {
      this.blink = 0.13;
      this.blinkTimer = 2.0 + Math.random() * 4.0;
    }
    if (this.blink > 0) this.blink = Math.max(0, this.blink - dt);
    const lid = this.blink > 0 ? 0.12 : 1.0;

    // куда смотрит: на курсор, если он рядом
    let lookOff = new THREE.Vector3();
    if (look) {
      lookOff.copy(look).sub(c);
      if (lookOff.length() > 0.01) lookOff.normalize().multiplyScalar(0.045 * this.scale);
    }
    for (let k = 0; k < 2; k++) {
      const i = this.eyeIdx[k] * 3;
      const e = this.eyes[k];
      const vx = this.pos[i], vy = this.pos[i + 1], vz = this.pos[i + 2];
      const dir = new THREE.Vector3(vx - c.x, vy - c.y, vz - c.z).normalize();
      e.position.set(vx + dir.x * 0.02 + lookOff.x, vy + dir.y * 0.02 + lookOff.y, vz + dir.z * 0.02 + lookOff.z);
      e.scale.set(1, 1.3 * lid, 0.5);
      const g = this.glints[k];
      g.position.set(e.position.x + 0.022, e.position.y + 0.03 * lid, e.position.z + 0.045);
      g.visible = lid > 0.5;
    }
    // лапки: в системе координат тела — «вперёд» туда же, куда смотрят глаза
    const e0 = this.eyeIdx[0] * 3, e1 = this.eyeIdx[1] * 3;
    let fx = (this.pos[e0] + this.pos[e1]) * 0.5 - c.x;
    let fz = (this.pos[e0 + 2] + this.pos[e1 + 2]) * 0.5 - c.z;
    const fl = Math.hypot(fx, fz) || 1;
    fx /= fl; fz /= fl;
    if (!this.facing) this.facing = new THREE.Vector3();
    this.facing.set(fx, 0, fz);
    const rx = -fz, rz = fx;      // поперёк (вправо)
    let minF = 1e9, maxF = -1e9, minR = 1e9, maxR = -1e9, minY = 1e9;
    for (let i = 0; i < this.n; i++) {
      const k = i * 3;
      const dx = this.pos[k] - c.x, dz = this.pos[k + 2] - c.z;
      const pf = dx * fx + dz * fz, pr = dx * rx + dz * rz;
      if (pf < minF) minF = pf; if (pf > maxF) maxF = pf;
      if (pr < minR) minR = pr; if (pr > maxR) maxR = pr;
      if (this.pos[k + 1] < minY) minY = this.pos[k + 1];
    }
    const halfR = (maxR - minR) * 0.5;
    const pawY = Math.max(minY + 0.03 * this.scale, 0.03 * this.scale);
    const pawF = maxF * 0.5;
    const yaw = Math.atan2(fx, fz);
    for (let k = 0; k < 2; k++) {
      const side = k === 0 ? -1 : 1;
      const pr = side * (halfR + 0.05 * this.scale);
      const px = c.x + rx * pr + fx * pawF;
      const pz = c.z + rz * pr + fz * pawF;
      const m = this.paws[k];
      m.position.set(px, pawY, pz);
      m.rotation.y = yaw;
    }
  }

  _makeAntennae(scale) {
    const topL = this._nearestVertex(-0.22, 0.95, 0.05);
    const topR = this._nearestVertex(0.22, 0.95, 0.05);
    const SEG = 5, LEN = 0.16 * scale;
    const sphereGeo = new THREE.SphereGeometry(0.028 * scale, 8, 6);
    const mat = new THREE.MeshStandardMaterial({ color: this.eyeMatColor, roughness: 0.4 });
    this.antennae = [];
    for (const anchor of [topL, topR]) {
      const pts = [];
      for (let i = 1; i <= SEG; i++) pts.push(new THREE.Vector3(0, LEN * i, 0));
      const meshes = pts.map((_, i) => {
        const m = new THREE.Mesh(sphereGeo, mat);
        if (i === SEG - 1) m.scale.setScalar(1.5);
        m.castShadow = false;
        return m;
      });
      this.antennae.push({ anchor, pts, prev: pts.map(v => v.clone()), meshes, len: LEN });
      this.eyeGroup.add(...meshes);
    }
  }

  updateAntennae(dt) {
    for (const a of this.antennae) {
      const k = a.anchor * 3;
      const base = new THREE.Vector3(this.pos[k], this.pos[k + 1], this.pos[k + 2]);
      for (let i = 0; i < a.pts.length; i++) {
        const p = a.pts[i];
        const v = p.clone().sub(a.prev[i]).multiplyScalar(0.9);
        a.prev[i].copy(p);
        p.add(v);
        p.y -= 5.0 * dt * dt;               // лёгкая гравитация (в единицах пути)
      }
      a.pts[0].copy(base).add(new THREE.Vector3(0, 0.04, 0));
      for (let it = 0; it < 3; it++) {
        for (let i = 1; i < a.pts.length; i++) {
          const prevP = a.pts[i - 1], cur = a.pts[i];
          const d = cur.clone().sub(prevP);
          const ln = d.length() || 1e-6;
          d.multiplyScalar(a.len / ln);
          cur.copy(prevP).add(d);
        }
      }
      // тянем цепочку вверх от основания (иначе висит как верёвка)
      const c = this.centroid();
      const up = base.clone().sub(c);
      up.y = Math.abs(up.y) + 0.2;
      up.normalize();
      for (let i = 1; i < a.pts.length; i++) {
        const goal = base.clone().addScaledVector(up, 0.04 + a.len * i);
        a.pts[i].lerp(goal, 0.22);
      }
      for (let i = 0; i < a.pts.length; i++) a.meshes[i].position.copy(a.pts[i]);
    }
  }

  avgVel(out = new THREE.Vector3()) {
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < this.n * 3; i += 3) { x += this.vel[i]; y += this.vel[i + 1]; z += this.vel[i + 2]; }
    return out.set(x / this.n, y / this.n, z / this.n);
  }

  centroid(out = new THREE.Vector3()) {
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < this.n; i++) { x += this.pos[i * 3]; y += this.pos[i * 3 + 1]; z += this.pos[i * 3 + 2]; }
    return out.set(x / this.n, y / this.n, z / this.n);
  }

  radius() {
    const c = this.centroid();
    let r2 = 0;
    for (let i = 0; i < this.n; i++) {
      const dx = this.pos[i * 3] - c.x, dy = this.pos[i * 3 + 1] - c.y, dz = this.pos[i * 3 + 2] - c.z;
      r2 = Math.max(r2, dx * dx + dy * dy + dz * dz);
    }
    return Math.sqrt(r2) * 0.8;
  }

  grounded(eps = 0.06) {
    let n = 0;
    for (let i = 0; i < this.n; i++) if (this.pos[i * 3 + 1] < eps) n++;
    return n >= 3;
  }

  step(dt) {
    const { pos, vel, n } = this;
    // интегрирование
    for (let i = 0; i < n; i++) {
      const k = i * 3;
      vel[k + 1] += GRAVITY * dt;
      vel[k] *= AIR_DAMP; vel[k + 1] *= AIR_DAMP; vel[k + 2] *= AIR_DAMP;
      pos[k] += vel[k] * dt;
      pos[k + 1] += vel[k + 1] * dt;
      pos[k + 2] += vel[k + 2] * dt;
    }
    this.collide();
  }

  shapeMatch() {
    const { pos, rest, n } = this;
    const GRAB_W = 1.0;   // захват тянет тело целиком, а не одну вершину (см. frame)
    let cx = 0, cy = 0, cz = 0, wsum = 0;
    for (let i = 0; i < n; i++) {
      const w = i === this.grab ? GRAB_W : 1.0;
      const k = i * 3;
      cx += pos[k] * w; cy += pos[k + 1] * w; cz += pos[k + 2] * w;
      wsum += w;
    }
    cx /= wsum; cy /= wsum; cz /= wsum;

    // A = Σ w * (pos - c) * rest^T
    const A = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const w = i === this.grab ? GRAB_W : 1.0;
      const k = i * 3;
      const px = (pos[k] - cx) * w, py = (pos[k + 1] - cy) * w, pz = (pos[k + 2] - cz) * w;
      const rx = rest[k], ry = rest[k + 1], rz = rest[k + 2];
      A[0] += px * rx; A[1] += px * ry; A[2] += px * rz;
      A[3] += py * rx; A[4] += py * ry; A[5] += py * rz;
      A[6] += pz * rx; A[7] += pz * ry; A[8] += pz * rz;
    }
    let R = polar3(A);
    // отражённое тело (det<0) = «вывернутое наизнанку»: цель-поворот не берём,
    // держим прошлый нормальный поворот, пока форма не расправится
    const detR = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
    if (detR < 0) {
      this.flips = (this.flips || 0) + 1;
      if (this.Rprev) R = this.Rprev;
    } else {
      this.Rprev = R.slice();
    }
    this.up.set(R[1], R[4], R[7]);   // R * (0,1,0) — куда смотрит верх колокола

    for (let i = 0; i < n; i++) {
      const k = i * 3;
      const rx = rest[k], ry = rest[k + 1], rz = rest[k + 2];
      const gx = R[0] * rx + R[1] * ry + R[2] * rz + cx;
      const gy = R[3] * rx + R[4] * ry + R[5] * rz + cy;
      const gz = R[6] * rx + R[7] * ry + R[8] * rz + cz;
      const a = ALPHA;
      pos[k] += a * (gx - pos[k]);
      pos[k + 1] += a * (gy - pos[k + 1]);
      pos[k + 2] += a * (gz - pos[k + 2]);
    }
  }

  collide() {
    const { pos, vel, n } = this;
    for (let i = 0; i < n; i++) {
      const k = i * 3;
      if (pos[k + 1] < FLOOR_Y) {
        pos[k + 1] = FLOOR_Y;
        if (vel[k + 1] < 0) vel[k + 1] = -vel[k + 1] * RESTITUTION;
        vel[k] *= FRICTION; vel[k + 2] *= FRICTION;
      }
    }
  }

  frame(dt) {
    this.prev.set(this.pos);
    this.updateAntennae(dt);
    for (let s = 0; s < SUBSTEPS; s++) this.step(dt / SUBSTEPS);
    this.shapeMatch();
    if (this.grab >= 0) {
      // тянем всё тело к курсору: сдвиг = (цель - схваченная вершина) * 0.25
      const k = this.grab * 3;
      const dx = (this.grabTarget.x - this.pos[k]) * 0.25;
      const dy = (this.grabTarget.y - this.pos[k + 1]) * 0.25;
      const dz = (this.grabTarget.z - this.pos[k + 2]) * 0.25;
      for (let i = 0; i < this.n * 3; i += 3) {
        this.pos[i] += dx; this.pos[i + 1] += dy; this.pos[i + 2] += dz;
      }
    }
    for (let i = 0; i < this.n * 3; i++) {
      this.vel[i] = (this.pos[i] - this.prev[i]) / dt;
    }
    if (this.grab >= 0) for (let i = 0; i < this.n * 3; i++) this.vel[i] *= 0.5;
    this.collide();
    this.geom.attributes.position.needsUpdate = true;
    this.geom.computeVertexNormals();
    this.geom.computeBoundingSphere();
    this.updateEyes(dt, window.__mouseWorld || null);
  }
}

// ---- сцена ----------------------------------------------------------------
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111820);
scene.fog = new THREE.Fog(0x111820, 18, 40);

const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 100);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

scene.add(new THREE.HemisphereLight(0xbfd6ff, 0x2a2118, 0.75));
const sun = new THREE.DirectionalLight(0xfff2dd, 2.6);
sun.position.set(5, 9, 6);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -10; sun.shadow.camera.right = 10;
sun.shadow.camera.top = 10; sun.shadow.camera.bottom = -10;
sun.shadow.bias = -0.0005;
sun.shadow.radius = 3;
scene.add(sun);
const rim = new THREE.DirectionalLight(0x88bbff, 0.9);
rim.position.set(-6, 4, -7);
scene.add(rim);

const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(60, 60),
  new THREE.MeshStandardMaterial({ color: 0x4d5964, roughness: 0.9 })
);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

const grid = new THREE.GridHelper(60, 60, 0x8195a8, 0x63707d);
grid.position.y = 0.001;
scene.add(grid);

// ---- камера: орбита мышью -----------------------------------------------
const orbit = { theta: 0.45, phi: 1.25, dist: 8, target: new THREE.Vector3(0, 0.9, 0) };
function updateCamera() {
  const r = orbit.dist;
  camera.position.set(
    orbit.target.x + r * Math.sin(orbit.phi) * Math.sin(orbit.theta),
    orbit.target.y + r * Math.cos(orbit.phi),
    orbit.target.z + r * Math.sin(orbit.phi) * Math.cos(orbit.theta)
  );
  camera.lookAt(orbit.target);
}
updateCamera();

// ---- желейки -------------------------------------------------------------
const jellies = [];
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const dragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
const tmp = new THREE.Vector3();

function addJelly(x = 0, y = 3.2, z = 0, scale = 1.0, color = null) {
  if (jellies.length >= 12) return null;
  if (color === null) color = PALETTES[jellies.length % PALETTES.length];
  const j = new Jelly(new THREE.Vector3(x, y + 0.8 * scale, z), color, 0.55 * scale);
  jellies.push(j);
  scene.add(j.mesh);
  scene.add(j.eyeGroup);
  return j;
}
addJelly(0, 2.2, 0, 1.25);
addJelly(2.1, 3.0, 0.5, 0.95);
addJelly(-2.0, 2.8, -0.4, 0.85);

function setPointer(ev) {
  pointer.x = (ev.clientX / innerWidth) * 2 - 1;
  pointer.y = -(ev.clientY / innerHeight) * 2 + 1;
}

let dragging = null;        // желе, которое тащим
let orbiting = false;
let last = { x: 0, y: 0 };

renderer.domElement.addEventListener('pointerdown', (ev) => {
  setPointer(ev);
  last = { x: ev.clientX, y: ev.clientY };
  if (document.pointerLockElement === renderer.domElement) return;   // мышь захвачена — клики не для сцены
  if (ev.button === 0 && mode === 'play' && firstPerson) {
    orbiting = true;      // запасной вариант, если pointer lock не дадут
    renderer.domElement.requestPointerLock();   // клик — захватить мышь и рулить взглядом
    return;
  }
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObjects(jellies.map(j => j.mesh), false)[0];
  if (ev.button === 0 && hit) {
    const j = jellies.find(x => x.mesh === hit.object);
    if (mode === 'play' && j === player) return;   // себя таскать нельзя
    // ближайшая вершина к точке попадания
    let best = 0, bd = Infinity;
    const p = hit.point;
    for (let i = 0; i < j.n; i++) {
      const dx = j.pos[i * 3] - p.x, dy = j.pos[i * 3 + 1] - p.y, dz = j.pos[i * 3 + 2] - p.z;
      const d = dx * dx + dy * dy + dz * dz;
      if (d < bd) { bd = d; best = i; }
    }
    j.grab = best;
    dragPlane.setFromNormalAndCoplanarPoint(
      camera.getWorldDirection(tmp).clone().negate(), hit.point
    );
    raycaster.ray.intersectPlane(dragPlane, j.grabTarget);
    dragging = j;
  } else if (ev.button === 0) {
    raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), tmp);
    if (tmp && Math.abs(tmp.x) < 12 && Math.abs(tmp.z) < 12) addJelly(tmp.x, 3.5, tmp.z, 0.8 + Math.random() * 0.6);
  } else {
    orbiting = true;
  }
});

renderer.domElement.addEventListener('pointermove', (ev) => {
  setPointer(ev);
  // точка под курсором на плоскости y = 0.6 — туда и смотрят
  raycaster.setFromCamera(pointer, camera);
  const hp = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.6), hp)) {
    window.__mouseWorld = hp;
  }
  if (dragging) {
    raycaster.setFromCamera(pointer, camera);
    raycaster.ray.intersectPlane(dragPlane, tmp);
    if (tmp) dragging.grabTarget.copy(tmp);
  } else if (orbiting) {
    if (mode === 'play' && firstPerson && player) {
      rotatePlayerY(player, -(ev.clientX - last.x) * 0.006);   // тянем вправо — поворачиваемся вправо
      orbit.phi = Math.min(Math.max(orbit.phi - (ev.clientY - last.y) * 0.004, 0.7), 1.65);
      last = { x: ev.clientX, y: ev.clientY };
    } else {
      orbit.theta -= (ev.clientX - last.x) * 0.005;
      orbit.phi = Math.min(Math.max(orbit.phi - (ev.clientY - last.y) * 0.004, 0.35), (mode === 'play' && firstPerson) ? 1.68 : 1.45);
      last = { x: ev.clientX, y: ev.clientY };
      updateCamera();
    }
  }
});

addEventListener('pointerup', () => {
  if (dragging) { dragging.grab = -1; dragging = null; }
  orbiting = false;
});

// мышь в захвате (first person «за желейку»): движение мыши = поворот тела и наклон
addEventListener('mousemove', (ev) => {
  if (document.pointerLockElement !== renderer.domElement) return;
  if (mode !== 'play' || !firstPerson || !player) return;
  rotatePlayerY(player, -(ev.movementX || 0) * 0.0024);
  orbit.phi = Math.min(Math.max(orbit.phi - (ev.movementY || 0) * 0.002, 0.7), 1.65);
});
document.addEventListener('pointerlockchange', () => { if (mode === 'play') updateHud(); });

addEventListener('wheel', (ev) => {
  orbit.dist = Math.min(Math.max(orbit.dist + ev.deltaY * 0.006, 5), 26);
  updateCamera();
}, { passive: true });

addEventListener('keydown', (ev) => {
  keys.add(ev.code);
  if (ev.code === 'Space') {
    ev.preventDefault();
    if (ev.repeat) return;
    if (mode === 'play' && player) {
      if (player.jumpCd <= 0) playerJump();
    } else {
      for (const j of jellies) if (j.grounded()) for (let i = 0; i < j.n; i++) j.vel[i * 3 + 1] += 7.5;
    }
  } else if (ev.key === 'm' || ev.key === 'M') {
    switchMode(MODES[(MODES.indexOf(mode) + 1) % MODES.length]);
  } else if ((ev.key === 'v' || ev.key === 'V') && mode === 'play') {
    firstPerson = !firstPerson;
    if (!firstPerson && document.pointerLockElement) document.exitPointerLock();
    applyView();
    if (!firstPerson) orbit.dist = 6.5;
    else orbit.phi = Math.max(orbit.phi, 1.45);
    if (player && player.facing) orbit.theta = Math.atan2(-player.facing.x, -player.facing.z);
    updateHud();
  } else if (ev.key === 'r' || ev.key === 'R') {
    restartRound();
  } else if (ev.key === '1') { addToy('ball', pointerWorldXZ().x, pointerWorldXZ().z); }
  else if (ev.key === '2') { addToy('box', pointerWorldXZ().x, pointerWorldXZ().z); }
  else if (ev.key === '3') { addToy('tramp', pointerWorldXZ().x, pointerWorldXZ().z); }
  else if (ev.key === 't' || ev.key === 'T') { addToy(); }
  else if (ev.key === 'x' || ev.key === 'X') { clearToys(); }
  else if (ev.key === 'c' || ev.key === 'C') {
    while (jellies.length > 1) { const j = jellies.pop(); scene.remove(j.mesh); scene.remove(j.eyeGroup); }
  }
});

addEventListener('keyup', (ev) => keys.delete(ev.code));
addEventListener('blur', () => keys.clear());

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// ---- взаимные столкновения (по сферам) -----------------------------------
function resolve() {
  for (let a = 0; a < jellies.length; a++) {
    for (let b = a + 1; b < jellies.length; b++) {
      const A = jellies[a], B = jellies[b];
      const ca = A.centroid(tmp).clone();
      const cb = B.centroid(new THREE.Vector3());
      const d = cb.clone().sub(ca);
      const dist = d.length();
      const need = A.radius() + B.radius();
      if (dist < 1e-6 || dist >= need) continue;
      const push = (need - dist) * 0.5;
      d.normalize();
      for (let i = 0; i < A.n; i++) { A.pos[i * 3] -= d.x * push; A.pos[i * 3 + 1] -= d.y * push; A.pos[i * 3 + 2] -= d.z * push; }
      for (let i = 0; i < B.n; i++) { B.pos[i * 3] += d.x * push; B.pos[i * 3 + 1] += d.y * push; B.pos[i * 3 + 2] += d.z * push; }
      A.geom.attributes.position.needsUpdate = true;
      B.geom.attributes.position.needsUpdate = true;
    }
  }
}


// ---- режимы: песочница / техно / территория --------------------------------
const MODES = ['sandbox', 'techno', 'territory', 'play'];
const MODE_RU = { sandbox: 'песочница', techno: 'техно', territory: 'территория', play: 'за желейку' };
let mode = 'sandbox';
let gameOver = null;
let hudTimer = 0;
const keys = new Set();
let player = null;
let firstPerson = true;   // в «за желейку» — вид из глаз; V переключает

// ---- список режимов (кнопки справа) ----------------------------------------
const modesBox = document.getElementById('modes');
const modeButtons = {};
if (modesBox) {
  for (const m of MODES) {
    const b = document.createElement('button');
    b.textContent = MODE_RU[m];
    b.addEventListener('click', () => { switchMode(m); b.blur(); });
    modesBox.appendChild(b);
    modeButtons[m] = b;
  }
}
function updateModeButtons() {
  for (const m of MODES) if (modeButtons[m]) modeButtons[m].classList.toggle('on', m === mode);
}
function switchMode(m) {
  if (!MODES.includes(m)) return;
  if (m === mode && m !== 'territory') return;
  if (m === 'territory' || mode === 'territory' || m === 'play') restartRoundWith(m);
  else setMode(m);
}

// --- визуал: кольцо арены (техно) и свет в такт -----------------------------
const arenaMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35, side: THREE.DoubleSide });
const arenaRing = new THREE.Mesh(new THREE.RingGeometry(0.955, 1.0, 96), arenaMat);
arenaRing.rotation.x = -Math.PI / 2; arenaRing.position.y = 0.02; arenaRing.visible = false;
scene.add(arenaRing);
const beatLight = new THREE.PointLight(0xffffff, 0, 40);
beatLight.position.set(0, 4, 0); scene.add(beatLight);

// --- визуал: клетки территории ---------------------------------------------
const T_GRID = 10, T_CELL = 1.0, T_HALF = T_GRID * T_CELL / 2;
const T_COLORS = [0x5fb0d2, 0xe8791f];
const terr = {
  owner: new Int8Array(T_GRID * T_GRID).fill(-1),
  prog: [new Float32Array(T_GRID * T_GRID), new Float32Array(T_GRID * T_GRID)],
  mesh: null,
};
{
  const cellGeo = new THREE.PlaneGeometry(T_CELL * 0.9, T_CELL * 0.9);
  const cellMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.42, depthWrite: false });
  terr.mesh = new THREE.InstancedMesh(cellGeo, cellMat, T_GRID * T_GRID);
  terr.mesh.visible = false;
  scene.add(terr.mesh);
  const m4 = new THREE.Matrix4();
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(-Math.PI / 2, 0, 0));
  const one = new THREE.Vector3(1, 1, 1);
  const pos = new THREE.Vector3();
  for (let i = 0; i < T_GRID * T_GRID; i++) {
    pos.set(((i % T_GRID) + 0.5) * T_CELL - T_HALF, 0.015, (Math.floor(i / T_GRID) + 0.5) * T_CELL - T_HALF);
    m4.compose(pos, q, one);
    terr.mesh.setMatrixAt(i, m4);
    terr.mesh.setColorAt(i, new THREE.Color(0x26303a));
  }
  terr.mesh.instanceColor.needsUpdate = true;
}
const _dark = new THREE.Color(0x26303a);
const _tc = [new THREE.Color(T_COLORS[0]), new THREE.Color(T_COLORS[1])];
function paintTerritory() {
  for (let i = 0; i < terr.owner.length; i++) {
    const o = terr.owner[i];
    terr.mesh.setColorAt(i, o < 0 ? _dark : _tc[o]);
  }
  terr.mesh.instanceColor.needsUpdate = true;
}
function terrCounts() {
  const c = [0, 0];
  for (const o of terr.owner) if (o >= 0) c[o]++;
  return c;
}
const _t3 = new THREE.Vector3();
function cellOf(c) {
  const gx = Math.floor((c.x + T_HALF) / T_CELL), gz = Math.floor((c.z + T_HALF) / T_CELL);
  if (gx < 0 || gz < 0 || gx >= T_GRID || gz >= T_GRID) return -1;
  return gz * T_GRID + gx;
}
function cellCenter(i) {
  return _t3.set(((i % T_GRID) + 0.5) * T_CELL - T_HALF, 0, (Math.floor(i / T_GRID) + 0.5) * T_CELL - T_HALF);
}

// --- техно -------------------------------------------------------------------
const BPM = 128, BEAT = 60 / BPM;
let technoT = 0, beat = 0;
let terrT0 = 0;

function stopVisuals() {
  arenaRing.visible = false;
  beatLight.intensity = 0;
  terr.mesh.visible = false;
}

function setMode(m) {
  mode = m;
  gameOver = null;
  stopVisuals();
  for (const j of jellies) { j.alive = true; }
  if (m === 'territory') {
    terrT0 = t;
    terr.owner.fill(-1); terr.prog[0].fill(0); terr.prog[1].fill(0);
    paintTerritory();
    terr.mesh.visible = true;
    jellies.forEach((j, i) => { j.team = i % 2; j.terrTarget = -1; j.terrThink = 0; });
  } else {
    jellies.forEach(j => { j.team = 0; });
  }
  if (m === 'techno') { technoT = 0; beat = 0; arenaRing.visible = true; arenaRing.material.color.set(0x9be7ff); arenaRing.material.opacity = 0.25; }
  // расставляем
  const R = m === 'territory' ? 3.4 : 1.8;
  jellies.forEach((j, i) => {
    let tx, tz;
    if (m === 'territory') {
      const k = Math.floor(i / 2), side = i % 2 ? 1 : -1;
      tx = side * 2.2; tz = (k - 1.0) * 2.2;
    } else {
      const a = (i / jellies.length) * Math.PI * 2;
      tx = Math.cos(a) * R; tz = Math.sin(a) * R;
    }
    const c = j.centroid();
    const dx = tx - c.x, dz = tz - c.z;
    for (let k = 0; k < j.n * 3; k += 3) { j.pos[k] += dx; j.pos[k + 2] += dz; j.pos[k + 1] += 2.0; }
    j.vel.fill(0);
    j.headT = 0; j.slapCd = 0;
  });
  if (player) { player.mesh.visible = true; player.eyeGroup.visible = true; }
  if (m !== 'play' && document.pointerLockElement) document.exitPointerLock();
  player = m === 'play' ? (jellies[0] || null) : null;
  orbit.target.set(0, 0.9, 0);
  if (m === 'play') { orbit.dist = 6.5; orbit.phi = 1.5; if (player) { const c = player.centroid(); orbit.target.set(c.x, c.y + 0.6, c.z); if (player.facing) orbit.theta = Math.atan2(-player.facing.x, -player.facing.z); } }
  applyView();
  updateCamera();
  updateModeButtons();
  updateHud();
}

function restartRoundWith(m) {
  mode = m;
  restartRound();
}

function restartRound() {
  for (const j of jellies) { scene.remove(j.mesh); scene.remove(j.eyeGroup); }
  jellies.length = 0;
  const n = mode === 'play' ? 4 : (mode === 'sandbox' ? 3 : 6);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    const col = mode === 'territory' ? T_COLORS[i % 2] : null;
    addJelly(Math.cos(a) * 2.2, 2.4, Math.sin(a) * 2.2, 0.85 + Math.random() * 0.35, col);
  }
  setMode(mode);
}

function updateHud() {
  const el = document.getElementById('status');
  if (!el) return;
  if (mode === 'sandbox') { el.innerHTML = ''; return; }
  if (mode === 'play') {
    const locked = document.pointerLockElement === renderer.domElement;
    el.innerHTML = `<b>за желейку</b> — ${firstPerson
      ? `W/S — бег · A/D — стрейф · ←/→ — поворот · ${locked ? 'мышь захвачена (Esc — отпустить)' : 'клик — захватить мышь и рулить взглядом'} · space — прыжок/банихоп (держи)`
      : 'WASD — бег · space — прыжок · мышь — камера'} · V — вид (${firstPerson ? 'от первого лица' : 'со стороны'})`;
    return;
  }
  const tail = ' · <span class="k">R</span> — заново';
  if (gameOver) { el.innerHTML = `<b>${gameOver}</b>${tail}`; return; }
  if (mode === 'techno') {
    el.innerHTML = `<b>техно</b> — 128 bpm · такт ${beat}`;
  } else if (mode === 'territory') {
    const c = terrCounts(), total = T_GRID * T_GRID;
    el.innerHTML = `<b>территория</b> — <span style="color:#5fb0d2">синие ${Math.round(c[0] / total * 100)}%</span> · <span style="color:#e8791f">оранжевые ${Math.round(c[1] / total * 100)}%</span>`;
  }
}

// --- пошаговая логика режимов (вызывается из loop) ----------------------------
const _ev = new THREE.Vector3();
function applyView() {
  if (!player) return;
  const show = !(mode === 'play' && firstPerson);
  player.mesh.visible = show;
  player.eyeGroup.visible = show;
}
function updateModes(dt) {
  if (mode === 'play' && player && jellies.includes(player)) {
    if (firstPerson) {
      // камера в глазах желейки: позиция — между глаз, направление — из глаз
      // (горизонталь по facing, наклон глаз + мышиный наклон через orbit.phi)
      const e0 = player.eyes[0].position, e1 = player.eyes[1].position;
      const emx = (e0.x + e1.x) / 2, emy = (e0.y + e1.y) / 2, emz = (e0.z + e1.z) / 2;
      const c = player.centroid(_ev);
      let ex = emx - c.x, ey = emy - c.y, ez = emz - c.z;
      const el = Math.hypot(ex, ey, ez) || 1; ey /= el;
      const sp = Math.sin(orbit.phi), cp = Math.cos(orbit.phi);
      const fw = player.facing && (player.facing.x || player.facing.z) ? player.facing : { x: 0, z: 1 };
      const dx = fw.x * sp, dz = fw.z * sp, dy = ey - cp;
      camera.position.set(emx + dx * 0.15, emy + 0.03 + dy * 0.15, emz + dz * 0.15);
      orbit.target.set(camera.position.x + dx, camera.position.y + dy, camera.position.z + dz);
      camera.lookAt(orbit.target);
    } else {
      const c = player.centroid(tmp);
      orbit.target.lerp(new THREE.Vector3(c.x, c.y + 0.6, c.z), 0.12);
      updateCamera();
    }
  }
  if (mode === 'techno') {
    technoT += dt;
    const k = Math.min(1, technoT / BEAT);
    beatLight.intensity = 26 * (1 - k) * (1 - k);
    beatLight.color.setHSL((beat * 0.07 + 0.55) % 1, 0.8, 0.6);
    arenaRing.scale.setScalar(2.4 + 0.45 * (1 - k));
    arenaRing.material.opacity = 0.12 + 0.35 * (1 - k);
    if (technoT >= BEAT) {
      technoT -= BEAT; beat++;
      arenaRing.material.color.setHSL((beat * 0.07 + 0.55) % 1, 0.9, 0.7);
      for (const j of jellies) {
        if (j.grab >= 0) continue;
        const up = (beat % 4 === 0) ? 4.6 : 2.6;
        for (let i = 0; i < j.n; i++) {
          j.vel[i * 3] += (Math.random() - 0.5) * 0.5;
          j.vel[i * 3 + 1] += up;
          j.vel[i * 3 + 2] += (Math.random() - 0.5) * 0.5;
        }
      }
      updateHud();
    }
  } else if (mode === 'territory' && !gameOver) {
    // --- движение: каждое желе идёт к ближайшей чужой/ничьей клетке ---
    for (const j of jellies) {
      if (!j.alive) continue;
      const c = j.centroid(tmp).clone();
      const here = cellOf(c);
      // цель: текущая клетка не своя и в ней нет врага -> стоим и захватываем; иначе ищем новую
      let needNew = (j.terrTarget === undefined || j.terrTarget < 0);
      if (!needNew) {
        if (j.terrTarget === here && terr.owner[here] !== j.team) needNew = false;
        else if (terr.owner[j.terrTarget] === j.team) needNew = true;
        else if (j.terrTarget === here) needNew = true;
      }
      j.terrThink = (j.terrThink || 0) - dt;
      if (needNew || j.terrThink <= 0) {
        j.terrThink = 2.5;
        let best = -1, bd = 1e9;
        for (let i = 0; i < terr.owner.length; i++) {
          if (terr.owner[i] === j.team) continue;
          const cc = cellCenter(i);
          const d = Math.hypot(cc.x - c.x, cc.z - c.z);
          if (d < bd) { bd = d; best = i; }
        }
        j.terrTarget = best;
        j.moveCd = 0;
      }
      if (j.terrTarget >= 0 && j.terrTarget !== here) {
        const cc = cellCenter(j.terrTarget);
        let dx = cc.x - c.x, dz = cc.z - c.z;
        const L = Math.hypot(dx, dz) || 1;
        j.moveCd = (j.moveCd || 0) - dt;
        if (j.moveCd <= 0) {
          j.moveCd = 0.22;
          const bump = Math.min(1.8, L * 2.2);
          for (let i = 0; i < j.n; i++) {
            j.vel[i * 3] += (dx / L) * bump;
            j.vel[i * 3 + 1] += 1.5;
            j.vel[i * 3 + 2] += (dz / L) * bump;
          }
        }
      }
      // захват
      const idx = cellOf(c);
      if (idx < 0 || terr.owner[idx] === j.team) continue;
      let enemyHere = false;
      for (const o of jellies) {
        if (o === j || !o.alive || o.team === j.team) continue;
        if (cellOf(o.centroid(_t3)) === idx) { enemyHere = true; break; }
      }
      terr.prog[j.team][idx] += dt * (enemyHere ? 0.2 : 1) * (t > terrT0 + 45 ? 2.5 : 1);
      if (terr.prog[j.team][idx] >= 0.8) {
        terr.owner[idx] = j.team;
        terr.prog[j.team][idx] = 0;
        terr.prog[1 - j.team][idx] = 0;
        paintTerritory();
      }
    }
    const c = terrCounts(), total = T_GRID * T_GRID;
    const aliveA = jellies.filter(j => j.team === 0).length, aliveB = jellies.filter(j => j.team === 1).length;
    // через 45 с — судный час: клетки перекрашиваются вдвое быстрее
    if (c[0] / total >= 0.52) gameOver = 'побеждают синие';
    else if (c[1] / total >= 0.52) gameOver = 'побеждают оранжевые';
    else if (aliveA === 0) gameOver = 'побеждают оранжевые';
    else if (aliveB === 0) gameOver = 'побеждают синие';
  }
  hudTimer -= dt;
  if (hudTimer <= 0) { hudTimer = 0.25; if (mode !== 'sandbox' && !gameOver) updateHud(); }
}

// ---- наказание за стойку на голове -----------------------------------------
const _yhat = new THREE.Vector3(0, 1, 0);
function punishHeads(dt) {
  for (const j of jellies) {
    if (j.slapCd > 0) j.slapCd -= dt;
    if (j.up.y < -0.45) j.headT += dt; else j.headT = 0;
    if (j.headT < 1.0 || j.slapCd > 0) continue;
    j.headT = 0; j.slapCd = 1.3; j.slap++;
    j.flash = 1;
    // шлепок: подскок + вращательный импульс, чтобы встать обратно на ноги
    const c = j.centroid(new THREE.Vector3());
    const axis = new THREE.Vector3().crossVectors(j.up, _yhat);
    let sin = axis.length();
    let w;
    if (sin < 0.05) { axis.set(1, 0, 0); sin = 0; w = 3.2; }
    else { axis.multiplyScalar(1 / sin); w = 6.5 * (0.45 + sin); }
    const wx = axis.x * w, wy = axis.y * w, wz = axis.z * w;
    for (let i = 0; i < j.n; i++) {
      const k = i * 3;
      const rx = j.pos[k] - c.x, ry = j.pos[k + 1] - c.y, rz = j.pos[k + 2] - c.z;
      j.vel[k]     += wy * rz - wz * ry;
      j.vel[k + 1] += wz * rx - wx * rz + 3.2;
      j.vel[k + 2] += wx * ry - wy * rx;
    }
  }
}

// ---- управление игроком в режиме «за желейку» -------------------------------
const TURN_SPEED = 2.8;   // рад/с, стрелки ←/→ в первом лице
function playerJump() {
  if (!player || !player.grounded()) return false;
  const now = performance.now() / 1000;
  const chained = (now - player.landT) < 0.16;   // прыгнул сразу после приземления
  for (let i = 0; i < player.n; i++) player.vel[i * 3 + 1] += 6.5;
  if (chained) {
    const fw = player.facing && (player.facing.x || player.facing.z) ? player.facing : { x: 0, z: 1 };
    player.bhop = (player.bhop || 0) + 1;
    const v = player.avgVel();
    const hs = Math.hypot(v.x, v.z);
    const BOOST_CAP = 9;   // потолок скорости банихопа, м/с
    const boost = Math.max(0, Math.min(4.5, 2.2 + 0.35 * player.bhop, BOOST_CAP - hs));
    for (let i = 0; i < player.n; i++) { player.vel[i * 3] += fw.x * boost; player.vel[i * 3 + 2] += fw.z * boost; }
  } else {
    player.bhop = 0;
  }
  player.jumpCd = 0.12;
  return true;
}
function rotatePlayerY(j, ang) {
  if (!ang) return;
  const c = j.centroid(new THREE.Vector3());
  const cs = Math.cos(ang), sn = Math.sin(ang);
  for (let i = 0; i < j.n; i++) {
    const k = i * 3;
    const dx = j.pos[k] - c.x, dz = j.pos[k + 2] - c.z;
    j.pos[k]     = c.x + dx * cs + dz * sn;
    j.pos[k + 2] = c.z - dx * sn + dz * cs;
    const vx = j.vel[k], vz = j.vel[k + 2];
    j.vel[k]     = vx * cs + vz * sn;
    j.vel[k + 2] = -vx * sn + vz * cs;
  }
}
function updatePlayerInput(dt) {
  if (mode !== 'play' || !player || !jellies.includes(player)) return;
  const f = ((keys.has('KeyW') || keys.has('ArrowUp')) ? 1 : 0) - ((keys.has('KeyS') || keys.has('ArrowDown')) ? 1 : 0);
  const strafe = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
  const turnKey = (keys.has('ArrowRight') ? 1 : 0) - (keys.has('ArrowLeft') ? 1 : 0);
  // приземление / банихоп
  const gl = player.grounded();
  if (gl && !player.wasGrounded) player.landT = performance.now() / 1000;
  player.wasGrounded = gl;
  if (player.jumpCd > 0) player.jumpCd -= dt;
  if (keys.has('Space') && player.jumpCd <= 0) playerJump();
  let dx = 0, dz = 0;
  if (firstPerson) {
    if (turnKey) rotatePlayerY(player, -turnKey * TURN_SPEED * dt);   // + угол вокруг Y = влево
    const fw = player.facing && (player.facing.x || player.facing.z) ? player.facing : { x: 0, z: 1 };
    const rx = -fw.z, rz = fw.x;      // вправо
    dx = fw.x * f + rx * strafe; dz = fw.z * f + rz * strafe;
    if (!dx && !dz) return;
    const dl = Math.hypot(dx, dz) || 1; dx /= dl; dz /= dl;
  } else {
    if (!f && !strafe) return;
    let fx = orbit.target.x - camera.position.x, fz = orbit.target.z - camera.position.z;
    const L = Math.hypot(fx, fz) || 1; fx /= L; fz /= L;
    const rx = -fz, rz = fx;      // вправо от камеры
    dx = fx * f + rx * strafe; dz = fz * f + rz * strafe;
    const dl = Math.hypot(dx, dz) || 1; dx /= dl; dz /= dl;
  }
  const acc = 20;
  const gf = gl ? 1 : 0.03;   // в воздухе почти не разгоняемся — инерция, иначе разгон до космоса
  for (let i = 0; i < player.n; i++) {
    player.vel[i * 3]     += dx * acc * gf * dt;
    player.vel[i * 3 + 2] += dz * acc * gf * dt;
  }
  // выравнивание: на бегу трение крутит тело через голову (колесом) — мягко
  // подворачиваем верх обратно к вертикали, пока не кувырнулось совсем
  const up = player.up;
  if (up.y > -0.2) {
    const c = player.centroid(tmp).clone();
    const kU = 25;
    const wx = -up.z * kU, wz = up.x * kU;
    for (let i = 0; i < player.n; i++) {
      const k = i * 3;
      const rx = player.pos[k] - c.x, ry = player.pos[k + 1] - c.y, rz = player.pos[k + 2] - c.z;
      player.vel[k]     += -wz * ry;
      player.vel[k + 1] += wz * rx - wx * rz;
      player.vel[k + 2] += wx * ry;
    }
  }
}

function pointerWorldXZ() {
  raycaster.setFromCamera(pointer, camera);
  const hp = new THREE.Vector3();
  raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), hp);
  if (!hp) return { x: 0, z: 0 };
  return { x: Math.max(-8, Math.min(8, hp.x)), z: Math.max(-8, Math.min(8, hp.z)) };
}

// ---- игрушки ---------------------------------------------------------------
const toys = [];
const toyGeoBall = new THREE.SphereGeometry(1, 24, 16);
const toyColors = [0xffd43b, 0xff6b6b, 0x4dabf7, 0x69db7c, 0xda77f2];

function addToy(kind = null, x = null, z = null) {
  if (toys.length >= 24) return null;
  if (!kind) kind = ['ball', 'box', 'tramp'][Math.floor(Math.random() * 3)];
  if (x === null) { x = (Math.random() - 0.5) * 6; z = (Math.random() - 0.5) * 6; }
  const color = toyColors[toys.length % toyColors.length];
  let mesh, r, rest = 0.55, mass = 1, isStatic = false, h = 0.25;
  if (kind === 'ball') {
    mesh = new THREE.Mesh(toyGeoBall, new THREE.MeshPhysicalMaterial({ color, roughness: 0.25, clearcoat: 0.9 }));
    r = 0.32; mesh.scale.setScalar(r); rest = 0.68;
  } else if (kind === 'box') {
    mesh = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), new THREE.MeshStandardMaterial({ color, roughness: 0.5 }));
    r = 0.42; rest = 0.15; mass = 1.4;
  } else {
    // батут
    mesh = new THREE.Mesh(new THREE.CylinderGeometry(1.05, 1.15, 0.14, 40),
      new THREE.MeshStandardMaterial({ color: 0x2b3644, emissive: new THREE.Color(color).multiplyScalar(0.35), roughness: 0.6 }));
    r = 1.05; rest = 0; isStatic = true; h = 0.14;
  }
  mesh.castShadow = true; mesh.receiveShadow = true;
  const toy = { kind, mesh, r, rest, mass, isStatic, h, pos: new THREE.Vector3(x, (kind === 'tramp' ? 0.07 : 2.0 + r), z), vel: new THREE.Vector3(), ang: new THREE.Vector3(), quat: new THREE.Quaternion(), sq: 0 };
  mesh.position.copy(toy.pos);
  scene.add(mesh);
  toys.push(toy);
  return toy;
}

function updateToys(dt) {
  for (const ty of toys) {
    if (ty.isStatic) continue;
    ty.vel.y -= 22.0 * dt;
    ty.pos.addScaledVector(ty.vel, dt);
    // пол
    if (ty.pos.y - ty.r < 0) {
      ty.pos.y = ty.r;
      if (ty.vel.y < 0) ty.vel.y = -ty.vel.y * ty.rest;
      if (Math.abs(ty.vel.y) < 0.4) ty.vel.y = 0;
      ty.vel.x *= 0.96; ty.vel.z *= 0.96;
    }
    // кувыркание кубика
    if (ty.kind === 'box') {
      const sp = Math.hypot(ty.vel.x, ty.vel.z);
      if (sp > 0.05) {
        const axis = new THREE.Vector3(ty.vel.z, 0, -ty.vel.x).normalize();
        const q = new THREE.Quaternion().setFromAxisAngle(axis, sp * dt * 2.2);
        ty.quat.premultiply(q);
      }
    }
    // батуты
    for (const tr of toys) {
      if (tr.kind !== 'tramp') continue;
      const dx = ty.pos.x - tr.pos.x, dz = ty.pos.z - tr.pos.z;
      if (Math.hypot(dx, dz) < tr.r && ty.pos.y < tr.r * 0.5 + tr.pos.y && ty.vel.y < 0) {
        ty.vel.y = 9.5; ty.sq = 1;                       // подбрасывает
      }
    }
    ty.mesh.position.copy(ty.pos);
    if (ty.kind === 'box') ty.mesh.quaternion.copy(ty.quat);
    if (ty.sq > 0) { ty.sq = Math.max(0, ty.sq - dt * 4); ty.mesh.scale.y = 1 - 0.35 * ty.sq; }
  }
  // желе vs игрушки
  for (const ty of toys) {
    if (ty.isStatic) continue;
    for (const j of jellies) {
      const c = j.centroid(tmp).clone();
      const need = j.radius() + ty.r;
      const d = c.clone().sub(ty.pos);
      const dist = d.length();
      if (dist < 1e-6 || dist >= need) continue;
      d.normalize();
      const push = (need - dist);
      for (let i = 0; i < j.n * 3; i += 3) {
        j.pos[i] += d.x * push * 0.6; j.pos[i + 1] += d.y * push * 0.6; j.pos[i + 2] += d.z * push * 0.6;
      }
      ty.pos.addScaledVector(d, -push * 0.5);
      const rel = ty.vel.clone().sub(j.avgVel(new THREE.Vector3()));
      const vn = rel.dot(d);
      if (vn < 0) ty.vel.addScaledVector(d, -vn * 1.3);
      j.geom.attributes.position.needsUpdate = true;
    }
    // батут кидает железо
    if (ty === null) continue;
  }
  for (const tr of toys) {
    if (tr.kind !== 'tramp') continue;
    for (const j of jellies) {
      const c = j.centroid(tmp);
      const dx = c.x - tr.pos.x, dz = c.z - tr.pos.z;
      if (Math.hypot(dx, dz) > tr.r) continue;
      let lowest = 1e9;
      for (let i = 1; i < j.n * 3; i += 3) if (j.pos[i] < lowest) lowest = j.pos[i];
      if (lowest < tr.pos.y + tr.h + 0.12 && lowest > tr.pos.y - 0.5) {
        for (let i = 0; i < j.n * 3; i += 3) j.vel[i + 1] = Math.max(j.vel[i + 1], 7.5);
      }
    }
  }
}

function clearToys() {
  for (const ty of toys) scene.remove(ty.mesh);
  toys.length = 0;
}

// ---- цикл -----------------------------------------------------------------
let t = 0;
let lastNow = performance.now();
function loop() {
  const now = performance.now();
  // реальное время кадра (раньше было жёстко 1/60 -> на 30 к/с всё шло вдвое медленнее)
  const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
  lastNow = now;
  t += dt;
  updateToys(dt);
  updatePlayerInput(dt);
  punishHeads(dt);
  for (const j of jellies) {
    if (!j.alive) continue;
    if (j.grab < 0 && !(mode === 'play' && j === player)) {
      // характер: иногда подпрыгивает сам
      j.hopTimer -= dt;
      if (j.hopTimer <= 0) {
        j.hopTimer = 2.0 + Math.random() * 4.0;
        if (j.grounded()) {
          const up = 3.2 + Math.random() * 1.6;
          for (let i = 0; i < j.n; i++) {
            j.vel[i * 3] += (Math.random() - 0.5) * 0.8;
            j.vel[i * 3 + 1] += up;
            j.vel[i * 3 + 2] += (Math.random() - 0.5) * 0.8;
          }
        }
      }
    }
    j.frame(dt);
  }
  resolve();
  updateModes(dt);
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}
loop();

// отладочный доступ из консоли
window.__jelly = { jellies, addJelly, toys, addToy, clearToys, scene, camera, orbit, setMode, restartRound, restartRoundWith, get mode() { return mode; }, get gameOver() { return gameOver; }, terr, get beat() { return beat; }, get player() { return player; }, switchMode };
