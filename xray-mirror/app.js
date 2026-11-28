// X-ray Mirror
// Synchronized camera frames -> MediaPipe face, hands and pose -> articulated anatomy.
// Everything runs on the device. Nothing is uploaded.

import * as THREE from './lib/three.module.min.js';
import { AdaptiveFilter, smoothAlpha, matchHands } from './tracking.js?v=atlas2';
import { setupRecording, wrapLegend } from './recording.js';
import { BodyOverlay } from './body.js';
import { FaceLandmarker, HandLandmarker, PoseLandmarker } from './lib/vision_bundle.mjs';

const $ = (id) => document.getElementById(id);
const here = (p) => new URL(p, import.meta.url).href;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const params = new URLSearchParams(location.search);

/* ------------------------------------------------------------------ */
/* Settings                                                            */
/* ------------------------------------------------------------------ */

const LABELS_ES = {"Frontal bone": "Hueso frontal", "Parietal bone": "Hueso parietal", "Temporal bone": "Hueso temporal", "Zygomatic bone": "Hueso cigomático", "Nasal bone": "Hueso nasal", "Maxilla": "Maxilar", "Mandible": "Mandíbula", "Teeth": "Dientes", "Frontal lobe": "Lóbulo frontal", "Parietal lobe": "Lóbulo parietal", "Temporal lobe": "Lóbulo temporal", "Cerebellum": "Cerebelo", "Frontalis": "Músculo frontal", "Temporalis": "Músculo temporal", "Orbicularis oculi": "Orbicular de los ojos", "Masseter": "Masetero", "Zygomaticus major": "Cigomático mayor", "Orbicularis oris": "Orbicular de la boca", "Nasalis": "Músculo nasal", "Eyeball": "Globo ocular"};
const STORE_KEY = 'xray-mirror-v1';
const DEFAULTS = {
  layers: { skull: true, brain: true, muscles: true, eyes: true, outline: true, hands: true, neck: true },
  labels: false,
  view: 'head',
  autoFit: true,
  look: 'xray',
  brightness: 0.3,
  through: 0.55,
  feather: 0.17,
  reveal: 'lens-hand',
  lens: 0.5,
  tracking: false,
  fit: { size: 1, width: 1, height: 1, depth: 1, x: 0, y: 0, z: 0 },
};
const S = loadSettings();

function loadSettings() {
  const s = structuredClone(DEFAULTS);
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
    if (saved) {
      Object.assign(s, saved);
      s.layers = Object.assign({}, DEFAULTS.layers, saved.layers);
      s.fit = Object.assign({}, DEFAULTS.fit, saved.fit);
    }
  } catch (e) { /* storage may be unavailable */ }
  return s;
}
let saveTimer = 0;
function saveSettings() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(S)); } catch (e) { /* ignore */ }
  }, 250);
}

/* ------------------------------------------------------------------ */
/* Renderer, scenes, materials                                         */
/* ------------------------------------------------------------------ */

const stage = $('stage'), frame = $('frame'), video = $('video'), still = $('still');
const hud = $('hud'), hctx = hud.getContext('2d');

const VFOV = 63; // MediaPipe's face geometry assumes this vertical field of view
const FOCAL = 1 / Math.tan(THREE.MathUtils.degToRad(VFOV / 2));

const renderer = new THREE.WebGLRenderer({ canvas: $('gl'), alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: 'high-performance' });
renderer.autoClear = false;
renderer.setClearColor(0x000000, 0);
const camera = new THREE.PerspectiveCamera(VFOV, 4 / 3, 4, 600); // units: centimetres
let rt = new THREE.WebGLRenderTarget(4, 4, { samples: 4, depthBuffer: true });

const sceneFill = new THREE.Scene();
const sceneMain = new THREE.Scene();
const sceneOut = new THREE.Scene();
const orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

// Estimate local concavity once from the indexed surface, in model space.
function addCavityAttribute(geometry) {
  const pos=geometry.attributes.position, n=geometry.attributes.normal;
  const cavity=new Float32Array(pos.count), count=new Uint16Array(pos.count);
  const indices=geometry.index.array;
  for(let k=0;k<indices.length;k+=3) {
    for(let corner=0;corner<3;corner++) {
      const i=indices[k+corner], j=indices[k+(corner+1)%3];
      const x=pos.getX(j)-pos.getX(i), y=pos.getY(j)-pos.getY(i), z=pos.getZ(j)-pos.getZ(i);
      const length=Math.hypot(x,y,z);
      if(length>0.000001) {
        cavity[i]+=(x*n.getX(i)+y*n.getY(i)+z*n.getZ(i))/length;
        count[i]++;
      }
    }
  }
  for(let i=0;i<cavity.length;i++) cavity[i]=clamp(3*cavity[i]/Math.max(1,count[i]),0,1);
  geometry.setAttribute('cavity',new THREE.BufferAttribute(cavity,1));
}

const VERT = /* glsl */`
  attribute float cavity; varying float vCavity;
  varying vec3 vN; varying vec3 vV; varying vec3 vP;
  void main(){
    vCavity = cavity;
    vP = position;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vN = normalMatrix * normal;
    vV = -mv.xyz;
    gl_Position = projectionMatrix * mv;
  }`;

// X-ray: preserve the original head glow; standalone hand/body surfaces also write alpha.
const FRAG_XRAY = /* glsl */`
  uniform vec3 uColor; uniform float uGain;
  varying vec3 vN; varying vec3 vV;
  void main(){
    float ndv = abs(dot(normalize(vN), normalize(vV)));
    float f = 1.0 - ndv;
    float i = 0.018 + 0.982 * pow(f, 3.0);
    i *= 0.82 + 0.26 * abs(dot(normalize(vN), normalize(vec3(-0.4,0.65,0.7))));
    gl_FragColor = vec4(uColor * i * uGain, 0.0);
  }`;

// Solid: simple lit surface, written premultiplied so the whole model can be faded as one.
const FRAG_SOLID = /* glsl */`
  uniform vec3 uColor; uniform float uAlpha; uniform float uBright;
  uniform float uTissue; uniform vec4 uGaze; varying float vCavity;
  uniform vec3 uEyeL; uniform vec3 uEyeR; uniform float uIris;
  varying vec3 vN; varying vec3 vV; varying vec3 vP;
  void main(){
    vec3 n = normalize(vN); vec3 v = normalize(vV);
    if (dot(n, v) < 0.0) n = -n;
    vec3 L = normalize(vec3(0.35, 0.6, 0.72));
    float d = max(dot(n, L), 0.0);
    float ndv = max(dot(n, v), 0.0);
    vec3 base = uColor;
    float gloss=0.08, exponent=22.0;
    if(uTissue<0.5) {
      base *= mix(vec3(1.0),vec3(0.78,0.69,0.54),vCavity);
    } else if(uTissue<1.5) {
      float phase=dot(vP,vec3(1.45,0.62,0.13))+1.8*sin(vP.z*0.13);
      float fibers=sin(phase)*(1.0-smoothstep(0.4,2.0,fwidth(phase)));
      base*=1.0+0.075*fibers;
      gloss=0.14; exponent=34.0;
    } else {gloss=0.19; exponent=42.0;}
    if (uIris > 0.5) {
      vec3 c = vP.x > 0.0 ? uEyeL : uEyeR;
      vec3 e = vP - c;
      e.xz -= vP.x>0.0 ? uGaze.xy : uGaze.zw;
      float r = length(e.xz);
      if (e.y < 0.0) base = mix(vec3(0.03), mix(vec3(0.32, 0.2, 0.12), base, smoothstep(6.0, 6.6, r)), smoothstep(2.4, 2.9, r));
    }
    float fill = max(dot(n, normalize(vec3(-0.6, 0.15, 0.45))), 0.0);
    float rim = pow(1.0 - ndv, 3.0);
    vec3 col = base * (0.22 + 0.58 * d + 0.16 * fill + 0.18 * ndv);
    col += vec3(0.07, 0.10, 0.14) * rim;
    col *= 1.0 - vCavity*0.42;
    col += gloss * pow(max(dot(n,normalize(L+v)),0.0),exponent);
    if(uIris>0.5) col += vec3(0.65)*pow(max(dot(n,normalize(L+v)),0.0),150.0);
    col *= uBright;
    gl_FragColor = vec4(col * uAlpha, uAlpha);
  }`;

// Head fill: darkens the real face inside the head silhouette and draws the blue outline.
const FRAG_FILL = /* glsl */`
  uniform vec3 uFill; uniform float uFillA; uniform vec3 uRim; uniform float uRimGain;
  varying vec3 vN; varying vec3 vV; varying vec3 vP;
  void main(){
    float ndv = max(dot(normalize(vN), normalize(vV)), 0.0);
    float neck = smoothstep(1430.0, 1466.0, vP.z);
    float edge = smoothstep(0.03, 0.42, ndv);
    float a = uFillA * edge * neck;
    vec3 rim = uRim * pow(1.0 - ndv, 2.2) * uRimGain * neck;
    gl_FragColor = vec4(uFill * a + rim, a);
  }`;

const FRAG_OUT = /* glsl */`
  uniform sampler2D tMap; uniform vec2 uRes; uniform vec3 uLens; uniform float uFeather; uniform float uMode; uniform vec3 uHalf;
  varying vec2 vUv;
  void main(){
    vec4 c = texture2D(tMap, vUv);
    vec2 p = vUv * uRes;
    float m = 1.0;
    if (uMode > 0.5 && uMode < 1.5) {
      float d = distance(p, uLens.xy);
      m = 1.0 - smoothstep(uLens.z * (1.0 - uFeather) - 1.0, uLens.z, d);
    } else if (uMode > 1.5) {
      float w = max(uFeather * uRes.y * 0.2, 1.5);
      m = smoothstep(-w, w, dot(p, uHalf.xy) - uHalf.z);
    }
    gl_FragColor = c * m;
  }`;

const LAYER_STYLE = {
  skull:   { xray: [0.78, 0.89, 1.00], gain: 0.30, solid: [0.91, 0.87, 0.78] },
  brain:   { xray: [1.00, 0.46, 0.64], gain: 0.20, solid: [0.86, 0.60, 0.64] },
  muscles: { xray: [1.00, 0.28, 0.30], gain: 0.16, solid: [0.70, 0.24, 0.22] },
  eyes:    { xray: [1.00, 0.92, 0.62], gain: 0.55, solid: [0.95, 0.94, 0.90] },
  hands:   { xray: [0.86, 0.93, 1.00], gain: 0.70, solid: [0.91, 0.87, 0.78] },
};
const MESH_LAYER = { skull: 'skull', jaw: 'skull', brain: 'brain', muscles: 'muscles', musjaw: 'muscles', eyes: 'eyes' };

const mats = {}; // layer -> { xray, solid }
function makeMaterials(meta) {
  for (const [layer, st] of Object.entries(LAYER_STYLE)) {
    const xray = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG_XRAY,
      uniforms: { uColor: { value: new THREE.Color().fromArray(st.xray) }, uGain: { value: st.gain } },
      side: THREE.DoubleSide, depthTest: false, depthWrite: false, transparent: true,
      blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
    });
    if(layer==='hands') {
      xray.fragmentShader=xray.fragmentShader.replace('vec4(uColor * i * uGain, 0.0)','vec4(uColor * min(i * uGain, 0.85), min(i * uGain, 0.85))');
      xray.blendSrcAlpha=THREE.OneFactor;xray.blendDstAlpha=THREE.OneMinusSrcAlphaFactor;
    }
    const solid = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG_SOLID,
      uniforms: {
        uColor: { value: new THREE.Color().fromArray(st.solid) }, uAlpha: { value: 1 }, uBright: { value: 1 },
        uEyeL: { value: new THREE.Vector3().fromArray(meta.eyeL) }, uEyeR: { value: new THREE.Vector3().fromArray(meta.eyeR) },
        uTissue: {value:layer==='muscles'?1:layer==='brain'||layer==='eyes'?2:0},
        uGaze: {value:new THREE.Vector4()},
        uIris: { value: layer === 'eyes' ? 1 : 0 },
      },
      side: THREE.DoubleSide, blending: THREE.NoBlending, depthTest: true, depthWrite: true,
    });
    solid.defaultAttributeValues.cavity = [0];
    mats[layer] = { xray, solid };
  }
}
const fillMat = new THREE.ShaderMaterial({
  vertexShader: VERT, fragmentShader: FRAG_FILL,
  uniforms: {
    uFill: { value: new THREE.Color(0.02, 0.05, 0.11) }, uFillA: { value: 0.5 },
    uRim: { value: new THREE.Color(0.16, 0.36, 0.95) }, uRimGain: { value: 1 },
  },
  side: THREE.FrontSide, blending: THREE.NoBlending, depthTest: true, depthWrite: true,
});
const outMat = new THREE.ShaderMaterial({
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: FRAG_OUT,
  uniforms: {
    tMap: { value: null }, uRes: { value: new THREE.Vector2(1, 1) }, uLens: { value: new THREE.Vector3() },
    uFeather: { value: 0.17 }, uMode: { value: 1 }, uHalf: { value: new THREE.Vector3(1, 0, 0) },
  },
  depthTest: false, depthWrite: false, transparent: true,
  blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
});
sceneOut.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), outMat));

/* ------------------------------------------------------------------ */
/* Anatomy                                                             */
/* ------------------------------------------------------------------ */

let META = null;
const head = new THREE.Group(); head.matrixAutoUpdate = false; head.visible = false; sceneMain.add(head);
const headFill = new THREE.Group(); headFill.matrixAutoUpdate = false; headFill.visible = false; sceneFill.add(headFill);
const jaw = new THREE.Group(); jaw.matrixAutoUpdate = false; head.add(jaw);
const layerMeshes = { skull: [], brain: [], muscles: [], eyes: [], hands: [] };
const A = new THREE.Matrix4();        // BodyParts3D millimetres -> MediaPipe canonical face space (cm)
const fitPivot = new THREE.Vector3(); // head centre in canonical space

async function loadAnatomy() {
  const buf = await (await fetch(here('./assets/anatomy.bin'))).arrayBuffer();
  const headerLen = new DataView(buf).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, headerLen)));
  const base = 4 + headerLen, mn = meta.min, mx = meta.max;
  META = meta;
  makeMaterials(meta);
  A.fromArray(meta.A);
  fitPivot.fromArray(meta.headCenter).applyMatrix4(A);
  for (const m of meta.meshes) {
    const q = new Uint16Array(buf, base + m.pos, m.vcount * 3);
    const p = new Float32Array(m.vcount * 3);
    const sx = (mx[0] - mn[0]) / 65535, sy = (mx[1] - mn[1]) / 65535, sz = (mx[2] - mn[2]) / 65535;
    for (let i = 0; i < p.length; i += 3) { p[i] = mn[0] + q[i] * sx; p[i + 1] = mn[1] + q[i + 1] * sy; p[i + 2] = mn[2] + q[i + 2] * sz; }
    const idx = m.idxBytes === 2 ? new Uint16Array(buf, base + m.idx, m.icount) : new Uint32Array(buf, base + m.idx, m.icount);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(p, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeVertexNormals();
    addCavityAttribute(g);
    if (m.name === 'skin') {
      const mesh = new THREE.Mesh(g, fillMat); mesh.frustumCulled = false; headFill.add(mesh);
    } else {
      const layer = MESH_LAYER[m.name];
      const mesh = new THREE.Mesh(g, mats[layer].xray); mesh.frustumCulled = false;
      (m.name === 'jaw' || m.name === 'musjaw' ? jaw : head).add(mesh);
      layerMeshes[layer].push(mesh);
    }
  }
}

/* ------------------------------------------------------------------ */
/* Hand bones (procedural, driven by the 21 hand landmarks)            */
/* ------------------------------------------------------------------ */

const bodyOverlay = new BodyOverlay(sceneMain, FOCAL);
const handsGroup = new THREE.Group(); sceneMain.add(handsGroup);
let handAtlas;
async function loadHandAtlas() {
  const response = await fetch(here('./assets/hand-atlas.json'));
  if (!response.ok) throw new Error('No se pudo cargar la anatomía de las manos.');
  handAtlas = await response.json();
  function geometry(part) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.Float32BufferAttribute(part.p,3));
    g.setIndex(part.f);
    g.computeVertexNormals();
    addCavityAttribute(g);
    return g;
  }
  for(const [key,parts] of Object.entries(handAtlas)) {
    parts.forEach((part,index) => {
      const g = geometry(part);
      for(const slot of handSlots) slot[key][index].geometry = g;
    });
  }
}
// [from, to, knuckle radius as a fraction of palm length]; 'C' = carpal end of the metacarpal
const HAND_BONES = [[1, 2, 0.085], [2, 3, 0.078], [3, 4, 0.066]];
for (const b of [5, 9, 13, 17]) {
  const k = b === 17 ? 0.86 : 1;
  HAND_BONES.push(['C', b, 0.074 * k], [b, b + 1, 0.07 * k], [b + 1, b + 2, 0.06 * k], [b + 2, b + 3, 0.052 * k]);
}
const CARPALS = [[-0.19, 0.03], [-0.065, 0.015], [0.065, 0.015], [0.19, 0.04], [-0.21, 0.155], [-0.07, 0.15], [0.07, 0.15], [0.21, 0.16]];
const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];

const handSlots = [0, 1].map(() => {
  const g = new THREE.Group(); g.visible = false; handsGroup.add(g);
  const bones = HAND_BONES.map(() => { const m = new THREE.Mesh(undefined, null); m.matrixAutoUpdate = false; m.frustumCulled = false; g.add(m); return m; });
  const carpals = CARPALS.map(() => { const m = new THREE.Mesh(undefined, null); m.matrixAutoUpdate = false; m.frustumCulled = false; g.add(m); return m; });
  layerMeshes.hands.push(...bones, ...carpals);
  return { group: g, bones, carpals, pts: Array.from({ length: 21 }, () => new THREE.Vector3()), uv: [], has: false, seen: 0, label: '', anchors: {}, filters: Array.from({length:21}, () => [new AdaptiveFilter(4,75),new AdaptiveFilter(4,75),new AdaptiveFilter(2.5,0.12)]) };
});

const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3(), _n = new THREE.Vector3(), _u = new THREE.Vector3(), _s = new THREE.Vector3(), _o = new THREE.Vector3();

function placeBone(mesh, a, b, r, normal) {
  _y.subVectors(b, a); const len = _y.length(); if (len < 1e-4) { mesh.visible = false; return; }
  mesh.visible = true; _y.divideScalar(len);
  _x.crossVectors(_y, normal); if (_x.lengthSq() < 1e-6) _x.set(1, 0, 0); _x.normalize();
  _z.crossVectors(_x, _y);
  const gap = len * 0.017, L = len - gap * 2;
  _o.copy(a).addScaledVector(_y, gap);
  mesh.matrix.makeBasis(_x.clone().multiplyScalar(r), _y.clone().multiplyScalar(L), _z.clone().multiplyScalar(r)).setPosition(_o);
}

// Lift the 2D hand landmarks into camera space. Depth comes from the hand's real size (world landmarks, metres).
function handTo3D(lm, wlm, out, aspect) {
  const X = (i) => (2 * lm[i].x - 1) * aspect, Y = (i) => 1 - 2 * lm[i].y;
  const est = [];
  for (const [i, j] of [[0, 5], [0, 17], [5, 17], [0, 9], [0, 13], [5, 13]]) {
    const li = Math.hypot(X(i) - X(j), Y(i) - Y(j));
    const lw = Math.hypot(wlm[i].x - wlm[j].x, wlm[i].y - wlm[j].y) * 100;
    if (li > 1e-4 && lw > 0.5) est.push(FOCAL * lw / li);
  }
  if (!est.length) return false;
  est.sort((p, q) => p - q);
  const Z0 = clamp(est[est.length >> 1], 12, 250);
  let zm = 0; for (let i = 0; i < 21; i++) zm += wlm[i].z; zm /= 21;
  for (let i = 0; i < 21; i++) {
    const Z = Z0 + (wlm[i].z - zm) * 100;
    out[i].set(X(i) * Z / FOCAL, Y(i) * Z / FOCAL, -Z);
  }
  return true;
}

const _tmpPts = Array.from({ length: 21 }, () => new THREE.Vector3());
function updateHands(res, now, aspect) {
  const used = [false, false];
  const detections = (res?.landmarks || []).map((lm,i) => ({
    lm, world:res.worldLandmarks[i], label:res.handedness?.[i]?.[0]?.categoryName || '',
    confidence:res.handedness?.[i]?.[0]?.score ?? 0
  }));
  const order = matchHands(detections,handSlots,aspect);
  for (const [h, detection] of detections.entries()) {
    const slot=order[h], {lm,world,label}=detection;
    if (!world || !handTo3D(lm,world,_tmpPts,aspect)) continue;
    used[slot] = true;
    const H = handSlots[slot];
    const fresh = !H.has || now-H.seen>300 || Math.hypot((lm[0].x-H.uv[0].x)*aspect,lm[0].y-H.uv[0].y)>0.35;
    for (let i=0;i<21;i++) {
      const [fx,fy,fz] = H.filters[i];
      if (fresh) H.filters[i].forEach(filter=>filter.reset());
      // Filter screen position independently so changes in inferred depth cannot pull a fingertip sideways.
      const z = fz.next(-_tmpPts[i].z,now);
      const x = fx.next(lm[i].x,now), y = fy.next(lm[i].y,now);
      H.pts[i].set((2*x-1)*aspect*z/FOCAL,(1-2*y)*z/FOCAL,-z);
    }
    H.uv = res.landmarks[h]; H.has = true; H.seen = now; if(fresh || !H.label) H.label=label;
    layoutHand(H);
  }
  for (const H of handSlots) {
    if (!used[handSlots.indexOf(H)]) H.has = false;
    H.group.visible = H.has && S.layers.hands;
  }
}

function layoutHand(H) {
  const P = H.pts;
  _u.subVectors(P[9], P[0]); const palm = _u.length(); if (palm < 1e-3) return; _u.divideScalar(palm);
  _s.subVectors(P[5], P[17]); _s.addScaledVector(_u, -_s.dot(_u)).normalize();
  _n.crossVectors(_u, _s).normalize();
  // The atlas axes point toward the thumb, along the palm and through its thickness.
  const atlasNormal = _n.clone().negate();
  const depthSign = H.label==='Left' ? 1 : -1; // detector assumes a mirrored selfie input
  HAND_BONES.forEach(([from,to],i)=>{
    const mesh=H.bones[i], part=handAtlas.bones[i];
    if(from==='C') {
      const [x,y,z]=part.base;
      _a.copy(P[0]).addScaledVector(_s,x*palm).addScaledVector(_u,y*palm).addScaledVector(atlasNormal,z*palm*depthSign);
    } else _a.copy(P[from]);
    _b.copy(P[to]);
    if([4,8,12,16,20].includes(to)) _b.lerp(_a,0.12); // soft tissue beyond the distal tuft
    placeBone(mesh,_a,_b,palm*0.85,atlasNormal);
    mesh.matrix.scale(_o.set(1,1,depthSign));
    mesh.matrixWorldNeedsUpdate=true;
  });
  for(const mesh of H.carpals) {
    mesh.matrix.makeBasis(_x.copy(_s).multiplyScalar(palm),_y.copy(_u).multiplyScalar(palm),_z.copy(atlasNormal).multiplyScalar(palm*depthSign)).setPosition(P[0]);
    mesh.matrixWorldNeedsUpdate=true;
  }
  H.anchors = {
    'Falange distal': new THREE.Vector3().lerpVectors(P[7], P[8], 0.5),
    'Falange media': new THREE.Vector3().lerpVectors(P[6], P[7], 0.5),
    'Falange proximal': new THREE.Vector3().lerpVectors(P[5], P[6], 0.5),
    'Metacarpiano': new THREE.Vector3().lerpVectors(P[0], P[9], 0.68),
    'Huesos del carpo': new THREE.Vector3().copy(P[0]).addScaledVector(_u, 0.09 * palm),
  };
}

/* ------------------------------------------------------------------ */
/* Head pose                                                           */
/* ------------------------------------------------------------------ */

const positionFilters = Array.from({length:3}, () => new AdaptiveFilter(2.5,0.12));
const scaleFilters = Array.from({length:3}, () => new AdaptiveFilter(2,0.1));
const _gaze = new THREE.Vector4();
const jawFilter = new AdaptiveFilter(4,2);
const pose = { scale: new THREE.Vector3(1,1,1), pos: new THREE.Vector3(), quat: new THREE.Quaternion(), has: false, seen: 0, jaw: 0, lm: null, t: 0 };
const _m = new THREE.Matrix4(), _m2 = new THREE.Matrix4(), _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _sc = new THREE.Vector3();

function updatePose(res, now) {
  const mats4 = res && res.facialTransformationMatrixes;
  if (!mats4 || !mats4.length) { pose.has = false; pose.lm = null; return; }
  _m.fromArray(mats4[0].data); _m.decompose(_p, _q, _sc);
  const dt = Math.max(1, now - pose.t) / 1000;
  const fresh = !pose.has || now - pose.seen > 300;
  if (fresh) { positionFilters.forEach(f=>f.reset()); scaleFilters.forEach(f=>f.reset()); jawFilter.reset(); alignmentFilters.forEach(f=>f.reset()); pose.quat.copy(_q); }
  pose.pos.set(..._p.toArray().map((v,i)=>positionFilters[i].next(v,now)));
  pose.scale.set(..._sc.toArray().map((v,i)=>scaleFilters[i].next(v,now)));
  const angularSpeed = pose.quat.angleTo(_q) / dt;
  pose.quat.slerp(_q, smoothAlpha(dt, 3 + angularSpeed * 1.5));
  let j = 0;
  const cats = res.faceBlendshapes?.[0]?.categories;
  if (cats) for (const c of cats) if (c.categoryName === 'jawOpen') { j = c.score; break; }
  const landmarks=res.faceLandmarks[0];
  const span=Math.hypot((landmarks[33].x-landmarks[263].x)*camera.aspect,landmarks[33].y-landmarks[263].y);
  const lipGap=Math.hypot((landmarks[13].x-landmarks[14].x)*camera.aspect,landmarks[13].y-landmarks[14].y);
  const opening=clamp((lipGap/Math.max(span,0.001)-0.015)/0.35,0,1);
  if(landmarks.length>=478 && mats.eyes) {
    const gaze=[];
    for(const [outer,inner,iris,upper,lower] of [[362,263,473,386,374],[33,133,468,159,145]]) {
      const a=landmarks[outer],b=landmarks[inner],c=landmarks[iris];
      const dx=(b.x-a.x)*camera.aspect,dy=b.y-a.y, width=Math.max(1e-6,dx*dx+dy*dy);
      const x=(c.x-(a.x+b.x)/2)*camera.aspect,y=c.y-(landmarks[upper].y+landmarks[lower].y)/2;
      gaze.push(clamp((x*dx+y*dy)/width,-0.22,0.22)*19,clamp((x*dy-y*dx)/width,-0.16,0.16)*17);
    }
    mats.eyes.solid.uniforms.uGaze.value.lerp(_gaze.fromArray(gaze),fresh?1:smoothAlpha(dt,5));
  }
  pose.jaw = jawFilter.next(cats ? j*0.82+opening*0.18 : opening,now);
  pose.has = true; pose.seen = now; pose.t = now; pose.lm = res.faceLandmarks[0];
}

// Rigid anchors avoid mouth expressions affecting the overall fit.
const FACE_ANCHORS = [[33, -4.445859, 2.663991, 3.173422], [263, 4.445859, 2.663991, 3.173422], [133, -1.856432, 2.585245, 3.757904], [362, 1.856432, 2.585245, 3.757904], [168, 0.0, 3.271027, 5.236015], [6, 0.0, 2.473255, 5.788627], [1, 0.0, -1.126865, 7.475604], [127, -7.743095, 2.364999, -2.005167], [356, 7.743095, 2.364999, -2.005167], [234, -7.664182, 0.673132, -2.435867], [454, 7.664182, 0.673132, -2.435867]];
const alignmentFilters = [new AdaptiveFilter(3,0.2),new AdaptiveFilter(3,8),new AdaptiveFilter(3,8)];
const correction = new THREE.Matrix4();
function alignToLandmarks(matrix) {
  if (!pose.lm) return;
  const projected = FACE_ANCHORS.map(([i,x,y,z]) => {
    const p = new THREE.Vector3(x,y,z).applyMatrix4(matrix).project(camera);
    return {x:p.x,y:p.y,tx:pose.lm[i].x*2-1,ty:1-pose.lm[i].y*2};
  });
  const residuals = projected.map(p=>Math.hypot((p.x-p.tx)*camera.aspect,p.y-p.ty));
  const median = [...residuals].sort((a,b)=>a-b)[residuals.length>>1];
  const weights = residuals.map(error=>Math.min(1,(median+0.004)/Math.max(0.001,error)));
  const total = weights.reduce((a,b)=>a+b,0);
  const average = key => projected.reduce((sum,p,i)=>sum+weights[i]*p[key],0)/total;
  const cx=average('x'),cy=average('y'),tx=average('tx'),ty=average('ty');
  let num=0,den=0;
  projected.forEach((p,i)=>{
    const x=(p.x-cx)*camera.aspect,y=p.y-cy;
    num+=weights[i]*(x*(p.tx-tx)*camera.aspect+y*(p.ty-ty));
    den+=weights[i]*(x*x+y*y);
  });
  const scale=alignmentFilters[0].next(clamp(num/Math.max(den,1e-6),0.8,1.25),pose.t);
  const dx=alignmentFilters[1].next(clamp(tx-scale*cx,-0.25,0.25),pose.t);
  const dy=alignmentFilters[2].next(clamp(ty-scale*cy,-0.25,0.25),pose.t);
  correction.set(scale,0,-dx*camera.aspect/FOCAL,0, 0,scale,-dy/FOCAL,0, 0,0,1,0, 0,0,0,1);
  matrix.premultiply(correction);
}

function applyPose() {
  const vis = pose.has;
  head.visible = vis; headFill.visible = vis;
  if (!vis) return;
  const f = S.fit, mx = src.mirrored ? -1 : 1;
  _m.compose(pose.pos, pose.quat, pose.scale);
  if (S.autoFit) alignToLandmarks(_m);
  _m2.makeTranslation(fitPivot.x + f.x * mx, fitPivot.y + f.y, fitPivot.z + f.z);
  _m.multiply(_m2);
  _m2.makeScale(f.size * f.width, f.size * f.height, f.size * f.depth); _m.multiply(_m2);
  _m2.makeTranslation(-fitPivot.x, -fitPivot.y, -fitPivot.z); _m.multiply(_m2);
  _m.multiply(A);
  head.matrix.copy(_m); head.matrixWorldNeedsUpdate = true;
  headFill.matrix.copy(_m); headFill.matrixWorldNeedsUpdate = true;
  // jaw hinge around the temporomandibular joints
  const jp = META.jawPivot, ang = clamp(pose.jaw, 0, 1) * 0.44;
  jaw.matrix.makeTranslation(jp[0], jp[1], jp[2]);
  _m2.makeRotationX(ang); jaw.matrix.multiply(_m2);
  _m2.makeTranslation(-jp[0], -jp[1], -jp[2]); jaw.matrix.multiply(_m2);
  jaw.matrixWorldNeedsUpdate = true;
}

/* ------------------------------------------------------------------ */
/* Video source                                                        */
/* ------------------------------------------------------------------ */

const src = { kind: 'none', el: null, w: 4, h: 3, mirrored: true, lastTime: -1, stillFrames: 0, facing: 'user', stream: null };
const F = { w: 1, h: 1, left: 0, top: 0, pxW: 1, pxH: 1, sw: 1, sh: 1, dpr: 1 };

function layout() {
  const sw = stage.clientWidth, sh = stage.clientHeight;
  if (!sw || !sh) return;
  const sc = (S.view === 'body' || src.kind !== 'camera' ? Math.min : Math.max)(sw / src.w, sh / src.h);
  F.w = src.w * sc; F.h = src.h * sc; F.left = (sw - F.w) / 2; F.top = (sh - F.h) / 2; F.sw = sw; F.sh = sh;
  frame.style.width = F.w + 'px'; frame.style.height = F.h + 'px';
  frame.style.left = F.left + 'px'; frame.style.top = F.top + 'px';
  frame.classList.toggle('mirror', src.mirrored);
  const dpr = Math.min(window.devicePixelRatio || 1, 2); F.dpr = dpr;
  let pw = F.w * dpr, ph = F.h * dpr;
  const cap = 1800 / Math.max(pw, ph); if (cap < 1) { pw *= cap; ph *= cap; }
  F.pxW = Math.max(2, Math.round(pw)); F.pxH = Math.max(2, Math.round(ph));
  renderer.setSize(F.pxW, F.pxH, false);
  rt.setSize(F.pxW, F.pxH);
  camera.aspect = src.w / src.h; camera.updateProjectionMatrix();
  hud.width = Math.round(sw * dpr); hud.height = Math.round(sh * dpr);
}
new ResizeObserver(layout).observe(stage);
video.addEventListener('resize', () => { if (src.kind === 'camera' || src.kind === 'video') { src.w = video.videoWidth || src.w; src.h = video.videoHeight || src.h; layout(); } });

function stopSource() {
  recording.stop();
  if (src.stream) { src.stream.getTracks().forEach((t) => t.stop()); src.stream = null; }
  video.pause(); video.srcObject = null;
  if (video.src) { try { URL.revokeObjectURL(video.src); } catch (e) { /* ignore */ } video.removeAttribute('src'); video.load(); }
  src.kind = 'none'; sourceEpoch++; pose.has = false; pose.lm = null; bodyOverlay.reset();
  alignmentFilters.forEach(f=>f.reset()); lens.init=false;
  handSlots.forEach(h=>{h.has=false;h.group.visible=false;});
}

async function startCamera(facing) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw Object.assign(new Error('no-camera-api'), { name: 'NoCameraApi' });
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } } });
  stopSource();
  src.stream = stream; src.facing = facing;
  video.srcObject = stream; still.style.display = 'none'; video.style.display = 'block';
  await video.play().catch(() => {});
  await new Promise((r) => { if (video.videoWidth) r(); else video.addEventListener('loadedmetadata', r, { once: true }); });
  src.kind = 'camera'; src.el = video; src.w = video.videoWidth; src.h = video.videoHeight; src.lastTime = -1;
  const settings = stream.getVideoTracks()[0]?.getSettings?.() || {};
  src.mirrored = (settings.facingMode || facing) !== 'environment';
  layout();
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    $('btn-flip').hidden = devs.filter((d) => d.kind === 'videoinput').length < 2;
  } catch (e) { $('btn-flip').hidden = true; }
}

async function useFile(file) {
  if (!file) return;
  if (file.type.startsWith('video/')) {
    stopSource();
    video.src = URL.createObjectURL(file); video.loop = true; video.muted = true;
    still.style.display = 'none'; video.style.display = 'block';
    await new Promise((r, j) => { video.addEventListener('loadedmetadata', r, { once: true }); video.addEventListener('error', () => j(new Error('No se pudo abrir este video.')), { once: true }); });
    await video.play().catch(() => {});
    src.kind = 'video'; src.el = video; src.w = video.videoWidth; src.h = video.videoHeight; src.lastTime = -1; src.mirrored = false;
  } else {
    const url = URL.createObjectURL(file);
    const img = new Image();
    await new Promise((r, j) => { img.onload = r; img.onerror = () => j(new Error('No se pudo abrir esta imagen.')); img.src = url; });
    stopSource();
    const sc = Math.min(1, 1920 / Math.max(img.naturalWidth, img.naturalHeight));
    still.width = Math.round(img.naturalWidth * sc); still.height = Math.round(img.naturalHeight * sc);
    still.getContext('2d').drawImage(img, 0, 0, still.width, still.height);
    URL.revokeObjectURL(url);
    video.style.display = 'none'; still.style.display = 'block';
    src.kind = 'still'; src.el = still; src.w = still.width; src.h = still.height; src.stillFrames = 0; src.mirrored = false;
  }
  $('btn-flip').hidden = true;
  layout();
}

/* ------------------------------------------------------------------ */
/* Tracking                                                            */
/* ------------------------------------------------------------------ */

let faceLm = null, handLm = null, bodyLm = null, ready = false, lastTs = 0, frameNo = 0;
let trackingWorker = null, workerBusy = false, sourceEpoch = 0, workerTimer = 0;
let bodyLoading = false, bodyFailed = false, bodyLastTs = -Infinity;
const BODY_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
function bodyStatus(status) {
  $('body-status').textContent = status === 'loading' ? 'Cargando seguimiento de cuello y cuerpo…' : status === 'error' ? 'No se pudo cargar el seguimiento corporal. La cara y las manos siguen disponibles.' : '';
  $('retry-body').hidden = status !== 'error';
}
async function loadBodyTracker() {
  if(bodyLm || bodyLoading || bodyFailed)return;
  bodyLoading=true; bodyStatus('loading');
  const fileset={wasmLoaderPath:here('./lib/vision_wasm_internal.js'),wasmBinaryPath:here('./lib/vision_wasm_internal.wasm')};
  const options=d=>({baseOptions:{modelAssetPath:BODY_MODEL,delegate:d},runningMode:'VIDEO',numPoses:1,minPoseDetectionConfidence:0.6,minPosePresenceConfidence:0.6,minTrackingConfidence:0.65});
  try {
    try {bodyLm=await PoseLandmarker.createFromOptions(fileset,options(stats.delegate));}
    catch(e) {if(stats.delegate==='CPU')throw e;bodyLm=await PoseLandmarker.createFromOptions(fileset,options('CPU'));}
    bodyStatus('ready');
  } catch(e) {bodyFailed=true;bodyStatus('error');}
  finally {bodyLoading=false;}
}
async function initTrackingWorker() {
  const worker = new Worker(here('./tracker-worker.js'));
  await new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>{worker.terminate();reject(new Error('Worker timeout'));},45000);
    worker.onerror=()=>{clearTimeout(timer);worker.terminate();reject(new Error('Worker unavailable'));};
    worker.onmessage=({data})=>{
      if(data.type==='ready'){clearTimeout(timer);stats.delegate=data.delegate;resolve();}
      if(data.type==='init-error'){clearTimeout(timer);worker.terminate();reject(new Error(data.message));}
    };
    worker.postMessage({type:'init',delegate:params.get('cpu')?'CPU':'GPU'});
  });
  trackingWorker=worker;
  worker.onerror=()=>fallbackTracking();
  worker.onmessage=({data})=>{
    if(data.type==='body-status'){bodyStatus(data.status);return;}
    if(data.type!=='result' && data.type!=='frame-error')return;
    clearTimeout(workerTimer);workerBusy=false;
    if(data.epoch!==sourceEpoch){data.image?.close();return;}
    if(data.type==='frame-error'){data.image?.close();fallbackTracking();return;}
    // Show the exact frame that produced the landmarks: camera and anatomy stay in sync.
    if(src.kind!=='still') {
      if(still.width!==src.w || still.height!==src.h){still.width=src.w;still.height=src.h;}
      still.getContext('2d').drawImage(data.image,0,0,src.w,src.h);
      still.style.display='block';video.style.display='none';
    }
    data.image.close();
    const now=performance.now();
    updatePose(data.fr,data.ts);lastHands=data.hr;updateHands(data.hr,data.ts,src.w/src.h);
    if(data.pr!==undefined)bodyOverlay.update(data.pr,data.ts,src.w/src.h,pose);
    // Freshness is measured from receipt, while filters use the capture timestamp.
    if(pose.has)pose.seen=now;
    handSlots.forEach(h=>{if(h.has)h.seen=now;});
    if(bodyOverlay.has && data.pr!==undefined)bodyOverlay.seen=now;
    stats.ms+=(data.ms-stats.ms)*0.15;
    if(stats.lastFrame)stats.fps+=(1000/Math.max(1,now-stats.lastFrame)-stats.fps)*0.12;
    stats.lastFrame=now;
  };
}
async function fallbackTracking() {
  trackingWorker?.terminate();trackingWorker=null;workerBusy=false;clearTimeout(workerTimer);
  if(src.kind!=='still'){still.style.display='none';video.style.display='block';}
  ready=false;
  try {await loadTrackers(false);ready=true;}
  catch(e){loadError=e;startMsg('No se pudo iniciar el seguimiento. Recarga la página.',true);$('start').hidden=false;}
}
async function detectInWorker(now) {
  if(workerBusy)return;
  workerBusy=true;
  const epoch=sourceEpoch;
  try {
    const image=await createImageBitmap(src.el);
    if(epoch!==sourceEpoch || !trackingWorker){image.close();workerBusy=false;return;}
    const ts=Math.max(lastTs+1,Math.round(now));lastTs=ts;
    trackingWorker.postMessage({type:'frame',image,ts,epoch,hands:S.layers.hands||S.reveal==='lens-hand'||S.tracking,body:S.layers.neck||S.view==='body'},[image]);
    workerTimer=setTimeout(fallbackTracking,15000);
  } catch(e){workerBusy=false;fallbackTracking();}
}
const stats = { fps: 0, ms: 0, lastFrame: 0, delegate: '' };
let lastHands = null;

async function loadTrackers(allowWorker=true) {
  if(allowWorker && params.get('worker')!=='0' && typeof Worker!=='undefined' && typeof OffscreenCanvas!=='undefined' && typeof createImageBitmap==='function') {
    try {await initTrackingWorker();return;} catch(e){console.warn('Seguimiento alternativo en el hilo principal',e);}
  }
  const fileset = { wasmLoaderPath: here('./lib/vision_wasm_internal.js'), wasmBinaryPath: here('./lib/vision_wasm_internal.wasm') };
  const make = async (delegate) => {
    let f;
    try {
    f = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: here('./assets/face_landmarker.task'), delegate },
      runningMode: 'VIDEO', numFaces: 1, outputFacialTransformationMatrixes: true, outputFaceBlendshapes: true,
      minFaceDetectionConfidence: 0.6, minFacePresenceConfidence: 0.6, minTrackingConfidence: 0.65,
    });
    const h = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: here('./assets/hand_landmarker.task'), delegate },
      runningMode: 'VIDEO', numHands: 2,
    });
    return [f, h];
    } catch(e) {f?.close();throw e;}
  };
  const want = params.get('cpu') ? 'CPU' : 'GPU';
  try { [faceLm, handLm] = await make(want); stats.delegate = want; }
  catch (e) {
    if (want === 'CPU') throw e;
    console.warn('GPU tracking unavailable, using CPU', e);
    [faceLm, handLm] = await make('CPU'); stats.delegate = 'CPU';
  }
}

function detect(now) {
  let ts = Math.round(now); if (ts <= lastTs) ts = lastTs + 1; lastTs = ts;
  const t0 = performance.now();
  let fr = null;
  try { fr = faceLm.detectForVideo(src.el, ts); } catch (e) { console.warn(e); }
  updatePose(fr, now);
  const needHands = S.layers.hands || S.reveal === 'lens-hand' || S.tracking;
  if (needHands) {
    try { lastHands = handLm.detectForVideo(src.el, ts); } catch (e) { console.warn(e); lastHands = null; }
    updateHands(lastHands, now, src.w / src.h);
  } else { lastHands = null; updateHands(null, now, src.w / src.h); }
  if(S.layers.neck || S.view==='body') {
    if(!bodyLm)void loadBodyTracker();
    else if(ts-bodyLastTs>=80) {
      try {bodyOverlay.update(bodyLm.detectForVideo(src.el,ts),now,src.w/src.h,pose);}
      catch(e){bodyOverlay.update(null,now,src.w/src.h,pose);}
      bodyLastTs=ts;
    }
  }
  const ms = performance.now() - t0;
  stats.ms += (ms - stats.ms) * 0.15;
  if (stats.lastFrame) { const f = 1000 / Math.max(1, now - stats.lastFrame); stats.fps += (f - stats.fps) * 0.12; }
  stats.lastFrame = now;
}

/* ------------------------------------------------------------------ */
/* Per-frame update, render, HUD                                       */
/* ------------------------------------------------------------------ */

const lens = { u: 0.5, v: 0.5, init: false };
const _v = new THREE.Vector3();

function toUV(camPoint, out) { // camera space (cm) -> normalised frame coords, v down
  _v.copy(camPoint).applyMatrix4(camera.projectionMatrix);
  out[0] = (_v.x + 1) / 2; out[1] = (1 - _v.y) / 2; return out;
}
function uvToStage(u, v, out) { // frame coords -> CSS px inside the stage (handles the mirror flip)
  out[0] = F.left + (src.mirrored ? 1 - u : u) * F.w; out[1] = F.top + v * F.h; return out;
}
const headUV = [0.5, 0.5], headTopUV = [0.5, 0.4], _uv = [0, 0], _st = [0, 0];
let headRadiusCss = 100;

function applySettingsToScene() {
  const xr = S.look === 'xray';
  const contrast=S.view==='body'&&xr?'brightness(0.58)':'none';
  video.style.filter=still.style.filter=contrast;
  const gain = 0.4 + S.brightness * 2.0, bright = 0.72 + S.brightness * 0.75;
  const solidAlpha = 1 - 0.78 * S.through;
  for (const [layer, list] of Object.entries(layerMeshes)) {
    const on = S.layers[layer];
    const m = mats[layer]; if (!m) continue;
    m.xray.uniforms.uGain.value = LAYER_STYLE[layer].gain * gain * (1 - 0.35 * S.through);
    m.solid.uniforms.uAlpha.value = solidAlpha; m.solid.uniforms.uBright.value = bright;
    for (const mesh of list) { mesh.material = xr ? m.xray : m.solid; if (layer !== 'hands') mesh.visible = on; }
  }
  fillMat.uniforms.uFillA.value = (1 - S.through) * (xr ? 0.94 : 0.8);
  fillMat.uniforms.uRimGain.value = S.layers.outline ? (0.55 + S.brightness * 1.3) : 0;
}

function updateLens() {
  let tu = 0.5, tv = 0.5, found = false;
  if (pose.has) {
    _p.fromArray(META.headCenter).applyMatrix4(head.matrix); toUV(_p, headUV);
    _b.fromArray(META.headCenter); _b.z += 60; _b.applyMatrix4(head.matrix); toUV(_b, headTopUV);
    _a.copy(_p); _a.x += 9.5; toUV(_a, _uv); headRadiusCss = Math.abs(_uv[0] - headUV[0]) * F.w;
  }
  if (S.reveal === 'lens-hand') {
    const H = handSlots.find((h) => h.has);
    if (H) { _a.set(0, 0, 0); for (const i of [0, 5, 9, 13, 17]) _a.add(H.pts[i]); _a.multiplyScalar(0.2); toUV(_a, _uv); tu = _uv[0]; tv = _uv[1]; found = true; }
  }
  if (!found && pose.has) { tu = headUV[0]; tv = headUV[1]; found = true; }
  if (found) {
    if (!lens.init) { lens.u = tu; lens.v = tv; lens.init = true; }
    else { lens.u = tu; lens.v = tv; } // The target already follows the filtered pose on this frame.
  }
  const rCss = S.lens * 0.95 * Math.min(F.sw, F.sh) * 0.5 * 1.25;
  const k = F.pxW / F.w;
  const U = outMat.uniforms;
  U.uRes.value.set(F.pxW, F.pxH);
  U.uLens.value.set(lens.u * F.pxW, (1 - lens.v) * F.pxH, rCss * k);
  U.uFeather.value = S.feather;
  U.uMode.value = S.view === 'body' || S.reveal === 'all' ? 0 : S.reveal === 'half' ? 2 : 1;
  if (S.reveal === 'half') {
    // split along the head's own vertical axis; reveal the half shown on the left of the screen
    const cx = headUV[0] * F.pxW, cy = (1 - headUV[1]) * F.pxH;
    let ux = (headTopUV[0] - headUV[0]) * F.pxW, uy = -(headTopUV[1] - headUV[1]) * F.pxH;
    const l = Math.hypot(ux, uy) || 1; ux /= l; uy /= l;
    let nx = uy, ny = -ux;
    if ((nx > 0) !== src.mirrored) { nx = -nx; ny = -ny; }
    U.uHalf.value.set(nx, ny, nx * cx + ny * cy);
  }
  lens.rCss = rCss;
}

function render() {
  renderer.setRenderTarget(rt);
  renderer.clear(true, true, true);
  renderer.render(sceneFill, camera);
  renderer.clearDepth();
  renderer.render(sceneMain, camera);
  renderer.setRenderTarget(null);
  renderer.clear(true, true, true);
  outMat.uniforms.tMap.value = rt.texture;
  renderer.render(sceneOut, orthoCam);
}

/* ---- HUD: lens ring, labels, tracking data (drawn un-mirrored so text reads normally) ---- */

let legendNames=null;
let telemetry=[];
function placeColumn(items, x, align, minY, maxY) {
  if(legendNames) {
    for(const item of items) {
      if(item.x>=0 && item.x<=F.sw && item.y>=0 && item.y<=F.sh)legendNames.add(item.name);
    }
    return;
  }
  if (!items.length) return;
  items.sort((p, q) => p.y - q.y);
  const gap = 19;
  items = items.slice(0, Math.max(1,Math.floor((maxY-minY)/gap)));
  let y = -1e9;
  for (const it of items) { it.ly = Math.max(it.y, y + gap, minY); y = it.ly; }
  y = maxY + gap;
  for (let i = items.length - 1; i >= 0; i--) { items[i].ly = Math.min(items[i].ly, y - gap); y = items[i].ly; }
  hctx.textAlign = align;
  for (const it of items) {
    const textWidth=Math.min(hctx.measureText(it.name).width,Math.max(75,F.sw*0.42));
    const endpoint=it.x<x ? x-(align==='right'?textWidth+5:5) : x+(align==='left'?textWidth+5:5);
    hctx.beginPath(); hctx.moveTo(it.x, it.y); hctx.lineTo(endpoint, it.ly); hctx.stroke();
    hctx.beginPath(); hctx.arc(it.x, it.y, 1.6, 0, Math.PI * 2); hctx.fill();
    hctx.fillText(it.name, x, it.ly + 3.5, Math.max(75,F.sw*0.42));
  }
}

function drawHud(vertical) {
  legendNames = vertical ? new Set() : null;
  telemetry = [];
  const dpr = F.dpr;
  hctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  hctx.clearRect(0, 0, F.sw, F.sh);
  if (src.kind === 'none') return;

  if (S.view !== 'body' && S.reveal.startsWith('lens') && lens.init) {
    uvToStage(lens.u, lens.v, _st);
    hctx.strokeStyle = 'rgba(255,255,255,0.55)'; hctx.lineWidth = 1;
    hctx.beginPath(); hctx.arc(_st[0], _st[1], lens.rCss, 0, Math.PI * 2); hctx.stroke();
  }

  if (S.labels) {
    hctx.font = '12px "Segoe UI", system-ui, -apple-system, sans-serif';
    hctx.fillStyle = 'rgba(236,243,250,0.92)'; hctx.strokeStyle = 'rgba(236,243,250,0.42)'; hctx.lineWidth = 0.8;
    hctx.shadowColor = 'rgba(0,0,0,0.75)'; hctx.shadowBlur = 3;
    if (pose.has) {
      uvToStage(headUV[0], headUV[1], _st); const hx = _st[0];
      const L = [], R = [];
      for (const lb of META.labels) {
        if (!S.layers[lb.layer]) continue;
        _p.fromArray(lb.p); if (lb.jaw) _p.applyMatrix4(jaw.matrix); _p.applyMatrix4(head.matrix);
        toUV(_p, _uv); uvToStage(_uv[0], _uv[1], _st);
        if(_st[0]<0 || _st[0]>F.sw || _st[1]<0 || _st[1]>F.sh)continue;
        (_st[0] < hx ? L : R).push({ name: LABELS_ES[lb.name] || lb.name, x: _st[0], y: _st[1] });
      }
      const off = Math.max(headRadiusCss * 1.5, 90);
      placeColumn(L, Math.max(hx - off, 86), 'right', 12, F.sh - 10);
      placeColumn(R, Math.min(hx + off, F.sw - 86), 'left', 12, F.sh - 10);
    }
    if(bodyOverlay.anchors.length) {
      const items=bodyOverlay.anchors.map(({name,p})=>{toUV(p,_uv);uvToStage(_uv[0],_uv[1],_st);return {name,x:_st[0],y:_st[1]};}).filter(p=>p.x>=0&&p.x<=F.sw&&p.y>=0&&p.y<=F.sh);
      placeColumn(items,F.sw-12,'right',Math.max(35,F.sh*0.4),F.sh-30);
    }
    if (S.layers.hands) {
      for (const H of handSlots) {
        if (!H.has) continue;
        toUV(H.pts[9], _uv); uvToStage(_uv[0], _uv[1], _st); const cx = _st[0];
        toUV(H.pts[0], _uv); const w0 = uvToStage(_uv[0], _uv[1], [0, 0]);
        const size = Math.hypot(_st[0] - w0[0], _st[1] - w0[1]);
        const items = [];
        for (const [name, p] of Object.entries(H.anchors)) { toUV(p, _uv); uvToStage(_uv[0], _uv[1], _st); items.push({ name, x: _st[0], y: _st[1] }); }
        uvToStage(headUV[0], headUV[1], _st);
        const leftSide = pose.has ? cx < _st[0] : cx < F.sw / 2;
        const x = leftSide ? Math.max(cx - size * 1.5, 92) : Math.min(cx + size * 1.5, F.sw - 92);
        placeColumn(items, x, leftSide ? 'right' : 'left', 12, F.sh - 10);
      }
    }
    hctx.shadowBlur = 0;
  }

  if (S.tracking) {
    if (!vertical && pose.lm) {
      hctx.fillStyle = 'rgba(120,220,255,0.75)';
      for (let i = 0; i < pose.lm.length; i++) { uvToStage(pose.lm[i].x, pose.lm[i].y, _st); hctx.fillRect(_st[0] - 0.6, _st[1] - 0.6, 1.3, 1.3); }
    }
    if (!vertical && lastHands) {
      hctx.strokeStyle = 'rgba(160,255,190,0.8)'; hctx.fillStyle = 'rgba(160,255,190,0.95)'; hctx.lineWidth = 1;
      for (const lm of lastHands.landmarks) {
        hctx.beginPath();
        for (const [i, j] of HAND_LINKS) { uvToStage(lm[i].x, lm[i].y, _st); hctx.moveTo(_st[0], _st[1]); uvToStage(lm[j].x, lm[j].y, _st); hctx.lineTo(_st[0], _st[1]); }
        hctx.stroke();
        for (const p of lm) { uvToStage(p.x, p.y, _st); hctx.fillRect(_st[0] - 1.5, _st[1] - 1.5, 3, 3); }
      }
    }
    const e = new THREE.Euler().setFromQuaternion(pose.quat, 'YXZ'), deg = THREE.MathUtils.radToDeg;
    const lines = [
      `${stats.fps.toFixed(0)} fps   seguimiento ${stats.ms.toFixed(0)} ms   ${stats.delegate}`,
      `imagen ${src.w}×${src.h}   salida ${F.pxW}×${F.pxH}`,
      pose.has ? `cabeza  x ${pose.pos.x.toFixed(1)}  y ${pose.pos.y.toFixed(1)}  z ${(-pose.pos.z).toFixed(1)} cm` : 'cabeza no detectada',
      pose.has ? `giro ${deg(e.y).toFixed(0)}°  inclinación ${deg(e.x).toFixed(0)}°  rotación ${deg(e.z).toFixed(0)}°  mandíbula ${(pose.jaw * 100).toFixed(0)}%` : '',
      `manos ${handSlots.filter((h) => h.has).length}`,
    ].filter(Boolean);
    telemetry = lines;
    if(vertical)return;
    hctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
    hctx.textAlign = 'left';
    const w = Math.max(...lines.map((l) => hctx.measureText(l).width)) + 16, h = lines.length * 15 + 10;
    hctx.fillStyle = 'rgba(8,13,19,0.72)'; hctx.fillRect(10, 10, w, h);
    hctx.fillStyle = 'rgba(200,232,250,0.95)';
    lines.forEach((l, i) => hctx.fillText(l, 18, 27 + i * 15));
  }
}

const recordButton=$('record-button');
const recordStatus=$('record-status');
const recording=setupRecording({
  button:recordButton,format:$('clip-format'),status:recordStatus,
  download:$('download-clip'),preview:$('record-preview'),draw:drawRecording
});
const portraitScreen=matchMedia('(orientation: portrait)');
function portraitHud() {
  return portraitScreen.matches || recording.orientation()==='portrait';
}
function refreshLegend(vertical) {
  const panel=$('vertical-info');
  panel.hidden = !vertical || (!S.labels && !S.tracking);
  if(panel.hidden)return;
  $('vertical-label-title').hidden=!S.labels;
  $('vertical-stat-title').hidden=!S.tracking;
  const names=S.labels ? [...legendNames].join(' · ') || 'Buscando estructuras…' : '';
  const data=S.tracking ? telemetry.join('\n') : '';
  if($('vertical-labels').textContent!==names)$('vertical-labels').textContent=names;
  if($('vertical-stats').textContent!==data)$('vertical-stats').textContent=data;
}

function drawRecording(ctx,portrait,initial=false) {
  // Read WebGL immediately after rendering: its default drawing buffer is transient.
  // The initial button press occurs between animation frames.
  if(initial)render();
  const liveVertical=portraitHud();
  if(initial || portrait!==liveVertical)drawHud(portrait);
  const width=ctx.canvas.width,height=ctx.canvas.height;
  ctx.fillStyle='#080d13';ctx.fillRect(0,0,width,height);
  const blocks=[];
  if(portrait) {
    if(S.labels && legendNames.size) blocks.push(['Anatomía visible',[...legendNames].join(' · ')]);
    if(S.tracking) blocks.push(['Seguimiento',telemetry.join('   ·   ')]);
  }
  ctx.font='20px system-ui, sans-serif';
  const captions=blocks.map(([title,value])=>({title,lines:wrapLegend(ctx,value,width-48)}));
  const footer=captions.length ? 16+captions.reduce((sum,b)=>sum+38+b.lines.length*27,0) : 0;
  const left=portrait?Math.max(0,F.left):0,top=portrait?Math.max(0,F.top):0;
  const right=portrait?Math.min(F.sw,F.left+F.w):F.sw,bottom=portrait?Math.min(F.sh,F.top+F.h):F.sh;
  const scale=Math.min(width/(right-left),(height-footer)/(bottom-top));
  ctx.save();
  ctx.translate((width-(right-left)*scale)/2,(height-footer-(bottom-top)*scale)/2);
  ctx.scale(scale,scale);
  ctx.translate(-left,-top);
  ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
  ctx.save();
  ctx.translate(F.left+(src.mirrored?F.w:0),F.top);
  if(src.mirrored)ctx.scale(-1,1);
  const background=src.kind==='still'||still.style.display==='block'?still:video;
  ctx.drawImage(background,0,0,F.w,F.h);
  if(S.view==='body' && S.look==='xray') {
    ctx.fillStyle='rgba(0,0,0,0.42)';ctx.fillRect(0,0,F.w,F.h);
  }
  ctx.drawImage(renderer.domElement,0,0,F.w,F.h);
  ctx.restore();
  ctx.drawImage(hud,0,0,F.sw,F.sh);
  ctx.restore();
  let y=height-footer+28;
  for(const block of captions) {
    ctx.fillStyle='#a9d1ec';ctx.font='600 20px system-ui, sans-serif';
    ctx.fillText(block.title,24,y);y+=28;
    ctx.fillStyle='#eef3f8';ctx.font='20px system-ui, sans-serif';
    for(const line of block.lines){ctx.fillText(line,24,y);y+=27;}
    y+=10;
  }
  if(portrait!==liveVertical)drawHud(liveVertical);
}
let noteTimer = 0;
function updateNote(now) {
  const el = $('note');
  let msg = '';
  if (S.view==='body' && src.kind!=='none') {
    msg = !bodyOverlay.has ? 'Aléjate hasta que se vean tus hombros y tu cuerpo' : !bodyOverlay.lm?.[27] || bodyOverlay.lm[27].visibility<0.55 || bodyOverlay.lm[28].visibility<0.55 || bodyOverlay.lm[27].y>1 || bodyOverlay.lm[28].y>1 ? 'Incluye también los pies en el encuadre' : '';
  } else if (ready && src.kind !== 'none' && !pose.has && now - pose.seen > 1200 && now - noteTimer > 1200) {
    msg = src.kind === 'still' ? 'No se encontró una cara en esta imagen' : 'Buscando tu cara…';
  }
  if (msg) { el.textContent = msg; el.hidden = false; } else el.hidden = true;
}

function tick(now) {
  requestAnimationFrame(tick);
  if (!ready || src.kind === 'none' || document.hidden) return;
  let fresh = false;
  if (src.kind === 'still') { src.stillFrames++; fresh = src.stillFrames < 20 || src.stillFrames % 30 === 0; }
  else if (video.readyState >= 2 && video.currentTime !== src.lastTime) { src.lastTime = video.currentTime; fresh = true; }
  if (fresh) { frameNo++; if(trackingWorker)void detectInWorker(now);else detect(now); }
  if(src.kind!=='still' && now-pose.seen>300){pose.has=false;pose.lm=null;}
  if(src.kind!=='still')handSlots.forEach(h=>{if(now-h.seen>300){h.has=false;h.group.visible=false;}});
  applyPose();
  applySettingsToScene();
  bodyOverlay.apply(S,mats,head.matrix,META,pose,src.kind==='still'?bodyOverlay.seen:now);
  updateLens();
  render();
  const vertical=portraitHud();
  drawHud(vertical);
  refreshLegend(vertical);
  recording.enable();
  if(recordStatus.textContent.startsWith('Activa la cámara'))recordStatus.textContent='Video sin audio.';
  recording.frame(now);
  updateNote(now);
}

/* ------------------------------------------------------------------ */
/* Controls                                                            */
/* ------------------------------------------------------------------ */

function paintRange(el) { el.style.setProperty('--p', ((el.value - el.min) / (el.max - el.min)) * 100 + '%'); }
function bindRange(id, get, set, out, fmt) {
  const el = $(id);
  const show = () => { paintRange(el); if (out) $(out).textContent = fmt(get()); };
  el.value = get(); show();
  el.addEventListener('input', () => { set(parseFloat(el.value)); show(); saveSettings(); });
  return () => { el.value = get(); show(); };
}
const pct = (v) => Math.round(v * 100) + '%';
const cm = (v) => (Math.abs(v) < 0.05 ? 0 : v).toFixed(1) + ' cm';
const refreshers = [];

function initControls() {
  for (const k of Object.keys(DEFAULTS.layers)) {
    const el = $('l-' + k); el.checked = S.layers[k];
    el.addEventListener('change', () => { S.layers[k] = el.checked; saveSettings(); });
  }
  const syncLayers = () => { for (const k of Object.keys(DEFAULTS.layers)) $('l-' + k).checked = S.layers[k]; };
  const PRESETS = {
    skull: { skull: true, brain: false, muscles: false, eyes: false },
    brain: { skull: false, brain: true, muscles: false, eyes: false },
    muscles: { skull: false, brain: false, muscles: true, eyes: true },
    everything: { skull: true, brain: true, muscles: true, eyes: true, outline: true, hands: true, neck: true },
  };
  document.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => { Object.assign(S.layers, PRESETS[b.dataset.preset]); syncLayers(); saveSettings(); }));

  for (const [id, key] of [['labels', 'labels'], ['tracking', 'tracking']]) {
    const el = $(id); el.checked = S[key];
    el.addEventListener('change', () => { S[key] = el.checked; saveSettings(); });
  }
  const setView = v => {
    S.view=v;
    $('view-head').setAttribute('aria-pressed',v==='head');$('view-body').setAttribute('aria-pressed',v==='body');
    $('view-tip').textContent=v==='body'?'Coloca la cámara estable y aléjate hasta incluir los pies. El cuerpo se muestra sin lente; la cara y las manos necesitan más detalle en la imagen.':'Mantén visibles la cara y los hombros para seguir el cuello.';
    $('reveal').disabled=v==='body';$('lens').disabled=v==='body';layout();saveSettings();
  };
  $('view-head').addEventListener('click',()=>setView('head'));$('view-body').addEventListener('click',()=>setView('body'));
  setView(S.view==='body'?'body':'head');
  $('auto-fit').checked=S.autoFit;
  $('auto-fit').addEventListener('change',()=>{S.autoFit=$('auto-fit').checked;alignmentFilters.forEach(f=>f.reset());saveSettings();});
  $('retry-body').addEventListener('click',()=>{if(trackingWorker)trackingWorker.postMessage({type:'retry-body'});else{bodyFailed=false;void loadBodyTracker();}});
  const setLook = (v) => { S.look = v; $('look-xray').setAttribute('aria-pressed', v === 'xray'); $('look-solid').setAttribute('aria-pressed', v === 'solid'); saveSettings(); };
  $('look-xray').addEventListener('click', () => setLook('xray'));
  $('look-solid').addEventListener('click', () => setLook('solid'));
  setLook(S.look);

  bindRange('brightness', () => S.brightness, (v) => (S.brightness = v));
  bindRange('through', () => S.through, (v) => (S.through = v));
  bindRange('feather', () => S.feather, (v) => (S.feather = v), 'o-feather', pct);
  bindRange('lens', () => S.lens, (v) => (S.lens = v));
  const rv = $('reveal'); rv.value = S.reveal; if (!rv.value) { S.reveal = 'lens-hand'; rv.value = S.reveal; }
  rv.addEventListener('change', () => { S.reveal = rv.value; saveSettings(); });

  for (const k of ['size', 'width', 'height', 'depth']) refreshers.push(bindRange('f-' + k, () => S.fit[k], (v) => (S.fit[k] = v), 'o-' + k, pct));
  for (const k of ['x', 'y', 'z']) refreshers.push(bindRange('f-' + k, () => S.fit[k], (v) => (S.fit[k] = v), 'o-' + k, cm));
  $('reset-fit').addEventListener('click', () => { Object.assign(S.fit, DEFAULTS.fit); refreshers.forEach((f) => f()); saveSettings(); });

  $('btn-start').addEventListener('click', onStartCamera);
  $('btn-start-file').addEventListener('click', () => $('file').click());
  $('btn-file').addEventListener('click', () => $('file').click());
  $('btn-flip').addEventListener('click', async () => {
    try { await startCamera(src.facing === 'user' ? 'environment' : 'user'); } catch (e) { console.warn(e); }
  });
  $('file').addEventListener('change', async (ev) => {
    const file = ev.target.files && ev.target.files[0]; ev.target.value = '';
    if (!file) return;
    try { await useFile(file); await whenReady(); if(loadError)throw loadError; $('start').hidden = true; $('btn-file').hidden = false; }
    catch (e) { startMsg(e.message || 'No se pudo abrir ese archivo.', true); }
  });
}

function startMsg(text, err) { const el = $('start-msg'); el.textContent = text; el.classList.toggle('err', !!err); }

let loadPromise = null, loadError = null;
function whenReady() { return loadPromise; }

async function onStartCamera() {
  const btn = $('btn-start'); btn.disabled = true;
  try {
    startMsg('Esperando permiso para la cámara…');
    await startCamera('user');
    if (!ready) startMsg('Cargando anatomía y seguimiento…');
    await whenReady();
    if (loadError) throw loadError;
    $('start').hidden = true; $('btn-file').hidden = false;
  } catch (e) {
    console.warn(e);
    let msg;
    if (e === loadError) msg = 'No se pudieron cargar los modelos. Recarga la página para reintentar.';
    else if (e.name === 'NoCameraApi' || !window.isSecureContext) msg = 'La cámara no está disponible aquí. Abre una dirección https:// o utiliza una foto o un video.';
    else if (e.name === 'NotAllowedError' || e.name === 'SecurityError') msg = 'El acceso a la cámara está bloqueado. Permítelo para esta página o utiliza una foto o un video.';
    else if (e.name === 'NotFoundError' || e.name === 'OverconstrainedError') msg = 'No se encontró una cámara. Puedes utilizar una foto o un video.';
    else msg = 'No se pudo activar la cámara. Puedes utilizar una foto o un video.';
    startMsg(msg, true);
  } finally { btn.disabled = false; }
}

/* ------------------------------------------------------------------ */
/* Boot                                                                */
/* ------------------------------------------------------------------ */

initControls();
layout();
loadPromise = (async () => {
  try {
    await Promise.all([loadAnatomy(), loadHandAtlas(), loadTrackers()]);
    ready = true;
    if (src.kind === 'none') startMsg('Listo.');
  } catch (e) {
    console.error(e); loadError = e;
    startMsg('No se pudieron cargar los modelos. Recarga la página para reintentar.', true);
  }
})();
requestAnimationFrame(tick);

// Test hook: ?src=<image url> uses a still picture as the source.
if (params.get('src')) {
  (async () => {
    const blob = await (await fetch(params.get('src'))).blob();
    await useFile(new File([blob], 'test', { type: blob.type }));
    await whenReady(); if(loadError)throw loadError; $('start').hidden = true; $('btn-file').hidden = false;
  })();
}
if(params.has('debug')) window.__xray = { S, pose, handSlots, stats, src, updateHands, lens, bodyOverlay };
