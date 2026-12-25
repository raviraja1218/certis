import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as ort from 'onnxruntime-web/webgpu';

const agent = navigator.userAgent;
const browser = agent.includes('Chrome') ? 'Chrome' : agent.includes('Safari') ? 'Safari' : 'Other';
const show = (id, text) => { document.getElementById(id).textContent = text; };

function log(pass, text) {
  const item = document.createElement('li');
  item.className = pass ? 'pass' : 'fail';
  item.textContent = `${pass ? 'PASS' : 'FAIL'}  ${text}`;
  document.getElementById('log').append(item);
}

const data = await (await fetch('/reference.json')).json();
const size = data.points.length;

async function infer(provider) {
  const session = await ort.InferenceSession.create('/tiny.onnx', { executionProviders: [provider] });
  const x = new ort.Tensor('float32', Float32Array.from(data.x), [data.x.length / 6, 6]);
  const y = Float32Array.from(await (await session.run({ x })).y.getData());
  await session.release();
  let diff = 0;
  let largest = 0;
  data.network.forEach((value, i) => {
    diff = Math.max(diff, Math.abs(y[i] - value));
    largest = Math.max(largest, Math.abs(value));
  });
  const error = y.length === data.network.length ? diff / largest : Infinity;
  log(error < 1e-4, `${provider} matches Python, relative error ${error.toExponential(1)}`);
  return [y, error];
}

function makeMesh(material) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(data.points), 3));
  geometry.setIndex(data.faces);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  return mesh;
}

function pose(mesh, moves, frame) {
  const position = mesh.geometry.attributes.position;
  for (let i = 0; i < size; i += 1) position.array[i] = data.points[i] + moves[frame * size + i];
  position.needsUpdate = true;
  mesh.geometry.computeVertexNormals();
}

const errors = {};
let network;
[network, errors.wasm] = await infer('wasm');
if (navigator.gpu) {
  try {
    [network, errors.webgpu] = await infer('webgpu');
  } catch (err) {
    log(true, `WebGPU not usable, WASM is used instead (${err.message})`);
  }
} else {
  log(true, 'No WebGPU in this browser, WASM is used instead');
}

const renderer = new THREE.WebGPURenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(760, 420);
document.getElementById('view').append(renderer.domElement);
await renderer.init();
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 760 / 420, 0.1, 500);
camera.up.set(0, 0, 1);
camera.position.set(24, -38, 20);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(10, 5, 4);
controls.update();
const light = new THREE.DirectionalLight(0xffffff, 3);
light.position.set(10, -20, 30);
const tissue = makeMesh(new THREE.MeshStandardMaterial({ color: 0x2dd4bf, flatShading: true, side: THREE.DoubleSide }));
const solver = makeMesh(new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.35 }));
scene.add(tissue, solver, light, new THREE.AmbientLight(0xffffff, 0.7));

async function picture(frame) {
  pose(tissue, network, frame);
  pose(solver, data.solver, frame);
  const target = new THREE.RenderTarget(128, 128);
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  renderer.setRenderTarget(null);
  return renderer.readRenderTargetPixelsAsync(target, 0, 0, 128, 128);
}

const first = await picture(0);
const last = await picture(data.frames - 1);
let changed = 0;
for (let i = 0; i < first.length; i += 4) changed += Math.abs(first[i + 1] - last[i + 1]) > 20;
const moving = changed > 100;
log(moving, `mesh moves on screen, ${changed} of 16384 pixels changed`);

const start = performance.now();
renderer.setAnimationLoop(() => {
  const phase = ((performance.now() - start) / 2500) % 2;
  const frame = Math.round((phase < 1 ? phase : 2 - phase) * (data.frames - 1));
  pose(tissue, network, frame);
  pose(solver, data.solver, frame);
  renderer.render(scene, camera);
  show('live', `Frame ${frame} of ${data.frames - 1}, gripper force ${data.force[frame].toFixed(3)} N`);
});

const drawnWith = renderer.backend.isWebGPUBackend ? 'WebGPU' : 'WebGL2';
await fetch('/save', { method: 'POST', body: JSON.stringify({ browser, agent, drawnWith, moving, errors }) });
show('done', `Finished and saved for ${browser}, drawn with ${drawnWith}`);
