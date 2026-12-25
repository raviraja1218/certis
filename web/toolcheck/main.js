import * as THREE from 'three/webgpu';
import * as ort from 'onnxruntime-web/webgpu';

const agent = navigator.userAgent;
const browser = agent.includes('Chrome') ? 'Chrome' : agent.includes('Safari') ? 'Safari' : 'Other';
const results = {};

async function check(name, func) {
  let pass = false;
  let detail = '';
  try {
    [pass, detail] = await func();
  } catch (err) {
    detail = String(err.message ?? err);
  }
  results[name] = { pass, detail };
  const item = document.createElement('li');
  item.className = pass ? 'pass' : 'fail';
  item.textContent = `${pass ? 'PASS' : 'FAIL'}  ${name}: ${detail}`;
  document.getElementById('log').append(item);
}

async function draw(forceWebGL) {
  const renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL });
  renderer.setSize(320, 220);
  document.getElementById('views').append(renderer.domElement);
  await renderer.init();
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 320 / 220, 0.1, 10);
  camera.position.z = 4;
  const light = new THREE.DirectionalLight(0xffffff, 3);
  light.position.set(1, 1, 2);
  const block = new THREE.Mesh(
    new THREE.BoxGeometry(1.6, 1, 0.4),
    new THREE.MeshStandardMaterial({ color: 0x2dd4bf }),
  );
  scene.add(block, light, new THREE.AmbientLight(0xffffff, 0.6));
  let frames = 0;
  await new Promise((finish) => {
    renderer.setAnimationLoop(() => {
      block.rotation.y += 0.02;
      block.rotation.x = 0.4;
      renderer.render(scene, camera);
      frames += 1;
      if (frames === 60) finish();
    });
  });
  const target = new THREE.RenderTarget(64, 64);
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  renderer.setRenderTarget(null);
  const pixel = await renderer.readRenderTargetPixelsAsync(target, 32, 32, 1, 1);
  const drawn = pixel[1] > 20 && pixel[1] > pixel[0];
  return [renderer.backend.isWebGPUBackend ? 'WebGPU' : 'WebGL2', drawn];
}

const reference = await (await fetch('/reference.json')).json();

async function infer(provider) {
  const session = await ort.InferenceSession.create('/tiny.onnx', { executionProviders: [provider] });
  const x = new ort.Tensor('float32', Float32Array.from(reference.x), reference.shape);
  const start = performance.now();
  const y = await (await session.run({ x })).y.getData();
  const time = performance.now() - start;
  let diff = 0;
  let size = 0;
  reference.y.forEach((value, i) => {
    diff = Math.max(diff, Math.abs(y[i] - value));
    size = Math.max(size, Math.abs(value));
  });
  await session.release();
  const error = diff / size;
  return [y.length === reference.y.length && error < 1e-4,
    `relative error ${error.toExponential(1)}, first run ${time.toFixed(0)} ms`];
}

await check('3D automatic', async () => {
  const [used, drawn] = await draw(false);
  return [drawn, `${used}, block visible: ${drawn}`];
});
await check('3D WebGL2 fallback', async () => {
  const [used, drawn] = await draw(true);
  return [drawn && used === 'WebGL2', `${used}, block visible: ${drawn}`];
});
await check('ONNX WASM', () => infer('wasm'));
await check('ONNX WebGPU', async () => {
  if (!navigator.gpu) return [false, 'no WebGPU here, use WASM'];
  return infer('webgpu');
});

const report = { browser, agent, results };
await fetch('/save', { method: 'POST', body: JSON.stringify(report) });
document.getElementById('done').textContent = `Finished and saved for ${browser}`;
