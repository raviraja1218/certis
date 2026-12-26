import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RISK, STRAIN, STRAIN_TOP, TISSUE, makeRamp } from './colors.js';

const RAMPS = { risk: makeRamp(RISK), strain: makeRamp(STRAIN) };
const REST = new THREE.Color(TISSUE);
const HOME = { target: [51, 24, 7], from: [-48, -128, 74] };

export class Scene {
  constructor(canvas, faces) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    // Asking for shader errors makes the page wait for the graphics card. Only useful while developing.
    this.renderer.debug.checkShaderErrors = import.meta.env.DEV;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#0e1116');
    this.scene.fog = new THREE.Fog('#0e1116', 1, 2);
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 1500);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 70;
    this.controls.maxDistance = 420;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    canvas.style.touchAction = 'pan-y';
    this.view = 'risk';

    this.#lights();
    this.#table();
    this.#tissue(faces);
    this.#gripper();
    new ResizeObserver(() => this.#fit()).observe(canvas.parentElement);
    this.#fit();
    this.home();
  }

  #lights() {
    this.scene.add(new THREE.HemisphereLight('#f4f8ff', '#3a4450', 1.7));
    const key = new THREE.DirectionalLight('#ffffff', 2.3);
    key.position.set(10, -70, 150);
    key.target.position.set(45, 25, 0);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -90, right: 90, top: 90, bottom: -90, near: 10, far: 320 });
    key.shadow.normalBias = 0.6;
    key.shadow.radius = 5;
    this.scene.add(key, key.target);
  }

  #table() {
    const table = new THREE.Mesh(
      new THREE.CircleGeometry(170, 96),
      new THREE.MeshPhongMaterial({ color: '#1b222b', specular: '#000000' }),
    );
    table.position.set(45, 25, -1.2);
    table.receiveShadow = true;
    this.scene.add(table);
    this.clamp = new THREE.Mesh(
      new THREE.BoxGeometry(9, 58, 1),
      new THREE.MeshPhongMaterial({ color: '#4a535e', specular: '#20262c', shininess: 30 }),
    );
    this.clamp.castShadow = true;
    this.clamp.receiveShadow = true;
    this.scene.add(this.clamp);
  }

  #tissue(faces) {
    const count = Math.max(...faces) + 1;
    this.geometry = new THREE.BufferGeometry();
    for (const name of ['position', 'color']) {
      const values = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
      values.setUsage(THREE.DynamicDrawUsage);
      this.geometry.setAttribute(name, values);
    }
    this.geometry.setIndex(faces);
    const skin = new THREE.Mesh(this.geometry, new THREE.MeshPhongMaterial({
      vertexColors: true, specular: '#1c1c1c', shininess: 28, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    }));
    skin.castShadow = true;
    skin.receiveShadow = true;
    skin.frustumCulled = false;
    const lines = new THREE.Mesh(this.geometry, new THREE.MeshBasicMaterial({
      color: '#0e1116', wireframe: true, transparent: true, opacity: 0.13,
    }));
    lines.frustumCulled = false;
    this.scene.add(skin, lines);
    // Solid where it can be seen, faint where the tissue is in front of it.
    const ball = new THREE.SphereGeometry(1.2, 20, 14);
    const solid = new THREE.Mesh(ball, new THREE.MeshBasicMaterial({ color: '#ffffff' }));
    const faint = new THREE.Mesh(ball, new THREE.MeshBasicMaterial({
      color: '#ffffff', depthTest: false, transparent: true, opacity: 0.3,
    }));
    faint.renderOrder = 2;
    this.peak = new THREE.Group();
    this.peak.add(solid, faint);
    this.scene.add(this.peak);
  }

  #gripper() {
    const steel = new THREE.MeshPhongMaterial({ color: '#8f99a5', specular: '#8a929c', shininess: 60 });
    const jaw = new THREE.BoxGeometry(10, 9, 1.3);
    this.jaws = [new THREE.Mesh(jaw, steel), new THREE.Mesh(jaw, steel)];
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(1.7, 1.7, 120, 24), steel);
    const way = new THREE.Vector3(0.82, 0, 0.57).normalize();
    shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), way);
    shaft.position.copy(way).multiplyScalar(63);
    const hinge = new THREE.Mesh(new THREE.SphereGeometry(3, 24, 16), steel);
    hinge.position.copy(way).multiplyScalar(4);
    this.tool = new THREE.Group();
    this.tool.add(...this.jaws, shaft, hinge);
    this.tool.traverse((part) => { part.castShadow = true; });
    this.trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: '#2dd4bf' }));
    this.trail.frustumCulled = false;
    this.scene.add(this.tool, this.trail);
  }

  setRun(run, data) {
    this.run = run;
    this.data = data;
    const rest = data.place;
    this.inBand = Float32Array.from({ length: run.points }, (_, i) => (
      1 - THREE.MathUtils.smoothstep(rest[i * 3], run.band_width_mm - 0.5, run.band_width_mm + 2.5)));
    // The highest strain lies about 2 mm inside the tissue. The dot sits on the nearest surface point.
    this.peakPoint = run.peak_mm.map((spot, t) => {
      let best = 0;
      let least = Infinity;
      for (let i = 0; i < run.points; i += 1) {
        const at = (t * run.points + i) * 3;
        const far = Math.hypot(data.place[at] - spot[0], data.place[at + 1] - spot[1], data.place[at + 2] - spot[2]);
        if (far < least) [best, least] = [i, far];
      }
      return best;
    });
    const high = run.thickness_mm;
    this.clamp.scale.z = high + 5;
    this.clamp.position.set(-4.4, 25, (high + 5) / 2 - 1.2);
    this.jaws[0].position.set(-1.5, 0, high / 2 + 0.7);
    this.jaws[1].position.set(-1.5, 0, -high / 2 - 0.7);
    this.trail.geometry.dispose();
    this.trail.geometry = new THREE.BufferGeometry().setFromPoints(run.gripper_mm.map((p) => new THREE.Vector3(...p)));
  }

  // time is a step number. Between two saved steps the shape is drawn part way, so that motion looks smooth.
  show(time) {
    const { run, data } = this;
    const low = Math.min(Math.floor(time), run.steps - 1);
    const high = Math.min(low + 1, run.steps - 1);
    const part = time - low;
    const between = (a, b) => a + (b - a) * part;
    const { position, color } = this.geometry.attributes;
    const [a, b] = [low * run.points, high * run.points];
    const ramp = RAMPS[this.view];
    for (let i = 0; i < run.points; i += 1) {
      for (let k = 0; k < 3; k += 1) {
        position.array[i * 3 + k] = between(data.place[(a + i) * 3 + k], data.place[(b + i) * 3 + k]);
      }
      const strain = between(data.strain[a + i], data.strain[b + i]);
      const share = Math.min(1, strain / (this.view === 'risk' ? run.tear_limit : STRAIN_TOP));
      const at = Math.round(share * 255) * 3;
      const mix = this.view === 'risk' ? this.inBand[i] : 1;
      color.array[i * 3] = REST.r + (ramp[at] - REST.r) * mix;
      color.array[i * 3 + 1] = REST.g + (ramp[at + 1] - REST.g) * mix;
      color.array[i * 3 + 2] = REST.b + (ramp[at + 2] - REST.b) * mix;
    }
    position.needsUpdate = true;
    color.needsUpdate = true;
    this.geometry.computeVertexNormals();
    const mid = (list) => list[low].map((v, k) => between(v, list[high][k]));
    this.tool.position.set(...mid(run.gripper_mm));
    this.peak.position.fromArray(position.array, this.peakPoint[low] * 3);
    this.peak.visible = low > 0;
    this.trail.geometry.setDrawRange(0, low + 1);
  }

  home() {
    // Farther away on narrow screens, so that the gripper stays in the picture.
    const away = THREE.MathUtils.clamp(1.8 / this.camera.aspect, 1.15, 2.1);
    this.controls.target.set(...HOME.target);
    this.camera.position.set(...HOME.target).add(new THREE.Vector3(...HOME.from).multiplyScalar(away));
    this.controls.update();
  }

  #fit() {
    const { clientWidth: width, clientHeight: height } = this.renderer.domElement.parentElement;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.onchange?.();
  }

  draw() {
    const far = this.camera.position.distanceTo(this.controls.target);
    this.scene.fog.near = far + 45;
    this.scene.fog.far = far + 165;
    this.renderer.render(this.scene, this.camera);
  }
}
