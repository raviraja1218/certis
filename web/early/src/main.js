import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';
import './style.css';
import { loadIndex, loadRun } from './data.js';
import { RISK, STRAIN, STRAIN_TOP, cssColor, cssRamp } from './colors.js';
import { Scene } from './scene.js';
import { Chart } from './charts.js';
import { drawCoverage } from './coverage.js';
import { drawScatter } from './scatter.js';

const STEPS_PER_SECOND = 8;
const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const state = { time: 0, playing: false, run: null };
let scene;
let charts;
let index;
let dirty = true;
let shown = -1;

function verdictOf(run, step) {
  if (run.tear_step >= 0 && step >= run.tear_step) return ['torn', `Torn at step ${run.tear_step}`];
  const share = run.band_strain[step] / run.tear_limit;
  if (share >= 0.9) return ['close', 'Close to the tear limit'];
  return ['safe', 'Below the tear limit'];
}

function showNumbers() {
  const { run } = state;
  const step = Math.floor(state.time + 1e-6);
  if (step === shown) return;
  shown = step;
  $('step').value = step;
  $('count').textContent = `Step ${step} of ${run.steps - 1}`;
  $('strain').textContent = run.band_strain[step].toFixed(3);
  $('share').textContent = `${Math.round(100 * run.band_strain[step] / run.tear_limit)}%`;
  $('force').textContent = run.force_n[step].toFixed(2);
  $('sensor').textContent = run.sensor_n[step].toFixed(2);
  for (const chart of Object.values(charts)) chart.moveTo(step);
  const [kind, words] = verdictOf(run, step);
  if ($('verdict').textContent !== words) $('verdict').textContent = words;
  $('verdict').dataset.kind = kind;
}

function setTime(time) {
  state.time = Math.min(Math.max(time, 0), state.run.steps - 1);
  dirty = true;
}

function setPlaying(playing) {
  if (playing && state.time >= state.run.steps - 1) setTime(0);
  state.playing = playing;
  $('play').textContent = playing ? 'Pause' : 'Play';
}

// The slider track shows the whole run at once: every step has the color of its tear risk.
function drawRibbon() {
  const canvas = $('ribbon');
  const { run } = state;
  canvas.width = run.steps;
  canvas.height = 1;
  const pen = canvas.getContext('2d');
  run.band_strain.forEach((strain, i) => {
    pen.fillStyle = cssColor(RISK, strain / run.tear_limit);
    pen.fillRect(i, 0, 1, 1);
  });
  $('tear-mark').hidden = run.tear_step < 0;
  $('tear-mark').style.setProperty('--at', run.tear_step / (run.steps - 1));
}

function fillList(list, pairs) {
  list.replaceChildren(...pairs.map(([name, value]) => {
    const row = document.createElement('div');
    const [dt, dd] = [document.createElement('dt'), document.createElement('dd')];
    dt.textContent = name;
    dd.textContent = value;
    row.append(dt, dd);
    return row;
  }));
}

function fillTable(run) {
  $('numbers').replaceChildren(...run.band_strain.map((strain, t) => {
    const row = document.createElement('tr');
    const values = [t, strain.toFixed(3), `${Math.round(100 * strain / run.tear_limit)}%`, run.force_n[t].toFixed(2), run.sensor_n[t].toFixed(2)];
    row.append(...values.map((value) => Object.assign(document.createElement('td'), { textContent: value })));
    if (t === run.tear_step) row.className = 'torn';
    return row;
  }));
}

function makeCharts() {
  const onpick = (step) => { setPlaying(false); setTime(step); };
  charts = {
    strain: new Chart($('strain-plot'), {
      top: 0.5, ticks: [0, 0.25, 0.5], limit: 'tear_limit', digits: 3, unit: '', onpick,
      lines: [{ key: 'band_strain', name: 'strain', kind: 'line' }],
    }),
    force: new Chart($('force-plot'), {
      top: 1.8, ticks: [0, 0.5, 1, 1.5], digits: 2, unit: ' N', onpick,
      lines: [{ key: 'sensor_n', name: 'sensor', kind: 'dots' }, { key: 'force_n', name: 'true', kind: 'line' }],
    }),
  };
}

async function chooseRun(run) {
  const data = await loadRun(index, run);
  state.run = run;
  shown = -1;
  scene.setRun(run, data);
  $('step').max = run.steps - 1;
  for (const chart of Object.values(charts)) chart.setRun(run);
  fillTable(run);
  fillList($('tissue'), [
    ['Tear limit', `strain ${run.tear_limit.toFixed(3)}`], ['Material law', run.law], ['Shear modulus', `${run.shear_kpa.toFixed(1)} kPa`],
    ['Thickness', `${run.thickness_mm.toFixed(1)} mm`], ['Attachment band', `${run.band_width_mm.toFixed(1)} mm`],
  ]);
  $('why').textContent = `Seed ${run.seed} of the 100-run pilot. Picked by a fixed rule: ${run.rule}.`;
  for (const button of $('runs').children) button.setAttribute('aria-pressed', button.dataset.seed === String(run.seed));
  drawRibbon();
  setTime(0);
}

function setView(view) {
  scene.view = view;
  $('show-risk').setAttribute('aria-pressed', view === 'risk');
  $('show-strain').setAttribute('aria-pressed', view === 'strain');
  $('scale').style.background = cssRamp(view === 'risk' ? RISK : STRAIN);
  const ticks = view === 'risk' ? ['0%', '50%', '100% of limit'] : ['0', String(STRAIN_TOP / 2), `${STRAIN_TOP} or more`];
  $('ticks').replaceChildren(...ticks.map((text) => Object.assign(document.createElement('span'), { textContent: text })));
  $('scale-note').textContent = view === 'risk'
    ? 'Only the band by the clamp is checked. The white dot marks its highest strain, and is faint when it is on the far side.'
    : 'Strain is high near the gripper too, but only the band by the clamp is checked for tears.';
  dirty = true;
}

function connect() {
  for (const run of index.runs) {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.seed = run.seed;
    const end = document.createElement('span');
    end.textContent = run.tear_step >= 0 ? `tears at step ${run.tear_step}` : 'no tear';
    end.className = run.tear_step >= 0 ? 'torn' : 'whole';
    button.append(run.title, end);
    button.addEventListener('click', () => chooseRun(run).then(() => setPlaying(!calm), fail));
    $('runs').append(button);
  }
  const jump = (by) => { setPlaying(false); setTime(Math.floor(state.time + 1e-6) + by); };
  $('play').addEventListener('click', () => setPlaying(!state.playing));
  $('back').addEventListener('click', () => jump(-1));
  $('next').addEventListener('click', () => jump(1));
  $('step').addEventListener('input', () => { setPlaying(false); setTime(Number($('step').value)); });
  $('reset').addEventListener('click', () => { scene.home(); dirty = true; });
  $('show-risk').addEventListener('click', () => setView('risk'));
  $('show-strain').addEventListener('click', () => setView('strain'));
  addEventListener('keydown', (event) => {
    if (event.target.closest('button, input') || event.metaKey || event.ctrlKey || event.altKey) return;
    const act = { ' ': () => setPlaying(!state.playing), ArrowLeft: () => jump(-1), ArrowRight: () => jump(1) }[event.key];
    if (act) { event.preventDefault(); act(); }
  });
  scene.controls.addEventListener('change', () => { dirty = true; });
  scene.onchange = () => { dirty = true; };
}

function fail(error) {
  $('verdict').dataset.kind = 'torn';
  $('verdict').textContent = error.message;
}

let last = 0;
const watchers = [];
function frame(now) {
  requestAnimationFrame(frame);
  const begun = performance.now();
  const seconds = Math.min((now - last) / 1000, 0.1);
  last = now;
  if (state.playing) {
    setTime(state.time + seconds * STEPS_PER_SECOND);
    if (state.time >= state.run.steps - 1) setPlaying(false);
  }
  scene.controls.update();
  if (dirty) {
    scene.show(state.time);
    showNumbers();
    scene.draw();
    dirty = false;
  }
  const work = performance.now() - begun;
  for (const watch of watchers) watch(now, work);
}

// Seconds since the page was opened, for ?check.
const marks = {};
const mark = (name) => { marks[name] = Math.round(performance.now()) / 1000; };

try {
  mark('code_ready');
  index = await loadIndex();
  mark('run_list_loaded');
  scene = new Scene($('view'), index.faces);
  mark('scene_built');
  connect();
  makeCharts();
  drawCoverage($('coverage'));
  drawScatter($('scatter'));
  setView('risk');
  await chooseRun(index.runs.find((r) => r.title === 'Early tear') ?? index.runs[0]);
  mark('first_run_loaded');
  requestAnimationFrame((now) => {
    last = now;
    frame(now);
    mark('first_view');
    setPlaying(!calm);
    for (const run of index.runs) loadRun(index, run).catch(() => {});
    if (new URLSearchParams(location.search).has('charts')) {
      import('./check_charts.js').then(({ checkCharts }) => checkCharts({ index, charts, scene, setPlaying, setTime, chooseRun }));
    }
    if (new URLSearchParams(location.search).has('check')) {
      import('./check.js').then(({ check }) => check({ index, state, scene, watchers, marks, setPlaying, setTime, chooseRun }));
    }
  });
} catch (error) {
  fail(error);
}
