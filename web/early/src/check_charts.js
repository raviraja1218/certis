// Runs only with ?charts in the address: goes through every step of every run and compares the page with the run list.
export async function checkCharts({ index, charts, scene, setPlaying, setTime, chooseRun }) {
  const text = (id) => document.getElementById(id).textContent;
  const drawn = () => new Promise((done) => { requestAnimationFrame(() => requestAnimationFrame(done)); });
  const wrong = [];
  let compared = 0;
  const same = (name, shown, right) => {
    compared += 1;
    if (shown !== right) wrong.push(`${name}: shown ${shown}, should be ${right}`);
  };
  for (const run of index.runs) {
    await chooseRun(run);
    setPlaying(false);
    for (let step = 0; step < run.steps; step += 1) {
      setTime(step);
      await drawn();
      const place = `${run.title} step ${step}`;
      same(`${place} strain`, text('strain'), run.band_strain[step].toFixed(3));
      same(`${place} share`, text('share'), `${Math.round(100 * run.band_strain[step] / run.tear_limit)}%`);
      same(`${place} force`, text('force'), run.force_n[step].toFixed(2));
      same(`${place} sensor`, text('sensor'), run.sensor_n[step].toFixed(2));
      same(`${place} slider`, document.getElementById('step').value, String(step));
      for (const [chart, values] of [[charts.strain, run.band_strain], [charts.force, run.force_n]]) {
        // Read the drawn dot back into a step and a value.
        const dot = [chart.spot.getAttribute('cx'), chart.spot.getAttribute('cy')].map(Number);
        const zero = [chart.x(0), chart.y(0)];
        const back = [(dot[0] - zero[0]) / (chart.x(1) - zero[0]), (dot[1] - zero[1]) / (chart.y(1) - zero[1])];
        same(`${place} dot`, `${back[0].toFixed(3)} ${back[1].toFixed(4)}`, `${step.toFixed(3)} ${values[step].toFixed(4)}`);
      }
      const grip = scene.tool.position.toArray().map((v) => v.toFixed(3)).join(' ');
      same(`${place} 3D gripper`, grip, run.gripper_mm[step].map((v) => v.toFixed(3)).join(' '));
    }
  }
  // A click on a chart must move everything to that step.
  for (const chart of Object.values(charts)) {
    for (const step of [7, 31]) {
      const box = chart.box.getBoundingClientRect();
      const event = { clientX: box.left + chart.x(step), clientY: box.top + 20, button: 0, buttons: 1, pointerId: 1, bubbles: true };
      chart.box.setPointerCapture = () => {};
      chart.box.dispatchEvent(new PointerEvent('pointerdown', event));
      delete chart.box.setPointerCapture;
      await drawn();
      same('step after a click', text('count'), `Step ${step} of 40`);
    }
  }
  const agent = navigator.userAgent;
  const browser = agent.includes('Chrome') ? 'Chrome' : agent.includes('Safari') ? 'Safari' : 'Other';
  const report = { kind: 'charts', browser, compared, wrong: wrong.length, first_wrong: wrong.slice(0, 5) };
  await fetch('/save-check', { method: 'POST', body: JSON.stringify(report) });
  document.title = 'Check finished';
  document.getElementById('verdict').textContent = `Charts checked: ${compared} values, ${wrong.length} wrong`;
}
