// Reads the files made by export/early_runs.py.
export async function loadIndex() {
  const answer = await fetch('./data/runs.json');
  if (!answer.ok) throw new Error('The run list could not be loaded. Reload the page.');
  return answer.json();
}

const loaded = new Map();

export function loadRun(index, run) {
  if (!loaded.has(run.file)) {
    loaded.set(run.file, fetch(`./data/${run.file}`).then(async (answer) => {
      if (!answer.ok) throw new Error(`Run ${run.seed} could not be loaded. Choose another run or reload the page.`);
      const raw = await answer.arrayBuffer();
      const size = run.steps * run.points;
      if (raw.byteLength !== size * 8) throw new Error(`Run ${run.seed} is incomplete. Reload the page.`);
      return {
        place: Float32Array.from(new Int16Array(raw, 0, size * 3), (v) => v * index.step_mm),
        strain: Float32Array.from(new Uint16Array(raw, size * 6, size), (v) => v * index.step_strain),
      };
    }).catch((error) => { loaded.delete(run.file); throw error; }));
  }
  return loaded.get(run.file);
}
