// Runs only with ?check in the address: measures speed and compares the drawn data with the run list.
import { loadRun } from './data.js';

export async function check({ index, state, scene, watchers, marks, setPlaying, setTime, chooseRun }) {
  // The first opening counts. Then the page opens itself four more times, to show how much was only a cold start.
  const views = [...JSON.parse(sessionStorage.getItem('views') ?? '[]'), marks];
  if (views.length < 5) {
    sessionStorage.setItem('views', JSON.stringify(views));
    setTimeout(() => location.reload(), 700);
    return;
  }
  sessionStorage.removeItem('views');
  const agent = navigator.userAgent;
  const browser = agent.includes('Chrome') ? 'Chrome' : agent.includes('Safari') ? 'Safari' : 'Other';
  let gripError = 0;
  let clampMove = 0;
  for (const run of index.runs) {
    const { place } = await loadRun(index, run);
    const at = (t, i, k) => place[(t * run.points + i) * 3 + k];
    for (let t = 0; t < run.steps; t += 1) {
      for (let k = 0; k < 3; k += 1) {
        const moved = run.gripper_mm[t][k] - run.gripper_mm[0][k];
        for (const i of run.gripped) gripError = Math.max(gripError, Math.abs(at(t, i, k) - at(0, i, k) - moved));
        for (const i of run.clamped) clampMove = Math.max(clampMove, Math.abs(at(t, i, k) - at(0, i, k)));
      }
    }
  }
  // First 5 s with nothing moving, to see what the browser does by itself. Then 30 s of playing, which counts.
  // Browsers stop drawing a page that cannot be seen. A measurement with a hidden page is thrown away and started again.
  const measure = (length) => new Promise((done, stop) => {
    const hidden = () => {
      if (!document.hidden) return;
      document.removeEventListener('visibilitychange', hidden);
      watchers.length = 0;
      stop(new Error('hidden'));
    };
    document.addEventListener('visibilitychange', hidden);
    const frames = [];
    let start;
    let before;
    watchers.push((now, work) => {
      if (state.playing && state.time > state.run.steps - 2) setTime(0);
      if (start === undefined) start = now;
      else frames.push({ at: now - start, gap: now - before, work });
      before = now;
      if (now - start >= length) {
        document.removeEventListener('visibilitychange', hidden);
        watchers.length = 0;
        done(frames);
      }
    });
  });
  const speed = (frames) => Math.round(1000 * frames.length / frames.reduce((sum, f) => sum + f.gap, 0));
  await chooseRun(index.runs[0]);
  let still;
  let frames;
  let restarts = 0;
  while (!frames) {
    while (document.hidden) await new Promise((done) => { setTimeout(done, 500); });
    await new Promise((done) => { setTimeout(done, 2000); });
    try {
      setPlaying(false);
      still = await measure(5000);
      setTime(0);
      setPlaying(true);
      frames = await measure(30000);
    } catch (error) {
      if (error.message !== 'hidden') throw error;
      restarts += 1;
    }
  }
  setPlaying(false);
  const sorted = frames.map((f) => f.gap).sort((a, b) => a - b);
  const works = frames.map((f) => f.work).sort((a, b) => a - b);
  const slow = (list) => list.filter((f) => f.gap > 25);
  const report = {
    browser, agent, first_view_s: views[0].first_view, first_opening: views[0],
    later_views_s: views.slice(1).map((v) => v.first_view), median_frame_ms: sorted[Math.floor(sorted.length / 2)],
    p95_frame_ms: sorted[Math.floor(sorted.length * 0.95)],
    frames_per_second: speed(frames), seconds_measured: 30, always_visible: true, restarts_because_hidden: restarts,
    each_5_s: [0, 1, 2, 3, 4, 5].map((k) => speed(frames.filter((f) => Math.min(5, Math.floor(f.at / 5000)) === k))),
    page_work_ms: { median: works[Math.floor(works.length / 2)], longest: works.at(-1) },
    slow_frames: slow(frames).length,
    longest_frames: slow(frames).sort((a, b) => b.gap - a.gap).slice(0, 8)
      .map((f) => `at ${(f.at / 1000).toFixed(1)} s: ${Math.round(f.gap)} ms, page work ${f.work.toFixed(1)} ms`),
    without_motion: { frames_per_second: speed(still), slow_frames: slow(still).length },
    grip_error_mm: gripError, clamp_movement_mm: clampMove, triangles: scene.renderer.info.render.triangles,
  };
  // On the public site there is no server that saves the result, so it is only shown.
  const saved = await fetch('/save-check', { method: 'POST', body: JSON.stringify(report) }).then((answer) => answer.ok, () => false);
  document.title = 'Check finished';
  document.getElementById('verdict').textContent = `${saved ? 'Check saved' : 'Check finished'}: ${report.frames_per_second} frames per second, first view ${report.first_view_s.toFixed(2)} s`;
}
