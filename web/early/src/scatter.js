// The test runs of the pilot: does the physics check follow the true error?
import results from '../results.json';
import { draw } from './charts.js';

const nice = (value, step) => Math.ceil(value / step) * step;

export function drawScatter(box) {
  const dots = results.dots;
  const [right, top] = [nice(Math.max(...dots.map((d) => d[0])) * 1.03, 0.02), nice(Math.max(...dots.map((d) => d[1])) * 1.03, 0.02)];
  const [width, height, left, bottom] = [460, 320, 48, 46];
  const x = (v) => left + (v / right) * (width - left - 18);
  const y = (v) => height - bottom - (v / top) * (height - bottom - 12);
  const svg = draw(box, 'svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': 'Scatter plot: runs with a larger force imbalance tend to have a larger strain error.' });
  const ticks = (end) => Array.from({ length: Math.round(end / 0.02) + 1 }, (_, i) => i * 0.02);
  for (const v of ticks(top)) {
    draw(svg, 'line', { class: 'grid', x1: left, x2: width - 18, y1: y(v), y2: y(v) });
    draw(svg, 'text', { class: 'tick', x: left - 7, y: y(v) + 4, 'text-anchor': 'end' }, v === 0 ? '0' : v.toFixed(2));
  }
  for (const v of ticks(right)) draw(svg, 'text', { class: 'tick', x: x(v), y: height - bottom + 17, 'text-anchor': 'middle' }, v === 0 ? '0' : v.toFixed(2));
  draw(svg, 'text', { class: 'axis', x: (left + width - 18) / 2, y: height - 6, 'text-anchor': 'middle' }, 'Force imbalance found by the check, mm');
  draw(svg, 'text', { class: 'axis', x: 0, y: 0, 'text-anchor': 'middle', transform: `translate(11 ${(height - bottom + 12) / 2}) rotate(-90)` }, 'True strain error');
  for (const [signal, error, assumed] of dots) {
    const dot = draw(svg, 'circle', { class: assumed ? 'known' : 'other', cx: x(signal), cy: y(error), r: 4.5 });
    draw(dot, 'title', {}, `Imbalance ${signal.toFixed(3)} mm, strain error ${error.toFixed(3)}`);
  }
}
