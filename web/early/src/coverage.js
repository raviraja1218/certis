// How often the true strain stays below prediction plus margin, on normal and on unfamiliar tissue.
import results from '../results.json';
import { draw } from './charts.js';

const words = (row) => row.name.replace('|', ' ');
const SERIES = [['plain', -11], ['frozen', 0], ['online', 11]];

export function drawCoverage(box) {
  const { rows, target } = results.coverage;
  const [width, left, right, top, line] = [460, 112, 22, 24, 52];
  const height = top + rows.length * line + 44;
  const x = (share) => left + share * (width - left - right);
  const svg = draw(box, 'svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': `Share of lifts inside the bound. ${rows.map((r) => `${words(r)}: plain margin ${Math.round(100 * r.plain)}%, CERTIS margin ${Math.round(100 * r.frozen)}%, CERTIS growing margin ${Math.round(100 * r.online)}%`).join('. ')}.` });
  for (const share of [0, 0.25, 0.5, 0.75, 1]) {
    draw(svg, 'line', { class: 'grid', x1: x(share), x2: x(share), y1: top, y2: height - 44 });
    draw(svg, 'text', { class: 'tick', x: x(share), y: height - 27, 'text-anchor': 'middle' }, `${100 * share}%`);
  }
  draw(svg, 'line', { class: 'goal', x1: x(target), x2: x(target), y1: top + line, y2: height - 44 });
  draw(svg, 'text', { class: 'tick', x: x(target) - 7, y: top + line + 6, 'text-anchor': 'end' }, 'target for unfamiliar tissue');
  draw(svg, 'text', { class: 'axis', x: x(0.5), y: height - 6, 'text-anchor': 'middle' }, 'Lifts that stay inside the bound');
  rows.forEach((row, i) => {
    const middle = top + (i + 0.5) * line;
    row.name.split('|').forEach((part, k, all) => {
      draw(svg, 'text', { class: 'axis', x: 0, y: middle + 4 + (k - (all.length - 1) / 2) * 15 }, part);
    });
    for (const [name, move] of SERIES) {
      const y = middle + move;
      const mark = name === 'plain'
        ? draw(svg, 'rect', { class: name, x: x(row[name]) - 4.5, y: y - 4.5, width: 9, height: 9 })
        : draw(svg, 'circle', { class: name, cx: x(row[name]), cy: y, r: 5 });
      draw(mark, 'title', {}, `${words(row)}: ${Math.round(100 * row[name])}%`);
    }
  });
}
