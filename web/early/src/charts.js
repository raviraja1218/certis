// Two small charts that share the step of the 3D replay. Scales are the same for all runs, so runs can be compared.
const NS = 'http://www.w3.org/2000/svg';
const LEFT = 30;
const RIGHT = 8;
const TOP = 8;
const BOTTOM = 20;

export function draw(parent, name, attributes, text) {
  const part = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) part.setAttribute(key, value);
  if (text !== undefined) part.textContent = text;
  parent.append(part);
  return part;
}

export class Chart {
  // lines: list of { key, kind: 'line' or 'dots' }. onpick(step) is called when a visitor clicks or drags.
  constructor(box, { top, ticks, lines, limit, digits, unit, onpick }) {
    Object.assign(this, { box, top, ticks, lines, limit, digits, unit });
    this.step = 0;
    this.svg = draw(box, 'svg', { 'aria-hidden': 'true' });
    this.tip = document.createElement('p');
    this.tip.className = 'tip';
    this.tip.hidden = true;
    box.append(this.tip);
    const at = (event) => {
      const place = (event.clientX - box.getBoundingClientRect().left - LEFT) / (this.width - LEFT - RIGHT);
      return Math.round(Math.min(1, Math.max(0, place)) * (this.run.steps - 1));
    };
    box.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      box.setPointerCapture(event.pointerId);
      onpick(at(event));
      this.#hover(at(event));
    });
    box.addEventListener('pointermove', (event) => {
      if (event.buttons & 1) onpick(at(event));
      this.#hover(at(event));
    });
    for (const name of ['pointerleave', 'pointercancel']) box.addEventListener(name, () => this.#hover(null));
    new ResizeObserver(() => { if (this.run) this.#render(); }).observe(box);
  }

  setRun(run) {
    this.run = run;
    this.step = 0;
    this.#render();
  }

  x(step) { return LEFT + (step / (this.run.steps - 1)) * (this.width - LEFT - RIGHT); }

  y(value) { return this.height - BOTTOM - (value / this.top) * (this.height - TOP - BOTTOM); }

  #render() {
    const { svg, run } = this;
    this.width = this.box.clientWidth;
    this.height = this.box.clientHeight;
    svg.setAttribute('viewBox', `0 0 ${this.width} ${this.height}`);
    svg.replaceChildren();
    for (const tick of this.ticks) {
      const y = this.y(tick);
      draw(svg, 'line', { class: 'grid', x1: LEFT, x2: this.width - RIGHT, y1: y, y2: y });
      draw(svg, 'text', { class: 'tick', x: LEFT - 6, y: y + 4, 'text-anchor': 'end' }, String(tick));
    }
    const ends = [[0, 'start'], [20, 'middle'], [40, 'end']];
    for (const [tick, anchor] of ends) {
      draw(svg, 'text', { class: 'tick', x: this.x(tick), y: this.height - 4, 'text-anchor': anchor }, tick === 0 ? 'step 0' : String(tick));
    }
    if (this.limit) {
      const y = this.y(run[this.limit]);
      draw(svg, 'line', { class: 'limit', x1: LEFT, x2: this.width - RIGHT, y1: y, y2: y });
      draw(svg, 'text', { class: 'limit-name', x: LEFT + 4, y: y - 5 }, 'tear limit');
    }
    if (run.tear_step >= 0) {
      const x = this.x(run.tear_step);
      draw(svg, 'line', { class: 'tear', x1: x, x2: x, y1: TOP, y2: this.height - BOTTOM });
    }
    // The whole curve is faint. The part up to the current step is drawn again in full strength.
    this.done = [];
    for (const { key, kind } of this.lines) {
      const places = run[key].map((v, t) => [this.x(t), this.y(v)]);
      if (kind === 'line') {
        const path = (list) => `M${list.map((p) => p.map((v) => v.toFixed(2)).join(' ')).join('L')}`;
        draw(svg, 'path', { class: `line ${key} later`, d: path(places) });
        const now = draw(svg, 'path', { class: `line ${key}`, d: '' });
        this.done.push((step) => now.setAttribute('d', path(places.slice(0, step + 1))));
      } else {
        const dots = places.map(([cx, cy]) => draw(svg, 'circle', { class: `dots ${key}`, cx, cy, r: 1.7 }));
        this.done.push((step) => dots.forEach((dot, t) => dot.classList.toggle('later', t > step)));
      }
    }
    this.guide = draw(svg, 'line', { class: 'guide', y1: TOP, y2: this.height - BOTTOM, visibility: 'hidden' });
    this.cursor = draw(svg, 'line', { class: 'cursor', y1: TOP, y2: this.height - BOTTOM });
    this.spot = draw(svg, 'circle', { class: 'spot', r: 4 });
    this.moveTo(this.step);
  }

  moveTo(step) {
    this.step = step;
    this.#showTip();
    for (const update of this.done) update(step);
    const x = this.x(step);
    this.cursor.setAttribute('x1', x);
    this.cursor.setAttribute('x2', x);
    this.spot.setAttribute('cx', x);
    this.spot.setAttribute('cy', this.y(this.run[this.lines.at(-1).key][step]));
  }

  // At the current step the heading already shows the values.
  #showTip() { this.tip.hidden = (this.hovered ?? this.step) === this.step; }

  #hover(step) {
    this.hovered = step;
    this.#showTip();
    this.guide.setAttribute('visibility', step === null ? 'hidden' : 'visible');
    if (step === null) return;
    const x = this.x(step);
    this.guide.setAttribute('x1', x);
    this.guide.setAttribute('x2', x);
    const values = this.lines.map(({ key, name }) => `${name} ${this.run[key][step].toFixed(this.digits)}${this.unit}`).reverse();
    this.tip.textContent = `Step ${step}: ${values.join(', ')}`;
    const half = this.tip.offsetWidth / 2;
    this.tip.style.left = `${Math.min(this.width - half, Math.max(half, x))}px`;
  }
}
