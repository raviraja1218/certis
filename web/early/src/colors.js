import { Color } from 'three';

// Share of the tear limit. Red begins at the limit itself.
export const RISK = [[0, '#1c9c90'], [0.5, '#5fc7a0'], [0.75, '#f2c14e'], [0.92, '#f08a24'], [1, '#e5383b']];
// Strain, readable with color blindness (cividis).
export const STRAIN = [[0, '#00224e'], [0.25, '#434e6c'], [0.5, '#7d7c78'], [0.75, '#bcae6c'], [1, '#fee838']];
export const STRAIN_TOP = 0.6;
export const TISSUE = '#a99a98';

export function makeRamp(stops, size = 256) {
  const table = new Float32Array(size * 3);
  const colors = stops.map(([at, hex]) => [at, new Color(hex)]);
  const mixed = new Color();
  for (let i = 0; i < size; i += 1) {
    const at = i / (size - 1);
    const next = Math.max(1, colors.findIndex(([place]) => place >= at));
    const [low, a] = colors[next - 1];
    const [high, b] = colors[next];
    mixed.copy(a).lerp(b, (at - low) / (high - low)).toArray(table, i * 3);
  }
  return table;
}

export function cssRamp(stops) {
  return `linear-gradient(90deg in srgb-linear, ${stops.map(([at, hex]) => `${hex} ${at * 100}%`).join(', ')})`;
}

export function cssColor(stops, at) {
  const table = makeRamp(stops);
  const i = Math.min(255, Math.max(0, Math.round(at * 255))) * 3;
  return new Color(table[i], table[i + 1], table[i + 2]).getStyle();
}
