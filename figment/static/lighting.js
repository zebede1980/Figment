const BASE = {
  azimuth: 35, elevation: 35, distance: 1.4, brightness: 5, colour: '#fff4e0', orbit: false, speed: 18,
  rim: 1.2, ambient: 0.5, exposure: 1, softness: 4, backdrop: '#3a3e44', shadows: true, marker: true,
};
const PRESETS = {
  'Soft studio': {},
  'Daylight': { azimuth: -40, elevation: 60, distance: 3, brightness: 4, colour: '#fffaf0', rim: 0, ambient: 0.7, softness: 2, backdrop: '#8fa9bd' },
  'Dramatic side': { azimuth: 80, elevation: 20, distance: 1.2, brightness: 5, colour: '#ffe2b8', rim: 0.4, ambient: 0.05, softness: 3, backdrop: '#121316' },
  'Rim glow': { azimuth: 160, elevation: 30, distance: 1.3, brightness: 6, colour: '#9fc4ff', rim: 2.5, ambient: 0.08, softness: 4, backdrop: '#0e1014' },
  'Candle': { azimuth: 25, elevation: -10, distance: 0.8, brightness: 2.5, colour: '#ff9a3c', rim: 0, ambient: 0.04, softness: 8, backdrop: '#15110d' },
  'Moonlight': { azimuth: -60, elevation: 55, distance: 2.5, brightness: 5.5, colour: '#8fb0ff', rim: 1.2, ambient: 0.2, softness: 3, backdrop: '#10141f' },
  'Turntable light': { azimuth: 0, elevation: 30, distance: 1.4, brightness: 4.5, rim: 0.5, ambient: 0.12, orbit: true, backdrop: '#1b1d21' },
};
const KEY = 'figment.lighting';

/** Keeps the panel, the saved settings and the viewer in step. */
export function startLighting(viewer, form, el) {
  let values = { ...BASE };
  let on = false, chosen = false;
  try { values = { ...BASE, ...JSON.parse(localStorage.getItem(KEY) || '{}') }; } catch { /* saved settings unreadable: use the defaults */ }

  const preset = form.elements.preset;
  preset.append(el('option', { value: '', textContent: 'Custom' }), ...Object.keys(PRESETS).map(n => el('option', { value: n, textContent: n })));

  const show = () => {
    for (const [k, v] of Object.entries(values)) {
      const input = form.elements[k];
      if (input.type === 'checkbox') input.checked = v; else input.value = v;
    }
  };
  const save = () => localStorage.setItem(KEY, JSON.stringify(values));
  const push = () => { viewer.light(on ? values : null); };

  form.addEventListener('submit', e => e.preventDefault());
  form.addEventListener('input', e => {
    const { name, type, checked, value } = e.target;
    if (name === 'on') {
      on = checked;
      chosen = true;
      return push();
    }
    // changing a setting means you want to see it
    on = form.elements.on.checked = chosen = true;
    if (name === 'preset') {
      if (value) values = { ...BASE, ...PRESETS[value] };
      show();
    } else {
      values[name] = type === 'checkbox' ? checked : type === 'range' ? Number(value) : value;
      preset.value = '';
    }
    save();
    push();
  });
  // the viewer moves the light itself while it is dragged or orbiting
  viewer.onLightMoved = (azimuth, elevation, byHand) => {
    values.azimuth = form.elements.azimuth.value = Math.round(azimuth * 10) / 10;
    values.elevation = form.elements.elevation.value = Math.round(elevation * 10) / 10;
    if (byHand) { preset.value = ''; save(); }
  };
  show();
  const setOn = v => { on = form.elements.on.checked = v; push(); };
  return {
    /** The first visit to the tab switches the lighting on; after that your choice stands. */
    opened() {
      if (chosen) return;
      chosen = true;
      setOn(true);
    },
    reset() { values = { ...BASE }; preset.value = 'Soft studio'; show(); save(); chosen = true; setOn(true); },
  };
}
