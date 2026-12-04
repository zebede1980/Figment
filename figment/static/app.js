import { Viewer } from './viewer.js';
import { startLighting } from './lighting.js';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };

const state = { project: null, assets: [], names: new Map(), current: null, front: null, tab: 'Create', flows: [], points: [], slots: {}, erase: false, seen: new Set(), dismissed: new Set(), polling: false };
const forms = Object.fromEntries($$('form[data-tab]').map(f => [f.dataset.tab, f]));
const viewer = new Viewer($('#three'));

async function api(path, options = {}) {
  if (options.json) options = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(options.json) };
  const r = await fetch('/api' + path, options);
  if (r.status === 401) { location.href = '/login?next=/'; throw new Error('Please sign in.'); }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === 'string' ? body.detail : body.detail?.[0]?.msg || `Request failed (${r.status})`);
  return body;
}
const url = a => `/api/projects/${state.project}/assets/${a.id}`;
const byId = id => state.assets.find(a => a.id === id);

function say(text, bad = false) {
  $('#status').textContent = text;
  $('#status').classList.toggle('bad', bad);
}

// ---- projects and library

async function loadProjects(select) {
  let list = await api('/projects');
  if (!list.length) list = [await api('/projects', { json: { name: 'First project' } })];
  $('#project').replaceChildren(...list.map(p => el('option', { value: p.id, textContent: p.name })));
  const want = select || localStorage.getItem('figment.project');
  $('#project').value = list.some(p => p.id === want) ? want : list[0].id;
  await openProject($('#project').value);
}

async function openProject(id) {
  state.project = id;
  localStorage.setItem('figment.project', id);
  state.current = null;
  state.front = null;
  state.slots = {};
  state.seen = new Set((await api('/jobs?project=' + id)).filter(j => j.state !== 'running' && j.state !== 'queued').map(j => j.id));
  state.dismissed = new Set(state.seen);
  await refresh();
  await show(state.assets.at(-1) || null);
  poll();
}

async function refresh() {
  state.assets = (await api('/projects/' + state.project)).assets;
  nameAssets();
  drawLibrary();
  drawSlots();
}

const NAMES = { upload: 'Added', generate: 'Created', edit: 'Edited', inpaint: 'Inpainted', cutout: 'Cut out', complete: 'Completed', view: 'View', build: '3D model', print: 'Print file', upscale: 'Upscaled', detail: 'Detailed' };
const cap = s => s[0].toUpperCase() + s.slice(1);
const kindName = a => a.op === 'view' ? cap(a.info.view) + ' view' : a.op === 'upload' && a.info.name ? a.info.name.replace(/\.[^.]+$/, '').slice(0, 28) : NAMES[a.op] || a.op;
const label = a => state.names.get(a.id) || kindName(a);

/** Names that occur more than once in the project get _1, _2, ... in the order they were made. */
function nameAssets() {
  const total = {}, used = {};
  for (const a of state.assets) total[kindName(a)] = (total[kindName(a)] || 0) + 1;
  state.names = new Map(state.assets.map(a => {
    const n = kindName(a);
    used[n] = (used[n] || 0) + 1;
    return [a.id, total[n] > 1 ? `${n}_${used[n]}` : n];
  }));
}

function drawLibrary() {
  $('#assets').replaceChildren(...[...state.assets].reverse().map(a => {
    const b = el('button', { className: 'asset' + (state.current?.id === a.id ? ' on' : ''), title: [label(a), a.op === 'view' && byId(a.parent) ? 'of ' + label(byId(a.parent)) : '', a.info.prompt].filter(Boolean).join(': '), onclick: () => show(a) });
    let face = a;
    while (face && face.kind !== 'image') face = byId(face.parent);
    if (face) b.append(el('img', { src: url(face), alt: label(a), loading: 'lazy' }));
    if (a.kind !== 'image') b.append(el('span', { className: 'cube', textContent: a.kind === 'model' ? '3D' : 'STL' }));
    b.append(el('span', { className: 'tag', textContent: label(a) }));
    return b;
  }));
}

// ---- stage

const pic = $('#picture'), over = $('#overlay'), mask = document.createElement('canvas');

async function show(a) {
  state.current = a;
  state.points = [];
  drawLibrary();
  const isPic = a?.kind === 'image';
  $('#empty').hidden = !!a;
  $('#canvasWrap').hidden = !isPic;
  $('#three').hidden = !a || isPic;
  $('#threeTools').hidden = !a || isPic;
  $('#download').hidden = !a;
  $('#info').textContent = a ? describe(a) : '';
  $$('.need').forEach(n => { n.hidden = a?.kind === n.dataset.needs || (a?.kind === 'print' && n.dataset.needs === 'model');});
  showReport(a?.kind === 'print' ? a.info : null);
  drawSlots();
  if (!a) return;
  Object.assign($('#download'), { href: url(a) + '?download=true', download: a.file });
  if (!isPic) return openModel(a).catch(e => say('Could not open the model: ' + e.message, true));
  const img = new Image();
  img.src = url(a);
  await img.decode();
  if (state.current !== a) return;
  for (const c of [pic, over, mask]) { c.width = img.naturalWidth; c.height = img.naturalHeight; }
  pic.getContext('2d').drawImage(img, 0, 0);
  fit();
  drawOverlay();
}

async function openModel(a) {
  if (a.kind === 'model') return viewer.load(url(a));
  const thin = await fetch(url(a) + '/extra').then(r => r.json());
  if (state.current === a) await viewer.loadStl(url(a), thin || {}, a.info.parts);
}

function showReport(i) {
  const line = (text, cls = '') => el('p', { textContent: text, className: cls });
  if (!i) return $('#printReport').replaceChildren();
  const rows = [line(`${i.size_mm.join(' x ')} mm, ${i.triangles.toLocaleString()} triangles` + (i.volume_cm3 ? `, ${i.volume_cm3} cm³ if solid` : ''))];
  if (i.filled) rows.push(line('Filled the hollow parts (orange).', 'ok'));
  else if (i.asked.fill) rows.push(line('Found nothing hollow to fill. If it is a shell with a wide opening, raise the opening size.', 'tip'));
  if (i.thickened) rows.push(line(`Thickened (orange): ${i.weak_before} weak ${i.weak_before === 1 ? 'part' : 'parts'} before, ${i.weak} now.`, 'ok'));
  else if (i.asked.thicken && i.weak !== null) rows.push(line('Nothing needed thickening.', 'ok'));
  if (i.volume_before_cm3 && i.volume_cm3) rows.push(line(`Material: ${i.volume_before_cm3} to ${i.volume_cm3} cm³ (+${Math.round((i.volume_cm3 / i.volume_before_cm3 - 1) * 100)}%).`));
  if (i.weak === null) rows.push(line('Too big to check or thicken at this limit. Try a smaller height or the filament limit.', 'warn'));
  else if (i.thin_share > 0.1) rows.push(line(`${Math.round(i.thin_share * 100)}% of this is thinner than ${i.min_mm} mm (red dots), so it is probably a hollow shell. Try Fill hollow shells.`, 'warn'));
  else if (i.weak) rows.push(line(`${i.weak} ${i.weak === 1 ? 'part' : 'parts'} likely to snap, under ${i.min_mm} mm (red dots).${i.thickened ? '' : ' Try Thicken thin parts.'}`, 'warn'));
  else rows.push(line(`No long parts thinner than ${i.min_mm} mm.`, 'ok'));
  if (i.tips) rows.push(line(`${i.tips} tiny thin ${i.tips === 1 ? 'tip' : 'tips'} (yellow dots). Usually fine to ignore.`, 'tip'));
  if (i.added_faults) rows.push(line(`${i.added_faults} flawed edges in the added material, for the slicer to repair.`));
  if (i.open_edges) rows.push(line(`${i.open_edges} open edges: the surface has holes, so repair it in the slicer.`, 'warn'));
  if (i.shared_edges) rows.push(line(`${i.shared_edges} flawed ${i.shared_edges === 1 ? 'edge' : 'edges'}. Most slicers repair a handful.`, i.shared_edges > 20 ? 'warn' : ''));
  if (i.pieces > 1) rows.push(line(`${i.pieces} separate pieces: check none of them floats.`, 'warn'));
  if (i.specks_removed) rows.push(line(`Removed ${i.specks_removed} stray ${i.specks_removed === 1 ? 'speck' : 'specks'}.`));
  rows.push(line('Not checked: overhangs, supports and self-intersections. The slicer handles those.'));
  $('#printReport').replaceChildren(...rows);
}

function describe(a) {
  const i = a.info, bits = [label(a)];
  if (a.op === 'view' && byId(a.parent)) bits.push('of ' + label(byId(a.parent)));
  if (a.kind === 'print') return [...bits, `${i.height_mm} mm tall${i.base ? ' plus base' : ''}`, i.filled && 'filled', i.thickened && 'thickened', i.weak ? `${i.weak} weak parts` : i.weak === 0 ? 'nothing weak' : 'not checked'].filter(Boolean).join(' · ');
  if (a.kind === 'image') bits.push(`${i.width} x ${i.height}`, i.cutout ? 'transparent' : 'has background');
  if (a.op === 'detail') bits.push(i.level);
  else {
    bits.push(`${i.resolution} detail`, i.views?.length ? `views: front, ${i.views.join(', ')}` : 'one picture');
    if (i.sharpened) bits.push('sharpened');
    bits.push(i.colours_matched ? 'colours matched' : 'colours not matched', `outline match ${Math.round(i.iou * 100)}%`);
    if (i.lighting_removed) bits.push(i.lighting_removed < 1 ? 'half the painted lighting removed' : 'painted lighting removed');
  }
  if (i.seed !== undefined) bits.push('seed ' + i.seed);
  return bits.join(' · ');
}

function fit() {
  const v = $('#viewport'), s = Math.min((v.clientWidth - 24) / pic.width, (v.clientHeight - 24) / pic.height, 1.5);
  Object.assign(pic.style, { width: pic.width * s + 'px', height: pic.height * s + 'px' });
}
new ResizeObserver(() => { if (pic.width) fit(); viewer.resize(); }).observe($('#viewport'));

const painting = () => state.tab === 'Edit' && forms.Edit.useMask.checked;

function drawOverlay() {
  const g = over.getContext('2d');
  g.clearRect(0, 0, over.width, over.height);
  if (painting()) {
    g.globalAlpha = 0.55;
    g.drawImage(mask, 0, 0);
    g.globalAlpha = 1;
  }
  if (state.tab === 'Cut out') for (const p of state.points) {
    const r = Math.max(6, over.width / 110);
    g.beginPath();
    g.arc(p.x, p.y, r, 0, 7);
    g.fillStyle = p.keep ? '#86c79a' : '#f0857a';
    g.fill();
    g.lineWidth = r / 3;
    g.strokeStyle = '#111';
    g.stroke();
  }
  over.style.cursor = painting() || state.tab === 'Cut out' ? 'crosshair' : 'default';
}

const at = e => {
  const r = over.getBoundingClientRect();
  return { x: Math.min(over.width - 1, Math.max(0, Math.round((e.clientX - r.left) * over.width / r.width))), y: Math.min(over.height - 1, Math.max(0, Math.round((e.clientY - r.top) * over.height / r.height))) };
};
let last = null;
function stroke(a, b) {
  const g = mask.getContext('2d');
  g.globalCompositeOperation = state.erase ? 'destination-out' : 'source-over';
  g.strokeStyle = '#ffb347';
  g.lineCap = 'round';
  g.lineWidth = +forms.Edit.brush.value * over.width / 1024;
  g.beginPath();
  g.moveTo(a.x, a.y);
  g.lineTo(b.x + 0.01, b.y);
  g.stroke();
  drawOverlay();
}
over.addEventListener('pointerdown', e => {
  if (state.tab === 'Cut out') {
    state.points.push({ ...at(e), keep: !e.shiftKey });
    return drawOverlay();
  }
  if (!painting()) return;
  over.setPointerCapture(e.pointerId);
  last = at(e);
  stroke(last, last);
});
over.addEventListener('pointermove', e => { if (last) { const p = at(e); stroke(last, p); last = p; } });
for (const n of ['pointerup', 'pointercancel']) over.addEventListener(n, () => { last = null; });

function maskPng() {
  const c = document.createElement('canvas');
  [c.width, c.height] = [mask.width, mask.height];
  const g = c.getContext('2d');
  g.drawImage(mask, 0, 0);
  g.globalCompositeOperation = 'source-in';
  g.fillStyle = '#fff';
  g.fillRect(0, 0, c.width, c.height);
  g.globalCompositeOperation = 'destination-over';
  g.fillStyle = '#000';
  g.fillRect(0, 0, c.width, c.height);
  return c.toDataURL('image/png');
}

// ---- tools

function setTab(name) {
  state.tab = name;
  for (const [k, f] of Object.entries(forms)) f.hidden = k !== name;
  $$('#tabs button').forEach(b => b.setAttribute('aria-selected', b.textContent === name));
  drawOverlay();
  if (name === 'Build 3D') drawSlots();
  if (name === 'Lighting') lighting.opened();
}
$('#tabs').append(...Object.keys(forms).map(n => el('button', { type: 'button', role: 'tab', textContent: n, onclick: () => setTab(n) })));

/** The picture the selected item came from: a view belongs to its front picture, a model to its source. */
function frontOf(a) {
  while (a && (a.kind !== 'image' || a.op === 'view')) a = byId(a.parent);
  return a || null;
}
// the front follows the selection until a slot is filled, then stays put while you look around
const front = () => byId(state.front) || frontOf(state.current);
const drawnViews = () => state.assets.filter(v => v.op === 'view' && v.parent === front()?.id);

function fillSlot(slot, id) {
  if (slot === 'front') {
    if (id !== front()?.id) state.slots = {};
    state.front = id;
  } else {
    state.front = front()?.id || null;
    state.slots[slot] = id;
  }
  drawSlots();
}

function clearSlot(slot) {
  if (slot === 'front') { state.front = null; state.slots = {}; } else delete state.slots[slot];
  drawSlots();
}

function slotPicker(slot) {
  const f = front(), id = slot === 'front' ? f?.id : state.slots[slot];
  const pick = el('select', { ariaLabel: cap(slot) + ' picture', onchange: () => pick.value ? fillSlot(slot, pick.value) : clearSlot(slot) });
  pick.append(el('option', { value: '', textContent: slot === 'front' ? 'Choose...' : 'None' }));
  const add = (title, list) => {
    if (!list.length) return;
    pick.append(el('optgroup', { label: title }, ...list.map(x => el('option', { value: x.id, textContent: label(x) + (x.op === 'view' && byId(x.parent) ? ' of ' + label(byId(x.parent)) : '') }))));
  };
  const pics = [...state.assets].reverse().filter(x => x.kind === 'image' && (slot === 'front' || x.id !== f?.id));
  const best = slot === 'front' ? pics.filter(x => x.op !== 'view') : pics.filter(x => x.op === 'view' && x.parent === f?.id && x.info.view === slot);
  add(slot === 'front' ? 'Pictures' : 'Drawn from ' + (f ? label(f) : 'this'), best);
  add(slot === 'front' ? 'Views' : 'Other pictures', pics.filter(x => !best.includes(x)));
  pick.value = id || '';
  return pick;
}

function drawSlots() {
  const f = front();
  $('#useViews').hidden = !drawnViews().length;
  $('#clearSlots').hidden = !state.front;
  forms['Build 3D'].querySelector('.need').hidden = !!f;
  $('#slots').replaceChildren(...['front', 'left', 'back', 'right'].map(slot => {
    const a = slot === 'front' ? f : byId(state.slots[slot]);
    const s = el('div', { className: 'slot' }, el('span', { textContent: cap(slot) }));
    s.append(a ? el('img', { src: url(a), alt: label(a), title: label(a) }) : el('div', { className: 'blank', textContent: slot === 'front' ? 'Needed' : 'Optional' }), slotPicker(slot));
    return s;
  }));
}

function readForm(f) {
  const body = { op: f.dataset.op };
  const num = n => { if (f[n]?.value.trim()) body[n] = Number(f[n].value); };
  if (f.prompt) body.prompt = f.prompt.value;
  num('seed');
  if (body.op === 'print' || body.op === 'upscale') {
    // from a print file, use the model it came from
    const model = state.current?.kind === 'print' ? byId(state.current.parent) : state.current;
    if (model?.kind !== 'model') throw new Error('Select a 3D model on the left first.');
    body.source = model.id;
    if (body.op === 'print') {
      ['height_mm', 'min_mm', 'bridge_mm'].forEach(num);
      for (const k of ['base', 'thicken', 'fill']) body[k] = f[k].checked;
    } else {
      body.sharpen = f.sharpen.checked;
      body.delight = Number(f.delight.value);
      ['rebuild', 'faces'].forEach(num);
      if (!body.sharpen && !body.rebuild) throw new Error('Tick Sharpen, choose a rebuild, or both.');
    }
  } else if (body.op === 'build') {
    if (!front()) throw new Error('Choose a front picture first.');
    body.source = front().id;
  } else if (body.op !== 'generate') {
    if (state.current?.kind !== 'image') throw new Error('Select a picture on the left first.');
    body.source = state.current.id;
  }
  if (body.op === 'generate') {
    [body.width, body.height] = f.size.value.split('x').map(Number);
    Object.assign(body, { workflow: f.workflow.value, background: f.background.value, full_body: f.full_body.checked });
    num('count');
  } else if (body.op === 'edit' && f.useMask.checked) Object.assign(body, { op: 'inpaint', mask: maskPng() });
  else if (body.op === 'cutout') Object.assign(body, { text: f.text.value.trim() || null, points: state.points.length ? state.points : null });
  else if (body.op === 'views') {
    body.views = ['left', 'back', 'right'].filter(v => f['v_' + v].checked);
    if (!body.views.length) throw new Error('Tick at least one view.');
  } else if (body.op === 'build') {
    ['resolution', 'texture', 'faces', 'count'].forEach(num);
    body.match_colours = f.match_colours.checked;
    body.delight = Number(f.delight.value);
    for (const v of ['left', 'back', 'right']) if (state.slots[v]) body[v] = state.slots[v];
  }
  return body;
}

async function submit(body) {
  await api(`/projects/${state.project}/run`, { json: body });
  say('Started');
  poll();
}
const guard = fn => async (...a) => { try { await fn(...a); } catch (e) { say(e.message, true); } };
for (const f of Object.values(forms)) if (f.dataset.op) f.addEventListener('submit', guard(async e => { e.preventDefault(); await submit(readForm(f)); }));
$('#detail').onclick = guard(async () => {
  if (state.current?.kind !== 'image') throw new Error('Select a picture on the left first.');
  const f = forms.Edit;
  await submit({ op: 'detail', source: state.current.id, level: f.level.value, prompt: f.focus.value.trim() });
});
$('#complete').onclick = guard(async () => {
  if (state.current?.kind !== 'image') throw new Error('Select a picture on the left first.');
  await submit({ op: 'complete', source: state.current.id, prompt: forms['Cut out'].completePrompt.value });
});
forms.Edit.useMask.onchange = () => { $$('.masktools').forEach(n => { n.hidden = !forms.Edit.useMask.checked; }); drawOverlay(); };
$('#erase').onclick = e => { state.erase = !state.erase; e.currentTarget.setAttribute('aria-pressed', state.erase); };
$('#clearMask').onclick = () => { mask.getContext('2d').clearRect(0, 0, mask.width, mask.height); drawOverlay(); };
$('#clearPoints').onclick = () => { state.points = []; drawOverlay(); };
$('#useViews').onclick = () => { for (const v of drawnViews()) fillSlot(v.info.view, v.id); };
$('#clearSlots').onclick = () => clearSlot('front');
$('#sturdier').onclick = guard(async () => {
  const from = frontOf(state.current);
  if (!from) throw new Error('Select a 3D model on the left first.');
  await submit({ op: 'edit', source: from.id, prompt: 'Keep exactly the same character and change only the thickness of delicate parts so it can be 3D printed as a solid figurine. Make every thin, pointed or wispy part that is already there thicker and rounder. Merge loose hair, fur and frayed cloth edges into a few smooth solid clumps. Make any held object much thicker and pressed against the body. Do not add any new body parts, clothing or objects. Same face, colours, outfit, proportions and pose.' });
});
const lighting = startLighting(viewer, $('#lighting'), el);
$('#lightReset').onclick = () => lighting.reset();
$('#wire').onclick = e => e.currentTarget.setAttribute('aria-pressed', viewer.toggle('wire'));
$('#clay').onclick = e => e.currentTarget.setAttribute('aria-pressed', viewer.toggle('clay'));
$('#spin').onclick = e => e.currentTarget.setAttribute('aria-pressed', viewer.toggle('spin'));
$('#project').onchange = guard(e => openProject(e.target.value));
$('#newProject').onclick = guard(async () => {
  const name = prompt('Project name');
  if (name?.trim()) await loadProjects((await api('/projects', { json: { name } })).id);
});

async function uploadFiles(files) {
  const data = new FormData();
  for (const f of files) data.append('files', f);
  const added = await api(`/projects/${state.project}/upload`, { method: 'POST', body: data });
  await refresh();
  await show(byId(added.at(-1).id));
}
$('#file').onchange = guard(async e => { if (e.target.files.length) await uploadFiles(e.target.files); e.target.value = ''; });
for (const n of ['dragover', 'dragleave', 'drop']) document.addEventListener(n, guard(async e => {
  e.preventDefault();
  $('#drop').classList.toggle('over', n === 'dragover');
  if (n === 'drop' && e.dataTransfer.files.length) await uploadFiles(e.dataTransfer.files);
}));

// ---- jobs

async function poll() {
  if (state.polling) return;
  state.polling = true;
  try {
    for (;;) {
      const project = state.project, list = await api('/jobs?project=' + project);
      if (project !== state.project) continue;
      drawJobs(list);
      for (const j of list) if (!['running', 'queued'].includes(j.state) && !state.seen.has(j.id)) {
        state.seen.add(j.id);
        await refresh();
        if (j.state === 'done') {
          say(`Finished in ${j.seconds}s`);
          const made = byId(j.assets[0]);
          // views belong to the picture they were drawn from, so stay on it
          await show(made?.op === 'view' ? byId(made.parent) : byId(j.assets.at(-1)));
        } else if (j.state === 'error') say(j.message, true);
      }
      if (!list.some(j => ['running', 'queued'].includes(j.state))) break;
      await new Promise(r => setTimeout(r, 1200));
    }
  } catch (e) { say(e.message, true); } finally { state.polling = false; }
}

function drawJobs(list) {
  $('#jobs').replaceChildren(...list.filter(j => !state.dismissed.has(j.id) && j.state !== 'done').map(j => {
    const row = el('div', { className: 'job ' + j.state }, el('span', { textContent: j.message }), el('span', { className: 'spacer' }));
    if (['running', 'queued'].includes(j.state)) row.append(el('button', { className: 'quiet', textContent: 'Cancel', onclick: guard(() => api(`/jobs/${j.id}/cancel`, { method: 'POST' })) }));
    else row.append(el('button', { className: 'quiet', textContent: 'Dismiss', onclick: () => { state.dismissed.add(j.id); row.remove(); } }));
    return row;
  }));
}

// ---- account

$('#account').onclick = guard(async () => {
  $('#who').textContent = 'Signed in as ' + (await api('/account')).user;
  $('#accountNote').textContent = '';
  $('#passwordForm').reset();
  $('#accountBox').showModal();
});
$('#accountClose').onclick = () => $('#accountBox').close();
$('#signOut').onclick = guard(async () => { await api('/account/logout', { method: 'POST' }); location.href = '/login'; });
$('#passwordForm').addEventListener('submit', async e => {
  e.preventDefault();
  const f = e.target, note = $('#accountNote');
  try {
    if (f.new.value !== f.again.value) throw new Error('The new passwords do not match.');
    await api('/account/password', { json: { current: f.current.value, new: f.new.value } });
    f.reset();
    note.textContent = 'Password changed. Other devices have been signed out.';
    note.className = 'ok';
  } catch (err) {
    note.textContent = err.message;
    note.className = 'warn';
  }
});

// ---- start

async function checkStatus() {
  const s = await api('/status');
  if (!s.comfy) return say(s.message, true);
  state.flows = s.workflows;
  const sel = $('select[data-stage=generate]'), keep = sel.value;
  sel.replaceChildren(...s.workflows.filter(w => w.stage === 'generate').sort((a, b) => (a.id !== 'generate_qwen') - (b.id !== 'generate_qwen')).map(w => el('option', { value: w.id, textContent: w.label + (w.missing.length ? ' (not installed)' : ''), disabled: w.missing.length > 0 })));
  if (keep) sel.value = keep;
  const note = () => { $('[data-note=workflow]').textContent = s.workflows.find(w => w.id === sel.value)?.note || ''; };
  sel.onchange = note;
  note();
  const missing = s.workflows.filter(w => w.missing.length);
  say(missing.length ? `ComfyUI connected, but missing: ${[...new Set(missing.flatMap(w => w.missing))].join(', ')}` : 'ComfyUI connected, all models found', missing.length > 0);
}
setTab('Create');
drawSlots();
guard(loadProjects)();
guard(checkStatus)();
