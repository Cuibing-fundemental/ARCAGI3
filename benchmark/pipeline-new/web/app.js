import { formatEvent } from './log-format.js';
import { canvasClickAction, decodeActionPath, describePathAction } from './play-input.js';

                               
const $ =                                      (id        ) => document.getElementById(id)     ;
const select = (id        ) => $                   (id);
const input = (id        ) => $                  (id);
let meta     , profiles        = [], projects        = [], project             = null;
let currentTask             = null, events                     = null, eventText = '';
let chosenProfiles                         = {}, artifact             = null;
let actions           = [], replayFrames        = [], replayIndex = 0, timer                    ;
let playRevision = 0, pendingPlay = false, activeGame             = null;
let replayEntries        = [], refreshing = false;
const terminal = new Set(['complete', 'failed', 'cancelled', 'interrupted']);
let translations                         = {};
function ui(text        , values      = {})         {
  return (translations[text] || text).replace(/\{(\w+)\}/g, (match, key) => String(values[key] ?? match));
}
const descriptions = [
  'Read source scripts and maps. Extract core and additional rule specifications.',
  'Define logical maps and build a reasonable game from rules. Validate examples.',
  'Map actions and synchronize final states to real ARC engine frames.',
  'Introduce additional rules gradually through map design and prerequisites.',
  'Create three distinct map variants for every teaching stage.',
  'Search action prefixes. Replay from the root, with fingerprints for deduplication.',
  'Execute paths in ARC. Verify individual levels and all three continuous courses.'
];

async function api(path        , method = 'GET', body      ) {
  const response = await fetch('/api' + path, { method, headers: method === 'GET' ? {} :
    { 'Content-Type': 'application/json', 'X-Workbench': '1' }, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!response.ok) {
    let error     ;
    try { error = await response.json(); } catch { error = { detail: response.statusText }; }
    throw new Error(typeof error.detail === 'string' ? error.detail : JSON.stringify(error.detail));
  }
  return response.json();
}
let noticeTimer        ;
function notice(message        , error = false) {
  clearTimeout(noticeTimer); const node = $('notice'); node.hidden = false;
  node.className = error ? 'error' : ''; node.textContent = ui(message);
  noticeTimer = window.setTimeout(() => node.hidden = true, error ? 15000 : 5000);
}
function guarded(fn                         ) {
  return async (...args       ) => { try { return await fn(...args); } catch (error) { notice((error         ).message, true); } };
}
function element(tag        , className = '', text         ) {
  const node = document.createElement(tag); node.className = className;
  if (text !== undefined) node.textContent = ui(text); return node;
}
function showTab(name        ) {
  document.body.classList.toggle('logs-open', name === 'logs');
  document.querySelectorAll             ('.tab').forEach(node => node.hidden = node.id !== 'tab-' + name);
  document.querySelectorAll             ('[data-tab]').forEach(node => node.classList.toggle('active', node.dataset.tab === name));
  if (name === 'artifacts') guarded(loadArtifacts)();
  if (name === 'play') guarded(loadReplays)();
}
function budget()      {
  return Object.fromEntries(Object.keys(meta.default_budget).map(key => {
    const field = input('budget-' + key);
    if (!field.reportValidity()) throw new Error('Check the execution budget values.');
    return [key, Number(field.value)];
  }));
}
function renderBudgets() {
  const labels      = { max_requests: 'Model requests / stage', max_tokens: 'Tokens / stage',
    max_output_tokens: 'Maximum output tokens / request', max_seconds: 'Seconds / stage',
    max_expansions: 'BFS expanded nodes / level', search_seconds: 'BFS seconds / level', check_seconds: 'Python check seconds', memory_mb: 'Python worker memory (MB)' };
  for (const [key, value] of Object.entries(meta.default_budget)) {
    const label = element('label', '', labels[key]); const field = element('input')                    ;
    const constraints = meta.budget_constraints?.[key] || {};
    field.id = 'budget-' + key; field.type = 'number'; field.required = true; field.step = '1'; field.min = String(constraints.minimum ?? 1);
    if (constraints.maximum !== undefined) field.max = String(constraints.maximum);
    field.value = String(value);
    if (key === 'max_output_tokens') field.title = ui('Output limit for each API request. Actual output also depends on the model and upstream service.');
    label.append(field); $('budget-fields').append(label);
  }
}
function nextStage() {
  for (let stage = 1; stage <= 7; stage++) if (project?.heads?.[stage]?.status !== 'complete') return stage;
  return 7;
}
function renderStages() {
  const root = $('stages'); root.replaceChildren();
  for (let number = 1; number <= 7; number++) {
    let status = project?.heads?.[number]?.status || 'pending';
    if (currentTask?.stage === number && !terminal.has(currentTask.status)) status = currentTask.status;
    else if (currentTask?.stage === number && ['failed', 'interrupted', 'cancelled'].includes(currentTask.status)) status = currentTask.status;
    const card = element('article', 'stage-card ' + status), top = element('div', 'stage-top');
    top.append(element('span', 'stage-number', String(number).padStart(2, '0')), element('span', 'badge', ui(status)));
    card.append(top, element('h3', '', meta.stages[number]), element('p', '', descriptions[number - 1]));
    if (number <= 5) {
      const provider = element('select')                     ; provider.setAttribute('aria-label', ui('Stage {stage} API profile', { stage: number }));
      const empty = new Option(ui('Choose API profile'), ''); provider.add(empty);
      profiles.forEach(profile => provider.add(new Option(profile.name, profile.id)));
      provider.value = chosenProfiles[number] || profiles[0]?.id || '';
      chosenProfiles[number] = provider.value;
      provider.onchange = () => chosenProfiles[number] = provider.value;
      card.append(provider);
    } else card.append(element('div', 'worker-label', 'DETERMINISTIC WORKER · NO API'));
    const run = element('button', 'secondary', status === 'complete' ? 'Run again ↗' : 'Run stage →')                     ;
    run.disabled = !project || Boolean(currentTask && !terminal.has(currentTask.status)) ||
      Array.from({ length: number - 1 }, (_, index) => index + 1).some(previous => project?.heads?.[previous]?.status !== 'complete');
    run.onclick = guarded(() => start(number)); card.append(run); root.append(card);
  }
  const completed = Object.values(project?.heads || {}).filter((head     ) => head.status === 'complete').length;
  $('metric-progress').replaceChildren(document.createTextNode(String(completed) + ' '), element('em', '', '/ 7 stages'));
  const usage = Object.values(currentTask?.usage || {})         ;
  $('metric-requests').textContent = String(usage.reduce((sum, row) => sum + row.requests, 0));
  $('metric-tokens').textContent = usage.reduce((sum, row) => sum + row.tokens, 0).toLocaleString();
  $('metric-tokens').title = ui(usage.some(row => row.estimated_tokens > 0) ? 'Includes conservative estimates where the API did not report usage.' : 'Reported token usage');
  for (const id of ['run-next', 'run-all']) ($                   (id)).disabled = !project || Boolean(currentTask && !terminal.has(currentTask.status));
}
async function refreshProjects() {
  projects = await api('/projects'); const picker = select('project-select');
  picker.replaceChildren(new Option(ui('Select a project'), ''));
  projects.forEach(row => picker.add(new Option(row.name, row.id)));
  picker.value = project?.id || '';
}
async function openProject(id        ) {
  events?.close(); events = null; currentTask = null; eventText = ''; clearPlay();
  project = id ? await api('/projects/' + id) : null;
  $('project-name').textContent = project?.name || ui('No project selected');
  const link = $                   ('export'); link.href = project ? '/api/projects/' + project.id + '/export' : '#';
  link.classList.toggle('disabled', !project); renderTasks(); renderStages();
  if (project?.tasks.length) await watchTask(project.tasks[0].id);
  await loadArtifacts(); await loadReplays();
}
function renderTasks() {
  const picker = select('task-select'), previous = currentTask?.id;
  picker.replaceChildren();
  (project?.tasks || []).forEach((row     ) => picker.add(new Option(ui('Step {stage} · {status} · {id}', {stage: row.stage, status: ui(row.status), id: row.id.slice(0, 6)}), row.id)));
  if (!picker.options.length) picker.add(new Option(ui('No tasks'), ''));
  if (previous) picker.value = previous;
}
async function start(stage        , continuous = false) {
  if (!project) return;
  const task = await api(`/projects/${project.id}/tasks`, 'POST', { stage, continuous, profiles: chosenProfiles, budget: budget() });
  project = await api('/projects/' + project.id); renderTasks(); await watchTask(task.id); renderStages();
  showTab('logs');
  notice(continuous ? 'Running remaining stages with dsh subagents.' : 'Stage started. Review its artifacts before continuing.');
}
function renderTaskStatus() {
  $('task-status').textContent = currentTask ? ui('Task {id} · stage {stage} · {status}', {id: currentTask.id.slice(0, 8), stage: currentTask.stage, status: ui(currentTask.status)}) +
    (currentTask.error ? '\n' + ui(currentTask.error) : '') : ui('No task running. Select a project and configure an API profile.');
  $                   ('cancel-task').disabled = !currentTask || terminal.has(currentTask.status);
  $                   ('resume-task').disabled = !currentTask || !['failed', 'cancelled', 'interrupted'].includes(currentTask.status);
}
async function watchTask(id        ) {
  events?.close(); events = null; eventText = ''; $('events').textContent = '';
  currentTask = await api('/tasks/' + id); select('task-select').value = id; renderTaskStatus(); renderStages();
  for (const [key, value] of Object.entries({ ...meta.default_budget, ...currentTask?.budget })) {
    input('budget-' + key).value = String(value);
  }
  const stream = new EventSource('/api/tasks/' + id + '/events'); events = stream;
  stream.onmessage = event => {
    const row = JSON.parse(event.data);
    eventText += formatEvent(row, ui);
    if (eventText.length > 50000) eventText = eventText.slice(-50000);
    $('events').textContent = eventText; $('events').scrollTop = $('events').scrollHeight;
    if (['stage_complete', 'task_complete', 'task_failed'].includes(row.kind)) guarded(refreshCurrent)();
  };
  stream.addEventListener('done', () => { stream.close(); guarded(refreshCurrent)(); });
}
async function refreshCurrent() {
  if (refreshing || !project) return; refreshing = true;
  try {
    project = await api('/projects/' + project.id);
    if (currentTask) currentTask = await api('/tasks/' + currentTask.id);
    renderTasks(); renderTaskStatus(); renderStages();
  } finally { refreshing = false; }
}
async function renderProfiles() {
  profiles = await api('/profiles'); const root = $('profiles'); root.replaceChildren();
  profiles.forEach(row => {
    const block = element('div', 'profile-row'); block.append(element('strong', '', row.name), element('p', '', row.model), element('p', '', row.base_url));
    const buttons = element('div', 'button-row');
    const edit = element('button', 'secondary small', 'Edit')                     ;
    edit.onclick = () => { input('profile-id').value = row.id; input('profile-name').value = row.name; input('base-url').value = row.base_url; input('model').value = row.model; input('api-key').value = ''; };
    const test = element('button', 'secondary small', 'Test connection')                     ;
    test.onclick = guarded(async () => { test.disabled = true; try { await api(`/profiles/${row.id}/test`, 'POST', {}); notice('API connection passed.'); } finally { test.disabled = false; } });
    const remove = element('button', 'secondary small danger', 'Delete')                     ;
    remove.onclick = guarded(async () => { await api('/profiles/' + row.id, 'DELETE'); await renderProfiles(); });
    buttons.append(edit, test, remove); block.append(buttons); root.append(block);
  });
  if (!profiles.length) root.append(element('p', 'muted', 'No API profiles yet.'));
  renderStages();
}
async function loadArtifacts() {
  const picker = select('artifact-select'), old = picker.value; picker.replaceChildren(new Option(ui('Select an artifact'), ''));
  if (!project) return;
  const published = await api(`/projects/${project.id}/artifacts`);
  published.forEach((row     ) => picker.add(new Option(ui('Stage {stage} · {status} · {name}', {stage: row.stage, status: ui(row.status), name: row.name}), JSON.stringify({ ...row, type: 'published' }))));
  if (currentTask) {
    const attempts = await api(`/tasks/${currentTask.id}/artifacts`);
    attempts.forEach((row     ) => row.files.forEach((name        ) => picker.add(new Option(
      ui('Attempt {attempt} · stage {stage} · {name}', {attempt: row.attempt + 1, stage: row.stage, name}), JSON.stringify({ type: 'attempt', task: currentTask?.id, attempt: row.attempt, stage: row.stage, name })))));
  }
  picker.value = Array.from(picker.options).some(option => option.value === old) ? old : '';
}
async function openArtifact() {
  const value = select('artifact-select').value; artifact = value ? JSON.parse(value) : null;
  const editor = $                     ('artifact-editor'), download = $                   ('download-artifact');
  if (!artifact || !project) { editor.value = ''; download.classList.add('disabled'); return; }
  const row = artifact;
  const url = row.type === 'published' ? `/api/projects/${project.id}/artifact?stage=${row.stage}&name=${encodeURIComponent(row.name)}` :
    `/api/tasks/${row.task}/artifact?attempt=${row.attempt}&name=${encodeURIComponent(row.name)}`;
  const response = await fetch(url); if (!response.ok) throw new Error('Could not load artifact');
  if (row.name.endsWith('.bin')) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    const path = decodeActionPath(bytes);
    const preview = path.encoding === 'uint8/discrete-1-6' ? path.actions.join('') :
      path.actions.map(action => describePathAction(action, ui)).join(' · ');
    editor.value = ui('Binary action path · {bytes} bytes · {count} actions', {bytes: bytes.length, count: path.count}) + '\n' +
      ui(`Encoding: ${path.encoding}`) + '\n\n' + preview + (path.count > path.actions.length ? '\n' + ui('[Preview truncated]') : '');
  } else editor.value = await response.text();
  download.href = url; download.classList.remove('disabled');
  const editable = row.type === 'published' && ['core_rules.json', 'additional_rules.json', 'maps.json', 'map_protocol.json', 'example_maps.json', 'rule_cases.json', 'curriculum.json', 'campaigns.json'].includes(row.name);
  editor.readOnly = !editable; $                   ('save-artifact').disabled = !editable;
  $('artifact-meta').textContent = ui(editable ? 'Editable JSON. Saving runs checks, creates a new version, and marks later stages stale.' : 'Read-only artifact. Failed attempts remain available for inspection.');
}
const palette = ['#ffffff','#cccccc','#999999','#666666','#333333','#000000','#e53aa3','#ff7bcc','#f93c31','#1e93ff','#88d8f1','#ffdc00','#ff851b','#921231','#4fcc30','#a356d6'];
const canvas = $                   ('game');
const arrowActions                         = {ArrowUp: 1, ArrowDown: 2, ArrowLeft: 3, ArrowRight: 4};
function applyInputMode(view            ) {
  activeGame = view;
  canvas.style.cursor = view?.coordinate_clicks && view.actions.includes(6) ? 'crosshair' : '';
  canvas.tabIndex = view ? 0 : -1;
}
function clearPlay() {
  playRevision++;
  pendingPlay = false;
  actions = [];
  applyInputMode(null);
  $('game-actions').replaceChildren();
}
function displayGame(view     , interactive = false) {
  const context = canvas.getContext('2d') ;
  view.pixels.forEach((row          , y        ) => row.forEach((color, x) => { context.fillStyle = palette[color]; context.fillRect(x, y, 1, 1); }));
  $('game-status').textContent = ui('{status} · level {level} · {completed} completed', {status: ui(view.engine_state), level: view.level_index + 1, completed: view.completed}) +
    (view.next_level_pending ? ui(' · Choose the next level’s first move to continue.') : '');
  $('game-state').textContent = JSON.stringify(view.state, null, 2); const root = $('game-actions'); root.replaceChildren();
  applyInputMode(interactive ? view : null);
  if (!interactive) return;
  if (view.coordinate_clicks && view.actions.includes(6)) {
    root.append(element('span', 'muted', ui('Click a tile on the game board to use Action 6.')));
  }
  view.actions.forEach((action        ) => {
    if (action === 6 && view.coordinate_clicks) return;
    const button = element('button', 'secondary', ui('Action {action}', {action}))                     ;
    button.onclick = guarded(() => play(action)); root.append(button);
  });
}
async function play(action         ) {
  if (pendingPlay) return;
  if (!project) throw new Error('Select a project first');
  const revision = playRevision;
  const nextActions = action === undefined ? actions : [...actions, action];
  pendingPlay = true;
  try {
    const view = await api(`/projects/${project.id}/play`, 'POST', { variant: select('variant').value, actions: nextActions });
    if (revision === playRevision) {
      actions = nextActions;
      displayGame(view, true);
    }
  } catch (error) {
    if (revision === playRevision) throw error;
  } finally {
    if (revision === playRevision) pendingPlay = false;
  }
}
canvas.onclick = guarded((event            ) => {
  if (!activeGame?.coordinate_clicks || !activeGame.actions.includes(6)) return;
  const action = canvasClickAction(canvas, event);
  if (action !== null) return play(action);
});
canvas.onkeydown = guarded((event               ) => {
  if (!activeGame || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  const action = /^[1-7]$/.test(event.key) ? Number(event.key) : arrowActions[event.key];
  if (!activeGame.actions.includes(action) || (action === 6 && activeGame.coordinate_clicks)) return;
  event.preventDefault();
  return play(action);
});
async function loadReplays() {
  const picker = select('replay-select'); picker.replaceChildren(new Option(ui('No verified replay'), '')); replayEntries = [];
  if (!project?.heads?.['7'] || project.heads['7'].status !== 'complete') return;
  const response = await fetch(`/api/projects/${project.id}/artifact?stage=7&name=replay_results.json`);
  if (!response.ok) return;
  replayEntries = (await response.json()).levels;
  picker.replaceChildren(new Option(ui('Select a verified level'), ''));
  replayEntries.forEach((row, index) => picker.add(new Option(`${row.variant} · ${row.level_id}`, String(index))));
}
function showFrame() {
  if (!replayFrames.length) return;
  replayIndex = Math.max(0, Math.min(replayFrames.length - 1, replayIndex));
  displayGame(replayFrames[replayIndex]); input('replay-position').value = String(replayIndex);
  $('replay-label').textContent = ui('Frame {frame} / {total}', {frame: replayIndex + 1, total: replayFrames.length});
}
function stopReplay() { if (timer !== undefined) clearInterval(timer); timer = undefined; $('replay-toggle').textContent = ui('Play'); }

document.querySelectorAll             ('[data-tab]').forEach(node => node.onclick = () => showTab(node.dataset.tab ));
$('new-project').onclick = () => $                   ('project-dialog').showModal();
$('close-dialog').onclick = () => $                   ('project-dialog').close();
select('project-select').onchange = guarded(() => openProject(select('project-select').value));
$('project-form').onsubmit = guarded(async (event             ) => {
  event.preventDefault(); const row = await api('/projects', 'POST', { name: input('new-name').value, game_id: input('new-game-id').value, source_path: input('source-path').value });
  $                   ('project-dialog').close(); await refreshProjects(); await openProject(row.id); select('project-select').value = row.id; notice('Source snapshot created.');
});
$('profile-form').onsubmit = guarded(async (event             ) => {
  event.preventDefault(); const row = await api('/profiles', 'POST', { name: input('profile-name').value, base_url: input('base-url').value,
    model: input('model').value, api_key: input('api-key').value, profile_id: input('profile-id').value || null });
  input('api-key').value = ''; input('profile-id').value = row.id; await renderProfiles(); notice('Profile saved locally.');
});
$('clear-profile').onclick = () => $                 ('profile-form').reset();
$('run-next').onclick = guarded(() => start(nextStage())); $('run-all').onclick = guarded(() => start(nextStage(), true));
select('task-select').onchange = guarded(() => select('task-select').value && watchTask(select('task-select').value));
$('cancel-task').onclick = guarded(async () => { if (currentTask) { await api(`/tasks/${currentTask.id}/cancel`, 'POST', {}); await refreshCurrent(); } });
$('resume-task').onclick = guarded(async () => { if (currentTask) { await api(`/tasks/${currentTask.id}/resume`, 'POST', { budget: budget() }); await watchTask(currentTask.id); } });
$('refresh-artifacts').onclick = guarded(loadArtifacts); select('artifact-select').onchange = guarded(openArtifact);
$('save-artifact').onclick = guarded(async () => {
  if (!project || !artifact) return;
  await api(`/projects/${project.id}/revision`, 'POST', { stage: artifact.stage, name: artifact.name, content: $                     ('artifact-editor').value });
  await refreshCurrent(); await loadArtifacts(); notice('Revision validated and saved. Downstream stages are stale.');
});
$('start-play').onclick = guarded(async () => { stopReplay(); clearPlay(); await play(); });
select('variant').onchange = clearPlay;
select('replay-select').onchange = guarded(async () => {
  stopReplay(); const value = select('replay-select').value; if (value === '' || !project) return;
  clearPlay();
  const row = replayEntries[Number(value)]; const response = await fetch(`/api/projects/${project.id}/artifact?stage=7&name=${encodeURIComponent(row.frames)}`);
  if (!response.ok) throw new Error('Could not load verified frames');
  replayFrames = (await response.json()).frames; replayIndex = 0; input('replay-position').max = String(replayFrames.length - 1); showFrame();
});
$('replay-back').onclick = () => { replayIndex--; showFrame(); }; $('replay-next').onclick = () => { replayIndex++; showFrame(); };
input('replay-position').oninput = () => { replayIndex = Number(input('replay-position').value); showFrame(); };
$('replay-toggle').onclick = () => {
  if (timer !== undefined) return stopReplay(); if (!replayFrames.length) return;
  if (replayIndex === replayFrames.length - 1) replayIndex = 0;
  $('replay-toggle').textContent = ui('Pause'); timer = window.setInterval(() => { showFrame(); if (replayIndex >= replayFrames.length - 1) stopReplay(); else replayIndex++; }, 400);
};
async function boot() {
  const language = await fetch('/zh-CN.json');
  if (!language.ok) throw new Error('Could not load language resources');
  translations = await language.json();
  meta = await api('/meta'); renderBudgets(); await renderProfiles(); await refreshProjects();
  if (projects.length) { await openProject(projects[0].id); select('project-select').value = projects[0].id; }
  else { renderStages(); renderTaskStatus(); }
  window.setInterval(() => { if (currentTask && !terminal.has(currentTask.status)) guarded(refreshCurrent)(); }, 2000);
}
guarded(boot)();
