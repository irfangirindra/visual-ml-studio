// Keep the current workflow intact until the server has profiled the new data.
const emptyResults = $('result').innerHTML;
const importButtons = document.querySelectorAll('#browse, #replace, #sample, #unload, [data-example]');

function notice(message = '', error = false) {
 const box = $('notice');
 box.textContent = message;
 box.classList.toggle('error', error);
 if (error) box.focus();
}

function chooseCSV() {
 if (busy) return;
 notice();
 $('file').click();
}

function activate(data) {
 resetWorkspace();
 tabs('workflow');
 dataset = data;
 target = data?.target || '';
 result = null;
 resetProject();
 $('result-tag').textContent = '—';
 $('result').innerHTML = emptyResults;
 for (const id of ['eda','lab','splitView','threshold','review']) $(id).replaceChildren();
 $('search').value = '';
 renderPalette();
 document.body.classList.toggle('blank', !data);
 notice();
 if (!data) {
  nodes = [];
  selected = null;
  reportId = null;
  invalidatePrediction();
  resetLab();
  for (const id of ['flow','inspect','overview']) $(id).replaceChildren();
  renderOverview();
  $('browse').focus();
  return;
 }
 starter();
 renderEDA();
 status(data.profile.protected?.length ? 'Possible identifiers kept as text · Review Data explorer' : 'Dataset loaded · Auto EDA complete');
 $('dataset-name').focus();
}

function canReplace(action) {
 return !dataset || confirm(action + ' This clears the workflow, drafts, history and results for ' + dataset.name + '. Save your project first if needed.');
}

async function loadData(path, name, body) {
 if (busy) return;
 notice();
 if (!canReplace('Load ' + name + '?')) return;
 busy = true;
 importButtons.forEach(button => button.disabled = true);
 $('run').disabled = true;
 document.querySelector('.workspace').inert = true;
 document.querySelector('.tabs').inert = true;
 notice('Loading and profiling ' + name + '…');
 try {
  const response = await req(path, {method:'POST', body});
  const next = await response.json();
  if (!next?.id || !next.profile?.rows || !Array.isArray(next.profile.fields)) throw Error('Incomplete dataset profile.');
  activate(next);
 } catch (e) {
  notice('Could not load ' + name + '. ' + e.message, true);
 } finally {
  busy = false;
  document.querySelector('.workspace').inert = false;
  document.querySelector('.tabs').inert = false;
  importButtons.forEach(button => button.disabled = false);
  renderOverview();
 }
}

function upload(files) {
 if (busy || !Object.keys(models).length) return;
 if (files.length !== 1 || !/\.csv$/i.test(files[0].name)) return notice('Choose one .csv file at a time.', true);
 const file = files[0];
 if (!file.size) return notice('The CSV is empty. Include a header and at least one data row.', true);
 if (file.size > 25 * 1024 * 1024) return notice('Choose a CSV up to 25 MB.', true);
 const form = new FormData();
 form.append('file', file);
 loadData('/api/upload', file.name, form);
}

$('browse').onclick = $('replace').onclick = chooseCSV;
$('file').onchange = event => {
 const files = Array.from(event.target.files);
 event.target.value = '';
 if (files.length) upload(files);
};
$('unload').onclick = () => {
 if (!busy && canReplace('Start over?')) activate(null);
};
function example(kind) {
 if (kind) loadData('/api/sample/' + kind, kind + '.csv');
}
document.querySelectorAll('[data-example]').forEach(button => button.onclick = () => example(button.dataset.example));
$('sample').onchange = event => {
 const kind = event.target.value;
 event.target.value = '';
 example(kind);
};

// Capture file drops before canvas nodes handle their own text payloads.
for (const type of ['dragover','dragleave','drop']) {
 window.addEventListener(type, event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  if (type === 'dragleave') {
   if (!event.relatedTarget) document.body.classList.remove('dropping');
   return;
  }
  if (event.target.closest('dialog, #projectFile')) {
   document.body.classList.remove('dropping');
   if (!event.target.matches('input[type=file]')) event.preventDefault();
   return;
  }
  event.preventDefault();
  event.stopPropagation();
  document.body.classList.toggle('dropping', type === 'dragover');
  if (type === 'drop') upload(event.dataTransfer.files);
 }, true);
}

(async () => {
 try {
  models = await (await req('/api/models')).json();
  importButtons.forEach(button => button.disabled = false);
 } catch (e) {
  notice('Could not connect to the Python runtime. Restart Studio and reload this page.', true);
 }
})();
