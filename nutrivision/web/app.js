const $ = id => document.getElementById(id);
let selectedFile = null, previewUrl = null, lastResult = null, activePolicy = null, timer;
function message(text) { $('message').textContent = text; $('message').hidden = false; clearTimeout(timer); timer = setTimeout(() => $('message').hidden = true, 7000); }
async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${response.status})`);
  return data;
}
function choose(file) {
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) { message('Use an image under 8 MiB.'); return; }
  selectedFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file); $('preview').src = previewUrl;
  $('preview').hidden = false; $('upload-prompt').hidden = true;
}
$('image-input').addEventListener('change', e => choose(e.target.files[0]));
const zone = document.querySelector('.dropzone');
zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag'); });
zone.addEventListener('dragleave', () => zone.classList.remove('drag'));
zone.addEventListener('drop', e => { e.preventDefault(); zone.classList.remove('drag'); const file = e.dataTransfer.files[0]; if(file) { const transfer = new DataTransfer(); transfer.items.add(file); $('image-input').files = transfer.files; choose(file); } });
function node(tag, text, className) { const el = document.createElement(tag); if(text !== undefined) el.textContent = text; if(className) el.className = className; return el; }
function renderPrediction(data) {
  lastResult = data; $('result-empty').hidden = true; $('result').hidden = false;
  $('decision').textContent = data.decision; $('decision').className = 'badge ' + data.decision;
  $('prediction').textContent = data.predicted_class.replaceAll('_', ' ');
  $('confidence').textContent = (data.confidence * 100).toFixed(1) + '%';
  $('entropy').textContent = data.normalized_entropy.toFixed(3);
  $('latency').textContent = data.latency_ms + ' ms'; $('probabilities').replaceChildren();
  for (const p of data.top_predictions) {
    const row = node('div', undefined, 'prob-row'), label = node('div', undefined, 'prob-label');
    label.append(node('span', p.label.replaceAll('_', ' ')), node('span', (p.probability * 100).toFixed(1) + '%'));
    const bar = node('div', undefined, 'bar'), fill = node('i'); fill.style.width = (p.probability * 100) + '%'; bar.append(fill); row.append(label, bar); $('probabilities').append(row);
  }
  $('threshold-note').textContent = `Policy ${data.policy_method} / threshold ${(data.threshold * 100).toFixed(1)}%. ${data.decision === 'abstained' ? 'Confidence is below the acceptance threshold. Treat the class suggestion cautiously.' : 'Accepted by the confidence policy; correctness is not guaranteed.'}`;
  if (data.acceptance_method) {
    $('threshold-note').textContent = `Acceptance rule: ${data.acceptance_method.replaceAll('_', ' ')} / score ${data.acceptance_score.toFixed(4)} / cutoff ${data.acceptance_threshold.toFixed(4)}. ${data.decision === 'abstained' ? 'Below the acceptance cutoff.' : 'Accepted by the research policy; correctness is not guaranteed.'} Frozen Phase 2 candidate; completed evaluations are listed below.`;
  }
  $('explanation').hidden = !data.heatmap_png;
  if(data.heatmap_png) $('heatmap').src = data.heatmap_png;
  if(data.policy_method === 'average' && data.heatmap_png) message('Overlay shows full-image logits for the final suggested class; it does not explain the two-view average.');
}
$('predict-form').addEventListener('submit', async e => {
  e.preventDefault(); if(!selectedFile) return message('Choose an image first.');
  const form = new FormData(); form.append('image', selectedFile); $('analyze').disabled = true; $('analyze').textContent = 'Analyzing…';
  try { renderPrediction(await api('/api/predict?explain=' + $('explain').checked, {method:'POST', body:form})); await history(); }
  catch(error) { message(error.message); }
  finally { $('analyze').disabled = false; $('analyze').textContent = 'Analyze image ↗'; }
});
$('export').addEventListener('click', () => { if(!lastResult) return; const url = URL.createObjectURL(new Blob([JSON.stringify(lastResult, null, 2)], {type:'application/json'})); const link = node('a'); link.href = url; link.download = `nutrivision-${lastResult.request_id}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); });
async function showProduct(code) {
  try {
    const data = await api('/api/products/' + encodeURIComponent(code)); $('nutrition-result').hidden = false;
    $('product-name').textContent = data.name || 'Unnamed product'; $('product-brand').textContent = `${data.brand || 'Brand not supplied'} · ${data.code}`; $('basis').textContent = data.basis;
    $('nutrients').replaceChildren(); for(const nutrient of data.nutrients) { const row = node('tr'); row.append(node('td', nutrient.Nutrient), node('td', nutrient.Value ?? 'Not supplied'), node('td', nutrient.Unit)); $('nutrients').append(row); }
  } catch(error) { $('nutrition-result').hidden = true; message(error.message); }
}
$('barcode-form').addEventListener('submit', e => { e.preventDefault(); showProduct($('barcode').value.trim()); });
$('search-form').addEventListener('submit', async e => {
  e.preventDefault(); $('products').replaceChildren(); $('nutrition-result').hidden = true;
  try { const data = await api('/api/products/search?q=' + encodeURIComponent($('query').value.trim()));
    if(!data.items.length) $('products').append(node('p', 'No products found.', 'muted'));
    for(const p of data.items) { const button = node('button', `${p.name} · ${p.brand || 'unknown brand'}`); button.type = 'button'; button.disabled = !p.code; button.addEventListener('click', () => showProduct(p.code)); $('products').append(button); }
  } catch(error) { message(error.message); }
});
async function history() {
  try { const data = await api('/api/history'); $('history-rows').replaceChildren();
    for(const item of data.items) { const row = node('tr'); row.append(node('td', new Date(item.created_at).toLocaleString()), node('td', item.predicted_class.replaceAll('_', ' ')), node('td', (item.confidence * 100).toFixed(1) + '%'), node('td', item.decision), node('td', item.latency_ms + ' ms')); $('history-rows').append(row); }
    if(!data.items.length) { const row = node('tr'), cell = node('td', 'No predictions recorded yet.'); cell.colSpan = 5; row.append(cell); $('history-rows').append(row); }
  } catch(error) { message(error.message); }
}
$('refresh').addEventListener('click', history);
api('/api/health').then(data => { activePolicy = data.model.policy_sha256; $('explain').disabled = data.model.explanation_available === false; if ($('explain').disabled) $('explain').title = 'Explanation overlays are unavailable for this model.'; $('status').textContent = data.model.ready ? `● ${data.model.policy?.method || "full"} / ${data.model.classes.length} classes / ${data.model.policy_sha256?.slice(0,8) || ""}` : '○ Model not trained / lookup available'; evaluations(); }).catch(() => $('status').textContent = '○ API unavailable');
history();

$('barcode-upload-form').addEventListener('submit', async event => {
  event.preventDefault(); const file = $('barcode-image').files[0]; if(!file) return;
  const form = new FormData(); form.append('image', file); $('decoded-codes').replaceChildren();
  try { const data = await api('/api/barcodes/decode', {method:'POST', body:form});
    if(!data.codes.length) $('decoded-codes').append(node('p', 'No supported product barcode found. Enter it manually.'));
    for(const code of data.codes) { const button=node('button', 'Use '+code); button.type='button';
      button.addEventListener('click', () => { $('barcode').value=code; showProduct(code); }); $('decoded-codes').append(button); }
  } catch(error) { message(error.message); }
});
async function evaluations() {
  try { const data = await api('/api/evaluations'); $('evaluation-results').replaceChildren();
    if(!data.items.length) $('evaluation-results').append(node('p', 'No completed evaluations available yet.'));
    for(const item of data.items) { const card = node('div', undefined, 'evaluation-card');
      card.append(node('h3', item.name), node('p', `Policy: ${item.method} / ${item.policy_sha256.slice(0,12)} · ${activePolicy ? (activePolicy === item.policy_sha256 ? 'matches loaded application' : 'different policy from loaded application') : 'model not loaded'}`));
      const m = item.metrics, percent = value => value == null ? 'not available' : (value*100).toFixed(2)+'%';
      card.append(node('p', `Known accuracy ${percent(m.accuracy_id)} · Coverage ${percent(m.coverage_id)} · Accepted error ${percent(m.error_rate_accepted_id)} · Unknown acceptance ${percent(m.acceptance_rate_ood)}`));
      const link=node('a', 'Open evaluation report ↗'); link.href=item.report_url;link.target='_blank';link.rel='noopener';card.append(link);$('evaluation-results').append(card); }
  } catch(error) { message(error.message); }
}
$('refresh-evaluations').addEventListener('click', evaluations);
evaluations();
