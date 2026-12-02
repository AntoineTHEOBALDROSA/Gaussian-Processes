'use strict';
// Tolérances par sortie, feux vert/orange/rouge, courbe d'apprentissage et ajout de résultats.

const LIGHT_LABELS = {green:'Fiable', orange:'À vérifier', red:'Relancer un calcul EF'};
state.tolerances = (() => { try { return JSON.parse(localStorage.getItem('gp-tolerances') || '{}') || {}; } catch { return {}; } })();
state.lastPrediction = null;

function saveTolerances() { try { localStorage.setItem('gp-tolerances', JSON.stringify(state.tolerances)); } catch {} }
function outputOf(name) { return (state.result.outputs || [state.result]).find(o => o.target === name) || {type:'numeric'}; }
function tolerance(name) { const t = state.tolerances[name]; return t && Number.isFinite(t.value) && t.value > 0 ? t : null; }
function toleranceLimit(name, mean) { const t = tolerance(name); return !t ? null : t.mode === 'rel' ? t.value / 100 * Math.abs(mean) : t.value; }

// Feu d'une prédiction : vert si l'intervalle à 95 % tient dans la tolérance,
// orange jusqu'à 2 fois la tolérance (ou extrapolation), rouge au-delà.
function lightFor(name, p, outside=false) {
  const t = tolerance(name); if (!t) return null;
  let level, detail;
  if (outputOf(name).type === 'categorical') {
    const probabilities = Object.values(p.probabilities), best = Math.max(...probabilities), threshold = t.value / 100;
    const middle = (threshold + 1 / probabilities.length) / 2;
    level = best >= threshold ? 'green' : best >= middle ? 'orange' : 'red';
    detail = `Probabilité de la classe prédite : ${number(best * 100, 3)} % · seuil : ${number(t.value, 3)} %`;
  } else {
    const limit = toleranceLimit(name, p.mean), half = 1.96 * p.std;
    level = half <= limit ? 'green' : half <= 2 * limit ? 'orange' : 'red';
    detail = `Intervalle à 95 % : ±${number(half, 4)} · tolérance : ±${number(limit, 4)}`;
  }
  if (outside && level === 'green') { level = 'orange'; detail += ' · extrapolation'; }
  return {level, detail};
}
function lightBadge(level) { const badge = document.createElement('span'); badge.className = 'light light-' + level; badge.textContent = LIGHT_LABELS[level]; return badge; }

function toleranceField(name, onChange) {
  const categorical = outputOf(name).type === 'categorical', current = state.tolerances[name] || {};
  const field = document.createElement('div'), title = document.createElement('strong'), row = document.createElement('div');
  const input = document.createElement('input'), mode = document.createElement('select');
  field.className = 'tolerance-field'; row.className = 'tolerance-inputs'; title.textContent = name;
  input.type = 'text'; input.inputMode = 'decimal'; input.placeholder = categorical ? 'ex. 90' : 'ex. 0,05';
  input.value = Number.isFinite(current.value) ? String(current.value).replace('.', ',') : '';
  input.setAttribute('aria-label', 'Tolérance pour ' + name);
  (categorical ? [['prob', 'Confiance minimale (%)']] : [['abs', '± valeur absolue'], ['rel', '± % de la prédiction']]).forEach(([v, t]) => mode.add(new Option(t, v)));
  mode.value = current.mode && [...mode.options].some(o => o.value === current.mode) ? current.mode : mode.options[0].value;
  mode.disabled = categorical; mode.setAttribute('aria-label', 'Type de tolérance pour ' + name);
  const update = () => {
    const value = Number(input.value.trim().replace(',', '.'));
    if (input.value.trim() && Number.isFinite(value) && value > 0 && (!categorical || value < 100)) state.tolerances[name] = {mode: mode.value, value};
    else delete state.tolerances[name];
    input.setAttribute('aria-invalid', String(Boolean(input.value.trim()) && !state.tolerances[name]));
    saveTolerances(); onChange();
  };
  input.addEventListener('input', update); mode.addEventListener('change', update);
  row.append(input, mode); field.append(title, row); return field;
}

function setupTolerances() {
  const box = $('prediction-tolerances'); box.replaceChildren();
  (state.result.targets || [state.result.target]).forEach(name => box.append(toleranceField(name, renderPredictionCards)));
}

function renderPredictionCards() {
  const prediction = state.lastPrediction, output = $('prediction-output');
  if (!prediction || !state.result) return;
  output.replaceChildren();
  const outputs = prediction.outputs || {[prediction.target]: {...prediction, type:'numeric'}}, outside = prediction.outside.length > 0;
  (state.result.targets || [prediction.target]).forEach(name => {
    const p = outputs[name], card = document.createElement('div'), title = document.createElement('strong'), detail = document.createElement('p');
    card.className = 'prediction-item';
    if (p.type === 'categorical') {
      title.textContent = name + ' : ' + p.label;
      detail.textContent = Object.entries(p.probabilities).map(([label, prob]) => label + ' : ' + number(prob * 100, 3) + ' %').join(' · ');
    } else {
      title.textContent = name + ' prédit = ' + number(p.mean, 8);
      detail.textContent = `Intervalle prédictif nominal à 95 % : [${number(p.lower, 8)} ; ${number(p.upper, 8)}]`;
    }
    card.append(title, detail);
    const light = lightFor(name, p, outside);
    if (light) { const small = document.createElement('small'); small.className = 'light-detail'; small.textContent = light.detail; card.append(lightBadge(light.level), small); }
    output.append(card);
  });
  if (outside) {
    const note = document.createElement('p'); note.className = 'extrapolation';
    note.textContent = `Extrapolation : ${prediction.outside.join(', ')} hors de la plage d’apprentissage. La prédiction peut être moins fiable.`; output.append(note);
  }
  output.hidden = false;
}

// Loi de puissance erreur ≈ a · n^(−b), ajustée en log-log par moindres carrés.
function powerFit(points) {
  const usable = points.filter(p => p.mean > 0 && p.n > 0);
  if (usable.length < 3) return null;
  const x = usable.map(p => Math.log(p.n)), y = usable.map(p => Math.log(p.mean));
  const mx = x.reduce((a, v) => a + v, 0) / x.length, my = y.reduce((a, v) => a + v, 0) / y.length;
  const sxx = x.reduce((a, v) => a + (v - mx) ** 2, 0); if (!sxx) return null;
  const slope = x.reduce((a, v, i) => a + (v - mx) * (y[i] - my), 0) / sxx;
  return {a: Math.exp(my - slope * mx), b: -slope};
}

// Valeur typique d'une sortie numérique : moyenne des |valeurs| observées.
function typicalValue(r) { const y = r.data.y.map(Number).filter(Number.isFinite); return y.length ? y.reduce((a, v) => a + Math.abs(v), 0) / y.length : 0; }

// Erreur visée sur la courbe d'après la tolérance de la sortie.
function curveTarget(r) {
  const t = tolerance(r.target); if (!t) return null;
  if (r.type === 'categorical') return {value: 1 - t.value / 100, label: `Taux d’erreur visé (${number(100 - t.value, 3)} %)`};
  const scale = t.mode === 'rel' ? typicalValue(r) * t.value / 100 : t.value;
  return {value: scale / 1.96, label: 'RMSE visée ≈ tolérance / 1,96'};
}

// Question posée à l'ingénieur : « je veux me tromper d'au plus x % ».
function accuracyQuestion(r, onChange) {
  const categorical = r.type === 'categorical', current = state.tolerances[r.target];
  const box = document.createElement('div'), label = document.createElement('label'), input = document.createElement('input'), hint = document.createElement('p');
  input.type = 'text'; input.inputMode = 'decimal'; input.placeholder = categorical ? '10' : '2'; input.id = 'accuracy-input';
  if (current && categorical) input.value = String(+(100 - current.value).toPrecision(6)).replace('.', ',');
  else if (current && current.mode === 'rel') input.value = String(current.value).replace('.', ',');
  const before = categorical ? 'Je veux que la classe prédite de ' : 'Je veux me tromper d’au plus ';
  const after = categorical ? ' soit fausse au plus ' : ' % sur ';
  label.htmlFor = input.id;
  if (categorical) label.append(before, Object.assign(document.createElement('strong'), {textContent: r.target}), after, input, ' % du temps');
  else label.append(before, input, after, Object.assign(document.createElement('strong'), {textContent: r.target}));
  hint.className = 'note';
  const typical = categorical ? 0 : typicalValue(r);
  hint.textContent = categorical ? 'Sur 100 prédictions, au plus x seraient fausses. Cette valeur règle aussi les feux de l’onglet Prédire.'
    : `Dans 95 % des cas, l’écart avec le calcul éléments finis resterait sous x % de la valeur typique de ${r.target} (moyenne des |valeurs| ≈ ${number(typical, 4)}). Cette valeur règle aussi les feux de l’onglet Prédire.`;
  const baseHint = hint.textContent;
  if (!categorical && current && current.mode === 'abs') hint.textContent += ` Une tolérance absolue de ±${number(current.value, 4)} est actuellement définie dans Prédire ; une saisie ici la remplace.`;
  input.addEventListener('input', () => {
    const value = Number(input.value.trim().replace(',', '.')), valid = Number.isFinite(value) && value > 0 && value < 100;
    if (valid) state.tolerances[r.target] = categorical ? {mode: 'prob', value: 100 - value} : {mode: 'rel', value};
    else if (!input.value.trim() || (state.tolerances[r.target] || {}).mode !== 'abs') delete state.tolerances[r.target];
    input.setAttribute('aria-invalid', String(Boolean(input.value.trim()) && !valid));
    if (valid) hint.textContent = baseHint;
    saveTolerances(); onChange();
  });
  label.className = 'accuracy-label'; box.append(label, hint); return box;
}

function verdictBox(level, title, lines) {
  const box = $('learning-verdict'); box.className = 'verdict verdict-' + level;
  const heading = document.createElement('strong'); heading.textContent = title;
  box.replaceChildren(heading, ...lines.filter(Boolean).map(text => Object.assign(document.createElement('p'), {textContent: text})));
}

function learningAnalysis(r) {
  const curve = r.learning_curve; if (!curve) return null;
  const points = curve.points, fit = powerFit(points), target = curveTarget(r), current = points[points.length - 1];
  const modelCount = r.model_count || r.train_count, needed = fit && target && fit.b > .05 ? (fit.a / target.value) ** (1 / fit.b) : null;
  return {curve, points, fit, target, current, modelCount, needed};
}

// Réponse en clair : assez de points, ou combien en faut-il encore.
function renderVerdict(r, analysis) {
  const t = tolerance(r.target), categorical = r.type === 'categorical';
  if (!t) { verdictBox('empty', 'Indiquez l’erreur acceptable ci-dessus.', ['Le site vous dira si le modèle a assez de points ou combien de calculs éléments finis il faudrait encore.']); return; }
  if (!analysis) { verdictBox('empty', 'Estimation indisponible.', ['Ce modèle a été entraîné avec une version précédente. Relancez l’analyse pour la calculer.']); return; }
  const {fit, target, current, modelCount, needed} = analysis, typical = categorical ? 1 : typicalValue(r);
  if (!categorical && !(typical > 0)) { verdictBox('empty', 'Estimation impossible en pourcentage.', ['Toutes les valeurs de la sortie sont nulles.']); return; }
  // Erreur exprimée comme l'utilisateur la saisit : % à 95 % (numérique) ou % de mauvaises classes.
  const asPercent = err => categorical ? 100 * err : 100 * 1.96 * err / typical;
  const wanted = asPercent(target.value), unit = categorical ? ' % de prédictions fausses' : ' %';
  const fmt = v => (categorical ? '' : '±') + number(v, 2) + unit;
  const now = `Aujourd’hui (mesuré sur le test réservé) : ${fmt(asPercent(current.mean))}${categorical ? '' : ' dans 95 % des cas'}.`;
  let share = null;
  if (!categorical) {
    const p = r.parity, limit = 1.96 * target.value, inside = p.actual.filter((a, i) => Math.abs(a - p.predicted[i]) <= limit).length;
    share = `${number(100 * inside / p.actual.length, 3)} % des points de test sont déjà à moins de ${number(wanted, 3)} % près.`;
  }
  if (current.mean <= target.value) {
    verdictBox('green', `Oui, le modèle a assez de points pour ${fmt(wanted)}.`, [now, share, 'Inutile de lancer de nouveaux calculs pour cette précision ; les feux de l’onglet Prédire signalent les rares zones moins sûres.']);
    return;
  }
  if (!fit) { verdictBox('orange', `Pas encore : l’objectif de ${fmt(wanted)} n’est pas atteint.`, [now, share, 'Pas assez de données pour estimer combien de points il faudrait.']); return; }
  const achievable = factor => fmt(asPercent(fit.a * (factor * modelCount) ** -fit.b));
  if (fit.b <= .05) {
    verdictBox('red', `Non, et ajouter des points n’y changera presque rien.`, [now, share, 'L’erreur ne diminue plus quand on ajoute des données : revoir plutôt les entrées choisies, le noyau ou le bruit numérique des calculs.']);
    return;
  }
  if (needed <= modelCount) {
    verdictBox('green', `Probablement oui pour ${fmt(wanted)}.`, [now, share,
      `Le modèle livré est réentraîné sur ${modelCount} points, ce qui devrait suffire (≈ ${Math.ceil(needed)} nécessaires d’après la tendance). Non vérifié sur un test indépendant : ajoutez quelques résultats pour le confirmer.`]);
    return;
  }
  if (needed > 20 * modelCount) {
    verdictBox('red', `Non : ${fmt(wanted)} semble hors de portée.`, [now, share,
      `Il faudrait plus de 20 fois les ${modelCount} points actuels. À titre indicatif, avec 2 fois plus de points on peut espérer ${achievable(2)}, avec 5 fois plus ${achievable(5)}.`]);
    return;
  }
  const more = Math.max(1, Math.ceil(needed - modelCount));
  verdictBox('orange', `Pas encore : il faut environ ${more} calcul${more > 1 ? 's' : ''} éléments finis de plus.`, [now, share,
    `Pour ${fmt(wanted)}, il faudrait environ ${Math.ceil(needed)} points au total ; le modèle en a ${modelCount}. Ordre de grandeur : ajoutez-les par lots avec « Ajouter des résultats » pour vérifier que l’estimation tient.`]);
}

function renderLearning(r, withControls) {
  if (withControls) $('learning-controls').replaceChildren(accuracyQuestion(r, () => renderLearning(currentResult(), false)));
  $('chart-title').textContent = 'Précision · ' + r.target;
  $('chart-description').textContent = r.type === 'categorical' ? 'Quel taux d’erreur pouvez-vous accepter ? Le site estime si les données actuelles suffisent.'
    : 'Quelle erreur pouvez-vous accepter par rapport au calcul éléments finis ? Le site estime si les données actuelles suffisent.';
  const analysis = learningAnalysis(r);
  renderVerdict(r, analysis);
  if (!analysis) { $('learning-estimate').textContent = ''; $('learning-chart-note').textContent = 'Courbe indisponible pour ce modèle.'; Plotly.purge('learning-chart'); }
  else { renderLearningEstimate(analysis); if ($('learning-details').open) renderLearningChart(r, analysis); }
  renderUpdateHistory(r);
}

function renderLearningEstimate({fit, target, current, modelCount, needed}) {
  let text;
  if (!fit) text = 'Pas assez de points pour estimer la tendance de l’erreur.';
  else if (fit.b <= .05) text = `L’erreur ne diminue presque plus quand on ajoute des points (pente ${number(fit.b, 2)}).`;
  else {
    text = `Tendance : erreur ∝ n^−${number(fit.b, 2)} ; doubler le nombre de points divise l’erreur par environ ${number(2 ** fit.b, 3)}.`;
    if (target) text += ` Erreur visée (RMSE) : ${number(target.value, 4)} ; mesurée : ${number(current.mean, 4)}` + (needed ? ` ; points nécessaires estimés : ≈ ${Math.ceil(needed)} (modèle actuel : ${modelCount}).` : '.');
  }
  $('learning-estimate').textContent = text;
}

function renderLearningChart(r, analysis = learningAnalysis(r)) {
  if (!analysis) return;
  const {curve, points, fit, target, modelCount, needed} = analysis;
  $('learning-chart-note').textContent = `${curve.label} sur le test réservé selon le nombre de points d’apprentissage (sous-échantillons tirés au hasard, moyenne ± écart-type). Échelles logarithmiques. Le point d’intersection entre la tendance pointillée et la ligne rouge donne le nombre de points estimé.`;
  const current = points[points.length - 1];
  const xMax = Math.max(modelCount, current.n) * 2.2, xEnd = Math.min(Math.max(xMax, needed && needed < 20 * modelCount ? needed * 1.15 : 0), 25 * modelCount);
  const traces = [{x: points.map(p => p.n), y: points.map(p => p.mean), mode: 'lines+markers', name: 'Mesuré (test réservé)', line: {color: blue, width: 2}, marker: {size: 8, color: blue},
    error_y: {type: 'data', array: points.map(p => p.std), color: '#afc7ef', thickness: 1.2, width: 3}, hovertemplate: '%{x} points : %{y:.4g}<extra></extra>'}];
  if (fit) {
    const xs = Array.from({length: 40}, (_, i) => points[0].n * (xEnd / points[0].n) ** (i / 39));
    traces.push({x: xs, y: xs.map(n => fit.a * n ** -fit.b), mode: 'lines', name: `Tendance ∝ n^−${number(fit.b, 2)}`, line: {color: gray, dash: 'dot', width: 2}, hoverinfo: 'skip'});
  }
  if (curve.updates?.length) traces.push({x: curve.updates.map(u => u.n), y: curve.updates.map(u => u.value), mode: 'markers', name: 'Nouveaux points (avant intégration)',
    marker: {symbol: 'star', size: 13, color: teal}, customdata: curve.updates.map(u => [u.count, u.filename]), hovertemplate: 'Modèle à %{x} points, testé sur %{customdata[0]} nouveaux points<br>%{customdata[1]}<br>%{y:.4g}<extra></extra>'});
  if (target) traces.push({x: [points[0].n, xEnd], y: [target.value, target.value], mode: 'lines', name: target.label, line: {color: '#c0392b', dash: 'dash', width: 1.5}, hoverinfo: 'skip'});
  const plotLayout = layout('Nombre de points d’apprentissage', curve.label + ' (test)');
  plotLayout.xaxis.type = 'log'; plotLayout.yaxis.type = 'log';
  Plotly.react('learning-chart', traces, plotLayout, {responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'], toImageButtonOptions: {format: 'png', filename: 'courbe-apprentissage', scale: 2}}).catch(e => error('Le graphique n’a pas pu être affiché : ' + e.message));
}
$('learning-details').addEventListener('toggle', () => { const r = currentResult(); if ($('learning-details').open && r && state.tab === 'learning') renderLearningChart(r); });

function renderUpdateHistory(r) {
  const updates = r.updates || []; show('update-history', updates.length > 0); if (!updates.length) return;
  const categorical = r.type === 'categorical';
  fillTable($('update-table'), ['Date', 'Fichier', 'Points ajoutés', 'Modèle', categorical ? 'Exactitude avant intégration' : 'RMSE avant intégration', categorical ? 'Exactitude au test initial' : 'RMSE au test initial'],
    updates.map(u => { const m = u.metrics_before[r.target] || {};
      return [new Date(u.date).toLocaleString('fr-FR'), u.filename, u.rows + (u.dropped ? ` (+${u.dropped} incomplète(s))` : ''), `${u.count_before} → ${u.count_after} points`,
        categorical ? number(m.accuracy, 4) + ' %' : m.rmse, categorical ? number(r.metrics.accuracy, 4) + ' %' : r.metrics.rmse]; }));
}

// Ajout de nouveaux résultats : nouvelle version du modèle, réajustée à chaud.
$('add-results').addEventListener('click', () => { if (!state.busy && state.result) $('add-results-input').click(); });
$('add-results-input').addEventListener('change', async event => {
  const file = event.target.files[0]; event.target.value = '';
  if (!file || state.busy || !state.job) return;
  if (!/\.(csv|xlsx)$/i.test(file.name)) return error('Choisissez un fichier CSV ou Excel (.xlsx).');
  if (file.size > 20 * 1024 * 1024) return error('Le fichier dépasse la limite de 20 Mo.');
  const parent = state.job, form = new FormData(); form.append('file', file);
  error(null); transferStatus(''); busy(true);
  try {
    const job = await api(`/api/jobs/${parent}/add-results`, {method: 'POST', body: form});
    state.job = job.id; remember(job.id);
    display('progress-view'); stage(3); $('result-state').textContent = 'Mise à jour du modèle';
    $('progress').value = 0; $('progress-percent').textContent = '0 %'; $('progress-title').textContent = 'Ajout des résultats…'; $('progress-detail').textContent = file.name; $('elapsed').textContent = '0 s';
    await pollJob(job.id, {
      done: async () => {
        const updated = await api('/api/jobs/' + job.id + '?details=1');
        setDataset(updated.dataset); applyConfiguration(updated.options);
        state.job = job.id; state.restored = Boolean(updated.restored); state.result = updated.result; busy(false); renderResults(); chooseTab('learning');
        const u = updated.update, m = u.metrics_before[state.result.target];
        transferStatus(`${u.rows} point(s) ajouté(s) depuis ${u.filename} : le modèle compte maintenant ${u.count_after} points. Avant intégration, ${m.rmse !== undefined ? 'RMSE ' + number(m.rmse, 4) : 'exactitude ' + number(m.accuracy, 4) + ' %'} sur ${state.result.target}${u.repeated ? ` · ${u.repeated} configuration(s) déjà connue(s)` : ''}. Pensez à sauvegarder le modèle.`);
      },
      error: message => { state.job = parent; remember(parent); busy(false); renderResults(); error(message); },
    });
  } catch (e) { state.job = parent; busy(false); error(e.message); }
});
