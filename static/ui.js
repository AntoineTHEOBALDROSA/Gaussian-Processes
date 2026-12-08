'use strict';
// Le serveur construit la page (Datastar). Ce fichier ne fait que ce qu'un navigateur seul sait faire :
// dessiner les graphiques Plotly et les formules KaTeX, déposer un fichier, signaler une requête en cours.

// Graphique décrit par le serveur dans data-figure ; redessiné quand son empreinte change.
function plot(el, hash) {
  const host = el.firstElementChild, figure = JSON.parse(el.dataset.figure);
  const draw = () => Plotly.react(host, figure.data, figure.layout, figure.config)
    .catch(() => { host.textContent = 'Ce graphique n’a pas pu être affiché.'; });
  window.Plotly ? draw() : window.addEventListener('load', draw, {once: true});
  return hash;
}

function tex(el) {
  const draw = () => katex.render(el.dataset.tex, el, {displayMode: 'display' in el.dataset, throwOnError: false, strict: 'ignore',
    trust: context => context.command === '\\htmlClass'});
  window.katex ? draw() : window.addEventListener('load', draw, {once: true});
}

// Requête en cours (hors suivi de calcul et défilement) : curseur d'attente, fichiers choisis remis à zéro.
let pending = 0;
document.addEventListener('datastar-fetch', event => {
  const {type, el} = event.detail;
  if (el?.closest?.('[data-quiet]')) return;
  if (type === 'started') pending++;
  if (type === 'finished') {
    pending = Math.max(0, pending - 1);
    document.querySelectorAll('input[type=file]').forEach(input => { input.value = ''; });
  }
  document.body.classList.toggle('loading', pending > 0);
});

// Glisser-déposer sur la zone d'import : le fichier passe par le même champ que « parcourir ».
document.addEventListener('dragover', event => {
  event.preventDefault();
  document.getElementById('dropzone')?.classList.toggle('dragover', Boolean(event.target.closest?.('#dropzone')));
});
document.addEventListener('dragleave', event => {
  if (!event.relatedTarget) document.getElementById('dropzone')?.classList.remove('dragover');
});
document.addEventListener('drop', event => {
  event.preventDefault();
  const zone = document.getElementById('dropzone'), input = document.getElementById('file-input');
  zone?.classList.remove('dragover');
  if (!zone || !input || input.disabled || !event.target.closest?.('#dropzone')) return;
  if (event.dataTransfer.files.length !== 1) return;
  input.files = event.dataTransfer.files;
  input.dispatchEvent(new Event('change', {bubbles: true}));
});

// Onglets : flèches gauche/droite.
document.addEventListener('keydown', event => {
  const tab = event.target.closest?.('[role=tab]');
  if (!tab || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
  const tabs = [...tab.parentElement.querySelectorAll('[role=tab]:not(:disabled)')];
  const next = tabs[(tabs.indexOf(tab) + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length];
  event.preventDefault();
  next.focus();
  next.click();
});

// Paramètre du noyau survolé : son terme est surligné dans la formule.
for (const type of ['mouseover', 'mouseout', 'focusin', 'focusout']) {
  document.addEventListener(type, event => {
    const row = event.target.closest?.('#bounds-table tr[data-term]');
    if (!row) return;
    const active = type === 'mouseover' || type === 'focusin';
    row.classList.toggle('parameter-active', active);
    document.querySelectorAll('#selected-kernel-formula .term-' + row.dataset.term).forEach(el => el.classList.toggle('kernel-term-active', active));
  });
}
