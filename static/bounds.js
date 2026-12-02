'use strict';
// Bornes des hyperparamètres : pas de saisie manuelle, élargissement proposé
// depuis l'onglet Noyaux quand un paramètre appris touche une borne.
const DEFAULT_KERNEL_BOUNDS={length:[1e-2,1e3],signal:[1e-3,1e3],noise:[1e-8,1],alpha:[1e-3,1e3],linear:[1e-3,1e3]};
const BOUND_GROUP_LABELS={length:'Longueurs de corrélation',signal:'Variance du signal',noise:'Variance du bruit',alpha:'Paramètre α',linear:'Paramètre linéaire σ₀'};
const BOUND_LIMITS=[1e-12,1e12],BOUND_FACTOR=100;
function formatBound(v){
  if(v>=1e-3&&v<1e6)return number(v,4);
  const exponent=Math.round(Math.log10(v)),mantissa=v/10**exponent,sup=String(exponent).replace(/[-0-9]/g,c=>'⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(c)]);
  return (Math.abs(mantissa-1)<1e-9?'':number(mantissa,3)+'·')+'10'+sup;
}
function boundGroup(parameter){
  const name=String(parameter).split('__').pop();
  return {length_scale:'length',noise_level:'noise',alpha:'alpha',sigma_0:'linear',constant_value:'signal'}[name]||null;
}
function boundsOf(r){return Object.fromEntries(Object.entries(DEFAULT_KERNEL_BOUNDS).map(([k,v])=>[k,(r?.kernel_bounds?.[k]||(k==='length'&&r?.length_bounds)||v).map(Number)]));}
function boundHits(r){
  // Diagnostics des modèles livrés (toutes sorties et classes) + messages de l'optimiseur.
  const hits=new Set();
  (r.outputs||[r]).forEach(o=>[o.bound_diagnostics||[],...(o.kernel_variants||[]).map(v=>v.bound_diagnostics||[])].flat().forEach(d=>{const g=d.group||boundGroup(d.parameter);if(d.hit&&g)hits.add(g+':'+d.hit);}));
  (r.warnings||[]).forEach(m=>{const match=/parameter (\S+) is close to the specified (lower|upper) bound/.exec(m);const g=match&&boundGroup(match[1]);if(g)hits.add(g+':'+match[2]);});
  return [...hits].map(h=>{const [group,side]=h.split(':');return{group,side};});
}
function proposedBounds(r){
  const current=boundsOf(r),next=structuredClone(current),changes=[];
  boundHits(r).forEach(({group,side})=>{
    const i=side==='lower'?0:1,value=side==='lower'?Math.max(BOUND_LIMITS[0],current[group][0]/BOUND_FACTOR):Math.min(BOUND_LIMITS[1],current[group][1]*BOUND_FACTOR);
    if(value!==next[group][i]){next[group][i]=value;changes.push({group,side,from:current[group][i],to:value});}
  });
  return{bounds:next,changes};
}
function kernelWarningsVisible(){const r=state.result;return Boolean(r&&(r.warnings?.length||boundHits(r).length));}
function renderKernelWarnings(){
  const r=state.result;if(!r)return;
  const warnings=r.warnings||[],{changes}=proposedBounds(r),count=warnings.length||boundHits(r).length;
  $('kernel-alert-badge').textContent=count;show('kernel-alert-badge',count>0);
  $('kernel-alert-badge').title=count+' avertissement(s)';
  show('warnings',warnings.length>0);$('warnings').querySelector('summary').textContent=`${warnings.length} message(s) de l’optimiseur — consulter les détails`;
  const list=$('warnings').querySelector('ul');list.replaceChildren();warnings.forEach(message=>{const li=document.createElement('li');li.textContent=message;list.append(li);});
  show('retrain-box',changes.length>0);
  if(changes.length){
    const text=$('retrain-text');text.replaceChildren('Des hyperparamètres sont proches d’une de leurs bornes. Le réentraînement relance tout le calcul (choix du noyau compris) avec ces bornes élargies :');
    const ul=document.createElement('ul');changes.forEach(c=>{const li=document.createElement('li');li.textContent=`${BOUND_GROUP_LABELS[c.group]} · borne ${c.side==='lower'?'minimale':'maximale'} : ${formatBound(c.from)} → ${formatBound(c.to)}`;ul.append(li);});text.append(ul);
    if(r.restored||state.restored)text.append(Object.assign(document.createElement('span'),{textContent:'Le calcul repart du fichier de données du modèle.'}));
  }
}
function setKernelBounds(bounds){
  const full=bounds?boundsOf({kernel_bounds:bounds}):null;
  const custom=full&&Object.entries(full).some(([k,v])=>v[0]!==DEFAULT_KERNEL_BOUNDS[k][0]||v[1]!==DEFAULT_KERNEL_BOUNDS[k][1]);
  state.kernelBounds=custom?full:null;
  show('bounds-status',Boolean(custom));
  if(custom)$('bounds-status-text').textContent='Bornes élargies après un avertissement : '+Object.entries(full).filter(([k,v])=>v[0]!==DEFAULT_KERNEL_BOUNDS[k][0]||v[1]!==DEFAULT_KERNEL_BOUNDS[k][1]).map(([k,v])=>`${BOUND_GROUP_LABELS[k]} ${formatBound(v[0])} – ${formatBound(v[1])}`).join(' ; ')+'.';
}
$('reset-bounds').addEventListener('click',()=>{if(state.busy)return;setKernelBounds(null);configurationChanged();});
$('retrain-bounds').addEventListener('click',()=>{
  const r=state.result;if(state.busy||!r)return;
  const {bounds,changes}=proposedBounds(r);if(!changes.length)return;
  if(!window.confirm('Le modèle va être entièrement recalculé avec des bornes élargies et remplacera le modèle actuel. Pensez à le sauvegarder si vous souhaitez le conserver.\n\nLancer le réentraînement ?'))return;
  const previous=state.kernelBounds;setKernelBounds(bounds);saveConfiguration();
  startAnalysis().catch(e=>{setKernelBounds(previous);saveConfiguration();error(e.message);});
});
