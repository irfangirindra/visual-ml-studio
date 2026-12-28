let snapshot='', experiment=null, comparing=false;
function resetLab(){
 snapshot=''; experiment=null;
 $('board')?.replaceChildren();
 if(!$('lab').classList.contains('hidden'))openLab();
}
function weightedLab(){return nodes.some(n=>n.type==='balance'&&n.params.method==='balanced')}
const metricGoals = {
 'Accuracy':'Count all correct predictions equally. Common classes can dominate.',
 'Weighted F1':'Balance precision and recall within each class, weighted by class frequency.',
 'Macro precision':'When false alerts are costly, compare how often predicted labels are correct. Each class counts equally.',
 'Macro recall':'When misses are costly, compare how many actual cases each model finds. Each class counts equally.',
 'MAE':'Minimize average absolute error in target units.',
 'RMSE':'Penalize large misses more heavily than MAE.'
};
function openLab(){
 const id=JSON.stringify(cfg());
 if(snapshot===id)return;
 snapshot=id;
 const task=models[nodes.find(n=>n.type==='model')?.params.algorithm]?.task;
 $('lab').innerHTML=`
 <div class="labhead"><div><h2>Experiment Lab</h2><small>Training folds only · Holdout reserved</small></div>
 <button class="btn primary" id="compare">Compare models</button></div>
 <div class="labbox">
 <div class="labcontrols">
 <label>Task<select id="labtask"><option value="classification">Classification</option><option value="regression">Regression</option></select></label>
 <label>Target<select id="labtarget"><option value="">Select target</option>${(dataset?.profile.fields||[]).map(f=>`<option value="${esc(f.name)}">${esc(f.name)}</option>`).join('')}</select></label>
 <label>Rank by<select id="rankby" aria-describedby="metricGoal"></select></label><label>CV folds<select id="folds"><option>2</option><option selected>3</option><option>4</option><option>5</option></select></label>
 <label>Search<select id="searchmode"><option value="one">Single preset</option><option value="two">Up to 2 per model</option></select></label>
 </div><p id="metricGoal"></p><div id="choices"></div>
 <small>${weightedLab()?'Balanced weights · Compatible classifiers only':'Choose up to 5 models · Choose clustering in Model'}</small></div>
 <div id="labstate" role="status"></div><div id="board"></div>`;
 if(nodes.some(n=>n.type==='balance'))$('labtask').querySelector('[value=regression]').disabled=true;
 $('labtarget').value=target;
 $('labtask').value=task==='regression'&&!nodes.some(n=>n.type==='balance')?'regression':'classification';
 function choices(){
  $("rankby").innerHTML=($("labtask").value==="classification"?["Accuracy","Weighted F1","Macro precision","Macro recall"]:["RMSE","MAE"]).map(x=>"<option>"+x+"</option>").join("");
  $('choices').innerHTML=Object.entries(models).filter(([key,m])=>m.task===$('labtask').value&&(!weightedLab()||['logistic','rf_classifier','tree_classifier','svc'].includes(key)))
   .map(([key,m],i)=>`<label><input type="checkbox" value="${key}" ${i<3?'checked':''}>${esc(m.label.replace(/ (Classifier|Regressor)$/, ''))}</label>`).join('');
 }
 if(labPrefs&&!(nodes.some(n=>n.type==='balance')&&labPrefs.task!=='classification')){
  $('labtask').value=labPrefs.task;
  $('labtarget').value=labPrefs.target;
 }
 choices();
 if(labPrefs&&!(nodes.some(n=>n.type==='balance')&&labPrefs.task!=='classification')){
  $('rankby').value=labPrefs.metric;
  $('folds').value=labPrefs.folds;
  $('searchmode').value=labPrefs.search?'two':'one';
  document.querySelectorAll('#choices input').forEach(b=>b.checked=labPrefs.algorithms.includes(b.value))
 }
 function updateGoal() {
  $('metricGoal').textContent=metricGoals[$('rankby').value];
 }
 updateGoal();
 $('rankby').onchange=updateGoal;
 $('labtask').onchange=()=>{choices();updateGoal()};
 $('lab').onchange=()=>{rememberLab();experiment=null;$('board').replaceChildren();$('labstate').textContent=''};
 const metricHelp=infoButton("accuracy","ranking metric");
 metricHelp.onclick=()=>guide(({"Accuracy":"accuracy","Weighted F1":"f1","Macro precision":"precision","Macro recall":"precision"})[$("rankby").value]||"errors");
 $("compare").before(metricHelp);
 $('compare').onclick=compareModels;
 lockLab();
}
function lockLab(){
 $('lab').querySelectorAll('input,select,#compare').forEach(el=>el.disabled=comparing);
 $('compare').textContent=comparing?'Comparing…':'Compare models';
}
async function compareModels(){
 if(busy)return;
 rememberLab();
 const payload={...cfg(),metric:$("rankby").value,target:$('labtarget').value,task:$('labtask').value,
  algorithms:Array.from(document.querySelectorAll('#choices :checked'),x=>x.value),
  folds:Number($('folds').value),search:$('searchmode').value==='two'};
 const state=$('labstate'), board=$('board');
 experiment=null;board.replaceChildren();
 busy=comparing=true;lockLab();renderOverview();
 state.innerHTML='<progress></progress> Fitting shared training folds…';
 try{
  const data=await(await post('/api/compare',payload)).json();
  if(!state.isConnected||dataset?.id!==payload.dataset||snapshot!==JSON.stringify(cfg()))return;
  recordComparison(data);experiment=data;
  state.textContent=`${splitCaption(data.split)} · ${data.folds}-fold development CV (selection may inflate scores)   ·   ${data.train} train   ·   ${data.holdout} held out   ·   Validated ${data.validation.reduce((n,v)=>n+v.test,0)}`;
  showRanks(data);
  if(!$('lab').classList.contains('hidden')){
   $('recommendation').focus({preventScroll:true});
   $('recommendation').scrollIntoView({block:'nearest'});
  }
 }catch(e){state.innerHTML='<span class="laberror">'+esc(e.message)+'</span>'}
 finally{busy=comparing=false;lockLab();renderOverview()}
}
function recommendationCard(r){
 const next=r.runner_up, alt=r.alternative;
 return `<section class="labbox" id="recommendation" tabindex="-1" aria-labelledby="recTitle" aria-describedby="recScore recReason">
  <h2 id="recTitle">Model recommendation · ${esc(r.metric)}</h2>
  <p id="recScore">${esc(r.winner.summary)}</p>
  <p id="recReason">${esc(r.reason)} ${esc(r.guidance)}</p>
  ${r.macro_comparison.length?`<p>${r.macro_comparison.map(row=>esc(row.rank===1?r.winner.name:next.name)+' · precision '+(100*row.precision).toFixed(1)+'% · recall '+(100*row.recall).toFixed(1)+'%').join('<br>')}<br>These averages give each class equal weight across validation folds. For a two-class target, compare alerts and misses in Threshold Lab.</p>`:''}
  ${next?`<p>${esc(next.summary)} <br>${esc(r.metric)} gap · ${esc(next.gap)}. ${esc(next.paired)}</p>`:''}
  ${alt?`<p><strong>Simpler option</strong> · ${esc(alt.name)} (${esc(alt.gap)}). It falls ${esc(r.margin_rule)}. ${esc(alt.rationale)}</p>`:''}
  <p class="recNote">Each fold tests the model on a different part of the training data. ${r.higher_is_better?'pp = percentage points. ':''}${esc(r.limitations)}</p>
  <p><span class="compactHint">Scroll the table to the right. </span>Choose <strong>Apply</strong> below, then <strong>Run pipeline</strong> for the final holdout evaluation.</p>
 </section>`;
}
function showRanks(d){
 const config=r=>Object.entries(r.params).map(([key,v])=>key+'='+((key==='max_depth'&&!v)?'unlimited':v)).join(' · ')||'Default';
 const score=(r,i)=>[r.mean[i],r.std[i]].map(x=>d.higher?(100*x).toFixed(2)+'%':Number(x.toPrecision(4))).join(' ± ');
 $('board').innerHTML=recommendationCard(d.recommendation)+`<div class="labhead"><div><h2>Leaderboard</h2><small>Mean ± SD · ${d.metrics[0]} ${d.higher?'higher':'lower'} is better</small></div>
 <button class="btn small" id="summary">Export JSON</button></div>
 <div class="table-wrap"><table><thead><tr><th>#</th><th>Model / parameters</th><th>${d.metrics[0]} ${d.higher?'↑':'↓'}</th><th>${d.metrics[1]}</th><th>Fit total</th><th></th></tr></thead>
 <tbody>${d.candidates.map((r,i)=>`<tr><td>${i+1}</td><td><strong>${esc(r.label)}</strong><small>${esc(config(r))}</small></td><td>${score(r,0)}</td><td>${score(r,1)}</td><td>${Math.round(1000*r.fit_seconds)} ms</td><td><button class="btn small" aria-label="Apply #${i+1} ${esc(r.label)}" data-apply="${i}">Apply</button></td></tr>`).join('')}</tbody></table></div>
 ${d.errors.map(e=>'<p class="laberror">'+esc(e)+'</p>').join('')}
 <p>Apply sets the model and target (${esc(d.target)}). Run pipeline separately to evaluate the holdout.</p>`;
 $('summary').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify({...d,errors:d.errors.map(message=>message.split(' — ')[0]+' (details omitted)')},null,2)],{type:'application/json'}));
  a.download='experiment.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
 };
 $('board').querySelectorAll('[data-apply]').forEach(b=>b.onclick=()=>{
  if(busy||experiment!==d||snapshot!==JSON.stringify(cfg()))return;
  const r=d.candidates[Number(b.dataset.apply)],m=nodes.find(n=>n.type==='model');
  m.params={...mk('model').params,algorithm:r.algorithm,...r.params};
  target=d.target;goStage('model');changed();visitInspector(true);
  status('Applied '+r.label+' · Run pipeline to evaluate');
 });
}
