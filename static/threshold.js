function decisionControls(p){
 const enabled=dataset&&target&&models[nodes.find(n=>n.type==='model')?.params.algorithm]?.task==='classification';
 const d=p.decision;
 return `<div class="policyBox"><strong>Binary decisions</strong>
 <p>${d?esc(d.positive)+' ≥ '+d.threshold:'Compare validation alerts for two-class targets.'}</p>
 ${!enabled?'<p>Choose a target in Model to enable Threshold Lab.</p>':''}
 <button id="policy" class="btn primary" ${enabled?'':'disabled'}>Threshold Lab</button>
 ${d?'<button class="btn" id="clearPolicy">Use default</button>':''}</div>`
}
function pct(x){return x==null?'—':(100*x).toFixed(1)+'%'}
function decisionSummary(r,total){
 return metrics([['Precision',pct(r.precision),'Correct alerts'],['Recall',pct(r.recall),'Cases found'],
  ['F1',pct(r.f1),'Harmonic mean'],['Alerts',r.alerts,pct(r.alerts/total)+' of '+total]])+
  `<div class="counts"><span>TP <b>${r.tp}</b></span><span>FP <b>${r.fp}</b></span><span>FN <b>${r.fn}</b></span><span>TN <b>${r.tn}</b></span><span>Weighted cost <b>${format(r.cost)}</b></span></div>`
}
function finalDecision(d,total){
 return `<section class="result-section"><h3>Holdout · P(${esc(d.positive)}) ≥ ${d.threshold}</h3>
 ${decisionSummary(d,total)}<p>False alarm weight ${d.fp_cost} · Miss weight ${d.fn_cost} · — means undefined</p></section>`
}
function prChart(curve,r){
 const x=v=>50+v*440,y=v=>175-v*155;
 let lines='',path=curve.map(([rec,pre])=>x(rec)+','+y(pre)).join(' ');
 for(const v of [0,.25,.5,.75,1]){
  lines+=`<line x1="50" x2="490" y1="${y(v)}" y2="${y(v)}"/><text x="41" y="${y(v)+4}" text-anchor="end">${100*v}%</text><text x="${x(v)}" y="193" text-anchor="middle">${100*v}%</text>`
 }
 return `<svg viewBox="0 0 520 219" class="plot" role="img" aria-label="Validation precision versus recall"><text x="50" y="12">Precision</text>${lines}
 <polyline points="${path}" fill="none" stroke="#0066cc" stroke-width="2"/>
 ${r.precision==null?'':`<circle cx="${x(r.recall)}" cy="${y(r.precision)}" r="5" fill="#1d1d1f" stroke="white" stroke-width="2"/>`}
 <text x="270" text-anchor="middle" y="213">Recall</text></svg>`
}
async function openThreshold(node){
 if(busy){status('Wait for training to finish.');return}
 const pane=$('threshold'),snapshot=JSON.stringify(cfg()),old=node.params.decision;
 tabs('threshold');
 pane.innerHTML='<div class="labhead"><h2>Threshold Lab</h2><button class="btn" id="backPolicy">Back to Evaluate</button></div><div id="trade" role="status"><progress></progress> Fitting training folds…</div>';
 $('backPolicy').onclick=()=>tabs('workflow');
 const area=$('trade');
 busy=true;renderOverview();
 try{
  const d=await(await post('/api/threshold',cfg())).json();
  if(snapshot!==JSON.stringify(cfg())||!area.isConnected||!nodes.includes(node))return;
  area.innerHTML=`<p>${esc(splitCaption(d.split))} · ${d.folds} folds · ${d.covered}/${d.train} OOF predictions · ${d.train-d.covered} warm-up rows · ${d.held} test rows reserved</p>
  ${weightedLab()?'<p>Balanced training · Scores can shift with class weights. Choose a cutoff using validation precision and recall.</p>':''}
  <div class="labbox labcontrols">
  <label>Positive class<select id="pos"><option value="">Choose class</option>${d.policies.map((a,i)=>`<option value="${i}">${esc(a.label)} (${a.support})</option>`).join('')}</select></label>
  <label>Threshold ≥ <b id="cut"></b><input id="slider" type="range" min="0" max="100" value="${Math.round(100*(old?.threshold??.5))}"></label>
  <label>False alarm weight<input id="fpw" type="number" value="${old?.fp_cost??1}" min="0" max="1000000" step="any" required></label>
  <label>Miss weight<input id="fnw" type="number" value="${old?.fn_cost??1}" min="0" max="1000000" step="any" required></label></div>
  <div id="tradeStats"></div>
  <div class="labhead"><small>TP / TN correct · FP false alarms · FN misses · Cost = weighted FP + FN</small><button class="btn primary" id="applyPolicy" disabled>Apply threshold</button></div>
  <div id="policyChart"></div>`;
  if(old)$('pos').value=String(d.policies.findIndex(a=>a.label===old.positive));
  let policy;
  function draw(){
   const t=Number($('slider').value), a=d.policies[$('pos').value];
   $('cut').textContent=(t/100).toFixed(2);
   $('applyPolicy').disabled=true;
   $('policyChart').replaceChildren();
   if(!a||!$('fpw').checkValidity()||!$('fnw').checkValidity()){
    $('tradeStats').textContent=a?'Enter weights from 0 to 1,000,000.':'Choose the class that should trigger an alert.';
    return
   }
   const fp=Number($('fpw').value),fn=Number($('fnw').value);
   const row=i=>({...a.rows[i],cost:a.rows[i].fp*fp+a.rows[i].fn*fn});
   const r=row(t);
   policy={positive:a.label,threshold:r.threshold,fp_cost:fp,fn_cost:fn,signature:d.signature};
   $('tradeStats').innerHTML=decisionSummary(r,d.covered);
   $('applyPolicy').disabled=false;
   const samples=[...new Set([10,25,40,50,60,75,90,t])].sort((a,b)=>a-b);
   $('policyChart').innerHTML=`<div class="tradeGrid"><section><h3>Precision–recall</h3>${prChart(a.curve,r)}
   <small>${a.support} positive cases · ${d.covered-a.support} negatives. ${Math.min(a.support,d.covered-a.support)<20?'Few examples. Estimates may be unstable.':''}</small></section>
   <section><h3>Compare cutoffs</h3><div class="table-wrap"><table><thead><tr><th>Cutoff</th><th>Precision</th><th>Recall</th><th>F1</th><th>Alerts</th><th>Cost</th></tr></thead><tbody>
   ${samples.map(i=>{const b=row(i);return `<tr class="${i===t?'chosen':''}"><td><button data-cut="${i}">${b.threshold.toFixed(2)}</button></td><td>${pct(b.precision)}</td><td>${pct(b.recall)}</td><td>${pct(b.f1)}</td><td>${b.alerts}</td><td>${format(b.cost)}</td></tr>`}).join('')}
   </tbody></table></div></section></div>
   <p>— means undefined. FP and FN costs affect the comparison only. Apply saves the cutoff in Evaluate. Run pipeline separately for the holdout. Workflow edits reset this policy.</p>`;
   area.querySelectorAll('[data-cut]').forEach(b=>b.onclick=()=>{analysisDirty=true;$('slider').value=b.dataset.cut;draw()})
  }
  area.querySelectorAll('input,select').forEach(el=>el.oninput=()=>{analysisDirty=true;draw()});
  $('applyPolicy').onclick=()=>{
   if(!policy||busy||!nodes.includes(node)||snapshot!==JSON.stringify(cfg()))return;
   analysisDirty=false;node.params.decision=policy;changed(true);status('Threshold saved · Run pipeline for holdout results')
  };
  draw()
 }catch(e){area.textContent=e.message}
 finally{busy=false;renderOverview()}
}
