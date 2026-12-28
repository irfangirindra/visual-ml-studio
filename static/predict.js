let predictionHandle=null, predictionRevision=0;
function invalidatePrediction(){
 predictionHandle=null;
 predictionRevision++;
 $('predict').innerHTML='';
 if(!$('predict').classList.contains('hidden'))openPredict()
}
function signed(v){return (v>0?'+':'')+format(v)}
function pp(n){return (n>0?'+':'')+Number((n*100).toFixed(2))}
function scoreTable(d,rows){
 const labels=d.classes.map(x=>'P('+x+')');
 return table(['Record','Prediction',...labels,'Notices'],rows.map((r,i)=>[i+1,r.value,...(r.probabilities||[]).map(pct),d.notes[i].join(' ')]))
}
function downloadScores(d){
 const quote=v=>{
  let s=String(v);
  if(typeof v==='string'&&/^\s*[=+@-]/.test(s))s="'"+s;
  return '"'+s.replaceAll('"','""')+'"'
 };
 const rows=[['record','prediction',...d.classes.map(c=>'P('+c+')'),'notices'],...d.rows.map((r,i)=>[i+1,r.value,...(r.probabilities||[]),d.notes[i].join(' ')])];
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([rows.map(r=>r.map(quote).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
 a.download='predictions.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
}
function openPredict(){
 const pane=$('predict');
 if(!predictionHandle){
  pane.innerHTML='<div class="empty"><h2>Prediction unavailable</h2><p>Run the current classification or regression workflow first. Changes require a new run.</p></div>';
  return
 }
 if($('scoring'))return;
 const handle=predictionHandle, workflow=JSON.stringify(cfg());
 pane.innerHTML=`<div class="labhead"><div><h2>Predict &amp; compare</h2><small>${esc(result.model)} · ${result.train_rows} training rows · Target ${esc(target)}</small></div>
 <div class="sourceRow"><label>Source row <input id="rowId" type="number" min="1" max="${dataset.profile.rows}" required></label><button class="btn" id="loadRow">Load</button></div></div>
 <div id="scoring" role="status"></div><div id="scenario"></div>`;
 let source=null;
 const current=rev=>rev===predictionRevision&&predictionHandle===handle&&workflow===JSON.stringify(cfg());
 async function query(params,onSuccess){
  const rev=++predictionRevision;
  $('scoring').textContent='Scoring locally…';
  try{
   const d=await(await post('/api/predict',{handle,workflow:cfg(),...params})).json();
   if(!current(rev))return;
   $('scoring').textContent='';onSuccess(d)
  }catch(e){
   if(!current(rev))return;
   $('scoring').textContent=e.message;
   if('csv' in params&&$('batchResult'))$('batchResult').textContent=e.message;
   if(/expire|workflow changed/i.test(e.message))$('scenario').replaceChildren()
  }
 }
 function edit(d){
  source=d.index;
  $('rowId').value=source;
  $('rowId').title='Source rows 1–'+d.count;
  const fields=d.fields.map((f,i)=>{
   const v=d.original[f.name], blank=v===null;
   const kind=f.kind==='date'&&v&&!/^\d{4}-\d{2}-\d{2}$/.test(v)?'text':f.kind;
   const hint=f.date|| (f.kind==='number'?'Number':'Text');
   return `<div class="raw"><label for="raw${i}">${esc(f.name)}<small>${esc(hint)}</small></label>
   <input type="${kind}" id="raw${i}" value="${esc(v)}" ${blank?'disabled':''} step="any" list="samples${i}">
   <datalist id="samples${i}">${f.examples.map(x=>'<option value="'+esc(x)+'"></option>').join('')}</datalist>
   <label class="nullBox"><input type="checkbox" id="null${i}" ${blank?'checked':''}>Missing</label></div>`
  }).join('');
  $('scenario').innerHTML=`<div class="scenarioGrid"><section class="labbox"><h3>Raw inputs</h3>
   <small>Source row ${source} · Cleaning runs before scoring</small><div id="rawFields">${fields}</div>
   <div class="rulebar"><button id="resetRow" class="btn">Reset</button><button class="btn primary" id="simulate">Predict</button></div></section>
   <section id="comparison"></section></div>
   <section class="result-section"><div class="labhead"><h3>Vary one input</h3>
   <select id="vary" aria-label="Vary one input">${d.fields.map((f,i)=>`<option value="${i}">${esc(f.name)}</option>`).join('')}</select></div>
   <div id="sweep"></div><small>Training values with other inputs fixed. Correlated inputs may form unrealistic combinations. This measures model sensitivity, not causality or SHAP.</small></section>
   <details class="result-section"><summary>Score a separate CSV</summary>
   <p>UTF-8 · Up to 500 records, 500 KiB · Empty cells mean missing. Use only these headers in any order.</p>
   <p>${d.fields.map(f=>esc(f.name)).join(' · ')}</p>
   <input type="file" id="batchFile" accept=".csv"><div id="batchResult"></div></details>
   <small>Model inputs after cleaning: ${d.features.map(esc).join(' · ')}. Uses the fitted training transforms without learning from these rows.</small>`;
  $('rawFields').oninput=()=>{
   predictionRevision++;
   $('scoring').textContent='';
   $('comparison').innerHTML='<p>Inputs changed. Select Predict to update.</p>';
   $('sweep').replaceChildren();
   d.fields.forEach((f,i)=>$('raw'+i).disabled=$('null'+i).checked)
  };
  function update(){
   const values=Object.create(null);
   for(const [i,f] of d.fields.entries()){
    const el=$('raw'+i);
    if(!el.disabled&&(!el.validity.valid||(!el.value&&el.type!=='text'))){
     $('scoring').textContent='Enter '+f.name+' or check Missing.';el.focus();return
    }
    values[f.name]=el.disabled?null:el.value
   }
   $('sweep').replaceChildren();
   query({index:source,values,vary:d.fields[$('vary').value].name},show)
  }
  $('resetRow').onclick=()=>load(source);
  $('simulate').onclick=$('vary').onchange=update;
  $('batchFile').onchange=async()=>{
   const file=$('batchFile').files[0], area=$('batchResult');
   predictionRevision++;
   area.textContent='';
   if(!file)return;
   if(file.size>512000){area.textContent='Maximum size is 500 KiB.';return}
   try{
    const csv=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
    if(!area.isConnected||file!==$('batchFile').files[0])return;
    query({csv},r=>{
     area.innerHTML='<p>'+r.rows.length+' predictions · First '+Math.min(5,r.rows.length)+' shown</p>'+scoreTable(r,r.rows.slice(0,5))+'<button class="btn" id="saveScores">Download CSV</button>';
     $('saveScores').onclick=()=>downloadScores(r)
    })
   }catch{area.textContent='Select a valid UTF-8 CSV.'}
  };
  show(d)
 }
 function show(d){
  const a=d.baseline,b=d.current,classes=d.classes,policy=d.decision;
  const focus=policy?.positive??a.value, column=classes.indexOf(focus);
  const description=policy?'Alert if P('+esc(focus)+') ≥ '+policy.threshold:classes.length?'Native classifier decision':'Regression · target units';
  const proba=!!b.probabilities;
  const score=r=>proba?r.probabilities[column]:r.value;
  const delta=(r,ref)=>proba?pp(score(r)-score(ref))+' pp':classes.length?(r.value===ref.value?'Same':'Changed'):signed(score(r)-score(ref));
  const change=delta(b,a);
  const notes=[...new Set([...d.baseline_notes.map(n=>'Baseline · '+n),...d.warnings])];
  $('comparison').innerHTML=`<h3>Prediction</h3><small>${description}</small>
  <div class="comparePair">${metrics([['Baseline',a.value],['Scenario',b.value]])}</div>
  ${proba?table(['Class','Baseline','Scenario','Δ pp'],classes.map((c,i)=>[c,pct(a.probabilities[i]),pct(b.probabilities[i]),pp(b.probabilities[i]-a.probabilities[i])])):''}
  <p class="shift">${proba?'P('+esc(focus)+')':'Change'} · ${esc(change)}</p>${proba?'<small>pp = percentage points. Probabilities may be uncalibrated.</small>':''}
  ${notes.map(n=>'<p class="warning">'+esc(n)+'</p>').join('')}`;
  $('sweep').innerHTML=d.probes.length?table([d.fields[$('vary').value].name,'Prediction',...(proba?['P('+focus+')']:[]),'Δ vs scenario','Notes'],d.probes.map(r=>[r.input,r.error?'—':r.value,...(proba?[r.error?'—':pct(score(r))]:[]),r.error?'—':delta(r,b),r.error||r.warnings.join(' ')])):'<p>No non-missing training values.</p>'
 }
 function load(index){
  $('scenario').replaceChildren();
  query({index,initial:true},edit)
 }
 $('loadRow').onclick=()=>load(Number($('rowId').value));
 load()
}
