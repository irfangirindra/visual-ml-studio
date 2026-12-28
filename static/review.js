function business(r){
 const p=r.plots, m=r.metrics;
 const first=['Precision (weighted)','Recall (weighted)','F1 (weighted)','Accuracy'];
 const details=Object.entries(m).filter(([k])=>!first.includes(k));
 let html=r.decision?finalDecision(r.decision,r.test_rows):'';
 if(p.confusion){
  const labels=p.confusion.labels;
  html+=metrics(first.map(k=>[k,m[k]]));
  if(labels.length===2){
   const k=labels.indexOf(r.positive_class),cm=p.confusion.values;
   const hit=cm[k][k],falseAlerts=cm[1-k][k],missed=cm[k][1-k];
   html+='<p>For <strong>'+esc(labels[k])+'</strong>, '+hit+' of '+(hit+falseAlerts)+' alerts were correct (precision). The model found '+hit+' of '+(hit+missed)+' actual cases (recall). '+falseAlerts+' false alerts · '+missed+' missed cases.</p>';
   if(!hit&&!falseAlerts)html+='<p>No alerts were issued for this class. Precision is undefined.</p>';
  }
  html+='<section class="result-section"><h3 id="classPerformance">Per-class performance · holdout</h3>'+
   (labels.length===2?'<p>Positive class: <b>'+esc(r.positive_class)+'</b>. Each row treats its class as positive.'+(m['Average precision']!=null?' Average precision summarizes precision across recall levels.':'')+'</p>':'')+
   table(['Class','Precision','Recall','F1','Support'],labels.map((label,i)=>{
    const row=p.confusion.values[i], support=row.reduce((a,b)=>a+b,0), hits=row[i];
    const count=p.confusion.values.reduce((n,arr)=>n+arr[i],0);
    return [label,count?hits/count:0,hits/support,2*hits/(support+count),support]
   }))+'<p>Precision measures correct alerts. Recall measures cases found. Support counts actual cases. Undefined scores in this table display as 0.</p></section>';
 }
 if(r.balance)html+='<section class="result-section"><h3>Training distribution · '+(r.balance.method==='balanced'?'Balanced weights':'No weighting')+'</h3>'+balanceMarkup(r.balance)+'</section>';
 if(!p.confusion)html+=metrics(details);
 if(p.importance?.length){
  const top=p.importance[0],unit=p.confusion?'accuracy loss in percentage points':'increase in mean absolute error in target units';
  const bars=p.importance.map(x=>({...x,value:x.value*(p.confusion?100:1)}));
  html+='<section class="result-section"><h3 id="importanceHeading">Feature importance · holdout permutation</h3>'+
   '<p>'+(top.value>0?'Shuffling <strong>'+esc(top.label)+'</strong> gave the largest measured score loss.':'No shuffle reduced performance on average.')+
   ' Bars show the average '+unit+' across three shuffles.</p>'+barChart(bars,'value')+
   '<p>Negative values mean the score improved after shuffling. Related fields can mask one another. This measures model reliance, not causation. Keep the holdout separate from feature selection.</p></section>';
 }
 if(r.train_rows)html+='<button class="btn" onclick="featureReview()">Feature Review · training data</button>';
 if(p.confusion)html+='<h3 style="margin-top:18px">Additional metrics</h3>'+metrics(details);
 return html
}
async function featureReview(){
 const id=JSON.stringify(cfg()), pane=$('review');
 tabs('review');
 pane.innerHTML='<h2>Feature Review</h2><p>Checking training rows…</p>';
 try{
  const d=await(await post('/api/review',cfg())).json();
  if(id!==JSON.stringify(cfg()))return;
  const node=nodes.find(n=>n.type==='select_features'),cols=node?.params.columns||[];
  const items=d.items.sort((a,b)=>b.reasons.length-a.reasons.length);
  pane.innerHTML=`<div class="labhead"><h2>Feature Review</h2><button class="btn" id="returnFlow">Back to ${stage==='evaluate'?'Evaluate':'Prepare'}</button></div>
  <p>${d.rows} training rows · Target excluded: ${esc(target)} · ${esc(splitCaption(d.split))}</p>
  <p>Uncheck a field to exclude it, then apply your selection. Suggestions use training rows only. Test changes in Experiment Lab before checking the final holdout.</p>
  <div class="table-wrap"><table><thead><tr><th>Use</th><th>Feature</th><th>Suggestion</th><th>Evidence</th></tr></thead><tbody>
  ${items.map(x=>`<tr><td><input type="checkbox" aria-label="Use ${esc(x.name)}" ${(!cols.length?defaultInput(x.name):cols.includes(x.name))?'checked':''}></td><td>${esc(x.name)}</td><td>${esc(x.advice)}</td><td>${x.reasons.map(esc).join('<br>')||'No flags'}</td></tr>`).join('')}
  </tbody></table></div><p>Missing ≥ 40% · Pairwise |r| ≥ 0.95 on up to 2,000 training rows</p>
  <button class="btn primary" id="useCols">Apply to Select Features</button> <button class="btn" id="allCols">Select all</button>`;
  $('returnFlow').onclick=()=>tabs('workflow');
  pane.querySelector('h2').append(infoButton('review','feature review'));
  const boxes=[...pane.querySelectorAll('input')];
  pane.onchange=()=>analysisDirty=true;
  $('allCols').onclick=()=>{analysisDirty=true;boxes.forEach(b=>b.checked=true)};
  $('useCols').onclick=()=>{
   if(id!==JSON.stringify(cfg())||busy)return;
   const keep=items.filter((x,i)=>boxes[i].checked).map(x=>x.name);
   if(!keep.length)return alert('Keep at least one feature.');
   const ordered=inputFields().map(x=>x.name).filter(c=>keep.includes(c));
   if(!confirm('Use '+keep.length+' of '+items.length+' inputs? Reopen Feature Review to reselect.'))return;
   analysisDirty=false;
   if(!node)enable('select_features');
   const n=nodes.find(x=>x.type==='select_features');
   n.params.columns=ordered;goStage('prepare','select_features');changed();visitInspector(true)
  }
 }catch(e){pane.querySelector('p').textContent=e.message}
}

function balanceMarkup(d){
 const min=Math.min(...d.classes.map(c=>c.count)),max=Math.max(...d.classes.map(c=>c.count));
 return `<div class="weightInfo"><strong>${format(d.ratio)} : 1</strong> largest to smallest
 <p>${d.rows.toLocaleString()} training rows · No resampling</p>
 ${d.classes.map(c=>`<div class="weightRow"><div><b>${esc(c.label)}</b>${c.count===min&&min!==max?' · minority':''}</div>
 <div>${c.count} · ${(100*c.count/d.rows).toFixed(1)}%</div><strong>×${format(c.weight)}</strong>
 <meter min="0" max="${d.rows}" value="${c.count}" aria-label="Training count"></meter></div>`).join('')}
 <p>${d.method==='balanced'?'Each class has equal total weight. Check recall against precision in Threshold Lab for binary tasks. Scores may be uncalibrated.':'Each row has equal weight. Balanced gives more weight to rare classes.'}</p>
 </div>`
}
async function previewBalance(){
 const box=$('balancePreview');
 try{
  const d=await(await post('/api/balance',cfg())).json();
  if(box.isConnected)box.innerHTML=balanceMarkup(d)
 }catch(e){box.textContent=e.message}
}
